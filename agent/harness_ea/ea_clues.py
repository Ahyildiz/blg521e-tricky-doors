"""Clue memory + vision-model client for clue-bound puzzles (BRIEF3).

The agent screenshots every non-minigame view it reaches (rooms, close-ups, item views, lupa zooms) once per world
epoch; a background worker sends each NEW image (sha256-cached) to the vision model on ssl12 (Qwen4-35B-A3B (was Qwen3.8-27B) +
mmproj on llama-server :8080, the old harness's LLM_URL) with the old harness's clue prompt (harness/reasoner.py
clues()). Clues are kept per episode with their source view and image: numbers, colour sequences, symbol orders,
counts of pictured objects, directions of similar objects (clock positions, left to right), dial/knob positions.

Answers are never read from level scripts/XML: the only inputs are screenshots of what the player can see.
"""
import base64
import hashlib
import json
import os
import queue
import re
import shutil
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import requests

VLM_URL = os.environ.get("TD_VLM_URL", "http://127.0.0.1:8080")
ROOT = Path(__file__).resolve().parents[1] / "runs_ea"
CACHE = ROOT / "vlm_cache"
CLUES = ROOT / "clues"

SYSTEM = ("You are the vision module of an AI that plays the point-and-click escape game 'Tricky Doors'. "
          "Be concrete and brief. Never suggest hints, the shop, coins, ads or skipping. Output JSON only.")

CLUE_PROMPT = (
    "Screen from a point-and-click escape game{cap}. List every CLUE a later puzzle could need: written numbers or "
    "codes, sequences of colours or symbols, the ORDER of pictured animals/birds/objects (left to right or as "
    "numbered), counts of repeated objects (per object type, e.g. '3 hats, 5 birds'), clock or dial positions, the "
    "direction each of several similar objects points (handles, hands, arrows) as clock positions from left to "
    "right, knob or lever positions, arrows, letters. IGNORE the game HUD (coin counters, the inventory bar at the "
    "bottom and its items, hint/menu/back buttons) and plain room furniture counts nobody would ask for. Only what is "
    "really visible; [] if none. JSON: {{\"clues\": "
    "[{{\"kind\": \"number\"|\"colours\"|\"symbols\"|\"order\"|\"count\"|\"positions\"|\"text\", \"value\": str, "
    "\"where\": str}}]}}")


def scene_only(img):
    """Hide the persistent inventory and currency HUD from room-clue extraction."""
    if img is None or img.ndim != 3:
        return img
    h,w=img.shape[:2]
    if abs(w/h-1.5)>.02:
        return img
    scene=img.copy()
    scene[round(h*.89):]=0
    scene[:round(h*.07),round(w*.91):]=0
    return scene


def preview(img):
    return cv2.resize(scene_only(img),(384,256),interpolation=cv2.INTER_AREA)


def similar(a,b):
    delta = cv2.absdiff(a,b).max(axis=2)
    return np.count_nonzero(delta>30)<.001*delta.size and float(delta.mean())<1.5


def changed_scene(old,new):
    return float(np.mean(cv2.absdiff(old,new).max(axis=2)>30))>.008


def more_detail(old,new):
    def detail(img):
        return cv2.Laplacian(img,cv2.CV_32F).std()
    return changed_scene(old,new) and detail(new)>1.03*detail(old)


def new_ink(old,new):
    """A page with a few new strokes can replace a much busier page."""
    if not changed_scene(old,new):
        return False
    before,after=(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for im in (old,new))
    strokes=cv2.morphologyEx(after,cv2.MORPH_BLACKHAT,np.ones((5,5),np.uint8))
    fresh=(strokes>30)&(cv2.subtract(before,after)>25)&(cv2.blur(after,(7,7))>110)
    return bool(np.count_nonzero(fresh)>.0004*fresh.size)


def encode(img, width=1024, quality=85):
    h, w = img.shape[:2]
    if w > width:
        img = cv2.resize(img, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def extract_json(text, tag=""):
    text = re.sub(r"(?s)<think>.*?</think>", "", text or "")
    if tag == "clues":
        raw = re.sub(r"^\s*\x60{3}(?:json)?\s*|\s*\x60{3}\s*$", "", text.strip(), flags=re.I)
        if raw.startswith("[") and raw.endswith("]"):
            items = json.loads(raw)
            if all(isinstance(item, dict) and "value" in item for item in items):
                return {"clues": items}
    m = re.search(r"(?s)```(?:json)?\s*(\{.*?\})\s*```", text)
    s = m.group(1) if m else text
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j < 0:
        raise ValueError(f"no JSON in model output: {text[:200]!r}")
    return json.loads(s[i:j + 1])


class VLM:
    def __init__(self, url=VLM_URL, timeout=240):
        self.url, self.timeout = url.rstrip("/"), timeout
        self.lock = threading.Lock()                # one slot on the server: serialise
        self.calls, self.t_calls = 0, 0.0
        self.model = None
        self.cache_enabled = os.environ.get("TD_VLM_CACHE", "1") != "0"
        CACHE.mkdir(parents=True, exist_ok=True)

    def identify(self, expected=""):
        response = requests.get(self.url + "/v1/models", timeout=8)
        response.raise_for_status()
        ids = [row["id"] for row in response.json()["data"]]
        if len(ids) != 1 or not ids[0] or expected.lower() not in ids[0].lower():
            raise RuntimeError(f"Expected one model matching {expected!r}, got {ids!r}")
        self.model = ids[0]
        return self.model

    def up(self):
        try:
            return requests.get(self.url + "/health", timeout=3).ok
        except requests.RequestException:
            return False

    def _post(self, body, down_s=240):
        """POST with retries while the server is down/loading (503, refused) for up to down_s (02:00 restarts)."""
        t0 = time.time()
        while True:
            try:
                from .ea_budget import seconds_left, VisitExpired
                if not self.lock.acquire(timeout=min(86400,seconds_left())):
                    raise VisitExpired()
                try:
                    t = time.perf_counter()
                    r = requests.post(self.url + "/v1/chat/completions", json=body,
                                      timeout=max(.05,min(self.timeout,seconds_left())))
                    self.calls += 1
                    self.t_calls += time.perf_counter() - t
                finally:
                    self.lock.release()
                if r.status_code not in (502, 503, 504):
                    r.raise_for_status()
                    return r
                err = f"HTTP {r.status_code}"
            except (requests.ConnectionError, requests.Timeout) as e:
                err = repr(e)[:120]
            if time.time() - t0 > down_s:
                raise RuntimeError(f"VLM down for {down_s}s: {err}")
            from .ea_budget import seconds_left
            time.sleep(min(5,seconds_left()))

    def ask(self, prompt, images=(), max_tokens=700, tag="", width=1024):
        """Keep model and request settings in the cache identity. Never reuse legacy unlabelled replies."""
        enc = [encode(im, width) for im in images]
        model = self.model or self.identify(os.environ.get("TD_EXPECT_MODEL", ""))
        key = hashlib.sha256(json.dumps([model, SYSTEM, prompt, max_tokens, enc]).encode()).hexdigest()[:24]
        cf = CACHE / f"{tag or 'q'}_{key}.json"
        if self.cache_enabled and cf.exists():
            return json.loads(cf.read_text(encoding="utf-8"))
        content = [{"type": "image_url", "image_url": {"url": u}} for u in enc] + [{"type": "text", "text": prompt}]
        body = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}],
                "max_tokens": max_tokens, "temperature": 0.2,
                "chat_template_kwargs": {"enable_thinking": False}}
        out, err, t = None, None, time.perf_counter()
        for attempt in range(4):                    # malformed JSON (Qwen4 now and then) -> ask again, warmer
            body["temperature"] = 0.2 + 0.15 * attempt
            r = self._post(body)
            text = r.json()["choices"][0]["message"]["content"]
            try:
                out = extract_json(text, tag=tag)
                break
            except ValueError as e:                 # json.JSONDecodeError is a ValueError
                err = e
        if out is None:
            e2 = ValueError(f"no valid JSON after 4 tries: {err}")
            e2.text = text                          # the last answer, for callers that can salvage part of it
            raise e2
        out["_latency_s"] = round(time.perf_counter() - t, 1)
        out["_json_tries"] = attempt + 1
        if self.cache_enabled:
            cf.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        return out


class ClueMemory:
    """Per-episode clue list [{kind, value, where, view, image, epoch}] + a background extraction worker."""

    def __init__(self, episode, store_dir, vlm=None, log=print):
        """store_dir = the run's episode dir: memory starts empty per run (no clues carried between runs)."""
        self.episode = episode
        self.per_view = int(os.environ.get("TD_CLUE_PER_VIEW", "3"))
        self.vlm = vlm or VLM()
        self.log = log
        self.path = Path(store_dir) / "clues.json"
        self.imgdir = Path(store_dir) / "clue_img"
        self.imgdir.mkdir(parents=True, exist_ok=True)
        self.d = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {"clues": [], "seen": {}}
        # image paths are absolute: memory carried over from another machine or folder (ssl12 -> desktop 12-14) pointed
        # at files that are not here, and every image read came back empty. Re-anchor them under this runs_ea folder.
        here = Path(store_dir).resolve()
        runs = next((q for q in [here] + list(here.parents) if q.name == "runs_ea"), None)
        for c in self.d.get("clues", []):
            im = c.get("image")
            if isinstance(im, str) and im and runs is not None and not os.path.exists(im):
                k = im.replace("/", "\\").lower().find("\\runs_ea\\")
                if k >= 0:
                    alt = runs / im.replace("/", "\\")[k + len("\\runs_ea\\"):]
                    if alt.exists():
                        c["image"] = str(alt)
        self.q = queue.PriorityQueue()
        self.sequence = 0
        self.previews = {}
        self.busy = False
        self.version = len(self.d["clues"])         # bumps when clues are added (puzzle revisit trigger)
        self.th = threading.Thread(target=self._work, daemon=True)
        self.th.start()

    def needs_refresh(self,view,image_path):
        prior=self.previews.get(view)
        if not prior or len(prior)>=self.per_view+2 or "#" in view:
            return False
        kinds={c.get("kind") for c in self.d.get("clues",[]) if c.get("view","").split("#")[0]==view}
        if not kinds.intersection({"count","number"}):
            return False
        img=cv2.imread(str(image_path))
        if img is None:
            return False
        small=preview(img)
        return changed_scene(prior[-1],small) if "count" in kinds else new_ink(prior[-1],small)

    def submit(self, view, image_path, epoch=0, caption="", refresh=False):
        try:
            sha = hashlib.sha256(Path(image_path).read_bytes()).hexdigest()[:20]
        except OSError:
            return
        if sha in self.d["seen"]:
            return
        capped=sum(1 for v in self.d["seen"].values() if v == view) >= self.per_view
        if capped and (not refresh or "#" in view or caption):
            return
        if "#" not in view and not caption:
            img = cv2.imread(str(image_path))
            if img is None:
                return
            small=preview(img)
            prior=self.previews.setdefault(view,[])
            if capped and (not prior or len(prior)>=self.per_view+2 or not (
                    more_detail(prior[-1],small) or new_ink(prior[-1],small))):
                return
            if any(similar(old,small) for old in prior):
                return
            prior.append(small)
        self.d["seen"][sha] = view
        dst = self.imgdir / f"{re.sub(r'[^A-Za-z0-9_.-]+', '_', view.replace('.xml', ''))}_{sha}.png"
        try:
            shutil.copyfile(image_path, dst)
        except OSError:
            return
        if "#" not in view:
            previous=self.d.get("screens",{}).get(view)
            if previous and previous!=str(dst):
                history=self.d.setdefault("changes",[])
                history.append((view,previous,str(dst)))
                del history[:-12]
            self.d.setdefault("screens", {})[view] = str(dst)
        if capped:
            self.version+=1
            return  # replace the retrieval image without another background model call
        if "#won" in view:
            # A visual outcome remains usable even if the text extractor finds nothing.
            self.d.setdefault("outcomes", []).append(dict(kind="image", view=view, image=str(dst), epoch=epoch))
            self.version += 1
        self.sequence += 1
        priority = 0 if "#won" in view else 1 if "#mouse:" in view else 2
        self.q.put((priority, self.sequence, view, str(dst), epoch, caption))

    def _say(self, msg):
        try:
            self.log(msg)
        except (ValueError, OSError):                   # the episode's log closed while the worker was busy
            pass

    def pending(self):
        return self.q.unfinished_tasks

    def wait_idle(self, max_s=60):
        t = time.time()
        from .ea_budget import seconds_left
        while self.pending() and time.time() - t < max_s:
            seconds_left()
            time.sleep(0.5)

    def close(self):
        """Do not let an old episode's queue consume the next episode's inference budget."""
        self.q.put((-1, 0, None, None, None, None))
        self.th.join(timeout=30)
        return not self.th.is_alive()

    def _work(self):
        while True:
            _, _, view, img_path, epoch, caption = self.q.get()
            if view is None:
                self.q.task_done()
                return
            self.busy = True
            try:
                img = cv2.imread(img_path)
                cap = f" (game caption: \"{caption}\")" if caption else ""
                r = self.vlm.ask(CLUE_PROMPT.format(cap=cap), [scene_only(img)], max_tokens=700, tag="clues")
                new = [c for c in r.get("clues") or [] if isinstance(c, dict) and str(c.get("value", "")).strip()]
                for c in new:
                    c.update(view=view, image=img_path, epoch=epoch)
                    self.d["clues"].append(c)
                if new:
                    self.version += 1
                    self._say(f"  clues from {view}: " + "; ".join(f"{c.get('kind')}={c.get('value')}" for c in new)[:300])
                self._save()
            except Exception as e:                      # the VLM must never stop the agent
                self._say(f"  clue extraction failed for {view}: {e!r}"[:200])
            finally:
                self.busy = False
                self.q.task_done()

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.d, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.path)

    def lines(self, n=40):
        return [f"[{i}] {c.get('kind')}: {c.get('value')} (seen in {c.get('view')}: {c.get('where', '')})"
                for i, c in enumerate(self.d["clues"][-n:])]
