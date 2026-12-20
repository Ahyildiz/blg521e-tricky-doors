"""Engine-state agent ("everything allowed" rules, BRIEF.md).

Perception = the native bridge: the view stack (`state.scene.view_stack`, exact popup/minigame flags), inventory,
selected item, `last_item`, used_predmets / progress %, and the active hotspots of the top view with their kinds
(find, push, mouse, region, portal, lupa). Every gesture is verified against the engine state that follows it.

Generic rules only (no episode knowledge):
  find   -> click it; a pickup card follows (last_item changes at once, inventory after the card is clicked away)
  push   -> a `push` hotspot named N takes the inventory item named N: click its slot, then the hotspot
  mouse  -> a plain interaction (open, turn, press): try once per world change
  region -> opens a close-up / popup (pushes a view); portal -> moves to another room or leaves a minigame
  lupa   -> flavour text, ignored (tried once each only when everything else is exhausted)
World model: a graph of views learned online (edges = which hotspot led where, back edges from the view stack).
Planner: do what the current view offers; otherwise BFS to the nearest view with pending work (an active pickup,
a push we hold the item for, an untried interaction or an unexplored edge, or a view not seen since the last
progress). Minigame views go to ea_puzzle (classify from help text, per-type solver, else leave and park them).
"""
import collections
import functools
import json
import os
import re
import time
import numpy as np
from pathlib import Path

from . import ea_pak
from .ea_lab import Blocked, CommerceStop, CARD_CENTER, INV_SLOTS, REF_W

NAV_TYPES = ("region", "portal")
SKIP_TYPES = ("lupa",)


@functools.lru_cache(maxsize=1)
def region_minigames():
    """Views the census lists as minigames (native CLevel_* class + win action) whose engine flag is_minigame can be
    false because they open as popup regions (e.g. e1back_3_reg_6 safe, e1back_2_reg_3 knobs). Navigation data only."""
    import csv
    p = Path(__file__).resolve().parent / "census" / "minigames.csv"
    try:
        with open(p, encoding="utf-8") as f:
            return frozenset(r[1].lower() for r in csv.reader(f) if len(r) > 1 and "_reg_" in r[1])
    except OSError:
        return frozenset()


def completion_message(vlm, frame):
    """Transcribe without suggesting a desired outcome. Only an explicit episode win counts."""
    answer = vlm.ask(
        'Transcribe the exact large headline on this screen. Do not infer missing text. '
        'Return JSON {"headline": ""} with an empty string if there is no headline.',
        [frame], max_tokens=120, tag="result_headline", width=1536)
    words = " ".join(re.findall("[a-z]+", str(answer.get("headline", "")).lower()))
    return words if words in {"you have completed the episode", "episode completed", "episode complete"} else ""


def key_of(h):
    return f"{h['type']}:{h['name']}" + h.get("_site", "")


def item_stem(name):
    """'e6b3fonarik' -> 'fonarik', 'e6b3_fishka' -> 'fishka': the item word without the episode/room prefix."""
    s = re.sub(r"^e\d+(?:b(?:ack)?\d+)?_?", "", str(name or "").lower())
    return s if len(s) >= 4 else ""


def item_refs(objects, inv, hot):
    """DIAGNOSIS 103 (record only): engine objects of the current view whose triangle/model name contains the word of
    a held item, with prefix, visibility, point and whether a listed hotspot already stands there. After the torch
    was made (Ep6 63 %) no view listed a drop spot for it and the run stalled 960 s; this shows whether the engine
    holds a target for a held item that the hotspot list leaves out (and under which prefix), or none at all."""
    stems = {item_stem(n): n for n in inv if item_stem(n)}
    if not stems:
        return []
    listed = [h.get("center") for h in hot if h.get("center")]
    out = []
    for x in objects:
        if not isinstance(x, dict):
            continue
        name = str(x.get("triangle") or x.get("model") or "")
        low = name.lower()
        item = next((n for s, n in stems.items() if s in low), None)
        if not item:
            continue
        p = x.get("screen") or x.get("center")
        try:
            p = [int(round(float(v))) for v in list(p)[:2]] if p is not None else None
        except (TypeError, ValueError):
            p = None
        near = bool(p) and any(abs(p[0] - a) + abs(p[1] - b) < 24 for a, b in listed)
        out.append([item, name, name.split("_", 1)[0] if "_" in name else "", bool(x.get("visible")), p, near])
    return out[:16]


class Obs:
    __slots__ = ("st", "hot", "view", "stack", "inv", "inv_order", "sel", "last", "used", "pct", "mg", "cls",
                 "hints", "skips", "t", "tasks")

    def __init__(self, st, hot):
        sc, ep = st["scene"], st["episode"]
        self.st, self.hot = st, hot
        self.stack = list(sc.get("view_stack") or [sc.get("active_name")])
        self.view = self.stack[0]
        self.mg = bool(sc.get("is_minigame"))
        self.cls = sc.get("active_class", "")
        self.inv = {i["name"]: (int(i.get("count", 1)), int(i.get("max", 0))) for i in st.get("inventory", [])}
        self.inv_order = [i["name"] for i in st.get("inventory", [])]
        self.sel = st.get("selected_item", "")
        self.last = ep.get("last_item", "")
        self.used = int(ep.get("used_predmets", 0))
        self.pct = int(ep.get("progress_pct", 0))
        self.hints = int(ep.get("hints_used", 0))
        self.skips = int(ep.get("skips_used", 0))
        self.tasks = st.get("active_tasks", {})
        self.t = time.time()

    def sig(self):
        hs = tuple(sorted((key_of(h), tuple(round(v / 12) for v in h["bbox"])) for h in self.hot))
        return (tuple(self.stack), tuple(sorted(self.inv.items())), self.sel, self.last, self.used, hs)

    def keys(self, *types):
        return [h for h in self.hot if not types or h["type"] in types]

    def brief(self):
        return {"view": self.view, "depth": len(self.stack), "mg": self.mg, "inv": self.inv_order, "used": self.used,
                "pct": self.pct, "hot": sorted(key_of(h) for h in self.hot if h["type"] not in SKIP_TYPES)}


class Agent:
    # Checkpoint runners that bypass play_ea use the same search defaults.
    brute_force = "auto"
    max_states = 512

    def __init__(self, lab, run_dir, budget_s=1800, stall_s=600, puzzles=None, log=print, mg_checkpoints=False):
        self.lab, self.run_dir = lab, Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.events = open(self.run_dir / "events.jsonl", "a", encoding="utf-8")
        self.budget_s, self.stall_s = budget_s, stall_s
        self.say = log
        self.puzzles = puzzles
        self.mg_checkpoints = mg_checkpoints
        self.t0 = time.time()
        self.epoch = 0                       # +1 on every verified progress (pickup, item use, new view, solve)
        self.last_progress = time.time()
        self.views = {}                      # view -> {"hot": {key: h}, "seen_epoch", "parent", "visits", "mg"}
        self.edges = {}                      # (view, key) -> dest view
        self.last_entry = None               # actual transition, independent of graph conflict resolution
        self._edge_alt = {}                  # (view, key) -> a conflicting target seen once (needs a second sighting)
        self.tried = {}                      # (view, key) -> epoch of the last no-effect / mouse try
        self.use_fail = collections.Counter()  # _use_key(...) -> rejected drops of a held item in that exact world
        self._used_cache = 0
        self.dead = collections.Counter()    # (view, key) -> consecutive no-effect count
        self.item_views = {}                 # item -> view its slot opens (inspect/combine view)
        self.item_tried = {}                 # item -> epoch its slot was last opened as a view
        self.inv_arrow = None                # (right, left) inventory scroll points, found by trying (see _show)
        self.inv_off = 0                     # first inventory item shown in slot 0 (None = unknown)
        self.inv_step = 1
        self.mg_state = {}                   # view -> {"status", "tries", "style", "help"}
        self.stats = collections.Counter()
        self.timing = collections.defaultdict(float)
        self.base = None
        self.episode = None
        self._clues = None
        self.pct_trace = []
        self._inv_cache = {}
        self.noop_goal = collections.Counter()
        self.hot_ever = set()
        self.lupa_done = set()
        self.asked = set()                   # (view, key, item held) -> drop spots clicked once with an empty hand
        self.progress_seen = set()

    def _item_spots(self, st, hot):
        """Use spots the hotspot list leaves out: scene triangles named tpk_<item>[_N] (one target of a multi-spot
        'complex' push task) for an item in the inventory become push hotspots of that item."""
        # every visible tpk spot becomes a push hotspot, held item or not: the view then remembers it and turns
        # pending as soon as the item is picked up (Ep1 2026-12-13: the pillow was seen before the knife was found,
        # never revisited, run stalled at 38 %). local_actions only uses push spots for held items.
        # Several disjoint sites may accept the same held item. Overlaid
        # geometry at a single site must not multiply the retry budget.
        sites = collections.defaultdict(list)
        for h in hot:
            if h.get("type") not in ("push", "spush") or not h.get("center"):
                continue
            group = sites[h["type"], h["name"]]
            x, y = h["center"]
            match = next((key for a,b,key in group if abs(x-a)+abs(y-b) < 24), None)
            h["_site"] = match if match is not None else (f"@{round(x/8)},{round(y/8)}" if group else "")
            group.append((x,y,h["_site"]))
        try:
            objs = self.lab.board().get("objects", [])
        except Exception:
            return []
        out = []
        try:                                       # DIAGNOSIS 103: record only, once per (view, inventory)
            sc = st.get("scene", {}) or {}
            view = (sc.get("view_stack") or [sc.get("active_name")])[0]
            inv = sorted(i.get("name", "") for i in st.get("inventory", []) if isinstance(i, dict))
            seen = self.__dict__.setdefault("_item_refs_seen", set())
            if view and inv and (view, tuple(inv)) not in seen and len(seen) < 60:
                seen.add((view, tuple(inv)))
                refs = item_refs(objs, inv, hot)
                self.emit("item_refs", view=view, refs=refs, objects=len(objs))
        except Exception as e:  # noqa: BLE001
            try:
                self.emit("item_refs", err=repr(e)[:120])
            except Exception:  # noqa: BLE001  (test agents without an event file)
                pass
        if not st.get("scene", {}).get("is_minigame"):
            out.extend(self._inspection_spots(objs, hot))
        for x in objs:
            m = re.match(r"^tpk?_(.+?)(?:_\d+)?$", x.get("triangle") or "")
            if not (m and x.get("visible")):
                continue
            cx, cy = x.get("screen") or x.get("center") or (None, None)
            if cx is None or not (0 <= cx < 1536 and 0 <= cy < 1024):
                continue
            group = sites["push", m.group(1)]
            if any(abs(cx-a)+abs(cy-b) < 24 for a,b,_ in group):
                continue
            site = f"@{round(cx/8)},{round(cy/8)}"
            out.append({"type": "push", "name": m.group(1), "center": [cx, cy], "bbox": [cx - 12, cy - 12, cx + 12, cy + 12],
                        "active": True, "triangle": x["triangle"], "synthetic": True, "_site":site})
            group.append((cx,cy,site))
        return out

    def _inspection_spots(self, objects, hot):
        """Discover small, visible scene details missing from the active list."""
        seen = {h["name"] for h in hot}
        for obj in objects:
            tri = obj.get("triangle") or ""
            if not obj.get("visible") or not tri.startswith("tl_"):
                continue
            name = tri[3:]
            pt = obj.get("screen") or obj.get("center")
            if not name or name in seen or not pt:
                continue
            x,y = pt
            if not (20 < x < 1516 and 120 < y < 845):
                continue
            box = obj.get("bbox") or [x-20,y-20,x+20,y+20]
            if len(box)!=4 or not (0 < box[2]-box[0] < 520 and 0 < box[3]-box[1] < 520):
                continue
            if any(abs(x-a)+abs(y-b)<24 for a,b in (h.get("center") or (-100,-100) for h in hot)):
                continue
            seen.add(name)
            yield dict(type="lupa", name=name, center=[x,y], bbox=box, active=True,
                       triangle=tri, inspection=True)

    # ================================================================== observation
    def _inactive_inspection(self, o):
        """Persistent help can outlive the puzzle on a revisited popup."""
        if o.mg or not o.keys("lupa") or any(
            h["type"] not in ("lupa", "portal", "region") for h in o.hot
        ):
            return False
        try:
            state = self.lab.call("mg_state", {})
        except Exception:
            return False
        detail = (state or {}).get("solved_detail") or {}
        return bool(state and state.get("scene") == o.view
                    and detail.get("panel_mode") == 0
                    and detail.get("closed_mg_tasks")
                    and detail.get("active_mg_tasks") == [])

    def observe(self):
        t = time.perf_counter()
        st = self.lab.state()
        hot, _ = self.lab.hotspots()
        hot = hot + self._item_spots(st, hot)
        o = Obs(st, hot)
        self.timing["observe"] += time.perf_counter() - t
        if self.base is None:
            self.base = (o.hints, o.skips)
            self.episode = ea_pak.episode_of(st)
        if (o.hints, o.skips) != self.base:
            raise CommerceStop(f"hints/skips moved {self.base} -> {(o.hints, o.skips)}")
        if not o.mg and self.mg_state.get(o.view, {}).get("status") != "solved":
            if os.environ.get("TD_UNSEEN") == "1":
                o.mg = bool(self.episode and "_reg_" in o.view.lower()
                            and ea_pak.help_text(self.episode, o.view)
                            and not self._inactive_inspection(o))
            else:
                o.mg = o.view.lower() in region_minigames()
        return o

    def settle(self, before=None, max_s=4.0, min_s=0.35, quiet=2):
        """Poll engine state until it stops changing (popup zoom, delayed script actions with Time=...)."""
        t = time.perf_counter()
        f = getattr(self.lab, "speed_factor", 1.0)        # durations are in game time: shorter at higher speed
        max_s, min_s = max(0.6, max_s / f), max(0.12, min_s / f)
        prev, same = None, 0
        o = None
        while True:
            o = self.observe()
            s = o.sig()
            same = same + 1 if s == prev else 0
            prev = s
            el = time.perf_counter() - t
            if (same >= quiet and el >= min_s) or el >= max_s:
                break
            self.lab.wait(0.2)
        self.timing["settle"] += time.perf_counter() - t
        return o

    def emit(self, _event_kind, **kw):
        # a field named like a record key (kind, t, epoch) must neither crash the solver nor overwrite the key
        for k in ("kind", "t", "epoch"):
            if k in kw:
                kw["field_" + k] = kw.pop(k)
        rec = {"t": round(time.time() - self.t0, 2), "kind": _event_kind, "epoch": self.epoch, **kw}
        self.events.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.events.flush()

    def progress(self, why, o):
        """Count progress only when the world is in a state never seen before: more items used, a new inventory,
        a new view, a new hotspot anywhere, or a solved minigame. (dev1 Ep4: a 'find' hotspot that opened a
        minigame looked like a pickup every time, so the parked minigame was retried for 20 minutes.)"""
        for h in o.hot:
            self.hot_ever.add((o.view, key_of(h)))
        tok = (o.used, tuple(sorted(o.inv.items())), len(set(self.views) | {o.view}),
               len(self.hot_ever), sum(1 for m in self.mg_state.values() if m.get("status") == "solved"))
        if tok in self.progress_seen:
            self.stats["repeat_progress"] += 1
            self.emit("repeat", why=why)
            return
        self.progress_seen.add(tok)
        self.epoch += 1
        self.last_progress = time.time()
        self.stats["progress"] += 1
        self.pct_trace.append((round(time.time() - self.t0, 1), o.pct, o.used))
        self.say(f"  + {why}  [{o.pct}% used {o.used}] epoch {self.epoch}")
        if self.mg_checkpoints and self.episode and o.pct > getattr(self, "_ck_pct", 0) and not o.mg:
            self._ck_pct = o.pct                      # a save point at every new score: the batch runner replays them
            self._ck_due = True                       # taken at the top of the next loop turn (see run)

    def save_point(self, name, kind, o, **extra):
        """Game checkpoint + an index row (which run's clue memory belongs to it) for tools/batch.py."""
        name = f"{name}__{self.run_dir.parent.name}"[:120]     # the lab never overwrites a checkpoint
        try:
            self.lab.checkpoint(name, episode=self.episode)
        except Exception as e:
            self.emit("checkpoint_error", name=name, err=repr(e)[:160])
            return None
        idx = Path(__file__).resolve().parents[1] / "runs_ea" / "ckpt_index.json"
        try:
            d = json.loads(idx.read_text(encoding="utf-8")) if idx.exists() else {}
        except Exception:
            d = {}
        d[name] = dict(kind=kind, episode=self.episode, pct=o.pct, used=o.used, view=o.view,
                       run_dir=str(self.run_dir), t=time.strftime("%Y-%m-%d %H:%M:%S"), **extra)
        idx.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
        self.emit("save_point", name=name, what=kind, pct=o.pct)
        return name

    # ================================================================== world model
    def record(self, o):
        v = self.views.setdefault(o.view, {"hot": {}, "seen_epoch": -1, "parent": None, "visits": 0, "mg": o.mg,
                                           "depth": len(o.stack)})
        hot = {key_of(h): h for h in o.hot}
        if not v.get("visits") or hot.keys() != v["hot"].keys():
            self.emit("affordances", view=o.view, inv=o.inv_order, used=o.used,
                      targets={k: h.get("center") for k,h in hot.items()})
        v["hot"] = hot
        if v["seen_epoch"] != self.epoch:
            v["visits"] += 1
            if not o.mg:
                self.capture_clues(o)
        v["seen_epoch"] = self.epoch
        v["mg"] = o.mg
        v["depth"] = len(o.stack)
        if len(o.stack) > 1:
            v["parent"] = o.stack[1]
        return v

    def clue_memory(self):
        """The run's clue memory (BRIEF3), created once the episode is known and the vision model answers."""
        if self._clues is None and self.episode and os.environ.get("TD_CLUES", "1") == "1":
            from .ea_clues import ClueMemory, VLM
            vlm = VLM()
            self._clues = ClueMemory(self.episode, self.run_dir, vlm=vlm, log=self.say) if vlm.up() else False
            if self._clues is False:
                self.say("  clue memory off: vision model not reachable")
        return self._clues or None

    def capture_clues(self, o, view=None):
        cm = self.clue_memory()
        if not cm:
            return
        view = view or o.view
        try:
            # The engine can switch views before the first rendered frame.
            # Stabilize a new scene once at high speed. Preserve fleeting popups.
            speed = getattr(self.lab, "speed_factor", 1)
            settle = (isinstance(speed, (float, int)) and speed > 1 and view == o.view
                      and self.views.get(view, {}).get("visits") == 1)
            frame = self.lab.observe(settle=settle)
            img = frame["image_path"]
            if (not settle and view==o.view and isinstance(speed,(float,int)) and speed>1
                    and getattr(cm,"needs_refresh",lambda *_:False)(view,img) is True):
                self.lab.wait(4,floor=.5)
                frame=self.lab.observe(settle=True)
                settle=True
                cm.submit(view,frame["image_path"],epoch=self.epoch,refresh=True)
            else:
                cm.submit(view, img, epoch=self.epoch)
            self.emit("clue_capture", view=view, queued=cm.pending(), settled=settle,
                      capture_ms=frame.get("settle_ms"))
        except Exception as e:
            self.emit("clue_capture_error", view=view, err=repr(e)[:200])

    def holds(self, o, item):
        if item not in o.inv:
            return False
        c, m = o.inv[item]
        return m <= 0 or c >= m

    def board_entrance(self, view, key):
        """A find hotspot that opened a live board is a navigation edge until it is solved."""
        dest = self.edges.get((view, key))
        return bool(dest and dest != view and self.views.get(dest, {}).get("mg")
                    and self.mg_state.get(dest, {}).get("status") != "solved")

    def local_actions(self, o):
        """Ordered candidate actions in the current view."""
        acts = []
        for h in o.keys("find", "sfind"):        # sfind/spush = scripted pick-up / use spot, same gesture
            if (self.tried.get((o.view, key_of(h))) != self.epoch
                    and not self.board_entrance(o.view, key_of(h))):
                # A scripted tool can attach to the cursor without entering
                # inventory, blocking selection of an item already held.
                acts.append((2 if h["type"]=="sfind" else 0, "find", h))
        for h in o.keys("push", "spush"):
            if self.holds(o, h["name"]) and self.tried.get((o.view, key_of(h))) != self.epoch \
                    and not self.use_spent(o.view, key_of(h), o.inv, o.used, [key_of(x) for x in o.hot]):
                acts.append((1, "use", h))
        for h in o.keys("mouse"):
            if self.tried.get((o.view, key_of(h))) != self.epoch:
                acts.append((2, "mouse", h))
        for h in o.keys(*NAV_TYPES):
            k = (o.view, key_of(h))
            if k not in self.edges and self.tried.get(k) != self.epoch:
                acts.append((3 if h["type"] == "region" else 4, "enter", h))
        for h in o.keys("lupa"):
            # look-at zones: mostly flavour text, but some scripts need them ("you have seen the code" unlocks
            # a keypad in Ep2). One try each per episode; full-screen ones (dark-room text) are skipped.
            if self.lupa_ok(o.view, h):
                # Unlisted scene details can activate later panels. Finish the
                # local inspection before stepping through a portal.
                promoted = (o.view, key_of(h), "inferred") in self.lupa_done
                acts.append((2 if h.get("inspection") or promoted else 6, "lupa", h))
        for h in o.keys("push"):
            if self.ask_ok(o.view, h, o.inv):
                acts.append((7, "ask", h))
        acts.sort(key=lambda a: a[0])
        return acts

    def ask_ok(self, view, h, inv):
        """May this drop spot be clicked with an empty hand? Once while its item is missing, and once more after it has
        refused the held item. A player clicks such a spot to hear what it wants; the agent only ever came with an item
        in hand (Ep4 155909: the same refusal on every visit, the spot itself never clicked)."""
        if h.get("synthetic") or getattr(self, "focus_view", None):
            return False
        k = key_of(h)
        count, need = (inv or {}).get(h["name"], (0, 1))
        held = h["name"] in (inv or {}) and (need <= 0 or count >= need)
        if (view, k, held) in self.asked:
            return False
        return not held or any(q[:2] == (view, k) and n > 0 for q, n in self.use_fail.items())

    USE_FAIL_MAX = 2

    @staticmethod
    def _use_key(view, k, inv, used, hot_keys):
        """A rejected drop is only worth repeating once the world has changed where it matters: an item was used, the
        inventory changed (a piece found, an item combined) or the spot's own view shows other hotspots. A new view or
        hotspot elsewhere (which bumps the epoch) does not count. (vis15posttest 12-15: the lighter was dropped on the
        same fire pit 9 times in 116 s, one try per epoch, while used/inventory there never changed.)"""
        return (view, k, int(used or 0), tuple(sorted((inv or {}).items())), frozenset(hot_keys or ()))

    def use_spent(self, view, k, inv, used, hot_keys):
        return self.use_fail[self._use_key(view, k, inv, used, hot_keys)] >= self.USE_FAIL_MAX

    @staticmethod
    def inspection_key(view, h):
        # Seeing a projected scene detail before activation does not consume
        # the interaction offered by the game when the detail becomes active.
        key = (view, key_of(h))
        return (*key, "inferred") if h.get("inspection") else key

    def lupa_ok(self, view, h):
        return ((view, key_of(h)) not in self.lupa_done
                and self.inspection_key(view, h) not in self.lupa_done
                and (h["bbox"][2] - h["bbox"][0]) < 1400)

    def unexplored_parent(self, view):
        """Find an untried exit on the way back from a nested board."""
        seen = {view}
        while self.views.get(view, {}).get("depth", 1) > 1:
            view = self.views[view].get("parent")
            if not view or view in seen:
                break
            seen.add(view)
            node = self.views.get(view, {})
            if not node.get("mg") and any(
                    h["type"] == "region" and (view,k) not in self.edges
                    and self.tried.get((view,k)) != self.epoch
                    for k,h in node.get("hot", {}).items()):
                return view
        return None

    def other_work(self, view):
        """Is anything still worth doing outside this board? (boards waiting for a deep solve do not count)"""
        for v in self.views:
            if v == view:
                continue
            ms = self.mg_state.get(v, {})
            if self.views[v]["mg"] and ms.get("deferred") and not ms.get("deep"):
                continue
            if self.pending(v) is not None:
                return True
        inv = self._inv_cache or {}
        return any(self.item_tried.get(i) != self.epoch for i in list(inv))

    def ready_placement(self, view):
        inv = self._inv_cache or {}
        hot = self.views.get(view, {}).get("hot", {})
        for key,h in hot.items():
            if h["type"] not in ("push","spush") or h["name"] not in inv:
                continue
            count, need = inv[h["name"]]
            if ((need <= 0 or count >= need) and self.tried.get((view,key)) != self.epoch
                    and not self.use_spent(view,key,inv,self._used_cache,hot)):
                return True
        return False

    def pending(self, view):
        """Priority (lower = better) of work known in a view, or None."""
        v = self.views.get(view)
        if v is None:
            return None
        if v["mg"]:
            ms = self.mg_state.get(view, {})
            if ms.get("status") == "solved":
                return None
            if self.ready_placement(view):
                return 0
            # A probe before activation is not a trial of the unlocked board.
            if ms.get("gated") and ms.get("parked_epoch") != self.epoch:
                wins = sum(m.get("status")=="solved" for m in self.mg_state.values())
                if (self._used_cache > ms.get("parked_used",self._used_cache)
                        or wins > ms.get("parked_wins",wins)):
                    return 5
            if ms.get("key_gate") is not None and self._clues:
                from .ea_cluesolve import seen_views
                if seen_views(self._clues) > ms["key_gate"]:
                    return 2                 # DIAGNOSIS 107: a refused keypad is re-checked (one press) after a new look
            if ms.get("gate_sig") is not None and ms["gate_sig"] == tuple(sorted(self._inv_cache or {})):
                return None                  # the game refused it (precondition missing): wait for an item change
            cm = self._clues or None
            clue_grown = bool(cm and ms.get("clue_version") is not None and cm.version > ms["clue_version"]
                              and ms.get("tries", 0) < 8)
            if clue_grown and ms.get("parked_epoch") != self.epoch:
                return 2                     # BRIEF3: a parked clue-bound puzzle is revisited when new clues arrive
            if ms.get("key_pending") and ms.get("tries", 0) < 8:
                return 2                     # DIAGNOSIS 105: codes from a seen pattern were left untyped by the deadline
            if ms.get("deferred"):
                # A forced deep visit is still owed even after many short probes.
                return 4 if ms.get("deep") or not self.other_work(view) else None
            if ms.get("parked_epoch") == self.epoch:
                return None
            if self.puzzles and self.puzzles.worth_retry(view, ms, self.epoch):
                return 3
            return None
        best = None
        inv = self._inv_cache or {}
        for k, h in v["hot"].items():
            t = h["type"]
            p = None
            if (t in ("find", "sfind") and self.tried.get((view, k)) != self.epoch
                    and not self.board_entrance(view, k)):
                p = 0
            elif t in ("push", "spush") and h["name"] in inv and (inv[h["name"]][1] <= 0 or inv[h["name"]][0] >= inv[h["name"]][1]) \
                    and self.tried.get((view, k)) != self.epoch \
                    and not self.use_spent(view, k, inv, self._used_cache, v["hot"]):
                p = 0
            elif t == "mouse" and self.tried.get((view, k)) != self.epoch:
                p = 2
            elif t in NAV_TYPES and (view, k) not in self.edges and self.tried.get((view, k)) != self.epoch:
                p = 2
            elif t == "lupa" and self.lupa_ok(view, h):
                p = 5
            if p is None and t == "push" and self.ask_ok(view, h, inv):
                p = 5
            if p is not None and (best is None or p < best):
                best = p
        if best is None and v["seen_epoch"] < self.epoch:
            best = 4                                     # not seen since the world changed: look again
        return best

    def neighbours(self, view):
        """(action, dest) pairs from a view: known edges whose hotspot was active last time, and back to parent."""
        v = self.views.get(view, {})
        out = []
        for k, h in v.get("hot", {}).items():
            d = self.edges.get((view, k))
            if d and d != view:
                if (v.get("mg") and h["type"] == "region"
                        and not self.can_enter_detail(view, k, d)):
                    continue
                out.append((("click", k), d))
        if v.get("depth", 1) > 1 and v.get("parent"):
            out.append((("back",), v["parent"]))
        return out

    def plan(self, o):
        """BFS from the current view to the cheapest view with pending work. Returns (first action, goal) or None."""
        self._inv_cache = o.inv
        self._used_cache = o.used
        prev = {o.view: None}
        dist = {o.view: 0}
        q = collections.deque([o.view])
        best = None
        while q:
            u = q.popleft()
            p = self.pending(u)
            if p is not None and u != o.view:
                score = dist[u] + 3 * p
                if best is None or score < best[0]:
                    best = (score, u)
            for act, d in self.neighbours(u):
                if d not in dist:
                    dist[d] = dist[u] + 1
                    prev[d] = (u, act)
                    q.append(d)
        if best is None:
            return None
        goal = best[1]
        step = goal
        while prev[step][0] != o.view:
            step = prev[step][0]
        return prev[step][1], goal

    # ================================================================== gestures with verification
    def point_for(self, h):
        """A point inside hotspot h where the engine's own picking returns h (centre first, then a 3x3 grid)."""
        x0, y0, x1, y1 = h["bbox"]
        cands = [tuple(h["center"])] + [(x0 + (x1 - x0) * fx, y0 + (y1 - y0) * fy)
                                        for fy in (0.5, 0.3, 0.7) for fx in (0.5, 0.3, 0.7)]
        for (x, y) in cands:
            x = min(max(x, 2), 1533)
            y = min(max(y, 2), 1021)
            try:
                r = self.lab.pick(x, y)
            except Exception:
                return cands[0]
            hits = [a for a in r.get("hits", []) if a.get("active", True)]
            names = [a["name"] for a in hits if a.get("type") not in SKIP_TYPES]
            if names and names[0] == h["name"]:
                return (x, y)
        return cands[0]

    def click_hot(self, h):
        x, y = self.point_for(h)
        self.lab.move(x, y)                    # hover first: the engine hit-tests a press at the last hovered point
        time.sleep(0.15)
        self.lab.click(x, y)
        self.stats["clicks"] += 1
        return (x, y)

    def dismiss_card(self, before, o):
        """A pickup card is up when last_item moved but the inventory did not: click it away, wait for the item."""
        if o.last == before.last or o.inv != before.inv or o.view != before.view:
            return o
        self.lab.click(*CARD_CENTER)
        self.stats["cards"] += 1
        return self.settle(o, max_s=3.0)

    def act_find(self, o, h):
        k = key_of(h)
        self.click_hot(h)
        self.lab.wait(0.25)
        if h["type"] == "sfind":
            # scripted pick-up: the object rides on the cursor (no inventory slot) until it is clicked onto the
            # scripted use spot of the same name
            try:
                held = self.lab.state().get("selected_item") == h["name"]
            except Exception:
                held = False
            dst = [x for x in o.hot if x["type"] == "spush" and x["name"] == h["name"]]
            if held and dst:
                self.lab.wait(0.2)
                self.click_hot(dst[0])
                self.lab.wait(0.5)
                self.say(f"  scripted pick-up {h['name']} -> its use spot")
        o2 = self.settle(o, max_s=3.0)
        o2 = self.dismiss_card(o, o2)
        got = o2.last != o.last or o2.inv != o.inv
        gone = k not in {key_of(x) for x in o2.hot} or o2.view != o.view
        changed = o2.sig() != o.sig()
        self.emit("find", view=o.view, hot=k, got=got, gone=gone, changed=changed, last=o2.last, inv=o2.inv_order)
        if o2.view != o.view and not got:
            # this 'find' opens a view (a minigame or close-up), it is not a pickup: treat it as an edge
            self.set_edge(o.view, k, o2.view)
            self.tried[(o.view, k)] = self.epoch
            self.progress(f"view {o2.view} via find {h['name']}", o2)
        elif got or gone or o2.used != o.used:
            self.dead.pop((o.view, k), None)
            self.progress(f"pick {h['name']} ({o.view})", o2)
        else:
            self.dead[(o.view, k)] += 1
            self.tried[(o.view, k)] = self.epoch
        return o2

    # ---------------------------------------------------------------- inventory paging
    # The bar shows INV_SLOTS items; with more, the game's own left/right arrows (gamepanel b_left / b_right) page it.
    # Their place is not in the engine state, so it is found by trying: click a candidate point, then select slot 0
    # and read which item the engine says got selected (= the first item shown). Ep3 2026-12-11 ended at 20 % with
    # the fishing line and hook in slots 8-9, never usable.
    ARROW_CANDS = ((1118, 966), (1135, 966), (1100, 966), (1152, 966), (1170, 966))

    def _learn_inv_paging(self, o):
        """Find the bar's arrows and offset while in a plain scene, as soon as the bar overflows. Finding them clicks
        candidate points and slots, which closes an item close-up (Ep3 rod test 12-13: the arrows were looked for
        only inside the rod close-up, the search closed it and the fishing line never reached the rod)."""
        try:
            n = len(o.inv_order)
            order = tuple(o.inv_order)
            if order != getattr(self, "_bar_order", None):
                if len(order) != len(getattr(self, "_bar_order", ())):
                    # Paging can be clipped at either end. A step measured
                    # with fewer items may no longer correspond to one click.
                    self.inv_arrow = None
                self._bar_order = order
                # Picking up a new object can auto-scroll even without an arrow gesture.
                self.inv_off = 0 if n <= INV_SLOTS else None
            # Slot probes may close a zoomed room before record() can capture it.
            if n <= INV_SLOTS or o.mg or o.sel or len(o.stack)>1 or o.view in set(self.item_views.values()):
                return o
            if self.inv_arrow is not None and self.inv_off is not None:
                return o
            if getattr(self, "_inv_learn_fail", None) == (n, self.epoch):
                return o
            slot = self._show(o, n - 1)
            if slot is None or self.inv_arrow is None:
                self._inv_learn_fail = (n, self.epoch)
            else:
                self._show(o, 0)                     # leave it on the first page, offset known
            self.emit("inv_learn", n=n, arrow=self.inv_arrow, off=self.inv_off)
            o2 = self.observe()
            return self.back_to(o2, o.view) if o2.view != o.view else o2
        except Blocked:
            return o

    def _first_shown(self, o):
        """Index of the item shown in slot 0 (select a slot that selects, read, deselect; verified), or None."""
        if o.sel:
            o = self._drop_sel(o)
            if o.sel:
                return None
        for j in range(min(INV_SLOTS, len(o.inv_order))):
            self.lab.slot_click(j)
            o2 = self.settle(o, max_s=1.5)
            if o2.view != o.view:                         # an inspect/combine item: back out, try the next slot
                o = self.back_to(o2, o.view)
                continue
            if o2.sel and o2.sel in o2.inv_order:
                off = o2.inv_order.index(o2.sel) - j
                self.lab.slot_click(j)
                o3 = self.settle(o2, max_s=1.2)
                if o3.sel:
                    o3 = self._drop_sel(o3, anchored=off)
                return off if not o3.sel and o3.view == o.view else None
        return None

    def _page(self, right):
        r, l = self.inv_arrow
        self.lab.click(*(r if right else l))
        self.lab.wait(0.3)
        self.inv_off = (self.inv_off or 0) + (self.inv_step if right else -self.inv_step)

    def _show(self, o, i):
        """Page the bar so item i is visible; returns its slot, or None."""
        n = len(o.inv_order)
        if n <= INV_SLOTS:
            self.inv_off = 0
            return i
        if self.inv_off is not None and self.inv_off <= i < self.inv_off + INV_SLOTS:
            return i - self.inv_off
        if self.inv_arrow is None:
            if getattr(self, "_inv_arrow_fail", None) == (n, self.epoch):
                return None
            off0 = self._first_shown(o)
            if off0 is None:
                self._inv_arrow_fail = (n, self.epoch)
                return None
            sig0 = (tuple(sorted(o.inv.items())), o.used, o.view)
            # At the right limit the forward button is absent. Test from
            # the opposite side and infer direction from the measured offset.
            self.inv_off = off0
            probe_left = off0 > 0 and (off0 + INV_SLOTS >= n or i < off0)
            for x, y in self.ARROW_CANDS:
                c = (REF_W-x if probe_left else x, y)
                try:
                    self.lab.click(*c)
                except Blocked:
                    continue
                o1 = self.settle(o, max_s=1.2)
                if (tuple(sorted(o1.inv.items())), o1.used, o1.view) != sig0 or o1.sel:
                    if o1.view != o.view:
                        self.back_to(o1, o.view)
                    elif o1.sel:
                        self._drop_sel(o1)
                    break                                 # the click did something else: stop guessing here
                off = self._first_shown(o1)
                if off is not None and 0 <= off <= n-INV_SLOTS and off != off0:
                    right = c if off > off0 else (REF_W - c[0], c[1])
                    self.inv_arrow, self.inv_step, self.inv_off = (right, (REF_W - right[0], right[1])), abs(off - off0), off
                    self.emit("inv_arrow", right=right, step=self.inv_step)
                    self.say(f"  inventory arrows found at {right} (page step {self.inv_step})")
                    break
                if off is not None:
                    off0 = off
            if self.inv_arrow is None:
                self._inv_arrow_fail = (n, self.epoch)
                self.emit("inv_arrow_missing", n=n)
                return None
        if self.inv_off is None:
            self.inv_off = self._first_shown(self.observe())
            if self.inv_off is None:
                return None
        closeup = o.view in set(self.item_views.values())
        for _ in range(3):
            for _ in range(n):
                if self.inv_off <= i < self.inv_off + INV_SLOTS:
                    break
                self._page(i >= self.inv_off + INV_SLOTS)
            if (closeup or o.sel) and self.inv_off <= i < self.inv_off + INV_SLOTS:
                # Checking by clicking slots closes a popup or deselects the item being carried.
                return i - self.inv_off
            off = self._first_shown(self.observe())
            if off is None:
                self.inv_off = None
                return None
            self.inv_off = off
            if off <= i < off + INV_SLOTS:
                return i - off
        return None

    def _drop_sel(self, o, anchored=None):
        """Deselect the held item: click its slot (paging if needed); last resort a right click."""
        if not o.sel or o.sel not in o.inv_order:
            return o
        n = len(o.inv_order)
        if n <= INV_SLOTS:
            self.inv_off = 0
        if anchored is not None:
            self.inv_off = anchored
        k = o.inv_order.index(o.sel)
        if self.inv_off is not None and n > INV_SLOTS and self.inv_arrow and not (self.inv_off <= k < self.inv_off + INV_SLOTS):
            for _ in range(n):
                if self.inv_off <= k < self.inv_off + INV_SLOTS:
                    break
                self._page(k >= self.inv_off + INV_SLOTS)
        if self.inv_off is not None and self.inv_off <= k < self.inv_off + INV_SLOTS:
            slot = k - self.inv_off
            self.lab.slot_click(slot)
            o2 = self.settle(o, max_s=1.5)
            if not o2.sel:
                return o2
            if o2.sel != o.sel and o2.sel in o2.inv_order and anchored is None:   # stale offset: re-anchor once
                return self._drop_sel(o2, anchored=o2.inv_order.index(o2.sel) - slot)
            o = o2
        try:
            self.lab.call("down", {"button": "right"})
            time.sleep(0.08)
            self.lab.call("up", {"button": "right"})
        except Exception:  # noqa: BLE001
            pass
        return self.settle(o, max_s=1.5)

    def select_item(self, o, item):
        """Click the inventory slot of `item`. Returns ('selected', obs) | ('view', obs) | ('fail', obs)."""
        how, o2 = self._select_item(o, item)
        # Ep3 12-13: in an item close-up (rod) the held item (line, slot 8) needed a page turn, which closed the
        # close-up, so the drop landed nowhere every round. Keep the item in hand, page back to the close-up's own
        # item and click its slot: that reopens the close-up with the item held (or combines the two directly).
        opener = next((k for k, v in self.item_views.items() if v == o.view and k != item), None)
        if how == "selected" and o2.view != o.view and opener and opener in o2.inv_order and o2.sel == item:
            k = o2.inv_order.index(opener)
            slot = self._show(o2, k) if len(o2.inv_order) > INV_SLOTS else k
            if slot is not None:
                self.lab.slot_click(slot)
                o3 = self.settle(o2, max_s=2.5)
                self.emit("item_view_reopen", view=o.view, opener=opener, item=item, now=o3.view, sel=o3.sel,
                          used=o3.used)
                if o3.view == o.view and o3.sel == item:
                    return "selected", o3
                if o3.used > o2.used or o3.inv != o2.inv:
                    return "combined", o3
                # Reopening the detail may clear the selection. The page is
                # now known, so try the slot once without a recursive reopen.
                if o3.view == o.view and not o3.sel and item in o3.inv:
                    how, retry = self._select_item(o3, item)
                    self.emit("item_view_reselect", view=o.view, item=item, now=retry.view, sel=retry.sel)
                    if retry.used > o3.used or retry.inv != o3.inv:
                        return "combined", retry
                    if retry.view == o.view and how == "selected" and retry.sel == item:
                        return "selected", retry
                    return "fail", retry
                return "fail", o3
        return how, o2

    def _select_item(self, o, item):
        if o.sel == item:
            return "selected", o
        i = o.inv_order.index(item)
        big = len(o.inv_order) > INV_SLOTS
        if not big:
            self.inv_off = 0
        if o.sel:
            o = self._drop_sel(o)
        slot = self._show(o, i) if big else i
        if slot is None:
            return "fail", o
        self.lab.slot_click(slot)
        o2 = self.settle(o, max_s=2.5)
        if big and o2.sel and o2.sel != item and o2.sel in o2.inv_order:
            self.inv_off = o2.inv_order.index(o2.sel) - slot      # the bar was paged elsewhere: re-anchor, retry
            o2 = self._drop_sel(o2)
            slot = self._show(o2, i)
            if slot is None:
                return "fail", o2
            self.lab.slot_click(slot)
            o2 = self.settle(o2, max_s=2.5)
        if o2.sel == item:
            return "selected", o2
        if o2.view != o.view:
            # a slot click does not page the bar: keep the offset unless the inventory changed. Re-reading it clicks
            # slots and right-clicks, which closes an item close-up (live probe 12-13: rod close-up, one arrow click
            # showed the line and kept the close-up open; the re-read closed it every time)
            if big and o2.inv_order != o.inv_order:
                self.inv_off = None
            self.item_views[item] = o2.view
            return "view", o2
        return "fail", o2

    def deselect(self, o):
        if o.sel and o.sel in o.inv_order:
            if len(o.inv_order) <= INV_SLOTS:
                self.inv_off = 0
                self.lab.slot_click(o.inv_order.index(o.sel))
                return self.settle(o, max_s=1.5)
            return self._drop_sel(o)
        return o

    @staticmethod
    def inventory_gain(before, after):
        return any(count > before.inv.get(name, (0, 0))[0]
                   for name, (count, _) in after.inv.items())

    def act_use(self, o, h, item=None):
        item = item or h["name"]
        k = key_of(h)
        # Selecting or using an item may open an already explored detail view.
        # Mark the attempt before acting. Real progress advances the epoch and
        # automatically reopens it, including for multi-use items.
        self.tried[(o.view, k)] = self.epoch
        how, o1 = self.select_item(o, item)
        if how == "combined":
            self.progress(f"use {item} on {h['name']} ({o.view}, combined via its slot)", o1)
            return o1
        if how != "selected":
            self.emit("use_select_fail", view=o.view, item=item, how=how, now=o1.view)
            self.tried[(o.view, k)] = self.epoch
            if how == "view":
                return self.back_to(o1, o.view)
            return o1
        pt = self.click_hot(h)
        self.lab.wait(0.25)
        o2 = self.settle(o1, max_s=4.5, min_s=2.2)
        o2 = self.dismiss_card(o1, o2)
        # 12-13 Ep3: a drop into an item close-up that closed the close-up (back to its parent) was logged as a use
        # every round, while the line stayed in the inventory. A view change counts only when it goes FORWARD
        # (not back up the stack); the spot vanishing counts only while still in the same view.
        fwd = o2.view != o.view and o2.view not in o.stack[1:]
        gained = self.inventory_gain(o, o2)
        ok = (o2.used > o.used or item not in o2.inv or gained or fwd
              or (o2.view == o.view and k not in {key_of(x) for x in o2.hot}))
        self.emit("use", view=o.view, hot=k, item=item, ok=ok, used=o2.used, pct=o2.pct, now=o2.view,
                  pt=list(pt) if pt else None, rect=h.get("rect") or h.get("box") or h.get("bbox"),
                  synthetic=h.get("synthetic", False), triangle=h.get("triangle"), gained=gained)
        if not ok:                                 # one look at a failed drop: where it went, what the screen shows
            try:
                import cv2 as _cv
                # one picture per item and spot: repeats of early refusals used up the old cap of 12, so a later
                # item's first refusal (and the game's remark about it) was never seen (Ep4 142707)
                # an ordinary spot gets a new picture after each used item: the remark can change with the world
                # (Ep4 154601: only the refusal before the rope was cut had a picture, not the later ones)
                shown = self.__dict__.setdefault("_use_fail_seen", set())
                key_ = (o.view, k, item, None if h.get("synthetic") else o.used)
                new_, n_ = key_ not in shown, len(shown) + 1
                if new_ and n_ <= 60:
                    shown.add(key_)
                    im_ = _cv.imread(self.lab.observe(settle=False)["image_path"])
                    if im_ is not None and pt:
                        _cv.circle(im_, (int(pt[0]), int(pt[1])), 14, (0, 0, 255), 3)
                        _cv.imwrite(str(self.run_dir / f"use_fail_{n_:02d}_{item}.png"), im_)
                    if pt:                         # everything the engine finds under the drop point, top first
                        self.emit("use_refused", view=o.view, hot=k, item=item, shot=n_, used=o.used, under=[
                            [str(a.get("type")), str(a.get("name")), bool(a.get("active", True))]
                            for a in self.lab.pick(*pt).get("hits", [])][:8])
            except Exception:  # noqa: BLE001
                pass
        if not ok and o2.view == o.view:
            r_ = self._use_spread(o, o2, h, item)
            if r_ is not None:
                ok, o2 = True, r_
        if ok and not h.get("synthetic"):
            o2 = self._finish_use(o, o2, k, item)
        if ok:
            self.progress(f"use {item} on {h['name']} ({o.view})", o2)
            if (fwd and not gained and o2.inv == o.inv and o2.used == o.used
                    and self.tried.get((o.view, k)) == self.epoch):
                # A repeated close-up alone is not a successful drop. Bound
                # it across unrelated discoveries just like a rejected use.
                self.use_fail[self._use_key(o.view, k, o.inv, o.used, [key_of(x) for x in o.hot])] += 1
        else:
            self.tried[(o.view, k)] = self.epoch
            self.use_fail[self._use_key(o.view, k, o.inv, o.used, [key_of(x) for x in o.hot])] += 1
        if o2.sel:
            o2 = self.deselect(o2)
        if ok and item not in o2.inv and not h.get("synthetic"):
            o2 = self._open_spot(o2, k, item)
        return o2

    def _finish_use(self, before, o, k, item, polls=6):
        """An accepted drop can play out over seconds: the score moves first, then the item leaves the inventory, then a
        card shows what came out of it (Ep4 151859: the apple was still listed after the use, the agent saved and pressed
        Back with the reward card on screen, and the spot stayed open for good). Wait in the view until nothing moves any
        more and click a reward card away. The item and its spot can both be unlisted for a moment while the card is up
        (Ep4 153247), so their absence in one look does not end the wait. Bounded; returns the newest observation."""
        def pending(w):
            return item in w.inv or k in {key_of(x) for x in w.hot}

        if o.used <= before.used or o.view != before.view:
            return o
        first = {"item": item in o.inv, "spot": k in {key_of(x) for x in o.hot}, "last": o.last}
        cards, n = 0, 0
        for n in range(1, polls + 1):
            self.lab.wait(1.5, floor=0.6)
            new = self.settle(o, max_s=2.5, min_s=0.5)
            gained = self.inventory_gain(before, new)
            quiet = new.sig() == o.sig()
            o = new
            if o.view != before.view:
                break
            if o.last not in (before.last, item) and not gained and cards < 2:
                self.lab.click(*CARD_CENTER)
                self.stats["cards"] += 1
                cards += 1
            elif quiet and (gained or not pending(o)):
                break
        self.emit("use_finish", view=before.view, hot=k, item=item, polls=n, cards=cards, now=o.view, last=o.last,
                  inv=o.inv_order, used=o.used, spot_open=k in {key_of(x) for x in o.hot}, first=first)
        if cards or pending(o):
            self.capture_clues(o, view=f"{o.view}#used:{item}")
        return o

    def _open_spot(self, o, k, item):
        """A drop spot normally disappears once it has taken its item. One that stays open after the item is gone may
        have a second step (Ep4 142707: the cauldron took the apple, its spot stayed listed for the rest of the run, and
        the item it gave back was refused elsewhere). Once per spot: wait for late scripts, click the spot with an empty
        hand, then offer it each held item. Returns the newest observation."""
        def spot(w):
            return next((x for x in w.hot if key_of(x) == k), None) if w.view == view else None

        view = o.view
        done = self.__dict__.setdefault("_open_spots", set())
        if (view, k) in done or spot(o) is None:
            return o
        self.lab.wait(2.0)
        o = self.settle(o, max_s=4.0, min_s=1.5)
        if spot(o) is None or o.sel:
            return o
        done.add((view, k))
        self.emit("open_spot", view=view, hot=k, item=item, inv=o.inv_order, used=o.used, last=o.last)
        self.capture_clues(o, view=f"{view}#after:{item}")
        self.click_hot(spot(o))
        self.lab.wait(0.25)
        o2 = self.settle(o, max_s=4.0, min_s=1.5)
        o2 = self.dismiss_card(o, o2)
        changed = o2.sig() != o.sig()
        self.emit("open_spot_click", view=view, hot=k, changed=changed, now=o2.view, inv=o2.inv_order, used=o2.used)
        if changed:
            self.progress(f"click open spot {k} ({view})", o2)
        for held in list(o2.inv_order):
            h = spot(o2)
            if h is None:
                break
            if held in o2.inv:
                o2 = self.act_use(o2, h, item=held)
        self.emit("open_spot_end", view=view, hot=k, open=spot(o2) is not None, now=o2.view, inv=o2.inv_order,
                  used=o2.used)
        return o2

    def _use_spread(self, o, o2, h, item, max_tries=24):
        """A drop spot that covers most of the screen (Ep1 pipe board 12-14: the valve's spot spanned the whole board, its
        centre sat on a pipe, the empty socket was elsewhere): the engine's own picking shows the separate objects under
        it; the item is dropped once on each until the game takes it. Returns the new observation, or None."""
        try:
            x0, y0, x1, y1 = h["bbox"]
        except Exception:  # noqa: BLE001
            return None
        x0, y0, x1, y1 = max(x0, 4), max(y0, 4), min(x1, 1532), min(y1, 1020)
        k = key_of(h)
        if (x1 - x0) * (y1 - y0) < 0.15 * 1536 * 1024:
            if h.get("synthetic"):
                return None
            pts = [(x, y, "") for x, y in self._spot_points(h)]
            self.emit("use_spread", view=o.view, hot=k, item=item, n=len(pts), small=True,
                      pts=[[round(x, 1), round(y, 1)] for x, y, _ in pts])
            return self._drop_on(o, o2, k, item, pts)
        seen, pts = set(), []
        for fy in np.linspace(0.06, 0.94, 8):
            for fx in np.linspace(0.04, 0.96, 14):
                x, y = x0 + (x1 - x0) * fx, y0 + (y1 - y0) * fy
                try:
                    hits = self.lab.pick(x, y).get("hits", [])
                except Exception:  # noqa: BLE001
                    return None
                # the spot must be live here; the objects under it count even when the engine calls them inactive
                # (the pipe board's sockets t_metka1..N all are)
                if not any(a["name"] == h["name"] and a.get("active", True) for a in hits):
                    continue
                sub = next((a for a in hits if a["name"] != h["name"] and not a["name"].endswith(h["name"])
                            and a.get("visible", True)), None)
                if sub and sub["name"] not in seen:
                    seen.add(sub["name"])
                    cx, cy = sub.get("center") or (x, y)
                    if not (x0 <= cx <= x1 and y0 <= cy <= y1):
                        cx, cy = x, y
                    pts.append((cx, cy, sub["name"]))
        first = self.point_for(h)
        pts = [p for p in pts if abs(p[0] - first[0]) + abs(p[1] - first[1]) > 30][:max_tries]
        self.emit("use_spread", view=o.view, hot=k, item=item, n=len(pts))
        return self._drop_on(o, o2, k, item, pts)

    def _spot_points(self, h, n=4, gap=40):
        """Up to n points of an ordinary drop spot, far from the point already used and from each other, where the
        engine's own picking returns this spot first. The spot's centre can sit on a part the game does not accept."""
        x0, y0, x1, y1 = h["bbox"]
        taken, free = [self.point_for(h)], []
        for fy in np.linspace(0.1, 0.9, 6):
            for fx in np.linspace(0.1, 0.9, 6):
                x, y = float(x0 + (x1 - x0) * fx), float(y0 + (y1 - y0) * fy)
                if not (4 <= x <= 1532 and 4 <= y <= 1020):
                    continue
                try:
                    hits = self.lab.pick(x, y).get("hits", [])
                except Exception:  # noqa: BLE001
                    return []
                names = [a["name"] for a in hits if a.get("active", True) and a.get("type") not in SKIP_TYPES]
                if names and names[0] == h["name"]:
                    free.append((x, y))
        out = []
        while free and len(out) < n:
            d, p = max((min((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 for q in taken), p) for p in free)
            if d < gap * gap:
                break
            out.append(p)
            taken.append(p)
            free.remove(p)
        return out

    def _drop_on(self, o, o2, k, item, pts):
        """Drop the held item on each point until the game takes it. Returns the new observation, or None."""
        cur = o2
        for x, y, sub in pts:
            if cur.view != o.view:
                return None
            if cur.sel != item:
                how, cur = self.select_item(cur, item)
                if how != "selected":
                    return None
            self.lab.move(x, y)
            time.sleep(0.15)
            self.lab.click(x, y)
            self.lab.wait(0.25)
            nxt = self.settle(cur, max_s=3.5, min_s=1.5)
            nxt = self.dismiss_card(cur, nxt)
            fwd = nxt.view != o.view and nxt.view not in o.stack[1:]
            if nxt.used > o.used or item not in nxt.inv or self.inventory_gain(o, nxt) or fwd:
                self.emit("use", view=o.view, hot=k, item=item, ok=True, used=nxt.used, pct=nxt.pct, now=nxt.view,
                          pt=[round(x, 1), round(y, 1)], sub=sub)
                return nxt
            cur = nxt
        return None

    def set_edge(self, frm, k, to):
        """Record where a hotspot leads. A transition can land late: the game took an earlier click that looked
        dead, and the NEXT click got the credit (Ep3 s13a 2026-12-13: a portal 'failed', then region e3b1r1 was
        recorded as leading to e3back_2, which cut the only route to the colour lock). So a click that failed in this
        view seconds ago gets the arrival first, and a known edge changes only when the new target is seen twice."""
        lf = getattr(self, "_last_fail", None)
        if lf and lf[0] == frm and lf[1] != k and time.time() - lf[2] < 8.0:
            self._last_fail = None
            if (frm, lf[1]) not in self.edges:
                self.edges[(frm, lf[1])] = to
            if self.edges.get((frm, k)) not in (None, to):
                self.emit("edge_keep", frm=frm, hot=k, kept=self.edges[(frm, k)], late=lf[1], to=to)
                return
        old = self.edges.get((frm, k))
        if old is not None and old != to:
            alt = self._edge_alt.get((frm, k))
            if alt != to:
                self._edge_alt[(frm, k)] = to
                self.emit("edge_conflict", frm=frm, hot=k, old=old, new=to)
                return
            self._edge_alt.pop((frm, k), None)
        self.edges[(frm, k)] = to

    def act_mouse(self, o, h):
        k = key_of(h)
        if h.get("inspection"):
            x,y = h["center"]
            hits = self.lab.pick(x,y).get("hits", [])
            if not any(v.get("type")=="lupa" and v.get("name")==h["name"] for v in hits):
                return o
            self.lab.move(x,y)
            time.sleep(.12)
            self.lab.click(x,y)
            time.sleep(.33)
            self.capture_clues(o, view=f"{o.view}#inspection:{h['name']}")
            self.emit("inspection",view=o.view,hot=k,point=[x,y])
        else:
            self.click_hot(h)
        self.lab.wait(0.2)
        o2 = self.settle(o, max_s=3.5, min_s=1.2)
        o2 = self.dismiss_card(o, o2)
        if h.get("type") == "lupa" and o2.view == o.view:      # lupa zoom = a popup inside the same view: the
            self.capture_clues(o2, view=f"{o.view}#lupa:{h['name']}")   # screen now shows the zoomed detail
            cm = self.clue_memory()
            if cm:                                               # where the game put a remark = a spot worth zooming into
                cm.d.setdefault("spots", {})[f"{o.view}#lupa:{h['name']}"] = [int(v) for v in h["bbox"]]
        elif h.get("type") == "mouse" and o2.view == o.view:
            # 12-14 (Ep2 dirty newspaper e2b1schetsmall): a "mouse" spot can show a detail in place (a newspaper with
            # the score 52:86 that a lock needs); only lupa zooms were read, so the number never reached clue memory
            self.capture_clues(o2, view=f"{o.view}#mouse:{h['name']}")
            o2 = self._close_note(o, o2, k)
        self.tried[(o.view, k)] = self.epoch
        changed = o2.sig()[:5] != o.sig()[:5] or {key_of(x) for x in o2.hot} != {key_of(x) for x in o.hot}
        self.emit("mouse", view=o.view, hot=k, changed=changed, now=o2.view)
        if o2.view != o.view:
            self.set_edge(o.view, k, o2.view)
        if changed and (o2.used != o.used or o2.inv != o.inv or
                        any(x["type"] in ("find", "sfind", "push", "spush", "region", "portal") and key_of(x) not in
                            {key_of(y) for y in o.hot} for x in o2.hot)):
            self.progress(f"interact {h['name']} ({o.view})", o2)
        return o2

    def act_ask(self, o, h):
        """Click a drop spot with an empty hand, keep the picture of the game's answer, and give an item it had refused
        another try: a game can wait until the player has looked at the thing itself."""
        k, held = key_of(h), self.holds(o, h["name"])
        self.asked.add((o.view, k, held))
        self.click_hot(h)
        self.lab.wait(0.2)
        o2 = self.settle(o, max_s=3.5, min_s=1.2)
        o2 = self.dismiss_card(o, o2)
        if o2.view == o.view:
            self.capture_clues(o2, view=f"{o.view}#ask:{h['name']}")
        changed = (o2.sig()[:5] != o.sig()[:5]
                   or {key_of(x) for x in o2.hot} != {key_of(x) for x in o.hot})
        self.emit("ask", view=o.view, hot=k, held=held, changed=changed, now=o2.view)
        if held:
            self.tried.pop((o.view, k), None)
            for q in [q for q in self.use_fail if q[:2] == (o.view, k)]:
                del self.use_fail[q]
        if changed:
            self.progress(f"click drop spot {h['name']} ({o.view})", o2)
        return o2

    def _close_note(self, o, o2, k):
        """A note enlarged over its own view swallows the next click (Ep4 143833: that click was meant for the second
        paper on the table, only closed the first one, and the second was marked as read without ever being opened).
        Put the note away before going on. A note = its own spot k is still listed and only new 'mouse' spots came up;
        an opened door replaces its spot instead, and is left open. The first reading of a note also makes the view's
        drop spots worth another try, since games can wait for a hint to be read."""
        before, now = {key_of(x) for x in o.hot}, {key_of(x) for x in o2.hot}
        fresh = [x for x in o2.hot if key_of(x) not in before]
        if (k not in now or not fresh or any(x["type"] != "mouse" for x in fresh)
                or o2.inv != o.inv or o2.used != o.used):
            return o2
        self.click_hot(fresh[0])
        self.lab.wait(0.2)
        o3 = self.settle(o2, max_s=3.5, min_s=1.2)
        closed = o3.view == o.view and key_of(fresh[0]) not in {key_of(x) for x in o3.hot}
        read = self.__dict__.setdefault("_notes_read", set())
        first = (o.view, k) not in read
        if first:
            read.add((o.view, k))
            for x in o.hot:
                if x["type"] in ("push", "spush"):
                    self.tried.pop((o.view, key_of(x)), None)
            for key in [q for q in self.use_fail if q[0] == o.view]:
                del self.use_fail[key]
        self.emit("note_read", view=o.view, hot=k, overlay=key_of(fresh[0]), closed=closed, first=first)
        return o3

    def act_enter(self, o, h):
        k = key_of(h)
        self.click_hot(h)
        self.lab.wait(0.2)
        o2 = self.settle(o, max_s=4.0)
        if o2.view != o.view:
            new = o2.view not in self.views
            self.last_entry = (o.view, o2.view, dict(h))
            self.set_edge(o.view, k, o2.view)
            self.emit("nav", frm=o.view, hot=k, to=o2.view, new=new, depth=len(o2.stack), mg=o2.mg)
            if new:
                self.progress(f"new view {o2.view} via {h['name']}", o2)
        else:
            # two strikes: the first miss is often a click during an animation (e.g. a region that a script
            # opens with Time=1.5 after an item use)
            self.dead[(o.view, k)] += 1
            if self.dead[(o.view, k)] >= 2:
                self.tried[(o.view, k)] = self.epoch
                self.dead[(o.view, k)] = 0
            self.emit("nav_fail", frm=o.view, hot=k)
            self._last_fail = (o.view, k, time.time())
            o2 = self.dismiss_card(o, o2)
            self.lab.wait(0.6)
        return o2

    def go_back(self, o):
        self.lab.back()
        self.lab.wait(0.2)
        o2 = self.settle(o, max_s=3.5)
        if o2.view == o.view:
            # an animation (door opening, delayed script) can swallow the press: wait it out and press once more
            self.lab.wait(1.0)
            self.lab.back()
            o2 = self.settle(o, max_s=3.5)
        if o2.view == o.view:
            # some close-ups have no active back arrow: try an exit portal of the view
            for h in o.keys("portal"):
                self.click_hot(h)
                o2 = self.settle(o, max_s=3.5)
                if o2.view != o.view:
                    self.set_edge(o.view, key_of(h), o2.view)
                    break
        self.emit("back", frm=o.view, to=o2.view)
        return o2

    def back_to(self, o, view, tries=4):
        while o.view != view and tries > 0 and len(o.stack) > 1:
            o = self.go_back(o)
            tries -= 1
        return o

    def step_nav(self, o, act):
        if act[0] == "back":
            return self.go_back(o)
        k = act[1]
        h = next((x for x in o.hot if key_of(x) == k), None)
        if h is None:
            # the edge's hotspot is gone now: forget it, replan
            self.edges.pop((o.view, k), None)
            return o
        want = self.edges.get((o.view, k))
        if h["type"] == "mouse":
            return self.act_mouse(o, h)
        o2 = self.act_enter(o, h)
        if o2.view != want and o2.view == o.view:
            self.edges.pop((o.view, k), None)
        return o2

    # ================================================================== fallbacks when nothing is pending
    def stuck_actions(self, o):
        """Exhaustive but bounded tries once nothing in the graph is pending: open item views (combine), then lupa."""
        for item in o.inv_order:
            if self.item_tried.get(item) != self.epoch and not o.mg:
                return ("item_view", item)
        return None

    def can_enter_detail(self, view, key, dest):
        if self.tried.get((view, key)) == self.epoch:
            return False
        return (dest is None or self.ready_placement(dest)
                or (not self.views.get(dest, {}).get("mg") and self.pending(dest) is not None))

    def board_region(self, o):
        """Visit a nested detail as navigation, outside the solver's win checks."""
        if not o.mg:
            return None
        for h in o.keys("region"):
            edge = (o.view, key_of(h))
            dest = self.edges.get(edge)
            if dest not in o.stack and self.can_enter_detail(o.view, edge[1], dest):
                return h
        return None

    def board_look(self, o):
        """The next look-at zone of a board that was never clicked. Ordinary views offer theirs through local_actions,
        boards went straight to the solvers (Ep4 145210: a drawing beside a board was never looked at)."""
        if not o.mg or getattr(self, "focus_view", None):
            return None
        return next((h for h in o.keys("lupa") if self.lupa_ok(o.view, h)), None)

    def act_board_look(self, o, h):
        """Look once. After the last zone of this board, real drop spots that refused a held item get another try:
        a game can wait until the player has seen why the item is needed."""
        view = o.view
        self.lupa_done.add(self.inspection_key(view, h))
        o2 = self.act_mouse(o, h)
        self.lab.wait(2.0)                       # let the remark go before a solver reads the board
        if o2.view == view and self.board_look(o2) is None:
            self.reopen_refused(view)
        return o2

    def reopen_refused(self, why):
        """Forget refusals of held items on real (non-synthetic) drop spots, so each is tried again."""
        spots = set()
        for key in list(self.use_fail):
            h = self.views.get(key[0], {}).get("hot", {}).get(key[1])
            if h and not h.get("synthetic") and h["name"] in (self._inv_cache or {}):
                spots.add(key[:2])
                del self.use_fail[key]
        for s in spots:
            self.tried.pop(s, None)
        self.emit("reopen_refused", why=why, spots=sorted(map(list, spots)))
        return spots

    def inventory_before_board(self, o, goal):
        """Check untried combinations before returning to a parked puzzle."""
        if (getattr(self, "focus_view", None) or self.ready_placement(goal)
                or not self.views.get(goal, {}).get("mg")
                or not self.mg_state.get(goal, {}).get("tries")):
            return None
        return self.stuck_actions(o)

    def act_item_view(self, o, item):
        self.item_tried[item] = self.epoch
        how, o2 = self.select_item(o, item)
        self.emit("item_view", item=item, how=how, view=o2.view)
        if how == "selected":
            return self.deselect(o2)
        if how == "view":
            new = o2.view not in self.views
            self.views.setdefault(o2.view, {"hot": {}, "seen_epoch": -1, "parent": o.view, "visits": 0,
                                            "mg": o2.mg, "depth": len(o2.stack)})
            if new:
                self.progress(f"item view {o2.view} of {item}", o2)
        return o2

    # ================================================================== main loop
    def done(self, o):
        return o.pct >= 100

    def remaining(self):
        now = time.time()
        return min(self.t0+self.budget_s, self.last_progress+self.stall_s)-now

    def run(self):
        o = self.settle(max_s=3.0)
        if getattr(self, "expected_episode", None) is not None:
            if self.episode != self.expected_episode or o.pct or o.used:
                raise RuntimeError(f"Expected fresh episode {self.expected_episode}, got {self.episode} at {o.pct}%")
            if not self.clue_memory():
                raise RuntimeError("Vision model unavailable at episode start")
        self.say(f"start: ep {self.episode} view {o.view} {o.pct}% used {o.used}")
        self.emit("start", **o.brief())
        start_pct = o.pct
        while True:
            el = time.time() - self.t0
            if el > self.budget_s:
                why = "time budget"
                break
            if time.time() - self.last_progress > self.stall_s:
                why = f"no progress for {self.stall_s:.0f}s"
                break
            if self.done(o):
                why = "100%"
                break
            o = self._learn_inv_paging(o)
            fv = getattr(self, "focus_view", None)
            if fv and (self.mg_state.get(fv) or {}).get("status") == "solved":
                why = f"focus board {fv} solved"
                break
            if getattr(self, "stop_on_gain", False) and o.pct > start_pct:
                why = f"score rose {start_pct}% -> {o.pct}%"
                break
            if getattr(self, "_ck_due", False) and not o.mg:
                # an item use often finishes by a delayed script (Time=...): a checkpoint taken mid-way restores a
                # world without its result (Ep2 9%: the cut scissors never reached the inventory), so settle first;
                # done here, not inside the action, so the action's own follow-up still sees the fresh world
                self._ck_due = False
                self.lab.wait(1.5, floor=1.0)
                o = self.settle(max_s=6.0, min_s=1.5)
                self.save_point(f"auto_ep{self.episode:02d}_{o.pct:03d}", "progress", o)
            stop = self.run_dir.parent.parent / "STOP_EA"
            if stop.exists():
                why = "STOP_EA file"
                break
            self.record(o)
            self._inv_cache = o.inv
            self._used_cache = o.used
            try:
                if o.sel and getattr(self, "_desel_n", 0) < 3:
                    # 12-10: a selection deselect() cannot click off (item not in the visible slots) spun this loop
                    # at full CPU with the same stale observation until the stall timer (Ep3 s12f): re-read the
                    # world each time and, after 3 failed tries, carry on with the item still selected
                    o2 = self.deselect(o)
                    o = o2 if o2 is not o else self.settle(o, max_s=1.0)
                    self._desel_n = getattr(self, "_desel_n", 0) + 1 if o.sel else 0
                    if self._desel_n >= 3:
                        self.emit("deselect_stuck", sel=o.sel, inv=o.inv_order)
                    continue
                if not o.sel:
                    self._desel_n = 0
                if o.mg:
                    detail = self.board_region(o)
                    if detail is not None:
                        parent = o.view
                        o = self.act_enter(o, detail)
                        if o.view != parent:
                            self.tried[(parent, key_of(detail))] = self.epoch
                        continue
                    look = self.board_look(o)
                    if look is not None:
                        o = self.act_board_look(o, look)
                        continue
                    o = self.puzzles.handle(self, o) if self.puzzles else self.go_back(o)
                    continue
                acts = self.local_actions(o)
                if acts:
                    _, kind, h = acts[0]
                    t = time.perf_counter()
                    if kind == "lupa":
                        self.lupa_done.add(self.inspection_key(o.view, h))
                    o = {"find": self.act_find, "use": self.act_use, "mouse": self.act_mouse,
                         "enter": self.act_enter, "lupa": self.act_mouse, "ask": self.act_ask}[kind](o, h)
                    self.timing["act_" + kind] += time.perf_counter() - t
                    continue
                pl = self.plan(o)
                if pl:
                    act, goal = pl
                    first = self.inventory_before_board(o, goal)
                    if first:
                        o = self.act_item_view(o, first[1])
                        continue
                    t = time.perf_counter()
                    o2 = self.step_nav(o, act)
                    self.timing["navigate"] += time.perf_counter() - t
                    if o2.sig() == o.sig():
                        self.stats["nav_noop"] += 1
                        self.noop_goal[goal] += 1
                    else:
                        self.noop_goal[goal] = 0
                    if self.noop_goal[goal] >= 3:
                        # unreachable now: mark the goal seen for this epoch so the planner moves on
                        self.noop_goal[goal] = 0
                        if goal in self.views:
                            self.views[goal]["seen_epoch"] = self.epoch
                            for k, h in self.views[goal]["hot"].items():
                                self.tried[(goal, k)] = self.epoch
                    o = o2
                    continue
                fb = self.stuck_actions(o)
                if fb:
                    t = time.perf_counter()
                    if fb[0] == "item_view":
                        o = self.act_item_view(o, fb[1])
                    else:
                        o = self.act_mouse(o, fb[1])
                    self.timing["fallback"] += time.perf_counter() - t
                    continue
                if len(o.stack) > 1:
                    o = self.go_back(o)
                    if len(o.stack) > 1 and o.sig() == self.observe().sig():
                        pass
                    continue
                waiting = [v for v, m in self.mg_state.items()
                           if m.get("deferred") and not m.get("deep") and m.get("status") != "solved"]
                if waiting and time.time() - self.t0 < self.budget_s - 120:
                    # 12-10: boards whose slow (VLM) solvers were put off "until nothing else is left" must get them
                    # now: other_work() can stay true on items the fallbacks never try (Ep1 mg2 was never retried)
                    for v in waiting:
                        self.mg_state[v]["deep"] = True
                    self.epoch += 1
                    self.say(f"  nothing else left: slow solvers now for {waiting}")
                    continue
                if getattr(self, "_retry_rounds", 0) < 2 and time.time() - self.t0 < self.budget_s - 120:
                    # 12-10: one flaky gesture (a drop that did not land) used to end the episode: before giving up,
                    # clear the "tried at this epoch" marks and go round once more
                    self._retry_rounds = getattr(self, "_retry_rounds", 0) + 1
                    self.epoch += 1
                    self.say(f"  nothing left at this epoch: second look round {self._retry_rounds}")
                    continue
                why = "nothing left to try"
                try:                # 12-10 diagnosis: why does every view look done? (Ep2 s12f skipped the key's room)
                    inv = self._inv_cache or {}
                    self.emit("end_views", inv={k: list(v) for k, v in inv.items()}, views={
                        vw: {"pending": self.pending(vw), "seen": v.get("seen_epoch"), "mg": v.get("mg"),
                             "hot": {k: [h.get("type"), h.get("name"), self.tried.get((vw, k))]
                                     for k, h in v.get("hot", {}).items()},
                             "nbr": [d for _, d in self.neighbours(vw)]}
                        for vw, v in self.views.items()})
                except Exception as e:
                    self.emit("end_views_error", err=repr(e)[:200])
                break
            except Blocked as e:
                self.emit("blocked_click", err=str(e))
                self.stats["blocked"] += 1
                o = self.settle(max_s=1.0)
        o = self.settle(max_s=2.0)
        proof = None
        peak = max([start_pct] + [p for _, p, _ in self.pct_trace])
        if not o.view and o.pct == 0 and o.used == 0 and peak > 0 and ea_pak.episode_of(o.st) == self.episode:
            # Some final transitions unload the scene and reset counters before the result screen.
            import cv2
            import shutil
            try:
                self.lab.wait(2.0, floor=1.5)
                path = self.run_dir / f"result_{time.time_ns()}.png"
                shutil.copyfile(self.lab.observe(settle=True)["image_path"], path)
                message = completion_message(self.clue_memory().vlm, cv2.imread(str(path)))
                if message:
                    proof = {"headline": message, "image": str(path)}
                    why = "episode completion screen"
                    self.emit("completion_screen", raw_pct=o.pct, peak=peak, **proof)
            except Exception as exc:
                self.emit("completion_check_error", error=repr(exc)[:200])
        self.say(f"end: {why}; raw {o.pct}% (start {start_pct}%), used {o.used}, {time.time() - self.t0:.0f}s")
        self.emit("end", why=why, **o.brief())
        return dict(self.summary(o, why, start_pct), completion_screen=proof, peak_pct=max(peak, o.pct))

    def summary(self, o, why, start_pct):
        pending_push = sorted(set(o.tasks.get("push", [])))
        mg_open = sorted(n for n in o.tasks.get("find", []) if "mg" in n.lower() or "minigame" in n.lower())
        return {
            "episode": self.episode, "end_reason": why, "progress_pct": o.pct, "start_pct": start_pct,
            "used_predmets": o.used, "max_use_predmets": o.st["episode"].get("max_use_predmets"),
            "wall_s": round(time.time() - self.t0, 1), "views_known": len(self.views),
            "edges_known": len(self.edges), "gestures": self.lab.gestures, "lab_calls": self.lab.n_calls,
            "lab_call_s": round(self.lab.t_calls, 1), "stats": dict(self.stats),
            "timing_s": {k: round(v, 1) for k, v in self.timing.items()},
            "minigames": {v: {k: value for k, value in ms.items() if not k.startswith("_")}
                          for v, ms in self.mg_state.items()},
            "pending_push_tasks": pending_push, "open_mg_tasks": mg_open,
            "inventory_end": o.inv_order, "pct_trace": self.pct_trace,
        }
