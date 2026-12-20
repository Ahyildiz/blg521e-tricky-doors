"""Clue-bound minigame solver (BRIEF3): code / keypad entry, sequence press (targets in order), dials / rings / knobs
set to positions, tumbler counts — one general mechanism, no per-puzzle code.

1. Controls come from the engine board dump: visible clickable scene objects (with a pick triangle) of the minigame,
   minus exit / hint / skip / shop objects and the exit portals.
2. The board screenshot gets an index number drawn at every control; the vision model sees it together with the help
   text, the control names' object kinds, the run's clue memory (clues seen on OTHER screens, ea_clues) and up to two
   clue source images, and returns which clue matches this board and the clicks to make (indices in order, an index
   repeated = clicked again, e.g. a dial step).
3. Each candidate is clicked out and the ENGINE decides (view closed / item used / minigame task closed). Wrong
   candidates are fed back; budget 4 per visit. With no fitting clue the puzzle is parked and revisited when the clue
   memory grows (ea_agent.pending).
Answers are never taken from level scripts or XML.
"""
import re
import struct
import time

import cv2

from .ea_lab import Blocked
from .ea_puzzle import Puzzles, solver

CLUE_TYPES = {"code_entry", "sequence_press", "rings_dials", "mechanical_lock", "memory_sequence"}
CLUE_TEXT = re.compile(r"(?i)\b(order|code|digits?|numbers?|combination|correct (position|set|sequence|numbers)|"
                       r"hint|according|symbols?|characters|knobs?|dials?|arrows?|sequence|password|cipher|"
                       r"(right|correct) (buttons?|keys?|levers?|switches))\b")
BAD = re.compile(r"(?i)skip|propusk|hint|podskaz|shop|magazin|coin|money|exit|vyhod|nazad|back|puh|letaet|effekt")


def _xy(x):
    return tuple(x.get("screen") or x.get("center"))


def _kind(name):
    """Object kind from an engine name: prefix, episode tags and indices removed (e.g. s_e2b1mg2_ptica_03 -> ptica)."""
    n = re.sub(r"^(t?[fspa]|tm|tpo|po|o)_", "", name or "")
    toks = [t for t in re.split(r"[_\d]+", n) if t and not re.fullmatch(r"e\d*b\d*\w{0,3}|mg|b|t", t)]
    return "_".join(toks[:3]) or n


def dead_find(x, o):
    """A tf_ hit area that is a board control, not a pickup: no f_* item model behind it and its find task is
    not open (boards reuse find hotspots from templates as their click areas)."""
    t = x.get("triangle") or ""
    if not t.startswith("tf_") or (x.get("model") or "").lower().startswith("f_"):
        return False
    try:
        open_finds = {str(n).lower() for n in o.tasks.get("find", [])}
    except Exception:
        open_finds = set()
    return t[3:].lower() not in open_finds


def skip_triangle(x, o, extra=()):
    t = x.get("triangle") or ""
    if t.startswith(("tl_",) + tuple(extra)):
        return True
    return t.startswith("tf_") and not dead_find(x, o)


def controls(ag, o):
    objs = [x for x in ag.lab.board().get("objects", []) if x.get("triangle")
            and (x.get("visible") or not x.get("model")) and ("screen" in x or "center" in x)]
    portals = [ag.point_for(h) for h in o.keys("portal")]
    out = []
    for x in objs:
        nm = (x.get("model") or "") + " " + x["triangle"]
        if BAD.search(nm) or skip_triangle(x, o):  # find item (reward) / lupa remark
            continue
        p = _xy(x)
        if not (0 <= p[0] < 1536 and 0 <= p[1] < 1024):
            continue
        if any(abs(p[0] - q[0]) + abs(p[1] - q[1]) < 40 for q in portals):
            continue
        if any(abs(p[0] - _xy(y)[0]) + abs(p[1] - _xy(y)[1]) < 14 for y in out):
            continue                                  # piece + its overlay / pick triangle at the same point
        out.append(x)
    out.sort(key=lambda x: (round(_xy(x)[1] / 60), _xy(x)[0]))   # reading order: rows top-down, left-right
    return out[:36]


def annotate(img, ctrls):
    im = img.copy()
    for i, c in enumerate(ctrls):
        x, y = map(int, _xy(c))
        cv2.circle(im, (x, y), 17, (0, 0, 0), -1)
        cv2.circle(im, (x, y), 17, (0, 255, 255), 2)
        cv2.putText(im, str(i), (x - 9 if i < 10 else x - 14, y + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    return im


def _clue_images(cm, k=2):
    seen, out = set(), []
    for c in reversed(cm.d["clues"]):
        if c.get("kind") in ("order", "symbols", "colours", "positions", "count", "number") and c.get("image") \
                and c["image"] not in seen:
            seen.add(c["image"])
            im = cv2.imread(c["image"])
            if im is not None:
                out.append((c["view"], im))
        if len(out) >= k:
            break
    return out


PROMPT = (
    "Image 1 is a puzzle board of a point-and-click escape game; every clickable control carries a yellow index "
    "number. Help text of the puzzle: \"{help}\".\nControls (index: object kind from the game data): {ctrl}.\n"
    "The answer is NOT on this board: it comes from a CLUE seen on another screen of the same episode. Clue memory "
    "(what the player saw elsewhere):\n{clues}\n{imgs}"
    "Pick the clue that fits this board (same kind of objects, colours or symbols, same number of elements) and turn "
    "it into clicks on the controls: the indices to click IN ORDER; repeat an index to click it several times (a "
    "dial/knob/wheel advances one step per click; read the board's current state from image 1).\n{tried}"
    "JSON only: {{\"clue_index\": int (-1 if no clue fits), \"clicks\": [int], \"confidence\": number 0-1, "
    "\"why\": str}}")


# ------------------------------------------------------------------------------------- symbol-labelled code wheels
CODE_TYPES = {"code_entry", "rings_dials", "mechanical_lock"}
LABEL_PROMPT = (
    "Image 1 is a puzzle board of an escape game; every clickable control has a yellow index number. Help text: "
    "\"{help}\". For each index give the symbol, picture, colour or word shown next to / above / on that control as "
    "ONE generic English noun (e.g. hat, horse, bird, snake, key, star; not 'cowboy hat' or 'eagle'), '' if none. "
    "JSON only: {{\"labels\": {{\"0\": str, \"1\": str}}}}")
COUNT_PROMPT = (
    "Count every instance of each of these kinds of objects in this picture. Kinds: {kinds}. Look closely: small, "
    "distant, partly hidden and worn ones count too (e.g. hats on people's heads, birds in the sky or on a roof, an "
    "animal on a fence). The kind names come from small silhouettes and may be loose (a snake may be called scorpion "
    "or lizard, a bird eagle): count the closest kind of thing in the picture. "
    "For each kind FIRST list every instance with its place in the picture, THEN give n = the "
    "length of that list; if unsure, give other likely totals in alt. JSON only: {{\"counts\": {{\"<kind>\": "
    "{{\"where\": [str], \"n\": int, \"alt\": [int]}}}}}}")


def popup_crop(img):
    """The bright popup / close-up panel of a screenshot (the rest of the screen is dimmed); whole image if none."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    body = g[int(h * 0.08):int(h * 0.86)]
    cols = (body > 70).mean(axis=0)
    rows = (g[:, int(w * 0.2):int(w * 0.8)] > 70).mean(axis=1)
    xs = [i for i in range(w) if cols[i] > 0.25]
    ys = [i for i in range(int(h * 0.05), int(h * 0.88)) if rows[i] > 0.25]
    if not xs or not ys:
        return img
    x0, x1, y0, y1 = xs[0], xs[-1], ys[0], ys[-1]
    if (x1 - x0) * (y1 - y0) < 0.12 * w * h or (x1 - x0) > 0.95 * w:
        return img
    return img[y0:y1 + 1, x0:x1 + 1]


def _state(ag):
    """Current native board values: inline int32 fields + int32 elements of inline vectors (read-only mg_state).
    Only used to see which value a control press changes (= the digit the player sees on the wheel)."""
    s, p = _ints(ag)
    for v in p.get("pointers") or []:
        if v.get("kind") == "vector" and v.get("raw_hex"):
            b = bytes.fromhex(v["raw_hex"])
            for i in range(0, min(len(b), 256) - 3, 4):
                s[(int(v["offset"]), i)] = struct.unpack_from("<i", b, i)[0]
    return s, p


def _press_read(ag, c, s0, max_s=2.0):
    """Click a control, then read the board state until it stops changing (turn animations), up to max_s real s."""
    # hover first: the engine hit-tests a press at the last hovered point, so a bare click on a new control was taken
    # for the previous one (Ep2 cash register 12-14: "0 controls step a value" in one run, 2+2 in the next)
    ag.lab.move(*_xy(c))
    time.sleep(0.12)
    ag.lab.click(*_xy(c))
    t, prev = time.time(), None
    while True:
        ag.lab.wait(0.3, floor=0.2)
        s, _ = _state(ag)
        small = {k: v for k, v in s.items() if abs(v) < 100}
        if prev is not None and small == prev and small != {k: v for k, v in s0.items() if abs(v) < 100}:
            return s
        if time.time() - t > max_s:
            return s
        prev = small


def _learn_key(o):
    """What can change a board's controls between visits: an item used or the inventory."""
    return (getattr(o, "used", None), tuple(sorted(getattr(o, "inv", None) or {})))


def _learn_wheels(ag, ctrls, max_cycle=40):
    """For each control: which state value it steps and the cycle length (clicked round once, back to the start)."""
    wheels = {}
    for i, c in enumerate(ctrls):
        s0, _ = _state(ag)
        s1 = _press_read(ag, c, s0)
        ch = [k for k in s0 if k in s1 and s0[k] != s1[k] and abs(s0[k]) < 100 and abs(s1[k]) < 100]
        if not ch:
            continue
        ch.sort(key=lambda k: (s1[k] - s0[k] != 1, not isinstance(k, tuple)))   # +1 step, vector element first
        key = ch[0]
        vals = [s0[key], s1[key]]
        for _ in range(max_cycle):
            if vals[-1] == vals[0]:
                break
            s_prev, _ = _state(ag)
            vals.append(_press_read(ag, c, s_prev, max_s=1.5).get(key))
            if vals[-1] is None or vals[-1] == vals[-2] == vals[-3]:
                break  # two ignored actions: avoid spending the entire budget on an inert control
        if vals[-1] == vals[0]:
            wheels[i] = {"key": key, "cycle": vals[:-1]}  # value sequence one click at a time
    return wheels


def _set_wheel(ag, c, w, target):
    cur = _state(ag)[0].get(w["key"])
    cyc = w["cycle"]
    if target not in cyc or cur not in cyc:
        return False
    for _ in range(len(cyc) + 2):
        if cur == target:
            return True
        _, after = _press(ag, c)
        if ag.lab.call("mg_state", {}).get("solved"):
            return "solved"
        cur = after.get(w["key"])
        if cur not in cyc:
            break
    return False


SYN = {"bird": ("bird", "eagle", "owl", "hawk", "crow", "vulture"), "eagle": ("eagle", "bird", "hawk", "vulture"),
       "hat": ("hat", "cowboy", "people", "person", "man"), "snake": ("snake", "serpent", "rattlesnake"),
       "scorpion": ("scorpion", "snake", "serpent", "lizard"), "lizard": ("lizard", "snake", "serpent")}


def _clue_imgs_for(cm, words, k=4):
    """(image, view) of captured screens ranked by how many of the board's label words (or close synonyms) their
    extracted clues mention; one image per view (the plain close-up preferred over its lupa remark)."""
    score = {}
    for c in cm.d["clues"]:
        txt = f"{c.get('value', '')} {c.get('where', '')}".lower()
        hit = sum(1 for w in words if w and any(re.search(rf"\b{re.escape(s)}", txt) for s in SYN.get(w, (w,))))
        if hit and c.get("image"):
            base = str(c.get("view", "")).split("#")[0]
            cur = score.get(base)
            key = (hit, "#lupa" not in str(c.get("view", "")))
            # ties go to the newer picture: a view can change (Ep1 painting 12-14: the paint came off once the
            # fireplace was lit; the first, painted-over picture was counted, 0 of everything)
            if cur is None or key >= cur[0]:
                score[base] = (key, c["image"])
    best = sorted(score.items(), key=lambda t: t[1][0], reverse=True)[:k]
    return [(img, base) for base, (_, img) in best]


def _ranked_codes(per_wheel, limit=40):
    """Cartesian product of per-wheel candidate lists, ordered by total rank (best guesses first)."""
    import heapq
    if limit <= 0 or any(not c for c in per_wheel):
        return []
    axes = []
    for values in per_wheel:
        positions = {}
        for i, v in enumerate(values):
            positions.setdefault(v, i)
        axes.append(list(positions.items()))
    origin = (0,) * len(axes)
    heap, seen = [(0, origin)], {origin}
    out = []
    while heap and len(out) < limit:
        score, indices = heapq.heappop(heap)
        out.append(tuple(axis[i][0] for axis,i in zip(axes,indices)))
        for j, (axis, i) in enumerate(zip(axes,indices)):
            if i+1 < len(axis):
                nxt = indices[:j]+(i+1,)+indices[j+1:]
                if nxt not in seen:
                    seen.add(nxt)
                    heapq.heappush(heap, (score+axis[i+1][1]-axis[i][1],nxt))
    return out


def _board_solved(ag, o, view, waits=(0.8, 1.2)):
    """Engine check after a candidate: quick (scene / mg_state solved flag), a full settle only when it changed.
    waits = the looks to take; one is enough in the middle of a plan, where the next action looks again."""
    quick = False
    for w in waits:                                       # the win reaction can lag the last action
        time.sleep(w) if w > 0.8 else ag.lab.wait(w, floor=0.3)
        try:
            st = ag.lab.state()
            quick = (st["scene"].get("view_stack") or [st["scene"].get("active_name")])[0] != view or \
                int(st["episode"].get("used_predmets", 0)) > o.used or Puzzles.engine_solved(ag)
        except Exception:
            quick = True                                  # board gone mid-read: look properly
        if quick:
            break
    if not quick:
        return o, False
    o2 = ag.settle(max_s=4.0, min_s=1.0)
    eng = Puzzles.engine_solved(ag)                       # the game's win task: some boards stay open after the win
    return o2, o2.view != view or o2.used > o.used or not o2.mg or eng


@solver("*")
def clue_code(ag, o, ms):
    """Code wheels / dials labelled with symbols, the code = what the clue screen shows per symbol (e.g. how many
    hats, horses, eagles, snakes a painting has). Link = same symbols on the board and in a captured clue screen."""
    styles = {s for s, _ in (ms.get("style") or [])}
    if not (styles & CODE_TYPES or re.search(r"(?i)digit|code|number|combination|knob|position",
                                              ms.get("help") or "")):
        return o
    cm = ag.clue_memory()
    if not cm:
        return o
    # A directly observed outcome is available immediately, even during a long OCR backlog.
    if not cm.d.get("outcomes"):
        # A first visit can probe actions while the scene reader is still busy.
        cm.wait_idle(20 if ms.get("deep") else 2)
    if ms.get("code_version") == cm.version:
        ms["clue_code"] = "no new clues since the last try"
        return o
    ms["code_version"] = cm.version
    view = o.view
    ctrls = controls(ag, o)
    if not 2 <= len(ctrls) <= 8:
        ms["clue_code"] = f"{len(ctrls)} controls"
        return o
    if "code" in (ms.get("help") or "").lower():
        from .ea_pip_row import solve
        result=solve(ag,o,ms,cm)
        if result is not None:
            return result
    try:
        wheels = ms.get("_wheels")
        if not wheels:
            if ms.get("_wheels_none") == _learn_key(o):
                ms["clue_code"] = "controls are not wheels (learned earlier, nothing changed since)"
                return o
            wheels = _learn_wheels(ag, ctrls)
            if not wheels:
                ms["_wheels_none"] = _learn_key(o)
    except Exception as e:
        ms["clue_code"] = f"no native board state: {e!r}"[:120]
        return o
    ms["_wheels"] = wheels
    ag.emit("code_wheels", view=view, n=len(wheels), cycles=[len(w["cycle"]) for w in wheels.values()])
    if len(wheels) < 2:
        ms["clue_code"] = "controls are not wheels"
        if not wheels:
            ms["clue_code"] += " (no repeatable native cycle, check visual feedback)"
        return o
    order = sorted(wheels)
    if numeric_task(ms) is False and cm.d.get("outcomes"):
        ms["clue_code"] = "compare the observed outcome to the visual states"
        return o
    labels = ms.get("code_labels")
    if not labels:
        img = cv2.imread(ag.lab.observe(settle=True)["image_path"])
        lab = cm.vlm.ask(LABEL_PROMPT.format(help=ms.get("help") or ""), [annotate(img, ctrls)], max_tokens=300,
                         tag="codelabel")
        labels = [str((lab.get("labels") or {}).get(str(i), "")).strip().lower() for i in order]
        if sum(1 for x in labels if x) >= 2:
            ms["code_labels"] = labels
    ag.emit("code_labels", view=view, labels=labels)
    if sum(1 for x in labels if x) < 2:
        ms["clue_code"] = "board controls carry no symbols"
        return o
    # 1. count the board's symbols on every linked clue screen (one image per clue view, popup cropped)
    per_img = {}
    for src, sview in _clue_imgs_for(cm, labels):
        r = cm.vlm.ask(COUNT_PROMPT.format(kinds=", ".join(labels)), [popup_crop(cv2.imread(src))], max_tokens=900,
                       tag="codecount", width=1400)
        counts = {str(k).lower(): v for k, v in (r.get("counts") or {}).items() if isinstance(v, dict)}
        ns = [int((counts.get(lb) or {}).get("n", 0) or 0) for lb in labels]
        alts = [[int(a) for a in (counts.get(lb) or {}).get("alt") or [] if isinstance(a, (int, float))]
                for lb in labels]
        ag.emit("code_counts", view=view, src=sview, n=ns, alt=alts)
        if sum(1 for x in ns if x > 0) >= 2:              # the screen really shows these symbols
            per_img[sview] = (ns, alts)
    if not per_img:
        ms["clue_code"] = "no clue screen shows the board's symbols"
        return o
    # 2. hypotheses: each screen alone, and the totals over all screens (the symbols spread over several pictures)
    hyps = [(v, [[n] + a + [n + 1, n - 1] for n, a in zip(*na)]) for v, na in per_img.items()]
    if len(per_img) > 1:
        tot = [sum(na[0][j] for na in per_img.values()) for j in range(len(labels))]
        hyps.insert(0, ("sum:" + "+".join(per_img), [[t, t + 1, t - 1, t + 2, t - 2] for t in tot]))
    queues = []
    for name, per in hyps:
        per = [[x for x in dict.fromkeys(c) if x in wheels[i]["cycle"]] or [None] for i, c in zip(order, per)]
        if any(p == [None] for p in per):
            continue
        queues.append((name, _ranked_codes(per, limit=30)))
    tried = ms.setdefault("code_tried", [])
    budget = 60
    for rank in range(30):                                # round robin over hypotheses, best guesses first
        for name, codes in queues:
            if rank >= len(codes) or list(codes[rank]) in tried or len(tried) >= budget:
                continue
            cd = codes[rank]
            tried.append(list(cd))
            passing = None
            for i, d in zip(order, cd):
                if _set_wheel(ag, ctrls[i], wheels[i], d) == "solved":
                    try:                                  # the lock opened on the way: the wheels' values now
                        cur = _state(ag)[0]
                        passing = [cur.get(wheels[j]["key"]) for j in order]
                    except Exception:
                        passing = "board closed"
                    break
            o2, ok = _board_solved(ag, o, view)
            confirm = False
            if not ok and passing is None:                # some locks check the code only on the NEXT turn (Ep1
                try:                                      # safe): one confirming turn of the first wheel
                    ag.lab.click(*_xy(ctrls[order[0]]))
                    o2, ok = _board_solved(ag, o, view)
                    confirm = ok
                except Blocked:
                    pass
            ag.emit("code_try", view=view, code=list(cd), hyp=name, solved=ok, opened_at=passing,
                    on_confirm_turn=confirm)
            if ok:
                ms["clue_code"] = (f"solved with {list(cd)} ({name}) after {len(tried)} codes" if passing is None
                                   else f"opened at {passing} while dialling {list(cd)} ({name}), code {len(tried)}")
                return o2
    ms["clue_code"] = f"{len(tried)} codes tried, hypotheses {[n for n, _ in queues]}"
    return o


# ------------------------------------------------------------------------------- picture wheels (cryptex-like)
FACE_PROMPT = (
    "Image 1 shows the wheels of a lock in an escape game: row r = wheel r (wheels left to right on the lock), each "
    "tile = one position of that wheel, numbered. The help text says: \"{help}\". The setting comes from a CLUE seen on "
    "another screen. Later images are the original observations. Compare shapes directly, as a text reading can be "
    "wrong. If no image or note matches, return empty lists.\n{clues}\nFind the clue that gives one "
    "symbol / picture / digit per wheel and, for each row, the tile number showing that wheel's symbol. Give up to 3 "
    "other plausible settings in alt. JSON only: {{\"rows\": [int], \"alt\": [[int]], \"clue_index\": int, "
    "\"why\": str}}")


def _faces(ag, ctrls, wheels, half=80):
    """Contact sheet of every wheel position (one crop around the control per click, the wheel ends where it began)."""
    import numpy as np
    rows = []
    for i in sorted(wheels):
        x, y = map(int, _xy(ctrls[i]))
        key, cycle = wheels[i]["key"], wheels[i]["cycle"]
        tiles = [None] * len(cycle)
        for _ in range(len(cycle) + 2):
            s0, _ = _state(ag)
            j = cycle.index(s0[key])
            im = cv2.imread(ag.lab.observe(settle=False)["image_path"])
            h, w = im.shape[:2]
            t = im[max(0, y - half):min(h, y + half), max(0, x - half):min(w, x + half)]
            t = cv2.resize(t, (2 * half, 2 * half))
            cv2.putText(t, str(j), (4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
            cv2.putText(t, str(j), (4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            tiles[j] = t
            _press_read(ag, ctrls[i], s0, max_s=1.5)
            if all(tile is not None for tile in tiles):
                break
        if any(tile is None for tile in tiles):
            raise ValueError("Incomplete observation cycle")
        rows.append(tiles)
    n = max(len(r) for r in rows)
    blank = np.zeros_like(rows[0][0])
    return np.vstack([np.hstack(r + [blank] * (n - len(r))) for r in rows])


_COLOUR_RE = re.compile(r"\b(red|orange|yellow|green|blue|cyan|purple|violet|pink|white|black|brown|grey|gray)\b")


FACE_NAMES_PROMPT = (
    "Each row of this image is one wheel of a lock; its numbered tiles are the faces that wheel can show. Name every "
    "tile briefly, row by row: its colour(s) from top to bottom (e.g. \"yellow blue\"), or the symbol / digit on it. "
    "JSON only: {\"rows\": [[str]]}")


def _colours(t):
    return _COLOUR_RE.findall(str(t).lower().replace("grey", "gray"))


def _text_cands(names, texts, n):
    """Settings whose faces' colour words appear in order in a clue text or note (one face per wheel; a face may
    carry one or two colours). The engine judges every candidate."""
    out = []
    fc = [[tuple(_colours(nm)) for nm in row] for row in names[:n]]
    for t in texts:
        w = _colours(t)
        for k in (1, 2):
            for st in range(0, len(w) - n * k + 1):
                seq = [tuple(w[st + r * k:st + (r + 1) * k]) for r in range(n)]
                cd = []
                for r in range(n):
                    j = next((j for j, f in enumerate(fc[r]) if f == seq[r]), None)
                    if j is None and k == 1:
                        j = next((j for j, f in enumerate(fc[r]) if f[:1] == seq[r]), None)
                    cd.append(j)
                if None not in cd and cd not in out:
                    out.append(cd)
    return out


def _symbol_clue_imgs(cm, k=2):
    """Screens whose clues list several symbols / pictures in a row (most separators first)."""
    best = {}
    for c in cm.d.get("clues", []) + cm.d.get("outcomes", []):
        if c.get("kind") in ("symbols", "order", "positions", "number", "text", "colours", "colors", "image") and c.get("image"):
            v = str(c.get("value", ""))
            sc = v.count(",") + v.count(";") + len(re.findall(r"\(\d\)", v)) + len(_COLOUR_RE.findall(v.lower())) // 2
            base = str(c.get("view", ""))
            if "#won" in base:                            # what a board showed after its win: the next board's key
                sc += 10                                  # (12-14 Ep2: device runes read as text "35 17")
            if "#won_reopen" in base:
                sc += 1
            if sc and sc >= best.get(base, (0, None))[0]:
                best[base] = (sc, c["image"])
    return [(img, v) for v, (_, img) in sorted(best.items(), key=lambda t: -t[1][0])[:k]]


@solver("*")
def clue_symbols(ag, o, ms):
    """Wheels showing pictures (cryptex): photograph every position of every wheel, let the vision model match the
    clue's symbol row to one position per wheel, set the wheels and let the engine decide. Used when the wheels
    carry no fixed labels to count (clue_code found none)."""
    styles = {s for s, _ in (ms.get("style") or [])}
    if not (styles & CODE_TYPES or CLUE_TEXT.search(ms.get("help") or "")):
        return o
    if numeric_task(ms) is True and ms.get("_digits_model"):
        return o
    wheels = ms.get("_wheels")
    if not wheels or len(wheels) < 2 or str(ms.get("clue_code", "")).startswith("solved"):
        return o
    cm = ag.clue_memory()
    if not cm or ms.get("sym_version") == cm.version:
        return o
    ms["sym_version"] = cm.version
    view = o.view
    ctrls = controls(ag, o)
    order = sorted(wheels)
    try:
        sheet = ms.get("_sheet")
        if sheet is None:
            sheet = _faces(ag, ctrls, wheels)
            ms["_sheet"] = sheet
        extra = _symbol_clue_imgs(cm)
        notes = [f"[note] {n}" for n in (ms.get("wander_notes") or [])[-15:]]
        texts = [str(c.get("value", "")) for c in cm.d.get("clues", [])] + notes
        tcands = []
        if any(_colours(t) for t in texts):
            if ms.get("_face_names") is None:
                fn = cm.vlm.ask(FACE_NAMES_PROMPT, [sheet], max_tokens=600, tag="facenames", width=1400)
                ms["_face_names"] = [[str(x) for x in row] for row in (fn.get("rows") or []) if isinstance(row, list)]
            if len(ms["_face_names"]) >= len(order):
                tcands = _text_cands(ms["_face_names"], texts, len(order))
                ag.say(f"  clue_symbols: faces {ms['_face_names']} -> {len(tcands)} colour-word candidates")
        r = cm.vlm.ask(FACE_PROMPT.format(help=ms.get("help") or "", clues="\n".join(cm.lines(40) + notes)),
                       [sheet] + [cv2.imread(p) for p, _ in extra], max_tokens=500, tag="symwheel", width=1400)
    except Exception as e:
        ms["clue_symbols"] = f"failed: {e!r}"[:120]
        return o
    cands = tcands[:12] + [r.get("rows")] + list(r.get("alt") or [])
    ag.emit("sym_plan", view=view, rows=r.get("rows"), alt=r.get("alt"), clue=r.get("clue_index"),
            why=str(r.get("why", ""))[:200], src=[v for _, v in extra])
    tried = ms.setdefault("sym_tried", [])
    for cd in cands:
        if not isinstance(cd, list) or len(cd) != len(order) or cd in tried:
            continue
        if not all(type(col) is int and 0 <= col < len(wheels[i]["cycle"]) for i, col in zip(order, cd)):
            continue
        tried.append(cd)
        for i, col in zip(order, cd):
            cyc = wheels[i]["cycle"]
            if _set_wheel(ag, ctrls[i], wheels[i], cyc[col]) is not True:
                break
        o2, ok = _board_solved(ag, o, view)
        ag.emit("sym_try", view=view, cols=cd, solved=ok)
        if ok:
            ms["clue_symbols"] = f"solved with columns {cd} after {len(tried)} tries"
            return o2
    ms["clue_symbols"] = f"{len(tried)} settings tried"
    return o


# ------------------------------------------------------------------------------------------------------ keypads
KEY_PROMPT = (
    "Image 1 is a keypad / button panel of an escape game; every key carries a yellow index number. Help text: "
    "\"{help}\". Key labels: {labels}. The code is NOT on this board: it comes from a CLUE seen on another screen "
    "(clue memory below; the later images are such screens):\n{clues}\n{tried}Give up to 6 candidate codes, best "
    "first, written as the characters printed on the keys in pressing order (e.g. \"4071\"). JSON only: "
    "{{\"candidates\": [{{\"code\": str, \"clue_index\": int, \"why\": str}}]}}")


SHEET_PROMPT = (
    "Each tile of this image is a crop around one key of a keypad / button panel of an escape game; the yellow number "
    "BELOW each tile is the key's index. For every index give what is printed on that key (digit, letter, symbol; "
    "if the key shows a big main character and small extra ones, main first, e.g. \"2 c\"). JSON only: "
    "{{\"labels\": {{\"0\": str, \"1\": str}}}}")


def _label_sheet(img, ctrls, half=48):
    """Numbered contact sheet of crops around the controls (labels are read key by key, not from a cluttered board)."""
    import numpy as np
    tiles = []
    h, w = img.shape[:2]
    for i, c in enumerate(ctrls):
        x, y = map(int, _xy(c))
        t = img[max(0, y - half):min(h, y + half), max(0, x - half):min(w, x + half)]
        t = cv2.resize(t, (2 * half, 2 * half))
        lab = np.zeros((28, 2 * half, 3), dtype=t.dtype)
        cv2.putText(lab, str(i), (half - 12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        tiles.append(np.vstack([t, lab]))
    per = 6
    rows = [tiles[i:i + per] for i in range(0, len(tiles), per)]
    blank = np.zeros_like(tiles[0])
    return np.vstack([np.hstack(r + [blank] * (per - len(r))) for r in rows])


def keypad_grid(ctrls):
    """Find four aligned rows of three keys, allowing an extra display."""
    import itertools
    if not 12 <= len(ctrls) <= 14:
        return []
    xy = [_xy(c) for c in ctrls]
    best = None
    for group in itertools.combinations(range(len(ctrls)),12):
        by_y = sorted(group,key=lambda i:xy[i][1])
        rows = [sorted(by_y[j:j+3],key=lambda i:xy[i][0]) for j in range(0,12,3)]
        dx = sum(xy[r[2]][0]-xy[r[0]][0] for r in rows)/8
        dy = sum(xy[i][1]-xy[j][1] for i,j in zip(rows[-1],rows[0]))/9
        if min(dx,dy)<24 or not .5<dx/dy<2:
            continue
        x0 = sum(xy[r[0]][0] for r in rows)/4
        y0 = sum(xy[i][1] for i in rows[0])/3
        error = max(max(abs((xy[i][0]-x0)/dx-c),abs((xy[i][1]-y0)/dy-r))
                    for r,row in enumerate(rows) for c,i in enumerate(row))
        if error < .42 and (best is None or error<best[0]):
            best = error, sum(rows,[])
    return best[1] if best else []


def paired_actions(img,ctrls,grid,labels):
    """Recognize dim complementary action keys flanking a digit."""
    if len(grid)!=12 or {labels[i] for i in grid if labels[i]}!=set("0123456789"):
        return
    corners=[grid[-3],grid[-1]]
    if any(labels[i] for i in corners):
        return
    colors=[]
    for i in corners:
        x,y=map(round,_xy(ctrls[i]))
        b,g,r=cv2.mean(img[y-16:y+16,x-16:x+16])[:3]
        if r>40 and r>2*max(b,g):
            colors.append("red")
        elif g>40 and g>2*max(b,r):
            colors.append("green")
    if set(colors)=={"red","green"}:
        for i,color in zip(corners,colors):
            labels[i]=color
        for i in set(range(len(ctrls)))-set(grid):
            if labels[i] in set("0123456789"):
                labels[i]="outside"


def read_grid(cm,img,ctrls,grid):
    """Read the actual key faces without any numbered overlays."""
    xs,ys = zip(*[_xy(ctrls[i]) for i in grid])
    px,py = int((max(xs)-min(xs))*.26),int((max(ys)-min(ys))*.18)
    panel = img[max(0,int(min(ys))-py):int(max(ys))+py,max(0,int(min(xs))-px):int(max(xs))+px]
    prompt = ('Read this keypad in row order, left to right, top to bottom. Give all twelve key faces '
              'as strings. Use the main digit only on numbered keys. For blank colored buttons write '
              'the color. If there is no numeric keypad return an empty list. JSON {"keys": []}')
    data = cm.vlm.ask(prompt,[panel],max_tokens=170,tag="keygrid",width=720)
    keys = [str(v).strip().lower() for v in data.get("keys") or []]
    if len(keys)!=12 or sorted(k for k in keys if k.isdigit())!=list("0123456789"):
        return None
    labels = ["display"]*len(ctrls)
    for i,key in zip(grid,keys):
        labels[i] = key
    return labels


def _key_for(ch, labels):
    ch = ch.lower()
    for i, lb in enumerate(labels):                       # the key's main symbol first, then any symbol on it
        if lb.split()[:1] == [ch] or lb == ch:
            return i
    for i, lb in enumerate(labels):
        if ch in re.split(r"[\s/,]+", lb):
            return i
    return None


def pip_codes(img):
    """Read a horizontal row of separated groups of bright, similarly sized pips."""
    import numpy as np
    if img is None:
        return []
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    contrast=cv2.morphologyEx(gray,cv2.MORPH_TOPHAT,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11)))
    stats=cv2.connectedComponentsWithStats((contrast>25).astype("uint8"))[2]
    points=[(x+w/2,y+h/2) for x,y,w,h,a in stats.tolist()
            if 4<=w<=9 and 4<=h<=9 and .65<=w/h<=1.54 and a>=.55*w*h]
    codes=set()
    for _,base in points:
        row=sorted(x for x,y in points if base<=y<=base+17)
        if len(row) not in (6,10,15):
            continue
        groups=np.split(row,np.where(np.diff(row)>22)[0]+1)
        counts=list(map(len,groups))
        if sorted(counts)!=list(range(1,len(groups)+1)) or max(np.ptp(g) for g in groups)>24:
            continue
        gaps=np.diff([np.mean(g) for g in groups])
        if min(gaps)>38 and max(gaps)<2.1*min(gaps):
            codes.add("".join(map(str,counts)))
    return sorted(codes,key=lambda c:(-len(c),c))


def keypad_permutations(cands,limit,seconds):
    """Only reorder an unambiguous, directly observed short number."""
    from itertools import permutations
    seeds={tuple(ks) for name,ks in cands if name.startswith("observed:")}
    if len(seeds)!=1:
        return []
    seed=seeds.pop()
    if not 3<=len(seed)<=4 or None in seed:
        return []
    space=sorted(set(permutations(seed)))
    if len(space)>limit or seconds<6*len(space)+4:
        return []
    return [("reorder",list(p)) for p in space if p!=seed]


LIT_RE = re.compile(r"(?i)\b(lit|light(?:s|ed)?|glow\w*|illuminat\w*|blink\w*|flash\w*|on/off|switched on|bright)\b")
LIT_PROMPT = ('Is there a rectangular block of identical units (screens, monitors, lamps, lights, windows, tiles) laid '
              'out in rows and columns, where some units are clearly lit / on / marked and the others dark / off? '
              'Count only one such block (the largest, nearest one). Rows are numbered from the top, columns from the '
              'left, both from 1. JSON {"rows": R, "cols": C, "lit": [[row, col], ...]}; {"rows": 0} if there is none.')


def square_keys(ctrls,labels):
    """Resolve duplicate digit readings by agreement with a regular keypad."""
    import itertools
    if not 9<=len(ctrls)<=11:
        return []
    def center(i):
        c=ctrls[i]
        if not c.get("bbox"):
            return _xy(c)
        l,t,r,b=c["bbox"]
        return (l+r)/2,(t+b)/2
    for group in itertools.combinations(range(len(ctrls)),9):
        if {labels[i] for i in group}!=set("123456789"):
            continue
        yorder=sorted(group,key=lambda i:center(i)[1])
        order=sum([sorted(yorder[j:j+3],key=lambda i:center(i)[0]) for j in (0,3,6)],[])
        x,y=center(order[0])
        r,b=center(order[-1])
        dx,dy=(r-x)/2,(b-y)/2
        if min(dx,dy)<30 or not .6<dx/dy<1.6:
            continue
        if all(abs((center(i)[0]-x)/dx-j%3)<.2 and
               abs((center(i)[1]-y)/dy-j//3)<.2 for j,i in enumerate(order)):
            return order
    return []


def keypad_rows(ctrls, labels):
    """The keypad's keys as rows of key indices (top to bottom, left to right), from the engine positions."""
    g = keypad_grid(ctrls)
    if g:
        return [g[i:i + 3] for i in range(0, 12, 3)]
    digits = [i for i, lb in enumerate(labels or []) if (lb.split() or [""])[0] in list("123456789")]
    if len(digits) != 9:
        return []
    by_y = sorted(digits, key=lambda i: _xy(ctrls[i])[1])
    return [sorted(by_y[j:j + 3], key=lambda i: _xy(ctrls[i])[0]) for j in (0, 3, 6)]


def lit_cells_to_keys(answer, rows):
    """Map the lit cells of a grid seen on a clue screen onto the keypad's key grid of the same shape (the lit units
    point at the keys). None when the shapes differ or the answer is not a usable pattern."""
    try:
        R, C = int(answer.get("rows") or 0), int(answer.get("cols") or 0)
        lit = [(int(r), int(c)) for r, c in answer.get("lit") or []]
    except (TypeError, ValueError, AttributeError):
        return None
    if not rows or not R or C != len(rows[0]) or R > len(rows) or not 2 <= len(set(lit)) <= 6 or len(set(lit)) >= R * C:
        return None
    if any(not (1 <= r <= R and 1 <= c <= C) for r, c in lit):
        return None
    return [rows[r - 1][c - 1] for r, c in sorted(set(lit))]


def _lit_sources(cm, view, k=6):
    """Clue screens to search for a lit grid: those whose clue text speaks of light first (same room first), then the
    other whole screens of the same room. Images are saved when captured, so this does not wait for the clue reader
    (Ep6 cw1219202117: the keypad was tried at t=165-347, the monitor screen's clues arrived at t=331)."""
    m = re.match(r"^(e\d+back_\d+)", view or "")
    room = m.group(1) + "_" if m else None                 # 'e6back_1_' : not 'e6back_10...'
    base = (view or "").split("#")[0]
    def here(v):
        return not room or v.startswith(room) or v.startswith(room[:-1] + ".")
    first, rest = [], []
    for c in cm.d.get("clues", []):
        im, v = c.get("image"), str(c.get("view", ""))
        if im and LIT_RE.search(str(c.get("value", ""))) and v.split("#")[0] != base:
            first.append((not here(v), im))                # same room first
    imgdir = getattr(cm, "imgdir", None)
    for sha, v in (cm.d.get("seen") or {}).items():
        v = str(v)
        if v.split("#")[0] == base or "#" in v or imgdir is None or not here(v):   # whole screens only
            continue
        rest.append(str(imgdir / f"{re.sub(r'[^A-Za-z0-9_.-]+', '_', v.replace('.xml', ''))}_{sha}.png"))
    out = list(dict.fromkeys([im for _, im in sorted(first, key=lambda t: t[0])] + rest))
    return out[:k]


def lit_grid_codes(ag, cm, ms, view, ctrls, labels, max_perm=120):
    """Code candidates from a grid of lit units on another screen whose shape matches the keypad (e.g. a 3 x 3 wall of
    monitors, some showing static, beside a 3 x 3 + 1 keypad): the lit cells name the keys. The order is not seen,
    so reading order goes first and the other orders after it (name 'litperm')."""
    from itertools import permutations
    rows = keypad_rows(ctrls, labels)
    if not rows:
        return []
    asked = ms.setdefault("lit_asked", {})
    from .ea_budget import seconds_left
    try:
        from .ea_clues import scene_only
    except Exception:  # noqa: BLE001
        scene_only = lambda im: im                                    # noqa: E731
    for path in _lit_sources(cm, view):
        if path in asked:
            continue
        if min(seconds_left(), ag.remaining()) < 40:
            break
        img = cv2.imread(path)
        if img is None:
            continue
        try:
            r = cm.vlm.ask(LIT_PROMPT, [scene_only(img)], max_tokens=200, tag="litgrid", width=1024)
        except Exception as e:  # noqa: BLE001
            ag.emit("lit_grid", view=view, src=path[-60:], err=repr(e)[:120])
            continue
        asked[path] = r if isinstance(r, dict) else {}
        keys = lit_cells_to_keys(asked[path], rows)
        ag.emit("lit_grid", view=view, src=path[-60:], answer=asked[path], keys=keys)
    def code(keys):
        return "".join((labels[k].split() or ["?"])[0] for k in keys)
    ranked = rank_lit_sets(asked, rows)
    if ranked:
        ag.emit("lit_rank", view=view, sets=[[code(keys), n] for keys, n in ranked])
    out = [("lit:" + code(keys), keys) for keys, _ in ranked]        # every set's reading order first
    for keys, _ in ranked:                                             # then the orders, best-ranked set first
        if len(keys) <= 5:
            perms = [list(p) for p in permutations(keys) if list(p) != keys]
            out.extend(("litperm", p) for p in perms[:max_perm])
    return out


def rank_lit_sets(asked, rows):
    """Distinct key sets from the lit-grid answers as (keys, sources agreeing), best first: more sources agreeing, then
    fewer keys (fewer orders to exhaust), then first seen. DIAGNOSIS 106: the room overview's 5-key misread came first
    and its 120 orders filled two visits; the set seen on the screen and on its close-up (24 orders) was never typed."""
    sets = {}
    for i, ans in enumerate(asked.values()):
        keys = lit_cells_to_keys(ans, rows)
        if not keys:
            continue
        f = frozenset(keys)
        if f in sets:
            sets[f][0] += 1
        else:
            sets[f] = [1, i, keys]
    return [(v[2], v[0]) for v in sorted(sets.values(), key=lambda v: (-v[0], len(v[2]), v[1]))]


def order_enters(ctrls, labels, enters, blanks):
    """Unlabelled keys tried as 'enter' in phone/door-lock order: the bottom-right key first (the '#' place), then the
    rest right to left. Labelled enter keys keep their place in front (DIAGNOSIS 105: the red bottom-left key was
    pressed first on every try, then the code retyped for the green bottom-right one)."""
    named = [i for i in enters if i not in blanks]
    rest = sorted((i for i in enters if i in blanks), key=lambda i: (-_xy(ctrls[i])[1] // 30, -_xy(ctrls[i])[0]))
    return named + rest


def echo_boxes(a, b, points, r, top=100, bottom=890, thr=40, min_area=40):
    """Changed regions between two frames outside the keys (squares of half-size r around each key point), the
    caption band at the top and the HUD at the bottom: what a key press shows elsewhere on the board (a display)."""
    import numpy as np
    if a is None or b is None or a.shape != b.shape:
        return None
    d = cv2.absdiff(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY))
    m = (d > thr).astype(np.uint8)
    m[:top, :] = 0
    m[bottom:, :] = 0
    for x, y in points:
        m[max(0, int(y - r)):int(y + r), max(0, int(x - r)):int(x + r)] = 0
    m = cv2.dilate(m, np.ones((5, 5), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    return [[int(v) for v in st[i][:4]] for i in range(1, n) if st[i][4] >= min_area]


def _caption_px(a, b):
    """Changed pixels in the caption band (top 100 rows) between two frames; None if they cannot be compared."""
    if a is None or b is None or a.shape != b.shape:
        return None
    return int((cv2.absdiff(a[:100], b[:100]).max(axis=2) > 40).sum())


def keypad_hull(pts, gap, pad=0.6):
    """The keypad's own area: the box around all key points, padded by pad x key gap (covers the drawn keys and the
    hand cursor moving between them; a display above the keys lies outside it)."""
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return (min(xs) - pad * gap, min(ys) - pad * gap, max(xs) + pad * gap, max(ys) + pad * gap)


def refusal_verdict(boxes, caption, hull, calm=True, min_caption=2000):
    """DIAGNOSIS 107: what one digit press says about the keypad. False = something outside the keypad changed (a
    display echoes the key: input is taken); True = only a remark came up in the caption band (which was calm before
    the press) and nothing changed outside the keypad: the game answers the key with a remark instead of taking it,
    i.e. it refuses input (Ep6 cw1219220728: "I don't know the code ... faster to find it" on one press of '3', display
    empty); None = cannot tell (no frames, no remark, or a remark already changing before the press)."""
    if boxes is None or caption is None:
        return None
    x0, y0, x1, y1 = hull
    if any(not (x0 <= bx + bw / 2 <= x1 and y0 <= by + bh / 2 <= y1) for bx, by, bw, bh in boxes):
        return False
    if calm and caption >= min_caption:
        return True
    return None


def seen_views(cm):
    """Distinct views and close-ups the clue memory has a picture of (grows only when something new was looked at)."""
    try:
        return len(set((cm.d.get("seen") or {}).values()))
    except Exception:  # noqa: BLE001
        return 0


def detail_photos(before,after):
    """Retain the changed object and magnify the part with most new fine detail."""
    import numpy as np
    if before is None or after is None or before.shape!=after.shape:
        return []
    delta=cv2.absdiff(before,after).max(2)
    delta[:100]=delta[850:]=0
    mask=(delta>30).astype('uint8')
    if not 450<mask.sum()<.20*mask.size:
        return []
    stats=cv2.connectedComponentsWithStats(cv2.dilate(mask,np.ones((7,7),'uint8')))[2][1:]
    if not len(stats):
        return []
    x,y,w,h,size=map(int,max(stats,key=lambda s:s[4]))
    if size<900:
        return []
    edge=max(180,min(360,max(w,h)))
    roi=after[max(0,y-20):y+h+20,max(0,x-20):x+w+20]
    g=cv2.cvtColor(after,cv2.COLOR_BGR2GRAY)
    score=cv2.blur(delta.astype('f')*mask,(edge,edge))
    _,_,_,(cx,cy)=cv2.minMaxLoc(score)
    x0,y0=max(0,cx-edge//2),max(0,cy-edge//2)
    patch=g[y0:y0+edge,x0:x0+edge]
    patch=cv2.createCLAHE(clipLimit=2).apply(patch)
    return [cv2.resize(roi,None,fx=1.6,fy=1.6,interpolation=cv2.INTER_CUBIC),
            cv2.cvtColor(cv2.resize(patch,(720,720),interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR)]


def changed_numbers(ag,cm,o,labels,multiline=False):
    out=[]
    details=[]
    for view,before,after in reversed(cm.d.get("changes",[])):
        if view==o.view:
            continue
        photos=detail_photos(cv2.imread(before),cv2.imread(after))
        if not photos:
            continue
        details.append((view,photos))
    ranked=details[:5]
    for view,photos in ranked:
        if multiline:
            prompt=('Read the new writing in these two crops of the same object. Transcribe each '
                    'separate handwritten or printed number of 3 to 8 digits as a separate string. '
                    'Preserve order and leading zeroes. No dates, clocks, inferences or counts. '
                    'JSON {"rows":["...","..."]} or {"rows":[]} if no clearly written numbers.')
            answer=cm.vlm.ask(prompt,photos,max_tokens=160,width=960,tag="number_rows")
            rows=[str(v) for v in answer.get("rows") or [] if re.fullmatch("[0-9]{3,8}",str(v))]
            ag.emit("detail_rows",view=view,rows=rows)
            for value in dict.fromkeys(rows):
                keys=[_key_for(ch,labels) for ch in value]
                if None not in keys:
                    out.append(("detail:"+value,keys))
            if len(rows)>1 and out:
                break
            continue
        prompt=('The object changed. Is there a handwritten or printed numeric code on it? '
                'The second photo magnifies the same surface. Count every separate numeral, even '
                'if strokes touch. Read vertical writing from top to bottom. Ignore dates and UI. '
                'Return JSON {"digits":["1","2"]} with one string per digit, or {"digits":[]} if absent.')
        answer=cm.vlm.ask(prompt,photos,max_tokens=120,width=960,tag="changed_numbers")
        value="".join(str(i) for i in answer.get("digits") or [])
        ag.emit("detail_read",view=view,value=value[:20])
        if re.fullmatch("[0-9]{3,8}",value):
            out.append(("detail:"+value,[_key_for(ch,labels) for ch in value]))
            if (getattr(ag,"brute_force","off")!="off" and len(value)<=5 and
                    len(value)*10<=ag.max_states and "green" in labels and "red" in labels):
                for n in range(10):
                    for i,d in enumerate(value):
                        v=value[:i]+str(n)+value[i+1:]
                        if str(n)!=d:
                            out.append(("ocr_neighbour",[_key_for(ch,labels) for ch in v]))
            if len([name for name,_ in out if name.startswith("detail:")])>=2:
                break
    return out


def key_pitch(pts):
    from math import dist
    from statistics import median
    nearest=[min((dist(p,q) for q in pts if dist(p,q)>10),default=60) for p in pts]
    return median(nearest) if nearest else 60


def persistent_caption(a,b):
    """A rejected input can refresh text that is already on screen."""
    if a is None or b is None:
        return False
    for image in (a,b):
        band=cv2.cvtColor(image[:100,120:-120],cv2.COLOR_BGR2GRAY)
        lit=band>180
        if not 1800<lit.sum()<.12*lit.size or ((lit.sum(0)>2).sum()<150):
            return False
    return _caption_px(a,b)<500


def key_echo(ag, ctrls, k, view, n=1, tried=0):
    """Press one digit key and judge the keypad by what changed (refusal_verdict); returns True (refused), False (input
    echoed) or None. Frames saved as dossiers/<view>_keyecho<n>_before/after.png (pulled by the wrapper) for n <= 4.
    DIAGNOSIS 105/106 made it a record; DIAGNOSIS 107 uses the verdict: a refused keypad is parked, not typed into."""
    import math
    pts = [_xy(c) for c in ctrls]
    gap = key_pitch(pts)
    r = 0.55 * gap                                            # 0.45 left the drawn key edges in (cw1219213620)
    a0 = cv2.imread(ag.lab.observe(settle=False)["image_path"])
    ag.lab.wait(0.5, floor=0.25)
    a = cv2.imread(ag.lab.observe(settle=False)["image_path"])
    pre = _caption_px(a0, a)                                  # a remark still fading/changing before the press
    ag.lab.click(*_xy(ctrls[k]))
    ag.lab.wait(0.6, floor=0.3)
    b = cv2.imread(ag.lab.observe(settle=False)["image_path"])
    boxes = echo_boxes(a, b, pts, r)
    saved = None
    if n <= 4:
        try:
            d = ag.run_dir / "dossiers"
            d.mkdir(parents=True, exist_ok=True)
            stem = f"{view.replace('.xml', '').split('#')[0]}_keyecho{n}"
            cv2.imwrite(str(d / f"{stem}_before.png"), a)
            cv2.imwrite(str(d / f"{stem}_after.png"), b)
            saved = f"dossiers/{stem}"
        except Exception:  # noqa: BLE001
            pass
    caption = _caption_px(a, b)
    hull = keypad_hull(pts, gap)
    grew = None                                               # bright caption text appeared (not an old one vanishing)
    if caption is not None:
        lit = lambda im: int((cv2.cvtColor(im[:100], cv2.COLOR_BGR2GRAY) > 180).sum())   # noqa: E731
        grew = lit(b) - lit(a)
    verdict = refusal_verdict(boxes, caption, hull, calm=pre is not None and pre < 500 and (grew or 0) > 1000)
    if verdict is None and tried and boxes==[] and persistent_caption(a,b):
        verdict=True
    ag.emit("key_echo", view=view, key=k, r=round(r), boxes=(boxes or [])[:12], n=len(boxes or []),
            caption=caption, pre=pre, grew=grew, refused=verdict, saved=saved, visit=n, tried=tried)
    return verdict


def _park_refused(ag, ms, o, view, cm):
    """DIAGNOSIS 107: the keypad refuses input. Park it like any refused board (gated + gate_sig: back when the items
    change) and note how much has been looked at (key_gate: ea_agent.pending brings it back for a one-press re-check
    once a new view or close-up was seen, since 'find the code' may be a look, not an item)."""
    inv = getattr(ag, "_inv_cache", None)
    ms["gated"] = True
    ms["gate_sig"] = tuple(sorted(inv if isinstance(inv, dict) and inv else (o.inv or {})))
    ms["key_gate"] = seen_views(cm)
    ms["clue_keypad"] = ("the keypad refuses input (a remark on one key press, no echo): the code must be found "
                         "first; parked")
    ag.emit("key_gate", view=view, refused=True, seen=ms["key_gate"], owed=ms.get("key_pending", 0))
    ag.say(f"  clue_keypad: {view} refuses input (remark, no echo) -> parked until items change or a new view is seen")
    return o


def _keys_left(todo, tried):
    """Pattern-derived codes not typed yet (lit cells and their orders, reorders): the ones a visit that ran out of
    time owes the next visit. Model guesses do not count (they are asked afresh each visit)."""
    return sum(1 for name, ks in todo
               if ks not in tried and (name in ("reorder", "litperm") or name.startswith("lit:")))


@solver("*")
def clue_keypad(ag, o, ms):
    """Keypads (9+ keys): code candidates from the clue memory (digit runs in clue values + the vision model's reading
    of the clue screens), typed in; '#'/enter pressed when the code alone does not open it; the engine decides."""
    styles = {s for s, _ in (ms.get("style") or [])}
    if not (styles & CODE_TYPES or re.search(r"(?i)digit|code|number|combination|password|keypad",
                                              ms.get("help") or "")):
        return o
    cm = ag.clue_memory()
    pending = bool(ms.get("key_pending"))       # DIAGNOSIS 105: candidates left over when the last visit ran out
    gate = ms.get("key_gate")                   # DIAGNOSIS 107: refused on an earlier visit: one press decides first
    if not cm or (ms.get("key_version") == cm.version and not pending and gate is None):
        return o
    ctrls = controls(ag, o)
    if not 9 <= len(ctrls) <= 20:
        return o
    if "rearrangement" in styles and not (styles & CODE_TYPES):
        from .ea_paired import pairs
        if pairs(ctrls):
            return o
    view = o.view
    stray = False                               # a probe digit may sit in the display before the first code
    probed = False
    known_square=square_keys(ctrls,ms["key_labels"]) if ms.get("key_labels") else []
    if known_square:
        ms.pop("key_gate",None)  # first character of actual candidate serves as probe below
    if (gate is not None or not ms.get("key_echo_n")) and not known_square:
        old = ms.get("key_labels") or []                       # (cw1219220728: the first press came 167 s in)
        k = next((i for i, lb in enumerate(old) if lb[:1].isdigit()), None)
        if k is None:                                          # labels unknown: the top-left key ('1' on pads)
            k = min(range(len(ctrls)), key=lambda i: (round(_xy(ctrls[i])[1] / 30), _xy(ctrls[i])[0]))
        ms["key_echo_n"] = ms.get("key_echo_n", 0) + 1
        try:
            verdict = key_echo(ag, ctrls, k, view, n=ms["key_echo_n"], tried=len(ms.get("key_tried", [])))
        except Blocked:
            raise
        except Exception as e:  # noqa: BLE001
            ag.emit("key_echo", view=view, err=repr(e)[:160])
            verdict = None
        if verdict is True:
            return _park_refused(ag, ms, o, view, cm)
        ms.pop("key_gate", None)
        ag.emit("key_gate", view=view, refused=False, verdict=verdict)
        stray = probed = True
    fresh_detail = (set("123456789")<=set(ms.get("key_labels") or []) and
                    cm.d.get("changes") and ms.get("last_detail")!=cm.d["changes"][-1][-1])
    if not pending and not probed and not fresh_detail and not known_square:
        cm.wait_idle(90)
    ms["key_version"] = cm.version
    img = cv2.imread(ag.lab.observe(settle=True)["image_path"])
    labels = ms.get("key_labels")
    if not labels:
        lab = cm.vlm.ask(SHEET_PROMPT, [_label_sheet(img, ctrls)], max_tokens=500, tag="keylabel", width=900)
        labels = [str((lab.get("labels") or {}).get(str(i), "")).strip().lower() for i in range(len(ctrls))]
        if labels == list(map(str, range(len(ctrls)))):
            ag.emit("key_index_echo",view=view)
            labels = [""]*len(ctrls)
        grid = keypad_grid(ctrls)
        if grid and len({s.split()[0] for s in labels if s and s.split()[0].isdigit()})<10:
            try:
                recovered = read_grid(cm,img,ctrls,grid)
            except Exception as exc:
                ag.emit("key_note",view=view,err=repr(exc)[:120])
                recovered = None
            if recovered:
                labels = recovered
                ms["key_grid"] = True
        ms["key_labels"] = labels
    if keypad_grid(ctrls) and any(not s for s in labels):
        paired_actions(img,ctrls,keypad_grid(ctrls),labels)
        for i,lb in enumerate(labels):
            if lb:
                continue
            x,y=map(round,_xy(ctrls[i]))
            b,g,r=cv2.mean(img[y-16:y+16,x-16:x+16])[:3]
            if r>75 and r>max(b,g)*1.6:
                labels[i]="red"
            elif g>75 and g>max(b,r)*1.6:
                labels[i]="green"
    square=square_keys(ctrls,labels)
    if square:
        y0=min(_xy(ctrls[i])[1] for i in square)
        y1=max(_xy(ctrls[i])[1] for i in square)
        for i in set(range(len(ctrls)))-set(square):
            box=ctrls[i].get("bbox")
            if (box and _xy(ctrls[i])[1]>(y0+y1)/2 and
                    .7<(box[2]-box[0])/max(1,box[3]-box[1])<1.4):
                labels[i]="enter"
            elif not labels[i] or labels[i] in set("123456789"):
                labels[i]="outside"
    ag.emit("key_labels", view=view, labels=labels)
    if re.search(r"\bnumber of (the|a)\b",ms.get("help") or "",re.I):
        from .ea_numbered_choices import select
        choice=select(ag,o,ms,ctrls,labels,img)
        if choice is not None:
            return choice
    if sum(1 for x in labels if re.search(r"\d", x)) < 5:
        ms["clue_keypad"] = "not a digit keypad"
        return o
    tried = ms.setdefault("key_tried", [])
    cands = []
    if (gate is not None and (probed or square)) or fresh_detail:
        try:
            found=changed_numbers(ag,cm,o,labels,multiline=bool(square))
            if cm.d.get("changes"):
                ms["last_detail"]=cm.d["changes"][-1][-1]
            cands.extend((name,ks) for name,ks in found if gate is not None or name!="ocr_neighbour")
        except Exception as exc:
            ag.emit("detail_error",message=repr(exc)[:100])
    try:                                                   # DIAGNOSIS 104: a lit pattern of the keypad's shape
        if not cands and not square:
            cands.extend(lit_grid_codes(ag, cm, ms, view, ctrls, labels))
    except Exception as e:  # noqa: BLE001
        ag.emit("lit_grid", view=view, err=repr(e)[:160])
    if ms.get("key_grid") or all(_key_for(ch,labels) is not None for ch in "0123456789"):
        for clue in cm.d["clues"]:
            value = str(clue.get("value","")).strip()
            if clue.get("kind")=="number" and re.fullmatch(r"[0-9]{3,8}",value):
                cands.append(("observed:"+value,[_key_for(ch,labels) for ch in value]))
    extra = _symbol_clue_imgs(cm)
    try:
        r = cm.vlm.ask(KEY_PROMPT.format(help=ms.get("help") or "", clues="\n".join(cm.lines(50)),
                                         labels=", ".join(f"{i}: {lb}" for i, lb in enumerate(labels)),
                                         tried=("Tried without success: " + "; ".join(
                                             "".join((labels[k].split() or ["?"])[0] for k in t) for t in tried[-8:])
                                             + "\n") if tried else ""),
                       [annotate(img, ctrls)] + [cv2.imread(p) for p, _ in extra], max_tokens=700, tag="keypad",
                       width=1200)
        for c in r.get("candidates") or []:
            code = re.sub(r"\s+", "", str(c.get("code", "")))
            ks = [_key_for(ch, labels) for ch in code]
            if ks and None not in ks:
                cands.append((f"vlm:{code}", ks))
    except Exception as e:
        ag.emit("key_note", view=view, err=repr(e)[:160])
    if ms.get("key_grid") or square:
        # Clue OCR runs concurrently and may have just finished a new picture.
        sources=dict.fromkeys(c["image"] for c in cm.d["clues"] if c.get("image")
                             and re.search(r"\b(?:dots?|circles?|pips?|spots?)\b",str(c.get("value")),re.I))
        # The photo is available before the asynchronous caption.
        for path in list(cm.d.get("screens",{}).values())[-(80 if square else 16):]:
            sources.setdefault(path,None)
        cache=ms.setdefault("_pip_images",{})
        for path in list(sources)[-(96 if square else 28):]:
            if path not in cache:
                cache[path]=pip_codes(cv2.imread(path))
            for code in cache[path]:
                cands.insert(0,("pips:"+code,[_key_for(ch,labels) for ch in code]))
    for c in cm.d["clues"]:                               # digit runs / clock times written on clue screens
        v = str(c.get("value", ""))
        for run in re.findall(r"\d{1,2}:\d{2}|\d{3,8}", v):
            ks = [_key_for(ch, labels) for ch in run.replace(":", "")]
            if None not in ks:
                cands.append((f"digits:{run}", ks))
    enter_re = re.compile(r"(?i)^(#|ok|enter|e|✓|✔|check|tick|→|arrow|green|go|open|key|bell|lock)\b")
    clear_re = re.compile(r"(?i)^(\*|c|clr|clear|reset|x|✗|✘|red|cancel|del|delete|back|←)\b")
    enters = [i for i, lb in enumerate(labels) if enter_re.search(lb)]
    clears = [i for i, lb in enumerate(labels) if clear_re.search(lb) and i not in enters]
    blanks = [i for i, lb in enumerate(labels) if not lb.strip()]
    enters = (enters + blanks)[:3]                         # unlabelled keys are usually enter / clear icons
    enters = order_enters(ctrls, labels, enters, blanks)
    clear = clears[0] if clears else None
    from .ea_budget import seconds_left
    alternate=[]
    if ms.get("key_grid") and clear is not None and len(enters)==1 and getattr(ag,"brute_force","off")!="off":
        alternate=keypad_permutations(cands,ag.max_states,min(seconds_left(),ag.remaining()))
    n_try = 0
    out_of_time = False
    todo = [(name, ks) for name, ks in cands + alternate if None not in ks]
    if gate is not None or fresh_detail:
        todo.sort(key=lambda pair: (0 if pair[0].startswith("detail:") else
                                    1 if pair[0].startswith("observed:") else 2))
    if square:
        ag.emit("square_actions",ctrls=[_xy(c) for c in ctrls],enters=enters,clear=clear)
        if enters and todo and todo[0][0].startswith("detail:"):
            ag.lab.click(*_xy(ctrls[enters[0]]))
            ag.lab.wait(2,floor=.55)
    for name, ks in todo:
        if ks in tried or (n_try >= 16 and name not in ("reorder", "litperm","ocr_neighbour")):
            continue
        if min(seconds_left(),ag.remaining())<6:
            out_of_time = True
            break
        if not n_try and ((ms.get("key_grid") or stray or fresh_detail) and clear is not None):
            ag.lab.click(*_xy(ctrls[clear]))
            ag.lab.wait(.5,floor=.25)
            stray = False
        tried.append(ks)
        n_try += 1
        ms["key_pending"] = _keys_left(todo, tried)       # kept even when the visit deadline interrupts the loop
        try:
            for i, k in enumerate(ks):
                if not i and ((n_try == 1 and not probed) or n_try%6==0):
                    probed = True
                    ms["key_echo_n"] = ms.get("key_echo_n", 0) + 1
                    try:
                        verdict = key_echo(ag, ctrls, k, view, n=ms["key_echo_n"], tried=len(tried) - 1)
                    except Blocked:
                        raise
                    except Exception as e:  # noqa: BLE001
                        ag.emit("key_echo", view=view, err=repr(e)[:160])
                        verdict = None
                    if verdict is True:                   # the press was answered by a remark: typing is void
                        tried.pop()
                        ms["key_pending"] = _keys_left(todo, tried)
                        return _park_refused(ag, ms, o, view, cm)
                    continue
                ag.lab.click(*_xy(ctrls[k]))
                ag.lab.wait(0.5, floor=0.2)
            o2, ok = _board_solved(ag, o, view)
            todo_enters = [e for e in enters if e not in ks]
            for j, e in enumerate(todo_enters):
                if ok:
                    break
                ag.lab.click(*_xy(ctrls[e]))
                o2, ok = _board_solved(ag, o, view)
                if not ok and j < len(todo_enters) - 1:    # that key was not enter: retype before the next one
                    for k in ks:
                        ag.lab.click(*_xy(ctrls[k]))
                        ag.lab.wait(0.5, floor=0.2)
        except Blocked:
            continue
        ag.emit("key_try", view=view, keys=ks, code="".join(labels[k].split()[0] if labels[k] else "?" for k in ks),
                src=name, solved=ok)
        if square and not ok and n_try<=3 and getattr(ag,"mg_checkpoints",False):
            cv2.imwrite(str(ag.run_dir/f"square{n_try}.png"),cv2.imread(ag.lab.observe(settle=True)["image_path"]))
        if ok:
            ms["clue_keypad"] = f"solved with {ks} ({name}) after {n_try} codes"
            return o2
        if stray and n_try == 1:                          # typed behind the probe digit: not a fair try, owe it
            tried.pop()
            stray = False
        if clear is not None:
            ag.lab.click(*_xy(ctrls[clear]))
            ag.lab.wait(0.4, floor=0.2)
    left = _keys_left(todo, tried)
    ms["key_pending"] = left                               # DIAGNOSIS 105: come back for these (ea_agent.pending)
    if left:
        ag.emit("key_pending", view=view, left=left, tried=n_try)
    ms["clue_keypad"] = f"{n_try} codes tried" + (f", {left} left for the next visit" if left else "")
    return o


# ---------------------------------------------------------------------------------------------- sequence feedback
SEQ_TYPES = {"sequence_press", "memory_sequence"}
SEQ_TEXT = re.compile(r"(?i)\b(correct order|in (the right|the correct|turn) order|sequence|one after another)\b")


def _ints(ag):
    """Inline int32 fields of the active minigame's native object (lab op mg_state, read-only) + the raw payload."""
    p = ag.lab.call("mg_state", {"raw": True})
    b = bytes.fromhex(p.get("raw_hex", "") or "")
    s = int(p.get("dump_start", 0))
    return {s + i: struct.unpack_from("<i", b, i)[0] for i in range(0, len(b) - 3, 4)}, p


@solver("*")
def seq_feedback(ag, o, ms):
    """Sequence-press boards ('hit the targets in the correct order') with the game's own step feedback: a correct
    press stays down / counts, a wrong one resets the board. The progress count is read from the board's native state
    (the first inline int that goes 0 -> 1 on a press) - the same information the player sees as targets staying down.
    Candidates per step: the clue plan's order first (clue_vlm), then reading order; after a reset the known prefix is
    replayed. Budget ~2*n^2 presses. The engine decides (view closes / item given)."""
    styles = {s for s, _ in (ms.get("style") or [])}
    help_text=(ms.get("help") or "").lower()
    if re.search(r"set.*colou?r",help_text) and re.search(r"(click|press).*button",help_text):
        from .ea_submit import solve
        if ms.get("_submit_checked"):
            return o
        ms["_submit_checked"]=True
        result=solve(ag,o,ms,controls(ag,o))
        if result is not None:
            return result
    if not (styles & SEQ_TYPES or SEQ_TEXT.search(help_text)):
        return o
    if ms.get("seq_runs", 0) >= 2:
        return o
    _w = ms.get("_wheels") or {}
    if len(_w) >= 2 and all(len(w.get("cycle") or []) >= 3 for w in _w.values()):
        ms["seq_feedback"] = "controls are value wheels (each press steps a value), not an order"
        return o
    ms["seq_runs"] = ms.get("seq_runs", 0) + 1
    view = o.view
    try:
        s_prev, p = _ints(ag)
    except Exception as e:
        ms["seq_feedback"] = f"no native board state: {e!r}"[:120]
        return o
    if p.get("scene") != view:
        ms["seq_feedback"] = "native state is not this board"
        return o
    ctrls = controls(ag, o)
    n = len(ctrls)
    if not 2 <= n <= 16:
        ms["seq_feedback"] = f"{n} controls"
        return o
    prior = []
    for plan in ms.get("clue_tried") or []:               # clue-ranked candidates first
        prior += [i for i in plan if i not in prior and 0 <= i < n]
    order = prior + [i for i in range(n) if i not in prior]
    budget, presses = max(80, 2 * n * n + 10), 0
    ctr = None                                           # candidate counter offsets
    prefix, bad = [], {}
    replay, responsive, inert, reset_by = [], set(), set(), {}

    moved = [False]

    def press(i):
        nonlocal presses
        before = _ints(ag)[0]
        ag.lab.click(*_xy(ctrls[i]))
        presses += 1
        ag.lab.wait(1.0, floor=0.65)
        r = _ints(ag)
        if any(before.get(k) != v for k, v in r[0].items()):
            moved[0] = True
        return r

    def count(s):
        return s.get(ctr[0]) if ctr else 0

    try:
        # Delayed feedback can disprove an apparently successful prefix.
        # Rejections apply to one exact history. Reuse inputs when needed.
        while presses < budget:
            k = len(prefix)
            key = tuple(prefix)
            cand = [i for i in order if i not in bad.get(key, set())]
            cand.sort(key=lambda i: (i in inert, i not in responsive, i in prefix))
            if replay:
                i = replay.pop(0)
            elif cand:
                i = cand[0]
            elif key in reset_by:
                i = reset_by.pop(key)
            else:
                ms["seq_feedback"] = f"no candidate left at step {k}"
                break
            s, p = press(i)
            if p.get("scene") != view or Puzzles.engine_solved(ag):
                break
            if ctr is None:
                inc = [a for a in s if s_prev.get(a) == 0 and s[a] == 1]
                if inc:
                    ctr = inc
            else:
                plausible = [a for a in ctr if s.get(a) in (0, k, k + 1)]
                ctr = [a for a in plausible if s.get(a) == k+1] or plausible or ctr
            v = count(s)
            ag.emit("seq_step", view=view, step=k, ctrl=i, obj=_kind(ctrls[i].get("model") or ctrls[i]["triangle"]),
                    count=v, presses=presses)
            if ctr and v == k + 1:
                prefix.append(i)
                responsive.add(i)
                inert.discard(i)
            else:
                replay.clear()
                bad.setdefault(key, set()).add(i)
                if ctr and k and v == 0:
                    reset_by[key] = i
                    responsive.add(i)
                    # The board reset. Replay only up to the nearest branch
                    # with an untried choice, skipping exhausted subtrees.
                    branch = prefix[:]
                    while branch and set(order) <= bad.get(tuple(branch), set()):
                        last = branch.pop()
                        bad.setdefault(tuple(branch), set()).add(last)
                    replay, prefix = branch, []
                elif v == k and i not in responsive:
                    inert.add(i)
            s_prev = s
    except Blocked:
        ms["seq_feedback"] = "blocked click"
    except Exception as e:                                 # mg_state gone = board closed (likely solved)
        ag.emit("seq_note", view=view, err=repr(e)[:160])
    o2 = ag.settle(max_s=5.0, min_s=1.0)
    for _ in range(4 if len(prefix) >= n else 0):        # let a win animation close the board
        if o2.view != view or not o2.mg or o2.used > o.used:
            break
        o2 = ag.settle(max_s=5.0, min_s=1.5)
    ag.emit("seq_done", view=view, order=[_kind(ctrls[i].get("model") or ctrls[i]["triangle"]) for i in prefix],
            presses=presses, now=o2.view, used=o2.used)
    if o2.view != view or not o2.mg or o2.used > o.used:
        ms["seq_feedback"] = f"solved: {len(prefix)} steps, {presses} presses"
        return o2
    if (not prefix and presses>=n and ms.get("deep") and not ms.get("_binary_probe")
            and not re.search(r"order|sequence",ms.get("help",""),re.I)):
        from .ea_clue_setting import probe_switches
        result = probe_switches(ag,o2,ms,ctrls)
        if result is not None:
            return result
    if presses and not moved[0]:
        ms["seq_feedback"] = "board ignores clicks (locked until something is done in play first)"
    ms.setdefault("seq_feedback", f"unsolved: {len(prefix)}/{n} steps, {presses} presses")
    return o2


@solver("*")
def clue_vlm(ag, o, ms):
    styles = {s for s, _ in (ms.get("style") or [])}
    if not (styles & CLUE_TYPES or CLUE_TEXT.search(ms.get("help") or "")):
        return o
    cm = ag.clue_memory()
    if not cm:
        ms["clue_vlm"] = "no vision model / clue memory"
        return o
    cm.wait_idle(60)                                   # captures queued on the way here
    if ms.get("clue_version") == cm.version and ms.get("clue_tries"):
        ms["clue_vlm"] = "no new clues since the last try"
        return o
    ms["clue_version"] = cm.version
    if not cm.d["clues"]:
        ms["clue_vlm"] = "clue memory empty"
        return o
    view = o.view
    tried = ms.setdefault("clue_tried", [])
    for trial in range(4):
        ctrls = controls(ag, o)
        if not ctrls:
            ms["clue_vlm"] = "no clickable controls on the board"
            return o
        img = cv2.imread(ag.lab.observe(settle=True)["image_path"])
        extra = _clue_images(cm)
        imgs = "".join(f"Image {i + 2} is the screen '{v}' where clues were seen.\n" for i, (v, _) in enumerate(extra))
        prompt = PROMPT.format(
            help=ms.get("help") or "", ctrl=", ".join(f"{i}: {_kind(c.get('model'))}" for i, c in enumerate(ctrls)),
            clues="\n".join(cm.lines(40)), imgs=imgs,
            tried=("These click lists were tried and did NOT solve it: " + "; ".join(map(str, tried[-6:])) + "\n")
            if tried else "")
        try:
            r = cm.vlm.ask(prompt, [annotate(img, ctrls)] + [im for _, im in extra], max_tokens=400,
                           tag="cluesolve", width=1024)
        except Exception as e:
            ms["clue_vlm"] = f"vision call failed: {e!r}"[:160]
            return o
        clicks = [int(i) for i in r.get("clicks") or [] if isinstance(i, (int, float)) and 0 <= int(i) < len(ctrls)]
        ag.emit("clue_plan", view=view, trial=trial, clue=r.get("clue_index"), clicks=clicks,
                conf=r.get("confidence"), why=str(r.get("why", ""))[:200], latency=r.get("_latency_s"))
        if not clicks or r.get("clue_index", -1) == -1 or clicks in tried:
            ms["clue_vlm"] = "no fitting clue" if not tried else f"{len(tried)} candidates failed"
            break
        tried.append(clicks)
        ms["clue_tries"] = ms.get("clue_tries", 0) + 1
        try:
            for i in clicks[:40]:
                ag.lab.click(*_xy(ctrls[i]))
                ag.lab.wait(0.7)
        except Blocked:
            continue
        o2 = ag.settle(max_s=4.0, min_s=1.0)
        ag.emit("clue_try", view=view, trial=trial, clicks=clicks, now=o2.view, used=o2.used)
        if o2.view != view or not o2.mg or o2.used > o.used:
            ms["clue_vlm"] = f"solved on candidate {trial + 1}"
            return o2
        o = o2
    return o


# ------------------------------------------------------------------------------- number codes through slots
DIGIT_HELP = re.compile(r"(?i)digit|code|number|combination|password|enter")


def _sm(s):
    return {k: v for k, v in s.items() if abs(v) < 100}


def _changed(a, b):
    a, b = _sm(a), _sm(b)
    return {k: (a[k], b[k]) for k in a if k in b and a[k] != b[k]}


def _press(ag, c):
    s0, _ = _state(ag)
    s1 = _press_read(ag, c, s0, max_s=1.6)
    return s0, s1


def _code_numbers(cm):
    """Prefer complete readings over incidental numbers in longer observations."""
    scores = {}
    for c in reversed(cm.d.get("clues", [])):
        if c.get("kind") not in ("number", "text"):
            continue
        value = str(c.get("value", "")).strip()
        parts = re.findall(r"\d+(?:[\s:.\-/]\d+)*", value)
        codes = [re.sub(r"\D", "", p) for p in parts]
        codes += re.findall(r"\d{2,8}", value)
        for code in dict.fromkeys(codes):
            if not 2 <= len(code) <= 8:
                continue
            isolated = len(parts)==1 and parts[0]==value and code==codes[0]
            quality = 3 if isolated else 2 if len(parts)==1 else 1
            if quality > scores.get(code,(0,0))[0]:
                scores[code] = (quality,1)
            elif quality == scores[code][0]:
                scores[code] = (quality,scores[code][1]+1)
    return sorted(scores,key=scores.get,reverse=True)


def numeric_task(ms):
    """Three-way evidence from the game's instruction. A code can be pictorial."""
    help_text = (ms.get("help") or "").lower()
    if re.search(r"\b(digits?|numbers?|numeric|numerical)\b", help_text):
        return True
    if re.search(r"\b(characters?|letters?|symbols?|pictures?|images?|colou?rs?|glyphs?|icons?)\b", help_text):
        return False
    return None


@solver("*")
def clue_digits(ag, o, ms):
    """A number from a clue set into the board's value slots, read in the engine state instead of the picture
    (Ep2 dot-matrix lock 12-14: the vision model could not read the lit-dot digits; arrows step the slot under a
    cursor, two more arrows move the cursor). General for slot boards: controls that step a value (+1 / -1) and
    controls that only move which slot the steppers act on. Every press is checked in the engine."""
    styles = {s for s, _ in (ms.get("style") or [])}
    evidence = numeric_task(ms)
    if evidence is False or not (styles & CODE_TYPES or DIGIT_HELP.search(ms.get("help") or "")):
        return o
    if evidence is None:
        cycles = [w["cycle"] for w in (ms.get("_wheels") or {}).values()]
        if len(cycles) < 2 or not all(len(c) == 10 and set(c) == set(range(10)) for c in cycles):
            ms["clue_digits"] = "no evidence of decimal slots"
            return o
    cm = ag.clue_memory()
    if not cm:
        return o
    if ms.get("_digits_model") and cm.pending():
        # The scene that supplied the missing evidence may still be in the vision queue.
        width = len(set(ms["_digits_model"][3].values()))
        deadline = time.monotonic() + 60
        while cm.pending() and time.monotonic() < deadline and not any(len(n) == width for n in _code_numbers(cm)):
            time.sleep(0.25)
    nums = _code_numbers(cm)
    has_counts = evidence is True and any(c.get("kind")=="count" for c in getattr(cm,"d",{}).get("clues",[]))
    if not nums and not has_counts:
        ms["clue_digits"] = "no number clue captured yet"
        return o
    if ms.get("digits_version") == cm.version:
        ms["clue_digits"] = "no new clues since the last try"
        return o
    view = o.view
    ctrls = controls(ag, o)
    if not 2 <= len(ctrls) <= 10:
        ms["clue_digits"] = f"{len(ctrls)} controls"
        return o
    try:
        _state(ag)
    except Exception as e:  # noqa: BLE001
        ms["clue_digits"] = f"no native board state: {e!r}"[:120]
        return o
    ms["digits_version"] = cm.version
    model = ms.get("_digits_model")
    if model:
        # 12-14 Ep2: a second visit relearned from a cursor parked at its end and found "1 control steps a value";
        # the board's controls do not change between visits, so the first learning is kept
        step, movers, cursor, slot_at, up = model
        steppers = [i for i in step if i not in movers]
    else:
        if ms.get("_digits_none") == _learn_key(o):
            # Ep5 bird dials 12-19: "0 controls step a value" relearned on three visits, 90 s each; the controls
            # only change when something is used or the inventory changes
            ms["clue_digits"] = "no control steps a value (learned earlier, nothing changed since)"
            ms["digits_version"] = None
            return o
        r = _digits_learn(ag, ctrls, ms, o)
        if r is None:
            if str(ms.get("clue_digits", "")).endswith("step a value"):
                ms["_digits_none"] = _learn_key(o)
            return o
        step, movers, cursor, slot_at, up = r
        steppers = [i for i in step if i not in movers]
    slots = sorted(set(slot_at.values()), key=lambda k: k if isinstance(k, int) else k[0] * 1000 + k[1])
    return _digits_enter(ag, o, ms, cm, nums, ctrls, view, step, movers, cursor, slot_at, up, steppers, slots)


def _digits_learn(ag, ctrls, ms, obs=None):
    """Which controls step a value slot, which move a cursor between slots, and the slot each cursor value selects.
    Learned from runs of presses read in the engine (12-14 Ep2 circuit device): a key that changes on at least two
    presses of a 4-press run is what the control steps (a highlight flag flips only on the first press of a run);
    a control whose stepped key differs between two rounds acts on whatever the cursor selects (a stepper), one
    whose key stays the same moves the cursor (or is a wheel with its own slot when nothing ever differs)."""
    def run(i, n=4):
        cnt, sg = {}, {}
        for _ in range(n):
            try:
                s0, s1 = _press(ag, ctrls[i])
            except Blocked:
                break
            for k, (v0, v1) in _changed(s0, s1).items():
                cnt[k] = cnt.get(k, 0) + 1
                sg[k] = sg.get(k, 0) + (1 if (v1 - v0) % 20 < 10 else -1)
        return {k: sg[k] for k, c in cnt.items() if c >= 2}          # summed direction over the run
    def probe(i):
        """the key a control steps right now: two presses, the key changed by the second (no first-press flags)"""
        try:
            _press(ag, ctrls[i])
            s0, s1 = _press(ag, ctrls[i])
        except Blocked:
            return None, 0
        ch = _changed(s0, s1)
        if not ch:
            return None, 0
        k = next(iter(ch))
        return k, (1 if (ch[k][1] - ch[k][0]) % 20 < 10 else -1)
    n = len(ctrls)
    seen = {i: {} for i in range(n)}                     # control -> {key it stepped: sign}
    for j in range(n):
        r = run(j)                                       # move whatever j moves as far as it goes
        if obs is not None and j<2:
            from .ea_observed_toggle import _gray, park_warning
            if ag.observe().view==obs.view and park_warning(ag,ms,_gray(ag),obs):
                ms["digits_version"] = None
                return None
        for k, sg in r.items():
            seen[j][k] = seen[j].get(k, 0) + sg          # direction = majority over every press seen (a cursor
                                                         # wrapping 3 -> 0 at its end is one press against many)
        for i in range(n):
            if i != j:
                k, sg = probe(i)
                if k is not None:
                    seen[i][k] = seen[i].get(k, 0) + sg
    acting = [i for i in range(n) if seen[i]]
    if len(acting) < 2:
        ms["clue_digits"] = f"{len(acting)} controls step a value"
        ag.say("  clue_digits: " + ms["clue_digits"])
        ms["digits_version"] = None
        return None
    # a control that stepped different keys after different other controls acts on a cursor-selected slot
    varies = [i for i in acting if len(seen[i]) > 1]
    ms["_digits_seen"] = {i: {str(k): v for k, v in seen[i].items()} for i in seen}
    step = {i: (list(seen[i]), 1 if sum(seen[i].values()) >= 0 else -1) for i in acting}
    if varies:
        steppers = varies
        movers = {i: step[i][1] for i in acting if i not in varies}
    else:
        steppers, movers = acting, {}
    if varies and not movers:
        ms["clue_digits"] = "steppers act on a moving slot but no cursor control found"
        ag.say("  clue_digits: " + ms["clue_digits"])
        ms["digits_version"] = None
        return None
    up = next((i for i in steppers if step[i][1] > 0), steppers[0])
    slot_at, cursor = {}, None
    if movers:
        cur_keys = set.intersection(*[set(step[j][0]) for j in movers])
        cursor = next(iter(cur_keys), step[next(iter(movers))][0][0])
        back = next((j for j, sg in movers.items() if sg < 0), None)
        fwd = next((j for j, sg in movers.items() if sg > 0), None)
        if back is None or fwd is None:
            ms["clue_digits"] = f"cursor moves one way only (movers {movers})"
            ag.say("  clue_digits: " + ms["clue_digits"])
            ms["digits_version"] = None
            return None
        for _ in range(12):                              # to the first slot
            b0, b1 = _press(ag, ctrls[back])
            if b1.get(cursor) == b0.get(cursor):
                break
        for _ in range(12):                              # walk: which key the stepper changes at each cursor value
            cv = _state(ag)[0].get(cursor)
            _, a1 = _press(ag, ctrls[up])
            _, a2 = _press(ag, ctrls[up])
            ch = [k for k, (v0, v1) in _changed(a1, a2).items() if k != cursor]
            if ch:
                slot_at[cv] = ch[0]
            b0, b1 = _press(ag, ctrls[fwd])
            if b1.get(cursor) == b0.get(cursor):
                break
    else:
        for i in steppers:                               # one stepper per slot (wheels)
            slot_at[i] = step[i][0][0]
    slots = sorted(set(slot_at.values()), key=lambda k: k if isinstance(k, int) else k[0] * 1000 + k[1])
    ms["_digits_model"] = (step, movers, cursor, slot_at, up)
    ms.pop("_digits_rejected", None)
    ag.emit("digits_learn", view=ag.observe().view, steppers=steppers, movers=movers, cursor=str(cursor),
            slots=[str(k) for k in slots])
    ag.say(f"  clue_digits: {len(slots)} value slots, {len(steppers)} steppers, {len(movers)} cursor controls")
    return step, movers, cursor, slot_at, up


def _digits_enter(ag, o, ms, cm, nums, ctrls, view, step, movers, cursor, slot_at, up, steppers, slots):
    # a lock that reads its slots as one number takes a shorter code with leading zeros (0374 == 374; Ep2 cash
    # register 12-14: 4 slots, clue 374); trailing zeros as a last resort
    cands = [n for n in nums if len(n) == len(slots)]
    tallies = []
    if (not movers and numeric_task(ms) is True and len(steppers)==len(slots)
            and hasattr(ag.lab,"observe") and getattr(cm,"d",{}).get("screens")):
        from .ea_tally import hypotheses
        tallies = hypotheses(ag,cm,view,len(slots))
        if tallies:
            ag.emit("tally_plan",view=view,first=tallies[:3],total=len(tallies))
            cands = tallies+cands
    if (not cands and len(slots) >= 2 and not ms.get("deep") and not getattr(ag, "focus_view", None)
            and ag.other_work(view)):
        # Give exploration a chance to supply a matching clue before inventing padding.
        ms["clue_digits"] = "waiting for a clue matching the observed slot count"
        ms["_explore_for_clue"] = True
        ms["clue_version"] = cm.version
        ms["deferred"] = True
        ms["defer_n"] = ms.get("defer_n", 0) + 1
        ms["deferred_epoch"] = ag.epoch
        ag.emit("defer_for_clue", view=view, slots=len(slots))
        return o
    cands += [n.zfill(len(slots)) for n in nums if len(n) < len(slots)]
    cands += [n.ljust(len(slots), "0") for n in nums if len(n) < len(slots)]
    if not cands:
        ms["clue_digits"] = f"{len(slots)} slots, no clue number with {len(slots)} digits (have {nums[:5]})"
        return o
    impossible = set()
    tried_codes = []
    rejected = ms.setdefault("_digits_rejected", [])
    pending = [s for s in dict.fromkeys(cands) if s not in rejected]
    for code in pending[:max(4,len(tallies))]:
        if any((k,int(ch)) in impossible for k,ch in zip(slots,code)):
            continue
        tried_codes.append(code)
        for _pass in range(3):                           # set, read back, fix what a missed press left wrong
            if any((k,int(ch)) in impossible for k,ch in zip(slots,code)):
                break
            for p, kslot in enumerate(slots):
                want = int(code[p])
                if movers:                                   # bring the cursor to this slot
                    cvs = [cv for cv, k in slot_at.items() if k == kslot]
                    for _ in range(12):
                        cur = _state(ag)[0].get(cursor)
                        if cur in cvs:
                            break
                        j = next((j for j, sg in movers.items() if (sg > 0) == (cvs[0] > cur)), next(iter(movers)))
                        _press(ag, ctrls[j])
                    si = up
                else:
                    si = next(i for i, k in slot_at.items() if k == kslot)
                visited = set()
                for _ in range(24):
                    value = _state(ag)[0].get(kslot)
                    if value == want:
                        break
                    if not movers and len(visited)>=2 and value in visited:
                        impossible.add((kslot,want))
                        break
                    try:
                        s0,s1 = _press(ag, ctrls[si])
                        if s0.get(kslot)!=s1.get(kslot):
                            visited.add(value)
                    except Blocked:
                        break
                    if ag.lab.call("mg_state", {}).get("solved"):
                        break
                if tallies and ag.observe().view!=view:
                    return ag.settle(max_s=2)
                if (kslot,want) in impossible:
                    break
            if [_state(ag)[0].get(k) for k in slots] == [int(ch) for ch in code] or \
                    ag.lab.call("mg_state", {}).get("solved"):
                break
        now = [_state(ag)[0].get(k) for k in slots]
        if now != [int(ch) for ch in code] and not ag.lab.call("mg_state", {}).get("solved"):
            ag.say(f"  clue_digits: slots read {now} after entering {code}")
        o2, ok = _board_solved(ag, o, view)
        ag.emit("digits_try", view=view, code=code, solved=ok, slots_now=now)
        if not ok and now == [int(ch) for ch in code] and not ms.get("gated"):
            rejected.append(code)
        ag.say(f"  clue_digits: tried {code} -> {'SOLVED' if ok else 'not solved'}")
        if ok:
            ms["clue_digits"] = f"solved with {code}"
            return o2
    ms["clue_digits"] = f"tried {len(tried_codes)} codes on {len(slots)} slots, not solved"
    return o
