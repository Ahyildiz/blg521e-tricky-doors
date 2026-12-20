"""clue_setting: one general mechanism for clue-set boards (knobs, dials, handles, wheels, levers, switches ...).
Nothing per puzzle: everything is measured on the board and matched against what the player saw elsewhere.

1. Gesture per control, learnt visually: click on the control, else an arc drag around its centre, else a straight
   drag; the gesture that changes the picture around the control is kept (the engine's hidden values are not used:
   on clue boards they can hold the answer).
2. States per control: the control is stepped with its gesture until its picture repeats; every distinct picture is
   one state (a contact-sheet row). A control ends where it started.
3. Clue: the vision model picks, from the episode's clue memory (screens seen on OTHER views), the screens that can
   encode the setting (as many objects as controls, same arrangement, or a list in order), then matches each
   control to one of its states from those screens (direction, colour, symbol, count, position), with alternatives.
4. Each candidate is set (closed loop: step until the control's picture equals the chosen state) and the ENGINE
   decides. A refusal banner on the first gesture (e.g. a missing precondition) parks the board for later.
"""
import collections
import itertools
import math
import re
import time

import cv2
import numpy as np

from .ea_cluesolve import BAD, CLUE_TEXT, _board_solved, _xy
from .ea_lab import Blocked
from .ea_puzzle import solver

PARK = (6, 512)            # cursor parking spot (screen edge, outside every board)
SAME = 1.5                 # % of pixels that changed clearly (grey > 30) below which two crops count as the same
                           # picture (a mean difference misses a thin pointer turning inside a big dial)
MAX_STATES = 16
LEARN_S = 420             # total time to learn a board's controls (a setting board has a few)

SELECT_PROMPT = (
    "Escape game. A puzzle board needs a secret setting. Help text: \"{help}\". The board has {n} controls in {r} "
    "row(s) x {c} column(s) (reading order). Screens the player saw elsewhere in this episode, with what was noticed "
    "there:\n{lines}\nWhich at most 3 screens most likely SHOW the setting (e.g. {n} similar objects in the same "
    "arrangement whose direction, colour, symbol, count or order could encode it, or a list of {n} items)? "
    "JSON only: {{\"screens\": [int], \"why\": str}}")

MATCH_PROMPT = (
    "Escape game puzzle. Help text: \"{help}\". Image 1 = the board; its {n} controls are numbered in reading order "
    "({r} row(s) x {c} column(s)). Image 2 = every state each control can take: row i = control i, tiles = its "
    "states, numbered. Images 3+ = enlarged crops of things seen ELSEWHERE in the game that may show the setting (best candidate first). Find in them the objects that "
    "encode it: usually {n} similar objects in the same arrangement (control in row r, column c takes what the object "
    "in row r, column c shows), or a grid pattern whose marked cells give the controls to switch, or {n} items in order. First describe each such object (where, and its direction as "
    "a clock position / colour / symbol / count), then pick for each control the state tile that matches. Tile "
    "numbers are only indices: if the controls show numbers, give the index of the tile whose pointer or window "
    "shows the wanted number, not the number itself. Give up to "
    "3 other plausible settings in alt. JSON only: {{\"objects\": [str], \"states\": [int], \"alt\": [[int]], "
    "\"source\": int, \"why\": str}}")


SUBJECT_LOCATE = (" The setting COUNTS {subject}: list every place on this screen where {subject} appear (drawn, "
                  "carved, painted or real, also single small ones) and say so in \"what\".")
SUBJECT_MATCH = (" The help asks for a COUNT of {subject}. In images 3+ count only {subject} (drawn, carved, painted or "
                 "real), nothing else. If the board shows a different kind of {subject} at each control, count each "
                 "kind separately and add up its count over ALL images 3+ (the same kind may appear in several). "
                 "List each counted {subject} in objects.")
_GENERIC = {"times", "values", "value", "digits", "digit", "steps", "step", "clicks", "moves", "turns", "points",
            "positions", "the", "a", "an", "each", "every", "all", "items", "objects", "things", "elements"}


def count_subject(help_txt):
    """What the board's own instruction says to count ("the number of birds drawn on ..." -> "bird"), or None.
    A count clue is about that thing, wherever it is pictured, not about any group with the board's layout
    (Ep5 bird dials 12-19: rock grooves, a hook's prongs and a landscape won on 1x3 layout fit, the three screens with
    bird drawings scored 0.3-0.4 and never reached the plan)."""
    m = re.search(r"\b(?:number|numbers|count|amount|quantity|how many)\s+(?:of\s+)?(?:the\s+)?([a-z]+)",
                  str(help_txt or "").lower())
    if not m or m.group(1) in _GENERIC:
        return None
    w = m.group(1)
    for suf, rep in (("ies", "y"), ("ches", "ch"), ("shes", "sh"), ("sses", "ss"), ("s", "")):
        if w.endswith(suf) and len(w) > len(suf) + 2:
            return w[:-len(suf)] + rep
    return w


def _mentions(text, stem):
    return bool(stem) and re.search(rf"\b{re.escape(stem)}", str(text or "").lower()) is not None


def _montage(crops, side=420):
    """Up to 4 crops in one 2 x 2 picture (keeps the vision call at 5 images)."""
    tiles = []
    for c in crops[:4]:
        f = side / max(c.shape[:2])
        t = cv2.resize(c, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        pad = np.zeros((side, side, 3), np.uint8)
        pad[:t.shape[0], :t.shape[1]] = t[:, :, :3]
        tiles.append(pad)
    while len(tiles) < 4:
        tiles.append(np.zeros((side, side, 3), np.uint8))
    return np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])


def plan_crops(regions, subject):
    """The crops shown to the plan model: the 3 best; for a count of a named thing, every candidate that pictures
    it (one per screen, up to 5), the 4th and later merged into one 2 x 2 image."""
    if not subject:
        return [cr for _, cr, _, _ in regions[:3]], [p for _, _, _, p in regions[:3]]
    hit, seen = [], set()
    for row in regions:
        src = str(row[3]).split("|")[0]
        if _mentions(row[2], subject) and src not in seen:
            hit.append(row)
            seen.add(src)
    rows = hit[:5]
    rows += [r for r in regions if all(r is not h for h in hit)][:max(0, 3 - len(rows))]
    crops = [cr for _, cr, _, _ in rows]
    if len(crops) > 3:
        crops = crops[:2] + [_montage(crops[2:])]
    return crops, [p for _, _, _, p in rows]


def _img(ag):
    ag.lab.move(*PARK)
    time.sleep(0.25)
    return cv2.imread(ag.lab.observe(settle=True)["image_path"])


def _crop(img, box):
    x0, y0, x1, y1 = box
    return img[y0:y1, x0:x1].astype(np.int16)


def _diff(a, b):
    """In colour, not grey: drum faces of different colours can be the same grey (Ep3 colour lock 12-13: drums with
    7 coloured faces learned as 2-3 states)."""
    return float(100.0 * np.mean(np.abs(a - b).max(axis=2) > 30)) if a.shape == b.shape else 99.0


RSAME = 0.6                # readouts: % of pixels whose colour changed clearly (a thin needle in a wide scale box)


def _rcrop(img, box):
    x0, y0, x1, y1 = box
    return img[y0:y1, x0:x1].astype(np.int16)


def _rdiff(a, b):
    """Colour difference for readouts: a red needle on a beige scale is nearly the same grey (Ep2 radio)."""
    return float(100.0 * np.mean(np.abs(a - b).max(axis=2) > 30)) if a.shape == b.shape else 99.0


def _banner(img):
    """Share of bright text pixels in the top band where the game prints its remarks."""
    band = cv2.cvtColor(img[18:110, 150:1386], cv2.COLOR_BGR2GRAY)
    return float(np.mean(band > 200))


def _box(c, img):
    b = c.get("bbox")
    x, y = map(int, _xy(c))
    half = 45
    if b and len(b) == 4:
        half = int(max(30, min(140, max(b[2] - b[0], b[3] - b[1]) / 2 + 10)))
    h, w = img.shape[:2]
    return (max(0, x - half), max(0, y - half), min(w, x + half), min(h, y + half)), half


REVERSE = {"arc": "arc_back", "arc_wide": "arc_back", "drag_right": "drag_left", "drag_down": "drag_up",
           "drag_right_half": "drag_left_half", "drag_down_half": "drag_up_half"}


def _gestures(c, half):
    x, y = _xy(c)
    rr = 0.6 * half

    def arc(a0, da, n=10):
        return [(x + rr * math.sin(math.radians(a0 + da * i / n)), y - rr * math.cos(math.radians(a0 + da * i / n)))
                for i in range(n + 1)]
    def click(lab):
        # _img parks the pointer away from the action. Restore hover before each press.
        lab.move(x, y)
        time.sleep(0.12)
        lab.click(x, y)

    return {
        "click": click,
        "arc": lambda lab: lab.path(arc(0, 40), step_s=0.04),
        "arc_wide": lambda lab: lab.path(arc(0, 75), step_s=0.04),
        "arc_back": lambda lab: lab.path(arc(0, -40), step_s=0.04),
        "arc_half": lambda lab: lab.path(arc(0, 25), step_s=0.04),
        "arc_half_back": lambda lab: lab.path(arc(0, -25), step_s=0.04),
        "arc_fine": lambda lab: lab.path(arc(0, 15), step_s=0.04),
        "arc_fine_back": lambda lab: lab.path(arc(0, -15), step_s=0.04),
        "drag_right": lambda lab: lab.path([(x + rr * i / 8, y) for i in range(9)], step_s=0.04),
        "drag_down": lambda lab: lab.path([(x, y + rr * i / 8) for i in range(9)], step_s=0.04),
        # half-length drags: a drag that turns a part by a fixed amount per length can skip every other position
        # (Ep1 knobs 12-13: drag_right gave 4-5 positions where the clue needs 8 directions)
        "drag_right_half": lambda lab: lab.path([(x + 0.5 * rr * i / 6, y) for i in range(7)], step_s=0.04),
        "drag_down_half": lambda lab: lab.path([(x, y + 0.5 * rr * i / 6) for i in range(7)], step_s=0.04),
        "drag_left": lambda lab: lab.path([(x - rr * i / 8, y) for i in range(9)], step_s=0.04),
        "drag_up": lambda lab: lab.path([(x, y - rr * i / 8) for i in range(9)], step_s=0.04),
        "drag_left_half": lambda lab: lab.path([(x - 0.5 * rr * i / 6, y) for i in range(7)], step_s=0.04),
        "drag_up_half": lambda lab: lab.path([(x, y - 0.5 * rr * i / 6) for i in range(7)], step_s=0.04),
    }


def changed_box(frames, ctrl, fallback):
    """Find the changing content within an action's hit area, which may extend past its centre."""
    bounds = ctrl.get("bbox")
    if not bounds or len(frames) < 3:
        return fallback
    h, w = frames[0].shape[:2]
    x, y, right, bottom = map(int, bounds)
    x, y = max(0, x), max(0, y)
    right, bottom = min(w, right), min(h, bottom)
    if right - x < 32 or bottom - y < 32:
        return fallback
    patches = [f[y:bottom, x:right] for f in frames]
    mask = (np.ptp(np.stack(patches), axis=0).max(axis=2) > 55).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if mask.mean() < .01 or mask.mean() > .7:
        return fallback
    left, top, width, height = cv2.boundingRect(mask)
    margin = max(5, int(.08 * max(width, height)))
    return (max(x, x+left-margin), max(y, y+top-margin),
            min(right, x+left+width+margin), min(bottom, y+top+height+margin))


def ambient_mask(frames, grow=9):
    """Pixels that change between frames taken with NO input (looping machinery, flames, water): a readout must not be
    built from them (Ep5 bird dials 12-19: a side vent that animates by itself was swept as a 60-position readout in
    both directions, for 420 s, and no dial was ever learned)."""
    if len(frames) < 2:
        return None
    g = [f.astype(np.int16) for f in frames]
    m = np.zeros(g[0].shape[:2], np.uint8)
    for x in g[1:]:
        if x.shape == g[0].shape:
            m |= (np.abs(x - g[0]).max(axis=2) > 30).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.dilate(m, np.ones((grow, grow), np.uint8)) if m.any() else None


def idle_frames(ag, looks=4, gap=0.4):
    """Frames of the board with no input, after a short settle (a needle can still swing after the last gesture)."""
    ag.lab.wait(0.6, floor=0.4)
    out = [_img(ag)]
    for _ in range(looks - 1):
        ag.lab.wait(gap, floor=0.7 * gap)
        out.append(_img(ag))
    return out


def regions(a, b, top=3, min_area=40):
    """Largest changed areas between two frames (outside banner and bottom bar): [[x0, y0, x1, y1, px]]."""
    if a is None or b is None or a.shape != b.shape:
        return []
    m = (np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2) > 30).astype(np.uint8)
    m[:120, :] = 0
    m[880:, :] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(m, np.ones((9, 9), np.uint8)))
    comps = sorted((st[i] for i in range(1, n) if st[i][4] >= min_area), key=lambda s: -s[4])[:top]
    return [[int(s[0]), int(s[1]), int(s[0] + s[2]), int(s[1] + s[3]), int(s[4])] for s in comps]


def probe_gesture(ag, c, name, img0, img1, box, look=1):
    """Diagnosis only (no decision uses it): what one gesture changed in the control's box and elsewhere, plus the
    before/after pair, so a control that moves by a gesture the learner does not register can be seen in the run."""
    try:
        d = _diff(_crop(img0, box), _crop(img1, box))
        ag.emit("set_gesture", control=c.get("triangle"), gesture=name, look=look, box=list(box),
                in_box=round(d, 2), same=SAME, elsewhere=regions(img0, img1))
        n = getattr(ag, "_setprobe_n", 0)
        if n < 48:
            ag._setprobe_n = n + 1
            out = ag.run_dir / "setprobe"
            out.mkdir(exist_ok=True)
            pair = cv2.hconcat([cv2.resize(img0, (768, 512)), cv2.resize(img1, (768, 512))])
            cv2.imwrite(str(out / f"{n:02d}_{c.get('triangle', 'ctrl')}_{name}_{look}.jpg"), pair)
    except Exception:  # noqa: BLE001
        pass


def reusable_readout(saved, image):
    if not saved or not saved.get("rstates"):
        return False
    patch = _rcrop(image, saved["readout"])
    return any(_rdiff(patch, old) <= RSAME for old in saved["rstates"])


def _inside(x, y, box):
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def _aliases(out):
    """[(k, k2)]: learned control k whose gesture's largest change lies outside k's own box and inside the box of
    another learned control k2 (k turns k2: one dimension, not two). k2 is not required to show its OWN largest change
    in its box: every learned control changed its box by construction, and its largest change can be a side vent
    (cw1219143428 handle2: largest region x1215-1279 y723-762). An alias never counts as k2."""
    def centre(k):
        m = k.get("moved") or []
        return ((m[0][0] + m[0][2]) / 2, (m[0][1] + m[0][3]) / 2) if m else None

    cand = []
    for k in out:
        p = centre(k)
        if p is None or _inside(p[0], p[1], k["box"]):
            continue
        hits = [k2 for k2 in out if k2 is not k and _inside(p[0], p[1], k2["box"])]
        if hits:
            cand.append((k, hits))
    alias_ids = {id(k) for k, _ in cand}
    res = []
    for k, hits in cand:
        real = [k2 for k2 in hits if id(k2) not in alias_ids]
        if real:
            res.append((k, real[0]))
    return res


def learn(ag, ctrls, partial=None, extra=None):
    """[{ctrl, box, gesture, states: [crop], cur}] for the controls that react; ('refused', ...) on a banner.
    extra (dict): extra["press"] = controls that set nothing themselves (no reaction, or only moving another
    control), to be pressed after a setting is made."""
    out = []
    inert = []
    sweeps = []                     # (index, k, readout box): swept after all controls are learned
    fam_g = {}                      # numbered control family (knob1, knob2...) -> gesture that worked on a sibling
    t_learn = time.time()
    for index, c in enumerate(ctrls):
        if time.time() - t_learn > LEARN_S:
            # Ep1 lock 2026-12-13: 12 sliding bolts at ~4 min each kept one board busy for an hour
            ag.say(f"  clue_setting: learning budget ({LEARN_S}s) used after {len(out)} of {len(ctrls)} controls")
            break
        img0 = _img(ag)
        if partial is not None and reusable_readout(partial.get(index), img0):
            k = dict(partial[index], ctrl=c)
            out.append(k)
            fam_g.setdefault(k["fam"], k["gesture"])
            ag.emit("readout_resume", index=index, positions=len(k["rstates"]))
            continue
        box, half = _box(c, img0)
        a0, ban0 = _crop(img0, box), _banner(img0)
        g_ok, best, tried_g = None, None, {}
        fam = re.sub(r"[\d_.]+$", "", c.get("triangle") or "")
        gs = list(_gestures(c, half).items())
        if fam in fam_g:                                    # the sibling's gesture first
            gs.sort(key=lambda t: t[0] != fam_g[fam])
        for name, g in gs:
            if name in ("arc_back", "arc_fine", "arc_fine_back", "arc_half", "arc_half_back", "drag_left", "drag_up", "drag_left_half",
                        "drag_up_half"):
                continue                                    # reverse gestures: used only to come back from a stop
            if fam in fam_g and name == fam_g[fam]:
                # a sibling reacts to this gesture: give it extra goes (dead zones, a turn absorbed at an end stop)
                moved = False
                for _ in range(3):
                    try:
                        g(ag.lab)
                    except Blocked:
                        break
                    ag.lab.wait(0.5, floor=0.35)
                    if _diff(a0, _crop(_img(ag), box)) > SAME:
                        moved = True
                        break
                if not moved:
                    try:
                        _gestures(c, half)["arc_back"](ag.lab)  # maybe parked at the far stop: try the other way
                        ag.lab.wait(0.5, floor=0.35)
                    except Blocked:
                        pass
                img0 = _img(ag)
                a0 = _crop(img0, box)
            try:
                g(ag.lab)
            except Blocked:
                continue
            ag.lab.wait(0.5, floor=0.35)
            img1 = _img(ag)
            probe_gesture(ag, c, name, img0, img1, box)
            if _banner(img1) > 0.01 and (_banner(img1) - ban0 > 0.01 or _diff(a0, _crop(img1, box)) <= SAME):
                try:
                    cv2.imwrite(str(ag.run_dir / f"refused_{c['triangle']}_{name}.png"), img1)
                except Exception:
                    pass
                ag.say(f"  clue_setting: banner after {name} on {c['triangle']} ({ban0:.3f} -> {_banner(img1):.3f})")
                return "refused", img1
            if _diff(a0, _crop(img1, box)) <= SAME:
                # a turn can be absorbed by the control's dead zone the first time: give it a second go
                g(ag.lab)
                ag.lab.wait(0.5, floor=0.35)
                img1 = _img(ag)
                probe_gesture(ag, c, name, img0, img1, box, look=2)
                if _diff(a0, _crop(img1, box)) <= SAME and name in REVERSE and name.startswith("arc"):
                    # a knob parked at its end stop only turns the other way (Ep2 radio 12-14: the hour knob at 12
                    # ignored every forward turn and was learned as a 3-state drag): step it backwards instead
                    gb = _gestures(c, half)[REVERSE[name]]
                    gb(ag.lab)
                    ag.lab.wait(0.5, floor=0.35)
                    img1 = _img(ag)
                    if _diff(a0, _crop(img1, box)) > SAME:
                        ag.say(f"  clue_setting: {c['triangle']} turns only backwards from here: learning it that way")
                        g, name = gb, REVERSE[name]
                if _diff(a0, _crop(img1, box)) <= SAME:
                    continue
            # this gesture changes the control: step it until the first picture comes back
            x0, y0, x1, y1 = box
            states, col = [a0, _crop(img1, box)], [img0[y0:y1, x0:x1].copy(), img1[y0:y1, x0:x1].copy()]
            frames = [img0, img1]
            stall, last = 0, states[-1]
            for _ in range(MAX_STATES):
                g(ag.lab)
                ag.lab.wait(0.45, floor=0.3)
                img = _img(ag)
                frames.append(img)
                st = _crop(img, box)
                if _diff(st, states[0]) <= SAME:
                    break
                if all(_diff(st, t) > SAME for t in states):
                    states.append(st)
                    col.append(img[y0:y1, x0:x1].copy())
                stall = stall + 1 if _diff(st, last) <= SAME else 0
                last = st
                if stall >= 3:
                    break                                   # an end stop: this way is used up
            # stopped at an end stop: the positions on the other side are reached by turning back (Ep2 radio 12-14:
            # the wander had left a knob at its clockwise stop, so a forward-only sweep found 2 of its 9 positions)
            rev = REVERSE.get(name)
            if stall >= 3 and rev:
                gb = _gestures(c, half)[rev]
                stall_b, last = 0, st
                for _ in range(MAX_STATES + len(states)):
                    gb(ag.lab)
                    ag.lab.wait(0.45, floor=0.3)
                    img = _img(ag)
                    frames.append(img)
                    st = _crop(img, box)
                    if all(_diff(st, t) > SAME for t in states):
                        states.append(st)
                        col.append(img[y0:y1, x0:x1].copy())
                    stall_b = stall_b + 1 if _diff(st, last) <= SAME else 0
                    last = st
                    if stall_b >= 3:
                        break
            tried_g[name] = len(states)
            # keep the gesture that reaches the most states (a coarse drag can skip positions a small turn reaches)
            if g_ok is None or len(states) > len(best[0]):
                g_ok, best = name, (states, col, frames)
            if len(states) >= 8 or (name == "click" and len(states) >= 3 and _diff(st, states[0]) <= SAME):
                break
        if g_ok is None:
            inert.append(c)                                 # reacts to nothing: maybe a press-to-check button
            continue
        fam_g.setdefault(fam, g_ok)
        states, col, frames = best
        moved = regions(frames[0], frames[1], top=1) if len(frames) > 1 else []
        if g_ok == "click" and len(frames) == len(states) + 1:
            box = changed_box(frames, c, box)
            states = [_crop(f, box) for f in frames[:-1]]
            col = [s.astype(np.uint8) for s in states]
        k = {"ctrl": c, "box": box, "gesture": g_ok, "half": half, "states": states, "col": col, "cur": 0,
             "fam": fam, "tried_g": dict(tried_g), "moved": moved,
             "closed_cycle": len(frames)==len(states)+1 and _diff(_crop(frames[-1],box),states[0])<=SAME}
        ag.emit("set_learn", control=c.get("triangle"), gestures=dict(tried_g), kept=g_ok)
        info = {}
        rb = _readout(frames, box, info=info)
        if info.get("scattered"):
            ag.emit("readout_scattered", control=c.get("triangle"), box=list(info["scattered"]))
        if rb:
            # what changes by itself is not the control's readout: mask it and look again
            try:
                amb = ambient_mask(idle_frames(ag))
            except Blocked:
                amb = None
            ag.emit("readout_box", control=c.get("triangle"), box=list(rb),
                    ambient_px=int(amb.sum()) if amb is not None else 0)
            if amb is not None:
                rb2 = _readout(frames, box, ignore=amb, info={})
                if rb2 != rb:
                    ag.emit("readout_ambient", control=c.get("triangle"), box=list(rb),
                            kept=list(rb2) if rb2 else None, ambient_px=int(amb.sum()))
                    ag.say(f"  clue_setting: readout {rb} of {c.get('triangle')} moves by itself"
                           + (f"; kept {rb2}" if rb2 else "; dropped"))
                rb = rb2
        out.append(k)
        if rb:
            sweeps.append((index, k, rb))
        else:
            ag.say(f"  clue_setting: control {c['triangle']} -> {g_ok}, {len(states)} states, no readout elsewhere")
    # a control whose gesture mainly moves ANOTHER learned control is not a setting of its own (Ep5 bird dials 12-19,
    # cw1219143428: the activate button's drag starts on the middle dial's disc and turned that dial; learned as a
    # 4-state 4th control, so every 3-value plan was discarded and the button was never pressed)
    aliases = _aliases(out)
    for k, k2 in aliases:
        ag.emit("set_alias", control=k["ctrl"].get("triangle"), moves=k2["ctrl"].get("triangle"),
                region=k["moved"][0][:4])
        ag.say(f"  clue_setting: {k['ctrl'].get('triangle')} only moves {k2['ctrl'].get('triangle')}: not a setting")
    gone = {id(k) for k, _ in aliases}
    out = [k for k in out if id(k) not in gone]
    sweeps = [s for s in sweeps if id(s[1]) not in gone]
    if extra is not None:
        # parts that set nothing themselves are pressed after a setting is made ("... and activate the mechanism")
        extra["press"] = (inert + [k["ctrl"] for k, _ in aliases])[:3]
    # readout sweeps only after EVERY control's gesture was learned, each with a fair share of what is left (Ep5 bird
    # dials 12-19, two runs: one control's three readout sweeps took the whole 420 s budget and the three dial handles
    # behind it in the list were never touched)
    for j, (index, k, rb) in enumerate(sweeps):
        left = LEARN_S - (time.time() - t_learn)
        share = max(30.0, left / (len(sweeps) - j))
        try:
            sweep_readout(ag, k, rb, deadline=time.time() + share)
        except Blocked:
            pass
        if partial is not None and k.get("rstates"):
            partial[index] = dict(k)
        ag.say(f"  clue_setting: control {k['ctrl']['triangle']} -> {k['gesture']}, {len(k['states'])} states"
               + (f", drives a readout with {len(k['rstates'])} positions" if k.get("rstates") else
                  f", readout box {rb} but no positions"))
    _family_consensus(ag, out)
    # a control whose pictures are one pointer moving on a circle is a dial: set it by angle (closed loop) instead of
    # counting gesture steps (Ep1 knobs 12-13: four identical 12-hour knobs learned as 12, 12, 6 and 5 states because
    # each gesture turned them by a different angle; the dial code existed but was never called)
    for k in out:
        # A repeatable press already supplies measured states. Do not replace their
        # pictures with synthetic rotations of the first one.
        if k["gesture"] == "click" or len(k.get("states") or []) < 3 or k.get("rstates"):
            continue
        try:
            if make_dial(k):
                n0 = len(k["states"])
                free = dial_positions(ag, k)
                cur = _dial_now(ag, k)
                k["cur"] = (int(np.argmin([abs((a_ - cur + 180) % 360 - 180) for a_ in k["angles"]]))
                            if cur is not None else 0)
                ag.emit("set_dial", control=k["ctrl"].get("triangle"), learned=n0, positions=len(k["angles"]),
                        free=bool(free), centre=[round(v, 1) for v in k["centre"]],
                        angles=[round(a_) for a_ in k["angles"]])
                ag.say(f"  clue_setting: {k['ctrl'].get('triangle')} is a dial ({n0} learned positions -> "
                       f"{len(k['angles'])}{', free' if free else ''})")
        except Exception as e:  # noqa: BLE001
            k["dial"] = False
            ag.say(f"  clue_setting: dial check failed {e!r:.100}")
    for k in out:                                     # one strip per control with every state it learned (diagnosis)
        try:
            cols = [c_ for c_ in k.get("col") or [] if c_ is not None and c_.size]
            if cols:
                h = min(c_.shape[0] for c_ in cols)
                strip = cv2.hconcat([cv2.resize(c_, (int(c_.shape[1] * h / c_.shape[0]), h)) for c_ in cols])
                cv2.imwrite(str(ag.run_dir / f"states_{k['ctrl'].get('triangle', 'ctrl')}_{k['gesture']}.png"), strip)
        except Exception:  # noqa: BLE001
            pass
    return out, None


def _restep(ag, k, name, wait=0.8):
    """Step control k with gesture `name` until its first picture returns; (states, col) or None."""
    c, box, half = k["ctrl"], k["box"], k["half"]
    g = _gestures(c, half).get(name)
    if g is None:
        return None
    x0, y0, x1, y1 = box
    img0 = _img(ag)
    states, col = [_crop(img0, box)], [img0[y0:y1, x0:x1].copy()]
    miss = 0
    for _ in range(MAX_STATES + 2):
        try:
            g(ag.lab)
        except Blocked:
            return None
        ag.lab.wait(wait, floor=0.5)
        img = _img(ag)
        st = _crop(img, box)
        if len(states) > 2 and _diff(st, states[0]) <= SAME:
            break
        if all(_diff(st, t) > SAME for t in states):
            states.append(st)
            col.append(img[y0:y1, x0:x1].copy())
            miss = 0
        else:
            miss += 1                       # a turn absorbed by a dead zone: keep going a little
            if miss >= 3:
                break
    return states, col


def _family_consensus(ag, out):
    """Controls of one numbered family (knob1..knob4) are the same kind of part. When one reached far more positions
    with another gesture, re-learn the poor ones with that gesture, slower (Ep1 knobs 12-13: one knob turned with
    'arc' through 12 positions, its three siblings kept 'drag_right' with 4-5 and could never match the clue)."""
    fams = collections.defaultdict(list)
    for k in out:
        if k.get("fam"):
            fams[k["fam"]].append(k)
    for fam, ks in fams.items():
        if len(ks) < 2:
            continue
        top = max(ks, key=lambda k: len(k["states"]))
        n_top = len(top["states"])
        for k in ks:
            if k is top or k["gesture"] == top["gesture"] or len(k["states"]) * 2 > n_top:
                continue
            r = _restep(ag, k, top["gesture"])
            ag.emit("set_family_relearn", control=k["ctrl"].get("triangle"), was=(k["gesture"], len(k["states"])),
                    to=(top["gesture"], len(r[0]) if r else None))
            if r and len(r[0]) > len(k["states"]):
                ag.say(f"  clue_setting: {k['ctrl'].get('triangle')} re-learned like its sibling: "
                       f"{top['gesture']}, {len(r[0])} states (was {k['gesture']}, {len(k['states'])})")
                k["gesture"], k["states"], k["col"] = top["gesture"], r[0], r[1]
                k["cur"] = _which(ag, k)


MAX_READOUT = 40


def graduation_score(frames):
    """Detect a moving indicator aligned to a repeating background scale."""
    if len(frames) < 4:
        return 0.
    gray = np.stack([cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in frames])
    bg = np.median(gray, axis=0).astype(np.float32)
    change = np.abs(gray - bg)
    best = 0.
    for vertical in (False, True):
        m = change.transpose(0,2,1) if vertical else change
        weights = np.maximum(m-18, 0).sum(axis=1)
        if weights.sum(axis=1).min() < 100:
            continue
        pos = (weights @ np.arange(weights.shape[1])) / weights.sum(axis=1)
        jumps = np.diff(pos)
        step = np.median(jumps)
        if abs(step)<5 or np.max(abs(jumps-step)) > abs(step)*.23:
            continue
        g = (bg.T if vertical else bg).copy()
        g -= g.mean(axis=1, keepdims=True)
        for stride in (1,2):
            d = round(abs(step)*stride)
            if d * 2 >= g.shape[1]:
                continue
            for shift in range(d-2,d+3):
                a,b = g[:,:-shift],g[:,shift:]
                best = max(best, float((a*b).mean() / max(1.,a.std()*b.std())))
    return best



def sweep_readout(ag, k, rb, cap=60, deadline=None):
    """A control that moves a pointer / counter elsewhere on the board: its states are the distinct READOUT pictures,
    stepped from one end stop to the other (fine steps both ways), or once round when the readout comes back to its
    first picture. A sweep that neither stops nor comes back is not a readout (see _sweep)."""
    g = _gestures(k["ctrl"], k["half"])
    if not k["gesture"].startswith("arc"):
        return                                         # a click/drag control: no way back, keep the picture states
    # the learned turn first (a detented knob ignores the fine turn: Ep2 radio 2026-12-13 found no readout), then fine
    pairs = [("arc", "arc_back"), ("arc_fine", "arc_fine_back")] if k["gesture"] == "arc" else \
        [("arc_fine", "arc_fine_back"), ("arc", "arc_back")]
    # every turn size, keeping the one that shows the most readout positions: a turn that moves 1.5 marks skips
    # every other one (Ep2 radio 12-14: the 40-degree turn reached 9 of the 13 minute marks, 15/25/40/50 never)
    best = None
    for fw, bw in pairs + [("arc_half", "arc_half_back")]:
        if deadline is not None and time.time() > deadline:
            ag.emit("readout_sweep_time", control=k["ctrl"].get("triangle"), gesture=fw)
            break
        if fw in g and bw in g:
            k.pop("rstates", None)
            res = _sweep(ag, k, rb, g, fw, bw, cap, deadline)
            if res == "unbounded":
                # a different turn size does not make a box that changes at every step stop or repeat (Ep5 bird
                # dials 12-19: 60/60 for arc_fine, arc and arc_half, alignment 0.0, ~140 s each)
                ag.emit("readout_unbounded", control=k["ctrl"].get("triangle"), gesture=fw, box=list(rb),
                        reverse=k.get("reverse_steps"), cap=cap)
                ag.say(f"  clue_setting: readout {rb} of {k['ctrl'].get('triangle')} never stops or repeats "
                       f"({fw}, {cap} steps each way): not a readout")
                k.pop("rstates", None)
                break
            if k.get("rstates"):
                score = graduation_score(k["rcol"])
                k["graduated"] = score >= .55
                ag.emit("readout_sweep",gesture=fw,positions=len(k["rstates"]),
                        reverse=k["reverse_steps"],alignment=round(score,3))
                def rank(s):
                    n = len(s["rstates"])
                    return s["graduated"], n, s["reverse_steps"]==n-1
                if best is None or rank(k) > rank(best):
                    best = {key: k[key] for key in ("readout", "rstates", "rcol", "linear", "fw", "bw",
                                                  "graduated","reverse_steps")}
    if best:
        k.update(best)
        ag.say(f"  clue_setting: readout turn {best['fw']} shows {len(best['rstates'])} positions")


def _sweep(ag, k, rb, g, fw, bw, cap, deadline=None):
    """Turn back to a stop, then forward to the other stop. Returns "stopped" (end stop or no effect), "wrapped"
    (the readout came back to its first picture: one full turn), "time" (deadline) or "unbounded" (neither way ever
    stopped or came back: the box changes at every step, so it is not a readout of this control)."""
    def late():
        return deadline is not None and time.time() > deadline

    still = 0
    k["reverse_steps"] = 0
    im = _img(ag)
    start = _rcrop(im, rb)
    back_end = False
    for i in range(cap):                               # back to the start stop
        if late():
            return "time"
        a = _rcrop(im, rb)
        g[bw](ag.lab)
        ag.lab.wait(0.35, floor=0.25)
        im = _img(ag)
        cur = _rcrop(im, rb)
        if _rdiff(a, cur) <= RSAME:
            still += 1
            if still >= 2:
                back_end = True
                break
        else:
            still = 0
        if not still:
            k["reverse_steps"] += 1
        if i >= 3 and _rdiff(cur, start) <= RSAME:
            back_end = True                            # came round to where it began: no stop this way
            break
    st, rc, still = [], [], 0
    x0, y0, x1, y1 = rb
    end = None
    for step in range(cap):                            # forward to the other stop
        if late():
            return "time"
        if step:
            im = _img(ag)
        s = _rcrop(im, rb)
        if not st or _rdiff(s, st[-1]) > RSAME:
            if len(st) >= 3 and _rdiff(s, st[0]) <= RSAME:
                end = "wrapped"                        # one full turn: every position seen once
                break
            st.append(s)
            rc.append(im[y0:y1, x0:x1].copy())
            still = 0
        else:
            still += 1
            if still >= (2 if len(st) > 1 else 5):
                end = "stopped"                        # end stop or an ineffective gesture
                break
        g[fw](ag.lab)
        ag.lab.wait(0.35, floor=0.25)
    if end is None and not back_end:
        return "unbounded"
    if len(st) >= 3:
        # set_state steps fw/bw by index either way, which also works on a readout that wraps round
        k.update(readout=rb, rstates=st, rcol=rc, linear=True, fw=fw, bw=bw, wraps=end == "wrapped")
    return end or "stopped"


def _rwhich(ag, k):
    s = _rcrop(_img(ag), k["readout"])
    return int(np.argmin([_rdiff(s, t) for t in k["rstates"]]))


READOUT_MAX_AREA = 0.35 * 1536 * 760   # a readout is one local indicator, not most of the board


def _readout(frames, box, pad=14, ignore=None, info=None):
    """Box of what the control changes OUTSIDE itself while it steps (pointer, counter, lamp), or None.
    ignore = mask of pixels that change with no input (ambient_mask). A box spanning most of the board is changes
    scattered all over it (side machinery that moves once after a gesture and then rests), not a readout: None, and
    info["scattered"] = that box (Ep5 bird dials 12-19, cw1219143428: every control's readout box was the whole board
    (135, 209, 1397, 851), four sweeps ran out of time, ~310 s, no positions)."""
    # colour difference, not grey: a red needle on a beige scale is nearly the same grey (Ep2 radio 2026-12-13)
    g = [f.astype(np.int16) for f in frames]
    m = np.zeros(g[0].shape[:2], np.uint8)
    for x in g[1:]:
        m |= (np.abs(x - g[0]).max(axis=2) > 30).astype(np.uint8)
    if ignore is not None and ignore.shape == m.shape:
        m[ignore > 0] = 0
    x0, y0, x1, y1 = box
    m[max(0, y0 - 25):y1 + 25, max(0, x0 - 25):x1 + 25] = 0          # the control itself
    m[:120, :] = 0                                                   # the remark banner
    m[880:, :] = 0                                                   # the bottom bar
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero(m)
    if len(xs) < 150:
        return None
    h, w = m.shape
    bx = (max(0, int(np.percentile(xs, 1)) - pad), max(0, int(np.percentile(ys, 1)) - 3 * pad),
          min(w, int(np.percentile(xs, 99)) + pad), min(h, int(np.percentile(ys, 99)) + 3 * pad))
    area = (bx[2] - bx[0]) * (bx[3] - bx[1])
    if area > READOUT_MAX_AREA:
        if info is not None:
            info["scattered"] = bx
        return None
    return bx if area > 1500 else None


VALUES_PROMPT = (
    "Each numbered strip shows the SAME indicator (a scale with a pointer/needle/marker, a counter or a display) at a "
    "different setting. Read the value it indicates in each strip: the number on the scale under the pointer (if "
    "there are two rows of numbers, the one the pointer crosses), or the number shown. JSON only: "
    "{\"values\": [number or null, one per strip in order], \"unit\": str}")

NUMBERS_PROMPT = (
    "Escape game puzzle. Help text: \"{help}\". Its controls set numbers; they can take these values:\n{ctrls}\n"
    "Things the player noticed elsewhere in this episode (kind | value | where):\n{lines}\n"
    "Which values should the controls be set to? Think about what the numbers mean together (e.g. hour and minutes "
    "of a time shown by a clock, a date, a code, a count, a frequency). Only use clues whose values can ALL be shown on "
    "these controls. If several objects could hold the answer (several clocks, dates, codes), give one setting per "
    "candidate object instead of one guess. Rank up to 8 plausible settings, best first; "
    "each setting lists one value per control in the order given; sources = the [line numbers] the best setting "
    "rests on. JSON only: {{\"settings\": [[number]], \"sources\": [int], \"why\": str}}")

REREAD_PROMPT = (
    "Escape game. A puzzle (help text: \"{help}\") needs numbers that these screens may show. Look closely and list "
    "every clock, gauge, display, counter, sign or written number visible, each with its label or position and its "
    "exact reading (a clock as h:mm: read the short hour hand and the long minute hand separately). JSON only: "
    "{{\"readings\": [str]}}")


def read_values(cm, k):
    """Numbers each state of a readout control shows (VLM over a strip stack), or None."""
    tiles = []
    cols = k.get("rcol") or k["col"]
    for i, c in enumerate(cols):
        t = c.copy()
        if t.shape[1] > 900:
            t = cv2.resize(t, (900, int(t.shape[0] * 900 / t.shape[1])))
        t = cv2.copyMakeBorder(t, 4, 4, 70, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(t, str(i), (8, t.shape[0] // 2 + 12), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 200), 3)
        tiles.append(t)
    w = max(t.shape[1] for t in tiles)
    stack = np.vstack([cv2.copyMakeBorder(t, 0, 0, 0, w - t.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
                       for t in tiles])
    try:
        ans = cm.vlm.ask(VALUES_PROMPT, [stack], max_tokens=400, tag="readout", width=1100)
    except Exception:
        return None
    v = ans.get("values")
    if not isinstance(v, list) or len(v) != len(cols):
        return None
    v = [float(x) if isinstance(x, (int, float)) else None for x in v]
    return v if sum(x is not None for x in v) >= max(2, 0.7 * len(v)) else None


def number_plans(cm, kn, help_txt, log=print, notes=(), wants=None):
    """Settings (state indices) from clue memory when every control drives a numbered readout."""
    vals = []
    for k in kn:
        if not k.get("readout"):
            return []
        if k.get("values") is None:
            k["values"] = read_values(cm, k)
        if not k["values"]:
            return []
        vals.append(k["values"])
    ctrls = "\n".join(f"control {i}: {sorted({x for x in v if x is not None})}" for i, v in enumerate(vals))
    seen, lines, src = set(), [], []
    for c in cm.d.get("clues", []):
        ln = f"{c.get('kind')} | {str(c.get('value'))[:160]} | {str(c.get('where'))[:60]}"
        if ln not in seen:
            seen.add(ln)
            lines.append(ln)
            src.append(c)
    lines, src = lines[-220:], src[-220:]

    def plan(extra=(), mt=900):
        ls = [f"careful reading | {x}" for x in extra] + lines
        return cm.vlm.ask(NUMBERS_PROMPT.format(help=help_txt, ctrls=ctrls,
                                                lines="\n".join(f"[{i}] {x}" for i, x in enumerate(ls))), [],
                          max_tokens=mt, tag="numbers", width=800), len(extra)
    try:
        ans, off = plan([f"noted while exploring: {n}" for n in list(notes)[-15:]])
    except Exception as e:
        # a long list of settings runs past the token limit and the JSON is cut off (Ep2 radio 12-14 04:37): once
        # more with room, then with the last clue lines only
        log(f"  clue_setting: number plan failed {e!r}"[:140])
        try:
            ans, off = plan([f"noted while exploring: {n}" for n in list(notes)[-15:]], mt=2000)
        except Exception as e2:
            log(f"  clue_setting: number plan failed again {e2!r}"[:140])
            lines, src = lines[-80:], src[-80:]
            try:
                ans, off = plan([], mt=2000)
            except Exception as e3:
                # salvage the settings the answer listed before it broke off (a cut-off "why" or a repeating list)
                txt = str(getattr(e3, "text", "") or getattr(e2, "text", "") or getattr(e, "text", ""))
                log(f"  clue_setting: broken answer tail {txt[-160:]!r}")
                got = []
                for m_ in re.finditer(r"\[\s*(-?\d+(?:\.\d+)?(?:\s*,\s*-?\d+(?:\.\d+)?)*)\s*\]", txt):
                    v_ = [float(x) for x in m_.group(1).split(",")]
                    if len(v_) == len(kn) and v_ not in got:
                        got.append(v_)
                if not got:
                    return []
                ans, off = {"settings": got[:8], "sources": [], "why": "salvaged from a broken answer"}, 0
                log(f"  clue_setting: salvaged settings {got[:8]}")
    # notes are taken in passing and are often a step off (a clock read as 10:25 that shows 12:30): look again,
    # closely, at the screens the plan rests on, then plan once more with those careful readings first
    imgs, paths = [], []
    for i in (ans.get("sources") or []):
        # the plan's line numbers count the `off` noted lines put in front of the clue lines (12-13: without this
        # shift the careful re-read looked at the wrong screens, a coin counter instead of the London clock)
        if isinstance(i, int):
            i -= off
        if isinstance(i, int) and 0 <= i < len(src):
            p = src[i].get("image")
            im = cv2.imread(str(p)) if p and p not in paths else None
            if im is not None:
                imgs.append(im)
                paths.append(p)
        if len(imgs) >= 3:
            break
    if not imgs:
        # the plan rested on notes only (they carry no picture; Ep2 radio 12-13 21:40: no re-read, blind settings):
        # look closely at the clue screens whose text holds the most numbers instead
        # ... that fit the controls: about as many numbers as there are controls, each within some control's range
        # (Ep2 radio 12-14 07:19: "most numbers" picked calendars, 31 numbers a line, and the clocks were never read)
        lo_v = min(min(x for x in v if x is not None) for v in vals)
        hi_v = max(max(x for x in v if x is not None) for v in vals)

        def fits(j):
            nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", lines[j].split("|")[1] if "|" in lines[j] else lines[j])]
            if not nums or len(nums) > 2 * len(vals) + 1:
                return -1.0
            return sum(lo_v <= x <= hi_v for x in nums) / len(nums) + 0.1 * min(len(nums), len(vals))
        order = sorted(range(len(src)), key=lambda j: -fits(j))
        order = [j for j in order if fits(j) > 0.5]
        for j in order:
            p = src[j].get("image")
            if not p or p in paths or not re.search(r"\d", lines[j]):
                continue
            im = cv2.imread(str(p))
            if im is not None:
                imgs.append(im)
                paths.append(p)
            if len(imgs) >= 3:
                break
    if imgs:
        try:
            rr = cm.vlm.ask(REREAD_PROMPT.format(help=help_txt), imgs, max_tokens=900, tag="reread", width=1400)
            extra = [x for x in (rr.get("readings") or []) if isinstance(x, str)]
            if extra:
                log(f"  clue_setting: careful readings {extra[:6]}"[:240])
                ans2, _ = plan(extra + [f"noted while exploring: {n}" for n in list(notes)[-15:]])
                first = [x for x in (ans2.get("settings") or []) if isinstance(x, list)]
                ans["settings"] = first + [x for x in (ans.get("settings") or []) if x not in first]
                ans["why"] = ans2.get("why", ans.get("why"))
        except Exception as e:
            log(f"  clue_setting: careful reading failed {e!r}"[:140])
    log(f"  clue_setting: controls read {ctrls.replace(chr(10), '; ')[:160]} -> settings {ans.get('settings')} | "
        f"{str(ans.get('why', ''))[:120]}")
    def fit(st):
        idx = []
        for want, v in zip(st, vals):
            if not isinstance(want, (int, float)):
                return None
            d = [abs(x - want) if x is not None else 1e9 for x in v]
            j = int(np.argmin(d))
            # a value read off a needle is a few units off: within half the gap to the next position it still means
            # that position (Ep2 radio 12-14: the minute knob read 52 for the 55 stop, 5 % allowed 2.75, every plan
            # with 55 minutes was dropped)
            known = sorted(x for x in v if x is not None)
            vj = v[j]
            nb = [x for x in known if (x > vj if want > vj else x < vj)]
            gap = abs((min(nb) if want > vj else max(nb)) - vj) if nb else 0.0     # to the next stop on that side
            if d[j] > max(1.0, 0.05 * abs(want), 0.5 * gap):
                return None                         # that value is not reachable on this control
            idx.append(j)
        return idx

    plans, swapped = [], []
    for st in ans.get("settings") or []:
        if not isinstance(st, list) or len(st) != len(kn):
            continue
        idx = fit(st)
        if idx is not None:
            plans.append(idx)
            if wants is not None:
                wants.setdefault(tuple(idx), []).append([float(x) for x in st])
        # the clue's numbers may belong to the controls in another order (Ep2 radio 12-13 23:19: hours were put on
        # the 0-60 knob and minutes on the 1-8 one): every order whose values each control can show is a plan too
        if len(st) <= 4:
            for perm in itertools.permutations(range(len(st))):
                if list(perm) == list(range(len(st))):
                    continue
                idx2 = fit([st[i] for i in perm])
                if idx2 is not None and idx2 not in plans and idx2 not in swapped:
                    swapped.append(idx2)
                if idx2 is not None and wants is not None:
                    wants.setdefault(tuple(idx2), []).append([float(st[i]) for i in perm])
    if swapped:
        log(f"  clue_setting: {len(swapped)} plans from the same numbers in another control order")
    return plans + swapped


def _which(ag, k):
    s = _crop(_img(ag), k["box"])
    d = [_diff(s, t) for t in k["states"]]
    return int(np.argmin(d))


# ---------------------------------------------------------------- rotary dials
# A knob that turns freely is badly served by "repeat one gesture and list the pictures": a short turn is swallowed
# by its dead zone, a long one skips positions. If every picture a control showed is the first picture rotated about
# the control's centre, it is a dial: its states become 12 clock steps, its angle is measured by rotating the first
# picture until it fits, and it is set with turns corrected by that measurement (closed loop).

def _rot(img, deg):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), -deg, 1.0)          # clockwise positive
    return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)


def _disc(shape, frac=0.62):
    h, w = shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    return (xx - w / 2) ** 2 + (yy - h / 2) ** 2 <= (frac * min(w, h) / 2) ** 2


def _tip(face, cur):
    """Centre of the strongest local change against the dial face (the pointer's tip mark), or None."""
    d = np.abs(np.asarray(cur, np.float32) - np.asarray(face, np.float32))
    if d.ndim == 3:
        d = d.max(axis=2)
    thr = max(60.0, float(np.percentile(d, 99.5)) * 0.6)
    m = d > thr
    if int(m.sum()) < 6:
        return None
    ys, xs = np.nonzero(m)
    w = d[m]
    return float((xs * w).sum() / w.sum()), float((ys * w).sum() / w.sum())


def _circle(pts):
    p = np.array(pts, np.float64)
    A = np.c_[p[:, 0], p[:, 1], np.ones(len(p))]
    b = -(p[:, 0] ** 2 + p[:, 1] ** 2)
    D, E, F = np.linalg.lstsq(A, b, rcond=None)[0]
    cx, cy = -D / 2, -E / 2
    r = math.sqrt(max(cx * cx + cy * cy - F, 0.0))
    return cx, cy, r


def _pointer(k, cur):
    """Clockwise angle (deg, 0 = up) of the dial's tip mark around its turning centre, or None."""
    t = _tip(k["face"], cur)
    if t is None:
        return None
    cx, cy = k["centre"]
    return math.degrees(math.atan2(t[0] - cx, -(t[1] - cy))) % 360


def make_dial(k):
    """A control is a dial when its pictures show one tip mark moving on a circle: its states become 12 clock
    hours, measured from the tip around the circle's centre."""
    st = k["states"]
    if len(st) < 3:
        return False
    face = np.median(np.stack(st), 0)
    tips = [_tip(face, s_) for s_ in st]
    if any(t is None for t in tips):
        return False
    cx, cy, r = _circle(tips)
    size = max(st[0].shape)
    res = [abs(math.hypot(x - cx, y - cy) - r) for x, y in tips]
    if not (0.12 * size < r < 0.6 * size) or max(res) > 0.12 * r:
        return False
    k["dial"], k["face"], k["centre"] = True, face, (cx, cy)
    angs = [_pointer(k, s_) for s_ in st]
    if len({int(a // 15) for a in angs}) < 0.75 * len(angs):
        k["dial"] = False
        return False
    k["learned_angles"] = angs
    k["col0"] = k["col"][0] if k.get("col") else (st[0].astype(np.uint8) if st[0].ndim == 3 else cv2.cvtColor(st[0].astype(np.uint8), cv2.COLOR_GRAY2BGR))
    return True


def dial_positions(ag, k):
    """Free dial (any hour reachable) or one that snaps to the positions it showed: try to stop it half-way
    between two learned positions. States become the reachable angles, pictures the first picture turned there."""
    angs = sorted(k["learned_angles"])
    gaps = [(angs[(i + 1) % len(angs)] - angs[i]) % 360 for i in range(len(angs))]
    i = int(np.argmax(gaps))
    mid = (angs[i] + gaps[i] / 2) % 360
    free = gaps[i] > 45 and set_angle(ag, k, mid, tol=14)
    a0 = k["learned_angles"][0]
    if free:
        k["angles"] = [30.0 * j for j in range(12)]
        k["states"] = [_rot(k["states"][0], a - a0) for a in k["angles"]]
        k["col"] = [_rot(k["col0"], a - a0) for a in k["angles"]]
    else:
        # State 0 is the stop nearest 12 o'clock, then clockwise, and each tile is the picture really seen there.
        # Ep5 bird dials 12-19 (cw1219152615): sorting by angle put the middle dial's "1" (356 deg) last, so its
        # state j showed j+2 while its siblings showed j+1; and the tiles were the first picture rotated, which
        # turns the printed numbers with the pointer, so the plan model could not see which number a tile meant.
        start = min(range(len(angs)), key=lambda q: min(angs[q] % 360, 360 - angs[q] % 360))
        k["angles"] = angs[start:] + angs[:start]
        learned = k["learned_angles"]
        cols = k.get("col") or []
        st0, col_by = [], []
        for a in k["angles"]:
            q = learned.index(a)
            st0.append(k["states"][q])
            col_by.append(cols[q] if q < len(cols) and cols[q] is not None else _rot(k["col0"], a - a0))
        k["states"], k["col"] = st0, col_by
    k["hours"] = [round(a / 30.0, 1) % 12 for a in k["angles"]]
    return free


def _dial_now(ag, k):
    return _pointer(k, _crop(_img(ag), k["box"]))


def panel_closed(ag,view):
    if not view:
        return False
    from .ea_puzzle import Puzzles
    return ag.observe().view!=view or Puzzles.engine_solved(ag)


def set_angle(ag, k, want, tol=12, view=None):
    """Turn dial k until its tip points to `want` degrees (clockwise from up), correcting after every turn.
    A dial often swallows the first part of a turn (dead zone) or lags behind the pointer: the extra turn needed
    is learned per dial from how far each turn really moved it."""
    x, y = _xy(k["ctrl"])
    if k.get("centre") is not None:                    # the measured pivot (Ep1 knobs: it sits low in the click box)
        x, y = k["box"][0] + k["centre"][0], k["box"][1] + k["centre"][1]
    rr = 0.6 * k["half"]
    cur = _dial_now(ag, k)
    for _ in range(12):
        if cur is None:
            return False
        d = (want - cur + 180) % 360 - 180
        if abs(d) <= tol:
            return True
        dead = k.get("dead", 0.0)
        turn = d + math.copysign(dead, d)
        turn = max(-300.0, min(300.0, turn))
        a0 = cur + (90 if d > 0 else -90)                 # grab the face away from the pointer
        n = max(4, int(abs(turn) / 8))
        pts = [(x + rr * math.sin(math.radians(a0 + turn * i / n)), y - rr * math.cos(math.radians(a0 + turn * i / n)))
               for i in range(n + 1)]
        if panel_closed(ag,view):
            return False
        ag.lab.path(pts, step_s=0.04)
        ag.lab.wait(0.45, floor=0.3)
        new = _dial_now(ag, k)
        if new is None:
            return False
        moved = (new - cur + 180) % 360 - 180
        if abs(moved) < 0.5 * abs(d) and math.copysign(1, moved) == math.copysign(1, d) or abs(moved) < 5:
            k["dead"] = min(180.0, dead + max(20.0, abs(d) - abs(moved)))
        elif abs(moved) > abs(d) + tol:
            k["dead"] = max(0.0, dead - (abs(moved) - abs(d)))
        cur = new
    return abs((want - cur + 180) % 360 - 180) <= tol


def set_dial(ag, k, j, view=None):
    return set_angle(ag, k, k["angles"][j], tol=12 if len(k["angles"]) >= 12 else 25,view=view)


def set_state(ag, k, j, view=None):
    """Step the control until its picture is state j (closed loop)."""
    if k.get("dial"):
        if set_dial(ag, k, j, view):
            return True
        # the turn around the pivot did not take (a knob that only follows its own gesture): step it with the
        # gesture it was learned with, judged by the pointer's angle
        g = _gestures(k["ctrl"], k["half"]).get(k["gesture"])
        want = k["angles"][j]
        tol = 14 if len(k["angles"]) >= 12 else 25
        for _ in range(14 if g else 0):
            if panel_closed(ag,view):
                return False
            cur = _dial_now(ag, k)
            if cur is not None and abs((want - cur + 180) % 360 - 180) <= tol:
                return True
            g(ag.lab)
            ag.lab.wait(0.45, floor=0.3)
        cur = _dial_now(ag, k)
        return cur is not None and abs((want - cur + 180) % 360 - 180) <= tol
    if k.get("linear"):
        g = _gestures(k["ctrl"], k["half"])
        visits = collections.Counter()
        for _ in range(3 * len(k["rstates"]) + 4):
            cur = _rwhich(ag, k)
            if cur == j:
                return True
            visits[cur] += 1
            if visits[cur] > 4:
                return False
            g[k["fw"] if cur < j else k["bw"]](ag.lab)
            ag.lab.wait(0.35, floor=0.25)
        return _rwhich(ag, k) == j
    g = _gestures(k["ctrl"], k["half"])[k["gesture"]]
    for _ in range(len(k["states"]) + 2):
        if _which(ag, k) == j:
            return True
        g(ag.lab)
        ag.lab.wait(0.45, floor=0.3)
    return _which(ag, k) == j


def set_value(ag, k, w):
    """Set a readout control to value w that lies between two learned stops (the learned gesture moves it in
    coarse steps: Ep2 radio minute stops 0/3/11/20/29/36/43/52/60, the clock says 55): set the two stops either
    side, measure the knob's angle at each, and turn it to the angle in between (the player turns the knob freely;
    the run that solved it did so with 90-degree turns)."""
    vals = k.get("values") or []
    known = [(x, i) for i, x in enumerate(vals) if x is not None]
    if not known:
        return False
    j = min(known, key=lambda t: abs(t[0] - w))[1]
    if abs(vals[j] - w) <= 1.0:
        return set_state(ag, k, j)
    side = [(x, i) for x, i in known if (x > w if vals[j] < w else x < w)]
    if "_dv" not in k:
        kk = {key: v for key, v in k.items() if key not in ("dial", "rstates", "linear")}
        k["_dv"] = kk if make_dial(kk) else None
    kk = k["_dv"]
    if kk is None or not side:
        return set_state(ag, k, j)
    j2 = min(side, key=lambda t: abs(t[0] - w))[1]
    set_state(ag, k, j)
    a1 = _dial_now(ag, kk)
    set_state(ag, k, j2)
    a2 = _dial_now(ag, kk)
    if a1 is None or a2 is None:
        return set_state(ag, k, j)
    d = (a2 - a1 + 180) % 360 - 180
    tgt = (a1 + d * (w - vals[j]) / (vals[j2] - vals[j])) % 360
    return set_angle(ag, kk, tgt, tol=max(3.0, abs(d) / 6))


def sheet(ag, kn):
    rows = []
    img = _img(ag)
    for k in kn:
        x0, y0, x1, y1 = k["box"]
        tiles = []
        for j, s in enumerate(k["states"]):
            t = (k["col"][j] if k.get("col") and j < len(k["col"])
                 else cv2.cvtColor(s.astype(np.uint8), cv2.COLOR_GRAY2BGR))
            t = cv2.resize(t, (150, 150))
            cv2.putText(t, str(j), (5, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
            cv2.putText(t, str(j), (5, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            tiles.append(t)
        rows.append(tiles)
    n = max(len(r) for r in rows)
    blank = np.zeros((150, 150, 3), np.uint8)
    return np.vstack([np.hstack(r + [blank] * (n - len(r))) for r in rows]), img


DIR_STATES_PROMPT = (
    "Image = a contact sheet of puzzle controls: row i = control i, each tile = one state of it (tile number top "
    "left). For EVERY tile say which clock direction (1-12, 12 = up, 3 = right, 6 = down, 9 = left) its pointer, "
    "marker, handle or arrow points to (for a bar through the centre, the end with a dot, colour mark or arrow is the "
    "tip); null if it has no direction. JSON only: {{\"dirs\": [[h, ...], ...]}} "
    "(one list per row, one value per tile, {n} rows).")
DIR_CLUE_PROMPT = (
    "Image = part of a game scene that may hold a puzzle clue. If it shows {n} similar objects ({r} row(s) x {c} "
    "column(s)) that each point somewhere (handle, spout, arrow, hand, head, pointer), give for each object in "
    "reading order (left to right, top to bottom) the clock direction (1-12, 12 = up, 3 = right, 6 = down, 9 = left) "
    "it points to. If not, dirs = null. JSON only: {{\"dirs\": [h, ...] or null, \"objects\": str}}")


def _clockd(a, b):
    d = abs(float(a) - float(b)) % 12
    return min(d, 12 - d)


def direction_plans(cm, kn, sh, regions, r, c, log=print):
    """Plans from directions: the vision model reads the clock direction of every control state (contact sheet)
    and of every object in the best clue crops; each control takes the state pointing closest to its object."""
    try:
        a = cm.vlm.ask(DIR_STATES_PROMPT.format(n=len(kn)), [sh], max_tokens=600, tag="setdirs", width=1280)
        sd = a.get("dirs") or []
    except Exception:
        return []
    if len(sd) != len(kn):
        sd = [None] * len(kn)
    sd = [k["hours"] if k.get("dial") else row for k, row in zip(kn, sd)]
    if any(row is None for row in sd):
        return []
    plans, flips = [], []
    for _, crop, what, _ in regions[:4]:
        try:
            b = cm.vlm.ask(DIR_CLUE_PROMPT.format(n=len(kn), r=r, c=c), [crop], max_tokens=300, tag="setcdir",
                           width=900)
        except Exception:
            continue
        cd = b.get("dirs")
        if not (isinstance(cd, list) and len(cd) == len(kn)):
            continue
        plan = []
        for row, want in zip(sd, cd):
            opts = [(_clockd(h, want), j) for j, h in enumerate(row or []) if isinstance(h, (int, float))
                    and isinstance(want, (int, float))]
            plan.append(min(opts)[1] if opts else 0)
        log(f"  clue_setting: directions {cd} from {what[:50]} -> {plan}")
        if plan not in plans:
            plans.append(plan)
        # a bar through the centre points both ways: the clue may mean its other end (half a turn round)
        flip = []
        for row, want in zip(sd, cd):
            opts = [(_clockd(h, (want + 6) % 12), j) for j, h in enumerate(row or []) if isinstance(h, (int, float))
                    and isinstance(want, (int, float))]
            flip.append(min(opts)[1] if opts else 0)
        if flip not in flips:
            flips.append(flip)
    if flips:
        log(f"  clue_setting: other-end plans {flips[:3]}")
    return plans + [f for f in flips if f not in plans]


def layout(pts):
    idx = sorted(range(len(pts)), key=lambda i: pts[i][1])
    rows, cur = [], [idx[0]]
    for i in idx[1:]:
        if pts[i][1] - pts[cur[-1]][1] > 40:
            rows.append(cur)
            cur = []
        cur.append(i)
    rows.append(cur)
    return [i for r in rows for i in sorted(r, key=lambda j: pts[j][0])], (len(rows), max(len(r) for r in rows))


def clue_screens(cm, view, n, r, c, help_txt):
    by_img = {}
    for cl in cm.d["clues"]:
        im = cl.get("image")
        if not im or str(cl.get("view", "")).split("#")[0] == view:
            continue
        by_img.setdefault(im, []).append(f"{cl.get('kind')}: {cl.get('value')}"[:140])
    imgs = list(by_img)
    if not imgs:
        return []
    lines = [f"{i}: " + " | ".join(v[:3]) for i, v in enumerate(by_img.values())]
    try:
        sel = cm.vlm.ask(SELECT_PROMPT.format(help=help_txt, n=n, r=r, c=c, lines="\n".join(lines[-60:])), [],
                         max_tokens=200, tag="setsel")
        pick = [imgs[int(i)] for i in sel.get("screens") or [] if str(i).lstrip("-").isdigit() and 0 <= int(i) < len(imgs)]
    except Exception:
        pick = []
    return pick[:3]


LOCATE_PROMPT = (
    "Screen of a point-and-click escape game. Elsewhere there is a puzzle board: help text \"{help}\"; it has {n} "
    "controls in {r} row(s) x {c} column(s); each control has {k} state(s). Its secret setting is shown somewhere in "
    "the game world. Look at THIS screen, including small details (pictures on walls, mosaics, notes, objects on "
    "tables and shelves): is there something that could encode such a setting? E.g. {n} similar objects arranged "
    "{r} x {c} (their direction / colour / symbol / state per position), a {r} x {c} grid pattern or picture with "
    "some cells marked, or a list / row of {n} items. Ignore the puzzle board itself if it is visible. Give each "
    "candidate's bounding box on a 0-1000 grid (x0, y0, x1, y1 of the whole screen), the layout of its repeated "
    "parts as rows and cols (how many objects / cells / items it has per row and column; 0 if not countable) and a "
    "score 0-1. JSON only: {{\"candidates\": [{{\"box\": [x0, y0, x1, y1], \"what\": str, \"rows\": int, "
    "\"cols\": int, \"score\": number}}]}}")


def _screens(cm, view):
    """One screen per other view (latest capture; zoom remarks of a view show the same scene), newest first."""
    best = {}
    for cl in cm.d["clues"]:
        im = cl.get("image")
        base = str(cl.get("view", "")).split("#")[0]
        if not im or base == view or "#" in str(cl.get("view", "")):
            continue
        best[base] = im
    recent = [cl["image"] for cl in reversed(cm.d.get("outcomes", []))
              if cl["view"].split("#")[0] != view]
    # A frame can contain a clue even if the asynchronous caption is absent.
    best.update({v:p for v,p in cm.d.get("screens",{}).items() if v!=view})
    return list(dict.fromkeys(recent + list(reversed(list(best.values())))))


def _spot_views(cm, view):
    """Zoomed crops of the spots where the game shows a remark (small details on a wide screen are easy to miss):
    [(crop BGR, label path)] around each remark spot of the other views, taken from that view's latest screen."""
    screens = {}
    for cl in cm.d["clues"]:
        v = str(cl.get("view", ""))
        if cl.get("image") and "#" not in v:
            screens[v] = cl["image"]
    out = []
    screens.update(cm.d.get("screens",{}))
    for key, b in (cm.d.get("spots") or {}).items():
        base = key.split("#")[0]
        if base == view or base not in screens:
            continue
        from .ea_clues import scene_only
        img = scene_only(cv2.imread(screens[base]))
        if img is None:
            continue
        x0, y0, x1, y1 = b
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        half = max(x1 - x0, y1 - y0, 160) * 0.9
        X0, Y0 = int(max(0, cx - half)), int(max(0, cy - half))
        X1, Y1 = int(min(img.shape[1], cx + half)), int(min(img.shape[0], cy + half))
        if X1 - X0 < 40 or Y1 - Y0 < 40 or (X1 - X0) * (Y1 - Y0) > 0.5 * img.shape[0] * img.shape[1]:
            continue
        crop = img[Y0:Y1, X0:X1]
        f = 900 / max(crop.shape[:2])
        out.append((cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC), f"{screens[base]}|{key}"))
    return out


_LOC_CACHE = {}


def orientation_evidence(cm, n):
    """Rank screens with a set of directed objects matching the control count."""
    scores = {}
    for clue in cm.d.get("clues",[]):
        if clue.get("kind")!="positions":
            continue
        text = str(clue.get("value","")).lower()
        clocks = re.findall(r"\b(?:1[0-2]|[1-9])\s*o['’ ]?clock\b",text)
        directions = re.findall(r"\b(?:points?|faces?|pointing|facing)\b",text)
        if len(clocks)!=n and len(directions)!=n:
            continue
        # A panel photographed elsewhere is frequently a copy of the
        # controls themselves. Prefer separate, clearly directed objects.
        score = (.45 if len(clocks)==n else 0) + (.20 if len(directions)==n else 0)
        if re.search(r"\b(dials?|knobs?|controls?|panels?)\b",text):
            score *= .2
        view = str(clue.get("view","")).split("#")[0]
        scores[view] = max(score,scores.get(view,0))
    return {path:scores[v] for v,path in cm.d.get("screens",{}).items() if v in scores}


def locate(cm, view, n, r, c, k, help_txt, log=print, limit=24):
    """[(score, crop BGR, what, image path)] of the regions on other screens that can encode the setting."""
    out = []
    from .ea_puzzle import orientation_task
    priority = orientation_evidence(cm,n) if orientation_task(help_txt) else {}
    subject = count_subject(help_txt)
    screens = sorted(_screens(cm,view),key=lambda p:-priority.get(p,0))
    items = [(p, None) for p in screens[:limit]] + [(lbl, im) for im, lbl in _spot_views(cm, view)]
    from .ea_budget import seconds_left
    from .ea_clues import scene_only
    scan_until = time.monotonic()+min(65,seconds_left()*.4)
    for path, pre in items:
        if time.monotonic() > scan_until:
            break
        img = pre if pre is not None else scene_only(cv2.imread(path))
        if img is None:
            continue
        # one vision call per screen and per zoomed spot: about 10 s each, 13 min for Ep1's knobs (12-14), which left
        # 25 s to try the plans. A screen already scanned for this board is not asked again on a later visit
        ck = (str(path), n, r, c, k, help_txt, str(cm.path))
        a = _LOC_CACHE.get(ck)
        if a is None:
            try:
                a = cm.vlm.ask(LOCATE_PROMPT.format(help=help_txt, n=n, r=r, c=c, k=k)
                               + (SUBJECT_LOCATE.format(subject=subject + "s") if subject else ""), [img],
                               max_tokens=400, tag="setloc", width=1536)
            except Exception:
                continue
            _LOC_CACHE[ck] = a
        h, w = img.shape[:2]
        for cd in a.get("candidates") or []:
            b, sc = cd.get("box"), float(cd.get("score") or 0)
            if not (isinstance(b, list) and len(b) == 4) or sc < 0.3:
                continue
            x0, y0, x1, y1 = [float(v) for v in b]
            bw, bh = max(x1 - x0, 20), max(y1 - y0, 20)
            x0, x1 = max(0, x0 - 0.25 * bw), min(1000, x1 + 0.25 * bw)
            y0, y1 = max(0, y0 - 0.25 * bh), min(1000, y1 + 0.25 * bh)
            crop = img[int(y0 * h / 1000):int(y1 * h / 1000), int(x0 * w / 1000):int(x1 * w / 1000)]
            if crop.size == 0:
                continue
            f = 700 / max(crop.shape[:2])
            crop = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
            try:
                rr, cc = int(cd.get("rows") or 0), int(cd.get("cols") or 0)
            except (TypeError, ValueError):
                rr = cc = 0
            # a clue for an r x c board nearly always repeats that layout (n parts in the same arrangement)
            fit = 1.0 if {rr, cc} == {r, c} or (rr * cc == n and n > 1) else 0.0
            # a count of a named thing: what pictures that thing outranks any layout fit
            sc += fit + (2.0 if _mentions(cd.get("what"), subject) else 0.0)
            sc += priority.get(str(path).split("|")[0],0)
            out.append((sc, crop, str(cd.get("what", ""))[:100], path))
            log(f"  clue_setting: candidate {sc:.2f} ({rr}x{cc}) {str(cd.get('what', ''))[:70]} @ {path.split(chr(92))[-1]}")
    out.sort(key=lambda t: -t[0])
    if orientation_task(help_txt):
        unique,similar,seen = [],[],set()
        for row in out:
            source = str(row[3]).split("|")[0]
            (similar if source in seen else unique).append(row)
            seen.add(source)
        return unique+similar
    return out


def probe_switches(ag,o,ms,ctrls):
    """A failed sequence may instead be an unordered subset of buttons."""
    from .ea_budget import seconds_left
    from .ea_domains import search_cost
    from .ea_puzzle import Puzzles
    n=len(ctrls)
    if n<2 or search_cost([2]*n,ag.lab.speed_factor,min(seconds_left(),ag.remaining())-4*n,
                          getattr(ag,"brute_force","auto"),getattr(ag,"max_states",512)) is None:
        return None
    ms["_binary_probe"]=True
    base=_img(ag)
    boxes=[]
    for i,c in enumerate(ctrls):
        x,y=map(int,_xy(c))
        spacing=min(max(abs(x-u),abs(y-v)) for j,other in enumerate(ctrls)
                    if i!=j for u,v in [_xy(other)])
        r=min(int(.44*spacing),_box(c,base)[1],x,y,base.shape[1]-x,base.shape[0]-y)
        if r<8:
            return None
        boxes.append((x-r,y-r,x+r,y+r))
    learned=[]
    for i,c in enumerate(ctrls):
        pair=[]
        for _ in range(2):
            ag.lab.click(*_xy(c))
            ag.lab.wait(.55,floor=.2)
            after=ag.observe()
            if after.view!=o.view or not after.mg or after.used>o.used or Puzzles.engine_solved(ag):
                return ag.settle(max_s=3)
            pair.append(_img(ag))
        delta=[_diff(_crop(base,b),_crop(pair[0],b)) for b in boxes]
        reset=max(_diff(_crop(base,b),_crop(pair[1],b)) for b in boxes)
        if delta[i]<=SAME or reset>SAME or any(d>SAME for j,d in enumerate(delta) if j!=i):
            ag.emit("switch_abstain",index=i,changes=delta,reset=reset)
            return None
        learned.append(dict(ctrl=c,gesture="click",closed_cycle=True,box=boxes[i],
                            states=[_crop(im,boxes[i]) for im in (base,pair[0])]))
        base=pair[1]
    return explore_domains(ag,o,ms,learned)


def symbol_cycle(patches):
    """Crop to the strokes that actually change before testing for repeated faces."""
    if len(patches)<3:
        return
    delta=np.ptp(np.stack(patches),axis=0).max(2)
    yy,xx=np.where(delta>55)
    if len(xx)<35 or len(xx)>delta.size*.45:
        return
    x,y,u,v=int(xx.min()),int(yy.min()),int(xx.max())+1,int(yy.max())+1
    states=[p[y:v,x:u] for p in patches]
    for i,s in enumerate(states[1:],1):
        scores=[_diff(s,t) for t in states[:i]]
        if min(scores)<SAME*1.5:
            if i==len(states)-1 and scores[0]<=SAME and min(scores[1:],default=100)>SAME*1.5:
                return (x,y,u,v),states[:-1]
            return


def compact_wheels(ag,o,ms,ctrls):
    from .ea_budget import seconds_left
    from .ea_domains import search_cost
    from .ea_puzzle import Puzzles
    if (not ms.get("deep") or ms.get("_small_wheels") or getattr(ag,"brute_force","off")=="off"
            or not 2<=len(ctrls)<=4 or not all(c.get("bbox") for c in ctrls)):
        return
    boxes=np.rint([c["bbox"] for c in ctrls]).astype(int)
    wh=boxes[:,2:]-boxes[:,:2]
    if (wh.min()<40 or wh.max()>220 or (wh.max(0)>1.25*wh.min(0)).any()
            or np.ptp(boxes[:,1])>20 or np.diff(sorted(boxes[:,0])).min()<wh[:,0].max()):
        return
    ms["_small_wheels"]=True
    initial=_img(ag)
    learned=[]
    for i,(ctrl,box) in enumerate(zip(ctrls,boxes)):
        patches=[_crop(initial,box)]
        for n in range(1,13):
            if min(ag.remaining(),seconds_left())<5:
                return ag.observe()
            ag.lab.click(*_xy(ctrl))
            ag.lab.wait(.7,floor=.25)
            img=_img(ag)
            now=ag.observe()
            if now.view!=o.view or not now.mg or Puzzles.engine_solved(ag):
                return ag.settle(max_s=3)
            if any(_diff(_crop(initial,q),_crop(img,q))>SAME for j,q in enumerate(boxes) if j!=i):
                return
            patch=_crop(img,box)
            patches.append(patch)
            if (np.abs(patch-patches[0]).max(2)>40).sum()<16:
                break
        found=symbol_cycle(patches)
        ag.emit("wheel_cycle",axis=i,clicks=n,closed=bool(found))
        if not found:
            return
        (x,y,u,v),states=found
        x0,y0=map(int,box[:2])
        learned.append(dict(ctrl=ctrl,gesture="click",closed_cycle=True,
                            box=(x+x0,y+y0,u+x0,v+y0),states=states))
    sizes=[len(k["states"]) for k in learned]
    if search_cost(sizes,ag.lab.speed_factor,min(ag.remaining(),seconds_left()),
                   ag.brute_force,ag.max_states) is not None:
        return explore_domains(ag,o,ms,learned)


def explore_domains(ag, o, ms, kn, early=False):
    """Search small learned products. An early pass returns None if it abstains.

    Restrict this fallback to actions whose entire cycle was observed. Verify
    all variables on every transition. Abort on coupled or ambiguous changes.
    """
    from .ea_domains import search_cost, walk
    from .ea_puzzle import Puzzles
    from .ea_budget import seconds_left
    sizes=[len(k["states"]) for k in kn]
    skip = None if early else o
    limit = getattr(ag, "max_states", 512)
    mode = getattr(ag, "brute_force", "auto")
    if ms.get("_domain_complete") or ms.get("_domain_attempt") == ms.get("tries", 0):
        return skip
    if not all(k.get("closed_cycle") and k["gesture"]=="click" and
               not any(k.get(a) for a in ("dial","linear","rstates")) for k in kn):
        return skip
    estimate = search_cost(sizes, ag.lab.speed_factor, min(seconds_left(), ag.remaining()),
                           mode, limit, early)
    if estimate is None:
        return skip

    def read(img):
        result=[]
        for k in kn:
            patch=_crop(img,k["box"])
            scores=[_diff(patch,option) for option in k["states"]]
            best=int(np.argmin(scores))
            if scores[best]>SAME*3 or sorted(scores)[1]-scores[best]<SAME*.25:
                return None
            result.append(best)
        return tuple(result)

    current=read(_img(ag))
    if current is None:
        return skip
    ms["_domain_attempt"] = ms.get("tries", 0)
    ag.emit("domain_start",view=o.view,sizes=sizes,initial=current,early=early,
            mode=mode,estimated_s=round(estimate,1))
    for step,(axis,target) in enumerate(walk(sizes,current,limit),1):
        before = ag.observe()
        if (min(seconds_left(),ag.remaining())<2 or before.view!=o.view
                or not before.mg or before.used>o.used or Puzzles.engine_solved(ag)):
            return before
        ag.lab.click(*_xy(kn[axis]["ctrl"]))
        ag.lab.wait(.5,floor=.16)
        ag.lab.move(*PARK)
        observed=None
        for attempt in range(3):
            if attempt:
                time.sleep(.18)
            after=ag.observe()
            if (after.view!=o.view or after.used>o.used or not after.mg
                    or Puzzles.engine_solved(ag)):
                ag.emit("domain_transition",step=step,view=o.view,target=target)
                return ag.settle(max_s=3)
            img=cv2.imread(ag.lab.observe(settle=False)["image_path"])
            observed=read(img)
            if observed==target:
                break
        if observed!=target:
            ag.emit("domain_mismatch",view=o.view,expected=target,observed=observed,step=step)
            return after
        if step%20==0:
            ag.emit("domain_progress",view=o.view,verified=step)
    ms["_domain_complete"]=True
    ag.emit("domain_exhausted",view=o.view,states=math.prod(sizes))
    return ag.settle(max_s=2)


def search_readouts(ag, o, ms, kn, early):
    """Walk two measured linear scales, reversing the inner sweep each row."""
    from .ea_puzzle import Puzzles
    from .ea_budget import seconds_left
    mode = getattr(ag, "brute_force", "auto")
    if (mode == "off" or (early and mode == "fallback") or len(kn) != 2
            or ms.get("_sweep_attempt") or not all(k.get("linear") for k in kn)):
        return None
    sizes = [len(k["rstates"]) for k in kn]
    total = math.prod(sizes)
    if min(sizes)<2 or total > getattr(ag, "max_states", 512):
        return None
    reversible = [i for i,k in enumerate(kn) if k.get("reverse_steps")==sizes[i]-1]
    if not reversible:
        return None
    inner = max(reversible, key=sizes.__getitem__)
    outer = 1-inner
    estimate = (total+sum(sizes)*2) * (1.1 + max(.16,.4/max(.1,ag.lab.speed_factor)))
    if estimate+5 > ag.remaining():
        return None
    aligned = all(k.get("graduated") for k in kn)
    if mode=="auto" and early and not aligned:
        return None
    gestures = [_gestures(k["ctrl"], k["half"]) for k in kn]
    def read(im):
        state=[]
        for k in kn:
            s = _rcrop(im,k["readout"])
            errors = [_rdiff(s,old) for old in k["rstates"]]
            idx = int(np.argmin(errors))
            if errors[idx] > RSAME*2 or sorted(errors)[1]-errors[idx]<RSAME*.2:
                return None
            state.append(idx)
        return state

    state = read(_img(ag))
    if state is None or state[inner] not in (0,sizes[inner]-1):
        return None
    if estimate+3 > seconds_left():
        if not aligned or estimate+5 > min(ag.remaining(),ag.stall_s*.32):
            return None
        from .ea_budget import extend
        extend(estimate+3)
        ag.emit("linear_extension",seconds=round(estimate+3,1))
    ms["_sweep_attempt"] = True
    ag.emit("linear_start",sizes=sizes,inner=inner,initial=list(state),estimated_s=estimate)
    def move(axis, forward, expected):
        if min(ag.remaining(),seconds_left()) < 2:
            return None
        k = kn[axis]
        gestures[axis][k["fw" if forward else "bw"]](ag.lab)
        ag.lab.wait(.4,floor=.16)
        ag.lab.move(*PARK)
        for attempt in range(2):
            after = ag.observe()
            if after.view != o.view or not after.mg or after.used>o.used or Puzzles.engine_solved(ag):
                ag.emit("linear_transition",expected=expected)
                return None
            img = cv2.imread(ag.lab.observe(settle=False)["image_path"])
            actual = read(img)
            if actual == expected:
                return actual
            time.sleep(.18)
        ag.emit("linear_mismatch",expected=expected,actual=actual)
        return None

    # The slower axis may step differently in reverse. Home it against
    # the observed end stop, then traverse it only in the calibrated direction.
    if state[outer] and outer not in reversible:
        k = kn[outer]
        for _ in range(k["reverse_steps"]+3):
            if min(ag.remaining(),seconds_left()) < 2:
                return ag.observe()
            gestures[outer][k["bw"]](ag.lab)
            ag.lab.wait(.4,floor=.16)
            after=ag.observe()
            if after.view!=o.view or not after.mg or after.used>o.used or Puzzles.engine_solved(ag):
                return ag.settle(max_s=3)
            now=read(_img(ag))
            if now is not None and now[inner]!=state[inner]:
                return after
            if now is not None and now[outer]==0:
                state=now
                break
        else:
            return ag.observe()
    if state[outer] not in (0,sizes[outer]-1):
        return None
    for step,(axis,target) in enumerate(linear_walk(sizes,state,inner),1):
        if move(axis,target[axis]>state[axis],target) is None:
            return ag.settle(max_s=3)
        state=target
        if step%20==0:
            ag.emit("linear_progress",verified=step)
    ag.emit("linear_exhausted",states=total)
    return ag.observe()


def linear_walk(sizes, initial, inner):
    state=list(initial)
    outer=1-inner
    direction=[1 if x==0 else -1 for x in initial]
    for row in range(sizes[outer]):
        if row:
            state[outer]+=direction[outer]
            yield outer,list(state)
        for _ in range(sizes[inner]-1):
            state[inner]+=direction[inner]
            yield inner,list(state)
        direction[inner]*=-1



def readout_distance(route):
    """Estimated single-axis steps between measured settings."""
    return sum(abs(x-y) for a,b in zip(route, route[1:]) for x,y in zip(a,b))


def readout_route(candidates):
    """Keep the first three clues, then shorten travel within bands of eight."""
    route = list(candidates)
    for start in range(3, len(route), 8):
        end = min(start + 8, len(route))
        # Reverse a segment only if its two boundary edges become shorter.
        for _ in range(8):
            best = 0
            for i in range(start, end - 1):
                for j in range(i+1, end):
                    a, b, c = route[i-1], route[i], route[j]
                    tail = route[j+1:j+2]
                    gain = readout_distance([a,b,c]+tail) - readout_distance([a,c,b]+tail)
                    if gain > best:
                        best, left, right = gain, i, j+1
            if not best:
                break
            route[left:right] = reversed(route[left:right])
    return route


def press_after(ag, o, view, ms, kn):
    """After a setting the engine did not accept on its own: press each part that sets nothing itself (an activate /
    check button) and ask the engine again. A press that changes a setting control's picture is a reset, not a check:
    it is dropped for good (the next try sets every control again, closed loop). (o2, solved)."""
    presses = ms.get("_set_press") or []
    for c in list(presses):
        if panel_closed(ag, view):
            break
        img0 = _img(ag)
        x, y = _xy(c)
        ag.lab.move(x, y)
        time.sleep(0.12)
        ag.lab.click(x, y)
        o2, ok = _board_solved(ag, o, view)
        moved = []
        if not ok:
            img1 = _img(ag)
            moved = [k["ctrl"].get("triangle") for k in kn if _diff(_crop(img0, k["box"]), _crop(img1, k["box"])) > SAME]
        ag.emit("set_press", view=view, control=c.get("triangle"), solved=ok, moved=moved)
        if ok:
            return o2, True
        if moved:
            presses.remove(c)
            ag.say(f"  clue_setting: pressing {c.get('triangle')} changes {moved}: a reset, not pressed again")
    return o, False


@solver("*")
def clue_setting(ag, o, ms):
    from .ea_puzzle import Puzzles
    help_txt = ms.get("help") or ""
    styles = {s for s, _ in (ms.get("style") or [])}
    if not (CLUE_TEXT.search(help_txt) or re.search(r"(?i)position|set |setting|turn|rotate", help_txt)
            or styles & {"code_entry", "rings_dials", "mechanical_lock"}):
        return o
    ms.pop("gated", None)
    ms.pop("gate_sig", None)
    cm = ag.clue_memory()
    if not cm:
        return o
    key = (cm.version, o.used)
    if ms.get("set_key") == key:
        return o                       # nothing new since the last attempt
    ms["set_key"] = key
    view = o.view
    from .ea_cluesolve import numeric_task, skip_triangle
    objs = [x for x in ag.lab.board().get("objects", []) if x.get("triangle")
            and (x.get("visible") or not x.get("model")) and ("screen" in x or "center" in x)]
    ctrls = []
    for x in objs:
        nm = (x.get("model") or "") + " " + x["triangle"]
        if BAD.search(nm) or skip_triangle(x, o, ("tpo_",)):
            continue
        p = _xy(x)
        if 0 <= p[0] < 1536 and 0 <= p[1] < 870 and all(abs(p[0] - _xy(y)[0]) + abs(p[1] - _xy(y)[1]) > 14 for y in ctrls):
            ctrls.append(x)
    if not 2 <= len(ctrls) <= 12:
        return o
    if numeric_task(ms) is True:
        result=compact_wheels(ag,o,ms,ctrls)
        if result is not None:
            return result
    kn = ms.get("_set_controls")
    if kn is None:
        from .ea_budget import VisitExpired
        layout_key = tuple((c.get("triangle"), tuple(_xy(c))) for c in ctrls)
        if ms.get("_partial_layout") != layout_key:
            ms["_partial_layout"], ms["_partial_readouts"] = layout_key, {}
        extra = {}
        try:
            kn, refused = learn(ag, ctrls, ms["_partial_readouts"], extra)
        except VisitExpired:
            ms.pop("set_key", None)
            raise
        ms.pop("_partial_layout", None)
        ms.pop("_partial_readouts", None)
        if kn == "refused":
            ms["clue_setting"] = "refused by the game (precondition missing): parked"
            ms["set_key"] = None
            ms["gate_sig"] = tuple(sorted(o.inv or {}))   # revisit only once the inventory changes
            ms["gated"] = True          # the puzzle handler parks the board at once (no other solver tries it)
            ag.say("  clue_setting: the game refuses (banner) -> parked until something changes")
            return ag.settle(max_s=2.0)
        if len(kn) < 2:
            ms["clue_setting"] = f"{len(kn)} reacting controls"
            return o
        ms["_set_controls"] = kn
        ms["_set_press"] = extra.get("press") or []
    order, (r, c) = layout([_xy(k["ctrl"]) for k in kn])
    kn = [kn[i] for i in order]
    early_result = explore_domains(ag, o, ms, kn, early=True)
    if early_result is not None:
        return early_result
    tried = ms.setdefault("set_tried", [])
    if all(k.get("rstates") for k in kn):
        result = search_readouts(ag,o,ms,kn,early=True)
        if result is not None and (result.view!=view or not result.mg or result.used>o.used or Puzzles.engine_solved(ag)):
            return result
        wants = {}
        plans = number_plans(cm, kn, help_txt, log=ag.say, notes=ms.get("wander_notes") or [], wants=wants)
        cands = []
        for pl in plans:
            if pl not in cands:
                cands.append(pl)
        # readings are often one step off, and on every control at once (Ep2 radio 12-13: clock 10:55 on a minute
        # scale with stops 52/60 and an hour hand near 11): every control +-1 together first, closest first, then
        # one control +-2
        firsts = cands[:3]
        # a hand read from its wrong end (Ep2 radio 12-14: London shows 4:55, the vision model read the short hand's
        # tail and said 10:55): on a control whose readout goes all round a dial, the state half a turn away too
        half = []
        for pl in firsts:
            for i, k in enumerate(kn):
                nst = len(k["rstates"])
                if nst >= 8:
                    v = list(pl)
                    v[i] = (v[i] + nst // 2) % nst
                    if v not in cands and v not in half:
                        half.append(v)
                        vi = (k.get("values") or [])
                        for st in wants.get(tuple(pl), []):          # keep the other controls' exact values
                            if v[i] < len(vi) and vi[v[i]] is not None:
                                wants.setdefault(tuple(v), []).append(st[:i] + [float(vi[v[i]])] + st[i + 1:])
        if half:
            ag.say(f"  clue_setting: half-turn readings {half[:4]}")
        firsts = firsts + half[:3]
        cands = cands[:3] + half + cands[3:]           # right after the readings as read
        if len(kn) <= 3:
            for pl in firsts:
                for ds in sorted(itertools.product((0, 1, -1), repeat=len(kn)), key=lambda t: sum(map(abs, t))):
                    v = [a + d for a, d in zip(pl, ds)]
                    if all(0 <= x < len(k["rstates"]) for x, k in zip(v, kn)) and v not in cands:
                        cands.append(v)
        for pl in firsts:
            for i, k in enumerate(kn):
                for d in (1, -1, 2, -2):
                    v = list(pl)
                    v[i] += d
                    if 0 <= v[i] < len(k["rstates"]) and v not in cands:
                        cands.append(v)
        n = 0
        pending = [cd for cd in cands[:60] if cd not in tried]
        for cd in readout_route(pending):
            n += 1
            for k, j in zip(kn, cd):
                set_state(ag, k, j)
            o2, ok = _board_solved(ag, o, view)
            if not ok:
                o2, ok = press_after(ag, o, view, ms, kn)
            tried.append(cd)
            ag.emit("set_try", view=view, states=cd, solved=ok, path="numbers",
                    values=[(k.get("values") or [None] * (j + 1))[j] if j < len(k.get("values") or []) else None
                            for k, j in zip(kn, cd)],
                    now=[_rwhich(ag, k) for k in kn])
            if ok:
                ms["clue_setting"] = f"solved with readout setting {cd} after {len(tried)} tries"
                return o2
            # the values the clue gave that sit between two stops: set them by angle, in between
            for st in dict.fromkeys(map(tuple, wants.get(tuple(cd), []))):
                if all(abs(w - ((k.get("values") or [None] * (j + 1))[j] or 0.0)) <= 1.0 for w, k, j in zip(st, kn, cd)):
                    continue
                okv = [set_value(ag, k, w) for k, w in zip(kn, st)]
                o2, ok = _board_solved(ag, o, view)
                ag.emit("set_try", view=view, states=cd, solved=ok, path="values", want=st, set=okv)
                if ok:
                    ms["clue_setting"] = f"solved with readout values {st} after {len(tried)} tries"
                    return o2
        ms["clue_setting"] = f"readout controls: {len(plans)} number plans, {n} settings tried"
        return search_readouts(ag,o,ms,kn,early=False) or o
    k = "/".join(sorted({str(len(x["states"])) for x in kn}))
    regions = ms.get("_set_regions")
    if regions is None or ms.get("_set_regions_v") != cm.version:
        # Use observed post-completion screens first. They need no text transcription.
        regions = []
        if numeric_task(ms) is False and not tried:
            for outcome in reversed(cm.d.get("outcomes", [])):
                if outcome["view"].split("#")[0] != view:
                    frame = cv2.imread(outcome["image"])
                    if frame is not None:
                        regions.append((1.0, frame, "observed result", outcome["image"]))
                if len(regions) == 2:
                    break
        if not regions or tried:
            regions = locate(cm, view, len(kn), r, c, k, help_txt, log=ag.say)
        ms["_set_regions"], ms["_set_regions_v"] = regions, cm.version
    if not regions:
        ms["clue_setting"] = "no clue region found on other screens"
        return explore_domains(ag,o,ms,kn)
    sh, board = sheet(ag, kn)
    for i, kk in enumerate(kn):
        x, y = map(int, _xy(kk["ctrl"]))
        cv2.putText(board, str(i), (x - 10, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5)
        cv2.putText(board, str(i), (x - 10, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    subject = count_subject(help_txt)
    crops, screens = plan_crops(regions, subject)
    try:
        ans = cm.vlm.ask(MATCH_PROMPT.format(help=help_txt, n=len(kn), r=r, c=c)
                         + (SUBJECT_MATCH.format(subject=subject + "s") if subject else ""),
                         [board, sh] + crops, max_tokens=900, tag="setmatch", width=1280)
    except Exception as e:
        ms["clue_setting"] = f"vlm failed: {e!r}"[:120]
        return o
    ag.emit("set_plan", view=view, states=ans.get("states"), alt=ans.get("alt"), objects=ans.get("objects"),
            why=str(ans.get("why", ""))[:200], screens=screens, subject=subject)
    ag.say(f"  clue_setting: plan {ans.get('states')} alt {ans.get('alt')} | {str(ans.get('why', ''))[:120]}")
    dplans = [] if numeric_task(ms) is False else direction_plans(cm, kn, sh, regions, r, c, log=ag.say)
    visual = []
    if r*c==len(kn) and all(k.get("dial") and k.get("angles") is not None for k in kn):
        from .ea_radial import directions, settings
        for _,_,_,path in regions[:3]:
            source = cv2.imread(str(path).split("|")[0])
            if source is None:
                continue
            marks = directions(source,r,c)
            if marks:
                visual = settings(marks,[k["angles"] for k in kn])
                ag.emit("radial_plan",view=view,marks=marks,plans=visual)
                break
    if numeric_task(ms) is False and all(k.get("col") and k["gesture"] == "click" for k in kn):
        from .ea_visual_match import rank_sequences
        rows = [k["col"] for k in kn]
        try:
            ranked = sorted([pair for _, scene, _, _ in regions[:3]
                             for pair in rank_sequences(scene, rows)], reverse=True)[:6]
            ag.emit("image_match", view=view, candidates=ranked)
            visual = [plan for _, plan in ranked]
        except (ValueError, cv2.error) as exc:
            ag.emit("image_match_error", view=view, err=str(exc)[:200])
    cands = visual + dplans + [ans.get("states")] + list(ans.get("alt") or [])
    # neighbours of the main plans (one control one state off), for readings that are a step off: the vision
    # model's plan and the first measured direction plan (a mug handle at 4:30 sits between two dial hours)
    for main in [ans.get("states")] + dplans[:1]:
        if isinstance(main, list) and len(main) == len(kn):
            for i, k in enumerate(kn):
                for d in (1, -1):
                    v = list(main)
                    if isinstance(v[i], int):
                        v[i] = (v[i] + d) % len(k["states"])
                        cands.append(v)
    tried = ms.setdefault("set_tried", [])
    from .ea_budget import seconds_left
    import math
    finite = (getattr(ag,"brute_force","auto") != "off"
              and math.prod(len(k["states"]) for k in kn)<=getattr(ag,"max_states",512)
              and all(k.get("closed_cycle") for k in kn))
    hypothesis_end = time.monotonic()+min(45,seconds_left()*.32) if finite else float("inf")
    for cd in cands[:24]:
        if time.monotonic()>=hypothesis_end:
            break
        if not isinstance(cd, list) or len(cd) != len(kn) or cd in tried:
            continue
        if not all(isinstance(v, int) and 0 <= v < len(k["states"]) for v, k in zip(cd, kn)):
            continue
        tried.append(cd)
        reached = []
        for k, j in zip(kn, cd):
            if panel_closed(ag,view):
                break
            okk = set_state(ag, k, j,view=view)
            if panel_closed(ag,view):
                break
            # where each dial really ended up (wanted / read angle), so a dial that cannot be set shows in the log
            if k.get("dial"):
                a_ = _dial_now(ag, k)
                reached.append([round(k["angles"][j]), None if a_ is None else round(a_), bool(okk)])
            else:
                reached.append(bool(okk))
        o2, ok = _board_solved(ag, o, view)
        if not ok:
            o2, ok = press_after(ag, o, view, ms, kn)
        ag.emit("set_try", view=view, states=cd, solved=ok, reached=reached)
        if ok:
            ms["clue_setting"] = f"solved with {cd} after {len(tried)} tries"
            return o2
    ms["clue_setting"] = f"{len(tried)} settings tried"
    return explore_domains(ag,o,ms,kn)


_ = itertools
