"""Put labelled pieces in the order the board's instruction names (e.g. "top to bottom, early to late").

Why (DIAGNOSIS 97, Ep6 cassette board, cw1219170530, 2026-12-19): six cassettes in one column, help "Arrange the
cassettes in the correct order (top to bottom, early to late)". The engine reports every cassette at its current
place; clicking one outlines it, clicking a second swaps the two (wander_act parts before/after). The goal follows
from what the labels mean, which observed_arrangement's model cannot state (sites need a `want` shown on the board),
so it built no model; wander misread two labels ("World [?]", "Hundred [?]") and ran out of time after 10 moves.

Nothing here knows a board: the pieces are the largest straight run of same-kind engine objects that the engine
finds at their own points, the labels are read from the screen, the order and its direction come from the
instruction, and the move gesture (two clicks or a drag; swap or insert) is learnt from the engine positions after
each try. The game's own task list decides the win."""
import re
import time

import cv2
import numpy as np

from . import ea_budget
from .ea_cluesolve import _kind, _xy, controls
from .ea_observed_spatial import frame
from .ea_puzzle import Puzzles

ORDER_HELP = re.compile(r"(?i)\b(order|sort|chronolog\w*|ascending|descending|earl(y|ier|iest)|lat(e|er|est)|oldest|"
                        r"newest|youngest|smallest|largest|biggest|lightest|heaviest|shortest|longest|lowest|"
                        r"highest)\b")
ACTION_HELP = re.compile(r"(?i)\b(arrange|rearrange|order|sort|put|place|line up)\b")

PROMPT = """The picture is part of a puzzle board: {n} pieces {lay}, numbered 0..{last} in the margin.
Instruction of the puzzle: "{help}".
1. Read what each numbered piece shows: its label text exactly, or what its picture shows.
2. If the instruction asks to put the pieces in an order that follows from what they show plus general knowledge
(dates, sizes, quantities, numbers, alphabet ...), give every piece a number "key" so that the wanted order is
ascending key (early-to-late: the year it began; small-to-large: the size). Say at which end of the line the first
piece of that order belongs: "top", "bottom", "left" or "right", as the instruction says ("{default}" if it does not).
If the order cannot be worked out from the pieces themselves (it needs a clue shown elsewhere), return {{}}.
JSON: {{"pieces":[{{"n":0,"label":"...","key":number}},...],"first":"{default}"}}"""


def order_task(help_text):
    h = help_text or ""
    return bool(ORDER_HELP.search(h) and ACTION_HELP.search(h))


def _line(pts):
    """'v' (one column) or 'h' (one row) when the points stand in a straight line with even gaps, else None."""
    a = np.asarray(pts, float)
    for fixed, name in ((0, "v"), (1, "h")):
        if np.ptp(a[:, fixed]) > 16:
            continue
        gaps = np.diff(np.sort(a[:, 1 - fixed]))
        if gaps.min() < 14 or gaps.max() > 1.6 * gaps.min() + 4:
            continue
        return name
    return None


def pieces(ctrls, picks):
    """(kind, members, layout) of the largest same-kind straight run of 3..12 objects that the engine finds at their
    own points (a label drawn beside its piece is a separate kind and is not hit there), else None."""
    fams = {}
    for c in ctrls:
        if c.get("triangle"):
            fams.setdefault(_kind(c["triangle"]), []).append(c)
    best = None
    for kind, members in fams.items():
        if not 3 <= len(members) <= 12:
            continue
        d = _line([_xy(c) for c in members])
        if not d:
            continue
        own = sum(c["triangle"] in picks(*map(int, _xy(c))) for c in members)
        if own < len(members) - 1:
            continue
        if best is None or len(members) > len(best[1]):
            best = (kind, members, d)
    return best


def _axis(d):
    return 1 if d == "v" else 0


def slots_of(members, d):
    return sorted((tuple(map(float, _xy(c))) for c in members), key=lambda p: p[_axis(d)])


def _gap(slots, d):
    k = _axis(d)
    return min(abs(b[k] - a[k]) for a, b in zip(slots, slots[1:]))


def read_state(members_now, slots, d):
    """Piece names in slot order, or None when a slot is empty or claimed twice."""
    k, gap = _axis(d), _gap(slots, d)
    out = [None] * len(slots)
    for c in members_now:
        p = _xy(c)
        j = min(range(len(slots)), key=lambda i: abs(slots[i][k] - p[k]))
        if abs(slots[j][k] - p[k]) > 0.45 * gap or out[j] is not None:
            return None
        out[j] = c["triangle"]
    return tuple(out) if None not in out else None


def parse_reply(data, n, d):
    """(labels, keys, first) by mark, or None."""
    ps = data.get("pieces") if isinstance(data, dict) else None
    if not isinstance(ps, list) or len(ps) != n:
        return None
    labels, keys = [None] * n, [None] * n
    for p in ps:
        if not isinstance(p, dict) or type(p.get("n")) is not int or not 0 <= p["n"] < n or keys[p["n"]] is not None:
            return None
        try:
            key = float(str(p.get("key")).replace(",", "").strip())
        except ValueError:
            return None
        labels[p["n"]], keys[p["n"]] = str(p.get("label") or "")[:60], key
    ends = ("top", "bottom") if d == "v" else ("left", "right")
    first = str(data.get("first") or "").strip().lower()
    if first not in ends:
        first = ends[0]
    if len(set(keys)) < n:
        return None                                  # a tie leaves the order open
    return labels, keys, first


def wanted(state, keys, first, d):
    """Slot order of the pieces: ascending key from the instruction's first end. keys[i] belongs to state[i]."""
    seq = [state[i] for i in sorted(range(len(keys)), key=lambda i: keys[i])]
    if first in ("bottom", "right"):
        seq.reverse()
    return tuple(seq)


def next_move(state, want):
    """(from slot, to slot) for the first wrong slot, filling slots in order (keeps finished slots for both a swap
    and an insert), else None."""
    for k, (a, b) in enumerate(zip(state, want)):
        if a != b:
            return state.index(b), k
    return None


def swapped(state, j, k):
    s = list(state)
    s[j], s[k] = s[k], s[j]
    return tuple(s)


def inserted(state, j, k):
    s = list(state)
    s.insert(k, s.pop(j))
    return tuple(s)


def strip_image(img, slots, d, members):
    """The line of pieces, enlarged, with each slot's index in a margin (never drawn over a label)."""
    H, W = img.shape[:2]
    gap = _gap(slots, d)
    if d == "v":
        x0, x1 = slots[0][0] - 6 * gap, slots[0][0] + 6 * gap
        y0, y1 = slots[0][1] - gap, slots[-1][1] + gap
    else:
        x0, x1 = slots[0][0] - gap, slots[-1][0] + gap
        y0, y1 = slots[0][1] - 3 * gap, slots[0][1] + 3 * gap
    for c in members:
        b = c.get("bbox")
        if isinstance(b, (list, tuple)) and len(b) == 4 and b[2] > b[0] and b[3] > b[1]:
            x0, y0, x1, y1 = min(x0, b[0] - 8), min(y0, b[1] - 8), max(x1, b[2] + 8), max(y1, b[3] + 8)
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    x1, y1 = min(W, int(x1)), min(H, int(y1))
    crop = img[y0:y1, x0:x1]
    scale = float(np.clip(1000.0 / max(crop.shape[:2]), 1.0, 3.0))
    big = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    if d == "v":
        canvas = cv2.copyMakeBorder(big, 0, 0, 70, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        for i, s in enumerate(slots):
            cv2.putText(canvas, str(i), (12, int((s[1] - y0) * scale) + 12), 0, 1.1, (0, 0, 0), 3)
    else:
        canvas = cv2.copyMakeBorder(big, 50, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        for i, s in enumerate(slots):
            cv2.putText(canvas, str(i), (int((s[0] - x0) * scale) - 10, 38), 0, 1.1, (0, 0, 0), 3)
    return canvas


def _click(lab, p):
    lab.move(*p)
    lab.wait(.2, floor=.07)
    lab.click(*p)
    lab.wait(.5, floor=.2)


def _drag(lab, a, b):
    lab.move(*a)
    time.sleep(.09)
    lab.drag(a, b)
    lab.wait(.6, floor=.25)


def _now(ag, o, names):
    return [c for c in controls(ag, o) if c.get("triangle") in names]


def settled(ag, o, names, slots, d, looks=8):
    """The state once two reads in a row agree (a swap may animate), else the last read."""
    last = None
    for _ in range(looks):
        s = read_state(_now(ag, o, names), slots, d)
        if s is not None and s == last:
            return s
        last = s
        time.sleep(.25)
    return last


def _picks(ag):
    def picks(x, y):
        try:
            return {a.get("name") for a in ag.lab.pick(x, y).get("hits", [])}
        except Exception:  # noqa: BLE001
            return set()
    return picks


def _left(ag, o, view):
    now = ag.observe()
    return now.view != view or not now.mg or Puzzles.engine_solved(ag)


def play(ag, o, ms, names, slots, d, state, want):
    """Reach `want` with a learnt gesture. Two clicks are tried first, then a drag; a gesture that leaves the
    pieces where they were is dropped. A first click that already moves pieces completed a pick left open by an
    earlier solver: the new state is taken and the move planned again."""
    view = o.view
    gestures = [ms["_order_gesture"]] if ms.get("_order_gesture") else ["click", "drag"]
    gi, errors, moves = 0, 0, 0
    why = "step limit"
    for _ in range(4 * len(slots) + 6):
        if ea_budget.seconds_left() < 3:
            why = "budget"
            break
        mv = next_move(state, want)
        if mv is None:
            now = ag.settle(max_s=2)
            ok = now.view != view or not now.mg or Puzzles.engine_solved(ag)
            ag.emit("order_done", view=view, reached=True, solved=bool(ok), moves=moves, errors=errors)
            if not ok:
                ms["observed_order"] = "order reached, the game did not accept it"
            return now
        if gi >= len(gestures):
            why = "no gesture moves the pieces"
            break
        j, k = mv
        g = gestures[gi]
        pos = {c["triangle"]: tuple(map(int, _xy(c))) for c in _now(ag, o, names)}
        a, b = pos.get(state[j]), pos.get(state[k])
        if a is None or b is None:
            why = "piece not reported"
            break
        if g == "click":
            _click(ag.lab, a)
            if _left(ag, o, view):
                return ag.settle(max_s=2)
            s1 = settled(ag, o, names, slots, d)
            if s1 is not None and s1 != state:
                ag.emit("order_move", view=view, gesture=g, frm=j, to=k, piece=state[j], single=True,
                        observed=s1, outcome="first click completed an open pick")
                state, errors = s1, errors + 1
                if errors >= 4:
                    why = "prediction errors"
                    break
                continue
            _click(ag.lab, b)
        else:
            _drag(ag.lab, a, b)
        if _left(ag, o, view):
            ag.emit("order_done", view=view, reached=None, solved=True, moves=moves + 1, errors=errors)
            return ag.settle(max_s=2)
        s2 = settled(ag, o, names, slots, d)
        sw, ins = swapped(state, j, k), inserted(state, j, k)
        outcome = ("none" if s2 == state else "swap" if s2 == sw else "insert" if s2 == ins
                   else "unread" if s2 is None else "other")
        ag.emit("order_move", view=view, gesture=g, frm=j, to=k, piece=state[j], observed=s2, outcome=outcome)
        if s2 is None:
            why = "could not read the pieces"
            break
        if outcome == "none":
            gi += 1
            continue
        if outcome in ("swap", "insert"):
            ms["_order_gesture"] = g
            moves += 1
        else:
            errors += 1
            if errors >= 4:
                why = "prediction errors"
                state = s2
                break
        state = s2
    ag.emit("order_done", view=view, reached=False, solved=False, moves=moves, errors=errors, why=why)
    ms["observed_order"] = why
    return ag.observe()


def solve(ag, o, ms):
    """None when this is not an order-by-meaning board (the caller goes on), else the observation after trying."""
    help_text = ms.get("help") or ""
    if not order_task(help_text) or ms.get("_order_epoch") == ag.epoch:
        return None
    ms["_order_epoch"] = ag.epoch
    view = o.view
    found = pieces(controls(ag, o), _picks(ag))
    if not found:
        ag.emit("order_skip", view=view, why="no straight run of same-kind pieces")
        return None
    kind, members, d = found
    names = {c["triangle"] for c in members}
    slots = slots_of(members, d)
    state = settled(ag, o, names, slots, d)
    if state is None:
        ag.emit("order_skip", view=view, why="pieces not one per slot")
        return None
    pic = strip_image(frame(ag), slots, d, members)
    try:
        folder = ag.run_dir / "order"
        folder.mkdir(exist_ok=True)
        cv2.imwrite(str(folder / f"{view.replace('.xml', '')}_{ag.epoch}.png"), pic)
    except Exception:  # noqa: BLE001
        pass
    default = "top" if d == "v" else "left"
    lay = "in one column, top to bottom" if d == "v" else "in one row, left to right"
    data = ag.clue_memory().vlm.ask(
        PROMPT.format(n=len(slots), lay=lay, last=len(slots) - 1, help=help_text, default=default),
        [pic], max_tokens=900, width=1024, tag="order")
    parsed = parse_reply(data, len(slots), d)
    if parsed is None:
        ag.emit("order_skip", view=view, why="no order from the labels", reply=str(data)[:300])
        return None
    labels, keys, first = parsed
    want = wanted(state, keys, first, d)
    ag.emit("order_pieces", view=view, piece_kind=kind, layout=d, slots=[list(map(int, s)) for s in slots],
            labels=labels, keys=keys, first=first, state=state, want=want)
    return play(ag, o, ms, names, slots, d, state, want)
