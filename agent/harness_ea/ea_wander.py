"""wander: one general clue loop for any board the other solvers leave unsolved. Nothing per board or per control.

The vision model drives it, one action per step:
  click / drag  on the board, so it learns the controls itself from before/after pictures
  look          the agent walks to a screen it names (any screen seen this episode), optionally zooms into a part of
                it, and the model writes what matters into its notebook; then the agent walks back
  note          write a conclusion into the notebook
  give_up       end this visit
The ENGINE decides when the board is solved. The notebook stays with the board across visits.
"""
import collections
import math
import json
import re
import time
from pathlib import PurePath

import cv2
import numpy as np

from . import ea_budget
from .ea_cluesolve import _board_solved, _kind, _xy, annotate, controls
from .ea_puzzle import _area, solver
from .ea_visual_parts import discover, visual_target

STEPS = 40                       # model actions per visit
VISIT_S = 480                    # wall-clock cap per visit (Ep1 knobs 12-13: 20 min on a board not active yet)
LOOKS = 8                        # screen visits per visit
IDLE_CALLS = 6                   # includes zooms, invalid replies and notes
LINE_S = 60                      # time left at least for the next plan line once one is done (a line takes 40-55 s)

ACT_PROMPT = (
    "You are solving a puzzle board in an escape game. Help text: \"{help}\".\n"
    "Image 1 = the board now. Numbers mark candidate controls. Visual labels mark sites and stay at those sites.\n{parts}\n{last_img}\n"
    "Your notebook so far:\n{notes}\n"
    "Your recent actions:\n{hist}\n"
    "Screens you can go and look at (the player visited them in this episode; what was noticed there):\n{screens}\n"
    "Decide ONE next action. Learn what the controls do by trying them; if the board needs a code, a setting or an "
    "order that is shown elsewhere, go and look for it (choose the screen; you can zoom in there), "
    "write what you find down, then set the board. Do not repeat an action that did nothing. The board is NOT solved yet: the game is checked after every action and this stops as soon as it counts as solved, so a change on screen is not a win; keep working towards the help text's goal.\n"
    "When images 2-3 show a change, read the changed area first and put what it shows NOW in \"seen\" (e.g. the digits, "
    "symbols, lights or positions you can see there, exactly), so you can track values from action to action.\n"
    "When a visible object has no number, use point instead of part and end instead of to. "
    "Both are [x,y] in 0..1000 relative to the whole image, origin top left, y down. "
    "Only use points inside the puzzle, never the interface.\n"
    "JSON only (add \"seen\": str to any of these when something changed), one of:\n"
    "{{\"do\": \"click\", \"part\": int, \"times\": int, \"why\": str}}\n"
    "{{\"do\": \"clicks\", \"parts\": [int, ...], \"why\": str}}   (click up to 12 parts one after another, in this order; "
    "list a part twice to click it twice; use it once you know what a click does, to make several planned moves at once)\n"
    "{{\"do\": \"drag\", \"part\": int, \"dx\": int, \"dy\": int, \"why\": str}}   (pixels; e.g. dx=120 moves it right)\n"
    "{{\"do\": \"turn\", \"part\": int, \"degrees\": int, \"why\": str}}   (drag in a circle around the part; + = clockwise; small turns for fine moves)\n"
    "{{\"do\": \"drag_to\", \"part\": int, \"to\": int, \"why\": str}}   (drag a part onto another part)\n"
    "{{\"do\": \"moves\", \"moves\": [[part, to], ...], \"why\": str}}   (up to 8 drags of a part onto another part, one "
    "after another; it stops at the first one that does not work; use it to set up a planned arrangement in one go. "
    "\"to\" = null takes a part that you put down somewhere back to its first place. "
    "Optional \"fill\": [source, container]: afterwards the source is picked up with a click and brought to the container "
    "with a second click; \"moves\" may be [] then. If you do not know the source, give null for it: every part that "
    "could be it is clicked once, until one can be picked up)\n"
    "{{\"do\": \"look\", \"screen\": str, \"why\": str}}\n"
    "{{\"do\": \"note\", \"text\": str}}\n"
    "{{\"do\": \"give_up\", \"why\": str}}")

LOOK_PROMPT = (
    "Escape game. You are looking for what a puzzle board needs. Board help text: \"{help}\". Your notebook:\n{notes}\n"
    "Image 1 = the board. Image 2 = the screen '{screen}' you went to look at{zoomed}, with a lettered grid "
    "(columns A-F, rows 1-4). Why you came: {why}\n"
    "Describe exactly what here could matter for the board (numbers, times, colours, symbols, orders, directions, "
    "positions, counts, labels), read precisely. Small details are hard to read at this size: if the thing that "
    "matters is small, give cells = the grid cells it covers (e.g. [\"D2\", \"E2\"]) and you will get those cells "
    "enlarged. JSON only: {{\"seen\": str, \"cells\": [str] or null}}")

COLS, ROWS = "ABCDEF", 4


def _annot(img, parts):
    """annotate() with fixed part numbers (dict id -> control)."""
    im = img.copy()
    for i, c in parts.items():
        x, y = map(int, _xy(c))
        cv2.circle(im, (x, y), 17, (0, 0, 0), -1)
        cv2.circle(im, (x, y), 17, (0, 255, 255), 2)
        cv2.putText(im, str(i), (x - 9 if i < 10 else x - 14, y + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    return im


def _cells_grid(img):
    """img with a lettered COLSxROWS grid drawn on it."""
    g = img.copy()
    h, w = g.shape[:2]
    for i in range(1, len(COLS)):
        cv2.line(g, (w * i // len(COLS), 0), (w * i // len(COLS), h), (0, 255, 255), 1)
    for j in range(1, ROWS):
        cv2.line(g, (0, h * j // ROWS), (w, h * j // ROWS), (0, 255, 255), 1)
    fs = max(0.5, w / 1500)
    for i, c in enumerate(COLS):
        for j in range(ROWS):
            cv2.putText(g, f"{c}{j + 1}", (w * i // len(COLS) + 4, h * j // ROWS + int(22 * fs)),
                        cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 255, 255), 2)
    return g


def _cells_crop(img, cells):
    """Enlarged crop of the named grid cells (plus a margin), or None."""
    h, w = img.shape[:2]
    cw, ch = w / len(COLS), h / ROWS
    xs, ys = [], []
    for c in cells or []:
        c = str(c).strip().upper()
        if len(c) >= 2 and c[0] in COLS and c[1:].isdigit() and 1 <= int(c[1:]) <= ROWS:
            xs.append(COLS.index(c[0]))
            ys.append(int(c[1:]) - 1)
    if not xs or (max(xs) - min(xs) + 1) * (max(ys) - min(ys) + 1) > len(COLS) * ROWS // 2:
        return None
    x0, x1 = int(max(0, (min(xs) - 0.25) * cw)), int(min(w, (max(xs) + 1.25) * cw))
    y0, y1 = int(max(0, (min(ys) - 0.25) * ch)), int(min(h, (max(ys) + 1.25) * ch))
    c = img[y0:y1, x0:x1]
    s = 1400 / max(c.shape[:2])
    return cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC) if s > 1 else c


def _grid(img):
    g = img.copy()
    for x in range(0, g.shape[1], 128):
        cv2.line(g, (x, 0), (x, g.shape[0]), (255, 255, 255), 1)
        cv2.putText(g, str(x), (x + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    for y in range(0, g.shape[0], 128):
        cv2.line(g, (0, y), (g.shape[1], y), (255, 255, 255), 1)
        cv2.putText(g, str(y), (2, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    return g


def _visual_state(ms, img, noise):
    """Reuse failed moves only if the visible board matches, including stationary indicators."""
    frame = cv2.resize(img, (192, 128), interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    visible = np.ones(frame.shape[:2], np.uint8)
    visible[:int(np.ceil(110 * 128 / h))] = 0
    for x, y, dx, dy in noise:
        visible[max(0, y*128//h-1):(y+dy)*128//h+2, max(0, x*192//w-1):(x+dx)*192//w+2] = 0
    states = ms.setdefault("_visual_states", [])
    for index, old in reversed(states):
        diff = cv2.absdiff(frame, old)
        if cv2.countNonZero(cv2.bitwise_not(cv2.inRange(diff, (0, 0, 0), (28, 28, 28))) & visible) < 4:
            return index
    index = states[-1][0]+1 if states else 0
    states.append((index, frame))
    del states[:-32]
    return index


def _changes(a, b):
    """('what changed' text, boxes) between two screenshots: the code measures it, small moves included."""
    m = cv2.bitwise_not(cv2.inRange(cv2.absdiff(a, b), (0, 0, 0), (30, 30, 30)))
    m[:110, :] = 0                                   # remark banner
    m = cv2.dilate(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)), np.ones((9, 9), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    boxes = sorted((tuple(int(v) for v in st[i][:4]) for i in range(1, n) if st[i][4] > 60),
                   key=lambda r: -r[2] * r[3])[:6]
    if not boxes:
        return "nothing on screen changed", []
    return "changed: " + ", ".join(f"area x{x}-{x + w} y{y}-{y + h}" for x, y, w, h in boxes), boxes


def _hits(r, boxes, pad=8):
    x, y, w, h = r
    return any(x < bx + bw + pad and x + w + pad > bx and y < by + bh + pad and y + h + pad > by
               for bx, by, bw, bh in boxes)


def _self_moving(r, noise, pad=8):
    """Does at least half of a changed area lie in areas known to move by themselves?

    Touching one is not enough: a 10 px spot inside the area a whole scale beam swept hid the move (Ep4 12-16)."""
    x, y, w, h = r
    free = np.ones((max(1, h), max(1, w)), np.uint8)
    for nx, ny, nw, nh in noise:
        free[max(0, ny - pad - y):max(0, ny + nh + pad - y), max(0, nx - pad - x):max(0, nx + nw + pad - x)] = 0
    return free.mean() <= 0.5


AMOUNT_PROMPT = (
    "Escape game puzzle board. Help text: \"{help}\".\n"
    "Image 1 = the board. Any further image = the instruction paper of this board. Only answer whether this puzzle asks "
    "for certain AMOUNTS (weight, volume, length, ...) that have to be made from amounts that are already there, and "
    "list both. \"known\" = pieces that already have a fixed amount (a solid weight, a full measure), with the number "
    "written on each. \"targets\" = amounts that still have to be made, with the name of the empty container or place "
    "each is for. An empty container is a target, never known. \"both_sides\" = true if pieces can be set against each "
    "other, like on the two sides of a balance, so that differences can be made too. Read every number from the "
    "pictures, do not solve anything. Yellow numbers in image 1 mark the parts:\n{parts}\n"
    "\"part\" = the number of the part that is this piece or container, null if unsure. \"places\" = the part numbers of "
    "the two sides on which pieces are set against each other, else []. \"container_place\" = the one of these two on "
    "which the instructions put the container that is being filled, null if they do not say. \"source\" = the number of "
    "the part that holds what has to go into this container (match colour, label or symbol with the instructions), null "
    "if there is none or you are unsure. JSON only: "
    '{{"amounts": bool, "known": [{{"name": str, "amount": number, "part": int or null}}], '
    '"targets": [{{"name": str, "amount": number, "part": int or null, "source": int or null}}], "both_sides": bool, '
    '"places": [int, int], "container_place": int or null}}')


def amount_order(known, targets, both_sides, most=4):
    """([(target, pieces that add up, pieces set against them)], targets that cannot be made).

    known, targets = [(name, amount)]. A target that was made can be used for the next ones. Fewest pieces first."""
    import itertools
    have, todo, steps = list(known), list(targets), []
    while todo:
        found = None
        for n in range(1, min(most, len(have)) + 1):
            for target in todo:
                for combo in itertools.combinations(have, n):
                    for signs in itertools.product((1, -1) if both_sides else (1,), repeat=n):
                        if abs(sum(s * c[1] for s, c in zip(signs, combo)) - target[1]) < 1e-6:
                            found = (target, [c for s, c in zip(signs, combo) if s > 0],
                                     [c for s, c in zip(signs, combo) if s < 0])
                            break
                    if found:
                        break
                if found:
                    break
            if found:
                break
        if not found:
            break
        steps.append(found)
        todo.remove(found[0])
        have.append(found[0])
    return steps, todo


def _shift(piles, line):
    """The moves that turn piles {place: [pieces, the last one put there at the end]} into a line [[piece, place], ...].
    piles is changed to the result. A place gives back the piece put there last, so a buried piece costs the ones on
    top of it. [piece, None] = back to its first place."""
    want, moves = {i: p for i, p in line}, []
    keep = {p: next((n for n, i in enumerate(pile) if want.get(i) != p), len(pile)) for p, pile in piles.items()}
    while True:
        tops = [(pile[-1], p) for p, pile in piles.items() if len(pile) > keep[p]]
        if not tops:
            break
        loose = [t for t in tops if t[0] not in want]
        across = [t for t in tops if t[0] in want and want[t[0]] != t[1] and want[t[0]] in piles
                  and len(piles[want[t[0]]]) == keep[want[t[0]]]]
        i, p = (loose or across or tops)[0]
        piles[p].pop()
        to = want[i] if not loose and across else None
        if to is not None:
            piles[to].append(i)
            keep[to] += 1
        moves.append([i, to])
    lying = {i for pile in piles.values() for i in pile}
    for i, p in line:
        if i not in lying:
            piles.setdefault(p, []).append(i)
            moves.append([i, p])
    return moves


def short_order(known, targets, most=4, limit=1000):
    """amount_order for pieces on the two sides of a balance, in the order that takes the fewest moves, or None.

    Every line is built from what the line before left on the two sides. A move that tips the balance counts double,
    because the next one has to wait for it. An order that ignored this took 20 moves where 14 do, and the visit ended
    two containers short (Ep4 12-16). Sides: 1 = opposite the container, -1 = the container's side."""
    import heapq
    import itertools
    amount = dict(known + targets)
    if len(amount) != len(known) + len(targets) or len(amount) > 9:
        return None
    heap, seen, n = [(0, 0, 0, (), (), ())], set(), 0
    while heap and len(seen) < limit:
        cost, size, _, up, down, steps = heapq.heappop(heap)
        made = [s[0] for s in steps]
        if len(made) == len(targets):
            return list(steps)
        key = (up, down, frozenset(made))
        if key in seen:
            continue
        seen.add(key)
        have, todo = [*known, *made], [t for t in targets if t not in made]
        for k in range(1, min(most, len(have)) + 1):
            for combo in itertools.combinations(have, k):
                for signs in itertools.product((1, -1), repeat=k):
                    total = sum(s * c[1] for s, c in zip(signs, combo))
                    for target in todo:
                        if abs(total - target[1]) > 1e-6:
                            continue
                        plus = [c for s, c in zip(signs, combo) if s > 0]
                        minus = [c for s, c in zip(signs, combo) if s < 0]
                        piles = {1: list(up), -1: list(down)}
                        at = {i: side for side, pile in piles.items() for i in pile}
                        lean = swings = 0              # level: nothing lies there, or the last container was just filled
                        diff = 0.0
                        moves = _shift(piles, [[c[0], 1] for c in plus] + [[c[0], -1] for c in (*minus, target)])
                        for i, to in moves:
                            weight = 0 if i == target[0] else amount[i]        # the container is still empty
                            diff += weight * ((to or 0) - at.get(i, 0))
                            at[i] = to or 0
                            now = (diff > 1e-6) - (diff < -1e-6)
                            swings += now != lean
                            lean = now
                        n += 1
                        heapq.heappush(heap, (cost + len(moves) + swings, size + k, n, tuple(piles[1]), tuple(piles[-1]),
                                              (*steps, (target, plus, minus))))
    return None


def _line_moves(step, part_of, places, container):
    """[[part, place], ...] that set up one line of amount_order, or [] when a piece or side has no part number."""
    target, plus, minus = step
    if len(places) != 2 or container not in places:
        return []
    other = places[0] if container == places[1] else places[1]
    moves = [[part_of.get(p[0]), other] for p in plus] + [[part_of.get(p[0]), container] for p in (*minus, target)]
    pieces = [m[0] for m in moves]
    ok = None not in pieces and len(set(pieces)) == len(pieces) and not set(pieces) & set(places)
    return moves if ok else []


def _lying(ms):
    """Prompt text: which pieces lie on the two sides now, as far as their moves were followed."""
    if not ms.get("_places"):
        return ""
    away = ms.get("_away") or {}
    return "\nLying there now, as far as your moves were followed: " + "; ".join(
        f"on part {p}: " + (", ".join(f"part {i}" for i, r in sorted(away.items()) if r.get("onto") == p) or "nothing")
        for p in ms["_places"]) + ". Compare this with the line you are setting up."


def _ready_fill(ms):
    """[source or None, container] of the plan line that lies on the two sides exactly as listed, if nothing was brought
    to its container yet, else None."""
    lying = {(i, r.get("onto")) for i, r in (ms.get("_away") or {}).items() if r.get("onto") in ms.get("_places", ())}
    for line in ms.get("_lines", ()):
        if line["fill"][1] not in ms.get("_brought", ()) and lying == {tuple(m) for m in line["moves"]}:
            return line["fill"]
    return None


def _next_line(ms, start=False):
    """The "moves" answer for the next plan line, counted from where the pieces lie now, or None.

    Only after a line was filled (or start = the plan was made just now): what that line left on the two sides has to go
    first. The listed moves do not say so, and the model left a weight on the side it built the next line on
    (Ep4 12-16)."""
    done, away, places = set(ms.get("_filled", ())), ms.get("_away") or {}, ms.get("_places", ())
    line = next((ln for ln in ms.get("_lines", ()) if ln["fill"][1] not in done), None)
    if not (done or start) or not line or not set(line.get("needs", ())) <= done:
        return None
    moves = _shift({p: [i for i, r in away.items() if r.get("onto") == p] for p in places}, line["moves"])
    return {"do": "moves", "moves": moves, "fill": line["fill"], "why": f"next line of the plan, for part {line['fill'][1]}"}


def _next_fill(ms):
    """The fill to play now, or None. If the named source could not be picked up, the other parts are tried."""
    ready = _ready_fill(ms)
    return next((f for f in (ready, [None, ready[1]]) if f not in ms.get("_fills", ())), None) if ready else None


def _carry(ms):
    """The prepared container for the piece in the hand, or None. A measuring piece in the hand is no contents."""
    ready, piece = _ready_fill(ms), (ms.get("_lift") or {}).get("part")
    return ready[1] if ready and ms.get("_held") and piece is not None and piece not in ms.get("_pieces", ()) else None


def _sources(ms, parts, source, skip=()):
    """Parts to click to find what goes into a container: the named one, or every part that is no measuring piece, side
    or container, the largest group of equal parts first and in it those that filled nothing yet."""
    if source is not None:
        return [source]
    out = ({*ms.get("_pieces", ()), *ms.get("_places", ()), *ms.get("_sites", ()), *(ms.get("_away") or {}), *skip})
    left = [i for i in parts if type(i) is int and i not in out]
    size = collections.Counter(_kind(parts[i]["triangle"]) for i in left)
    return sorted(left, key=lambda i: (-size[_kind(parts[i]["triangle"])], i in ms.get("_spent", ())))[:8]


def _fill_text(ms):
    """Prompt text: a line is set up, its container is still empty. Without it the model noted the arrangement as the
    finished amount and went on to the next line, or took the contents to another container (both Ep4 12-16)."""
    to = _carry(ms)
    if to is not None:
        return (f"\nNOW: a line is set up as listed and nothing was put into part {to} yet. If the piece in your hand holds "
                f"its contents, bring it to part {to} where it lies now, not to another container: "
                + json.dumps({"do": "click", "part": to, "times": 1, "why": "..."}))
    fill = None if ms.get("_held") else _next_fill(ms)
    if not fill:
        line = None if ms.get("_held") or _ready_fill(ms) else _next_line(ms)
        if not line:
            return ""
        return (f"\nNOW: these containers got their contents and are finished: parts {sorted(ms['_filled'])}. Go on with "
                "the next line. From where the pieces lie now it takes (null = take the piece back to its first place): "
                + json.dumps(line))
    return (f"\nNOW: a line is set up as listed, but nothing was put into part {fill[1]} yet. Setting up a line only "
            "prepares it. Before you go on to another line, fill it "
            + (f"from part {fill[0]}: " if fill[0] is not None else "(null = try every part that could hold its contents): ")
            + json.dumps({"do": "moves", "moves": [], "fill": fill, "why": "..."}))


def _amounts(ag, cm, view, ms, img, pages, help_txt, parts=None):
    """Prompt text: in which order the asked amounts can be made from those at hand. Worked out once per board; ""
    when the board asks for none. The model reads the numbers, the code does the sums (Ep4 12-16: it kept trying to
    weigh an amount that the weights at hand cannot give). Each line also gets its moves by part number: told only
    "on one side" and "on the other side", the model put both weights on the same pan."""
    if "_amount_text" in ms:
        return ms["_amount_text"]
    ms["_amount_text"] = ""
    parts = parts or {}
    listed = "\n".join(f"  part {i}: {_kind(c['triangle'])} at {tuple(map(int, _xy(c)))}" for i, c in parts.items())
    try:
        r = cm.vlm.ask(AMOUNT_PROMPT.format(help=help_txt, parts=listed or "  (none)"), [img, *pages], max_tokens=900,
                       tag="amounts", width=1280)

        def rows(key):
            raw = r.get(key) if isinstance(r.get(key), list) else []
            return [(str(x["name"])[:60], x["amount"], *(x[k] if type(x.get(k)) is int and x[k] in parts else None
                                                         for k in ("part", "source")))
                    for x in raw if isinstance(x, dict) and x.get("name")
                    and type(x.get("amount")) in (int, float) and x["amount"] > 0][:8]
        part_of, source_of = {}, {}

        def unique(items):
            """(name, amount) with a name of its own for each piece. Two weights both called "weight" shared one part
            number, and the line that needs both got no moves (Ep4 12-16). Equal names are told apart by the amount,
            never by a running number: "bowl #4" for the bowl of 5 was read as the bowl marked 4."""
            out = []
            for name, amount, part, source in items:
                first = own = f"{name} {amount:g}" if shared[name] > 1 else name
                n = 1
                while own in part_of:
                    n += 1
                    own = f"{first} ({'abcdefghijklmnopqrstuvwxyz'[n - 1]})"
                part_of[own] = part
                if source is not None:
                    source_of[own] = source
                out.append((own, amount))
            return out
        targets = rows("targets") if r.get("amounts") is True else []
        known = [k for k in rows("known") if k[0] not in {t[0] for t in targets}]
        shared = collections.Counter(k[0] for k in known + targets)
        known, targets = unique(known), unique(targets)
        steps, left = amount_order(known, targets, r.get("both_sides") is True) if known and targets else ([], targets)
        places = [p for p in (r.get("places") if isinstance(r.get("places"), list) else []) if type(p) is int and p in parts]
        places = places if r.get("both_sides") is True and len(places) == 2 and places[0] != places[1] else []
        container = r.get("container_place")
        if places and container not in places:          # not stated: the two sides of a balance are alike
            container = places[1]
        if places and steps:                             # what cannot be made is the same in every order
            steps = short_order(known, [s[0] for s in steps]) or steps
        moves = [_line_moves(s, part_of, places, container) for s in steps]
        pieces = {p for p in part_of.values() if p is not None} | set(places)      # none of these is a source
        fills = [[None if source_of.get(s[0][0]) in pieces else source_of.get(s[0][0]), part_of[s[0][0]]] if mv else None
                 for s, mv in zip(steps, moves)]
    except Exception as exc:  # noqa: BLE001
        ag.emit("wander_amounts", view=view, error=repr(exc)[:200])
        return ""

    def numbered(n):
        return n + (f" (part {part_of[n]})" if part_of.get(n) is not None else "")

    def names(items):
        return " + ".join(f"{n} [{a:g}]" + (f" (part {part_of[n]})" if part_of.get(n) is not None else "")
                          for n, a in items)
    lines = [f"  {i}. {a:g} for {numbered(n)}: {names(plus)}"
             + (f" on one side; {names(minus)} on the other side, together with {numbered(n)}" if minus
                else f" on one side; {numbered(n)} alone on the other side" if r.get("both_sides") is True else "")
             + (f". Set it up with \"moves\": {json.dumps(mv)}" if mv else "")
             + (f" and fill it in the same answer with \"fill\": {json.dumps(fl)}" if fl else "")
             for i, (((n, a), plus, minus), mv, fl) in enumerate(zip(steps, moves, fills), 1)]
    ag.emit("wander_amounts", view=view, known=known, targets=targets, both_sides=r.get("both_sides"), steps=lines,
            impossible=[t[0] for t in left], places=places, container=container if places else None,
            stated=r.get("container_place"), parts=part_of, sources=source_of)
    if lines:
        ms["_places"], ms["_pieces"] = places, pieces
        ms["_stated"] = bool(places) and r.get("container_place") in places and all(fills)
        made = {t[0] for t in targets}                 # a line that uses one of these needs it filled first
        ms["_lines"] = [{"moves": mv, "fill": fl, "needs": [part_of[p[0]] for p in (*s[1], *s[2]) if p[0] in made]}
                        for s, mv, fl in zip(steps, moves, fills) if fl]
        ms["_amount_text"] = (
            "\nOrder in which the asked amounts can be made from the numbers on the pieces (arithmetic only, the board "
            "has not confirmed it). The number in [ ] is the amount of a piece, which is not its part number. "
            "An amount that is not next in this order cannot be made yet:\n" + "\n".join(lines)
            + "\nSet up one line completely, then fill its container. Keep a finished amount while a later line still "
              "needs it. Which side is for the container: see the instructions. Listed moves count from pieces at their "
              "first places: take away what does not belong to the line, and leave out what already lies right.")
        ag.say(f"  wander: amounts on {view}: {'; '.join(s.strip() for s in lines)[:300]}")
    return ms["_amount_text"]


def _close_ups(a, b, boxes, size=300):
    """Before/after close-ups of the changed areas, stacked, so a small move is visible."""
    rows = []
    for x, y, w, h in boxes[:3]:
        cx, cy, r = x + w // 2, y + h // 2, max(w, h) // 2 + 40
        x0, y0 = max(0, cx - r), max(0, cy - r)
        x1, y1 = min(a.shape[1], cx + r), min(a.shape[0], cy + r)
        pa = cv2.resize(a[y0:y1, x0:x1], (size, size))
        pb = cv2.resize(b[y0:y1, x0:x1], (size, size))
        rows.append(np.hstack([pa, np.full((size, 8, 3), 255, np.uint8), pb]))
    return np.vstack(rows)


PARK = (6, 512)                  # the pointer waits here while a picture is taken


def _shot(ag):
    ag.lab.move(*PARK)
    time.sleep(0.2)
    return cv2.imread(ag.lab.observe(settle=True)["image_path"])


HAND = 40                        # a held piece may hang this far beside the pointer


def _looks_home(rec, img):
    """Does the piece's old place look as it did with the piece on it, rather than without it?"""
    x0, y0, x1, y1 = rec["box"]
    crop = img[y0:y1, x0:x1]
    return cv2.absdiff(crop, rec["full"]).mean() < cv2.absdiff(crop, rec["empty"]).mean()


def _did_more(boxes, home):
    """Did anything change besides the pointer's parking place and the place (x0, y0, x1, y1) the piece went back to?"""
    x0, y0, x1, y1 = home
    size = (x1 - x0) * (y1 - y0)
    return any(not _hits((*PARK, 1, 1), [b], pad=HAND)
               and not (_hits((x0, y0, x1 - x0, y1 - y0), [b]) and b[2] * b[3] <= 4 * size) for b in boxes)


def _pointer_load(ms, boxes, bbs, clicked, now=None):
    """What the last action did to the piece on the pointer: "held", "placed", "returned", "used" or None.

    "used" = it went back to its place, but something else changed too: a tool that did its work, not a refusal.

    Some boards pick a piece up with one click and put it down with the next. A held piece follows the pointer to its
    parking place, so a change there is the piece arriving or leaving (Ep4 12-15: a bowl in the hand was taken for a
    bowl on the scales). ms["_held"] keeps where the piece came from, as [x, y, w, h].
    now = the picture after the action: with it, "returned" is read from the piece's old place itself, because a piece
    that lands close by changes that area too (Ep4 12-16: a bowl on the pan was reported as refused)."""
    if not _hits((*PARK, 1, 1), boxes, pad=HAND):
        return None
    home = ms.pop("_held", None)
    if home is not None:
        known = [ms["_lift"]] if ms.get("_lift") else list((ms.get("_away") or {}).values())
        if now is not None and known:
            if not any(_looks_home(r, now) for r in known):
                return "placed"
            return "used" if ms.get("_lift") and _did_more(boxes, ms["_lift"]["box"]) else "returned"
        return "returned" if _hits(home, boxes, pad=0) else "placed"
    if clicked and bbs:
        x0, y0, x1, y1 = bbs[-1]
        home = (x0, y0, x1 - x0, y1 - y0)
        if _hits(home, boxes, pad=0):
            ms["_held"] = home
            return "held"
    return None


LOAD_TEXT = {
    "held": "; this click PICKED THE PIECE UP: it hangs on the pointer now and is not placed anywhere yet. Click the "
            "spot where it should go to put it down",
    "placed": "; the piece you were holding was put down",
    "returned": "; the piece you were holding went back to where it came from: that spot did not take it",
    "used": "; the piece you were holding went back to where it came from, but something else changed as well, so it "
            "may have done its work there: read the change"}


def _held_text(ms, parts):
    """Prompt text while a piece hangs on the pointer. It names the piece: told only that it held "a piece", the model
    took the bowl in its hand for the bottle it had held before (Ep4 12-16)."""
    if not ms.get("_held"):
        return ""
    i = (ms.get("_lift") or {}).get("part")
    which = (f": part {i} ({_kind(parts[i]['triangle'])}). Its number still marks the empty place it came from"
             if i in parts else "")
    return (f"\nYou are HOLDING a piece on the pointer now{which}. In image 1 it is at the left edge, mostly off screen. "
            "It is not placed. Your next click puts it down: click the part where it should go. A drag is not needed.")


def _track_moved(ms, load, part, parts, before, now):
    """Remember a piece that was picked up and put down elsewhere.

    The engine may go on reporting such a piece at its old place (Ep4 12-15: a weight lay on the scales, its number
    stayed on the empty shelf, and the agent clicked the shelf to take it back). ms["_away"] = {part: its old place,
    with a picture of that place with and without the piece}."""
    if load == "held":
        ms.pop("_lift", None)
        c = parts.get(part) if type(part) is int else None
        box = c.get("bbox") if c else None
        if box and len(box) == 4 and part not in ms.get("_sites", ()):      # a spot that takes pieces is no piece
            x0, y0, x1, y1 = (max(0, int(v)) for v in box)
            full, empty = before[y0:y1, x0:x1].copy(), now[y0:y1, x0:x1].copy()
            if full.size:
                ms["_lift"] = {"part": part, "xy": _xy(c), "box": (x0, y0, x1, y1), "full": full, "empty": empty}
    elif load in ("placed", "returned", "used"):
        lift = ms.pop("_lift", None)
        if load == "placed":
            if type(part) is int:
                ms.setdefault("_sites", set()).add(part)
            if lift:
                ms.setdefault("_away", {})[lift["part"]] = {**lift, "onto": part}


LEFT_SHARE = 0.2                 # share of a piece's old place that must look different once the piece has left it


def _lies_at(ms, i, parts, goal):
    """A control for piece i at the place where it lies now, or None if i is not such a piece or the place is unknown.

    The model goes on naming a piece by its number after it was put down; rejecting that cost five answers in a row
    (Ep4 12-16). goal = something is to be dropped on the piece. To take it, the spot it lies on is used, which is
    known to give it back, unless other pieces lie there too."""
    away = ms.get("_away") or {}
    if type(i) is not int or i in parts or i not in away:
        return None
    rec, xy = away[i], None
    if type(rec["onto"]) is not int:
        xy = rec.get("end")
    elif rec["onto"] in parts:
        xy = _xy(parts[rec["onto"]])
        alone = sum(r["onto"] == rec["onto"] for r in away.values()) == 1
        if rec.get("off") and (goal or not alone):
            xy = (xy[0] + rec["off"][0], xy[1] + rec["off"][1])
    if not xy:
        return None
    x, y = int(xy[0]), int(xy[1])
    return {"screen": [x, y], "triangle": f"piece_{i}_at_{x}_{y}", "bbox": [x - 12, y - 12, x + 12, y + 12]}


def _landing(boxes, end, size, spot):
    """Where a piece came to lie, relative to the spot's reported position: the middle of the one changed area of about
    its size at the end of the drag. None if there is no such area, e.g. when the whole scale tilted."""
    fits = [b for b in boxes if _hits((int(end[0]) - 60, int(end[1]) - 60, 120, 120), [b], pad=0)
            and all(0.4 * s <= v <= 1.5 * s for v, s in zip(b[2:], size))]
    if len(fits) != 1 or spot is None:
        return None
    x, y, w, h = fits[0]
    return x + w / 2 - spot[0], y + h / 2 - spot[1]


def return_point(rec, places, parts):
    """Keep a release intended to send a piece home clear of another receiver."""
    import math
    home = tuple(map(int,rec["xy"]))
    source = rec.get("onto")
    if len(places)!=2 or source not in places or any(p not in parts for p in places):
        return home
    other = next(p for p in places if p!=source)
    a,b = _xy(parts[source]),_xy(parts[other])
    span = math.dist(a,b)
    distance = math.dist(home,b)
    if distance<1 or distance>=.64*span or distance>=math.dist(home,a):
        return home
    offset = min(.25*span,.64*span-distance)
    out = tuple(round(x+(x-y)*offset/distance) for x,y in zip(home,b))
    return out if 40<out[0]<1496 and 120<out[1]<860 else home


def _track_drag(ms, drag, before, now, boxes, parts=None):
    """Remember a piece that a drag moved, like _track_moved does for clicks. Returns (moved, changed share of its old
    place), or None when the drag cannot tell.

    Ep4 12-16: a bowl dragged onto the scales kept its number on the empty shelf, and the next two drags, one of them
    the first try to fill it, ended there. Both ends must change: a dial turned in place changes only its own, and a
    line drawn between two parts changes little of either. A part of the same kind at the end may be a swap: skipped."""
    part, onto, box = drag["part"], drag["onto"], drag.get("box")
    old = (ms.get("_away") or {}).get(drag.get("piece"))
    if drag.get("home"):                          # taken back to its first place: only that place can tell
        back = bool(old) and bool(_looks_home(old, now))
        if back:
            del ms["_away"][drag["piece"]]
        return back, 0.0
    if old:
        there = _hits((int(drag["end"][0]) - 60, int(drag["end"][1]) - 60, 120, 120), boxes, pad=0)
        if there:                                 # moved on from where it lay; _without_moved sees if it went home
            old.update(onto=onto, end=drag["end"], off=None)
            ms["_away"][drag["piece"]] = ms["_away"].pop(drag["piece"])      # kept in the order of putting down
        return there and not _looks_home(old, now), 0.0
    if type(part) is not int or part in ms.get("_sites", ()) or drag.get("same") or not box or len(box) != 4:
        return None
    x0, y0, x1, y1 = (max(0, int(v)) for v in box)
    ex, ey = drag["end"]
    full, empty = before[y0:y1, x0:x1].copy(), now[y0:y1, x0:x1].copy()
    if not full.size or (x0 <= ex <= x1 and y0 <= ey <= y1):
        return None
    share = float((cv2.absdiff(full, empty).max(axis=2) > 20).mean())
    moved = share >= LEFT_SHARE and _hits((int(ex) - 60, int(ey) - 60, 120, 120), boxes, pad=0)
    if moved:
        spot = _xy(parts[onto]) if parts and type(onto) is int and onto in parts else None
        ms.setdefault("_away", {})[part] = {"part": part, "xy": drag["xy"], "box": (x0, y0, x1, y1), "full": full,
                                            "empty": empty, "onto": onto, "end": drag["end"],
                                            "off": _landing(boxes, drag["end"], (x1 - x0, y1 - y0), spot)}
        if type(onto) is int:
            ms.setdefault("_sites", set()).add(onto)
    return moved, round(share, 2)


def _without_moved(ms, parts, img):
    """(parts without the pieces that are away from their reported place, prompt lines about those pieces)."""
    away = ms.get("_away") or {}
    lines = []
    for i, rec in list(away.items()):
        c = parts.get(i)
        if c is None:
            continue
        if _looks_home(rec, img) or math.dist(_xy(c), rec["xy"]) > 10:          # home again, or the engine reports where it went
            del away[i]
            continue
        onto = f"onto part {rec['onto']}" if type(rec["onto"]) is int else "at the point you chose"
        lines.append(f"  former part {i}: {_kind(c['triangle'])}, you took it from {tuple(map(int, rec['xy']))} and put "
                     f"it down {onto}. Image 1 shows no number on it, but you can go on using number {i}: it means the "
                     "piece where it lies now. If that misses, give \"point\" or \"end\" = where you see it in image 1")
    return {i: c for i, c in parts.items() if i not in away}, lines


def _note_refusal(ms, load, target):
    """The record of a drop the board refused, or None. Call it before _track_moved.

    A refused piece flies home, which changes the screen, so it must be told apart from a move that worked (Ep4 12-16:
    the same bowl was dropped on the same full pan again and again). Putting a piece back on its own place is fine."""
    piece = (ms.get("_lift") or {}).get("part")
    if load != "returned" or piece is None or piece == target:
        return None
    rec = {"piece": piece, "onto": target if type(target) is int else "a point",
           "placed": {i: r["onto"] if type(r["onto"]) is int else "a point"
                      for i, r in (ms.get("_away") or {}).items()}}
    if rec not in ms.setdefault("_refused", []):
        ms["_refused"].append(rec)
    return rec


def _explore_text(ms, parts):
    """Prompt lines: drops the board refused, and parts that were never used."""
    out = ""
    if ms.get("_refused"):
        out += "\nDrops the board REFUSED: " + "; ".join(
            f"piece {r['piece']} onto {r['onto']}" + (" while " + ", ".join(
                f"piece {i} lay on {on}" for i, on in r["placed"].items()) if r["placed"] else "")
            for r in ms["_refused"][-8:]) + ". Change something else on the board before you try such a drop again."
    used = ms.get("_used_parts")
    fresh = [i for i in parts if i not in used] if used else []
    if fresh:
        out += ("\nParts you have NEVER used yet: " + ", ".join(f"{i} ({_kind(parts[i]['triangle'])})" for i in fresh)
                + ". When a move is refused or you are going in circles, find out what one of each kind does.")
    return out


EXPLORE_AFTER = 3            # failed moves without a success between them before an untouched part is demanded
EXPLORE_MOVES = 3            # gestures since the last new kind of part before an untouched kind is demanded
EXPLORE_REJECTS = 2          # answers rejected per demand, then the model is free again


def _count_move(ms, used, parts):
    """Count gestures since a kind of part was used for the first time (ms["_moves"]). A point counts as the parts
    close to it."""
    near = [i for i in used if type(i) is int and i in parts]
    for i in used:
        if type(i) is str and i in parts:
            near += [j for j in parts if type(j) is int and math.dist(_xy(parts[i]), _xy(parts[j])) < 60]
    kinds, seen = {_kind(parts[i]["triangle"]) for i in near}, ms.setdefault("_used_kinds", set())
    ms["_moves"] = 0 if kinds - seen else ms.get("_moves", 0) + 1
    seen |= kinds


def _must_explore(ms, parts):
    """Never-used parts, one of which the next board action has to use; [] when the model is free.

    Naming the untouched parts in the prompt was not enough (Ep4 12-16: five refused drops in a row, each with another
    bowl, while the bottles stayed untouched), and counting failures was not either: putting a piece on and taking it
    off again always "works". The model still picks the part and the gesture."""
    if ms.get("_held") or ms.get("_explore_no", 0) >= EXPLORE_REJECTS:
        return []
    fresh = [i for i in parts if i not in ms.get("_used_parts", ())]
    new_kind = [i for i in fresh if _kind(parts[i]["triangle"]) not in ms.get("_used_kinds", ())]
    if ms.get("_fails", 0) >= EXPLORE_AFTER:
        return new_kind or fresh
    return new_kind if ms.get("_moves", 0) >= EXPLORE_MOVES else []


def _uses_any(a, fresh, parts):
    """Does the model's board action use one of the fresh parts (by number, or by a point on it)?"""
    chosen = list(a.get("parts") or []) if a.get("do") == "clicks" else [a.get("part")]
    if a.get("do") == "drag_to":
        chosen.append(a.get("to"))
    for i in chosen:
        if type(i) is int and i in fresh:
            return True
        if type(i) is str and i in parts and any(math.dist(_xy(parts[i]), _xy(parts[j])) < 60 for j in fresh):
            return True
    return False


SETTLE_POLLS = 8           # looks at the board after an action until it stands still (about 1 s each)


def _quiet_shot(ag, noise, acted):
    """(picture, areas that move by themselves, looks used).

    Without an action before it, whatever differs between two looks moves by itself. After an action the movement is
    its result (a beam that swings, a piece that slides): wait until it stops and never call it self-moving, or every
    later result in that area is thrown away (Ep4 12-15: a bowl reached the pan, reported as "nothing changed").
    Only what is still moving after all the looks is returned."""
    img = _shot(ag)
    for n in range(1, (SETTLE_POLLS if acted else 1) + 1):
        time.sleep(0.6)
        img2 = _shot(ag)
        moving = [r for r in _changes(img, img2)[1] if r not in noise]
        img = img2
        if not any(not _hits(r, noise) for r in moving):
            return img, [] if acted else moving, n
    return img, moving, n


LASTING = 3                # actions in a row after which an area never came to rest before it counts as self-moving


def _lasting(ms, moving):
    """Of the areas still moving after all the looks, those that did not come to rest after the actions before either.

    One slow result is no animation: a scale that was still levelling out once made both its pans self-moving for good,
    and the next piece put there was reported as not moved (Ep4 12-16)."""
    before = ms.get("_late", [])
    ms["_late"] = [*before, moving][-(LASTING - 1):]
    if len(before) < LASTING - 1:
        return []
    return [r for r in moving if all(_self_moving(r, late) for late in before)]


def _off_paper(ag, o, ms, plist):
    """plist without what lies on a paper that was already read (ea_puzzle.read_board_notes).

    The text of a page that was put away can still be reported, on the small paper. Offered as a part it counts as a
    piece never tried, and clicking it opens the page over the board (Ep4 12-16). The engine says what is under a
    point: a paper's box can also cover a piece standing next to it. An open page covers everything and hides nothing."""
    if not ms.get("_papers"):
        return plist
    papers = [h for h in o.keys("mouse") if h["name"] in ms["_papers"] and _area(h) < 0.25 * 1536 * 1024]
    out, dropped = [], []
    for c in plist:
        x, y = _xy(c)
        near = {h["name"] for h in papers if h["bbox"][0] <= x <= h["bbox"][2] and h["bbox"][1] <= y <= h["bbox"][3]}
        if near:
            try:
                near &= {a.get("name") for a in ag.lab.pick(int(x), int(y)).get("hits", []) if a.get("type") == "mouse"}
            except Exception:  # noqa: BLE001
                near = set()
        (dropped if near else out).append(c)
    names = sorted(c["triangle"] for c in dropped)
    if names and names != ms.get("_paper_parts"):
        ms["_paper_parts"] = names
        ag.emit("wander_paper", view=o.view, parts=names)
    return out


def _trace(ag, view, do, part, parts, spots):
    """Run record only, never shown to the model: the board right before a gesture, where every part is reported, and
    what the engine finds under the points used. Without it a refused drop cannot be told from a click beside a part
    that had moved (Ep4 12-15)."""
    n = ag.__dict__.get("_trace_n", 0) + 1
    if n > 60:
        return
    ag._trace_n = n
    under = []
    for x, y in spots:
        try:
            under.append([f"{a.get('type')}:{a.get('name')}" for a in ag.lab.pick(x, y).get("hits", [])][:6])
        except Exception as exc:  # noqa: BLE001
            under.append([f"error: {exc!r}"[:80]])
    name = None
    try:
        im = cv2.imread(ag.lab.observe(settle=False)["image_path"])
        for x, y in spots:
            cv2.circle(im, (int(x), int(y)), 14, (0, 0, 255), 3)
        folder = ag.run_dir / "wander"
        folder.mkdir(exist_ok=True)
        path = folder / f"{n:02d}_{view.replace('.xml', '')}.jpg"
        name = path.name if cv2.imwrite(str(path), im) else None
    except Exception:  # noqa: BLE001
        pass
    ag.emit("wander_act", view=view, do=do, part=part, spots=[[int(x), int(y)] for x, y in spots], under=under,
            image=name, parts={str(i): [c["triangle"], *map(int, _xy(c))] for i, c in parts.items()})


CENSUS_MAX = 10


def _census(ag, view, parts, why):
    """Run record only, never shown to the model and no input sent (DIAGNOSIS 101, Ep6 planks board cw1219182605):
    every engine object of the board (name, model, visible, reported point, box, part number if `wander` lists it)
    plus what the engine picks on a 128 px grid. The numbered parts there lay in the empty frame while the planks one
    can see had no number; which objects the visible pieces are could not be told from the run files."""
    if not isinstance(getattr(ag, "run_dir", None), PurePath):
        return                                       # no run folder (stub agents in tests): nothing to record into
    n = ag.__dict__.get("_census_n", 0) + 1
    if n > CENSUS_MAX:
        return
    ag._census_n = n
    try:
        objs = list(ag.lab.board().get("objects", []))
    except Exception as exc:  # noqa: BLE001
        ag.emit("board_census", view=view, why=why, err=repr(exc)[:120])
        return
    kept = {c.get("triangle"): i for i, c in parts.items() if isinstance(c, dict)}

    def ints(v, k):
        try:
            return [int(round(float(a))) for a in list(v)[:k]] if v is not None and len(v) >= k else None
        except (TypeError, ValueError):
            return None
    rows = []
    for x in objs[:150]:
        if not isinstance(x, dict):
            continue
        rows.append([x.get("triangle") or "", x.get("model") or "", bool(x.get("visible")),
                     ints(x.get("screen") or x.get("center"), 2), ints(x.get("bbox"), 4),
                     kept.get(x.get("triangle")) if x.get("triangle") else None])
    picks = {}
    for gy in range(64, 1024, 128):
        for gx in range(64, 1536, 128):
            try:
                names = [f"{a.get('type')}:{a.get('name')}" for a in ag.lab.pick(gx, gy).get("hits", [])
                         if isinstance(a, dict)][:3]
            except Exception:  # noqa: BLE001
                continue
            if names:
                picks[f"{gx},{gy}"] = names
    image = None
    try:
        im = cv2.imread(ag.lab.observe(settle=False)["image_path"])
        for r in rows:
            if r[4]:
                cv2.rectangle(im, (r[4][0], r[4][1]), (r[4][2], r[4][3]),
                              (0, 200, 255) if r[2] else (140, 140, 140), 1)
            if r[3]:
                cv2.circle(im, (r[3][0], r[3][1]), 7, (0, 255, 0) if r[5] is not None else (0, 0, 255), 2)
        folder = ag.run_dir / "census"
        folder.mkdir(exist_ok=True)
        path = folder / f"{n:02d}_{view.replace('.xml', '')}_{why}.jpg"
        image = path.name if cv2.imwrite(str(path), im) else None
    except Exception:  # noqa: BLE001
        pass
    ag.emit("board_census", view=view, why=why, objects=rows, picks=picks, image=image)


PROBE_S = 90                     # wall-clock cap of the gesture probe before a board is written off as inert
PROBE_PARTS = 12
PROBE_GESTURES = ("click", "hold", "right", "left", "up", "down")


def _own_name(c):
    """Name of a part's hit shape as the engine's pick reports it (tm_x / t_x -> x)."""
    return re.sub(r"^(t?[fspa]|tm|tpo|po|o)_", "", (c or {}).get("triangle") or "")


def _same_box(a, b, tol=4):
    try:
        return bool(a and b and len(a) == 4 and len(b) == 4 and all(abs(float(p) - float(q)) <= tol
                                                                     for p, q in zip(a, b)))
    except (TypeError, ValueError):
        return False


def probe_area(plan, screen=(1536, 1024)):
    """(x0, y0, x1, y1): the parts' boxes (or points +- gesture size) joined and padded by the largest gesture size.
    A picture change outside it is not the board's answer to a gesture: cw1219193816 took the hint button's glow
    (1229,947 60x60, in the HUD) as a reaction of the knobs board (DIAGNOSIS 103). Boxes covering over half the
    screen (whole-screen drop targets like tfp_<item>) are left out."""
    xs0, ys0, xs1, ys1, pad = [], [], [], [], 0.0
    for _i, c, at, _own, u in plan:
        pad = max(pad, float(u))
        b = c.get("bbox") if isinstance(c, dict) else None
        try:
            x0, y0, x1, y1 = (float(v) for v in b) if b and len(b) == 4 else (None,) * 4
        except (TypeError, ValueError):
            x0 = None
        if x0 is None or (x1 - x0) * (y1 - y0) > 0.5 * screen[0] * screen[1] or x1 <= x0 or y1 <= y0:
            x0, y0, x1, y1 = at[0] - u, at[1] - u, at[0] + u, at[1] + u
        xs0.append(x0); ys0.append(y0); xs1.append(x1); ys1.append(y1)
    if not xs0:
        return (0.0, 0.0, float(screen[0]), float(screen[1]))
    return (min(xs0) - pad, min(ys0) - pad, max(xs1) + pad, max(ys1) + pad)


def _in_area(r, area):
    """A change box (x, y, w, h) overlaps the area (x0, y0, x1, y1)."""
    x, y, w, h = r
    return x < area[2] and x + w > area[0] and y < area[3] and y + h > area[1]


def own_point(pick, c, boxes, step=24, most=160):
    """A point where the engine hits this part's own shape and no other part's (a shape with the same box counts as a
    layer of this one). A reported point can lie where several pieces' shapes overlap: on the Ep6 planks board every
    listed point hit two pieces (DIAGNOSIS 102). The reported point is kept when it is already such a point.
    None when no such point is found or the part has no shape/box."""
    own, b = _own_name(c), c.get("bbox")
    if not own or not b or len(b) != 4:
        return None
    try:
        cx, cy = map(float, _xy(c))
        x0, y0, x1, y1 = (int(round(float(v))) for v in b)
    except (TypeError, ValueError):
        return None
    grid = [(x, y) for y in range(y0 + step // 2, y1, step) for x in range(x0 + step // 2, x1, step)]
    grid.sort(key=lambda p: (p[0] - cx) ** 2 + (p[1] - cy) ** 2)
    for x, y in [(int(round(cx)), int(round(cy)))] + grid[:most]:
        if not (0 <= x < 1536 and 110 <= y < 1024):
            continue
        try:
            hits = {a.get("name") for a in pick(x, y).get("hits", []) if isinstance(a, dict) and a.get("type") == "mouse"}
        except Exception:  # noqa: BLE001
            return None
        if own in hits and all(_same_box(boxes.get(h), b) for h in hits - {own}):
            return (x, y)
    return None


def _engine(ag):
    """Every board object -> (point, box, visible); same-named objects are told apart by their order."""
    out, seen = {}, collections.Counter()
    for x in ag.lab.board().get("objects", []):
        if not isinstance(x, dict):
            continue
        name = x.get("triangle") or x.get("model") or ""
        seen[name] += 1
        k = name if seen[name] == 1 else f"{name}#{seen[name]}"
        p, b = x.get("screen") or x.get("center"), x.get("bbox")
        try:
            p = tuple(float(v) for v in list(p)[:2]) if p is not None and len(p) >= 2 else None
            b = tuple(float(v) for v in list(b)[:4]) if b is not None and len(b) >= 4 else None
        except (TypeError, ValueError):
            p = b = None
        out[k] = (p, b, bool(x.get("visible")))
    return out


def _engine_moved(a, b, tol=4):
    """[(object, what)] for objects that appeared, went, flipped visibility or moved between two `_engine` reads."""
    out = []
    for k in sorted(set(a) | set(b)):
        if k not in a or k not in b:
            out.append((k, "new" if k in b else "gone"))
            continue
        (pa, ba, va), (pb, bb, vb) = a[k], b[k]
        if va != vb:
            out.append((k, "shown" if vb else "hidden"))
        elif pa and pb and max(abs(pa[0] - pb[0]), abs(pa[1] - pb[1])) > tol:
            out.append((k, f"moved {int(pb[0] - pa[0])},{int(pb[1] - pa[1])}"))
        elif ba and bb and not _same_box(ba, bb, tol):
            out.append((k, "box changed"))
    return out


def _inert_probe(ag, view, parts, noise, ms, inv_now):
    """DIAGNOSIS 102 (Ep6 planks board, the only one showing the game's "Solve the puzzle" banner): before a board is
    written off as inert, try each part once with click, long press and a drag of about half its size in the four
    directions, at a point where the engine hits that part alone. Measured by the engine (objects that move, appear or
    flip) and by the picture (also the raw change the self-moving filter drops), all recorded. Returns a line for the
    model's history when something changed, else None. Once per inventory state; skipped without a run folder (stub
    agents in tests). Own points are kept as offsets from the reported point, so later steps act there too."""
    if not isinstance(getattr(ag, "run_dir", None), PurePath) or ms.get("_probed") == inv_now:
        return None
    ms["_probed"] = inv_now
    t0 = time.time()
    try:
        e0 = _engine(ag)
        time.sleep(0.6)
        e1 = _engine(ag)
    except Exception as exc:  # noqa: BLE001
        ag.emit("gesture_probe_done", view=view, found=None, err=repr(exc)[:120])
        return None
    still = {k for k, _ in _engine_moved(e0, e1)}       # objects that change by themselves (animations)
    boxes = {_own_name({"triangle": k}): v[1] for k, v in e1.items()}
    plan, off = [], {}
    for i, c in list(parts.items())[:PROBE_PARTS]:
        if not isinstance(c, dict):
            continue
        try:
            rx, ry = map(float, _xy(c))
        except (TypeError, ValueError):
            continue
        p = own_point(ag.lab.pick, c, boxes)
        if p is not None and c.get("triangle"):
            off[c["triangle"]] = (int(round(p[0] - rx)), int(round(p[1] - ry)))
        b = c.get("bbox")
        u = 60.0
        if b and len(b) == 4:
            u = max(60.0, min(160.0, 0.5 * min(float(b[2]) - float(b[0]), float(b[3]) - float(b[1]))))
        plan.append((i, c, p or (int(round(rx)), int(round(ry))), p is not None, u))
    ms["_own_off"] = off
    area = probe_area(plan)
    share = sum(w * h for _, _, w, h in noise) / float(1536 * 914)
    ag.emit("gesture_probe_start", view=view, parts=[[i, c.get("triangle"), [int(v) for v in at], own]
                                                     for i, c, at, own, _ in plan],
            still=sorted(still)[:10], noise=len(noise), noise_share=round(min(1.0, share), 3),
            area=[int(v) for v in area])
    try:
        before = _shot(ag)
    except Exception as exc:  # noqa: BLE001
        ag.emit("gesture_probe_done", view=view, found=None, err=repr(exc)[:120])
        return None
    eb, tried = e1, 0
    for i, c, (x, y), own, u in plan:
        for g in PROBE_GESTURES:
            if time.time() - t0 > PROBE_S:
                ag.emit("gesture_probe_done", view=view, found=None, why="time", tried=tried,
                        seconds=round(time.time() - t0, 1))
                return None
            tried += 1
            try:
                if g in ("click", "hold"):
                    ag.lab.move(x, y)
                    time.sleep(0.1)
                    ag.lab.click(x, y, hold=0.8) if g == "hold" else ag.lab.click(x, y)
                else:
                    dx, dy = {"right": (u, 0), "left": (-u, 0), "up": (0, -u), "down": (0, u)}[g]
                    x1, y1 = min(1530.0, max(5.0, x + dx)), min(1018.0, max(115.0, y + dy))
                    ag.lab.path([(x + (x1 - x) * k / 10, y + (y1 - y) * k / 10) for k in range(11)], step_s=0.04)
                ag.lab.wait(0.5, floor=0.35)
                after, ea = _shot(ag), _engine(ag)
                raw = _changes(before, after)[1]
            except Exception as exc:  # noqa: BLE001
                ag.emit("gesture_probe", view=view, part=i, gesture=g, at=[int(x), int(y)], err=repr(exc)[:100])
                continue
            moved = [f"{k}: {w}" for k, w in _engine_moved(eb, ea) if k not in still]
            big = [r for r in raw if not _self_moving(r, noise) and r[2] * r[3] >= 400]
            kept = [r for r in big if _in_area(r, area)]
            ag.emit("gesture_probe", view=view, part=i, triangle=c.get("triangle"), at=[int(x), int(y)], own=own,
                    gesture=g, engine=moved[:6], raw=[list(r) for r in raw[:4]], kept=[list(r) for r in kept[:4]],
                    off_board=[list(r) for r in big if r not in kept][:4])
            before, eb = after, ea
            if moved or kept:
                ag.emit("gesture_probe_done", view=view, found=g, part=i, tried=tried,
                        seconds=round(time.time() - t0, 1))
                how = {"click": "a click", "hold": "a long press",
                       "right": f"a drag by ({int(u)},0)", "left": f"a drag by ({-int(u)},0)",
                       "up": f"a drag by (0,{-int(u)})", "down": f"a drag by (0,{int(u)})"}[g]
                what = "; ".join(moved[:3]) if moved else ", ".join(f"area x{a}-{a + w} y{b_}-{b_ + h}"
                                                                    for a, b_, w, h in kept[:3])
                return (f"probe before giving up: {how} on part {i} changed the board ({what}). Earlier actions on "
                        f"this board changed nothing; build on this gesture")
    ag.emit("gesture_probe_done", view=view, found=None, tried=tried, seconds=round(time.time() - t0, 1))
    return None


def position_order(parts, clues):
    """Match complete ranked position descriptions to a sparse rectangular grid."""
    if not 2 <= len(parts) <= 9 or any(type(i) is not int for i in parts):
        return None
    xy = np.array([_xy(p) for p in parts.values()], dtype=float)
    span = np.ptp(xy, axis=0)
    if not np.isfinite(xy).all() or max(span) <= 0:
        return None
    # A narrow row or column need not be perfectly aligned.
    relative = (xy - (xy.min(axis=0) + span / 2)) * 2 / np.maximum(span, 1)
    relative[:, span < max(span) * .15] = 0
    grid = np.rint(relative).astype(int)
    if np.max(abs(relative - grid)) > .35:
        return None
    slots = {tuple(point): i for point, i in zip(grid, parts)}
    if len(slots) != len(parts):
        return None
    roman = "I II III IV V VI VII VIII IX".split()
    pattern = re.compile(r"\b([1-9]|[ivx]+)\b(?:\s+is|\s+at)?[\s(:=-]+"
                         r"((?:top|upper|bottom|lower|middle|center|left|right)\b"
                         r"(?:[ -]+(?:left|right|middle|center|top|bottom)\b)?)", re.I)
    plans = set()
    for clue in clues:
        ranked = {}
        for rank, label in pattern.findall(str(clue.get("value", ""))):
            if not rank.isdigit() and rank.upper() not in roman:
                continue
            k = int(rank) if rank.isdigit() else roman.index(rank.upper()) + 1
            label = label.lower()
            x = int("right" in label) - int("left" in label)
            y = int("bottom" in label or "lower" in label) - int("top" in label or "upper" in label)
            if (x, y) not in slots or k in ranked:
                break
            ranked[k] = slots[x, y]
        else:
            if set(ranked) == set(range(1, len(parts)+1)) and set(ranked.values()) == set(parts):
                plans.add(tuple(ranked[k] for k in sorted(ranked)))
    return list(plans.pop()) if len(plans) == 1 else None


def _screens(ag, cm, board):
    """{name: one-line summary} for every screen visited this episode (not puzzle boards)."""
    notes = collections.defaultdict(list)
    for c in cm.d.get("clues", []) if cm else []:
        v = str(c.get("view", "")).split("#")[0]
        if len(notes[v]) < 3:
            notes[v].append(f"{c.get('kind')}: {str(c.get('value'))[:70]}")
    out = {}
    for v, rec in ag.views.items():
        if v == board or rec.get("mg"):
            continue
        out[v] = "; ".join(notes.get(v, [])) or "-"
    return out


def recalled_screen(cm, target):
    """Only use the exact scene captured by this run, never a review or another episode."""
    from pathlib import Path
    path = cm.d.get("screens", {}).get(target)
    if not path or not getattr(cm, "imgdir", None):
        return None
    try:
        p = Path(path).resolve(strict=True)
        if p.parent == Path(cm.imgdir).resolve() and p.suffix.lower() == ".png":
            return cv2.imread(str(p))
    except (OSError, ValueError, TypeError):
        pass
    return None


def goto(ag, o, target, max_steps=14):
    """Walk the known view graph to target (BFS over the agent's own edges)."""
    for _ in range(max_steps):
        if o.view == target:
            return o
        prev, q = {o.view: None}, collections.deque([o.view])
        while q:
            u = q.popleft()
            if u == target:
                break
            for act, d in ag.neighbours(u):
                if d not in prev:
                    prev[d] = (u, act)
                    q.append(d)
        if target not in prev:
            # not reachable from here through known edges: step back to the top and try from there
            if len(o.stack) > 1:
                o = ag.go_back(o)
                continue
            return o
        step = target
        while prev[step][0] != o.view:
            step = prev[step][0]
        o2 = ag.step_nav(o, prev[step][1])
        if o2.view == o.view and o2.sig() == o.sig():
            return o2
        o = o2
    return o


def _crop(img, box):
    try:
        x0, y0, x1, y1 = [int(v) for v in box]
    except Exception:
        return None
    h, w = img.shape[:2]
    x0, x1 = sorted((max(0, min(w, x0)), max(0, min(w, x1))))
    y0, y1 = sorted((max(0, min(h, y0)), max(0, min(h, y1))))
    if x1 - x0 < 24 or y1 - y0 < 24:
        return None
    c = img[y0:y1, x0:x1]
    s = 1100 / max(c.shape[:2])
    return cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC) if s > 1 else c


@solver("*")
def wander(ag, o, ms):
    cm = ag.clue_memory()
    if not cm:
        ms["wander"] = "no vision model"
        return o
    view, help_txt = o.view, ms.get("help") or ""
    own = list(ms.get("board_notes") or [])
    if own:                          # papers attached to this very board (ea_puzzle.read_board_notes)
        help_txt += "\". Instructions found on the board itself, follow these first: \"" + " / ".join(own)
    pages = list(ms.get("_note_pages") or [])[-2:]
    notes =ms.setdefault("wander_notes", [])
    hist = ms.setdefault("wander_hist", [])
    # 12-11: a board on which nothing reacts waits for something done elsewhere (power, an item): skip the visit
    # until the inventory changes (Ep1 pipes: 40 clicks, 280 s, nothing moved)
    inv_now = (tuple(sorted(getattr(o, "inv", None) or {})), getattr(o, "used", None))   # inventory + progress
    if ms.get("_inert_inv") is not None:
        if ms["_inert_inv"] == inv_now:
            ms["wander"] = "board still inert, no progress or new item since: skipped"
            return o
        ms["_inert_inv"], ms["_inert"] = None, 0
    looks, last, last_part = 0, None, None
    ms.pop("_held", None)            # leaving the board lets go of whatever an earlier visit held
    ms.pop("_lift", None)
    ms.pop("_drag", None)
    queue = []                       # drags and clicks still to play from one "moves" answer
    click_plan = None
    attempted_drops = set()
    probing = False                  # the last action was a click to find out which part can be picked up
    asked = 0                        # model answers; the moves played from one answer are not counted
    idle_calls = 0
    gesture_count = 1
    t0 = time.time()
    ag.say(f"  wander: start on {view} ({len(notes)} notes from earlier visits)")
    for step in range(STEPS * 5):
        if time.time() - t0 > VISIT_S:
            ms["wander"] = f"visit time cap ({VISIT_S}s) after {step} steps, {looks} looks"
            ag.say("  wander: " + ms["wander"])
            return ag.observe()
        if o.view != view:
            o = goto(ag, o, view)
            if o.view != view:
                ms["wander"] = f"lost the board (at {o.view})"
                return o
        # 12-10: parts of the screen that change by themselves (a blinking button, an animation) were read as
        # "the puzzle reacted" (Ep1 chips: "solved" from a 10x30 px blink): learn them from a quiet second shot
        noise = ms.setdefault("_noise", [])
        img, moving, looked = _quiet_shot(ag, noise, acted=last is not None)
        if last is None:
            noise += moving
        elif looked > 1 or moving:
            ag.emit("wander_settle", view=view, looks=looked, still_moving=moving)
        plist = [c for c in controls(ag, o)                # a "part" as big as the screen is a backdrop, not a control
                 if not (c.get("bbox") and len(c["bbox"]) == 4
                         and (c["bbox"][2] - c["bbox"][0]) * (c["bbox"][3] - c["bbox"][1]) > 0.5 * 1536 * 1024)]
        # 12-10: a part keeps its number for good (keyed by the game object), even after it moves: with numbers
        # re-dealt in reading order every step, "part 0" was a chip one step and a circle the next (Ep1 chips)
        if step==0 and len(plist)<4:
            visual=discover(img)
            ms["_visual_sites"]=list(visual.controls()) if visual else []
            if visual:
                ag.emit("visual_sites",view=view,count=len(visual.xy),original=len(plist))
        for site in ms.get("_visual_sites",[]):
            if all(np.linalg.norm(np.subtract(_xy(site),_xy(c)))>20 for c in plist):
                plist.append(site)
        plist = _off_paper(ag, o, ms, plist)
        off = ms.get("_own_off") or {}
        if off:                          # DIAGNOSIS 102: act where the engine hits this part alone (set by the probe)
            plist = [dict(c, screen=(_xy(c)[0] + off[c["triangle"]][0], _xy(c)[1] + off[c["triangle"]][1]))
                     if c.get("triangle") in off else c for c in plist]
        pid, by = ms.setdefault("_pids", {}), {}
        for c in plist:
            k = (c.get("model") or "") + "|" + c["triangle"]
            n = 1
            while pid.get(k) in by:                      # two pieces share a name: tell them apart
                n += 1
                k = (c.get("model") or "") + "|" + c["triangle"] + f"#{n}"
            if k not in pid:
                pid[k] = len(pid)
            by[pid[k]] = c
        parts = dict(sorted(by.items()))
        if step == 0:
            _census(ag, view, parts, "start")              # record only (DIAGNOSIS 101)
        # 12-10: what each move did, per board state (where every part is): a move that did nothing is not offered
        # again until the board changes (Ep1 chips: the same blocked drag three times in a row)
        sig = tuple(sorted((i, int(_xy(c)[0]) // 25, int(_xy(c)[1]) // 25) for i, c in parts.items()))
        sig = (sig, _visual_state(ms, img, noise))
        dead, worked = ms.setdefault("_dead", set()), ms.setdefault("_worked", [])
        imgs = [_annot(img, parts)]
        went, flow = None, False         # flow: the last move worked, so the next planned one may follow
        filled = False                   # the last action brought the contents to the container of a plan line
        if last is not None:
            ch, boxes = _changes(last, img)
            boxes = [r for r in boxes if not _self_moving(r, noise) and r[2] * r[3] >= 400]   # drop self-changing and tiny areas
            if not boxes:
                ch = "nothing on screen changed"
            # 12-14: a batch of clicks ("clicks") moved several parts: a change on any of them is the parts' own
            bbs = [b_ for b_ in (last_bb if last_bb and not isinstance(last_bb[0], (int, float)) else [last_bb])
                   if b_ and len(b_) == 4]

            def on_part(r):
                x, y, w, h = r
                return any(x < bb[2] and x + w > bb[0] and y < bb[3] and y + h > bb[1] for bb in bbs)
            own = [r for r in boxes if on_part(r)]
            far = [r for r in boxes if not on_part(r)]
            if boxes:
                ch = ("the part itself moved" if own else "the part itself did not move") + "; " + (
                    "elsewhere changed: " + ", ".join(f"area x{x}-{x + w} y{y}-{y + h}" for x, y, w, h in far)
                    + " (outlined red in image 2)" if far else "nothing else on the board changed")
            load, refused = _pointer_load(ms, boxes, bbs, hist[-1].startswith("click"), img), None
            to = ms.pop("_bringing", None)
            if to is not None and load == "used":
                filled, source = True, (ms.get("_lift") or {}).get("part")
                ms.setdefault("_filled", []).append(to)
                ms.setdefault("_spent", set()).add(source)
                ag.emit("wander_filled", view=view, container=to, source=source, filled=list(ms["_filled"]))
                # the visit length is fixed at its start; a plan that works is not dropped two lines before its end
                ea_budget.extend(min(LINE_S, ag.remaining() - 5))
            if load:
                ch += LOAD_TEXT[load]
                ag.emit("wander_held", view=view, state=load, after=hist[-1][:60])
                refused = _note_refusal(ms, load, last_part)
                if refused:
                    ag.emit("wander_refused", view=view, piece=refused["piece"], onto=refused["onto"],
                            placed={str(i): on for i, on in refused["placed"].items()})
                _track_moved(ms, load, last_part, parts, last, img)
            drag = ms.pop("_drag", None)
            if drag and boxes and not load:
                went = _track_drag(ms, drag, last, img, boxes, parts)
                if went:
                    ag.emit("wander_drag", view=view, part=drag["part"], onto=drag["onto"], moved=went[0], share=went[1])
            flow = bool(boxes) and load != "returned" and not (went and not went[0])
            if queue and queue[0].get("shared_drop") and drag:
                # A destination can consume a piece without displaying it there.
                flow = bool(boxes) and load not in ("held","returned") and not refused
            if (click_plan and not boxes and not queue and not load and not probing and
                    click_plan not in attempted_drops and len(attempted_drops)<2 and
                    all(i in parts for i in click_plan)):
                attempted_drops.add(click_plan)
                names={i:_kind(p["triangle"]) for i,p in parts.items()}
                question=(f"Instruction: {help_txt}. Parts: {names}. The ordered list {click_plan} "
                          "was clicked but nothing changed. Are they ingredients or objects which "
                          "all belong inside one common receptacle on the board? If so identify "
                          "that destination by its annotated part number. No buttons, locks or "
                          "tiles. JSON {\"container\": number or null}.")
                answer=cm.vlm.ask(question,[imgs[0]],max_tokens=80,tag="shared_drop")
                dest=answer.get("container")
                if type(dest) is int and dest in parts and dest not in click_plan:
                    queue=[dict(do="drag_to",part=i,to=dest,shared_drop=True,
                                why="try ordered items in the shared container") for i in click_plan]
                    ag.emit("shared_drop",sources=click_plan,container=dest)
                    flow=True
            click_plan=None
            while load == "held" and queue and queue[0].get("probe"):      # found: the other candidates are not needed
                queue.pop(0)
            if queue and queue[0].get("needs_held"):      # only a source that really hangs on the pointer is brought on
                flow = load == "held"
            elif queue and queue[0].get("probe") and probing:      # the next candidate only while nothing has changed
                flow = not boxes
            hist[-1] += f" -> {ch}"
            pk =ms.pop("_pend", None)
            if pk:
                if boxes and not refused:
                    if pk[1] not in worked:
                        worked.append(pk[1])
                    if load not in ("held", "returned"):      # a piece merely picked up or put back is no success
                        ms["_fails"] = ms["_explore_no"] = 0
                else:
                    dead.add(pk)
                    ms["_fails"] = ms.get("_fails", 0) + (not probing)
            if hist[-1].startswith(("click", "turn", "drag")):
                if boxes:
                    ms["_inert"] = -1
                elif ms.get("_inert", 0) >= 0:
                    ms["_inert"] = ms.get("_inert", 0) + gesture_count
            if ms.get("_inert", 0) >= 10 and not worked:
                found = _inert_probe(ag, view, parts, noise, ms, inv_now)       # DIAGNOSIS 102
                if found:
                    ms["_inert"] = -1
                    hist.append(found)
                    ag.say("  wander: " + found[:200])
                    queue.clear()
                    last = None              # the probe's own pictures were compared; start the next step afresh
                    continue
                ms["_inert_inv"] = inv_now
                ms["wander"] = "board inert: 10 actions changed nothing (something elsewhere is needed first)"
                ag.say("  wander: " + ms["wander"])
                _census(ag, view, parts, "inert")          # record only (DIAGNOSIS 101)
                return ag.observe()
            if not boxes and hist[-1].startswith(("turn", "drag")):
                hist[-1] += " (no effect: it may be at its end, so go the other way, or try another part)"
            ag.say(f"  wander: {hist[-1][:200]}")
            if boxes:
                mk = img.copy()
                for x, y, w, h in far:
                    cv2.rectangle(mk, (x - 6, y - 6), (x + w + 6, y + h + 6), (0, 0, 255), 3)
                imgs.append(mk)
                imgs.append(_close_ups(last, img, boxes))
            noise += _lasting(ms, moving)
        parts, moved_lines = _without_moved(ms, parts, img)
        imgs[0] = _annot(img, parts)
        gone = sorted(ms.get("_away") or {})
        if gone != ms.get("_away_seen", []):
            ms["_away_seen"] = gone
            ag.emit("wander_away", view=view, parts=gone)
        scr ={key:value for key,value in _screens(ag, cm, view).items()
               if ms.get("wander_looked", {}).get(key, 0) < 2 and looks < LOOKS}
        prompt = ACT_PROMPT.format(
            help=help_txt,
            parts="\n".join(f"  part {i}: {_kind(p['triangle'])} at {tuple(map(int, _xy(p)))}"
                            for i, p in parts.items()) + "".join("\n" + s for s in moved_lines) or "  (none reported)",
            last_img=("\nImage 2 = the board after your last action, with what it changed elsewhere outlined in red. "
                      "Image 3 = close-ups of every change: before (left) / after (right)."
                      if len(imgs) > 1 else ""),
            notes="\n".join(f"- {n}" for n in notes[-25:]) or "(empty)",
            hist=("\n".join(hist[-10:]) or "(none)")
            + ("\nMoves that changed the board at some point: " + "; ".join(worked[-15:]) if worked else "")
            + ("\nIn the board as it is now these did nothing (do not repeat them): "
               + "; ".join(k for sg, k in dead if sg == sig) if any(sg == sig for sg, _ in dead) else "")
            + _explore_text(ms, parts)
            + _held_text(ms, parts),
            screens="\n".join(f"- {k}: {v[:160]}" for k, v in scr.items()) or "(none)")
        for page in pages:
            imgs.append(page)
            prompt += (f"\nImage {len(imgs)} = the instruction paper found on this board, shown enlarged. "
                       "It is put away now and is not part of the board.")
        start = False                    # a plan made just now, its sides stated by the instructions: play it at once
        if pages:
            start = "_amount_text" not in ms
            prompt += _amounts(ag, cm, view, ms, imgs[0], pages, help_txt, parts) + _lying(ms) + _fill_text(ms)
            start = start and bool(ms.get("_stated")) and not ms.get("_held")
        if queue and not flow:
            rest = [[q["part"], q["to"]] if q["do"] == "drag_to" else f"click {q['part']}" for q in queue]
            hist.append(f"moves: stopped there, not played: {rest}")
            prompt += "\n" + hist[-1]
            queue = []
        # a filled line is followed by the next one at once: what comes next is arithmetic, and asking for it piece by
        # piece took 114 s for five gestures that set up nothing (Ep4 12-16). Any move that fails goes back to the model
        # (the model only repeated the first line of a new plan, for 17 s: that one is played at once as well)
        planned = queue.pop(0) if queue else _next_line(ms, start) if filled or start else None
        if (planned is None and step == 0 and not ms.get("_held")
                and re.search(r"\b(order|sequence)\b", ms.get("help") or "", re.I)):
            order = position_order(parts, cm.d.get("clues", []))
            if order and order != ms.get("_position_order"):
                ms["_position_order"] = order
                ag.emit("position_order", view=view, parts=order)
                planned = dict(do="clicks", parts=order, why="ranked positions from an observed clue")
        fresh = _must_explore(ms, parts) if planned is None else []
        if fresh:
            fails, moves = ms.get("_fails", 0), ms.get("_moves", 0)
            ag.emit("wander_explore", view=view, state="demanded", parts=fresh, fails=fails, moves=moves)
            prompt += ((f"\nYour last {fails} moves failed." if fails >= EXPLORE_AFTER else
                        f"\nYour last {moves} moves only used kinds of parts you already know, and the board is not "
                        "solved.") + " More moves of the same kind will not help. Your next "
                       "board action MUST use one of the parts that were never used: "
                       + ", ".join(f"{i} ({_kind(parts[i]['triangle'])})" for i in fresh)
                       + ". Choose the one that fits what lies on the board now and the instructions, and decide whether "
                         "to click it or to drag it onto another part.")
        if step == 0:
            for outcome in reversed(cm.d.get("outcomes", [])):
                if outcome["view"].split("#")[0] == view:
                    continue
                frame = cv2.imread(outcome["image"])
                if frame is not None:
                    imgs.append(frame)
                    prompt += (f"\nImage {len(imgs)} was observed after solving another puzzle. "
                               "Check whether it supplies a clue. Record relevant visual details in your notes.")
                    break
        if planned is None:
            if idle_calls >= IDLE_CALLS:
                ms["wander"] = f"yielded after {idle_calls} model calls without a board action"
                ag.emit("wander_idle", view=view, calls=idle_calls)
                return ag.observe()
            if idle_calls == IDLE_CALLS - 1:
                prompt += "\nLast request before leaving. Perform a board gesture now or give up."
            if asked >= STEPS:
                break
            asked += 1
            idle_calls += 1
        try:
            a = planned or cm.vlm.ask(prompt, imgs, max_tokens=500, tag="wander", width=1280)
        except Exception as e:
            ms["wander"] = f"model failed: {e!r}"[:120]
            return o
        do = a.get("do")
        why = str(a.get("why", ""))[:100]
        seen_now = str(a.get("seen") or "").strip()[:120]
        if seen_now and len(hist) and "seen now:" not in hist[-1]:
            # 12-14 (Ep2 dot-matrix code board): 20 clicks "to map the digit" with no value ever read; the reading of
            # the changed area is kept with the action that caused it
            hist[-1] += f" [seen now: {seen_now}]"
        last = None
        gesture_count = 1
        if do == "moves":
            # one answer per drag left 5 drags in a 214 s visit (Ep4 12-16); each still gets its own look at the board
            raw = a.get("moves") if isinstance(a.get("moves"), list) else []
            away = ms.get("_away") or {}
            pairs = [m for m in raw if isinstance(m, (list, tuple)) and len(m) == 2 and m[0] != m[1]
                     and all((type(v) is int and (v in parts or v in away)) or (n == 1 and v is None and m[0] in away)
                             for n, v in enumerate(m))][:8]
            # a piece that an earlier move of this answer takes away does not lie right any more
            lies = [m[0] in away and away[m[0]]["onto"] == m[1] and all(q[0] != m[0] for q in pairs[:n])
                    for n, m in enumerate(pairs)]
            right = [m for m, ok in zip(pairs, lies) if ok]
            pairs = [m for m, ok in zip(pairs, lies) if not ok]
            fill = a.get("fill")
            if not (isinstance(fill, list) and len(fill) == 2 and type(fill[1]) is int and fill[0] != fill[1]
                    and (fill[0] is None or (type(fill[0]) is int and fill[0] in parts))
                    and (fill[1] in parts or fill[1] in away) and not ms.get("_held")):
                fill = None
            tries = []
            if fill:
                # what did nothing on the board as it is now is not tried again; after a move it may react
                idle = () if pairs else [i for i in parts if (sig, f"click part {i}") in dead]
                tries = _sources(ms, parts, fill[0], {fill[1], *(v for m in pairs for v in m), *idle})
                if not tries:
                    ms.setdefault("_fills", []).append(fill)
                    fill = None
            ag.emit("wander_moves", view=view, moves=pairs, asked=raw[:12], fill=fill, tries=tries)
            if right and not pairs and not fill:
                hist.append(f"moves: nothing to do, these pieces already lie there: {right}")
                continue
            if not pairs and not fill:
                hist.append(f"moves: no valid [part, to] in {str(raw)[:80]} (parts now: {sorted(parts)})")
                continue
            queue = [{"do": "drag_to", "part": m[0], "to": m[1], "why": why, "home": m[1] is None} for m in pairs]
            if fill:
                queue += [{"do": "click", "part": i, "why": why, "probe": True} for i in tries]
                queue[-len(tries)]["fill"] = fill
                queue.append({"do": "click", "part": fill[1], "why": why, "needs_held": True})
            a = queue.pop(0)
            do = a["do"]
        probing = a.get("probe") is True
        if do == "click" and a.get("fill"):             # tried once: the board's answer decides what comes next
            ms.setdefault("_fills", []).append(a["fill"])
        if do in ("click","drag","drag_to") and "point" in a:
            target=visual_target(a["point"],img.shape)
            if not target:
                hist.append("Point rejected. Use a visible target inside the play area.")
                continue
            a["part"]=target["triangle"]
            parts[a["part"]]=target
        if do=="drag_to" and "end" in a:
            target=visual_target(a["end"],img.shape)
            if not target:
                hist.append("Destination rejected. Select an interior target.")
                continue
            a["to"]=target["triangle"]
            parts[a["to"]]=target
        holding = bool(ms.get("_held"))
        if holding and do == "drag_to":
            # the piece is in the hand already: a drag would press on the empty place it came from and put it back
            # there (Ep4 12-16: the first bottle ever picked up was lost that way). Carry it to the target instead.
            lifted = (ms.get("_lift") or {}).get("part")
            if lifted is not None and type(a.get("part")) is int and a["part"] != lifted:
                hist.append(f"drag_to: rejected; you are holding part {lifted}, not part {a['part']}. Click where part "
                            f"{lifted} should go, or click part {lifted} to put it back")
                continue
            ag.emit("wander_carry", view=view, part=lifted, onto=a.get("to"))
            a = {**a, "do": "click", "part": a.get("to"), "times": 1}
            do = "click"
        home = a.get("home") is True and do == "drag_to"
        if home:
            rec = (ms.get("_away") or {}).get(a["part"])
            if not rec:                      # it went back by itself: the board is not as planned, so the model decides
                hist.append(f"drag_to: part {a['part']} is at its first place already")
                queue = []
                continue
            x, y = return_point(rec, ms.get("_places") or (), parts)
            if (x,y) != tuple(map(int,rec["xy"])):
                ag.emit("return_clearance",part=a["part"],origin=rec["xy"],release=[x,y])
            a["to"] = f"home_{a['part']}"
            parts[a["to"]] = {"screen": [x, y], "triangle": a["to"], "bbox": [x - 12, y - 12, x + 12, y + 12]}
        piece = host = None              # a piece that lies elsewhere, named by its number; what the target piece lies on
        put_on = a.get("part")           # what a held piece is put down on
        if do in ("click", "drag", "drag_to"):
            spot = _lies_at(ms, a.get("part"), parts, goal=holding)
            if spot and holding:
                put_on = ms["_away"][a["part"]]["onto"]
            goal = _lies_at(ms, a.get("to"), parts, goal=True) if do == "drag_to" else None
            if spot:
                piece, a["part"] = a["part"], spot["triangle"]
                parts[a["part"]] = spot
            if goal:
                host, a["to"] = ms["_away"][a["to"]]["onto"], goal["triangle"]
                parts[a["to"]] = goal
        part = a.get("part")
        p = parts.get(part) if type(part) in (int,str) else None
        if fresh and do in ("click", "clicks", "drag", "turn", "drag_to"):
            ok = any(_uses_any(m, fresh, parts) for m in (a, *queue))
            ag.emit("wander_explore", view=view, state="followed" if ok else "rejected", do=do, part=part)
            if not ok:
                ms["_explore_no"] = ms.get("_explore_no", 0) + 1
                if ms["_explore_no"] >= EXPLORE_REJECTS:
                    ms["_moves"] = 0
                hist.append(f"{do} part {part}: rejected; use a part that was never used: {fresh}")
                continue
            ms["_explore_no"] = 0
        if do == "clicks":
            # 12-14 (Ep1 pipe board, 36 tiles): one model call per click spent the whole 8-min visit on 14 tiles; a
            # planned batch of clicks is one call
            seq = [i for i in (a.get("parts") or []) if isinstance(i, int) and i in parts][:12]
            if not seq:
                hist.append(f"clicks: no valid parts in {a.get('parts')} (parts now: {sorted(parts)})")
                continue
            key = f"clicks parts {seq}"
            if (sig, key) in dead:
                hist.append(f"{key}: refused, it did nothing in this same board state")
                continue
            ms["_pend"] = (sig, key)
            ms.setdefault("_used_parts", set()).update(seq)
            _count_move(ms, seq, parts)
            if ms.get("_no_click"):
                gesture_count = min(4, len(seq))
            ag.emit("wander_act", view=view, do=do, batch=seq, spots=[_xy(parts[i]) for i in seq])
            if len(seq)>=3 and len(set(seq))==len(seq) and len(parts)>len(seq):
                click_plan=tuple(seq)
            for i in seq:
                x, y = map(int, _xy(parts[i]))
                ag.lab.move(x, y)
                time.sleep(0.1)
                ag.lab.click(x, y)
                ag.lab.wait(0.45, floor=0.3)
            last, last_bb = img, [parts[i].get("bbox") for i in dict.fromkeys(seq)]
            last_part = list(dict.fromkeys(seq))[-1]
            hist.append(f"{key}: {why}")
        elif do in ("click", "drag", "turn", "drag_to") and p is None:
            hist.append(f"{do}: no part {part} (parts now: {list(parts)})")
            continue
        if p is not None and do in ("click", "drag", "turn", "drag_to"):
            key = f"{do} part {part}" + (f" onto part {a.get('to')}" if do == "drag_to" else
                                        f" by {a.get('degrees')} deg" if do == "turn" else
                                        f" by ({a.get('dx')},{a.get('dy')})" if do == "drag" else "")
            if (sig, key) in dead:
                hist.append(f"{key}: refused, it did nothing in this same board state; change the board first or "
                            f"try another part or move")
                continue
            ms["_pend"] = (sig, key)
            used = [part, a["to"]] if do == "drag_to" and type(a.get("to")) in (int, str) else [part]
            ms.setdefault("_used_parts", set()).update(used)
            _count_move(ms, used, parts)
            if probing:
                ms["_moves"] = 0
        if do == "clicks":
            pass                                           # done above; falls through to the solved check
        elif do == "click":
            x, y = map(int, _xy(p))
            n = int(a.get("times") or 1) if isinstance(a.get("times"), (int, float)) else 1
            _trace(ag, view, do, part, parts, [(x, y)])
            to = _carry(ms)
            if to is not None and to == (part if piece is None else piece):
                ms.setdefault("_brought", set()).add(to)
                ms["_bringing"] = to
            for _ in range(max(1, min(12, n))):
                ag.lab.move(x, y)
                time.sleep(0.1)
                ag.lab.click(x, y)
                ag.lab.wait(0.4, floor=0.3)
            last, last_bb, last_part = img, p.get("bbox"), put_on
            hist.append(f"click part {part} x{n}: {why}")
        elif do == "drag" and isinstance(a.get("dx", 0), (int, float)) and isinstance(a.get("dy", 0), (int, float)):
            x, y = _xy(p)
            dx, dy = float(a.get("dx") or 0), float(a.get("dy") or 0)
            if abs(dx) + abs(dy) < 4:
                hist.append(f"drag part {part}: zero length")
                continue
            ag.lab.path([(x + dx * i / 10, y + dy * i / 10) for i in range(11)], step_s=0.04)
            ag.lab.wait(0.5, floor=0.35)
            last, last_bb = img, p.get("bbox")
            ms["_drag"] = {"part": part, "onto": "a point", "xy": (x, y), "box": p.get("bbox"), "end": (x + dx, y + dy),
                           "piece": piece}
            hist.append(f"drag part {part} by ({int(dx)},{int(dy)}): {why}")
        elif do == "turn" and isinstance(a.get("degrees"), (int, float)):
            x, y = _xy(p)
            b = p.get("bbox")
            r = max(30.0, min(90.0, 0.3 * max(b[2] - b[0], b[3] - b[1]))) if b and len(b) == 4 else 40.0
            deg = max(-720.0, min(720.0, float(a["degrees"])))
            n = max(6, int(abs(deg) / 10))
            pts = [(x + r * math.sin(math.radians(deg * i / n)), y - r * math.cos(math.radians(deg * i / n)))
                   for i in range(n + 1)]
            ag.lab.path(pts, step_s=0.03)
            ag.lab.wait(0.5, floor=0.35)
            last, last_bb = img, p.get("bbox")
            hist.append(f"turn part {part} by {int(deg)} deg: {why}")
        elif do == "drag_to" and type(a.get("to")) in (int,str) and a["to"] in parts:
            (x0, y0), (x1, y1) = _xy(p), _xy(parts[a["to"]])
            _trace(ag, view, do, part, parts, [(x0, y0), (x1, y1)])
            ag.lab.path([(x0 + (x1 - x0) * i / 12, y0 + (y1 - y0) * i / 12) for i in range(13)], step_s=0.04)
            ag.lab.wait(0.5, floor=0.35)
            last, last_bb = img, p.get("bbox")
            ms["_drag"] = {"part": part, "onto": host if type(host) is int else a["to"], "xy": (x0, y0),
                           "box": p.get("bbox"), "end": (x1, y1), "piece": piece, "home": home,
                           "same": _kind(p["triangle"]) == _kind(parts[a["to"]]["triangle"])}
            hist.append(f"drag part {part} onto part {a['to']}: {why}")
        elif do == "look" and looks < LOOKS:
            if idle_calls >= IDLE_CALLS - 1:
                hist.append("look refused: use the evidence already collected")
                continue
            looks += 1
            target = str(a.get("screen", "")).strip()
            if target not in scr:
                target = next((k for k in scr if target and (target in k or k in target)), None)
            if not target:
                hist.append(f"look at {a.get('screen')}: no such screen")
                continue
            seen_n = ms.setdefault("wander_looked", {})
            if seen_n.get(target, 0) >= 2:
                looks -= 1
                hist.append(f"look at {target} refused: you already read it {seen_n[target]} times and the notebook "
                            f"has what you saw; use it now: set the board with the parts, and judge by what changes")
                continue
            seen_n[target] = seen_n.get(target, 0) + 1
            s = recalled_screen(cm, target)
            if s is not None:
                ag.emit("recall_screen", view=view, target=target)
                ag.say(f"  wander: reviewing the last image of {target} ({why})")
            else:
                ag.say(f"  wander: going to look at {target} ({why})")
                o = goto(ag, ag.observe(), target)
                if o.view != target:
                    hist.append(f"look at {target}: could not get there")
                    continue
                ag.lab.wait(0.6, floor=0.4)
                s = _shot(ag)
            pic, path = s, []
            for _ in range(3):                                     # the model may zoom in twice
                if idle_calls >= IDLE_CALLS - 1:
                    break  # reserve a decision for acting on the evidence
                idle_calls += 1
                try:
                    r = cm.vlm.ask(LOOK_PROMPT.format(help=help_txt, notes="\n".join(notes[-25:]) or "(empty)",
                                                      screen=target, why=why,
                                                      zoomed=f" (enlarged: cells {' > '.join(path)})" if path else ""),
                                   [img, _cells_grid(pic)], max_tokens=500, tag="wander_look", width=1400)
                except Exception:
                    break
                seen = str(r.get("seen", ""))[:400]
                if seen:
                    notes.append(f"{target}{' cells ' + ' > '.join(path) if path else ''}: {seen}")
                    ag.say(f"  wander: noted from {target}{' (zoom ' + ' > '.join(path) + ')' if path else ''}: "
                           f"{seen[:150]}")
                nxt = _cells_crop(pic, r.get("cells"))
                if nxt is None:
                    break
                pic = nxt
                path.append(",".join(map(str, r.get("cells"))))
            hist.append(f"looked at {target}: {why}")
            o = goto(ag, ag.observe(), view)
            continue
        elif do == "note" and a.get("text"):
            t = str(a["text"])[:300]
            # 12-10: a refusal used to reset the "two notes in a row" count, and a reworded note passed the
            # duplicate test (Ep2 birds: the same note 10 times): count refusals too, compare by words
            run = 0
            for h in reversed(hist):
                if not h.startswith("note"):
                    break
                run += 1
            words = set(t.lower().split())
            same = any(len(words & set(n.lower().split())) >= 0.6 * max(1, min(len(words), len(n.split())))
                       for n in notes[-6:])
            if same or run >= 2:
                hist.append("note refused: " + ("the notebook already says that" if same else "two notes in a row")
                            + "; act on the board now (click, drag or turn a part, or look at a screen)")
                if run >= 5:
                    ms["wander"] = f"gave up after {step} steps: only notes, no actions"
                    ag.say("  wander: stops (only notes, no actions)")
                    return ag.observe()
                continue
            notes.append(t)
            hist.append("note")
            ag.say(f"  wander: note: {t[:150]}")
            continue
        elif do == "give_up":
            ms["wander"] = f"gave up after {step} steps: {why}"
            ag.say(f"  wander: gives up ({why})")
            return ag.observe()
        else:
            hist.append(f"invalid action {json.dumps(a)[:80]}")
            continue
        idle_calls = 0
        o2, ok = _board_solved(ag, o, view, waits=(0.8,) if queue else (0.8, 1.2))
        if ok:
            ms["wander"] = f"solved in {step + 1} steps, {looks} looks, {time.time() - t0:.0f}s"
            ag.say(f"  wander: solved ({ms['wander']})")
            return o2
        o = ag.observe()
    ms["wander"] = f"{STEPS} steps, {looks} looks, not solved"
    return o
