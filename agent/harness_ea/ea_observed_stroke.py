"""observed_stroke: "connect the points with one line" boards, learnt from the screen one press at a time.

Points come from the board's controls and repeated artwork. A press counts only if a line appears between two points
in the picture. The search extends one path, remembers refused extensions and, after a wrong or dead-end step, reopens
the board and redraws the good part. Only the game decides when it is solved. No route, figure or layout is loaded.
"""
import re
import time

import cv2
import numpy as np

from .ea_puzzle import Puzzles, key_of, solver
from .ea_visual_parts import _fit, _gray, _patch, discover, play_area
from .solvers.graphs import euler_trail, point_seg_dist

BUDGET_S = 170
MAX_FRAMES = 160
STROKE_RE = re.compile(r"(?i)(?=.*\b(connect|join|link|draw|trace)\b)(?=.*\b(one|single|continuous|unbroken)\b)"
                       r"(?=.*\b(line|stroke|path)\b)")


class Done(Exception):
    """The game closed the board or reported the win."""


class Lost(Exception):
    """The board could not be reopened."""


def stroke_goal(text):
    return bool(STROKE_RE.search(" ".join((text or "").split())))


def edge(a, b):
    return frozenset((a, b))


def edges_of(path):
    return {edge(a, b) for a, b in zip(path, path[1:])}


def direct_pairs(xy, clear=22):
    """Pairs of points whose straight connection passes no third point."""
    n = len(xy)
    return {edge(i, j) for i in range(n) for j in range(i + 1, n)
            if all(point_seg_dist(xy[k], xy[i], xy[j]) > clear for k in range(n) if k not in (i, j))}


def across(field, a, b, reach, mark=36):
    """Samples of `field` across the segment a-b: one row per place along it, columns -reach..reach beside it.
    The ends are left out, because the marks of the two points cover them."""
    a, b = np.array(a, float), np.array(b, float)
    length = np.linalg.norm(b - a)
    if length < 30:
        return None
    t0 = min(max(.25, mark / length), .38)
    normal = np.array([a[1] - b[1], b[0] - a[0]]) / length
    p = (a + np.linspace(t0, 1 - t0, 41)[:, None] * (b - a))[:, None] + np.arange(-reach, reach + 1)[None, :, None] * normal
    return cv2.remap(np.float32(field), np.float32(p[..., 0]), np.float32(p[..., 1]), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def line_pairs(base, img, xy, pairs, thr=28):
    """Pairs joined by a new line since `base`. A glowing line is wide and lines meet at small angles, so what counts
    is that the change peaks on the segment itself, not that the picture beside it is unchanged."""
    d = np.max(cv2.absdiff(base, img), axis=2)
    out = set()
    for pair in pairs:
        i, j = sorted(pair)
        s = across(d, xy[i], xy[j], 24)
        if s is None:
            continue
        near = s[:, 10:39]                               # offsets -14..14
        top = near.max(axis=1)
        peak = near >= .9 * np.maximum(top, 1)[:, None]
        centre = (peak * np.arange(-14, 15)).sum(axis=1) / np.maximum(peak.sum(axis=1), 1)
        if ((top > thr) & (np.abs(centre) <= 6) & (s.min(axis=1) < .6 * top)).mean() >= .7:
            out.add(pair)
    return out


def visible_links(img, xy, pairs, contrast=8, agree=.6):
    """Pairs that the artwork already joins (groove, thread, rail): the same cross-section all along the segment.
    Only a hint for the order of tests. The board decides which of them can be drawn."""
    g = cv2.GaussianBlur(np.float32(_gray(img)), (3, 3), 0)
    out = set()
    for pair in pairs:
        i, j = sorted(pair)
        s = across(g, xy[i], xy[j], 16)
        if s is None:
            continue
        s = s - s.mean(axis=1, keepdims=True)
        x = np.arange(-16, 17, dtype=np.float32)
        s = s - np.outer(s @ x / (x @ x), x)             # shading of the board is not a link
        p = np.median(s, axis=0)
        if np.ptp(p) < contrast:
            continue
        p = p - p.mean()
        fit = (s @ p) / np.maximum(np.linalg.norm(s, axis=1) * np.linalg.norm(p), 1e-6)
        if (fit > .6).mean() >= agree:
            out.add(pair)
    return out


def stroke_points(img, seeds, r=20):
    """Seed positions that share one appearance, plus further copies of it on the board."""
    g = _gray(img)
    h, w = g.shape
    pts = []
    for x, y in seeds:
        p = int(round(x)), int(round(y))
        if play_area(*p, w, h, r + 8) and all(np.hypot(p[0] - q[0], p[1] - q[1]) > 25 for q in pts):
            pts.append(p)
    best, tpl = [], None
    for p in pts:
        t = _patch(g, p, r)
        if t.std() < 4:
            continue
        same = [q for q in pts if _fit(g, q, t)[0] >= .6]
        if len(same) > len(best):
            best, tpl = same, t
    if len(best) < 3:
        return pts
    out = list(best)
    c = cv2.matchTemplate(g, tpl, cv2.TM_CCOEFF_NORMED)
    c[~np.isfinite(c)] = 0
    peak = cv2.dilate(c, np.ones((2 * r + 1,) * 2, np.uint8))
    for y, x in np.argwhere((c == peak) & (c >= .66)):
        p = int(x + r), int(y + r)
        if play_area(*p, w, h, r) and all(np.hypot(p[0] - q[0], p[1] - q[1]) > 30 for q in out):
            out.append(p)
    return out


def press_offset(old, img, p, reach=80):
    """Distance from the pressed position to the centre of the mark that the press put there, or None."""
    d = np.max(cv2.absdiff(old, img), axis=2) > 28
    y, x = np.nonzero(d)
    near = (np.abs(x - p[0]) <= reach) & (np.abs(y - p[1]) <= reach)
    if near.sum() < 60 or near.sum() < .85 * len(x):
        return None
    (x0, x1), (y0, y1) = np.percentile(x[near], (1, 99)), np.percentile(y[near], (1, 99))
    if not 12 <= min(x1 - x0, y1 - y0) or max(x1 - x0, y1 - y0) > 1.4 * min(x1 - x0, y1 - y0):
        return None
    shift = int(round((x0 + x1) / 2 - p[0])), int(round((y0 + y1) / 2 - p[1]))
    return shift if np.hypot(*shift) <= 45 else None


def way(edges, src, dst):
    """Hotspot keys leading from view `src` to `dst` over the transitions seen so far, or None."""
    todo, seen = [(src, [])], {src}
    for view, keys in todo:
        if view == dst:
            return keys
        for (frm, k), to in edges.items():
            if frm == view and to not in seen:
                seen.add(to)
                todo.append((to, keys + [k]))
    return None


class StrokeSearch:
    """Depth-first search over one path, tested on the live board.

    env.press(mode, a, b): act on point b coming from a (a is None for the first point); raises Done on a win
    env.lines():           pairs drawn now
    env.reset():           reopen the board
    """
    PHASES = (("click", 2), ("drag", 2), ("click", 99), ("drag", 99))      # (gesture, starts tried with it)

    def __init__(self, env, xy, pairs, mem):
        self.env, self.xy, self.pairs, self.mem = env, xy, pairs, mem
        mem.setdefault("path", [])
        mem.setdefault("bad", set())
        mem.setdefault("phase", 0)
        mem.setdefault("starts", 0)
        mem.setdefault("yes", set())                     # connections seen drawn
        mem.setdefault("no", set())                      # connections refused without any other effect

    @property
    def mode(self):
        return self.PHASES[self.mem["phase"]][0]

    def steps(self, path):
        """Points the end of `path` can still be extended to."""
        head, used, key = path[-1], edges_of(path), tuple(path)
        return [j for j in range(len(self.xy)) if edge(head, j) in self.pairs and edge(head, j) not in used
                and edge(head, j) not in self.mem["no"] and (self.mode, key, j) not in self.mem["bad"]]

    def first(self, path, cand):
        """Untested connections first (those visible in the artwork before others), then new points, then near ones."""
        head, guides = path[-1], self.mem.get("guides") or ()
        return min(cand, key=lambda q: (edge(head, q) in self.mem["yes"], edge(head, q) not in guides, q in path,
                                        np.hypot(*np.subtract(self.xy[q], self.xy[head])), q))

    def cut(self):
        """Shorten the path to its last point that has an untested connection. Each is revisited this way once."""
        mem, path = self.mem, self.mem["path"]
        if mem.get("shifts") or not mem.get("drew"):
            return False
        seen = mem.setdefault("cut", set())
        for k in range(len(path) - 1, 0, -1):
            part = path[:k]
            cand = [j for j in self.steps(part) if edge(part[-1], j) not in mem["yes"] | seen]
            if cand:
                seen.add(edge(part[-1], self.first(part, cand)))
                path[:] = part
                return True
        return False

    def plan(self):
        """One trail over every connection seen so far, if it is longer than any path already drawn."""
        ids = {str(i): p for i, p in enumerate(self.xy) if any(i in e for e in self.mem["yes"])}
        seq = euler_trail(ids, [sorted(e) for e in self.mem["yes"]])
        if not seq or len(seq) <= self.mem.get("longest", 0):
            return None
        return [int(v) for v in seq]

    def trail(self, links, start=None):
        ids = {str(i): p for i, p in enumerate(self.xy) if any(i in e for e in links)}
        seq = euler_trail(ids, sorted(sorted(e) for e in links), None if start is None else str(start))
        return [int(v) for v in seq] if seq else None

    def route(self):
        """One trail over every link visible in the artwork or seen drawn, continuing the path if that is possible.
        None without such a trail. A refused link is dropped by the caller, then the route is made again."""
        mem, path = self.mem, self.mem["path"]
        guides, goal = mem.get("guides"), mem.get("route")
        if not guides or mem.get("shifts"):
            return None
        if not goal or path != goal[:len(path)]:
            links = (guides - mem["no"]) | mem["yes"]
            rest, goal = links - edges_of(path), None
            if path and rest:
                seq = self.trail(rest, path[-1])
                if seq and seq[0] != path[-1]:
                    seq.reverse()
                if seq and seq[0] == path[-1]:
                    goal = path + seq[1:]
            mem["route"] = goal = goal or (self.trail(links) if rest else list(path))
        if goal and len(path) >= len(goal):              # all of it is drawn and the game wants something else
            mem["longest"] = max(mem.get("longest", 0), len(path))
            mem["route"] = None
            guides.clear()
            return None
        return goal

    def rebuild(self, force=False):
        """Bring the board back to exactly the remembered path. `force` also clears an invisible line start."""
        path = self.mem["path"]
        for attempt in range(2):
            now = self.env.lines()
            if now or attempt or force:
                self.env.reset()
                now = self.env.lines()
                if now:
                    return False
            if not path:
                return True
            self.env.press(self.mode, None, path[0])
            for a, b in zip(path, path[1:]):
                self.env.press(self.mode, a, b)
            now = self.env.lines()
            if edges_of(path) == now or (attempt and edges_of(path) <= now):      # extra lines only after a clean start
                return True
        return False

    def run(self, left):
        mem, path, bad = self.mem, self.mem["path"], self.mem["bad"]
        n = len(self.xy)
        if self.env.lines() != edges_of(path) and not self.rebuild():
            return "cannot restore the path"
        last = None
        while left() > 0:
            mode = self.mode
            goal = self.route() if mem.get("drew") else None
            if goal and path != goal[:len(path)]:
                path.clear()
                if not self.rebuild(force=True):
                    return "cannot clear the board"
            if goal and not path:
                self.env.press(mode, None, goal[0])
                path.append(goal[0])
                last = goal[0]
                continue
            if not path:
                start = next((i for i in range(n) if (mode, (), i) not in bad), None)
                if start is None or (not mem.get("drew") and mem["starts"] >= self.PHASES[mem["phase"]][1]):
                    if mem.get("drew"):
                        return "all paths tried"
                    if mem["phase"] + 1 >= len(self.PHASES):
                        return "no gesture drew a line"
                    mem["phase"] += 1
                    mem["starts"] = 0
                    continue
                mem["starts"] += 1
                self.env.press(mode, None, start)
                path.append(start)
                last = start
                continue
            key, used, head = tuple(path), edges_of(path), path[-1]
            cand = [goal[len(path)]] if goal else self.steps(path)
            if not cand:
                mem["longest"] = max(mem.get("longest", 0), len(path))
                if self.cut():                           # look at every connection before redrawing a whole figure
                    if not self.rebuild():
                        return "cannot undo a step"
                    last = path[-1]
                    continue
                bad.add((mode, key[:-1], head))
                path.pop()
                plan = self.plan()
                while not plan and path and not self.steps(path):      # redraw once, not after every popped step
                    bad.add((mode, tuple(path[:-1]), path[-1]))
                    path.pop()
                kept = list(path)
                if plan:
                    mem["longest"] = len(plan)
                    path[:] = plan
                    if self.rebuild(force=True):
                        last = path[-1]
                        continue
                    path[:] = kept
                if not self.rebuild(force=not path):
                    return "cannot undo a step"
                last = path[-1] if path else None
                continue
            j = self.first(path, cand)
            want, before = edge(head, j), self.env.lines()
            self.env.press(mode, head, j)
            now = self.env.lines()
            gained = now - before
            if used | {want} <= now:
                mem["drew"] = True
                mem["yes"].add(want)
                path.append(j)
                last = j
                continue
            if len(path) == 1 and last is not None and now == {edge(last, j)}:
                mem["drew"] = True                       # the refused press had become the new start
                mem["yes"] |= now
                path[:] = [last, j]
                last = j
                continue
            if goal:
                mem["route"] = None
                if want in mem["yes"]:                   # drawn before, refused now: order matters, so no fixed route
                    mem["guides"].clear()
                mem["guides"].discard(want)
            if gained and not mem.get("shifts"):
                mem["shifts"] = True                    # a refused press moves the start: this step is untested
                mem["no"].clear()
            else:
                bad.add((mode, key, j))
                if now == used and len(path) > 1 and not mem.get("shifts"):
                    mem["no"].add(want)
            last = j
            if now != used or (mem.get("shifts") and len(path) > 1):
                if not self.rebuild():
                    return "cannot restore the path"
                last = path[-1]
        return "time"


class Board:
    """The live board as StrokeSearch sees it."""

    def __init__(self, ag, o, base, xy, pairs, mem):
        self.ag, self.o, self.view, self.mem = ag, o, o.view, mem
        self.base, self.xy, self.pairs = base, xy, pairs
        self.solved0 = Puzzles.engine_solved(ag)
        self.entry = getattr(ag, "last_entry", None)
        self.img = None

    def frame(self):
        self.ag.lab.move(6, 512)
        time.sleep(.12)
        return cv2.imread(self.ag.lab.observe(settle=True)["image_path"])

    def lines(self):
        if self.img is None:
            self.img = self.frame()
        return line_pairs(self.base, self.img, self.xy, self.pairs)

    def press(self, mode, a, b):
        if mode == "drag" and a is None:
            self.look()
            return
        lab, old = self.ag.lab, self.img
        if mode == "drag":
            lab.drag(self.xy[a], self.xy[b], steps=14)
        else:
            lab.move(*self.xy[b])
            time.sleep(.06)
            lab.click(*self.xy[b])
        lab.wait(.6, floor=.25)
        self.o = self.ag.observe()
        if self.o.view != self.view or (not self.solved0 and Puzzles.engine_solved(self.ag)):
            raise Done()
        self.img = self.frame()
        changed = None if old is None else int((np.max(cv2.absdiff(old, self.img), axis=2) > 28).sum())
        if a is None and changed and not self.mem.get("centred"):
            shift = press_offset(old, self.img, self.xy[b])
            if shift:                                    # all points are copies of one artwork: same offset
                self.mem["centred"] = True
                self.xy[:] = [(x + shift[0], y + shift[1]) for x, y in self.xy]
                self.ag.emit("stroke_centre", view=self.view, shift=shift, points=self.xy)
                self.mem.pop("guides", None)
        self.look()
        self.ag.emit("stroke_press", view=self.view, mode=mode, frm=a, to=b, changed=changed,
                     lines=sorted(sorted(p) for p in self.lines()), frame=self.save())

    def look(self):
        """Links visible in the untouched picture, read once the point centres are known."""
        if "guides" not in self.mem:
            self.mem["guides"] = visible_links(self.base, self.xy, self.pairs)
            self.ag.emit("stroke_guides", view=self.view, links=sorted(sorted(p) for p in self.mem["guides"]))

    def save(self):
        k =self.mem["frames"] = self.mem.get("frames", 0) + 1
        if k > MAX_FRAMES:
            return None
        d = self.ag.run_dir / "stroke"
        d.mkdir(exist_ok=True)
        name = f"{self.view.replace('.xml', '')}_{k:03d}.png"
        cv2.imwrite(str(d / name), cv2.resize(self.img, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA))
        return name

    def reset(self):
        if not self.entry or self.entry[1] != self.view:
            raise Lost("entry unknown")
        o = self.ag.go_back(self.o)
        for _ in range(4):                               # leaving can close the close-up the board was opened from
            keys = way(self.ag.edges, o.view, self.entry[0])
            h = next((h for h in o.hot if keys and key_of(h) == keys[0]), None)
            if not h:
                break
            o = self.ag.act_enter(o, h)
        if o.view == self.entry[0]:
            h = next((h for h in o.hot if key_of(h) == key_of(self.entry[2])), None)
            if h:
                o = self.ag.act_enter(o, h)
        self.o, self.img = o, None
        self.ag.emit("stroke_reset", view=self.view, now=o.view)
        if o.view != self.view:
            raise Lost(f"now at {o.view}")


@solver("*")
def observed_stroke(ag, o, ms):
    if not stroke_goal(ms.get("help")):
        return o
    from .ea_cluesolve import _xy, controls
    mem = ms.setdefault("_stroke", {})
    if mem.get("over"):
        return o
    if "xy" not in mem:
        ag.lab.move(6, 512)
        time.sleep(.3)
        base = cv2.imread(ag.lab.observe(settle=True)["image_path"])
        small = [c for c in controls(ag, o) if len(c.get("bbox") or ()) != 4
                 or (c["bbox"][2] - c["bbox"][0]) * (c["bbox"][3] - c["bbox"][1]) < .05 * base.shape[0] * base.shape[1]]
        seeds = [_xy(c) for c in small]
        found = discover(base)
        # copies found by matching share one offset; engine controls may be line pieces, so they only fill in
        mem["xy"] = [(int(x), int(y)) for x, y in (found.xy if found else stroke_points(base, seeds))]
        mem["base"] = base
        ag.emit("stroke_points", view=o.view, controls=seeds, repeated=len(found.xy) if found else 0, points=mem["xy"])
    xy = mem["xy"]
    if not 3 <= len(xy) <= 30:
        ms["observed_stroke"] = f"{len(xy)} points"
        return o
    ag.say(f"  stroke: {len(xy)} points, testing one connection at a time")
    pairs = direct_pairs(xy)
    env = Board(ag, o, mem["base"], xy, pairs, mem)
    end = time.time() + min(BUDGET_S, ag.remaining() - 2)
    try:
        note = StrokeSearch(env, xy, pairs, mem).run(lambda: end - time.time())
        mem["over"] = note != "time"
    except Done:
        ms["observed_stroke"] = f"board reacted as complete after path {mem['path']}"
        return ag.settle(max_s=4.0)
    except Lost as exc:
        mem["over"] = True
        note = f"board lost: {exc}"
    ms["observed_stroke"] = (f"{note}; {len(xy)} points, gesture {'found' if mem.get('drew') else 'not found'}, "
                             f"path {mem['path']}, {len(mem['bad'])} refused steps")
    ag.say(f"  stroke: {ms['observed_stroke'][:200]}")
    return ag.observe()
