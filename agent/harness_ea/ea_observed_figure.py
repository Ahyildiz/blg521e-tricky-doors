"""observed_figure: "connect the points to get the figure" boards, where the figure is drawn on another screen.

1. Every picture this run captured is searched for a drawn figure: small marks joined by thin straight lines.
2. A figure is laid over the points of the board (turned, scaled, tilted) and the best fits are ranked.
3. A fit is drawn on the board, read back from the screen and judged by the game. Wrong fits are erased or redrawn.
No figure, name, layout or answer is stored here: both sides come from the run's own screenshots.
"""
import itertools
import re
import time

import cv2
import numpy as np

from .ea_budget import VisitExpired
from .ea_observed_stroke import Board, Done, Lost, direct_pairs, edge, stroke_goal, stroke_points
from .ea_puzzle import Puzzles, key_of, solver
from .ea_visual_parts import _fit, _gray, _patch, discover

BUDGET_S = 170
SCAN_S = 45                              # time for reading new pictures per visit
MAX_COST = .35                           # misfit relative to the size of the figure
FIGURE_RE = re.compile(r"(?i)(?=.*\b(connect|join|link|draw|trace)\b)(?=.*\blines?\b)"
                       r"(?=.*\b(constellation|figure|shape|pattern|picture|drawing|image|symbol|sign|diagram)\b)")


def figure_goal(text):
    text = " ".join((text or "").split())
    return bool(FIGURE_RE.search(text)) and not stroke_goal(text)


# ------------------------------------------------------------------------------------------- figures in pictures
def _joined(R, thr, xy, rad, far=420, n=24):
    """Index pairs of marks with a thin line all the way between them."""
    i, j = np.triu_indices(len(xy), 1)
    d = xy[j] - xy[i]
    length = np.linalg.norm(d, axis=1)
    ok = (length <= far) & (length >= rad[i] + rad[j] + 16)
    i, j, d, length = i[ok], j[ok], d[ok], length[ok]
    if not len(i):
        return []
    t0, t1 = (rad[i] + 3) / length, 1 - (rad[j] + 3) / length
    t = t0[:, None] + np.linspace(0, 1, n)[None] * (t1 - t0)[:, None]
    p = xy[i][:, None] + t[..., None] * d[:, None]
    normal = np.stack([-d[:, 1], d[:, 0]], axis=1) / length[:, None]
    h, w = R.shape
    near = cv2.dilate(R, np.ones((5, 5), np.uint8))

    def at(img, q):
        x = np.clip(np.rint(q[..., 0]).astype(int), 0, w - 1)
        y = np.clip(np.rint(q[..., 1]).astype(int), 0, h - 1)
        return img[y, x] > thr
    on = at(near, p).mean(axis=1)
    beside = np.maximum(at(R, p + 8 * normal[:, None]).mean(axis=1), at(R, p - 8 * normal[:, None]).mean(axis=1))
    out = []
    for k in np.flatnonzero((on >= .9) & (beside <= .45)):
        a, b = int(i[k]), int(j[k])
        s = np.clip((xy - xy[a]) @ d[k] / length[k] ** 2, 0, 1)
        free = np.linalg.norm(xy - xy[a] - s[:, None] * d[k], axis=1) > rad + 2
        free[[a, b]] = True
        if free.all():                                   # no third mark on the way
            out.append((a, b))
    return out


def figures(img, most=40):
    """Drawn figures in a picture: [{"xy": [(x, y)], "edges": {frozenset}, "score": float}], best first."""
    g = cv2.GaussianBlur(_gray(img), (3, 3), 0)
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    dot = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    out = []
    for op in (cv2.MORPH_BLACKHAT, cv2.MORPH_TOPHAT):                    # dark ink and light ink
        R = cv2.morphologyEx(g, op, disk)
        for thr in (10, 16, 24, 36):
            m = np.uint8(R > thr)
            _, lab, st, _ = cv2.connectedComponentsWithStats(1 - m, connectivity=4)
            small = st[:, cv2.CC_STAT_AREA] < 400                        # a ring counts as one solid mark
            small[0] = False
            m[small[lab]] = 1
            n, _, st, cen = cv2.connectedComponentsWithStats(cv2.morphologyEx(m, cv2.MORPH_OPEN, dot))
            bw, bh, area = st[:, 2], st[:, 3], st[:, 4]
            keep = (area >= 25) & (np.maximum(bw, bh) <= 45) & (np.maximum(bw, bh) <= 2 * np.minimum(bw, bh)) \
                & (area > .5 * bw * bh)
            keep[0] = False
            xy, rad, area = cen[keep], np.maximum(bw, bh)[keep] / 2, area[keep]
            if not 4 <= len(xy) <= 300:                                  # more is texture at this threshold
                continue
            near = {}
            for a, b in _joined(R, thr, xy, rad):
                near.setdefault(a, set()).add(b)
                near.setdefault(b, set()).add(a)
            left = set(near)
            while left:
                part, todo = set(), [left.pop()]
                while todo:
                    a = todo.pop()
                    part.add(a)
                    todo += [b for b in near[a] if b not in part and b not in todo]
                left -= part
                ids = sorted(part)
                links = {edge(ids.index(a), ids.index(b)) for a in ids for b in near[a]}
                if not 4 <= len(ids) <= most or len(links) > 2 * len(ids):
                    continue
                same = float(np.exp(-np.std(np.log(area[ids]))))         # marks of one drawing look alike
                fig = dict(xy=[tuple(map(float, xy[q])) for q in ids], edges=links,
                           score=same * min(len(ids) + len(links), 16))
                if not any(len(f["xy"]) == len(ids) and len(f["edges"]) == len(links) and
                           np.max(np.linalg.norm(np.subtract(f["xy"], fig["xy"]), axis=1)) < 8 for f in out):
                    out.append(fig)
    return sorted(out, key=lambda f: -f["score"])


# ------------------------------------------------------------------------------------------- figure -> board points
def _assign(pred, B):
    """Nearest free point for every predicted position, closest pairs first."""
    d = np.linalg.norm(pred[:, None] - B[None], axis=2)
    got, used = {}, set()
    for k in np.argsort(d, axis=None):
        a, b = divmod(int(k), len(B))
        if a not in got and b not in used:
            got[a] = b
            used.add(b)
            if len(got) == len(pred):
                break
    return tuple(got[a] for a in range(len(pred)))


def _affine(F, Q):
    X = np.c_[F, np.ones(len(F))]
    M = np.linalg.lstsq(X, Q, rcond=None)[0]
    return X @ M, M[:2]


def _similar(F, Q, mirror):
    f, q = F - F.mean(0), Q - Q.mean(0)
    z, w = f[:, 0] + 1j * f[:, 1] * (-1 if mirror else 1), q[:, 0] + 1j * q[:, 1]
    v = (np.conj(z) @ w) / max(np.sum(abs(z) ** 2), 1e-9) * z
    return np.c_[v.real, v.imag] + Q.mean(0)


def _tilted(F, Q):
    """Perspective fit, or None if it folds the figure."""
    def norm(P):
        s = np.sqrt(2) / max(np.linalg.norm(P - P.mean(0), axis=1).mean(), 1e-9)
        return np.array([[s, 0, -s * P[:, 0].mean()], [0, s, -s * P[:, 1].mean()], [0, 0, 1]])
    tf, tq = norm(F), norm(Q)
    f, q = np.c_[F, np.ones(len(F))] @ tf.T, np.c_[Q, np.ones(len(Q))] @ tq.T
    rows = []
    for (x, y, _), (u, v, _) in zip(f, q):
        rows += [[x, y, 1, 0, 0, 0, -u * x, -u * y, -u], [0, 0, 0, x, y, 1, -v * x, -v * y, -v]]
    H = np.linalg.svd(np.array(rows))[2][-1].reshape(3, 3)
    p = f @ H.T
    if not (np.all(p[:, 2] > .2 * abs(p[:, 2]).max()) or np.all(p[:, 2] < -.2 * abs(p[:, 2]).max())):
        return None
    p = (p / p[:, 2:]) @ np.linalg.inv(tq).T
    return p[:, :2]


def _cost(F, Q):
    """Misfit per degree of freedom relative to the size of the figure. Skew and mirroring cost a little."""
    n, size = len(F), max(np.sqrt(np.mean(np.sum((Q - Q.mean(0)) ** 2, axis=1))), 1e-9)
    pred, L = _affine(F, Q)
    s = np.linalg.svd(L, compute_uv=False)
    mirror = np.linalg.det(L) < 0
    skew = s[0] / max(s[1], 1e-9)
    if skew > 3:
        return 9.
    err = lambda p, dof: np.sqrt(np.sum((p - Q) ** 2) / (2 * n - dof)) / size      # noqa: E731
    best = min(err(_similar(F, Q, mirror), 4), err(pred, 6) + .03 * (skew - 1))
    if n >= 6:
        p = _tilted(F, Q)
        if p is not None:
            best = min(best, err(p, 8) + .03 * (skew - 1) + .01)
    return float(best + (.04 if mirror else 0))


def fits(F, edges, B, top=40):
    """Placements of a figure on the board points: [(cost, assignment, board edges)], best first."""
    F, B = np.array(F, float), np.array(B, float)
    n, m = len(F), len(B)
    if n < 4 or n > m:
        return []

    def area(t):
        (a, b), (c, d) = F[t[1]] - F[t[0]], F[t[2]] - F[t[0]]
        return abs(a * d - b * c)
    tri = list(max(itertools.combinations(range(n), 3), key=area))
    if area(tri) < 1e-6:
        return []
    X = np.c_[F, np.ones(n)]
    to = np.array(list(itertools.permutations(range(m), 3)))
    M = np.linalg.inv(X[tri])[None] @ B[to]
    L = M[:, :2]
    det = abs(L[:, 0, 0] * L[:, 1, 1] - L[:, 0, 1] * L[:, 1, 0])
    sq = np.sum(L ** 2, axis=(1, 2))
    root = np.sqrt(np.maximum(sq ** 2 - 4 * det ** 2, 0))
    ok = (sq + root) <= 9 * np.maximum(sq - root, 1e-9)                            # skew below 3
    pred = X[None] @ M[ok]
    rough = np.concatenate([np.mean(np.min(np.sum((part[:, :, None] - B[None, None]) ** 2, axis=3), axis=2), axis=1)
                            for part in np.array_split(pred, max(1, len(pred) // 2000))]) if len(pred) else []
    size = np.sqrt(np.mean(np.sum((pred - pred.mean(1, keepdims=True)) ** 2, axis=2), axis=1)) if len(pred) else 1
    found = {}
    for k in np.argsort(np.sqrt(rough) / np.maximum(size, 1e-9))[:400]:
        p = pred[k]
        for step in range(7):
            a = _assign(p, B)
            if a in found:
                break
            found[a] = _cost(F, B[list(a)])
            p = _tilted(F, B[list(a)]) if step >= 4 and n >= 7 else _affine(F, B[list(a)])[0]
            if p is None:
                break
    out, seen = [], set()
    for a, c in sorted(found.items(), key=lambda r: r[1]):
        e = frozenset(edge(*(a[q] for q in pair)) for pair in edges)
        if e not in seen:
            seen.add(e)
            out.append((c, a, e))
    return out[:top]


# ------------------------------------------------------------------------------------------- the board
def copies(img, pts, r=24, thr=.7):
    """All copies of the artwork that the given points share, also close to the border."""
    g = _gray(img)
    h, w = g.shape
    pts = [p for p in pts if r <= p[0] < w - r and r <= p[1] < h - r]
    best, tpl = (0, 0), None
    for p in pts:
        t = _patch(g, p, r)
        s = [_fit(g, q, t)[0] for q in pts]
        rank = sum(v >= thr for v in s), sum(s)
        if t.std() >= 4 and rank > best:
            best, tpl = rank, t
    if tpl is None or best[0] < 3:
        return pts
    c = cv2.matchTemplate(g, tpl, cv2.TM_CCOEFF_NORMED)
    c[~np.isfinite(c)] = 0
    peak = cv2.dilate(c, np.ones((2 * r + 1,) * 2, np.uint8))
    out = []
    for y, x in np.argwhere((c == peak) & (c >= thr)):
        p = int(x + r), int(y + r)
        hud = p[1] > .86 * h or (p[0] > .9 * w and p[1] < .1 * h)
        if not hud and all(np.hypot(p[0] - q[0], p[1] - q[1]) > 30 for q in out):
            out.append(p)
    return out if 3 <= len(out) <= 40 else pts


class Canvas(Board):
    """The live board with quick presses."""

    def tap(self, i):
        lab = self.ag.lab
        lab.move(*self.xy[i])
        time.sleep(.08)
        lab.click(*self.xy[i])
        lab.wait(.4, floor=.25)
        self.img = None

    def check(self, wait=0):
        if wait:
            self.ag.lab.wait(wait, floor=.6)
        self.o = self.ag.observe()
        if self.o.view != self.view or (not self.solved0 and Puzzles.engine_solved(self.ag)):
            raise Done()

    def selected(self):
        """Points whose mark looks different from the untouched board."""
        self.lines()
        d = np.max(cv2.absdiff(self.base, self.img), axis=2)
        return [i for i, p in enumerate(self.xy) if _patch(d, p, 10).size and _patch(d, p, 10).mean() > 40]

    def reset(self):
        ag, entry = self.ag, self.entry
        item = next((i for i, v in ag.item_views.items() if entry and v == entry[0]), None)
        if item is None:
            return super().reset()
        o = ag.go_back(self.o)                           # opened from an item in the bar, which is no graph edge
        for _ in range(4):
            if o.view == entry[0]:
                break
            o = ag.act_item_view(o, item) if item in o.inv_order and not o.mg else ag.go_back(o)
        h = next((h for h in o.hot if key_of(h) == key_of(entry[2])), None) if o.view == entry[0] else None
        if h:
            o = ag.act_enter(o, h)
        self.o, self.img = o, None
        ag.emit("figure_reset", view=self.view, now=o.view)
        if o.view != self.view:
            raise Lost(f"now at {o.view}")


def learn(env, mem, target):
    """Draw one connection and find out how the board wants it: two presses, a running line, or a drag."""
    ends = {q: [p for e in target if q in e for p in e if p != q] for e in target for q in e}
    b = max(sorted(ends), key=lambda q: len(ends[q]))
    a, rest = ends[b][0], ends[b][1:]
    mem["made"].add(edge(a, b))
    env.press("click", None, a)
    env.press("click", a, b)
    if edge(a, b) not in env.lines():
        env.press("drag", a, b)
        if edge(a, b) not in env.lines():
            return False
        mem["gesture"] = "drag"
        return True
    mem["gesture"] = "pair"
    if env.selected():                                   # does the line go on from here, or is it only a highlight?
        mem["rest"] = True
        if rest:
            mem["made"].add(edge(b, rest[0]))
            env.tap(rest[0])
            if edge(b, rest[0]) in env.lines():
                mem["gesture"], mem["head"] = "chain", rest[0]
            else:
                env.tap(b)
    return True


def link(env, mem, a, b):
    mem["made"].add(edge(a, b))
    if mem["gesture"] == "drag":
        env.press("drag", a, b)
        return
    if mem["gesture"] == "chain":
        head = mem.get("head")
        if head == b:
            a, b = b, a
        if head != a:
            if head is not None:
                env.tap(head)                            # put the running line down
            env.tap(a)
        env.tap(b)
        mem["head"] = b
        return
    env.tap(a)
    env.tap(b)


def draw(env, mem, target):
    """Bring the board to exactly the target connections. True if the screen then shows them."""
    target, ghost = set(target), mem.setdefault("ghost", set())
    for turn in range(6):
        now = env.lines()
        wrong = (now - target) & mem["made"]
        odd = now - target - mem["made"] - ghost         # never asked for: a lost press shifted the pairs, or a misreading
        missing = target - now
        if not wrong and not missing and not odd:
            return True
        if turn == 5:
            break
        if odd or (wrong and mem.get("erase") is False) or turn == 4:
            ghost |= odd                                 # seen again after a clean start: a misreading, ignored
            env.reset()
            mem["head"] = None
            continue
        if mem["gesture"] == "pair" and not mem.get("rest"):
            for p in env.selected()[:1]:                 # a lost press left one point selected
                env.tap(p)
        todo = [sorted(e) for e in sorted(wrong, key=sorted)] + [sorted(e) for e in sorted(missing, key=sorted)]
        while todo:
            e = next((e for e in todo if mem.get("head") in e and edge(*e) not in wrong), todo[0])
            todo.remove(e)
            link(env, mem, *e)
            env.check()
        env.check(.8)                                    # a win can show late: look before pressing anything again
        if wrong:
            mem["erase"] = bool(wrong - env.lines())
    return False


# ------------------------------------------------------------------------------------------- solver
ASK = ("Escape game. A puzzle board says: \"{help}\". Each of the {n} images is a piece of another screen. Which of them "
       "show a DRAWN diagram: points joined by straight lines, drawn, painted or carved on purpose? Ordinary objects "
       "such as nets, ropes, planks, ladders or branches do not count. Number the images from 1. "
       "JSON only: {{\"diagrams\": [int, ...]}}")


ASK_S = 40                               # time for showing figures to the vision model per visit
BATCH = 8                                # pictures per question


def shortlist(rows, most=48):
    """Different figures, taken in turns from every screen. Shape alone cannot tell a small drawing from busy scenery
    (12-15 Ep3: the right drawing had 7 points and was cut by eight larger false ones), so no screen may fill the list."""
    out, seen, turn = [], set(), {}
    for f in sorted(rows, key=lambda f: -f["score"]):
        k = len(f["xy"]), len(f["edges"]), *(int(v // 12) for v in np.mean(f["xy"], axis=0))
        if k in seen:                                    # the same drawing is often in several pictures
            continue
        seen.add(k)
        name = re.split(r"[\\/]", f["image"])[-1]
        screen = re.sub(r"(_(lupa|mouse)_.*)?_[0-9a-f]{20}\.png$", "", name)
        turn[screen] = turn.get(screen, -1) + 1
        out.append((turn[screen], -f["score"], len(out), f))
    return [r[3] for r in sorted(out, key=lambda r: r[:3])[:most]]


def drawn_figures(ag, cm, view, help_txt, n_points, end):
    """(figures from the run's captured pictures, most convincing first; which of them the vision model calls drawn).
    The second value is None without an answer and [] if it rejected all it saw. Each picture is read once per run."""
    memo = ag.__dict__.setdefault("_figures", {})
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", view.replace(".xml", "")) + "_"
    words = {w for w in re.findall(r"[a-z]{6,}", help_txt.lower())} - {"connect", "desired", "correct", "points"}
    told = {c.get("image") for c in cm.d.get("clues", []) if words & set(re.findall(r"[a-z]{6,}", str(c.get("value")).lower()))}
    paths = sorted(cm.imgdir.glob("*.png"), key=lambda p: (str(p) not in told, -p.stat().st_mtime))
    skipped = 0
    for p in paths:
        if p.name.startswith(stem) or p.name in memo:
            continue
        if time.time() > end:
            skipped += 1
            continue
        from .ea_clues import scene_only
        img = cv2.imread(str(p))
        memo[p.name] = figures(scene_only(img))[:3] if img is not None else []
    rows = [dict(f, image=str(p), score=f["score"] * (1.5 if str(p) in told else 1))
            for p in paths for f in memo.get(p.name, []) if len(f["xy"]) <= n_points]
    best = shortlist(rows)
    yes, asked, stop = None, 0, time.time() + ASK_S
    for s in range(0, len(best), BATCH):
        if s and time.time() > stop:
            break
        crops = []
        for f in best[s:s + BATCH]:
            img = cv2.imread(f["image"])
            (x0, y0), (x1, y1) = np.int32(np.min(f["xy"], axis=0)) - 45, np.int32(np.max(f["xy"], axis=0)) + 45
            crop = img[max(0, y0):y1, max(0, x0):x1]
            z = 560 / max(crop.shape[:2])
            crops.append(cv2.resize(crop, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC if z > 1 else cv2.INTER_AREA))
        try:
            r = cm.vlm.ask(ASK.format(help=help_txt, n=len(crops)), crops, max_tokens=120, tag="figure", width=560)
            yes = (yes or []) + [s + int(v) - 1 for v in r.get("diagrams") or [] if 1 <= int(v) <= len(crops)]
            asked += len(crops)
        except VisitExpired:
            raise
        except Exception as e:  # noqa: BLE001           the picture evidence alone still gives an order
            ag.emit("figure_ask_error", err=repr(e)[:200])
            break
    total = len(best)
    order = sorted(range(total), key=lambda i: (bool(yes) and i not in yes, i))[:BATCH]
    for rank, i in enumerate(order):
        best[i]["doubt"] = .05 * rank + (.25 if yes and i not in yes else 0)
    best = [best[i] for i in order]
    ag.emit("figure_clues", view=view, pictures=len(paths), unread=skipped, diagrams=yes, asked=asked, listed=total,
            found=[dict(image=f["image"].replace("\\", "/").rsplit("/", 1)[-1], doubt=round(f["doubt"], 2),
                        xy=[[round(v) for v in p] for p in f["xy"]], edges=sorted(map(sorted, f["edges"])))
                   for f in best])
    return best, yes


@solver("*")
def observed_figure(ag, o, ms):
    if not figure_goal(ms.get("help")):
        return o
    cm = ag.clue_memory()
    if not cm:
        return o
    t0 = time.time()
    end = t0 + min(BUDGET_S, ag.remaining() - 2)
    mem = ms.setdefault("_figure", {"made": set(), "tried": set()})
    if mem.get("over"):
        ms["observed_figure"] = mem["over"]
        return o
    if "xy" not in mem:
        from .ea_cluesolve import _xy, controls
        ag.lab.move(6, 512)
        time.sleep(.3)
        base = cv2.imread(ag.lab.observe(settle=True)["image_path"])
        found = discover(base)
        mem["base"] = base
        mem["xy"] = copies(base, [(int(x), int(y)) for x, y in
                                  (found.xy if found else stroke_points(base, [_xy(c) for c in controls(ag, o)]))])
        ag.emit("figure_points", view=o.view, repeated=len(found.xy) if found else 0, points=mem["xy"])
    xy = mem["xy"]
    if not 4 <= len(xy) <= 40:
        ms["observed_figure"] = f"{len(xy)} points"
        return o
    figs, yes = drawn_figures(ag, cm, o.view, ms.get("help") or "", len(xy), min(end, time.time() + SCAN_S))
    if yes == [] and not ms.get("deep"):                 # guesses only once nothing else is left to explore
        ms["observed_figure"] = f"none of the {len(figs)} best figures looks drawn: waiting for another picture"
        ag.say(f"  figure: {ms['observed_figure']}")
        return o
    plan = sorted(((c + f["doubt"], c, k, e) for k, f in enumerate(figs) for c, _, e in fits(f["xy"], f["edges"], xy)
                   if c <= MAX_COST and e not in mem["tried"]), key=lambda r: r[:3])
    ag.emit("figure_fits", view=o.view, count=len(plan),
            best=[dict(cost=round(c, 3), figure=k, edges=sorted(map(sorted, e))) for _, c, k, e in plan[:12]])
    ag.say(f"  figure: {len(xy)} points, {len(figs)} drawn figures seen elsewhere, {len(plan)} placements to test")
    if not plan:
        ms["observed_figure"] = f"no drawn figure fits the {len(xy)} points ({len(figs)} figures seen)"
        return o
    env = Canvas(ag, o, mem["base"], xy, direct_pairs(xy), mem)
    mem.setdefault("guides", set())                      # links in the board's own artwork are not needed here
    mem["made"] |= env.lines()
    mem["head"] = None
    note, n = "time", 0
    try:
        for _, cost, k, target in plan:
            if time.time() > end - 8:
                note = "time"
                break
            env.pairs = env.pairs | target
            if "gesture" not in mem and not learn(env, mem, target):
                note = mem["over"] = "no gesture drew a line"
                break
            good = draw(env, mem, target)
            if good:
                env.check(1.5)
                mem["tried"].add(target)
                mem["fail"] = 0                          # only failures in a row mean the board does not take lines
            n += 1
            ag.emit("figure_try", view=o.view, cost=round(cost, 3), figure=k, drawn=good, gesture=mem["gesture"],
                    erase=mem.get("erase"), target=sorted(map(sorted, target)), lines=sorted(map(sorted, env.lines())),
                    frame=env.save())
            if not good:
                note = "the board did not take the figure"
                if mem.setdefault("fail", 0) >= 2:
                    mem["over"] = note
                    break
                mem["fail"] += 1
        else:
            note = "all placements tested"
    except Done:
        ms["observed_figure"] = f"solved: the board reacted after placement {n + 1}"
        ag.emit("figure_done", view=env.view, placement=n + 1, seconds=round(time.time() - t0, 1))
        return ag.settle(max_s=4.0)
    except Lost as exc:
        note = f"board lost: {exc}"
    ms["observed_figure"] = f"{note}; {n} placements drawn, {len(plan)} planned"
    ag.say(f"  figure: {ms['observed_figure']}")
    return ag.observe()
