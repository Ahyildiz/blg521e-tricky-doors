"""Graph puzzles (2026-12-01, written for held-out episode 3): the puzzle model reads the board ONCE as a graph (node
centres + edges); code does the search, the harness makes the gestures and the game's banner judges. Three goals cover
the graph mini-games of the catalogue without anything specific to one screen:

  untangle      move nodes until no two edges cross ("move the knots until no ropes cross")
                -> crossing-minimising local search over node positions on a lattice (simulated annealing,
                   lecture 2 local search); a node lying on a foreign edge counts as a crossing
  trace_edges   one line that uses every edge exactly once ("draw the figure without lifting the pen")
                -> Euler trail, Hierholzer's algorithm (0 or 2 odd-degree nodes, else the best start by search)
  visit_nodes   one line through every node exactly once ("connect all the dots")
                -> Hamiltonian path, depth-first search with Warnsdorff ordering (lecture 2 / CSP backtracking)

All coordinates are pixels of the board image. Nothing here knows any particular puzzle."""
import math
import random
import time


# ----------------------------------------------------------------------------------------------- geometry
def _orient(a, b, c):
    v = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    return 0 if abs(v) < 1e-9 else (1 if v > 0 else -1)


def segments_cross(p1, p2, q1, q2):
    """Proper crossing of two segments (shared end points do not count)."""
    if p1 in (q1, q2) or p2 in (q1, q2):
        return False
    o1, o2, o3, o4 = _orient(p1, p2, q1), _orient(p1, p2, q2), _orient(q1, q2, p1), _orient(q1, q2, p2)
    if o1 * o2 < 0 and o3 * o4 < 0:
        return True
    return False


def point_seg_dist(p, a, b):
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    L = dx * dx + dy * dy
    if L == 0:
        return math.dist(p, a)
    t = max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / L))
    return math.hypot(p[0] - ax - t * dx, p[1] - ay - t * dy)


def crossings(pos, edges, near=0.0):
    """Number of crossing edge pairs + nodes lying (within `near` px) on an edge they are not an end of."""
    n = 0
    E = [(a, b) for a, b in edges if a in pos and b in pos and a != b]
    for i in range(len(E)):
        a, b = E[i]
        for j in range(i + 1, len(E)):
            c, d = E[j]
            if len({a, b, c, d}) < 4:
                continue
            if segments_cross(pos[a], pos[b], pos[c], pos[d]):
                n += 1
    if near > 0:
        for v, p in pos.items():
            for a, b in E:
                if v not in (a, b) and point_seg_dist(p, pos[a], pos[b]) < near:
                    n += 1
    return n


def norm_edges(nodes, edges):
    out = []
    for e in edges or []:
        try:
            a, b = str(e[0]), str(e[1])
        except (TypeError, IndexError, KeyError):
            continue
        if a in nodes and b in nodes and a != b:
            out.append((a, b))
    return out


# ----------------------------------------------------------------------------------------------- untangle
def lattice(box, n, spacing):
    """Candidate positions: a square-ish lattice inside box (x0, y0, x1, y1) with about 2.2 n points, at least
    `spacing` px apart when the box allows it."""
    x0, y0, x1, y1 = box
    w, h = max(1.0, x1 - x0), max(1.0, y1 - y0)
    want = max(9, int(2.2 * n) + 4)
    cols = max(3, int(round(math.sqrt(want * w / h))))
    rows = max(3, int(math.ceil(want / cols)))
    while cols > 3 and w / (cols - 1) < spacing:
        cols -= 1
    while rows > 3 and h / (rows - 1) < spacing:
        rows -= 1
    return [(x0 + w * i / (cols - 1), y0 + h * j / (rows - 1)) for j in range(rows) for i in range(cols)]


def snap_slots(nodes, slots):
    """Board with fixed sockets (more sockets than nodes; a node can only sit in one): the candidate positions are the
    sockets themselves; every node sits on its nearest socket (read positions are a little off)."""
    sl = [tuple(map(float, s)) for s in slots]
    for p in nodes.values():                      # a node the model did not list as a socket is one too
        if min((math.dist(p, s) for s in sl), default=1e9) > 25:
            sl.append(tuple(p))
    return sl


def untangle(nodes, edges, box=None, seconds=3.0, seed=0, fixed=(), slots=None):
    """nodes: id -> (x, y) now; edges: [(a, b)]. Returns (target id -> (x, y), crossings left). Fixed nodes keep
    their place. Score = 1000 * crossings + spread penalty (nodes too close) + a small pull toward the current place
    (fewer, shorter drags). Annealing moves one node to a free lattice point or swaps two nodes. With `slots` (a
    board of fixed sockets) nodes may only sit on sockets: the lattice is the socket list and the nodes start
    snapped to their nearest socket."""
    ids = list(nodes)
    E = norm_edges(nodes, edges)
    if not ids:
        return {}, 0
    xs, ys = [p[0] for p in nodes.values()], [p[1] for p in nodes.values()]
    if box is None:
        pad = 0.05 * max(max(xs) - min(xs), max(ys) - min(ys), 100)
        box = (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)
    dmin = min((math.dist(nodes[a], nodes[b]) for a in ids for b in ids if a < b), default=80.0)
    spacing = max(40.0, 0.9 * dmin)
    if slots:
        grid = snap_slots(nodes, slots)
        spacing = min(spacing, 0.5 * min((math.dist(a, b) for i, a in enumerate(grid) for b in grid[i + 1:]),
                                         default=80.0))
        nodes = {v: min(grid, key=lambda s: math.dist(s, p)) for v, p in nodes.items()}
    else:
        grid = lattice(box, len(ids), spacing)
    near = 0.18 * spacing
    rnd = random.Random(seed)
    diag = math.hypot(box[2] - box[0], box[3] - box[1]) or 1.0
    movable = [v for v in ids if v not in set(fixed)]

    def score(pos):
        s = 1000.0 * crossings(pos, E, near)
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                d = math.dist(pos[a], pos[b])
                if d < spacing:
                    s += 400.0 * (1 - d / spacing)
        s += sum(math.dist(pos[v], nodes[v]) for v in ids) / diag
        return s

    best = dict(nodes)
    best_s = score(best)
    if crossings(best, E, near) == 0:
        return best, 0
    t_end = time.perf_counter() + seconds
    restart = 0
    while time.perf_counter() < t_end:
        if restart == 0:                         # start from the board, nodes snapped to their nearest free point
            cur, used = {}, set()
            for v in sorted(ids, key=lambda v: nodes[v]):
                if v not in movable:
                    cur[v] = nodes[v]
                    continue
                k = min((i for i in range(len(grid)) if i not in used),
                        key=lambda i: math.dist(grid[i], nodes[v]), default=None)
                if k is None:
                    cur[v] = nodes[v]
                else:
                    used.add(k)
                    cur[v] = grid[k]
        else:
            pts = rnd.sample(range(len(grid)), min(len(grid), len(movable)))
            cur = dict(nodes)
            for v, k in zip(movable, pts):
                cur[v] = grid[k]
        restart += 1
        cs = score(cur)
        T = 600.0
        for _ in range(4000):
            if not movable:
                break
            v = rnd.choice(movable)
            old = cur[v]
            if rnd.random() < 0.3 and len(movable) > 1:
                u = rnd.choice(movable)
                cur[v], cur[u] = cur[u], cur[v]
                ns = score(cur)
                if ns <= cs or rnd.random() < math.exp((cs - ns) / T):
                    cs = ns
                else:
                    cur[v], cur[u] = cur[u], cur[v]
            else:
                taken = {cur[u] for u in ids if u != v}
                free = [g for g in grid if g not in taken]
                if not free:
                    continue
                cur[v] = rnd.choice(free)
                ns = score(cur)
                if ns <= cs or rnd.random() < math.exp((cs - ns) / T):
                    cs = ns
                else:
                    cur[v] = old
            if cs < best_s:
                best, best_s = dict(cur), cs
            T = max(1.0, T * 0.997)
            if best_s < 1000 and crossings(best, E, near) == 0 and restart > 1:
                break
            if time.perf_counter() > t_end:
                break
        if crossings(best, E, near) == 0 and restart >= 2:
            break
    return best, crossings(best, E, near)


def move_order(cur, tgt, radius, slots=None):
    """Drags [(id, from, to)] that take every node from cur to tgt without dropping one onto a node that has not moved
    yet (a drop on another node may pick it up or be refused). Cycles are broken by parking a node on a free spot
    (with `slots`: on a free socket, preferring one no target needs)."""
    cur = dict(cur)
    todo = [v for v in tgt if math.dist(cur[v], tgt[v]) > 2]
    out = []

    def blocked(v):
        return any(u != v and math.dist(cur[u], tgt[v]) < radius for u in cur)

    guard = 0
    while todo and guard < 4 * len(tgt) + 8:
        guard += 1
        ready = [v for v in todo if not blocked(v)]
        if ready:
            v = ready[0]
            out.append((v, cur[v], tgt[v]))
            cur[v] = tgt[v]
            todo.remove(v)
            continue
        v = todo[0]                               # every remaining target is occupied: park one node aside
        if slots:
            free = [s for s in slots if all(math.dist(s, p) >= radius for p in cur.values())]
            free.sort(key=lambda s: (any(math.dist(s, tgt[u]) < radius for u in todo), math.dist(s, cur[v])))
            if not free:
                break
            out.append((v, cur[v], free[0]))
            cur[v] = free[0]
            continue
        xs, ys = [p[0] for p in cur.values()], [p[1] for p in cur.values()]
        best, bd = None, -1
        for gx in range(int(min(xs)), int(max(xs)) + 1, max(10, int(radius))):
            for gy in range(int(min(ys)), int(max(ys)) + 1, max(10, int(radius))):
                d = min(math.dist((gx, gy), p) for p in list(cur.values()) + list(tgt.values()))
                if d > bd:
                    best, bd = (gx, gy), d
        if best is None:
            break
        out.append((v, cur[v], best))
        cur[v] = best
    return out


# ----------------------------------------------------------------------------------------------- one-stroke lines
def euler_trail(nodes, edges, start=None):
    """Every edge exactly once (multi-edges allowed). Returns the node sequence or None. 0 odd nodes -> a circuit
    (from `start` if given), 2 odd nodes -> from one of them; anything else has no trail."""
    E = norm_edges(nodes, edges)
    if not E:
        return None
    adj = {v: [] for v in nodes}
    for i, (a, b) in enumerate(E):
        adj[a].append((b, i))
        adj[b].append((a, i))
    odd = [v for v in adj if len(adj[v]) % 2]
    if len(odd) not in (0, 2):
        return None
    if odd:
        s = start if start in odd else odd[0]
    else:
        s = start if start in adj and adj[start] else E[0][0]
    used = [False] * len(E)
    ptr = {v: 0 for v in adj}
    stack, path = [s], []
    while stack:
        v = stack[-1]
        while ptr[v] < len(adj[v]) and used[adj[v][ptr[v]][1]]:
            ptr[v] += 1
        if ptr[v] == len(adj[v]):
            path.append(stack.pop())
        else:
            u, i = adj[v][ptr[v]]
            used[i] = True
            stack.append(u)
    if not all(used):
        return None                               # the graph is not connected
    return path[::-1]


def hamilton_path(nodes, edges, start=None, end=None, seconds=3.0):
    """Every node exactly once along edges (DFS, fewest-onward-options first). Returns the sequence or None."""
    E = norm_edges(nodes, edges)
    adj = {v: set() for v in nodes}
    for a, b in E:
        adj[a].add(b)
        adj[b].add(a)
    n = len(adj)
    t_end = time.perf_counter() + seconds
    starts = [start] if start in adj else sorted(adj, key=lambda v: len(adj[v]))

    def dfs(path, seen):
        if time.perf_counter() > t_end:
            return None
        if len(path) == n:
            return path if end is None or path[-1] == end else None
        v = path[-1]
        for u in sorted(adj[v] - seen, key=lambda u: len(adj[u] - seen)):
            if u == end and len(path) + 1 < n:
                continue
            r = dfs(path + [u], seen | {u})
            if r:
                return r
        return None

    for s in starts:
        r = dfs([s], {s})
        if r:
            return r
    return None


def solve(graph, box=None, seconds=3.0):
    """graph: {"nodes": {id: (x, y)}, "edges": [(a, b)], "goal": untangle|trace_edges|visit_nodes, "start", "end",
    "fixed": [ids]}. Returns {"goal", "targets"|"sequence", "left"/"ok"}."""
    nodes = graph["nodes"]
    edges = graph.get("edges") or []
    goal = str(graph.get("goal", "")).lower()
    if "tangl" in goal or "cross" in goal:
        slots = graph.get("slots") or None
        tgt, left = untangle(nodes, edges, box=box, seconds=seconds, fixed=graph.get("fixed") or (), slots=slots)
        return {"goal": "untangle", "targets": tgt, "left": left,
                "slots": snap_slots(nodes, slots) if slots else None}
    if "node" in goal or "dot" in goal or "visit" in goal or "hamilton" in goal:
        seq = hamilton_path(nodes, edges, graph.get("start"), graph.get("end"), seconds=seconds)
        return {"goal": "visit_nodes", "sequence": seq, "ok": seq is not None}
    seq = euler_trail(nodes, edges, graph.get("start"))
    return {"goal": "trace_edges", "sequence": seq, "ok": seq is not None}
