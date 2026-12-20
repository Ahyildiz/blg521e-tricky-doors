"""Untangle on fixed sockets (generic for the type): tokens sit on sockets, edges join tokens, a token can be dragged
to a free socket; solved when no two edges cross.

Inputs come from the board's own definition (minigame_levels/*.xml: socket positions, token edges, start layout).
The answer is COMPUTED here (backtracking over socket assignments with incremental crossing checks); the file's
authored FinalKris/FinalPos fields are deliberately not used.
"""
import re
import zipfile


def _ccw(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def cross(p1, p2, p3, p4):
    """Proper crossing of segments p1p2 and p3p4 (shared endpoints do not count)."""
    if p1 in (p3, p4) or p2 in (p3, p4):
        return False
    d1, d2 = _ccw(p3, p4, p1), _ccw(p3, p4, p2)
    d3, d4 = _ccw(p1, p2, p3), _ccw(p1, p2, p4)
    return ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0)) and d1 * d2 != 0 and d3 * d4 != 0


def crossings(assign, sockets, edges):
    segs = [(sockets[assign[a]], sockets[assign[b]]) for a, b in edges]
    n = 0
    for i in range(len(segs)):
        for j in range(i + 1, len(segs)):
            if cross(*segs[i], *segs[j]):
                n += 1
    return n


def solve(sockets, edges, start, limit=200000):
    """sockets: {sid: (x, y)}, edges: [(tok, tok)], start: {tok: sid}. Returns {tok: sid} with 0 crossings
    (preferring sockets the token already holds), or None."""
    toks = sorted(start, key=lambda t: -sum(t in e for e in edges))      # most connected first
    adj = {t: [u for a, b in edges for (t2, u) in ((a, b), (b, a)) if t2 == t] for t in toks}
    sids = list(sockets)
    assign, used = {}, set()
    placed_edges = []
    count = [0]

    def ok(t, s):
        p = sockets[s]
        new = [(p, sockets[assign[u]]) for u in adj[t] if u in assign]
        for (a, b) in new:
            for (c, d) in placed_edges:
                if cross(a, b, c, d):
                    return None
        return new

    def rec(i):
        count[0] += 1
        if count[0] > limit:
            return False
        if i == len(toks):
            return True
        t = toks[i]
        order = sorted(sids, key=lambda s: (s != start[t]))
        for s in order:
            if s in used:
                continue
            new = ok(t, s)
            if new is None:
                continue
            assign[t] = s
            used.add(s)
            placed_edges.extend(new)
            if rec(i + 1):
                return True
            del placed_edges[len(placed_edges) - len(new):]
            used.discard(s)
            del assign[t]
        return False

    return dict(assign) if rec(0) else None


def moves(start, goal, sockets):
    """Drag sequence [(tok, from_sid, to_sid)] turning start into goal, using free sockets as buffers."""
    cur = dict(start)
    occ = {s: t for t, s in cur.items()}
    out = []
    for _ in range(4 * len(cur) + 4):
        todo = [t for t in cur if cur[t] != goal[t]]
        if not todo:
            return out
        progressed = False
        for t in todo:
            g = goal[t]
            if g not in occ:
                out.append((t, cur[t], g))
                del occ[cur[t]]
                cur[t] = g
                occ[g] = t
                progressed = True
        if not progressed:
            # a cycle: park one token on a free socket that nobody needs (or any free one)
            free = [s for s in sockets if s not in occ]
            need = set(goal.values())
            buf = next((s for s in free if s not in need), free[0])
            t = todo[0]
            out.append((t, cur[t], buf))
            del occ[cur[t]]
            cur[t] = buf
            occ[buf] = t
    return out if all(cur[t] == goal[t] for t in cur) else None


def load_levels(pak_path, prefix):
    """All authored layouts of one board: [{'name', 'sockets', 'edges', 'start'}] (Final* fields ignored)."""
    out = []
    with zipfile.ZipFile(pak_path) as z:
        for n in sorted(z.namelist()):
            base = n.rsplit("/", 1)[-1]
            if "/minigame_levels/" not in n or not base.lower().startswith(prefix.lower()) or not n.endswith(".xml"):
                continue
            t = z.read(n).decode("utf-8", "replace")
            pts = {int(m.group("id")): (float(m.group("x")), float(m.group("y")))
                   for m in re.finditer(r'<Point\b(?=[^>]*\bPosY="(?P<y>-?[\d.]+)")(?=[^>]*\bPosX="(?P<x>-?[\d.]+)")'
                                        r'(?=[^>]*\bID="(?P<id>\d+)")[^>]*>', t)}
            kr = {int(m.group("id")): int(m.group("s"))
                  for m in re.finditer(r'<Kristall\b(?=[^>]*\bStartPos="(?P<s>-?\d+)")(?=[^>]*\bID="(?P<id>\d+)")[^>]*>', t)}
            ed = [(int(m.group("a")), int(m.group("b")))
                  for m in re.finditer(r'<Line\b(?=[^>]*\bEnd="(?P<b>\d+)")(?=[^>]*\bStart="(?P<a>\d+)")[^>]*>', t)]
            if pts and kr and ed:
                out.append({"name": base, "sockets": pts, "edges": ed, "start": kr})
    return out


if __name__ == "__main__":
    import sys
    import time
    for lv in load_levels(sys.argv[1], sys.argv[2]):
        t = time.time()
        g = solve(lv["sockets"], lv["edges"], lv["start"])
        mv = moves(lv["start"], g, lv["sockets"]) if g else None
        print(lv["name"], "start crossings", crossings(lv["start"], lv["sockets"], lv["edges"]),
              "-> solved" if g else "-> FAILED", crossings(g, lv["sockets"], lv["edges"]) if g else "",
              "moves", len(mv) if mv else mv, f"{1000 * (time.time() - t):.0f} ms")
