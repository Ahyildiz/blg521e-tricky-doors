"""Native-state core for the BRIEF4 family solvers (session B).

The lab's read-only op `mg_state` dumps the open minigame object (RTTI class, inline fields from +0x850 to sizeof,
std::vector contents and one level of nested records). This module turns a dump into an `NState` with typed readers,
adds `peek(addr, n)` (read-only: mg_state with an explicit start/length relative to the object, so any heap record
above the object can be followed through a pointer), and offers the shared pieces every family solver needs:
snapshot diffing, control discovery from the engine board, verified gestures and a generic search helper.

Rules (BRIEF4): read only, never write game memory, never call win/skip, never touch shop/coin/hint/skip/menu.
Goals come from the board rules and what the player sees, plus the authored layout of non-clue boards.
"""
import collections
import heapq
import itertools
import re
import struct
import time

from .ea_lab import Blocked

PTR_LO, PTR_HI = 0x10000, 0x7FFFFFFFFFFF


class NState:
    """One mg_state snapshot (raw mode) with typed readers. Offsets are object offsets (e.g. 0x860)."""

    def __init__(self, pay):
        self.pay = pay
        self.cls = pay.get("rtti", "")
        self.scene = pay.get("scene", "")
        self.solved = None
        self.obj = int(pay.get("ptr", "0x0"), 16)
        self.start = int(pay.get("dump_start", 0x850))
        self.raw = bytes.fromhex(pay.get("raw_hex", "") or "")
        self.vec = {}
        for p in pay.get("pointers", []):
            if p.get("kind") != "vector":
                continue
            v = {"beg": int(p.get("beg", "0x0"), 16), "len": int(p.get("byte_len", 0)),
                 "raw": bytes.fromhex(p.get("raw_hex", "") or ""), "kind": p.get("elem_kind"), "elems": []}
            for e in p.get("elems", []) or []:
                v["elems"].append({"ptr": int(e.get("ptr", e.get("beg", "0x0")), 16), "rtti": e.get("rtti", ""),
                                   "raw": bytes.fromhex(e.get("raw_hex", "") or ""), "len": e.get("byte_len")})
            self.vec[int(p["offset"])] = v

    # ------------------------------------------------------------------ inline fields
    def _b(self, off, n):
        r = off - self.start
        if r < 0 or r + n > len(self.raw):
            raise KeyError(hex(off))
        return self.raw[r:r + n]

    def i32(self, off):
        return struct.unpack("<i", self._b(off, 4))[0]

    def u8(self, off):
        return self._b(off, 1)[0]

    def f32(self, off):
        return struct.unpack("<f", self._b(off, 4))[0]

    def ptr(self, off):
        return struct.unpack("<Q", self._b(off, 8))[0]

    # ------------------------------------------------------------------ vectors
    def vraw(self, off):
        return self.vec[off]["raw"] if off in self.vec else b""

    def vcount(self, off, stride):
        return self.vec[off]["len"] // stride if off in self.vec else 0

    def vi32(self, off, stride, field, n=None):
        b = self.vraw(off)
        n = len(b) // stride if n is None else n
        return [struct.unpack_from("<i", b, k * stride + field)[0] for k in range(n) if k * stride + field + 4 <= len(b)]

    def vf32(self, off, stride, field):
        b = self.vraw(off)
        return [struct.unpack_from("<f", b, k * stride + field)[0] for k in range(len(b) // stride)
                if k * stride + field + 4 <= len(b)]

    def vptr(self, off, stride=8, field=0):
        b = self.vraw(off)
        return [struct.unpack_from("<Q", b, k * stride + field)[0] for k in range(len(b) // stride)]

    def elems(self, off):
        return self.vec[off]["elems"] if off in self.vec else []

    def ei32(self, off, field):
        """int32 at `field` of each nested element (shared_ptr/ptr records: first 96 bytes; inner vectors: 256)."""
        out = []
        for e in self.elems(off):
            b = e["raw"]
            out.append(struct.unpack_from("<i", b, field)[0] if field + 4 <= len(b) else None)
        return out

    def inner_i32(self, off):
        """vector<vector<int32>>: list of int lists."""
        out = []
        for e in self.elems(off):
            b = e["raw"]
            n = min(len(b), e["len"] or len(b)) // 4
            out.append(list(struct.unpack_from(f"<{n}i", b, 0)))
        return out

    # ------------------------------------------------------------------ generic flat view (for learning / diffs)
    def flat(self):
        """{key: int} over inline words, vector words and nested element words; 8-byte pointer pairs are kept as
        one token (so pointer permutations are visible as value moves)."""
        out = {}

        def words(prefix, b):
            k = 0
            while k + 4 <= len(b):
                if k % 8 == 0 and k + 8 <= len(b):
                    q = struct.unpack_from("<Q", b, k)[0]
                    # a heap pointer: high dword 1..0x7FFF and a non-tiny low dword (two small int32 fields
                    # side by side, e.g. control 2 / orientation 3, are NOT a pointer)
                    if PTR_LO * 0x10000 <= q <= PTR_HI and (q & 0xFFFFFFFF) > 0xFFFF:
                        out[prefix + (k,)] = ("p", q)
                        k += 8
                        continue
                out[prefix + (k,)] = struct.unpack_from("<i", b, k)[0]
                k += 4
        words(("o",), self.raw)
        for off, v in self.vec.items():
            words(("v", off), v["raw"])
            for i, e in enumerate(v["elems"]):
                words(("e", off, i), e["raw"])
        return out


def snap(lab, full=False):
    pay = None
    for _ in range(3):
        try:
            pay = lab.call("mg_state", {"raw": True, **({"full": True} if full else {})})
            break
        except RuntimeError:
            time.sleep(0.15)
    if pay is None:
        pay = lab.call("mg_state", {"raw": True, **({"full": True} if full else {})})
    st = NState(pay)
    try:
        st.solved = bool(lab.call("mg_state").get("solved"))
    except Exception:
        st.solved = None
    return st


def snap_fast(lab):
    """Raw snapshot without the solved flag (one call, with brief retry on transient JSON errors)."""
    for _ in range(3):
        try:
            return NState(lab.call("mg_state", {"raw": True}))
        except RuntimeError:
            time.sleep(0.15)
    return NState(lab.call("mg_state", {"raw": True}))


def solved_flag(lab):
    try:
        return bool(lab.call("mg_state").get("solved"))
    except Exception:
        return False


def peek(lab, st, addr, n):
    """Read n bytes at a heap address above the minigame object (read-only, via mg_state start/length)."""
    off = addr - st.obj
    if off < 0 or off + n >= 0xFFFFFFFF:
        return None
    pay = lab.call("mg_state", {"raw": True, "start": off, "length": n})
    b = bytes.fromhex(pay.get("raw_hex", "") or "")
    return b if len(b) == n else None


def obj_pos(lab, st, addr):
    """Scene object (CBaseObject*) position: float3 at +0x68 (WARP report)."""
    b = peek(lab, st, addr + 0x40, 0x34)
    if not b:
        return None
    vis = b[0]
    x, y, z = struct.unpack_from("<3f", b, 0x28)
    return (x, y, z, vis)


def diff(a, b, skip=()):
    fa, fb = a.flat(), b.flat()
    out = {}
    for k in set(fa) | set(fb):
        if fa.get(k) != fb.get(k) and k not in skip:
            out[k] = (fa.get(k), fb.get(k))
    return out


def noisy_keys(lab, n=3, gap=0.25):
    """Keys that change with no input (timers, particles, blinking): excluded from learnt effects."""
    s = [snap_fast(lab)]
    for _ in range(n - 1):
        time.sleep(gap)
        s.append(snap_fast(lab))
    bad = set()
    for x, y in zip(s, s[1:]):
        bad |= set(diff(x, y))
    return bad


# ---------------------------------------------------------------------- controls on the engine board
BAD_CTRL = re.compile(r"(?i)skip|propusk|hint|podskaz|shop|magazin|coin|money|exit|vyhod|nazad|back$|_back_|menu")


def board_objects(lab):
    return [x for x in lab.board().get("objects", [])]


def xy(o):
    return tuple(o.get("screen") or o.get("center"))


def controls(lab, view_hot=None):
    """Clickable triangles of the open board (visible, on screen, not HUD/exit)."""
    out = []
    for x in board_objects(lab):
        if not x.get("triangle") or not x.get("visible") or not ("screen" in x or "center" in x):
            continue
        nm = (x.get("model") or "") + "|" + x["triangle"]
        if BAD_CTRL.search(nm):
            continue
        sx, sy = xy(x)
        if not (20 <= sx <= 1516 and 20 <= sy <= 870):
            continue
        out.append(x)
    return out


def mclick(lab, x, y, hover=0.12):
    """Hover, then click: the engine hit-tests a press against the last hovered point, so a bare click at a new
    spot is often taken for the previous spot (found live on swap boards 2026-12-09)."""
    lab.move(x, y)
    time.sleep(hover)
    return lab.click(x, y)


def mdrag(lab, p0, p1, steps=14, step_s=0.03, hover=0.10):
    """Hover at p0 first so the engine hit-test locks onto p0 before mouse-down, then drag to p1."""
    lab.move(p0[0], p0[1])
    time.sleep(hover)
    return lab.drag(p0, p1, steps=steps, step_s=step_s)


def safe_click(lab, x, y):
    try:
        mclick(lab, x, y)
        return True
    except Blocked:
        return False


def wait_idle(lab, read, max_s=3.0, quiet=2, gap=0.12):
    """Poll `read(lab)` (a hashable state) until it is stable `quiet` times in a row."""
    t = time.time()
    prev, same, cur = None, 0, None
    while time.time() - t < max_s:
        cur = read(lab)
        same = same + 1 if cur == prev else 0
        if same >= quiet:
            return cur
        prev = cur
        time.sleep(gap)
    return cur


def bfs(start, goal, moves, limit=400000, max_s=6.0):
    """Plain BFS: moves(state) -> [(action, state2)]. Returns the action list or None."""
    if goal(start):
        return []
    t_b = time.time()
    prev = {start: None}
    q = collections.deque([start])
    while q and len(prev) < limit:
        if len(prev) % 2000 == 0 and time.time() - t_b > max_s:
            break
        s = q.popleft()
        for a, s2 in moves(s):
            if s2 in prev:
                continue
            prev[s2] = (s, a)
            if goal(s2):
                plan = []
                while prev[s2]:
                    s2, a2 = prev[s2]
                    plan.append(a2)
                return plan[::-1]
            q.append(s2)
    return None


def astar(start, goal, moves, h, limit=600000, max_s=6.0):
    if goal(start):
        return []
    t_a = time.time()
    cnt = itertools.count()
    prev = {start: None}
    g = {start: 0}
    pq = [(h(start), next(cnt), start)]
    while pq and len(prev) < limit:
        if len(prev) % 2000 == 0 and time.time() - t_a > max_s:
            break
        _, _, s = heapq.heappop(pq)
        if goal(s):
            plan = []
            while prev[s]:
                s, a = prev[s]
                plan.append(a)
            return plan[::-1]
        for a, s2 in moves(s):
            ng = g[s] + 1
            if ng < g.get(s2, 1 << 30):
                g[s2] = ng
                prev[s2] = (s, a)
                heapq.heappush(pq, (ng + h(s2), next(cnt), s2))
    return None
