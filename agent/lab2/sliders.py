"""General solver for "sliding pieces" puzzles (lock bars, rush-hour style), driven by a FORM.

The form says what is on screen; nothing in this file knows a particular puzzle:
  {"type": "sliders", "area": [x0,y0,x1,y1], "size": 62, "goal": "sliders_out",
   "pieces": [{"name": "rail 2", "kind": "slide", "axis": "h", "grab": [900, 354]},
              {"name": "pin A2", "kind": "toggle", "at": [824, 305], "other": [824, 222]}]}

  slide  = a piece that follows a drag along its axis until something stops it
  toggle = a piece that jumps between two places when pressed (blocked when the other place is occupied)

What the harness measures by itself: the exact shape of every sliding piece (from how the picture changes
when it is nudged), where each piece is after every move (template tracking), and limits it runs into.
Planning is a breadth-first search in a pixel-collision simulation; every real move is compared with the
prediction, and a mismatch is learned (a wall, a blocked press) before re-planning.

    python -m lab2.sliders --ckpt night_lock_start --form lab2/forms/lock.json --name lock_sliders --block
"""
import argparse
import json
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from .percept import Noise, banner_sig, banner_present, small, cdiff, diff, S, OPEN
from .scan import classify
from .solve import Block

ROOT = Path(__file__).resolve().parent
CAP = 420            # half-res pixels: a slider moved this far from where it started counts as out
TOL_SLIDE, TOL_TOGGLE = 20, 6


# ---------- perception helpers (half-res, axis-normalised so that sliders always move along x) ----------
def norm(img, axis):
    return img if axis == "h" else np.ascontiguousarray(np.swapaxes(img, 0, 1))


def shift_x(a, s, fill=0):
    """a shifted right by s pixels (s may be negative)."""
    out = np.full_like(a, fill)
    if s > 0:
        out[:, s:] = a[:, :-s]
    elif s < 0:
        out[:, :s] = a[:, -s:]
    else:
        out[:] = a
    return out


def candidates(frame_small, seed, max_px):
    """Colour flood fills from around the grab point: possible shapes of the piece (screen orientation)."""
    lab = cv2.cvtColor(cv2.bilateralFilter(frame_small, 7, 30, 5), cv2.COLOR_BGR2LAB)
    h, w = lab.shape[:2]
    out, seen = [], set()
    for dy in (0, 3, -3, 6, -6):
        for dx in (0, 6, -6):
            for tol in (3, 4, 5, 6, 7, 8):
                x, y = seed[0] + dx, seed[1] + dy
                if not (0 <= x < w and 0 <= y < h):
                    continue
                m = np.zeros((h + 2, w + 2), np.uint8)
                n, _, _, rect = cv2.floodFill(lab.copy(), m, (x, y), 0, (tol,) * 3, (tol,) * 3,
                                              flags=8 | cv2.FLOODFILL_MASK_ONLY | (255 << 8))
                if n < 150 or n > max_px or (n, rect) in seen:
                    continue
                seen.add((n, rect))
                out.append(m[1:-1, 1:-1] > 0)
    return out


def edge_points(mask, step_to=2500):
    """Points just inside the piece's SIDE edges (the ends of the body and the sides of its teeth). Only
    these tell where the piece is along its axis; the long edges look the same at every offset."""
    m = mask.astype(np.uint8)
    side = (m > 0) & ~((shift_x(m, 3) > 0) & (shift_x(m, -3) > 0))
    ys, xs = np.nonzero(side)
    k = max(1, len(ys) // step_to)
    return np.stack([ys, xs], 1)[::k]


def best_offset(img, pts, ref, thr, lo, hi, o_from, o_to, min_vis=40):
    """Offset (x) at which the stored edge colours of a piece match the picture best. Offsets at which
    only a small part of the piece would be visible count for less (a few points match anywhere)."""
    ys, xs = pts[:, 0], pts[:, 1]
    best, bo, bs = -1.0, None, 0.0
    need = max(min_vis, int(0.15 * len(xs)))
    for o in range(o_from, o_to + 1):
        x = xs + o
        ok = (x > lo + 3) & (x < hi - 3)
        n = int(ok.sum())
        if n < need:
            continue
        d = np.abs(img[ys[ok], x[ok]].astype(np.int16) - ref[ok]).max(axis=1)
        sc = float((d < thr).mean())
        w = sc * (n / len(xs)) ** 0.5
        if w > best:
            best, bo, bs = w, o, sc
    return bs, bo


class Slider:
    def __init__(self, spec, i):
        self.name, self.axis, self.i = spec.get("name", f"slider {i}"), spec.get("axis", "h"), i
        gx, gy = spec["grab"]
        self.grab = (gx, gy)                    # screen pixels
        self.mask = None                        # normalised half-res mask at the reference position
        self.off, self.gone = 0, False          # half-res offset from the reference
        self.lim = [-CAP, CAP]                  # learned limits (walls)
        self.suspect = [False, False]

    def gn(self):                               # grab point in normalised half-res coordinates
        gx, gy = self.grab[0] // S, self.grab[1] // S
        return (gx, gy) if self.axis == "h" else (gy, gx)


class Pin:
    def __init__(self, spec, i):
        self.name, self.i = spec.get("name", f"pin {i}"), i
        self.ends = [tuple(spec["at"]), tuple(spec["other"])]
        self.at = 0


class Sliders:
    def __init__(self, env, form, noise, banner, log=print, progress=None):
        self.env, self.form, self.noise, self.banner = env, form, noise, banner
        self.log, self.progress = log, progress or (lambda *a: None)
        self.area = form.get("area", [0, 75, 1536, 925])
        self.sl = [Slider(p, i) for i, p in enumerate(q for q in form["pieces"] if q["kind"] == "slide")]
        self.pins = [Pin(p, i) for i, p in enumerate(q for q in form["pieces"] if q["kind"] == "toggle")]
        self.R = form.get("size", 60) / 2 / S + 1
        self.blocked = []                       # learned: (pin, target slot, offsets) where a press was blocked
        self.n_moves = self.n_mismatch = 0
        self.history = []
        self.cur = None

    # ----- acting -----
    def _solved(self, frame):
        if banner_present(frame, self.banner):
            return False
        self.env.sleep(1.0)
        self.cur = self.env.settle()
        return not banner_present(self.cur, self.banner)

    def _drag(self, sl, d_screen):
        """One real drag of slider sl by about d_screen pixels along its axis. Returns the burst."""
        x0, y0, x1, y1 = self.area
        lo, hi = (x0, x1) if sl.axis == "h" else (y0, y1)
        gx = sl.grab[0] if sl.axis == "h" else sl.grab[1]
        gy = sl.grab[1] if sl.axis == "h" else sl.grab[0]
        ext = getattr(sl, "extent", None)
        if ext:                                 # grab the end that leaves the most room for this drag
            a, b = ext[0] * S + sl.off * S, ext[1] * S + sl.off * S
            g = min(b - 25, hi - 15) if d_screen < 0 else max(a + 25, lo + 15)
            g = min(max(g, lo + 15), hi - 15)
        else:
            g = min(max(gx + sl.off * S, lo + 40), hi - 40)
        e = min(max(g + d_screen, lo + 8), hi - 8)
        p0, p1 = ((g, gy), (e, gy)) if sl.axis == "h" else ((gy, g), (gy, e))
        b = self.env.drag(int(p0[0]), int(p0[1]), int(p1[0]), int(p1[1]), before=self.cur)
        self.cur = b.settled
        self.n_moves += 1
        self.history.append(["drag", int(p0[0]), int(p0[1]), int(p1[0]), int(p1[1])])
        return b, abs(e - g)

    def _press(self, pin):
        x, y = pin.ends[pin.at]
        b = self.env.poke(x, y, before=self.cur)
        self.cur = b.settled
        self.n_moves += 1
        self.history.append(["poke", x, y])
        return classify(b, self.noise)["kind"]

    # ----- checking the form's small pieces against the game -----
    def _pin_move(self, before, after, h, size, u):
        """A press near h made a small piece jump along +-u. Returns (old centre, travel vector) or None.
        Vote over jump lengths: the right one maps the most changed pixels onto pixels that look the same."""
        x, y = int(h[0]), int(h[1])
        H, W = before.shape[:2]
        R = int(size * 1.2)
        x0, y0, x1, y1 = max(0, x - R), max(0, y - R), min(W, x + R), min(H, y + R)
        ch = cdiff(before, after) > self.noise.thr
        win = np.zeros((H, W), bool)
        win[y0:y1, x0:x1] = ch[y0:y1, x0:x1]
        if int(win.sum()) < 200:
            return None
        ys, xs = np.nonzero(win)
        col = before[ys, xs].astype(np.int16)
        best = None
        for sgn in (1, -1):
            for t in range(int(size * 0.7), int(size * 4), 2):
                tx, ty = int(sgn * u[0] * t), int(sgn * u[1] * t)
                x2, y2 = xs + tx, ys + ty
                ok = (x2 >= 0) & (x2 < W) & (y2 >= 0) & (y2 < H)
                if int(ok.sum()) < 200:
                    continue
                same = np.abs(after[y2[ok], x2[ok]].astype(np.int16) - col[ok]).max(axis=1) < self.noise.thr
                n = int(same.sum())
                if best is None or n > best[0]:
                    best = (n, tx, ty, xs[ok][same], ys[ok][same])
        if best is None or best[0] < 0.35 * 3.14 * (size / 2) ** 2:
            return None
        return (int(np.median(best[3])), int(np.median(best[4]))), (best[1], best[2])

    def _local_reaction(self, b, h, size):
        """Did a small piece under the pointer react briefly? A blocked piece lunges towards where it wants
        to go and settles back, so the LAST frame in which it still differs from rest shows it almost at
        rest: the centre of that changed box is the piece's centre. Returns the centre, 'big' when a large
        thing reacted (a bar lighting up), or None."""
        big, last = False, None
        for _, f in b.after:
            _, rg = diff(b.before, f, self.noise)
            for r in rg:
                if not (r[0] <= h[0] + 20 and r[2] >= h[0] - 20 and r[1] <= h[1] + 20 and r[3] >= h[1] - 20):
                    continue
                if max(r[2] - r[0], r[3] - r[1]) > 2.6 * size:
                    big = True
                    continue
                last = ((r[0] + r[2]) // 2, (r[1] + r[3]) // 2)
        return last if last else ("big" if big else None)

    def _round_centre(self, img, est, size):
        """Exact centre of the round piece of the given size nearest to an estimate (circle detection)."""
        R = int(size * 1.3)
        H, W = img.shape[:2]
        x0, y0 = max(0, int(est[0]) - R), max(0, int(est[1]) - R)
        g = cv2.medianBlur(cv2.cvtColor(img[y0:min(H, int(est[1]) + R), x0:min(W, int(est[0]) + R)], cv2.COLOR_BGR2GRAY), 5)
        c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1, minDist=size * 0.5, param1=100, param2=16,
                             minRadius=int(size * 0.40), maxRadius=int(size * 0.58))
        if c is None:
            return None
        best = None
        for cx, cy, _ in c[0]:
            d = float(np.hypot(cx + x0 - est[0], cy + y0 - est[1]))
            if d < size * 0.8 and (best is None or d < best[0]):
                best = (d, (int(cx + x0), int(cy + y0)))
        return None if best is None else best[1]

    def calibrate_pins(self):
        """Press every small piece of the form once: fix its position, measure how far it jumps, and drop
        entries where nothing is found. Positions in a model-written form can be tens of pixels off."""
        size = self.form.get("size", 60)
        travel, keep = [], []
        for p in self.pins:
            a, o = np.array(p.ends[0], float), np.array(p.ends[1], float)
            u = (o - a) / max(float(np.linalg.norm(o - a)), 1.0)
            u = np.array([np.sign(u[0]), 0.0]) if abs(u[0]) > abs(u[1]) else np.array([0.0, np.sign(u[1])])
            p.u, p.known, found = u, False, False
            for k in (0, 1, -1, 2, -2, 3, -3):
                h = a + u * k * size / 2
                if not (self.area[0] < h[0] < self.area[2] and self.area[1] < h[1] < self.area[3]):
                    continue
                if any(np.hypot(h[0] - q.ends[q.at][0], h[1] - q.ends[q.at][1]) < size * 0.6 for q in keep):
                    continue                                   # that spot already belongs to another piece
                before = self.cur
                b = self.env.poke(int(h[0]), int(h[1]), before=before)
                self.cur = b.settled
                self.n_moves += 1
                self.history.append(["poke", int(h[0]), int(h[1])])
                c = classify(b, self.noise)
                if c["kind"] == "persistent":
                    mv = self._pin_move(before, self.cur, h, size, u)
                    if mv:
                        (cx, cy), (tx, ty) = mv
                        fine = self._round_centre(self.cur, (cx + tx, cy + ty), size)
                        if fine:
                            cx, cy = fine[0] - tx, fine[1] - ty
                        p.ends, p.at, p.known, found = [(cx, cy), (cx + tx, cy + ty)], 1, True, True
                        travel.append(float(np.hypot(tx, ty)))
                        break
                else:
                    ctr = self._local_reaction(b, h, size)
                    if ctr is not None and ctr != "big":
                        ctr = self._round_centre(self.cur, ctr, size) or ctr
                        p.ends[0], p.at, found = ctr, 0, True
                        break
            if found:
                keep.append(p)
            else:
                self.log(f"{p.name}: nothing found there -> dropped")
        T = float(np.median(travel)) if travel else None
        for p in keep:
            if not p.known:
                d = T if T else float(np.hypot(p.ends[1][0] - p.ends[0][0], p.ends[1][1] - p.ends[0][1]))
                p.ends[1] = (int(p.ends[0][0] + p.u[0] * d), int(p.ends[0][1] + p.u[1] * d))
        for i, p in enumerate(keep):
            p.i = i
        self.pins = keep
        self.log(f"small pieces: {len(keep)} found, {len(travel)} moved when pressed" +
                 (f", jump length {T:.0f} px" if T else ""))

    # ----- measuring -----
    def _bounds(self, sl):
        x0, y0, x1, y1 = (v // S for v in self.area)
        return (x0, x1) if sl.axis == "h" else (y0, y1)

    def learn_shape(self, sl, provisional=True):
        """Shape = a colour flood fill from the grab point; the right fill is the one that is seen to
        move as a whole when the piece is nudged."""
        x0, y0, x1, y1 = (v // S for v in self.area)
        lo, hi = self._bounds(sl)
        for d in (140, -140):
            before = small(self.cur)
            cands = candidates(before, (sl.grab[0] // S, sl.grab[1] // S), int(0.08 * (x1 - x0) * (y1 - y0)))
            full_before = self.cur
            self._drag(sl, d)
            if diff(full_before, self.cur, self.noise)[0] < 200:
                continue                                       # nothing moved at all
            bn, an = norm(before, sl.axis), norm(small(self.cur), sl.axis)
            o_from, o_to = (3, 200) if d > 0 else (-200, -3)   # it can only have gone the way it was dragged
            best = None
            for m in cands:
                m = norm(m.astype(np.uint8), sl.axis) > 0
                pts = edge_points(m)
                if len(pts) < 100:
                    continue
                ref = bn[pts[:, 0], pts[:, 1]].astype(np.int16)
                sc, o = best_offset(an, pts, ref, self.noise.thr, lo, hi, o_from, o_to, min_vis=60)
                if o is None or abs(o) < 3 or sc < 0.75:
                    continue
                if best is None or int(m.sum()) > best[0]:
                    best = (int(m.sum()), m, pts, ref, o, sc)
            if best is None:
                continue
            _, sl.mask, sl.pts, sl.ref, sl.off, sc = best
            ys, xs = np.nonzero(sl.mask)
            y = int(np.argmax(np.bincount(ys, minlength=sl.mask.shape[0])))
            xr = xs[ys == y]
            sl.extent = (int(xr.min()), int(xr.max()))
            self.log(f"{sl.name}: shape learned ({best[0] * S * S} px, match {sc:.2f}), nudged {sl.off * S:+d} px")
            return True
        if not provisional:
            self.log(f"{sl.name}: no shape found that moves when nudged")
            return False
        # It may simply be blocked both ways right now. Keep the colour fill that most seeds and tolerances
        # agree on; it is checked the first time the piece really moves.
        before = small(self.cur)
        cands = candidates(before, (sl.grab[0] // S, sl.grab[1] // S), int(0.08 * (x1 - x0) * (y1 - y0)))
        cands = [m for m in cands if len(edge_points(norm(m.astype(np.uint8), sl.axis) > 0)) >= 100]
        if not cands:
            self.log(f"{sl.name}: no shape found")
            return False
        areas = [int(m.sum()) for m in cands]
        votes = [sum(abs(a - b) <= 0.05 * a for b in areas) for a in areas]
        m = norm(cands[int(np.argmax(votes))].astype(np.uint8), sl.axis) > 0
        sl.mask, sl.pts, sl.off = m, edge_points(m), 0
        sl.ref = norm(before, sl.axis)[sl.pts[:, 0], sl.pts[:, 1]].astype(np.int16)
        ys, xs = np.nonzero(m)
        y = int(np.argmax(np.bincount(ys, minlength=m.shape[0])))
        xr = xs[ys == y]
        sl.extent = (int(xr.min()), int(xr.max()))
        self.log(f"{sl.name}: did not move when nudged (blocked?) -> shape taken from its colour ({int(m.sum()) * S * S} px)")
        return True

    def find_bars(self, limit=8):
        """Long thin evenly-coloured shapes inside the area that the form did not list: possible sliding
        bars. Each is only a candidate; learn_shape keeps it if it really moves when nudged."""
        size = self.form.get("size", 60) / S
        sm = small(self.cur)
        lab = cv2.cvtColor(cv2.bilateralFilter(sm, 7, 30, 5), cv2.COLOR_BGR2LAB)
        h, w = lab.shape[:2]
        x0, y0, x1, y1 = (v // S for v in self.area)
        taken = np.zeros((h, w), bool)
        for sl in self.sl:
            if sl.mask is not None:
                m = shift_x(sl.mask.astype(np.uint8), sl.off) > 0
                taken |= m if sl.axis == "h" else np.swapaxes(m, 0, 1)
        found = []
        for y in range(y0 + 6, y1 - 6, 8):
            for x in range(x0 + 6, x1 - 6, 8):
                if taken[y, x]:
                    continue
                m = np.zeros((h + 2, w + 2), np.uint8)
                n, _, _, r = cv2.floodFill(lab.copy(), m, (x, y), 0, (5,) * 3, (5,) * 3,
                                           flags=8 | cv2.FLOODFILL_MASK_ONLY | (255 << 8))
                m = m[1:-1, 1:-1] > 0
                taken |= m
                long_, short = max(r[2], r[3]), min(r[2], r[3])
                if long_ < 4 * size or n / long_ > size or n > 0.08 * (x1 - x0) * (y1 - y0) or short > 3 * size:
                    continue
                axis = "h" if r[2] >= r[3] else "v"
                ys, xs = np.nonzero(m)
                if axis == "h":
                    gy = int(np.argmax(np.bincount(ys))); gx = int(np.median(xs[ys == gy]))
                else:
                    gx = int(np.argmax(np.bincount(xs))); gy = int(np.median(ys[xs == gx]))
                gx, gy = min(max(gx, x0 + 20), x1 - 20), min(max(gy, y0 + 5), y1 - 5)
                found.append((n, {"name": f"bar at {gx * S},{gy * S}", "kind": "slide", "axis": axis, "grab": [gx * S, gy * S]}))
        found.sort(key=lambda f: -f[0])
        return [f[1] for f in found[:limit]]

    def track(self, sl, d=0):
        """Where is the slider now? d = the direction it was just dragged (it cannot have gone the other
        way). Returns its offset (half-res) or None when it is no longer visible."""
        img = norm(small(self.cur), sl.axis)
        lo, hi = self._bounds(sl)
        o0, o1 = max(-CAP - 60, sl.off - 400), min(CAP + 60, sl.off + 400)
        if d > 0:
            o0 = sl.off
        elif d < 0:
            o1 = sl.off
        sc, o = best_offset(img, sl.pts, sl.ref, self.noise.thr, lo, hi, o0, o1)
        return o if o is not None and sc > 0.7 else None

    # ----- simulation -----
    def _frame(self, mask_q, axis_q, off_q, axis_r):
        """Slider q's mask at its offset, expressed in the frame of a slider with axis axis_r."""
        m = shift_x(mask_q.astype(np.uint8), off_q) > 0
        return m if axis_q == axis_r else np.ascontiguousarray(np.swapaxes(m, 0, 1))

    def _counts(self, A, O):
        """For every offset d in [-CAP, CAP]: how many pixels of mask A, moved by d along x, overlap the
        obstacle mask O (same frame). None when they can never touch."""
        ys, xs = np.nonzero(O)
        if len(ys) == 0:
            return None
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        rows = A[y0:y1]
        if not rows.any():
            return None
        Ap = np.pad(rows, ((0, 0), (CAP, CAP)))
        win = np.lib.stride_tricks.sliding_window_view(Ap, x1 - x0, axis=1)[:, x0:x0 + 2 * CAP + 1, :]
        c = (win & O[y0:y1, None, x0:x1]).sum(axis=(0, 2))
        return c[::-1].astype(np.int32)                     # index = d + CAP

    def build(self):
        """Overlap tables: slider vs every place a small piece can sit. Slider vs slider is done on demand."""
        self.ov, self.pair = {}, {}
        for sl in self.sl:
            h, w = sl.mask.shape
            yy, xx = np.mgrid[0:h, 0:w]
            for p in self.pins:
                for k, (ex, ey) in enumerate(p.ends):
                    cx, cy = (ex / S, ey / S) if sl.axis == "h" else (ey / S, ex / S)
                    disk = (xx - cx) ** 2 + (yy - cy) ** 2 < self.R ** 2
                    self.ov[(sl.i, p.i, k)] = self._counts(sl.mask, disk)
        th = [float(sl.mask.sum()) / max(sl.mask.any(axis=0).sum(), 1) for sl in self.sl]
        nudges = [abs(sl.off0) for sl in self.sl if getattr(sl, "off0", 0)]
        if len(nudges) >= 2 and max(nudges) <= 1.15 * min(nudges):
            self.step = int(round(float(np.median(nudges))))     # every piece moved by the same amount: a grid
            self.snap = True
        else:
            self.snap = False
            self.step = max(8, int(min(th))) if th else 8
        self.tol = max(8, self.step // 3)

    def _pair(self, r, q, off_q):
        key = (r, q, off_q)
        if key not in self.pair:
            a, b = self.sl[r], self.sl[q]
            self.pair[key] = self._counts(a.mask, self._frame(b.mask, b.axis, off_q, a.axis))
        return self.pair[key]

    def state(self):
        return (tuple(p.at for p in self.pins), tuple(None if s.gone else s.off for s in self.sl))

    def _free(self, st, r, n):
        """Could slider r sit at offset n, given where everything else is in state st?"""
        pins, offs = st
        for p in range(len(pins)):
            c = self.ov[(r, p, pins[p])]
            if c is not None and c[n + CAP] > TOL_SLIDE:
                return False
        for q, oq in enumerate(offs):
            if q == r or oq is None:
                continue
            c = self._pair(r, q, oq)
            if c is not None and c[n + CAP] > TOL_SLIDE:
                return False
        return True

    def sim_slides(self, st, r, direction):
        """States reachable by sliding r one way: the stop, and (on a grid puzzle) every step before it."""
        pins, offs = st
        o = offs[r]
        sl = self.sl[r]
        if o is None:
            return []
        lo, hi = sl.lim
        d, out = o, []
        while True:
            n = d + direction
            if n < lo or n > hi:
                break
            if abs(n) >= CAP:
                out.append(((pins, offs[:r] + (None,) + offs[r + 1:]), True))
                return out
            if not self._free(st, r, n):
                break
            d = n
            if self.grid and (d - o) % self.step == 0:
                out.append(((pins, offs[:r] + (d,) + offs[r + 1:]), False))
        if self.grid and self.snap:                          # pieces rest only on grid positions
            if out:
                out[-1] = (out[-1][0], True)
            return out
        if abs(d - o) >= 4:
            if out and out[-1][0][1][r] == d:
                out[-1] = (out[-1][0], True)
            else:
                out.append(((pins, offs[:r] + (d,) + offs[r + 1:]), True))
        return out

    def sim_toggle(self, st, p):
        pins, offs = st
        t = 1 - pins[p]
        for r, o in enumerate(offs):
            if o is None:
                continue
            c = self.ov[(r, p, t)]
            if c is not None and c[min(max(o, -CAP), CAP) + CAP] > TOL_TOGGLE:
                return None
        for bp, bt, boffs in self.blocked:
            if bp == p and bt == t and all((a is None) == (b is None) and (a is None or abs(a - b) <= 6)
                                           for a, b in zip(offs, boffs)):
                return None
        return (pins[:p] + (t,) + pins[p + 1:], offs)

    def _goal(self, s0):
        """A test 'is this state the goal?' built from the form's goal."""
        g = self.form.get("goal", "sliders_out")
        if isinstance(g, dict) and g.get("kind") == "reach":
            r = next((sl.i for sl in self.sl if sl.name == g["piece"]), None)
            if r is not None:
                sl = self.sl[r]
                to = g["to"]
                tg = (to[0] // S if sl.axis == "h" else to[1] // S) - sl.gn()[0]      # wanted offset
                o0 = s0[1][r]
                sign = 1 if o0 is None or tg >= o0 else -1
                return lambda st: st[1][r] is None or (st[1][r] - tg) * sign >= -self.tol
            raise ValueError("The target piece could not be measured")
        n0 = sum(o is None for o in s0[1])
        return lambda st: sum(o is None for o in st[1]) > n0                            # one more piece out

    def plan(self, max_states=300000):
        """Shortest move list to the form's goal (for 'all out': to one more piece out)."""
        s0 = self.state()
        is_goal = self._goal(s0)
        seen, q = {s0: None}, deque([s0])
        goal = None
        while q and len(seen) < max_states:
            u = q.popleft()
            if u is not s0 and is_goal(u):
                goal = u
                break
            for r in range(len(self.sl)):
                for d in (-1, 1):
                    for v, stop in self.sim_slides(u, r, d):
                        if v not in seen:
                            seen[v] = (u, ("slide", r, d, stop)); q.append(v)
            for p in range(len(self.pins)):
                v = self.sim_toggle(u, p)
                if v is not None and v not in seen:
                    seen[v] = (u, ("toggle", p)); q.append(v)
        if goal is None:
            return None, len(seen)
        path, tgt = [], goal
        while seen[tgt] is not None:
            path.append((seen[tgt][1], tgt))
            tgt = seen[tgt][0]
        return path[::-1], len(seen)

    # ----- the closed loop -----
    def do(self, mv, want):
        """Perform one planned move for real. Returns 'ok', 'mismatch' or 'solved'."""
        if mv[0] == "toggle":
            p = self.pins[mv[1]]
            before, pos = self.cur, p.ends[p.at]
            kind = self._press(p)
            if self._solved(self.cur):
                return "solved"
            if kind == "persistent":
                m = None if getattr(p, "known", True) else self._pin_move(before, self.cur, pos, self.form.get("size", 60), p.u)
                if m:                                          # first real jump of this piece: use measured places
                    (cx, cy), (tx, ty) = m
                    p.ends[p.at], p.ends[1 - p.at], p.known = (cx, cy), (cx + tx, cy + ty), True
                    self.build()
                p.at = 1 - p.at
                return "ok"
            self.blocked.append((p.i, 1 - p.at, tuple(None if s.gone else s.off for s in self.sl)))
            self.log(f"{p.name}: press was blocked where the model said free -> learned")
            return "mismatch"
        sl, d, to_stop = self.sl[mv[1]], mv[2], mv[3]
        target = want[1][sl.i]                              # None = out of the frame
        for _ in range(8):
            need = (CAP if target is None else abs(target - sl.off)) * S + (40 if to_stop else 0)
            before = self.cur
            b, room = self._drag(sl, d * need)
            if self._solved(self.cur):
                return "solved"
            o = sl.off if diff(before, self.cur, self.noise)[0] < 200 else self.track(sl, d)
            moved = None if o is None else abs(o - sl.off)
            if o is None:
                sl.gone = True
                self.log(f"{sl.name}: slid out of view")
                return "ok" if target is None else "mismatch"
            sl.off = o
            if target is not None and abs(o - target) <= self.tol:
                return "ok" if abs(o - target) <= 3 else "replan"
            if target is not None and (o - target) * d > self.tol:      # went further than predicted
                return "replan"
            if moved < 4 or moved * S < room - 30:               # stopped before the pointer did: something is there
                sl.lim[0 if d < 0 else 1] = o
                sl.suspect[0 if d < 0 else 1] = True
                self.log(f"{sl.name}: stopped at {o * S:+d} px, earlier than predicted -> limit learned")
                return "mismatch"
        return "mismatch"

    def run(self, max_seconds=1800, max_moves=300):
        t0 = time.time()
        T = {}
        self.cur = self.env.settle()
        t = time.time()
        self.progress(self.n_moves, max_moves, "checking the small pieces of the form")
        self.calibrate_pins()
        T["check_form"] = time.time() - t
        t = time.time()
        for sl in self.sl:
            self.progress(self.n_moves, max_moves, f"learning the shape of {sl.name}")
            self.learn_shape(sl)
        self.sl = [sl for sl in self.sl if sl.mask is not None]
        extra = self.find_bars()                             # long pieces the form did not mention
        for spec in extra:
            sl = Slider(spec, 0)
            gx, gy = sl.gn()
            dup = False
            for q in self.sl:                                 # already learned as part of another bar?
                if q.axis == sl.axis and q.mask is not None and 0 <= gx - q.off < q.mask.shape[1]:
                    dup |= bool(q.mask[max(0, gy - 4):gy + 5, max(0, gx - q.off - 4):gx - q.off + 5].any())
            if dup:
                continue
            self.progress(self.n_moves, max_moves, f"testing a possible bar the form did not list: {sl.name}")
            if self.learn_shape(sl, provisional=False):
                mine = self._frame(sl.mask, sl.axis, sl.off, "h")
                same = any(int((mine & self._frame(q.mask, q.axis, q.off, "h")).sum()) > 0.3 * int(mine.sum())
                           for q in self.sl)
                if same:
                    self.log(f"{sl.name}: is a bar already known -> ignored")
                else:
                    self.sl.append(sl)
        if extra:
            self.log(f"bars not in the form: {len(extra)} candidates tested")
        for i, sl in enumerate(self.sl):
            sl.i, sl.off0 = i, sl.off
        g = self.form.get("goal", "sliders_out")
        self.grid = isinstance(g, dict)                      # pieces stay on the board and may stop part-way
        if self.grid:                                        # the board edge is a wall, except for the goal piece
            for sl in self.sl:
                lo, hi = self._bounds(sl)
                xs = np.nonzero(sl.mask.any(axis=0))[0]
                wall = [max(-CAP, lo - int(xs.min()) - sl.off), min(CAP, hi - 1 - int(xs.max()) - sl.off)]
                wall = [wall[0] + sl.off, wall[1] + sl.off]
                if sl.name == g.get("piece") and "to" in g:      # the goal piece may leave, but only towards its target
                    to = g["to"][0] // S if sl.axis == "h" else g["to"][1] // S
                    wall[1 if to >= sl.gn()[0] + sl.off else 0] = CAP if to >= sl.gn()[0] + sl.off else -CAP
                sl.lim = wall
        for sl in self.sl:
            sl.lim0 = list(sl.lim)
        T["shapes"] = time.time() - t
        t = time.time()
        self.build()
        T["build"] = time.time() - t
        T["plan"] = T["act"] = 0.0
        plans = relaxes = 0
        inert = 0
        out = "budget"
        while time.time() - t0 < max_seconds and self.n_moves < max_moves:
            t = time.time()
            path, n = self.plan()
            T["plan"] += time.time() - t
            plans += 1
            if not path:
                relaxed = False
                for sl in self.sl:                           # limits may have been pins, not walls: forget them once
                    for k in (0, 1):
                        if sl.suspect[k]:
                            sl.lim[k], sl.suspect[k], relaxed = sl.lim0[k], False, True
                if self.blocked:
                    self.blocked, relaxed = [], True
                relaxes += 1
                if relaxed and relaxes <= 3:
                    self.log("no plan with the learned limits: forgetting them and trying again")
                    continue
                out = "no_plan"
                break
            self.log(f"plan {plans}: {len(path)} moves ({n} states searched)")
            t = time.time()
            for i, (mv, want) in enumerate(path):
                name = self.pins[mv[1]].name if mv[0] == "toggle" else f"{self.sl[mv[1]].name} {'back' if mv[2] < 0 else 'forward'}"
                self.progress(self.n_moves, max_moves, f"plan {plans}, move {i + 1}/{len(path)}: {mv[0]} {name}")
                old_state = self.state()
                r = self.do(mv, want)
                inert = inert + 1 if self.state() == old_state else 0
                if r != "solved" and inert >= max(6, min(14, 2 * (len(self.sl) + len(self.pins)))):
                    out = "unresponsive"
                    break
                if r == "solved":
                    out = "solved"
                    break
                if r == "mismatch":
                    self.n_mismatch += 1
                    break
                if r == "replan":
                    break
                if self.state() != want:                     # small tracking differences: keep the real offsets
                    pass
            T["act"] += time.time() - t
            if out in ("solved", "unresponsive"):
                break
        return {"outcome": out, "moves": self.n_moves, "plans": plans, "mismatches": self.n_mismatch,
                "seconds": round(time.time() - t0, 1), "timings_s": {k: round(v, 1) for k, v in T.items()},
                "history": self.history}

    def debug_image(self, path):
        im = self.cur.copy()
        cols = [(0, 255, 255), (255, 0, 255), (0, 255, 0), (255, 128, 0), (0, 128, 255), (255, 255, 0)]
        for sl in self.sl:
            if sl.mask is None or sl.gone:
                continue
            m = shift_x(sl.mask.astype(np.uint8), sl.off)
            m = m if sl.axis == "h" else np.swapaxes(m, 0, 1)
            m = cv2.resize(m, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            im[m] = (0.5 * im[m] + 0.5 * np.array(cols[sl.i % len(cols)])).astype(np.uint8)
        for p in self.pins:
            for k, e in enumerate(p.ends):
                cv2.circle(im, e, int(self.R * S), (255, 255, 255) if k == p.at else (120, 120, 120), 2)
        cv2.imwrite(str(path), im)


