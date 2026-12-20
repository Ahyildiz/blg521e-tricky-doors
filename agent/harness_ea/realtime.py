"""Real-time mini-games as one category (2026-11-26).

l2k_gemini_1126: a lane racer ('Reach the finish line') went to the think-then-act puzzle loop, which took 12-42 s a
round while the game ran on; the car crashed and reset for 16 rounds. Research the design follows: VideoGameBench
(frontier VLMs finish ~0.5% of real-time games; latency is the main failure), models that write or tune a controller
which then runs with no model call per frame (Kuang et al. 2025, game policies as code), and slow-planner +
fast-reactor agents (AgileThinker 2025, SPIKE, DSADF). Here:

  1. detect   the play area keeps changing with no input (or keeps changing after one input): real time
  2. setup    ONE model call picks a controller template (dodge / timing / track), the player, the controls, the
              direction things come from, boxes on hazards / goals
  3. probe    each move control is pressed while the player is tracked: the axis, the positions it can take
              (lanes, or a free axis with a step) and how long a move takes; a model mislabel is corrected here
  4. play     a local loop at frame rate: template tracking, hazard mask (colours that are new on this screen or
              learned from crashes, minus anything that sits still), a lane / position choice by clearance
  5. learn    a crash (the player vanishes or jumps back) teaches the colours that were in front of it; after a
              few crashes the model reads the trace and the crash frames and changes the parameters (in a thread:
              the loop keeps playing)

Generic: no game words, no positions of any particular game; every number is measured on the screen or comes from
the model's look at it. The game alone judges success (the puzzle banner goes away).
"""
import os
import collections
import threading
import time

import cv2
import numpy as np

FIELD = (0, 0, 1536, 905)          # the play area above the HUD row
BANNER = (585, 945, 950, 1015)     # the puzzle banner box (perception.puzzle_banner)
SCALE = 4                          # masks are computed on a 1/4 frame
HALF = 2                           # the player is tracked on a 1/2 frame

DETECT_S = 1.4                     # idle watch on every puzzle screen
MOVE_FRAC = 0.0005                 # a frame pair 'moves' when >= 0.05% of the play area changed (a thin marker)
ACTIVE_BINS = 0.8                  # ... in >= 80% of the 0.2 s bins of the watch
SPAN_MIN = 0.15                    # ... and the changes spread over >= 15% of the play area's width or height
#                                    (sim: one blinking lamp spreads over 3%, a sweeping marker over 60%)
MAX_FPS = float(os.environ.get("TD_RT_MAX_FPS", "0") or 0)
BUDGET_S = 420.0                   # one real-time attempt, all tries and tuning included
MAX_TUNE = 4                       # model tuning calls per attempt
TUNE_AFTER = 3                     # crashes before a tuning call


# ------------------------------------------------------------------------------------------------ vision helpers
def small(img):
    return cv2.resize(img[FIELD[1]:FIELD[3], FIELD[0]:FIELD[2]],
                      ((FIELD[2] - FIELD[0]) // SCALE, (FIELD[3] - FIELD[1]) // SCALE), interpolation=cv2.INTER_AREA)


def bins(sm):
    """Colour bin (8 levels per channel, 512 bins) of every pixel."""
    q = (sm >> 5).astype(np.int32)
    return q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]


def _pale_bins():
    """Bins that are light and nearly grey: glow, lit lanes, white road marks. Never a hazard colour (Ep2 racer
    2026-12-13: the white glow around the car's own lane was read as a hazard, so the car fled its only free lane
    into the barrier, 57 crashes)."""
    k = np.arange(512)
    q = np.stack([k // 64, (k // 8) % 8, k % 8], axis=1)
    return (q.min(axis=1) >= 5) & (q.max(axis=1) - q.min(axis=1) <= 1)


PALE = _pale_bins()


def box_bins(img, box, min_share=0.03):
    """The colour bins that make up a box (>= min_share of its pixels)."""
    x0, y0, x1, y1 = [int(v) for v in box]
    crop = img[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
    if crop.size == 0:
        return set()
    h = np.bincount(bins(crop).ravel(), minlength=512) / float(crop.shape[0] * crop.shape[1])
    return {int(b) for b in np.nonzero(h >= min_share)[0]}


def watch(io, seconds=DETECT_S, keep=4):
    """Frames for `seconds` with no input: is the play area moving by itself? Returns {realtime, active, span,
    fps, frames (a few, oldest first), dt}."""
    t0 = io.now()
    prev, prev_b, n, frames, union = None, None, 0, [], None
    moving = np.zeros(512)
    nb = max(1, int(round(seconds / 0.2)))
    active = [False] * nb
    kept_t = []
    while io.now() - t0 < seconds:
        img = io.grab()
        t = io.now() - t0
        n += 1
        sm = small(img)
        g = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
        b = bins(sm)
        if prev is not None:
            d = cv2.absdiff(g, prev) > 24
            if d.mean() >= MOVE_FRAC:
                active[min(nb - 1, int(t / 0.2))] = True
                union = d if union is None else (union | d)
                moving += np.bincount(b[d], minlength=512)      # the colours of what moves
        prev = g
        if not frames or t - kept_t[-1] >= seconds / keep:
            frames.append(img)
            kept_t.append(t)
    span = 0.0
    if union is not None:
        ys, xs = np.nonzero(cv2.dilate(union.astype(np.uint8), np.ones((5, 5), np.uint8)))
        if len(xs):
            span = max((xs.max() - xs.min() + 1) / float(union.shape[1]), (ys.max() - ys.min() + 1) / float(union.shape[0]))
    act = sum(active) / float(nb)
    return {"realtime": act >= ACTIVE_BINS and span >= SPAN_MIN, "active": round(act, 2), "span": round(span, 2),
            "fps": round(n / max(seconds, 1e-6), 1), "frames": frames, "moving": moving / max(moving.sum(), 1.0),
            "amb": None if union is None else cv2.dilate(union.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0,
            "dt": (kept_t[-1] - kept_t[0]) if len(kept_t) > 1 else 0.0}


def refine_box(img, box, pad=0.35):
    """A model's box is approximate (and the object may have moved since the frame it saw): the object is the
    largest blob inside the padded box whose colour differs from the padded box's border. Falls back to the box."""
    x0, y0, x1, y1 = [int(v) for v in box]
    w, h = max(4, x1 - x0), max(4, y1 - y0)
    X0, Y0 = max(FIELD[0], int(x0 - pad * w)), max(FIELD[1], int(y0 - pad * h))
    X1, Y1 = min(FIELD[2], int(x1 + pad * w)), min(FIELD[3], int(y1 + pad * h))
    crop = img[Y0:Y1, X0:X1].astype(np.int16)
    if crop.shape[0] < 6 or crop.shape[1] < 6:
        return x0, y0, x1, y1
    border = np.concatenate([crop[0], crop[-1], crop[:, 0], crop[:, -1]])
    d = np.abs(crop - np.median(border, axis=0)).sum(axis=2)
    m = (d > 60).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return x0, y0, x1, y1
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    bx, by, bw, bh, area = st[i]
    if not (0.2 * w * h <= bw * bh <= 1.6 * w * h) or bx == 0 or by == 0 or bx + bw >= crop.shape[1] \
            or by + bh >= crop.shape[0]:
        return x0, y0, x1, y1                          # touches the border: part of something bigger
    return X0 + bx, Y0 + by, X0 + bx + bw, Y0 + by + bh


class Tracker:
    """Template tracking of one object (half-resolution colour template, normalised correlation)."""

    def __init__(self, img, box):
        x0, y0, x1, y1 = refine_box(img, box)
        x0, y0 = max(FIELD[0], x0), max(FIELD[1], y0)
        x1, y1 = min(FIELD[2], max(x1, x0 + 8)), min(FIELD[3], max(y1, y0 + 8))
        self.w, self.h = x1 - x0, y1 - y0
        self.t = cv2.resize(img[y0:y1, x0:x1], (max(4, self.w // HALF), max(4, self.h // HALF)),
                            interpolation=cv2.INTER_AREA)
        self.c = ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
        self.start = self.c
        self.score = 1.0
        self.flat = float(self.t.reshape(-1, 3).std(axis=0).max()) < 25.0   # little texture: match colours

    def update(self, img, radius=220):
        half = cv2.resize(img[FIELD[1]:FIELD[3], FIELD[0]:FIELD[2]],
                          ((FIELD[2] - FIELD[0]) // HALF, (FIELD[3] - FIELD[1]) // HALF), interpolation=cv2.INTER_AREA)
        th, tw = self.t.shape[:2]
        for r in (radius, None):
            if r is None:
                x0, y0, sub = 0, 0, half
            else:
                cx, cy = int(self.c[0] / HALF), int(self.c[1] / HALF)
                rr = int(r / HALF)
                x0, y0 = max(0, cx - rr - tw // 2), max(0, cy - rr - th // 2)
                sub = half[y0:min(half.shape[0], cy + rr + th // 2), x0:min(half.shape[1], cx + rr + tw // 2)]
            if sub.shape[0] < th or sub.shape[1] < tw:
                continue
            if self.flat:                                 # a near one-colour object: correlation is unstable
                res = cv2.matchTemplate(sub, self.t, cv2.TM_SQDIFF_NORMED)
                mn, _, loc, _ = cv2.minMaxLoc(res)
                mx = 1.0 - mn * 4
            else:
                res = cv2.matchTemplate(sub, self.t, cv2.TM_CCOEFF_NORMED)
                _, mx, _, loc = cv2.minMaxLoc(res)
            if mx >= 0.55:
                self.score = mx
                self.c = ((x0 + loc[0]) * HALF + self.w / 2.0, (y0 + loc[1]) * HALF + self.h / 2.0)
                return self.c
        self.score = 0.0
        return None


# ------------------------------------------------------------------------------------------------ orientation
def orient(approach):
    """(u = lateral axis index, flip_v) so that hazards travel toward +v in the oriented mask."""
    return {"down": ("x", False), "up": ("x", True), "right": ("y", False), "left": ("y", True)}.get(approach, ("x", False))


def oriented(mask, approach):
    ax, flip = orient(approach)
    m = mask if ax == "x" else mask.T
    return m[::-1] if flip else m


def unoriented(m, approach):
    """The inverse of oriented()."""
    ax, flip = orient(approach)
    m = m[::-1] if flip else m
    return m if ax == "x" else m.T


def uv(pt, approach):
    """Full-resolution (x, y) -> (u, v) in the oriented frame (v grows toward where hazards go)."""
    ax, flip = orient(approach)
    W, H = FIELD[2] - FIELD[0], FIELD[3] - FIELD[1]
    u, v, L = (pt[0], pt[1], H) if ax == "x" else (pt[1], pt[0], W)
    return u, (L - v if flip else v)


class Refused(RuntimeError):
    """A press the safety layer refused (harness_ea io)."""


# ------------------------------------------------------------------------------------------------ the controller
class Controller:
    P0 = {"margin_px": 14, "react_s": 0.45, "lookahead_px": 240, "latency_s": 0.06, "cooldown_s": 0.35,
          "step_wait_s": None}

    def __init__(self, io, spec, log=print, tune=None):
        self.io, self.spec, self.log, self.tune_fn = io, spec, log, tune
        self.p = dict(self.P0, **{k: v for k, v in (spec.get("params") or {}).items() if k in self.P0})
        self.template = spec.get("template", "dodge")
        self.approach = spec.get("approach") or "down"
        self.controls = spec.get("controls") or []
        self.events, self.crashes, self.presses = [], 0, 0
        self.speed = collections.deque(maxlen=25)
        self.ring = collections.deque(maxlen=30)       # (t, mask) one per 0.05 s: 1.5 s
        self.frames = collections.deque(maxlen=60)       # (t, 1/4 frame) for crash lessons
        self.full = collections.deque(maxlen=6)          # (t, frame) every 0.15 s for the tuning call
        self.lost = collections.deque(maxlen=40)         # (t, tracking lost?)
        self.ahead_hist = np.zeros(512)
        self.ahead_n = 0
        self.hz = np.zeros(512, bool)
        self.goal = np.zeros(512, bool)
        self.lanes, self.step, self.move_s = [], None, 0.25
        self.tune_calls, self.tuning, self._tuned = 0, None, None
        self.trace = collections.deque(maxlen=90)        # (t, frame, mask, u, lanes, clear, want) for crash dumps
        self.press_log = collections.deque(maxlen=20)
        self.dec_log = collections.deque(maxlen=200)
        self.trace_dir = None                             # set by the caller: crash overlays go there

    # -------------------------------------------------- input
    def press(self, ctrl):
        Unsafe = Refused
        try:
            self.io.act(ctrl)
        except (Unsafe, Refused) as e:                               # one refused press is skipped, not the end of the game
            self.refused = getattr(self, "refused", 0) + 1
            self.press_log.append((self.io.now(), "X"))
            if self.refused in (1, 10, 100):
                self.log(f"  real-time: press refused by the safety layer ({self.refused}x): {e}")
            return False
        self.presses += 1
        self.t_press = self.io.now()
        self._u_press = getattr(self, "_u_prev", None)
        self.press_log.append((self.t_press, ctrl.get("role")))
        return True

    def ctl(self, role):
        return next((c for c in self.controls if c.get("role") == role), None)

    # -------------------------------------------------- colours
    def learn_palette(self, img, moving=None):
        """Hazard colours to start with: the colours of what moved during the idle watch and the colours inside the
        model's hazard boxes, never the play area's own dominant colours nor the player's. Crashes add more."""
        cnt = np.bincount(bins(small(img)).ravel(), minlength=512)
        share = cnt / max(cnt.sum(), 1)
        mine = box_bins(img, self.spec["player"], 0.08) if self.spec.get("player") else set()
        if moving is not None:
            for k in np.nonzero(moving >= 0.05)[0]:
                if share[k] < 0.05 and int(k) not in mine:
                    self.hz[k] = True
        for key, lut in (("hazard_boxes", self.hz), ("goal_boxes", self.goal)):
            for b in self.spec.get(key) or []:
                for k in box_bins(img, b):
                    if share[k] < 0.05:                   # never the play area's own dominant colours
                        lut[k] = True
        self.hz &= ~self.goal
        self._dominant = share >= 0.05

    def masks(self, img, player_box):
        b = bins(small(img))
        self.hz &= ~PALE
        m = self.hz[b]
        # a 1.5 s window (it was 30 frames, set at ~20 fps), one mask kept per 0.05 s whatever the frame rate
        t_r = self.io.now()
        if not self.ring or t_r - self.ring[-1][0] >= 0.05:
            self.ring.append((t_r, m))
        if t_r - self.ring[0][0] >= 1.4:
            m = m & ~(np.mean(np.stack([r for _, r in self.ring]), axis=0) >= 0.95)   # what sits still is not coming at us
        # only what moves with the course: a hazard pixel now was a hazard pixel one course-shift behind it ~0.1 s
        # ago (live 2026-11-26: the lit band that appears in front of the car in whatever lane it enters was new,
        # so the stillness filter kept it, the lane looked blocked and the car fled from lane to lane)
        t_ = self.io.now()
        raw = self.hz[b]
        if not hasattr(self, "mhist"):
            self.mhist = collections.deque(maxlen=40)
        self.mhist.append((t_, raw))
        sp = float(np.median(self.speed)) if len(self.speed) >= 3 else None
        old = [e for e in self.mhist if 0.05 <= t_ - e[0] <= 0.25]
        if sp and old:
            t_o, prev = min(old, key=lambda e: abs(t_ - e[0] - 0.1))
            po = oriented(prev, self.approach)
            sh = int(round(sp * (t_ - t_o) / SCALE))
            ok = np.zeros(po.shape, bool)
            # speed and timing are estimates: +-3 px was too tight when the speed estimate jumped (Ep2 racer 12-13:
            # 300 -> 580 px/s, the barrier dropped out of the mask and the car left its gap into it); allow half the shift
            tol = max(3, int(round(0.5 * sh)))
            for k in range(max(0, sh - tol), sh + tol + 1):
                if 0 < k < po.shape[0]:
                    ok[k:] |= po[:-k]
                elif k == 0:
                    ok |= po
            m = m & unoriented(ok, self.approach)
        g = self.goal[b] if self.goal.any() else None
        if player_box is not None:
            x0, y0, x1, y1 = [int(v / SCALE) for v in player_box]
            m[max(0, y0 - 1):y1 + 1, max(0, x0 - 1):x1 + 1] = False
            if g is not None:
                g[max(0, y0 - 1):y1 + 1, max(0, x0 - 1):x1 + 1] = False
        # the on-screen buttons we press are not obstacles (live 2026-11-26: the steering arrows sit beside the car
        # in the walls' red and blinked when pressed, so the stillness filter missed them; the lane next to them
        # looked blocked while the only gap was there)
        for c in self.controls:
            if "x_ref" in c:
                cx, cy = int(c["x_ref"] / SCALE), int(c["y_ref"] / SCALE)
                rx, ry = int(80 / SCALE), int(55 / SCALE)
                m[max(0, cy - ry):cy + ry + 1, max(0, cx - rx):cx + rx + 1] = False
        # parts that ride along with the player (Ep2 racer, desktop 12-14: the steering arrows sit beside the car and
        # move with it; with the car in the left lane the right arrow stood in the middle lane, read as a wall at 0 px,
        # and the only way out looked shut): what stays at the same offset from the player while the player moves
        # across lanes is attached to it, not coming at it. Hazards travel along the road, so they never line up.
        if player_box is not None:
            ax_ = orient(self.approach)[0]
            pc = ((player_box[0] + player_box[2]) if ax_ == "x" else (player_box[1] + player_box[3])) / (2.0 * SCALE)
            ph = getattr(self, "_phist", None)
            if ph is None:
                ph = self._phist = collections.deque(maxlen=40)
            if not ph or t_ - ph[-1][0] >= 0.05:
                ph.append((t_, pc, raw))
            gap_c = max(2.0, 0.3 * (self.step or self.lane_gap() or 40.0) / SCALE)
            moved = [e for e in ph if abs(e[1] - pc) >= gap_c and t_ - e[0] <= 2.0]
            if len(moved) >= 3:
                acc = np.zeros(m.shape, np.float32)
                for _, pc0, m0 in moved:
                    acc += np.roll(m0, int(round(pc - pc0)), axis=1 if ax_ == "x" else 0)
                att = acc >= 0.8 * len(moved)
                if att.any():
                    self._attached = np.roll(att, 0)
            att_ = getattr(self, "_attached", None)
            if att_ is not None and getattr(self, "_att_pc", None) is not None:
                m = m & ~np.roll(att_, int(round(pc - self._att_pc)), axis=1 if ax_ == "x" else 0)
            if len(moved) >= 3 and att.any():
                self._att_pc = pc
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        if player_box is not None:
            # a hazard is an object, not speckle: blobs under a tenth of the player's area are dropped (live
            # 2026-11-26: lane-divider dashes and glow speckle in a learned shade blocked every lane)
            pa = max(1.0, (player_box[2] - player_box[0]) * (player_box[3] - player_box[1]) / SCALE ** 2)
            n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            keep = np.zeros(n, bool)
            # nor background: a "hazard" 8x the player's size is a lit area or the road itself
            keep[1:] = (st[1:, cv2.CC_STAT_AREA] >= 0.1 * pa) & (st[1:, cv2.CC_STAT_AREA] <= 8 * pa)
            m = keep[lab]
        else:
            m = m.astype(bool)
        return m, g, b

    def crash_lesson(self, pos, size, t_hit):
        """The colours that were on and in front of the player just before it crashed, and are rare in front of it
        otherwise, are hazards."""
        if not self.frames or pos is None:
            return []
        fr = [(t, f) for t, f in self.frames if t <= t_hit - 0.05] or [self.frames[0]]
        sm = fr[-1][1]
        bx = self.band_box(pos, size, ahead=1.2 * max(size), pad=0.4, through=True)
        x0, y0, x1, y1 = [max(0, int(v / SCALE)) for v in bx]
        # only what moved into the region counts (live 2026-11-26: the static glow of the screen around the crash
        # was learned as a hazard and the whole lane looked blocked): pixels whose colour differs from 0.3 s before,
        # over the last few frames before the hit (the hazard's colour shifts with the screen's lighting)
        # With a known hazard speed, only what moved WITH the course counts: the colour at a pixel equals the
        # colour one course-shift behind it 0.3 s earlier (live: a highlight band that follows the player into
        # its lane changed colour when the player changed lanes and was learned; the whole lane looked blocked)
        sp = float(np.median(self.speed)) if len(self.speed) >= 3 else None
        acc, n = np.zeros(512), 0
        course_v = None
        for t, f in fr[-1:-9:-1]:
            tb, base = min(self.frames, key=lambda r: abs(r[0] - (t - 0.3)))
            A, B = bins(f), bins(base)
            moved = A != B
            Ao, Bo = oriented(A, self.approach), oriented(B, self.approach)
            # the course shift is the one that explains most changed pixels (always measured here: a speed
            # read off a wrong hazard, 202 px/s live against ~450 real, made every lesson learn nothing)
            # (live: without it, a highlight band that follows the player was learned at the first crash and
            # the controller fled its own lane back and forth)
            if course_v is None:                          # once per crash, on the newest frame pair
                mv = Ao != Bo
                best = (0, 0)
                for k in range(2, min(Ao.shape[0] // 2, 80)):
                    hit = int((mv[k:] & (Ao[k:] == Bo[:-k]) & (Bo[:-k] != Bo[k:])).sum())
                    best = max(best, (hit, k))
                course_v = best[1] / max(t - tb, 1e-3) if best[0] > 0.2 * max(1, int(mv.sum())) else 0.0
                if course_v > 0:                          # the course speed (px/s) also feeds the reaction distance
                    self.speed.extend([course_v * SCALE] * 5)
                    self._t_spd = self.io.now()
            sh = int(round(course_v * (t - tb)))
            if sh < 2:
                continue                                  # no course motion found: nothing to learn from this frame
            if sh >= 2:
                withc = np.zeros(Ao.shape, bool)
                if sh < Ao.shape[0]:
                    # and there was structure that shifted (the base differs between the two places): in a uniform
                    # area (a lit band that flickers) a shifted copy matches by chance
                    withc[sh:] = (Ao[sh:] == Bo[:-sh]) & (Bo[:-sh] != Bo[sh:])
                moved &= unoriented(withc, self.approach)
            a = A[y0:y1, x0:x1]
            if a.size == 0:
                continue
            acc += np.bincount(a[moved[y0:y1, x0:x1]], minlength=512)
            n += a.size
        if n == 0:
            return []
        h = acc / float(n)
        # rare on the whole play area, common where it crashed (a hazard that passes often is still rare overall)
        whole = np.bincount(bins(sm).ravel(), minlength=512) / float(sm.shape[0] * sm.shape[1])
        mine = getattr(self, "_mine", set())
        new = [int(k) for k in np.nonzero((h >= 0.01) & (h > 2 * whole + 0.005))[0]
               if not self.goal[k] and not self.palette_dominant(k) and not self.hz[k]]
        for k in new:
            self.hz[k] = True
        # the same object in other lighting: the neighbouring shades of a learned colour (live 2026-11-26: the part of
        # a wall over the screen's glow was a lighter red in the next bin, and that lane looked clear), unless the
        # shade is common on screen (the background's own colours)
        grow = set()
        for k in new:
            b_, g_, r_ = k // 64, (k // 8) % 8, k % 8
            for db in (-1, 0, 1):
                for dg in (-1, 0, 1):
                    for dr in (-1, 0, 1):
                        bb, gg, rr = b_ + db, g_ + dg, r_ + dr
                        if 0 <= bb < 8 and 0 <= gg < 8 and 0 <= rr < 8:
                            j = bb * 64 + gg * 8 + rr
                            if not self.hz[j] and whole[j] < 0.003 and not self.goal[j] and not self.palette_dominant(j):
                                grow.add(j)
        for j in grow:
            self.hz[j] = True
        return new

    def band_box(self, pos, size, ahead, pad=0.3, through=False):
        """Full-res box straight ahead of the player (toward where hazards come from); through=True also covers
        the player itself (what hit it sits on it)."""
        w, h = size
        x, y = pos
        a = self.approach
        k = 1 if through else -1
        if a == "down":
            return [int(x - w * (0.5 + pad)), int(max(0, y - h / 2 - ahead)), int(x + w * (0.5 + pad)), int(y + k * h / 2)]
        if a == "up":
            return [int(x - w * (0.5 + pad)), int(y - k * h / 2), int(x + w * (0.5 + pad)), int(min(FIELD[3], y + h / 2 + ahead))]
        if a == "right":
            return [int(max(0, x - w / 2 - ahead)), int(y - h * (0.5 + pad)), int(x + k * w / 2), int(y + h * (0.5 + pad))]
        return [int(x - k * w / 2), int(y - h * (0.5 + pad)), int(min(FIELD[2], x + w / 2 + ahead)), int(y + h * (0.5 + pad))]

    # -------------------------------------------------- probe
    def wait_move(self, tr, before, timeout=0.8):
        t0 = self.io.now()
        moved, last, still = None, before, 0
        while self.io.now() - t0 < timeout:
            img = self.io.grab()
            c = tr.update(img)
            if c is None:
                continue
            if moved is None and np.hypot(c[0] - before[0], c[1] - before[1]) > max(4.0, 0.15 * min(tr.w, tr.h)):
                moved = self.io.now() - t0
            if moved is not None:
                still = still + 1 if np.hypot(c[0] - last[0], c[1] - last[1]) < 2.0 else 0
                if still >= 2:
                    return c, self.io.now() - t0
            last = c
        return (last if moved is not None else None), self.io.now() - t0

    def settle(self, tr, timeout=3.0, still_s=0.25):
        """After a press: follow the player until it has stood still for still_s (an intro animation or a move
        must be over). Returns its position, or None when it vanished (a crash) or never settled."""
        t0 = self.io.now()
        last, t_still, moved = tr.c, None, False
        self._t_first = None
        while self.io.now() - t0 < timeout:
            img = self.io.grab()
            c = tr.update(img)
            t = self.io.now()
            if c is None:
                t_still = None
                continue
            if np.hypot(c[0] - last[0], c[1] - last[1]) < 2.0:
                t_still = t_still or t
                if t - t_still >= (still_s if moved else max(still_s, 0.35)):
                    return c
            else:
                if not moved:
                    self._t_first = t
                moved, t_still = True, None
            last = c
        return None

    def probe(self, tr):
        """Learn the axis, the positions and the move time from the controls themselves: press, wait until the
        player stands still, measure where it ended. A press whose motion returned to the start (a start-up
        animation; live 2026-11-26: the first press drove the player up the screen and back for 2 s, and the old
        probe took that for the steering axis) or that did nothing counts as no move; two in a row end a direction."""
        moves = [c for c in self.controls if c.get("role") in ("minus", "plus")]
        if not moves:
            return False
        tr.update(self.io.grab())
        size = max(tr.w, tr.h)
        stops, disp, self.move_s, axis, durs, lats, lands = [], {}, 0.15, None, [], [], {}
        self.open_ends = set()
        for c in moves:                                   # each direction until it stops moving the player
            fails, went = 0, False
            for i in range(10):
                before = tr.c
                t_p = self.io.now()
                self.press(c)
                after = self.settle(tr)
                if after is None:                       # crashed / vanished: let it come back, go on
                    tr.update(self.io.grab())
                    # after it already moved this way, a crash is the end of the range (live: a press past the
                    # outer lane crashed the car, which restarted in the middle; the probe never saw an end)
                    if went:
                        break
                    self.settle(tr, timeout=4.0)          # wait until it is back and stands still; not a fail
                    continue
                d = (after[0] - before[0], after[1] - before[1])
                if np.hypot(*d) < max(6.0, 0.15 * size):
                    if self._t_first is not None:         # it moved and came back (an intro / animation)
                        continue
                    fails += 1
                    if fails >= 2:
                        break
                    continue
                if axis is None:
                    axis = "x" if abs(d[0]) >= abs(d[1]) else "y"
                # a press counts only when it reached a position not seen before (live / sim: a crash at the end
                # reset the player to the middle, and the next press 'moved' it back to a known position, so the
                # direction never ended)
                a_ = after[0] if axis == "x" else after[1]
                seen = any(abs(a_ - v) < 0.3 * (tr.w if axis == "x" else tr.h) for v in stops)
                if seen:
                    fails += 1
                else:
                    fails, went = 0, True
                along = d[0] if axis == "x" else d[1]
                disp.setdefault(id(c), []).append(along)
                lands.setdefault(id(c), []).append(after[0] if axis == "x" else after[1])
                stops.append(before[0] if axis == "x" else before[1])
                stops.append(after[0] if axis == "x" else after[1])
                durs.append(min(1.0, max(0.05, self.io.now() - (self._t_first or t_p) - 0.25)))
                if self._t_first is not None:
                    lats.append(self._t_first - t_p)
                if seen and fails >= 2:
                    break
            else:
                if axis is not None:
                    self.open_ends.add(id(c))
        if axis is None:
            self.log("  real-time: no control moved the player")
            return False
        self.move_s = float(np.median(durs)) if durs else 0.25
        # the delay from a press to the first motion (the game's input lag + capture), added to every reaction
        self.lag_s = float(min(0.6, np.median(lats))) if lats else 0.0
        for c in moves:                                   # the measured direction wins over the model's label
            d = disp.get(id(c))
            if d:
                c["role"] = "minus" if np.median(d) < 0 else "plus"
        self.open_ends = {c["role"] for c in moves if id(c) in self.open_ends}
        # hazards travel across the player's axis, towards the side the player sits on (a dodger waits near the edge
        # things come at). The model's up/down label loses to a player clearly off centre (Ep2 racer 12-14: "up" for
        # a car at 74 % of the height, so every check looked behind the car)
        span = FIELD[3] if axis == "x" else FIELD[2]
        mid = span / 2.0
        p_ = tr.c[1] if axis == "x" else tr.c[0]
        side = ("down" if p_ > mid else "up") if axis == "x" else ("right" if p_ > mid else "left")
        if orient(self.approach)[0] != axis or (abs(p_ - mid) > 0.15 * span and side != self.approach):
            if orient(self.approach)[0] == axis:
                self.log(f"  real-time: the player sits at {p_ / span:.0%} of the field: hazards travel {side}, "
                         f"not {self.approach}")
            self.approach = side
        pos = sorted(stops)
        merged = []
        for v in pos:
            if not merged or v - merged[-1][-1] > 0.3 * (tr.w if axis == "x" else tr.h):
                merged.append([v])
            else:
                merged[-1].append(v)
        self.lanes = [float(np.mean(m)) for m in merged]
        if len(self.lanes) > 7 or self.open_ends:          # a free axis moved in steps
            self.step = float(np.median(np.diff(self.lanes))) if len(self.lanes) > 1 else 40.0
            half = (tr.w if axis == "x" else tr.h) / 2.0
            lo, hi = (FIELD[0], FIELD[2]) if axis == "x" else (FIELD[1], FIELD[3])
            if "minus" in self.open_ends:
                self.lanes.insert(0, lo + half)
            if "plus" in self.open_ends:
                self.lanes.append(hi - half)
        self.axis = axis
        self.goto = None
        if not self.step and len(self.lanes) >= 3:
            self.setup_goto(tr, moves, disp, lands)
        self.log(f"  real-time probe: axis {axis}, {len(self.lanes)} positions "
                 f"{[round(v) for v in self.lanes][:9]}{' (free axis)' if self.step else ''}, move {self.move_s:.2f} s, "
                 f"input lag {getattr(self, 'lag_s', 0):.2f} s, "
                 f"hazards travel {self.approach}")
        return len(self.lanes) >= 2

    def setup_goto(self, tr, moves, disp, lands):
        """Controls that send the player to a fixed position instead of one step (live 2026-11-26: clicking at a
        lane's x sent the car to that lane; the right arrow from the left lane jumped two lanes and every
        correction overshot). Seen as a single press that moved more than one position. Each control then maps
        to the position it lands on; a position with no control gets a click point of its own at that position
        (vetted by the safety layer, then checked with one press)."""
        gap = self.lane_gap()
        near = lambda v: min(range(len(self.lanes)), key=lambda i: abs(self.lanes[i] - v))
        A = 0 if self.axis == "x" else 1
        if not any(abs(d) > 1.5 * gap for c in moves for d in disp.get(id(c), [])):
            # not seen yet (live: pressing past an end crashed the car and it restarted in the middle, so no press
            # ever started from an end): from an end, one press of the opposite control; one position = steps
            cmin, cplus = self.ctl("minus"), self.ctl("plus")
            if cmin is None or cplus is None:
                return
            cur = near(tr.c[A])
            if 0 < cur < len(self.lanes) - 1:
                self.press(cmin)
                if self.settle(tr) is None:
                    return
                cur = near(tr.c[A])
            if cur not in (0, len(self.lanes) - 1):
                return
            c = cplus if cur == 0 else cmin
            self.press(c)
            after = self.settle(tr)
            if after is None or abs(near(after[A]) - cur) < 2:
                return
            lands.setdefault(id(c), []).append(after[A])
        goto = {}
        for c in moves:
            # a click point that sits on a position is that position (live: a landing read while the car was
            # stopped by a wall mid-move mapped the right arrow to the middle lane)
            cp = c.get("x_ref" if self.axis == "x" else "y_ref")
            if cp is not None and abs(self.lanes[near(cp)] - cp) < 0.35 * gap:
                goto[near(cp)] = c
            elif lands.get(id(c)):
                goto[near(float(np.median(lands[id(c)])))] = c
        ref = moves[0]
        missing = [i for i in range(len(self.lanes)) if i not in goto]
        if missing and "x_ref" in ref and hasattr(self.io, "arm"):
            pts = {i: ((round(self.lanes[i]), ref["y_ref"]) if self.axis == "x" else (ref["x_ref"], round(self.lanes[i])))
                   for i in missing}
            ok = self.io.arm(list(pts.values()))
            for i, pt in pts.items():
                if tuple(pt) not in ok:
                    continue
                c = {"role": "goto", "x_ref": pt[0], "y_ref": pt[1]}
                for _ in range(2):                         # from an end that is not this position
                    if abs(tr.c[0 if self.axis == "x" else 1] - self.lanes[i]) > 0.5 * gap:
                        break
                    self.press(goto.get(0) or moves[0])
                    self.settle(tr)
                self.press(c)
                after = self.settle(tr)
                if after is not None and near(after[0] if self.axis == "x" else after[1]) == i:
                    goto[i] = c
        self.goto = goto
        self.log(f"  real-time: the controls send the player to a position (not one step): "
                 f"{ {round(self.lanes[i]): (c.get('x_ref'), c.get('y_ref')) for i, c in sorted(goto.items())} }")

    # -------------------------------------------------- clearance
    def clearance(self, m, u_center, v_front, half_w, v_back=None):
        """Distance (full px) from the player's front to the nearest hazard pixel in the band around u_center.
        v_back: also look beside the player (down to its back edge): a lane it would move into must be clear
        alongside it too (sim: it steered into a wall it was still passing); 0 when something is there."""
        om = oriented(m, self.approach)
        u0 = max(0, int((u_center - half_w) / SCALE))
        u1 = min(om.shape[1], int((u_center + half_w) / SCALE) + 1)
        vf = int(v_front / SCALE)
        vb = min(om.shape[0], int(np.ceil(v_back / SCALE)) + 1) if v_back is not None else vf
        if u1 <= u0 or vb <= 0:
            return float("inf")
        col = om[:vb, u0:u1].sum(axis=1)
        rows = np.nonzero(col >= 2)[0]
        return float("inf") if not len(rows) else max(0.0, float(vf - rows.max()) * SCALE)

    # -------------------------------------------------- tuning (model, in a thread)
    def maybe_tune(self, t):
        if self.tune_fn is None or self.tune_calls >= MAX_TUNE or self.tuning is not None:
            return
        recent = [e for e in self.events if e["type"] == "crash" and e["t"] > getattr(self, "t_tune", 0)]
        if len(recent) < TUNE_AFTER:
            return
        self.t_tune, self.tune_calls = t, self.tune_calls + 1
        crash_imgs = [e["img"] for e in recent[-2:] if e.get("img") is not None]
        stats = {"crashes": self.crashes, "params": self.p, "lanes": [round(v) for v in self.lanes],
                 "hazard_speed_px_s": round(float(np.median(self.speed)), 1) if self.speed else None,
                 "approach": self.approach, "crash_clearances_px": [e.get("clear") for e in recent][-6:],
                 "seconds": round(t - self.t0, 1)}

        def run():
            try:
                self._tuned = self.tune_fn(stats, crash_imgs)
            except Exception as e:  # noqa: BLE001
                self._tuned = {"error": str(e)[:200]}
        self.tuning = threading.Thread(target=run, daemon=True)
        self.tuning.start()

    def apply_tune(self, img):
        if self.tuning is None or self.tuning.is_alive():
            return False
        self.tuning, r = None, self._tuned or {}
        if r.get("error"):
            self.log(f"  real-time tuning failed: {r['error']}")
            return False
        ch = {k: r[k] for k in ("margin_px", "react_s", "lookahead_px", "latency_s", "cooldown_s")
              if isinstance(r.get(k), (int, float)) and r[k] >= 0}
        self.p.update(ch)
        if r.get("approach") in ("down", "up", "left", "right") and r["approach"] != self.approach and not self.lanes:
            self.approach = r["approach"]
        # the model's hazard boxes are not turned into colours: a box holds background too (live: the screen's
        # glow inside the boxes became a hazard and blocked the gap lane); colours come from the crash lessons,
        # which only take what moved with the course
        n = 0
        self.log(f"  real-time tuning {self.tune_calls}: {ch} + {n} hazard colours; notes: {str(r.get('notes', ''))[:160]}")
        # giving up only once the tuning calls are spent (live: the model gave up on its 2nd look at a wrong reading)
        return bool(r.get("give_up")) and self.tune_calls >= MAX_TUNE

    def palette_dominant(self, k):
        return getattr(self, "_dominant", None) is not None and self._dominant[k]

    # -------------------------------------------------- the loop
    def run(self, ref, moving=None, budget_s=BUDGET_S, amb=None):
        """ref: the frame the spec's boxes were drawn on; moving: the watch's colours of what moved; amb: where
        the screen changed during the idle watch (decor animation: live 2026-11-26, chasing lamps on the cabinet
        made the play area look busy, so a game waiting for an input was never seen standing still)."""
        self.amb = amb
        io = self.io
        self.t0 = io.now()
        self.learn_palette(ref, moving)
        self._mine = box_bins(ref, self.spec["player"], 0.08) if self.spec.get("player") else set()
        if self.template == "timing":
            return self.run_timing(ref, budget_s)
        pbox = self.spec.get("player")
        if not pbox:
            return {"solved": False, "why": "no player"}
        tr = Tracker(ref, pbox)
        self.tr = tr
        if not self.probe(tr):
            return {"solved": False, "why": "probe"}
        target = Tracker(ref, self.spec["target"]) if self.template == "track" and self.spec.get("target") else None
        banner0 = io.banner_crop(ref)
        last_c, lost_t, t_bn, t_log, prev_clear, prev_t = tr.c, None, 0.0, self.io.now(), None, None
        self.t_press = -1e9
        g_prev, t_moved, kick, t_crash, t_full = None, io.now(), 0, -1e9, -1e9
        t_back = -1e9                                     # since when the player is seen again after a crash
        while True:
            t = io.now()
            if t - self.t0 > budget_s:
                return {"solved": False, "why": "budget", "crashes": self.crashes}
            if MAX_FPS > 0:                                # diagnostic cap (TD_RT_MAX_FPS), off by default
                w_ = getattr(self, "_t_grab", 0.0) + 1.0 / MAX_FPS - io.now()
                if w_ > 0:
                    time.sleep(w_)
                self._t_grab = io.now()
                t = io.now()
            img = io.grab()
            sm_ = small(img)
            self.frames.append((t, sm_))
            if t - t_full >= 0.15:
                self.full.append((t, img))
                t_full = t
            g = cv2.cvtColor(sm_, cv2.COLOR_BGR2GRAY)
            dm = cv2.absdiff(g, g_prev) > 24 if g_prev is not None else None
            if dm is not None and self.amb is not None and self.amb.shape == dm.shape:
                dm &= ~self.amb
            if dm is None or dm.mean() >= MOVE_FRAC:
                t_moved = t
            g_prev = g
            # or nothing has come at the player yet (no course speed ever measured) and nothing was pressed for 6 s:
            # flicker or glow can keep the frame "moving" while the game waits (Ep2 racer 12-13: 170 s idle, 0 presses)
            # or nothing has come at the player for 6 s after it once did: after a crash the game can wait for an
            # input while a blinking prompt keeps the frame "moving" (Ep2 racer desktop 12-14: frozen 13 min after
            # crash 2, 11 presses, the speed estimate never sampled again)
            if self.speed and getattr(self, "_t_spd", None) is None:
                self._t_spd = t
            stale = bool(self.speed) and t - self._t_spd > 6.0
            idle = (not self.speed or stale) and t - self.t_press > 6.0 and t - self.t0 > 8.0
            if stale and not getattr(self, "_stale_shot", False) and getattr(self, "trace_dir", None):
                self._stale_shot = True                    # one look at what the screen shows when nothing comes
                try:
                    os.makedirs(self.trace_dir, exist_ok=True)
                    cv2.imwrite(os.path.join(self.trace_dir, f"stale_{int(t - self.t0)}s.jpg"), img)
                    self.log(f"  real-time: nothing has come at the player for 6 s (screen saved)")
                except Exception:  # noqa: BLE001
                    pass
            if (t - t_moved > 1.5 and t - self.t_press > 1.5) or idle:
                # the play area stands still (a game that waits for an input after a reset or before the start)
                kick += 1
                c_ = self.ctl("plus" if kick % 2 else "minus")
                if c_ is not None:
                    self.log(f"  real-time: the play area stands still: one input to (re)start it")
                    self.press(c_)
                    t_moved = t
            if t - t_bn >= 0.4:
                t_bn = t
                if io.banner_changed(banner0, img) and io.solved(img):
                    return {"solved": True, "crashes": self.crashes, "seconds": round(t - self.t0, 1)}
            if self.apply_tune(img):
                return {"solved": False, "why": "model gave up", "crashes": self.crashes}
            c = tr.update(img)
            size = (tr.w, tr.h)
            self.lost.append((t, c is None))
            if c is None and lost_t is None:
                lost_t = t
            recent = [l for tt, l in self.lost if t - tt <= 0.5]
            gone = sum(recent) >= 3 and sum(recent) >= 0.3 * len(recent)
            jumped = c is not None and np.hypot(c[0] - last_c[0], c[1] - last_c[1]) > 1.2 * max(size) \
                and t - self.t_press > 0.6
            if c is not None and lost_t is None and t_back < t_crash:
                t_back = t
            # one crash per disappearance (live: the respawn blackout of ~1.5 s was counted as two crashes)
            back = t_back > t_crash and t - t_back > 0.3
            if (gone or jumped) and t - t_crash > 1.0 and (back or t_crash < 0):
                # the player vanished (or blinks), or jumped back without an input: a crash / reset
                t_crash = t
                self.crashes += 1
                t_hit = lost_t if lost_t is not None else t
                lesson = self.crash_lesson(last_c, size, t_hit)
                pre = [f for tt, f in self.full if tt <= t_hit - 0.05]
                ev = {"type": "crash", "t": t, "clear": prev_clear, "img": pre[-1] if pre else None}
                self.events.append(ev)
                self.dump_crash(t_hit)
                self.log(f"  real-time: crash {self.crashes} at {round(t - self.t0, 1)} s "
                         f"({'vanished' if gone else 'jumped'}); learned {len(lesson)} hazard colours")
                self.ring.clear()
                if hasattr(self, "mhist"):
                    self.mhist.clear()
                prev_clear = None
                self._pend = self._goal_u = None
                self.maybe_tune(t)
            if c is None:
                continue
            if not any(l for tt, l in self.lost if t - tt <= 0.3):
                lost_t = None
            last_c = c
            pb = [c[0] - size[0] / 2, c[1] - size[1] / 2, c[0] + size[0] / 2, c[1] + size[1] / 2]
            m, g, b = self.masks(img, pb)
            band = self.band_box(c, size, ahead=1.5 * max(size))
            if band[2] > band[0] and band[3] > band[1]:
                bb = b[band[1] // SCALE:band[3] // SCALE, band[0] // SCALE:band[2] // SCALE]
                if bb.size:
                    # decay per time, not per frame (0.98 a frame at ~20 fps)
                    dk = 0.98 ** (20.0 * min(max(t - getattr(self, "_t_ahead", t - 0.05), 0.0), 0.5))
                    self._t_ahead = t
                    self.ahead_hist = dk * self.ahead_hist + np.bincount(bb.ravel(), minlength=512) / float(bb.size)
                    self.ahead_n = dk * self.ahead_n + 1
            u, v = uv(c, self.approach)
            ax = orient(self.approach)[0]
            half_along = (size[1] if ax == "x" else size[0]) / 2.0
            # the band checked for a lane is the player's own width plus a little: gaps in walls are often barely
            # wider than the player (live: car + 2 x 14 px margin was wider than the gap, no lane ever looked open);
            # the margin is kept in front (the reaction distance), not at the sides
            # 80 % of the sprite's width: hit boxes are smaller than sprites (live: a car sitting in a gap 15 px
            # wider than its sprite looked blocked by the gap's own edges and fled into the wall)
            half_w = 0.4 * (size[0] if ax == "x" else size[1])
            v_front = v - half_along
            cur_clear = self.clearance(m, u, v_front, half_w)
            # only while the player stays in its lane: across a lane change the clearance is another lane's, and
            # those jumps drove the estimate from 300 to 1042 px/s (Ep2 racer 12-13), which broke the motion filter
            same_lane = getattr(self, "_u_spd", None) is not None and abs(u - self._u_spd) < 0.5 * half_w
            if same_lane and prev_clear is not None and np.isfinite(cur_clear) and np.isfinite(prev_clear) \
                    and t > prev_t:
                dv = prev_clear - cur_clear
                if 0 < dv < 0.3 * (FIELD[3] - FIELD[1]):
                    self.speed.append(dv / (t - prev_t))
                    self._t_spd = t
            prev_clear, prev_t, self._u_spd = cur_clear, t, u
            if t - t_log >= 10:
                t_log = t
                self.log(f"  real-time {round(t - self.t0)} s: crashes {self.crashes}, presses {self.presses}, "
                         f"hazard speed {round(float(np.median(self.speed))) if self.speed else '?'} px/s, "
                         f"{self.io.fps():.0f} fps")
            if t - self.t_press < (self.p["step_wait_s"] or max(0.05, 0.6 * self.move_s)):
                continue
            self.half_along = half_along
            if self.goto and len(self.goto) < len(self.lanes) and t - getattr(self, "_t_arm", 0) > 2.0                     and hasattr(io, "arm"):
                # a position without a vetted click point (refused at setup, e.g. a wall crossed the dialog band
                # at that moment): try again now and then
                self._t_arm = t
                ref_c = next(iter(self.goto.values()))
                A = 0 if self.axis == "x" else 1
                for i in range(len(self.lanes)):
                    if i not in self.goto:
                        pt = [ref_c["x_ref"], ref_c["y_ref"]]
                        pt[A] = round(self.lanes[i])
                        if tuple(pt) in io.arm([tuple(pt)]):
                            self.goto[i] = {"role": "goto", "x_ref": pt[0], "y_ref": pt[1]}
                            self.log(f"  real-time: click point {tuple(pt)} vetted for position {round(self.lanes[i])}")
            gu = getattr(self, "_goal_u", None)
            pu = getattr(self, "_u_prev", u)
            self._u_prev = u
            # tracking jitter on a flickering screen is a few px per frame: a fixed 2 px called a parked car "moving"
            # and no press was ever sent (Ep2 racer 12-13: crashes with no press before the hit, lane choice right)
            moving = abs(u - pu) > max(2.0, 0.04 * (self.step or self.lane_gap()))
            if moving:
                self._t_moving = t
            # live 2026-11-26: a click sent while the car was still moving was ignored by the game; the next try
            # came only when the plan expired 0.5 s later. A press that started no motion within the input lag
            # + 0.2 s is retried at once; while the player moves, no new press
            gap_ = self.step or self.lane_gap()
            no_start = gu is not None and t - self.t_press > getattr(self, "lag_s", 0.0) + 0.2                 and abs(u - (getattr(self, "_u_press", None) if getattr(self, "_u_press", None) is not None else u)) < 0.15 * gap_
            # arrived = near the goal AND stood still for 0.1 s (live: a click while the car was still easing
            # into its lane was ignored)
            arrived = gu is not None and abs(u - gu) < 0.2 * gap_ and t - getattr(self, "_t_moving", -1e9) > 0.1
            # the move is over but it ended elsewhere (a press lost, or one that went further): plan from where the
            # player stands, not from the goal (Ep2 racer 12-13: it stood in lane 558 for 0.6 s while the controller
            # planned from goal 768, pressed nothing and hit the wall)
            landed = gu is not None and t - self.t_press > self.move_s + 0.15 \
                and t - getattr(self, "_t_moving", -1e9) > 0.15 and abs(u - gu) >= 0.2 * gap_
            if gu is not None and (arrived or landed or t - self.t_press > 2 * self.move_s + 0.4 or no_start):
                gu = self._goal_u = None
            if gu is None and t - getattr(self, "_t_moving", -1e9) <= 0.1:
                continue
            # a press in flight: plan from where it is going (live: a second press 0.12 s into a 0.2 s move
            # overshot the lane into the wall's edge)
            u_eff = gu if gu is not None else u
            want = self.choose(m, g, u_eff, v_front, half_w, target, img)
            if self.trace_dir is not None:
                self.trace.append((t, img, m, c, size, getattr(self, "_last_choice", None), want))
                ch_ = getattr(self, "_last_choice", None)
                self.dec_log.append((t, round(u), round(u_eff), [("inf" if not np.isfinite(x) else round(x)) for x in ch_[1]]
                                     if ch_ else None, None if want is None else round(want)))
            pend = getattr(self, "_pend", None)
            if pend is not None and t - pend[2] >= 2 * self.move_s + 0.1 and not self.goto and len(self.lanes) >= 3:
                self.learn_absolute(pend, u)
            if pend is not None and t - pend[2] >= 2 * self.move_s + 0.1:
                # the last press did not move the player: it stands at an end of its range. Only on a free axis:
                # positions measured by the probe are real (live 2026-11-26: presses lost during a respawn shrank
                # three lanes to the middle one and the car never steered again)
                if self.step and abs(u - pend[0]) < 2.0 and t - t_crash > 2.5:
                    lo_b, hi_b = getattr(self, "bounds", (-1e9, 1e9))
                    self.bounds = (max(lo_b, u), hi_b) if pend[1] == "minus" else (lo_b, min(hi_b, u))
                self._pend = None
            # a car parked short of its lane is not there: a quarter lane off still clips the gap's edge (Ep2 racer
            # 12-14: a two-lane jump stopped at 928 for lane 978, 50 px < 0.25 lane, never corrected, hit the wall)
            tol = 0.25 if moving else 0.12
            far = want is not None and abs(want - u_eff) > tol * (self.step or self.lane_gap())
            wi = None
            if far and self.goto:
                wi = min(range(len(self.lanes)), key=lambda i: abs(self.lanes[i] - want))
                if wi not in self.goto:                   # the nearest position a control reaches
                    wi = min(self.goto, key=lambda i: abs(self.lanes[i] - want))
                # only when that target brings the player closer to where it wants to be; else step there with
                # the relative controls (Ep2 racer 12-13: no goto target for the middle lane, the nearest one was
                # the lane it stood in, nothing was pressed for 0.6 s and it hit the wall)
                if abs(self.lanes[wi] - want) >= abs(u_eff - want) - 0.25 * self.lane_gap():
                    wi = None
            if wi is not None:
                if abs(self.lanes[wi] - u_eff) > tol * self.lane_gap() and self.press(self.goto[wi]):
                    self._pend = None
                    self._goal_u = self.lanes[wi]
            elif far:
                role = "minus" if want < u_eff else "plus"
                c_ = self.ctl(role)
                # judge the press still pending before this one replaces it: where it landed is the only evidence
                # that a 'step' control is really a position target (Ep2 racer 12-14: re-pressing within 0.6 s
                # wiped every pending press, the lane targets were never learned, 53 crashes)
                pp = getattr(self, "_pend", None)
                just = False
                if pp is not None and not self.goto and len(self.lanes) >= 3 and not moving:
                    self.learn_absolute(pp, u)
                    just = bool(self.goto)
                if just:
                    pass                                    # click the position next frame instead
                elif c_ is not None and self.press(c_):
                    self._pend = (u, role, t)
                    gap = self.step or self.lane_gap()
                    self._goal_u = u_eff + (-gap if role == "minus" else gap)

    def dump_crash(self, t_hit):
        """Write what the controller saw 0.6 / 0.3 / 0.1 s before a crash: the hazard mask (magenta), the positions
        with their clearance, the player box and the choice."""
        if self.trace_dir is None or not self.trace:
            return
        try:
            import os
            os.makedirs(self.trace_dir, exist_ok=True)
            tiles = []
            for back in (0.6, 0.3, 0.1):
                e = min(self.trace, key=lambda r: abs(r[0] - (t_hit - back)))
                t, img, m, c, size, ch, want = e
                o = img[0:FIELD[3]].copy()
                mm = cv2.resize(m.astype(np.uint8), (o.shape[1], o.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                o[mm] = (255, 0, 255)
                x0, y0 = int(c[0] - size[0] / 2), int(c[1] - size[1] / 2)
                cv2.rectangle(o, (x0, y0), (int(x0 + size[0]), int(y0 + size[1])), (0, 255, 0), 3)
                if ch:
                    for p, cl in zip(*ch):
                        q = int(p)
                        cv2.line(o, (q, 0), (q, o.shape[0]) if self.axis == "x" else (q, 0), (255, 255, 0), 1)
                        cv2.putText(o, f"{cl:.0f}" if np.isfinite(cl) else "inf", (q - 30, 40),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)
                cv2.putText(o, f"-{t_hit - t:.2f}s want {want and round(want)}", (20, o.shape[0] - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
                tiles.append(cv2.resize(o, (o.shape[1] // 2, o.shape[0] // 2)))
            for d in self.dec_log:
                if 0 <= t_hit - d[0] <= 1.0:
                    self.log(f"    dec -{t_hit - d[0]:.2f}s u {d[1]} plan {d[2]} clear {d[3]} want {d[4]}")
            pr = " ".join(f"{r[0] if r else '?'}{t_hit - tp:.2f}" for tp, r in self.press_log if t_hit - tp < 1.5)
            self.log(f"  real-time crash {self.crashes} presses before the hit (s): {pr or 'none'}; "
                     f"refused so far {getattr(self, 'refused', 0)}")
            cv2.imwrite(os.path.join(self.trace_dir, f"crash{self.crashes:02d}.jpg"), np.hstack(tiles),
                        [cv2.IMWRITE_JPEG_QUALITY, 70])
        except Exception as e:  # noqa: BLE001
            self.log(f"  real-time: crash dump failed: {e}")

    def learn_absolute(self, pend, u_end):
        """A 'step' control that is really a position target: one press moved two or more positions, or presses
        from different starts ended at the same position. Then click positions directly (Ep2 racer 12-13: the road
        arrows beside the car are lane targets; the 'left' click from the right lane sent the car two lanes, into the
        wall, again and again)."""
        if pend[1] not in ("minus", "plus"):
            return
        near = lambda v: min(range(len(self.lanes)), key=lambda i: abs(self.lanes[i] - v))
        i0, i1 = near(pend[0]), near(u_end)
        if i0 == i1:
            return
        lands = self.__dict__.setdefault("_lands", collections.defaultdict(list))
        lands[pend[1]].append((i0, i1))
        jump = any(abs(b - a) >= 2 for a, b in lands[pend[1]])
        same = len({b for a, b in lands[pend[1]]}) == 1 and len({a for a, b in lands[pend[1]]}) >= 2
        if not (jump or same):
            return
        c = self.ctl(pend[1])
        if c is None or "x_ref" not in c:
            return
        tgt = collections.Counter(b for a, b in lands[pend[1]]).most_common(1)[0][0]
        self.goto = {tgt: {"role": "goto", "x_ref": c["x_ref"], "y_ref": c["y_ref"]}}
        other = self.ctl("minus" if pend[1] == "plus" else "plus")
        if other is not None and "x_ref" in other and lands.get(other["role"]):
            t2 = collections.Counter(b for a, b in lands[other["role"]]).most_common(1)[0][0]
            if t2 != tgt:
                self.goto[t2] = {"role": "goto", "x_ref": other["x_ref"], "y_ref": other["y_ref"]}
        self._t_arm = 0.0                                  # vet click points for the other positions now
        self.log(f"  real-time: '{pend[1]}' is a position target (presses {lands[pend[1]]}): clicking positions "
                 f"{ {round(self.lanes[i]): (g['x_ref'], g['y_ref']) for i, g in self.goto.items()} }")

    def lane_gap(self):
        return float(np.median(np.diff(self.lanes))) if len(self.lanes) > 1 else 40.0

    def choose(self, m, g, u, v_front, half_w, target, img):
        lanes = self.lanes if not self.step else list(np.arange(self.lanes[0], self.lanes[-1] + 1, self.step))
        lo_b, hi_b = getattr(self, "bounds", (-1e9, 1e9))
        lanes = [p for p in lanes if lo_b - 1 <= p <= hi_b + 1] or lanes
        if target is not None:                            # track: the position nearest the target's
            tc = target.update(img)
            if tc is None:
                return None
            tu = uv(tc, self.approach)[0]
            return min(lanes, key=lambda p: abs(p - tu))
        # the newest samples count as much as the long median: a course that speeds up (Ep2 racer 12-14: 90 -> 457 ->
        # 740 px/s) left the 25-sample median far behind, so the car turned away 80 px before a wall it needed 230 px for
        sp = (max(float(np.median(self.speed)), float(np.median(list(self.speed)[-5:])))
              if len(self.speed) >= 3 else None)
        cur = min(range(len(lanes)), key=lambda i: abs(lanes[i] - u))
        vb = v_front + 2 * self.half_along + self.p["margin_px"]
        clear = [self.clearance(m, p, v_front, half_w, None if i == cur else vb) for i, p in enumerate(lanes)]
        self._last_choice = (lanes, clear)
        gclear = [self.clearance(g, p, v_front, half_w) if g is not None else float("inf") for p in lanes]

        def need(steps):
            if sp is None:
                return self.p["lookahead_px"]
            # each step after the first waits for the last one to settle (the arrival check wants 0.1 s standing
            # still) and pays the input lag again: counting only steps x move time left two lanes ~120 px too late
            # where frames are fast and the measured move short (desktop 55 fps: move 0.17 s, lag 0.03 s vs ssl12
            # 20 fps: 0.28 s, 0.08 s; same save, 3 crashes on ssl12, 52 on the desktop, every one a two-lane escape)
            lag = getattr(self, "lag_s", 0.0)
            return sp * (self.p["react_s"] + lag + steps * self.move_s + max(0, steps - 1) * (lag + 0.12)) \
                + self.p["margin_px"]
        # a lane with a wall coming is only "safe" while the way out is still open: staying until the last
        # reaction left the two-lane escape (through a middle lane blocked by the same wall) closed before the car
        # moved (Ep2 racer 12-14, desktop: 20 of 22 crashes, each the same wall). The way out = the nearest lane
        # with clearly more room; stay counts as safe only while there is time to reach it after one more check
        esc = [j for j in range(len(lanes)) if j != cur and clear[j] > clear[cur] + need(0)]
        esc_steps = min((abs(j - cur) for j in esc), default=None)
        cur_need = need(esc_steps + 1) if esc_steps is not None and np.isfinite(clear[cur]) else need(0)
        best, score = None, None
        for i, p in enumerate(lanes):
            lo, hi = sorted((cur, i))
            # the lanes passed on the way and the target; the current lane is being left (sim: counting it made
            # every escape look as bad as staying)
            path = clear[cur] if i == cur else min(clear[j] for j in range(lo, hi + 1) if j != cur)
            steps = hi - lo
            safe = path > (cur_need if i == cur else need(steps))
            # rank by the target's own clearance; the lanes crossed only have to be passable (sim: ranking by the
            # crossed lane's clearance tied every escape with staying behind the same wall)
            # clearance beyond 'enough' does not matter, fewer moves do (a free axis has many far positions)
            # clearance relative to what that move needs, capped: an absolute cap that grew with the moves let two
            # clear lanes tie in favour of the farther one (Ep2 racer 12-14: from the right lane it jumped two lanes left past a free middle lane, then could
            # not come back in time)
            cap_i = 1.5 * need(steps) + 1.0
            plenty = clear[i] >= cap_i and len(lanes) <= 4      # few fixed lanes: every lane with plenty of room
            s = (safe, gclear[i] < clear[i], plenty, -steps if plenty else min(clear[i], cap_i), -steps)
            if score is None or s > score:
                best, score, best_steps = p, s, steps
        # stay while there is still time to reach the best lane after this check (sim: leaving only when one move
        # was left in hand crashed whenever the gap was two lanes away)
        goal_here = np.isfinite(min(gclear)) and gclear[cur] < clear[cur]
        if best != lanes[cur] and clear[cur] > need(best_steps + 1) and not goal_here:
            return None
        return best

    def run_timing(self, img, budget_s):
        io = self.io
        img = img
        if not (self.spec.get("marker") and self.spec.get("zone")):
            return {"solved": False, "why": "timing without marker/zone"}
        tr = Tracker(img, self.spec["marker"])
        z = [float(v) for v in self.spec["zone"]]
        press = self.ctl("press") or (self.controls[0] if self.controls else None)
        if press is None:
            return {"solved": False, "why": "no control"}
        banner0 = io.banner_crop(img)
        hist = collections.deque(maxlen=6)
        t_bn, t_last = 0.0, -1e9
        while io.now() - self.t0 < budget_s:
            img = io.grab()
            t = io.now()
            if t - t_bn >= 0.4:
                t_bn = t
                if io.banner_changed(banner0, img) and io.solved(img):
                    return {"solved": True, "presses": self.presses, "seconds": round(t - self.t0, 1)}
            if self.apply_tune(img):
                return {"solved": False, "why": "model gave up"}
            c = tr.update(img, radius=400)
            if c is None:
                continue
            hist.append((t, c))
            if len(hist) < 3 or t - t_last < self.p["cooldown_s"]:
                continue
            (ta, a), (tb, b) = hist[0], hist[-1]
            vx, vy = (b[0] - a[0]) / max(tb - ta, 1e-3), (b[1] - a[1]) / max(tb - ta, 1e-3)
            px, py = c[0] + vx * self.p["latency_s"], c[1] + vy * self.p["latency_s"]
            # the inner half of the zone: a latency guess that is off by a frame or two still lands inside it
            mx_, my_ = (z[2] - z[0]) / 4.0, (z[3] - z[1]) / 4.0
            if z[0] + mx_ <= px <= z[2] - mx_ and z[1] + my_ <= py <= z[3] - my_ or \
                    (z[1] <= py <= z[3] and abs(vx) > 0 and z[0] + mx_ <= px <= z[2] - mx_) or \
                    (z[0] <= px <= z[2] and abs(vy) > 0 and z[1] + my_ <= py <= z[3] - my_):
                self.press(press)
                t_last = t
        return {"solved": False, "why": "budget", "presses": self.presses}


# ------------------------------------------------------------------------------------------------ live glue
class LiveIO:
    @staticmethod
    def banner_crop(img):
        x0, y0, x1, y1 = BANNER
        return img[y0:y1, x0:x1].astype(np.int16)

SETUP_PROMPT = (
    "This mini-game of a point-and-click game runs in REAL TIME: the images are the game{dt}, oldest first.{rules} "
    "A local controller will play it at frame rate; you only set it up. Coordinates: 0-1000 grid over the image "
    "(x right, y down). Templates: 'dodge' = an object the player steers (between lanes or along a line) to avoid "
    "things that come at it and/or catch good things; 'timing' = press a control when a moving marker is inside a "
    "target zone; 'track' = keep the player's object lined up with a moving target; 'other' = none of these. "
    "This is a point-and-click game. Prefer visible on-screen buttons, including arrow shapes. Give the centre of "
    "each button as x and y, without a key. Use keys (left/right/up/down/space) only if no buttons are visible. Roles: 'minus' moves the "
    "player left or up, 'plus' right or down, 'press' is the timing button. If nothing moves yet, the game may start on "
    "the first input. All boxes and points refer to the LAST image. JSON: {{\"template\": str, \"player\": [x0,y0,x1,y1] tight box on the object the player controls, "
    "\"controls\": [{{\"role\": str, \"x\": int, \"y\": int}} or {{\"role\": str, \"key\": str}}], \"approach\": "
    "\"down\"|\"up\"|\"left\"|\"right\" (the direction hazards travel on screen), \"hazard_boxes\": [[x0,y0,x1,y1]] "
    "(things to avoid visible now, may be empty), \"goal_boxes\": [...] (things to catch), \"marker\": box, \"zone\": "
    "box, \"target\": box, \"notes\": str (max 40 words)}}")

TUNE_PROMPT = (
    "You set up a local controller for a real-time mini-game{rules}. It crashed; the images are frames just before "
    "recent crashes. Its numbers: {stats}. Parameters: margin_px (extra width kept clear around the player), react_s "
    "(how early it reacts), lookahead_px (clearance wanted when the hazard speed is unknown), latency_s (timing "
    "prediction), cooldown_s (between timing presses). Look at what hit the player and change what would avoid it. "
    "Coordinates: 0-1000 grid over the FIRST image. JSON: {{\"margin_px\": num, \"react_s\": num, \"lookahead_px\": "
    "num, \"latency_s\": num, \"cooldown_s\": num, \"hazard_boxes\": [[x0,y0,x1,y1]] (tight boxes on the things that "
    "hit it, in the first image), \"give_up\": bool (only if this cannot be played by this controller), \"notes\": str}}")

SETUP_SCHEMA = {"type": "object", "required": ["template"], "properties": {"template": {"type": "string"}}}
TUNE_SCHEMA = {"type": "object", "properties": {"notes": {"type": "string"}}}


def to_ref_box(b, box=FIELD):
    from .llm import norm_to_ref
    try:
        x0, y0 = norm_to_ref(float(b[0]), float(b[1]), box)
        x1, y1 = norm_to_ref(float(b[2]), float(b[3]), box)
    except (TypeError, ValueError, IndexError):
        return None
    return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]


def spec_from_model(r):
    """The model's JSON -> a controller spec in reference pixels (bad boxes dropped)."""
    from .llm import norm_to_ref
    s = {"template": str(r.get("template", "other")).lower().strip(), "approach": r.get("approach") or "down",
         "notes": str(r.get("notes", ""))[:200]}
    for k in ("player", "marker", "zone", "target"):
        b = to_ref_box(r.get(k)) if isinstance(r.get(k), list) and len(r.get(k)) == 4 else None
        if b and b[2] - b[0] >= 6 and b[3] - b[1] >= 6:
            s[k] = b
    for k in ("hazard_boxes", "goal_boxes"):
        s[k] = [b for b in (to_ref_box(x) for x in (r.get(k) or []) if isinstance(x, list) and len(x) == 4) if b]
    ctrls = []
    for c in r.get("controls") or []:
        if not isinstance(c, dict):
            continue
        role = str(c.get("role", "")).lower()
        if c.get("key") and str(c["key"]).lower() in ("left", "right", "up", "down", "space"):
            ctrls.append({"role": role, "key": str(c["key"]).lower()})
        elif c.get("x") is not None and c.get("y") is not None:
            try:
                x, y = norm_to_ref(float(c["x"]), float(c["y"]), FIELD)
            except (TypeError, ValueError):
                continue
            ctrls.append({"role": role, "x_ref": x, "y_ref": y})
    s["controls"] = ctrls
    return s


