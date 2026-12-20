"""Generic pixel perception for puzzle views. No puzzle-specific logic.

- Noise: calibrated from idle frames (pixels that change by themselves are masked out).
- diff(a, b): changed regions between two frames, above the calibrated noise.
- Burst: frames taken DURING and after an action, so transient reactions (a blocked piece
  that shakes, a highlight while held) are seen, not only the settled result.
- States: a settled frame is matched against stored exemplars (same state = no region differs).
- Banner: the puzzle's bottom banner as it looked at the start; "solved" = the banner is gone.
"""
import cv2
import numpy as np

W, H = 1536, 1024
PLAY = (0, 75, 1536, 925)          # x0, y0, x1, y1: everything between the top HUD row and the bottom bar
BANNER = (585, 945, 955, 1015)     # where a puzzle view shows its banner text
S = 2                              # states and diffs are compared at 1/S resolution
OPEN = np.ones((3, 3), np.uint8)   # removes specks smaller than ~6 screen pixels


def small(img):
    """Half-size colour copy. Colour matters: two tiles can differ in hue and not in brightness."""
    return cv2.resize(img, (W // S, H // S), interpolation=cv2.INTER_AREA)


def cdiff(a, b):
    """Per-pixel difference of two small colour frames: the largest channel difference."""
    return cv2.absdiff(a, b).max(axis=2)


class Noise:
    """Per-pixel idle variation. thr is the grey-level difference that counts as a real change."""

    def __init__(self, frames):
        st = np.stack([small(f).astype(np.int16) for f in frames])
        spread = (st.max(0) - st.min(0)).max(axis=2)
        # idle frames are static except for small drifting specks (dust motes); those are removed by
        # the 3x3 opening in diff(), so the threshold follows the static noise, not the specks
        self.level = float(np.percentile(spread, 99))
        self.thr = max(20.0, 3.0 * self.level + 6)
        m = (spread > self.thr).astype(np.uint8)                # larger things that move by themselves
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, OPEN)
        self.mask = cv2.dilate(m, np.ones((7, 7), np.uint8))
        x0, y0, x1, y1 = (v // S for v in PLAY)
        self.roi = np.zeros_like(self.mask)
        self.roi[y0:y1, x0:x1] = 1
        self.roi[self.mask > 0] = 0

    def info(self):
        return {"level": round(self.level, 1), "thr": round(self.thr, 1),
                "masked_px": int(self.mask.sum()) * S * S}


def diff(a, b, noise, min_px=40):
    """Changed regions between frames a and b (full-size BGR). Returns (total_px, [(x0,y0,x1,y1,px), ...])
    in screen pixels, biggest first. min_px is in screen pixels."""
    d = cdiff(small(a), small(b))
    m = ((d > noise.thr) & (noise.roi > 0)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, OPEN)
    if not m.any():
        return 0, []
    m2 = cv2.dilate(m, np.ones((9, 9), np.uint8))               # join the parts of one object
    n, lab, st, _ = cv2.connectedComponentsWithStats(m2)
    regs = []
    for i in range(1, n):
        px = int(m[lab == i].sum()) * S * S
        if px >= min_px:
            x, y, w, h = (int(v) * S for v in st[i][:4])
            regs.append((x, y, x + w, y + h, px))
    regs.sort(key=lambda r: -r[4])
    return sum(r[4] for r in regs), regs


def banner_sig(img):
    x0, y0, x1, y1 = BANNER
    g = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    return g


def banner_present(img, sig):
    """True while the puzzle banner looks like it did at the start (normalised correlation)."""
    g = banner_sig(img)
    a, b = g - g.mean(), sig - sig.mean()
    den = float(np.sqrt((a * a).sum() * (b * b).sum())) + 1e-6
    return float((a * b).sum()) / den > 0.6


class Cells:
    """Factored states. A cell is a screen region that has been seen to change; a state is the tuple
    of each cell's appearance class. Factoring lets the explorer predict what an action will do in a
    state it has not tried it in (see explore.py). Cells that overlap are merged, so in the worst
    case there is one big cell and a state is simply 'this exact screen'."""

    def __init__(self, noise, tol_px=40):
        self.noise, self.tol = noise, max(4, tol_px // (S * S))
        self.boxes, self.ex = [], []
        self.frames, self.vecs, self.index, self.alias = [], [], {}, []
        self.version = 0

    def _cls(self, k, sm):
        x0, y0, x1, y1 = self.boxes[k]
        crop, roi = sm[y0:y1, x0:x1], self.noise.roi[y0:y1, x0:x1]
        for i, e in enumerate(self.ex[k]):
            m = ((cdiff(crop, e) > self.noise.thr) & (roi > 0)).astype(np.uint8)
            if int(m.sum()) < self.tol:
                return i
            if int(cv2.morphologyEx(m, cv2.MORPH_OPEN, OPEN).sum()) < self.tol:
                return i
        self.ex[k].append(crop.copy())
        return len(self.ex[k]) - 1

    def vec(self, sm):
        return tuple(self._cls(k, sm) for k in range(len(self.boxes)))

    def add_regions(self, regs):
        """regs in screen pixels. Returns True when the cell layout changed (all states re-derived)."""
        changed = False
        for r in regs:
            b = [max(0, r[0] // S - 2), max(0, r[1] // S - 2), min(W // S, r[2] // S + 3), min(H // S, r[3] // S + 3)]
            if any(q[0] <= b[0] and q[1] <= b[1] and q[2] >= b[2] and q[3] >= b[3] for q in self.boxes):
                continue
            while True:
                hit = [q for q in self.boxes if not (q[2] <= b[0] or b[2] <= q[0] or q[3] <= b[1] or b[3] <= q[1])]
                if not hit:
                    break
                for q in hit:
                    b = [min(b[0], q[0]), min(b[1], q[1]), max(b[2], q[2]), max(b[3], q[3])]
                    self.boxes.remove(q)
            self.boxes.append(b)
            changed = True
        if changed:
            self.boxes.sort()
            self.ex = [[] for _ in self.boxes]
            self.version += 1
            self.vecs, self.index, self.alias = [], {}, []
            for i, png in enumerate(self.frames):
                v = self.vec(cv2.imdecode(png, 1))
                self.vecs.append(v)
                self.alias.append(self.index.setdefault(v, i))
        return changed

    def identify(self, img):
        sm = small(img)
        v = self.vec(sm)
        if v in self.index:
            return self.index[v]
        self.frames.append(cv2.imencode(".png", sm)[1])
        self.vecs.append(v)
        self.index[v] = len(self.vecs) - 1
        self.alias.append(len(self.vecs) - 1)
        return len(self.vecs) - 1

    def frame(self, s):
        return cv2.imdecode(self.frames[s], 1)

    def screen_boxes(self):
        return [[v * S for v in b] for b in self.boxes]


def patch_key(img, x, y, r=14, n=4, q=24):
    """Coarse look of the spot under a point: used to remember which kinds of spots never react."""
    x0, y0 = max(0, x - r), max(0, y - r)
    p = img[y0:y + r, x0:x + r]
    p = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY) if p.ndim == 3 else p
    p = cv2.resize(p, (n, n), interpolation=cv2.INTER_AREA)
    return bytes((p // q).astype(np.uint8).ravel())
