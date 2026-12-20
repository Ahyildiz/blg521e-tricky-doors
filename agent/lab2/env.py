"""Environment interface shared by the offline gym and the live game lab.

An Env gives frames and takes pointer input; nothing else. Every action returns a Burst:
frames taken while the button is held and at several times after release, then a settled frame.
"""
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

PARK = (768, 1010)
# off-limits for any solver: HUD menu, hint/skip, shop. The puzzle's own restart and "?" are allowed.
BLOCKED = [(0, 930, 480, 1024, "menu button"), (1042, 930, 1536, 1024, "hint/skip/reset-view buttons"),
           (1380, 0, 1536, 70, "shop corner")]
PUZZLE_RESTART = (535, 975)        # the puzzle banner's own "start over" button
HELP_BUTTON = (1003, 975)


def blocked(x, y):
    for x0, y0, x1, y1, why in BLOCKED:
        if x0 <= x < x1 and y0 <= y < y1:
            return why
    return None


def _quiet(a, b):
    d = cv2.absdiff(cv2.resize(a, (384, 256), interpolation=cv2.INTER_AREA), cv2.resize(b, (384, 256), interpolation=cv2.INTER_AREA))
    return int((d > 22).sum()) < 6


@dataclass
class Burst:
    before: np.ndarray
    held: np.ndarray            # frame while the button is down (None for instant clicks in the gym is not used)
    after: list                 # [(seconds_after_release, frame), ...]
    settled: np.ndarray
    secs: float = 0.0
    meta: dict = field(default_factory=dict)


class Env:
    actions = 0

    def shot(self): raise NotImplementedError
    def _down(self, x, y): raise NotImplementedError
    def _move(self, x, y): raise NotImplementedError
    def _up(self): raise NotImplementedError
    def _park(self): pass
    def sleep(self, s): time.sleep(s)
    def now(self): return time.perf_counter()
    def hard_reset(self): raise NotImplementedError

    def settle(self, max_s=3.0, quiet=2, gap=0.12):
        """Wait until consecutive frames stop differing; returns the settled frame."""
        prev = self.shot(); t0 = self.now(); q = 0
        while self.now() - t0 < max_s:
            self.sleep(gap)
            cur = self.shot()
            d = cv2.absdiff(cv2.resize(prev, (192, 128)), cv2.resize(cur, (192, 128)))
            q = q + 1 if float(d.mean()) < 0.6 and int((d > 40).sum()) < 12 else 0
            prev = cur
            if q >= quiet:
                break
        return prev

    def poke(self, x, y, hold=0.22, before=None):
        """Press, hold briefly (frame), release, then frames at ~0.08/0.25/0.5 s and a settled frame."""
        why = blocked(x, y)
        if why:
            raise PermissionError(why)
        t0 = self.now()
        before = self.shot() if before is None else before
        self._down(x, y)
        self.sleep(hold)
        held = self.shot()
        self._up()
        self._park()
        tr = self.now(); after = []
        for dt in (0.08, 0.25, 0.5):
            self.sleep(max(0.0, dt - (self.now() - tr)))
            after.append((round(self.now() - tr, 2), self.shot()))
        # nothing moved at any point: the last frame is the settled one (saves the settle wait)
        settled = after[-1][1] if all(_quiet(before, f) for f in [held] + [f for _, f in after]) else self.settle()
        self.actions += 1
        return Burst(before, held, after, settled, self.now() - t0, {"op": "poke", "p": (x, y)})

    def drag(self, x0, y0, x1, y1, steps=14, step_s=0.03, before=None):
        for x, y in ((x0, y0), (x1, y1)):
            why = blocked(x, y)
            if why:
                raise PermissionError(why)
        t0 = self.now()
        before = self.shot() if before is None else before
        self._down(x0, y0)
        self.sleep(0.12)
        held = None
        for i in range(1, steps + 1):
            self._move(x0 + (x1 - x0) * i // steps, y0 + (y1 - y0) * i // steps)
            self.sleep(step_s)
            if i == steps // 2:
                held = self.shot()
        self.sleep(0.08)
        self._up()
        self._park()
        tr = self.now(); after = []
        for dt in (0.08, 0.3):
            self.sleep(max(0.0, dt - (self.now() - tr)))
            after.append((round(self.now() - tr, 2), self.shot()))
        settled = self.settle()
        self.actions += 1
        return Burst(before, held, after, settled, self.now() - t0, {"op": "drag", "p": (x0, y0, x1, y1)})

    def puzzle_restart(self):
        """The puzzle's own start-over button (fast). Returns the settled frame."""
        self._down(*PUZZLE_RESTART); self.sleep(0.09); self._up(); self._park()
        self.sleep(0.6)
        self.actions += 1
        return self.settle()


class LiveEnv(Env):
    """The private game lab (TrickyDoorsLab service). One driver at a time."""

    def __init__(self, ckpt=None, nav=(), log=None):
        lab = Path(__file__).resolve().parents[2] / "TrickyDoorsLab"
        sys.path.insert(0, str(lab))
        from tdlab.env import call
        self.call, self.ckpt, self.nav = call, ckpt, list(nav)
        self.log = Path(log) if log else None

    def _l(self, msg):
        if self.log:
            with self.log.open("a", encoding="utf-8") as f:
                f.write(time.strftime("%H:%M:%S ") + msg + "\n")

    def shot(self):
        r = self.call("observe", {"settle": False, "fmt": "bmp"})
        img = cv2.imread(r["image_path"])
        if img is None:
            raise RuntimeError("no frame")
        return img

    def _down(self, x, y):
        self.call("move", {"x": int(x), "y": int(y)}); time.sleep(0.05)
        self.call("down", {}); self._l(f"down {int(x)},{int(y)}")

    def _move(self, x, y):
        self.call("move", {"x": int(x), "y": int(y)})

    def _up(self):
        self.call("up", {})

    def _park(self):
        self.call("move", {"x": PARK[0], "y": PARK[1]})

    def hard_reset(self):
        if not self.ckpt:
            raise RuntimeError("no checkpoint configured")
        try:
            self.call("restore", {"name": self.ckpt}, timeout=120)
        except Exception as e:
            if "did not reach gameplay" not in str(e):
                raise
        time.sleep(2.5)
        for x, y in self.nav:
            self.call("click", {"x": int(x), "y": int(y)}); time.sleep(2.5)
        self._park(); self._l(f"hard_reset {self.ckpt}")
        return self.settle()
