"""Thin client for the private game lab (TrickyDoorsLab-mods, port 8792): engine state, hotspots, board, gestures.

All paths are relative to the repo: the lab is the sibling folder ../TrickyDoorsLab-mods of 'AI Course Project'
unless TD_LAB_ROOT says otherwise.

Safety (BRIEF: no hints, skips, coins or shop): every click goes through `_guard`, which refuses the HUD controls
that buy or reveal things (coin/shop corner, hint bulb, skip, menu). The engine counters hints_used / skips_used are
checked after every gesture by the agent (CommerceStop if they move).
"""
import json
import os
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]                  # ...\AI Course Project
LAB_ROOT = Path(os.environ.get("TD_LAB_ROOT", PROJECT.parent / "TrickyDoorsLab-mods")).resolve()

REF_W, REF_H = 1536, 1024
BACK_BUTTON = (1421, 974)          # round arrow, bottom right: pops one view (verified live 2026-12-08)
CARD_CENTER = (768, 410)           # pickup card (item name + picture); a click dismisses it
INV_SLOT_X0, INV_SLOT_W, INV_SLOTS, INV_Y = 450, 90, 7, 966

# Never clicked: coin counter / shop (top right), hint bulb + its coin price, menu button, and the puzzle skip
# button (>|) which sits in the hint area on puzzle screens. Inventory slots and the back arrow are allowed.
BLOCKED = {
    "coins_shop": (1360, 0, REF_W, 110),
    "hint_button": (1190, 880, 1385, REF_H),
    "menu_button": (80, 880, 235, REF_H),
}


class Blocked(RuntimeError):
    pass


class CommerceStop(BaseException):
    """Hints/skips/coins moved: stop the run at once (never caught by the agent's error handling)."""


def _blocked_zone(x, y):
    for name, (x0, y0, x1, y1) in BLOCKED.items():
        if x0 <= x <= x1 and y0 <= y <= y1:
            return name
    return None


class Lab:
    def __init__(self, root=LAB_ROOT):
        self.root = Path(root)
        if str(self.root) not in sys.path:
            sys.path.insert(0, str(self.root))
        from tdlab.env import call                      # noqa: E402  (lab package, standard library only)
        self._call = call
        self.n_calls = 0
        self.t_calls = 0.0
        self.gestures = 0

    # ------------------------------------------------------------------ raw
    def call(self, tool, args=None, timeout=30):
        from .ea_budget import seconds_left
        if tool != "up":  # A deadline must never strand a held gesture.
            seconds_left()
        t = time.perf_counter()
        try:
            return self._call(tool, args or {}, timeout=timeout)
        finally:
            self.n_calls += 1
            self.t_calls += time.perf_counter() - t

    # ------------------------------------------------------------------ engine reads
    def state(self):
        return self.call("state")

    def hotspots(self):
        """Active hotspots of the top view only (the list also holds inactive ones; --active-only is ignored)."""
        h = self.call("hotspots")
        return [x for x in h.get("hotspots", []) if x.get("active")], h

    def board(self):
        return self.call("board")

    def pick(self, x, y):
        return self.call("pick", {"x": float(x), "y": float(y)})

    def observe(self, settle=False):
        return self.call("observe", {"settle": settle})

    # ------------------------------------------------------------------ gestures (guarded)
    def _guard(self, x, y, allow=()):
        z = _blocked_zone(x, y)
        if z and z not in allow:
            raise Blocked(f"refused click at ({x:.0f},{y:.0f}): {z}")
        if not (0 <= x < REF_W and 0 <= y < REF_H):
            raise Blocked(f"click outside the viewport ({x},{y})")

    def click(self, x, y, hold=0.09):
        self._guard(x, y)
        self.gestures += 1
        return self.call("click", {"x": float(x), "y": float(y), "hold": hold})

    def drag(self, p0, p1, steps=14, step_s=0.03):
        for p in (p0, p1):
            self._guard(*p)
        pts = [[p0[0] + (p1[0] - p0[0]) * i / steps, p0[1] + (p1[1] - p0[1]) * i / steps] for i in range(steps + 1)]
        self.gestures += 1
        return self.call("path", {"points": pts, "hold": True, "step_s": step_s})

    def path(self, pts, step_s=0.03, hold=True):
        for p in pts:
            self._guard(*p)
        self.gestures += 1
        return self.call("path", {"points": [list(map(float, p)) for p in pts], "hold": hold, "step_s": step_s})

    def move(self, x, y):
        self._guard(x, y)
        return self.call("move", {"x": float(x), "y": float(y)})

    def back(self):
        self.gestures += 1
        return self.call("click", {"x": BACK_BUTTON[0], "y": BACK_BUTTON[1], "hold": 0.09})

    def slot_click(self, i):
        x = INV_SLOT_X0 + INV_SLOT_W * i + INV_SLOT_W // 2
        self.gestures += 1
        return self.call("click", {"x": x, "y": INV_Y, "hold": 0.09})

    # ------------------------------------------------------------------ game speed
    # Global time scale: the project's clock hook (vm/speed: td_speed.dll scales QueryPerformanceCounter,
    # GetTickCount(64), timeGetTime and Sleep inside the game process only; controller.exe injects it and sets the
    # factor through shared memory, 1..16). Every engine animation (tweens, popup zoom, cards, minigame moves) runs
    # factor x faster; engine logic is unchanged. A restore relaunches the game, so the factor is re-applied.
    speed_factor = float(os.environ.get("TD_SPEED", "1"))

    def speed(self, factor):
        import subprocess
        factor = max(0.1, min(16.0, float(factor)))
        # the lab's 'status' op OCRs the screen (no Tesseract on ssl12): take the pid of the one lab game process
        tl = subprocess.run(["tasklist", "/FI", "IMAGENAME eq TDLabGame.exe", "/FO", "CSV", "/NH"],
                            capture_output=True, text=True, timeout=30, creationflags=0x08000000).stdout
        pids = [int(line.split('","')[1]) for line in tl.splitlines() if line.startswith('"TDLabGame.exe"')]
        if len(pids) != 1:
            raise RuntimeError(f"speed: expected one TDLabGame.exe, found {pids}")
        b = PROJECT.parent / "speed"
        r = subprocess.run([str(b / "controller.exe"), str(pids[0]), f"{factor:.3f}", str(b / "td_speed2.dll")],
                           capture_output=True, text=True, timeout=60, creationflags=0x08000000)
        if r.returncode:
            raise RuntimeError(f"speed {factor} failed ({r.returncode}): {(r.stderr or r.stdout).strip()} "
                               "(the hook only injects from the interactive session: start runs via in_session.ps1)")
        self.speed_factor = factor
        return r.stdout.strip()

    def wait(self, s, floor=0.12):
        """Sleep for an in-game duration s (seconds at 1x), shortened by the current speed factor."""
        time.sleep(max(floor, s / self.speed_factor))

    # ------------------------------------------------------------------ lab control
    def restore(self, name):
        for attempt in range(3):            # a slow game start fails one restore; the lab cleans up, so try again
            try:
                r = self.call("restore", {"name": name}, timeout=240)
                break
            except RuntimeError as e:
                if attempt == 2 or "checksum" in str(e) or "Invalid checkpoint" in str(e):
                    raise
                time.sleep(5)
        if self.speed_factor > 1.0:
            r["speed"] = self.speed(self.speed_factor)
        return r

    def checkpoint(self, name, episode=None):
        a = {"name": name}
        if episode:
            a["episode"] = int(episode)
        return self.call("checkpoint", a, timeout=120)
