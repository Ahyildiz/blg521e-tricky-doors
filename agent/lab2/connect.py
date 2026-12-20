"""General solver for "turn the pieces until they connect" puzzles on a grid (pipes, wires, circuits).

The form says only what the board is:
  {"type": "connect", "area": [x0,y0,x1,y1], "cols": 9, "rows": 4,
   "source": {"cell": [0, 0], "side": "W"}, "sink": {"cell": [8, 1], "side": "E"}}

What the harness measures by itself, by pressing every cell:
  - which cells turn when pressed and how many different positions each has
  - for every position of every cell, which of its four sides carry a line (pipe, wire): a side is open
    when its edge looks like the middle of the cell and not like the cell's corners
  - the turning direction (the open sides of one position, rotated, give the next)
Then it searches for the cheapest set of presses that joins source to sink, presses, and checks the banner.

    python -m lab2.connect --ckpt night_pipes_ready --form lab2/forms/pipes.json --name pipes --block
    python -m lab2.connect --gym wires --seeds 5          (headless self-test)
"""
import argparse
import heapq
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .percept import Noise, banner_sig, banner_present
from .solve import Block

ROOT = Path(__file__).resolve().parent
SIDES = "NESW"
DX = {"N": (0, -1), "E": (1, 0), "S": (0, 1), "W": (-1, 0)}
OPP = {"N": "S", "S": "N", "E": "W", "W": "E"}


def lab(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)


class Connect:
    def __init__(self, env, form, noise, banner, log=print, progress=None):
        self.env, self.form, self.noise, self.banner = env, form, noise, banner
        self.log, self.progress = log, progress or (lambda *a: None)
        self.cols, self.rows = form["cols"], form["rows"]
        x0, y0, x1, y1 = form["area"]
        self.cw, self.ch = (x1 - x0) / self.cols, (y1 - y0) / self.rows
        self.x0, self.y0 = x0, y0
        self.n_moves, self.history, self.cur = 0, [], None
        self.pos = {}       # cell -> list of open-side sets, one per position, in pressing order
        self.at = {}        # cell -> index of the current position
        self.unsure = {}    # cell -> per position, sides that could not be read (covered by something)

    # ----- geometry -----
    def centre(self, c):
        return int(self.x0 + (c[0] + 0.5) * self.cw), int(self.y0 + (c[1] + 0.5) * self.ch)

    def crop(self, img, c):
        x, y = int(self.x0 + c[0] * self.cw), int(self.y0 + c[1] * self.ch)
        return img[y:y + int(self.ch), x:x + int(self.cw)]

    def press(self, c):
        x, y = self.centre(c)
        b = self.env.poke(x, y, before=self.cur)
        self.cur = b.settled
        self.n_moves += 1
        self.history.append(["poke", x, y])

    def solved(self):
        if banner_present(self.cur, self.banner):
            return False
        self.env.sleep(1.0)
        self.cur = self.env.settle()
        return not banner_present(self.cur, self.banner)

    # ----- measuring -----
    def same(self, a, b):
        d = cv2.absdiff(a, b).max(axis=2)
        return float((d > self.noise.thr).mean()) < 0.02

    def sides(self, tile):
        """Open sides of one cell picture: an edge that looks like the cell's middle, not like its corners."""
        h, w = tile.shape[:2]
        L = lab(cv2.GaussianBlur(tile, (0, 0), 2))
        px, py = max(3, int(0.10 * w)), max(3, int(0.10 * h))
        mid = L[h // 2 - py:h // 2 + py, w // 2 - px:w // 2 + px].reshape(-1, 3).mean(0)
        cs = [L[:py, :px], L[:py, -px:], L[-py:, :px], L[-py:, -px:]]
        corner = np.concatenate([c.reshape(-1, 3) for c in cs]).mean(0)
        edge = {"N": L[1:py, w // 2 - px:w // 2 + px], "S": L[-py:-1, w // 2 - px:w // 2 + px],
                "W": L[h // 2 - py:h // 2 + py, 1:px], "E": L[h // 2 - py:h // 2 + py, -px:-1]}
        out, unsure = set(), set()
        base = float(np.linalg.norm(mid - corner)) + 1e-6
        for s, patch in edge.items():
            e = patch.reshape(-1, 3).mean(0)
            dm, dc = float(np.linalg.norm(e - mid)), float(np.linalg.norm(e - corner))
            if min(dm, dc) > 0.6 * base:
                unsure.add(s)                       # looks like neither: something else lies over this edge
            elif dm < dc:
                out.add(s)
        return frozenset(out), frozenset(unsure)

    def probe(self):
        """Press every cell through all of its positions (the board ends as it started)."""
        self.cur = self.env.settle()
        cells = [(x, y) for y in range(self.rows) for x in range(self.cols)]
        for i, c in enumerate(cells):
            self.progress(i, len(cells), f"measuring cell {c}: which sides are open in each position")
            first = self.crop(self.cur, c).copy()
            shots = [first]
            for _ in range(4):
                self.press(c)
                if self.solved():
                    return True
                now = self.crop(self.cur, c).copy()
                if self.same(now, first):
                    break
                shots.append(now)
            if len(shots) == 5:                      # never came back: put it where it started as best we can
                shots = shots[:4]
            read = [self.sides(s) for s in shots]
            self.pos[c] = [r[0] for r in read]
            self.unsure[c] = [r[1] for r in read]
            self.at[c] = 0
        turning = sum(len(v) > 1 for v in self.pos.values())
        self.log(f"cells: {len(cells)}, of which {turning} turn when pressed")
        return False

    def repair(self):
        """The positions of one cell are rotations of each other. Find the shape and turning direction that
        agree best with all readable sides; that fills in sides covered by a neighbouring object and fixes
        single misreads."""
        rot = lambda sides, k: frozenset(SIDES[(SIDES.index(x) + k) % 4] for x in sides)
        fixed = 0
        for c, ps in self.pos.items():
            n = len(ps)
            if n < 2:
                continue
            un = self.unsure.get(c, [frozenset()] * n)
            best = None
            for turn in (1, -1):                     # clockwise or anticlockwise per press
                for k0 in range(n):
                    for extra in [frozenset()] + [frozenset([x]) for x in un[k0]]:
                        base = rot(ps[k0] | extra, -turn * k0)          # what position 0 would be
                        want = [rot(base, turn * k) for k in range(n)]
                        err = sum(len((a ^ b) - u) for a, b, u in zip(want, ps, un))
                        key = (err, -len(base) if len(base) <= 2 else len(base))
                        if best is None or key < best[0]:
                            best = (key, want)
            if best[1] != ps:
                fixed += 1
                self.pos[c] = best[1]
        if fixed:
            self.log(f"{fixed} cells had a covered or misread side, filled in from their other positions")

    # ----- solving -----
    def plan(self, budget_s=8.0):
        """Fewest presses that make a line from the source to the sink, each cell used once.
        Depth-first with branch and bound (a piece's shape prunes most turns), best route within the budget."""
        src, snk = self.form["source"], self.form["sink"]
        t_cell, t_side = tuple(snk["cell"]), snk["side"]
        best = [None, 1e9]
        t_end = time.time() + budget_s
        used, route = set(), []

        def go(c, entry, cost):
            if cost >= best[1] or time.time() > t_end:
                return
            ps, at = self.pos[c], self.at[c]
            used.add(c)
            opts = []
            for j in range(len(ps)):
                o = ps[(at + j) % len(ps)]
                if entry in o:
                    for ex in o - {entry}:
                        opts.append((j, ex))
            for j, ex in sorted(opts, key=lambda q: q[0]):
                if cost + j >= best[1]:
                    break
                route.append((c, j))
                if c == t_cell and ex == t_side:
                    best[0], best[1] = list(route), cost + j
                else:
                    n = (c[0] + DX[ex][0], c[1] + DX[ex][1])
                    if n in self.pos and n not in used:
                        go(n, OPP[ex], cost + j)
                route.pop()
            used.discard(c)

        go(tuple(src["cell"]), src["side"], 0)
        return None if best[0] is None else [(c, j) for c, j in best[0] if j]

    def run(self, max_seconds=900):
        t0 = time.time()
        T = {}
        t = time.time()
        done = self.probe()
        T["measure"] = time.time() - t
        out, plan = "solved" if done else "no_plan", None
        if not done:
            self.repair()
            t = time.time()
            plan = self.plan()
            T["plan"] = time.time() - t
            if plan is not None:
                self.log(f"plan: turn {len(plan)} cells, {sum(j for _, j in plan)} presses")
                t = time.time()
                out = "not_solved"
                n = sum(j for _, j in plan)
                i = 0
                for c, j in plan:
                    for _ in range(j):
                        i += 1
                        self.progress(i, n, f"turning cell {c}")
                        self.press(c)
                        self.at[c] = (self.at[c] + 1) % len(self.pos[c])
                        if self.solved():
                            out = "solved"
                            break
                    if out == "solved":
                        break
                T["act"] = time.time() - t
        return {"outcome": out, "moves": self.n_moves, "plan_cells": None if plan is None else len(plan),
                "seconds": round(time.time() - t0, 1), "timings_s": {k: round(v, 1) for k, v in T.items()},
                "history": self.history}

    def debug_image(self, path):
        im = self.cur.copy()
        for c, ps in self.pos.items():
            x, y = self.centre(c)
            for s in ps[self.at[c]]:
                cv2.line(im, (x, y), (int(x + DX[s][0] * self.cw * 0.42), int(y + DX[s][1] * self.ch * 0.42)), (0, 255, 0), 5)
            cv2.putText(im, str(len(ps)), (x - 8, y + 8), 0, 0.8, (0, 255, 255), 2)
        cv2.imwrite(str(path), im)


