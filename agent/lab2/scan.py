"""Affordance scan: find what on the screen reacts to input, at game speed and without a model.

Candidates are object-like blobs plus a coarse grid. Each is poked (press-hold-release with a frame
burst); spots that react are then dragged in four directions. A reaction is:
  persistent - the settled screen differs from before;
  transient  - something moved or lit up during/just after the input but the screen went back
               (a blocked piece that shakes, a bar that lights up while held).
Nothing here knows any puzzle.
"""
import cv2
import numpy as np

from .env import blocked
from .percept import PLAY, diff, banner_present, patch_key


def candidates(img, grid=80, area=PLAY, max_n=400):
    x0, y0, x1, y1 = area
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    e = cv2.Canny(cv2.GaussianBlur(g, (5, 5), 0), 40, 110)
    e = cv2.morphologyEx(e, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cs, _ = cv2.findContours(e, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    pts = []
    for c in cs:
        a = cv2.contourArea(c)
        if 500 <= a <= 60000:
            m = cv2.moments(c)
            if m["m00"]:
                pts.append((a, int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"])))
    pts.sort(key=lambda p: -p[0])
    out = []

    def add(x, y, r):
        if not (x0 + 8 <= x < x1 - 8 and y0 + 8 <= y < y1 - 8) or blocked(x, y):
            return
        if all(abs(x - q[0]) > r or abs(y - q[1]) > r for q in out):
            out.append((x, y))

    for _, x, y in pts:
        add(x, y, 34)
    n_obj = len(out)
    for y in range(y0 + grid // 2, y1, grid):
        for x in range(x0 + grid // 2, x1, grid):
            add(x, y, 38)
    return out[:max_n], n_obj


def classify(b, noise):
    """Burst -> dict(kind, pers_px, trans_px, regs, t_regs)."""
    pers_px, regs = diff(b.before, b.settled, noise)
    # the pointer itself and the game's click effect are drawn at the pointer: a momentary change
    # that stays within a small box around where the pointer was is not a reaction of the puzzle
    p = b.meta.get("p", ())
    ptr = [(p[0], p[1])] if len(p) == 2 else [(p[0], p[1]), ((p[0] + p[2]) // 2, (p[1] + p[3]) // 2), (p[2], p[3])]
    def at_pointer(r):
        # the game draws its pointer sprite down-right of the hot spot (about 50 x 60 px)
        return any(q[0] - 24 <= r[0] and r[2] <= q[0] + 72 and q[1] - 24 <= r[1] and r[3] <= q[1] + 80 for q in ptr)
    trans_px, t_regs = 0, []
    for f in ([b.held] if b.held is not None else []) + [f for _, f in b.after]:
        px, rg = diff(b.before, f, noise)
        rg = [r for r in rg if not at_pointer(r)]
        px = sum(r[4] for r in rg)
        if px > trans_px:
            trans_px, t_regs = px, rg
    kind = "persistent" if pers_px else ("transient" if trans_px else "none")
    return {"kind": kind, "pers_px": pers_px, "trans_px": trans_px, "regs": regs, "t_regs": t_regs}


def _sig(regs):
    return tuple(sorted((r[0] // 24, r[1] // 24, r[2] // 24, r[3] // 24) for r in regs[:4]))


def scan(env, noise, banner, grid=80, drag_len=150, max_pokes=400, log=print, progress=None, do_drags=True):
    """Returns dict(actions=[...], spots=[...], solved=bool, frame=settled).
    An action is ("poke", x, y) or ("drag", x0, y0, x1, y1)."""
    cur = env.settle()
    cand, n_obj = candidates(cur, grid)
    cand = cand[:max_pokes]
    log(f"scan: {len(cand)} candidate points ({n_obj} object-like, rest grid)")
    spots, actions, seen_sig = [], [], {}
    total = len(cand)
    for i, (x, y) in enumerate(cand):
        key = patch_key(cur, x, y)
        b = env.poke(x, y, before=cur)
        c = classify(b, noise)
        cur = b.settled
        c.update(p=(x, y), patch=key)
        spots.append(c)
        if progress:
            progress(i + 1, total, f"poke {x},{y}: {c['kind']}")
        if not banner_present(cur, banner):
            return {"actions": actions + [("poke", x, y)], "spots": spots, "solved": True, "frame": cur}
        if c["kind"] != "none":
            s = (c["kind"], _sig(c["regs"] or c["t_regs"]))
            near = [q for q in seen_sig.get(s, []) if abs(q[0] - x) < 46 and abs(q[1] - y) < 46]
            # the same thing lighting up or shaking from many press points is one object: two points are enough
            if c["kind"] == "transient" and len(seen_sig.get(s, [])) >= 2:
                near = [1]
            if not near:
                seen_sig.setdefault(s, []).append((x, y))
                actions.append(("poke", x, y))
    reacted = [s for s in spots if s["kind"] != "none"]
    log(f"scan: {len(reacted)} of {len(spots)} points reacted to a press "
        f"({sum(1 for s in reacted if s['kind'] == 'persistent')} persistent, "
        f"{sum(1 for s in reacted if s['kind'] == 'transient')} transient) -> {len(actions)} press actions")
    if do_drags:
        # drag every spot that reacted in any way, and every object-like candidate, in four directions
        dpts = []
        for p in [(a[1], a[2]) for a in actions] + cand[:n_obj]:
            if all(abs(p[0] - q[0]) > 40 or abs(p[1] - q[1]) > 40 for q in dpts):
                dpts.append(p)
        total = len(dpts) * 4; k = 0; dsig = {}
        for (x, y) in dpts:
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                k += 1
                x1, y1 = x + dx * drag_len, y + dy * drag_len
                if not (PLAY[0] <= x1 < PLAY[2] and PLAY[1] <= y1 < PLAY[3]) or blocked(x1, y1):
                    continue
                b = env.drag(x, y, x1, y1, before=cur)
                c = classify(b, noise)
                cur = b.settled
                c.update(p=(x, y, x1, y1), patch=patch_key(b.before, x, y), drag=True)
                spots.append(c)
                if progress:
                    progress(k, total, f"drag {x},{y}->{x1},{y1}: {c['kind']}")
                if not banner_present(cur, banner):
                    return {"actions": actions + [("drag", x, y, x1, y1)], "spots": spots, "solved": True, "frame": cur}
                if c["kind"] != "none":
                    # a drag that only does what a press at the same spot does adds nothing
                    s = (c["kind"], _sig(c["regs"] or c["t_regs"]), dx, dy)
                    press_like = any(sp["p"] == (x, y) and sp["kind"] == c["kind"] == "persistent"
                                     and _sig(sp["regs"]) == _sig(c["regs"]) for sp in spots if not sp.get("drag"))
                    near = [q for q in dsig.get(s, []) if abs(q[0] - x) < 46 and abs(q[1] - y) < 46]
                    if c["kind"] == "transient" and len(dsig.get(s, [])) >= 2:
                        near = [1]
                    if not near and not press_like:
                        dsig.setdefault(s, []).append((x, y))
                        actions.append(("drag", x, y, x1, y1))
        nd = sum(1 for a in actions if a[0] == "drag")
        log(f"scan: {len(dpts)} spots dragged in 4 directions -> {nd} drag actions")
    return {"actions": actions, "spots": spots, "solved": False, "frame": cur}
