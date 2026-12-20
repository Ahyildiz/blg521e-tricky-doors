"""Real-time boards for the engine-state agent (2026-12-13).

Bridge from harness_ea to the general real-time controller in realtime.py (dodge / timing / track templates; one
model call sets it up, a local loop plays at frame rate, crashes teach hazard colours, a few model calls tune it).
Nothing here knows a game: a board counts as real time when its play area keeps changing with no input (or keeps
changing after one input), measured on the screen. Frames come from the lab's in-process capture (tdlab.direct,
~60 fps, no files), input goes through the lab's guarded click / key path, and the engine judges the win (board
left, used count up, or the native solved flag).
"""
import os
import time

import cv2
import numpy as np

from . import realtime as RT
from .ea_puzzle import solver, Puzzles
from .ea_budget import seconds_left
from .ea_lab import Blocked, _blocked_zone


class BoardDone(Exception):
    """The engine says the board finished while the controller was playing."""


class EAIO:
    def __init__(self, ag, view, used0):
        from tdlab.direct import DirectGame             # lab package (ea_lab puts it on sys.path)
        self.ag, self.view, self.used0 = ag, view, used0
        self.d = DirectGame()
        self.seq, self.last = None, None
        self.n, self.t_fps = 0, time.perf_counter()
        self.done = False
        self.stop = False
        import threading

        def poll():
            while not self.stop and not self.done:
                time.sleep(1.0)
                if not self.stop and self.engine_done():
                    self.done = True
        threading.Thread(target=poll, daemon=True).start()

    def engine_done(self):
        try:
            st = self.ag.lab.state()
            v = (st["scene"].get("view_stack") or [st["scene"].get("active_name")])[0]
            if v != self.view or int(st["episode"].get("used_predmets", 0)) > self.used0:
                return True
            return Puzzles.engine_solved(self.ag)
        except Exception:  # noqa: BLE001
            return False

    def grab(self):
        seconds_left()
        img, self.seq = self.d.grab(newer_than=self.seq, timeout=.05)
        if self.done:                                   # engine poll thread: a win needs no banner change
            raise BoardDone()
        self.n += 1
        self.last = img
        return img

    def fps(self):
        t = time.perf_counter()
        f = self.n / max(t - self.t_fps, 1e-3)
        self.n, self.t_fps = 0, t
        return f

    def act(self, ctrl):
        seconds_left()
        if ctrl.get("key"):
            self.d.key(ctrl["key"])
            return
        x, y = ctrl["x_ref"], ctrl["y_ref"]
        try:
            self.ag.lab._guard(x, y)
        except Blocked as e:
            raise RT.Refused(str(e))
        self.d.click(int(x), int(y))

    def now(self):
        return time.perf_counter()

    def arm(self, pts):
        return {tuple(int(v) for v in p) for p in pts
                if not _blocked_zone(*p) and 0 <= p[0] < 1536 and 0 <= p[1] < 1024}

    def sleep(self, s):
        time.sleep(s)

    banner_crop = staticmethod(RT.LiveIO.banner_crop)

    def banner_changed(self, b0, img):
        return float(abs(self.banner_crop(img) - b0).mean()) > 25

    def solved(self, img):
        return self.engine_done()

    def close(self):
        self.stop = True
        try:
            self.d.close()
        except Exception:  # noqa: BLE001
            pass


class _LLM:
    """realtime.py's llm.json(prompt, schema, images, max_tokens, tag) on the EA vision model."""

    def __init__(self, vlm):
        self.vlm = vlm

    def json(self, prompt, schema, images=(), max_tokens=800, tag=""):
        r = self.vlm.ask(prompt, list(images), max_tokens=max_tokens, tag=tag, width=1280)
        return {k: v for k, v in r.items() if not k.startswith("_")}


@solver("*")
def native_realtime(ag, o, ms):
    """Runs once per board visit: an idle watch (1.4 s) decides; still boards cost only that."""
    view = o.view
    if ms.get("_rt") in ("still", "rt") and ms.get("_rt_epoch") == ag.epoch:
        return o                                        # one watch / one play per epoch
    try:
        io = EAIO(ag, view, o.used)
    except Exception as e:  # noqa: BLE001
        ag.say(f"  real-time: no direct capture ({e!r:.120})")
        ms["_rt"] = "still"
        ms["_rt_epoch"] = ag.epoch
        return o
    try:
        try:
            ag.lab.move(*RT_PARK)
        except Exception:  # noqa: BLE001
            pass
        w = RT.watch(io, RT.DETECT_S)
        if not w["realtime"]:
            # a game that starts on the first input: nothing to press blindly here, so look only once more after
            # the other solvers had their go (the wander loop may click it into motion)
            ms["_rt"], ms["_rt_epoch"] = "still", ag.epoch
            ms["rt_watch"] = f"active {w['active']:.0%} span {w['span']:.0%}"
            return o
        ag.say(f"  real-time board: moving {w['active']:.0%} of the time over {w['span']:.0%} of the play area, "
               f"{w['fps']} fps")
        ag.emit("motion_detected", view=view, active=float(w["active"]), span=float(w["span"]))
        ms["_rt"], ms["_rt_epoch"] = "rt", ag.epoch
        return _play(ag, o, ms, io, w)
    except BoardDone:
        ag.say("  real-time: the engine says the board is done")
        return ag.settle(max_s=3.0)
    finally:
        io.close()


RT_PARK = (760, 120)
# real-time boards run with the game clock slowed (2026-12-14, user: "slow down the game in real time puzzles"):
# hazards come at half speed, the controller measures its own move times and lags at this speed. TD_RT_SPEED=1 = off
RT_SPEED = float(os.environ.get("TD_RT_SPEED", "0.5") or 0.5)


def _play(ag, o, ms, io, w):
    view = o.view
    lab = ag.lab
    cm = ag.clue_memory()
    if not cm:
        ag.say("  real-time: no vision model")
        return o
    llm = _LLM(cm.vlm)
    f0 = getattr(lab, "speed_factor", 1.0) or 1.0
    slowed = False
    rs = RT_SPEED
    if abs(f0 - rs) > 1e-3:
        try:
            lab.speed(rs)
            slowed = True
            ag.say(f"  real-time: game speed {f0:g}x -> {rs:g}x")
        except Exception as e:  # noqa: BLE001
            ag.say(f"  real-time: could not set {rs:g}x: {e!r:.120}")
            if f0 > 1.0:
                try:
                    lab.speed(1.0); slowed = True; rs = 1.0
                    ag.say(f"  real-time: game speed {f0:g}x -> 1x")
                except Exception as e2:  # noqa: BLE001
                    ag.say(f"  real-time: could not set 1x: {e2!r:.120}")
    rules = ms.get("help", "")
    t0 = time.perf_counter()
    res, ctl = {"solved": False, "why": "setup"}, None
    try:
        frames = w["frames"][-3:] or [io.grab()]
        try:
            r = llm.json(RT.SETUP_PROMPT.format(dt=f" over {w.get('dt', 0):.1f} s" if w.get("dt") else "",
                                                rules=f" The game's rules text: \"{rules}\"." if rules else ""),
                         RT.SETUP_SCHEMA, images=[f[0:905] for f in frames], max_tokens=3000, tag="rt_setup")
        except Exception as e:  # noqa: BLE001
            ag.say(f"  real-time setup call failed: {e!r:.160}")
            return o
        spec = RT.spec_from_model(r)
        # the direction things travel is measured, not taken from the model (Ep2 racer 12-13 22:26: the model said
        # "up" for a road that scrolls down; every lane check then looked behind the car)
        try:
            fr = [f for f in w["frames"][-4:] if f is not None]
            if len(fr) >= 2 and spec.get("approach") in ("up", "down", "left", "right"):
                x0, y0, x1, y1 = RT.FIELD
                g = [cv2.cvtColor(f[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32) for f in fr]
                ch = np.max([np.abs(b_ - a_) for a_, b_ in zip(g, g[1:])], axis=0) > 20   # what moves (not the frame)
                ys, xs = np.nonzero(ch)
                if len(xs) > 500:
                    bx0, bx1 = np.percentile(xs, [2, 98]).astype(int)
                    by0, by1 = np.percentile(ys, [2, 98]).astype(int)
                    if bx1 - bx0 > 64 and by1 - by0 > 64:
                        g = [x_[by0:by1, bx0:bx1].copy() for x_ in g]
                sh = [cv2.phaseCorrelate(a_, b_) for a_, b_ in zip(g, g[1:])]
                dx = float(np.median([p_[0][0] for p_ in sh]))
                dy = float(np.median([p_[0][1] for p_ in sh]))
                resp = float(np.median([p_[1] for p_ in sh]))
                meas = None
                if resp > 0.05 and max(abs(dx), abs(dy)) > 2.0:
                    meas = ("down" if dy > 0 else "up") if abs(dy) >= abs(dx) else ("right" if dx > 0 else "left")
                ag.emit("rt_approach", model=spec["approach"], dx=round(dx, 1), dy=round(dy, 1), resp=round(resp, 3),
                        measured=meas)
                if meas and meas != spec["approach"]:
                    ag.say(f"  real-time: the play area moves {meas} (shift {dx:.1f},{dy:.1f}), not "
                           f"{spec['approach']} as the model said: using {meas}")
                    spec["approach"] = meas
        except Exception as e:  # noqa: BLE001
            ag.say(f"  real-time: motion direction check failed: {e!r:.100}")
        ok = io.arm([(c["x_ref"], c["y_ref"]) for c in spec["controls"] if "x_ref" in c])
        spec["controls"] = [c for c in spec["controls"] if "key" in c or (int(c["x_ref"]), int(c["y_ref"])) in ok]
        ag.say(f"  real-time setup: template {spec['template']}, player {spec.get('player')}, "
               f"{len(spec['controls'])} controls {[c.get('key') or (c['x_ref'], c['y_ref']) for c in spec['controls']]}, hazards travel {spec['approach']}; {spec['notes'][:100]}")
        ms["rt_setup"] = {k: spec.get(k) for k in ("template", "player", "approach", "notes")}
        if spec["template"] not in ("dodge", "timing", "track") or not spec["controls"]:
            return o

        def tune(stats, imgs):
            rr = llm.json(RT.TUNE_PROMPT.format(rules=f" (rules: \"{rules}\")" if rules else "", stats=stats),
                          RT.TUNE_SCHEMA, images=[i[0:905] for i in imgs] or [io.last[0:905]], max_tokens=2000,
                          tag="rt_tune")
            rr["hazard_boxes"] = [b for b in (RT.to_ref_box(x) for x in (rr.get("hazard_boxes") or [])
                                              if isinstance(x, list) and len(x) == 4) if b]
            if imgs:
                rr["_crash_img"] = imgs[0]
            return rr
        ctl = RT.Controller(io, spec, log=ag.say, tune=tune)
        try:
            ctl.trace_dir = str(ag.run_dir / "rt_trace")
        except Exception:  # noqa: BLE001
            pass
        try:
            # the game runs at rs x: the same play needs 1/rs as much wall time
            budget = min(RT.BUDGET_S / (rs if slowed and rs < 1.0 else 1.0),
                         seconds_left()-4, ag.remaining()-4)
            if budget <= 0:
                return o
            res = ctl.run(frames[-1], w.get("moving"), amb=w.get("amb"), budget_s=budget)
            if (res.get("why") == "probe" and all(c.get("key") for c in spec["controls"])
                    and min(seconds_left(), ag.remaining()) > 30):
                frame = io.grab()
                correction = llm.json(
                    RT.SETUP_PROMPT.format(dt="", rules=rules)
                    + " The keyboard produced no movement. Return visible button coordinates only. "
                      "If no buttons are visible return an empty controls list.",
                    RT.SETUP_SCHEMA, images=[frame[:905]], max_tokens=900, tag="rt_buttons")
                revised = RT.spec_from_model(correction)
                buttons = [c for c in revised["controls"] if not c.get("key")]
                if buttons and revised.get("player"):
                    spec.update(controls=buttons, player=revised["player"])
                    ag.emit("motion_reprobe", view=view, buttons=len(buttons))
                    ctl = RT.Controller(io, spec, log=ag.say, tune=tune)
                    budget = min(budget, seconds_left()-4, ag.remaining()-4)
                    if budget > 0:
                        res = ctl.run(frame, w.get("moving"), amb=w.get("amb"), budget_s=budget)
        except BoardDone:
            res = {"solved": True, "why": "engine"}
    finally:
        if slowed:
            try:
                lab.speed(f0)
            except Exception as e:  # noqa: BLE001
                ag.say(f"  real-time: could not restore speed {f0}: {e!r:.120}")
    secs = round(time.perf_counter() - t0, 1)
    ms["rt_result"] = f"{res.get('why')} presses={getattr(ctl, 'presses', 0)} crashes={getattr(ctl, 'crashes', 0)} {secs}s"
    ag.say(f"  real-time result: {res} in {secs} s")
    return ag.settle(max_s=3.0)
