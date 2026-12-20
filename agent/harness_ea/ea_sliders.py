"""sliders: general solver for boards of pieces that slide or jump and block each other (lock bars, bolts,
rails with teeth, pins in short tracks, blocks in a tray).

The vision model looks at the board once and fills in a FORM (which long pieces slide along which axis, which
small pieces jump between two ends of a track); it does no planning. lab2.sliders then measures every piece's
real shape by nudging it, plans in a pixel-collision simulation and checks every real move against the
prediction. Nothing here knows a particular puzzle.
"""
import time

import cv2
from lab2.env import Env

from .ea_cluesolve import _board_solved
from .ea_puzzle import solver

STYLES = ("mechanical_lock", "sliding_blocks", "sliding_moves", "slider_lock")


class EaEnv(Env):
    """lab2.env.Env on top of the harness_ea lab client (same gestures, same blocked zones)."""

    def __init__(self, lab):
        self.lab = lab

    def call(self, tool, args=None, timeout=30):
        return self.lab.call(tool, args or {}, timeout=timeout)

    def shot(self):
        img = cv2.imread(self.call("observe", {"settle": False, "fmt": "bmp"})["image_path"])
        if img is None:
            raise RuntimeError("no frame")
        return img

    def _down(self, x, y):
        self.call("move", {"x": int(x), "y": int(y)}); time.sleep(0.05)
        self.call("down", {})

    def _move(self, x, y):
        self.call("move", {"x": int(x), "y": int(y)})

    def _up(self):
        self.call("up", {})

    def _park(self):
        self.call("move", {"x": 768, "y": 1010})

    def hard_reset(self):
        raise RuntimeError("no hard reset inside the agent")


def screen_form(raw):
    """Preserve a target-specific objective only when it identifies one movable piece."""
    from lab2.formfill import to_screen
    from .ea_visual_parts import play_area
    if not isinstance(raw, dict) or raw.get("type")!="sliders":
        return None
    try:
        form=to_screen(raw)
        if not form["pieces"] or not 4<=form["size"]<=400:
            return None
        for piece in form["pieces"]:
            for key in ("grab","at","other"):
                if key in piece and not play_area(*piece[key],1536,1024):
                    return None
            if piece.get("axis","h") not in ("h","v"):
                return None
        goal=raw.get("goal")
        if not isinstance(goal,dict):
            return form if goal == "sliders_out" and any(p["kind"]=="slide" for p in form["pieces"]) else None
        if goal.get("kind")!="reach":
            return None
        matches=[p for p in form["pieces"] if p["name"]==goal.get("piece") and p["kind"]=="slide"]
        if len(matches)!=1:
            return None
        x,y=goal["to"]
        if not (0<=x<=1000 and 0<=y<=1000):
            return None
        destination=[round(x*1.536),round(y*1.024)]
        axis=int(matches[0]["axis"]=="v")
        if abs(destination[axis]-matches[0]["grab"][axis])<12:
            return None
        form["goal"]={"kind":"reach","piece":matches[0]["name"],"to":destination}
        return form
    except (ValueError,KeyError,TypeError,OverflowError,IndexError):
        return None


def fill_form(cm, frame, help_txt, attempt=0):
    from lab2.formfill import PROMPT
    text = PROMPT + (f"\nInstruction shown by the game: {help_txt}" if help_txt else "")
    text += (' Give pieces unique names. If a particular piece must reach an exit or destination, '
             'add a top-level "goal":{"kind":"reach","piece":"exact name","to":[x,y]} with the '
             'destination in the same 0..1000 coordinates. Include ALL blocking pieces in the form. '
             'The goal field is mandatory. Only for removing all bars use "goal":"sliders_out". '
             'If more than one piece has a specific destination, or required pieces are missing, '
             'return {"type":"none"}.')
    if attempt:          # a fresh look (new question = new answer): the model's piece positions vary between looks
        text += f"\nLook {attempt + 1}: an earlier description did not match the board; place every piece carefully."
    raw = cm.vlm.ask(text, [frame], max_tokens=3000, tag="sliders_form", width=1152)
    form = screen_form(raw)
    if form and form["goal"] == "sliders_out" and help_txt:
        check = cm.vlm.ask(
            "Read only the instruction. Is the objective to release or remove ALL bars or bolts? "
            "Answer false if it requires reaching marked destinations or matching pieces. "
            'Return JSON {"remove_all":true or false}. Instruction: ' + help_txt,
            [frame], max_tokens=60, tag="sliding_goal", width=768)
        if not isinstance(check, dict) or check.get("remove_all") is not True:
            return None
    return form


@solver("*")
def sliders(ag, o, ms):
    view = o.view
    candidates = ms.get("style") or []
    if not any(style in STYLES or style=="rearrangement" for style, _ in candidates[:2]) or ms.get("sliders_done"):
        return o
    ms["sliders_done"] = True                      # one attempt per setup, even across revisits
    from lab2.percept import Noise, banner_sig
    from lab2.sliders import Sliders
    env = EaEnv(ag.lab)
    # Measure the visible state first. Only reset when retrying a failed model.
    frames = []
    for _ in range(6):
        frames.append(env.shot()); env.sleep(0.15)
    noise = Noise(frames)
    cur = env.settle()
    banner = banner_sig(cur)
    cm = ag.clue_memory()
    if any(style in ("sliding_blocks","rearrangement") for style,_ in candidates[:2]):
        from .ea_footprints import attempt as try_placements
        if try_placements(ag, o, cm, cur, ms.get("help") or ""):
            return _board_solved(ag, ag.observe(), view)[0]
        if not any(style in STYLES for style,_ in candidates[:2]):
            return o
    try:
        form = fill_form(cm, cur, ms.get("help") or "")
    except Exception as e:
        ag.say(f"  sliders: form failed {e!r}"[:160])
        return o
    if not form:
        ag.say("  sliders: no supported geometry")
        return o
    ag.say(f"  sliders: form {sum(p['kind'] == 'slide' for p in form['pieces'])} bars, "
           f"{sum(p['kind'] == 'toggle' for p in form['pieces'])} pins")
    ag.emit("sliding_objective", view=view, goal=form["goal"], pieces=len(form["pieces"]))
    # a run that keeps re-planning without progress usually started from a board earlier solvers disturbed or
    # mis-learned a limit: cap each attempt, then use the puzzle's own start-over button and measure afresh
    r = {"outcome": "none"}
    for attempt in range(3):
        if attempt:
            ag.say(f"  sliders: attempt {attempt + 1}: puzzle start-over, a fresh look at the board, measuring again")
            cur = env.puzzle_restart()
            try:
                form = fill_form(cm, env.settle(), ms.get("help") or "", attempt)
                if not form:
                    break
            except Exception as e:
                ag.say(f"  sliders: fresh look failed {e!r}"[:160])
                break
            ag.say(f"  sliders: form {sum(p['kind'] == 'slide' for p in form['pieces'])} bars, "
                   f"{sum(p['kind'] == 'toggle' for p in form['pieces'])} pins")
        sv = Sliders(env, form, noise, banner, log=lambda m: ag.say(f"  sliders: {m}"[:200]))
        try:
            r = sv.run(max_seconds=float(ms.get("sliders_budget_s", 240)), max_moves=90)
        except Exception as e:
            ag.say(f"  sliders: run failed {e!r}"[:160])
            r = {"outcome": "error"}
        finally:
            try:
                env._up()
            except Exception:
                pass
        ag.say(f"  sliders: {r.get('outcome')} moves={r.get('moves')} plans={r.get('plans')}")
        if r.get("outcome") in ("solved", "unresponsive") or ag.observe().view != view:
            break
    o2, ok = _board_solved(ag, ag.observe(), view)
    return o2
