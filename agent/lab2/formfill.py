"""A vision model looks at a puzzle once and fills in the FORM of a solver from the library.
The harness then measures and solves (see sliders.py). The model does no planning.

    python -m lab2.formfill --ckpt night_lock_start --name lock_form --hint "Open the lock." --block
"""
import argparse
import json
import re
import time
from pathlib import Path

import cv2


from .percept import Noise, banner_sig
from .solve import Block

ROOT = Path(__file__).resolve().parent

PROMPT = """The picture shows one mini-puzzle from a point-and-click game. Do NOT solve it. Your job is to
describe it so that a solver program can solve it. Look carefully at every part that could move.

Give every position as x,y on a 0-1000 scale (x=0 left edge, x=1000 right edge, y=0 top, y=1000 bottom).

Solver available: "sliders" - for puzzles made of pieces that slide or jump and block each other
(lock bars, bolts, rails with teeth, pins or screws in tracks, blocks in a tray).
Its form:
{"type": "sliders",
 "area": [x0, y0, x1, y1],            // box around the whole puzzle board
 "size": 40,                          // width of one small jumping piece, on the same scale
 "pieces": [
   {"name": "...", "kind": "slide", "axis": "h", "grab": [x, y]},
        // a LONG piece (bar, rail, bolt) that could be dragged along a line. axis "h" = it moves
        // left-right, "v" = up-down. grab = a point on the middle of its body.
   {"name": "...", "kind": "toggle", "at": [x, y], "other": [x, y]}
        // a SMALL piece (pin, screw, knob) that sits at one end of a short track and jumps to the
        // other end when pressed. at = its centre now, other = the centre of the empty end of its track.
 ]}
List EVERY long bar and EVERY small piece you can see, even if you are not sure it moves: the harness
tests each one and drops those that do not move. If the puzzle is not of this kind, answer {"type": "none",
"why": "..."}.

Answer with the JSON form only."""


def parse(text):
    text = re.sub(r"//[^\n]*", "", text)
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def to_screen(form):
    X, Y = 1536 / 1000, 1024 / 1000
    pt = lambda p: [int(round(p[0] * X)), int(round(p[1] * Y))]
    out = {"type": form.get("type"), "goal": "sliders_out", "pieces": []}
    if "area" in form:
        a = form["area"]
        out["area"] = [int(a[0] * X), int(a[1] * Y), int(a[2] * X), int(a[3] * Y)]
    out["size"] = int(round(float(form.get("size", 40)) * X))
    for p in form.get("pieces", []):
        try:
            if p["kind"] == "slide":
                out["pieces"].append({"name": p.get("name", "bar"), "kind": "slide", "axis": p.get("axis", "h"),
                                      "grab": pt(p["grab"])})
            elif p["kind"] == "toggle":
                out["pieces"].append({"name": p.get("name", "pin"), "kind": "toggle", "at": pt(p["at"]),
                                      "other": pt(p["other"])})
        except Exception:
            pass
    return out


