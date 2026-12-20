"""Probe parallel, end-anchored sliders and their transverse blockers."""
from collections import defaultdict
import re

import numpy as np

from .ea_puzzle import Puzzles, solver
from .ea_visual_parts import play_area


def controls(objects):
    return {o["triangle"]:o["bbox"] for o in objects if o.get("visible") and
            o.get("triangle") and o.get("bbox")}


def center(b):
    return tuple(round((a+c)*.5) for a,c in zip(b[:2],b[2:]))


def layout(objects):
    boxes = controls(objects)
    anchors = [o["screen"] for o in objects if o.get("visible") and o.get("screen")]
    bars = defaultdict(dict)
    knobs = defaultdict(list)
    for name,b in boxes.items():
        w,h = b[2]-b[0],b[3]-b[1]
        if min(w,h)<14 or not play_area(*center(b),1536,1024):
            continue
        stem = re.sub(r"\d+","#",name)
        if .8<w/h<1.25:
            knobs[stem].append(name)
        if max(w,h)<5*min(w,h):
            continue
        axis = int(h>w)
        a,c = axis,1-axis
        for p in anchors:
            if abs(p[c]-center(b)[c])>.38*(b[c+2]-b[c]):
                continue
            t = (p[a]-b[a])/(b[a+2]-b[a])
            if -.04<=t<=.06 or .94<=t<=1.04:
                bars[axis,stem][name] = tuple(map(round,p))
                break
    for (a,_),group in bars.items():
        if len(group)<2:
            continue
        c = 1-a
        tracks = sorted(p[c] for p in group.values())
        pitch = float(np.median(np.diff(tracks)))
        if pitch<45 or min(np.diff(tracks))<.55*pitch:
            continue
        for pins in sorted(knobs.values(),key=len,reverse=True):
            if len(pins)<2:
                continue
            def fits(b):
                p = center(b)
                return (.18*pitch<b[2]-b[0]<.7*pitch and tracks[0]<p[c]<tracks[-1]
                        and sum(boxes[k][a]<p[a]<boxes[k][a+2] for k in group)>=2)
            if all(fits(boxes[k]) for k in pins):
                return a,group,pins,pitch


@solver("*")
def observed_clearance(ag,o,ms):
    if ms.get("_clearance_epoch")==ag.epoch or not re.search(
            r"\b(lock|bars?|bolts?|pins?|slide|unlock|release)\b",ms.get("help",""),re.I):
        return o
    objects = ag.lab.board()["objects"]
    setup = layout(objects)
    if not setup:
        return o
    ms["_clearance_epoch"] = ag.epoch
    a,tracks,pins,pitch = setup
    c = 1-a
    view = o.view
    remaining = dict(tracks)
    ag.emit("clearance",axis=a,bars=len(tracks),blockers=len(pins),pitch=pitch)
    def live():
        return controls(ag.lab.board()["objects"])
    def done():
        return ag.remaining()<2 or ag.observe().view!=view or Puzzles.engine_solved(ag)
    def nearby(boxes,k):
        b = boxes[k]
        return [name for name in pins if name in boxes
                and b[a]<center(boxes[name])[a]<b[a+2]
                and abs(center(boxes[name])[c]-tracks[k][c])<.48*pitch]
    original = controls(objects)
    directions = {k:p[a]>center(original[k])[a] for k,p in tracks.items()}
    swept = set()
    for _ in range(2*(len(pins)+len(tracks))):
        boxes = live()
        keys = sorted((k for k in remaining if k in boxes),key=lambda k:len(nearby(boxes,k)))
        positions = tuple((k,center(boxes[k])[a]) for k in tracks if k in remaining and k in boxes)
        if not keys or positions in swept:
            break
        swept.add(positions)
        for k in keys:
            if done():
                return ag.settle(max_s=2)
            for pin in nearby(boxes,k):
                if done():
                    return ag.settle(max_s=2)
                before = center(boxes[pin])
                ag.lab.click(*before)
                ag.lab.wait(.55,floor=.24)
                boxes = live()
                if pin not in boxes or k not in boxes:
                    return ag.settle(max_s=2)
                after = center(boxes[pin])
                ag.emit("blocker_motion",before=before,after=after)
                if after==before:
                    continue
                if abs(after[a]-before[a])>pitch*.1 or abs(after[c]-before[c])<pitch*.2:
                    return ag.settle(max_s=2)
            b = boxes[k]
            positive = directions[k]
            start = list(tracks[k])
            lo,hi = max(b[a],36 if a==0 else 130),min(b[a+2],1500 if a==0 else 852)
            extent = hi-lo
            if extent<.4*pitch:
                continue
            start[a] = round(lo+extent*(.09 if positive else .91))
            end = start.copy()
            end[a] = (1500 if positive else 36) if a==0 else (852 if positive else 130)
            if not play_area(*start,1536,1024) or done():
                return ag.settle(max_s=2)
            ag.lab.drag(start,end,steps=28)
            ag.lab.wait(.86,floor=.35)
            if done():
                return ag.settle(max_s=2)
            boxes = live()
            travel = center(boxes[k])[a]-center(b)[a] if k in boxes else None
            out = k not in boxes or boxes[k][a+2]<0 or boxes[k][a]>(1536 if a==0 else 1024)
            ag.emit("rail_drag",start=start,end=end,out=out,travel=travel,near=len(nearby(boxes,k)) if k in boxes else 0)
            if out:
                remaining.pop(k)
                ag.lab.wait(.5)
    return ag.settle(max_s=2)
