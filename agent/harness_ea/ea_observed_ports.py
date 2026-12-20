"""Test for exchangeable connectors, then reconstruct and match their free ends."""
import re
import time

import cv2
import numpy as np
from scipy.spatial.distance import cdist

from .ea_budget import seconds_left
from .ea_observed_spatial import frame
from .ea_ports import assign, geometry, palette, sprites, stationary
from .ea_puzzle import Puzzles, solver


def connection_task(text):
    return bool(re.search(r"\b(connect(?:ing)?|join(?:ing)?|reconnect|link)\b", text.lower()))


def permutation_moves(current,goal):
    at = list(current)
    for i,a in enumerate(goal):
        if at[i]!=a:
            j = at.index(a)
            yield i,j
            at[i],at[j] = a,at[i]


def matches(xy,boxes,at,objects):
    layout = geometry(objects)
    if not layout or len(layout[0])!=len(xy):
        return False
    sites,live,_ = layout
    nearest = cdist(xy[at],sites).argmin(axis=1)
    return np.max(abs(live[nearest]-boxes-np.tile(xy[at]-xy,(1,2))))<=3


@solver("*")
def observed_ports(ag,o,ms):
    if not connection_task(ms.get("help","")) or ms.get("_ports_epoch")==ag.epoch:
        return o
    layout = geometry(ag.lab.board()["objects"])
    if not layout:
        return o
    xy,boxes,pitch = layout
    img = frame(ag)
    colors,modes = palette(img,xy,pitch)
    n = len(xy)
    at = list(range(n))
    frames = [(colors,at.copy())]
    arms = sprites(frames,xy,boxes,pitch)
    if len(modes)<2 or sum(len(a)>=2 for a in arms)<.8*n:
        return o
    ms["_ports_epoch"] = ag.epoch
    view = o.view
    ag.emit("ports",view=view,hues=modes,counts=list(map(len,arms)),sites=xy.tolist())
    cv2.imwrite(str(ag.run_dir/"ports0.png"),img)

    def swap(i,j):
        nonlocal o
        if seconds_left()<3 or o.view!=view or Puzzles.engine_solved(ag):
            return False
        ag.lab.click(*map(int,xy[at[i]]))
        ag.lab.wait(.45,floor=.24)
        ag.lab.click(*map(int,xy[at[j]]))
        at[i],at[j] = at[j],at[i]
        ag.lab.wait(1.05,floor=.45)
        for _ in range(3):
            o = ag.observe()
            if o.view!=view or Puzzles.engine_solved(ag):
                return False
            if matches(xy,boxes,at,ag.lab.board()["objects"]):
                ag.emit("port_swap",items=[i,j],at=at)
                return True
            time.sleep(.4)
        ag.emit("port_mismatch",items=[i,j],expected=at)
        return False

    # Probe disjoint pairs to separate moving components from their surroundings.
    pairs = np.random.default_rng(0).permutation(n).tolist()
    for i,j in zip(pairs[::2],pairs[1::2]):
        if not swap(i,j):
            return ag.settle(max_s=2)
    for attempt in range(3):
        img = frame(ag)
        cv2.imwrite(str(ag.run_dir/f"ports{attempt+1}.png"),img)
        frames.append((palette(img,xy,pitch,modes)[0],at.copy()))
        arms = sprites(frames,xy,boxes,pitch)
        if not arms:
            break
        fixed = stationary(frames,xy,arms,pitch)
        plan,edges = assign(xy,arms,pitch,fixed,min(12,seconds_left()))
        ag.emit("port_plan",counts=list(map(len,arms)),matches=len(edges),anchors=len(fixed),
                weight=round(float(sum(e[-1] for e in edges)),2),plan=plan)
        if not plan or plan==at or len(edges)<n*.65:
            break
        for i,j in permutation_moves(at,plan):
            if not swap(i,j):
                return ag.settle(max_s=2)
        o = ag.settle(max_s=2)
        if o.view!=view or Puzzles.engine_solved(ag):
            return o
    return o
