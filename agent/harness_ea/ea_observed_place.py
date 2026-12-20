"""Infer lattice, standing pieces and movement constraints from player observations."""
import re
import time
from collections import defaultdict
import cv2
import numpy as np

from .ea_puzzle import Puzzles, solver
from .ea_constraints import exclusions, place
from .ea_observed_spatial import frame


def lattice(objects):
    groups = defaultdict(list)
    for obj in objects:
        if obj.get("visible") and obj.get("bbox"):
            stem = re.sub(r"\d+", "", obj.get("triangle") or obj.get("model") or "")
            groups[stem].append(obj["bbox"])
    for boxes in sorted(groups.values(), key=len, reverse=True):
        b = np.array(boxes)
        xy = (b[:,:2]+b[:,2:])/2
        w,h = np.median(b[:,2:]-b[:,:2],axis=0)
        if min(w,h)<12:
            continue
        for cols in range(2,len(b)//2+1):
            if len(b)%cols:
                continue
            rows = xy[xy[:,1].argsort()].reshape(-1,cols,2)
            rows = np.array([row[row[:,0].argsort()] for row in rows])
            dx = np.diff(rows[:,:,0],axis=1)/w
            dy = np.diff(rows[:,:,1],axis=0)/h
            if min(dx.min(),dy.min())>.55 and max(dx.max(),dy.max())<1.55:
                return {k:tuple(map(int,rows[k].round())) for k in np.ndindex(rows.shape[:2])}, np.median(dx)*w
    return {},0


def occupants(img, cells, pitch):
    # Standing pieces project up from their cells. Locate the lower rim by
    # a drop in brightness under a saturated stem, ignoring stems crossing a row.
    hsv = cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
    scale = lambda t: max(1,round(t*pitch))
    features = {}
    for k,(x,y) in cells.items():
        if y<scale(.42) or x<scale(.16) or y+scale(.11)>len(img) or x+scale(.16)>img.shape[1]:
            continue
        stem = hsv[y-scale(.42):y-scale(.05),x-scale(.11):x+scale(.11),1]
        v = hsv[:,x-scale(.16):x+scale(.16),2]
        drop = np.median(v[y-scale(.065):y-1])-np.median(v[y+scale(.04):y+scale(.11)])
        features[k] = np.median(stem),drop
    if not features:
        return set()
    sat = np.array([a for a,b in features.values()])
    med = np.median(sat)
    threshold = med + max(20,2*np.median(abs(sat-med)))
    return {k for k,(a,b) in features.items() if a>threshold and b>6}


@solver("*")
def observed_place(ag,o,ms):
    help_text=(ms.get("help") or "").lower()
    if all(term in help_text for term in ("button","cell","move")):
        from .ea_pusher import solve
        result=solve(ag,o,ms)
        if result is not None:
            return result
    rules = exclusions(ms.get("help",""))
    if not rules or ms.get("_place_epoch")==ag.epoch:
        return o
    ms["_place_epoch"] = ag.epoch
    cells,pitch = lattice(ag.lab.board()["objects"])
    if not cells:
        return o
    occupied = occupants(frame(ag),cells,pitch)
    fixed = set()
    view = o.view
    ag.emit("placement",view=view,slots=len(cells),occupied=sorted(occupied),rules=sorted(rules))
    if len(occupied)<2:
        return o
    for _ in range(len(occupied)*2):
        if ag.remaining()<3 or o.view!=view or Puzzles.engine_solved(ag):
            break
        goal = place(cells,occupied,fixed,rules)
        if not goal or goal==occupied:
            break
        def rank(pair):
            (r,c),(y,x) = pair
            covered = any((y+i,x) in occupied for i in (1,2))
            return covered, c==x and r>y, (r-y)**2+(c-x)**2
        src,dst = min(((s,d) for s in sorted(occupied-goal) for d in sorted(goal-occupied)),
                      key=rank)
        x,y = cells[dst]
        # Use the exposed edge of an occluded target.
        if any((dst[0]+i,dst[1]) in occupied for i in (1,2)):
            x += round(.34*pitch)
        target = (x,y)
        for drag in (False,True):
            if drag:
                ag.lab.drag(cells[src],target,steps=18)
            else:
                ag.lab.click(*cells[src])
                time.sleep(.35)
                ag.lab.click(*target)
            time.sleep(.95)
            o = ag.settle(max_s=2)
            if o.view!=view or Puzzles.engine_solved(ag):
                return o
            seen = occupants(frame(ag),cells,pitch)
            ag.emit("place_move",src=src,dst=dst,drag=drag,seen=sorted(seen))
            if src not in seen and dst in seen:
                occupied = (occupied-{src})|{dst}
                break
            if src not in seen or dst in seen:
                return o
        else:
            fixed.add(src)
    return o
