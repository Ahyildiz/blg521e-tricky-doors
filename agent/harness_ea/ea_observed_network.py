"""Build a rotating-tile connection model from visible control spacing and pixels."""
from collections import defaultdict
import re

import cv2
import numpy as np
from scipy.spatial.distance import cdist

from .ea_observed_spatial import frame
from .ea_puzzle import solver, mg_tasks, Puzzles


def lattice(objects,img):
    groups = defaultdict(list)
    for obj in objects:
        xy = obj.get("center") or obj.get("screen")
        if xy and obj.get("visible") and obj.get("triangle"):
            groups[re.sub(r"\d+","#",obj["triangle"])].append(xy)
    for pts in sorted(groups.values(),key=len,reverse=True):
        if not 6<=len(pts)<=120:
            continue
        xy = np.array(pts)
        pitch = float(np.median(np.sort(cdist(xy,xy),axis=1)[:,1]))
        if pitch<40:
            continue
        origin = xy.min(axis=0)
        indices = np.rint((xy-origin)/pitch).astype(int)
        cols,rows = (indices.max(axis=0)+1).tolist()
        if min(cols,rows)<2 or len(set(map(tuple,indices)))<.8*rows*cols:
            continue
        base = np.median(xy-pitch*indices,axis=0)
        if np.max(abs(xy-pitch*indices-base))>.18*pitch:
            continue
        gray = cv2.medianBlur(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),5)
        rims = cv2.HoughCircles(gray,cv2.HOUGH_GRADIENT,1.4,pitch*.72,param1=82,param2=40,
                                minRadius=round(pitch*.36),maxRadius=round(pitch*.52))
        if rims is not None:
            delta = rims[0,:,:2]-base
            address = np.rint(delta/pitch)
            residual = delta-pitch*address
            valid = ((abs(residual)<pitch*.23)&(address>=0)&(address<[cols,rows])).all(axis=1)
            if valid.sum()>.55*len(pts):
                base += np.median(residual[valid],axis=0)
        low = np.rint(base-pitch*.5).astype(int)
        high = np.rint(low+pitch*np.array([cols,rows])).astype(int)
        if min(low)<0 or high[0]>img.shape[1] or high[1]>.87*img.shape[0]:
            continue
        return {"cols":cols,"rows":rows,"area":low.tolist()+high.tolist()}


def terminal(data,form):
    if not isinstance(data,dict):
        return
    side = data.get("side")
    j = data.get("index")
    w,h = form["cols"],form["rows"]
    if side not in ("N","E","S","W") or type(j)!=int:
        return
    point = {"N":(j,0),"S":(j,h-1),"W":(0,j),"E":(w-1,j)}[side]
    if 0<=point[0]<w and 0<=point[1]<h:
        return dict(cell=point,side=side)


def turns(sides,step):
    order = "NESW"
    shapes = []
    for j in range(4):
        shape = frozenset(order[(order.index(d)+step*j)%4] for d in sides)
        if shape in shapes:
            break
        shapes.append(shape)
    return shapes


def read(model,img):
    cells = [(i,j) for i in range(model.cols) for j in range(model.rows)]
    result = {}
    for c in cells:
        tile = model.crop(img,c)
        ports,_ = model.sides(tile)
        if 2<=len(ports)<=3:
            result[c] = ports
    return result


@solver("*")
def observed_network(ag,o,ms):
    if re.search(r"\blines?\b.*\bconnected\b",ms.get("help",""),re.I):
        from .ea_closed_lines import solve
        return solve(ag,o,ms)
    if not re.search(r"\b(pipes?|pipelines?|circuits?|wires?|paths?|tracks?)\b",ms.get("help",""),re.I):
        return o
    if ms.get("_network_epoch")==ag.epoch:
        return o
    if any(not h.get("synthetic") and h["name"] not in o.inv for h in o.keys("push","spush")):
        return o
    ms["_network_epoch"] = ag.epoch
    from lab2.connect import Connect
    img = frame(ag)
    form = lattice(ag.lab.board()["objects"],img)
    cm = ag.clue_memory()
    if not form or not cm:
        return o
    model = Connect(None,form,None,None)
    ports = read(model,img)
    ag.emit("network_layout",form=form,readable=len(ports))
    if len(ports)<.55*model.cols*model.rows:
        return o
    request = (
        f"The grid has {model.rows} rows and {model.cols} columns. Identify exactly two "
        "external connectors that enter this grid from outside. Do not use loose ends "
        "inside it. N=top, S=bottom, W=left, E=right. W or E index is row from top "
        "(first row 0). N or S index is column from left (first column 0). "
        'Return {"ends":[{"side":"W","index":integer},{"side":"E","index":integer}]} '
        "using actual sides, or {} if there are no clear external connectors.")
    ans = cm.vlm.ask(request,[img],width=1536,tag="external_ports",max_tokens=220)
    ends = ans.get("ends") if isinstance(ans,dict) else None
    if not isinstance(ends,list) or len(ends)!=2:
        return o
    start,finish = [terminal(e,form) for e in ends]
    if not start or not finish or start==finish:
        return o
    form.update(source=start,sink=finish)
    for end in (start,finish):
        if end["cell"] not in ports:
            return o
    base = o
    direction = 1
    def changed():
        return o.view!=base.view or Puzzles.engine_solved(ag) or bool(mg_tasks(base)-mg_tasks(o))
    for attempt in range(3):
        for c in model.pos.copy():
            if c not in ports:
                model.pos.pop(c)
        for cell,shape in ports.items():
            model.pos[cell] = turns(shape,direction)
            model.at[cell] = 0
        if start["cell"] not in model.pos or finish["cell"] not in model.pos:
            return o
        plan = model.plan(budget_s=2)
        ag.emit("network_route",ends=ends,plan=plan,direction=direction)
        if plan is None:
            return o
        if not plan:
            break
        for cell,num in plan:
            for _ in range(num):
                if ag.remaining()<2 or changed():
                    return o
                ag.lab.click(*model.centre(cell))
                ag.lab.wait(.53,floor=.24)
                o = ag.observe()
                if changed():
                    break
            if changed():
                break
            actual = read(model,frame(ag))
            if actual.get(cell)!=model.pos[cell][num]:
                if actual.get(cell)==model.pos[cell][-num]:
                    direction *= -1
                ag.emit("turn_mismatch",cell=cell,expected=sorted(model.pos[cell][num]),
                        actual=sorted(actual.get(cell,())))
                ports = actual
                break
        else:
            ports = actual
            break
        if changed():
            break
    o = ag.settle(max_s=2)
    # When the task changes in place, test the remaining non-route controls
    # once. Never disturb a connection that was just made.
    if o.view==base.view and mg_tasks(base)-mg_tasks(o):
        for j in range(model.rows):
            for i in range(model.cols):
                if (i,j) in ports or o.view!=base.view or ag.remaining()<2:
                    continue
                ag.lab.click(*model.centre((i,j)))
                ag.lab.wait(.65,floor=.3)
                o = ag.observe()
    return ag.settle(max_s=2)
