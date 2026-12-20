"""Bounded search for aligned color selectors and a separate submit control."""
import numpy as np
from .ea_cluesolve import _xy
from .ea_domains import walk, search_cost
from .ea_puzzle import Puzzles
from .ea_observed_spatial import frame


def layout(ctrls):
    if not 3<=len(ctrls)<=8:
        return
    pts=[tuple(map(round,_xy(c))) for c in ctrls]
    for axis in (0,1):
        for i,button in enumerate(pts):
            row=sorted(pts[:i]+pts[i+1:],key=lambda p:p[axis])
            offsets=[p[1-axis] for p in row]
            gaps=np.diff([p[axis] for p in row])
            if (min(gaps)>=42 and max(gaps)<=1.3*min(gaps) and np.ptp(offsets)<15
                    and abs(button[1-axis]-np.mean(offsets))>50):
                return row,button


def solve(ag,o,ms,ctrls):
    from .ea_budget import seconds_left,extend
    from .ea_clue_setting import _banner
    spec=layout(ctrls)
    if not spec or ag.brute_force=="off":
        return
    row,button=spec
    banners=[]
    def read(probe=None):
        img=frame(ag)
        banners.append(_banner(img))
        if probe and getattr(ag,"mg_checkpoints",False):
            import cv2
            cv2.imwrite(str(ag.run_dir/f"selector_{probe}.png"),img)
        return np.array([np.median(img[y-14:y+14,x-14:x+14],axis=(0,1)) for x,y in row])
    def click(pt):
        seconds_left()
        ag.lab.move(*pt)
        ag.lab.wait(.35,floor=.09)
        ag.lab.click(*pt)
        ag.lab.wait(1.2,floor=.22)
        after=ag.observe()
        if after.view!=o.view or not after.mg or after.used>o.used or Puzzles.engine_solved(ag):
            return ag.settle(max_s=3)
    base=read()
    if min(np.ptp(base,axis=1))<60:
        return
    def same(a,b):
        return np.max(np.abs(a-b))<32
    cycles=[]
    for i,pt in enumerate(row):
        cycle=[base[i]]
        for _ in range(9):
            result=click(pt)
            if result is not None:
                return result
            now=read(f"{i}_{len(cycle)}")
            if same(now[i],cycle[-1]):
                if banners[-1]>banners[0]+.004:
                    ms["gated"]=True
                    ms.pop("_submit_checked",None)
                    ag.emit("selector_refused",view=o.view,axis=i)
                    ag.capture_clues(o,view=o.view+"#refusal")
                    return ag.observe()
                ag.lab.wait(2,floor=.4)
                now=read()
                if same(now[i],cycle[-1]):
                    result=click(pt)
                    if result is not None:
                        return result
                    now=read(f"{i}_{len(cycle)}_retry")
            ag.emit("submit_probe",axis=i,colors=now.astype(int).tolist(),base=base.astype(int).tolist())
            if any(not same(base[j],v) for j,v in enumerate(now) if i!=j):
                return ag.observe()
            if same(now[i],base[i]):
                break
            if any(same(now[i],v) for v in cycle):
                return ag.observe()
            cycle.append(now[i])
        else:
            return ag.observe()
        if len(cycle)<2:
            return ag.observe()
        cycles.append(cycle)
    sizes=list(map(len,cycles))
    count=int(np.prod(sizes))
    ag.emit("submit_cycles",sizes=sizes,count=count)
    if search_cost(sizes,ag.lab.speed_factor,ag.remaining(),ag.brute_force,ag.max_states) is None:
        return ag.observe()
    if not ms.get("deep") and (count>48 or ag.brute_force=="fallback"):
        ms.pop("_submit_checked",None)
        return ag.observe()
    if count*1.5>ag.remaining():
        return ag.observe()
    extend(min(ag.remaining(),count*1.6+5))
    start=(0,)*len(row)
    for k,(axis,state) in enumerate([(None,start),*walk(sizes,start,ag.max_states)]):
        expected=np.array([c[s] for c,s in zip(cycles,state)])
        if axis is not None:
            result=click(row[axis])
            if result is not None:
                return result
            if not same(expected,read()):
                ag.emit("submit_mismatch",step=k,stage="set")
                return ag.observe()
        result=click(button)
        if result is not None:
            return result
        if not same(expected,read()):
            ag.emit("submit_mismatch",step=k,stage="confirm")
            return ag.observe()
        if k%20==0:
            ag.emit("submit_search",step=k,total=count)
    return ag.observe()
