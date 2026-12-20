"""Learn adjacent settings controlled by repeated pairs of opposed buttons."""
from math import prod
import time
import cv2
import numpy as np
from .ea_cluesolve import _xy
from .ea_puzzle import Puzzles
from .ea_observed_spatial import frame
from . import ea_budget


def reflected(sizes):
    state=[0]*len(sizes)
    direction=[1]*len(sizes)
    for _ in range(prod(sizes)-1):
        for i,n in enumerate(sizes):
            if 0<=state[i]+direction[i]<n:
                state[i]+=direction[i]
                yield i,tuple(state)
                break
            direction[i]*=-1


def pairs(ctrls):
    pts=[tuple(map(round,_xy(c))) for c in ctrls]
    if not pts:
        return
    row=sorted(max(([p for p in pts if abs(p[1]-y)<40] for x,y in pts),key=len))
    if len(row)<6 or len(row)%2 or min(y for x,y in row)<200:
        return
    gaps=np.diff([p[0] for p in row])
    if min(gaps)<32 or max(gaps[::2])*1.25>min(gaps[1::2]):
        return
    if max(gaps[::2])>1.3*min(gaps[::2]):
        return
    return list(zip(row[::2],row[1::2]))


def search(ag,o,ctrls):
    axes=pairs(ctrls)
    if not axes or ag.brute_force=="off" or 2**len(axes)>ag.max_states:
        return
    ag.emit("pair_probe",axes=axes)
    def read():
        image=frame(ag)
        return [cv2.resize(image[80:min(y,v)-50,x:u],(40,96),interpolation=cv2.INTER_AREA)
                for (x,y),(u,v) in axes]
    def same(a,b):
        return np.mean(cv2.absdiff(a,b).max(axis=2)>24)<.025
    prev=read()
    durations=[]
    def step(i,d):
        nonlocal prev
        ea_budget.seconds_left()
        start=time.monotonic()
        ag.lab.click(*axes[i][d])
        ag.lab.wait(1.5,floor=.22)
        if Puzzles.engine_solved(ag):
            return ag.settle(max_s=2),False
        now=read()
        durations.append(time.monotonic()-start)
        changes=[j for j,(a,b) in enumerate(zip(prev,now)) if not same(a,b)]
        if not changes or changes!=[i] or len(durations)%8==0:
            after=ag.observe()
            if after.view!=o.view or not after.mg or after.used>o.used:
                return after,False
        if changes and changes!=[i]:
            ag.emit("pair_mismatch",axis=i,changed=changes)
            return after,False
        prev=now
        return None,bool(changes)
    levels=[]
    for i in range(len(axes)):
        for d in (0,1):
            seen=[prev[i]]
            for _ in range(8):
                result,moved=step(i,d)
                if result is not None:
                    return result
                if not moved:
                    break
                if any(same(prev[i],s) for s in seen):
                    return ag.observe()
                seen.append(prev[i])
            else:
                return ag.observe()
        if len(seen)<2:
            ag.emit("pair_static",axis=i)
            return ag.observe()
        levels.append(seen[::-1])
    sizes=list(map(len,levels))
    total=prod(sizes)
    estimate=total*(float(np.median(durations))+.06)
    ag.emit("pair_domains",sizes=sizes,total=total,estimate=round(estimate,1))
    if total>ag.max_states or estimate+5>ag.remaining():
        return ag.observe()
    ea_budget.extend(min(ag.remaining(),estimate*1.1+6))
    pos=[0]*len(axes)
    for k,(i,state) in enumerate(reflected(sizes)):
        result,moved=step(i,int(state[i]<pos[i]))
        if result is not None:
            return result
        if not moved or not same(prev[i],levels[i][state[i]]):
            ag.emit("pair_mismatch",axis=i,state=state,step=k)
            return ag.observe()
        pos=state
    return ag.observe()
