"""Arrange exchangeable pieces whose facing ends must leave a uniform opening."""
import itertools
import re
import cv2
import numpy as np


def lattice(points):
    if not 4<=len(points)<=8:
        return
    rows=[]
    for p in sorted(points,key=lambda p:p[1]):
        if not rows or p[1]-rows[-1][0][1]>22:
            rows.append([])
        rows[-1].append(p)
    if min(map(len,rows))<2 or len(set(map(len,rows)))!=1:
        return
    grid=np.array([sorted(row,key=lambda p:p[0]) for row in rows],float)
    gaps=np.diff(grid[:,:,0],axis=1)
    pitch=np.median(gaps)
    if pitch<75 or np.max(abs(gaps-pitch))>.10*pitch or np.max(np.ptp(grid[:,:,0],axis=0))>.1*pitch:
        return
    return grid,float(pitch)


def terminals(img,grid,pitch):
    # Find bright metal strokes against a colored backing in thin strips
    # either side of the space between each pair, including the fixed ends.
    hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
    mask=((hsv[:,:,1]<88)&(hsv[:,:,2]>125))|((hsv[:,:,0]>=90)&(hsv[:,:,0]<112)&(hsv[:,:,2]>162))
    tips=[]
    for row in grid:
        y=int(np.median(row[:,1]))
        xs=[row[0,0]-pitch,*row[:,0],row[-1,0]+pitch]
        if xs[0]<0 or xs[-1]>=img.shape[1] or y<.8*pitch:
            return
        line=[]
        for i,x in enumerate(xs):
            ends=[]
            for side in (-1,1):
                if i==0 and side<0 or i==len(xs)-1 and side>0:
                    continue
                xx=np.arange(round(.365*pitch),round(.435*pitch))*side+int(x+.055*pitch)
                yy=np.nonzero(mask[y-int(.70*pitch):y-int(.35*pitch),xx])[0]
                if len(yy)<.0004*pitch**2 or np.std(yy)>.09*pitch:
                    return
                ends.append(float((np.median(yy)-int(.70*pitch))/pitch))
            line.extend(ends)
        tips.append(line)
    return np.asarray(tips)


def candidates(tips):
    # Internal pieces carry both ends. Endpoints never move.
    rows,width=tips.shape
    n=rows*(width//2-1)
    pairs=tips[:,1:-1].reshape(n,2)
    perms=np.array(list(itertools.permutations(range(n))),np.int16)
    blocks=pairs[perms].reshape(len(perms),rows,-1)
    full=np.empty((len(perms),rows,width))
    full[:,:,1:-1]=blocks
    full[:,:,0]=tips[:,0]
    full[:,:,-1]=tips[:,-1]
    spread=np.abs(full[:,:,1::2]-full[:,:,::2])
    # Prioritize separating the closest pair. Among ties prefer symmetry.
    loss=np.sum(np.exp(-spread*28),axis=(1,2))
    return perms[np.argsort(loss,kind="stable")],loss


def solve(ag,o,ms,img,points):
    from .ea_budget import seconds_left
    from .ea_observed_spatial import frame
    from .ea_puzzle import Puzzles
    from .ea_observed_ports import permutation_moves
    text=(ms.get("help") or "").lower()
    if ms.get("_facing") or not re.search(r"rearrange|exchange|swap",text) or not re.search(
            r"each|every|between",text):
        return
    layout=lattice(points)
    if not layout:
        return
    grid,pitch=layout
    tips=terminals(img,grid,pitch)
    if tips is None or np.ptp(tips)<.1:
        return
    targets,loss=candidates(tips)
    if loss.min()>.74*loss[0]:
        return
    ms["_facing"]=True
    ag.emit("facing_sites",tips=tips.tolist(),best=float(loss.min()),start=float(loss[0]))
    xy=grid.reshape(-1,2)
    at=list(range(len(xy)))
    def press(i):
        ag.lab.move(*xy[i])
        ag.lab.wait(.25,floor=.12)
        ag.lab.click(*xy[i])
        ag.lab.wait(.65,floor=.25)
    for count,goal in enumerate(targets[:min(32,ag.max_states) if ag.brute_force!="off" else 1]):
        for i,j in permutation_moves(at,goal.tolist()):
            if min(seconds_left(),ag.remaining())<4:
                return ag.observe()
            press(i)
            press(j)
            ag.lab.wait(1.5,floor=.48)
            after=ag.observe()
            if after.view!=o.view or not after.mg or Puzzles.engine_solved(ag):
                return ag.settle(max_s=3)
            now=frame(ag)
            changes=[]
            for x,y in xy:
                roi=np.s_[int(y-.79*pitch):int(y-.22*pitch),int(x-.32*pitch):int(x+.40*pitch)]
                changes.append(round(float(np.mean(cv2.absdiff(img[roi],now[roi]).max(axis=2)>35)),3))
            ag.emit("facing_swap",sites=[i,j],delta=changes)
            if max(changes[i],changes[j])<.014 or any(
                    c>.14 for k,c in enumerate(changes) if k not in (i,j)):
                cv2.imwrite(str(ag.run_dir/"facing_mismatch.png"),now)
                return after
            at[i],at[j]=at[j],at[i]
            img=now
        ag.emit("facing_trial",order=at[:],trial=count)
        if count<3:
            cv2.imwrite(str(ag.run_dir/f"facing{count}.png"),img)
    return ag.observe()
