"""Infer ordered stacks and test transfers to vacant spaces."""
import cv2
import numpy as np
from .ea_observed_spatial import frame
from .ea_puzzle import Puzzles


def stacks(boxes):
    # Repeated rows above fixed bases with space for intervening stacks.
    b=np.array([q for q in boxes if q and 70<q[3]-q[1]<200 and 60<q[2]-q[0]<350])
    if len(b)<6:
        return
    x=b[:,[0,2]].mean(1)
    cols=[b[g] for g in np.split(x.argsort(),np.where(np.diff(np.sort(x))>125)[0]+1)]
    if len(cols)<2 or len({len(c) for c in cols})!=1 or min(map(len,cols))<3:
        return
    cols=np.array([c[np.argsort(c[:,3])] for c in cols])
    h=np.median(np.diff(cols[:,:,3],axis=1))
    centers=np.median(cols[:,:,[0,2]].mean(2),axis=1)
    if h<90 or np.min(np.diff(centers))<2.5*h or np.ptp(cols[:,:,3],axis=0).max()>.22*h:
        return
    return cols,centers,int(h)


def solve(ag,o,ms,ctrls):
    data=stacks([c.get("bbox") for c in ctrls])
    if data is None or ms.get("_stacks")==o.used:
        return
    ms["_stacks"]=o.used
    cols,x,h=data
    src=tuple(map(int,cols[0,0].reshape(2,2).mean(0)))
    tx=int((x[0]+x[1])/2)
    ty=round(float(np.median(cols[:,-1,3]))-.5*h)
    initial=frame(ag)
    ag.emit("stack_load",boxes=cols.tolist(),pitch=h,src=src)
    for method in ("drag","click"):
        for dst in [(tx,ty),(tx,ty+h//2)]:
            ag.lab.move(*src)
            ag.lab.wait(.5,floor=.14)
            if method=="drag":
                ag.lab.drag(src,dst,steps=24)
            else:
                ag.lab.click(*src)
                ag.lab.wait(1,floor=.25)
                ag.lab.click(*dst)
            ag.lab.wait(3,floor=.7)
            img=frame(ag)
            diff=cv2.absdiff(img,initial).max(axis=2)>34
            a,b=src
            lost=int(diff[b-h//3:b+h//3,a-h//3:a+h//3].sum())
            gained=int(diff[ty-h:ty+h,tx-h//2:tx+h//2].sum())
            ag.emit("stack_probe",method=method,dst=dst,lost=lost,gained=gained)
            if max(lost,gained)>800:
                if getattr(ag,"mg_checkpoints",False):
                    cv2.imwrite(str(ag.run_dir/"stack_probe.png"),img)
                if method=="drag" and min(lost,gained)>800:
                    return assemble(ag,o,cols,x,h,initial,img)
                return ag.observe()
    return ag.observe()


def joints(img,cols,h):
    cols=cols.round().astype(int)
    rows=len(cols[0])
    # Estimate columns' centerline using the most vertically aligned contour.
    xx=np.array([np.median((c[:,0]+c[:,2])/2) for c in cols]).round().astype(int)
    bottom=np.array([w-5+np.argmax(np.abs(np.diff(img[w-6:w+10,x:z].astype('f'),axis=0)).mean((1,2))) for x,y,z,w in cols.reshape(-1,4)])
    top=np.r_[np.column_stack([cols[:,0,1],bottom.reshape(len(cols),-1)[:,:-1]]).ravel(),bottom[rows-1::rows]]
    lowx=np.repeat(xx,rows)
    highx=np.r_[lowx,xx]
    l=int(.75*h)
    g=cv2.GaussianBlur(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),(5,5),1.2).astype('f')
    above=np.stack([g[y-6:y-2,x-l:x+l].mean(0) for y,x in zip(bottom,lowx)])
    below=np.stack([g[y+2:y+6,x-l:x+l].mean(0) for y,x in zip(top,highx)])
    cost=np.minimum.reduce([np.abs(above[:,None,36:-36]-below[None,:,36+i:-36+i]).mean(2)+abs(i)*.08 for i in range(-35,36)])
    return cost

import itertools
def goals(cost,w,r):
    n=w*r
    heads=np.arange(0,n,r)
    bodies=[i for i in range(n) if i%r]
    perm=np.array(list(itertools.permutations(bodies)),dtype=np.int16).reshape(-1,w,r-1)
    score=cost[perm[:,:,:-1],perm[:,:,1:]].sum((1,2))+cost[perm[:,:,-1],np.arange(n,n+w)].sum(1)
    results=[]
    for top in itertools.permutations(heads):
        total=score+cost[np.array(top),perm[:,:,0]].sum(1)
        for j in total.argsort()[:3]:
            results.append((round(float(total[j]),1),np.column_stack((top,perm[j])).tolist()))
    return sorted(results)

def transfers(start,goal,cap,blocked=(),tops=()):
    """Weighted best-first stack sorting. Leave each completed bottom prefix intact."""
    from heapq import heappop,heappush
    def measure(s):
        locked=[]
        blocks=0
        for a,b in zip(s,goal):
            k=0
            while k<len(a) and k<len(b) and a[k]==b[k]:
                k+=1
            locked.append(k)
            if k<len(b):
                for col in s:
                    if b[k] in col:
                        blocks+=len(col)-1-col.index(b[k])
                        break
        return locked,blocks
    queue=[(0,0,start,())]
    seen={start:0}
    while queue and len(seen)<120000:
        _,g,s,path=heappop(queue)
        if s==goal:
            return path
        if seen[s]<g:
            continue
        fixed,_=measure(s)
        for i,a in enumerate(s):
            if len(a)==fixed[i]:
                continue
            for j,b in enumerate(s):
                if j==i or len(b)>=cap or (i,a[-1],j,b) in blocked or (b and b[-1] in tops):
                    continue
                t=list(s)
                t[i]=a[:-1]
                t[j]=b+(a[-1],)
                t=tuple(t)
                if seen.get(t,1e6)<=g+1:
                    continue
                seen[t]=g+1
                prefix,blocks=measure(t)
                heappush(queue,(g+1-3*sum(prefix)+blocks,g+1,t,path+((i,j),)))
    return ()

def assemble(ag,o,cols,x,h,initial,img):
    from .ea_budget import seconds_left
    w,r=cols.shape[:2]
    if w*(r-1)>9 or w>4:
        return ag.observe()
    costs=joints(initial,cols,h)
    ranked=goals(costs,w,r)
    positions=list(x)+list((x[1:]+x[:-1])/2)
    base=int(np.median(cols[:,-1,3]))
    state=[tuple(reversed(range(i*r,(i+1)*r))) for i in range(w)]+[()]*(w-1)
    state[0]=state[0][:-1]
    state[w]=(0,)
    from collections import deque
    blocked=set()
    candidates=deque(ranked[:6])
    while candidates and len(blocked)<8:
        score,order=candidates.popleft()
        goal=tuple(tuple(reversed(col)) for col in order)+((),)*(w-1)
        path=transfers(tuple(state),goal,r,blocked,range(0,w*r,r))
        if not path:
            continue
        ag.emit("stack_plan",score=score,goal=order,moves=len(path))
        for index,(i,j) in enumerate(path):
            if min(seconds_left(),ag.remaining())<6:
                return ag.observe()
            src=(int(positions[i]),int(base-(len(state[i])-.5)*h))
            dst=(int(positions[j]),int(base-(len(state[j])+.5)*h))
            contact=(dst[0],min(base-20,dst[1]+h))
            for target in dict.fromkeys([contact,dst,(dst[0],base-35)]):
                ag.lab.move(*src)
                ag.lab.wait(.3,floor=.1)
                ag.lab.drag(src,target,steps=19)
                ag.lab.wait(2.2,floor=.42)
                after=ag.observe()
                if after.view!=o.view or not after.mg or Puzzles.engine_solved(ag):
                    return ag.settle(max_s=3)
                now=frame(ag)
                diff=cv2.absdiff(now,img).max(axis=2)>34
                changes=[int(diff[b-h//2:b+h//2,a-h//2:a+h//2].sum()) for a,b in [src,dst]]
                ag.emit("stack_transfer",index=index,src=src,dst=target,changes=changes)
                if max(changes)>=500:
                    break
            if min(changes)<500:
                if getattr(ag,"mg_checkpoints",False):
                    cv2.imwrite(str(ag.run_dir/"stack_stop.png"),now)
                if max(changes)<500:
                    blocked.add((i,state[i][-1],j,state[j]))
                    candidates.appendleft((score,order))
                    break
                return after
            state[j]+=(state[i][-1],)
            state[i]=state[i][:-1]
            img=now
        if getattr(ag,"mg_checkpoints",False):
            cv2.imwrite(str(ag.run_dir/f"stack_result{score}.png"),img)
    return ag.observe()
