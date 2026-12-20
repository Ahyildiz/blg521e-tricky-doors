"""Recover paths between pieces and sockets on a dark track network."""
import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


def routes(img,pairs):
    # A track is narrow, dark and nearly achromatic. Use a small grid so
    # interrupted lines at sockets can be bridged without jumping tracks.
    h,w=img.shape[:2]
    step=max(2,round(h/256))
    pts=[p for p,q,c in pairs]+[q for p,q,c in pairs]
    dark=((img.max(axis=2)<36)&(np.ptp(img,axis=2)<18)).astype('uint8')
    for i,p in enumerate(pts):
        cv2.circle(dark,p,(14 if i<len(pairs) else 5)*step,1,-1)
    mask=cv2.resize(dark.astype('float32'),(w//step,h//step),interpolation=cv2.INTER_AREA)
    rows,cols=mask.shape
    def cell(p):
        return (p[1]//step)*cols+p[0]//step
    cells=[cell(p) for p in pts]
    cost=(1+150*np.maximum(0,.58-mask)**2).ravel()
    grid=np.arange(rows*cols).reshape(rows,cols)
    links=[]
    for dx,dy in ((1,0),(0,1),(1,1),(-1,1)):
        a=grid[:rows-dy,max(0,-dx):cols-max(0,dx)].ravel()
        b=a+dy*cols+dx
        links.append((a,b,(cost[a]+cost[b])*.5*np.hypot(dx,dy)))
    src,dst,weights=(np.concatenate(ar) for ar in zip(*links))
    graph=coo_matrix((weights,(src,dst)),shape=(cost.size,cost.size)).tocsr()
    dist,prev=dijkstra(graph,indices=cells[:len(pairs)],directed=False,return_predecessors=True)
    paths=[]
    for i,(p,q,_) in enumerate(pairs):
        k=cells[i+len(pairs)]
        line=[q]
        while k!=cells[i]:
            k=prev[i,k]
            if k<0:
                return
            line.append((int(k%cols)*step+step//2,int(k//cols)*step+step//2))
        line[-1]=p
        points=np.int32(line[::-1])
        if dist[i,cells[i+len(pairs)]]>2*len(points):
            return
        near=[]
        for j,(_,target,_) in enumerate(pairs):
            ds=np.linalg.norm(points-target,axis=1)
            if ds.min()<9*step:
                near.append((int(ds.argmin()),j))
        paths.append(tuple(j for _,j in sorted(near)))
    return paths


def insertions(paths,limit=512):
    """Solve lanes that merge into a common queue. An insertion pushes
    existing pieces one step until the first free socket."""
    if not paths or len(paths)>14 or max(map(len,paths))<3:
        return
    downstream={}
    for i,path in enumerate(paths):
        if not path or path[-1]!=i or len(set(path))!=len(path):
            return
        for a,b in zip(path,path[1:]):
            if downstream.setdefault(a,b)!=b:
                return
    if len(downstream)!=len(paths)-1:
        return
    tails=[]
    for i in range(len(paths)):
        tail=[i]
        while tail[-1] in downstream:
            k=downstream[tail[-1]]
            if k in tail:
                return
            tail.append(k)
        tails.append(tail)
    # Ordering by distance to the outlet avoids trapping deep pieces.
    order=sorted(range(len(paths)),key=lambda i:(-len(paths[i]),-len(tails[i])))
    visited=set()
    def search(state):
        if state==tuple(range(len(paths))):
            return []
        if state in visited or len(visited)>=limit:
            return
        visited.add(state)
        for i in order:
            if i in state:
                continue
            pushing=i
            after=list(state)
            for j in tails[paths[i][0]]:
                if j not in paths[pushing]:
                    break
                after[j],pushing=pushing,after[j]
                if pushing is None:
                    result=search(tuple(after))
                    if result is not None:
                        return [(i,tuple(after))]+result
                    break
        return None
    return search((None,)*len(paths))


def execute(ag,o,pairs,plan):
    from .ea_cluesolve import controls,_xy
    from .ea_puzzle import Puzzles
    from .ea_budget import seconds_left
    import time

    def positions():
        return {c["triangle"]:_xy(c) for c in controls(ag,o)}
    start=positions()
    if not start:
        return o
    def nearest(p):
        return min(start,key=lambda t:np.linalg.norm(np.subtract(start[t],p)))
    keys=[nearest(p) for p,_,_ in pairs]
    if len(set(keys))!=len(pairs) or any(np.linalg.norm(np.subtract(start[k],p))>70
                                          for k,(p,_,_) in zip(keys,pairs)):
        ag.emit("track_abstain",reason="no unique control for each piece")
        return o
    for piece,state in plan:
        if min(ag.remaining(),seconds_left())<4:
            return ag.observe()
        pt=start[keys[piece]]
        ag.lab.move(*pt)
        time.sleep(.14)
        ag.lab.click(*pt)
        ag.lab.wait(3,floor=.65)
        for _ in range(9):
            after=ag.observe()
            if after.view!=o.view or not after.mg or Puzzles.engine_solved(ag):
                return ag.settle(max_s=3)
            pos=positions()
            # Compare relative movement because a hit region may be offset
            # from the center of the object it controls.
            errors=[]
            for socket,i in enumerate(state):
                if i is None:
                    continue
                delta=np.subtract(pos.get(keys[i],(-1000,-1000)),start[keys[i]])
                expected=np.subtract(pairs[socket][1],pairs[i][0])
                errors.append(round(float(np.linalg.norm(delta-expected))))
            if max(errors)<42:
                break
            time.sleep(.23)
        ag.emit("track_step",piece=piece,state=state,errors=errors)
        if max(errors)>=42:
            ag.emit("track_mismatch",positions=pos)
            return after
    return ag.settle(max_s=3)
