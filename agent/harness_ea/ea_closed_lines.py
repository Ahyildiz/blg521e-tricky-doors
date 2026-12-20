"""Closed tile networks with no outside connectors."""
import time
import numpy as np
from .ea_observed_network import turns

def centers(form):
    w,h=form["cols"],form["rows"]
    x,y,r,b=form["area"]
    p=(r-x)/w
    return [(round(x+(i+.5)*p),round(y+(j+.5)*(b-y)/h)) for j in range(h) for i in range(w)],p


def read_edges(img,form):
    points,p=centers(form)
    a=round(.37*p)
    s=round(.04*p)
    def sample(x,y):
        return np.median(img[y-s:y+s,x-s:x+s],axis=(0,1))
    samples=np.array([sample(x+u,y+v) for x,y in points for u,v in [(0,-a),(a,0),(0,a),(-a,0)]])
    background=np.median([sample(x-a//2,y-a//2) for x,y in points],axis=0)
    delta=np.linalg.norm(samples-background,axis=1)
    if np.percentile(delta,75)<45:
        return
    on=delta>.5*np.percentile(delta,85)
    result=[frozenset(d for d,v in zip("NESW",row) if v) for row in on.reshape(-1,4)]
    if all(result):
        return result


def solutions(ports,w,step):
    h=len(ports)//w
    deadline=time.monotonic()+2
    shapes=[turns(v,step) for v in ports]
    grid=[]
    def fill(i):
        if time.monotonic()>deadline:
            return
        if i==len(ports):
            yield tuple(grid)
            return
        y,x=divmod(i,w)
        for v in shapes[i]:
            if ("N" in v)!=bool(y and "S" in grid[i-w]) or ("W" in v)!=bool(x and "E" in grid[i-1]):
                continue
            if ("E" in v and x==w-1) or ("S" in v and y==h-1):
                continue
            grid.append(v)
            yield from fill(i+1)
            grid.pop()
    yield from fill(0)


def components(grid,w):
    left=set(range(len(grid)))
    count=0
    while left:
        stack=[left.pop()]
        count+=1
        while stack:
            i=stack.pop()
            for d,j in zip("NESW",(i-w,i+1,i+w,i-1)):
                if d in grid[i] and j in left:
                    stack.append(j)
                    left.remove(j)
    return count


def solve(ag,o,ms):
    from .ea_observed_network import lattice
    from .ea_observed_spatial import frame
    from .ea_budget import extend,seconds_left
    from .ea_puzzle import Puzzles
    if ms.get("_lines")==ag.epoch:
        return o
    ms["_lines"]=ag.epoch
    prev=None
    for stage in range(6):
        img=frame(ag)
        objects=ag.lab.board()["objects"]
        form=lattice([dict(x,visible=True,center=[(l+r)/2,(t+b)/2]) for x in objects
                      if x.get("triangle") and x.get("bbox") for l,t,r,b in [x["bbox"]]
                      if x.get("visible") or not x.get("model")],img)
        if not form:
            return o
        points,p=centers(form)
        ports=read_edges(img,form)
        if not ports or ports==prev:
            return o
        w=form["cols"]
        goals=list(solutions(ports,w,1))
        ag.emit("line_layout",form=form,ports=["".join(sorted(v)) for v in ports],solutions=len(goals))
        if not goals or tuple(ports) in goals:
            return o
        extend(min(ag.remaining(),len(points)*3+15))
        i=next((i for i,v in enumerate(ports) if len(turns(v,1))==4),None)
        if i is None:
            step=1
        else:
            ag.lab.click(*points[i])
            ag.lab.wait(2,floor=.4)
            changed=read_edges(frame(ag),form)
            if not changed:
                return ag.observe()
            step=next((k for k in (1,-1) if turns(ports[i],k)[1]==changed[i]),None)
            ag.emit("line_probe",index=i,step=step)
            if not step:
                return ag.observe()
            ports=changed
        def score(goal):
            return (components(goal,w),sum(turns(v,step).index(t) for v,t in zip(ports,goal)))
        goal=min(goals,key=score)
        for attempt in range(3):
            plan=[(i,turns(v,step).index(t)) for i,(v,t) in enumerate(zip(ports,goal)) if v!=t]
            ag.emit("line_plan",stage=stage,clicks=sum(k for i,k in plan))
            for i,k in plan:
                if min(ag.remaining(),seconds_left())<4:
                    return ag.observe()
                for _ in range(k):
                    ag.lab.click(*points[i])
                    ag.lab.wait(1,floor=.25+.1*attempt)
            ag.lab.wait(6,floor=1.1)
            now=ag.observe()
            if now.view!=o.view or not now.mg or Puzzles.engine_solved(ag):
                return ag.settle(max_s=3)
            seen=read_edges(frame(ag),form)
            if not seen or tuple(seen)==goal or any(b not in turns(a,1) for a,b in zip(ports,seen)):
                break
            ports=seen
        prev=list(goal)
    return ag.observe()
