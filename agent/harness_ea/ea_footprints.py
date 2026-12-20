"""Bounded search for multiple objects sharing a finite set of cells.
The caller supplies free cells, occupied footprints, permitted directions
and any constrained destinations. A move must clear every intermediate cell.
"""
import heapq
import time


def route(cells, rects, goals, axes=None, limit=75000, seconds=5):
    free=set(cells)
    if not goals or not rects or not free:
        return None
    axes=axes or ["xy"]*len(rects)
    if len(axes)!=len(rects) or any(i<0 or i>=len(rects) for i in goals):
        return None
    offsets={p:1<<i for i,p in enumerate(sorted(free))}
    masks=[]
    start=tuple((x,y) for x,y,w,h in rects)
    occupied=0
    for i,(x,y,w,h) in enumerate(rects):
        if min(w,h)<=0 or w*h>len(free):
            return None
        m={}
        for u,v in free:
            bits=sum(offsets.get((u+a,v+b),0) for a in range(w) for b in range(h))
            if bits.bit_count()==w*h:
                m[u,v]=bits
        if (x,y) not in m or m[x,y]&occupied or (i in goals and goals[i] not in m):
            return None
        occupied |= m[x,y]
        masks.append(m)
    def distance(state):
        return sum(abs(state[i][0]-x)+abs(state[i][1]-y) for i,(x,y) in goals.items())
    q=[(distance(start),0,start)]
    seen={start:0}
    prev={}
    until=time.monotonic()+seconds
    while q and len(seen)<limit and time.monotonic()<until:
        _,g,state=heapq.heappop(q)
        if g!=seen[state]:
            continue
        if not distance(state):
            result=[]
            while state!=start:
                state,move=prev[state]
                result.append(move)
            return result[::-1]
        occ=sum(m[p] for m,p in zip(masks,state))
        for i,(x,y) in enumerate(state):
            other=occ^masks[i][x,y]
            for dx,dy,axis in ((1,0,"x"),(-1,0,"x"),(0,1,"y"),(0,-1,"y")):
                if axis not in axes[i]:
                    continue
                u,v=x+dx,y+dy
                while (u,v) in masks[i] and not masks[i][u,v]&other:
                    child=state[:i]+((u,v),)+state[i+1:]
                    if seen.get(child,limit)>g+1:
                        seen[child]=g+1
                        prev[child]=(state,(i,(x,y),(u,v)))
                        heapq.heappush(q,(g+1+3*distance(child),g+1,child))
                    u,v=u+dx,v+dy
    return None


def model(raw):
    """Validate a vision proposal before allocating a search or attempting gestures."""
    try:
        rows=raw["rows"]
        if not isinstance(rows,list) or not 2<=len(rows)<=18 or not 2<=len(rows[0])<=20:
            return None
        if any(not isinstance(row,str) or len(row)!=len(rows[0]) or set(row)-set(".#") for row in rows):
            return None
        cells={(x,y) for y,row in enumerate(rows) for x,c in enumerate(row) if c=="."}
        left,top,right,bottom=raw["bounds"]
        if not (0<=left<right<=1000 and 0<=top<bottom<=870):
            return None
        dx=(right-left)*1.536/len(rows[0])
        dy=(bottom-top)*1.024/len(rows)
        if not (.85<dx/dy<1.18 and min(dx,dy)>22):
            return None
        pieces=raw["objects"]
        if not 2<=len(pieces)<=24:
            return None
        rects=[tuple(p["rect"]) for p in pieces]
        axes=[p["axes"] for p in pieces]
        goals={i:tuple(p["to"]) for i,p in enumerate(pieces) if p.get("to") is not None}
        if (any(len(r)!=4 for r in rects) or len(goals)<2 or any(len(g)!=2 for g in goals.values())
                or any(a not in ("x","y","xy") for a in axes)
                or any(type(n)!=int for r in rects+list(goals.values()) for n in r)):
            return None
        return cells,rects,goals,axes,(left*1.536,top*1.024,dx,dy)
    except (IndexError,KeyError,ValueError,TypeError,ZeroDivisionError,OverflowError):
        return None


def attempt(ag, o, cm, frame, instruction):
    import cv2
    from .ea_visual_parts import play_area
    from . import ea_budget
    from .ea_lattice import measure
    measured = measure(frame)
    if measured:
        path = route(*measured[:4], seconds=min(4, ea_budget.seconds_left()))
        if path:
            ag.emit("lattice_plan", view=o.view, length=len(path), pieces=len(measured[1]))
            return execute(ag, o, frame, measured, path)
    desc=cm.vlm.ask(
        'Inspect this image. Only if multiple objects must reach distinct destinations on a square grid, '
        'describe the visible geometry. Otherwise return {}. Do not solve. JSON {"bounds":[left,top,right,bottom],'
        '"rows":["....",".#.."],"objects":[{"rect":[x,y,width,height],"axes":"xy","to":[x,y]}]}. '
        'Bounds use 0..1000 full-image coordinates around ALL cells including protruding destinations. '
        'All other coordinates and sizes are integer grid cells with origin (0,0) at top left. '
        'Use # for walls/outside, . for usable cells including those occupied. One string per row. '
        'Include every movable obstacle. Rect starts at top left. axes x horizontal, y vertical, xy both. '
        'Only include to for objects with clear destinations, giving final top-left cell. '
        'Instruction: '+instruction,[frame],width=1400,max_tokens=1500,tag="footprints")
    data=model(desc)
    if not data:
        ag.emit("footprint_rejected",view=o.view,proposal=desc)
        return False
    cells,rects,goals,axes,(left,top,dx,dy)=data
    moves=route(cells,rects,goals,axes,seconds=min(5,ea_budget.seconds_left()))
    ag.emit("footprint_plan",view=o.view,proposal=desc,length=len(moves) if moves is not None else None)
    if not moves:
        return False
    return execute(ag, o, frame, data, moves)


def execute(ag, o, frame, data, moves):
    import cv2
    from .ea_visual_parts import play_area
    from . import ea_budget
    _,rects,_,_,(left,top,dx,dy)=data
    for i,p,q in moves:
        ea_budget.seconds_left()
        w,h=rects[i][2:]
        a,b=[(round(left+(x+w/2)*dx),round(top+(y+h/2)*dy)) for x,y in (p,q)]
        if not all(play_area(*pt,1536,1024,8) for pt in (a,b)):
            break
        ag.lab.drag(a,b)
        ag.lab.wait(.6,floor=.35)
        if ag.observe().view!=o.view:
            break
        updated=cv2.imread(ag.lab.observe(settle=True)["image_path"])
        if updated is None or updated.shape!=frame.shape:
            break
        x,y=a
        r=int(.32*min(dx,dy))
        if min(x,y)<r:
            break
        before=frame[y-r:y+r,x-r:x+r]
        after=updated[y-r:y+r,x-r:x+r]
        u,v=b
        if min(u,v)<r or u+r>updated.shape[1] or v+r>updated.shape[0]:
            break
        arrival=updated[v-r:v+r,u-r:u+r]
        if before.shape!=arrival.shape or cv2.absdiff(before,arrival).mean()>32:
            break
        if cv2.absdiff(frame,updated).mean()<.15:
            break
        if cv2.absdiff(before,after).mean()<6 and max(abs(u-x),abs(v-y))>=max(w*dx,h*dy):
            break
        frame=updated
    return True
