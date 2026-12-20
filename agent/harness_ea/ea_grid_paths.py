"""Color-pair routing on visible square grids with overpasses."""
import cv2
import numpy as np


def dots(img):
    h,w=img.shape[:2]
    hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
    mask=((hsv[:,:,1]>175)&(hsv[:,:,2]>71)).astype('uint8')
    mask[:round(h*.11)]=0
    mask[round(h*.86):]=0
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((4,4),np.uint8))
    out=[]
    for x,y,a,b,count in cv2.connectedComponentsWithStats(mask)[2][1:]:
        if .018*h<a<.12*h and .82<a/b<1.22 and count>.52*a*b:
            out.append((int(x+a//2),int(y+b//2),int(max(a,b))))
    return out

def extract(img):
    pts=dots(img)
    if len(pts)%2 or not 4<=len(pts)<=26:
        return
    xy=np.float64(pts)[:,:2]
    pitch=min(np.linalg.norm(a-b) for i,a in enumerate(xy) for b in xy[:i])
    if not 1.13<pitch/np.median([d for x,y,d in pts])<2.4:
        return
    low=xy.min(axis=0)
    coords=(xy-low)/pitch
    if abs(coords-np.rint(coords)).max()>.1:
        return
    ends=np.rint(coords).astype(int)
    width,height=ends.max(axis=0)+1
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    def span(axis,n,m):
        def border(i):
            x=round(low[axis]+(i-.5)*pitch)
            y=round(low[1-axis])
            arr=gray if axis==0 else gray.T
            if x<5 or x>=arr.shape[1]-5:
                return False
            band=arr[y:y+round((m-1)*pitch),x-4:x+5]
            pad=round(.25*pitch)
            if x<pad or x>=arr.shape[1]-pad:
                return False
            limits=arr[y:y+len(band),[x-pad,x+pad]]
            return np.mean((band.min(axis=1)<56)&(limits.max(axis=1).astype(float)-band.min(axis=1)>37))>.73
        if not all(border(i) for i in range(n+1)):
            return
        a,b=0,n
        while a>-4 and border(a-1):
            a-=1
        while b<n+4 and border(b+1):
            b+=1
        return a,b
    horizontal=span(0,width,height)
    vertical=span(1,height,width)
    if not horizontal or not vertical:
        return
    l,r=horizontal
    t,b=vertical
    if not 3<=r-l<=14 or not 3<=b-t<=14:
        return
    cells={(x,y):(round(low[0]+x*pitch),round(low[1]+y*pitch)) for x in range(l,r) for y in range(t,b)}
    colors=[np.median(img[y-7:y+7,x-7:x+7],axis=(0,1)) for x,y,d in pts]
    pairs=[]
    unused=list(range(len(pts)))
    while unused:
        i=unused.pop()
        j=min(unused,key=lambda j:np.linalg.norm(colors[i]-colors[j]))
        if np.linalg.norm(colors[i]-colors[j])>35:
            return
        unused.remove(j)
        pairs.append((tuple(map(int,ends[i])),tuple(map(int,ends[j]))))
    free=set(cells)-set(sum(pairs,()))
    k=round(pitch*.23)
    levels={p:float(np.mean(gray[y-k:y+k,x-k:x+k])) for p,(x,y) in cells.items() if p in free}
    if not levels:
        return
    mid=np.median(list(levels.values()))
    bridges={p for p,v in levels.items() if v>mid+35}
    return cells,pairs,bridges

def connect(cells,pairs,bridges):
    """Integer unit flows from each colored source to its mate.
    A bridge has two independent channels and permits no turn."""
    from scipy.optimize import milp,Bounds,LinearConstraint
    from scipy.sparse import coo_matrix
    from collections import defaultdict
    nodes=set(cells)-set(bridges)
    endpoints=dict((p,i) for i,pair in enumerate(pairs) for p in pair)
    if len(endpoints)!=2*len(pairs) or not set(endpoints)<=nodes:
        return
    edges=[]
    equations=defaultdict(dict)
    occupied=defaultdict(dict)
    for k,(source,target) in enumerate(pairs):
        for a in sorted(nodes):
            if a==target or endpoints.get(a,k)!=k:
                continue
            for dx,dy in ((1,0),(0,1),(-1,0),(0,-1)):
                x,y=a
                path=[]
                while True:
                    x+=dx
                    y+=dy
                    path.append((x,y))
                    if (x,y) not in bridges:
                        break
                b=path[-1]
                if b not in nodes or b==source or endpoints.get(b,k)!=k:
                    continue
                j=len(edges)
                edges.append((k,a,path))
                equations[k,a][j]=1
                equations[k,b][j]=-1
                occupied[b][j]=1
                for p in path[:-1]:
                    occupied[p,abs(dx)][j]=1
    if not edges:
        return
    rows,cols,values,lb,ub=[],[],[],[],[]
    def add(coeff,lo,hi):
        for j,v in coeff.items():
            rows.append(len(lb))
            cols.append(j)
            values.append(v)
        lb.append(lo)
        ub.append(hi)
    for k,(a,b) in enumerate(pairs):
        for p in sorted(nodes):
            rhs=int(p==a)-int(p==b)
            add(equations[k,p],rhs,rhs)
    for coeff in occupied.values():
        add(coeff,0,1)
    mat=coo_matrix((values,(rows,cols)),shape=(len(lb),len(edges))).tocsc()
    result=milp([len(path) for _,_,path in edges],integrality=1,bounds=Bounds(0,1),
                constraints=LinearConstraint(mat,lb,ub),options={"time_limit":9.})
    if result.x is None:
        return
    nxt={(k,a):path for j,(k,a,path) in enumerate(edges) if result.x[j]>.5}
    paths=[]
    for k,(a,b) in enumerate(pairs):
        route=[a]
        while route[-1]!=b:
            step=nxt.pop((k,route[-1]),None)
            if not step or any(p in route for p in step):
                return
            route.extend(step)
        paths.append(route)
    return paths


def draw(ag,o,ms):
    from .ea_observed_spatial import frame
    from .ea_puzzle import Puzzles
    from .ea_budget import seconds_left
    img=frame(ag)
    grid=extract(img)
    if not grid:
        return
    cells,pairs,bridges=grid
    paths=connect(*grid)
    if not paths:
        ag.emit("routing_abstain",cells=len(cells),pairs=pairs,bridges=sorted(bridges))
        return
    ag.emit("routing",cells=len(cells),paths=paths,bridges=sorted(bridges))
    for path in paths:
        if min(ag.remaining(),seconds_left())<4:
            return ag.observe()
        pts=[cells[path[0]]]
        for cell in path[1:]:
            pts.extend(map(tuple,np.linspace(pts[-1],cells[cell],5)[1:]))
        ag.lab.move(*pts[0])
        ag.lab.wait(.5,floor=.12)
        ag.lab.path(pts,step_s=.038)
        ag.lab.wait(1.5,floor=.4)
        after=ag.observe()
        if after.view!=o.view or not after.mg or Puzzles.engine_solved(ag):
            return ag.settle(max_s=3)
        now=frame(ag)
        changes=[]
        for p in path[1:-1]:
            x,y=cells[p]
            a=np.s_[y-6:y+6,x-6:x+6]
            changes.append(int(cv2.absdiff(now[a],img[a]).max()))
        ag.emit("routing_path",length=len(path),changes=changes)
        if changes and max(changes)<25:
            return after
        img=now
    return ag.settle(max_s=2)
