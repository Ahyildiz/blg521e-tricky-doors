"""A lattice with numbered pushers around its perimeter."""
from collections import deque
import cv2
import numpy as np


def push(state,line,depth):
    occupied=set(state)
    end=0
    moved=[]
    for k,cell in enumerate(line):
        if cell not in occupied:
            continue
        if k>=depth and k>=end:
            break
        occupied.remove(cell)
        end=max(depth,end)
        if end>=len(line):
            return state
        moved.append(line[end])
        end+=1
    return tuple(sorted(occupied.union(moved)))


def search(state,goal,buttons,limit=60000):
    q=deque([(state,())])
    seen={state}
    while q and len(seen)<limit:
        s,path=q.popleft()
        if s==goal:
            return path
        for i,(line,n) in enumerate(buttons):
            t=push(s,line,n)
            if t not in seen:
                q.append((t,path+(i,)))
                seen.add(t)


def normalize(mask):
    x,y,w,h=cv2.boundingRect(mask)
    if h<8:
        return
    w2=min(40,max(2,round(42*w/h)))
    out=np.zeros((44,42),np.float32)
    out[1:43,21-w2//2:21-w2//2+w2]=cv2.resize(mask[y:y+h,x:x+w],(w2,42))/255
    return cv2.GaussianBlur(out,(5,5),1.2)


def templates():
    result=[]
    for n in range(1,10):
        for face in (cv2.FONT_HERSHEY_SIMPLEX,cv2.FONT_HERSHEY_DUPLEX):
            for thickness in (3,5,7):
                m=np.zeros((90,90),np.uint8)
                cv2.putText(m,str(n),(8,70),face,2.5,255,thickness)
                result.append((n,normalize(m)))
    return result


def read_digit(im,pt,r,bank):
    x,y=pt
    crop=cv2.cvtColor(im[y-r:y+r,x-r:x+r],cv2.COLOR_BGR2GRAY)
    m=cv2.threshold(crop,0,255,cv2.THRESH_OTSU|cv2.THRESH_BINARY_INV)[1]
    n,labels,stats,_=cv2.connectedComponentsWithStats(m)
    if n<2:
        return
    i=1+np.argmax(stats[1:,4])
    if stats[i,2]<.48*stats[i,3] and stats[i,3]>r:
        return 1
    mask=normalize((labels==i).astype('uint8')*255)
    if mask is not None:
        score,v=min((np.mean((mask-t)**2),k) for k,t in bank)
        return v if score<.14 else None


def layout(boxes):
    pts=[(round((x+z)/2),round((y+w)/2)) for x,y,z,w in boxes if w<850 and min(z-x,w-y)>36]
    if not 10<=len(pts)<=36:
        return
    x,y=np.array(pts).T
    left,right,top,bottom=min(x),max(x),min(y),max(y)
    xs=sorted(i for i,j in pts if j==top)
    ys=sorted(j for i,j in pts if i==left)
    if min(len(xs),len(ys))<2 or xs!=sorted(i for i,j in pts if j==bottom) or ys!=sorted(j for i,j in pts if i==right):
        return
    if len(pts)!=2*(len(xs)+len(ys)):
        return
    steps=np.r_[np.diff(xs),np.diff(ys)]
    if min(steps)<45 or max(steps)>1.2*min(steps):
        return
    cells=[(i,j) for j in ys for i in xs]
    lines=[]
    for i,j in pts:
        line=[n for n,(a,b) in enumerate(cells) if i==a or j==b]
        lines.append(line[::-1] if i==right or j==bottom else line)
    return pts,cells,lines,int(np.median(steps))


def values(img,cells,pitch):
    r=pitch//7
    return np.array([img[y-r:y+r,x-r:x+r].mean((0,1)) for x,y in cells],dtype=float)


def identify(samples):
    # Empty squares are the dominant colour. Two equal clusters of contrasting centres
    # are the bright pieces and the dim receptacles.
    delta=np.linalg.norm(samples-np.median(samples,axis=0),axis=1)
    order=delta.argsort()[::-1]
    for n in range(1,len(samples)//4+1):
        front,other,bg=delta[order[:n]],delta[order[n:2*n]],delta[order[2*n:]]
        if front.min()-other.max()>45 and other.min()-bg.max()>30:
            return tuple(sorted(map(int,order[:n]))),tuple(sorted(map(int,order[n:2*n])))

def solve(ag,o,ms):
    from .ea_observed_spatial import frame
    from .ea_puzzle import Puzzles
    from .ea_budget import seconds_left
    if ms.get("_pusher_attempt")==ag.epoch:
        return
    ms["_pusher_attempt"]=ag.epoch
    obs=layout([c["bbox"] for c in ag.lab.board()["objects"] if c.get("triangle") and c.get("bbox")])
    if not obs:
        return
    pts,cells,lines,p=obs
    img=frame(ag)
    bank=templates()
    digits=[read_digit(img,pt,round(.34*p),bank) for pt in pts]
    samples=values(img,cells,p)
    data=identify(samples)
    if not all(digits) or not data:
        ag.emit("push_abstain",digits=digits,recognized=bool(data))
        return
    state,goal=data
    color=samples[list(state)].mean(0)
    buttons=list(zip(lines,digits))
    plan=search(state,goal,buttons)
    ag.emit("push_plan",state=state,goal=goal,digits=digits,plan=plan)
    if not plan:
        return
    for i in plan:
        if min(ag.remaining(),seconds_left())<4:
            return ag.observe()
        ag.lab.click(*pts[i])
        ag.lab.wait(3,floor=.45)
        target=push(state,*buttons[i])
        for attempt in range(3):
            now=ag.observe()
            if now.view!=o.view or not now.mg or Puzzles.engine_solved(ag):
                return ag.settle(max_s=3)
            img=frame(ag)
            distance=np.linalg.norm(values(img,cells,p)-color,axis=1)
            seen=tuple(map(int,np.where(distance<60)[0]))
            if seen==target:
                break
        ag.emit("push_step",index=i,want=target,seen=seen)
        if seen!=target:
            if getattr(ag,"mg_checkpoints",False):
                cv2.imwrite(str(ag.run_dir/"push_stop.png"),img)
            return now
        state=seen
    return ag.settle(max_s=3)
