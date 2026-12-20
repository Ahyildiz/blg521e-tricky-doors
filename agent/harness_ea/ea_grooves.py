"""Plan motion through disconnected channels on independently rotating tiles."""
from collections import defaultdict
from heapq import heappush,heappop
import cv2
import numpy as np

DIR=np.array([(0,-1),(1,0),(0,1),(-1,0)])
def token(img,size):
    circles=cv2.HoughCircles(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),cv2.HOUGH_GRADIENT,1,size*.15,
        param1=60,param2=21,minRadius=int(size*.063),maxRadius=int(size*.096))
    if circles is not None:
        for x,y,r in circles[0].round().astype(int):
            patch=img[max(0,y-r):y+r,max(0,x-r):x+r,2]
            if patch.size and np.percentile(patch,94)>157:
                return np.array([x,y])

def channels(img,ball=None):
    # Dark, warm grooves against light wood and less saturated dark wood.
    b,g,r=cv2.split(cv2.blur(img,(5,5)).astype(np.float32))
    m=(((r-b)>27)&(g<60)&(g>30)).astype('uint8')
    n=len(img)
    if ball is not None:
        cv2.circle(m,tuple(ball),round(n*.104),1,-1)
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
    k=round(.035*n)
    m[:k]=m[-k:]=m[:,:k]=m[:,-k:]=0
    count,lab,stats,_=cv2.connectedComponentsWithStats(m)
    for i in range(1,count):
        if stats[i,4]<n*n*.008:
            continue
        mask=(lab==i).astype('uint8')
        ports=[]
        for d in range(4):
            row=np.rot90(mask,d)[k:k+4].sum(0)
            xs=np.where(row>=2)[0]
            if len(xs):
                for cluster in np.split(xs,np.where(np.diff(xs)>3)[0]+1):
                    if len(cluster)>=6:
                        ports.append((d,float(cluster.mean()/n)))
        if len(ports)==2:
            yield ports,mask

def route(board,start,goal):
    """A state is the connected groove holding the token. Its tile can turn in place."""
    queue=[(0,start,[])]
    seen=set()
    while queue:
        cost,state,path=heappop(queue)
        if state in seen:
            continue
        seen.add(state)
        cell,index=state
        for p,(d,u) in enumerate(board[cell][index][0]):
            if cell==goal[0] and abs(u-goal[2])<.06:
                return path+[(state,p,goal[1])]
            for side,vec in enumerate(DIR):
                dst=tuple(map(int,np.add(cell,vec)))
                for j,(ports,_) in enumerate(board.get(dst,())):
                    for q,(_,v) in enumerate(ports):
                        gap=abs(u+v-1)
                        if gap<.036:
                            heappush(queue,(cost+1+500*gap*gap,(dst,j),path+[(state,p,side,q)]))

def setup(img,boxes):
    groups=defaultdict(list)
    for box in boxes:
        x,y,w,h=map(round,box)
        if w-x>=100 and abs(w-x-h+y)<5:
            groups[round((w-x)/8)].append(((x+w)//2,(y+h)//2))
    if not groups:
        return
    centers=max(groups.values(),key=len)
    xs,ys=map(lambda a:sorted(set(a)),zip(*centers))
    if len(xs)*len(ys)!=len(centers) or min(len(xs),len(ys))<2:
        return
    pitch=int(np.median(np.r_[np.diff(xs),np.diff(ys)]))
    origin=np.array([min(xs),min(ys)])-pitch//2
    width,height=len(xs)*pitch,len(ys)*pitch
    x,y=origin
    a=img[y:y+height,x:x+width]
    pos=token(a,pitch)
    if pos is None:
        return
    cell=tuple(map(int,pos//pitch))
    board={}
    for i,j in np.ndindex((len(xs),len(ys))):
        tile=a[j*pitch:(j+1)*pitch,i*pitch:(i+1)*pitch]
        board[i,j]=list(channels(tile,pos%pitch if (i,j)==cell else None))
    starts=[(cell,i) for i,(_,m) in enumerate(board[cell]) if m[tuple((pos%pitch)[::-1])]]
    if len(starts)!=1:
        return
    others=[((x+w)/2,(y+h)/2) for x,y,w,h in boxes if abs(w-x)<pitch*.55]
    from itertools import combinations
    pads=[]
    for subset in combinations(others,4):
        delta=np.array(subset)-np.mean(subset,axis=0)
        radius=np.linalg.norm(delta,axis=1)
        order=np.argmax(delta@DIR.T,axis=1)
        if (len(set(order))==4 and np.min(radius)>30 and np.max(radius)<1.25*np.min(radius)
                and np.max(np.min(abs(delta),axis=1))<12):
            pads.append([subset[i] for i in np.argsort(order)])
    if len(pads)!=1:
        return
    goals=[]
    for pt in set(others)-set(pads[0]):
        loc=(np.array(pt)-origin)/pitch
        for d,vec in enumerate(DIR):
            dest=loc-vec*.5
            if tuple(np.floor(dest)) in board and tuple(np.floor(loc)) not in board:
                rel=loc-np.floor(dest)
                off=[rel[0],rel[1],1-rel[0],1-rel[1]][d]
                if .1<off<.9 and abs((rel-.5)@vec-.5)<.24:
                    goals.append((tuple(map(int,np.floor(dest))),d,float(off)))
    if len(goals)!=1:
        return
    return origin,pitch,board,starts[0],goals[0],pads[0]


def steer(mask,here,side,offset):
    """Trace the groove backwards to the ball and follow the first straight run."""
    from collections import deque
    n=len(mask)
    target=n*(.5+.46*DIR[side]+(offset-.5)*DIR[(side+1)%4])
    if np.linalg.norm(here-target)<.09*n:
        return side
    ys,xs=np.where(mask)
    def nearest(pt):
        k=np.argmin((xs-pt[0])**2+(ys-pt[1])**2)
        return (int(xs[k]),int(ys[k]))
    start,end=nearest(here),nearest(target)
    tree={end:None}
    queue=deque([end])
    while queue and start not in tree:
        x,y=queue.popleft()
        for point in ((x-1,y),(x+1,y),(x,y-1),(x,y+1)):
            if point not in tree and mask[point[1],point[0]]:
                tree[point]=(x,y)
                queue.append(point)
    if start not in tree:
        return
    xy=start
    for _ in range(round(n*.13)):
        if tree[xy] is None:
            break
        xy=tree[xy]
    return int(np.argmax(DIR@(np.array(xy)-here)))


def solve(ag,o,ms):
    from .ea_observed_spatial import frame
    from .ea_puzzle import Puzzles
    from .ea_budget import seconds_left
    img=frame(ag)
    boxes=[c["bbox"] for c in ag.lab.board()["objects"] if c.get("triangle") and c.get("bbox")]
    data=setup(img,boxes)
    if not data:
        ag.emit("groove_skip",boxes=len(boxes))
        return o
    origin,n,board,start,goal,arrows=data
    path=route(board,start,goal)
    ag.emit("groove_route",path=path,goal=goal,start=start)
    if not path:
        return o
    degrees=defaultdict(int)
    x,y=origin
    w,h=(1+np.max(list(board),axis=0))*n
    def press(pt):
        ag.lab.click(*map(int,pt))
        ag.lab.wait(2.5,floor=.46)
        return frame(ag)
    for leg,step in enumerate(path):
        (cell,index),p,side=step[:3]
        ports,mask=board[cell][index]
        turns=[(cell,(ports[p][0]-side)%4)]
        if len(step)>3:
            nxt,j=path[leg+1][0]
            turns.insert(0,(nxt,(board[nxt][j][0][step[3]][0]-side-2)%4))
        for tile,k in turns:
            pt=origin+np.array(tile)*n+n//2
            for _ in range((k-degrees[tile])%4):
                if min(ag.remaining(),seconds_left())<5:
                    return ag.observe()
                img=press(pt)
            degrees[tile]=k
        prev=None
        for _ in range(12):
            if min(ag.remaining(),seconds_left())<5:
                return ag.observe()
            margin=min(x,y,n//8)
            pos=token(img[y-margin:y+h+margin,x-margin:x+w+margin],n)
            if pos is not None:
                pos=pos-margin
            if pos is None or (prev is not None and np.linalg.norm(prev-pos)<6):
                ag.emit("groove_stop",leg=leg,reason="lost" if pos is None else "blocked")
                if getattr(ag,"mg_checkpoints",False):
                    cv2.imwrite(str(ag.run_dir/"groove_stop.png"),img)
                return ag.observe()
            here=pos-np.array(cell)*n
            if (here-n*.5)@DIR[side]>n*.53:
                break
            d=steer(np.rot90(mask,degrees[cell]),here,side,ports[p][1])
            if d is None:
                return ag.observe()
            ag.emit("groove_step",leg=leg,local=here.tolist(),direction=d)
            prev=pos
            img=press(arrows[d])
            after=ag.observe()
            if after.view!=o.view or not after.mg or Puzzles.engine_solved(ag):
                return ag.settle(max_s=3)
        else:
            return ag.observe()
    return ag.observe()
