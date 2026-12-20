"""Locate matching colored pieces and vacant sockets from an observed board."""
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def color_pairs(img):
    h,w=img.shape[:2]
    scale=h/1024
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
    hue=hsv[:,:,0]
    m=(np.ptp(img,axis=2)>90).astype('uint8')
    m[:round(.115*h)]=0
    m[round(.84*h):]=0
    k=2*round(.012*h)+1
    blobs=cv2.morphologyEx(m,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
    stats=cv2.connectedComponentsWithStats(blobs)[2][1:]
    sites=[]
    for x,y,a,b,n in stats:
        if x<.035*w or x+a>.965*w or not .045*h<max(a,b)<.17*h or n<.00065*h*h:
            continue
        region=m[y:y+b,x:x+a]>0
        colors=hue[y:y+b,x:x+a][region]
        if len(colors)<n*.13:
            continue
        phase=np.exp(1j*colors*np.pi/90).mean()
        if abs(phase)<.65:
            continue
        center=np.angle(phase)*90/np.pi
        median=np.median((colors.astype(float)-center+90)%180-90)
        light=float(np.median(hsv[y:y+b,x:x+a,2][region]))
        sites.append(((int(x+a//2),int(y+b//2)),float((center+median)%180),light))
    if not 6<=len(sites)<=32 or len(sites)%2:
        return
    holes=cv2.HoughCircles(cv2.medianBlur(gray,3),cv2.HOUGH_GRADIENT,1,48*scale,
                           param1=90,param2=28,minRadius=round(9*scale),maxRadius=round(19*scale))
    if holes is None:
        return
    tokens,slots=[],[]
    for pt,color,light in sites:
        ds=np.linalg.norm(holes[0,:,:2]-pt,axis=1)
        if ds.min()<32*scale:
            slots.append((tuple(map(round,holes[0,ds.argmin(),:2])),color,light))
        else:
            tokens.append((pt,color,light))
    if len(tokens)!=len(slots) or len(set(p for p,_,_ in slots))!=len(slots):
        return
    cost=np.array([[min(abs(a-b),180-abs(a-b)) for _,b,_ in slots] for _,a,_ in tokens])
    brightness=np.array([[(a-b)**2 for _,_,b in slots] for _,_,a in tokens])
    ii,jj=linear_sum_assignment(cost+brightness/1100)
    if cost[ii,jj].max()>15:
        return
    return [(tokens[i][0],slots[j][0],round(float(cost[i,j]),1)) for i,j in zip(ii,jj)]


def place_colors(ag,o,img,pairs,act,frame):
    from .ea_puzzle import Puzzles
    from .ea_tracks import routes,insertions,execute
    paths=routes(img,pairs)
    plan=insertions(paths,ag.max_states) if ag.brute_force!="off" else None
    if plan:
        ag.emit("track_routes",paths=paths,pairs=pairs)
        return execute(ag,o,pairs,plan)
    def change(before,after,pt):
        x,y=pt
        region=np.s_[y-40:y+40,x-40:x+40]
        return round(float(np.mean(np.max(cv2.absdiff(before[region],after[region]),axis=2)>42)),3)
    # Give pieces further from their sockets a chance to cross first.
    pending=sorted(pairs,key=lambda p:-np.linalg.norm(np.subtract(p[0],p[1])))
    ag.emit("color_pairs",pairs=pending)
    for kind in ("drag","click"):
        for _ in range(len(pending)):
            moved=False
            for src,dst,cost in list(pending):
                if ag.remaining()<3:
                    return ag.observe()
                act(ag.lab,(kind,src,dst))
                ag.lab.wait(2,floor=.52)
                after=ag.observe()
                if after.view!=o.view or not after.mg or Puzzles.engine_solved(ag):
                    return ag.settle(max_s=3)
                new=frame(ag)
                a,b=change(img,new,src),change(img,new,dst)
                ag.emit("color_transfer",gesture=kind,src=src,dst=dst,changes=[a,b])
                if a>.12 and b>.12:
                    pending.remove((src,dst,cost))
                    moved=True
                elif a>.20 or b>.20:
                    return after
                img=new
            if not moved:
                break
    return ag.observe()
