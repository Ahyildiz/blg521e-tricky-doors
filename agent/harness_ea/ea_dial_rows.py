"""Read rows from a single clue and enter them on graduated rotary controls."""
from collections import defaultdict
from itertools import combinations
import re
import cv2
import numpy as np

from .ea_cluesolve import controls,_xy
from .ea_observed_spatial import frame
from .ea_puzzle import Puzzles


def groups(memory,n,view):
    data=defaultdict(list)
    for c in memory.get("clues",[]):
        if c.get("kind") not in ("number","text") or not c.get("image") or c.get("view","").split("#")[0]==view:
            continue
        text=str(c.get("value","")).strip()
        if re.fullmatch(r"\d{1,2}(?:\s*[-–:/,]\s*\d{1,2})+",text):
            row=tuple(map(int,re.findall(r"\d+",text)))
            if len(row)==n:
                data[c["image"]].append(row)
    return sorted(set(tuple(t) for t in data.values() if 2<=len(t)<=8),key=lambda t:(-len(t),t))


def pointer(img,dial):
    x,y,r,n,direction=dial
    m=round(.63*r)
    a,b=round(x)-m,round(y)-m
    roi=img[b:b+2*m,a:a+2*m].astype(np.int16)
    yy,xx=np.where(roi[:,:,2]-roi[:,:,:2].max(axis=2)>35)
    dx,dy=xx+a-x,yy+b-y
    rad=np.hypot(dx,dy)
    sel=(rad<.60*r)&(rad>.3*r)
    if sel.sum()<15:
        return
    phase=np.mean(np.exp(1j*np.arctan2(dx[sel],-dy[sel])))
    if abs(phase)<.95:
        return
    return int(round(np.angle(phase)*n/(2*np.pi)))%n


def detect(img,pts):
    if not 2<=len(pts)<=5 or len(set(pts))!=len(pts):
        return
    radius=min(np.linalg.norm(np.subtract(a,b)) for a in pts for b in pts if a!=b)/2
    if not 60<=radius<=250:
        return
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    circles=cv2.HoughCircles(cv2.medianBlur(gray,5),cv2.HOUGH_GRADIENT,1.2,radius,
                            param1=105,param2=41,minRadius=int(.58*radius),maxRadius=int(.96*radius))
    if circles is None:
        return
    gray=cv2.erode(gray,np.ones((7,7),np.uint8))
    dials=[]
    for pt in pts:
        ds=np.linalg.norm(circles[0,:,:2]-pt,axis=1)
        x,y,r=map(float,circles[0,ds.argmin()])
        if ds.min()>r*.55 or min(x,y,img.shape[1]-x,img.shape[0]-y)<r:
            return
        def samples(low,high):
            rad=np.arange(low,high,.01)
            X=np.rint(x+r*np.sin(theta[:,None])*rad).astype(int)
            Y=np.rint(y-r*np.cos(theta[:,None])*rad).astype(int)
            return gray[Y,X]
        for n in range(16,3,-1):
            theta=np.arange(n)*np.pi*2/n
            if np.max(samples(.66,.74).min(axis=1))<78:
                break
        else:
            return
        ink=samples(.81,.945).mean(axis=1)
        other=int(np.argmin(ink[1:]))+1
        if ink[0]>115 or ink[other]>115 or other*2==n:
            return
        dial=(x,y,r,n,1 if other*2<n else -1)
        if pointer(img,dial) is None:
            return
        dials.append(dial)
    return dials


def solve(ag,o,ms):
    if not re.search(r"\bcodes\b",ms.get("help") or "",re.I):
        return
    cm=ag.clue_memory()
    if not cm:
        return
    pts=[tuple(_xy(c)) for c in controls(ag,o)]
    if not 2<=len(pts)<=6:
        return
    options=[(g,subset) for n in range(2,min(5,len(pts))+1)
             if (g:=groups(cm.d,n,o.view)) for subset in combinations(pts,n)
             if np.ptp([y for x,y in subset])<65]
    if not options:
        ag.emit("dial_abstain",reason="no matching clue group",controls=pts)
        return
    img=frame(ag)
    matches=[(rows,d) for rows,subset in options if (d:=detect(img,subset))]
    if len(matches)!=1:
        ag.emit("dial_abstain",reason="ambiguous dial geometry",controls=pts,matches=len(matches))
        return
    rows,dials=matches[0]
    tried=ms.setdefault("_dial_rows",[])
    for values in rows:
        if values in tried or any(not 1<=v<=d[3] for row in values for v,d in zip(row,dials)):
            continue
        tried.append(values)
        ag.emit("dial_rows",values=values,dials=dials)
        for row in values:
            start=img
            for v,d in zip(row,dials):
                x,y,r,n,sign=d
                goal=((v-1)*sign)%n
                for attempt in range(n+2):
                    now=pointer(img,d)
                    if now is None or ag.remaining()<4:
                        return ag.observe()
                    if now==goal:
                        break
                    delta=(goal-now)%n
                    if delta>n/2:
                        delta-=n
                    step=np.sign(delta)*min(abs(delta),2)
                    angles=np.linspace(now,now+step,12)*2*np.pi/n
                    path=[(x+.42*r*np.sin(a),y-.42*r*np.cos(a)) for a in angles]
                    ag.lab.move(*path[0])
                    ag.lab.wait(.35,floor=.09)
                    ag.lab.path(path,step_s=.04)
                    ag.lab.wait(2,floor=.38)
                    after=ag.observe()
                    if after.view!=o.view or not after.mg or Puzzles.engine_solved(ag):
                        return ag.settle(max_s=3)
                    img=frame(ag)
                    ag.emit("dial_turn",current=now,goal=goal,got=pointer(img,d))
                else:
                    return ag.observe()
            ag.lab.wait(2,floor=.45)
            img=frame(ag)
            diff=cv2.absdiff(img,start).max(axis=2)
            for x,y,r,_,_ in dials:
                cv2.circle(diff,(round(x),round(y)),round(r),0,-1)
            ag.emit("dial_row",row=row,outside=int(np.sum(diff>35)))
        return ag.settle(max_s=2)
