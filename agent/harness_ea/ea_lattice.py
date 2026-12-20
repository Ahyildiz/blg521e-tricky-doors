"""Measure repeated rectangular sprites and matching coloured destinations on a visible grid."""
import cv2
import numpy as np


def measure(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0,120,65), (179,255,255))
    h,w = mask.shape
    boxes = [(int(x),int(y),int(a),int(b)) for x,y,a,b,n in
             cv2.connectedComponentsWithStats(mask)[2][1:]
             if min(a,b)>w*.025 and max(a,b)<w*.32 and n>.56*a*b and y+b<h*.86
             and np.median(hsv[y:y+b,x:x+a,2])>115]
    if not 2<=len(boxes)<=8:
        return
    step = round(float(np.median([min(a,b) for _,_,a,b in boxes])))
    if any(abs(min(a,b)-step)>.12*step for _,_,a,b in boxes):
        return
    # Infer the common phase from the centres, allowing inset borders.
    dims = [(round(a/step),round(b/step)) for _,_,a,b in boxes]
    phase = np.array([(x+(a-u*step)/2,y+(b-v*step)/2)
                      for (x,y,a,b),(u,v) in zip(boxes,dims)])
    origin = np.rint(phase.mean(0)-np.rint((phase-phase[0])/step).mean(0)*step).astype(int)
    offsets = np.rint((phase-origin)/step).astype(int)
    if np.max(abs(phase-origin-offsets*step))>.1*step:
        return
    pieces = [(int(x),int(y),u,v) for (x,y),(u,v) in zip(offsets,dims)]
    def patch(x,y,a=1,b=1):
        l,t=origin+np.array([x,y])*step
        r=step//7
        return hsv[t+r:t+b*step-r,l+r:l+a*step-r]
    def colour(p):
        return np.angle(np.exp(1j*p[:,:,0].astype(float)*np.pi/90).mean())*90/np.pi
    def diff(a,b):
        return abs((a-b+90)%180-90)
    hues=[colour(patch(*p)) for p in pieces]
    if any(diff(a,b)<20 for i,a in enumerate(hues) for b in hues[:i]):
        return
    stats={}
    for y in range(int(np.ceil(-origin[1]/step)),int((h*.86-origin[1])//step)):
        for x in range(int(np.ceil(-origin[0]/step)),int((w-origin[0])//step)):
            p=patch(x,y)
            stats[x,y]=(colour(p),*np.median(p[:,:,1:],axis=(0,1)))
    goals={}
    for i,(_,_,a,b) in enumerate(pieces):
        def score(x,y):
            values=[stats.get((x+u,y+v)) for u in range(a) for v in range(b)]
            if any(q is None or q[1]<110 or q[2]>135 or diff(q[0],hues[i])>24 for q in values):
                return 0
            return sum(q[1] for q in values)
        hits=sorted(((score(x,y),(x,y)) for x,y in stats),reverse=True)
        if not hits or not hits[0][0] or hits[0][0]<=hits[1][0]*1.04:
            return
        goals[i]=hits[0][1]
    bounds=pieces+[(*p,*pieces[i][2:]) for i,p in goals.items()]
    left=min(x for x,y,a,b in bounds)
    right=max(x+a for x,y,a,b in bounds)
    top=min(y for x,y,a,b in bounds)
    bottom=max(y+b for x,y,a,b in bounds)
    # Repeated textures give independent evidence for a movable obstacle.
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    proposals=set()
    for level in (90,110,130,150):
        m=cv2.morphologyEx((gray>level).astype('uint8'),cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
        for x,y,a,b,n in cv2.connectedComponentsWithStats(m)[2][1:]:
            u,v=round(a/step),round(b/step)
            if min(u,v)!=1 or max(u,v)<2 or max(u,v)>6 or abs(a-u*step)+abs(b-v*step)>.22*step:
                continue
            r=step//8
            sample=gray[y+r:y+b-r,x+r:x+a-r]
            scores=cv2.matchTemplate(gray,sample,cv2.TM_CCOEFF_NORMED)
            ys,xs=np.where(scores>.80)
            found=set()
            for px,py in zip(xs,ys):
                pos=(np.array([px,py])-r+np.array([a-u*step,b-v*step])/2-origin)/step
                if max(abs(pos-np.rint(pos)))<.14 and py+b-r<h*.86:
                    found.add((*map(round,pos),u,v))
            if len(found)>=2:
                proposals.update(found)
    if not proposals:
        return
    obstacles=sorted(proposals)
    for x,y,a,b in obstacles:
        left,right=min(left,x),max(right,x+a)
        top,bottom=min(top,y),max(bottom,y+b)
    def area(p):
        x,y,a,b=p
        return {(x+u,y+v) for u in range(a) for v in range(b)}
    cells=set().union(*(area(p) for p in bounds+obstacles))
    cells.update((x,y) for (x,y),(_,s,v) in stats.items()
                 if left<=x<right and top<=y<bottom and s>60 and v>20)
    axes=["xy"]*len(pieces)+["x" if a>b else "y" for x,y,a,b in obstacles]
    return cells,pieces+obstacles,goals,axes,(*map(int,origin),step,step)
