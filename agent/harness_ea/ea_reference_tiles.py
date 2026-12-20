"""Match smaller reference symbols against repeated movable tiles in the same frame."""
from collections import Counter
import cv2
import numpy as np


def contrast(img):
    # Opponent colour suppresses shadows and specular highlights.
    return img[:,:,0].astype(np.float32)-img[:,:,2]


def patch(d,x,y,r):
    return cv2.getRectSubPix(d,(2*r,2*r),(float(x),float(y)))


class Templates:
    def __init__(self, img, xy, radius):
        self.xy=xy
        self.r=round(radius*.75)
        self.bank=[]
        d=contrast(img)
        for x,y in xy:
            tile=patch(d,x,y,self.r)
            if tile.std()<12:
                continue
            if not self.bank or max(self.scores(d,x,y))<.90:
                self.bank.append(tile)

    def scores(self,d,x,y):
        crop=patch(d,x,y,self.r+10)
        return [float(cv2.matchTemplate(crop,t,cv2.TM_CCOEFF_NORMED).max()) for t in self.bank]

    def read(self,img):
        d=contrast(img)
        labels=[]
        for x,y in self.xy:
            if patch(d,x,y,self.r).std()<12:
                labels.append(-1)
                continue
            scores=self.scores(d,x,y)
            if not scores or max(scores)<.76:
                return None
            labels.append(int(np.argmax(scores)))
        return tuple(labels)


def extract(img, candidates):
    h,w=img.shape[:2]
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    circles=cv2.HoughCircles(cv2.GaussianBlur(gray,(5,5),1.3),cv2.HOUGH_GRADIENT_ALT,
        1.5,w*.034,param1=170,param2=.8,minRadius=int(w*.016),maxRadius=int(w*.073))
    if circles is None:
        return
    c=[(int(x),int(y),r) for x,y,r in circles[0] if h*.12<y<h*.82]
    if not 4<=len(c)<=100:
        return
    group=max(([b for b in c if abs(b[2]-r)<.16*r] for x,y,r in c),key=len)
    radius=float(np.median([b[2] for b in group]))
    xy=[]
    for x,y,_ in sorted(group,key=lambda b:b[1]):
        if all(np.hypot(x-a,y-b)>radius for a,b in xy):
            xy.append((x,y))
    if not 4<=len(xy)<=24:
        return
    reader=Templates(img,xy,radius)
    state=reader.read(img)
    if not state or len(reader.bank)<2:
        return
    target_sites=[i for i,v in enumerate(state) if v!=-1]
    rows=[]
    for i in target_sites:
        if not rows or xy[i][1]-xy[rows[-1][0]][1]>radius*.6:
            rows.append([])
        rows[-1].append(i)
    if not rows or min(map(len,rows))<2:
        return
    order=[i for row in rows for i in sorted(row,key=lambda j:xy[j][0])]
    upper=contrast(img)[:int(min(y for x,y in xy)-radius)]
    if len(upper)<2*reader.r:
        return
    matches=[]
    for label,t in enumerate(reader.bank):
        for scale in (.5,.6,.65,.7,.8):
            k=round(scale*len(t))
            scores=cv2.matchTemplate(upper,cv2.resize(t,(k,k)),cv2.TM_CCOEFF_NORMED)
            for _ in range(len(order)+1):
                _,score,_,(x,y)=cv2.minMaxLoc(scores)
                if score<.78:
                    break
                matches.append((score,x+k//2,y+k//2,label))
                scores[max(0,y-k//2):y+k//2,max(0,x-k//2):x+k//2]=0
    chosen=[]
    for _,x,y,label in sorted(matches,reverse=True):
        if all(np.hypot(x-a,y-b)>radius*.7 for a,b,_ in chosen):
            chosen.append((x,y,label))
    if len(chosen)!=len(order) or np.ptp([y for x,y,v in chosen])>radius:
        return
    target=[v for x,y,v in sorted(chosen)]
    if Counter(target)!=Counter(state[i] for i in order):
        return
    required=dict(zip(order,target))
    actions={}
    for p in candidates:
        if all(np.hypot(p[0]-x,p[1]-y)>radius for x,y in xy):
            actions[len(actions)]=("press",p)
    if not 2<=len(actions)<=20:
        return
    return reader,(xy,state,[],required,actions)
