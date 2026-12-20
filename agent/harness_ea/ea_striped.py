"""Find a striped placement area and probe equally wide movable textures beside it."""
import cv2
import numpy as np
from .ea_observed_spatial import frame
from .ea_puzzle import Puzzles


def stripes(img):
    h,s,v=cv2.split(cv2.cvtColor(img,cv2.COLOR_BGR2HSV))
    bright=(s>160)&(v>85)
    if bright.sum()<1000:
        return
    hues=h[bright & (bright.sum(0)>len(img)*.32)]
    if not len(hues):
        return
    hue=np.bincount(hues).argmax()
    ink=(s>105)&(v>60)&(np.abs(h.astype(float)-hue)<7)
    xs=np.where(ink.sum(0)>len(img)*.10)[0]
    if len(xs)<5:
        return
    bars=[int(np.mean(g)) for g in np.split(xs,np.where(np.diff(xs)>4)[0]+1)]
    if len(bars)<5:
        return
    pitch=int(np.median(np.diff(bars)))
    if pitch<25 or max(abs(np.diff(bars)-pitch*np.rint(np.diff(bars)/pitch)))>pitch*.13:
        return
    observed=bars
    bars=list(range(bars[0],bars[-1]+pitch//2,pitch))
    if len(bars)>len(observed)+2:
        return
    rows=np.where(ink[:,observed].sum(1)>=len(bars)*.45)[0]
    if not len(rows) or np.ptp(rows)<3*pitch:
        return
    return bars,pitch,(int(rows[0]),int(rows[-1]))


def sources(img,grid):
    bars,p,(top,bottom)=grid
    g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY).astype('f')
    energy=[]
    for axis in (1,0):
        energy.append(cv2.blur(abs(g-np.roll(g,1,axis)),(int(.76*p),int(2.4*p))))
    dx,dy=energy
    score=dx-1.1*dy
    score[:p]=score[int(.82*len(g)):]=-1
    score[:,:p//2]=score[:,-p//2:]=-1
    score[:,bars[0]-p//3:bars[-1]+p//3]=-1
    out=[]
    for _ in range(12):
        y,x=map(int,np.unravel_index(score.argmax(),score.shape))
        if score[y,x]<3:
            break
        out.append((x,y))
        score[:,max(x-p,0):x+p]=-1
    return out


def cover(shapes,width,anchors):
    """Integer translations, no reflection. Prefer leaving placed shapes in situ."""
    if sum(map(len,shapes))!=width:
        return
    def dfs(i,free,out):
        if i==len(shapes):
            return out
        options=sorted(range(width-max(shapes[i])),key=lambda x:x!=anchors.get(i))
        for x in options:
            occ={x+k for k in shapes[i]}
            if occ<=free:
                ans=dfs(i+1,free-occ,out+[x])
                if ans:
                    return ans
    return dfs(0,set(range(width)),[])


def parts(img,grid,diff):
    bars,p,(a,b)=grid
    widths=len(bars)-1
    if widths>18:
        return
    centers=[x+p//2 for x in bars[:-1]]
    ranked=sorted(centers,key=lambda x:-int(diff[a:b,x-p//3:x+p//3].sum()))
    for x in ranked[:3]:
        for s in (.62,.78,.18,.32):
            y=a+round(s*(b-a))
            half=int(.37*p)
            crop=img[y:y+int(.85*p),x-half:x+half]
            if not crop.size:
                continue
            z=cv2.matchTemplate(img,crop,cv2.TM_CCOEFF_NORMED)
            ys,xs=np.where((z==cv2.dilate(z,np.ones((17,17),'uint8')))&(z>.965))
            if len(xs)!=widths:
                continue
            groups={}
            for j,i in zip(ys,xs):
                left=round(int(i)+half)
                top=int(j)-y+a
                groups.setdefault(top,[]).append(left)
            if a not in groups or not 2<=len(groups)<=10:
                continue
            poses=sorted(groups.items(),key=lambda pair:(pair[0]!=a,pair[0]))
            shapes=[tuple(round((i-xx[0])/p) for i in xx) for _,xx in poses]
            if any(abs(x-xx[0]-p*k)>.1*p for (_,xx),shape in zip(poses,shapes) for x,k in zip(xx,shape)):
                continue
            anchor=round((poses[0][1][0]-centers[0])/p)
            plan=cover(shapes,widths,{0:anchor})
            if plan:
                return poses,shapes,plan,anchor


def textures(img,grid,center):
    _,p,(a,b)=grid
    half=int(.37*p)
    return [(k,img[a+k:a+k+int(.85*p),center-half:center+half].copy())
            for k in [int(s*(b-a)) for s in (.1,.22,.35,.62,.74,.85)]]


def remeasure(img,grid,templates,placed=False):
    bars,p,(a,b)=grid
    origins={}
    for k,crop in templates:
        z=cv2.matchTemplate(img,crop,cv2.TM_CCOEFF_NORMED)
        ys,xs=np.where((z==cv2.dilate(z,np.ones((17,17),'uint8')))&(z>.97))
        for j,i in zip(ys,xs):
            x=int(i)+crop.shape[1]//2
            y=int(j)-k
            if bars[0]+p//2<=x<=bars[-1]-p//2 and not (placed and abs(y-a)<4):
                continue
            origins.setdefault((x,y),[]).append(k+crop.shape[0]//2)
    if len(origins)<len(bars)-1:
        # Hidden behind a neighboring piece, so usable to infer a shape but not a grip.
        from collections import Counter
        votes=Counter()
        for k,crop in templates:
            w=crop.shape[1]
            for offset in (0,w-w//3):
                patch=crop[:,offset:offset+w//3]
                z=cv2.matchTemplate(img,patch,cv2.TM_CCOEFF_NORMED)
                ys,xs=np.where((z==cv2.dilate(z,np.ones((17,17),'uint8')))&(z>.975))
                for j,i in zip(ys,xs):
                    x,y=int(i)+w//2-offset,int(j)-k
                    if any(y==t and abs(x-u)>=p*.9 and
                           abs((x-u)/p-round((x-u)/p))<.06 for u,t in origins):
                        votes[x,y]+=1
        for key,v in votes.items():
            if v>=2:
                origins.setdefault(key,[])
    groups={}
    for x,y in origins:
        groups.setdefault(y,[]).append(x)
    if not placed and len(origins)==len(bars)-2:
        loose=[(y,xs[0]) for y,xs in groups.items() if len(xs)==1]
        if len(loose)==1:
            y,x=loose[0]
            candidates=[dy for dy in origins[x,y] if 62<y+dy<img.shape[0]-130]
            if candidates:
                dy=min(candidates,key=lambda d:abs(d-.4*(b-a)))
                return {"src":(x,y+dy),"dst":(bars[0]+p//2 if x>bars[-1] else bars[-1]-p//2,a+dy)}
    if len(origins)!=len(bars)-1 or len(groups)>10:
        return
    poses=sorted(((y,sorted(xs)) for y,xs in groups.items()),key=lambda t:(not (placed and abs(t[0]-a)<4),t[0]))
    shapes=[tuple(round((x-xs[0])/p) for x in xs) for _,xs in poses]
    if any(abs(x-xx[0]-p*k)>.1*p for (_,xx),shape in zip(poses,shapes) for x,k in zip(xx,shape)):
        return
    anchor=round((poses[0][1][0]-bars[0]-p//2)/p) if placed else None
    plan=cover(shapes,len(bars)-1,{0:anchor})
    if plan:
        grips=[min(((x,dy) for x in xs for dy in origins[x,y] if 62<y+dy<img.shape[0]-130),
                   key=lambda pair:abs(pair[1]-.35*(b-a)),default=None) for y,xs in poses]
        if all(grips):
            return (poses,shapes,plan,anchor),grips


def fill(ag,o,grid,diff,img,templates=None,stage=0):
    grips=None
    if templates is None:
        found=parts(img,grid,diff)
    else:
        measured=remeasure(img,grid,templates)
        if isinstance(measured,dict):
            ag.emit("strip_reveal",**measured)
            ag.lab.move(*measured["src"])
            ag.lab.wait(.5,floor=.15)
            ag.lab.drag(measured["src"],measured["dst"],steps=26)
            ag.lab.wait(3,floor=.65)
            img=frame(ag)
            if getattr(ag,"mg_checkpoints",False):
                cv2.imwrite(str(ag.run_dir/"strip_reveal.png"),img)
            measured=remeasure(img,grid,templates,True)
        found,grips=measured or (None,None)
    if not found:
        ag.emit("strip_unknown")
        return
    poses,shapes,plan,anchor=found
    if templates is None:
        templates=textures(img,grid,poses[0][1][0])
    bars,p,(a,b)=grid
    ag.emit("strip_plan",poses=poses,shapes=shapes,plan=plan,anchor=anchor)
    for i,((top,xs),left) in enumerate(zip(poses,plan)):
        if (i==0 and left==anchor) or ag.remaining()<5:
            continue
        y=top+(b-a)//2
        src=(xs[0],y)
        dst=(bars[left]+p//2,(a+b)//2)
        if grips:
            x,dy=grips[i]
            y=top+dy
            src=(x,y)
            dst=(dst[0]+x-xs[0],a+dy)
        if not (60<y<img.shape[0]-110):
            return
        ag.lab.move(*src)
        ag.lab.wait(.5,floor=.15)
        ag.lab.drag(src,dst,steps=26)
        ag.lab.wait(3,floor=.65)
        after=ag.observe()
        if after.view!=o.view or not after.mg or Puzzles.engine_solved(ag):
            return ag.settle(max_s=3)
        now=frame(ag)
        changes=int((cv2.absdiff(img,now).max(axis=2)>30).sum())
        ag.emit("strip_fit",index=i,src=src,dst=dst,changed=changes)
        if getattr(ag,"mg_checkpoints",False):
            cv2.imwrite(str(ag.run_dir/f"strip_fit{stage}_{i}.png"),now)
        if i==len(plan)-1 and changes>img.shape[0]*img.shape[1]*.25 and stage<6:
            ag.lab.wait(3,floor=.65)
            now=frame(ag)
            next_grid=stripes(now)
            if next_grid:
                return fill(ag,o,next_grid,None,now,templates,stage+1) or after
        if changes<p*p:
            break
        img=now
    return ag.observe()


def probe(ag,o,ms):
    if ms.get("_strip_test"):
        return
    ms["_strip_test"]=True
    img=frame(ag)
    grid=stripes(img)
    if not grid:
        return
    spots=sources(img,grid)
    bars,p,(a,b)=grid
    ag.emit("strips",grid=grid,sources=spots)
    for i,(x,y) in enumerate(spots[:6]):
        if ag.remaining()<8:
            break
        anchor=min(bars[:-1],key=lambda t:abs(t+p//2-x))+p//2
        ag.lab.move(x,y)
        ag.lab.wait(.5,floor=.15)
        ag.lab.drag((x,y),(anchor,(a+b)//2),steps=26)
        ag.lab.wait(3,floor=.65)
        after=ag.observe()
        if after.view!=o.view or not after.mg or Puzzles.engine_solved(ag):
            return ag.settle(max_s=3)
        now=frame(ag)
        diff=cv2.absdiff(img,now).max(axis=2)>30
        changed=int(diff[max(0,y-p):y+p,x-p//2:x+p//2].sum())
        ag.emit("strip_drag",src=[x,y],dst=anchor,local=changed,total=int(diff.sum()))
        if changed>p*p*.1 or diff.sum()>p*p:
            if getattr(ag,"mg_checkpoints",False):
                cv2.imwrite(str(ag.run_dir/"strip_drag.png"),now)
            return fill(ag,o,grid,diff,now) or after
    return ag.observe()
