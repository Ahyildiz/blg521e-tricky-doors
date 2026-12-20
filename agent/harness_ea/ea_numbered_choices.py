"""Visible numbered choices beside a decimal keypad."""
import numpy as np
import cv2


def count_labels(img):
    # Find regularly spaced rows of similar-height light digits.
    cc=cv2.connectedComponentsWithStats((img.min(axis=2)>124).astype('uint8'))[2]
    glyphs=[(x+w/2,y+h/2,h) for x,y,w,h,a in cc.tolist() if 18<h<60 and .22*h<w<h and a>70 and 90<y<850]
    rows=[]
    for _,y,h in glyphs:
        col=sorted(i for i,j,k in glyphs if abs(j-y)<h*.18 and abs(h-k)<.1*h)
        if len(col)<4:
            continue
        numbers=np.split(col,np.where(np.diff(col)>1.1*h)[0]+1)
        centers=np.array([np.mean(g) for g in numbers])
        if len(numbers)<4 or any(len(g)>2 for g in numbers):
            continue
        gaps=np.diff(centers)
        if min(gaps)>1.45*h and max(gaps)<1.28*min(gaps) and not any(abs(r[0]-y)<10 for r in rows):
            rows.append((y,centers,list(map(len,numbers))))
    for y,centers,_ in rows:
        group=sorted([r for r in rows if len(r[1])==len(centers) and np.max(abs(r[1]-centers))<20],key=lambda r:r[0])
        if len(group)<2:
            continue
        digits=sum([r[2] for r in group],[])
        if digits==[len(str(k+1)) for k in range(len(digits))]:
            return len(digits)

def select(ag,o,ms,ctrls,labels,img):
    from .ea_cluesolve import _xy
    from .ea_budget import seconds_left,extend
    from .ea_puzzle import Puzzles
    count=count_labels(img)
    if not count or count>min(ag.max_states,50) or ag.brute_force=="off":
        return
    # Require a full labelled numeric pad, and only touch its nearest red action.
    if not all(labels.count(str(n))==1 for n in range(10)):
        return
    keys={str(n):_xy(ctrls[labels.index(str(n))]) for n in range(10)}
    extra=[]
    for c in ctrls:
        x,y=map(round,_xy(c))
        if tuple(_xy(c)) in keys.values():
            continue
        b,g,r=np.median(img[y-14:y+14,x-14:x+14],axis=(0,1))
        if r>90 and r>1.5*max(b,g):
            extra.append((x,y))
    ag.emit("choice_grid",count=count,action=extra,labels=labels,ctrls=[_xy(c) for c in ctrls])
    if len(extra)!=1:
        return
    tried=ms.setdefault("_choice_numbers",{}).setdefault(str(o.used),[])
    extend(min(ag.remaining(),count*4+5))
    for n in range(1,count+1):
        if n in tried:
            continue
        if min(ag.remaining(),seconds_left())<5:
            break
        for digit in str(n):
            ag.lab.click(*keys[digit])
            ag.lab.wait(1,floor=.26)
        for action in (None,extra[0]):
            if action:
                ag.lab.click(*action)
                ag.lab.wait(2,floor=.52)
            now=ag.observe()
            if now.view!=o.view or not now.mg or Puzzles.engine_solved(ag):
                return ag.settle(max_s=3)
        tried.append(n)
        ag.emit("choice_try",number=n)
        if getattr(ag,"mg_checkpoints",False) and n<=2:
            cv2.imwrite(str(ag.run_dir/f"choice{n}.png"),cv2.imread(ag.lab.observe(settle=True)["image_path"]))
    return ag.observe()
