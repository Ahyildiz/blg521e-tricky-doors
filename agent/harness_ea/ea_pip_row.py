"""Match a photographed row of dot counts to aligned dot selectors."""
import cv2
import numpy as np


def row(objects):
    boxes=[x["bbox"] for x in objects if x.get("triangle") and x.get("bbox")]
    for l,t,r,b in boxes:
        size=r-l
        if not 45<size<165 or abs(b-t-size)>.12*size:
            continue
        cells=sorted(set((round((x+z)/2),round((y+h)/2)) for x,y,z,h in boxes
                         if max(abs(z-x-size),abs(h-y-size),abs(y-t))<size*.14))
        if not 3<=len(cells)<=6:
            continue
        gap=np.diff([x for x,y in cells])
        if gap.min()<size or gap.max()>gap.min()*1.18:
            continue
        actions=[(round((x+z)/2),round((y+h)/2)) for x,y,z,h in boxes
                 if z-x>size*2 and 0<y-b<size and .6*size<h-y<1.6*size and
                 abs((x+z)/2-np.mean([i for i,j in cells]))<.5*size]
        if len(actions)==1:
            return cells,round(.44*size),actions[0]


def count(img,x,y,r):
    patch=img[y-r:y+r,x-r:x+r]
    if patch.size==0 or np.median(patch)<180:
        return
    stats=cv2.connectedComponentsWithStats((patch.max(2)<145).astype("uint8"))[2][1:]
    dots=[a for _,_,w,h,a in stats if .13*r<w<.48*r and abs(w-h)<.09*r and a>.55*w*h]
    if 1<=len(dots)<=9 and len(dots)==sum(a>=r*r*.015 for a in stats[:,4]):
        return len(dots)


def counter_step(before,after):
    """Track only the counter advanced by this press, ignoring focus flags."""
    steps=[k for k,v in before.items() if k in after and 0<=v<10 and after[k]==v+1]
    return steps[0] if len(steps)==1 else None


def solve(ag,o,ms,cm):
    from .ea_cluesolve import pip_codes,_state,_press_read
    from .ea_observed_spatial import frame
    from .ea_puzzle import Puzzles
    from .ea_budget import seconds_left
    layout=row(ag.lab.board()["objects"])
    if not layout:
        return
    cells,r,action=layout
    img=frame(ag)
    values=[count(img,*p,r) for p in cells]
    if not all(values):
        return
    import re
    cache=ms.setdefault("_pip_images",{})
    codes=[]
    for c in cm.d.get("clues",[]):
        value=str(c.get("value","")).strip()
        if c.get("kind")=="number" and len(value)==len(cells) and re.fullmatch("[1-9]+",value) and value not in codes:
            codes.append(value)
    for path in cm.d.get("screens",{}).values():
        if path not in cache:
            cache[path]=pip_codes(cv2.imread(path))
        for code in cache[path]:
            if len(code)==len(cells) and code not in codes:
                codes.append(code)
    ag.emit("pip_row",cells=cells,values=values[:],candidates=codes)
    tried=ms.setdefault("pip_tried",[])
    masked={}
    counters={}
    for code in codes:
        if code in tried:
            continue
        for i,(pt,digit) in enumerate(zip(cells,code)):
            seen=set()
            while values[i]!=int(digit):
                if values[i] in seen or min(seconds_left(),ag.remaining())<4:
                    return ag.observe()
                seen.add(values[i])
                before,_=_state(ag)
                after=_press_read(ag,dict(screen=pt),before)
                img=frame(ag)
                visual=[count(img,*p,r) for p in cells]
                changes=[(v,after[k]) for k,v in before.items() if k in after and v!=after[k]
                         and max(abs(v),abs(after[k]))<20]
                changed=counter_step(before,after)
                if changed is not None:
                    counters[i]=changed
                if visual[i]==1 and (-1,i) in changes and (changed is not None or masked):
                    masked[i]=values[i]+1
                    if i in counters and after.get(counters[i])==0:
                        masked[i]=1
                values=visual[:]
                for j,v in masked.items():
                    if visual[j]==1:
                        values[j]=v
                ag.emit("pip_change",index=i,values=values[:],visible=visual,changes=changes[:8])
                if not all(values) or values[i] in seen:
                    if getattr(ag,"mg_checkpoints",False):
                        cv2.imwrite(str(ag.run_dir/"pip_stop.png"),img)
                    return ag.observe()
        if values!=list(map(int,code)):
            return ag.observe()
        ag.emit("pip_submit",values=values[:])
        ag.lab.move(*action)
        ag.lab.wait(.5,floor=.17)
        ag.lab.click(*action)
        ag.lab.wait(3,floor=.63)
        tried.append(code)
        now=ag.observe()
        if now.view!=o.view or not now.mg or Puzzles.engine_solved(ag):
            return ag.settle(max_s=3)
        img=frame(ag)
        values=[count(img,*p,r) for p in cells]
        if counters:
            sent,_=_state(ag)
            current=[sent.get(k) for k in counters.values()]
            ag.emit("pip_result",reset=current,visible=values)
            if all(v==0 for v in current):
                masked.clear()
            elif any(values[i]>int(code[i]) for i in masked if values[i]):
                return now
            else:
                for i,v in masked.items():
                    values[i]=v
        if not all(values):
            return now
    if codes:
        return ag.observe()
