"""Infer slot constraints and reusable movement rules from this visit's images."""
import time
from collections import Counter

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from . import ea_budget
from .ea_arrangement import Effects, apply, distance, plan
from .ea_cluesolve import _xy, controls
from .ea_observed_spatial import frame
from .ea_puzzle import Puzzles, solver
from .ea_visual_parts import play_area, visual_target

PROMPT = """Extract a small discrete model for a rearrangement puzzle. You have two pictures of the same
board, the original and a copy with numbered candidate points. Ignore the interface and all examples outside
the board. A point is either a number in the overlay or a new [x,y] on a 0..1000 scale of the entire image.
List every site once in reading order, with its current visible value (short label, identical for interchangeable
pieces). Include a blank as a value if it can move. Only use a simple model with fixed positions and pieces
that change places. Identify repeatable controls (click a position to permute pieces) or direct exchanges
(select two pieces or drag one onto another). Do not propose a solution sequence. State goal constraints:
groups of site indices that should all match within each group, or desired labels for specific sites if
shown by decoration or the instruction. All site indices start at zero in your sites list. Never invent a
target. If the picture does not support this return {}. JSON:
{"sites":[{"point":number or [x,y],"value":"label","want":optional label},...],
"groups":[[site indices],...],"actions":[point,...],"exchange":"none" or "click" or "drag"}.
Use an empty actions list for exchanges. Instruction: """


def point(ref, candidates, shape):
    if type(ref) is int and 0<=ref<len(candidates):
        x,y = map(round,candidates[ref])
        return (x,y) if play_area(x,y,shape[1],shape[0],8) else None
    obj = visual_target(ref,shape)
    return tuple(obj["screen"]) if obj else None


def parse(data, candidates, shape):
    sites = data.get("sites") if isinstance(data,dict) else None
    if not isinstance(sites,list) or not 3<=len(sites)<=32:
        return None
    xy,values,required,groups = [],[],{},[]
    for i,s in enumerate(sites):
        if not isinstance(s,dict) or not isinstance(s.get("value"),str):
            return None
        p=point(s.get("point"),candidates,shape)
        label=s["value"].strip().lower()
        if p is None or not label or any(np.linalg.norm(np.subtract(p,q))<20 for q in xy):
            return None
        xy.append(p)
        values.append(label)
        if isinstance(s.get("want"),str) and s["want"].strip():
            required[i]=s["want"].strip().lower()
    if Counter(required.values())-Counter(values):
        return None
    for group in data.get("groups") or []:
        if not isinstance(group,list) or len(group)<2 or any(
                type(i) is not int or not 0<=i<len(xy) for i in group):
            return None
        if len(set(group))!=len(group) or max(Counter(values).values())<len(group):
            return None
        groups.append(group)
    if not distance(values,groups,required):
        return None
    exchange=data.get("exchange")
    actions={}
    if exchange in ("drag","click"):
        for i in range(len(xy)):
            for j in range(i):
                actions[i,j]=(exchange,xy[i],xy[j])
    else:
        for ref in (data.get("actions") or [])[:20]:
            p=point(ref,candidates,shape)
            if p and ("press",p) not in actions.values():
                actions[len(actions)]=("press",p)
    if not actions:
        return None
    return xy,tuple(values),groups,required,actions


class Reader:
    """Recognize only initially visible values and enforce conserved counts."""
    def __init__(self, img, xy, values):
        self.xy, self.values = xy,values
        d=np.asarray(xy)
        spacing=np.min(np.linalg.norm(d[:,None]-d,axis=2)+1e6*np.eye(len(d)))
        self.radius=int(np.clip(spacing*.24,6,29))
        self.ref=self.features(img)

    def features(self,img):
        r=self.radius
        result=[]
        for x,y in self.xy:
            tile=cv2.getRectSubPix(img,(2*r+1,2*r+1),(float(x),float(y)))
            lab=cv2.cvtColor(tile,cv2.COLOR_BGR2LAB).astype(np.float32)
            pixels=lab.reshape(-1,3)
            # Retain broad spatial structure and a lighting-tolerant colour signature.
            small=cv2.resize(lab,(4,4),interpolation=cv2.INTER_AREA)
            small[:,:,0]*=.55
            result.append(np.r_[small.ravel(),np.tile(np.median(pixels,axis=0),8)])
        return np.array(result)

    def read(self,img):
        f=self.features(img)
        costs=np.sqrt(np.square(f[:,None]-self.ref).mean(axis=2))
        rows,cols=linear_sum_assignment(costs)
        chosen=costs[rows,cols]
        if max(chosen)>48 or np.max(chosen-costs.min(axis=1))>15:
            return None
        for i,j in enumerate(cols):
            rivals=[costs[i,k] for k,v in enumerate(self.values) if v!=self.values[j]]
            if rivals and min(rivals)<chosen[i]+1.:
                return None
        return tuple(self.values[j] for j in cols)


def act(lab, action):
    kind,*points=action
    lab.move(*points[0])
    time.sleep(.09)
    if kind=="drag":
        lab.drag(*points)
    else:
        for p in points:
            lab.move(*p)
            lab.wait(.2,floor=.07)
            lab.click(*p)
            lab.wait(.4,floor=.16)
    lab.wait(.8,floor=.28)


@solver("*")
def observed_grooves(ag,o,ms):
    help_text=(ms.get("help") or "").lower()
    if "background" in help_text and "picture" in help_text:
        from .ea_ring_slides import solve
        result=solve(ag,o,ms)
        if result is not None:
            return result
    if "arrange" in help_text and ("plank" in help_text or "strip" in help_text or "board" in help_text):
        from .ea_striped import probe
        result=probe(ag,o,ms)
        if result is not None:
            return result
    if ("turn" in help_text or "rotat" in help_text) and "exit" in help_text and not ms.get("_grooves"):
        ms["_grooves"]=True
        from .ea_grooves import solve
        return solve(ag,o,ms)
    return o


@solver("*")
def ordered_dials(ag,o,ms):
    if "codes" in (ms.get("help") or "").lower():
        from .ea_dial_rows import solve
        result=solve(ag,o,ms)
        if result is not None:
            return result
    return o


@solver("rearrangement","rings_dials")
def observed_arrangement(ag,o,ms):
    if ms.get("_arr_epoch")==ag.epoch or Puzzles.engine_solved(ag):
        return o
    ms["_arr_epoch"]=ag.epoch
    cm=ag.clue_memory()
    if not cm:
        return o
    view=o.view
    # A goal that follows from what the pieces' labels mean ("early to late") cannot be stated as site wants
    # below (DIAGNOSIS 97, Ep6 cassettes): try the order-by-meaning reader first; None = not such a board.
    if "parts" in (ms.get("help") or "").lower():
        from .ea_stacks import solve as stack_solve
        result=stack_solve(ag,o,ms,controls(ag,o))
        if result is not None:
            return result
    from .ea_observed_order import solve as by_order
    result=by_order(ag,o,ms)
    if result is not None:
        return result
    if (ms.get("deep") and not ms.get("_paired") and
            (ms.get("style") or [("",0)])[0][0]=="rearrangement"):
        from .ea_paired import search
        ms["_paired"]=True
        result=search(ag,o,controls(ag,o))
        if result is not None:
            return result
    img=frame(ag)
    marked=img.copy()
    candidates=[]
    for c in controls(ag,o):
        x,y=map(round,_xy(c))
        if not play_area(x,y,img.shape[1],img.shape[0],8):
            continue
        cv2.circle(marked,(x,y),4,(0,255,255),-1)
        for width,col in ((4,(0,0,0)),(2,(0,255,255))):
            cv2.putText(marked,str(len(candidates)),(x+4,y-5),0,.68,col,width)
        candidates.append((x,y))
    from .ea_facing import solve as facing
    result=facing(ag,o,ms,img,candidates)
    if result is not None:
        return result
    from .ea_reference_tiles import extract
    visual=extract(img,candidates)
    if visual:
        reader,parsed=visual
    else:
        if (ms.get("style") or [("",0)])[0][0]=="rings_dials":
            return o
        data=cm.vlm.ask(PROMPT+(ms.get("help") or ""),[img,marked],
                        max_tokens=1800,width=1280,tag="arrangement")
        parsed=parse(data,candidates,img.shape)
    if not parsed:
        ms["observed_arrangement"]="no consistent visible placement goal"
        if "color" in (ms.get("help") or "").lower().replace("colour","color"):
            from .ea_color_slots import color_pairs, place_colors
            pairs=color_pairs(img)
            if pairs:
                return place_colors(ag,o,img,pairs,act,frame)
        return o
    xy,current,groups,required,actions=parsed
    if not visual:
        reader=Reader(img,xy,current)
    if reader.read(img)!=current:
        ms["observed_arrangement"]="ambiguous appearance"
        return o
    ag.emit("arrangement",view=view,sites=xy,state=current,groups=groups,required=required,
            action_count=len(actions))
    effects, learner = {},Effects()
    exchange=next(iter(actions.values()))[0]!="press"
    if exchange:
        for key in actions:
            i,j=key
            sig=list(range(len(current)))
            sig[i],sig[j]=j,i
            effects[key]=tuple(sig)
    pending=[] if exchange else list(actions)*min(4,max(2,40//len(actions)))
    rejections=0
    remaining=[]
    for step in range(80):
        if ea_budget.seconds_left()<3 or ag.observe().view!=view:
            return ag.observe()
        path=remaining or None
        if not path and effects and (exchange or len(effects)==len(actions) or step%len(actions)==0 or not pending):
            path=plan(current,effects,groups,required,seconds=min(2.,ea_budget.seconds_left()),limit=35000)
        if path==[]:
            ms["observed_arrangement"]="predicted goal rejected by game"
            return ag.settle(max_s=2)
        if path:
            key=path[0]
            remaining=path[1:]
        elif pending:
            key=pending.pop(0)
        else:
            break
        expected=apply(current,effects[key]) if key in effects else None
        act(ag.lab,actions[key])
        now=ag.observe()
        if now.view!=view or not now.mg or Puzzles.engine_solved(ag):
            return ag.settle(max_s=2)
        state=reader.read(frame(ag))
        if state is None:
            time.sleep(.35)
            state=reader.read(frame(ag))
        ag.emit("arrangement_step",view=view,key=key,phase="plan" if path else "probe",
                predicted=expected,observed=state)
        if state is None:
            ms["observed_arrangement"]="could not verify visual state"
            return now
        if expected is not None and state!=expected:
            remaining=[]
            effects.pop(key,None)
            rejections+=1
            if rejections>=3:
                break
        if not exchange:
            mapping=learner.observe(key,current,state)
            if mapping:
                effects[key]=mapping
            elif key in learner.conflicts:
                effects.pop(key,None)
        current=state
    ms["observed_arrangement"]=f"{len(effects)} effects, {rejections} prediction errors"
    return ag.observe()
