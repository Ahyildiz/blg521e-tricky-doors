"""Match colored protrusions of exchangeable components using visible geometry."""
from collections import defaultdict
import re

import cv2
import numpy as np
from scipy.spatial.distance import cdist


def geometry(objects):
    groups = defaultdict(list)
    for ob in objects:
        if ob.get("visible") and ob.get("model") and ob.get("screen"):
            groups[re.sub(r"\d+","#",ob["model"])].append(ob)
    for group in sorted(groups.values(),key=len,reverse=True):
        if not 4<=len(group)<=30:
            continue
        xy = np.rint([o["screen"] for o in group]).astype(int)
        pitch = np.median(np.sort(cdist(xy,xy),axis=1)[:,1])
        if pitch<50:
            continue
        boxes = []
        for x,y in xy:
            fits = [o["bbox"] for o in objects if o.get("visible") and o.get("bbox")
                    and o["bbox"][0]<x<o["bbox"][2] and o["bbox"][1]<y<o["bbox"][3]
                    and max(o["bbox"][2]-o["bbox"][0],o["bbox"][3]-o["bbox"][1])<2*pitch]
            if len(fits)!=1:
                break
            boxes.append(fits[0])
        if len(boxes)==len(group):
            return xy,np.rint(boxes).astype(int),pitch


def palette(img,xy,pitch,modes=None):
    hsv = cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
    sample = np.zeros(img.shape[:2],np.uint8)
    for p in xy:
        cv2.circle(sample,tuple(p),round(.37*pitch),1,round(.13*pitch))
    h,s,v = hsv.transpose(2,0,1)
    mask = (s>135)&(v>32)
    hist = np.bincount(h[mask & (sample>0)],minlength=180)
    mass = sum(np.roll(hist,i) for i in range(-4,5))
    if modes is None:
        modes = []
        while mass.max()>max(hist.sum()*.05,len(xy)*6):
            k = int(mass.argmax())
            modes.append(k)
            mass[(np.arange(k-14,k+15))%180] = 0
    colors = np.zeros(h.shape,np.uint8)
    for i,k in enumerate(modes,1):
        colors[mask & (abs((h.astype(int)-k+90)%180-90)<10)] = i
    return colors,modes


def consensus(frames):
    # Allow a slight registration shift. A foreground crossing can hide a
    # wire in one frame, but the background is evidence against it.
    stack = np.stack(frames)
    out = np.zeros_like(stack[0])
    best = np.zeros_like(out)
    for k in range(1,int(stack.max())+1):
        support = np.stack([cv2.dilate((f==k).astype(np.uint8),np.ones((3,3),np.uint8))
                            for f in frames]).sum(axis=0)
        votes = (stack==k).sum(axis=0)
        take = (support>len(stack)//2)&(votes>best)
        out[take] = k
        best[take] = votes[take]
    return out


def sprites(frames,xy,boxes,pitch):
    groups = []
    for i,(x,y) in enumerate(xy):
        box = boxes[i]-[x,y,x,y]
        a,b,c,d = box
        patches = []
        for colors,at in frames:
            u,v = xy[at[i]]
            patch = colors[v+b:v+d+1,u+a:u+c+1]
            if patch.shape==(d-b+1,c-a+1):
                patches.append(patch)
        if not patches:
            return []
        img = consensus(patches)
        groups.append(extract(img,np.array([-a,-b]),[0,0,c-a,d-b],pitch))
    return groups


def stationary(frames,xy,arms,pitch):
    """Look for a stationary continuation beyond a proposed terminal,
    with clear space behind it. Merge nearby hypotheses for the same end."""
    fixed = consensus([img for img,_ in frames])
    proposals = []
    for group in arms:
        for hue,e,t in group:
            points = xy+e
            normal = np.array([-t[1],t[0]])
            def sample(start,stop):
                offsets = (np.linspace(start,stop,7)[:,None]*t)[:,None,:]
                offsets = offsets+np.linspace(-.021,.021,5)[:,None]*normal
                coords = np.rint(points[:,None]+offsets.reshape(-1,2)*pitch).astype(int)
                px,py = coords.transpose(2,0,1)
                return (fixed[py.clip(0,len(fixed)-1),px.clip(0,fixed.shape[1]-1)]==hue).mean(axis=1)
            score = sample(.02,.135) - sample(-.12,-.02)
            for a in np.where(score>.44)[0]:
                proposals.append((score[a],hue,points[a],-t))
    anchors = []
    for _,h,e,t in sorted(proposals,key=lambda row:-row[0]):
        if not any(h==g and np.linalg.norm(e-f)<pitch*.1 for g,f,_ in anchors):
            anchors.append((h,e,t))
    return anchors


def extract(colors,center,box,pitch):
    """Trace each saturated arm from the hub to a transverse end."""
    a,b,c,d = box
    if min(a,b)<0 or c>=colors.shape[1] or d>=colors.shape[0]:
        return []
    patch = colors[b:d+1,a:c+1].copy()
    x,y = center-[a,b]
    yy,xx = np.indices(patch.shape)
    dist = np.hypot(xx-x,yy-y)/pitch
    patch[dist<.30]=0
    tips = []
    for hue in np.unique(patch):
        if not hue:
            continue
        mask = (patch==hue).astype(np.uint8)
        mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        n,cc,stats,_ = cv2.connectedComponentsWithStats(mask)
        for j in range(1,n):
            if stats[j,-1]<pitch*pitch*.004:
                continue
            region = cc==j
            if dist[region].min()>.34 or dist[region].max()<.4:
                continue
            # Geodesic distance along the wire, including curved arms.
            start = region & (dist<.33)
            if not start.any():
                continue
            reach = start.astype(np.uint8)
            levels = np.zeros_like(cc)
            for step in range(1,int(pitch)):
                grown = cv2.dilate(reach,None) & region
                new = grown>reach
                if not new.any():
                    break
                levels[new]=step
                reach = grown
            top = levels.max()
            if top<.055*pitch:
                continue
            def avg(depth):
                sel = region & (levels>=top-depth)
                return np.array([xx[sel].mean()-x,yy[sel].mean()-y])
            end = avg(.032*pitch)
            delta = end-avg(.135*pitch)
            tangent = delta/max(np.linalg.norm(delta),.1)
            tips.append((int(hue),end+.016*pitch*tangent,tangent))
    return tips


def assign(xy,arms,pitch,anchors=(),seconds=10):
    """Maximize matched tips. A piece takes exactly one site and each tip
    supports at most one match, conditional on both endpoint placements."""
    from .ea_constraints import select
    n = len(xy)
    indices = np.arange(n*n).reshape(n,n)
    costs = [0.]*(n*n)
    bounds = [(row,1,1) for matrix in (indices,indices.T) for row in matrix]
    incident = defaultdict(list)
    choices = {}
    ports = [(i,k,*tip) for i,group in enumerate(arms) for k,tip in enumerate(group)]
    ports += [(n,k,*tip) for k,tip in enumerate(anchors)]
    for p,(i,k,h,e,t) in enumerate(ports):
        for j,l,g,f,u in ports[p+1:]:
            if i==j or h!=g or t@u>-.18:
                continue
            dist = cdist(xy+e, xy+f if j<n else [f])/pitch
            for a,b in zip(*np.where(dist<.115)):
                if j<n and a==b:
                    continue
                score = np.exp(-((dist[a,b]/.064)**2 + ((1+t@u)/.52)**2))
                if score<.08:
                    continue
                edge = len(costs)
                choices[edge] = (i,k,j,l,score)
                costs.append(-score)
                incident[i,k,a].append(edge)
                incident[j,l,b].append(edge)
    for (i,k,a),edges in incident.items():
        if i<n:
            edges.extend(np.delete(indices[i],a))
        bounds.append((edges,0,1))
    chosen = select(costs,bounds,seconds)
    if chosen is None:
        return None,[]
    return [next(a for a in range(n) if i*n+a in chosen) for i in range(n)], [
        choices[e] for e in sorted(chosen) if e in choices]
