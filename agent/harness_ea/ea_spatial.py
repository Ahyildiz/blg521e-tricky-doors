"""Learn visual relationships from interventions and plan collision-free arrangements."""
from functools import lru_cache
import time

import cv2
import numpy as np

from .ea_untangle import cross, moves


def coverage(diff, p, q, radius):
    """Fraction of the interior strip between two objects changed by an action."""
    d = np.subtract(q,p)
    length = np.linalg.norm(d)
    if length < 4*radius:
        return 0.
    d = d / length
    mid = np.linspace(p+d*radius*1.8, q-d*radius*1.8, 80)
    normal = np.array([-d[1],d[0]])
    line = np.int32(np.round(mid[:,None]+np.linspace(-.21,.21,9)[None,:,None]*radius*normal))
    return float((diff[line[:,:,1],line[:,:,0]]>30).mean())


class Relations:
    def __init__(self, parts):
        self.parts = parts
        self.at = dict(enumerate(range(parts.count)))
        self.evidence = {}

    def update(self, before, after, item, dest):
        """Update only for a verified single transfer. Keep identities through moves."""
        xy = self.parts.xy
        if dest in self.at.values() or dest not in range(len(xy)):
            return False
        new = {**self.at, item:dest}
        if self.parts.occupied(after) != set(new.values()):
            return False
        diff = cv2.absdiff(before,after).max(2)
        for other,site in self.at.items():
            if other != item:
                pair = tuple(sorted((item,other)))
                self.evidence.setdefault(pair,[]).extend(
                    coverage(diff,xy[a],xy[site],self.parts.radius) for a in (self.at[item],dest))
        self.at = new
        return True

    def links(self):
        return sorted(pair for pair,v in self.evidence.items() if len(v)>=4 and np.mean(v)>.45)


def arrange(xy, start, links, clearance, deadline, rejected=(), max_nodes=300000):
    """Assign distinct sites under line/line and point/line separation constraints.

    Cache incompatible site combinations. Start with the most constrained
    objects and prefer keeping existing placements. Bound both effort and time.
    """
    neighbours = {i:set() for i in start}
    for i,j in links:
        neighbours[i].add(j)
        neighbours[j].add(i)
    order = []
    while len(order)<len(start):
        order.append(max((i for i in start if i not in order),
                         key=lambda i:(len(neighbours[i]),len(neighbours[i].intersection(order)))))
    candidates = {i:sorted(range(len(xy)),key=lambda s:s!=start[i]) for i in order}
    placed,used,segments = {},set(),[]
    nodes = 0

    @lru_cache(None)
    def near(i, a, b):
        if i in (a,b):
            return False
        p,u,v = xy[i],xy[a],xy[b]
        dx,dy = v[0]-u[0],v[1]-u[1]
        x,y = p[0]-u[0],p[1]-u[1]
        l2 = dx*dx+dy*dy
        return 0 < x*dx+y*dy < l2 and (x*dy-y*dx)**2 < clearance**2*l2

    @lru_cache(None)
    def intersects(a,b,c,d):
        return cross(xy[a],xy[b],xy[c],xy[d])

    def search(depth):
        nonlocal nodes
        nodes += 1
        if nodes>max_nodes or (nodes%256==1 and time.time()>=deadline):
            raise TimeoutError
        if depth==len(order):
            return placed not in rejected
        item = order[depth]
        adjacent = [placed[j] for j in neighbours[item] if j in placed]
        for s in candidates[item]:
            if s in used or any(near(s,a,b) for a,b in segments):
                continue
            if any(any(near(p,s,t) for p in used) or any(intersects(s,t,a,b) for a,b in segments)
                   for t in adjacent):
                continue
            placed[item]=s
            used.add(s)
            n=len(segments)
            segments.extend((s,t) for t in adjacent)
            if search(depth+1):
                return True
            del segments[n:]
            used.remove(s)
            del placed[item]
        return False
    try:
        return dict(placed) if search(0) else None
    except TimeoutError:
        return None
