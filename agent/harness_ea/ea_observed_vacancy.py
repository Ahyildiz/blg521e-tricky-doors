"""Reveal covered color goals on a graph by exploring with its vacant site."""
from collections import deque
import re

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .ea_observed_spatial import frame
from .ea_puzzle import Puzzles, solver
from .ea_visual_parts import play_area


def rails(img):
    h,w = img.shape[:2]
    gray = cv2.medianBlur(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),5)
    circles = cv2.HoughCircles(gray,cv2.HOUGH_GRADIENT,1.25,h*.068,param1=95,param2=55,
                              minRadius=round(h*.023),maxRadius=round(h*.105))
    if circles is None:
        return
    sites = [(x,y,r) for x,y,r in np.rint(circles[0]).astype(int) if play_area(x,y,w,h,r)]
    if not 4<=len(sites)<=12:
        return
    radius = np.median([r for x,y,r in sites])
    if any(abs(r-radius)>radius*.4 for x,y,r in sites):
        return
    xy = np.array([(x,y) for x,y,r in sites])
    graph = [set() for _ in xy]
    for i,p in enumerate(xy):
        for j,q in enumerate(xy[:i]):
            length = np.linalg.norm(q-p)
            if length<radius*2.6:
                continue
            shift = (q-p)*(1.25*radius/length)
            x,y = np.linspace(p+shift,q-shift,60).round().astype(int).T
            rgb = img[y,x]
            if np.mean((np.ptp(rgb,axis=1)<28)&(rgb.mean(1)>40))>.72:
                graph[i].add(j)
                graph[j].add(i)
    if all(graph):
        return xy,graph,round(radius*.44)


def read(img,xy,r):
    texture,colors = [],[]
    for x,y in xy:
        hsv = cv2.cvtColor(img[y-r:y+r,x-r:x+r],cv2.COLOR_BGR2HSV).reshape(-1,3)
        texture.append(hsv[:,2].std())
        hue,sat,val = hsv.astype(float).T
        weights = val*sat
        hue = np.angle(np.sum(weights*np.exp(1j*np.pi*hue/90)))*90/np.pi%180
        colors.append((float(hue),float(np.median(sat))))
    a,b = sorted(texture)[:2]
    if a<.65*b and b>20:
        return int(np.argmin(texture)),colors


def goals(pieces,targets):
    ids = sorted(pieces)
    costs = []
    for i in ids:
        row = []
        for j in range(len(targets)):
            delta = abs(pieces[i][0]-targets[j][0])
            row.append(min(delta,180-delta) + max(0,80-targets[j][1])*.35)
        costs.append(row)
    rows,cols = linear_sum_assignment(costs)
    goal = [-1]*len(targets)
    for i,j in zip(rows,cols):
        goal[j] = ids[i]
    return tuple(goal)


def search(graph,start,done,limit=150000):
    queue = deque([start])
    prev = {start:None}
    while queue and len(prev)<limit:
        state = queue.popleft()
        if done(state):
            path = []
            while prev[state] is not None:
                path.append(state.index(-1))
                state = prev[state]
            return path[::-1]
        hole = state.index(-1)
        for source in sorted(graph[hole]):
            out = list(state)
            out[hole],out[source] = state[source],-1
            child = tuple(out)
            if child not in prev:
                prev[child] = state
                queue.append(child)
    return None


@solver("*")
def observed_vacancy(ag,o,ms):
    if ms.get("_vacancy_epoch")==ag.epoch or not re.search(r"colou?r",ms.get("help",""),re.I):
        return o
    ms["_vacancy_epoch"] = ag.epoch
    img = frame(ag)
    parts = rails(img)
    if not parts:
        return o
    xy,graph,r = parts
    initial = read(img,xy,r)
    if not initial:
        return o
    hole,colors = initial
    pieces = {i:c for i,c in enumerate(colors) if i!=hole}
    targets = {hole:colors[hole]}
    state = list(range(len(xy)))
    state[hole] = -1
    view = o.view
    ag.emit("rails",sites=xy.tolist(),paths=list(map(sorted,graph)),vacant=hole,colors=colors)
    for _ in range(len(xy)*10):
        if o.view!=view or ag.remaining()<2 or Puzzles.engine_solved(ag):
            break
        if len(targets)<len(xy):
            path = search(graph,tuple(state),lambda s:s.index(-1) not in targets)
        else:
            goal = goals(pieces,targets)
            path = search(graph,tuple(state),lambda s:s==goal)
        if not path:
            break
        src = path[0]
        ag.lab.click(*map(int,xy[src]))
        ag.lab.wait(.72,floor=.35)
        for retry in range(3):
            o = ag.observe()
            if o.view!=view or Puzzles.engine_solved(ag):
                return ag.settle(max_s=2)
            obs = read(frame(ag),xy,r)
            if obs and obs[0]==src:
                break
            ag.lab.wait(.35)
        else:
            if not obs or obs[0]!=hole:
                break
            graph[hole].discard(src)
            graph[src].discard(hole)
            continue
        state[hole],state[src] = state[src],-1
        hole = src
        targets[hole] = obs[1][hole]
        ag.emit("vacancy",src=src,state=state,exposed=targets[hole],known=len(targets))
    return o
