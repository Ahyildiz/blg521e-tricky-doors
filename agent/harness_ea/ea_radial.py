"""Read repeated circular objects with a projecting mark and rank dial settings."""
import itertools

import cv2
import numpy as np


def grids(circles,rows,cols):
    n = rows*cols
    if not 2<=n<=12:
        return
    seen = set()
    for i,(x,y,r) in enumerate(circles):
        dist = np.hypot(circles[:,0]-x,circles[:,1]-y)
        ids = [j for j in dist.argsort() if .8<circles[j,2]/r<1.25][:n]
        key = tuple(sorted(ids))
        if key in seen or len(ids)!=n:
            continue
        seen.add(key)
        grid = circles[ids]
        grid = grid[grid[:,1].argsort()].reshape(rows,cols,3)
        grid = np.array([row[row[:,0].argsort()] for row in grid])
        if max(np.ptp(grid[:,:,0],axis=0).max(),np.ptp(grid[:,:,1],axis=1).max())>r*.65:
            continue
        gaps = np.r_[np.diff(grid[:,:,0],axis=1).ravel(),np.diff(grid[:,:,1],axis=0).ravel()]
        if gaps.min()<r*2.35 or gaps.max()>r*8:
            continue
        yield grid.reshape(n,3)


def peak(gray,x,y,r):
    """Tangential edges on the outside of a rim vote for the direction of a tab."""
    ang = np.deg2rad(np.arange(360))
    lengths = r*np.linspace(1.32,1.76,27)[:,None]
    xx = np.rint(x+np.sin(ang)*lengths).astype(int)
    yy = np.rint(y-np.cos(ang)*lengths).astype(int)
    if xx.min()<0 or yy.min()<0 or yy.max()>=len(gray) or xx.max()>=gray.shape[1]:
        return None
    samples = gray[yy,xx].astype(float)
    edges = abs(np.roll(samples,1,axis=1)-np.roll(samples,-1,axis=1)).mean(axis=0)
    smooth = sum(np.roll(edges,i) for i in range(-11,12))
    strength = smooth.max()/max(smooth.mean(),1)
    if strength<2.5:
        return None
    return int(smooth.argmax()),float(strength)


def directions(img,rows,cols):
    h,w = img.shape[:2]
    gray = cv2.medianBlur(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),5)
    circles = cv2.HoughCircles(gray,cv2.HOUGH_GRADIENT,1.25,h*.047,param1=88,param2=45,
                               minRadius=round(h*.018),maxRadius=round(h*.088))
    if circles is None:
        return
    sites = np.array([(x,y,r) for x,y,r in circles[0] if .1*h+r<y<.86*h-r and r<x<w-r])
    if len(sites)<rows*cols:
        return
    candidates = []
    for group in grids(sites,rows,cols):
        marks = [peak(gray,*site) for site in group]
        if all(marks):
            candidates.append((min(s for _,s in marks),[a for a,_ in marks]))
    if candidates:
        return max(candidates)[1]


def settings(marks,available,limit=10):
    """Rank by circular residual across all controls, including simultaneous ambiguities."""
    if len(marks)!=len(available) or len(marks)>12:
        return []
    beam = [(0,[])]
    for angle,states in zip(marks,available):
        choices = [(abs((s-angle+180)%360-180),i) for i,s in enumerate(states)]
        if not choices:
            return []
        smallest = min(choices)[0]
        beam = sorted((cost+d*d,path+[i]) for cost,path in beam for d,i in choices
                      if d<=smallest+40)[:limit]
    return [path for _,path in beam]
