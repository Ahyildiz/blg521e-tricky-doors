"""Discover repeated foreground parts and compatible locations from a single screen.

Keypoint translations vote for copies of the same object. A second pass masks
the common centre to find positions missing that object. No saved templates.
"""
from dataclasses import dataclass
import cv2
import numpy as np


def play_area(x, y, w, h, r=0):
    return r <= x < w-r and h*.11+r <= y < h*.85-r


def visual_target(pair, shape):
    """Normalized image coordinates. Reject the HUD, invalid and unbounded values."""
    if not isinstance(pair,(tuple,list)) or len(pair)!=2:
        return None
    if not all(type(n) in (float,int) and 0 <= n <= 1000 for n in pair):
        return None
    h,w=shape[:2]
    x,y = round(pair[0]*w/1000),round(pair[1]*h/1000)
    if not play_area(x,y,w,h,8):
        return None
    return dict(screen=[x,y],triangle=f"point_{x}_{y}",bbox=[x-12,y-12,x+12,y+12])


def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img.copy()


def _families(g):
    k, d = cv2.SIFT_create(nfeatures=4000, contrastThreshold=.045).detectAndCompute(g, None)
    if d is None or len(k) < 4:
        return []
    points = np.array([p.pt for p in k])
    families = []
    for group in cv2.BFMatcher().knnMatch(d, d, k=min(40,len(d))):
        z = np.array([points[m.trainIdx] for m in group if m.distance < 130
                      and abs(k[m.queryIdx].angle-k[m.trainIdx].angle) < 12])
        if len(z) < 4 or np.max(np.std(z, axis=0)) < 50:
            continue
        if np.min(np.linalg.norm(z[:,None]-z, axis=2)+np.eye(len(z))*1e4) < 30:
            continue
        families.append(z)
    return sorted(families, key=len, reverse=True)


def _align(ref, families):
    offsets = []
    for z in families:
        if len(z) < .6*len(ref):
            break
        diff = z[:,None]-ref
        shifts = diff[np.arange(len(z)), np.linalg.norm(diff, axis=2).argmin(1)]
        shift = np.median(shifts, axis=0)
        if np.linalg.norm(shift)<50 and (np.linalg.norm(shifts-shift,axis=1)<2).sum() >= .6*len(ref):
            offsets.append(shift)
    if len(offsets)<4:
        return None
    return np.int32(np.round(ref+np.median(offsets,axis=0)))


def _patch(g, p, r):
    x,y = p
    return g[y-r:y+r+1,x-r:x+r+1]


def _fit(g, p, tpl, margin=7):
    r = len(tpl)//2
    zone = _patch(g,p,r+margin)
    if zone.shape != (2*(r+margin)+1,)*2:
        return 0., tuple(p)
    _,score,_,(i,j) = cv2.minMaxLoc(cv2.matchTemplate(zone,tpl,cv2.TM_CCOEFF_NORMED))
    return score, (int(p[0]+i-margin), int(p[1]+j-margin))


@dataclass
class Parts:
    xy: list
    count: int
    template: np.ndarray
    radius: int

    def scores(self, img):
        g = _gray(img)
        return np.array([_fit(g,p,self.template)[0] for p in self.xy])

    def occupied(self, img):
        return set(np.flatnonzero(self.scores(img) >= .68).tolist())

    def controls(self):
        for i,(x,y) in enumerate(self.xy):
            r = self.radius
            yield dict(model='visual', triangle=f'visual_{i}', screen=[x,y],
                       bbox=[x-r,y-r,x+r,y+r])


def discover(img):
    g = _gray(img)
    h,w = g.shape
    g[:int(h*.11)] = 0
    g[int(h*.85):] = 0
    families = _families(g)
    seen = []
    for ref in families:
        if any(np.linalg.norm(ref[:,None]-prior,axis=2).min(1).mean()<35 for prior in seen):
            continue
        seen.append(ref)
        if len(seen)>10:
            break
        pts = _align(ref, families)
        if pts is None or not all(play_area(x,y,w,h,30) for x,y in pts):
            continue
        spacing = np.min(np.linalg.norm(pts[:,None]-pts,axis=2)+1e4*np.eye(len(pts)))
        r = int(np.clip(spacing*.14,9,20))
        # A strong keypoint may belong to the support, including vacant sites.
        # Select the most common central appearance, independent of detection order.
        median = np.uint8(np.median([_patch(g,p,r) for p in pts],axis=0))
        seed = max(pts,key=lambda p:_fit(g,p,median,3)[0])
        tpl = _patch(g,seed,r)
        fits = [_fit(g,p,tpl,9) for p in pts]
        points = [p for score,p in fits if score >= .72]
        if len(points)<max(4,.6*len(pts)):
            continue
        # Common outer frame can remain visible at an empty destination.
        rad = min(int(spacing*.39),2*r+4)
        if not all(play_area(x,y,w,h,rad) for x,y in points):
            continue
        ring = np.uint8(np.median([_patch(g,p,rad) for p in points],axis=0))
        mask = np.ones_like(ring)
        cv2.circle(mask,(rad,rad),int(r*1.25),0,-1)
        corr = cv2.matchTemplate(g,ring,cv2.TM_CCOEFF_NORMED,mask=mask)
        corr[~np.isfinite(corr)] = 0
        maxima = cv2.dilate(corr,np.ones((rad,rad),np.uint8))
        extra = []
        for y,x in np.argwhere((corr==maxima)&(corr>.64)):
            p = int(x+rad),int(y+rad)
            if play_area(*p,w,h,rad) and min(np.linalg.norm(np.subtract(p,q)) for q in points+extra)>rad*1.5:
                extra.append(p)
                if len(extra)>len(points):
                    break
        if len(extra)>len(points):
            continue
        for p in extra[:]:
            if _fit(g,p,tpl)[0] >= .68:
                points.append(p)
                extra.remove(p)
        return Parts(points+extra,len(points),tpl.copy(),r)
    return None
