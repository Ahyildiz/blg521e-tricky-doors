"""Compare a printed or illuminated sequence with observed image options.

No OCR or fixed colour, character set, coordinates or answer key. Each row of
options belongs to one action, in the spatial order inferred by the caller.
"""
import cv2
import numpy as np


def descriptor(mask):
    """Soft foreground occupancy tolerates different stroke widths and broken lines."""
    x, y, w, h = cv2.boundingRect(mask)
    if min(w, h) < 3:
        return None
    a = cv2.resize(mask[y:y+h, x:x+w].astype(np.float32), (40, 40), interpolation=cv2.INTER_AREA)
    a = cv2.GaussianBlur(a, (0, 0), 2.8)
    a -= a.mean()
    norm = np.linalg.norm(a)
    return (a / norm).ravel() if norm > .01 else None


def option_features(tiles):
    # Shared decoration stays fixed. Only retain contrasting marks in the changing area.
    imgs = np.stack([cv2.cvtColor(t, cv2.COLOR_BGR2GRAY) for t in tiles])
    span = np.ptp(imgs, axis=0)
    moving = span > max(50, .55 * float(np.percentile(span, 99)))
    if not moving.any():
        return None
    threshold, _ = cv2.threshold(imgs[:, moving], 0, 255, cv2.THRESH_OTSU)
    ink = imgs > threshold
    if ink[:, moving].mean() > .5:
        ink = ~ink
    masks = (ink & moving).astype(np.uint8)
    # Reject motion along surrounding frames. Interior marks contrast with the local substrate.
    bright = np.mean(imgs[:, moving]) > threshold
    substrate = imgs.max(axis=0) > threshold if bright else imgs.min(axis=0) <= threshold
    safe = cv2.erode(substrate.astype(np.uint8), np.ones((9, 9), np.uint8))
    masks &= safe
    feats = []
    for m in masks:
        clean = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        _, ids, stats, _ = cv2.connectedComponentsWithStats(clean)
        sizes = stats[:, 4]
        sizes[0] = 0
        feats.append(descriptor((sizes[ids] > max(4, .04 * sizes.max())).astype(np.uint8)))
    if any(f is None for f in feats):
        return None
    return np.stack(feats)


def sequences(image, n, options=None):
    """Propose rows or columns of repeated high-contrast marks at a common scale."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    for binary in ((hsv[:, :, 1] > 150) & (hsv[:, :, 2] > 190), gray > 210, gray < 45):
        _, lab, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8))
        areas = stats[:, 4]
        valid = np.flatnonzero((areas > 10) & (areas < gray.size * .6 / n))
        valid = valid[valid != 0]
        if not len(valid) or len(valid) > 1500:
            continue
        for scale in np.unique(np.round(np.log2(areas[valid]))):
            ids = valid[(areas[valid] >= 2**(scale-1)) & (areas[valid] <= 2**(scale+1))]
            if not n <= len(ids) <= 100*n:
                continue
            lookup = np.zeros(len(areas), np.uint8)
            lookup[ids] = 1
            mask = lookup[lab]
            x, y, w, h = cv2.boundingRect(mask)
            if max(w, h) < 1.3 * min(w, h):
                continue
            crop = mask[y:y+h, x:x+w]
            axis = int(w >= h)
            lines = np.flatnonzero(crop.any(axis=1-axis))
            if len(lines) < n:
                continue
            # Jointly choose whitespace boundaries and matching shapes when spacing varies.
            boundaries = np.r_[0, lines[1:][np.diff(lines) > 1], crop.shape[axis]]
            if options is not None and n < len(boundaries) <= 8*n+1:
                seq = partition(crop, axis, boundaries, options)
                if seq:
                    yield seq
            # Fit equal spacing to occupied scan lines, rather than assuming identical glyph widths.
            centres = (np.arange(n) + .5) * crop.shape[axis] / n
            for _ in range(6):
                labels = np.argmin(abs(lines[:, None] - centres), axis=1)
                if len(np.unique(labels)) < n:
                    break
                centres = np.array([lines[labels == i].mean() for i in range(n)])
            else:
                cuts = np.round((centres[1:] + centres[:-1]) / 2).astype(int)
                # Never cut through a mark if a nearby blank column or row exists.
                gaps = np.flatnonzero(~crop.any(axis=1-axis))
                if len(gaps):
                    for j, cut in enumerate(cuts):
                        nearest = gaps[np.argmin(abs(gaps - cut))]
                        if abs(nearest - cut) < .22 * crop.shape[axis] / n:
                            cuts[j] = nearest
                if np.any(np.diff(cuts) <= 0):
                    continue
                parts = np.split(crop, cuts, axis=axis)
                if min(p.sum() for p in parts) < .25 * mask.sum() / n:
                    continue
                features = [descriptor(p) for p in parts]
                if all(f is not None for f in features):
                    yield features


def partition(crop, axis, boundaries, options):
    """Best score for each prefix ending at a blank line, in reading order."""
    width = crop.shape[axis] / len(options)
    best = {0: (0., [])}
    for i, choices in enumerate(options):
        nxt = {}
        for start, (score, prefix) in best.items():
            for end in boundaries:
                if end - start < .4 * width or end - start > 1.65 * width:
                    continue
                if (i == len(options)-1) != (end == boundaries[-1]):
                    continue
                part = crop[:, start:end] if axis else crop[start:end]
                feature = descriptor(part)
                if feature is None:
                    continue
                value = score + float(max(choices @ feature)) - .15 * abs((end-start) / width - 1)
                if end not in nxt or nxt[end][0] < value:
                    nxt[end] = (value, prefix + [feature])
        best = nxt
    return best.get(boundaries[-1], (0, []))[1]


def rank_sequences(image, rows, limit=6):
    if len(rows) < 2 or any(len(row) < 2 for row in rows):
        return []
    options = [option_features(row) for row in rows]
    if any(opt is None for opt in options):
        return []
    plans = {}
    for symbols in sequences(image, len(rows), options):
        beam = [(0., ())]
        for f, opt in zip(symbols, options):
            scores = opt @ f
            beam = sorted(((s + float(v), path + (i,)) for s, path in beam
                           for i, v in enumerate(scores)), reverse=True)[:limit]
        for total, path in beam:
            score = total / len(rows)
            if score >= .45:
                plans[path] = max(score, plans.get(path, 0))
    return [(round(s, 3), list(p)) for p, s in sorted(plans.items(), key=lambda t: -t[1])[:limit]]
