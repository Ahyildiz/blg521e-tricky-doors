"""Finite-domain choices with cardinality constraints, ranked by cost."""
import re
import collections

import numpy as np


def select(costs, bounds, seconds=2):
    """Each bound gives (indices, minimum selected, maximum selected)."""
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import csc_matrix
    n = len(costs)
    rows, cols, lo, hi = [], [], [], []
    for indices, low, high in bounds:
        for j in set(indices):
            rows.append(len(lo))
            cols.append(j)
        lo.append(low)
        hi.append(high)
    a = csc_matrix((np.ones(len(cols)), (rows, cols)), shape=(len(lo), n))
    result = milp(costs, integrality=np.ones(n), bounds=Bounds(0, 1),
                  constraints=LinearConstraint(a, lo, hi), options={"time_limit":seconds})
    if result.x is None:
        return None
    mask = (result.x > .5).astype(int)
    counts = a @ mask
    if np.any(counts < lo) or np.any(counts > hi):
        return None
    return set(np.flatnonzero(mask).tolist())


def exclusions(text):
    """Extract explicitly prohibited shared lines and contacts, independent of piece type."""
    text = text.lower()
    if not re.search(r"\b(no|not|never|avoid|without|cannot|don't|mustn't)\b", text):
        return set()
    return {name for name, pattern in {
        "row": r"\b(rows?|horizont\w*|ranks?)\b",
        "col": r"\b(columns?|vertic\w*|files?)\b",
        "diag": r"\bdiagon\w*",
        "adj": r"\b(adjacent|neighbou?r\w*|touch\w*)\b",
    }.items() if re.search(pattern, text)}


def place(cells, occupied, fixed, rules):
    """Select a conflict-free subset with the same cardinality and minimal displacement count."""
    if not rules or not set(fixed) <= set(occupied) <= set(cells):
        return None
    slots = sorted(cells)
    lines = collections.defaultdict(list)
    bounds = [(range(len(slots)), len(occupied), len(occupied))]
    for i, (r,c) in enumerate(slots):
        if (r,c) in fixed:
            bounds.append(([i], 1, 1))
        if "row" in rules:
            lines["row",r].append(i)
        if "col" in rules:
            lines["col",c].append(i)
        if "diag" in rules:
            lines["sum",r+c].append(i)
            lines["diff",r-c].append(i)
        if "adj" in rules:
            for y in (r, r+1):
                for x in (c, c+1):
                    lines["block",y,x].append(i)
    bounds.extend((group, 0, 1) for group in lines.values() if len(group)>1)
    chosen = select([int(slot not in occupied) for slot in slots], bounds)
    return None if chosen is None else {slots[i] for i in chosen}
