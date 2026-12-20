"""Learn fixed rearrangements from repeated observations, including duplicate values.

A model maps each destination to a source. Observations constrain candidate
sources by intersecting equal-value sets, then require a one-to-one assignment.
Ambiguities outside the observed changes are rechecked during execution.
"""
from collections import Counter, deque
from itertools import count
import heapq
import time


def apply(state, effect):
    return tuple(state[i] for i in effect)


class Effects:
    def __init__(self):
        self.samples = {}
        self.conflicts = set()

    def observe(self, key, old, new):
        old, new = tuple(old), tuple(new)
        if len(old) < 2 or Counter(old) != Counter(new):
            return None
        pairs = self.samples.setdefault(key, [])
        if (old, new) not in pairs:
            pairs.append((old, new))
        # Equal columns identify indistinguishable pieces. Keep probing until
        # the signatures separate, instead of inventing identities.
        src = list(zip(*(a for a, _ in pairs)))
        dst = list(zip(*(b for _, b in pairs)))
        if Counter(src) != Counter(dst):
            self.conflicts.add(key)
            return None
        if key in self.conflicts:
            return None
        lookup = {v:i for i,v in enumerate(src)}
        # Unchanged duplicate columns can be fixed provisionally. All moved
        # columns must be uniquely identifiable. Recheck at execution time.
        effect = []
        times = Counter(src)
        for i,v in enumerate(dst):
            if v == src[i]:
                effect.append(i)
            elif times[v] == 1:
                effect.append(lookup[v])
            else:
                return None
        return tuple(effect) if len(set(effect))==len(src) and any(i!=j for i,j in enumerate(effect)) else None


def distance(state, groups, required):
    errors = sum(state[i]!=want for i,want in required.items())
    for group in groups:
        errors += len(group) - max(Counter(state[i] for i in group).values())
    return errors


def plan(start, effects, groups=(), required=None, seconds=4., limit=90000):
    """Best-first graph search over reachable states with partial goals."""
    required = required or {}
    if not groups and not required:
        return None
    start = tuple(start)
    if not distance(start, groups, required):
        return []
    if not effects:
        return None
    clock = time.monotonic
    until = clock()+seconds
    order = count()
    frontier = [(0,0,next(order),start)]
    parent = {start:None}
    cost = {start:0}
    while frontier and len(parent)<limit and clock()<until:
        _,g,_,state = heapq.heappop(frontier)
        if cost[state]!=g:
            continue
        if not distance(state,groups,required):
            path = deque()
            while parent[state]:
                state,key = parent[state]
                path.appendleft(key)
            return list(path)
        for key,effect in effects.items():
            nxt = apply(state,effect)
            if cost.get(nxt,limit) <= g+1:
                continue
            parent[nxt] = state,key
            cost[nxt] = g+1
            h = distance(nxt,groups,required)
            heapq.heappush(frontier,(g+1+1.6*h,g+1,next(order),nxt))
    return None
