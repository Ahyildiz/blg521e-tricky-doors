"""Bounded search on a product of independently learned finite domains."""
from math import prod


def search_cost(sizes, speed, remaining, mode="auto", limit=512, early=False):
    """Estimated seconds to cover the entire product, or None if this pass should skip it."""
    if mode == "off" or (early and mode == "fallback") or not sizes or min(sizes) < 2:
        return None
    count = prod(sizes)
    if count > limit:
        return None
    # One click, animation wait, observations and image verification per step.
    estimate = (count - 1) * (.30 + max(.16, .5 / max(.1, speed)))
    if estimate + 3 > remaining or (early and mode == "auto" and estimate > 180):
        return None
    return estimate


def walk(sizes, initial, limit=512):
    """Generate (action, predicted state) with one increment per new assignment.

    A carry advances the next variable without resetting the faster ones.
    Each slice starts at its predecessor's endpoint. Every coordinate wraps.
    """
    if len(sizes)!=len(initial) or not sizes or min(sizes)<2 or prod(sizes)>limit:
        return
    if any(not 0<=s<n for s,n in zip(initial,sizes)):
        return
    state=list(initial)
    for i in range(1,prod(sizes)):
        for axis,n in enumerate(sizes):
            if i%n:
                state[axis]=(state[axis]+1)%n
                yield axis, tuple(state)
                break
            i//=n
