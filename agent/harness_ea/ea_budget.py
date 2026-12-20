"""Cooperative per-visit deadline for long chains of model and lab actions."""
from contextlib import contextmanager
from contextvars import ContextVar
import time

_deadline = ContextVar("visit_deadline", default=float("inf"))


class VisitExpired(BaseException):
    """Handled by the board dispatcher, outside solver-level exception retries."""


def seconds_left():
    remaining = _deadline.get() - time.monotonic()
    if remaining <= 0:
        raise VisitExpired()
    return remaining


def extend(seconds):
    """Leave at least this many seconds from now on the running visit. Only for a board that is making progress; the
    caller keeps it inside the run. The end of visit() restores whatever applied before it."""
    _deadline.set(max(_deadline.get(), time.monotonic() + seconds))


@contextmanager
def visit(seconds):
    token = _deadline.set(min(_deadline.get(), time.monotonic()+max(0.,seconds)))
    try:
        seconds_left()
        yield
    finally:
        _deadline.reset(token)
