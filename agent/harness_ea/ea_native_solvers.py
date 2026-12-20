"""Register observation-based solver families in dispatch order."""
import functools
from . import ea_puzzle, ea_sliders, ea_observed_toggle, ea_realtime, ea_clue_setting, ea_wander
NATIVE = ("native_realtime",)
CLUE_TYPES = {"code_entry", "sequence_press", "rings_dials", "memory_sequence"}

def _guard(fn):
    @functools.wraps(fn)
    def run(ag, o, ms):
        if any(label in CLUE_TYPES for label, _ in ms.get("style") or []):
            return o
        return fn(ag, o, ms)
    return run

def _front():
    lst = [(_guard(f) if f.__name__ in NATIVE and not hasattr(f, "__wrapped__") else f)
           for f in ea_puzzle.SOLVERS.get("*", [])]
    nat = sorted((f for f in lst if f.__name__ in NATIVE), key=lambda f: NATIVE.index(f.__name__))
    rest = [f for f in lst if f.__name__ not in NATIVE]
    # the general clue-setting solver goes right after the native solvers (before the slower clue loops)
    ea_puzzle.SOLVERS["*"] = nat + [f for f in rest if f.__name__ in ("sliders", "clue_setting")] +         [f for f in rest if f.__name__ not in ("sliders", "clue_setting")]


_front()
