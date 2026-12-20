from . import ea_native as N

def gf2_solve(cols, target):
    """cols: list of sets (flip sets per control); target: set of keys to flip. Returns list of control indices or
    None. Plain elimination over bit vectors."""
    keys = sorted(set().union(target, *cols), key=str)
    n = len(cols)
    rows = []
    for k in keys:
        r = 0
        for j, c in enumerate(cols):
            if k in c:
                r |= 1 << j
        rows.append([r, 1 if k in target else 0])
    piv = []
    ri = 0
    for j in range(n):
        p = next((i for i in range(ri, len(rows)) if rows[i][0] >> j & 1), None)
        if p is None:
            continue
        rows[ri], rows[p] = rows[p], rows[ri]
        for i in range(len(rows)):
            if i != ri and rows[i][0] >> j & 1:
                rows[i][0] ^= rows[ri][0]
                rows[i][1] ^= rows[ri][1]
        piv.append(j)
        ri += 1
    if any(r[0] == 0 and r[1] for r in rows):
        return None
    x = 0
    for i, j in enumerate(piv):
        if rows[i][1]:
            x |= 1 << j
    return [j for j in range(n) if x >> j & 1]

def _commit(ag, view, ms, ctrls, flips, read_bits, goal_bits):
    """State matches the goal but the board is still open: the board waits for a confirm press (a start / enter /
    power button that toggles no bit). Press each control that changed nothing while probing, once, and check."""
    lab = ag.lab
    active = {id(c) for c, _ in flips}
    for c in ctrls:
        if id(c) in active:
            continue
        if not N.safe_click(lab, *N.xy(c)):
            continue
        lab.wait(0.6, floor=0.4)
        o2 = ag.observe()
        if o2.view != view or N.solved_flag(lab):
            ms["native_toggle"] += f", confirmed with {c.get('triangle')}"
            ag.say(f"  native_toggle: goal pattern confirmed with {c.get('triangle')}")
            return ag.settle(o2, max_s=3.0)
        if read_bits(lab) != goal_bits(lab):
            ms["native_toggle"] += f", {c.get('triangle')} left the goal pattern"
            return None
    ms["native_toggle"] += ", goal pattern but no confirm press closed the board"
    # the engine compares only while some other condition holds (spec 2026-12-11 microwave: "gated by the active
    # interaction state"): the goal is right but something elsewhere is missing. Park the board now; a later visit
    # re-runs the check (_recheck) once the world changed.
    _park_gated(ms)
    ms["nt_goal_gated"] = True
    return None

def _park_gated(ms):
    """Park once per board (and never on a deep visit): a wrong goal reading must not lock out the other solvers."""
    ms["nt_gated_n"] = ms.get("nt_gated_n", 0) + 1
    if ms["nt_gated_n"] <= 1 and not ms.get("deep"):
        ms["gated"] = True
