"""observed_toggle: binary toggle boards solved from what the agent observes, with no static board description.

Inputs (all live): the board's current instruction text, its clickable controls, raw engine-state byte dumps taken
before/after each press (including nested record buffers read in full), screen captures for polarity, and the
game's own completion signal. Nothing about the board class, layout, number of controls/lights or target pattern
is encoded or loaded (no census, no codex_classes.json, no saved answer).

  1. Objective from the instruction: "light / turn on ... all" -> every light on; "turn off / put out" -> all off.
  2. Effects: press each control once; every byte that changes and only ever takes two values is a candidate bit.
     Bytes with identical press signatures are one light (a light can be stored as a flag and a sprite frame).
  3. Polarity: which of a bit's two values means "lit" is taken from the screen (changed pixels get brighter when
     more bits went to their high value), else from the instruction order (high first, then low).
  4. Plan: Gaussian elimination over GF(2) (ea_native_toggle.gf2_solve). Every planned press is checked against the
     model; a press whose observed flips differ replaces its learnt column (online correction) and the plan is redone.
  5. Success is only what the game says: the board closes or the engine's task list reports the win. A goal pattern
     that leaves the board open gets one confirm pass (controls that flipped nothing), else the other polarity.
"""
import re
import time

from . import ea_native as N
from .ea_native_toggle import gf2_solve, _commit
from .ea_puzzle import solver

OFF_RE = re.compile(r"(?i)\b(turn(ed)?\s+off|switch(ed)?\s+off|put\s+out|extinguish|darken|unlit|deactivat|"
                    r"disabl|no\s+light|all\s+(the\s+)?\w*\s*(are\s+)?off)")
ON_RE = re.compile(r"(?i)\b(light(\s+up)?\s+(all|every|each)|lit|illuminat|turn(ed)?\s+on|switch(ed)?\s+on|"
                   r"ignit|activat|glow|all\s+(the\s+)?\w*\s*(are\s+)?on\b|lights?\b)")
ALL_RE = re.compile(r"(?i)\b(all|every|each|whole|entire)\b")
MAX_NESTED = 8192
BUDGET_S = 150


def instruction_goal(text):
    """'all_on' / 'all_off' / None from the board's own instruction. Off-words win ("turn off the lights")."""
    t = text or ""
    if OFF_RE.search(t):
        return "all_off"
    if ON_RE.search(t):
        return "all_on"
    return None


def state_bytes(lab):
    """{key: byte} over the object dump, vector buffers and nested element buffers. Nested buffers the dump cuts
    short (inner vectors are dumped to 256 bytes) are read in full through the read-only peek."""
    s = N.snap_fast(lab)
    out = {}
    for i, b in enumerate(s.raw):
        out[("o", i)] = b
    for off, v in s.vec.items():
        for i, b in enumerate(v["raw"]):
            out[("v", off, i)] = b
        for j, e in enumerate(v["elems"]):
            b = e["raw"]
            n = e.get("len") or 0
            if isinstance(n, int) and len(b) < n <= MAX_NESTED and e.get("ptr"):
                try:
                    full = N.peek(lab, s, e["ptr"], n)
                except Exception:  # noqa: BLE001
                    full = None
                if full:
                    b = full
            for i, x in enumerate(b):
                out[("e", off, j, i)] = x
    return out


def _noise(lab, n=3, gap=0.25):
    snaps = [state_bytes(lab)]
    for _ in range(n - 1):
        time.sleep(gap)
        snaps.append(state_bytes(lab))
    bad = set()
    for a, b in zip(snaps, snaps[1:]):
        bad |= {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    return bad


def _gray(ag):
    try:
        import cv2
        img = cv2.imread(ag.lab.observe(settle=False)["image_path"])
        return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype("int16")
    except Exception:  # noqa: BLE001
        return None


def brightness_change(g0, g1, thr=24):
    """Mean grey-level change over the pixels that changed (positive = the changed area got brighter)."""
    if g0 is None or g1 is None or g0.shape != g1.shape:
        return 0.0
    d = g1 - g0
    m = abs(d) > thr
    n = int(m.sum())
    return float(d[m].mean()) if n > 30 else 0.0


def build_model(flips, dom):
    """flips: [(control, {key: (before, after)})]; dom: key -> set of values seen.
    Returns (groups, cols, hi): groups = list of key lists (one light each, representative first), cols[j] = set of
    group indices control j flips, hi[key] = the larger of its two values."""
    keys = sorted((k for k, v in dom.items() if len(v) == 2), key=str)
    hi = {k: max(dom[k]) for k in keys}
    sig = {}
    for k in keys:
        s = frozenset(j for j, (_, d) in enumerate(flips) if k in d)
        if s:
            sig.setdefault(s, []).append(k)
    groups = []
    for s, ks in sorted(sig.items(), key=lambda x: str(x[1][0])):
        # a bool flag (values 0/1) is the clearest representative of a light
        ks.sort(key=lambda k: (dom[k] != {0, 1}, str(k)))
        groups.append(ks)
    cols = [set() for _ in flips]
    for g, ks in enumerate(groups):
        for j, (_, d) in enumerate(flips):
            if ks[0] in d:
                cols[j].add(g)
    return groups, cols, hi


def bits_of(state, groups, hi):
    return [1 if state.get(ks[0]) == hi[ks[0]] else 0 for ks in groups]


def global_groups(cols):
    """Groups flipped by every active control (a press counter / turn parity, not a light)."""
    active = [c for c in cols if c]
    if len(active) < 4:
        return set()
    return set.intersection(*[set(c) for c in active])


def plan(cols, bits, target, skip=()):
    need = {g for g, b in enumerate(bits) if b != target[g] and g not in skip}
    if not need:
        return []
    cols2 = [{g for g in c if g not in skip} for c in cols]
    return gf2_solve(cols2, need)


def banner(gray):
    if gray is None:
        return False
    h,w = gray.shape
    band = gray[:round(h*.08),round(w*.10):round(w*.90)]
    return bool(band.size and (band<35).mean()>.72 and (band>175).mean()>.006)


def refusal(ag,gray,instruction=""):
    """A moving control can still have a visible prerequisite."""
    cm = ag.clue_memory()
    if not cm:
        return None
    import cv2
    band = gray[:round(len(gray)*.16)].astype("uint8")
    message = cm.vlm.ask(
        f'Current operation: {instruction}\nRead the top banner. Does it explicitly say '
        'a prerequisite is missing, required information is still unknown, or a DIFFERENT '
        'operation must be performed first? '
        'A wrong move, repetition of the current goal or clue alone is not a prerequisite. '
        'Return JSON {"blocked":true or false,"text":"exact visible message or empty"}.',
        [cv2.cvtColor(band,cv2.COLOR_GRAY2BGR)],width=1280,max_tokens=140,tag="prerequisite")
    if isinstance(message,dict) and message.get("blocked") is True:
        text = message.get("text")
        if isinstance(text,str) and len(text.strip())>=6:
            return text.strip()


def park_warning(ag,ms,gray,obs):
    if not banner(gray):
        return False
    reason = refusal(ag,gray,ms.get("help",""))
    if not reason:
        return False
    ms["gated"] = True
    ms["gate_sig"] = tuple(sorted(obs.inv or {}))
    ms["warning"] = reason
    ag.emit("visible_prerequisite",view=obs.view,message=reason)
    return True


def button_levels(gray, points):
    """Local luminance at a set of known click locations, scaled to spacing."""
    import math
    if gray is None:
        return None
    values = []
    for i, p in enumerate(points):
        x,y = map(round,p)
        spacing = min(math.dist(p,q) for j,q in enumerate(points) if i!=j)
        r = min(48, int(.4*spacing))
        if r<5 or y-r<0 or x-r<0 or y+r>gray.shape[0] or x+r>gray.shape[1]:
            return None
        values.append(float(gray[y-r:y+r,x-r:x+r].mean()))
    return values


def light_model(rows):
    """Infer each lamp's threshold and measured changes from one probe per control."""
    if not rows or any(r is None or len(r)!=len(rows)-1 for r in rows):
        return None
    thresholds = []
    for values in zip(*rows):
        low,high = min(values), max(values)
        if high-low < 22 or any(min(v-low,high-v) > .32*(high-low) for v in values):
            return None
        thresholds.append((low+high)/2)
    states = [[int(v>t) for v,t in zip(row,thresholds)] for row in rows]
    cols = [{j for j,(x,y) in enumerate(zip(a,b)) if x!=y} for a,b in zip(states,states[1:])]
    if not all(cols):
        return None
    return thresholds,cols,states[-1]


def apply_lights(ag, o, ctrls, points, rows, goal, deadline):
    model = light_model(rows)
    if not model:
        ag.emit("light_abstain",controls=len(ctrls))
        return None
    thresholds,cols,bits = model
    target = [int(goal=="all_on")]*len(bits)
    solution = plan(cols,bits,target)
    ag.emit("light_plan",outputs=len(bits),presses=None if solution is None else len(solution))
    if not solution:
        return None
    lab = ag.lab
    for j in solution:
        if time.time() >= deadline or not N.safe_click(lab,*points[j]):
            return ag.observe()
        lab.wait(.6,floor=.22)
        lab.move(6,512)
        expected = [v ^ int(i in cols[j]) for i,v in enumerate(bits)]
        for _ in range(3):
            after = ag.observe()
            if after.view!=o.view or N.solved_flag(lab):
                return ag.settle(after,max_s=3)
            values = button_levels(_gray(ag),points)
            if values is not None and [int(v>t) for v,t in zip(values,thresholds)] == expected:
                break
            time.sleep(.15)
        else:
            ag.emit("light_mismatch",control=j)
            return after
        bits = expected
    return ag.settle(max_s=3)


@solver("*")
def observed_toggle(ag, o, ms):
    view, lab = o.view, ag.lab
    goal = instruction_goal(ms.get("help") or "")
    top = (ms.get("style") or [("", 0)])[0][0]
    # probing presses every control once, so without an on/off objective in the instruction it only runs where the
    # task type itself says toggle board
    if goal is None and top != "lights_toggle":
        ms["observed_toggle"] = f"skipped (instruction names no on/off goal, style {top})"
        return o
    ctrls = N.controls(lab)
    if not 2 <= len(ctrls) <= 64:
        ms["observed_toggle"] = f"{len(ctrls)} controls"
        return o
    t0 = time.time()
    noise = _noise(lab)
    cur = state_bytes(lab)
    flips, armed = [], False
    points = [N.xy(c) for c in ctrls] if goal and top=="lights_toggle" else []
    if points:
        lab.move(6,512)
        lab.wait(.45)
    g_prev = _gray(ag)
    rows = [button_levels(g_prev,points)] if points else []
    checked = banner(g_prev)
    if checked and park_warning(ag,ms,g_prev,o):
        return o
    pol_votes = []
    for c in ctrls:
        if time.time() - t0 > BUDGET_S * 0.6:
            break
        d = {}
        for _ in range(1 if armed else 2):
            if not N.safe_click(lab, *N.xy(c)):
                break
            lab.wait(0.45)
            N.wait_idle(lab, lambda L: hash(tuple(sorted((k, v) for k, v in state_bytes(L).items()
                                                         if k not in noise))), max_s=2.5)
            nxt = state_bytes(lab)
            o2 = ag.observe()
            if o2.view != view or N.solved_flag(lab):
                ms["observed_toggle"] = "board closed while learning"
                return ag.settle(o2, max_s=3.0)
            d = {k: (cur[k], nxt[k]) for k in cur if k in nxt and k not in noise and cur[k] != nxt[k]}
            cur = nxt
            if d:
                armed = True
                break
        flips.append((c, d))
        if points or (d and len(pol_votes) < 4):
            if points:
                lab.move(6,512)
                lab.wait(.45)
            g1 = _gray(ag)
            if points:
                rows.append(button_levels(g1,points))
            if not checked and banner(g1):
                checked = True
                if park_warning(ag,ms,g1,o2):
                    return ag.settle(o2,max_s=2)
            if d and len(pol_votes)<4:
                pol_votes.append((brightness_change(g_prev, g1), d))
            g_prev = g1
        elif d:
            g_prev = None
    dom = {}
    for _, d in flips:
        for k, (a, b) in d.items():
            dom.setdefault(k, set()).update((a, b))
    groups, cols, hi = build_model(flips, dom)
    if points and len(rows)==len(ctrls)+1 and len(groups)!=len(ctrls):
        result = apply_lights(ag,o,ctrls,points,rows,goal,t0+BUDGET_S)
        if result is not None:
            return result
    if not groups:
        ms["observed_toggle"] = "no two-valued bytes changed"
        return ag.settle(max_s=1.0)
    # polarity: + when the screen got brighter as more lights went to their high value
    score = 0.0
    for db, d in pol_votes:
        up = sum(1 for ks in groups if ks[0] in d and d[ks[0]][1] == hi[ks[0]])
        down = sum(1 for ks in groups if ks[0] in d and d[ks[0]][1] != hi[ks[0]])
        if db and up != down:
            score += (1 if db > 0 else -1) * (1 if up > down else -1)
    lit_high = score >= 0
    on_target = 1 if lit_high else 0
    order = [("all_on", on_target), ("all_off", 1 - on_target)]
    if goal == "all_off":
        order.reverse()
    glob = global_groups(cols)
    nact = sum(1 for c in cols if c)
    ms["observed_toggle"] = (f"{len(ctrls)} controls ({nact} active), {len(groups) - len(glob)} lights from bytes "
                             f"(+{len(glob)} flipped by every press), "
                             f"polarity {'high' if lit_high else 'low'}=lit ({score:+.0f}), goal {goal}")
    ag.say(f"  observed_toggle: {ms['observed_toggle']}")
    ag.emit("ot_model", view=view, controls=len(ctrls), active=nact, lights=len(groups), global_groups=len(glob),
            polarity_score=score, goal=goal, order=[g for g, _ in order], static_spec=False)

    def read_bits(L):
        return bits_of(state_bytes(L), groups, hi)

    for name, tv in order:
        target = [tv] * len(groups)
        skip = set()
        for rnd in range(4):
            if time.time() - t0 > BUDGET_S:
                break
            bits = read_bits(lab)
            sol = plan(cols, bits, target, skip)
            if sol is None and not skip and glob:
                skip = set(glob)
                sol = plan(cols, bits, target, skip)
            ag.emit("nt_plan", view=view, goal=f"observed:{name}", round=rnd, presses=None if sol is None else len(sol),
                    static_spec=False)
            if sol is None:
                ms["ot_plan"] = f"{name}: no GF(2) solution"
                break
            if not sol:
                break
            ms["nt_presses"] = len(sol)
            for j in sol:
                c = flips[j][0]
                before = read_bits(lab)
                after = before
                for _ in range(2):
                    N.safe_click(lab, *N.xy(c))
                    lab.wait(0.45)
                    N.wait_idle(lab, lambda L: tuple(read_bits(L)), max_s=2.5, gap=0.15)
                    after = read_bits(lab)
                    if after != before:
                        break
                o2 = ag.observe()
                if o2.view != view or N.solved_flag(lab):
                    ms["observed_toggle"] += f", solved ({name}, round {rnd})"
                    ms["native_goal"] = True
                    return ag.settle(o2, max_s=3.0)
                seen = {g for g in range(len(groups)) if before[g] != after[g]}
                if seen and seen != cols[j]:
                    cols[j] = seen                 # the model was wrong for this control: keep what was observed
                    ag.emit("ot_correct", view=view, control=j, flips=len(seen))
                    break                          # re-plan from the observed state
            bits = read_bits(lab)
            if all(bits[g] == target[g] for g in range(len(groups)) if g not in skip):
                break
        bits = read_bits(lab)
        if all(bits[g] == target[g] for g in range(len(groups)) if g not in skip):
            ms["native_goal"] = True
            keep = [g for g in range(len(groups)) if g not in skip]
            ms.setdefault("native_toggle", "")          # _commit appends its notes there
            r = _commit(ag, view, ms, ctrls, [f for f in flips if f[1]],
                        lambda L, k=keep: [read_bits(L)[g] for g in k], lambda L, k=keep, t=target: [t[g] for g in k])
            if r is not None:
                return r
            ms.pop("gated", None)                  # try the other polarity before parking
    ms["ot_time_s"] = round(time.time() - t0, 1)
    return ag.settle(max_s=2.0)
