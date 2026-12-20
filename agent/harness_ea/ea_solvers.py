"""Per-puzzle-TYPE solvers for the engine-state agent (registered with ea_puzzle.solver(style, ...)).

Each solver gets (agent, obs, ms) on the minigame view and returns the latest obs. It may use the engine `board`
readout (scene objects with names, visibility and screen boxes), `pick`, the minigame's own XML definition and
gestures through agent.lab. It must work for any board of its type: no episode/view names, no stored answers.
"""
import time

import numpy as np

from . import ea_untangle
from .ea_lab import Blocked
from .ea_pak import _game_dir
from .ea_puzzle import solver


def _frame(ag):
    import cv2
    return cv2.imread(ag.lab.observe(settle=True)["image_path"])


def board_mapping(ag):
    """Board XML coordinates (X, Y) -> screen, fitted on scene objects that have both a 3-D pos and a screen point
    (sx = a*X + b, sy = c*Y + d with Y = pos[2]). Falls back to the 1536x1024 centre mapping."""
    try:
        objs = [o for o in ag.lab.board().get("objects", []) if "screen" in o and o.get("pos")]
        pts = [(o["pos"][0], o["pos"][2], o["screen"][0], o["screen"][1]) for o in objs
               if abs(o["pos"][0]) + abs(o["pos"][2]) > 20]
        if len(pts) >= 1:
            P = np.array(pts, float)
            if len(set(P[:, 0])) >= 2 and len(set(P[:, 1])) >= 2:
                a, b = np.polyfit(P[:, 0], P[:, 2], 1)
                c, d = np.polyfit(P[:, 1], P[:, 3], 1)
            else:
                a, c = 1.0, -1.0
                b, d = float(np.median(P[:, 2] - P[:, 0])), float(np.median(P[:, 3] + P[:, 1]))
            return lambda X, Y: (a * X + b, c * Y + d)
    except Exception:
        pass
    return lambda X, Y: (768 + X, 512 - Y)


def _token_score(img, x, y, r=14):
    """How much a socket looks occupied: share of warm (gold/orange) pixels around its centre."""
    x, y = int(round(x)), int(round(y))
    p = img[max(0, y - r):y + r, max(0, x - r):x + r].astype(int)
    if p.size == 0:
        return 0.0
    b, g, rr = p[..., 0], p[..., 1], p[..., 2]
    return float(((rr > 140) & (g > 90) & (b < 120) & (rr - b > 70)).mean())


def _live_pairs(ag):
    """Numbered piece/slot families on the live board: (pieces {k: obj}, slots {k: obj}) for the best pair."""
    from . import ea_board
    objs = [x for x in ag.lab.board().get("objects", []) if x.get("visible")]
    by = {(x.get("model") or x.get("triangle")): x for x in objs}
    pr, fam = ea_board.pairs(list(by))
    for p, s, n in pr:
        pieces = {k: by[nm] for k, nm in fam[p].items() if "screen" in by[nm] or "center" in by[nm]}
        slots = {k: by[nm] for k, nm in fam[s].items() if "screen" in by[nm] or "center" in by[nm]}
        common = set(pieces) & set(slots)
        if len(common) >= 3:
            return p, s, {k: pieces[k] for k in common}, {k: slots[k] for k in common}
    return None


def _xy(obj):
    return tuple(obj.get("screen") or obj.get("center"))


def _at(piece, slot, tol=12.0):
    return abs(piece["pos"][0] - slot["pos"][0]) <= tol and abs(piece["pos"][2] - slot["pos"][2]) <= tol


OVERLAY_RE = __import__("re").compile(r"(?i)(^|_)(sel|sell|select|selected|zasvet|light|svet|glow|over|overlay|"
                                       r"active|def|on|off|blik|hl)(_|#|$)")


AMBIENT_RE = __import__("re").compile(r"(?i)^a_|puh|letaet|effekt|effect|particle|iskr|dym|smoke|bliki")


def _rot_diff(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _authored_board(ag, view):
    """Live movable pieces with their authored (.fbnm) transform. A piece family = numbered objects (>= 3) that are
    not slots/overlays; it counts as movable when at least 2 members are away from their authored place or angle."""
    from . import ea_board, ea_fbnm
    auth = ea_fbnm.transforms(ag.episode, view)
    if not auth:
        return None, {}
    objs = [x for x in ag.lab.board().get("objects", []) if x.get("visible") and x.get("pos")
            and ("screen" in x or "center" in x)]
    by = {x.get("model"): x for x in objs if x.get("model") in auth}
    fams = ea_board.families(list(by))
    pieces = {}
    for key, members in fams.items():
        if ea_board.is_slot(key) or OVERLAY_RE.search(key) or AMBIENT_RE.search(key):
            continue
        off = [n for n in members.values() if _off(by[n], auth[n])]
        if len(off) >= 2:
            for n in members.values():
                pieces[n] = (by[n], auth[n])
    return auth, pieces


def _off(live, a, tol=6.0):
    dx, dz = live["pos"][0] - a["pos"][0], live["pos"][2] - a["pos"][2]
    return (dx * dx + dz * dz) ** 0.5 > tol or _rot_diff(live.get("rot_deg", 0.0), a["rot_deg"]) > 3.0


def _pos_off(live, a, tol=6.0):
    return ((live["pos"][0] - a["pos"][0]) ** 2 + (live["pos"][2] - a["pos"][2]) ** 2) ** 0.5 > tol


@solver("*")
def authored_home(ag, o, ms):
    """Structural solver for any type with movable pieces (swap / place / rotate / picture boards): the level designer
    builds a board in its SOLVED layout and the native minigame class shuffles or rotates the pieces at init, so the
    target of every piece is its editor transform in the view's .fbnm (no numbering, pixels or answers needed).
    Per piece: rotation off -> click it until its angle matches; position off -> swap with the piece occupying its
    target (click-click or drag) or move it to the empty target point. Gestures are learnt live, every move is
    verified on the engine board."""
    view = o.view
    auth, pieces = _authored_board(ag, view)
    if not pieces:
        ms["authored_home"] = "no displaced piece family" if auth else "no .fbnm transforms"
        return o
    ms["authored_home"] = f"{len(pieces)} pieces, {sum(_off(l, a) for l, a in pieces.values())} off"
    ag.say(f"  authored_home: {ms['authored_home']}")
    to_screen = board_mapping(ag)
    gest = ms.setdefault("ah_gesture", {})
    fails, moves, t0, stuck = 0, 0, time.time(), set()
    while time.time() - t0 < 180 and fails < 6:
        _, pieces = _authored_board(ag, view)
        wrong = [n for n, (l, a) in sorted(pieces.items()) if _off(l, a) and n not in stuck]
        if not wrong:
            break
        n = wrong[0]
        live, a = pieces[n]
        ok = False
        if _pos_off(live, a):
            occ = [m for m, (l2, a2) in pieces.items() if m != n and not _pos_off(l2, a)]
            src = _xy(live)
            dst = _xy(pieces[occ[0]][0]) if occ else to_screen(a["pos"][0], a["pos"][2])
            kind = "swap" if occ else "place"
            for g in ([gest[kind]] if kind in gest else ["click2", "drag"]):
                try:
                    if g == "click2":
                        ag.lab.click(*src); ag.lab.wait(0.5); ag.lab.click(*dst)
                    else:
                        ag.lab.drag(src, dst, steps=14, step_s=0.03)
                except Blocked:
                    break                       # target off-screen / in a guarded zone: not a board move
                ag.lab.wait(1.2)
                o2 = ag.observe()
                if o2.view != view:
                    return o2
                _, p2 = _authored_board(ag, view)
                if n not in p2 or not _pos_off(*p2[n]):
                    ok, gest[kind] = True, g
                    break
            ag.emit("ah_move", piece=n, move=kind, gesture=gest.get(kind), ok=ok)
        else:
            r0 = live.get("rot_deg", 0.0)
            for i in range(8):
                try:
                    ag.lab.click(*_xy(live))
                except Blocked:
                    break
                ag.lab.wait(0.9)
                o2 = ag.observe()
                if o2.view != view:
                    return o2
                _, p2 = _authored_board(ag, view)
                if n not in p2 or not _off(*p2[n]):
                    ok = True
                    break
                if i == 0 and _rot_diff(p2[n][0].get("rot_deg", 0.0), r0) < 1.0:
                    break                       # clicking does not rotate this piece
                live = p2[n][0]
            ag.emit("ah_rotate", piece=n, clicks=i + 1, ok=ok)
        moves += 1
        if ok:
            fails = 0
            ms["ah_ok"] = ms.get("ah_ok", 0) + 1
        else:
            fails += 1
            stuck.add(n)
    _, pieces = _authored_board(ag, view)
    ms["ah_moves"] = moves
    ms["ah_left_off"] = sum(_off(l, a) for l, a in pieces.values())
    ms["ah_time_s"] = round(time.time() - t0, 1)
    ag.emit("ah_done", view=view, moves=moves, left_off=ms["ah_left_off"], time_s=ms["ah_time_s"])
    return ag.settle(max_s=3.0)


def _cs_state(ag, view, names, slots, tol=10.0):
    """Board state for control_search: per piece (slot index of its authored-slot list or -1, rotation rounded)."""
    by = {x.get("model"): x for x in ag.lab.board().get("objects", []) if x.get("pos")}
    st = []
    for n in names:
        x = by.get(n)
        if not x:
            return None
        px, pz = x["pos"][0], x["pos"][2]
        d = [((px - sx) ** 2 + (pz - sz) ** 2) ** 0.5 for sx, sz in slots]
        j = min(range(len(d)), key=d.__getitem__)
        st.append((j if d[j] <= tol else -1, (5 * int(round(x.get("rot_deg", 0.0) / 5.0))) % 360))
    return tuple(st)


CS_GESTURES = ("click", "drag_u", "drag_d", "drag_l", "drag_r")


def _cs_do(ag, c, g, dist=90):
    x, y = _xy(c)
    if g == "click":
        ag.lab.click(x, y)
    else:
        dx, dy = {"drag_u": (0, -dist), "drag_d": (0, dist), "drag_l": (-dist, 0), "drag_r": (dist, 0)}[g]
        ag.lab.drag((x, y), (min(1530, max(5, x + dx)), min(1018, max(5, y + dy))), steps=10, step_s=0.03)


def _cs_apply(state, eff):
    """eff = (slot permutation {from: to}, rotation delta per slot {slot: deg})."""
    perm, rot = eff
    return tuple((perm.get(s, s), (r + rot.get(s, 0)) % 360) for s, r in state)


def _cs_learn(before, after):
    """A control's effect as a state-independent slot permutation + rotation deltas, or None."""
    if after is None or before == after or any(s < 0 for s, _ in after) or any(s < 0 for s, _ in before):
        return None
    perm, rot = {}, {}
    for (s0, r0), (s1, r1) in zip(before, after):
        if s0 != s1:
            perm[s0] = s1
        dr = (r1 - r0) % 360
        if dr and min(dr, 360 - dr) > 2:
            rot[s0] = dr
    if sorted(perm) != sorted(perm.values()):
        return None
    return perm, rot


@solver("*")
def control_search(ag, o, ms):
    """Structural solver for control-driven boards (arrow buttons, ring/row shifts, rotate-by-button): the target is
    the authored .fbnm layout; each clickable control is learnt live as a state-independent permutation of the
    authored piece slots plus rotation deltas, then breadth-first search plans control presses to the target and
    every press is checked against the predicted engine state (re-learn + re-plan on mismatch)."""
    import collections
    from . import ea_fbnm
    view = o.view
    if ms.get("ah_ok"):
        ms["control_search"] = "skipped: pieces respond to direct moves (authored_home)"
        return o
    top = (ms.get("style") or [("", 0)])[0][0]
    if top in ("code_entry", "sequence_press", "rings_dials", "memory_sequence"):
        ms["control_search"] = f"skipped: clue-bound board ({top}), left to clue_vlm"
        return o
    auth, pieces = _authored_board(ag, view)
    if not pieces:
        ms["control_search"] = "no displaced piece family"
        return o
    names = sorted(pieces)
    slots = [(auth[n]["pos"][0], auth[n]["pos"][2]) for n in names]
    goal_rot = [int(round(auth[n]["rot_deg"])) % 360 for n in names]

    def is_goal(st):
        # a piece is home when it sits on ITS slot (or on any slot holding an identical-looking twin is not known:
        # strict identity) and its angle matches
        return all(s == i and min((r - goal_rot[i]) % 360, (goal_rot[i] - r) % 360) <= 3 for i, (s, r) in enumerate(st))

    objs = [x for x in ag.lab.board().get("objects", []) if x.get("visible") and x.get("triangle")
            and ("screen" in x or "center" in x)]
    portals = [ag.point_for(h) for h in o.keys("portal")]
    bad = __import__("re").compile(r"(?i)skip|propusk|hint|podskaz|shop|magazin|coin|money|exit|vyhod|nazad|back")
    controls = [x for x in objs if x.get("model") not in pieces and not bad.search(x.get("model", "") + x["triangle"])
                and all(abs(_xy(x)[0] - p[0]) + abs(_xy(x)[1] - p[1]) > 40 for p in portals)][:24]
    controls += [pieces[n][0] for n in names][:16]
    ms["control_search"] = f"{len(names)} pieces, {len(controls)} controls"
    ag.say(f"  control_search: {ms['control_search']}")
    t0 = time.time()
    effects = {}
    cur = _cs_state(ag, view, names, slots)
    if cur is None:
        return o
    gestures = [ms["cs_gesture"]] if ms.get("cs_gesture") else list(CS_GESTURES)
    for c in controls:                                   # learn: click first, then one-cell drags
        if time.time() - t0 > 150:
            break
        for g in gestures:
            try:
                _cs_do(ag, c, g)
            except Blocked:
                continue
            ag.lab.wait(1.1)
            o2 = ag.observe()
            if o2.view != view or not o2.mg:
                return ag.settle(o2, max_s=4.0)
            nxt = _cs_state(ag, view, names, slots)
            eff = _cs_learn(cur, nxt)
            if eff:
                effects[(c.get("model"), g)] = (c, eff)
            if nxt is not None:
                cur = nxt
            if cur and is_goal(cur):
                return ag.settle(max_s=4.0)
            if eff and g == "click":
                break                                    # a click control: no drags needed
        if len(effects) >= 2 and not ms.get("cs_gesture"):
            kinds = {g for (_, g) in effects}
            if kinds == {"click"}:
                gestures = ["click"]                     # every learnt control is a click: skip drags from now on
    ms["cs_controls_learnt"] = len(effects)
    ag.emit("cs_learn", view=view, controls=len(controls), learnt=len(effects))
    if not effects:
        return ag.settle(max_s=2.0)
    for attempt in range(3):                             # plan + execute
        prev, q, found = {cur: None}, collections.deque([cur]), None
        while q and len(prev) < 300000:
            s = q.popleft()
            if is_goal(s):
                found = s
                break
            for k, (_, eff) in effects.items():
                s2 = _cs_apply(s, eff)
                if s2 not in prev:
                    prev[s2] = (s, k)
                    q.append(s2)
        if found is None:
            ms["cs_plan"] = f"no plan ({len(prev)} states)"
            break
        plan, s = [], found
        while prev[s]:
            s, k = prev[s]
            plan.append(k)
        plan.reverse()
        ms["cs_plan"] = len(plan)
        ag.emit("cs_plan", view=view, presses=len(plan), states=len(prev))
        ok = True
        for k in plan:
            c, eff = effects[k]
            want = _cs_apply(cur, eff)
            _cs_do(ag, c, k[1])
            ag.lab.wait(1.1)
            o2 = ag.observe()
            if o2.view != view or not o2.mg:
                return ag.settle(o2, max_s=4.0)
            got = _cs_state(ag, view, names, slots)
            if got != want:
                e2 = _cs_learn(cur, got)
                if e2:
                    effects[k] = (c, e2)
                else:
                    effects.pop(k, None)
                cur, ok = got, False
                break
            cur = got
        if ok:
            break
        if cur is None:
            break
    ms["cs_time_s"] = round(time.time() - t0, 1)
    return ag.settle(max_s=4.0)


@solver("*")
def numbered_home(ag, o, ms):
    """Structural solver for any type: the native board keeps its pieces as numbered scene objects and a numbered
    slot family (shadow/place objects); the authored solution puts piece k on slot k. Moves are discovered live
    (click piece + click slot = swap/move, else drag piece -> slot) and every move is verified on the engine board."""
    view = o.view
    lp = _live_pairs(ag)
    if not lp:
        ms["numbered_home"] = "no numbered piece/slot family"
        return o
    pfam, sfam, pieces, slots = lp
    ms["numbered_home"] = f"{pfam} ~ {sfam} ({len(pieces)})"
    ag.say(f"  numbered_home: {ms['numbered_home']}")
    gesture = ms.get("nh_gesture")
    fails, moves, t0 = 0, 0, time.time()
    while time.time() - t0 < 150 and fails < 4:
        lp = _live_pairs(ag)
        if not lp:
            break
        _, _, pieces, slots = lp
        wrong = sorted(k for k in pieces if not _at(pieces[k], slots[k]))
        if not wrong:
            break
        k = wrong[0]
        a, b = _xy(pieces[k]), _xy(slots[k])
        ok = False
        for g in ([gesture] if gesture else ["click2", "drag"]):
            if g == "click2":
                ag.lab.click(*a); ag.lab.wait(0.6); ag.lab.click(*b)
            else:
                ag.lab.drag(a, b)
            ag.lab.wait(1.2)
            lp2 = _live_pairs(ag)
            if lp2 and k in lp2[2] and _at(lp2[2][k], lp2[3][k]):
                ok, gesture = True, g
                ms["nh_gesture"] = g
                break
            o2 = ag.observe()
            if o2.view != view:
                return o2
        moves += 1
        fails = 0 if ok else fails + 1
        ag.emit("nh_move", piece=k, gesture=gesture, ok=ok)
    ms["nh_moves"] = moves
    ms["nh_time_s"] = round(time.time() - t0, 1)
    return ag.settle(max_s=3.0)


@solver("untangle")
def untangle(ag, o, ms):
    view = o.view
    stem = view.replace(".xml", "")
    levels = ea_untangle.load_levels(_game_dir() / f"dataepisode_{ag.episode:02d}.pak", stem + "_level")
    if not levels:
        ms["untangle"] = "no level files"
        return o
    to_screen = board_mapping(ag)
    for stage in range(4):                                   # boards may chain several layouts
        img = _frame(ag)
        best = None
        for lv in levels:
            occ = set(lv["start"].values())
            sc = [_token_score(img, *to_screen(*lv["sockets"][s])) for s in lv["sockets"]]
            ids = list(lv["sockets"])
            agree = sum((sc[i] > 0.12) == (ids[i] in occ) for i in range(len(ids))) / len(ids)
            if best is None or agree > best[0]:
                best = (agree, lv)
        agree, lv = best
        ag.emit("untangle_level", view=view, level=lv["name"], agree=round(agree, 3), stage=stage)
        if agree < 0.9:
            ms["untangle"] = f"no layout matches the screen (best {lv['name']} {agree:.2f})"
            return o
        goal = ea_untangle.solve(lv["sockets"], lv["edges"], lv["start"])
        plan = ea_untangle.moves(lv["start"], goal, lv["sockets"]) if goal else None
        if not plan:
            ms["untangle"] = "no crossing-free assignment found"
            return o
        bad = 0
        for i, (tok, a, b) in enumerate(plan):
            p0, p1 = to_screen(*lv["sockets"][a]), to_screen(*lv["sockets"][b])
            for attempt in range(3):
                ag.lab.drag(p0, p1, steps=16, step_s=0.03)
                ag.lab.wait(0.8)
                img = _frame(ag)
                moved = _token_score(img, *p1) > 0.12 and _token_score(img, *p0) <= 0.12
                if moved:
                    break
            if not moved:
                bad += 1
            ag.emit("untangle_drag", i=i, tok=tok, frm=a, to=b, ok=moved)
            st = ag.observe()
            if st.view != view or not st.mg:
                return ag.settle(st, max_s=5.0, min_s=2.0)        # the board closed: solved early
        ms["untangle_bad_drags"] = bad
        o2 = ag.settle(o, max_s=5.0, min_s=2.5)
        ms["untangle"] = f"{lv['name']}: {len(plan)} drags"
        if o2.view != view or o2.used != o.used or not o2.mg:
            return o2
        o = o2
    return o


from . import ea_cluesolve  # noqa: E402,F401  (registers clue_vlm after the structural solvers)
from . import ea_native_solvers  # noqa: E402,F401  (session B: native-state family solvers, BRIEF4)
