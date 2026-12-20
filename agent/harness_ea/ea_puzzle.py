"""Minigame handling for the engine-state agent.

On a minigame view (engine `is_minigame`):
  1. the view's own simple affordances first (pick up / place items / press things), via the agent's local actions;
  2. read the help text from the game data (ea_pak.help_text) and classify it (live model, top-3);
  3. try the registered solvers for the top-3 styles (generic per puzzle TYPE, never per episode);
  4. solved = the engine says so: the minigame view is left by the game itself, or the used-item count / inventory
     moves, or the view's 'active_mg' find task closes. Otherwise leave through its exit portal / back and park it
     until the world changes (an item or clue may be missing).
"""
import json
import os
import re
import time

from . import ea_pak, ea_budget
from .ea_agent import key_of

SOLVERS = {}            # style -> function(agent, obs, ms) -> obs   (filled by ea_solvers)
MAX_TRIES = 3

OBSERVED_SOLVERS = {"native_realtime", "clue_code", "clue_symbols", "clue_keypad", "seq_feedback", "clue_vlm",
                    "ordered_dials", "observed_grooves", "observed_vacancy", "observed_clearance", "observed_network",
                    "clue_digits", "clue_setting", "wander", "sliders", "observed_toggle", "observed_spatial",
                    "observed_stroke", "observed_figure", "observed_arrangement", "observed_place", "observed_ports"}


def observed_style(ag, o, instruction):
    """Ask the live model for a task type without loading the fitted game classifier."""
    import cv2
    choices = {"sequence_press", "code_entry", "memory_sequence", "mechanical_lock",
               "rings_dials", "placement_constraints", "lights_toggle", "separate_links",
               "sliding_blocks", "rearrangement", "other"}
    try:
        img = cv2.imread(ag.lab.observe(settle=True)["image_path"])
        response = ag.clue_memory().vlm.ask(
            "Classify this puzzle from the screen and instruction. Choose one of "
            + ", ".join(sorted(choices)) + ". Choose separate_links only if the objective is to remove "
            "intersections between visible connections by repositioning their endpoints. "
            "Use sliding_blocks for moving obstacles on tracks or through gaps, rearrangement for "
            "moving a fixed set of pieces among sites to satisfy a pattern or grouping, "
            "lights_toggle for linked on/off switches, code_entry for an external combination. "
            'Return JSON {"style": "..."}. Instruction: ' + instruction,
            [img], tag="style", max_tokens=100)
        style = response.get("style")
        if style in choices:
            return [(style, 1.0)]
    except Exception as exc:
        ag.emit("style_error", view=o.view, err=repr(exc)[:200])
    return [("other", 1.0)]


def refresh_geometry(ms, before, after):
    """A newly installed piece can remove an overlay or unlock movement."""
    if after.view != before.view or not after.mg or after.used <= before.used:
        return False
    refreshed = False
    if "_partial_layout" in ms:
        ms.pop("_partial_layout", None)
        ms.pop("_partial_readouts", None)
        refreshed = True
    if "_amount_text" in ms and not ms.get("_filled"):
        # Re-read the assembled board once. Keep the instruction images,
        # observed positions and any plan already validated by a fill.
        for key in ("_amount_text", "_lines", "_places", "_pieces", "_stated"):
            ms.pop(key, None)
        refreshed = True
    if ms.pop("sliders_done", False):
        # A failed measurement and its one-off style check predate this setup.
        ms.pop("_rechecked", None)
        return True
    return refreshed


def reconsider(ag, o, ms):
    """Get one independent reading on a later deep visit, after any item placements."""
    if ms.get("_rechecked") or ms.get("tries", 0) < 2:
        return
    ms["_rechecked"] = True
    prior = ms.get("style") or []
    second = observed_style(ag, o, ms.get("help", ""))
    if second[0][0] == "other" or second[0][0] in {s for s, _ in prior}:
        return
    ms["style"] = second + prior
    ag.emit("style_revision", view=o.view, prior=prior, revised=ms["style"])


NOTE_PROMPT = (
    "Escape game. Two pictures of the same puzzle board, before and after one click. In one of them a sheet of paper, "
    "a page or a note may lie enlarged over the board. Say which picture shows it (0 = neither). If there is one, "
    "read it for someone who cannot see it: all text and numbers exactly, then every drawing, what stands where, "
    "which colour, number or symbol belongs to which object, and what each arrow connects, from start to end. "
    'Do not guess a solution. JSON only: {"enlarged_in": 0|1|2, "content": str}')


ARROW_PROMPT = (
    "The picture is an instruction page from an escape game, enlarged. Read only its arrows. First list every separate "
    "thing that is drawn, with the point at its centre; list the left and the right part of one device separately, not "
    "the device as a whole. Then follow the line of each drawn arrow with care. The tip is the end with the two short "
    "strokes that form a V; the tail is the plain end. A line may cross other drawings on its way: only its two ends "
    "count. List only arrows you can see, do not add arrows that would make sense. Points are [x,y] in 0..1000 relative "
    "to the whole picture, origin top left, y down. JSON only: "
    '{"things": [{"name": str, "at": [x,y]}], '
    '"arrows": [{"tail_at": [x,y], "tip_at": [x,y], "from": str, "to": str}]}')


def _page_crop(page, other):
    """The sheet alone: the largest area in which the picture with the page differs from the one without it."""
    import cv2
    import numpy as np
    if page.shape != other.shape:
        return page
    m = (cv2.absdiff(page, other).max(axis=2) > 25).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)))
    if n < 2:
        return page
    x, y, w, h = (int(v) for v in max(st[1:], key=lambda s: s[2] * s[3])[:4])
    return page[y:y + h, x:x + w] if w * h > 0.05 * m.size else page


def read_arrows(cm, page, other):
    """(one line per arrow of an instruction page, the model's raw answer).

    Read together with everything else on the page, the arrows came out differently in every run, and the board was set
    up the wrong way round (Ep4 12-16: an arrow to the right side of the scales was read as left). So they get a call of
    their own on the enlarged page, with the points of both ends: an end belongs to the thing drawn clearly nearest to
    it, else to the one the model names."""
    import cv2
    import math
    img = _page_crop(page, other)
    h, w = img.shape[:2]
    if w < 1280:
        img = cv2.resize(img, None, fx=1280 / w, fy=1280 / w, interpolation=cv2.INTER_CUBIC)
    raw = cm.vlm.ask(ARROW_PROMPT, [img], max_tokens=1200, tag="board_arrows", width=1280)

    def point(p):
        ok = isinstance(p, (list, tuple)) and len(p) == 2 and all(type(v) in (int, float) and 0 <= v <= 1000 for v in p)
        return (p[0] * w / 1000, p[1] * h / 1000) if ok else None

    def rows(key):
        return [r for r in (raw.get(key) or []) if isinstance(r, dict)] if isinstance(raw.get(key), list) else []

    things = [(str(t["name"]), point(t.get("at"))) for t in rows("things") if t.get("name") and point(t.get("at"))]

    def end(at, named):
        near = sorted((math.dist(at, p), name) for name, p in things) if at else []
        if near and (len(near) == 1 or near[0][0] < 0.7 * near[1][0]):
            return near[0][1]
        return str(named or "").strip()

    out = []
    for a in rows("arrows")[:12]:
        start, stop = end(point(a.get("tail_at")), a.get("from")), end(point(a.get("tip_at")), a.get("to"))
        if start == stop:                              # both ends at one thing: the points are no help here
            start, stop = (str(a.get(k) or "").strip() for k in ("from", "to"))
        if start and stop and start != stop:
            out.append(f"from {start} to {stop}")
    return list(dict.fromkeys(out)), {k: raw.get(k) for k in ("things", "arrows")}


def _with_arrows(text, arrows):
    """The page text with its own sentences about arrows replaced by the separate reading."""
    import re
    kept = [s for s in re.split(r"(?<=[.;])\s+|\n+", text) if "arrow" not in s.lower()]
    return (" ".join(kept) + " Arrows drawn on it: " + "; ".join(arrows) + ".").strip()


def _area(h):
    b = h.get("bbox") or (0, 0, 0, 0)
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def read_board_notes(ag, o, ms, entry_keys=()):
    """Open each paper attached to this board once, read it and put it away; its text and picture stay with the board
    for the solvers. A paper = a hotspot whose click only brings up another 'mouse' hotspot (the one that puts it
    away). Board-sized hotspots are left alone, they can be the puzzle itself, unless one came up during this visit
    (placing a paper can open it at once)."""
    import cv2
    view = o.view
    done = ms.setdefault("_note_spots", set())

    def shot():
        return cv2.imread(ag.lab.observe(settle=True)["image_path"])

    for _ in range(3):
        if o.view != view or ag.remaining() < 30:
            break
        h = next((x for x in o.keys("mouse") if x["name"] not in done
                  and (_area(x) < 0.25 * 1536 * 1024 or key_of(x) not in entry_keys)), None)
        if h is None:
            break
        done.add(h["name"])
        first = shot()
        ag.click_hot(h)
        ag.lab.wait(0.2)
        o2 = ag.settle(o, max_s=3.5, min_s=1.2)
        before = {key_of(x) for x in o.hot}
        fresh = [x for x in o2.hot if key_of(x) not in before]
        if (o2.view != view or o2.inv != o.inv or o2.used != o.used or not fresh
                or any(x["type"] != "mouse" for x in fresh)):
            o = o2
            continue
        done.add(fresh[0]["name"])
        second = shot()
        text, which, cm = "", 0, ag.clue_memory()
        if cm and first is not None and second is not None:
            try:
                r = cm.vlm.ask(NOTE_PROMPT, [first, second], max_tokens=900, tag="board_note", width=1280)
                which = r.get("enlarged_in")
                text = str(r.get("content") or "").strip()[:1500]
            except Exception as exc:  # noqa: BLE001
                ag.emit("board_note_error", view=view, err=repr(exc)[:200])
        if which not in (1, 2):                       # no answer: the spot that puts a page away is the larger one
            opened = _area(fresh[0]) > _area(h)
        else:
            opened = which == 2
        closed = not opened
        o = o2
        if opened:
            ag.click_hot(fresh[0])
            ag.lab.wait(0.2)
            o = ag.settle(o2, max_s=3.5, min_s=1.2)
            closed = o.view == view and key_of(fresh[0]) not in {key_of(x) for x in o.hot}
        name = None
        if which in (1, 2):
            ms.setdefault("_papers", set()).update((h["name"], fresh[0]["name"]))     # instructions, not a piece to play
            page = second if which == 2 else first
            folder = ag.run_dir / "board_notes"
            folder.mkdir(exist_ok=True)
            path = folder / f"{view.replace('.xml', '')}_{len(ms.get('board_notes', [])) + 1}.png"
            name = path.name if cv2.imwrite(str(path), page) else None
            if "arrow" in text.lower():
                try:
                    arrows, raw = read_arrows(cm, page, first if which == 2 else second)
                    ag.emit("board_arrows", view=view, arrows=arrows, raw=raw, first_reading=text)
                    if arrows:
                        text = _with_arrows(text, arrows)
                        ag.say(f"  board arrows on {view}: {'; '.join(arrows)[:200]}")
                except Exception as exc:  # noqa: BLE001
                    ag.emit("board_note_error", view=view, err=repr(exc)[:200])
            if text:
                ms.setdefault("board_notes", []).append(text)
                ms.setdefault("_note_pages", []).append(page)
        ag.emit("board_note", view=view, hot=key_of(h), overlay=key_of(fresh[0]), shown_in=which, closed=closed,
                image=name, text=text)
        ag.say(f"  board note on {view}: {text[:200] or 'nothing read'}")
    return o


def self_contained(ms, missing):
    """Instructions read on the board itself and no empty socket: nothing to wait for elsewhere."""
    return bool(ms.get("board_notes")) and not missing


def visit_seconds(ag, long):
    """Length of one board visit. Short while the board may be waiting for something found elsewhere."""
    return max(0, min(ag.remaining() - 2, ag.stall_s * (.72 if long else .32)))


def solver(*styles):
    def reg(fn):
        for s in styles:
            SOLVERS.setdefault(s, []).append(fn)
        return fn
    return reg


def mg_tasks(o):
    return {n for n in o.tasks.get("find", []) if "mg" in n.lower() or "minigame" in n.lower()}


def pickup_only(before, after, collected):
    """A pickup can itself be a find task tagged with the board's name."""
    removed = mg_tasks(before) - mg_tasks(after)
    return (before.view == after.view and after.mg and before.used == after.used
            and bool(removed) and removed.issubset(collected))


SLOW_S = 45
SLOW_KNOWN = {"clue_setting": 60, "sliders": 60, "wander": 120, "clue_vlm": 90}


def solver_costs(ms):
    """Learn visit costs on this board only. A long solve elsewhere says little about a new layout."""
    return ms.setdefault("_solver_seconds", SLOW_KNOWN.copy())


def begin_probes(ms, epoch):
    """Keep complementary probes from the same world, never reuse old refusal text."""
    if ms.get("_probe_epoch") == epoch:
        return
    ms["_probe_epoch"] = epoch
    if ms.pop("_no_gesture", False):
        ms.pop("set_key", None)
    if ms.pop("_no_click", False):
        ms.pop("seq_runs", None)


def inert_probe(ms, solver, verdict):
    """Only a fresh negative measurement can complete the pair."""
    if not verdict:
        return False
    if solver == "seq_feedback":
        key, failed = "_no_click", str(verdict).startswith("board ignores clicks")
    elif solver == "clue_setting":
        key, failed = "_no_gesture", verdict == "0 reacting controls"
    else:
        return False
    ms[key] = failed
    return bool(failed and ms.get("_no_click") and ms.get("_no_gesture"))


def prioritize_readout(ordered, deep, text):
    """Save a full visit for measured controls before open-ended exploration."""
    if not deep or not re.search(r"\b(?:numbers?|digits?|counts?|frequenc(?:y|ies))\b",text,re.I):
        return
    names=[fn.__name__ for fn in ordered]
    if "wander" in names and "clue_setting" in names:
        i,j=names.index("wander"),names.index("clue_setting")
        if j>i:
            ordered.insert(i,ordered.pop(j))


def orientation_task(text):
    return bool(re.search(r"\b(knobs?|dials?|levers?|pointers?|handles?)\b",text,re.I)
                and re.search(r"\b(positions?|directions?|orient\w*|align|set|turn|rotate)\b",text,re.I))


class Puzzles:
    def __init__(self, checkpoint=False, say=print):
        self.checkpoint = checkpoint
        self.say = say
        from . import ea_solvers, ea_observed_spatial, ea_observed_stroke, ea_observed_figure, ea_observed_place  # noqa: F401
        from . import ea_observed_ports  # noqa: F401
        from . import ea_observed_vacancy  # noqa: F401
        from . import ea_clearance  # noqa: F401
        from . import ea_observed_network  # noqa: F401
        from . import ea_observed_arrangement  # noqa: F401

    def worth_retry(self, view, ms, epoch):
        return ms.get("tries", 0) < MAX_TRIES and ms.get("parked_epoch", -1) < epoch

    @staticmethod
    def engine_solved(ag):
        """The game's own task list says this board is won (a completion task opened). Some boards stay on screen
        after the win and move no item (12-14 Ep2 circuit device: 5286 entered, win task opened, board unchanged).
        Tasks are matched by name, so an earlier board in the same room can make this true from the start (12-15 Ep3):
        after `mark_entry` only a task that finished since then counts."""
        try:
            p = ag.lab.call("mg_state", {})
            old = getattr(ag, "_mg_done", None)
            return bool(p.get("solved")) if old is None else bool(Puzzles.done_tasks(p) - old)
        except Exception:  # noqa: BLE001
            return False

    @staticmethod
    def done_tasks(p):
        d = p.get("solved_detail") or {}
        return {str(t) for k in ("win_opened_tasks", "closed_mg_tasks") for t in d.get(k) or []}

    @staticmethod
    def mark_entry(ag):
        """Remember the win tasks that were finished before this board was touched."""
        ag._mg_done = None
        try:
            p = ag.lab.call("mg_state", {})
            if p.get("solved"):
                ag._mg_done = Puzzles.done_tasks(p)
                ag.emit("mg_stale_win", tasks=sorted(ag._mg_done))
        except Exception:  # noqa: BLE001
            pass

    def solved(self, before, o, view):
        if o.used > before.used:
            return True
        ag = getattr(self, "_ag", None)
        if ag is not None and not getattr(self, "_eng0", True) and o.view == view and self.engine_solved(ag):
            return True
        if mg_tasks(before) - mg_tasks(o):
            return True
        if view not in o.stack and o.view != view and not o.mg and before.inv != o.inv:
            return True
        return False

    @staticmethod
    def evidence(ag, stage, view):
        """Keep review frames separate from the agent's clue memory."""
        if getattr(ag,"expected_episode",None) is None:
            return
        try:
            import cv2
            d=ag.run_dir/"review"
            d.mkdir(exist_ok=True)
            frame=cv2.imread(ag.lab.observe(settle=False)["image_path"])
            name=f"{time.time_ns()}_{stage}.png"
            if frame is not None and cv2.imwrite(str(d/name),frame):
                ag.emit("review_frame",view=view,stage=stage,image=f"review/{name}")
        except Exception as exc:
            ag.emit("review_error",view=view,err=str(exc)[:160])

    def handle(self, ag, o):
        view = o.view
        ms = ag.mg_state.setdefault(view, {"status": "open", "tries": 0})
        if ms.get("status") == "solved":
            # The agent already handles nested regions and inspections before
            # dispatch. Returning from one is not a new attempt at its parent.
            for _ in range(12):
                if o.view != view:
                    return o
                action = next((a for a in ag.local_actions(o) if a[1] in ("find","use")),None)
                if action is None:
                    break
                _, kind, hotspot = action
                o = ag.act_find(o,hotspot) if kind == "find" else ag.act_use(o,hotspot)
            ag.emit("solved_return", view=view)
            return self.leave(ag, o, view)
        # An inspection or a second entrance can bypass the route planner.
        # Reuse its unlock decision before clearing the refusal or charging a try.
        if (ms.get("gated") and ms.get("gate_sig") is not None
                and ag.pending(view) is None
                and not any(a[1] in ("find", "use") for a in ag.local_actions(o))):
            ag.emit("gate_skip", view=view, tries=ms["tries"])
            return self.leave(ag, o, view)
        if (ms.get("deferred") and not ms.get("deep") and not getattr(ag,"focus_view",None)
                and not ms.get("key_pending")          # DIAGNOSIS 105: owed codes are this board's own work
                and ms.get("key_gate") is None         # DIAGNOSIS 107: a one-press re-check of a refused keypad
                and ms.get("parked_used")==o.used and not any(
                    a[1] in ("find","use") for a in ag.local_actions(o))):
            parent = ag.unexplored_parent(view)
            if ms.get("_yield_epoch") != ag.epoch:
                ms["_yield_epoch"],ms["_yields"] = ag.epoch,0
            if parent and ms["_yields"] < 6:
                ms["_yields"] += 1
                ag.emit("explore_parent",view=view,parent=parent)
                return self.leave(ag,o,view)
        ep = ag.episode
        if "help" not in ms:
            self.evidence(ag,"entry",view)
            ms["help"] = ea_pak.help_text(ep, view) if ep else ""
            ms["style"] = observed_style(ag, o, ms["help"])
            ms["cls"] = o.cls
            ms["first_seen_s"] = round(time.time() - ag.t0, 1)
            ag.say(f"  minigame {view} ({o.cls}) help='{ms['help'][:90]}' style={ms['style']}")
            ag.emit("minigame", view=view, cls=o.cls, help=ms["help"], style=ms["style"])
            if self.checkpoint and ep:
                name = ag.save_point(f"ea_mg_ep{ep:02d}_{view.replace('.xml', '')}"[:80], "board", o,
                                     help=ms["help"], style=ms["style"])
                if name:
                    ms["checkpoint"] = name
        ms["tries"] = ms.get("tries", 0) + 1
        ms.setdefault("status", "open")
        before = o
        assembled = False
        entry_keys = {key_of(h) for h in o.hot}
        t0 = time.time()
        self._ag = ag
        self.mark_entry(ag)                  # a stale win task is no signal: only a change during this visit counts
        self._eng0 = self.engine_solved(ag)
        ms.pop("gated", None)                # a refusal only ends the visit it happened in
        ms.pop("gate_sig", None)
        # 1. plain affordances inside the board (place an item, pick up a piece, press a mouse hotspot)
        collected = set()
        for _ in range(12):
            acts = [a for a in ag.local_actions(o) if a[1] in ("find", "use")]
            if not acts or o.view != view:
                break
            _, kind, h = acts[0]
            o = ag.act_find(o, h) if kind == "find" else ag.act_use(o, h)
            if kind=="find":
                collected.add(h["name"])
        if (before.view==o.view and o.mg and before.used==o.used and collected
                and any(h["type"] in ("push","spush") for h in o.hot)):
            # The lab also counts a closed pickup whose name contains "mg".
            # Ignore only those closures, preserving explicit wins.
            ag._mg_done=set(getattr(ag,"_mg_done",None) or ()) | collected
            ag.emit("pickup_baseline",view=view,items=sorted(collected))
        if pickup_only(before,o,collected) and not self.engine_solved(ag):
            ag.emit("pickup_progress",view=view,items=sorted(collected))
            before = o
        if self.solved(before, o, view):
            # an item placed INTO the board also bumps the used count (Ep2 radio 2026-12-10: "use e2b3knob" counted
            # as a win, the board stayed open). A real win closes the board: wait for that, else it was setup.
            if o.view == view and o.mg and not (mg_tasks(before) - mg_tasks(o)):
                o = ag.settle(o, max_s=2.5)
            if o.view == view and o.mg and not (mg_tasks(before) - mg_tasks(o)):
                ag.say(f"  minigame {view}: item placed (used {before.used}->{o.used}), board still open: solving")
                if ms.get("key_labels"):
                    for k in ("key_tried","key_version","key_pending","key_gate"):
                        ms.pop(k,None)
                if refresh_geometry(ms, before, o):
                    ag.emit("geometry_retry", view=view, used=o.used)
                assembled = o.used > before.used
                before = o
            else:
                return self._won(ag, ms, before, o, t0, "affordances")
        if o.view == view:
            o = read_board_notes(ag, o, ms, entry_keys)
        # 2./3. per-type solvers for the top-3 styles. Explore first, solve deep later: while other work is open
        # elsewhere, solvers known to be slow wait (a parked board may just lack an item found elsewhere; Ep2: 9 min
        # on an arrows board before the next item was even looked for). Once nothing else is left, all of them run.
        # back here with no progress since the last deferral = the agent found nothing better to do: go deep now
        missing = [h for h in o.keys("push", "spush")
                   if not h.get("synthetic") and h["name"] not in o.inv]
        deep = (ms.get("deep") or (assembled and ms.get("help") and ms.get("deferred") and not missing)
                or ((ms.get("_partial_readouts") or any(k.get("linear") for k in ms.get("_set_controls") or ()))
                    and not missing)
                or not ag.other_work(view) or ms.get("deferred_epoch") == ag.epoch
                or ms.get("defer_n", 0) >= 2)               # put off twice already: go deep now
        if deep:
            ms["deep"] = True
            if os.environ.get("TD_UNSEEN") == "1" and o.view == view and ag.remaining() > 20:
                reconsider(ag, o, ms)
        ms.pop("deferred", None)
        tried = []
        # Empty sockets are evidence that the board may need an item first.
        # Keep a short probe window since the missing items might be optional.
        # Reserve time to return to exploration. A busy helper cannot monopolize the stall window.
        visit_end = time.time() + visit_seconds(ag, deep or self_contained(ms, missing))
        if missing and not getattr(ag, "focus_view", None):
            sockets=sorted(key_of(h) for h in missing)
            repeated=ms.get("_expired_sockets")==sockets and not assembled
            visit_end = min(visit_end, time.time() + (6 if repeated else 55 if deep else 15))
            if repeated:
                ag.emit("unchanged_sockets",view=view,sockets=sockets)
            ag.emit("probe_budget", view=view, missing=len(missing), deep=bool(deep))
        else:
            ms.pop("_expired_sockets",None)
        # engine-based solvers first (fast, need no clue), then the general vision-model loop, then the older
        # clue solvers as a fallback
        allf = []
        for style, p in [("*", 1.0)] + list(ms["style"] or [("unknown", 0)]):
            allf += [f for f in SOLVERS.get(style, []) if f not in allf]
        if os.environ.get("TD_UNSEEN") == "1":
            allf = [f for f in allf if f.__name__ in OBSERVED_SOLVERS]
        fast = [f for f in allf if f.__name__.startswith(("native_", "authored_", "sliders", "observed_"))]
        wand = [f for f in allf if f.__name__ == "wander"]
        rest = [f for f in allf if f not in fast and f not in wand]
        # quick solvers before the slow VLM loops, deep or not: Ep2 birds 2026-12-13 was solved by seq_feedback when
        # it ran early, but failed in a replay where wander + clue_setting ran first (13 min) and left the board spent
        begin_probes(ms, ag.epoch)
        costs = solver_costs(ms)
        quick = [f for f in rest if costs.get(f.__name__, 0) <= SLOW_S]
        slow_rest = [f for f in rest if f not in quick]
        # a clue solver tied to something the board itself shows (symbols on the wheels that also appear on a clue
        # screen) stops at once when there is no such link, so it goes before the open-ended wander (Ep1 safe 12-14:
        # wander 16 min + clue_setting 20 min used the run, clue_code never got its turn)
        linked = [f for f in slow_rest if f.__name__ in ("clue_code", "clue_digits")]
        slow_rest = [f for f in slow_rest if f not in linked]
        ordered = fast + quick + linked + wand + slow_rest
        from .ea_cluesolve import numeric_task
        setting = orientation_task(ms.get("help") or "")
        if numeric_task(ms) is True:
            # Test an explicit goal before spending minutes matching unrelated pictures.
            ordered.sort(key=lambda f: f.__name__ != "clue_digits")
        elif numeric_task(ms) is False or setting:
            priority = {"clue_setting": 0, "clue_code": 1, "clue_symbols": 2}
            ordered.sort(key=lambda f: priority.get(f.__name__, 3))
        # A colour/picture objective may describe pieces, not a code. Learn
        # their movement before sending the screen to clue-entry helpers.
        if os.environ.get("TD_UNSEEN") == "1":
            first = {"placement_constraints":"observed_place",
                     "separate_links":"observed_spatial","rearrangement":"observed_arrangement",
                     "rings_dials":"observed_arrangement",
                     "sliding_blocks":"sliders","lights_toggle":"observed_toggle"}.get(
                         (ms.get("style") or [("",0)])[0][0])
            if first:
                ordered.sort(key=lambda f:f.__name__ != first)
            # The same screen may get different labels. Test strict visible
            # layouts and instructions before starting long model loops.
            probes = {"observed_grooves","observed_clearance","observed_place","observed_vacancy","observed_ports","observed_network"}
            ordered.sort(key=lambda f:f.__name__ not in probes)
            help_text=(ms.get("help") or "").lower()
            prioritize_readout(ordered,deep,help_text)
            if deep and (ms.get("key_grid") or ("code" in help_text and set("123456789")<=set(ms.get("key_labels") or []))) and ag.clue_memory() and ms.get("key_version")!=ag.clue_memory().version:
                ordered.sort(key=lambda f:f.__name__ != "clue_keypad")
            if "codes" in help_text:
                ordered.sort(key=lambda f:f.__name__ != "ordered_dials")
            if "button" in help_text and "color" in help_text.replace("colour","color"):
                ordered.sort(key=lambda f:f.__name__ != "seq_feedback")
            # The real-time controller observes spontaneous motion before any
            # static helper can disturb a live board. Its policy uses pixels.
            ordered.sort(key=lambda f:f.__name__ != "native_realtime")
        if ms.get("key_pending") or ms.get("key_gate") is not None:
            # DIAGNOSIS 105/107 (Ep6 cw1219205625): 10 of 24 orders of a seen lit pattern were left when the visit ended
            # and the keypad was never entered again; the leftovers go first and are not deferred as slow
            ordered.sort(key=lambda f: f.__name__ != "clue_keypad")
        for style, fns in [("all", ordered)]:
            for fn in fns:
                if ag.remaining() <= 0:
                    ag.emit("visit_deadline", view=view, solver=fn.__name__)
                    break
                if o.view != view or ms.get("gated"):
                    break                   # board left, or the game refused it (precondition missing): park now
                linked_evidence = (fn.__name__ == "clue_digits" and ms.get("_digits_model")) or (
                    fn.__name__ == "clue_setting" and (numeric_task(ms) is False or setting)
                    and ag.clue_memory() and ag.clue_memory().d.get("outcomes")) or (
                    fn.__name__ == "wander" and self_contained(ms, missing)) or (
                    fn.__name__ == "clue_keypad" and (ms.get("key_pending") or ms.get("key_gate") is not None))
                if not deep and not linked_evidence and costs.get(fn.__name__, 0) > SLOW_S:
                    if not ms.get("deferred"):            # once per visit
                        ms["defer_n"] = ms.get("defer_n", 0) + 1
                    ms["deferred"] = True
                    ms["deferred_epoch"] = ag.epoch
                    continue
                tried.append(fn.__name__)
                t1 = time.monotonic()
                note0 = ms.pop(fn.__name__, None)       # this call's own verdict, not a stale one from a past visit
                try:
                    with ea_budget.visit(min(visit_end-time.time(), ag.remaining())):
                        o = fn(ag, o, ms)
                except ea_budget.VisitExpired:
                    if missing and deep and not getattr(ag, "focus_view", None):
                        ms["_expired_sockets"]=sockets
                    if fn.__name__ == "sliders":
                        ag.lab.call("up", {})
                    ag.emit("visit_deadline", view=view, solver=fn.__name__)
                    ag.say(f"  visit deadline on {view} in {fn.__name__}")
                    o = ag.settle(max_s=1.0)
                    if not deep:
                        ms["deferred"] = True
                        ms["deferred_epoch"] = ag.epoch
                    break
                except Exception as e:      # a solver bug must not end the episode
                    ag.emit("solver_error", view=view, solver=fn.__name__, err=repr(e)[:300])
                    o = ag.settle(max_s=1.0)
                finally:
                    elapsed = time.monotonic() - t1
                    ag.emit("solver_time", view=view, solver=fn.__name__, seconds=round(elapsed, 3),
                            attempt=ms["tries"], deep=bool(deep))
                costs[fn.__name__] = max(costs.get(fn.__name__, 0), elapsed)
                if self.solved(before, o, view):
                    return self._won(ag, ms, before, o, t0, fn.__name__)
                # the board closed itself right after a solver that saw its win: a reward that appears in ANOTHER
                # view (Ep2 buttons board 2026-12-13 opened a drawer in reg_4) moves no item and no used count
                if (o.view != view and view not in o.stack and str(ms.get(fn.__name__, "")).startswith("solved")):
                    return self._won(ag, ms, before, o, t0, fn.__name__)
                inert = inert_probe(ms, fn.__name__, ms.get(fn.__name__))
                if fn.__name__ not in ms and note0 is not None:
                    ms[fn.__name__] = note0
                if ms.pop("_explore_for_clue", False):
                    break
                # every control ignored its press: the game has not opened the board yet (Ep3 colour lock 12-13: 13 min
                # of wander + solvers on drums that only turned after the canister was used elsewhere). Leave it until
                # the items change, while other work is open
                # only once the gesture learner (drags and turns too) also found nothing that reacts: knobs that
                # only turn by dragging ignore every click (Ep1 knobs 12-14: parked after two click solvers)
                if (inert and o.view == view
                        and not getattr(ag, "focus_view", None) and ag.other_work(view)):
                    ms["gated"] = True
                    ms["gate_sig"] = tuple(sorted(ag._inv_cache or {}))
                    ag.emit("board_inert", view=view, solver=fn.__name__)
                    ag.say(f"  minigame {view}: no control reacts (not open yet): parked until the items change")
        ms["solvers_tried"] = sorted(set(ms.get("solvers_tried", []) + tried))
        # wait briefly: a win often plays an animation and then closes the board
        o = ag.settle(max_s=2.0)
        if self.solved(before, o, view):
            return self._won(ag, ms, before, o, t0, tried[-1] if tried else "affordances")
        ms["status"] = "unsolved"
        ms["parked_epoch"] = ag.epoch
        ms["parked_used"] = o.used
        ms["parked_wins"] = sum(m.get("status")=="solved" for m in ag.mg_state.values())
        # clues this visit gathered itself (wander looking at other screens) are no reason to come straight back:
        # only clues found after it (Ep3 s13e: the colour lock was revisited every 4-8 min for its own wander notes,
        # the run stalled at 17 % with the fishing line never picked up)
        if ms.get("clue_version") is not None:
            try:
                cm = ag.clue_memory()
                if cm:
                    cm.wait_idle(min(2, max(0,ag.remaining()-1)))
                    ms["clue_version"] = cm.version
            except Exception:  # noqa: BLE001
                pass
        ms["time_s"] = round(ms.get("time_s", 0) + time.time() - t0, 1)
        ag.emit("mg_park", view=view, tries=ms["tries"], solvers=tried)
        ag.say(f"  minigame {view}: not solved (solvers tried: {tried or 'none'})"
               + ("; slow solvers deferred until nothing else is left" if ms.get("deferred") else "") + "; leaving it")
        self.dossier(ag, ms, view)
        return self.leave(ag, o, view)

    def dossier(self, ag, ms, view):
        """Failure report for an unsolved board: a screenshot and every solver's own note (the strings, numbers and
        small lists each solver left in ms), so a fix can come from data instead of poking the live game."""
        try:
            d = ag.run_dir / "dossiers"
            d.mkdir(exist_ok=True)
            stem = f"{view.replace('.xml', '')}_try{ms.get('tries', 0)}"
            import shutil
            shot = ag.lab.observe(settle=False)["image_path"]
            shutil.copy(shot, d / f"{stem}.bmp")
            import cv2
            cv2.imwrite(str(d / f"{stem}.png"), cv2.imread(shot))     # readable by review tools that reject BMP
            notes = {}
            for k, v in ms.items():
                if k.startswith("_"):
                    continue
                if isinstance(v, (str, int, float, bool)) or v is None:
                    notes[k] = v
                elif isinstance(v, (list, tuple)) and len(json.dumps(v, default=str)) < 2000:
                    notes[k] = v
            (d / f"{stem}.json").write_text(json.dumps(notes, indent=1, default=str, ensure_ascii=False),
                                            encoding="utf-8")
            ms["dossier"] = str(d / f"{stem}.json")
        except Exception as e:
            ag.emit("dossier_error", view=view, err=repr(e)[:160])

    def _won(self, ag, ms, before, o, t0, how):
        ms["status"] = "solved"
        ms["solved_by"] = how
        ms["time_s"] = round(ms.get("time_s", 0) + time.time() - t0, 1)
        ag.emit("mg_solved", view=before.view, how=how, time_s=ms["time_s"])
        self.evidence(ag,"win",before.view)
        o = ag.settle(max_s=4.0)
        o = ag.dismiss_card(before, o)
        ag.progress(f"minigame {before.view} solved by {how}", o)
        if o.view == before.view:                       # a board that stays on screen after its win
            o = self.after_win_look(ag, o, before.view)
        return o

    @staticmethod
    def settle_display(ag, o):
        """Engine fields can stay fixed throughout a reward animation. Check pixels before leaving."""
        import cv2
        import numpy as np
        previous, quiet = None, 0
        started = time.monotonic()
        for _ in range(28):
            ag.lab.wait(0.6, floor=0.32)
            current = ag.observe()
            if current.view != o.view:
                return current
            frame = cv2.imread(ag.lab.observe(settle=False)["image_path"])
            if frame is None:
                continue
            small = cv2.resize(frame, (384, 256), interpolation=cv2.INTER_AREA)
            if previous is not None:
                delta = np.max(cv2.absdiff(previous, small), axis=2)
                quiet = quiet + 1 if np.count_nonzero(delta > 35) < 35 else 0
            previous = small
            if quiet >= 3 and time.monotonic() - started >= 2.5:
                break
        ag.emit("display_settle", view=o.view, quiet=quiet, seconds=round(time.monotonic() - started, 2))
        return current

    @staticmethod
    def collect_rewards(ag, o, view):
        """Use the normal pickup policy on a stable win screen, before leaving."""
        attempted = set()
        while o.view == view and len(attempted) < 8:
            spot = next((h for _, action, h in ag.local_actions(o)
                         if action == "find" and h["type"] == "find"
                         and not h.get("synthetic") and key_of(h) not in attempted), None)
            if spot is None:
                break
            attempted.add(key_of(spot))
            before = dict(o.inv)
            o = ag.act_find(o, spot)
            ag.emit("reward_pickup", view=view, hot=key_of(spot), changed=o.inv != before)
        return o

    def after_win_look(self, ag, o, view):
        """Preserve the result of a completed board, then check whether opening it again reveals more."""
        try:
            o = self.settle_display(ag, o)
            if o.view != view:
                return o
            ag.capture_clues(o, view=f"{view}#won")
            o = self.collect_rewards(ag, o, view)
            if o.view != view:
                return o
            o = self.leave(ag, o, view)
            parent = o.view
            if parent == view:
                return o
            entry = getattr(ag, "last_entry", None)
            origin = entry[2] if entry and entry[:2] == (parent, view) else None
            hs = [h for h in o.hot if ag.edges.get((parent, key_of(h))) == view]
            target = next((h for h in o.hot if origin and key_of(h) == key_of(origin)), None)
            if not target and origin and origin["type"] == "region":
                # A finished region can disappear from the active list. Only retry its
                # original scene position if no different active object has taken it.
                ag.lab.wait(1.0)
                current = ag.observe()
                if current.view != parent:
                    return current
                o = current
                hits = ag.lab.pick(*origin["center"]).get("hits", [])
                active = [h for h in hits if h.get("active", True)]
                if not active or active[0].get("name") == origin["name"]:
                    target = origin
            if not target and hs:
                target = hs[0]
            if not target:
                ag.emit("reopen_unavailable", view=view, parent=parent, entry=bool(origin))
                return o
            o2 = ag.act_enter(o, target)
            if o2.view == view:
                o2 = self.settle_display(ag, o2)
                if o2.view != view:
                    return o2
                ag.capture_clues(o2, view=f"{view}#won_reopen")
                ag.emit("after_win_look", view=view)
                o2 = self.collect_rewards(ag, o2, view)
                o2 = self.leave(ag, o2, view)
            else:
                ag.emit("reopen_miss", view=view, parent=parent, now=o2.view, hot=key_of(target))
            return o2
        except Exception as e:  # noqa: BLE001
            ag.emit("after_win_error", view=view, err=repr(e)[:200])
            return ag.settle(max_s=1.0)

    def leave(self, ag, o, view):
        if o.view != view:
            return o
        for h in o.keys("portal"):
            ag.click_hot(h)
            o2 = ag.settle(o, max_s=3.5)
            if o2.view != view:
                ag.edges[(view, key_of(h))] = o2.view
                return o2
        o2 = ag.go_back(o)
        return o2
