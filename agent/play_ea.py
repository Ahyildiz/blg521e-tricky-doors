"""Entry point of the engine-state ("everything allowed") Tricky Doors agent: harness_ea/.

Runs on the machine with the lab (ssl12). Each episode starts from a fresh profile (checkpoint fresh_epNN = the
empty native_start profile launching episode NN) unless --checkpoint names another one, then the agent plays until
100 %, its time budget, or a stall. The score is read from the engine (used_predmets / MaxUsePredmets = the
in-game completion %), never from the agent's own claims.

  python play_ea.py --unseen --episodes 1,2,3,4 --speed 8 --minutes 80 --run-id dev1
  python play_ea.py --episode 1 --checkpoint native_start --minutes 10
Outputs: runs_ea/<run-id>/ep<NN>/{events.jsonl, summary.json, agent.log}, runs_ea/<run-id>/results.jsonl
Stop a run: create the file runs_ea/STOP_EA (checked between actions).
"""
import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from harness_ea.ea_lab import Lab, CommerceStop          # noqa: E402
from harness_ea.ea_agent import Agent                     # noqa: E402
from harness_ea.ea_puzzle import Puzzles                  # noqa: E402

RUNS = HERE / "runs_ea"


def agent_sources(root=HERE):
    """Fingerprint the runnable harness, including imported visual planning code."""
    paths=[root/"play_ea.py",root/"../run.py"]
    for folder in ("harness_ea","lab2","harness_ea/solvers"):
        paths.extend((root/folder).glob("*.py"))
    paths.extend((root/"../speed").glob("*"))
    return {p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths)}


def evaluation_report(episodes, results):
    """A missing or failed episode must never silently improve the mean."""
    scores = {}
    for row in results:
        ep, score = row.get("episode"), row.get("score_pct", row.get("engine_progress_pct"))
        if (ep in episodes and not row.get("error") and row.get("start_pct") == 0
                and isinstance(score, (int, float)) and 0 <= score <= 100):
            scores[ep] = score
    missing = [ep for ep in episodes if ep not in scores]
    wins = [row["episode"] for row in results
            if row.get("episode") in episodes and row.get("start_pct") == 0
            and not row.get("error") and not row.get("engine_read_error")
            and row.get("score_pct") == 100 and row.get("completion_screen")
            and row.get("end_reason") == "episode completion screen"
            and row.get("checkpoint") == f"fresh_ep{row['episode']:02d}"]
    return {"scores": scores, "missing_or_invalid": missing, "verified_wins": wins,
            "all_completed": bool(episodes) and wins == list(episodes) and len(results) == len(episodes),
            "mean_pct": None if missing else sum(scores.values()) / len(episodes)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episode", type=int)
    ap.add_argument("--episodes", default="")
    ap.add_argument("--checkpoint", default="", help="start checkpoint (default fresh_epNN)")
    ap.add_argument("--no-restore", action="store_true", help="play from the current game state")
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--stall-minutes", type=float, default=8)
    ap.add_argument("--run-id", default=datetime.now().strftime("ea_%m%d_%H%M"))
    ap.add_argument("--mg-checkpoints", action="store_true", help="checkpoint each new minigame (DEV episodes only)")
    ap.add_argument("--clues-from", default="", help="continue a playthrough: start with this earlier run's clue "
                    "memory for the same episode (what the agent itself saw before; with --no-restore)")
    ap.add_argument("--speed", type=float, default=1.0, help="game clock factor (clock hook, 1..16)")
    ap.add_argument("--brute-force", choices=("auto","first","fallback","off"), default="auto",
                    help="Search verified independent control cycles before clues when inexpensive (auto), "
                         "whenever affordable (first), only after clues (fallback), or never (off)")
    ap.add_argument("--max-states", type=int, default=512, help="Maximum product of learned control sizes")
    ap.add_argument("--unseen", action="store_true", required=True, help="fresh profiles, isolated memory and live Qwen routing")
    ap.add_argument("--expect-model", default="Qwen4-35B-A3B")
    a = ap.parse_args()
    if not 1 <= a.max_states <= 4096:
        ap.error("--max-states must be in 1..4096")
    eps = [a.episode] if a.episode else [int(x) for x in a.episodes.split(",") if x.strip()]
    if not eps:
        ap.error("--episode or --episodes")
    out = RUNS / a.run_id
    if a.unseen:
        if (a.no_restore or a.checkpoint or a.clues_from or a.mg_checkpoints or a.episode and a.episodes
                or a.minutes <= 0 or a.stall_minutes <= 0
                or len(set(eps)) != len(eps) or any(ep not in range(1, 26) for ep in eps)
                or not a.expect_model.strip() or Path(a.run_id).name != a.run_id or out.exists()):
            ap.error("--unseen requires unique episodes 1-25, a new run ID, fresh profiles and no checkpoint options")
        from harness_ea.ea_clues import VLM
        os.environ.update(TD_UNSEEN="1", TD_VLM_CACHE="0", TD_NO_SPEC="1", TD_CLUES="1",
                          TD_EXPECT_MODEL=a.expect_model)
        model = VLM().identify(a.expect_model)
        manifest = dict(episodes=eps, model=model, minutes=a.minutes, stall_minutes=a.stall_minutes,
                        speed=a.speed, brute_force=a.brute_force, max_states=a.max_states, cache=False, results=[])
        out.mkdir(parents=True, exist_ok=False)
        sources=agent_sources()
        (out/"sources.json").write_text(json.dumps(sources,indent=2),encoding="utf-8")
        manifest.update(static_specs=False, imported_clues=False, fresh_profiles=True,
                        source_sha256=hashlib.sha256(json.dumps(sources,sort_keys=True).encode()).hexdigest())
        def report():
            manifest.update(evaluation_report(eps, manifest["results"]))
            (out / "evaluation.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        report()
    else:
        out.mkdir(parents=True, exist_ok=True)
    lab = Lab()
    lab.speed_factor = a.speed
    for ep in eps:
        d = out / f"ep{ep:02d}"
        d.mkdir(exist_ok=True)
        logf = open(d / "agent.log", "a", encoding="utf-8")
        src = RUNS / a.clues_from / f"ep{ep:02d}" if a.clues_from else None
        if src and (src / "clues.json").exists() and not (d / "clues.json").exists():
            import shutil
            shutil.copyfile(src / "clues.json", d / "clues.json")   # image paths keep pointing at the old run

        def say(msg, logf=logf):
            line = f"{datetime.now():%H:%M:%S} {msg}"
            print(line, flush=True)
            logf.write(line + "\n")
            logf.flush()

        t0 = time.time()
        ag = None
        res = {"episode": ep, "run_id": a.run_id, "started": datetime.now().isoformat(timespec="seconds")}
        try:
            if a.unseen and VLM().identify(a.expect_model) != model:
                raise RuntimeError("Model changed between episodes")
            if not a.no_restore:
                ck = a.checkpoint or f"fresh_ep{ep:02d}"
                say(f"restore {ck}")
                r = lab.restore(ck)
                res["restore_ms"] = r.get("restore_ms")
                res["checkpoint"] = ck
                time.sleep(1.0)
            ag = Agent(lab, d, budget_s=a.minutes * 60, stall_s=a.stall_minutes * 60,
                       puzzles=Puzzles(checkpoint=a.mg_checkpoints, say=say), log=say,
                       mg_checkpoints=a.mg_checkpoints)
            ag.brute_force = a.brute_force
            ag.max_states = a.max_states
            if a.unseen:
                ag.expected_episode = ep
            s = ag.run()
            res.update(s)
        except CommerceStop as e:
            res["error"] = f"COMMERCE STOP: {e}"
            say(res["error"])
        except Exception as e:
            res["error"] = repr(e)[:500]
            res["traceback"] = traceback.format_exc()[-3000:]
            say("ERROR " + res["error"])
        if ag is not None:
            ag.events.close()
            if ag._clues:
                if not ag._clues.close():
                    res.setdefault("error", "Vision worker did not finish")
                if a.unseen:
                    res["vision_calls"] = ag._clues.vlm.calls
                    if not res["vision_calls"]:
                        res.setdefault("error", "No live vision calls")
        # the score as the engine reports it right now (independent of the agent)
        try:
            st = lab.state()["episode"]
            res["engine_progress_pct"] = st.get("progress_pct")
            res["score_pct"] = 100 if res.get("completion_screen") else res["engine_progress_pct"]
            if a.unseen and res.get("peak_pct") and res["score_pct"] == 0:
                res.setdefault("error", "Counters reset without a verified completion screen")
            res["engine_used"] = st.get("used_predmets")
            res["engine_episode_id"] = st.get("id")
            if a.unseen:
                from harness_ea.ea_pak import episode_of
                if episode_of({"episode": st}) != ep or res.get("episode") != ep or res.get("start_pct") != 0:
                    res.setdefault("error", "Episode identity or fresh start could not be verified")
        except Exception as e:
            res["engine_read_error"] = repr(e)[:200]
        res["wall_s"] = round(time.time() - t0, 1)
        if a.unseen:
            if agent_sources()!=sources:
                res.setdefault("error","Agent sources changed during evaluation")
            manifest["results"].append({k: res.get(k) for k in (
                "episode", "engine_episode_id", "checkpoint", "start_pct", "engine_progress_pct",
                "score_pct", "completion_screen", "peak_pct", "end_reason", "wall_s", "vision_calls", "error",
                "engine_read_error")})
            report()
        (d / "summary.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=lambda x: sorted(x) if isinstance(x, (set, frozenset)) else str(x)), encoding="utf-8")
        with open(out / "results.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({k: res.get(k) for k in ("episode", "engine_progress_pct", "engine_used",
                                                        "score_pct", "completion_screen", "max_use_predmets", "wall_s", "end_reason", "error")}) + "\n")
        say(f"EPISODE {ep}: engine {res.get('engine_progress_pct')}% in {res['wall_s']:.0f}s ({res.get('end_reason')})")
        logf.close()
        if (RUNS / "STOP_EA").exists():
            break


if __name__ == "__main__":
    main()
