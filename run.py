"""BLG521E | Tricky Doors fresh episode runner for Windows x64."""
import argparse
import contextlib
import datetime
import importlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
AGENT = ROOT / "agent"
RUNS = AGENT / "runs_ea"
MODEL = "Qwen4-35B-A3B"


def check(lab, episodes):
    sys.path.insert(0, str(AGENT))
    for lib in ("numpy", "scipy.optimize", "cv2", "requests"):
        importlib.import_module(lib)
    from harness_ea import ea_puzzle, ea_pak
    from play_ea import agent_sources
    for folder in ("harness_ea", "lab2"):
        for path in sorted((AGENT / folder).rglob("*.py")):
            name = ".".join(path.relative_to(AGENT).with_suffix("").parts)
            if not name.endswith(".__init__"):
                importlib.import_module(name)
    ea_puzzle.Puzzles()
    names = {f.__name__ for group in ea_puzzle.SOLVERS.values() for f in group}
    missing = ea_puzzle.OBSERVED_SOLVERS - names
    if missing:
        raise SystemExit(f"Missing solvers {sorted(missing)}")
    for path in (ROOT/"speed/controller.exe", ROOT/"speed/td_speed2.dll",
                 lab/"tdlab/env.py", lab/"tdlab/direct.py"):
        if not path.is_file():
            raise SystemExit(f"Missing {path}")
    ea_pak._game_dir()
    from harness_ea.ea_lab import Lab
    Lab()
    importlib.import_module("tdlab.direct")
    importlib.import_module("tdlab.render")
    if not (lab/"runtime/manifest.json").is_file():
        raise SystemExit("Missing lab runtime manifest")
    for ep in episodes:
        path = lab/"runtime/checkpoints"/f"fresh_ep{ep:02d}"/"checkpoint.json"
        if not path.is_file():
            raise SystemExit(f"Missing fresh profile {path}")
    print(f"Checked {len(agent_sources())} files and {len(ea_puzzle.OBSERVED_SOLVERS)} solvers. Lab at {lab}")


def ps(command):
    subprocess.run(["powershell.exe", "-NoProfile", "-Command",
                    "$ErrorActionPreference='Stop';" + command], check=True)


@contextlib.contextmanager
def services():
    """Manage only the two preconfigured ssl12 tasks on an idle lab."""
    ps("""if ((Get-Process TDLabGame,llama-server -ErrorAction SilentlyContinue) -or
    (Get-NetTCPConnection -LocalPort 8792,8080 -State Listen -ErrorAction SilentlyContinue) -or
    (Get-ScheduledTask -TaskName TDLab_EA,TDLab_VLM | Where-Object State -ne Ready)){throw 'Lab busy'}""")
    since = int(time.time())
    started = []
    try:
        for task in ("TDLab_EA", "TDLab_VLM"):
            ps("Start-ScheduledTask -TaskName " + task)
            started.append(task)
        for _ in range(90):
            try:
                with socket.create_connection(("127.0.0.1", 8792), 2), \
                        urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=2):
                    break
            except OSError:
                time.sleep(2)
        else:
            raise SystemExit("Timed out waiting for game and Qwen")
        yield
    finally:
        if started:
            for task in started:
                ps("Stop-ScheduledTask -TaskName " + task)
            time.sleep(2)
            # A restore may relaunch the game outside the scheduled task's process tree.
            if "TDLab_EA" in started:
                ps(r"""
                $record = Join-Path $env:TD_LAB_ROOT 'runtime/process.json'
                if (Test-Path -LiteralPath $record) {
                    $game = Get-Content -Raw -LiteralPath $record | ConvertFrom-Json
                    $proc = Get-Process -Id $game.pid -ErrorAction SilentlyContinue
                    if ($proc -and $proc.ProcessName -eq 'TDLabGame' -and
                        $proc.Path -eq $game.executable -and
                        $proc.StartTime -ge [DateTimeOffset]::FromUnixTimeSeconds(STARTTIME).LocalDateTime) {
                        $proc | Stop-Process
                    }
                }
                """.replace("STARTTIME", str(since)))
            ps("if (Get-NetTCPConnection -LocalPort 8792,8080 -State Listen -ErrorAction SilentlyContinue) {throw 'Check lab shutdown'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", default="1,2,3,4,5,6,7", help="comma-separated episode numbers")
    parser.add_argument("--minutes", type=int, default=80, help="per episode")
    parser.add_argument("--speed", type=float, default=8)
    parser.add_argument("--brute-force", choices=["auto","first","fallback","off"], default="auto")
    parser.add_argument("--lab", type=Path, default=os.environ.get("TD_LAB_ROOT"))
    parser.add_argument("--check", action="store_true", help="offline check only")
    parser.add_argument("--ssl12", action="store_true", help="start and stop the lab and Qwen tasks on ssl12")
    parser.add_argument("--run-id", default=datetime.datetime.now().strftime("run_%Y%m%d_%H%M%S"))
    args = parser.parse_args()
    lab = args.lab or next((d/"TrickyDoorsLab-mods" for d in ROOT.parents
                            if (d/"TrickyDoorsLab-mods/tdlab/env.py").is_file()), None)
    if not lab:
        parser.error("Set --lab to your installed TrickyDoorsLab-mods folder")
    lab = lab.resolve()
    os.environ.update(TD_LAB_ROOT=str(lab), TD_UNSEEN="1", TD_NO_SPEC="1",
                      TD_CLUES="1", TD_EXPECT_MODEL=MODEL, TD_VLM_CACHE="0")
    if args.ssl12:
        os.environ["TD_VLM_URL"] = "http://127.0.0.1:8080"
    try:
        episodes = [int(x) for x in args.episodes.split(",")]
    except ValueError:
        parser.error("Provide comma-separated episode numbers")
    if len(episodes) != len(set(episodes)) or not all(1 <= e <= 25 for e in episodes):
        parser.error("Provide distinct episodes in 1..25")
    check(lab, episodes)
    if args.check:
        return 0
    if (RUNS/"STOP_EA").exists():
        parser.error("Remove agent/runs_ea/STOP_EA to resume testing")
    dest = RUNS / args.run_id
    if not args.run_id.isascii() or not args.run_id.replace("_","").isalnum() or dest.exists():
        parser.error("Use an unused run ID containing letters, digits and underscores")
    if args.minutes <= 0 or not 1 <= args.speed <= 16:
        parser.error("Use positive minutes and speed from 1 to 16")
    cmd = [sys.executable, "-I", "-B", "-X", "utf8", "-u", "play_ea.py", "--unseen",
           "--episodes", args.episodes, "--minutes", str(args.minutes), "--stall-minutes", "16",
           "--speed", str(args.speed), "--max-states", "1024", "--brute-force", args.brute_force,
           "--run-id", args.run_id]
    print("Output", dest, flush=True)
    with services() if args.ssl12 else contextlib.nullcontext():
        subprocess.run(cmd, cwd=AGENT, check=True)
    result = json.loads((dest/"evaluation.json").read_text("utf-8"))
    print("Verified completions", result["verified_wins"])
    return 0 if result["all_completed"] else 2


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    raise SystemExit(main())
