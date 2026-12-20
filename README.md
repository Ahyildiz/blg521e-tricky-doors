# Tricky Doors agent · BLG521E

A game-playing agent that explores rooms, collects items and solves puzzles across episodes. The goal is to complete a fresh episode without human input or a stored walkthrough.

## Course demonstration

[Replay the seven episodes](https://ahyildiz.github.io/blg521e-tricky-doors/) or open the [presentation](https://ahyildiz.github.io/blg521e-tricky-doors/report.html). Both work in a browser without the game. The [project report](https://s.ahyildiz.com/tricky-progress-D1f3NZUc) includes a printable PDF, an offline demo, the 15-minute presentation guide, system logs and screenshots.

The viewer reconstructs decisions from selected events and saved frames. Use the diamonds to jump to solved puzzles and Memory to inspect the source images behind model readings. The [run ledger](https://ahyildiz.github.io/blg521e-tricky-doors/#results) includes unsuccessful attempts and defines the click and gesture counters.

## Current state

**Episodes 1–6 have verified completions across different builds. A single uninterrupted run of all seven on the current build remains unverified.**

| Episodes | Fresh-run evidence | Remaining work |
| --- | --- | --- |
| 1–4 | All four reached 100% in one earlier run (`s119reg`). | Repeat on the current build. A later run stalled on Episode 2 at 84% before a keypad fix. |
| 5–6 | Both reached 100% in sequence in `s152transfer`, taking about 32 and 41 minutes. | Repeat after the latest clue-memory change. |
| 7 | Reached 97% in that same run. A separate test from a saved position finished the episode. | Verify the final lock from a fresh start. |

The agent kept an old photo of a densely printed form after the page changed to a few handwritten numbers. The latest update detects new strokes even when the page becomes visually simpler. The detector passed image comparisons, and 80 focused tests passed on the packaged agent. The follow-up live run was stopped during Episode 5, before it could validate the fix on Episode 7.

## How it works

1. The agent uses the lab's game state and interactive regions to map rooms, track inventory and decide where to explore next.
2. A vision model reads screenshots and stores clues with their source images for the current episode. The agent also reads puzzle instructions from the game data.
3. The agent selects among 22 registered solvers. They use techniques such as graph search, constraint solving, visual matching and bounded trial and error. The agent checks the game's response after acting.

Each run uses fresh profiles, live model calls and no imported clue history or static puzzle specifications. A verified win requires a 0% start, a 100% score and the episode completion screen.

## What you need

- Windows x64 with Python 3.12 and an interactive desktop session.
- A working **TrickyDoorsLab-mods** installation on the game machine, including the private game, native bridge, Python package, runtime manifest, game data and a `fresh_epNN` checkpoint for each selected episode. Use a 1536 × 1024 game window.
- A **llama.cpp** server with a vision-capable model and its matching projector. The tested setup uses Qwen4-35B-A3B UD-Q3_K_XL, mmproj-F16 and a 65,536-token context. Other model configurations are unverified.

The repository includes the agent and x64 speed helpers. Obtain the lab installation, game and model weights separately. The model server can run on another machine. Use a trusted endpoint because the agent sends it screenshots.

## Quick start

Run these PowerShell commands from the repository root. Replace the example path with your lab directory.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:TD_LAB_ROOT = 'D:\Games\TrickyDoorsLab-mods'
.\.venv\Scripts\python.exe run.py --check --episodes 1
```

The offline check verifies imports, solver registration, required files and selected profiles. It does not start the game or contact the model. You can also pass `--lab` or keep the lab directory beside the repository.

Start the lab and model in separate terminals if they are not already running. Set the lab path in the lab terminal too. Replace the model paths below with your files.

```powershell
.\.venv\Scripts\python.exe "$env:TD_LAB_ROOT\scripts\lab-service.py" --port 8792
```

```powershell
llama-server.exe -m "D:\Models\Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf" --mmproj "D:\Models\mmproj-F16.gguf" -c 65536 --fit on -fitt 2048 --host 127.0.0.1 --port 8080 -fa on --jinja -np 1
```

In the original terminal, run one episode or a series. **Starting an episode replaces the current private lab profile with its fresh checkpoint.** Keep the game visible and leave input to the agent.

```powershell
.\.venv\Scripts\python.exe run.py --episodes 1
.\.venv\Scripts\python.exe run.py --episodes 5,6,7
```

Omitting `--episodes` runs 1–7. The runner leaves both services under your control. Stop them when finished.

| Option | Default | Purpose |
| --- | --- | --- |
| `--lab` | `TD_LAB_ROOT` or automatic discovery | Local lab directory |
| `--vlm-url` | `TD_VLM_URL` or `http://127.0.0.1:8080` | Model server base URL without `/v1` |
| `--expect-model` | `TD_EXPECT_MODEL` or `Qwen4-35B-A3B` | Required substring of the single model ID returned by the server |
| `--minutes` | 80 | Time limit per episode, with a separate 16-minute stall limit |
| `--speed` | 8 | Game clock multiplier during exploration |
| `--brute-force` | `auto` | Bounded search with a 1,024-state limit |

## Results and stopping

Read `agent/runs_ea/<run-id>/evaluation.json` for scores and verified wins. Each episode directory also contains a summary, log and event trace. Exit code 2 indicates an incomplete series.

To stop between actions, create `agent/runs_ea/STOP_EA`. Remove it before the next run.
