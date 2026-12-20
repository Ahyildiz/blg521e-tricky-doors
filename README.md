# Tricky Doors agent · BLG521E

Run from this folder in an interactive Windows x64 desktop session. The agent controls the private lab game. A fresh run replaces the current lab profile with the requested episode's starting profile. Keep the game visible and leave mouse and keyboard input to the agent.

## On the prepared ssl12 machine

Place this folder under the same parent as `venv-td` and `TrickyDoorsLab-mods`. Open PowerShell in this folder on ssl12.

```powershell
..\venv-td\Scripts\python.exe -B run.py --check
..\venv-td\Scripts\python.exe -B run.py --ssl12 --episodes 5,6,7
```

Omit `--episodes` to run 1 through 7 in order. Use `--episodes 1` for a single episode. The offline check does not launch the game or query Qwen. The `--ssl12` option starts and stops the existing TDLab_EA and TDLab_VLM scheduled tasks on this computer. Both must be idle. It does not connect over SSH.

## Other prepared Windows machines

Use Python 3.12 x64 and install dependencies with `python -m pip install -r requirements.txt`. This folder contains the agent and its two x64 speed helpers. It requires these external installations.

* A provisioned TrickyDoorsLab-mods installation with the private game, native bridge, tdlab Python package, runtime manifest, game data and a fresh_epNN checkpoint for each requested episode. The expected window is 1536 × 1024. Set `$env:TD_LAB_ROOT` to the installation directory if the runner cannot find it.
* A local llama.cpp server with the Qwen4-35B-A3B model and matching vision projector. The lab setup uses UD-Q3_K_XL, mmproj-F16 and a 65536-token context.

Start each service in a separate terminal, substituting the installed paths.

```powershell
python "$env:TD_LAB_ROOT\scripts\lab-service.py" --port 8792
llama-server.exe -m "<path to first Qwen4-35B-A3B GGUF shard>" --mmproj "<path to mmproj-F16.gguf>" -c 65536 --fit on -fitt 2048 --host 127.0.0.1 --port 8080 -fa on --jinja -np 1
```

Run `python -B run.py --episodes 1,2,3,4` from the submission folder. This mode leaves service startup and shutdown to you.

## Evaluation

The defaults allow 80 minutes per episode and 16 minutes without progress. Exploration uses 8× game speed. Bounded search is automatic for up to 1024 learned states. See `python run.py --help` for options. Each episode starts fresh with live model calls, no imported clue history and no static puzzle specifications.

Look in `agent/runs_ea/<run-id>/evaluation.json` for scores and verified wins. A verified win requires a fresh 0% start, 100% score and the completion screen. Each episode also has an agent log and event trace. Exit code 2 means the series was incomplete.

To request a stop, create `agent/runs_ea/STOP_EA` while playing. The agent checks between actions. Remove that file before starting again.
