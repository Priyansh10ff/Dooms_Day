# validate.py on the bc1 submission (2026-11-26 19:45, local, Windows)

Command: `PYTHONIOENCODING=utf-8 python validate.py --device cpu` from D:\Dooms_Day after
`python -m agent.export_submission --checkpoint runs/official/bc1.pt --out ../submission/weights/`.

Result: PASSED with 3 warnings.
- Repository size 35.3 MB of 1.0 GB.
- DoomAgent interface OK; init 2.8 s (limit 60 s) on cpu.
- Episode on two_rooms.wad:MAP01: 348 steps, exit reached, agent time 0.8 s of 21.0 s budget.
- Step latency: first 5 ms, p50 2.4 ms, p99 3.4 ms, max 5 ms.
- Warnings: uncommitted weights at the time (committed in a6c842c), CPU pinning and peak RAM not measurable on Windows.
`validate.py --docker` not run yet.
