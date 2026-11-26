# Official adapter throughput: why SubprocVecEnv runs at 69-97 steps/s per engine (2026-11-26, 16:10-16:25)

Owner of this note: debugger (read-only profiling; no file under `training/` was edited except the new
scripts in `training/reports/scripts/`). Code owners of the proposed fixes: `worker` (`official/env.py`,
`official/run.py`, `train/subproc_vec_env.py`) and `env-engineer` (timer helper `env/wintimer.py`).

Scripts (new):
- `reports/scripts/prof_official_throughput.py`: `python -m reports.scripts.prof_official_throughput inproc|subproc
  --workers W --epw E --below-normal 0|1 --timer 0|1 [--ticks N --switch-every K]`. Random actions (fixed seed),
  map DD0040 (S2) of `train-all-b3`, shaping `official_score`. Each env times every stage inside the worker
  (wrapping `make_action`, `get_state`, `LevelGeometry.update`, `Sensors.compute`, `privileged_state`,
  `ScoreTracker.update`, `obs_from_official`, map build, `new_episode`, and a `pickle.dumps` of the step
  result) and writes a JSON at close. `--timer 1` calls `timeBeginPeriod(1)` in the worker process.
- `reports/scripts/probe_map_hotswap.py`: switches maps on one live `DoomEnv` and compares against a fresh build.

Conditions: laptop shared with other agents (system CPU 20-27 % busy, free RAM 4.6-5.5 GiB), at most 4
engines per test, global timer resolution read as 1.0 ms (`NtQueryTimerResolution`) throughout, i.e. some
other process holds a 1 ms request, yet our workers did not benefit from it (see 1).

## Ranked causes

### 1. No 1 ms timer request in the worker process (about 5-6x; the whole of the reported gap)

1 worker x 1 env, 800 steps, same map and actions:

| priority | timer in worker | decisions/s | worker `make_action` mean | step p90 / p99 ms | share of steps > 8 ms |
|---|---|---|---|---|---|
| below normal | off | 107, 138 | 8.5, 6.4 ms | 29-31 / 63 | 0.15-0.24 |
| normal | off | 76 | 12.1 ms | 54 / 63 | 0.33 |
| below normal | **on** | **529** | 1.14 ms | 3.3 / 11.5 | 0.02 |
| normal | **on** | **555** | 1.08 ms | 3.3 / 9.4 | 0.015 |

4 engines:

| layout | timer off | timer on |
|---|---|---|
| 4 workers x 1 env | 96 /s (vec step p50 47.8 ms) | **590 /s** (p50 6.1 ms) |
| 1 worker x 4 envs | 43 /s (p50 85.7 ms) | **262 /s** (p50 14.3 ms) |
| 2 workers x 2 envs | - | 403 /s |

Mechanism: the time is inside `DoomGame.make_action` (Python waiting on the engine process); step latencies
fall on multiples of the 15.6 ms default Windows timer tick (31, 47, 62 ms). This is exactly ADR 0006 ruling 3
("without a 1 ms timer request the step loop is capped near 76 decisions/s"), which our old `env/` honours
(`env/wintimer.TimerRequest`, `win_timer_ms=1` in TRAIN) and the official adapter does not. Why the
in-process test in the adapter report (and my in-process rerun: 404 /s, timer off) escaped the 15.6 ms tick
while spawned workers do not is not established (Windows 11 per-process timer behaviour is the likely
reason, not verified); the fix makes it irrelevant. The 8x4 bench (`runs/official/bench-8x4`, 182-209
sample dec/s) finished **no** episode (64 steps/env/update x 5 updates, `episodes.jsonl` empty), so map
switching played no part there: that number is cause 1 plus the barrier (3) alone.

**Fix:** request the timer once per worker process. Smallest: in `OfficialEnv.__init__` (or `_ensure`)
create `env.wintimer.TimerRequest(cfg.win_timer_ms)` and release it in `close()`, with a new
`OfficialEnvConfig.win_timer_ms: int | None = None` that `official/run.py` sets to 1 (evaluator stays as is;
it is a host scheduling setting, no observation or rule impact). Add a test that a training config gets the
request (the old env has one in `tests/test_config_and_source.py`).

### 2. A new engine for every episode (map switch = 0.55-0.80 s, blocks all envs)

Measured map build (close + `make_env` + first reset) 0.53-0.70 s alone, 0.78-1.15 s when 4 build at once.
The PLR curriculum over 1,130 maps gives nearly every episode a new map, and the vector step is a barrier,
so each build stalls all 32 envs. Short-episode test (700 tics, every reset switches map, timer on):
4x1 588 -> 330 /s; 1x4 240 -> 123 /s (max single vec step 3.3 s = four serial builds in one worker).
Model at 8x4 with timer on: mean episode about 790 decisions (cap 2100-4200 tics / 4, mostly time-outs) ->
32/790 = 0.041 episode ends per vec step x about 0.7 s = **about 28 ms stall per vec step**, larger than the
step itself (about 17-20 ms).

**Fix (verified):** switch maps on the live engine. `probe_map_hotswap.py`: `game.set_doom_map(lump)`,
then set the wrapper's `map_name`, `mapinfo = load_mapinfo(wad, lump)`, `_geometry = _sensors = _last_obs = None`,
then `reset()`. On 3 maps (5-19 sectors) the first 51 observations (vitals, rays, entities) are identical to
a freshly built env with the same seed and actions; swap + reset + 50 steps took 66-105 ms against 866-950
ms for a fresh build + 50 steps. It touches private attributes of the official wrapper, so: training path
only (`OfficialEnv._ensure`, behind a config flag; the evaluator keeps rebuilding), keep the equality probe as a
test, and rebuild every N swaps if engine memory grows (not measured over long runs). Fallback with no
private access: keep each env on its map for K episodes (cuts builds K-fold; changes PLR sampling).

### 3. Serial envs per worker + a synchronous barrier (about 2x at equal engine count)

With the timer on, 4 engines give 590 /s as 4x1, 403 /s as 2x2, 262 /s as 1x4: each worker steps its envs
one after another and every vector step waits for the slowest worker (worker step p50 3.5-3.9 ms, p99 about
13 ms). **Fix:** more workers with fewer envs (e.g. 16x2 instead of 8x4; about +65 MB per extra worker
process), memory allowing. No code change.

### 4. PPO update becomes the co-bottleneck once 1-3 are fixed

`bench-8x4/metrics.jsonl`: update 1,300-1,350 decisions/s (2048-decision rollout in about 1.6 s). End to end
= 1 / (1/sample + 1/update). Not a cause of today's gap; it caps the gain.

### Ruled out (measured)

| Suspect | Measured | Verdict |
|---|---|---|
| Our adapter + wrapper Python work | `get_state` 0.03-0.04 ms, `geometry.update` 0.04-0.06, `Sensors.compute` 0.18-0.23, `privileged_state` 0.01, tracker 0.02-0.03, `obs_from_official` 0.03-0.04: total about 0.35 ms/step | negligible |
| Pickling the step result | 0.03-0.04 ms/step; info is scalars only (`expose_privileged=False`, sector arrays are not sent); `render_buffers=False` already | negligible |
| Process priority | below normal vs normal: 107-138 vs 76 /s (timer off), 529 vs 555 /s (timer on) | not a cause; keep below normal |
| BLAS threads (OpenBLAS 24 threads per process, one small `dirs @ c.T` in sensors) | 4x1 timer on: `OPENBLAS_NUM_THREADS=1` 553 /s vs default 519 / 590 /s | within noise; setting `OMP/OPENBLAS/MKL_NUM_THREADS=1` in workers is harmless and cheap |
| Child process itself | adapter report: in-process 389-427 vs child 359-403 /s | not a cause |
| Other agents' CPU | 20-27 % system CPU during all tests; the timer fix gives 5x under the same load | not the cause; adds noise |

## Estimates after fixes (not measured above 4 engines)

Inputs: 1x4 timer-on vec step 16.6 ms mean (+ about 2 ms barrier tail at 8 workers), model forward 5 ms at B=32,
update 1,300 dec/s, hot-swap about 20-30 ms per episode end (about 1 ms per vec step at 32 envs).

| Layout | fixes | sample dec/s | end to end dec/s |
|---|---|---|---|
| 8x4 today | none | 182-209 (measured) | about 170 |
| 8x4 | 1 | about 1,300 without episode ends; about 600 with per-episode rebuilds | about 420 |
| 8x4 | 1 + 2 | about 1,300 | **about 650** |
| 16x2 | 1 + 2 + 3 | about 2,000 | about 780 |
| 12x4 | 1 + 2 | about 1,700 | **about 740** (tree RSS est. 4.6 GiB vs 3.1 GiB at 8x4: check the 2.5 GiB free floor first) |

End-to-end figures are update-bound above about 1,300 sample dec/s; CPU headroom for 48 engines on 24 threads
with the timer on was not measured (timer-on engines spin more; measure system CPU at the first 12x4 minute).

## Leftover processes

All test engines closed with their runs. At 16:19 two `vizdoom.exe` were alive that this note did not start
(one created 16:19:49 by another agent's spawned worker); left alone.
