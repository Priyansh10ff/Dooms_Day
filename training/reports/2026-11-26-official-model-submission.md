# Official-contract model and submission skeleton (2026-11-26)

Decisions implemented: D1-D4 of `docs/decisions/2026-11-26-template-vs-ours.md` (code under
`training/`, submission holds a small copy; rays + entities + vitals + previous action; GRU;
6 heads -> 9 buttons via `official/spec.py`).

## Files
| Path | Role |
|---|---|
| `training/agent/official_config.py` | `OfficialModelConfig` (frozen dataclass, JSON round trip) |
| `training/agent/official_model.py` | `OfficialPolicy`, `build_official_policy`, `to_tensors`, `OfficialSpec`; interface in the docstring |
| `training/agent/export_submission.py` | exporter: trainer blob / averaged file / plain state_dict / `--random-init` -> `model.pt` + `config.json` |
| `submission/agent.py` | `DoomAgent` (contract section 6) |
| `submission/ddagent/{__init__,model,spec}.py` | self-contained inference copy; `spec.py` byte-identical to `training/official/spec.py` |
| `submission/weights/model.pt`, `config.json` | random-init seed 0 weights (walking skeleton only, NOT trained) |
| `training/tests/test_official_model.py` | 17 tests |

## Model
- Rays: per ray [distance, 8-d embedding of the 6 hit types] -> 3 circular Conv1d (32, 32, 64; k5, s2; 64->32->16->8) -> Linear 128.
- Entities: `agent.encoders.EntitySetEncoder` reused unchanged (12-type embedding 16 + 5 features, empty token, masked self-attention, learned-query pooling) -> 64.
- Vitals MLP 17 -> 64 -> 32; previous action: `PrevActionEncoder` (six tables, 16) summed.
- Fusion 240 -> 256, GRUCell 256; 6 policy heads (3,3,3,2,2,2), value_ext, value_int, aux_keys (6 key flags), aux_damage, aux_monsters, goal head (7 modes, built last).
- Init: orthogonal scheme + GRU update-gate retention bias (2..256), policy gain 0.01.
- **Parameters: 590,080.** 
- Latency, 1 torch thread, CPU (this laptop): model step alone p50 0.90 ms / p99 1.86 ms; full `DoomAgent.act()` incl. `obs_from_official` and sampling, on random official observations: p50 1.53 ms, p99 4.41 ms, max 18 ms (500 calls). Budget 40 ms average, 5 s max.

## Interface for the trainer adapter
`model.spec.head_sizes / n_heads`, `model.cfg.core_hidden / fusion_dim / n_key_bits / goal_head / recurrent`,
`initial_state`, `step`, `forward_sequence`, `AgentOutput` (from `agent.model`) are the same as `A0Agent`.
Obs keys are exactly `official.spec.OBS_SHAPES` (not the old `rays/entities/self/modality`), so
`train/rollout.allocate` (reads old spec fields) and `train/trainer.py` (`build_agent`) need the adapter
change; checkpoints should store `model_config_json = OfficialModelConfig.to_json_dict()` so the exporter
can read them. `aux_keys` targets are 6 bits (vitals 8-13).

## DoomAgent
torch.set_num_threads(1); cuda only if requested and available, else cpu; loads `model.pt` with
`weights_only=True` and `strict=True`; warm-up forward in `__init__`; `reset()` zeroes GRU state and
prev_action and reseeds the sampling generator; `act()` = obs_from_official -> forward -> per-head
sample (or argmax, `decode` in config.json) -> heads_to_buttons -> int8 (9,). No rule in the path.

## Git / LFS (checked in a scratch git repo with copies of .gitignore, .gitattributes, submission/)
Nothing under `submission/` is ignored (only `__pycache__`, which validate.py skips). `model.pt` gets
`filter: lfs`; `config.json` and code are plain git. Rechecked in the real repo (D:\Dooms_Day now has
git, commit 75c576c "Initial commit"): `git check-attr filter` on model.pt = lfs, `git check-ignore` finds
nothing under submission/, `filter.lfs.clean` is configured. The new submission files are untracked.

## validate.py (local, Windows, `--device cpu`, 15:58, free RAM >= 2.5 GiB checked first)
PASSED with 4 warnings: interface OK; init 3.8 s; full episode on two_rooms.wad:MAP01 431 steps (died,
random weights), agent time 0.9 s of 21 s budget; step latency first 19 ms, p50 1.8 ms, p99 4.9 ms,
max 19 ms. Warnings: new submission files untracked / agent.py uncommitted (D:\Dooms_Day now has a git
repo; nothing committed by me), CPU pinning and peak RAM not measurable on Windows.
Windows console needs `PYTHONIOENCODING=utf-8` or validate.py crashes printing its check marks.

## validate.py --docker
NOT RUN. The Docker daemon is not running, and building `devforge-doom` downloads ubuntu, Python 3.13,
torch 2.15 and jax wheels (several GB), and Docker Desktop's VM needs about 2 GB RAM on a laptop that had
1.0-1.9 GiB free during this task. Needs Priyansh's go-ahead (download + memory), ideally when no
training runs.

## CUDA path (no engine, 500 act() calls on sampled observations, 1 thread)
init 2.2 s; first act 5.7 ms, p50 4.8 ms, p99 5.7 ms, max 6.9 ms; peak CUDA allocation 11.5 MiB.
Works, but about 3x slower per step than CPU (p50 1.5 ms) because of kernel-launch and sync overhead at
batch 1. Both fit the 40 ms budget. Option for the team: a `device` field in config.json to prefer CPU
(not built; the agent currently uses the device the scorer passes).

## Tests
`python -m pytest tests/test_official_model.py tests/test_a0_model.py tests/test_a0_encoders.py
tests/test_agent_init_schemes.py tests/test_goal_head.py` (58 passed, before the exporter-main test)
then `tests/test_official_model.py` alone 18 passed; guard tests `test_config_and_source.py
test_layout_guard.py test_teachers_isolation.py test_maps_isolation.py` 81 passed. Full suite not run
(engine tests need >= 2.5 GiB free RAM and time; several pin the old env).
