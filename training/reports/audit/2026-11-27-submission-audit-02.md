# Submission audit 02 (2026-11-27)

Repo: `D:\Dooms_Day`, HEAD `c5fc8f1` (2 commits ahead of `origin/main` = `12e60bb`). Working tree: one modified file (`training/reports/2026-11-27-night-log.md`) and untracked files under `training/` only. `submission/` is identical in the working tree, HEAD and `origin/main`.
Reason for the re-audit: camera input added (spec `official-2`, `screen` (3,30,40)), screen encoder in `submission/ddagent/model.py`, final weights `bc2_screen`, sampling decode.
Method: static reading, text search, git inspection, static listing of the pickle opcodes in `model.pt`, 31 engine-free pytest cases, one `validate.py --device cpu` run (one engine, no other engine or Python process was running before it), and an engine-free `DoomAgent` call on CPU and CUDA with a synthetic observation. No tracked file and nothing under `submission/` was changed (the validator may have rewritten the git-ignored `_vizdoom.ini` in the repo root); `git status --ignored submission` was empty before and after.

**Overall: PASS on all six items and on every code rule. No rule failure. One documentation defect must be fixed before the final push: the README still describes the previous agent (bc1, no camera).**

## Inference path traced

Scorer -> `submission/agent.py` `DoomAgent.act` (66-78)
-> `submission/ddagent/spec.py` `obs_from_official` (114-130), which calls `screen_from_rgb` (106-111)
-> `DoomAgent._tensors` (agent.py:62-64)
-> `submission/ddagent/model.py` `InferencePolicy.step` (202-219): `CircularRayEncoder` (64-86), `EntitySetEncoder` (89-122), `VitalsEncoder` (148-157), `PrevActionEncoder` (160-173), `ScreenEncoder` (125-145, new), `fusion`, `GRUCell`, six `policy_heads`
-> per-head multinomial sample or argmax (agent.py:71-76; `config.json` sets `"decode": "sample"`)
-> `spec.heads_to_buttons` (spec.py:42-63) -> returned as int8 (9,).

Imports on this path: `json`, `sys`, `pathlib`, `dataclasses`, `typing`, `numpy`, `torch`, and the local `ddagent` package. Nothing else.

## Requested items

| # | Item | Verdict |
|---|---|---|
| 1 | Decision path | PASS |
| 2 | Inputs, including the new screen | PASS |
| 3 | Isolation, weights, spec identity, parity test | PASS |
| 4 | Contract | PASS (`validate.py` on CPU passed; CUDA branch now executed); `--docker`, CPU pinning and peak RAM NOT VERIFIED |
| 5 | Repo hygiene | PASS on the rules (no Dockerfile, LFS correct); README stale (must change); remote state NOT VERIFIED |
| 6 | Training-only separation | PASS, with two notes |

### 1. Decision path: PASS
- `agent.py:69` is the only source of logits. `agent.py:71-76` picks each head by `torch.multinomial(softmax(logits))` or `argmax`. The only conditional in `act` is the decode mode (`agent.py:73`), fixed at load from `weights/config.json` (`"decode": "sample"`). No branch reads the observation.
- `heads_to_buttons` (`spec.py:42-63`) is a fixed table from head index to button. It reads only the six head indices.
- The screen adds no decision logic: `model.py:213-214` appends the encoder output to the fusion input, nothing more. `use_screen` (`model.py:185-186,197`) is a fixed config value, not a per-step choice.
- Text search of `submission/*.py` for `atan`, `arctan`, `math.`, `np.sin/cos/tan`, `heapq`, `networkx`, `deque`, `astar`, `dijkstra`, `bfs`: no matches.
- No fallback, override, stuck-recovery or action mask. Training-only heads (`value_*`, `aux_*`, `goal_head`, model.py:191-196) are built for the strict load and are not called in `step` (202-219).
- Notes carried over, not failures: the six-head layout makes opposite buttons impossible (structural; `docs/RULES.md:16` allows masking anyway). `reset()` reseeds the sampler with the same seed every map (`agent.py:57`).

### 2. Inputs: PASS
- `obs_from_official` (`spec.py:114-130`) reads `rays.distance`, `rays.hit_type`, `visible_entities.features/entity_type/mask`, `vitals`, `rgb`, plus the agent's own previous head action (`agent.py:77`). `depth` is not read (checked by search, and by test: changing `depth` leaves all eight arrays equal).
- The screen is only the official `rgb` downsampled: `screen_from_rgb` (`spec.py:106-111`) takes the mean over 4x4 pixel blocks, rounds, clips to 0-255, and moves channels first, giving (3,30,40) uint8. The model scales it by 1/255 (`model.py:145`). No detection, no template match, no colour rule, no crosshair or aim feature. `rgb` is an official observation key (`docs/CONTRACT.md:25`), so this needs nothing a mod provides.
- Other processing is unchanged: scaling, NaN/inf cleaning, clipping (`spec.py:119-120,127`). No feature pre-computes an answer.
- Nothing absolute: the official fields are ego-centric (`docs/CONTRACT.md:14`), and the agent adds no position, heading, map name or step counter.
- No engine access: no `vizdoom` or `doom_env` import in `submission/` (the two text matches are in the `spec.py` docstring, lines 1 and 8).
- Runtime file access is two reads in `__init__`: `agent.py:37` (config.json) and `agent.py:45` (model.pt). No writes, network or subprocess (search for `socket|urllib|requests|http|subprocess|os.|open(|write`: no matches).

### 3. Isolation and weights: PASS
- `submission/ddagent/spec.py` is byte-identical to `training/official/spec.py`: `cmp` reports no difference; both have sha256 `ce57def1...33e43`. Also enforced by `training/tests/test_official_model.py:157-158`.
- Parity test: `python -m pytest -q tests/test_official_model.py tests/test_teachers_isolation.py` from `training/` gave **31 passed**. This includes bit-for-bit output parity of the submission copy against the training model with and without the screen (`test_official_model.py:162`), the no-imports-from-training check (193), and the agent contract test (228).
- Imports: none from `training/`. Mentions of `training/` in `submission/` are comments and docstrings only.
- `model.pt` (2,902,293 bytes, 74 tensors, 720,000 parameters): the pickle references only `collections.OrderedDict`, `torch._utils._rebuild_tensor_v2` and `torch.FloatStorage`; no custom classes. The 8 new tensors are `screen.conv.{0,2,4}.*` and `screen.out.0.*`. Loaded with `weights_only=True` and `strict=True` (`agent.py:45-46`).
- The submitted tensors are equal, key for key and value for value, to `training/runs/official/bc2_screen.pt` (compared in this audit). `config.json` says `"source": "bc2_screen.pt"`, `"spec_version": "official-2"`, `"use_screen": true`, `"decode": "sample"`; `agent.py:38-39` refuses a spec mismatch.

### 4. Contract: PASS
- Signature `__init__(self, observation_space, action_space, device: str)`, `reset(self) -> None`, `act(self, observation: dict) -> np.ndarray`: `agent.py:33,54,67`.
- `reset` clears the GRU state and previous action and reseeds the sampler (`agent.py:55-57`).
- `act` returns `np.int8`, shape (9,), values 0/1 (`agent.py:78`, `spec.py:47`).
- One thread: `torch.set_num_threads(1)` (`agent.py:34`).
- `validate.py --device cpu` on this tree: **PASSED with 2 warnings**. Size 36.3 MB of 1 GB; requirements OK; interface OK; init 4.5 s (limit 60 s); `two_rooms.wad:MAP01` 451 steps, exit reached, agent time 1.4 s of 21.0 s; step latency first 5 ms, p50 2.6 ms, p99 6.8 ms, max 8 ms (budget 40 ms average). Warnings: the agent could not be pinned to 1 CPU on Windows; peak RAM could not be measured (needs Linux).
- CUDA branch, engine-free, synthetic observation with random `rgb`: `DoomAgent(None, None, "cuda")` ran 5 `act` calls, int8 (9,), values in {0,1}, peak allocated GPU memory about 12 MiB (limit 2 GB). This closes audit 01's "CUDA branch never executed", on local torch 2.9.1 only.
- **NOT VERIFIED:** `validate.py --docker` (official image: Python 3.13, torch from `docker/requirements.lock`); timings under real 1-CPU pinning; peak RAM. `README.md:254` itself says `--docker` has not been run.

### 5. Repo hygiene: PASS on the rules; README must be updated
- PASS: no `Dockerfile` is tracked or present (`git ls-files | grep -i dockerfile` and `find`: nothing). Removed in `f6179d3`. `README.md:248` states that none is included. `docker/requirements.in` and `docker/requirements.lock` remain, unchanged from the template; `validate.py` reads the lock file. Whether that folder counts is still a question for the humans (audit 01, judgement call 2).
- PASS: `submission/weights/model.pt` in HEAD is an LFS pointer, oid `ebebb6e1...6113`, size 2902293, equal to the sha256 and size of the working file. `git lfs ls-files` lists it. It is the only tracked file matching an LFS pattern. `bc2_screen.pt` and other checkpoints under `training/runs/` are not tracked.
- PASS: nothing under `submission/` is ignored, untracked or modified (`git status --short --ignored submission` is empty before and after the runs).
- PASS: `submission/requirements.txt` holds comments only.
- PASS: `env/`, `docs/`, `docker/`, `validate.py`, `maps/`, `tests/`, `pyproject.toml`, `uv.lock`, `.gitattributes` have no diff against the initial template commit `75c576c`.
- **Must change (documentation, owner `trainer-ops`; not a rule FAIL, but judges read the README and line 51 contradicts the code):**
  - `README.md:10`: says `config.json` has `"source": "bc1.pt"`; it is `bc2_screen.pt`.
  - `README.md:25`: 590,080 parameters; the submitted model has 720,000.
  - `README.md:51`: "seven arrays ... `rgb` and `depth` are not used"; there are eight arrays and `rgb` is used (downsampled to 3x30x40). `depth` is still unused.
  - `README.md:120-121, 176, 179, 185-190, 215, 226-227, 230`: training recipe, results tables and commands name `bc1` as the submitted model.
  - `README.md:182`: says the 20 held-out maps are not measured yet; an untracked `training/reports/eval/2026-11-27-official-bc2-heldout-summary.json` exists.
  - `README.md:252-253`: the validate record is for `bc1` (p50 2.4 ms); this audit measured p50 2.6 ms with `bc2_screen`.
  - The architecture section should name the screen encoder (three Conv2d layers, 128-d output, last fusion columns).
- **NOT VERIFIED:** that the repo is public and the LFS object is on the remote (no network check was made). `origin/main` (`12e60bb`) already holds the same `submission/` tree as HEAD, and `git lfs status` lists no LFS objects waiting to be pushed, which is consistent with the weights being on the remote but does not prove it.
- Note (privacy, not a rule): `training/CLAUDE_original.md` is still tracked and contains team members' names.

### 6. Training-only separation: PASS
- Training observation: `training/official/env.py:191` and `:221` return `S.obs_from_official(raw, self._prev_action)`, where `raw` is the official wrapper's observation (`env.py:183,197`). The screen in training is therefore the same official `rgb`, pooled by the same function as at evaluation. The engine is built by the official `make_env` (`env.py:160-162`) with `render_buffers` on whenever the spec has a screen (`env.py:71-73`), and a config that would give black screens is refused (`env.py:81-83`).
- Privileged data: `privileged_state()` is read at `env.py:184,199` for the score tracker and reward only, and goes to `info` (`env.py:223-230`), and only when `expose_privileged` is set (`env.py:228-229`). It never enters the observation. Other readers: `official/score.py`, `teachers/official_drive.py:130-136`, `teachers/collect_official.py:243,418`.
- Rewards are computed after the step from the tracker (`env.py:206-212`); they touch neither observation nor action.
- Map name goes to `info["map"]` only (`env.py:225`).
- Teachers: no `teachers` import in `official/`, `agent/`, `train/` or `evaluate/` (search: no matches). Pathfinding and aiming stay in `training/teachers/`. `tests/test_teachers_isolation.py` passed.
- Held-out guard: `env.py:78-80`. Callers of `allow_heldout=True`: `official/evaluate.py:134` and, new since audit 01, `official/record.py:210`. The recorder writes MP4 frames and a JSON-lines summary (`record.py:136-174,219`), not training data. The DAgger collector (`teachers/collect_official.py --student`, new) takes its maps from the train split only (`collect_official.py:111,134,151`, `resolve(map_id, "train", ...)`).
- Hot swap still uses private attributes of the official wrapper (`env.py:88-97`), marked TRAINING ONLY (`env.py:63-65`).
- `bc2_screen` was trained in this repo: imitation on 2,274 episodes, started from `bc1.pt` with the screen encoder as 8 new tensors (`training/runs/official/bc2_screen.log:1-3`). No pretrained vision weights: no `torchvision`, `timm` or `hub.load` anywhere in the repo.
- Note (carried over, owner `worker`): `training/tests/test_teachers_isolation.py:8` scans `agent`, `env`, `evaluate`, not `official`. A search shows `official/` imports no teacher today, but the test would not catch it.
- Note: the comment at `env.py:59` ("evaluator only") is now out of date, since the recorder also sets the flag.

## docs/RULES.md, in order

| Rule | Verdict | Evidence |
|---|---|---|
| 1. Decisions from trained parameters | PASS | Items 1 and 3. No Stable-Baselines3, Sample Factory, CleanRL, RLlib or Tianshou in the repo (search: no matches in code). Encoding `rgb` by block averaging is "preprocessing and encoding observations" (`docs/RULES.md:16`). |
| 2. Training vs evaluation | PASS | The agent needs only official observation keys (item 2). `env/` is the unmodified template. |
| 3. Original work | PASS on what could be checked; two parts NOT VERIFIED | No RL framework imported; no licence headers, author tags or "adapted from / based on / github.com" markers in `training/agent`, `training/train`, `training/official`, `submission/` (one ordinary-prose match, `train/run_doom.py:538`). No `third_party` files tracked. No pretrained weights. NOT VERIFIED, as in audit 01: (a) comparison against outside projects (nothing to diff against); (b) the event's official start date, given that much of `training/` was written from 2026-11-24 in the team's earlier repo. |
| 4. Fair play at evaluation | PASS | No engine, network, subprocess or write access in `submission/`. One thread; 720,000 parameters; about 12 MiB GPU memory; p50 2.6 ms per step. |
| 5. Judging flow | Not a code rule | |

## Judgement calls for `advisor` and the team

1. Unchanged from audit 01: the weights are imitation of scripted teachers (with DAgger data collected but, per the log, `bc2_screen` is the BC model). Training-time scaffolding is allowed (`docs/RULES.md:16-17`) and the revised statement calls scripts "discouraged"; be ready to explain it.
2. `docker/` folder: keep or remove.
3. Event window for rule 3.

## Must change before the final push

1. Update `README.md` to the submitted agent (lines listed under item 5): `bc2_screen`, eight inputs including the downsampled `rgb`, 720,000 parameters, screen encoder, current results and validate figures.
2. Run `validate.py --docker` on the final commit if Docker is available (Dockerfile kept outside the repo); otherwise say plainly in the README that it was not run.
3. Push HEAD (2 commits ahead), then confirm on a fresh clone that the repo is public and `git lfs ls-files` shows `submission/weights/model.pt` with oid `ebebb6e1...`.
4. If `submission/` or the weights change again (for example a PPO fine-tune from `official_ppo2_screen.ps1`), re-run `validate.py`, the parity test, the pickle listing and the LFS pointer check.
