# Submission audit 01 (2026-11-26)

Repo: `D:\Dooms_Day`, HEAD `277e113` (working tree clean except two untracked eval files under `training/reports/eval/`).
Method: static reading, text search, git inspection, a static listing of the pickle opcodes in `model.pt`, and 9 engine-free pytest cases. No engine was started; `validate.py` was not run.

**Overall: FAIL until the `Dockerfile` is removed. Everything in the decision path passes.**

## Inference path traced

Scorer -> `submission/agent.py` `DoomAgent.act` (66-78)
-> `submission/ddagent/spec.py` `obs_from_official` (101-116)
-> `DoomAgent._tensors` (agent.py:62-64)
-> `submission/ddagent/model.py` `InferencePolicy.step` (167-182): `CircularRayEncoder`, `EntitySetEncoder`, `VitalsEncoder`, `PrevActionEncoder`, `fusion`, `GRUCell`, six `policy_heads`
-> per-head argmax or multinomial sample (agent.py:71-76)
-> `spec.heads_to_buttons` (spec.py:39-60) -> returned as int8 (9,).

Imports on this path: `json`, `sys`, `pathlib`, `dataclasses`, `typing`, `numpy`, `torch`, and the local `ddagent` package. Nothing else.

## Requested items

| # | Item | Verdict |
|---|---|---|
| 1 | Decision path | PASS |
| 2 | Inputs | PASS |
| 3 | Isolation and weights | PASS |
| 4 | Contract | PASS on the code; `--docker` and the CUDA path NOT VERIFIED |
| 5 | Repo hygiene | **FAIL** (Dockerfile); remote state NOT VERIFIED |
| 6 | Training-only separation | PASS, with two notes |

### 1. Decision path: PASS
- `agent.py:69` is the only source of logits. `agent.py:71-76` picks each head by `argmax` or by `torch.multinomial(softmax(logits))`. No branch reads the observation.
- The only conditional in `act` is the decode mode (`agent.py:73`), fixed by `weights/config.json` (`"decode": "sample"`).
- `heads_to_buttons` (`spec.py:39-60`) is a fixed table: head value -> one button. It reads nothing but the six head indices.
- Text search of `submission/` for `atan`, `arctan`, `math.`, `np.sin/cos/tan`, `heapq`, `networkx`, `deque`, `astar`, `dijkstra`, `bfs`: no matches.
- No fallback, override, stuck-recovery or action mask exists. The training-only heads (`value_*`, `aux_*`, `goal_head`, model.py:157-162) are built for a strict load and are not called in `step` (model.py:167-182).
- Note (not a failure): the six-head layout makes opposite buttons impossible (forward+backward and so on). This is structural, and `docs/RULES.md:16` allows action masking in any case.
- Note: `reset()` reseeds the sampler with the same seed for every map (`agent.py:57`), so play is repeatable per map. It is not a rule matter.

### 2. Inputs: PASS
- `obs_from_official` (`spec.py:101-116`) reads only `rays.distance`, `rays.hit_type`, `visible_entities.features/entity_type/mask` and `vitals`, plus the agent's own previous head action (`agent.py:77`). `rgb` and `depth` are not read.
- Processing is scaling, NaN/inf cleaning and clipping (`spec.py:106-107,114`). No feature is derived that pre-computes an answer.
- Nothing absolute: the official fields are ego-centric (`docs/CONTRACT.md:14,42,70`), and the agent adds no position, heading, map name or step counter.
- No engine access: no `vizdoom` or `doom_env` import in `submission/`.
- Runtime file access is two reads, both in `__init__`: `agent.py:37` (config.json) and `agent.py:45` (model.pt). No writes, no network, no subprocess (search for `socket|urllib|requests|http|subprocess|os.|open(|write` found nothing).

### 3. Isolation and weights: PASS
- Imports listed above; none from `training/`. The mentions of `training/` in `submission/` are comments and docstrings only.
- `training/tests/test_official_model.py:190-194` enforces this; it passed in this audit.
- `submission/ddagent/spec.py` is byte-identical to `training/official/spec.py` (`diff -q`, and the test at 156-157).
- `model.pt` (2,380,197 bytes): the pickle inside references only `collections.OrderedDict`, `torch._utils._rebuild_tensor_v2` and `torch.FloatStorage`. 66 tensors, no custom classes. Loaded with `weights_only=True` (`agent.py:45`) and `strict=True` (`agent.py:46`).
- The exporter writes a plain `{name: tensor}` dict and JSON (`training/agent/export_submission.py:52-60`).
- Parity of the inference copy with the training model is tested bit-for-bit (`training/tests/test_official_model.py:160-176`); passed.

### 4. Contract: PASS on the code
- Signature `__init__(self, observation_space, action_space, device: str)`, `reset(self) -> None`, `act(self, observation: dict) -> np.ndarray`: `agent.py:33,54,67`.
- `reset` clears the GRU state and previous action and reseeds the sampler (`agent.py:55-57`).
- `act` returns `np.int8` of shape (9,), values 0/1 (`agent.py:78`, `spec.py:44`). Checked by the test at `test_official_model.py:225-240`; passed.
- Device: `cuda` only when asked for and available (`agent.py:36`); weights mapped to CPU then moved (`agent.py:45-47`); observation tensors moved to the device (`agent.py:63`); logits brought back to CPU before sampling with a CPU generator (`agent.py:48,72`).
- One thread: `torch.set_num_threads(1)` (`agent.py:34`).
- Constants agree with `env/doom_env/spaces.py`: 64 rays (14), 6 hit types (16), 32 entities (18), 12 entity types (21-34), 17 vitals (37-55).
- **NOT VERIFIED:** `validate.py --docker` has not been run (`training/reports/2026-11-26-validate-bc1.md`, last line; README.md:252). The image has Python 3.13 and torch 2.15; the local run used 3.12 and torch 2.9.1, on Windows, with `--device cpu`. The CUDA branch has only been read, never executed. CPU pinning and peak RAM were not measurable locally.

### 5. Repo hygiene: FAIL
- **FAIL: `Dockerfile:1-37` is tracked.** The revised statement says not to submit one (`training/docs/decisions/2026-11-26-port-to-official-wrapper.md:57`). It is the template's own file, unchanged. Owner: `trainer-ops`, with Priyansh's yes. README.md:246-248 refers to it and needs rewording at the same time. `validate.py` mentions it only in a help string (33, 488), so removal does not break the local check.
- UNCLEAR: whether the `docker/` folder (`requirements.in`, `requirements.lock`) also counts. `validate.py:160` reads `docker/requirements.lock` for its import check, so removing it changes validator behaviour. For the humans to decide.
- PASS: `submission/weights/model.pt` is an LFS pointer in HEAD (oid `200313635e...`, equal to the sha256 of the working file). It is the only tracked file matching an LFS pattern.
- PASS: nothing under `submission/` is ignored or untracked (`git status --ignored submission` is empty; this audit created no `__pycache__`).
- PASS: `submission/requirements.txt` holds comments only (1-5). The local validator run on record accepted it.
- PASS: size about 35 MB (32.6 MiB tracked blobs + 2.3 MiB LFS object) of 1 GB.
- PASS: the template paths checked (`env/`, `docs/`, `docker/`, `validate.py`, `Dockerfile`, `maps/`, `tests/`) are unchanged since the initial commit and identical to the template clone.
- **NOT VERIFIED:** that the repo is public and the LFS object is on the remote. Local `main` is 1 commit ahead of `origin/main` (`277e113` is not pushed).
- Note (privacy, not a rule): `training/CLAUDE_original.md` is tracked and contains team members' names (11 matching lines) in a repo that will be public.

### 6. Training-only separation: PASS
- Pathfinding and aiming code sits in `training/teachers/` (6 files match `atan2|heapq|deque`). Other matches: `training/maps/generator.py:752-822` (`heapq`, map generation), `training/maps/qa/validate.py:377` (`atan2`, map QA), `training/train/` (`deque` for running statistics and episode diagnostics, e.g. `health_monitor.py:62`, `episode_diag.py:87`). Matches in `training/curriculum/` and `training/env/` were not read line by line. None of these is reachable from `submission/`, per its import list.
- `privileged_state()` and `env._game` are read only in `training/official/env.py:171,186` (reward and score bookkeeping), `official/score.py`, `teachers/official_drive.py:130-136`, `teachers/collect_official.py:196`, and probe scripts.
- The training observation is built by the same `obs_from_official` from the raw official dict alone (`official/env.py:178,208`), so nothing privileged enters it.
- Curriculum: the map choice enters through `options["map"]` (`official/env.py:164`) and the map name is returned in `info` only (`official/env.py:212`), never in the observation.
- Rewards: computed from the score tracker after the step (`official/env.py:193-199`); they do not touch the observation or the action.
- `expose_privileged` (`official/env.py:55,215-216`) puts ground truth in `info` only, and nothing in the repo sets it to true.
- Hot swap uses private attributes of the official wrapper (`official/env.py:77-86`) and is marked TRAINING ONLY at `official/env.py:60-63`.
- Documented in README.md:113-117, 137, 144, 159-162, 280.
- Held-out guard: `official/env.py:70-72`; only the evaluator passes `allow_heldout=True` (`official/evaluate.py:135`).
- Note: `training/tests/test_teachers_isolation.py:8` scans `agent`, `env` and `evaluate`, not `official`. A search shows `official/` imports no teacher today, but the test would not catch it. Owner: `worker`.

## docs/RULES.md, in order

| Rule | Verdict | Evidence |
|---|---|---|
| 1. Decisions from trained parameters | PASS | Items 1 and 3. No Stable-Baselines3, Sample Factory, CleanRL, RLlib or Tianshou anywhere in the repo (search: no matches). |
| 2. Training vs evaluation | PASS | The agent needs only the official observation (item 2). `env/` is the unmodified template. |
| 3. Original work | PASS on what could be checked; two parts NOT VERIFIED | No RL framework imported. No licence headers, author tags or "adapted from / based on / github.com" markers in `training/agent`, `training/train`, `training/official` or `submission/` (search: 3 matches, all ordinary prose). No `third_party` files tracked. `bc1` has no pretrained or hub load (`config.json` source `bc1.pt`; search of `official/`). NOT VERIFIED: (a) comparison against outside projects, because `third_party/downloads/` holds only the organizers' template, so there was nothing to diff against; (b) the event's official start date. Much of `training/` was written in the team's earlier repo from 2026-11-24 and copied in at `4c0b451`, after the template-based initial commit `75c576c` (2026-11-26 15:46). |
| 4. Fair play at evaluation | PASS | No engine, network, subprocess or write access in `submission/` (item 2). One thread, model of about 0.6M parameters. |
| 5. Judging flow | Not a code rule | |

## Judgement calls for `advisor` and the team

1. The submitted weights (`bc1`) are pure imitation of scripted teachers that use pathfinding and aiming. `docs/RULES.md:16-17` allows "any training-time scaffolding", and the README states it openly (README.md:11, 113-117). The revised statement calls scripts "discouraged", so the team should be ready to explain this in Q&A.
2. `docker/` folder: keep or remove (item 5).
3. Event window for rule 3.

## Must change before the final push

1. Remove `Dockerfile` and reword README.md:246-248.
2. Run `validate.py --docker` on the final commit and final weights (keep a local copy of the Dockerfile outside the repo for this).
3. Push, then confirm the repo is public and `git lfs ls-files` on a fresh clone shows the weights.
4. Re-run this audit if `submission/` changes (for new weights only: re-check the pickle listing and the LFS pointer).
