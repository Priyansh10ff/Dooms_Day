# DoomsDay: a recurrent ray-and-entity agent for "Can It Play DOOM?"

Entry for **Yugaantar 2026 · DevForge, Track 1: "Can It Play DOOM?"**. This repository was generated
from the organizers' template (`devforge-doom-template`, contract `1.0.0-draft`). The template's
wrapper (`env/`), validator (`validate.py`), test map and docs are kept. Our agent is in
`submission/`; our training pipeline is in `training/`.

Status at the time of writing (2026-11-26, evening):

- The submitted weights (`submission/weights/model.pt`, `config.json` field `"source": "bc1.pt"`) are the
  **imitation (behaviour-cloning) model**. They are not PPO-trained and not averaged.
- A PPO fine-tune from that model (`training/configs/ops/official_ppo1.ps1`) is running. It has no
  evaluated result yet.
- No rules audit of this code exists yet (see [Rules compliance](#6-rules-compliance)).

---

## 1. What the agent is

The task is to play unseen DOOM levels zero-shot through the official `doom_env` wrapper. The levels
are freedoom2, skill 3, capped at 2,100-4,200 tics, with 1 CPU thread and about 40 ms per decision. The
agent must fight, explore several rooms, open doors, find keys and reach the exit. It sees only an
ego-centric, partially observable observation.

The agent is a small recurrent network (590,080 parameters; `training/reports/2026-11-26-official-model-submission.md`):

```mermaid
flowchart LR
    OBS["official observation dict"] --> PRE["obs_from_official<br/>(training/official/spec.py)"]
    PRE --> R["CircularRayEncoder<br/>64 rays: distance + hit-type embedding"]
    PRE --> E["EntitySetEncoder<br/>32 slots: type embedding + 5 features, masked attention"]
    PRE --> V["VitalsEncoder<br/>17 vitals MLP"]
    PRE --> P["PrevActionEncoder<br/>previous 6-head action"]
    R --> F["fusion MLP 256"]
    E --> F
    V --> F
    P --> F
    F --> G["GRUCell 256<br/>(memory)"]
    G --> H["6 policy heads"]
    H --> B["heads_to_buttons<br/>MultiBinary(9)"]
    G -.-> T["training only, never read to act:<br/>value_ext, value_int, aux_keys, aux_damage,<br/>aux_monsters, goal_head (7 sub-goal modes)"]
```

All modules are our own design, written during the event in PyTorch:
`training/agent/official_model.py` (training copy) and `submission/ddagent/model.py` (inference copy, same
weight names; `training/tests/test_official_model.py` checks that both give identical outputs).

## 2. How it sees

`obs_from_official` (`training/official/spec.py`, copied byte for byte to `submission/ddagent/spec.py`)
turns the official observation dict into seven arrays. It does nothing else. `rgb` and `depth` are not used.

| Array | Shape | From | Encoder |
|---|---|---|---|
| `rays_dist` | 64 | `rays.distance` (360°, index 0 straight ahead) | `CircularRayEncoder`: per ray `[distance, 8-d embedding of hit type]`, three `Conv1d` layers (32, 32, 64 channels, kernel 5, stride 2) with **circular padding**, so ray 63 neighbours ray 0, then flatten and Linear to 128. Flattening keeps the ray position, so "ahead" and "behind" stay distinct. |
| `rays_type` | 64 | `rays.hit_type`: none, wall, door, locked door, enemy, item | (embedded above) |
| `ent_feat` | 32 x 5 | `visible_entities.features`: distance, sin/cos of relative angle, relative velocity | `EntitySetEncoder`: each slot is a 16-d type embedding plus its 5 features. A learned "empty" token, masked self-attention over the visible slots, then learned-query pooling to 64. The output does not depend on slot order, and any number of entities from 0 to 32 is handled by the mask. |
| `ent_type` | 32 | official 12-class id (melee / hitscan / projectile enemy, projectile, health, armor, ammo, weapon, key, barrel, other) | (embedded above) |
| `ent_mask` | 32 | `visible_entities.mask` | (attention mask) |
| `vitals` | 17 | health, armor, weapon, ammo, 6 key flags, own-frame velocity; divided by fixed scales | `VitalsEncoder`: MLP 17 -> 64 -> 32 |
| `prev_action` | 6 | the head action the agent executed on the previous step (zeros after `reset`) | `PrevActionEncoder`: six embedding tables, summed, 16-d |

Why the inputs cannot identify a map: every input is ego-centric. Rays and entity angles are relative to the player's
heading, velocities are in the player's frame, and nothing carries a map coordinate, map name or map
id. Entities are visible only inside the 90° view and line of sight, and rays stop at the first
blocking surface. The network therefore cannot look up a memorized layout by position. How well it
generalizes is a measured question (section 7). On full-size freedoom2 levels it does not yet reach exits.

## 3. Memory

- **GRU core** (`nn.GRUCell`, 256 units). The hidden state is the agent's only memory across steps
  and rooms. It is zeroed in `DoomAgent.reset()` before every map. The update gate is initialized
  with a retention bias (time constants 2-256 steps; `gru_update_bias_init` in
  `training/agent/official_config.py`). Its effect on this model was not measured.
- **Sub-goal head** (`goal_head`, 7 modes: explore, get_key, go_locked_door, go_exit, fight,
  open_door, recover; `training/configs/goal_modes.py`). During imitation and PPO it is trained to
  predict the teacher's current sub-goal from the GRU state. The intent is that the memory then carries
  task progress, such as "locked door seen". Whether it does was not measured. It is an auxiliary
  prediction only: no code reads it to choose an action, so it is not hierarchical control.
- **Limits.** There is no explicit map memory. A ray-built ego-centric map was planned as a stretch goal
  and was not built. In an earlier toy test on our old env, a GRU recalled a cue across 20 steps
  (8/8 seeds) but not across 60 steps (0/8 seeds) (`training/docs/decisions/0009-toy-results-memory-plan-and-first-doom-run.md`).
  How long the current model remembers on DOOM maps was not measured.

## 4. Action heads

Six categorical heads (`training/official/spec.py` `HEADS`) are mapped to the official 9 buttons by
`heads_to_buttons`:

| Head | Choices | Buttons |
|---|---|---|
| move | none / forward / backward | MOVE_FORWARD or MOVE_BACKWARD |
| strafe | none / left / right | MOVE_LEFT or MOVE_RIGHT |
| turn | none / left / right | TURN_LEFT or TURN_RIGHT |
| attack | off / on | ATTACK |
| use | off / on | USE |
| next_weapon | off / on | SELECT_NEXT_WEAPON |

Opposite buttons can never be pressed together. This comes from the action encoding, not from a mask.
At inference each head is sampled from its softmax (or argmax; `decode` in `submission/weights/config.json`,
currently `"sample"`, with a fixed seed reset per map).

## 5. Training pipeline

All of this is training-time only. None of it is imported by `submission/`.

1. **Maps: our own generator** (`training/maps/generator.py`, vanilla-format PWADs, no ACS; every one of
   the 1,338 entries in `training/maps/splits.json` has `mods: []`). The train split has **1,281 maps** in four stages: S0 navigation, S1 doors, S2 key +
   locked door, S3 monsters and pickups. Batch 4 (151 maps) adds **switch-opened doors (223), walk-over-opened
   doors (146) and damaging floors (272 patches)**. Separate splits: 20 val, 15 val2, 20 held-out. The
   loader refuses val, val2 and held-out maps in training. Every listed map regenerates byte for byte
   (`training/reports/2026-11-26-maps-batch4.md`).
2. **Scripted teachers, training only** (`training/teachers/`, driven through the official wrapper by
   `teachers/official_drive.py`). They are a route teacher (pathfinding on privileged pose and sector
   data, aiming only at monsters the student can see) and an exploration teacher (frontier exploration
   over what the player has seen). They produce labelled episodes in the student's own observation format.
   Gate results and datasets (3,364 episodes, 996,653 decisions) are in `training/reports/2026-11-26-teachers-official.md`.
3. **Behaviour cloning** (`python -m official.bc_train`). Cross-entropy on the six heads plus the sub-goal
   head, on 64-step windows with a 16-step GRU burn-in. Validation episodes are held out by map.
   `bc1.pt` was trained on 3,025 episodes, with 339 held back, for 6,000 steps
   (`training/runs/official/bc1.log`).
4. **Our own recurrent PPO** (`training/official/trainer.py`): GAE, return scaling, whole-sequence minibatches
   recomputed from the stored hidden state, and correct bootstrapping on time-outs. Options used in the
   configured run: value-only warm-up after the imitation hand-off, LR warm-up, small clip, KL early stop,
   entropy bonus, and an imitation loss on teacher data that decays exponentially to a floor.
5. **Curriculum** (`training/curriculum/config_official_b4.json`). The stages are promoted at
   success thresholds S0 0.6, S1 0.6, S2 0.5 over a 200-episode window. After the first promotion,
   each episode is a replay of a uniformly drawn earlier stage with probability 0.75 (`replay.fraction`). Maps
   inside a stage are ordered by prioritized level replay (PLR, rho 0.5, beta 1.0), and the tick cap is
   sampled per episode in 2,100-4,200. The config itself marks these thresholds as unmeasured placeholders.
6. **Checkpoint averaging** (`python -m official.average`): a uniform mean of numbered checkpoints. It is built
   and tested but has not yet been applied to a PPO model of this pipeline.
7. **Reward mirroring the official scoring categories** (`training/rewards/official_score.py`,
   `training/configs/reward_config.py`). It pays for the exit (+ health and time bonus), keys, doors opened,
   locked doors unlocked, unique 128-unit cells visited (spinning earns nothing), and kills, with caps.
   It charges for damage taken, death (more for an early death) and a small time cost. The terms are computed from
   `privileged_state()`, which the agent never sees.

Exploration signals in this pipeline: the cell-visit reward term, PLR's preference for maps the
agent fails, the exploration teacher's data in the imitation loss, and the entropy bonus. The
model has an intrinsic value head (`value_int`), but **no intrinsic or curiosity reward is wired into
the official trainer**, so that head is untrained.

Engine changes used in training only: none of the maps use ACS or game-variable changes. The training
adapter (`training/official/env.py`) requests a 1 ms Windows timer and switches maps on the live engine
(`hot_swap`) for speed. The evaluator and the submission do neither.

## 6. Rules compliance

**No rules audit of this submission exists yet.** The latest audit in our development history,
`reports/audit/2026-11-26-rules-audit-02.md` (2026-11-26, in the private development repository, not
copied here), audited our earlier, pre-port environment. Its overall verdict was FAIL, on a door-cue
sensor that this submission no longer has. It does not cover this code. Until `rules-auditor` audits `submission/` and the official
training path, this section describes mechanisms only. It is not a verdict.

| Rule (`docs/RULES.md`) | Mechanism in the code |
|---|---|
| Actions come from trained parameters | `submission/agent.py` `act()`: `obs_from_official` -> network forward -> per-head sample or argmax -> `heads_to_buttons`. There is no rule, mask, fallback or override in that path. |
| No rule trees, pathfinding or aimbots at evaluation | Pathfinding and aiming code exists only in `training/teachers/` (and map QA in `training/maps/qa/`). `submission/` imports only the standard library, `numpy`, `torch` and its own `ddagent` package. `training/tests/test_official_model.py::test_submission_imports_nothing_from_training` checks this. |
| Teachers never at inference | As above. In addition, `training/tests/test_teachers_isolation.py` forbids `training/agent`, `training/env` and `training/evaluate` from importing `teachers`. |
| Vanilla engine, official wrapper, unseen maps | The agent uses only the observation dict. It never touches the engine. `privileged_state()` is read only by training rewards, teachers and the evaluator's scoring. freedoom2 levels are never trained on. |
| Original work | Model, trainer, curriculum, teachers and map generator were written during the event. Libraries: `torch`, `numpy`, `gymnasium`, `vizdoom`, the official `doom_env`. |

## 7. Results

Evaluator: `python -m official.evaluate` on the official `doom_env`, 1 torch thread, sampling (not argmax),
seed 0, tick cap 4,200 (the most lenient end of the official 2,100-4,200 range). "Yardstick" is **our
own** weighting of the official categories (`training/official/score.py`), not the organizers'
hidden score. The val maps are unseen by training but come from the same generator as the training
maps. freedoom2 MAP01-MAP10 are full-size levels, much longer than the cap, never trained on. Imitation
values are cut to 2 decimals and random-baseline values to 4; full values are in the JSON files.

| Policy | Maps | Episodes | Exits | Deaths | Mean keys | Mean doors | Mean cells | Mean kills | Mean yardstick | Source |
|---|---|---|---|---|---|---|---|---|---|---|
| Random | our 20 val | 60 (3/map) | 2/60 (0.0333) | 8 | 0.10 | 0.35 | 12.3833 | 0.0333 | 16.1736 | `training/reports/eval/2026-11-26-official-random-val-summary.json` |
| Imitation (`bc1.pt`, submitted) | our 20 val | 60 (3/map) | 17/60 (0.2833) | 3 | 0.33 | 1.43 | 27.65 | 0.48 | 76.99 | `training/reports/eval/2026-11-26-official-bc1-val-summary.json`, `.log` |
| PPO from imitation | our 20 val | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | not measured yet |
| Random | freedoom2 MAP01-10 | 20 (2/map) | 0/20 | 14 | 0.00 | 0.55 | 14.30 | 1.05 | 0.6044 | `training/reports/eval/2026-11-26-official-random-fd2-summary.json` |
| Imitation (`bc1.pt`, submitted) | freedoom2 MAP01-10 | 20 (2/map) | 0/20 | 8 | 0.00 | 1.00 | 16.45 | 4.30 | 21.91 | `training/reports/eval/2026-11-26-official-bc1-fd2-summary.json`, `.log` |
| PPO from imitation | freedoom2 MAP01-10 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | not measured yet |

Not measured yet: the 20 held-out generated maps (kept for one final test), a 2,100-tic cap, argmax
decoding, and more than one seed.

Per-map detail (`training/reports/eval/2026-11-26-official-bc1-val.log`): the imitation model
exited 0/3 on 9 of 20 val maps, and on S2-val-502005 it visited 2.3 cells on average. On freedoom2 it
reached no exit and picked up no key. On MAP04 and MAP10 it died in both episodes
(`training/reports/eval/2026-11-26-official-bc1-fd2.log`).

Measured cost (`training/reports/eval/2026-11-26-official-bc1-val.log`): mean `act()` time per map
1.12-2.42 ms against the 40 ms budget, laptop CPU, 1 thread.

**Ablations:** none measured on this model. We make no claim that any single component (circular
padding, entity attention, sub-goal head, PLR, imitation pull) helps.

## 8. How to reproduce

All training commands run from `training/` with our system Python (3.12, torch 2.9.1, `vizdoom` 1.3.3,
the official `doom_env` installed from `env/`). No separate install file for the training
dependencies exists yet.

```bash
cd training

# Maps: check that every listed map regenerates byte for byte; batch-4 builder commands are in the module docstring
python -m maps.build_batch4 regen-check

# Teacher gates (no data saved) and datasets (training/reports/2026-11-26-teachers-official.md)
python -m teachers.collect_official --teacher route   --stages S0 S1 S2 S3 --maps-per-stage 25 --no-save --workers 2 --out reports/teachers_official/gate_route
python -m teachers.collect_official --teacher explore --stages S0 S1 S2 S3 --maps-per-stage 25 --no-save --workers 2 --out reports/teachers_official/gate_explore
python -m teachers.collect_official --teacher route   --stages S2 S3    --noise 0.1 --clean-every 2 --workers 4 --out data/teacher/off_v1_route
python -m teachers.collect_official --teacher explore --stages S0 S1 S2 --noise 0.1 --clean-every 2 --workers 4 --out data/teacher/off_v1_explore

# Behaviour cloning (flags: python -m official.bc_train --help)
python -m official.bc_train --data DIR[,DIR...] --out runs/official/bc1.pt --steps N

# PPO fine-tune from the imitation model (8 workers x 4 envs; PowerShell launcher with the exact flags)
powershell -File configs/ops/official_ppo1.ps1

# Average numbered checkpoints, then export to the submission
python -m official.average --out avg.pt ckpt1 ckpt2 ...
python -m agent.export_submission --checkpoint <checkpoint.pt | avg.pt> --out ../submission/weights/

# Evaluate (val = 20 generated val maps; freedoom2 = MAP01-MAP10 by default)
python -m official.evaluate --random --split val --episodes-per-map 3
python -m official.evaluate --checkpoint runs/official/bc1.pt --split val --episodes-per-map 3 --seed 0
python -m official.evaluate --checkpoint runs/official/bc1.pt --split freedoom2 --episodes-per-map 2 --seed 0
```

Not recorded: the exact `official.bc_train` invocation that produced `bc1.pt`, and the collection
command for the batch-4 route dataset (`data/teacher/off_v1_route_b4`).

## 9. Running the agent (template instructions)

The scorer imports `submission/agent.py` `DoomAgent` on the unmodified engine through the official
wrapper. To check it locally:

```bash
uv sync                          # Python 3.13 environment with vizdoom, gymnasium and doom_env (env/)
uv run python validate.py        # interface, full episode on maps/two_rooms.wad, timing, memory
uv run python validate.py --map path/to/your.wad:MAP01   # run the agent on any other map (repeatable)
python validate.py --docker      # the same checks inside the official image (recommended)
```

On a Windows console, set `PYTHONIOENCODING=utf-8` first, or `validate.py` crashes while printing its
check marks (`training/reports/2026-11-26-official-model-submission.md`). `--docker` uses the
official image when its tag is announced, or a local `devforge-doom` image built from the organizers'
template repository. This repository does not include a Dockerfile: the organizers ask teams not to
submit one.

Recorded validator runs: `validate.py` (local, Windows, CPU) passed with random-init weights
(`training/reports/2026-11-26-official-model-submission.md`) and with the submitted `bc1` weights
(`training/reports/2026-11-26-validate-bc1.md`: exit reached on two_rooms, p50 2.4 ms per step).
`validate.py --docker` has not been run yet.

Using the official environment directly:

```python
from doom_env import make_env
env = make_env("maps/two_rooms.wad")     # test map, not an evaluation map
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

## 10. Repository layout

```
env/                  official ViZDoom Gymnasium wrapper (doom_env); ignored by the scorer
maps/                 the template's one test map (NOT an evaluation map)
submission/agent.py   DoomAgent: the evaluation entry point
submission/ddagent/   self-contained inference copy of the model and observation spec
submission/weights/   model.pt (Git LFS) + config.json
validate.py           the organizers' validator
tests/                template tests for the wrapper and validator
docs/                 organizers' contract, rules, submission guide, evaluation details
training/
  official/           adapter to doom_env, spec, recurrent PPO trainer, BC, scoring, evaluator, averaging
  agent/              model (official_model.py), encoders, exporter
  train/              shared PPO pieces (GAE, vector envs, curriculum env, process control)
  curriculum/         stage scheduler, PLR, configs
  maps/               our map generator, QA, splits, bundles
  teachers/           scripted teachers (training only)
  rewards/            reward terms incl. official_score
  configs/            reward, model and training configs; ops launchers
  reports/            measurements and evaluation results
  docs/               project brief, Q&A notes, decision records, research notes, lessons
                      (ARCHITECTURE.md and COMPLIANCE.md are historical: they describe the pre-port agent)
  tests/              our tests
```

Organizers' docs: [CONTRACT](docs/CONTRACT.md), [RULES](docs/RULES.md),
[SUBMISSION](docs/SUBMISSION.md), [EVALUATION](docs/EVALUATION.md).
Project brief: [training/docs/PROJECT_BRIEF.md](training/docs/PROJECT_BRIEF.md).
