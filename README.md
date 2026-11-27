<div align="center">

# 🎮 DoomsDay

### An AI that learned to play DOOM, and plays levels it has never seen

<img src="docs/media/demo.gif" alt="DoomsDay agent finishing an unseen validation map" width="720">

<sub>Our agent (<code>bc2_screen</code>) on an unseen validation map, 2× speed: key → locked door → 3 kills →
exit switch.<br>Left: the game. Right: what the agent sees (64 rays, 30×40 view) and its live action
probabilities.<br><i>Selected successful run; it reaches the exit in 42% of validation episodes.
Source: <code>training/reports/demo/</code>.</i></sub>

**Yugaantar 2026 · DevForge · Track 1: "Can It Play DOOM?"**

![Python](https://img.shields.io/badge/python-3.13-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-own%20model-ee4c2c)
![ViZDoom](https://img.shields.io/badge/engine-ViZDoom%20(unmodified)-555)
![validate.py](https://img.shields.io/badge/validate.py-passed-2ea44f)
![Latency](https://img.shields.io/badge/latency-2.7%20ms%20%2F%2040%20ms-2ea44f)
![Weights](https://img.shields.io/badge/weights-Git%20LFS%202.9%20MB-informational)

[Plain words](#-in-plain-words-for-everyone) ·
[Results](#-results-at-a-glance) ·
[Run it](#-run-it-in-30-seconds) ·
[Architecture](#2-architecture) ·
[Training](#4-training-pipeline-and-curriculum) ·
[Rules](#7-rules-compliance) ·
[Layout](#12-repository-layout)

</div>

---

## 📊 Results at a glance

| | Val (20 unseen maps, 2 seeds) | Held-out (20 never-touched maps) | freedoom2 MAP01–10 |
|---|:---:|:---:|:---:|
| **Score** (our yardstick) | **92.0 / 88.9** | **76.4** | 23.4 |
| **Reaches the exit** | **42%** (50 / 120) | **23%** (14 / 60) | 0% (0 / 20) |
| **Survives** | **99.2%** (119 / 120) | 96.7% (58 / 60) | 45% (9 / 20) |
| vs random buttons | 16.2 → 92.0 (**5.7×**) | – | 0.6 → 23.4 |

| Resource | Measured | Official limit |
|---|:---:|:---:|
| Time per decision (p50, 1 CPU thread) | **2.7 ms** | 40 ms |
| Peak RAM (agent process) | **536 MiB** | 8 GB |
| VRAM | 0 on CPU, ~12 MiB on CUDA | 2 GB |
| Repository size | 36.5 MB | 1 GB |

> **What is submitted:** `submission/weights/model.pt` = **`bc2_screen`**, an imitation-learned
> (behaviour-cloning) model with a camera input, actions sampled per head
> (`config.json`: `"spec_version": "official-2"`, `"use_screen": true`, `"decode": "sample"`).
> Our own recurrent PPO, curriculum, prioritized level replay and reward shaping were built and run, but no
> PPO model beat it under our selection rule ([section 8](#8-what-we-tried-that-did-not-beat-the-submitted-model)).
> The rules audit of this submission passes every item ([section 7](#7-rules-compliance)).

## 🚀 Run it in 30 seconds

```bash
uv sync                      # Python 3.13 env with vizdoom, gymnasium and the official doom_env
uv run python validate.py    # loads our agent, plays maps/two_rooms.wad, checks timing and interface
```

The repository was generated from the organizers' template (`devforge-doom-template`, contract
`1.0.0-draft`); `env/`, `validate.py`, the test map and `docs/` are the template's, unchanged.

| Folder | What is in it |
|---|---|
| `submission/` | 🧠 the agent the judges run (`agent.py` + self-contained `ddagent/` + weights) |
| `training/` | 🏋️ everything we built to train it: map generator, teachers, imitation, PPO, evaluator |
| `env/`, `validate.py`, `docs/` | 📦 the organizers' template, unchanged |

---

## 🧒 In plain words (for everyone)

### What is this?

We built a computer player for the 1993 video game **DOOM**. Nobody tells it which buttons to press: it
**learned to play** and decides every move by itself. It is then dropped into levels it has **never seen
before** and has to find the exit, open doors, pick up keys and survive monsters.

Think of a learner driver: we did not give it the map of one city to memorise; we taught it *how to drive*,
so it can manage in a city it has never visited.

### How does it "see" the game?

It gets no bird's-eye map. Like a real player, it only knows what is around it right now:

| What it gets | Everyday comparison |
|---|---|
| **64 distance "feelers"** all around it (how far is the wall; is it a door, an enemy, an item?) | a car's parking sensors |
| **A list of the things it can see** (monsters, items) and where they are relative to itself | glancing around a room |
| **A small, blurry picture of the screen** (40 x 30 pixels) | squinting at the screen; mainly lets it spot exit switches |
| **Its own health, armour, ammo and keys** | the status bar at the bottom of the game |
| **A short memory** of what it has just done and seen | remembering which way you came from |

### How did it learn?

1. **We built our own practice levels.** A level-making program we wrote created **1,281 practice levels**,
   plus separate levels kept aside only for testing.
2. **A "coach" showed it how to play.** We wrote two coach programs that play the practice levels well.
   They are allowed to cheat with full knowledge of the map, because they are only teachers.
3. **The agent copied the coach.** It studied about **634,000 coach decisions** and learned to make the same
   choices using only what it can see itself. This is called *imitation learning*.
4. **It also practised by trial and error** (*reinforcement learning*, PPO), earning points for progress like
   a game score. Those practice runs did not beat the copied version, so we kept the better one and report
   the rest honestly (section 8).

At game time the coaches are **gone**. Only the trained network plays: no hand-written rules, no route
planner, no auto-aim, as the competition rules require.

### How well does it do?

| Test | Result |
|---|---|
| 20 practice-style levels it never trained on | reaches the exit in **42%** of attempts; survives **99%** of them |
| 20 harder levels kept completely aside until the end | reaches the exit in **23%** of attempts |
| Compared with pressing random buttons | **5.7x** higher score (16 -> 92) |
| Compared with our earlier version (no picture input) | about **20%** higher score; hits exit switches about **3x** more often |
| Speed | about **3 milliseconds** per decision (the limit is 40) |
| Picks exactly the coach's move | **78%** of the time (each single control: 96% on average) |

**Honest weak spots:** on long, full-size official levels it explores and fights but does not reach the exit
in time; it dies in fights more than we would like; and "find the key, then go back to the locked door" is
still hard for it.

### Does it follow the rules?

Yes. Every move comes from the trained network; it sees only what a player would see; it runs on the normal,
unmodified game; it never trains on the official levels; and all of it was written during the hackathon.
Details: section 7.

### Words you will see below

| Word | Meaning |
|---|---|
| Agent / model / network | the computer player |
| Weights | the numbers the network learned; its "brain" file (`submission/weights/model.pt`) |
| Rays | the 64 distance feelers |
| GRU | the part that gives it short-term memory |
| Teacher | the coach program, used only during training |
| BC (behaviour cloning) | learning by copying the coach |
| PPO | learning by trial and error with a score |
| val / held-out | test levels the agent never trained on |
| freedoom2 | the free version of DOOM II that the judges use |
| Tic | one game tick (35 per second) |

---

# 🔧 Technical description

---

## 1. Problem

The task is to play unseen DOOM levels zero-shot through the official `doom_env` wrapper. The levels
are freedoom2 at skill 3, capped at 2,100-4,200 tics, with 1 CPU thread and about 40 ms per decision. The
agent must fight, explore several rooms, open doors, find keys and reach the exit. It sees only an
ego-centric, partially observable observation. No dataset is given, and a policy that memorizes one map's
button sequence fails on the next map.

## 2. Architecture

The agent is a small recurrent network in PyTorch. All modules are our own design, written during the
event: `training/agent/official_model.py` (training copy) and `submission/ddagent/model.py` (inference
copy, same weight names; `training/tests/test_official_model.py` checks that both give identical outputs).

```mermaid
flowchart LR
    OBS["official observation dict"] --> PRE["obs_from_official<br/>(training/official/spec.py)"]
    PRE --> R["CircularRayEncoder<br/>64 rays: distance + hit-type embedding"]
    PRE --> E["EntitySetEncoder<br/>32 slots: type embedding + 5 features, masked attention"]
    PRE --> S["ScreenEncoder<br/>rgb pooled to 3x30x40, 3 strided Conv2d"]
    PRE --> V["VitalsEncoder<br/>17 vitals MLP"]
    PRE --> P["PrevActionEncoder<br/>previous 6-head action"]
    R --> F["fusion MLP 256"]
    E --> F
    S --> F
    V --> F
    P --> F
    F --> G["GRUCell 256<br/>(memory)"]
    G --> H["6 policy heads"]
    H --> B["heads_to_buttons<br/>MultiBinary(9)"]
    G -.-> T["training only, never read to act:<br/>value_ext, value_int, aux_keys, aux_damage,<br/>aux_monsters, goal_head (7 sub-goal modes)"]
```

There is no curiosity module in the final model or the final trainer: the model has an intrinsic value
head (`value_int`), but no intrinsic reward is wired into the official trainer, so that head is untrained.

Parameter count: 720,000 for the submitted camera model `bc2_screen`
(`training/reports/2026-11-27-validate-bc2.md`); 590,080 for the rays-only model `bc1`
(`training/reports/2026-11-26-official-model-submission.md`).

### Action heads

Six categorical heads (`training/official/spec.py` `HEADS`) map to the official 9 buttons through the fixed
table `heads_to_buttons`:

| Head | Choices | Buttons |
|---|---|---|
| move | none / forward / backward | MOVE_FORWARD or MOVE_BACKWARD |
| strafe | none / left / right | MOVE_LEFT or MOVE_RIGHT |
| turn | none / left / right | TURN_LEFT or TURN_RIGHT |
| attack | off / on | ATTACK |
| use | off / on | USE |
| next_weapon | off / on | SELECT_NEXT_WEAPON |

Opposite buttons can never be pressed together. This comes from the action encoding, not from a mask.
At inference each head is sampled from its softmax with a torch generator reseeded per map
(`decode: "sample"` in `submission/weights/config.json`).

### Memory

- **GRU core** (`nn.GRUCell`, 256 units). Its hidden state is the agent's only memory across steps and
  rooms. `DoomAgent.reset()` zeroes it before every map. The update gate is initialized with a retention
  bias (time constants 2-256 steps; `gru_update_bias_init`). Its effect was not measured.
- **Sub-goal head** (`goal_head`, 7 modes: explore, get_key, go_locked_door, go_exit, fight, open_door,
  recover). In imitation it is trained to predict the teacher's current sub-goal from the GRU state, so
  that the state should carry task progress such as "locked door seen". Whether it does was not
  measured. No code reads it to choose an action, so it is not hierarchical control.
- **Limits.** There is no explicit map memory; a ray-built ego-centric map was a stretch goal and was not
  built. In an earlier toy test on our old environment, a GRU recalled a cue across 20 steps (8/8 seeds) but
  not across 60 (0/8) (`training/docs/decisions/0009-toy-results-memory-plan-and-first-doom-run.md`). How long
  the current model remembers on DOOM maps was not measured.

## 3. Observation design and why it generalizes

`obs_from_official` (`training/official/spec.py`, copied byte for byte to `submission/ddagent/spec.py`,
`SPEC_VERSION = "official-2"`) turns the official observation dict into eight arrays. `depth` is not used.

| Array | Shape | From | Encoder |
|---|---|---|---|
| `rays_dist`, `rays_type` | 64, 64 | `rays.distance`, `rays.hit_type` (360°, index 0 ahead; none, wall, door, locked door, enemy, item) | `CircularRayEncoder`: per ray `[distance, 8-d type embedding]`, three `Conv1d` (32, 32, 64 channels, kernel 5, stride 2) with **circular padding**, so ray 63 neighbours ray 0; flatten (keeps ahead vs behind), Linear to 128. |
| `ent_feat`, `ent_type`, `ent_mask` | 32x5, 32, 32 | `visible_entities`: distance, sin/cos of relative angle, relative velocity; official 12-class type; mask | `EntitySetEncoder`: type embedding + features per slot, learned "empty" token, masked self-attention, learned-query pooling to 64. Independent of slot order; handles 0-32 entities. |
| `screen` | 3x30x40 | official `rgb` (120x160) averaged over 4x4 pixel blocks | `ScreenEncoder`: three strided `Conv2d` (16, 32, 32 channels; kernels 5, 3, 3; stride 2), Linear to 128. |
| `vitals` | 17 | health, armor, weapon, ammo, 6 key flags, own-frame velocity, fixed scales | MLP 17 -> 64 -> 32 |
| `prev_action` | 6 | the head action executed on the previous step (zeros after `reset`) | six embedding tables, summed, 16-d |

**Why the camera was added.** Exit switches read as plain walls in the official rays (`spec.py` docstring,
decision of 2026-11-26 22:00). The 30x40 screen is the only input that can show a switch texture.

**Why the inputs cannot identify a map.** Every input is ego-centric and partially observable:

- Rays and entity angles are relative to the player's heading; velocities are in the player's frame.
- Entities appear only inside the 90° view and line of sight; rays stop at the first blocking surface.
- The screen is the player's own view.
- Nothing carries a map coordinate, map name or map id, so the network cannot look up a memorized layout by
  position. How well it generalizes is measured in section 5.

## 4. Training pipeline and curriculum

All of this is training-time only. None of it is imported by `submission/`.

1. **Maps: our own generator** (`training/maps/generator.py`; vanilla-format PWADs, no ACS; every map in
   `training/maps/splits.json` has `mods: []`). The train split has **1,281 maps** in four stages: S0
   navigation, S1 doors, S2 key + locked door, S3 monsters and pickups. Batch 4 (151 maps) adds
   **switch-opened doors (223), walk-over-opened doors (146) and damaging floors (272 patches)**. Separate
   splits: 20 val, 15 val2, 20 held-out; the loader refuses them in training. Every listed map regenerates
   byte for byte (`training/reports/2026-11-26-maps-batch4.md`).
   *Why batch 4 exists:* on Freedoom E1M1/E1M2 an earlier model pressed USE at doors that open only from a switch
   or a walk-over line elsewhere, and our generator had only made USE-opened doors
   (`training/docs/decisions/2026-11-26-port-to-official-wrapper.md`).
2. **Scripted teachers, training only** (`training/teachers/`, driven through the official wrapper by
   `teachers/official_drive.py`): a **route teacher** (pathfinding on privileged pose and sector data, with a
   combat sub-controller that aims only at monsters the student can see) and an **exploration teacher**
   (frontier exploration over what the player has seen). They record episodes in the student's own
   observation format. The camera datasets (`off_v2_route`, `off_v2_route_b4`, `off_v2_explore`) are in
   `training/reports/2026-11-26-teachers-official.md`.
3. **Behaviour cloning** (`python -m official.bc_train`): cross-entropy on the six heads plus the sub-goal
   head, 64-step windows with a 16-step GRU burn-in, validation held out by map.
   - `bc1.pt` (rays only): 3,025 training episodes, 6,000 steps (`training/runs/official/bc1.log`).
   - `bc2_screen.pt` (**submitted**): initialized from `bc1` (65 tensors copied, fusion layer grown, 8 new
     tensors), 2,274 camera episodes (634,347 decisions; 2,038 train, 236 held back by map), 6,000 steps
     (`training/runs/official/bc2_screen.log`).
4. **Our own recurrent PPO** (`training/official/trainer.py`): GAE, return scaling, whole-sequence
   minibatches from the stored hidden state, bootstrapping on time-outs, value-only warm-up, LR warm-up,
   small clip, KL early stop, entropy bonus, and an imitation loss decaying to a floor. Two runs; neither was
   adopted (section 8).
5. **Curriculum** (`training/curriculum/config_official_b4.json`): stage promotion at success thresholds
   (S0 0.6, S1 0.6, S2 0.5, 200-episode window; the config marks them as unmeasured placeholders), 0.75
   replay of earlier stages, prioritized level replay inside a stage, tick cap sampled in 2,100-4,200. Used
   by the PPO runs only.
6. **Reward** (`training/rewards/official_score.py`): mirrors the official scoring categories (exit plus
   health and time bonus, keys, doors, unlocks, unique 128-unit cells, kills, damage, death, time cost),
   computed from `privileged_state()`, which the agent never sees. Used by PPO only.
7. **Exploration signals.** In the submitted weights the only one is the exploration teacher's data. The
   PPO runs added the cell-visit reward, PLR and the entropy bonus. No curiosity reward exists in this trainer.
8. **Engine changes used in training only:** no ACS or game-variable changes in any map. The training
   adapter (`training/official/env.py`) requests a 1 ms Windows timer and switches maps on the live engine.
   This took 8x4 training from 182-209 sampled decisions/s to 581 decisions/s end to end
   (`training/reports/2026-11-26-official-throughput.md`, `training/reports/2026-11-26-official-adapter.md`).
   The evaluator and the submission use neither.

## 5. Results

Evaluator: `python -m official.evaluate` on the official `doom_env`, 1 torch thread, sampled actions,
4,200-tic cap, 3 episodes per map (freedoom2: 2). "Score" is **our own copy** of the official categories
(`training/official/score.py`), not the organizers' hidden score. Val maps are unseen in training but come
from the same generator; held-out maps use wider settings (room sizes 5-17, more monsters;
`training/reports/2026-11-27-night-log.md`). freedoom2 MAP01-MAP10 are full-size levels, never trained on;
no policy reached an exit there within the cap. Scores are cut to 2 decimals from the JSON summaries.

| Policy | Maps (episodes, seed) | Exits | Deaths | Mean cells | Mean kills | Score | Source (`training/reports/eval/`) |
|---|---|---|---|---|---|---|---|
| Random | val (60, s0) | 2/60 | 8 | 12.38 | 0.03 | 16.17 | `2026-11-26-official-random-val-summary.json` |
| `bc1` rays only | val (60, s0) | 17/60 | 3 | 27.65 | 0.48 | 76.99 | `2026-11-26-official-bc1-val-summary.json` |
| `bc1` rays only | val (60, s1) | 16/60 | 1 | 27.31 | 0.45 | 74.24 | `2026-11-26-official-bc1-seed1-val-summary.json` |
| **`bc2_screen` (submitted)** | val (60, s0) | 25/60 | 0 | 26.00 | 0.43 | 91.97 | `2026-11-26-official-bc2-val-summary.json` |
| **`bc2_screen` (submitted)** | val (60, s1) | 25/60 | 1 | 24.05 | 0.45 | 88.86 | `2026-11-26-official-bc2-val-s1-summary.json` |
| **`bc2_screen` (submitted)** | held-out (60, s0) | 14/60 | 2 | 35.18 | 0.65 | 76.37 | `2026-11-27-official-bc2-heldout-summary.json` |
| Random | freedoom2 (20, s0) | 0/20 | 14 | 14.30 | 1.05 | 0.60 | `2026-11-26-official-random-fd2-summary.json` |
| `bc1` rays only | freedoom2 (20, s0) | 0/20 | 8 | 16.45 | 4.30 | 21.91 | `2026-11-26-official-bc1-fd2-summary.json` |
| **`bc2_screen` (submitted)** | freedoom2 (20, s0) | 0/20 | 11 | 19.95 | 4.85 | 23.41 | `2026-11-26-official-bc2-fd2-summary.json` |

**Switch exits.** 12 of the 20 val maps end at an exit switch (36 episodes per seed). `bc2_screen` exits
11/36 (s0) and 13/36 (s1) of them (`training/reports/2026-11-27-night-log.md`); `bc1` exits 4/36 (s0) and
3/36 (s1), counted from the per-map rows of `2026-11-26-official-bc1-val.log` and
`2026-11-26-official-bc1-seed1-val.log` with `exit_kind` from `training/maps/splits.json` (the same count
reproduces `bc2`'s 11/36 from `2026-11-26-official-bc2-val.log`).

Read with care:

- `bc1` vs `bc2_screen` is **not a controlled ablation** of the camera: `bc2` started from `bc1`, trained
  6,000 more steps, and used a different dataset with many switch-exit episodes.
- On freedoom2 the camera model died more often than `bc1` (11 vs 8 of 20).
- Held-out is one seed. On held-out it exits 14/60, against 25/60 on val.
- Per-map mean `act()` time on val: 1.95-2.59 ms against the 40 ms budget, laptop CPU, 1 thread
  (`2026-11-26-official-bc2-val.log`).

Demo videos of `bc2_screen` (three val successes, chosen as successes, and one labelled freedoom2 MAP01
death): `training/reports/demo/README.md`.

## 6. Ablations

None of the model components (circular padding, entity attention, screen encoder, sub-goal head, retention
bias) has a controlled ablation. We make no claim that any single component helps. The comparisons that
were measured are the alternatives in section 8.

## 7. Rules compliance

The audit of the final camera submission, `training/reports/audit/2026-11-27-submission-audit-02.md`
(2026-11-27, HEAD `c5fc8f1`), found no rule failure:

| Check | Result | Evidence |
|---|:---:|---|
| Decision path | ✅ PASS | logits only from the network, per-head sampling, fixed button table |
| Inputs | ✅ PASS | screen is only the official `rgb` averaged over 4x4 blocks; `depth` unread; nothing absolute; no engine, network or write access |
| Isolation | ✅ PASS | `submission/ddagent/spec.py` byte-identical to `training/official/spec.py`; parity tests pass; weights are plain tensors |
| Contract | ✅ PASS | `validate.py` passes |
| Hygiene | ✅ PASS | no Dockerfile; LFS pointer matches |
| Training-only separation | ✅ PASS | teachers, rewards and privileged state never imported by `submission/` |
| Not verified | ⚠️ | `validate.py --docker` and 1-CPU pinning. Peak RAM was measured later on Windows: 536 MiB |

The earlier audit of `bc1` (`2026-11-26-submission-audit-01.md`) failed only on the then-present Dockerfile.

Mechanisms in the code:

| Rule (`docs/RULES.md`) | Mechanism |
|---|---|
| Actions come from trained parameters | `submission/agent.py` `act()`: `obs_from_official` -> network forward -> per-head sample -> `heads_to_buttons`. No rule, mask, fallback or override. |
| No pathfinding or aimbots at evaluation | Pathfinding and aiming exist only in `training/teachers/` (and map QA). `submission/` imports only the standard library, `numpy`, `torch` and its own `ddagent` package (`test_submission_imports_nothing_from_training`). |
| Vanilla engine, unseen maps | The agent reads only the observation dict and never touches the engine. `privileged_state()` is read only by training rewards, teachers and the evaluator's scoring. freedoom2 is never trained on. |
| Original work | Model, trainer, curriculum, teachers and map generator were written during the event. |

## 8. What we tried that did not beat the submitted model

Selection rule (`training/reports/2026-11-27-night-log.md`): a candidate replaces the submission only if it
beats it on the same val maps and seeds (paired, by the score categories), is not worse on freedoom2, and
passes `validate.py`.

| Candidate | Val score s0 / s1 | freedoom2 | Decision | Source (`training/reports/eval/` unless noted) |
|---|---|---|---|---|
| PPO run 1 from `bc1`, average of u300-u600 | 58.43 / - | not run | dropped | `2026-11-26-official-ppo1avg-val-summary.json` |
| PPO run 1, checkpoint u600 | 69.25 / - | not run | dropped | `2026-11-26-official-ppo1-u600-val-summary.json` |
| PPO run 2 (gentle, from `bc2_screen`, 724 updates), average u400-u724 | 75.96 / 86.36; paired vs `bc2`: -9.3 +- 5.5 | not run | dropped | `2026-11-27-official-ppo2avg-val{,-s1}-summary.json`; paired figure from `training/reports/2026-11-27-night-log.md` |
| PPO run 2, last checkpoint u724 | 91.98 / - (ties `bc2`; seed 0 only) | not run | not adopted | `2026-11-27-official-ppo2last-val-summary.json` |
| Greedy (argmax) decoding of `bc1` | 82.31 (vs 76.99 sampled) | 12.94 (vs 21.91 sampled) | kept sampling | `2026-11-26-official-bc1-greedy-{val,fd2}-summary.json` |
| DAgger round 1, `bc3_dagger` | 65.69 / 64.45 | 39.32 | val lost | `2026-11-27-official-bc3-{val,val-s1,fd2}-summary.json` |
| DAgger round 1, `bc3b_dagger` | 73.12 / 84.10 | 28.02 | val lost | `2026-11-27-official-bc3b-{val,val-s1,fd2}-summary.json` |

Greedy decoding was tested on `bc1` only, not on `bc2_screen`. The DAgger models fought and survived better
on freedoom2 but lost exits on val; the night log's likely cause (not tested) is that the stalled-state
DAgger labels and slow exploration data diluted route following.

## 9. Limits and known failure modes

- No exit on any full-size freedoom2 level within 4,200 tics (0/20 for every policy).
- Most switch exits are still missed (11/36 and 13/36 on val).
- Memory is the GRU only; no map memory; long backtracking is untested.
- The sub-goal head is predicted, not used to act.
- No curiosity or intrinsic reward in the final trainer.
- One to two seeds per measurement; the score is our own copy of the categories.

## 10. How to train

All training commands run from `training/` with our system Python (3.12, torch 2.9.1, `vizdoom` 1.3.3, the
official `doom_env` installed from `env/`). No separate install file for the training dependencies exists.

```bash
cd training

# Maps: check that every listed map regenerates byte for byte
python -m maps.build_batch4 regen-check

# Teacher gates and datasets (training/reports/2026-11-26-teachers-official.md)
python -m teachers.collect_official --teacher route   --stages S0 S1 S2 S3 --maps-per-stage 25 --no-save --workers 2 --out reports/teachers_official/gate_route
python -m teachers.collect_official --teacher route   --stages S2 S3    --noise 0.1 --clean-every 2 --workers 4 --out data/teacher/off_v1_route
python -m teachers.collect_official --teacher explore --stages S0 S1 S2 --noise 0.1 --clean-every 2 --workers 4 --out data/teacher/off_v1_explore

# Behaviour cloning (flags: python -m official.bc_train --help)
python -m official.bc_train --data DIR[,DIR...] --out runs/official/bc1.pt --steps N

# PPO fine-tunes (not adopted; PowerShell launchers with the exact flags)
powershell -File configs/ops/official_ppo1.ps1
powershell -File configs/ops/official_ppo2_screen.ps1

# Average checkpoints, export to the submission
python -m official.average --out avg.pt ckpt1 ckpt2 ...
python -m agent.export_submission --checkpoint runs/official/bc2_screen.pt --out ../submission/weights/

# Evaluate and record demos
python -m official.evaluate --checkpoint runs/official/bc2_screen.pt --split val --episodes-per-map 3 --seed 0
python -m official.evaluate --checkpoint runs/official/bc2_screen.pt --split freedoom2 --episodes-per-map 2 --seed 0
python -m official.record --wad freedoom2 --map MAP01 --seed 0 --out reports/demo
```

Not recorded: the exact `official.bc_train` invocations for `bc1.pt` and `bc2_screen.pt`, and the
collection commands for the camera (`off_v2_*`) datasets.

## 11. How to run inference on a new map

The scorer imports `submission/agent.py` `DoomAgent` on the unmodified engine through the official wrapper.

```bash
uv sync                          # Python 3.13 environment with vizdoom, gymnasium and doom_env (env/)
uv run python validate.py        # interface, full episode on maps/two_rooms.wad, timing, memory
uv run python validate.py --map path/to/your.wad:MAP01   # run the agent on any other map
```

On a Windows console, set `PYTHONIOENCODING=utf-8` first, or `validate.py` crashes while printing its
check marks. Recorded validator run: `validate.py --device cpu` passed on the `bc1` weights (exit on
two_rooms, p50 2.4 ms per step; `training/reports/2026-11-26-validate-bc1.md`) and on the final
`bc2_screen` weights (exit on two_rooms, p50 2.6-2.8 ms, p99 6.8-7.6 ms; `training/reports/2026-11-27-validate-bc2.md`).
`validate.py --docker` was not run (the team
chose to skip it), and the repository has no Dockerfile, as the organizers ask.

```python
from doom_env import make_env
env = make_env("maps/two_rooms.wad")     # test map, not an evaluation map
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

## 12. Repository layout

```
env/                  official ViZDoom Gymnasium wrapper (doom_env)
maps/                 the template's one test map (NOT an evaluation map)
submission/agent.py   DoomAgent: the evaluation entry point
submission/ddagent/   self-contained inference copy of the model and observation spec
submission/weights/   model.pt (Git LFS) + config.json
validate.py           the organizers' validator
docs/                 organizers' contract, rules, submission guide, evaluation details
training/
  official/           adapter to doom_env, spec, recurrent PPO, BC, scoring, evaluator, recorder
  agent/              model (official_model.py), encoders, exporter
  curriculum/ maps/ teachers/ rewards/ configs/ train/ tests/
  reports/            measurements, evaluation results, audit, demo videos
  docs/               project brief (PROJECT_BRIEF.md), Q&A notes, decision records
                      (ARCHITECTURE.md and COMPLIANCE.md are historical: pre-port agent)
```

Organizers' docs: [CONTRACT](docs/CONTRACT.md), [RULES](docs/RULES.md),
[SUBMISSION](docs/SUBMISSION.md), [EVALUATION](docs/EVALUATION.md).
Project brief: [training/docs/PROJECT_BRIEF.md](training/docs/PROJECT_BRIEF.md).
