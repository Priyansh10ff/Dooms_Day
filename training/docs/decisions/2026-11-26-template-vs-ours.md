# Our project vs the official template (2026-11-26 15:40)

Template: `third_party/downloads/devforge-doom-template` (contract 1.0.0-draft). Our repo: D:\DoomsDay.

## 1. Differences

| Area | Official template / evaluation | Our project today | Consequence |
|---|---|---|---|
| Repo | Public repo created from the template; scorer takes the last commit on the default branch at the deadline | Private repo `Priyansh10ff/DoomsDay`, created standalone | New public repo from the template; our code copied in |
| Layout | `env/` (official wrapper source, ignored by the scorer), `submission/agent.py` + `submission/weights/` (LFS), `training/`, `validate.py`, `docker/`, `docs/`, `maps/`, `tests/` | Top-level packages `env/ agent/ train/ rewards/ intrinsic/ curriculum/ maps/ teachers/ evaluate/ tools/ configs/ tests/` | Name clash: our `env/` and `maps/` vs theirs; our code goes under `training/` (or is renamed) |
| Environment | `doom_env.DoomEnv` (vizdoom 1.3.3, freedoom2 IWAD, skill 3, frame skip 4, HUD off) | `env/doom_env.py` (our wrapper, our sensors) | Train through their wrapper so inputs match exactly |
| Observation | rgb 120x160x3, depth 120x160, vitals (17), rays 64 over 360 deg (distance + 6 hit types), visible entities 32 x (5 features + 12-class type + mask) | v4: rays 3x80 from the depth buffer (front 90 deg only), entities 24x8 from labels buffer, self vector 28, egomap 6x32x32 from sector info + spawn-relative odometry, door cue from sector info | Our egomap and door cue cannot be built at evaluation (no sector info, no position). Theirs gives 360-degree rays with door / locked-door / enemy / item types for free |
| Entity types | 12 classes: melee / hitscan / projectile enemy, projectile, health, armor, ammo, weapon, key, barrel, other | One "monster" type plus our own categories | Their typing is richer (a demon differs from a zombieman) |
| Actions | MultiBinary(9): forward, back, strafe L, strafe R, turn L, turn R, attack, use, next weapon. No run button, no turn angle | 6 heads: move 3, strafe 3, turn 7 bins in degrees per tic, attack, use, speed (run) | New action heads; no running; turning is 0 / 3.5 / 14 deg per step held, 7 deg on a tap |
| Episode length | 2,100-4,200 tics (1-2 min, 525-1,050 decisions) | 6,300 tics (3 min) | Shorter episodes, more urgency |
| Maps at evaluation | Unseen, freedoom2 textures; tiers: combat, multi-room, keys/locks, gauntlet | Our generated maps (freedoom2 resources), Freedoom Phase 1 as external check | Our generator fits; add switch/walk-over doors and damage floors |
| Scoring | Partial credit: exit (largest, plus health/time bonus), keys, doors opened, unique areas visited, kills; penalties for self-damage, early death | We optimised and measured exit success | Reward and yardstick should mirror their categories |
| Compute at evaluation | 1 CPU thread, 40 ms per decision, 8 GB RAM, 2 GB VRAM, no network, repo read-only | Model 474k parameters, CPU inference | Fits; must measure on 1 thread incl. our pre-processing |
| Python / libs | Python 3.13, torch 2.15.0, numpy 2.5.5 (official image) | Python 3.12, torch 2.9.1 | Save a plain state_dict; check with `validate.py --docker` |
| Weights | Git LFS under `submission/`, repo <= 1 GB | `*.pt` git-ignored | Track weights with LFS |
| Default reward | +1 exit, -1 death, +0.1 per kill | Our shaped rewards | Ours stays (shaping allowed) |
| Training-time access | `env.privileged_state()` (position, angle, kills, damage, sector heights, door locks), `env._game` (DoomGame) | We read the engine directly | Teachers and rewards can use these at training time only |

## 2. Reusable components

| Component | Our files | Reuse | Change needed |
|---|---|---|---|
| Recurrent PPO trainer (GAE, rollout storage, PPO loss, KL stop, lr/value warm-up, entropy, checkpoint/resume, memory guard, health monitor) | `train/` (trainer, gae, rollout, checkpoint, ...) | Yes, core of the submission | New env factory and observation spec |
| Multi-process vector env, curriculum vec env, PLR curriculum | `train/vec_env.py`, `train/curriculum_vec_env.py`, `curriculum/` | Yes | Build official envs inside workers; one env per map (their env is per map) |
| Imitation learning + DAgger, BC auxiliary loss with decay floor | `train/bc.py`, `train/bc_data.py`, `train/bc_aux.py` | Yes | Data format follows the new obs spec |
| Model building blocks: entity set attention (permutation invariant, learned-query pooling), GRU core, heads, goal head, aux heads, init schemes | `agent/` | Yes, mostly | New ray encoder (circular, 64 rays + type embedding), entity type embedding, vitals encoder, 9-button heads; egomap CNN only if we build a ray-based map |
| Teachers: route (pathfinding), combat, exploration (seen-only), USE labels, goal modes | `teachers/` | Yes (training-only) | Act through the official env: pose from `privileged_state()`, turn degrees -> turn buttons, USE as one press |
| Map generator, QA, batches 1-3 (1,130 train maps), val, held-out, bundles | `maps/` | Yes | Finish switch / walk-over doors and damage floors (gated code exists, untested) |
| Reward terms, validator, door rewards, coverage bonus | `rewards/`, `intrinsic/`, `configs/reward_config.py` | Yes | Inputs from `privileged_state()`; add "door opened", "unique area" and early-death terms to mirror scoring |
| Checkpoint averaging, decoding temperature | `tools/average_checkpoints.py`, inference | Yes | None |
| Evaluation runner, stats, video/dashboard | `evaluate/`, `tools/dashboard*` | Partly | Rewrite on the official env and scoring categories |
| Ops launcher, configs, run logging, health checks | `configs/ops_launch.py`, `configs/ops/` | Yes | New argv for the new env |
| Tests (380+) | `tests/` | Partly | Many pin our old env; keep trainer/model/reward/map tests |
| Docs, lessons, ADRs, reports, team briefing | `docs/`, `reports/` | Yes (judges read them) | Add the port and results |

## 3. Not reusable (stays as history in our repo)

`env/` sensors (depth-buffer rays, labels-buffer entities, door cue, sector-based egomap, odometry), observation versions v1-v4, our 6-head action space with turn bins and run, all trained checkpoints (inputs and outputs differ), all teacher datasets (`data/teacher/*`), the Freedoom Phase 1 evaluation path, the obs-v5 plan.

## 4. Decisions needed before starting

| # | Decision | Options | Recommendation |
|---|---|---|---|
| D1 | Where our code lives in the new repo | (a) everything under `training/` unchanged, `submission/` holds a small copy of the model code; (b) rename packages and keep them top level | (a): fewest edits; scorer reads only `submission/` |
| D2 | Inputs | (a) rays + entities + vitals; (b) plus a small depth CNN; (c) plus RGB | (a) now; (b) only if time after first submission |
| D3 | Memory | (a) GRU only; (b) GRU + ego-centric map built from official rays and our own velocity / turn presses (dead reckoning) | (a) first, (b) as stretch: it is our "custom spatial memory" innovation point |
| D4 | Action heads | (a) 6 heads: move 3, strafe 3, turn 3, attack 2, use 2, next weapon 2; (b) 9 independent buttons | (a): no contradictory presses, matches the teachers |
| D5 | Reward | (a) mirror the scoring categories (exit + health/time bonus, keys, doors opened, new areas, kills, self-damage, early death); (b) keep ours | (a) |
| D6 | Training maps | batch 1-3 + new switch/walk-over doors + damage floors; episode caps 2,100-4,200 tics | yes |
| D7 | Validation | (a) our val maps through the official wrapper; (b) plus freedoom2 MAP01-MAP10 as an external check (they use freedoom2 textures, so these are close to evaluation) | (a)+(b); keep our held-out 20 for one final test |
| D8 | Training path | imitation from teachers, then PPO fine-tune | yes |
| D9 | Repo / push | who creates the public repo from the template, and when we push | team's call |

## 5. Decisions made (2026-11-26 15:45, Priyansh)
- D1: our code under `training/` unchanged; `submission/` holds a small copy of the model code.
- D2/D3: inputs = rays + entities + vitals (+ previous action), GRU memory; ray-built memory map only as a stretch after the first scoring submission.
- D5: reward mirrors the organizers' scoring categories.
- D7: validate on our 20 val maps (official wrapper, official caps) first, and keep freedoom2 maps as an outside check.
- D4 (6 heads -> 9 buttons) and D8 (imitation, then PPO) follow the recommendation unless changed.
- D9 (who creates and pushes the public repo): open.
