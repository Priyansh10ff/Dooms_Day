# DoomsDay: Project Brief

Track 1, "Can It Play DOOM?" (Yugaantar 2026 · DevForge). Status as of 2026-11-26, evening.

## 1. Unique selling point

DoomsDay is a small recurrent agent (590,080 parameters) that never sees pixels. It plays from the
official wrapper's ego-centric telemetry only. To make that work we built three things ourselves:

- a **circular ray encoder** that treats the 64 rays over 360° as a ring with no seam;
- an **entity set encoder** that handles any number of typed, visible entities, in any order;
- a **training pipeline** built around our own procedural map generator. It makes 1,281 training maps,
  including switch-opened doors, walk-over-opened doors and damaging floors. The network imitates
  scripted teachers, and our own recurrent PPO then fine-tunes it with a reward that mirrors the
  official scoring categories. The submitted weights are the imitation model. The PPO fine-tune is
  running and has not been evaluated.

Pathfinding and aiming exist only inside the training-time teachers. At evaluation every button press
is a sample from the network's output distribution.

## 2. Neural architecture

```
official obs dict
 |- rays: distance + hit_type (64) -> CircularRayEncoder ---------> 128 -+
 |    per ray [distance, 8-d type emb]; 3x Conv1d, circular padding      |
 |- visible_entities (32 slots) ----> EntitySetEncoder -----------> 64 --+
 |    type emb + 5 features; empty token; masked self-attention;         |
 |    learned-query pooling (order-invariant, 0..32 entities)            |
 |- vitals (17, fixed scaling) -----> MLP ------------------------> 32 --+
 |- previous action (6 heads) ------> embeddings -----------------> 16 --+
                                                                         v
                                                          fusion MLP 256
                                                                         v
                                                     GRUCell 256 (memory)
                  +------------------------------------------------------+
                  v                                                      v
 6 policy heads: move 3, strafe 3,          training only, never read to act:
 turn 3, attack 2, use 2, next weapon 2     value_ext, value_int, aux_keys,
                  v                         aux_damage, aux_monsters,
 heads_to_buttons -> MultiBinary(9)         goal_head (7 sub-goal modes)
```

- **Inputs.** All inputs are ego-centric, with no coordinates or map identity. Rays are relative to the
  heading. Entity angles and velocities are in the player's frame. Entities appear only inside the
  90° view and line of sight. The `rgb` and `depth` buffers are not used.
- **Actions.** Six categorical heads replace nine independent buttons. Opposite buttons (forward and
  back, left and right) can never be pressed together. The encoding guarantees this; it is not a mask.
- **Inference cost.** Full `act()` p50 is 1.53 ms on one CPU thread on random observations
  (`training/reports/2026-11-26-official-model-submission.md`). Mean `act()` on the val maps is
  1.12-2.42 ms per map (`training/reports/eval/2026-11-26-official-bc1-val.log`). The budget is 40 ms.
- **Code.** `training/agent/official_model.py` (training) and `submission/ddagent/model.py` (inference
  copy; a test checks that both give identical outputs).

## 3. Spatial memory design

Memory is the 256-unit GRU state. It is reset before every map and carried across all decisions of
that map. Two design choices aim at what the GRU keeps; neither effect has been measured:

1. **Update-gate retention bias at initialization.** Units start with time constants spread from 2 to
   256 steps.
2. **Sub-goal auxiliary head.** During imitation and PPO, a 7-way head (explore, get key, go to locked
   door, go to exit, fight, open door, recover) is trained to predict the teacher's current sub-goal
   from the GRU state. The intent is that the memory then carries progress such as "locked door seen".
   Nothing reads this head to act.

Limits:

- There is no explicit map. A ray-built ego-centric occupancy map was a stretch goal and was not built.
- In a toy test on our earlier environment, the GRU recalled a cue across 20 steps but not across 60
  (ADR 0009, `training/docs/decisions/`).
- Memory length on DOOM maps has not been measured.

## 4. Training and exploration pipeline

1. **Maps.** Our generator writes vanilla-format PWADs with no ACS. There are 4 stages: navigation,
   doors, key + locked door, and monsters with pickups. The 1,281 training maps include 223
   switch-opened doors, 146 walk-over-opened doors and 272 damaging-floor patches. Val (20), val2 (15)
   and held-out (20) are separate, and the loader refuses them in training
   (`training/reports/2026-11-26-maps-batch4.md`).
2. **Teachers (training only).** A route teacher plans on privileged pose and sector data and aims only
   at monsters the student can see. An exploration teacher explores from what the player has seen.
   The route teacher exited 25/25 on each of S0-S3 at skill 3 within 4,200 tics, and 71/75 on batch-4 maps.
   The datasets hold 3,364 successful episodes and 996,653 decisions
   (`training/reports/2026-11-26-teachers-official.md`).
3. **Behaviour cloning.** The six heads and the sub-goal head are trained on 64-step windows with a
   16-step burn-in. Validation episodes are held back by map.
4. **Recurrent PPO (our own).** GAE, return scaling, and sequence minibatches from the stored hidden
   state. After the imitation hand-off: a value-only warm-up, LR warm-up, clip 0.1, KL early stop,
   entropy bonus 0.005, and an imitation loss decaying to a 0.75 floor
   (`training/configs/ops/official_ppo1.ps1`). Checkpoint averaging is built but not yet applied.
5. **Curriculum.** Stage promotion at success thresholds, 75% replay of earlier stages, prioritized
   level replay inside a stage, and a tick cap sampled per episode in 2,100-4,200.
6. **Reward.** It mirrors the official categories: exit plus health and time bonus, keys, doors opened,
   unlocks, unique 128-unit cells (spinning earns nothing), kills, damage taken, early death and a small
   time cost. It is computed from `privileged_state()`, which the agent never sees.
7. **Exploration.** The signals are the cell-visit reward, PLR's preference for maps the agent fails,
   exploration-teacher data and the entropy bonus. No curiosity or intrinsic reward is wired into this
   trainer.

## 5. Results so far

Official `doom_env`, sampling, seed 0, 4,200-tic cap. Yardstick is our own weighting of the official
categories, not the organizers' score. The val maps are unseen but come from our generator.
Imitation values are cut to 2 decimals, random-baseline values to 4.

| Policy | Maps (episodes) | Exits | Deaths | Mean cells | Mean yardstick |
|---|---|---|---|---|---|
| Random | 20 val (60) | 2/60 | 8 | 12.3833 | 16.1736 |
| Imitation `bc1` (submitted) | 20 val (60) | 17/60 | 3 | 27.65 | 76.99 |
| Random | freedoom2 MAP01-10 (20) | 0/20 | 14 | 14.30 | 0.6044 |
| Imitation `bc1` (submitted) | freedoom2 MAP01-10 (20) | 0/20 | 8 | 16.45 | 21.91 |
| PPO from imitation | both | TBD | TBD | TBD | TBD |

Sources: `training/reports/eval/2026-11-26-official-{random,bc1}-{val,fd2}-summary.json`.

What this shows: imitation beats random on our val maps and on freedoom2. It reaches no exit on the
full-size freedoom2 levels. The held-out maps, the PPO model and ablations have not been measured.
