# DoomsDay: Project Brief

Track 1, "Can It Play DOOM?" (Yugaantar 2026 · DevForge). Final state, 2026-11-27.

## 1. Unique selling point

DoomsDay is a small recurrent agent that plays from the official wrapper's ego-centric telemetry plus a
30x40 camera image. Everything in it is our own design, written during the event:

- a **circular ray encoder** that treats the 64 rays over 360° as a ring with no seam;
- an **entity set encoder** for any number of typed, visible entities, in any order;
- a **low-resolution screen encoder**, added because exit switches read as plain walls in the rays;
- a **training pipeline** built on our own map generator (1,281 training maps, including switch-opened
  doors, walk-over doors and damaging floors) and scripted training-time teachers that the network imitates.

The submitted model `bc2_screen` is pure imitation. Our own recurrent PPO and DAgger were run and measured,
but did not beat it. Pathfinding and aiming exist only in the teachers; at evaluation every button press is
sampled from the network's output.

## 2. Neural architecture

```
official obs dict
 |- rays (64): distance + hit type --> CircularRayEncoder (3x Conv1d, circular pad) --> 128 -+
 |- visible_entities (32 slots) ----> EntitySetEncoder (masked attention, pooling) ----> 64 --+
 |- rgb 120x160 -> 3x30x40 ---------> ScreenEncoder (3x strided Conv2d) -------------> 128 -+
 |- vitals (17) --------------------> MLP ---------------------------------------------> 32 --+
 |- previous action (6 heads) ------> embeddings --------------------------------------> 16 --+
                                         fusion MLP 256 -> GRUCell 256 (memory)
        6 policy heads (move, strafe, turn, attack, use, next weapon) -> 9 buttons
        training only, never read to act: values, aux heads, goal_head (7 sub-goals)
```

- **Inputs** are ego-centric: no coordinates, map names or ids. Entities appear only inside the 90° view
  and line of sight; the screen is the player's own view. `depth` is not used.
- **Actions.** Six categorical heads; opposite buttons can never be pressed together, by encoding, not mask.
- **Cost.** Per-map mean `act()` on val is 1.95-2.59 ms on one CPU thread, against a 40 ms budget
  (`training/reports/eval/2026-11-26-official-bc2-val.log`).

## 3. Spatial memory design

Memory is the 256-unit GRU state, reset before every map. Two design choices aim at what it keeps; neither
effect was measured: an update-gate retention bias (time constants 2-256 steps), and a 7-way sub-goal
head (explore, get key, go to locked door, go to exit, fight, open door, recover) trained to predict the
teacher's sub-goal from the GRU state. Nothing reads that head to act.

Limits: no explicit map (a ray-built map was not built); memory length on DOOM maps not measured.

## 4. Training and exploration pipeline

1. **Maps.** Vanilla-format PWADs, no ACS, four stages (navigation; doors; key + locked door; monsters).
   Batch 4 adds 223 switch-opened doors, 146 walk-over doors and 272 damaging-floor patches, built after an
   earlier model stuck at remote-opened doors on Freedoom E1M1/E1M2. Val (20), val2 (15) and held-out (20) are
   refused in training (`training/reports/2026-11-26-maps-batch4.md`).
2. **Teachers (training only).** A route teacher (privileged pose and sectors, a combat sub-controller that
   aims only at monsters the student can see) and an exploration teacher (frontier exploration over seen
   cells). They record episodes in the student's observation format.
3. **Behaviour cloning.** Six heads plus sub-goal, 64-step windows, 16-step burn-in. `bc2_screen` starts
   from the rays-only `bc1` and trains 6,000 steps on 2,274 camera episodes (634,347 decisions)
   (`training/runs/official/bc2_screen.log`).
4. **Built and run, not in the final weights:** our own recurrent PPO (GAE, sequence minibatches,
   imitation loss to a floor), a stage curriculum with prioritized level replay, and a reward that mirrors
   the official categories. In the final weights the only exploration signal is the exploration teacher's
   data. There is no curiosity reward.
5. **Engineering.** An adapter to the official `doom_env`; a 1 ms timer and live map switching took 8x4
   training from 182-209 sampled to 581 end-to-end decisions/s (`training/reports/2026-11-26-official-throughput.md`,
   `-official-adapter.md`). Training path only.

## 5. Results

Official `doom_env`, sampling, 4,200-tic cap, 3 episodes per map (freedoom2: 2). Score is our own copy of
the official categories. Val maps are unseen but come from our generator. Sources:
`training/reports/eval/*-summary.json`.

| Policy | Val s0 / s1 | Val exits s0 / s1 | Held-out (s0) | freedoom2 MAP01-10 |
|---|---|---|---|---|
| Random | 16.17 / - | 2/60 | - | 0.60 (14 deaths) |
| `bc1` rays only | 76.99 / 74.24 | 17/60, 16/60 | - | 21.91 (8 deaths) |
| **`bc2_screen` (submitted)** | **91.97 / 88.86** | **25/60, 25/60** | 76.37, 14/60 exits | 23.41 (11 deaths) |

- Switch exits on val (36 episodes per seed): `bc2_screen` 11 and 13, `bc1` 4 and 3. The latter are
  counted from the per-map eval logs and the map list.
- `bc1` to `bc2` is not a controlled camera ablation: `bc2` also had more training and new data.
- No policy reached an exit on the full-size freedoom2 levels within the cap.

## 6. What did not beat it

Rule: a candidate must beat the submission on the same val maps and seeds (paired), be no worse on
freedoom2, and pass `validate.py` (`training/reports/2026-11-27-night-log.md`).

| Candidate | Val | freedoom2 | Outcome |
|---|---|---|---|
| PPO run 1 from `bc1` (avg u300-u600) | 58.43 | - | lost |
| PPO run 2 from `bc2` (avg u400-u724) | 75.96 / 86.36, paired -9.3 +- 5.5 | - | lost; last checkpoint tied (91.98, s0) |
| Greedy decoding (`bc1`) | 82.31 | 12.94 | kept sampling |
| DAgger `bc3_dagger` | 65.69 / 64.45 | 39.32 | lost on val |
| DAgger `bc3b_dagger` | 73.12 / 84.10 | 28.02 | lost on val |

DAgger fought better on long levels but lost exits on short maps, where the exit is the largest score item.

**Limits.** No exits on full-size levels; most switch exits still missed; GRU-only memory; the sub-goal head
is not used to act; no curiosity bonus; one or two seeds per number. Rules audit of the final camera
submission (`training/reports/audit/2026-11-27-submission-audit-02.md`): no rule failure on any item.
