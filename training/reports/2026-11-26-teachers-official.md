# Teachers through the official doom_env (2026-11-26)

## Gate 1: route teacher (16:10; official env, skill 3, 4200-tic cap, 25 random train maps per stage, no noise)
Source: `reports/teachers_official/gate_route/summary.json` (100 episodes, 108 s on 2 engines, 0 errors).

| Stage | Exit | Deaths | Timeouts | Exit <= 2100 / 3150 / 4200 tics | Mean tics to exit | Kills |
|---|---|---|---|---|---|---|
| S0 | 25/25 | 0 | 0 | 25 / 25 / 25 | 289 | 0 |
| S1 | 25/25 | 0 | 0 | 25 / 25 / 25 | 408 | 0 |
| S2 | 25/25 | 0 | 0 | 25 / 25 / 25 | 675 | 0 |
| S3 | 25/25 | 0 | 0 | 23 / 25 / 25 | 1239 | 148 |

S3: 153 monsters seen, 2,231 attack labels, 44 next-weapon presses, lowest final health 16.
2 of 25 S3 maps need more than 2100 tics, so a 2100 cap would cut them; every map finished within 3150.
Route dataset collection started 16:12 (S2 + S3, all train batches 1-3, 4 episodes per map, noise 0.1, clean every 2nd).

## Gate 2: exploration teacher (16:25; same settings, 25 random train maps per stage)
Source: `reports/teachers_official/gate_explore/summary.json` (100 episodes, 863 s on 1 engine, 0 errors).
It decides from what the player has seen (frontier exploration, then key / locked door / exit once seen).

| Stage | Exit | Deaths | Timeouts | Exit <= 2100 / 3150 / 4200 tics | Mean tics to exit | Kills |
|---|---|---|---|---|---|---|
| S0 | 25/25 | 0 | 0 | 25 / 25 / 25 | 638 | 0 |
| S1 | 24/25 | 0 | 1 | 19 / 24 / 24 | 1286 | 0 |
| S2 | 25/25 | 0 | 0 | 10 / 22 / 25 | 2129 | 0 |
| S3 | 21/25 | 0 | 4 | 4 / 13 / 21 | 2886 | 166 |

Its failures were 1 S1 map (S1-train-120125: no frontier left, spinning) and 4 big batch-3 S3 maps
(180022, 180079, 180098, 180141), all at the 4200-tic cap. It needs about 2-3x the route teacher's time,
so on S2/S3 it finishes inside a 2100 cap only 10/25 and 4/25 times.
Plan: the exploration dataset uses S0, S1 and S2 (failed episodes are not saved).

## Batch 4 (switch / walk-over doors, damage floors): route teacher changes and gates
Changes (teachers/navigator.py, teachers/controller.py; old maps plan exactly as before when the
sidecar has no `features`):
- Switch and walk-over door sectors are doors in the grid. While planning, a remote door stays
  closed until its opener has been visited. When the target can only be reached through such a door,
  the leg first goes to the opener of the first one on the all-doors-open path (recursively):
  a `door_switch` anchor (stand-off in front of the switch wall, face it; the state-based USE rule
  presses once because the switch line, special 103, is a press target), or a `walk_trigger` anchor
  (a point 24 units past the trigger line, away from the door). Each is done once its door's gap
  opens. The door is then passed like any door. Remote-door faces are not press targets, so USE is
  never labelled on them.
- Walk-over door approached from its trigger side: the stand-off is moved to 18 units from the door
  centre, so reaching it crosses the trigger.
- Damage floors: cells inside `features.hazards[].rect` cost +12 per step in route search and
  pursuit fields, so the teacher avoids them when another way exists and crosses by the shortest way otherwise.

Gate v1 (switch anchor inserted just before its door; 15 maps per stage): S1 14/15, S2 15/15,
S3 12/15 (2 deaths, 1 timeout). Failures: switches behind other remote doors were unreachable
(the teacher stood at the closed door). Gate v2 (recursive switch legs) was stopped after 34 episodes
(33 exits): one walk-over trigger sat on the far side of its door. That is fixed in v3 (walk_trigger anchors).

### Gate v3: route teacher on batch 4 (16:52; 25 random batch-4 train maps per stage, 4200-tic cap, skill 3, no noise)
Source: `reports/teachers_official/gate_route_b4/summary.json` (75 episodes, 290 s, 0 errors).

| Stage | Exit | Deaths | Timeouts | Exit <= 2100 / 3150 / 4200 | Mean tics to exit | Damage taken (mean / episode) | Kills |
|---|---|---|---|---|---|---|---|
| S1 | 25/25 | 0 | 0 | 25 / 25 / 25 | 606 | 1.6 | 0 |
| S2 | 25/25 | 0 | 0 | 25 / 25 / 25 | 1002 | 2.0 | 0 |
| S3 | 21/25 | 4 | 0 | 17 / 20 / 21 | 1777 | 46.2 | 204 |

Total 71/75 (95%). Every switch-door and walk-over door was opened (no timeout). The 4 S3 failures
were deaths in combat (197014, 197035, 197037, 197049), not door problems. Damage on S1/S2 (no monsters)
is floor damage, about 2 HP per episode: hazards are mostly avoided.
Since the gate is >= 90%, off_v1_route_b4 will be collected once off_v1_route finishes (engine limit 3).

## Datasets (BC format of official/BC_FORMAT.md; meta.json spec_version official-1; index.jsonl; every file checked with `official.bc_data.validate_episode`; only successful episodes saved)
- `data/teacher/off_v1_route`: route teacher on all S2 and S3 train maps of batches 1-3 (570 maps x 4 episodes,
  noise 0.1 bursts of 1-3 on every 2nd episode). Exits: S2 1200/1200; S3 976/1080 (104 deaths, 0 timeouts;
  clean episodes 500/540). 2,176 episodes, 599,217 decisions, 148 MB; loads with `official.bc_data.load_dataset`.
  Wall time 3,824 s on 2 engines.
- `data/teacher/off_v1_route_b4`: route teacher on all 151 batch-4 train maps (S1 40, S2 50, S3 61) x 4 episodes,
  same noise settings. Exits: S1 158/160 (2 timeouts), S2 200/200, S3 192/244 (42 deaths, 10 timeouts;
  clean episodes 100/122). 550 episodes, 180,088 decisions, 44 MB; loads with `load_dataset`. 1,180 s on 2 engines.
- `data/teacher/off_v1_explore`: exploration teacher on all S0 (260) and S1 (300) train maps of batches 1-3
  plus 100 random S2 maps, 1 episode per map, noise 0.1 bursts on every episode. Exits: S0 260/260,
  S1 293/300 (7 timeouts), S2 85/100 (15 timeouts). 638 episodes, 217,348 decisions, 51 MB; loads with
  `load_dataset`. 3,775 s on 1 engine. Batch-4 maps were left out (this teacher has no remote-door handling).
- Filtering: failed episodes are never saved, so maps the teacher cannot finish within 4,200 tics
  are absent from that episode. Every index row carries `tic`; to train on a 2,100 cap only, filter rows with `tic <= 2100`.

Total: 3,364 episodes, 996,653 decisions, 243 MB, collected 16:12-17:38 with at most 3 engines and >= 2.5 GiB free.

## Built (training-only, under training/teachers/)
- `teachers/official_drive.py`: route teacher (`OfficialRouteTeacher`) and exploration teacher
  (`OfficialExploreTeacher`) driving `doom_env.DoomEnv` with the six spec heads of
  `official/spec.py` (labels = executed head action + goal_mode). Pose from
  `env.privileged_state()`, door gaps from engine sector heights, keys from vitals 8-13,
  monsters / projectiles = engine objects matched to the official `visible_entities` rows
  (so the teacher only reacts to what the student sees). Turn model from a probe of the
  official env: a held turn changes the heading 7.03, 12.3, then 14.06 deg per step;
  release stops at once; a direction switch keeps 14.06; the first 1-2 steps after a reset
  turn less. The controllers' turn table is refreshed every decision to that prediction,
  so they tap near the target and hold far from it. Combat aim tolerance raised to 4 deg
  (7-deg turn quantum). Next weapon: one press edge towards the shotgun when owned
  (WEAPON3 game variable) and shells > 0, or off the fist when bullets remain. Explore
  teacher: a seen door is known locked with its lock colour (official rays type seen locked
  doors), replacing the old needs-key pulse.
- `teachers/collect_official.py`: gate and dataset collector (train split only via
  `maps.loader.resolve`; one `make_env(wad, "MAP01")` per episode; noise bursts as before;
  per-episode npz with the spec observation arrays + action / executed_action / goal_mode;
  memory guard: waits for >= 2.5 GiB free, gives up after 10 minutes).
- `tests/test_teachers_official.py` (8 tests: turn model, turn bins, keys, entity matching, override, switch / walk / trigger anchors); all teacher tests: see the end.

## Earlier blocker (resolved 16:03)
Free RAM was 1.1-1.9 GiB from 15:45 to 16:00; VS Code and Chrome were closed, 5.4 GiB free after.

## Commands once >= 2.5 GiB is free
Gate (no save, 4200-tic cap; `exit_within_cap` gives 2100 / 3150 / 4200 counts):
    cd training && python -m teachers.collect_official --teacher route --stages S0 S1 S2 S3 --maps-per-stage 25 --no-save --workers 2 --out reports/teachers_official/gate_route
    cd training && python -m teachers.collect_official --teacher explore --stages S0 S1 S2 S3 --maps-per-stage 25 --no-save --workers 2 --out reports/teachers_official/gate_explore
Datasets:
    python -m teachers.collect_official --teacher route --stages S2 S3 --noise 0.1 --clean-every 2 --workers 4 --out data/teacher/off_v1_route
    python -m teachers.collect_official --teacher explore --stages S0 S1 S2 --noise 0.1 --clean-every 2 --workers 4 --out data/teacher/off_v1_explore

## Tests
`python -m pytest -q tests/test_teachers_*.py`: 154 passed, 1 skipped (the existing skip).

## v2 datasets with screen (SPEC_VERSION official-2, collected 21:44-22:45)
Collector change: envs are made with `render_buffers=True` whenever `"screen"` is in `spec.OBS_SHAPES`; every key of
`spec.OBS_SHAPES` is saved (incl. `screen` (T,3,30,40) uint8); new options `--stage-episodes STAGE=E` and
`--stage-exit-kind STAGE=KIND` (exit_kind from maps/splits.json); index rows and summaries carry `exit_kind`
(`summary.json`: `by_exit_kind`, `by_stage_exit_kind`, counts include failed episodes). Smoke frame showed the exit switch face-on.
Same noise as v1 (route: 0.1, clean every 2nd; explore: 0.1 on every episode). Because the S0/S1 switch maps have 1 episode,
all 274 of them are clean (episode 0 is the clean slot).

| Set | Episodes saved | Decisions | Size | Route exits by exit_kind (all episodes) |
|---|---|---|---|---|
| off_v2_route (S2+S3 b1-3 x2, S0+S1 switch b1-3 x1; seed 12) | 1,360 | 327,049 | 772 MB | switch 790/822, pad 570/592 (S3 54 deaths) |
| off_v2_route_b4 (b4 x2; seed 32) | 269 | 87,189 | 208 MB | switch 139/154, pad 130/148 (S3 27 deaths, 5 timeouts; S1 1 timeout) |
| off_v2_explore (S0 260, S1 300, S2 100, x1; seed 22) | 645 | 220,109 | 529 MB | S0 260/260, S1 295/300, S2 90/100 (timeouts only) |

Switch-exit decisions in off_v2_route: S0 10,062, S1 15,388, S2 62,140, S3 81,516. 0 errors in all three runs; every set
checked: index rows = npz files, 5 sampled episodes pass `validate_episode`, screens non-zero. Logs: `data/teacher/logs_v2/`
(`route_b4.log` is a deliberately blocked duplicate; the real b4 log is `route_b4_run.log`).

## DAgger round 1 for the camera student (2026-11-27 00:20-, `--student` mode)
Collector change (`teachers/collect_official.py`; default teacher-driven path untouched, new code runs only with
`--student`): `--student CKPT --beta B (0.0) --stall-tics 600 --max-seconds S --max-gib G`.
- The student (`official.evaluate.load_policy`, CPU, 1 torch thread, fresh hidden state + start flag per episode,
  `FactorizedCategorical(...).sample(gen)` with `gen` seeded from the job seed) acts every decision on
  `spec.obs_from_official(obs, executed[t-1])`. Decode check: replaying `bc2_screen.pt` on S0-val-500001 with the
  evaluator's engine seed gives 414 steps + exit, identical to `reports/eval/2026-11-26-official-bc2-val` episode 0.
- The route teacher runs with `ControllerConfig.student_driven=True` (an override is not a noise burst; unstick only when
  its own label pushes forward into a blockage; freer-side strafe) and labels every state from the privileged pose; its
  anchors are distance fields over the whole grid and `_recover` re-targets when off-field. `official_drive.py`: in
  student-driven mode next-weapon tries are counted on EXECUTED presses (otherwise 8 ignored labels silence the weapon label).
- Saved per episode (all episodes, failures too): every `spec.OBS_SHAPES` key incl. screen, `action` = teacher label,
  `executed_action` = what ran, `teacher_executed` (beta draw), `goal_mode`, `label_combat`, `label_unstick`, `reward`, `done`.
  Episode cap 4200 tics; early stop after 600 tics without route progress (new best cost-to-go on the current anchor's
  field, a later anchor, a key or a kill), recorded as `stalled`. meta.json: `dagger: true`, `student`, `student_sha256`,
  `beta`, `stall_tics`. Jobs are interleaved across stages (proportional), episode-major, so a time/size stop keeps every
  stage represented.
- Smoke (1 engine, 3 maps): all 3 stalled at 300-430 decisions; label/executed agreement (all heads) 0.25-0.45; label
  head shares sane (move fwd ~0.3, turn balanced, USE 0.3-1.2%, attack 13% on S3); goal modes S3 get_key / go_locked_door /
  go_exit / fight / open_door. Without the stall stop, 1/6 S1-S2 train maps exited within 4200 tics (val reference:
  bc2_screen S1 7/15, S2 2/15, S3 2/15).
- Tests: `tests/test_collect_official_dagger.py` (engine-free, tiny OfficialPolicy).

### Results: `data/teacher/off_v2_dagger1` (seed 21, 4 engines, 00:34-01:07, 2,027 s, 0 errors)
S1 120 / S2 150 / S3 200 train maps of batches 1-4 (`--stage-maps`, seed-21 selection), 2 episodes each, beta 0,
all 940 episodes saved (index rows = npz files = 940), 656 MB, 294,519 decisions.

| Stage | Episodes | Student exit | Deaths | Stalled | Mean length (decisions) | Decisions saved | Size | Label = executed (all heads) |
|---|---|---|---|---|---|---|---|---|
| S1 | 240 | 66 (27.5%) | 0 | 174 | 240 | 57,659 | 135 MB | 0.33 |
| S2 | 300 | 39 (13.0%) | 0 | 261 | 289 | 86,734 | 190 MB | 0.35 |
| S3 | 400 | 22 (5.5%) | 46 | 329 | 375 | 150,126 | 327 MB | 0.39 |

Label sanity: move none/fwd/back 0.59-0.70 / 0.22-0.30 / 0.04-0.14, turn none/L/R ~0.25/0.37/0.37, USE ~1.3%,
attack 13.7% on S3 (0 elsewhere), unstick < 0.1%. Goal-mode share S1: go_exit 0.76 / open_door 0.24; S2: get_key 0.34,
go_locked_door 0.24, go_exit 0.11, open_door 0.31; S3 adds fight 0.17. 6 sampled episodes pass `validate_episode`,
screens non-zero. 92 episodes (10%, all stages) stall at exactly 151 decisions with anchor 0: the student pushes
forward into a wall near the start (min ray ~16 units) while the teacher labels "no move, turn toward the route"
for every step, i.e. the corrective label DAgger is for; beta stayed 0 (stall stop caps them at 600 tics).
Caveat: 80% of episodes end by the stall stop, so late-episode states (after the student loses ~600 tics) are absent.

### Extra pass: `data/teacher/off_v2_dagger1b` (seed 22 = a different 120/150/200 map selection, 1 episode each, 01:08-01:24, 990 s, 0 errors)
470 episodes saved, 334 MB, 149,163 decisions. S1 29/120 exit (24.2%), mean 258, 30,985 decisions, 74 MB;
S2 12/150 (8.0%), mean 285, 42,784, 94 MB; S3 15/200 (7.5%), 17 deaths, mean 377, 75,394, 163 MB. Same format and meta.
Both DAgger sets together: 1,410 episodes, 443,682 decisions, 990 MB. Load both dirs with
`official.bc_data.load_datasets([...off_v2_dagger1, ...off_v2_dagger1b])` (mix with the teacher-driven off_v2 sets).
