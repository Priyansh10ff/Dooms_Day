# Teachers through the official doom_env (2026-11-26) - STATUS: built, gate BLOCKED on free RAM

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
- `tests/test_teachers_official.py` (6 tests) + isolation tests: 10 passed.

## Blocker
Free RAM stayed at 1.1-1.9 GiB from 15:45 to 16:00 (Chrome, VS Code, several Claude
processes and other agents' engines), under the 2.5 GiB floor, so no gate episode has run.

## Commands once >= 2.5 GiB is free
Gate (no save, 4200-tic cap; `exit_within_cap` gives 2100 / 3150 / 4200 counts):
    cd training && python -m teachers.collect_official --teacher route --stages S0 S1 S2 S3 --maps-per-stage 25 --no-save --workers 2 --out reports/teachers_official/gate_route
    cd training && python -m teachers.collect_official --teacher explore --stages S0 S1 S2 S3 --maps-per-stage 25 --no-save --workers 2 --out reports/teachers_official/gate_explore
Datasets:
    python -m teachers.collect_official --teacher route --stages S2 S3 --noise 0.1 --clean-every 2 --workers 4 --out data/teacher/off_v1_route
    python -m teachers.collect_official --teacher explore --stages S0 S1 S2 --noise 0.1 --clean-every 2 --workers 4 --out data/teacher/off_v1_explore
