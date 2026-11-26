# Demo videos (2026-11-26, checkpoint `runs/official/bc2_screen.pt`)

Made with `python -m official.record` (from `training/`). The policy plays through the same path as
`official/evaluate.py`: the organizers' `doom_env` via `OfficialEnv`, 4,200-tic cap, render buffers on,
no shaping, 1 torch thread, sampled actions (torch generator seeded with `--seed`). Every step the
recorder asserts that the policy input equals `spec.obs_from_official(raw official observation, previous
action)`; the score line in the header comes from the privileged score tracker and is display only.

Dashboard: left = official rgb (160x120 upscaled x4) and the value-estimate line; right = the 64 rays as
an ego-centric polar plot (ahead = up, square-root range, colour = hit type), the 30x40 screen the model
sees, the sub-goal head's top mode, per-head action probabilities with the chosen action boxed, and
health / armor / ammo / keys. Video: 30 fps, 3 frames per decision (about real time), mp4v codec;
the last 2 s show the outcome card. The mp4 files are git-ignored (`.gitignore` here); `record.jsonl`
holds the per-episode results.

| Video | Map | Outcome |
|---|---|---|
| `S0-val-500001-s0-ep0.mp4` | val S0 (navigation), exit = **switch** | Exit reached at step 414; cells 39; score 159.0. Replays eval row ep 0 exactly (`--gen-skip-steps 0`). |
| `S1-val-501002-s0-ep0.mp4` | val S1 (doors), exit = **switch** | Exit reached at step 95; 1 door; cells 14; score 139.0. Replays eval row ep 0 exactly (`--gen-skip-steps 8486`). |
| `S3-val-503004-s0-ep1.mp4` | val S3 (combat), exit = switch | Exit reached at step 395; 1 key, 4 doors (1 unlocked), 3 kills, 30 damage taken (health 70); score 208.5. Replays eval row ep 1 exactly (`--first-episode 1 --gen-skip-steps 43941`). |
| `freedoom2-MAP01-s0-ep0.mp4` | Freedoom Phase 2 MAP01 (never trained on), cap 4,200 tics | **Died** at tic 2,806 (step 702) after 9 kills, 3 doors, 47 cells, 121 damage taken; no exit; score 66.3. |

The three val replays reproduce the rows of `reports/eval/2026-11-26-official-bc2-val` (same steps and
score), because `--gen-skip-steps` advances the shared sampling generator by the decisions evaluate
made before that episode. Note these are the successful episodes picked for the demo: on val this
checkpoint exits 25 of 60 episodes (S3-val-503004: 1 of 3).

Reproduce, e.g.:

    python -m official.record --split val --map-id S3-val-503004 --first-episode 1 --gen-skip-steps 43941 --seed 0 --out reports/demo
    python -m official.record --wad freedoom2 --map MAP01 --seed 0 --out reports/demo
