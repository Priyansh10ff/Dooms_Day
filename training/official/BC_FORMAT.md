# BC data format for the official spec (`official-1`)

Written 2026-11-26 16:00 for the teacher agent (writer) and `official/bc_data.py` (reader).
The reader validates every file against this page. `official/bc_data.py:validate_episode`
is the executable version of this page; call it before writing a file.

## Layout

```
data/teacher_official/<dataset name>/
    ep_000000.npz      one episode per file (np.savez_compressed)
    ep_000001.npz
    ...
    index.jsonl        one JSON line per episode file
    meta.json          {"spec_version": "official-1", "teacher": "...", "created": "..."}
```

## Arrays in each `ep_XXXXXX.npz` (T = episode length in decisions)

The observation arrays are EXACTLY `official.spec.obs_from_official(raw_obs, prev_action)`
stacked over time. Build them with that function only, from the official `doom_env`
observation dict. Do not add privileged data.

| Key | Shape | dtype | Meaning |
|---|---|---|---|
| `rays_dist` | (T, 64) | float32 | `obs_from_official(...)["rays_dist"]` |
| `rays_type` | (T, 64) | int64 | values 0..5 |
| `ent_feat` | (T, 32, 5) | float32 | |
| `ent_type` | (T, 32) | int64 | values 0..11 |
| `ent_mask` | (T, 32) | float32 | 0/1 |
| `vitals` | (T, 17) | float32 | already scaled by `VITALS_SCALE` |
| `prev_action` | (T, 6) | int64 | the EXECUTED head action of the previous step; zeros at t = 0 |
| `action` | (T, 6) | int64 | the teacher's LABEL at step t, head order `spec.HEADS` (move 3, strafe 3, turn 3, attack 2, use 2, next_weapon 2) |
| `executed_action` | (T, 6) | int64 | the head action actually sent (`heads_to_buttons(executed_action[t])`); equals `action` unless DAgger / noise replaced it |
| `goal_mode` | (T,) | int64 | `configs/goal_modes.py` id (0 explore .. 6 recover); -1 = unlabelled. Optional; required only for `--goal-head-coef > 0` |
| `reward` | (T,) | float32 | optional, logging only |
| `done` | (T,) | bool | optional; True on the last step only |

Rules the reader enforces:

1. `prev_action[0] == 0` and `prev_action[t] == executed_action[t-1]` for t >= 1.
2. Every head value is inside its head size (`spec.HEAD_SIZES`).
3. Shapes and dtypes as in the table (`spec.OBS_SHAPES` for the observation keys).
4. No NaN / inf in float arrays.
5. `meta.json` `spec_version` equals `official.spec.SPEC_VERSION` (this replaces the old
   `obs_version` check). A dataset with another version is refused.

The executed action must go to the env as `heads_to_buttons(executed_action[t])`, the same
mapping the trainer and the submission use. Do not press buttons the heads cannot express
(e.g. forward and backward together); `buttons_to_heads` cannot represent them.

## `index.jsonl` row

```json
{"file": "ep_000000.npz", "map_id": "S2-train-120004", "stage": "S2", "length": 812,
 "success": true, "seed": 1234, "noise": 0.0, "wad": "train-all-b3", "lump": "DD0412",
 "episode_ticks": 3150, "score": {"exit": 1, "keys": 1, "doors": 2, "cells": 37, "kills": 3}}
```

`file, map_id, stage, length, success, seed, noise` are required (same as the old format).
`wad, lump, episode_ticks, score` are optional, logging only.

Training maps only: map ids must come from the TRAIN split (`maps.loader.training_bundle`);
val, val2 and held-out maps are refused by the reader.
