# Official doom_env adapter, official_score reward, trainer wiring, evaluator (2026-11-26, 15:41-16:10)

Owner: worker. Covers the coordinator's items 1-6 of the port (decisions D1-D8 in
`docs/decisions/2026-11-26-template-vs-ours.md`). `official/spec.py` is unchanged.

## What was built

| File | Job |
|---|---|
| `official/env.py` | `OfficialEnv` (gym) around `doom_env.DoomEnv`: one engine at a time, map per episode from `reset(options={"map": lump})`, tick cap sampled per episode in [2100, 4200] from its own seeded generator (or `options={"episode_ticks": n}`), engine cap = ticks_max + 35 so the ADAPTER truncates at the sampled cap with the live obs (`final_obs_fresh=True`); action = `spec.heads_to_buttons(heads)` only; obs = `spec.obs_from_official(raw, prev_action)`; info scalars only (`map, tic, episode_ticks, level_exit, dead, timeout, final_obs_fresh, engine_reward`, and `score` / `reward_terms` on the ending step); `expose_privileged=True` adds `info["privileged"]` (teachers, in-process only). Refuses `heldout_maps/` paths unless `allow_heldout` (evaluator). `OfficialEnvFactory` is picklable and counted by the layout guard. |
| `official/score.py` | `ScoreTracker`: per-episode components from `privileged_state()`: exit, keys, doors opened (door sector, ceiling-floor rose to >= 56 from below), unlocked (locked subset), cells (unique 128-unit squares; spinning earns nothing), kills, damage, dead, death_frac, health, time_frac. `yardstick_score` = one number mirroring the categories (exit 100 + health/time bonus 10+10, key 15, door 5, unlocked +10, cell 1, kill 3, damage -0.05/HP, death -10 - 20 x share of cap left). Same numbers feed reward, episodes.jsonl and evaluator. |
| `configs/reward_config.py` | `OfficialScoreConfig` / `OFFICIAL_SCORE_REWARD`: exit 20 (+1 health, +1 time bonus), key 1 (cap 3), door 0.4 (cap 8), unlocked +0.6 (cap 3), cell 0.03 (cap 150), kill 0.25 (cap 16), damage -0.01/HP, death -1 - 2 x share left, time -0.0005/decision. |
| `rewards/official_score.py` | `step_reward(prev, cur, cfg)`: capped deltas of the components + exit / death on the ending step. |
| `rewards/validate.py` | `check_official_score_setup`: magnitudes >= 0, exit > everything else at the caps (20 > 16.5), exit > a full episode of time cost, death (1 + 2 x left) > waiting out the clock (0.525) at both ends. Called by `OfficialEnv` at construction. |
| `official/trainer.py` | `OfficialTrainer`: our recurrent PPO for `agent.official_model.OfficialPolicy` (GAE from `train/gae.py`, return scaling, whole-env-sequence minibatches from stored h0, fresh-time-out bootstrap, stale drop, KL stop, optional BC + goal-head term). A0 telemetry dropout and A0 aux labels are not used. |
| `official/run.py` + `train/run_doom.py` | `python -m train.run_doom --env official ...` dispatches to `official.run.main` (the default path of run_doom is untouched). SubprocVecEnv workers, CurriculumVecEnv (PLR config `curriculum/config_mixed_plr.json`, bundle `train-all-b3` via `maps.loader.training_bundle`), layout guard, below-normal priority, memory guard (tree RSS cap + `--min-free-gb`), checkpoint.pt + numbered copies, resume (with curriculum state), `--init-from`, metrics.jsonl, episodes.jsonl with `score` (all components), `yardstick`, `reward_terms`, stage / map_id, engine_return. |
| `official/BC_FORMAT.md`, `official/bc_data.py`, `official/bc_train.py` | BC format for the new spec (written 15:55 for the teacher agent), `validate_episode` (executable form of the page), `load_dataset` (refuses non-train map ids and other spec versions), `BCSampler` (seeded windows; head CE + goal-mode CE), `python -m official.bc_train --data DIR --out X.pt` (map-level held-back split). |
| `official/evaluate.py` | `python -m official.evaluate --checkpoint X | --random --split val|val2|heldout|freedoom2 --episodes-per-map N --seed S [--episode-ticks 4200] [--greedy] [--maps ...]`: per map exit / keys / doors / cells / kills / deaths / yardstick / act ms, summary JSON. 1 torch thread by default (official budget). |
| `tests/test_official_port.py` | 15 tests: all 216 head combinations round-trip, obs shapes vs spec and space, tracker (cells, spinning, doors, unlocked, kills, death share), yardstick, preset validation + 4 rejected variants, reward terms and caps, BC validation, BC sampler determinism, BC dataset round trip + bc_train + loading into the evaluator + val map refused, trainer rollout shapes / episode_start resets / bootstrap / records, determinism, hidden-state reset per env, run_doom dispatch, held-out path refusal, engine test (cap truncation with fresh obs, prev_action, map switch, unknown map refused; skips below 1 GiB free). |

## Measurements (laptop shared with other agents; free RAM 1.6-5.7 GiB during the work)

| What | Value |
|---|---|
| DoomEnv build (b3 S0 map) | 0.88 s; reset 0.06 s; map switch (close + build) 0.84 s |
| In-process OfficialEnv, 1 engine, 300 steps | 263 /s (zero action), 422 /s (forward + turn), 128-400 /s (random) |
| Same env in a SubprocVecEnv worker, 1x1, no model | 69-97 /s (pipe itself: 5,400 /s with a fake env, so the slowdown is the engine in a child process, cause not found; Windows power throttling of background processes is a guess, unverified) |
| Model step (OfficialPolicy, 2 threads) | 2.0 ms at B=1, 5.0 ms at B=32; evaluator act time 3.4 ms/decision at 1 thread |
| Training end to end, 1x1 | 33-45 decisions/s (smoke) |
| Training 2x1 | 57-71 decisions/s |
| Training 8x4 (32 engines, 4 torch threads, 60 s) | 182-209 decisions/s (about 6 per engine), tree RSS 3.1 GiB, free RAM 3.4-3.6 GiB; no engine left after shutdown |

8x4 is about a quarter of the old env's 8x6 figure (818 dec/s): 6 dec/s per engine against 32 at
2x1. No layout sweep was run (4x4, 6x2 or 8x2). The 8x4 run used 32 engines because the task asked
for it, which is above the 2-engine development cap; free RAM was 5.6 GiB when it started.
Right after that run exited, one `vizdoom` process was still alive. It was gone a few seconds
later, and its owner was not identified. `SubprocVecEnv.close` only kills its own recorded
descendants (`_seen_descendants`), never engines matched by name across the machine.

Controlled timing test: same S2 map, same seed, same 1,000 pre-generated random actions. In-process
and in a spawned child process were run twice each, alternating:

| Run | steps/s | step p50 / p90 / p99 ms | share of steps over 8 ms |
|---|---|---|---|
| in-process #0 | 389 | 0.89 / 1.43 / 62.4 | 0.06 |
| child #0 | 359 | 0.95 / 1.63 / 62.4 | 0.07 |
| in-process #1 | 427 | 0.92 / 1.45 / 47.0 | 0.06 |
| child #1 | 403 | 0.89 / 1.43 / 62.2 | 0.05 |

The engine is not slower in a child process. Step times fall into two groups: about 94% take
under 1.5 ms, and 5-7% take 47-62 ms in both setups. The 69-97 steps/s measured through
`SubprocVecEnv` therefore comes from something else in that path, not from the child process,
and the cause is not known.

Resume and init-from were both run. `--max-updates 2`, then `--resume checkpoint.pt --max-updates 4`,
continued at update 3 and 4 with the curriculum counters carried over. `--init-from checkpoint.pt`
ran one update with a strict weight load.

## Smoke

`python -m train.run_doom --env official --maps generated --shaping official_score --max-seconds 60`:
exit 0, 32 updates, 2,048 decisions, 2 episodes logged with score components, checkpoint written,
no engine process left. The 2x1 run logged one exit (exit share 0.5 over 2 episodes).
Evaluator smoke on val S0-val-500001 (random and smoke checkpoint, 2100 tics): runs, 16 cells each.

## Not done / open

- No real training run; no measured random baseline on all 20 val maps (command: `python -m official.evaluate --random --split val --episodes-per-map 3`).
- The A0 auxiliary losses (keys, damage, monsters) are off in the official trainer; the model's aux heads get no gradient.
- The SubprocVecEnv slowdown is not diagnosed: about 4x below the same engine running alone in a child process.
- `official/trainer.py` lacks several things the A0 trainer has: the value warm-up and LR warm-up
  used after `--init-from` (the BC hand-off needs the value warm-up), the health monitor, and the
  hybrid device. The KL stop is present.
- `BCSampler` trains on random windows (default 64 steps) that start from a zero hidden state. It
  does not stream whole episodes with the state carried between chunks, as `train/bc_data.py`
  does. So the GRU never trains on context older than one window, while episodes run 525-1,050
  decisions.
- `tests/test_door_reward.py::test_door_count_matches_generator_record_on_every_train_map` fails
  with `assert 1280 == 1130`. The cause was not investigated; `maps/splits.json` is being
  changed by the map agent.

## Interface the trainer reads from the model (agent/official_model.py)
`build_official_policy(OfficialModelConfig(), seed)`, `model.spec` (head_sizes), `model.cfg.core_hidden`,
`initial_state(B, device)`, `step(obs, h, episode_start) -> (out, h)`,
`forward_sequence(obs (T,B,..), h0, episode_start (T,B)) -> (out, h)`, `out.logits` (6 heads),
`out.value_ext`, `out.goal_logits` (BC goal term only), `agent.official_model.to_tensors / OBS_KEYS / TORCH_DTYPES`.

## Addendum 16:20: run-ready safety settings, BC windows, averaging

Trainer and entry point, `train.run_doom --env official` (`official/trainer.py`, `official/run.py`):
- `--value-warmup-updates N`: for the first N updates the policy-gradient and entropy terms are multiplied by 0. Everything except `value_ext.`, `value_int.` and `aux_*` is frozen (same prefixes as `train.trainer.WARMUP_TRAINABLE_PREFIXES`), and BC is off.
- `--lr-warmup-updates N`: linear warm-up over policy updates, (k+1)/N.
- `--clip`, `--ppo-epochs`, `--kl-stop`, `--entropy-coef`.
- BC auxiliary loss: `--bc-coef`, `--bc-coef-final`, `--bc-decay-mode linear|exp`, `--bc-decay-updates`, `--bc-decay-rate`. The schedule is `train.bc_aux.coef_at` over policy updates.
- BC window settings: `--bc-seq-len` (default 64), `--bc-burn-in` (default 16), `--bc-mode window|stream`.
- `--goal-head-coef`: rides inside the BC term. It is refused when no BC episode carries `goal_mode`.
- Checkpointing and limits: `--checkpoint-every-updates N` writes numbered `checkpoint_uNNNNNN.pt`; `--max-seconds`; below-normal priority.
- Memory guard: saves and stops at `--min-free-gb` (default now 1.5) or at the tree RSS cap.
- Per-update log and metrics: kl, clipfrac, entropy (total and per head), v_loss, bc_loss, bc_goal_loss, bc_coef, lr, value_warmup_active, minibatches_stepped.

Smoke with all flags at once (`--value-warmup-updates 2 --lr-warmup-updates 2 --clip 0.15 --ppo-epochs 2 --kl-stop 0.05 --bc-coef 0.5 --bc-coef-final 0.1 --bc-decay-mode exp --bc-decay-rate 0.9 --goal-head-coef 0.1 --checkpoint-every-updates 5`, BC data = 3 recorded random episodes):
- exit 0 after 50 updates.
- Warm-up showed on updates 1-2 (warm 1, bc coefficient 0).
- The BC coefficient then went 0.5, 0.45, 0.405, ... as scheduled.
- Ten numbered checkpoints were written.

BC (`official/bc_data.py`, `official/bc_train.py`):
- `BCSampler` has two modes:
  - window: the burn-in steps run under no_grad, only to warm the GRU; the loss is on the next `seq_len` steps.
  - stream: slots walk whole episodes, with the state carried between batches (detached).
- `episode_loss` is the comparison metric: whole held-back episodes, each from a zero state, which is the deployment condition.
- `bc_train` saves in the trainer blob layout, so `agent/export_submission.py` reads it. New flags: `--mode`, `--burn-in`. Defaults: window, 64 steps, 16 burn-in.

Averaging:
- `python -m official.average --out avg.pt ckpt1 ckpt2 ...` takes a uniform mean of float tensors.
- It refuses inputs with a different model config or different keys, shapes or dtypes.
- Its output is weights-only trainer layout.
- Two checks passed: `agent.export_submission --checkpoint avg.pt` exported, and so did a raw PPO checkpoint (exporter uses torch.load weights_only=True).

Tests: `tests/test_official_port.py` 19 passed. The new tests cover:
- the value warm-up moves only value/aux weights, and the policy moves after it;
- the LR warm-up and the exp BC schedule with its floor;
- burn-in masking and streamed episode starts;
- averaging plus export.

BC mode measurement (16:20). Data: the teacher agent's `data/teacher/off_v1_route` while it was still being collected, first 400 files, no index yet. The last 40 files (about 10 maps at 4 episodes per map) were held back. Setup: 300 Adam steps, batch 16, lr 3e-4, goal coefficient 0.1, one seed. Metric: CE on whole held-back episodes, each starting from a zero state.

| Variant | Time | Held-back CE |
|---|---|---|
| window L32, no burn-in | 35 s | 1.299 |
| window L64, burn-in 16 | 79 s | **1.120** |
| stream L64 | 75 s | 1.138 |

Window L64 with burn-in 16 stays the default; stream is a close second. These are short runs with one seed, and L32 saw half the steps of the other two.

## Addendum 16:30: throughput fixes applied (from reports/2026-11-26-official-throughput.md)

Three fixes, all on the training path only:
- **Timer:** `OfficialEnvConfig.win_timer_ms` requests a 1 ms Windows timer (`env.wintimer.TimerRequest`) per env and releases it in `close()`. `official/run.py` sets it with `--win-timer-ms`, default 1.
- **Hot swap:** `OfficialEnvConfig.hot_swap` (+ `hot_swap_rebuild_every`) switches maps on the live engine with `set_doom_map` and resets the wrapper's `map_name`, `mapinfo`, `_geometry`, `_sensors` and `_last_obs`. It is on by default in run.py; `--no-hot-swap` falls back to rebuilding per map.
- **Curriculum:** the default is now `curriculum/config_official_b4.json` (bundle `train-all-b4`, 1,281 maps). Its per-episode tick caps reach the env through the new `CurriculumVecEnv(pass_episode_ticks=True)`.

The evaluator and the submission are unchanged (timer off, rebuild per map). Layout 16x2 needed no guard change; `--allow-multi-instance 32` is enough.

New tests:
- After a hot swap, observations and `privileged_state()` equal a fresh build over 60 steps, on 4 maps (S0, S1, S2, S3). The engine is built once and the timer is released on close.
- The training defaults request the timer and hot swap and use the b4 config.

`tests/test_official_port.py`: 21 passed.

90 s benchmarks: 4 torch threads, other agents' engines running, b4 curriculum, `official_score`, first update excluded from end to end.

| Layout | End to end dec/s | Sample dec/s (median) | Update dec/s (median) | Tree RSS max | Free RAM min |
|---|---|---|---|---|---|
| 1x1 (25 s smoke) | about 145 | 139-151 | - | 0.71 GiB | 4.3 GiB |
| 16x2 | **599** | 1,297 | 1,333 | 3.54 GiB | 1.83 GiB |
| 8x4 | **581** | 1,026 | 1,351 | 3.18 GiB | 2.98 GiB |

The bottleneck is now the PPO update, as the throughput note predicted.

16x2 brought free RAM to 1.83 GiB, close to the 1.5 GiB guard. 8x4 is only 3% slower end to end and uses 0.36 GiB less RSS.
