# Q&A notes for the live technical review

Short, honest answers to questions we expect from the judges. Every number cites its file. Anything not
measured says so. Final state, 2026-11-27. The submitted weights are the camera imitation model
`bc2_screen` (`submission/weights/config.json`), sampled actions. Eval files are under
`training/reports/eval/`.

---

### What does the agent see?

- The official `rays` (64 over 360°, distance plus hit type), `visible_entities` (32 typed slots with angle
  and relative velocity), `vitals`, its own previous action, and the official `rgb` averaged to 3x30x40
  (`training/official/spec.py`, `SPEC_VERSION official-2`). `depth` is not used.
- Everything is ego-centric. No coordinates, map names or ids enter the model.

### Why add a camera, and why so small?

- Exit switches read as plain walls in the official rays (`spec.py` docstring), so a rays-only agent cannot
  tell a switch from a wall. The screen is the only input that shows the switch texture.
- On the 12 switch-exit val maps (36 episodes per seed), `bc2_screen` exits 11 and 13
  (`training/reports/2026-11-27-night-log.md`); the rays-only `bc1` exits 4 and 3 (counted from
  `2026-11-26-official-bc1-val.log` and `-bc1-seed1-val.log` with `exit_kind` from `training/maps/splits.json`).
- **This is not a clean ablation.** `bc2` started from `bc1` and was trained 6,000 more steps on a new
  dataset with many switch-exit episodes (`training/runs/official/bc2_screen.log`).
- 30x40 keeps the encoder cheap: per-map mean `act()` on val is 1.95-2.59 ms
  (`2026-11-26-official-bc2-val.log`), against 40 ms. A larger image was not tried.
- Cost: a damaging floor still shows up mostly as health dropping; rays ignore floor type.

### Why a circular convolution over the rays?

Ray 63 sits next to ray 0. Circular padding removes the seam behind the player. The output is flattened, not
pooled, so "ahead" stays distinct from "behind". No ablation against plain padding was run.

### How do you handle a variable number of enemies?

Each of the 32 entity slots becomes a token (type embedding plus 5 features). Masked self-attention runs
over the real slots, a learned "empty" token covers zero entities, and learned-query pooling gives a fixed
64-d vector. It does not depend on slot order and works for 0 to 32 entities.

### How does memory work, and what are its limits?

- A 256-unit GRU, reset before every map, with an update-gate retention bias (time constants 2-256 steps).
- A 7-mode sub-goal head is trained to predict the teacher's sub-goal from the GRU state. Neither its
  effect nor the bias's effect was measured.
- **Limits:** no explicit map; a GRU on a toy task recalled a cue across 20 steps but not 60
  (`training/docs/decisions/0009-toy-results-memory-plan-and-first-doom-run.md`); memory length on DOOM maps
  is not measured. Long backtracking is the case we expect to fail.

### Is the sub-goal head hierarchical control?

No. It is an auxiliary prediction. The six action heads read the GRU state directly; nothing reads the
sub-goal output.

### How are the scripted teachers kept out of inference?

- `training/teachers/` holds a route teacher (pathfinding on privileged pose and sectors, with a combat
  sub-controller that aims only at visible monsters) and an exploration teacher. They only label training data.
- `submission/` imports only the standard library, `numpy`, `torch` and its own `ddagent` package;
  `test_submission_imports_nothing_from_training` checks this.
- At evaluation `act()` is: observation -> network -> sample per head -> buttons.

### Why is the final model imitation, not PPO?

Because no PPO model passed our selection rule: beat the submission on the same val maps and seeds
(paired), be no worse on freedoom2, pass `validate.py` (`training/reports/2026-11-27-night-log.md`).

- PPO run 1 from `bc1`: average of u300-u600 scored 58.43 on val s0 against `bc1`'s 76.99
  (`2026-11-26-official-ppo1avg-val-summary.json`); checkpoint u600 69.25.
- PPO run 2, gentle, from `bc2_screen` (1 hour, 724 updates): average of u400-u724 75.96 / 86.36 against
  91.97 / 88.86; paired difference -9.3 +- 5.5 (night log). The last checkpoint tied at 91.98 on seed 0
  (`2026-11-27-official-ppo2last-val-summary.json`) and was not adopted.
- So we do not claim that PPO improved the agent. The trainer is our own: GAE, return scaling, sequence
  minibatches from the stored hidden state, bootstrapping on time-outs, KL stop, imitation loss to a floor.

### Did you try DAgger?

Yes, one round (1,410 student-driven episodes, teacher labels; night log).

- `bc3_dagger`: val 65.69 / 64.45, freedoom2 39.32 (`2026-11-27-official-bc3-*-summary.json`).
- `bc3b_dagger`: val 73.12 / 84.10, freedoom2 28.02 (`2026-11-27-official-bc3b-*-summary.json`).
- Both fought better on freedoom2 but lost exits on val, so both were rejected. Likely cause (not tested):
  stalled-state labels and slow exploration data diluted route following.

### Why sample actions instead of argmax?

Measured on `bc1` only: greedy scored 82.31 on val against 76.99 sampled, but 12.94 on freedoom2 against
21.91 (`2026-11-26-official-bc1-greedy-{val,fd2}-summary.json`). We kept sampling. Greedy was not tested
on `bc2_screen`.

### What is your exploration mechanism? Is there curiosity?

- In the submitted weights the only exploration signal is the exploration teacher's data in imitation.
- The PPO runs added a unique-cell reward (spinning earns nothing), prioritized level replay and an entropy
  bonus; those runs were not adopted.
- **No curiosity or intrinsic reward exists in the final trainer.** The model's intrinsic value head is
  untrained.

### Does it generalize to unseen maps?

- **On maps like ours, partly.** 20 val maps x3: 25/60 exits on both seeds, score 91.97 / 88.86, 0 and 1
  deaths. 20 held-out maps x3 (wider settings, more monsters; seed 0 only): 14/60 exits, score 76.37, 2
  deaths (`2026-11-27-official-bc2-heldout-summary.json`).
- **On real levels, no exits.** freedoom2 MAP01-MAP10 x2: 0/20 exits, score 23.41 against random's 0.60 and
  `bc1`'s 21.91; 11 deaths against `bc1`'s 8 (`2026-11-26-official-bc2-fd2-summary.json`). These levels are
  much longer than the 4,200-tic cap.
- The score is our own copy of the official categories, not the organizers' score.

### What failed along the way, and what did we learn?

- **Freedoom stuck doors.** An earlier model pressed USE at doors that open only from a switch or walk-over
  line, and our generator had only made USE doors
  (`training/docs/decisions/2026-11-26-port-to-official-wrapper.md`). Batch 4 adds 223 switch doors, 146
  walk-over doors and 272 damaging-floor patches (`training/reports/2026-11-26-maps-batch4.md`). Whether
  the agent now handles them is not measured separately.
- **Throughput.** The official wrapper first trained at 182-209 sampled decisions/s at 8x4. A 1 ms timer
  per worker and live map switching gave 581 decisions/s end to end
  (`training/reports/2026-11-26-official-throughput.md`, `-official-adapter.md`). Training path only.
- **PPO and DAgger** did not beat imitation (above).

### Do you comply with the rules?

- **We have no audit of the camera submission.** The latest audit,
  `training/reports/audit/2026-11-26-submission-audit-01.md` (2026-11-26), covered `bc1`: decision path,
  inputs, isolation and training-only separation PASS; overall FAIL on the tracked `Dockerfile`; `--docker`
  and remote state NOT VERIFIED. The Dockerfile is no longer in the repository. That audit states `rgb` is
  not read, which is no longer true, so it does not cover this model.
- No maps use ACS or game-variable changes. Training-only items (privileged state for rewards, teachers and
  scoring; the timer; map hot swap) are not used by `submission/`.

### How was the submission validated?

`validate.py --device cpu` passed on the `bc1` weights (exit on two_rooms, p50 2.4 ms;
`training/reports/2026-11-26-validate-bc1.md`). A run on the final weights has no report file.
`validate.py --docker` was not run (the team chose to skip it).

### How big and how fast is the model?

`bc1` has 590,080 parameters (`training/reports/2026-11-26-official-model-submission.md`); the count with the
screen encoder is not recorded. Per-map mean `act()` on val is 1.95-2.59 ms on one CPU thread
(`2026-11-26-official-bc2-val.log`).
