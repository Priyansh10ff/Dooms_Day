# Q&A notes for the live technical review

Short, honest answers to questions we expect from the judges. Every number cites its file. Anything
not measured says so. State as of 2026-11-26, evening. The submitted weights are the imitation model
`bc1`. PPO is still running and has no evaluated result.

---

### Why rays and entities, not pixels?

- The organizers recommend spatial telemetry. A pixel encoder spends most of its training learning
  edges, and our budget was one laptop.
- The official `rays` already give 360° distance plus a hit type (wall, door, locked door, enemy, item).
  `visible_entities` gives typed objects with angle and relative velocity. That is most of what a
  pixel encoder would have to learn.
- They are cheap. Full `act()` p50 is 1.53 ms on one thread
  (`training/reports/2026-11-26-official-model-submission.md`), against a 40 ms budget.
- **Cost of this choice:** a damaging floor shows up only as health dropping, because rays ignore floor
  type. Anything the rays and entity list do not encode is invisible to us. We did not measure a
  pixel or depth variant.

### Why a circular convolution over the rays?

The 64 rays cover 360°, so ray 63 sits next to ray 0. Circular padding removes the seam behind the
player. After the convolutions the output is flattened, not pooled, so the network still knows which
direction is ahead. We did not run an ablation against plain padding.

### How do you handle a variable number of enemies?

Each of the 32 entity slots becomes a token: a type embedding plus 5 features. Masked self-attention
runs over the real slots, a learned "empty" token handles zero entities, and learned-query pooling
gives a fixed 64-d vector. The result does not depend on slot order, and it works for any count from
0 to 32.

### How does memory work, and what are its limits?

- Memory is a 256-unit GRU state, reset before every map. The update gate starts with retention time
  constants from 2 to 256 steps.
- A sub-goal head (7 modes) is trained to predict the teacher's current sub-goal from the GRU state.
  The intent is that the state then carries progress such as "locked door seen". Neither this effect
  nor the effect of the retention bias was measured. The head is a training target only; actions never
  read it.
- **Limits:**
  - There is no explicit map. A ray-built occupancy map was a stretch goal and was not built.
  - On a toy task in our earlier environment, the GRU recalled a cue across 20 steps but failed at 60
    (`training/docs/decisions/0009-toy-results-memory-plan-and-first-doom-run.md`).
  - Episodes here run 525-1,050 decisions, and how long the model remembers on DOOM maps is not
    measured. Long backtracking ("saw a locked door far back") is the case we expect to fail.

### Is the sub-goal head hierarchical control?

No. It is an auxiliary prediction. All six action heads read the GRU state directly, and nothing
gates or switches on the sub-goal output.

### How are the scripted teachers kept out of inference?

- The teachers (`training/teachers/`) use pathfinding, privileged pose and sector heights. They exist
  only to label training data.
- `submission/` is self-contained. It imports only the standard library, `numpy`, `torch` and its own
  `ddagent` package. `training/tests/test_official_model.py::test_submission_imports_nothing_from_training`
  checks this.
- `training/tests/test_teachers_isolation.py` also forbids `training/agent`, `env` and `evaluate`
  from importing `teachers`.
- At evaluation, `act()` is: observation -> network -> sample per head -> buttons.

### Why imitation first, then PPO?

- On our earlier environment, both PPO from scratch and imitation stalled at the first door on
  generated maps. Those reports are in our development repository, not here.
- We moved to imitating teachers that already solve the maps: the route teacher exited 25/25 on each of
  four stages and 71/75 on the batch-4 maps (`training/reports/2026-11-26-teachers-official.md`).
- On the official wrapper, imitation alone took the val exit count from 2/60 (random) to 17/60
  (`training/reports/eval/2026-11-26-official-{random,bc1}-val-summary.json`).
- PPO is meant to fix what imitation cannot: recovering from states the teacher never visited, and
  optimizing the scoring categories directly.
- To keep PPO from destroying the imitation policy, the configured run uses:
  - a value-only warm-up;
  - LR warm-up;
  - clip 0.1;
  - a KL stop;
  - entropy 0.005;
  - an imitation loss decaying to a 0.75 floor.

  The flags are in `training/configs/ops/official_ppo1.ps1`. Whether PPO beats imitation is **not
  measured yet**.

### Is your PPO an off-the-shelf library?

No. `training/official/trainer.py` is our own synchronous recurrent PPO: GAE, return scaling,
sequence minibatches recomputed from the stored hidden state, and bootstrapping from the live
observation on time-outs. Library code is used only for plumbing (`torch`, `gymnasium`, `numpy`).

### What is your exploration mechanism? Is there curiosity?

- The exploration signals are:
  - the unique-cell reward, where spinning earns nothing;
  - prioritized level replay, which favours maps the agent fails;
  - exploration-teacher data in the imitation loss;
  - the entropy bonus.
- **No curiosity or intrinsic reward is used in this pipeline.** The model has an intrinsic value head,
  but the official trainer does not train it. An episodic coverage bonus exists from our earlier
  environment and was not ported.

### What failed, and what did we learn?

- **Freedoom stuck doors.**
  - Our earlier model got stuck at doors that open only from a switch or a walk-over line elsewhere. It
    pressed USE 42 times at one such door and 590 at another, and on E1M3 it died on a 10%-damage floor
    (`training/docs/decisions/2026-11-26-port-to-official-wrapper.md`).
  - Our generator had only made USE-opened doors.
  - Fix: batch 4 adds 223 switch-opened doors, 146 walk-over doors and 272 damaging-floor patches. All 49
    remote doors tested in the official wrapper read as "door", do not open on USE, and open from their
    trigger (`training/reports/2026-11-26-maps-batch4.md`).
  - Whether the agent now handles them is not measured separately.
- **Throughput.**
  - Training on the official wrapper first ran at 182-209 sampled decisions/s on 32 engines.
  - The cause was the 15.6 ms default Windows timer inside each worker process. With a 1 ms timer request
    one engine went from 107-138 to 529 decisions/s.
  - Switching maps on the live engine removed a 0.55-0.80 s rebuild per episode. That rebuild had been
    stalling every environment.
  - After both fixes, 8x4 ran at 581 decisions/s end to end
    (`training/reports/2026-11-26-official-throughput.md`, `training/reports/2026-11-26-official-adapter.md`).
  - Both changes are training-path only.
- **The port itself.**
  - Our first agent used sensors (sector-based map, door cue) that the official wrapper does not
    provide, so it could not be submitted.
  - We rebuilt the inputs and action heads on the official observation and kept the trainer, curriculum,
    maps and teachers.
  - Old results on our own environment are not comparable and are not quoted as results.

### Does it generalize to unseen maps?

- **Partly, on maps like ours.** The 20 val maps are never trained on but come from the same generator.
  There the imitation model exits 17/60.
- **Not yet on real levels.** On freedoom2 MAP01-MAP10 (full-size, never trained on) it reaches 0/20
  exits. Its mean yardstick is 21.91 against random's 0.6044. Its mean kills are 4.30 against 1.05,
  its deaths 8 against 14, and its mean cells 16.45 against 14.30 (`training/reports/eval/2026-11-26-official-{random,bc1}-fd2-summary.json`).
- All runs use seed 0, sampling and a 4,200-tic cap. The yardstick is our own weighting, not the official
  score.
- The 20 held-out maps have not been run.
- Nothing in the input can identify a map: there are no coordinates, map names or ids, and everything is
  in the player's frame.

### Do you comply with the rules?

- **We have no audit of this submission yet.** The mechanisms are described in `README.md` section 6.
- The last audit in our development history covered our earlier environment:
  `reports/audit/2026-11-26-rules-audit-02.md` (2026-11-26, development repository, not copied here).
  Its overall verdict was FAIL, on a door-cue sensor this submission does not have.
- Training-only items:
  - privileged state (rewards, teachers, scoring);
  - the Windows timer and map hot swap.

  None of them are used by `submission/`.
- No maps use ACS or game-variable changes.

### Why sample actions instead of argmax?

Sampling is the policy as trained, and all evaluations so far used it. The decode mode is a field in
`submission/weights/config.json`. Argmax was not evaluated, so we cannot say which is better.

### How big and how fast is the model?

It has 590,080 parameters. On one CPU thread, `act()` p50 is 1.53 ms and p99 4.41 ms
(`training/reports/2026-11-26-official-model-submission.md`). Per val map, mean `act()` was
1.12-2.42 ms (`training/reports/eval/2026-11-26-official-bc1-val.log`).
