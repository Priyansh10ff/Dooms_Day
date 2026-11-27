# DoomsDay: Project Brief

Track 1, "Can It Play DOOM?" · Yugaantar 2026 · DevForge · final state 27 Nov 2026 ·
github.com/Priyansh10ff/Dooms_Day

> **In one paragraph.** We built an AI player for DOOM that learned to play by itself and is tested on
> levels it has never seen. It does not get a map: like a human, it only knows what is around it. It
> learned by watching "coach" programs we wrote and copying their decisions; at game time the coaches are
> gone and only the trained neural network decides every button press. On 20 unseen test levels it reaches
> the exit in **42%** of attempts and survives **99%** of them, scoring **5.7×** more than random play.

## 1. What makes it different

*In plain words: every part of the player's "brain" and of its training was designed and written by us
during the event.*

- **Circular ray encoder.** 64 distance "feelers" all around the player (360°) are read as a closed ring,
  so the last feeler is treated as the neighbour of the first.
- **Entity set encoder.** Handles any number of visible monsters and items (0 to 32), in any order.
- **Small camera input** (30 × 40 pixels), added because exit switches look like plain walls to the
  feelers.
- **Our own training pipeline:** a map generator that produced 1,281 practice levels (including doors
  opened by switches, doors opened by walking over a line, and damaging floors), plus scripted coaches
  ("teachers") that the network imitates.

The submitted model, `bc2_screen`, is trained by imitation (behaviour cloning). We also built and ran our
own reinforcement learning (PPO) and DAgger; they did not beat it (section 6). Route-finding and aiming
code exists only inside the teachers. At evaluation, every button press is sampled from the network.

## 2. The neural network

*In plain words: five small "sense" modules each read one kind of input; their results are merged, passed
through a short-term memory, and turned into button presses.*

```
official observation
 |- rays (64): distance + what was hit --> circular ray encoder (3 x Conv1d) ---------> 128 -+
 |- visible entities (up to 32) --------> entity set encoder (masked attention) -----> 64 --+
 |- screen 120x160 -> 3x30x40 ----------> screen encoder (3 x strided Conv2d) -------> 128 -+
 |- vitals (17: health, ammo, keys...) -> small MLP ---------------------------------> 32 --+
 |- previous action (6 heads) ----------> embeddings --------------------------------> 16 --+
                         fusion layer (256) -> GRU memory (256)
         6 action heads (move, strafe, turn, attack, use, next weapon) -> 9 game buttons
         training only, never used to act: value heads, auxiliary heads, sub-goal head
```

- **No map knowledge.** All inputs are relative to the player: no coordinates, map names or map ids.
  Entities appear only inside the 90° view and line of sight; the screen is the player's own view. The
  depth image is not used.
- **Buttons.** Six choices (e.g. move: none / forward / back) map to the 9 official buttons. Opposite
  buttons can never be pressed together, by design of the choices, not by a filter.
- **Size and speed.** 720,000 parameters. About **2.7 ms** per decision on one CPU thread (limit 40 ms);
  peak memory 536 MiB (limit 8 GB).

## 3. Memory

*In plain words: the player keeps a short-term memory that is wiped at the start of every level.*

The memory is the 256-unit GRU state. Two design choices aim to make it keep useful facts; neither effect
was measured: a bias that makes the memory slow to forget (time scales of 2 to 256 steps), and a sub-goal
head (explore, get key, go to locked door, go to exit, fight, open door, recover) trained to predict what
the teacher is doing from the memory alone. Nothing reads that head to choose actions.
**Limits:** there is no explicit map memory, and how long it remembers on DOOM levels was not measured.

## 4. How it was trained

*In plain words: we made practice levels, wrote coaches that play them well, and trained the network to
copy the coaches using only what the player can see.*

1. **Practice levels.** Standard-format DOOM level files (no scripts), in four stages: navigation, doors,
   key + locked door, monsters. Batch 4 adds 223 switch-opened doors, 146 walk-over doors and 272
   damaging-floor patches, made after an earlier model got stuck at such doors on Freedoom levels. Test
   levels (val 20, val2 15, held-out 20) are kept apart and refused by the training code.
2. **Teachers (training only).** A *route teacher* that may use the full map (it aims only at monsters the
   player can see) and an *exploration teacher* that explores only what has been seen. Both record their
   games in exactly the player's own input format.
3. **Imitation (behaviour cloning).** Loss: cross-entropy on the six action heads plus the sub-goal head;
   64-step sequences, the first 16 only warming up the memory. `bc2_screen` starts from the rays-only
   `bc1` and trains 6,000 steps (about 24 min) on 2,274 teacher games (634,347 decisions). On held-back
   teacher games it picks the teacher's exact action **78%** of the time (96% per single control).
   *Copying accuracy is not game success: small errors add up, so the real measure is the exit rate.*
4. **Built and run, not in the final weights:** our own recurrent PPO (clipped policy loss, value loss,
   entropy bonus, imitation loss), a staged curriculum with prioritised level replay, and a reward that
   mirrors the official scoring categories. In the final weights the only exploration signal is the
   exploration teacher's data; there is no curiosity reward.
5. **Engineering.** An adapter to the official `doom_env`; a 1 ms timer and switching maps without
   restarting the engine raised training speed from about 200 to 581 decisions per second.

## 5. Results

*In plain words: on unseen test levels it finishes 42% of attempts and almost never dies; on harder hidden
levels it finishes 23%.*

Official `doom_env`, 4,200-tic cap (2 minutes), 3 attempts per level (freedoom2: 2). "Score" is our own
copy of the official scoring categories (the real weights are hidden).

| Player | Val score (seed 0 / 1) | Val exits | Held-out (20 maps × 3) | freedoom2 MAP01–10 |
|---|---|---|---|---|
| Random buttons | 16.2 | 2 / 60 | – | 0.6 (14 / 20 deaths) |
| `bc1` (no camera) | 77.0 / 74.2 | 17 / 60, 16 / 60 | – | 21.9 (8 / 20 deaths) |
| **`bc2_screen` (submitted)** | **92.0 / 88.9** | **25 / 60, 25 / 60** | **76.4, 14 / 60 exits** | **23.4 (11 / 20 deaths)** |

- Val survival 119 / 120 (99.2%); held-out survival 58 / 60.
- Exit switches on val (36 attempts per seed): `bc2_screen` 11 and 13, `bc1` 4 and 3.
- `bc1` → `bc2` is not a clean test of the camera alone: `bc2` also had more training and new data.
- No player reached an exit on the full-size freedoom2 levels; we did not measure whether they can be
  finished within the cap.

## 6. What we tried that did not win

*In plain words: we only replace the player if a new one is measurably better on the same tests.*

Rule: same val levels and seeds (paired), no worse on freedoom2, and `validate.py` passes.

| Candidate | Val score | freedoom2 | Outcome |
|---|---|---|---|
| PPO run 1 (from `bc1`) | 58.4 | – | lost |
| PPO run 2 (from `bc2`), average of last checkpoints | 76.0 / 86.4 (paired −9.3) | – | lost; last checkpoint tied (92.0, s0) |
| PPO run 3 (from run 2) | 67.7 → 83.7 | – | lost |
| Always-most-likely action (`bc1`) | 82.3 | 12.9 | kept sampling |
| DAgger `bc3` / `bc3b` | 65.7 / 64.5 · 73.1 / 84.1 | 39.3 · 28.0 | lost on val |

DAgger fought better on long levels but finished fewer short ones, where the exit is worth the most.

**Limits.** No exits on full-size levels; most exit switches still missed; memory is short-term only; the
sub-goal head is not used to act; no curiosity bonus; one or two seeds per number. **Rules:** the audit of
the final submission (`training/reports/audit/2026-11-27-submission-audit-02.md`) found no failure:
every action comes from the network, inputs carry no map identity, and the agent runs on the unmodified
engine.
