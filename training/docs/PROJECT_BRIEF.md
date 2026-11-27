# DoomsDay

Project brief · Track 1, "Can It Play DOOM?" · Yugaantar 2026 DevForge · 27 November 2026 ·
github.com/Priyansh10ff/Dooms_Day

## Summary

DoomsDay is a computer player for DOOM. It is tested on levels it has never seen, so it cannot memorise
a route. It has no map of the level. Like a person at the keyboard, it only knows what is around it: how far
away the walls are, which monsters and items are in view, a small picture of the screen, and its own health,
ammo and keys.

It learned by imitation. We wrote programs that play our practice levels well (the teachers), recorded
their games, and trained a neural network to make the same choices from the player's limited view. The
teachers are only used for training. In the submitted agent, every button press comes from the network.

On 20 unseen test levels the agent reaches the exit in 42% of attempts and survives 119 of 120. On 20
harder levels, kept aside until the end, it reaches the exit in 23% of attempts. Random play scores 16;
the agent scores 92.

## 1. The network

The network has about 720,000 parameters and is our own design, written during the event.

```
rays (64, all around) ----> circular 1-D convolutions --------> 128 ┐
visible entities (0-32) --> attention over the set -----------> 64  │
screen (30 x 40 pixels) --> 2-D convolutions -----------------> 128 ├─> fusion 256 ─> GRU 256 ─> 6 action heads ─> 9 buttons
vitals (17) --------------> small MLP ------------------------> 32  │
previous action ----------> embeddings -----------------------> 16  ┘
```

- **Rays.** The 64 distance readings cover 360° and are read as a ring, so the last ray is the neighbour of
  the first. Each ray also says what it hit: wall, door, locked door, enemy or item.
- **Entities.** Monsters and items in view are encoded as a set with attention, so the number of them and
  their order do not matter.
- **Screen.** The official 120×160 image is averaged down to 30×40. It was added because exit switches look
  like plain walls in the rays.
- **Memory.** A 256-unit GRU carries information from step to step and is reset at the start of each level.
  Its update gate starts with a bias towards keeping information (time scales of 2 to 256 steps). There
  is no explicit map, and how long it remembers on real levels was not measured.
- **Actions.** Six choices (move, strafe, turn, attack, use, next weapon) are mapped to the 9 official
  buttons. Each is sampled from the network's output.

No input contains a map coordinate, map name or map id. Entities are visible only inside the 90° field of
view and line of sight. The agent takes about 2.7 ms per decision on one CPU thread (limit 40 ms) and uses
536 MiB of memory at peak (limit 8 GB).

## 2. Training

**Practice levels.** Our own generator made 1,281 levels in four stages: navigation, doors, key and locked
door, and monsters. A later batch added 223 doors opened by switches, 146 doors opened by walking over a
line, and 272 damaging floors, after an earlier model got stuck at such doors. The levels use the standard
format with no scripts. Test levels are kept apart, and the
training code refuses to load them.

**Teachers.** The route teacher knows the full map and plans a path, but only aims at monsters the player
can see. The exploration teacher explores only what has already been seen. Both record their games in the
player's own input format.

**Imitation.** The network is trained with cross-entropy on the six action choices, plus a head that
predicts the teacher's current sub-goal (explore, get key, go to exit, fight, and so on). Training uses
64-step sequences; the first 16 steps only warm up the GRU. The submitted model was trained for 6,000 steps (about 24 minutes) on 2,274 teacher
games, 634,347 decisions in total. On teacher games it never trained on, it chooses the teacher's exact
action 78% of the time. That number measures copying, not playing; the exit rate is the real test.

**Reinforcement learning.** We also wrote our own recurrent PPO (clipped policy loss, value loss, entropy
bonus and an imitation term), with a curriculum, prioritised level replay and a reward that follows the
official scoring categories. Three PPO runs and two DAgger variants were trained and tested. None beat the
imitation model, so none is submitted. A 1 ms system timer and switching levels without restarting the
engine raised training speed from about 200 to 581 decisions per second.

## 3. Results

All tests use the official environment, a 2-minute limit (4,200 tics) and 3 attempts per level, 2 on
freedoom2. The score is our own copy of the official categories, since the real weights are hidden.

| | Unseen levels (seed 0 / 1) | Harder hidden levels | freedoom2 MAP01–10 |
|---|---|---|---|
| Random buttons | 16.2 · 2 exits of 60 | – | 0.6 · 14 deaths of 20 |
| Earlier model, no screen | 77.0 / 74.2 · 17 and 16 exits of 60 | – | 21.9 · 8 deaths |
| **Submitted model** | **92.0 / 88.9 · 25 and 25 exits of 60** | **76.4 · 14 exits of 60** | **23.4 · 11 deaths** |

The screen helped most with exit switches: 11 and 13 of 36 for the submitted model, against 4 and 3
before. That comparison is not a clean test of the screen alone, because the newer model also had more
training and new data. On the full-size freedoom2 levels no model reached an exit. We did not measure
whether those levels can be finished within the time limit.

| Also tried | Score on unseen levels | Result |
|---|---|---|
| PPO runs 1, 2 and 3 | 58.4 · 76.0 / 86.4 · 83.7 | lower |
| DAgger, two variants | 65.7 / 64.5 · 73.1 / 84.1 | lower; better at fighting on freedoom2 |
| Always the most likely action | 82.3, but 12.9 on freedoom2 | kept sampling |

A model replaces the submission only if it scores higher on the same levels and seeds, is no worse on
freedoom2, and passes `validate.py`.

## 4. Limits and rules

The agent still misses most exit switches, finishes no full-size level, and remembers only the short term.
The sub-goal head is trained but not used to act, and there is no curiosity reward. Most numbers come from
one or two seeds.

The final rules audit (`training/reports/audit/2026-11-27-submission-audit-02.md`) found no failure. Every
action comes from the network, the inputs carry no map identity, and the agent runs on the unmodified engine.
