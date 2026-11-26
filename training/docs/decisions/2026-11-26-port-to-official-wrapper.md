# Port to the organizers' official wrapper (plan, 2026-11-26 15:20)

Status: PROPOSED, waiting for Priyansh's go-ahead. Nothing is running.

## Why
The organizers' template (github.com/Reinforce-SST/devforge-doom-template, cloned to
`third_party/downloads/devforge-doom-template`, `doom_env` installed into system Python) is the
evaluation contract. The scorer runs its own `doom_env` wrapper and ignores our `env/`.
Our agent's inputs (sector-based egomap, door cue, our action heads) cannot exist there.

## Facts measured (15:00-15:20)
| Fact | Value |
|---|---|
| Observation | rgb 120x160, depth 120x160, vitals 17, 64 rays over 360 deg (distance + type: none/wall/door/locked/enemy/item), 32 visible entities (5 features + 12-class type + mask) |
| Actions | MultiBinary(9): fwd, back, strafe L/R, turn L/R, attack, use, next weapon |
| Turn speed per step | 0 on the first step held, 3.5 deg on the second, then 14 deg per step; 7 deg on a fresh tap |
| Maps at evaluation | unseen, freedoom2 IWAD, skill 3, 2,100-4,200 tics (525-1,050 decisions); 4 tiers: combat, multi-room, keys/locks, gauntlet |
| Scoring | partial credit: exit (largest), keys/doors, unique areas visited, kills; penalties for self-damage and early death |
| Compute | 1 CPU thread, 40 ms per decision, 8 GB RAM, 2 GB VRAM |
| Speed of doom_env | 284-844 steps/s per engine without pixels (our env: 17-35 decisions/s) |
| Our maps in doom_env | load fine; door and locked-door ray types and door locks detected (S2 map: one locked, one plain door) |
| Decoy closed sectors | read as walls in official rays (doors come from line specials) |
| Remote doors (switch / walk-over opened) | still read as "door" in official rays (mapinfo DOOM_REMOTE_DOORS includes 2, 103, ...). Freedoom E1M1/E1M2 stuck spots were exactly these: 42 and 590 USE presses at doors opened only by a walk-over line elsewhere. So training maps NEED switch- and walk-over-opened doors (map-forge's gated generator code exists, untested) |
| Damage floors | Freedoom E1M3 deaths were a 10%-damage floor, not monsters; official obs shows it only as health dropping. Training maps need some damaging floors |
| Official image | Python 3.13, torch 2.15.0, numpy 2.5.5; we have Python 3.12, torch 2.9.1: save a plain state_dict, check with `validate.py --docker` |
| Agent loading | validate.py puts `submission/` and the repo root on sys.path and imports `submission/agent.py` |
| Tools | Docker and Git LFS are installed |
| Teachers | `teachers/controller.py` reads pose, door gaps, visible monsters and prev_action from info/obs and outputs our 6-head action with turn in degrees: needs an adapter (privileged pose from `env.privileged_state()` / `env._game`, turn degrees -> TURN_LEFT/RIGHT presses) |
| Maps available | 1,130 train maps (batch 1-3; batch 3 = 350 bigger, combat-heavy), 20 val, 20 held-out |

## Plan (each step has a gate)
| # | Step | Ready by | Gate |
|---|---|---|---|
| 1 | Walking skeleton: copy of the template, `submission/agent.py` + new model with random weights, run `validate.py` (and `--docker`) | 16:15 | validate passes: 40 ms/step on 1 thread, LFS, nothing ignored |
| 2 | Adapter around the official `DoomEnv` for our trainer: obs dict -> tensors; `privileged_state()` -> reward/curriculum info; 6 heads (move 3, strafe 3, turn 3, attack, use, next-weapon) -> 9 buttons | 17:00 | 1x1 smoke of `train.run_doom` on generated maps |
| 3 | New model inputs: circular ray encoder (distance + type), entity set attention with type embedding (32 slots), vitals + previous action, GRU memory, goal head kept | 17:00 | parameters and 1-thread latency measured |
| 4 | Teachers through the official env and buttons (route + combat + exploration), privileged data training-only | 17:30 | teacher about 90% on S0-S3 at skill 3 within 2,100-4,200 tics |
| 4b | Maps (in parallel with 2-4): finish switch-/walk-over-opened doors and add damaging-floor patches in the generator (gated keys, old maps byte-identical), batch 4 of about 150 maps; QA understands the switch gating | 17:30 | QA pass, teacher solves them |
| 5 | Collect teacher data (batch 2 + batch 3 maps), imitation train, commit first weights that pass validate | 18:30 | first scoring submission exists |
| 6 | PPO fine-tune with today's lessons (entropy 0.005, imitation floor, mid-run validation, averaging) | 21:30 | val (generated, official wrapper, official caps) beats imitation |
| 7 | Freeze 22:00: held-out once, freedoom2 sample maps, validate --docker, rules audit, README, team docx | 23:30 | everything committed |
| stretch | ego-centric memory map from official rays + dead reckoning of own velocity/turns | only after step 5 | must not delay step 5 |

Yardstick from now on: the 20 val maps x 3 through the official wrapper at official caps, scored like the organizers (exit, keys, doors, kills, cells visited), plus random-agent and teacher baselines. The old 40/60 is not comparable.

## Dropped from the earlier plan
Observation v5 "USE failed" mark (needs sector info), decoy maps (decoys are walls in official rays), Freedoom Phase 1 graded script on our env, bigger 8-14 room maps beyond batch 3 (caps are 1-2 minutes).

## Questions for the team
1. Real submission deadline and how the repo URL is submitted.
2. The rules say the repo must be created from this template: who creates the public repo, and when do we push?

## Update from the organizers' revised Track 1 statement (rentry.co/uio6w6kn, read 16:40 by a side session)
Contract, scoring, caps, hardware and timeouts match the template docs. New items:
1. Deliverable: a 2-page Project Brief PDF (USP, neural architecture, spatial memory design, training/exploration pipeline).
2. Judging funnel: automated top 10 -> desk review with live demo + technical Q&A -> top 2 to final live judging. Prepare a demo video (dashboard) and team Q&A notes.
3. "Do not submit a Dockerfile": the template's Dockerfile must be removed before the final push (keep a local copy for validate.py --docker). Needs Priyansh's yes.
4. Scripted if/else, A*, atan2 are now "discouraged" (we stay fully learned at evaluation; teachers are training-only). The agent may only use the given observations.
5. Compute budget: about 40 ms per decision on average per map.
6. Sourcing training maps is part of the challenge; any WAD or generator allowed.
Deadline: not stated on the page.
Added to step 7 (freeze): Project Brief PDF, demo video, Q&A notes, Dockerfile removal.
