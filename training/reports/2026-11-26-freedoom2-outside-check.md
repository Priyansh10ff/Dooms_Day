# Freedoom2 levels as an outside check (2026-11-26)

All 32 freedoom2 levels (MAP01-MAP32, the IWAD the evaluation uses) load in the official `doom_env`
(0.7-0.9 s to build), with no sector-limit warning. Doors per level 1-61, locked doors 0-10.
They are full-size levels, much longer than the 2,100-4,200 tic caps, so they are scored on partial
credit (cells visited, doors, keys, kills, survival), not exits.

Rule kept from our old repo: freedoom2 levels are NEVER trained on (outside check only, decision D7).
Planned outside-check set: MAP01-MAP10, 2 episodes each, cap 4,200 tics, fixed seeds.
