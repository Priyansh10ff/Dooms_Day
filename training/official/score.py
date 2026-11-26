"""Per-episode score components mirroring the organizers' categories (docs/EVALUATION.md).

TRAINING / EVALUATION BOOKKEEPING ONLY. Reads `DoomEnv.privileged_state()` (ground truth),
which the agent never sees. One tracker per episode; the same numbers feed the shaped
reward (rewards/official_score.py), episodes.jsonl and the evaluator (official/evaluate.py),
so the three cannot drift apart.

Components (all from privileged state):
  exit      1 if the level exit was reached
  keys      key flags held (0..6)
  doors     door sectors (door_lock >= 0) that opened this episode: ceiling - floor rose to
            >= DoorOpenConfig.open_gap after being below it at the episode start
  unlocked  the subset of `doors` with a key lock (door_lock > 0)
  cells     unique cell_size x cell_size squares of (x, y) visited (spinning earns nothing)
  kills     monsters killed
  damage    damage taken (HP)
  dead      1 if the player died; `death_frac` = share of the tick cap left at death
  health    health at the end; `time_frac` = share of the tick cap left at the end
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class ScoreTrackerConfig:
    cell_size: float = 128.0      # map units per exploration cell (task: 128-unit cells)
    open_gap: float = 56.0        # a door counts as open once ceiling - floor >= player height
    max_health: float = 100.0     # health bonus normaliser


# Scalars put into info / episodes.jsonl. Order is the logging order.
COMPONENTS: tuple[str, ...] = ("exit", "keys", "doors", "unlocked", "cells", "kills", "damage",
                               "dead", "death_frac", "health", "time_frac", "tic", "episode_ticks")


@dataclass
class ScoreTracker:
    cfg: ScoreTrackerConfig = field(default_factory=ScoreTrackerConfig)

    def __post_init__(self) -> None:
        self.reset_done = False

    def reset(self, priv: dict, episode_ticks: int) -> None:
        """Start an episode from the first privileged state."""
        self.episode_ticks = int(episode_ticks)
        self.cells: set[tuple[int, int]] = set()
        lock = priv.get("door_lock")
        self.door_lock = None if lock is None else np.asarray(lock, np.int64).copy()
        floor, ceil = priv.get("sector_floor"), priv.get("sector_ceiling")
        if self.door_lock is not None and floor is not None and ceil is not None:
            gap = np.asarray(ceil, np.float64) - np.asarray(floor, np.float64)
            # doors already open at the start never count
            self.door_candidates = (self.door_lock >= 0) & (gap < self.cfg.open_gap)
        else:
            self.door_candidates = None
        self.opened = (np.zeros(0, bool) if self.door_candidates is None
                       else np.zeros_like(self.door_candidates))
        self.kills0 = int(priv.get("kills", 0))
        self.damage0 = float(priv.get("damage_taken", 0.0))
        self.values = dict.fromkeys(COMPONENTS, 0.0)
        self.values["episode_ticks"] = float(self.episode_ticks)
        self.reset_done = True
        self.update(priv, finished=False, dead=False, exit_reached=False)

    def update(self, priv: dict, finished: bool, dead: bool, exit_reached: bool) -> dict[str, float]:
        """Fold one privileged state in; returns the CURRENT component values (a copy)."""
        assert self.reset_done, "ScoreTracker.update before reset"
        v = self.values
        x, y = float(priv.get("x", 0.0)), float(priv.get("y", 0.0))
        if not finished and math.isfinite(x) and math.isfinite(y):
            cs = self.cfg.cell_size
            self.cells.add((int(math.floor(x / cs)), int(math.floor(y / cs))))
        v["cells"] = float(len(self.cells))
        keys = priv.get("keys")
        if keys is not None:
            v["keys"] = max(v["keys"], float(np.sum(np.asarray(keys) > 0)))
        if self.door_candidates is not None:
            floor, ceil = priv.get("sector_floor"), priv.get("sector_ceiling")
            if floor is not None and ceil is not None and len(floor) == len(self.door_candidates):
                gap = np.asarray(ceil, np.float64) - np.asarray(floor, np.float64)
                self.opened |= self.door_candidates & (gap >= self.cfg.open_gap)
                v["doors"] = float(self.opened.sum())
                v["unlocked"] = float((self.opened & (self.door_lock > 0)).sum())
        v["kills"] = float(max(0, int(priv.get("kills", 0)) - self.kills0))
        v["damage"] = float(max(0.0, float(priv.get("damage_taken", 0.0)) - self.damage0))
        tic = int(priv.get("tic", 0))
        v["tic"] = float(tic)
        left = max(0.0, 1.0 - tic / max(self.episode_ticks, 1))
        v["time_frac"] = left
        v["health"] = float(max(0.0, priv.get("health", 0.0)))
        if exit_reached:
            v["exit"] = 1.0
        if dead and v["dead"] == 0.0:
            v["dead"] = 1.0
            v["death_frac"] = left
        return dict(v)


@dataclass(frozen=True)
class ScoreWeights:
    """Our yardstick mirroring the organizers' categories (their exact weights are hidden).
    Used by the evaluator and in logs only; the training reward has its own preset."""
    exit: float = 100.0
    exit_health: float = 10.0     # x health / 100 (clipped 0..1), only with an exit
    exit_time: float = 10.0       # x share of the tick cap left, only with an exit
    key: float = 15.0
    door: float = 5.0
    unlocked: float = 10.0        # extra per locked door opened
    cell: float = 1.0
    kill: float = 3.0
    damage: float = 0.05          # per HP taken
    death: float = 10.0
    early_death: float = 20.0     # x share of the tick cap left at death


def yardstick_score(c: dict[str, float], w: ScoreWeights = ScoreWeights(),
                    max_health: float = ScoreTrackerConfig.max_health) -> float:
    """One number per episode mirroring the categories (exit largest)."""
    s = 0.0
    if c.get("exit", 0.0) > 0:
        s += w.exit + w.exit_health * min(max(c.get("health", 0.0) / max_health, 0.0), 1.0)
        s += w.exit_time * c.get("time_frac", 0.0)
    s += w.key * c.get("keys", 0.0) + w.door * c.get("doors", 0.0) + w.unlocked * c.get("unlocked", 0.0)
    s += w.cell * c.get("cells", 0.0) + w.kill * c.get("kills", 0.0)
    s -= w.damage * c.get("damage", 0.0)
    if c.get("dead", 0.0) > 0:
        s -= w.death + w.early_death * c.get("death_frac", 0.0)
    return float(s)
