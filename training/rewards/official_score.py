"""Shaped training reward mirroring the official scoring categories (preset `official_score`).

TRAINING ONLY. Input: two consecutive score-component dicts from official/score.py
(privileged state). No torch, no vizdoom: imported inside env worker processes.

Per step: pay the capped increase of keys / doors / unlocked / cells / kills, charge the
damage taken and a small time cost; on the ending step pay the exit (+ health and time
bonus) or charge the death (+ early-death share of the tick cap left).
"""
from __future__ import annotations

from configs.reward_config import OfficialScoreConfig

REWARD_TERMS: tuple[str, ...] = ("exit", "keys", "doors", "unlocked", "cells", "kills", "damage", "death", "time")


def _capped_gain(prev: float, cur: float, cap: int) -> float:
    return max(0.0, min(cur, cap) - min(prev, cap))


def step_reward(prev: dict[str, float], cur: dict[str, float], cfg: OfficialScoreConfig,
                max_health: float = 100.0) -> tuple[float, dict[str, float]]:
    """(total, per-term contributions) for one decision step."""
    t: dict[str, float] = dict.fromkeys(REWARD_TERMS, 0.0)
    t["keys"] = cfg.key * _capped_gain(prev["keys"], cur["keys"], cfg.key_cap)
    t["doors"] = cfg.door * _capped_gain(prev["doors"], cur["doors"], cfg.door_cap)
    t["unlocked"] = cfg.unlocked * _capped_gain(prev["unlocked"], cur["unlocked"], cfg.unlocked_cap)
    t["cells"] = cfg.cell * _capped_gain(prev["cells"], cur["cells"], cfg.cell_cap)
    t["kills"] = cfg.kill * _capped_gain(prev["kills"], cur["kills"], cfg.kill_cap)
    t["damage"] = -cfg.damage * max(0.0, cur["damage"] - prev["damage"])
    t["time"] = -cfg.time
    if cur["exit"] > 0 and prev["exit"] == 0:
        hb = min(max(cur["health"] / max_health, 0.0), 1.0)
        t["exit"] = cfg.exit + cfg.exit_health * hb + cfg.exit_time * cur["time_frac"]
    if cur["dead"] > 0 and prev["dead"] == 0:
        t["death"] = -(cfg.death + cfg.early_death * cur["death_frac"])
    return float(sum(t.values())), t
