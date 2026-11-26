"""`OfficialEnv`: gym-style adapter around the organizers' `doom_env.DoomEnv` for our trainer.

Observation = `official.spec.obs_from_official(raw_obs, prev_action)` (nothing privileged).
Action      = 6 head indices (`spec.HEADS`) -> `spec.heads_to_buttons` -> the official
              MultiBinary(9). Nothing else touches the buttons, so training and evaluation
              send exactly the same presses.

Per episode (reset):
  * map: `options={"map": lump}` (curriculum, train/curriculum_vec_env.py) or the config's
    default lump. One engine at a time per adapter: a different map closes the old
    DoomEnv and builds a new one (measured about 0.85 s; 1,130 maps cannot all be cached).
  * tick cap: sampled uniformly from [ticks_min, ticks_max] with the adapter's own seeded
    generator (or `options={"episode_ticks": n}`). The ENGINE gets a larger cap
    (ticks_max + engine_cap_margin) and the adapter truncates at the sampled cap, so a
    time-out returns the LIVE observation (`final_obs_fresh=True`, the trainer bootstraps
    from it). The official wrapper itself returns the stale last observation on time-out.
  * engine seed: drawn from the same generator (auto-resets pass no seed).

info (scalars only; it is pickled through a pipe every step):
  map, tic, episode_ticks, level_exit, dead, timeout, final_obs_fresh, engine_reward,
  and on the ending step `score` (official/score.py components) and `reward_terms`
  (episode totals of rewards/official_score.py terms, when shaping is on).
  `expose_privileged=True` (in-process teachers only) adds info["privileged"] =
  env.privileged_state() every step. TRAINING ONLY; never an observation.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import spec as S
from .score import ScoreTracker, ScoreTrackerConfig

MAP_OPTION_KEY = "map"
TICKS_OPTION_KEY = "episode_ticks"
HELDOUT_DIR_NAME = "heldout_maps"


@dataclass(frozen=True)
class OfficialEnvConfig:
    wad: str                                  # PWAD path (bundle or single map)
    lumps: tuple[str, ...] = ()               # allowed map lumps; () = any
    default_lump: str = "MAP01"
    ticks_min: int = 2100                     # official cap range (docs/CONTRACT.md section 5)
    ticks_max: int = 4200
    engine_cap_margin: int = 35               # engine cap above the sampled cap (1 s)
    seed: int = 0
    # None = on exactly when the spec has "screen" (official-2: the screen is pooled from the
    # official rgb; with buffers off the wrapper returns all-zero rgb and the screen is black).
    # False only for benches / models that do not read the screen.
    render_buffers: bool | None = None
    shaping: str | None = None                # None = official default reward; "official_score"
    expose_privileged: bool = False           # in-process teachers only
    allow_heldout: bool = False               # evaluator only
    # Host scheduling (training path; reports/2026-11-26-official-throughput.md cause 1): a
    # Windows 1 ms timer request per env process. None = no request (evaluator default).
    win_timer_ms: int | None = None
    # Switch maps on the live engine (set_doom_map + reset of the wrapper's per-map state)
    # instead of rebuilding DoomEnv (cause 2). Touches private attributes of the official
    # wrapper: TRAINING ONLY; tests/test_official_port.py proves equality with a fresh build.
    hot_swap: bool = False
    hot_swap_rebuild_every: int = 0           # rebuild the engine after N hot swaps (0 = never)
    tracker: ScoreTrackerConfig = field(default_factory=ScoreTrackerConfig)
    require_screen: bool = True               # refuse render_buffers=False (zero screens) unless False

    @property
    def renders(self) -> bool:
        return ("screen" in S.OBS_SHAPES) if self.render_buffers is None else bool(self.render_buffers)

    def __post_init__(self) -> None:
        if not (0 < self.ticks_min <= self.ticks_max):
            raise ValueError(f"need 0 < ticks_min <= ticks_max, got {self.ticks_min}, {self.ticks_max}")
        parts = {p.lower() for p in os.path.normpath(os.path.abspath(self.wad)).split(os.sep)}
        if HELDOUT_DIR_NAME in parts and not self.allow_heldout:
            raise ValueError(f"refusing held-out map file {self.wad!r} without allow_heldout (evaluation only)")
        if self.render_buffers is False and "screen" in S.OBS_SHAPES and self.require_screen:
            raise ValueError("render_buffers=False would give all-zero screens; set require_screen=False "
                             "only for models that do not read the screen")
        if self.shaping not in (None, "official_score"):
            raise ValueError(f"unknown shaping {self.shaping!r} for OfficialEnv")


def hot_swap_map(env: Any, lump: str) -> None:
    """Point a live doom_env.DoomEnv at another map of the SAME wad; the next reset() loads it
    and rebuilds the wrapper's geometry and sensors (as in reports/scripts/probe_map_hotswap.py)."""
    from doom_env.mapinfo import load_mapinfo
    env._game.set_doom_map(lump)
    env.map_name = lump.upper()
    env.mapinfo = load_mapinfo(env.wad, env.map_name)
    env._geometry = None
    env._sensors = None
    env._last_obs = None


def observation_space() -> spaces.Dict:
    """Model arrays (spec.OBS_SHAPES) as a gymnasium Dict of Boxes."""
    out: dict[str, spaces.Space] = {}
    for k, (shape, dt) in S.OBS_SHAPES.items():
        if dt == "uint8":
            out[k] = spaces.Box(0, 255, shape, np.uint8)
        elif dt == "int64":
            hi = {"rays_type": S.N_RAY_TYPES - 1, "ent_type": S.N_ENT_TYPES - 1}.get(k, max(S.HEAD_SIZES) - 1)
            out[k] = spaces.Box(0, hi, shape, np.int64)
        else:
            out[k] = spaces.Box(-np.inf, np.inf, shape, np.float32)
    return spaces.Dict(out)


def action_space() -> spaces.MultiDiscrete:
    return spaces.MultiDiscrete(np.array(S.HEAD_SIZES, np.int64))


class OfficialEnv(gym.Env):
    def __init__(self, cfg: OfficialEnvConfig) -> None:
        self.cfg = cfg
        self.observation_space = observation_space()
        self.action_space = action_space()
        self.rng = np.random.default_rng(cfg.seed)
        self.env: Any = None
        self.lump: str | None = None
        self.builds = 0
        self.tracker = ScoreTracker(cfg.tracker)
        self.reward_cfg = None
        if cfg.shaping == "official_score":
            from configs.reward_config import OFFICIAL_SCORE_REWARD
            from rewards.validate import check_official_score_setup
            check_official_score_setup(OFFICIAL_SCORE_REWARD)
            self.reward_cfg = OFFICIAL_SCORE_REWARD
        self._prev_action = np.zeros(S.N_HEADS, np.int64)
        self._cap = cfg.ticks_max
        self._score: dict[str, float] = {}
        self._terms: dict[str, float] = {}
        self._done = True
        self.swaps = 0
        self._swaps_since_build = 0
        from env.wintimer import TimerRequest
        self._timer = TimerRequest(cfg.win_timer_ms)

    # ------------------------------------------------------------ engine
    def _ensure(self, lump: str) -> None:
        lump = lump.upper()
        if self.cfg.lumps and lump not in self.cfg.lumps:
            raise ValueError(f"map {lump!r} is not in this env's allowed lumps")
        if self.env is not None and self.lump == lump:
            return
        if (self.env is not None and self.cfg.hot_swap
                and not (self.cfg.hot_swap_rebuild_every and self._swaps_since_build >= self.cfg.hot_swap_rebuild_every)):
            hot_swap_map(self.env, lump)
            self.lump = lump
            self.swaps += 1
            self._swaps_since_build += 1
            return
        self.close_engine()
        self._swaps_since_build = 0
        from doom_env import make_env
        self.env = make_env(self.cfg.wad, lump, episode_ticks=self.cfg.ticks_max + self.cfg.engine_cap_margin,
                            render_buffers=self.cfg.renders)
        self.lump = lump
        self.builds += 1

    def close_engine(self) -> None:
        if self.env is not None:
            self.env.close()
            self.env = None
            self.lump = None

    # ------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[dict, dict]:
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))
        opts = options or {}
        self._ensure(str(opts.get(MAP_OPTION_KEY) or self.lump or self.cfg.default_lump))
        cap = opts.get(TICKS_OPTION_KEY)
        self._cap = int(cap) if cap is not None else int(self.rng.integers(self.cfg.ticks_min, self.cfg.ticks_max + 1))
        if self._cap > self.cfg.ticks_max + self.cfg.engine_cap_margin:
            raise ValueError(f"episode_ticks {self._cap} above the engine cap")
        engine_seed = int(self.rng.integers(0, 2**31 - 1))
        raw, _ = self.env.reset(seed=engine_seed)
        priv = self.env.privileged_state()
        self.tracker.reset(priv, self._cap)
        self._score = dict(self.tracker.values)
        self._terms = {}
        self._prev_action = np.zeros(S.N_HEADS, np.int64)
        self._done = False
        info = self._info(priv, False, False, False, fresh=False, engine_reward=0.0)
        return S.obs_from_official(raw, self._prev_action), info

    def step(self, action: Any) -> tuple[dict, float, bool, bool, dict]:
        if self._done:
            raise RuntimeError("episode finished; call reset()")
        heads = np.asarray(action, np.int64).reshape(S.N_HEADS)
        raw, eng_r, term, trunc, _ = self.env.step(S.heads_to_buttons(heads))
        self._prev_action = heads.copy()
        priv = self.env.privileged_state()
        dead, exit_reached = bool(priv["dead"]), bool(priv["exit_reached"])
        fresh = False
        if not (term or trunc) and priv["tic"] >= self._cap:
            trunc, fresh = True, True          # our sampled cap: the observation is live
        elif trunc:
            fresh = False                      # engine cap (should not happen): stale obs
        cur = self.tracker.update(priv, finished=bool(priv["finished"]), dead=dead, exit_reached=exit_reached)
        reward = float(eng_r)
        if self.reward_cfg is not None:
            from rewards.official_score import step_reward
            reward, terms = step_reward(self._score, cur, self.reward_cfg, self.cfg.tracker.max_health)
            for k, v in terms.items():
                self._terms[k] = self._terms.get(k, 0.0) + v
        self._score = cur
        ended = bool(term or trunc)
        self._done = ended
        info = self._info(priv, exit_reached, dead, bool(trunc), fresh=fresh, engine_reward=float(eng_r))
        if ended:
            info["score"] = dict(cur)
            if self.reward_cfg is not None:
                info["reward_terms"] = dict(self._terms)
        return S.obs_from_official(raw, self._prev_action), reward, bool(term), bool(trunc), info

    def _info(self, priv: dict, exit_reached: bool, dead: bool, timeout: bool, fresh: bool,
              engine_reward: float) -> dict:
        info = {"map": self.lump, "tic": int(priv["tic"]), "episode_ticks": int(self._cap),
                "level_exit": exit_reached, "dead": dead, "timeout": timeout,
                "final_obs_fresh": fresh, "engine_reward": engine_reward}
        if self.cfg.expose_privileged:
            info["privileged"] = priv
        return info

    def close(self) -> None:
        self.close_engine()
        self._timer.release()


@dataclass(frozen=True)
class OfficialEnvFactory:
    """Picklable per-env factory for train.subproc_vec_env (imports vizdoom only when called)."""
    config: OfficialEnvConfig
    is_engine_instance: bool = True   # counted by train.layout_guard

    def __call__(self) -> gym.Env:
        return OfficialEnv(self.config)
