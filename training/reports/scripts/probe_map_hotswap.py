"""Probe: can one DoomEnv switch maps without rebuilding the engine (set_doom_map + new_episode)?

python -m reports.scripts.probe_map_hotswap
Compares, for a few maps, the first 50 observations of a hot-swapped env against a freshly
built env (same seed, same actions), and times both paths. Diagnostic only.
"""
from __future__ import annotations

import ctypes
import os
import time

import numpy as np
from doom_env import make_env
from doom_env.mapinfo import load_mapinfo

WAD = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "maps", "bundles", "train-all-b3.wad"))


def hotswap(env, lump: str) -> None:
    env._game.set_doom_map(lump)
    env.map_name = lump
    env.mapinfo = load_mapinfo(env.wad, lump)
    env._geometry = None
    env._sensors = None
    env._last_obs = None


def priv_eq(a: dict, b: dict) -> bool:
    for k in a:
        x, y = a[k], b[k]
        if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
            if not np.array_equal(np.asarray(x), np.asarray(y)):
                return False
        elif x != y:
            return False
    return True


def run(env, seed: int, acts: np.ndarray) -> tuple[list[dict], list[dict]]:
    obs, _ = env.reset(seed=seed)
    out, priv = [obs], [env.privileged_state()]
    for a in acts:
        if env._game.is_episode_finished():
            break
        o, *_ = env.step(a)
        out.append(o)
        priv.append(env.privileged_state())
    return out, priv


def same(a: list[dict], b: list[dict]) -> bool:
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        for k in ("vitals",):
            if not np.allclose(x[k], y[k]):
                return False
        for k in ("rays", "visible_entities"):
            for kk in x[k]:
                if not np.allclose(np.asarray(x[k][kk]), np.asarray(y[k][kk])):
                    return False
    return True


def main() -> None:
    ctypes.WinDLL("winmm").timeBeginPeriod(1)
    rng = np.random.default_rng(0)
    acts = rng.integers(0, 2, size=(150, 9))
    lumps = ["DD0040", "DD0001", "DD0061", "DD0025", "DD0045", "DD0052"]
    env = make_env(WAD, lumps[0], episode_ticks=4235, render_buffers=False)
    run(env, 7, acts)
    for lump in lumps[1:]:
        t = time.perf_counter(); hotswap(env, lump); hot_obs, hot_priv = run(env, 7, acts); t_hot = time.perf_counter() - t
        t = time.perf_counter(); fresh = make_env(WAD, lump, episode_ticks=4235, render_buffers=False)
        fresh_obs, fresh_priv = run(fresh, 7, acts); t_fresh = time.perf_counter() - t
        fresh.close()
        peq = len(hot_priv) == len(fresh_priv) and all(priv_eq(a, b) for a, b in zip(hot_priv, fresh_priv))
        locked = int(np.count_nonzero(hot_priv[0]["door_lock"])) if hot_priv[0]["door_lock"] is not None else -1
        print(f"{lump}: identical_obs={same(hot_obs, fresh_obs)} identical_privileged={peq} locked_door_sectors={locked} steps={len(hot_obs)} "
              f"hotswap+reset+150 steps {t_hot*1000:.0f} ms, fresh build+reset+150 steps {t_fresh*1000:.0f} ms, "
              f"sectors={len(env._geometry.floor)}")
    env.close()


if __name__ == "__main__":
    main()
