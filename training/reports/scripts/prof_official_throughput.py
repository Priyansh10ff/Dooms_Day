"""Throughput profiling of the official adapter (read-only diagnostics, 2026-11-26).

python -m reports.scripts.prof_official_throughput MODE [--steps N] [--workers W] [--epw E]
    [--below-normal 0|1] [--timer 0|1] [--lump DD0040] [--switch-every K]

MODE: inproc | subproc. Random actions from a fixed seed, one fixed map (or a new map every
K episodes with --switch-every). Prints decisions/s, step latency percentiles and, per env,
the time split inside the worker (written by the env at close to a JSON file).
"""
from __future__ import annotations

import argparse
import ctypes
import dataclasses
import json
import os
import pickle
import sys
import time
from typing import Any

import numpy as np

OUT_DIR = os.environ.get("PROF_OUT", os.path.join(os.path.dirname(__file__), "_prof_out"))
WAD = os.path.join(os.path.dirname(__file__), "..", "..", "maps", "bundles", "train-all-b3.wad")


def timer_resolution_100ns() -> tuple[int, int, int]:
    """(min, max, current) global timer resolution in 100 ns units (NtQueryTimerResolution)."""
    mn, mx, cur = ctypes.c_ulong(), ctypes.c_ulong(), ctypes.c_ulong()
    ctypes.WinDLL("ntdll").NtQueryTimerResolution(ctypes.byref(mn), ctypes.byref(mx), ctypes.byref(cur))
    return mn.value, mx.value, cur.value


class _Acc:
    def __init__(self) -> None:
        self.t: dict[str, float] = {}
        self.n: dict[str, int] = {}

    def add(self, k: str, dt: float) -> None:
        self.t[k] = self.t.get(k, 0.0) + dt
        self.n[k] = self.n.get(k, 0) + 1


_ACC = None


class _GameProxy:
    def __init__(self, g: Any, acc: _Acc) -> None:
        self._g, self._acc = g, acc

    def make_action(self, *a: Any) -> Any:
        t = time.perf_counter(); r = self._g.make_action(*a); self._acc.add("make_action", time.perf_counter() - t); return r

    def get_state(self) -> Any:
        t = time.perf_counter(); r = self._g.get_state(); self._acc.add("get_state", time.perf_counter() - t); return r

    def new_episode(self, *a: Any) -> Any:
        t = time.perf_counter(); r = self._g.new_episode(*a); self._acc.add("new_episode", time.perf_counter() - t); return r

    def __getattr__(self, k: str) -> Any:
        return getattr(self._g, k)


def _make_prof_env(cfg: Any, tag: str, timer: bool, switch_every: int, lumps: tuple[str, ...]):
    import doom_env.wrapper as W
    import doom_env.sensors as SN
    from official.env import OfficialEnv
    import official.env as OE
    import official.spec as SP

    global _ACC
    first = _ACC is None
    if first:
        _ACC = _Acc()
    acc = _ACC
    if timer and first:
        ctypes.WinDLL("winmm").timeBeginPeriod(1)

    def wrap(obj: Any, name: str, key: str) -> None:
        f = getattr(obj, name)
        def g(*a: Any, **k: Any) -> Any:
            t = time.perf_counter(); r = f(*a, **k); acc.add(key, time.perf_counter() - t); return r
        setattr(obj, name, g)

    if first:
      wrap(SN.LevelGeometry, "update", "geometry.update")
      wrap(SN.Sensors, "compute", "sensors.compute")
      wrap(W.DoomEnv, "privileged_state", "privileged_state")
      wrap(W.DoomEnv, "step", "doomenv.step_total")
      wrap(OE.S, "obs_from_official", "obs_from_official")
      wrap(OE.ScoreTracker, "update", "tracker.update")
    orig_make = None

    class ProfEnv(OfficialEnv):
        def __init__(self, c: Any) -> None:
            super().__init__(c)
            self.n_eps = 0
            self.step_lat: list[float] = []

        def _ensure(self, lump: str) -> None:
            had = self.env
            t = time.perf_counter()
            super()._ensure(lump)
            if self.env is not had:
                acc.add("map_build", time.perf_counter() - t)
                self.env._game = _GameProxy(self.env._game, acc)

        def reset(self, *, seed=None, options=None):  # noqa: ANN001
            opts = dict(options or {})
            if switch_every and self.n_eps and self.n_eps % switch_every == 0:
                opts["map"] = lumps[(self.n_eps // switch_every) % len(lumps)]
            self.n_eps += 1
            t = time.perf_counter()
            r = super().reset(seed=seed, options=opts or None)
            acc.add("reset_total", time.perf_counter() - t)
            return r

        def step(self, action):  # noqa: ANN001
            t = time.perf_counter()
            r = super().step(action)
            dt = time.perf_counter() - t
            acc.add("adapter.step_total", dt)
            self.step_lat.append(dt)
            t = time.perf_counter(); pickle.dumps(r, protocol=pickle.HIGHEST_PROTOCOL); acc.add("pickle(step result)", time.perf_counter() - t)
            return r

        def close(self) -> None:
            super().close()
            os.makedirs(OUT_DIR, exist_ok=True)
            lat = np.array(self.step_lat) * 1000 if self.step_lat else np.zeros(1)
            import psutil
            p = psutil.Process()
            out = {"tag": tag, "pid": os.getpid(), "nice": p.nice(), "t": acc.t, "n": acc.n,
                   "episodes": self.n_eps, "lat_ms": {"p50": float(np.percentile(lat, 50)), "p90": float(np.percentile(lat, 90)),
                                                      "p99": float(np.percentile(lat, 99)), "share_over_8ms": float((lat > 8).mean())},
                   "timer_res_100ns": timer_resolution_100ns()}
            with open(os.path.join(OUT_DIR, f"{tag}-{os.getpid()}-{id(self)}.json"), "w") as f:
                json.dump(out, f)

    return ProfEnv(cfg)


@dataclasses.dataclass(frozen=True)
class ProfFactory:
    cfg: Any
    tag: str
    timer: bool
    switch_every: int
    lumps: tuple[str, ...]
    is_engine_instance: bool = True

    def __call__(self):
        return _make_prof_env(self.cfg, self.tag, self.timer, self.switch_every, self.lumps)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["inproc", "subproc"])
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--epw", type=int, default=1)
    ap.add_argument("--below-normal", type=int, default=1)
    ap.add_argument("--timer", type=int, default=0)
    ap.add_argument("--main-timer", type=int, default=0)
    ap.add_argument("--lump", default="DD0040")
    ap.add_argument("--switch-every", type=int, default=0)
    ap.add_argument("--ticks", type=int, default=0, help="fixed episode ticks (0 = sampled 2100-4200)")
    ap.add_argument("--tag", default="")
    ns = ap.parse_args()
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    from official.env import OfficialEnvConfig, action_space
    from official import spec as S
    if ns.main_timer:
        ctypes.WinDLL("winmm").timeBeginPeriod(1)
    lumps = tuple(f"DD{i:04d}" for i in range(0, 80))
    tmin, tmax = (ns.ticks, ns.ticks) if ns.ticks else (2100, 4200)
    cfg = OfficialEnvConfig(wad=os.path.abspath(WAD), default_lump=ns.lump, shaping="official_score",
                            ticks_min=tmin, ticks_max=tmax, seed=1)
    tag = ns.tag or f"{ns.mode}-w{ns.workers}e{ns.epw}-bn{ns.below_normal}-tm{ns.timer}"
    fac = ProfFactory(cfg, tag, bool(ns.timer), ns.switch_every, lumps)
    n = ns.workers * ns.epw
    rng = np.random.default_rng(0)
    acts = np.stack([rng.integers(0, np.array(S.HEAD_SIZES)) for _ in range(ns.steps * n)]).reshape(ns.steps, n, -1)
    print("timer res (100ns) main at start:", timer_resolution_100ns())
    if ns.mode == "inproc":
        import psutil
        if ns.below_normal:
            psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        from train.vec_env import SyncVecEnv
        venv = SyncVecEnv([fac] * n, allow_multi_instance=n if n > 1 else None)
    else:
        from configs.train_config import SafetyConfig
        from train.subproc_vec_env import SubprocVecEnv
        safety = dataclasses.replace(SafetyConfig(), below_normal_priority=bool(ns.below_normal))
        venv = SubprocVecEnv([[fac] * ns.epw for _ in range(ns.workers)], safety,
                             allow_multi_instance=n if n > 1 else None)
    try:
        t0 = time.perf_counter()
        venv.reset(seed=3)
        t_reset = time.perf_counter() - t0
        lat = []
        ends = 0
        t0 = time.perf_counter()
        for i in range(ns.steps):
            ts = time.perf_counter()
            st = venv.step(acts[i])
            lat.append(time.perf_counter() - ts)
            ends += int(st.terminated.sum() + st.truncated.sum())
        wall = time.perf_counter() - t0
    finally:
        venv.close()
    lat_ms = np.array(lat) * 1000
    print(json.dumps({"tag": tag, "reset_s": round(t_reset, 3), "vec_steps": ns.steps, "envs": n,
                      "decisions_per_s": round(ns.steps * n / wall, 1), "per_env_steps_per_s": round(ns.steps / wall, 1),
                      "vec_step_ms": {"p50": round(float(np.percentile(lat_ms, 50)), 2), "p90": round(float(np.percentile(lat_ms, 90)), 2),
                                      "p99": round(float(np.percentile(lat_ms, 99)), 2), "max": round(float(lat_ms.max()), 1)},
                      "episode_ends": ends, "timer_res_main_end": timer_resolution_100ns()}))


if __name__ == "__main__":
    main()
