"""Record demo videos of a policy playing through the SAME path as official/evaluate.py.

    python -m official.record --checkpoint runs/official/bc2_screen.pt --split val --map-id S0-val-500001 \
        --episodes 1 --seed 0 --out reports/demo
    python -m official.record --checkpoint runs/official/bc2_screen.pt --wad freedoom2 --map MAP01 --episodes 1

Acting path (identical to official.evaluate.run_episode): OfficialEnv (official doom_env, official caps,
render_buffers on, shaping off), env.reset(seed=seed*1000+ep, episode_ticks), policy.step on
to_tensors(obs), FactorizedCategorical sample with a torch.Generator seeded with --seed (argmax with
--greedy), spec.heads_to_buttons inside OfficialEnv.step.

Replaying an evaluate row: evaluate shares ONE generator across all maps and episodes, so give
--first-episode (the row's episode index) and --gen-skip-steps (the number of decisions evaluate made
before that episode in the same run). Each skipped decision draws one multinomial sample per head
from a uniform distribution of the same shape, which consumes the generator exactly as a real
decision does (CPU multinomial, one sample: consumption depends on the shape only).

Display only: the dashboard reads the official raw observation (rgb at full size) and the score
tracker (privileged state) for the overlay. The policy receives only spec.obs_from_official(raw obs,
previous action), asserted every step. Writes <out>/<map>-s<seed>-ep<k>.mp4 and <out>/record.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import spec as S
from .env import OfficialEnv, OfficialEnvConfig
from .record_draw import DrawConfig, FrameInfo, compose

DEFAULT_CHECKPOINT = "runs/official/bc2_screen.pt"


@dataclass(frozen=True)
class RecordConfig:
    fps: int = 30
    repeat: int = 3            # video frames per decision (4 tics per decision -> about real time at 30 fps)
    end_hold_s: float = 2.0    # outcome card duration
    value_history: int = 300   # decisions kept in the value line


class _Tap:
    """Transparent proxy around doom_env.DoomEnv that keeps the last raw observation (display only)."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.last_raw: dict | None = None

    def reset(self, *a: Any, **k: Any) -> tuple[dict, dict]:
        o, i = self._inner.reset(*a, **k)
        self.last_raw = o
        return o, i

    def step(self, *a: Any, **k: Any) -> tuple:
        out = self._inner.step(*a, **k)
        self.last_raw = out[0]
        return out

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class RecordingEnv(OfficialEnv):
    """OfficialEnv whose engine is wrapped in _Tap. Acting behaviour is unchanged."""

    def _ensure(self, lump: str) -> None:
        super()._ensure(lump)
        if self.env is not None and not isinstance(self.env, _Tap):
            self.env = _Tap(self.env)

    @property
    def raw_obs(self) -> dict:
        assert isinstance(self.env, _Tap) and self.env.last_raw is not None, "no raw observation yet"
        return self.env.last_raw


def resolve_job(ns: argparse.Namespace) -> tuple[str, str, str]:
    from .evaluate import map_jobs
    if ns.split:
        if not ns.map_id:
            raise SystemExit("--split needs --map-id")
        jobs = map_jobs(ns.split, [ns.map_id])
        if len(jobs) != 1:
            raise SystemExit(f"--map-id {ns.map_id!r} matched {len(jobs)} maps")
        return jobs[0]
    if not ns.wad or not ns.map:
        raise SystemExit("give --split + --map-id, or --wad + --map")
    if ns.wad == "freedoom2":
        return map_jobs("freedoom2", [ns.map.upper()])[0]
    return (f"{os.path.splitext(os.path.basename(ns.wad))[0]}-{ns.map.upper()}", ns.wad, ns.map.upper())


def skip_generator(gen: Any, steps: int) -> None:
    import torch
    for _ in range(steps):
        for n in S.HEAD_SIZES:
            torch.multinomial(torch.full((1, n), 1.0 / n), 1, generator=gen)


def _assert_policy_obs(obs: dict, raw: dict, prev_action: np.ndarray) -> None:
    """The policy input is exactly the official observation transform (nothing privileged)."""
    assert set(obs) == set(S.OBS_SHAPES), f"policy obs keys {sorted(obs)} != spec {sorted(S.OBS_SHAPES)}"
    ref = S.obs_from_official(raw, prev_action)
    for k in S.OBS_SHAPES:
        assert np.array_equal(obs[k], ref[k]), f"policy obs[{k!r}] differs from obs_from_official(raw)"


def open_writer(path: str, fps: int, size: tuple[int, int]) -> Any:
    import cv2
    for code in ("mp4v",):   # avc1 needs an OpenH264 DLL that is not installed
        w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*code), float(fps), size)
        if w.isOpened():
            return w
        w.release()
    raise RuntimeError(f"cv2 could not open an mp4 writer for {path}")


def record_episode(env: RecordingEnv, policy: Any, gen: Any, greedy: bool, ticks: int, seed: int,
                   title: str, path: str, rc: RecordConfig, dc: DrawConfig) -> dict:
    import torch
    from agent.distributions import FactorizedCategorical
    from agent.official_model import to_tensors
    from configs.goal_modes import GOAL_MODES
    from official.score import yardstick_score
    obs, info = env.reset(seed=seed, options={"episode_ticks": ticks})
    h = policy.initial_state(1, "cpu")
    start = torch.ones(1)
    prev = np.zeros(S.N_HEADS, np.int64)
    writer = open_writer(path, rc.fps, (dc.width, dc.height))
    values: list[float] = []
    steps, t0 = 0, time.perf_counter()
    frame = None
    try:
        while True:
            _assert_policy_obs(obs, env.raw_obs, prev)
            with torch.no_grad():
                out, h = policy.step(to_tensors({k: v[None] for k, v in obs.items()}, "cpu"), h, start)
            d = FactorizedCategorical(out.logits)
            a = (d.mode() if greedy else d.sample(gen))[0].cpu().numpy()
            start = torch.zeros(1)
            probs = [p[0].exp().cpu().numpy() for p in d.log_probs]
            goal = None
            if out.goal_logits is not None:
                gp = torch.softmax(out.goal_logits[0], -1).cpu().numpy()
                goal = (GOAL_MODES[int(gp.argmax())], float(gp.max()), gp)
            values.append(float(out.value_ext.reshape(-1)[0]))
            values = values[-rc.value_history:]
            fi = FrameInfo(rgb=env.raw_obs["rgb"], obs=obs, probs=probs, action=a, goal=goal, values=list(values),
                           title=title, step=steps, tic=int(info["tic"]), score=dict(env._score))
            frame = compose(fi, dc)
            for _ in range(rc.repeat):
                writer.write(frame)
            obs, r, te, tr, info = env.step(a)
            prev = a.astype(np.int64)
            steps += 1
            if te or tr:
                break
        sc = info["score"]
        outcome = "EXIT REACHED" if info["level_exit"] else ("DIED" if info["dead"] else "TIME OUT")
        fi = FrameInfo(rgb=env.raw_obs["rgb"], obs=obs, probs=probs, action=a, goal=goal, values=list(values),
                       title=title, step=steps, tic=int(info["tic"]), score=dict(sc),
                       banner=f"{outcome}  score {yardstick_score(sc):.1f}")
        frame = compose(fi, dc)
        for _ in range(int(rc.end_hold_s * rc.fps)):
            writer.write(frame)
    finally:
        writer.release()
    return {"video": path, "score": sc, "yardstick": yardstick_score(sc), "steps": steps,
            "level_exit": info["level_exit"], "dead": info["dead"], "timeout": info["timeout"],
            "wall_s": time.perf_counter() - t0}


def main(argv: list[str] | None = None) -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    a.add_argument("--wad", default=None, help="PWAD path, or 'freedoom2' for the IWAD")
    a.add_argument("--map", default=None, help="lump with --wad, e.g. MAP01")
    a.add_argument("--split", default=None, choices=("val", "val2", "heldout"))
    a.add_argument("--map-id", default=None)
    a.add_argument("--episodes", type=int, default=1)
    a.add_argument("--first-episode", type=int, default=0, help="episode index of the first recording")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--gen-skip-steps", type=int, default=0, help="decisions evaluate made before this episode")
    a.add_argument("--episode-ticks", type=int, default=4200)
    a.add_argument("--greedy", action="store_true")
    a.add_argument("--torch-threads", type=int, default=1)
    a.add_argument("--fps", type=int, default=RecordConfig.fps)
    a.add_argument("--repeat", type=int, default=RecordConfig.repeat)
    a.add_argument("--out", default="reports/demo")
    ns = a.parse_args(argv)
    import torch
    torch.set_num_threads(ns.torch_threads)
    from .evaluate import load_policy
    map_id, wad, lump = resolve_job(ns)
    policy = load_policy(ns.checkpoint, "cpu")
    assert getattr(policy.cfg, "use_screen", False), "demo expects a screen model (official-2)"
    os.makedirs(ns.out, exist_ok=True)
    gen = torch.Generator().manual_seed(ns.seed)
    skip_generator(gen, ns.gen_skip_steps)
    rc = RecordConfig(fps=ns.fps, repeat=ns.repeat)
    dc = DrawConfig()
    env = RecordingEnv(OfficialEnvConfig(wad=wad, lumps=(lump,), default_lump=lump, ticks_min=ns.episode_ticks,
                                         ticks_max=ns.episode_ticks, seed=ns.seed, shaping=None, allow_heldout=True))
    try:
        for ep in range(ns.first_episode, ns.first_episode + ns.episodes):
            path = os.path.join(ns.out, f"{map_id}-s{ns.seed}-ep{ep}.mp4")
            r = record_episode(env, policy, gen, ns.greedy, ns.episode_ticks, int(ns.seed * 1000 + ep),
                               f"{map_id} ({lump})", path, rc, dc)
            r.update(map_id=map_id, lump=lump, episode=ep, seed=ns.seed, gen_skip_steps=ns.gen_skip_steps,
                     checkpoint=ns.checkpoint, greedy=ns.greedy)
            with open(os.path.join(ns.out, "record.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(r) + "\n")
            print(json.dumps(r), flush=True)
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
