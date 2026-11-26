"""Evaluation on the organizers' `doom_env` at official caps, scored by our yardstick.

    python -m official.evaluate --checkpoint runs/official/X/checkpoint.pt --split val --episodes-per-map 3 --seed 0
    python -m official.evaluate --random --split val --episodes-per-map 3        # random-policy baseline
    python -m official.evaluate --checkpoint ... --split freedoom2 --maps MAP01,MAP02

Splits: val (20 generated val maps), val2, heldout (20 generated held-out maps: final test
only), freedoom2 (the IWAD's MAP01-MAP10 by default; held out, never trained on).
Episode cap: --episode-ticks (default 4200, the official maximum). Every action is the
network's sample (or argmax with --greedy) through spec.heads_to_buttons; the evaluator
reads privileged state only to SCORE (official/score.py), never to act.

Output: one JSON line per episode (--out, default reports/eval/official-<split>-<time>.jsonl),
a per-map table and the mean yardstick on stdout, and a summary JSON next to the lines.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any

import numpy as np

REPORTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports", "eval")
FREEDOOM2_DEFAULT_MAPS = tuple(f"MAP{i:02d}" for i in range(1, 11))


def map_jobs(split: str, only: list[str] | None) -> list[tuple[str, str, str]]:
    """(map id, wad path, lump) per map of the split, through maps.loader (eval mode)."""
    from maps.loader import load_splits, resolve
    sp = load_splits()
    if split == "freedoom2":
        ext = next(e for e in sp.data["external_eval"] if e["id"] == "freedoom-phase2")
        lumps = only or list(FREEDOOM2_DEFAULT_MAPS)
        return [(f"freedoom2-{m}", ext["file"], m) for m in lumps]
    entries = sp.data["splits"].get(split, [])
    if not entries:
        raise SystemExit(f"split {split!r} has no maps")
    if only:
        known = {e["id"] for e in entries} | {e.get("map", "MAP01") for e in entries}
        unknown = [m for m in only if m not in known]
        if unknown:
            raise SystemExit(f"--maps {unknown} not in split {split!r}")
    jobs = [(e["id"], resolve(e["id"], "eval", sp), e.get("map", "MAP01")) for e in entries]
    return [j for j in jobs if not only or j[0] in only or j[2] in only]


def load_policy(path: str, device: str) -> Any:
    import torch
    from agent.official_config import OfficialModelConfig
    from agent.official_model import build_official_policy
    blob = torch.load(path, map_location=device, weights_only=False)
    cfg = OfficialModelConfig()
    if isinstance(blob, dict) and "model_config_json" in blob:
        d = json.loads(blob["model_config_json"])
        cfg = OfficialModelConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})
    sd = blob
    if isinstance(blob, dict):
        sd = blob.get("model") or blob.get("trainer", {}).get("model") or blob.get("state_dict") or blob
    if not any(k.startswith("goal_head.") for k in sd):
        import dataclasses
        cfg = dataclasses.replace(cfg, goal_head=False)
    m = build_official_policy(cfg, 0).to(device)
    m.load_state_dict(sd, strict=True)
    m.eval()
    return m


def run_episode(env: Any, policy: Any, rng: np.random.Generator, gen: Any, greedy: bool, device: str,
                ticks: int, seed: int) -> dict:
    import torch
    from agent.distributions import FactorizedCategorical
    from agent.official_model import to_tensors
    from official import spec as S
    obs, info = env.reset(seed=seed, options={"episode_ticks": ticks})
    h = policy.initial_state(1, device) if policy is not None else None
    start = torch.ones(1, device=device)
    steps, t0, act_s = 0, time.perf_counter(), 0.0
    while True:
        a0 = time.perf_counter()
        if policy is None:
            a = np.array([rng.integers(n) for n in S.HEAD_SIZES], np.int64)
        else:
            with torch.no_grad():
                out, h = policy.step(to_tensors({k: v[None] for k, v in obs.items()}, device), h, start)
            d = FactorizedCategorical(out.logits)
            a = (d.mode() if greedy else d.sample(gen))[0].cpu().numpy()
            start = torch.zeros(1, device=device)
        act_s += time.perf_counter() - a0
        obs, r, te, tr, info = env.step(a)
        steps += 1
        if te or tr:
            break
    from official.score import yardstick_score
    sc = info["score"]
    return {"score": sc, "yardstick": yardstick_score(sc), "steps": steps, "level_exit": info["level_exit"],
            "dead": info["dead"], "timeout": info["timeout"], "wall_s": time.perf_counter() - t0,
            "act_ms": 1000.0 * act_s / max(steps, 1)}


def main(argv: list[str] | None = None) -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--checkpoint", default=None)
    a.add_argument("--random", action="store_true", help="random-policy baseline (uniform per head)")
    a.add_argument("--split", required=True, choices=("val", "val2", "heldout", "freedoom2"))
    a.add_argument("--maps", default=None, help="comma list of map ids or lumps to keep")
    a.add_argument("--episodes-per-map", type=int, default=3)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--episode-ticks", type=int, default=4200)
    a.add_argument("--greedy", action="store_true")
    a.add_argument("--device", default="cpu")
    a.add_argument("--torch-threads", type=int, default=1, help="1 = the official evaluation budget")
    a.add_argument("--out", default=None)
    ns = a.parse_args(argv)
    if bool(ns.checkpoint) == bool(ns.random):
        a.error("give exactly one of --checkpoint or --random")
    import torch
    torch.set_num_threads(ns.torch_threads)
    from official.env import OfficialEnv, OfficialEnvConfig
    policy = None if ns.random else load_policy(ns.checkpoint, ns.device)
    jobs = map_jobs(ns.split, ns.maps.split(",") if ns.maps else None)
    out = ns.out or os.path.join(REPORTS, f"official-{ns.split}-{'random' if ns.random else 'ckpt'}-"
                                          f"{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    rng = np.random.default_rng(ns.seed)
    gen = torch.Generator().manual_seed(ns.seed)
    per_map: dict[str, list[dict]] = {}
    with open(out, "w", encoding="utf-8") as f:
        for map_id, wad, lump in jobs:
            env = OfficialEnv(OfficialEnvConfig(wad=wad, lumps=(lump,), default_lump=lump, ticks_min=ns.episode_ticks,
                                                ticks_max=ns.episode_ticks, seed=ns.seed, shaping=None,
                                                allow_heldout=True))
            try:
                for ep in range(ns.episodes_per_map):
                    r = run_episode(env, policy, rng, gen, ns.greedy, ns.device, ns.episode_ticks,
                                    seed=int(ns.seed * 1000 + ep))
                    r.update(map_id=map_id, lump=lump, episode=ep)
                    f.write(json.dumps(r) + "\n")
                    f.flush()
                    per_map.setdefault(map_id, []).append(r)
            finally:
                env.close()
            rows = per_map[map_id]
            print(f"{map_id:22s} exit {sum(r['level_exit'] for r in rows)}/{len(rows)} "
                  f"keys {np.mean([r['score']['keys'] for r in rows]):.2f} "
                  f"doors {np.mean([r['score']['doors'] for r in rows]):.2f} "
                  f"cells {np.mean([r['score']['cells'] for r in rows]):.1f} "
                  f"kills {np.mean([r['score']['kills'] for r in rows]):.2f} "
                  f"deaths {sum(r['dead'] for r in rows)} "
                  f"score {np.mean([r['yardstick'] for r in rows]):.1f} "
                  f"act {np.mean([r['act_ms'] for r in rows]):.2f} ms", flush=True)
    allr = [r for rows in per_map.values() for r in rows]
    summary = {"split": ns.split, "policy": "random" if ns.random else ns.checkpoint, "episodes": len(allr),
               "maps": len(per_map), "exit_rate": float(np.mean([r["level_exit"] for r in allr])),
               "mean_yardstick": float(np.mean([r["yardstick"] for r in allr])),
               "deaths": int(sum(r["dead"] for r in allr)), "episode_ticks": ns.episode_ticks,
               "greedy": ns.greedy, "seed": ns.seed, "lines": out}
    for k in ("keys", "doors", "unlocked", "cells", "kills"):
        summary[f"mean_{k}"] = float(np.mean([r["score"][k] for r in allr]))
    with open(out.replace(".jsonl", "") + "-summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print("summary: " + json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
