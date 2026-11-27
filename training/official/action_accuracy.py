"""Action accuracy and macro-F1 of a policy against teacher labels on held-back episodes.

    python -m official.action_accuracy --checkpoint runs/official/bc2_screen.pt \
        --data data/teacher/off_v2_route,data/teacher/off_v2_route_b4,data/teacher/off_v2_explore

Reproduces bc_train's split (same datasets, --max-gb, --val-frac, --seed) and scores only the
held-back maps, which that BC update never saw. Each episode runs from a zero GRU state, the
way the agent plays. The prediction is the argmax of each head; the label is the teacher's
action. Reports per-head accuracy, per-head macro-F1, and exact-match (all six heads right).
Measurement only; nothing here is used to act.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np


def macro_f1(y: np.ndarray, p: np.ndarray, k: int) -> float:
    f1s = []
    for c in range(k):
        tp = int(((p == c) & (y == c)).sum())
        fp = int(((p == c) & (y != c)).sum())
        fn = int(((p != c) & (y == c)).sum())
        if tp + fp + fn == 0:
            continue
        f1s.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s)) if f1s else float("nan")


def main(argv: list[str] | None = None) -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--checkpoint", required=True)
    a.add_argument("--data", required=True)
    a.add_argument("--max-gb", type=float, default=4.0)
    a.add_argument("--val-frac", type=float, default=0.1)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--out", default=None)
    ns = a.parse_args(argv)
    import torch
    torch.set_num_threads(4)
    from . import spec as S
    from .bc_data import LABEL_KEY, episode_obs_keys, load_datasets
    from .bc_train import split_by_map
    from .evaluate import load_policy
    from .obs_tensors import obs_to_tensors
    eps = load_datasets([d.strip() for d in ns.data.split(",") if d.strip()], need_screen=True,
                        max_bytes=int(ns.max_gb * 2**30), seed=ns.seed, log=print)
    _, va = split_by_map(eps, ns.val_frac, ns.seed)
    model = load_policy(ns.checkpoint, "cpu")
    keys = episode_obs_keys(va)
    ys, ps = [], []
    with torch.no_grad():
        for e in va:
            t = len(e[LABEL_KEY])
            o = obs_to_tensors({k: e[k][:, None] for k in keys}, "cpu")
            st = torch.zeros(t, 1)
            st[0] = 1.0
            out, _ = model.forward_sequence(o, model.initial_state(1, "cpu"), st)
            ps.append(np.stack([lg.reshape(t, -1).argmax(-1).numpy() for lg in out.logits], 1))
            ys.append(np.asarray(e[LABEL_KEY]).astype(np.int64))
    y, p = np.concatenate(ys), np.concatenate(ps)
    heads = {}
    for h, (name, k) in enumerate(S.HEADS):
        maj = float(np.bincount(y[:, h], minlength=k).max() / len(y))
        heads[name] = {"accuracy": float((y[:, h] == p[:, h]).mean()), "macro_f1": macro_f1(y[:, h], p[:, h], k),
                       "majority_baseline": maj}
    res = {"checkpoint": ns.checkpoint, "held_back_episodes": len(va), "held_back_maps": len({e["_row"]["map_id"] for e in va}),
           "steps": int(len(y)), "exact_match_all_heads": float((y == p).all(1).mean()),
           "mean_head_accuracy": float(np.mean([v["accuracy"] for v in heads.values()])),
           "mean_head_macro_f1": float(np.mean([v["macro_f1"] for v in heads.values()])), "heads": heads}
    print(json.dumps(res, indent=1))
    if ns.out:
        with open(ns.out, "w") as f:
            json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
