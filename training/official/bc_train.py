"""Behaviour cloning of the official-contract policy on official BC data (BC_FORMAT.md).

    python -m official.bc_train --data data/teacher_official/run1 --out runs/official/bc1.pt --steps 3000

Loss: sum over the six heads of the cross-entropy against the teacher label (+ --goal-coef x
the sub-goal head CE on goal_mode). Episodes are split by MAP id into train / held-back
(--val-frac) so the reported validation loss is on maps the update never saw. The output
({"model", "model_config_json", "kind": "official_bc"}) is accepted by
`train.run_doom --env official --init-from` and `official.evaluate --checkpoint`.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time

import numpy as np


def split_by_map(eps: list[dict], val_frac: float, seed: int) -> tuple[list[dict], list[dict]]:
    maps = sorted({e["_row"]["map_id"] for e in eps})
    rng = np.random.default_rng(seed)
    rng.shuffle(maps)
    n_val = int(round(len(maps) * val_frac)) if len(maps) > 1 else 0
    val = set(maps[:n_val])
    return [e for e in eps if e["_row"]["map_id"] not in val], [e for e in eps if e["_row"]["map_id"] in val]


def main(argv: list[str] | None = None) -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--data", required=True, help="DIR[,DIR...]")
    a.add_argument("--out", required=True)
    a.add_argument("--steps", type=int, default=2000)
    a.add_argument("--lr", type=float, default=3e-4)
    a.add_argument("--seq-len", type=int, default=32)
    a.add_argument("--batch-seqs", type=int, default=32)
    a.add_argument("--goal-coef", type=float, default=0.1)
    a.add_argument("--val-frac", type=float, default=0.1)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--torch-threads", type=int, default=4)
    a.add_argument("--device", default="cpu")
    a.add_argument("--log-every", type=int, default=100)
    ns = a.parse_args(argv)
    import torch
    torch.set_num_threads(ns.torch_threads)
    from agent.official_config import OfficialModelConfig
    from agent.official_model import build_official_policy
    from .bc_data import BCSampler, load_dataset
    eps = [e for d in ns.data.split(",") if d.strip() for e in load_dataset(d.strip())]
    tr, va = split_by_map(eps, ns.val_frac, ns.seed)
    print(f"bc: {len(tr)} train episodes, {len(va)} held-back episodes (by map)")
    cfg = OfficialModelConfig()
    model = build_official_policy(cfg, ns.seed).to(ns.device)
    opt = torch.optim.Adam(model.parameters(), lr=ns.lr, eps=1e-5)
    s_tr = BCSampler(tr, ns.seq_len, ns.batch_seqs, ns.seed + 1, ns.device)
    s_va = BCSampler(va, ns.seq_len, ns.batch_seqs, ns.seed + 2, ns.device) if va else None
    t0 = time.time()
    for step in range(1, ns.steps + 1):
        loss, st = s_tr.loss(model, ns.goal_coef)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % ns.log_every == 0 or step == ns.steps:
            msg = f"step {step}: train {st['bc_loss']:.4f}"
            if s_va is not None:
                with torch.no_grad():
                    _, sv = s_va.loss(model, 0.0)
                msg += f" held-back {sv['bc_loss']:.4f}"
            print(msg + f" ({time.time() - t0:.0f} s)", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(ns.out)), exist_ok=True)
    torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "model_config_json": json.dumps(dataclasses.asdict(cfg)), "kind": "official_bc",
                "data": ns.data, "steps": ns.steps}, ns.out)
    print(f"saved {ns.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
