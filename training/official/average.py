"""Uniform weight averaging of official-contract checkpoints (PPO checkpoints of one run,
or BC outputs with the same model config). The official counterpart of tools/average_checkpoints.py.

    python -m official.average --out runs/official/X/avg_u200_u500.pt runs/official/X/checkpoint_u000200.pt ...

Every floating-point tensor of the model state is the mean over the inputs (accumulated in
float64, cast back); non-float tensors come from the LAST input. Refused when the inputs'
model_config_json differ or their state-dict keys / shapes / dtypes differ. The output is the
trainer blob layout, weights only: {"trainer": {"model", "update_idx": 0, "decisions_done": 0},
"model_config_json", "kind": "official_average", "sources"}. It loads with
torch.load(weights_only=True) and is read by agent/export_submission.py, official.evaluate and
`run_doom --env official --init-from` (not --resume: no optimizer state).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from typing import Any

import torch

AVERAGE_KIND = "official_average"
MIN_INPUTS = 2


class AverageRefused(ValueError):
    pass


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path: str) -> tuple[dict[str, torch.Tensor], str, dict[str, Any]]:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if not (isinstance(blob, dict) and "trainer" in blob and "model_config_json" in blob):
        raise AverageRefused(f"{path!r} is not an official trainer-layout checkpoint")
    return blob["trainer"]["model"], blob["model_config_json"], {
        "path": os.path.abspath(path), "sha256": _sha256(path), "update_idx": int(blob["trainer"].get("update_idx", 0))}


def average(paths: list[str]) -> tuple[dict[str, torch.Tensor], str, list[dict[str, Any]]]:
    if len(paths) < MIN_INPUTS:
        raise AverageRefused(f"need at least {MIN_INPUTS} checkpoints, got {len(paths)}")
    states, cfgs, recs = zip(*(read(p) for p in paths))
    if any(json.loads(c) != json.loads(cfgs[0]) for c in cfgs):
        raise AverageRefused("inputs have different model configs")
    ref = states[-1]
    for p, st in zip(paths, states):
        if set(st) != set(ref) or any(st[k].shape != ref[k].shape or st[k].dtype != ref[k].dtype for k in ref):
            raise AverageRefused(f"{p!r}: state-dict keys, shapes or dtypes differ from the last input")
    out: dict[str, torch.Tensor] = {}
    for k, v in ref.items():
        if v.is_floating_point():
            acc = torch.zeros(v.shape, dtype=torch.float64)
            for st in states:
                acc += st[k].double()
            out[k] = (acc / len(states)).to(v.dtype)
        else:
            out[k] = v.clone()
    return out, cfgs[-1], list(recs)


def main(argv: list[str] | None = None) -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--out", required=True)
    a.add_argument("inputs", nargs="+")
    ns = a.parse_args(argv)
    try:
        state, cfg_json, recs = average(ns.inputs)
    except AverageRefused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    from train.checkpoint import atomic_torch_save
    atomic_torch_save({"trainer": {"model": state, "update_idx": 0, "decisions_done": 0},
                       "model_config_json": cfg_json, "kind": AVERAGE_KIND, "sources": json.dumps(recs)}, ns.out)
    print(f"averaged {len(recs)} checkpoints -> {ns.out} (updates {[r['update_idx'] for r in recs]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
