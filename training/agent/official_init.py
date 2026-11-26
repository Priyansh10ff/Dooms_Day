"""--init-from loader for OfficialPolicy that can GROW a model by the screen encoder.

    report = load_init_weights(model, source_state_dict)

Rules (a screen model started from an official-1 checkpoint, e.g. runs/official/bc1.pt):
- every tensor whose name and shape match is copied;
- `fusion.0.weight` with fewer source input columns: the source fills the LEADING columns
  (rays, entities, vitals, prev_action, in that concatenation order) and the remaining columns,
  which read the screen features, are set to ZERO, so the grown model's outputs equal the
  source's exactly (up to float rounding) until training moves them;
- `screen.*` tensors missing from the source keep the model's normal initialisation;
- anything else missing, unexpected or mis-shaped raises (no silent partial load).
A same-architecture source is therefore just a strict load.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

FUSION_WEIGHT = "fusion.0.weight"
GROWABLE_PREFIX = "screen."


def state_from_blob(blob: Any) -> dict[str, torch.Tensor]:
    """A trainer checkpoint / BC output / plain state_dict -> the model state_dict."""
    if isinstance(blob, Mapping):
        for key in ("model",):
            if isinstance(blob.get(key), Mapping):
                return dict(blob[key])
        if isinstance(blob.get("trainer"), Mapping) and isinstance(blob["trainer"].get("model"), Mapping):
            return dict(blob["trainer"]["model"])
        if isinstance(blob.get("state_dict"), Mapping):
            return dict(blob["state_dict"])
        if all(isinstance(v, torch.Tensor) for v in blob.values()):
            return dict(blob)
    raise ValueError("init source is neither a checkpoint blob nor a plain state_dict")


def state_has_screen(state: Mapping[str, torch.Tensor]) -> bool:
    return any(k.startswith(GROWABLE_PREFIX) for k in state)


@torch.no_grad()
def load_init_weights(model: nn.Module, source: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    """Copy `source` into `model` by the rules above; returns {"copied", "grown", "kept_init"}."""
    target = model.state_dict()
    unexpected = sorted(set(source) - set(target))
    if unexpected:
        raise ValueError(f"init source has tensors the model lacks: {unexpected[:8]}")
    missing = sorted(set(target) - set(source))
    bad_missing = [k for k in missing if not k.startswith(GROWABLE_PREFIX)]
    if bad_missing:
        raise ValueError(f"init source lacks tensors: {bad_missing[:8]}")
    new_state = dict(target)
    copied, grown = [], []
    for k, src in source.items():
        dst = target[k]
        if tuple(src.shape) == tuple(dst.shape):
            new_state[k] = src.to(dst.dtype).clone()
            copied.append(k)
        elif (k == FUSION_WEIGHT and src.dim() == 2 and src.shape[0] == dst.shape[0]
              and src.shape[1] < dst.shape[1] and missing):
            w = torch.zeros_like(dst)
            w[:, : src.shape[1]] = src.to(dst.dtype)
            new_state[k] = w
            grown.append(k)
        else:
            raise ValueError(f"init source tensor {k} has shape {tuple(src.shape)}, model {tuple(dst.shape)}")
    if missing and not grown:
        raise ValueError(f"source lacks {missing[:4]} but {FUSION_WEIGHT} was not grown: shapes inconsistent")
    model.load_state_dict(new_state, strict=True)
    return {"copied": len(copied), "grown": grown, "kept_init": missing}
