"""Observation storage dtypes and numpy -> torch conversion for the official training path.

Storage keeps the spec dtypes (official/spec.py OBS_SHAPES): float32, int64 -> torch.long,
uint8 -> torch.uint8. The `screen` key (official-2) stays uint8 in rollout storage and BC
batches (3,600 bytes per step instead of 14,400); the MODEL converts it to float. Nothing here
scales or normalises, so storing from these tensors and recomputing in the update gives the
same inputs the act path saw.

Also: `model_uses_screen(cfg)` and `model_config_from_json(text)` (official-1 configs, saved
before `use_screen` existed, read as use_screen False via OfficialModelConfig.from_json_dict).
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import torch

from . import spec as S

SCREEN_KEY = "screen"
_TORCH_OF_NUMPY: dict[str, torch.dtype] = {"float32": torch.float32, "int64": torch.long, "uint8": torch.uint8}
STORE_DTYPES: dict[str, torch.dtype] = {k: _TORCH_OF_NUMPY[dt] for k, (_, dt) in S.OBS_SHAPES.items()}
NON_SCREEN_KEYS: tuple[str, ...] = tuple(k for k in S.OBS_SHAPES if k != SCREEN_KEY)


def model_uses_screen(cfg: Any) -> bool:
    """True when the model config reads the screen (field absent = an official-1 model)."""
    return bool(getattr(cfg, "use_screen", False))


def obs_keys_for(cfg: Any) -> tuple[str, ...]:
    """Observation keys a model with this config reads."""
    return tuple(S.OBS_SHAPES) if model_uses_screen(cfg) else NON_SCREEN_KEYS


def obs_to_tensors(obs: Mapping[str, np.ndarray], device: torch.device | str = "cpu",
                   keys: Iterable[str] | None = None) -> dict[str, torch.Tensor]:
    """Batched numpy obs -> tensors in the STORAGE dtypes (uint8 screen stays uint8).
    `keys` None = every spec key present in `obs` (screen may be absent for official-1 data)."""
    ks = tuple(keys) if keys is not None else tuple(k for k in S.OBS_SHAPES if k in obs)
    missing = [k for k in ks if k not in obs]
    assert not missing, f"observation lacks keys {missing}"
    return {k: torch.as_tensor(np.asarray(obs[k]), device=device).to(STORE_DTYPES[k]) for k in ks}


def model_config_from_json(text: str) -> Any:
    from agent.official_config import OfficialModelConfig
    return OfficialModelConfig.from_json(text)
