"""official.record / record_draw: frame shape, deterministic drawing, generator skip = real decisions."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from agent.distributions import FactorizedCategorical
from official import spec as S
from official.record import _assert_policy_obs, skip_generator
from official.record_draw import DrawConfig, FrameInfo, compose


def _raw(seed: int) -> dict:
    r = np.random.default_rng(seed)
    return {"rgb": r.integers(0, 256, (120, 160, 3), dtype=np.uint8),
            "rays": {"distance": r.random(64).astype(np.float32), "hit_type": r.integers(0, 6, 64)},
            "visible_entities": {"features": r.random((32, 5)).astype(np.float32),
                                 "entity_type": r.integers(0, 12, 32), "mask": np.ones(32, np.float32)},
            "vitals": np.full(17, 1.0, np.float32)}


def _frame(seed: int, banner: str | None = None) -> FrameInfo:
    raw = _raw(seed)
    obs = S.obs_from_official(raw, None)
    probs = [np.full(n, 1.0 / n) for n in S.HEAD_SIZES]
    return FrameInfo(rgb=raw["rgb"], obs=obs, probs=probs, action=np.zeros(6, np.int64),
                     goal=("explore", 0.5, np.full(7, 1 / 7)), values=[0.1, -0.2, 0.3], title="t", step=3,
                     tic=12, score={"exit": 0, "cells": 4}, banner=banner)


def test_compose_shape_and_determinism() -> None:
    dc = DrawConfig()
    a, b = compose(_frame(1), dc), compose(_frame(1), dc)
    assert a.shape == (dc.height, dc.width, 3) and a.dtype == np.uint8
    assert np.array_equal(a, b)
    assert compose(_frame(1, banner="EXIT"), dc).shape == a.shape


def test_policy_obs_assert_catches_tampering() -> None:
    raw = _raw(2)
    obs = S.obs_from_official(raw, None)
    _assert_policy_obs(obs, raw, np.zeros(6, np.int64))
    bad = dict(obs, vitals=obs["vitals"] + 1.0)
    with pytest.raises(AssertionError):
        _assert_policy_obs(bad, raw, np.zeros(6, np.int64))


def test_generator_skip_matches_real_decisions() -> None:
    g_real, g_skip = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
    logits = [torch.randn(1, n, generator=torch.Generator().manual_seed(n)) for n in S.HEAD_SIZES]
    for _ in range(7):
        FactorizedCategorical(logits).sample(g_real)
    skip_generator(g_skip, 7)
    d = FactorizedCategorical(logits)
    assert torch.equal(d.sample(g_real), d.sample(g_skip))
