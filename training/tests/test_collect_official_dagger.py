"""DAgger mode of teachers/collect_official.py (--student): engine-free tests."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from official import spec
from teachers.collect_official import (StudentActor, choose_executed, interleave_stages, make_jobs,
                                       parse_args)


def _obs(rng: np.random.Generator, prev: np.ndarray) -> dict[str, np.ndarray]:
    out = {}
    for k, (shape, dt) in spec.OBS_SHAPES.items():
        if dt == "float32":
            out[k] = rng.random(shape).astype(np.float32)
        elif k == "screen":
            out[k] = rng.integers(0, 256, shape).astype(np.uint8)
        else:
            out[k] = np.zeros(shape, np.int64)
    out["rays_type"] = rng.integers(0, spec.N_RAY_TYPES, (spec.NUM_RAYS,)).astype(np.int64)
    out["prev_action"] = np.asarray(prev, np.int64)
    return out


@pytest.fixture(scope="module")
def actor() -> StudentActor:
    from agent.official_config import OfficialModelConfig
    from agent.official_model import build_official_policy
    torch.manual_seed(0)
    pol = build_official_policy(OfficialModelConfig(use_screen=True), 0).eval()
    return StudentActor(pol, "cpu")


def _rollout(actor: StudentActor, seed: int, steps: int, beta: float = 0.0,
             label_fn=None) -> tuple[list[dict], np.ndarray, np.ndarray]:
    rng_obs = np.random.default_rng(123)
    rng_beta = np.random.default_rng(seed)
    actor.begin(seed)
    prev = np.zeros(spec.N_HEADS, np.int64)
    obs_l, ex_l, lab_l = [], [], []
    for t in range(steps):
        o = _obs(rng_obs, prev)
        s = actor.act(o)
        lab = label_fn(t) if label_fn else np.zeros(spec.N_HEADS, np.int64)
        ex, _ = choose_executed(s, lab, beta, rng_beta)
        obs_l.append(o)
        ex_l.append(ex)
        lab_l.append(lab)
        prev = ex
    return obs_l, np.stack(ex_l), np.stack(lab_l)


def test_student_action_shape_and_range(actor: StudentActor) -> None:
    _, ex, _ = _rollout(actor, 0, 12)
    assert ex.shape == (12, spec.N_HEADS) and ex.dtype == np.int64
    assert np.all(ex >= 0) and np.all(ex < np.array(spec.HEAD_SIZES))


def test_student_deterministic_and_reset_per_episode(actor: StudentActor) -> None:
    _, a, _ = _rollout(actor, 5, 20)
    _, b, _ = _rollout(actor, 5, 20)        # begin() again: fresh hidden state, start flag, generator
    assert np.array_equal(a, b)
    _, c, _ = _rollout(actor, 6, 20)
    assert not np.array_equal(a, c)


def test_begin_resets_hidden_state(actor: StudentActor) -> None:
    actor.begin(0)
    h0 = actor.h.clone()
    actor.act(_obs(np.random.default_rng(1), np.zeros(spec.N_HEADS, np.int64)))
    assert not torch.equal(actor.h, h0)
    actor.begin(0)
    assert torch.equal(actor.h, h0) and float(actor.start[0]) == 1.0


def test_choose_executed_beta_bounds() -> None:
    s = np.array([1, 0, 2, 0, 0, 0], np.int64)
    lab = np.array([0, 1, 1, 1, 1, 1], np.int64)
    rng = np.random.default_rng(0)
    state = rng.bit_generator.state
    ex, t = choose_executed(s, lab, 0.0, rng)
    assert np.array_equal(ex, s) and not t
    assert rng.bit_generator.state == state            # beta 0 draws nothing
    ex, t = choose_executed(s, lab, 1.0, rng)
    assert np.array_equal(ex, lab) and t


def test_dagger_episode_passes_bc_format(actor: StudentActor) -> None:
    from official.bc_data import validate_episode
    labels = lambda t: np.array([1, 0, t % 3, 0, 0, 0], np.int64)
    obs_l, ex, lab = _rollout(actor, 3, 15, beta=0.3, label_fn=labels)
    arrays = {k: np.stack([o[k] for o in obs_l]).astype(spec.OBS_SHAPES[k][1]) for k in spec.OBS_SHAPES}
    arrays.update(action=lab, executed_action=ex, goal_mode=np.zeros(15, np.int64))
    assert validate_episode(arrays, "dagger-test") == 15
    assert np.array_equal(arrays["prev_action"][1:], ex[:-1])


def test_interleave_stages_proportional() -> None:
    maps = [(f"S1-{i}", "S1") for i in range(2)] + [(f"S3-{i}", "S3") for i in range(6)]
    out = interleave_stages(maps, ("S1", "S3"))
    assert sorted(out) == sorted(maps)
    assert out.index(("S1-0", "S1")) < 3 and out.index(("S1-1", "S1")) >= 4   # spread, not front-loaded


def test_student_jobs_interleaved_default_jobs_unchanged() -> None:
    base = "--teacher route --stages S1 S2 --batches 1 --stage-maps S1=3 S2=3".split()
    plain = make_jobs(parse_args(base))
    dag = make_jobs(parse_args(base + ["--student", "x.pt"]))
    assert [j.stage for j in plain] == ["S1"] * 3 + ["S2"] * 3          # default order kept
    assert sorted(j.map_id for j in dag) == sorted(j.map_id for j in plain)
    assert [j.stage for j in dag][:2] == ["S1", "S2"]
    cfg = parse_args(base + ["--student", "x.pt", "--beta", "0.2"])
    assert cfg.student == "x.pt" and cfg.beta == 0.2 and cfg.stall_tics == 600
