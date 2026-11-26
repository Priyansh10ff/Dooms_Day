"""OfficialPolicy (training/agent/official_model.py), its submission copy
(submission/ddagent/), the exporter and submission/agent.py."""
from __future__ import annotations

import ast
import dataclasses
import importlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from agent.export_submission import export
from agent.official_config import OfficialModelConfig
from agent.official_model import OBS_KEYS, OfficialPolicy, build_official_policy, count_parameters, to_tensors
from configs.goal_modes import N_GOAL_MODES
from official import spec as S

TRAINING = Path(__file__).resolve().parents[1]
REPO = TRAINING.parent
SUBMISSION = REPO / "submission"
SEED = 3


def ddagent():
    """Import submission/ddagent as top-level package `ddagent` (never as `agent`)."""
    if str(SUBMISSION) not in sys.path:
        sys.path.insert(0, str(SUBMISSION))
    return importlib.import_module("ddagent.model"), importlib.import_module("ddagent.spec")


def random_obs(rng: np.random.Generator, lead: tuple[int, ...]) -> dict[str, np.ndarray]:
    """Batched model arrays with mixed entity masks (some slots padded with garbage)."""
    o = {
        "rays_dist": rng.random((*lead, S.NUM_RAYS)).astype(np.float32),
        "rays_type": rng.integers(0, S.N_RAY_TYPES, (*lead, S.NUM_RAYS)),
        "ent_feat": rng.normal(size=(*lead, S.MAX_ENTITIES, S.N_ENT_FEATURES)).astype(np.float32),
        "ent_type": rng.integers(0, S.N_ENT_TYPES, (*lead, S.MAX_ENTITIES)),
        "ent_mask": (rng.random((*lead, S.MAX_ENTITIES)) < 0.3).astype(np.float32),
        "vitals": rng.normal(size=(*lead, S.N_VITALS)).astype(np.float32),
        "prev_action": np.stack([rng.integers(0, n, lead) for n in S.HEAD_SIZES], axis=-1),
        "screen": rng.integers(0, 256, (*lead, *S.OBS_SHAPES["screen"][0])).astype(np.uint8),
    }
    o["ent_mask"][..., 0, :] = 0.0 if len(lead) > 1 else o["ent_mask"][..., 0, :]  # an empty set somewhere
    return o


@pytest.fixture(scope="module")
def model() -> OfficialPolicy:
    return build_official_policy(OfficialModelConfig(), SEED).eval()


# ---------------------------------------------------------------- shapes
@pytest.mark.parametrize("b", [1, 5])
def test_step_shapes(model: OfficialPolicy, b: int) -> None:
    obs = to_tensors(random_obs(np.random.default_rng(0), (b,)))
    out, h = model.step(obs, model.initial_state(b), torch.zeros(b))
    assert h.shape == (b, model.cfg.core_hidden)
    assert [tuple(lg.shape) for lg in out.logits] == [(b, n) for n in S.HEAD_SIZES]
    assert out.value_ext.shape == out.value_int.shape == out.aux_damage.shape == out.aux_monsters.shape == (b,)
    assert out.aux_keys.shape == (b, model.cfg.n_key_bits)
    assert out.goal_logits is not None and out.goal_logits.shape == (b, N_GOAL_MODES)


@pytest.mark.parametrize("t,b", [(1, 1), (7, 3)])
def test_sequence_shapes_and_step_equivalence(model: OfficialPolicy, t: int, b: int) -> None:
    rng = np.random.default_rng(1)
    obs = to_tensors(random_obs(rng, (t, b)))
    starts = torch.zeros(t, b)
    starts[0] = 1.0
    out, h_last = model.forward_sequence(obs, model.initial_state(b), starts)
    assert [tuple(lg.shape) for lg in out.logits] == [(t, b, n) for n in S.HEAD_SIZES]
    assert out.value_ext.shape == (t, b) and h_last.shape == (b, model.cfg.core_hidden)
    h = model.initial_state(b)
    for i in range(t):
        o, h = model.step({k: v[i] for k, v in obs.items()}, h, starts[i])
        for a, c in zip(o.logits, out.logits):
            torch.testing.assert_close(a, c[i], rtol=1e-5, atol=1e-5)


def test_spec_and_trainer_facing_attributes(model: OfficialPolicy) -> None:
    assert model.spec.head_sizes == S.HEAD_SIZES and model.spec.n_heads == S.N_HEADS
    assert tuple(OBS_KEYS) == tuple(S.OBS_SHAPES)
    for name in ("core_hidden", "fusion_dim", "n_key_bits", "goal_head", "recurrent"):
        assert hasattr(model.cfg, name)


# ---------------------------------------------------------------- determinism
def test_same_seed_same_parameters_and_outputs() -> None:
    a = build_official_policy(OfficialModelConfig(), 11).eval()
    b = build_official_policy(OfficialModelConfig(), 11).eval()
    c = build_official_policy(OfficialModelConfig(), 12)
    for (k, x), (_, y) in zip(a.state_dict().items(), b.state_dict().items()):
        assert torch.equal(x, y), k
    assert any(not torch.equal(x, y) for x, y in zip(a.state_dict().values(), c.state_dict().values()))
    obs = to_tensors(random_obs(np.random.default_rng(2), (4,)))
    oa, _ = a.step(obs, a.initial_state(4), torch.ones(4))
    ob, _ = b.step(obs, b.initial_state(4), torch.ones(4))
    for x, y in zip(oa.logits, ob.logits):
        assert torch.equal(x, y)


def test_build_does_not_touch_global_rng() -> None:
    torch.manual_seed(0)
    before = torch.rand(1)
    torch.manual_seed(0)
    build_official_policy(OfficialModelConfig(), 5)
    assert torch.equal(torch.rand(1), before)


def test_goal_head_off_keeps_other_parameters(model: OfficialPolicy) -> None:
    off = build_official_policy(dataclasses.replace(OfficialModelConfig(), goal_head=False), SEED)
    on = model.state_dict()
    for k, v in off.state_dict().items():
        assert torch.equal(v, on[k]), k


# ---------------------------------------------------------------- hidden reset
def test_hidden_state_reset_only_where_episode_starts(model: OfficialPolicy) -> None:
    b = 3
    obs = to_tensors(random_obs(np.random.default_rng(4), (b,)))
    h = torch.randn(b, model.cfg.core_hidden, generator=torch.Generator().manual_seed(0))
    start = torch.tensor([0.0, 1.0, 0.0])
    _, h_mixed = model.step(obs, h, start)
    _, h_fresh = model.step(obs, torch.zeros_like(h), torch.ones(b))
    _, h_kept = model.step(obs, h, torch.zeros(b))
    torch.testing.assert_close(h_mixed[1], h_fresh[1])
    torch.testing.assert_close(h_mixed[[0, 2]], h_kept[[0, 2]])
    assert not torch.allclose(h_kept[1], h_fresh[1])


def test_padded_entity_rows_cannot_leak(model: OfficialPolicy) -> None:
    rng = np.random.default_rng(5)
    o = random_obs(rng, (2,))
    o2 = {k: v.copy() for k, v in o.items()}
    pad = o2["ent_mask"] == 0
    o2["ent_feat"][pad] = 1e3
    o2["ent_type"][pad] = 7
    a, _ = model.step(to_tensors(o), model.initial_state(2), torch.ones(2))
    c, _ = model.step(to_tensors(o2), model.initial_state(2), torch.ones(2))
    for x, y in zip(a.logits, c.logits):
        torch.testing.assert_close(x, y)


def test_ray_ring_is_circular(model: OfficialPolicy) -> None:
    """Moving a wall hit across the 63 -> 0 seam changes the code smoothly like any other move:
    the circular conv sees ray 63 and ray 0 as neighbours (no zero padding at the seam)."""
    conv = model.rays.conv[0]
    assert conv.padding_mode == "circular"


# ---------------------------------------------------------------- submission copy
def test_spec_copy_is_byte_identical() -> None:
    assert (SUBMISSION / "ddagent" / "spec.py").read_bytes() == (TRAINING / "official" / "spec.py").read_bytes()


@pytest.mark.parametrize("use_screen", [True, False])
def test_submission_copy_gives_identical_outputs(use_screen: bool) -> None:
    model = build_official_policy(dataclasses.replace(OfficialModelConfig(), use_screen=use_screen), SEED).eval()
    dm, _ = ddagent()
    assert dm.N_GOAL_MODES == N_GOAL_MODES
    copy = dm.InferencePolicy(dm.PolicyConfig.from_dict(model.cfg.to_json_dict())).eval()
    copy.load_state_dict(model.state_dict(), strict=True)
    rng = np.random.default_rng(6)
    b, t = 3, 12
    seq = random_obs(rng, (t, b))
    h_train, h_copy = model.initial_state(b), copy.initial_state(b)
    with torch.no_grad():
        for i in range(t):
            obs = to_tensors({k: v[i] for k, v in seq.items()})
            out, h_train = model.step(obs, h_train, torch.zeros(b))
            logits, h_copy = copy.step(obs, h_copy)
            for x, y in zip(out.logits, logits):
                assert torch.equal(x, y)
            assert torch.equal(h_train, h_copy)


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            mods.add(node.module.split(".")[0])
    return mods


def test_submission_imports_nothing_from_training() -> None:
    allowed = {"numpy", "torch", "ddagent", "__future__"} | set(sys.stdlib_module_names)
    for path in SUBMISSION.rglob("*.py"):
        bad = _imports(path) - allowed
        assert not bad, f"{path} imports {bad}"


# ---------------------------------------------------------------- exporter + DoomAgent
def test_export_round_trip_weights_only(tmp_path: Path, model: OfficialPolicy) -> None:
    export(model.state_dict(), model.cfg, str(tmp_path), "argmax", 9, "test")
    state = torch.load(tmp_path / "model.pt", map_location="cpu", weights_only=True)
    conf = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert conf["spec_version"] == S.SPEC_VERSION and conf["decode"] == "argmax" and conf["seed"] == 9
    assert OfficialModelConfig.from_json_dict(conf["model"]) == model.cfg
    for k, v in model.state_dict().items():
        assert torch.equal(state[k], v), k


def test_export_refuses_mismatched_state(tmp_path: Path, model: OfficialPolicy) -> None:
    state = dict(model.state_dict())
    state.pop("value_ext.bias")
    with pytest.raises(RuntimeError):
        export(state, model.cfg, str(tmp_path), "sample", 0, "test")


def _load_doom_agent():
    path = SUBMISSION / "agent.py"
    spec = importlib.util.spec_from_file_location("submission_agent_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(not (SUBMISSION / "weights" / "model.pt").is_file(), reason="no exported weights")
def test_doom_agent_acts_and_reset_is_reproducible() -> None:
    from doom_env import spaces as ds
    mod = _load_doom_agent()
    osp = ds.observation_space()
    osp.seed(0)
    observations = [osp.sample() for _ in range(6)]
    agent = mod.DoomAgent(osp, ds.action_space(), "cpu")
    agent.reset()
    first = [agent.act(o) for o in observations]
    for a in first:
        assert a.shape == (9,) and a.dtype == np.int8 and set(np.unique(a)) <= {0, 1}
        assert not (a[0] and a[1]) and not (a[2] and a[3]) and not (a[4] and a[5])
    agent.reset()
    assert not agent.h.any() and not agent.prev_action.any()
    second = [agent.act(o) for o in observations]
    assert all(np.array_equal(x, y) for x, y in zip(first, second))


def test_export_main_from_trainer_blob_and_plain_state(tmp_path: Path, model: OfficialPolicy) -> None:
    from agent.export_submission import main
    state = {k: v.clone() for k, v in model.state_dict().items()}
    blob = {"trainer": {"model": state, "update_idx": 0, "decisions_done": 0},
            "model_config_json": json.dumps(model.cfg.to_json_dict())}   # tuples become lists
    torch.save(blob, tmp_path / "ckpt.pt")
    torch.save(state, tmp_path / "plain.pt")
    for name in ("ckpt.pt", "plain.pt"):
        out = tmp_path / ("out_" + name)
        assert main(["--checkpoint", str(tmp_path / name), "--out", str(out), "--decode", "argmax"]) == 0
        got = torch.load(out / "model.pt", map_location="cpu", weights_only=True)
        assert all(torch.equal(got[k], v) for k, v in state.items())
        conf = json.loads((out / "config.json").read_text(encoding="utf-8"))
        assert conf["source"] == name and OfficialModelConfig.from_json_dict(conf["model"]) == model.cfg


# ---------------------------------------------------------------- screen encoder + init-from growth
from agent.official_init import load_init_weights, state_from_blob, state_has_screen  # noqa: E402

NO_SCREEN = dataclasses.replace(OfficialModelConfig(), use_screen=False)


def _outputs(m: OfficialPolicy, seq: dict[str, np.ndarray]) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
    t, b = seq["vitals"].shape[:2]
    starts = torch.zeros(t, b)
    starts[0] = 1.0
    with torch.no_grad():
        out, h = m.forward_sequence(to_tensors(seq), m.initial_state(b), starts)
    return out.logits, out.value_ext, h


def test_screen_encoder_shapes_and_effect(model: OfficialPolicy) -> None:
    assert model.cfg.use_screen and model.screen is not None
    rng = np.random.default_rng(11)
    obs = random_obs(rng, (4,))
    z = model.screen(to_tensors(obs)["screen"])
    assert z.shape == (4, model.cfg.screen_dim)
    assert model.fusion[0].in_features == 240 + model.cfg.screen_dim
    other = dict(obs, screen=rng.integers(0, 256, obs["screen"].shape).astype(np.uint8))
    with torch.no_grad():
        a, _ = model.step(to_tensors(obs), model.initial_state(4), torch.ones(4))
        b, _ = model.step(to_tensors(other), model.initial_state(4), torch.ones(4))
    assert not torch.allclose(a.value_ext, b.value_ext), "the screen must reach the outputs"


def test_no_screen_model_ignores_screen_and_keeps_official1_layout() -> None:
    m = build_official_policy(NO_SCREEN, SEED)
    assert m.screen is None and not state_has_screen(m.state_dict())
    assert m.fusion[0].in_features == 240


def test_legacy_configs_without_use_screen_mean_false() -> None:
    d = NO_SCREEN.to_json_dict()
    for k in ("use_screen", "screen_conv_channels", "screen_conv_kernels", "screen_conv_strides", "screen_dim"):
        d.pop(k)
    assert OfficialModelConfig.from_json_dict(d).use_screen is False
    dm, _ = ddagent()
    assert dm.PolicyConfig.from_dict(d).use_screen is False
    with pytest.raises(ValueError):
        dm.PolicyConfig.from_dict(dict(d, use_screen=True))   # screen sizes required when on


@pytest.mark.parametrize("seed_src,seed_dst", [(1, 2), (5, 5)])
def test_init_from_official1_grows_screen_with_identical_outputs(seed_src: int, seed_dst: int) -> None:
    src = build_official_policy(NO_SCREEN, seed_src).eval()
    dst = build_official_policy(OfficialModelConfig(), seed_dst).eval()
    screen_before = {k: v.clone() for k, v in dst.state_dict().items() if k.startswith("screen.")}
    blob = {"trainer": {"model": src.state_dict()}, "model_config_json": json.dumps(NO_SCREEN.to_json_dict())}
    rep = load_init_weights(dst, state_from_blob(blob))
    assert rep["grown"] == ["fusion.0.weight"] and all(k.startswith("screen.") for k in rep["kept_init"])
    for k, v in screen_before.items():   # the new encoder keeps its normal (non-zero) initialisation
        assert torch.equal(dst.state_dict()[k], v)
    assert dst.screen.out[0].weight.abs().sum() > 0
    w = dst.fusion[0].weight
    assert torch.count_nonzero(w[:, 240:]) == 0 and torch.equal(w[:, :240], src.fusion[0].weight)
    seq = random_obs(np.random.default_rng(12), (9, 3))
    (la, va, ha), (lb, vb, hb) = _outputs(src, seq), _outputs(dst, seq)
    diff = max(float((x - y).abs().max()) for x, y in zip(la, lb))
    assert diff < 1e-5, f"logits differ by {diff}"
    assert torch.allclose(va, vb, atol=1e-5) and torch.allclose(ha, hb, atol=1e-5)


def test_init_from_same_layout_is_exact_copy() -> None:
    src = build_official_policy(OfficialModelConfig(), 1)
    dst = build_official_policy(OfficialModelConfig(), 2)
    rep = load_init_weights(dst, src.state_dict())
    assert rep["grown"] == [] and rep["kept_init"] == []
    assert all(torch.equal(dst.state_dict()[k], v) for k, v in src.state_dict().items())


def test_init_from_refuses_unrelated_mismatch() -> None:
    src = dict(build_official_policy(NO_SCREEN, 1).state_dict())
    dst = build_official_policy(OfficialModelConfig(), 2)
    bad = dict(src)
    bad.pop("value_ext.bias")
    with pytest.raises(ValueError):
        load_init_weights(dst, bad)
    with pytest.raises(ValueError):
        load_init_weights(dst, dict(src, extra=torch.zeros(1)))
    with pytest.raises(ValueError):   # a screen model cannot be loaded into a no-screen model
        load_init_weights(build_official_policy(NO_SCREEN, 3), dst.state_dict())


def test_export_of_official1_checkpoint_writes_use_screen_false(tmp_path: Path) -> None:
    from agent.export_submission import main
    m = build_official_policy(NO_SCREEN, 4)
    d = NO_SCREEN.to_json_dict()
    for k in ("use_screen", "screen_conv_channels", "screen_conv_kernels", "screen_conv_strides", "screen_dim"):
        d.pop(k)   # as saved by an official-1 run
    torch.save({"trainer": {"model": m.state_dict()}, "model_config_json": json.dumps(d)}, tmp_path / "old.pt")
    assert main(["--checkpoint", str(tmp_path / "old.pt"), "--out", str(tmp_path / "w")]) == 0
    conf = json.loads((tmp_path / "w" / "config.json").read_text(encoding="utf-8"))
    assert conf["model"]["use_screen"] is False and conf["spec_version"] == S.SPEC_VERSION
