"""Tests for the official-wrapper port: spec mapping, adapter, score/reward, BC format,
trainer plumbing, run_doom dispatch. Engine tests skip when free RAM is low."""
from __future__ import annotations

import dataclasses
import json
import itertools

import gymnasium as gym
import numpy as np
import pytest

from official import spec as S
from official.score import ScoreTracker, yardstick_score


# ------------------------------------------------------------------ spec mapping
def test_heads_buttons_roundtrip_all_combinations() -> None:
    for a in itertools.product(*[range(n) for n in S.HEAD_SIZES]):
        b = S.heads_to_buttons(a)
        assert b.shape == (9,) and b.dtype == np.int8 and set(np.unique(b)) <= {0, 1}
        assert not (b[S.B_FWD] and b[S.B_BACK]) and not (b[S.B_LEFT] and b[S.B_RIGHT])
        assert not (b[S.B_TURN_L] and b[S.B_TURN_R])
        assert np.array_equal(S.buttons_to_heads(b), np.array(a))


def test_obs_from_official_matches_spec_and_space() -> None:
    from doom_env import observation_space
    from official.env import observation_space as our_space
    raw = observation_space().sample()
    o = S.obs_from_official(raw, np.array([1, 2, 0, 1, 0, 1]))
    assert set(o) == set(S.OBS_SHAPES)
    for k, (shape, dt) in S.OBS_SHAPES.items():
        assert o[k].shape == shape and o[k].dtype == np.dtype(dt), k
    assert our_space().contains(o)
    z = S.obs_from_official(raw)
    assert np.array_equal(z["prev_action"], np.zeros(6, np.int64))


# ------------------------------------------------------------------ score tracker
def _priv(**kw):
    base = dict(tic=1, x=10.0, y=10.0, health=100.0, kills=0, damage_taken=0.0, keys=np.zeros(6),
                dead=False, exit_reached=False, finished=False,
                sector_floor=np.zeros(3), sector_ceiling=np.array([128.0, 0.0, 0.0]),
                door_lock=np.array([-1, 0, 2]))
    base.update(kw)
    return base


def test_tracker_cells_doors_kills_death() -> None:
    tr = ScoreTracker()
    tr.reset(_priv(), 2100)
    assert tr.values["cells"] == 1
    for _ in range(50):   # spinning in place earns nothing
        v = tr.update(_priv(tic=10), False, False, False)
    assert v["cells"] == 1
    v = tr.update(_priv(tic=20, x=10 + 128 * 3), False, False, False)
    assert v["cells"] == 2
    v = tr.update(_priv(tic=30, sector_ceiling=np.array([128.0, 72.0, 0.0])), False, False, False)
    assert v["doors"] == 1 and v["unlocked"] == 0
    v = tr.update(_priv(tic=40, sector_ceiling=np.array([128.0, 0.0, 72.0]), kills=2), False, False, False)
    assert v["doors"] == 2 and v["unlocked"] == 1 and v["kills"] == 2     # opened doors stay counted
    v = tr.update(_priv(tic=1050, dead=True, finished=True), True, True, False)
    assert v["dead"] == 1 and abs(v["death_frac"] - 0.5) < 1e-6


def test_yardstick_exit_dominates() -> None:
    base = dict(exit=0.0, keys=0.0, doors=0.0, unlocked=0.0, cells=10.0, kills=0.0, damage=0.0, dead=0.0,
                death_frac=0.0, health=50.0, time_frac=0.2)
    assert yardstick_score({**base, "exit": 1.0}) > yardstick_score(base) + 90
    assert yardstick_score({**base, "dead": 1.0, "death_frac": 0.9}) < yardstick_score({**base, "dead": 1.0})


# ------------------------------------------------------------------ reward
def _comp(**kw):
    d = dict(exit=0.0, keys=0.0, doors=0.0, unlocked=0.0, cells=0.0, kills=0.0, damage=0.0, dead=0.0,
             death_frac=0.0, health=100.0, time_frac=0.5)
    d.update(kw)
    return d


def test_official_score_preset_validates_and_rejects_bad() -> None:
    from configs.reward_config import OFFICIAL_SCORE_REWARD as R
    from rewards.validate import RewardConfigError, check_official_score_setup
    check_official_score_setup(R)
    for bad in (dict(exit=5.0), dict(death=0.0), dict(time=0.01), dict(kill=-1.0)):
        with pytest.raises(RewardConfigError):
            check_official_score_setup(dataclasses.replace(R, **bad))


def test_step_reward_terms() -> None:
    from configs.reward_config import OFFICIAL_SCORE_REWARD as R
    from rewards.official_score import step_reward
    r, t = step_reward(_comp(), _comp(cells=1.0, keys=1.0), R)
    assert t["cells"] == pytest.approx(R.cell) and t["keys"] == pytest.approx(R.key)
    _, t = step_reward(_comp(cells=R.cell_cap), _comp(cells=R.cell_cap + 5), R)
    assert t["cells"] == 0.0                     # cap
    r_exit, _ = step_reward(_comp(), _comp(exit=1.0), R)
    r_death, _ = step_reward(_comp(), _comp(dead=1.0, death_frac=1.0), R)
    assert r_exit > R.exit and r_death <= -(R.death + R.early_death) + 1e-9
    # dying now is never better than waiting out the full clock
    assert r_death < -R.time * R.max_episode_decisions


# ------------------------------------------------------------------ BC format
def _episode(t: int = 5) -> dict:
    rng = np.random.default_rng(0)
    a = {k: np.zeros((t,) + shape, np.dtype(dt)) for k, (shape, dt) in S.OBS_SHAPES.items()}
    ex = np.stack([np.array([rng.integers(n) for n in S.HEAD_SIZES]) for _ in range(t)]).astype(np.int64)
    a["executed_action"] = ex
    a["action"] = ex.copy()
    a["prev_action"] = np.concatenate([np.zeros((1, 6), np.int64), ex[:-1]])
    a["goal_mode"] = np.zeros(t, np.int64)
    return a


def test_bc_validate_episode() -> None:
    from official.bc_data import BCFormatError, validate_episode
    a = _episode()
    assert validate_episode(a) == 5
    bad = dict(a)
    bad["prev_action"] = a["executed_action"].copy()
    with pytest.raises(BCFormatError):
        validate_episode(bad)
    bad = dict(a)
    bad["action"] = a["action"].copy()
    bad["action"][0, 3] = 2   # attack head has 2 options
    with pytest.raises(BCFormatError):
        validate_episode(bad)


def test_bc_sampler_loss_runs_and_is_deterministic() -> None:
    import torch
    from agent.official_config import OfficialModelConfig
    from agent.official_model import build_official_policy
    from official.bc_data import BCSampler
    m = build_official_policy(OfficialModelConfig(), 0)
    eps = [_episode(7), _episode(12)]
    l1, _ = BCSampler(eps, 4, 3, seed=1, device="cpu").loss(m, 0.5)
    l2, _ = BCSampler(eps, 4, 3, seed=1, device="cpu").loss(m, 0.5)
    assert torch.isfinite(l1) and float(l1) == float(l2)


# ------------------------------------------------------------------ trainer plumbing (no engine)
class FakeOfficialEnv(gym.Env):
    """Official-shaped observations, fixed episode length, truncation with a fresh obs."""

    def __init__(self, length: int) -> None:
        from official.env import action_space, observation_space
        self.observation_space, self.action_space = observation_space(), action_space()
        self.length, self.t = length, 0
        self.rng = np.random.default_rng(0)

    def _obs(self, pa: np.ndarray) -> dict:
        o = {k: np.zeros(shape, np.dtype(dt)) for k, (shape, dt) in S.OBS_SHAPES.items()}
        o["rays_dist"] = self.rng.random(64).astype(np.float32)
        o["prev_action"] = pa.astype(np.int64)
        return o

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t = 0
        return self._obs(np.zeros(6)), {"map": (options or {}).get("map")}

    def step(self, a):
        self.t += 1
        tr = self.t >= self.length
        info = {"final_obs_fresh": True, "level_exit": False, "dead": False, "timeout": tr, "engine_reward": 0.0}
        if tr:
            info["score"] = dict(exit=0.0, keys=0.0, doors=0.0, unlocked=0.0, cells=3.0, kills=0.0, damage=0.0,
                                 dead=0.0, death_frac=0.0, health=100.0, time_frac=0.0)
        return self._obs(np.asarray(a)), float(self.rng.random()), False, tr, info


def _trainer(seed: int = 0, n: int = 2, length: int = 5):
    from agent.official_config import OfficialModelConfig
    from configs.train_config import PPOConfig
    from official.trainer import OfficialRunConfig, OfficialTrainer
    from train.vec_env import SyncVecEnv
    venv = SyncVecEnv([lambda L=length: FakeOfficialEnv(L) for _ in range(n)])
    cfg = OfficialModelConfig(ray_conv_channels=(8,), ray_dim=16, entity_token_dim=16, entity_mlp_hidden=16,
                              vitals_hidden=8, vitals_dim=8, fusion_dim=32, core_hidden=32)
    run = OfficialRunConfig(seed=seed, ppo=dataclasses.replace(PPOConfig(), rollout_len=8, num_minibatches=2, epochs=1),
                            torch_threads=1)
    return OfficialTrainer(venv, cfg, run)


def test_trainer_rollout_shapes_resets_and_records() -> None:
    tr = _trainer(length=5)
    ro = tr.collect()
    assert ro.actions.shape == (8, 2, 6) and ro.obs["ent_feat"].shape == (8, 2, 32, 5)
    # episode_start is 1 at t=0 and right after each length-5 episode, 0 elsewhere
    assert ro.episode_start[:, 0].tolist() == [1, 0, 0, 0, 0, 1, 0, 0]
    assert bool(ro.truncated[4].all()) and float(ro.bootstrap_value[4].abs().sum()) > 0
    assert len(tr.pending) == 2 and tr.pending[0]["score"]["cells"] == 3.0
    stats = tr.update(ro)
    assert np.isfinite(stats["pg_loss"]) and tr.update_idx == 1


def test_trainer_deterministic() -> None:
    a, b = _trainer(seed=3), _trainer(seed=3)
    ra, rb = a.collect(), b.collect()
    assert np.array_equal(ra.actions.numpy(), rb.actions.numpy())
    assert np.allclose(ra.values.numpy(), rb.values.numpy())


def test_hidden_state_reset_only_for_ended_envs() -> None:
    import torch
    tr = _trainer(n=2, length=5)
    m = tr.model
    obs = {k: torch.zeros((2,) + shape, dtype=torch.long if dt == "int64" else torch.float32)
           for k, (shape, dt) in S.OBS_SHAPES.items()}
    h = torch.randn(2, m.cfg.core_hidden)
    _, h_a = m.step(obs, h, torch.tensor([1.0, 0.0]))
    _, h_zero = m.step(obs, torch.zeros_like(h), torch.zeros(2))
    _, h_keep = m.step(obs, h, torch.zeros(2))
    assert torch.allclose(h_a[0], h_zero[0]) and torch.allclose(h_a[1], h_keep[1])


# ------------------------------------------------------------------ entry point
def test_run_doom_dispatch() -> None:
    from train.run_doom import wants_official_env
    assert wants_official_env(["--env", "official", "--maps", "generated"])
    assert wants_official_env(["--env=official"])
    assert not wants_official_env(["--maps", "generated"])


def test_env_config_refuses_heldout_path() -> None:
    from official.env import OfficialEnvConfig
    with pytest.raises(ValueError):
        OfficialEnvConfig(wad="heldout_maps/x.wad")
    OfficialEnvConfig(wad="heldout_maps/x.wad", allow_heldout=True)


# ------------------------------------------------------------------ engine (skips on low RAM)
def _engine_ok() -> bool:
    try:
        import psutil
        import doom_env  # noqa: F401
    except ImportError:
        return False
    return psutil.virtual_memory().available > 1.0 * 2**30


@pytest.mark.skipif(not _engine_ok(), reason="doom_env missing or < 1 GiB free RAM")
def test_official_env_adapter_on_train_maps() -> None:
    from maps.loader import training_bundle
    from official.env import OfficialEnv, OfficialEnvConfig
    path, lumps, _ = training_bundle("train-all-b3")
    two = sorted(lumps)[:2]
    env = OfficialEnv(OfficialEnvConfig(wad=path, lumps=tuple(two), default_lump=two[0], ticks_min=40,
                                        ticks_max=40, shaping="official_score", seed=1))
    try:
        obs, info = env.reset(seed=1)
        assert env.observation_space.contains(obs) and info["map"] == two[0] and info["episode_ticks"] == 40
        done, n = False, 0
        while not done:
            obs, r, te, tr, info = env.step(np.array([1, 0, 0, 0, 0, 0]))
            n += 1
            done = te or tr
        assert tr and info["final_obs_fresh"] and "score" in info and n == 10    # 40 tics / 4
        assert np.array_equal(obs["prev_action"], np.array([1, 0, 0, 0, 0, 0]))
        obs, info = env.reset(options={"map": two[1]})
        assert info["map"] == two[1] and env.builds == 2
        with pytest.raises(ValueError):
            env.reset(options={"map": "NOTAMAP"})
    finally:
        env.close()


def test_bc_dataset_roundtrip_and_bc_train(tmp_path) -> None:
    import json as _json
    from official.bc_data import BCFormatError, load_dataset
    from official.bc_train import main as bc_main
    from official.evaluate import load_policy
    d = tmp_path / "ds"
    d.mkdir()
    (d / "meta.json").write_text(_json.dumps({"spec_version": S.SPEC_VERSION}))
    rows = []
    for i, mid in enumerate(["S0-train-100001", "S0-train-100002", "S0-train-100003"]):
        np.savez_compressed(d / f"ep_{i:06d}.npz", **_episode(9 + i))
        rows.append({"file": f"ep_{i:06d}.npz", "map_id": mid, "stage": "S0", "length": 9 + i, "success": False,
                     "seed": i, "noise": 0.0})
    (d / "index.jsonl").write_text("\n".join(_json.dumps(r) for r in rows) + "\n")
    assert len(load_dataset(str(d))) == 3
    out = tmp_path / "bc.pt"
    assert bc_main(["--data", str(d), "--out", str(out), "--steps", "2", "--batch-seqs", "2", "--seq-len", "4",
                    "--log-every", "1", "--torch-threads", "1"]) == 0
    assert load_policy(str(out), "cpu") is not None
    rows[0]["map_id"] = "S0-val-500001"     # a val map in training data is refused
    (d / "index.jsonl").write_text("\n".join(_json.dumps(r) for r in rows) + "\n")
    with pytest.raises(BCFormatError):
        load_dataset(str(d))


# ------------------------------------------------------------------ 17:45 additions
def _trainer_with(ppo_over: dict, bc=None, n: int = 2):
    from agent.official_config import OfficialModelConfig
    from configs.train_config import PPOConfig
    from official.trainer import OfficialRunConfig, OfficialTrainer
    from train.vec_env import SyncVecEnv
    venv = SyncVecEnv([lambda: FakeOfficialEnv(5) for _ in range(n)])
    cfg = OfficialModelConfig(ray_conv_channels=(8,), ray_dim=16, entity_token_dim=16, entity_mlp_hidden=16,
                              vitals_hidden=8, vitals_dim=8, fusion_dim=32, core_hidden=32)
    ppo = dataclasses.replace(PPOConfig(), rollout_len=8, num_minibatches=2, epochs=1, **ppo_over)
    run = OfficialRunConfig(seed=0, ppo=ppo, torch_threads=1, **({"bc": bc} if bc is not None else {}))
    return OfficialTrainer(venv, cfg, run)


def test_value_warmup_moves_only_value_and_aux() -> None:
    import torch
    tr = _trainer_with({"value_warmup_updates": 1})
    before = {k: v.clone() for k, v in tr.model.state_dict().items()}
    st = tr.update(tr.collect())
    after = {k: v.clone() for k, v in tr.model.state_dict().items()}
    assert st["value_warmup_active"] == 1.0
    assert not torch.equal(before["value_ext.weight"], after["value_ext.weight"])
    for k in before:
        if not k.startswith(("value_ext.", "value_int.", "aux_")):
            assert torch.equal(before[k], after[k]), k
    assert all(p.requires_grad for p in tr.model.parameters())     # unfrozen again
    st2 = tr.update(tr.collect())
    assert st2["value_warmup_active"] == 0.0 and not torch.equal(after["policy_heads.0.weight"],
                                                               tr.model.state_dict()["policy_heads.0.weight"])


def test_lr_warmup_and_bc_exp_schedule(tmp_path) -> None:
    from configs.train_config import BCAuxConfig
    from official.bc_data import BCSampler
    bc = BCAuxConfig(data_dirs=(str(tmp_path),), coef=1.0, coef_final=0.2, decay_mode="exp", decay_rate=0.5,
                     goal_coef=0.1)
    tr = _trainer_with({"value_warmup_updates": 1, "lr_warmup_updates": 2, "lr": 1e-3}, bc=bc)
    tr.attach_bc(BCSampler([_episode(20)], 4, 2, seed=0, device="cpu", burn_in=2))
    seen = []
    for _ in range(4):
        st = tr.update(tr.collect())
        seen.append((round(st["lr"], 6), round(st["bc_coef"], 4)))
    assert seen == [(1e-3, 0.0), (5e-4, 1.0), (1e-3, 0.5), (1e-3, 0.25)]
    st = tr.update(tr.collect())
    assert st["bc_coef"] == pytest.approx(0.2) and "bc_loss" in st and "clipfrac" in st


def test_bc_sampler_burn_in_and_stream() -> None:
    from official.bc_data import BCSampler
    eps = [_episode(30), _episode(7)]
    s = BCSampler(eps, 8, 3, seed=0, device="cpu", burn_in=4)
    obs, lab, goal, valid, start = s.batch()
    assert obs["rays_dist"].shape == (12, 3, 64) and not valid[:4].any() and start.sum(0).tolist() == [1, 1, 1]
    st = BCSampler(eps, 8, 2, seed=0, device="cpu", mode="stream")
    seen_starts = 0
    for _ in range(6):
        _, _, _, v, sb = st.stream_batch()
        assert v.all()
        seen_starts += int(sb.sum())
    assert seen_starts >= 2       # whole episodes streamed; starts only at true episode starts
    from agent.official_config import OfficialModelConfig
    from agent.official_model import build_official_policy
    from official.bc_data import episode_loss
    m = build_official_policy(OfficialModelConfig(), 0)
    l, _ = st.loss(m, 0.0)
    assert st._h is not None and np.isfinite(episode_loss(m, eps))


def test_average_and_export(tmp_path) -> None:
    import torch
    from agent.export_submission import load_source
    from agent.official_config import OfficialModelConfig
    from agent.official_model import build_official_policy
    from official.average import AverageRefused, average, main as avg_main
    cfg = OfficialModelConfig()
    paths = []
    for i in range(2):
        m = build_official_policy(cfg, i)
        p = tmp_path / f"c{i}.pt"
        torch.save({"trainer": {"model": m.state_dict(), "update_idx": i}, "model_config_json":
                    json.dumps(dataclasses.asdict(cfg))}, p)
        paths.append(str(p))
    out = tmp_path / "avg.pt"
    assert avg_main(["--out", str(out)] + paths) == 0
    st, _ = load_source(str(out), None)
    a, b = torch.load(paths[0])["trainer"]["model"], torch.load(paths[1])["trainer"]["model"]
    assert torch.allclose(st["value_ext.weight"], (a["value_ext.weight"] + b["value_ext.weight"]) / 2)
    with pytest.raises(AverageRefused):
        average(paths[:1])


# ------------------------------------------------------------------ throughput fixes
def _same_priv(a: dict, b: dict) -> bool:
    for k in a:
        x, y = a[k], b[k]
        if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
            if not np.array_equal(np.asarray(x), np.asarray(y)):
                return False
        elif x != y:
            return False
    return True


@pytest.mark.skipif(not _engine_ok(), reason="doom_env missing or < 1 GiB free RAM")
def test_hot_swap_equals_fresh_build_on_maps_of_every_stage() -> None:
    from maps.loader import training_bundle
    from official.env import OfficialEnv, OfficialEnvConfig
    path, lumps, stages = training_bundle("train-all-b3")
    picks = [next(l for l in sorted(lumps) if stages[l] == s) for s in ("S0", "S1", "S2", "S3")]
    picks.append([l for l in sorted(lumps) if stages[l] == "S2"][5])
    rng = np.random.default_rng(0)
    acts = [np.array([rng.integers(n) for n in S.HEAD_SIZES]) for _ in range(60)]

    def play(env, lump):
        obs, _ = env.reset(seed=11, options={"map": lump, "episode_ticks": 2100})
        out = [(obs, env.env.privileged_state())]
        for a in acts:
            obs, r, te, tr, info = env.step(a)
            out.append((obs, info["privileged"]))
            if te or tr:
                break
        return out

    def cfg(hot):
        return OfficialEnvConfig(wad=path, lumps=tuple(picks), default_lump=picks[-1], expose_privileged=True,
                                 hot_swap=hot, win_timer_ms=1)
    hot = OfficialEnv(cfg(True))
    try:
        hot.reset(seed=0)        # engine built on the last pick, then hot-swapped through all others
        for lump in picks[:-1]:
            h = play(hot, lump)
            fresh = OfficialEnv(cfg(False))
            try:
                f = play(fresh, lump)
            finally:
                fresh.close()
            assert len(h) == len(f), lump
            for (ho, hp), (fo, fp) in zip(h, f):
                assert all(np.array_equal(ho[k], fo[k]) for k in S.OBS_SHAPES), lump
                assert _same_priv(hp, fp), lump
        assert hot.builds == 1 and hot.swaps == len(picks) - 1
        assert hot._timer.active
    finally:
        hot.close()
    assert not hot._timer.active


def test_training_config_requests_timer_and_hot_swap() -> None:
    from official.run import parse_args
    ns = parse_args([])
    assert ns.win_timer_ms == 1 and not ns.no_hot_swap and ns.curriculum_config.endswith("config_official_b4.json")


# ------------------------------------------------------------------ 22:00 screen (official-2) carried through training
def _tiny_cfg(use_screen: bool):
    from agent.official_config import OfficialModelConfig
    return OfficialModelConfig(ray_conv_channels=(8,), ray_dim=16, entity_token_dim=16, entity_mlp_hidden=16,
                               vitals_hidden=8, vitals_dim=8, fusion_dim=32, core_hidden=32, use_screen=use_screen,
                               screen_conv_channels=(4, 8), screen_conv_kernels=(3, 3), screen_conv_strides=(2, 2),
                               screen_dim=16)


class ScreenFakeEnv(FakeOfficialEnv):
    """FakeOfficialEnv with a random uint8 screen every step."""

    def _obs(self, pa: np.ndarray) -> dict:
        o = super()._obs(pa)
        o["screen"] = self.rng.integers(0, 256, S.OBS_SHAPES["screen"][0], dtype=np.uint8)
        return o


def test_screen_space_and_render_default() -> None:
    from official.env import OfficialEnvConfig, observation_space
    sp = observation_space()["screen"]
    assert sp.dtype == np.uint8 and sp.shape == (3, 30, 40) and sp.high.max() == 255
    assert OfficialEnvConfig(wad="x.wad").renders               # default renders when the spec has a screen
    with pytest.raises(ValueError):
        OfficialEnvConfig(wad="x.wad", render_buffers=False)    # would silently give black screens
    assert not OfficialEnvConfig(wad="x.wad", render_buffers=False, require_screen=False).renders


@pytest.mark.parametrize("use_screen", [True, False])
def test_trainer_stores_screen_uint8_and_update_matches_act_path(use_screen: bool) -> None:
    import torch
    from agent.distributions import FactorizedCategorical
    from configs.train_config import PPOConfig
    from official.trainer import OfficialRunConfig, OfficialTrainer
    from train.vec_env import SyncVecEnv
    venv = SyncVecEnv([lambda: ScreenFakeEnv(5) for _ in range(2)])
    run = OfficialRunConfig(seed=0, ppo=dataclasses.replace(PPOConfig(), rollout_len=8, num_minibatches=2, epochs=1),
                            torch_threads=1)
    tr = OfficialTrainer(venv, _tiny_cfg(use_screen), run)
    ro = tr.collect()
    assert ro.obs["screen"].dtype == torch.uint8 and ro.obs["screen"].shape == (8, 2, 3, 30, 40)
    assert int(ro.obs["screen"].max()) > 0
    with torch.no_grad():
        out, _ = tr.model.forward_sequence(ro.obs, ro.h0, ro.episode_start)
        logp = FactorizedCategorical(out.logits).log_prob(ro.actions)
    assert torch.allclose(logp, ro.logp, atol=1e-5)
    assert np.isfinite(tr.update(ro)["pg_loss"])


def _write_ds(d, version: str, with_screen: bool, lengths=(9, 10, 11)) -> None:
    d.mkdir()
    (d / "meta.json").write_text(json.dumps({"spec_version": version}))
    rows = []
    for i, t in enumerate(lengths):
        a = _episode(t)
        if with_screen:
            a["screen"] = np.random.default_rng(i).integers(0, 256, (t, 3, 30, 40), dtype=np.uint8)
        else:
            a.pop("screen")
        np.savez_compressed(d / f"ep_{i:06d}.npz", **a)
        rows.append({"file": f"ep_{i:06d}.npz", "map_id": f"S0-train-10000{i + 1}", "stage": "S0", "length": t,
                     "success": False, "seed": i, "noise": 0.0})
    (d / "index.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def test_bc_official1_refused_for_screen_models_accepted_without(tmp_path) -> None:
    from agent.official_model import build_official_policy
    from official.bc_data import BCFormatError, BCSampler, episode_loss, load_datasets
    v1 = tmp_path / "v1"
    _write_ds(v1, "official-1", with_screen=False)
    with pytest.raises(BCFormatError, match="Re-collect"):
        load_datasets([str(v1)], need_screen=True)
    eps = load_datasets([str(v1)], need_screen=False)
    assert all("screen" not in e for e in eps) and eps[0]["rays_type"].dtype == np.int8   # compacted
    m0 = build_official_policy(_tiny_cfg(False), 0)
    loss, _ = BCSampler(eps, 4, 2, seed=1, device="cpu", burn_in=2).loss(m0)
    assert np.isfinite(float(loss.detach())) and np.isfinite(episode_loss(m0, eps))
    with pytest.raises(BCFormatError):     # screen model on screen-less episodes
        BCSampler(eps, 4, 2, seed=1, device="cpu").loss(build_official_policy(_tiny_cfg(True), 0))
    v2 = tmp_path / "v2"
    _write_ds(v2, S.SPEC_VERSION, with_screen=True)
    e2 = load_datasets([str(v2)], need_screen=True)
    assert e2[0]["screen"].dtype == np.uint8
    m1 = build_official_policy(_tiny_cfg(True), 0)
    s = BCSampler(e2, 4, 2, seed=1, device="cpu", burn_in=2)
    obs, *_ = s.batch()
    assert obs["screen"].dtype == np.uint8
    s = BCSampler(e2, 4, 2, seed=1, device="cpu", burn_in=2)
    l1, _ = s.loss(m1)
    l2, _ = BCSampler(e2, 4, 2, seed=1, device="cpu", burn_in=2).loss(m1)
    assert float(l1.detach()) == float(l2.detach())
    # official-2 data for a screen-less model: screens are not loaded at all
    assert all("screen" not in e for e in load_datasets([str(v2)], need_screen=False))
    with pytest.raises(BCFormatError, match="Re-collect"):     # mixed versions for a screen model
        load_datasets([str(v2), str(v1)], need_screen=True)


def test_bc_ram_cap_is_global_seeded_and_respected(tmp_path) -> None:
    from official.bc_data import load_datasets, step_bytes
    a, b = tmp_path / "a", tmp_path / "b"
    _write_ds(a, S.SPEC_VERSION, True, lengths=(10, 10, 10))
    _write_ds(b, S.SPEC_VERSION, True, lengths=(10, 10, 10))
    cap = 25 * step_bytes(True)          # room for 2 of the 6 episodes (both dirs together)
    e1 = load_datasets([str(a), str(b)], need_screen=True, max_bytes=cap, seed=3)
    e2 = load_datasets([str(a), str(b)], need_screen=True, max_bytes=cap, seed=3)
    assert len(e1) == 2 and sum(len(e["action"]) for e in e1) * step_bytes(True) <= cap
    assert [e["_row"]["file"] for e in e1] == [e["_row"]["file"] for e in e2]
    real = sum(v.nbytes for e in e1 for k, v in e.items() if k != "_row")
    assert real <= sum(len(e["action"]) for e in e1) * step_bytes(True)
    assert len(load_datasets([str(a), str(b)], need_screen=True)) == 6


def test_bc_train_screen_and_no_screen_and_evaluator_loads_both(tmp_path) -> None:
    from official.bc_train import main as bc_main
    from official.evaluate import load_policy
    v1, v2 = tmp_path / "v1", tmp_path / "v2"
    _write_ds(v1, "official-1", with_screen=False)
    _write_ds(v2, S.SPEC_VERSION, with_screen=True)
    common = ["--steps", "1", "--batch-seqs", "2", "--seq-len", "4", "--log-every", "1", "--torch-threads", "1"]
    assert bc_main(["--data", str(v2), "--out", str(tmp_path / "s.pt")] + common) == 0
    assert bc_main(["--data", str(v1), "--out", str(tmp_path / "n.pt"), "--no-screen"] + common) == 0
    with pytest.raises(Exception, match="Re-collect"):
        bc_main(["--data", str(v1), "--out", str(tmp_path / "x.pt")] + common)
    assert load_policy(str(tmp_path / "s.pt"), "cpu").cfg.use_screen
    assert not load_policy(str(tmp_path / "n.pt"), "cpu").cfg.use_screen


@pytest.mark.skipif(not _engine_ok(), reason="doom_env missing or < 1 GiB free RAM")
def test_official_env_default_config_gives_a_real_screen() -> None:
    from maps.loader import training_bundle
    from official.env import OfficialEnv, OfficialEnvConfig
    path, lumps, _ = training_bundle("train-all-b3")
    lump = sorted(lumps)[0]
    env = OfficialEnv(OfficialEnvConfig(wad=path, lumps=(lump,), default_lump=lump, ticks_min=40, ticks_max=40))
    try:
        obs, _ = env.reset(seed=1)
        assert obs["screen"].dtype == np.uint8 and obs["screen"].shape == (3, 30, 40)
        assert int(obs["screen"].max()) > 0 and env.observation_space.contains(obs)
        obs, *_ = env.step(np.array([1, 0, 0, 0, 0, 0]))
        assert int(obs["screen"].max()) > 0
    finally:
        env.close()
