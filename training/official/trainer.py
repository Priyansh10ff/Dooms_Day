"""Recurrent PPO for the official-contract policy (`agent.official_model.OfficialPolicy`).

Our own trainer (same algorithm as train/trainer.py: synchronous recurrent PPO, GAE,
whole-env-sequence minibatches recomputed from the stored h0, return scaling), written
against the official observation arrays (official/spec.py). Reused pieces:
train.gae.compute_gae, train.running_stats.ReturnScale, agent.distributions.
The A0 trainer's telemetry dropout and A0 auxiliary labels are NOT used here.

Episode ends (as train/trainer.py, ADR 0007 ruling 5):
  terminated (death / exit) -> next value 0;
  truncated with a fresh final obs (official/env.py truncates at the sampled cap with the
  live obs) -> bootstrap from V(final obs) with the hidden state that processed obs[t];
  truncated with a stale final obs -> the step is dropped (valid False);
  rollout end mid-episode -> V(next obs).

Optional imitation auxiliary loss on official BC data (official/bc_data.py), and the
sub-goal head trained on the BC `goal_mode` labels. Neither changes how actions are chosen.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from agent.distributions import FactorizedCategorical
from agent.official_model import OfficialPolicy, build_official_policy
from configs.train_config import BCAuxConfig, PPOConfig
from train.gae import compute_gae
from train.running_stats import ReturnScale

from . import spec as S
from .obs_tensors import STORE_DTYPES, obs_to_tensors

OBS_KEYS: tuple[str, ...] = tuple(S.OBS_SHAPES)


@dataclass(frozen=True)
class OfficialRunConfig:
    seed: int = 0
    num_workers: int = 1
    envs_per_worker: int = 1
    torch_threads: int = 2
    device: str = "cpu"
    ppo: PPOConfig = field(default_factory=PPOConfig)
    shaping: str | None = "official_score"
    maps: str = "generated"
    bundle_id: str = "train-all-b3"
    ticks_min: int = 2100
    ticks_max: int = 4200
    # Imitation auxiliary loss: coef schedule over POLICY updates (after the value warm-up,
    # during which it is off) exactly as train/bc_aux.coef_at; goal_coef rides inside it.
    bc: BCAuxConfig = field(default_factory=BCAuxConfig)
    bc_burn_in: int = 16
    bc_mode: str = "window"
    init_from: str | None = None
    min_free_gb: float = 1.5

    @property
    def num_envs(self) -> int:
        return self.num_workers * self.envs_per_worker


def episode_record(update_idx: int, decision: int, env_index: int, ret: float, length: int,
                   terminated: bool, truncated: bool, final_info: dict | None) -> dict:
    """One episodes.jsonl line with the official score components."""
    info = final_info or {}
    rec: dict[str, Any] = {"update_idx": int(update_idx), "decision": int(decision), "env_index": int(env_index),
                           "return": float(ret), "length": int(length), "terminated": bool(terminated),
                           "truncated": bool(truncated), "map": info.get("map"),
                           "episode_ticks": info.get("episode_ticks")}
    for k in ("level_exit", "dead", "timeout"):
        rec[k] = bool(info.get(k, False))
    rec["success"] = rec["level_exit"]
    if "score" in info:
        from .score import yardstick_score
        rec["score"] = dict(info["score"])
        rec["yardstick"] = yardstick_score(info["score"])
    if "reward_terms" in info:
        rec["reward_terms"] = dict(info["reward_terms"])
    cur = info.get("curriculum")
    if cur is not None:
        for k in ("stage", "map_id", "replay"):
            rec[k] = cur[k]
    return rec


@dataclass
class Rollout:
    obs: dict[str, torch.Tensor]
    episode_start: torch.Tensor
    actions: torch.Tensor
    logp: torch.Tensor
    values: torch.Tensor
    rewards: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    bootstrap_value: torch.Tensor
    valid: torch.Tensor
    h0: torch.Tensor
    last_value: torch.Tensor


def allocate(t: int, n: int, hidden: int, device: torch.device) -> Rollout:
    z = lambda *s, dt=torch.float32: torch.zeros(*s, dtype=dt, device=device)  # noqa: E731
    # spec dtypes (screen stays uint8: 3,600 B per step); the model converts to float itself
    obs = {k: torch.zeros((t, n) + tuple(shape), dtype=STORE_DTYPES[k], device=device)
           for k, (shape, _) in S.OBS_SHAPES.items()}
    return Rollout(obs=obs, episode_start=z(t, n), actions=z(t, n, S.N_HEADS, dt=torch.long), logp=z(t, n),
                   values=z(t, n), rewards=z(t, n), terminated=z(t, n, dt=torch.bool),
                   truncated=z(t, n, dt=torch.bool), bootstrap_value=z(t, n), valid=z(t, n, dt=torch.bool),
                   h0=z(n, hidden), last_value=z(n))


def _masked_mean(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    m = m.to(x.dtype)
    return (x * m).sum() / m.sum().clamp_min(1.0)


class OfficialTrainer:
    def __init__(self, vec_env: Any, model_cfg: Any, run: OfficialRunConfig,
                 model: OfficialPolicy | None = None) -> None:
        self.env, self.run, self.ppo = vec_env, run, run.ppo
        torch.set_num_threads(run.torch_threads)
        self.device = torch.device(run.device)
        self.n = vec_env.num_envs
        if self.n % self.ppo.num_minibatches != 0:
            raise ValueError(f"num_envs {self.n} not divisible by num_minibatches {self.ppo.num_minibatches}")
        nvec = tuple(int(x) for x in np.asarray(vec_env.single_action_space.nvec).reshape(-1))
        if nvec != S.HEAD_SIZES:
            raise ValueError(f"env action heads {nvec} != spec {S.HEAD_SIZES}")
        self.model = (model or build_official_policy(model_cfg, run.seed)).to(self.device)
        self.spec = self.model.spec
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.ppo.lr, eps=self.ppo.adam_eps)
        self.act_gen = torch.Generator(device="cpu").manual_seed(run.seed + 1)
        self.mb_gen = torch.Generator(device="cpu").manual_seed(run.seed + 2)
        self.scale = ReturnScale(self.ppo.return_scale_eps, self.ppo.return_scale_min)
        self.update_idx = 0
        self.decisions_done = 0
        self.session = 0
        self.stale_timeouts_total = 0
        self.pending: list[dict] = []
        self.recent: list[dict] = []
        self.bc = None
        self.last_stale = 0
        self.restart_episodes(run.seed)

    def attach_bc(self, sampler: Any) -> None:
        self.bc = sampler

    def restart_episodes(self, env_seed: int) -> None:
        self.obs, self.infos = self.env.reset(seed=env_seed)
        self.episode_start = np.ones(self.n, np.float32)
        self.h = self.model.initial_state(self.n, self.device)
        self._ep_ret = np.zeros(self.n, np.float64)
        self._ep_eng = np.zeros(self.n, np.float64)
        self._ep_len = np.zeros(self.n, np.int64)

    def _t(self, x: Any, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.as_tensor(np.asarray(x), device=self.device).to(dtype)

    # ------------------------------------------------------------ collection
    @torch.no_grad()
    def collect(self, should_stop: Callable[[], bool] = lambda: False) -> Rollout:
        t_len = self.ppo.rollout_len
        ro = allocate(t_len, self.n, self.model.cfg.core_hidden, self.device)
        ro.h0.copy_(self.h)
        scale = self.scale.scale
        stale = 0
        for t in range(t_len):
            if should_stop():
                raise RuntimeError(f"stop requested at rollout step {t}")
            inp = obs_to_tensors(self.obs, self.device)
            starts = self._t(self.episode_start)
            out, h_new = self.model.step(inp, self.h, starts)
            dist = FactorizedCategorical(out.logits)
            action = dist.sample(self.act_gen)
            for k, v in inp.items():
                ro.obs[k][t] = v
            ro.episode_start[t] = starts
            ro.actions[t] = action
            ro.logp[t] = dist.log_prob(action)
            ro.values[t] = out.value_ext * scale
            st = self.env.step(action.cpu().numpy())
            ended = st.terminated | st.truncated
            ro.rewards[t] = self._t(st.reward)
            ro.terminated[t] = self._t(st.terminated, torch.bool)
            ro.truncated[t] = self._t(st.truncated, torch.bool)
            stale_to = st.truncated & ~st.final_obs_fresh
            stale += int(stale_to.sum())
            ro.valid[t] = self._t(~stale_to, torch.bool)
            boot = np.flatnonzero(st.truncated & st.final_obs_fresh)
            if boot.size:
                fo = {k: np.stack([st.final_obs[i][k] for i in boot]) for k in OBS_KEYS}
                bi = torch.as_tensor(boot, device=self.device)
                fout, _ = self.model.step(obs_to_tensors(fo, self.device), h_new.index_select(0, bi),
                                          torch.zeros(boot.size, device=self.device))
                ro.bootstrap_value[t, bi] = fout.value_ext * scale
            self._ep_ret += st.reward
            self._ep_len += 1
            for i in range(self.n):
                inf = st.final_infos[i] if ended[i] else st.infos[i]
                self._ep_eng[i] += float((inf or {}).get("engine_reward", 0.0))
            for i in np.flatnonzero(ended):
                rec = episode_record(self.update_idx, self.decisions_done + (t + 1) * self.n, int(i),
                                     self._ep_ret[i], int(self._ep_len[i]), bool(st.terminated[i]),
                                     bool(st.truncated[i]), st.final_infos[i])
                rec["engine_return"] = float(self._ep_eng[i])
                self.pending.append(rec)
                self.recent.append(rec)
                self._ep_ret[i] = self._ep_eng[i] = 0.0
                self._ep_len[i] = 0
            self.h = h_new
            self.obs, self.infos = st.obs, st.infos
            self.episode_start = ended.astype(np.float32)
        last, _ = self.model.step(obs_to_tensors(self.obs, self.device), self.h, self._t(self.episode_start))
        ro.last_value.copy_(last.value_ext * scale)
        self.last_stale = stale
        self.stale_timeouts_total += stale
        self.recent = self.recent[-200:]
        return ro

    # ------------------------------------------------------------ schedules
    @property
    def policy_update_idx(self) -> int:
        """Index of the next update counted from the end of the value warm-up (negative during it)."""
        return self.update_idx - self.ppo.value_warmup_updates

    @property
    def in_value_warmup(self) -> bool:
        return self.update_idx < self.ppo.value_warmup_updates

    def lr_now(self) -> float:
        n, k = self.ppo.lr_warmup_updates, self.policy_update_idx
        return self.ppo.lr * (min((k + 1) / n, 1.0) if (n and k >= 0) else 1.0)

    def bc_coef_now(self) -> float:
        from train.bc_aux import coef_at
        if self.bc is None or not self.run.bc.enabled or self.in_value_warmup:
            return 0.0
        return coef_at(self.run.bc, self.policy_update_idx)

    def _freeze_for_warmup(self, freeze: bool) -> None:
        from train.trainer import WARMUP_TRAINABLE_PREFIXES
        for name, prm in self.model.named_parameters():
            if not name.startswith(WARMUP_TRAINABLE_PREFIXES):
                prm.requires_grad_(not freeze)

    # ------------------------------------------------------------ update
    def update(self, ro: Rollout) -> dict[str, float]:
        warm = self.in_value_warmup
        if warm:
            self._freeze_for_warmup(True)
        try:
            return self._update(ro, warm)
        finally:
            if warm:
                self._freeze_for_warmup(False)

    def _update(self, ro: Rollout, warm: bool) -> dict[str, float]:
        p = self.ppo
        lr = self.lr_now()
        for g in self.optimizer.param_groups:
            g["lr"] = lr
        bc_coef = self.bc_coef_now()
        pls = 0.0 if warm else 1.0
        adv, ret = compute_gae(ro.rewards, ro.values, ro.last_value, ro.terminated, ro.truncated,
                               ro.bootstrap_value, ro.valid, p.gamma, p.gae_lambda)
        self.scale.update(ret[ro.valid])
        ret_s = ret / self.scale.scale
        per = self.n // p.num_minibatches
        agg: dict[str, float] = {}
        count = 0
        stop = False
        for _ in range(p.epochs):
            perm = torch.randperm(self.n, generator=self.mb_gen)
            for mb in range(p.num_minibatches):
                idx = perm[mb * per:(mb + 1) * per].to(self.device)
                sel = lambda x: x.index_select(1, idx)  # noqa: E731
                obs = {k: sel(v) for k, v in ro.obs.items()}
                out, _ = self.model.forward_sequence(obs, ro.h0.index_select(0, idx), sel(ro.episode_start))
                dist = FactorizedCategorical(out.logits)
                logp = dist.log_prob(sel(ro.actions))
                valid = sel(ro.valid)
                a = sel(adv)
                am = _masked_mean(a, valid)
                astd = torch.sqrt(_masked_mean((a - am) ** 2, valid))
                a = (a - am) / (astd + p.advantage_eps)
                lr_ = logp - sel(ro.logp)
                ratio = lr_.exp()
                pg = _masked_mean(-torch.min(ratio * a, ratio.clamp(1 - p.clip, 1 + p.clip) * a), valid)
                vl = _masked_mean(0.5 * (out.value_ext - sel(ret_s)) ** 2, valid)
                ent_h = dist.entropy_per_head()
                ent = _masked_mean(ent_h.sum(-1), valid)
                with torch.no_grad():
                    kl = float(_masked_mean((ratio - 1.0) - lr_, valid))
                if p.kl_stop > 0 and count > 0 and kl > p.kl_stop:
                    stop = True
                    break
                loss = pls * (pg - p.entropy_coef * ent) + p.value_coef * vl
                with torch.no_grad():
                    cf = float(_masked_mean(((ratio - 1.0).abs() > p.clip).float(), valid))
                stats = {"pg_loss": float(pg.detach()), "v_loss": float(vl.detach()), "entropy": float(ent.detach()),
                         "approx_kl": kl, "clipfrac": cf}
                for h in range(ent_h.shape[-1]):
                    stats[f"entropy_head{h}"] = float(_masked_mean(ent_h[..., h].detach(), valid))
                if bc_coef > 0.0:
                    bc_loss, bc_stats = self.bc.loss(self.model, self.run.bc.goal_coef)
                    loss = loss + bc_coef * bc_loss
                    stats.update(bc_stats)
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                stats["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), p.max_grad_norm))
                self.optimizer.step()
                for k, v in stats.items():
                    agg[k] = agg.get(k, 0.0) + v
                count += 1
            if stop:
                break
        out_stats = {k: v / max(count, 1) for k, v in agg.items()}
        with torch.no_grad():
            v, r = ro.values[ro.valid], ret[ro.valid]
            var_r = float(r.var()) if r.numel() > 1 else 0.0
            out_stats["explained_variance"] = 1.0 - float((r - v).var()) / var_r if var_r > 0 else float("nan")
        out_stats["return_scale"] = self.scale.scale
        out_stats["kl_stopped"] = 1.0 if stop else 0.0
        out_stats["lr"] = lr
        out_stats["bc_coef"] = bc_coef
        out_stats["value_warmup_active"] = 1.0 if warm else 0.0
        out_stats["minibatches_stepped"] = float(count)
        self.update_idx += 1
        self.decisions_done += ro.rewards.shape[0] * ro.rewards.shape[1]
        return out_stats

    def train_iteration(self, should_stop: Callable[[], bool] = lambda: False) -> dict[str, float]:
        t0 = time.perf_counter()
        ro = self.collect(should_stop)
        t1 = time.perf_counter()
        stats = self.update(ro)
        t2 = time.perf_counter()
        steps = ro.rewards.numel()
        stats.update(sample_dps=steps / max(t1 - t0, 1e-9), update_dps=steps / max(t2 - t1, 1e-9),
                     stale_timeouts=float(self.last_stale), update_idx=float(self.update_idx),
                     decisions_done=float(self.decisions_done))
        rec = self.recent[-100:]
        if rec:
            stats["recent_episodes"] = float(len(rec))
            stats["recent_exit"] = float(np.mean([r["level_exit"] for r in rec]))
            stats["recent_yardstick"] = float(np.mean([r.get("yardstick", 0.0) for r in rec]))
            stats["recent_return"] = float(np.mean([r["return"] for r in rec]))
            for k in ("keys", "doors", "cells", "kills", "dead"):
                stats[f"recent_{k}"] = float(np.mean([r.get("score", {}).get(k, 0.0) for r in rec]))
        return stats

    # ------------------------------------------------------------ checkpoint
    def state_dict(self) -> dict:
        return {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                "return_scale": self.scale.state_dict(), "update_idx": self.update_idx,
                "decisions_done": self.decisions_done, "session": self.session,
                "act_gen": self.act_gen.get_state(), "mb_gen": self.mb_gen.get_state()}

    def load_state_dict(self, d: dict) -> None:
        self.model.load_state_dict(d["model"])
        self.optimizer.load_state_dict(d["optimizer"])
        self.scale.load_state_dict(d["return_scale"])
        self.update_idx, self.decisions_done = int(d["update_idx"]), int(d["decisions_done"])
        self.session = int(d["session"]) + 1
        self.act_gen.set_state(d["act_gen"])
        self.mb_gen.set_state(d["mb_gen"])
        seed = int(np.random.SeedSequence([self.run.seed, self.session]).generate_state(1)[0])
        self.restart_episodes(seed)
