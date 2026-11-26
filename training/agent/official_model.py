"""Official-contract policy (2026-11-26 port; decisions D1-D4 in
docs/decisions/2026-11-26-template-vs-ours.md): circular ray encoder + entity set attention
+ vitals MLP + previous-action embedding -> fusion MLP -> GRU core -> six categorical heads
(`official.spec.HEADS`), extrinsic / intrinsic value heads, training-only aux heads and the
7-mode sub-goal head.

INTERFACE (for the trainer / BC adapter; same contract as `agent.model.A0Agent`)
-------------------------------------------------------------------------------
Build:      model = build_official_policy(OfficialModelConfig(), seed)
Attributes: model.spec  -> OfficialSpec (head_sizes, n_heads, obs_shapes)
            model.cfg   -> OfficialModelConfig (core_hidden, fusion_dim, n_key_bits, goal_head, ...)
Obs:        dict with exactly the keys of `official.spec.OBS_SHAPES`, each with leading batch
            dims; dtypes: rays_dist/ent_feat/ent_mask/vitals float32, rays_type/ent_type/
            prev_action int64 (`to_tensors` converts a batched numpy dict, e.g. a stack of
            `official.spec.obs_from_official` outputs).
            One decision:      step(obs (B, ...), h (B, H), episode_start (B,)) -> (AgentOutput, h_new)
            A sequence:        forward_sequence(obs (T, B, ...), h0 (B, H), episode_start (T, B))
                               -> (AgentOutput with (T, B, ...) fields, h_last (B, H))
            initial_state(B, device) -> zeros (B, H)
Hidden-state convention: episode_start[t] == 1 means obs[t] is the first observation of an
episode; the GRU state is zeroed BEFORE obs[t] is processed (identical in collection, PPO and BC).
AgentOutput (agent.model): logits list of 6 (..., n_i) in HEADS order; value_ext, value_int (...);
aux_keys (..., 6) logits of the 6 key flags; aux_damage (...) logit; aux_monsters (...)
regression; goal_logits (..., 7) or None. Aux and goal outputs are training-only targets:
nothing reads them to choose an action. The action is a per-head sample (or argmax) of logits.
prev_action is the EXECUTED head action of the previous step (zeros at episode start).

`submission/ddagent/model.py` is a self-contained copy of this forward path (same module
attribute names, so the state_dict loads with strict=True); tests/test_official_model.py
proves both give identical outputs for the same weights.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from configs.goal_modes import N_GOAL_MODES
from official import spec as S

from .encoders import EntitySetEncoder, PrevActionEncoder
from .init_schemes import apply_orthogonal_init, init_gru_update_bias
from .model import AgentOutput
from .official_config import OfficialModelConfig

TensorDict = dict[str, torch.Tensor]

OBS_KEYS: tuple[str, ...] = tuple(S.OBS_SHAPES)
SCREEN_INIT_SEED_OFFSET = 7919  # screen encoder init stream = build seed + this (see OfficialPolicy)
TORCH_DTYPES: dict[str, torch.dtype] = {
    "rays_dist": torch.float32, "rays_type": torch.long, "ent_feat": torch.float32,
    "ent_type": torch.long, "ent_mask": torch.float32, "vitals": torch.float32,
    "prev_action": torch.long, "screen": torch.uint8,
}


@dataclass(frozen=True)
class OfficialSpec:
    """What the trainer reads from `model.spec`. Sizes come from official/spec.py only."""
    head_sizes: tuple[int, ...] = S.HEAD_SIZES
    obs_shapes: dict[str, tuple[tuple[int, ...], str]] = field(default_factory=lambda: dict(S.OBS_SHAPES))
    spec_version: str = S.SPEC_VERSION

    @property
    def n_heads(self) -> int:
        return len(self.head_sizes)


def to_tensors(obs: Mapping[str, np.ndarray], device: torch.device | str = "cpu") -> TensorDict:
    """Batched numpy obs dict (keys of official.spec.OBS_SHAPES) -> model tensors."""
    missing = [k for k in OBS_KEYS if k not in obs]
    assert not missing, f"observation lacks keys {missing}"
    return {k: torch.as_tensor(np.asarray(obs[k]), device=device).to(TORCH_DTYPES[k]) for k in OBS_KEYS}


class CircularRayEncoder(nn.Module):
    """64 rays over 360 deg -> vector. Per ray: [distance, embedding(hit type)] as channels;
    Conv1d with circular padding, so ray 63 neighbours ray 0 (the ring has no seam).
    Flattening keeps the ray position, so "ahead" and "behind" stay distinguishable."""

    def __init__(self, cfg: OfficialModelConfig) -> None:
        super().__init__()
        self.n_rays, self.out_dim = S.NUM_RAYS, cfg.ray_dim
        self.type_embed = nn.Embedding(S.N_RAY_TYPES, cfg.ray_type_embed_dim)
        layers: list[nn.Module] = []
        c_in = 1 + cfg.ray_type_embed_dim
        for c_out in cfg.ray_conv_channels:
            layers += [nn.Conv1d(c_in, c_out, cfg.ray_conv_kernel, cfg.ray_conv_stride,
                                 padding=cfg.ray_conv_kernel // 2, padding_mode="circular"), nn.ReLU()]
            c_in = c_out
        self.conv = nn.Sequential(*layers)
        with torch.no_grad():
            flat = self.conv(torch.zeros(1, 1 + cfg.ray_type_embed_dim, self.n_rays)).numel()
        self.out = nn.Sequential(nn.Linear(flat, cfg.ray_dim), nn.ReLU())

    def forward(self, dist: torch.Tensor, types: torch.Tensor) -> torch.Tensor:
        b = dist.shape[0]
        assert dist.shape == (b, self.n_rays), f"rays_dist expected (B, {self.n_rays}), got {tuple(dist.shape)}"
        assert types.shape == (b, self.n_rays), f"rays_type expected (B, {self.n_rays}), got {tuple(types.shape)}"
        types = types.long().clamp(0, S.N_RAY_TYPES - 1)
        x = torch.cat([dist.unsqueeze(1), self.type_embed(types).transpose(1, 2)], dim=1)
        z = self.out(self.conv(x).flatten(1))
        assert z.shape == (b, self.out_dim), f"ray code expected (B, {self.out_dim})"
        return z


class ScreenEncoder(nn.Module):
    """screen (B, 3, 30, 40) uint8 -> (B, screen_dim). Input scaled to [0, 1]; strided Conv2d
    stack with ReLU (padding k//2), flatten, Linear + ReLU. Sizes from OfficialModelConfig."""

    def __init__(self, cfg: OfficialModelConfig) -> None:
        super().__init__()
        self.in_shape: tuple[int, ...] = tuple(S.OBS_SHAPES["screen"][0])
        self.out_dim = cfg.screen_dim
        n = len(cfg.screen_conv_channels)
        assert len(cfg.screen_conv_kernels) == n and len(cfg.screen_conv_strides) == n,             "screen_conv_channels / kernels / strides must have the same length"
        layers: list[nn.Module] = []
        c_in = self.in_shape[0]
        for c_out, k, st in zip(cfg.screen_conv_channels, cfg.screen_conv_kernels, cfg.screen_conv_strides):
            layers += [nn.Conv2d(c_in, c_out, k, st, padding=k // 2), nn.ReLU()]
            c_in = c_out
        self.conv = nn.Sequential(*layers)
        with torch.no_grad():
            flat = self.conv(torch.zeros(1, *self.in_shape)).numel()
        self.out = nn.Sequential(nn.Linear(flat, cfg.screen_dim), nn.ReLU())

    def forward(self, screen: torch.Tensor) -> torch.Tensor:
        b = screen.shape[0]
        assert tuple(screen.shape[1:]) == self.in_shape,             f"screen expected (B, {self.in_shape}), got {tuple(screen.shape)}"
        z = self.out(self.conv(screen.float() * (1.0 / 255.0)).flatten(1))
        assert z.shape == (b, self.out_dim), f"screen code expected (B, {self.out_dim})"
        return z


class VitalsEncoder(nn.Module):
    def __init__(self, cfg: OfficialModelConfig) -> None:
        super().__init__()
        self.out_dim = cfg.vitals_dim
        self.net = nn.Sequential(nn.Linear(S.N_VITALS, cfg.vitals_hidden), nn.ReLU(),
                                 nn.Linear(cfg.vitals_hidden, cfg.vitals_dim), nn.ReLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.dim() == 2 and x.shape[1] == S.N_VITALS, f"vitals expected (B, {S.N_VITALS}), got {tuple(x.shape)}"
        return self.net(x)


class OfficialPolicy(nn.Module):
    def __init__(self, cfg: OfficialModelConfig) -> None:
        super().__init__()
        self.cfg, self.spec = cfg, OfficialSpec()
        self.rays = CircularRayEncoder(cfg)
        self.entities = EntitySetEncoder(S.N_ENT_FEATURES, S.N_ENT_TYPES, cfg)  # type: ignore[arg-type]
        self.vitals = VitalsEncoder(cfg)
        self.prev_action = PrevActionEncoder(S.HEAD_SIZES, cfg)  # type: ignore[arg-type]
        fused_in = self.rays.out_dim + self.entities.out_dim + self.vitals.out_dim + self.prev_action.out_dim
        if cfg.use_screen:
            fused_in += cfg.screen_dim  # screen features are the LAST fusion columns (agent.official_init)
        self.fusion = nn.Sequential(nn.Linear(fused_in, cfg.fusion_dim), nn.ReLU())
        self.core = nn.GRUCell(cfg.fusion_dim, cfg.core_hidden)
        h = cfg.core_hidden
        self.policy_heads = nn.ModuleList(nn.Linear(h, n) for n in S.HEAD_SIZES)
        self.value_ext = nn.Linear(h, 1)
        self.value_int = nn.Linear(h, 1)
        self.aux_keys = nn.Linear(h, cfg.n_key_bits)
        self.aux_damage = nn.Linear(h, 1)
        self.aux_monsters = nn.Linear(h, 1)
        for head in self.policy_heads:
            nn.init.orthogonal_(head.weight, gain=cfg.policy_head_init_gain)
            nn.init.zeros_(head.bias)
        if cfg.init_scheme == "orthogonal":
            apply_orthogonal_init(self, cfg, self.policy_heads,  # type: ignore[arg-type]
                                  [self.value_ext, self.value_int, self.aux_keys, self.aux_damage,
                                   self.aux_monsters], self.core)
        elif cfg.init_scheme != "default":
            raise ValueError(f"unknown init_scheme {cfg.init_scheme!r}")
        if cfg.gru_update_bias_init:
            init_gru_update_bias(self.core, cfg)  # type: ignore[arg-type]
        # Built LAST so every other parameter's init draws are the same with the head on or off.
        self.goal_head: nn.Linear | None = None
        if cfg.goal_head:
            self.goal_head = nn.Linear(h, N_GOAL_MODES)
            nn.init.orthogonal_(self.goal_head.weight, gain=cfg.orthogonal_unit_gain)
            nn.init.zeros_(self.goal_head.bias)
        # Screen encoder: built after everything else from its own forked RNG (seeded from the
        # build seed + SCREEN_INIT_SEED_OFFSET, consuming no draws of the main stream), so the
        # other parameters do not depend on goal_head and use_screen=False draws are unchanged.
        self.screen: ScreenEncoder | None = None
        if cfg.use_screen:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(torch.initial_seed() + SCREEN_INIT_SEED_OFFSET)
                self.screen = self._build_screen(cfg)

    @staticmethod
    def _build_screen(cfg: OfficialModelConfig) -> "ScreenEncoder":
        screen = ScreenEncoder(cfg)
        if cfg.init_scheme == "orthogonal":
            for m in screen.modules():
                if isinstance(m, (nn.Linear, nn.Conv2d)):
                    nn.init.orthogonal_(m.weight, gain=cfg.orthogonal_hidden_gain)
                    nn.init.zeros_(m.bias)
        return screen

    # ------------------------------------------------------------ pieces
    def initial_state(self, batch: int, device: torch.device | str = "cpu") -> torch.Tensor:
        return torch.zeros(batch, self.cfg.core_hidden, device=device)

    def encode(self, obs: TensorDict) -> torch.Tensor:
        """obs tensors with ONE leading batch dim -> (B, fusion_dim)."""
        b = obs["vitals"].shape[0]
        parts = [
            self.rays(obs["rays_dist"].float(), obs["rays_type"]),
            self.entities(obs["ent_feat"].float(), obs["ent_type"], obs["ent_mask"]),
            self.vitals(obs["vitals"].float()),
            self.prev_action(obs["prev_action"]),
        ]
        if self.screen is not None:
            parts.append(self.screen(obs["screen"]))
        x = self.fusion(torch.cat(parts, dim=-1))
        assert x.shape == (b, self.cfg.fusion_dim), f"fused expected (B, {self.cfg.fusion_dim}), got {tuple(x.shape)}"
        return x

    def core_step(self, x: torch.Tensor, h: torch.Tensor, episode_start: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        assert h.shape == (b, self.cfg.core_hidden), \
            f"hidden expected (B, {self.cfg.core_hidden}), got {tuple(h.shape)}"
        assert episode_start.shape == (b,), f"episode_start expected (B,)={b}, got {tuple(episode_start.shape)}"
        h = h * (1.0 - episode_start.float()).unsqueeze(-1)
        if not self.cfg.recurrent:
            h = torch.zeros_like(h)
        return self.core(x, h)

    def heads(self, h: torch.Tensor) -> AgentOutput:
        return AgentOutput(
            logits=[head(h) for head in self.policy_heads],
            value_ext=self.value_ext(h).squeeze(-1),
            value_int=self.value_int(h).squeeze(-1),
            aux_keys=self.aux_keys(h),
            aux_damage=self.aux_damage(h).squeeze(-1),
            aux_monsters=self.aux_monsters(h).squeeze(-1),
            goal_logits=None if self.goal_head is None else self.goal_head(h),
        )

    # ------------------------------------------------------------ public API
    def step(self, obs: TensorDict, h: torch.Tensor, episode_start: torch.Tensor) -> tuple[AgentOutput, torch.Tensor]:
        """One decision for B environments."""
        h_new = self.core_step(self.encode(obs), h, episode_start)
        return self.heads(h_new), h_new

    def forward_sequence(self, obs: TensorDict, h0: torch.Tensor,
                         episode_start: torch.Tensor) -> tuple[AgentOutput, torch.Tensor]:
        """obs tensors (T, B, ...), h0 (B, H), episode_start (T, B) -> outputs (T, B, ...), h_last."""
        t, b = episode_start.shape
        flat = {k: v.reshape(t * b, *v.shape[2:]) for k, v in obs.items()}
        x = self.encode(flat).reshape(t, b, -1)
        h, hs = h0, []
        for i in range(t):
            h = self.core_step(x[i], h, episode_start[i])
            hs.append(h)
        hseq = torch.stack(hs, dim=0)
        assert hseq.shape == (t, b, self.cfg.core_hidden), f"hidden sequence expected (T, B, {self.cfg.core_hidden})"
        return self.heads(hseq), h


def build_official_policy(cfg: OfficialModelConfig, seed: int) -> OfficialPolicy:
    """Construct with parameter init drawn from a seeded, forked RNG (global RNG untouched)."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return OfficialPolicy(cfg)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
