"""Inference copy of training/agent/official_model.py (forward path only).

Self-contained: imports torch and the local spec copy only, never `training/`. Module
attribute names equal the training model's, so its state_dict loads with strict=True.
Parameter initialisation is irrelevant here (weights are always loaded). Training-only
heads (values, aux, goal) are kept so the load is strict; nothing reads them to act.
training/tests/test_official_model.py proves identical outputs for the same weights.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from . import spec as S

N_GOAL_MODES = 7  # training/configs/goal_modes.py; checked by the parity test


@dataclass(frozen=True)
class PolicyConfig:
    """The forward-path fields of training/agent/official_config.OfficialModelConfig."""
    ray_type_embed_dim: int
    ray_conv_channels: tuple[int, ...]
    ray_conv_kernel: int
    ray_conv_stride: int
    ray_dim: int
    entity_type_embed_dim: int
    entity_token_dim: int
    entity_mlp_hidden: int
    entity_attn_heads: int
    entity_pool_heads: int
    vitals_hidden: int
    vitals_dim: int
    prev_action_dim: int
    fusion_dim: int
    core_hidden: int
    recurrent: bool
    n_key_bits: int
    goal_head: bool
    # screen encoder (spec official-2); absent from official-1 configs, which means no screen
    use_screen: bool = False
    screen_conv_channels: tuple[int, ...] = ()
    screen_conv_kernels: tuple[int, ...] = ()
    screen_conv_strides: tuple[int, ...] = ()
    screen_dim: int = 0

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PolicyConfig":
        """Takes the full training config dict; init-only fields are ignored."""
        optional = {"use_screen", "screen_conv_channels", "screen_conv_kernels", "screen_conv_strides", "screen_dim"}
        names = [f.name for f in dataclasses.fields(cls) if f.name in d or f.name not in optional]
        if d.get("use_screen", False):
            names = sorted(set(names) | optional)
        missing = [n for n in names if n not in d]
        if missing:
            raise ValueError(f"model config lacks fields {missing}")
        return cls(**{n: tuple(d[n]) if isinstance(d[n], list) else d[n] for n in names})


class CircularRayEncoder(nn.Module):
    def __init__(self, cfg: PolicyConfig) -> None:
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
        return self.out(self.conv(x).flatten(1))


class EntitySetEncoder(nn.Module):
    """Same computation as training/agent/encoders.EntitySetEncoder."""

    def __init__(self, feat_dim: int, n_types: int, cfg: PolicyConfig) -> None:
        super().__init__()
        d = cfg.entity_token_dim
        self.feat_dim, self.out_dim = feat_dim, d
        self.type_embed = nn.Embedding(n_types, cfg.entity_type_embed_dim)
        self.token_mlp = nn.Sequential(
            nn.Linear(cfg.entity_type_embed_dim + feat_dim, cfg.entity_mlp_hidden), nn.ReLU(),
            nn.Linear(cfg.entity_mlp_hidden, d),
        )
        self.empty_token = nn.Parameter(torch.zeros(1, 1, d))
        self.attn = nn.MultiheadAttention(d, cfg.entity_attn_heads, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.pool_query = nn.Parameter(torch.zeros(1, 1, d))
        self.pool = nn.MultiheadAttention(d, cfg.entity_pool_heads, batch_first=True)

    def forward(self, feats: torch.Tensor, types: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, n = mask.shape
        assert feats.shape == (b, n, self.feat_dim), f"entities expected (B, N, {self.feat_dim}), got {tuple(feats.shape)}"
        assert types.shape == (b, n), f"entity_type expected (B, N)={b, n}, got {tuple(types.shape)}"
        mask = mask.bool()
        feats = torch.where(mask.unsqueeze(-1), feats, torch.zeros((), dtype=feats.dtype, device=feats.device))
        types = torch.where(mask, types.long(), torch.zeros((), dtype=torch.long, device=types.device))
        tokens = self.token_mlp(torch.cat([self.type_embed(types), feats], dim=-1))
        tokens = torch.cat([self.empty_token.expand(b, 1, -1), tokens], dim=1)
        valid = torch.cat([torch.ones(b, 1, dtype=torch.bool, device=mask.device), mask], dim=1)
        pad = ~valid
        att, _ = self.attn(tokens, tokens, tokens, key_padding_mask=pad, need_weights=False)
        tokens = self.norm(tokens + att)
        pooled, _ = self.pool(self.pool_query.expand(b, 1, -1), tokens, tokens,
                              key_padding_mask=pad, need_weights=False)
        return pooled.squeeze(1)


class ScreenEncoder(nn.Module):
    """Same computation as training/agent/official_model.ScreenEncoder."""

    def __init__(self, cfg: PolicyConfig) -> None:
        super().__init__()
        self.in_shape: tuple[int, ...] = tuple(S.OBS_SHAPES["screen"][0])
        self.out_dim = cfg.screen_dim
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
        return self.out(self.conv(screen.float() * (1.0 / 255.0)).flatten(1))


class VitalsEncoder(nn.Module):
    def __init__(self, cfg: PolicyConfig) -> None:
        super().__init__()
        self.out_dim = cfg.vitals_dim
        self.net = nn.Sequential(nn.Linear(S.N_VITALS, cfg.vitals_hidden), nn.ReLU(),
                                 nn.Linear(cfg.vitals_hidden, cfg.vitals_dim), nn.ReLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.dim() == 2 and x.shape[1] == S.N_VITALS, f"vitals expected (B, {S.N_VITALS}), got {tuple(x.shape)}"
        return self.net(x)


class PrevActionEncoder(nn.Module):
    def __init__(self, head_sizes: tuple[int, ...], cfg: PolicyConfig) -> None:
        super().__init__()
        self.head_sizes, self.out_dim = head_sizes, cfg.prev_action_dim
        self.tables = nn.ModuleList(nn.Embedding(n, cfg.prev_action_dim) for n in head_sizes)

    def forward(self, prev: torch.Tensor) -> torch.Tensor:
        assert prev.dim() == 2 and prev.shape[1] == len(self.head_sizes), \
            f"prev_action expected (B, {len(self.head_sizes)}), got {tuple(prev.shape)}"
        prev = prev.long()
        z = self.tables[0](prev[:, 0])
        for i in range(1, len(self.tables)):
            z = z + self.tables[i](prev[:, i])
        return z


class InferencePolicy(nn.Module):
    def __init__(self, cfg: PolicyConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.rays = CircularRayEncoder(cfg)
        self.entities = EntitySetEncoder(S.N_ENT_FEATURES, S.N_ENT_TYPES, cfg)
        self.vitals = VitalsEncoder(cfg)
        self.prev_action = PrevActionEncoder(S.HEAD_SIZES, cfg)
        fused_in = self.rays.out_dim + self.entities.out_dim + self.vitals.out_dim + self.prev_action.out_dim
        if cfg.use_screen:
            fused_in += cfg.screen_dim  # screen features are the LAST fusion columns
        self.fusion = nn.Sequential(nn.Linear(fused_in, cfg.fusion_dim), nn.ReLU())
        self.core = nn.GRUCell(cfg.fusion_dim, cfg.core_hidden)
        h = cfg.core_hidden
        self.policy_heads = nn.ModuleList(nn.Linear(h, n) for n in S.HEAD_SIZES)
        self.value_ext = nn.Linear(h, 1)
        self.value_int = nn.Linear(h, 1)
        self.aux_keys = nn.Linear(h, cfg.n_key_bits)
        self.aux_damage = nn.Linear(h, 1)
        self.aux_monsters = nn.Linear(h, 1)
        self.goal_head: nn.Linear | None = nn.Linear(h, N_GOAL_MODES) if cfg.goal_head else None
        self.screen: ScreenEncoder | None = ScreenEncoder(cfg) if cfg.use_screen else None

    def initial_state(self, batch: int, device: torch.device | str = "cpu") -> torch.Tensor:
        return torch.zeros(batch, self.cfg.core_hidden, device=device)

    def step(self, obs: dict[str, torch.Tensor], h: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        """obs tensors (B, ...), h (B, H) -> (six head logits (B, n_i), h_new (B, H)).
        Episode boundaries are handled by the caller (reset() zeroes h)."""
        b = obs["vitals"].shape[0]
        assert h.shape == (b, self.cfg.core_hidden), f"hidden expected (B, {self.cfg.core_hidden}), got {tuple(h.shape)}"
        parts = [
            self.rays(obs["rays_dist"].float(), obs["rays_type"]),
            self.entities(obs["ent_feat"].float(), obs["ent_type"], obs["ent_mask"]),
            self.vitals(obs["vitals"].float()),
            self.prev_action(obs["prev_action"]),
        ]
        if self.screen is not None:
            parts.append(self.screen(obs["screen"]))
        x = self.fusion(torch.cat(parts, dim=-1))
        if not self.cfg.recurrent:
            h = torch.zeros_like(h)
        h_new = self.core(x, h)
        return [head(h_new) for head in self.policy_heads], h_new
