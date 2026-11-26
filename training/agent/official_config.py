"""Sizes of the official-contract model (`agent.official_model.OfficialPolicy`).

Observation and action sizes are NOT here: they come from `official/spec.py` (the shared
interface). Field names the trainer reads (`core_hidden`, `fusion_dim`, `n_key_bits`,
`goal_head`, `recurrent`) and the fields that the reused building blocks read
(`agent.encoders.EntitySetEncoder`, `PrevActionEncoder`, `agent.init_schemes`) keep the
names of `configs.model_config.ModelConfig`, so those blocks run unchanged.

`submission/ddagent/model.py` has its own copy of the forward-path fields
(`PolicyConfig`); `tests/test_official_model.py` checks the two stay compatible.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class OfficialModelConfig:
    # --- circular ray encoder: per ray [distance, type embedding] -> circular Conv1d stack
    ray_type_embed_dim: int = 8
    ray_conv_channels: tuple[int, ...] = (32, 32, 64)
    ray_conv_kernel: int = 5
    ray_conv_stride: int = 2
    ray_dim: int = 128

    # --- entity set encoder (agent.encoders.EntitySetEncoder)
    entity_type_embed_dim: int = 16
    entity_token_dim: int = 64
    entity_mlp_hidden: int = 64
    entity_attn_heads: int = 4
    entity_pool_heads: int = 4

    # --- vitals MLP and previous-action embedding (agent.encoders.PrevActionEncoder)
    vitals_hidden: int = 64
    vitals_dim: int = 32
    prev_action_dim: int = 16

    # --- screen encoder (SPEC official-2 "screen" (3,30,40) uint8): input /255 -> strided Conv2d
    # stack (padding k//2) -> flatten -> Linear screen_dim. Its features are concatenated LAST
    # into the fusion input. A config without this key (official-1 checkpoints) means False.
    use_screen: bool = True
    screen_conv_channels: tuple[int, ...] = (16, 32, 32)
    screen_conv_kernels: tuple[int, ...] = (5, 3, 3)
    screen_conv_strides: tuple[int, ...] = (2, 2, 2)
    screen_dim: int = 128

    # --- fusion and core
    fusion_dim: int = 256
    core_hidden: int = 256
    recurrent: bool = True

    # --- initialisation (same meaning as ModelConfig)
    policy_head_init_gain: float = 0.01
    learned_token_init_std: float = 0.02
    init_scheme: str = "orthogonal"
    orthogonal_hidden_gain: float = 2.0 ** 0.5
    orthogonal_unit_gain: float = 1.0
    gru_update_bias_init: bool = True
    gru_retention_min: float = 2.0
    gru_retention_max: float = 256.0

    # --- auxiliary heads (training-only, never read to act)
    # 6 key flags in the official vitals (8-13): blue/yellow/red card, blue/yellow/red skull.
    n_key_bits: int = 6
    goal_head: bool = True

    def to_json_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_json_dict(cls, d: dict[str, Any]) -> "OfficialModelConfig":
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown OfficialModelConfig fields: {sorted(unknown)}")
        d = dict(d)
        d.setdefault("use_screen", False)  # official-1 checkpoints were saved before the field existed
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})

    @classmethod
    def from_json(cls, text: str) -> "OfficialModelConfig":
        return cls.from_json_dict(json.loads(text))
