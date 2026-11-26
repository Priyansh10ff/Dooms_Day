"""Shared interface between the official `doom_env` contract and our code (2026-11-26 port).

Every part of the port (env adapter, model, submission agent, teachers, BC data) uses ONLY
these definitions, so they agree by construction. Keep this file dependency-light: the
submission copies it verbatim (`submission/ddagent/spec.py`), so it may import numpy only.

ACTION: six heads, mapped onto the official MultiBinary(9) buttons
(doom_env.spaces.BUTTONS: MOVE_FORWARD, MOVE_BACKWARD, MOVE_LEFT, MOVE_RIGHT, TURN_LEFT,
TURN_RIGHT, ATTACK, USE, SELECT_NEXT_WEAPON).
  move   3: 0 none, 1 forward, 2 backward
  strafe 3: 0 none, 1 left, 2 right
  turn   3: 0 none, 1 left, 2 right      (measured: 7 deg on a fresh tap, then 3.5 / 14 deg per step held)
  attack 2, use 2, next_weapon 2         (USE and next weapon act on the press edge)
Opposite buttons can never be pressed together.

OBSERVATION (arrays the model receives; built from the official observation dict only):
  rays_dist   (64,)    float32  distance / 1024, 1.0 = nothing hit       (rays.distance)
  rays_type   (64,)    int64    0 none 1 wall 2 door 3 locked 4 enemy 5 item (rays.hit_type)
  ent_feat    (32, 5)  float32  official entity features, as given        (visible_entities.features)
  ent_type    (32,)    int64    official 12-class id, 0 = padding         (visible_entities.entity_type)
  ent_mask    (32,)    float32  1 = real entity                          (visible_entities.mask)
  vitals      (17,)    float32  official vitals, scaled by VITALS_SCALE   (vitals)
  prev_action (6,)     int64    the executed previous action, head order above; zeros at episode start
  screen      (3,30,40) uint8   the official rgb (120x160x3) averaged over 4x4 pixel blocks, channels
                                first (SPEC_VERSION official-2, added 2026-11-26 22:00 by Priyansh's
                                decision: exit switches read as plain walls in the rays, so the agent
                                needs to see them). depth is NOT used.
"""
from __future__ import annotations

import numpy as np

# ---- action -------------------------------------------------------------------------
HEADS: tuple[tuple[str, int], ...] = (("move", 3), ("strafe", 3), ("turn", 3),
                                      ("attack", 2), ("use", 2), ("next_weapon", 2))
HEAD_SIZES: tuple[int, ...] = tuple(n for _, n in HEADS)
N_HEADS = len(HEADS)
N_BUTTONS = 9
B_FWD, B_BACK, B_LEFT, B_RIGHT, B_TURN_L, B_TURN_R, B_ATTACK, B_USE, B_NEXT = range(9)


def heads_to_buttons(a) -> np.ndarray:
    """(6,) head indices -> (9,) int8 official button vector."""
    a = np.asarray(a, dtype=np.int64).reshape(-1)
    if a.shape != (N_HEADS,):
        raise ValueError(f"expected {N_HEADS} head indices, got shape {a.shape}")
    b = np.zeros(N_BUTTONS, dtype=np.int8)
    if a[0] == 1:
        b[B_FWD] = 1
    elif a[0] == 2:
        b[B_BACK] = 1
    if a[1] == 1:
        b[B_LEFT] = 1
    elif a[1] == 2:
        b[B_RIGHT] = 1
    if a[2] == 1:
        b[B_TURN_L] = 1
    elif a[2] == 2:
        b[B_TURN_R] = 1
    b[B_ATTACK] = 1 if a[3] else 0
    b[B_USE] = 1 if a[4] else 0
    b[B_NEXT] = 1 if a[5] else 0
    return b


def buttons_to_heads(b) -> np.ndarray:
    """(9,) buttons -> (6,) head indices. Opposite pairs pressed together read as none."""
    b = np.asarray(b).reshape(-1).astype(np.int64)
    if b.shape != (N_BUTTONS,):
        raise ValueError(f"expected {N_BUTTONS} buttons, got shape {b.shape}")

    def pair(x, y):
        return 0 if x == y else (1 if x else 2)

    return np.array([pair(b[B_FWD], b[B_BACK]), pair(b[B_LEFT], b[B_RIGHT]),
                     pair(b[B_TURN_L], b[B_TURN_R]), int(b[B_ATTACK] > 0),
                     int(b[B_USE] > 0), int(b[B_NEXT] > 0)], dtype=np.int64)


# ---- observation --------------------------------------------------------------------
NUM_RAYS = 64
N_RAY_TYPES = 6
MAX_ENTITIES = 32
N_ENT_FEATURES = 5
N_ENT_TYPES = 12
N_VITALS = 17
# health, armor, weapon slot, selected ammo, bullets, shells, rockets, cells,
# 6 key flags, vel_forward, vel_right, vel_up (units/tic)
VITALS_SCALE = np.array([100, 100, 7, 50, 200, 50, 50, 300,
                         1, 1, 1, 1, 1, 1, 16, 16, 16], dtype=np.float32)

OBS_SHAPES: dict[str, tuple[tuple[int, ...], str]] = {
    "rays_dist": ((NUM_RAYS,), "float32"),
    "rays_type": ((NUM_RAYS,), "int64"),
    "ent_feat": ((MAX_ENTITIES, N_ENT_FEATURES), "float32"),
    "ent_type": ((MAX_ENTITIES,), "int64"),
    "ent_mask": ((MAX_ENTITIES,), "float32"),
    "vitals": ((N_VITALS,), "float32"),
    "prev_action": ((N_HEADS,), "int64"),
    "screen": ((3, 30, 40), "uint8"),
}
SPEC_VERSION = "official-2"
SCREEN_POOL = 4  # 120x160 -> 30x40


def screen_from_rgb(rgb) -> np.ndarray:
    """Official rgb (120,160,3) uint8 -> (3,30,40) uint8, mean over 4x4 blocks (rounded)."""
    a = np.asarray(rgb, dtype=np.float32)
    h, w = a.shape[0] // SCREEN_POOL, a.shape[1] // SCREEN_POOL
    a = a[: h * SCREEN_POOL, : w * SCREEN_POOL].reshape(h, SCREEN_POOL, w, SCREEN_POOL, 3).mean(axis=(1, 3))
    return np.ascontiguousarray(np.clip(np.rint(a), 0, 255).astype(np.uint8).transpose(2, 0, 1))


def obs_from_official(obs: dict, prev_action=None) -> dict[str, np.ndarray]:
    """Official observation dict (+ previous executed head action) -> model arrays."""
    rays, ents = obs["rays"], obs["visible_entities"]
    pa = np.zeros(N_HEADS, np.int64) if prev_action is None else np.asarray(prev_action, np.int64).reshape(N_HEADS)
    feat = np.asarray(ents["features"], np.float32)
    feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
    vit = np.nan_to_num(np.asarray(obs["vitals"], np.float32), nan=0.0, posinf=0.0, neginf=0.0) / VITALS_SCALE
    return {
        "rays_dist": np.asarray(rays["distance"], np.float32),
        "rays_type": np.asarray(rays["hit_type"], np.int64),
        "ent_feat": feat,
        "ent_type": np.asarray(ents["entity_type"], np.int64),
        "ent_mask": np.asarray(ents["mask"], np.float32),
        "vitals": np.clip(vit, -10.0, 10.0).astype(np.float32),
        "prev_action": pa,
        "screen": screen_from_rgb(obs["rgb"]),
    }
