"""Behaviour-cloning data for the official spec (format: official/BC_FORMAT.md).

`validate_episode(arrays)` is the executable form of BC_FORMAT.md (writers call it before
saving). `load_dataset(dir)` reads and validates a dataset; `BCSampler` draws seeded
sequence batches and computes the imitation loss (sum over heads of the cross-entropy
against the teacher label, plus optional sub-goal head CE on `goal_mode`). Training only.
"""
from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

from . import spec as S

INDEX_NAME = "index.jsonl"
META_NAME = "meta.json"
INDEX_FIELDS = ("file", "map_id", "stage", "length", "success", "seed", "noise")
LABEL_KEY, EXECUTED_KEY, GOAL_KEY = "action", "executed_action", "goal_mode"
N_GOAL_MODES = 7   # configs/goal_modes.py


class BCFormatError(ValueError):
    pass


def validate_episode(a: dict[str, np.ndarray], where: str = "episode") -> int:
    """Raise BCFormatError unless `a` follows BC_FORMAT.md; returns T."""
    if LABEL_KEY not in a:
        raise BCFormatError(f"{where}: missing {LABEL_KEY!r}")
    t = int(np.asarray(a[LABEL_KEY]).shape[0])
    if t < 1:
        raise BCFormatError(f"{where}: empty episode")
    for k, (shape, dt) in S.OBS_SHAPES.items():
        if k not in a:
            raise BCFormatError(f"{where}: missing observation key {k!r}")
        x = np.asarray(a[k])
        if x.shape != (t,) + tuple(shape) or x.dtype != np.dtype(dt):
            raise BCFormatError(f"{where}: {k} is {x.shape} {x.dtype}, expected {(t,) + tuple(shape)} {dt}")
        if x.dtype.kind == "f" and not np.all(np.isfinite(x)):
            raise BCFormatError(f"{where}: {k} has NaN/inf")
    sizes = np.array(S.HEAD_SIZES)
    for k in (LABEL_KEY, EXECUTED_KEY):
        if k not in a:
            raise BCFormatError(f"{where}: missing {k!r}")
        x = np.asarray(a[k])
        if x.shape != (t, S.N_HEADS) or x.dtype != np.int64:
            raise BCFormatError(f"{where}: {k} is {x.shape} {x.dtype}, expected ({t}, {S.N_HEADS}) int64")
        if x.min() < 0 or np.any(x >= sizes):
            raise BCFormatError(f"{where}: {k} has a head value outside {S.HEAD_SIZES}")
    pa, ex = np.asarray(a["prev_action"]), np.asarray(a[EXECUTED_KEY])
    if np.any(pa[0] != 0) or (t > 1 and np.any(pa[1:] != ex[:-1])):
        raise BCFormatError(f"{where}: prev_action must be zeros at t=0 and executed_action[t-1] after")
    if GOAL_KEY in a:
        g = np.asarray(a[GOAL_KEY])
        if g.shape != (t,) or g.dtype.kind not in "iu" or (g.size and int(g.max()) >= N_GOAL_MODES):
            raise BCFormatError(f"{where}: goal_mode must be ({t},) int with values < {N_GOAL_MODES} (-1 = none)")
    return t


def load_dataset(data_dir: str, refuse_non_train: bool = True) -> list[dict[str, Any]]:
    meta_p = os.path.join(data_dir, META_NAME)
    if not os.path.exists(meta_p):
        raise BCFormatError(f"{data_dir}: no {META_NAME}")
    with open(meta_p, encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("spec_version") != S.SPEC_VERSION:
        raise BCFormatError(f"{data_dir}: spec_version {meta.get('spec_version')!r} != {S.SPEC_VERSION!r}")
    rows = []
    with open(os.path.join(data_dir, INDEX_NAME), encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    if refuse_non_train:
        from maps.loader import load_splits
        splits = load_splits()
        for r in rows:
            split, _ = splits.by_id(r["map_id"])
            if split != "train":
                raise BCFormatError(f"{data_dir}: episode {r['file']} is on a {split} map ({r['map_id']})")
    eps = []
    for r in rows:
        missing = [k for k in INDEX_FIELDS if k not in r]
        if missing:
            raise BCFormatError(f"{data_dir}: index row lacks {missing}")
        with np.load(os.path.join(data_dir, r["file"])) as z:
            a = {k: z[k] for k in z.files}
        validate_episode(a, f"{data_dir}/{r['file']}")
        a["_row"] = r
        eps.append(a)
    if not eps:
        raise BCFormatError(f"{data_dir}: no episodes")
    return eps


class BCSampler:
    """Random windows of `seq_len` steps from `batch_seqs` episodes, from a zero state with
    episode_start=1 at the window start (burn-in free; short windows, like train/bc_aux.py)."""

    def __init__(self, episodes: list[dict], seq_len: int, batch_seqs: int, seed: int, device: Any) -> None:
        if not episodes:
            raise ValueError("BCSampler needs episodes")
        self.eps, self.L, self.K, self.device = episodes, int(seq_len), int(batch_seqs), device
        self.rng = np.random.default_rng(seed)

    def batch(self) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        L, K = self.L, self.K
        obs = {k: np.zeros((L, K) + tuple(s), np.dtype(dt)) for k, (s, dt) in S.OBS_SHAPES.items()}
        lab = np.zeros((L, K, S.N_HEADS), np.int64)
        goal = np.full((L, K), -1, np.int64)
        valid = np.zeros((L, K), bool)
        start = np.zeros((L, K), np.float32)
        start[0] = 1.0
        for j in range(K):
            e = self.eps[int(self.rng.integers(len(self.eps)))]
            t = len(e[LABEL_KEY])
            s0 = int(self.rng.integers(max(t - L, 0) + 1))
            n = min(L, t - s0)
            for k in obs:
                obs[k][:n, j] = e[k][s0:s0 + n]
                obs[k][n:, j] = e[k][s0 + n - 1]
            lab[:n, j] = e[LABEL_KEY][s0:s0 + n]
            if GOAL_KEY in e:
                goal[:n, j] = e[GOAL_KEY][s0:s0 + n]
            valid[:n, j] = True
        return obs, lab, goal, valid, start

    def loss(self, model: Any, goal_coef: float = 0.0) -> tuple[Any, dict[str, float]]:
        import torch
        import torch.nn.functional as F
        from agent.official_model import to_tensors
        obs, lab, goal, valid, start = self.batch()
        dev = self.device
        o = to_tensors(obs, dev)
        out, _ = model.forward_sequence(o, model.initial_state(self.K, dev), torch.as_tensor(start, device=dev))
        lab_t = torch.as_tensor(lab, device=dev)
        v = torch.as_tensor(valid, device=dev).float()
        ce = sum(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), lab_t[..., h].reshape(-1), reduction="none")
                 for h, lg in enumerate(out.logits)).reshape(v.shape)
        loss = (ce * v).sum() / v.sum().clamp_min(1.0)
        stats = {"bc_loss": float(loss.detach())}
        if goal_coef > 0 and out.goal_logits is not None:
            g = torch.as_tensor(goal, device=dev)
            gm = (g >= 0).float() * v
            gce = F.cross_entropy(out.goal_logits.reshape(-1, out.goal_logits.shape[-1]), g.clamp_min(0).reshape(-1),
                                  reduction="none").reshape(v.shape)
            gl = (gce * gm).sum() / gm.sum().clamp_min(1.0)
            loss = loss + goal_coef * gl
            stats["bc_goal_loss"] = float(gl.detach())
        return loss, stats
