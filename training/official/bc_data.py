"""Behaviour-cloning data for the official spec (format: official/BC_FORMAT.md).

`validate_episode(arrays)` is the executable form of BC_FORMAT.md (writers call it before
saving). `load_datasets(dirs, need_screen, max_bytes)` reads and validates datasets under ONE
RAM cap (screens kept only for screen models; official-1 data, which has no screen, is refused
for them); `BCSampler` draws seeded sequence batches and computes the imitation loss (sum over
heads of the cross-entropy against the teacher label, plus optional sub-goal head CE on
`goal_mode`). Training only.
"""
from __future__ import annotations

import json
import os
from collections.abc import Callable
from typing import Any

import numpy as np

from . import spec as S

INDEX_NAME = "index.jsonl"
META_NAME = "meta.json"
INDEX_FIELDS = ("file", "map_id", "stage", "length", "success", "seed", "noise")
LABEL_KEY, EXECUTED_KEY, GOAL_KEY = "action", "executed_action", "goal_mode"
N_GOAL_MODES = 7   # configs/goal_modes.py
SCREEN_KEY = "screen"
# official-1 = official-2 without the "screen" key (e.g. data/teacher/off_v1_*): usable only
# by models with use_screen False.
SPEC_VERSIONS_WITHOUT_SCREEN: tuple[str, ...] = ("official-1",)
ACCEPTED_SPEC_VERSIONS: tuple[str, ...] = (S.SPEC_VERSION,) + SPEC_VERSIONS_WITHOUT_SCREEN
# In-RAM compaction after validation: the small-integer arrays (head indices, ray / entity
# types, goal_mode -1..6) are kept as int8 and widened to torch.long when batches are built.
COMPACT_INT_DTYPE = np.int8


class BCFormatError(ValueError):
    pass


def validate_episode(a: dict[str, np.ndarray], where: str = "episode", require_screen: bool = True) -> int:
    """Raise BCFormatError unless `a` follows BC_FORMAT.md; returns T. `require_screen` False
    accepts episodes without the "screen" key (official-1); a present screen is always checked."""
    if LABEL_KEY not in a:
        raise BCFormatError(f"{where}: missing {LABEL_KEY!r}")
    t = int(np.asarray(a[LABEL_KEY]).shape[0])
    if t < 1:
        raise BCFormatError(f"{where}: empty episode")
    for k, (shape, dt) in S.OBS_SHAPES.items():
        if k not in a:
            if k == SCREEN_KEY and not require_screen:
                continue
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


def step_bytes(keep_screen: bool) -> int:
    """RAM per loaded step after compaction (observation keys + label + goal_mode)."""
    small = np.dtype(COMPACT_INT_DTYPE).itemsize
    n = 0
    for k, (shape, dt) in S.OBS_SHAPES.items():
        if k == SCREEN_KEY and not keep_screen:
            continue
        n += int(np.prod(shape)) * (small if dt == "int64" else np.dtype(dt).itemsize)
    return n + S.N_HEADS * small + small


def _read_dir(data_dir: str, refuse_non_train: bool, need_screen: bool) -> list[dict]:
    meta_p = os.path.join(data_dir, META_NAME)
    if not os.path.exists(meta_p):
        raise BCFormatError(f"{data_dir}: no {META_NAME}")
    with open(meta_p, encoding="utf-8") as f:
        meta = json.load(f)
    ver = meta.get("spec_version")
    if ver not in ACCEPTED_SPEC_VERSIONS:
        raise BCFormatError(f"{data_dir}: spec_version {ver!r} not in {ACCEPTED_SPEC_VERSIONS}")
    if need_screen and ver in SPEC_VERSIONS_WITHOUT_SCREEN:
        raise BCFormatError(
            f"{data_dir}: spec_version {ver!r} has no 'screen' observation, but the model reads the screen "
            f"(use_screen True). Re-collect this dataset with spec {S.SPEC_VERSION!r} (teachers.collect_official), "
            f"or use it only for a use_screen False model.")
    with open(os.path.join(data_dir, INDEX_NAME), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    for r in rows:
        missing = [k for k in INDEX_FIELDS if k not in r]
        if missing:
            raise BCFormatError(f"{data_dir}: index row lacks {missing}")
    if refuse_non_train:
        from maps.loader import load_splits
        splits = load_splits()
        for r in rows:
            split, _ = splits.by_id(r["map_id"])
            if split != "train":
                raise BCFormatError(f"{data_dir}: episode {r['file']} is on a {split} map ({r['map_id']})")
    return rows


def _compact(a: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Drop executed_action (only validation reads it) and narrow the int64 arrays to int8."""
    return {k: (v.astype(COMPACT_INT_DTYPE) if v.dtype == np.int64 else v)
            for k, v in a.items() if k != EXECUTED_KEY}


def load_datasets(data_dirs: list[str], refuse_non_train: bool = True, need_screen: bool = False,
                  max_bytes: int | None = None, seed: int = 0,
                  log: Callable[[str], None] | None = None) -> list[dict[str, Any]]:
    """Read and validate several datasets under ONE global RAM cap.

    need_screen True (the model reads the screen): official-1 datasets are refused and screens
      are kept. False: the screen key is never read (official-1 and official-2 both accepted).
    max_bytes: when the estimated in-RAM size (index `length` x step_bytes) of all episodes is
      above it, a seeded shuffle of all index rows picks whole episodes up to the cap. The
      subset is chosen BEFORE any npz is opened, so peak RAM stays near the cap."""
    dirs = [d for d in data_dirs if d]
    if not dirs:
        raise BCFormatError("no BC dataset given")
    all_rows: list[tuple[str, dict]] = []
    for d in dirs:
        all_rows += [(d, r) for r in _read_dir(d, refuse_non_train, need_screen)]
    if not all_rows:
        raise BCFormatError(f"{dirs}: no episodes")
    per = step_bytes(need_screen)
    total = sum(int(r["length"]) * per for _, r in all_rows)
    chosen = all_rows
    if max_bytes is not None and total > max_bytes:
        chosen, used = [], 0
        for i in np.random.default_rng(seed).permutation(len(all_rows)):
            b = int(all_rows[i][1]["length"]) * per
            if used + b <= max_bytes:
                chosen.append(all_rows[i])
                used += b
        if not chosen:
            raise BCFormatError(f"BC RAM cap {max_bytes / 2**30:.3f} GiB: no episode fits")
    keys = [k for k in S.OBS_SHAPES if need_screen or k != SCREEN_KEY] + [LABEL_KEY, EXECUTED_KEY]
    eps = []
    for d, r in chosen:
        with np.load(os.path.join(d, r["file"])) as z:
            a = {k: z[k] for k in keys if k in z.files}
            if GOAL_KEY in z.files:
                a[GOAL_KEY] = z[GOAL_KEY]
        validate_episode(a, f"{d}/{r['file']}", require_screen=need_screen)
        a = _compact(a)
        a["_row"] = r
        eps.append(a)
    if log is not None:
        kept = sum(int(r["length"]) for _, r in chosen)
        cap = "" if max_bytes is None else f", cap {max_bytes / 2**30:.2f} GiB"
        log(f"bc data: kept {len(chosen)}/{len(all_rows)} episodes, {kept} steps, about {kept * per / 2**30:.2f} "
            f"of {total / 2**30:.2f} GiB (screen {'kept' if need_screen else 'not loaded'}{cap})")
    return eps


def load_dataset(data_dir: str, refuse_non_train: bool = True, need_screen: bool = False,
                 max_bytes: int | None = None, seed: int = 0) -> list[dict[str, Any]]:
    """One dataset (see load_datasets)."""
    return load_datasets([data_dir], refuse_non_train, need_screen, max_bytes, seed)


def episode_obs_keys(episodes: list[dict]) -> tuple[str, ...]:
    """Spec observation keys present in EVERY episode (screen is absent for official-1 data)."""
    return tuple(k for k in S.OBS_SHAPES if all(k in e for e in episodes))


def check_model_keys(model: Any, keys: tuple[str, ...]) -> None:
    """Refuse BC episodes that lack an observation key the model reads."""
    from .obs_tensors import obs_keys_for
    missing = [k for k in obs_keys_for(model.cfg) if k not in keys]
    if missing:
        raise BCFormatError(f"the model reads {missing} but the BC episodes lack it (official-1 data, or loaded "
                            f"with need_screen=False, for a use_screen model)")


class BCSampler:
    """Imitation batches of `batch_seqs` sequences x `seq_len` loss steps. Modes:
      window (default): random windows; the `burn_in` steps BEFORE each window run under
        no_grad from a zero state only to warm the GRU (episode_start=1 where the episode
        really begins inside the burn-in, else at the first burn-in step); the loss is on
        the `seq_len` steps after it.
      stream: `batch_seqs` slots walk whole episodes in a seeded order, `seq_len` steps
        per batch, the GRU state carried between batches (detached); episode_start=1
        only at true episode starts (a new episode may begin mid-chunk).
    Padding steps (window mode, short episodes) are excluded from the loss.
    Batches carry only the observation keys every episode has (`self.keys`); screen stays uint8."""

    MODES = ("window", "stream")

    def __init__(self, episodes: list[dict], seq_len: int, batch_seqs: int, seed: int, device: Any,
                 burn_in: int = 0, mode: str = "window") -> None:
        if not episodes:
            raise ValueError("BCSampler needs episodes")
        if mode not in self.MODES or burn_in < 0:
            raise ValueError(f"mode must be one of {self.MODES} and burn_in >= 0")
        self.eps, self.L, self.K, self.device = episodes, int(seq_len), int(batch_seqs), device
        self.burn, self.mode = int(burn_in), mode
        self.rng = np.random.default_rng(seed)
        self.keys = episode_obs_keys(episodes)
        self._checked = False
        self._slot_ep = [-1] * self.K
        self._slot_pos = [0] * self.K
        self._h = None

    def _empty(self, n: int) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        K = self.K
        obs = {k: np.zeros((n, K) + tuple(S.OBS_SHAPES[k][0]), np.dtype(S.OBS_SHAPES[k][1])) for k in self.keys}
        return (obs, np.zeros((n, K, S.N_HEADS), np.int64), np.full((n, K), -1, np.int64),
                np.zeros((n, K), bool), np.zeros((n, K), np.float32))

    def batch(self) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Window mode: arrays of length burn_in + seq_len (valid only on the last seq_len)."""
        B, L = self.burn, self.L
        obs, lab, goal, valid, start = self._empty(B + L)
        for j in range(self.K):
            e = self.eps[int(self.rng.integers(len(self.eps)))]
            t = len(e[LABEL_KEY])
            s_loss = int(self.rng.integers(max(t - L, 0) + 1))
            b0 = max(0, s_loss - B)
            off = B - (s_loss - b0)              # left padding before the first real step
            n = min(B + L - off, t - b0)
            for k in obs:
                obs[k][off:off + n, j] = e[k][b0:b0 + n]
                obs[k][:off, j] = e[k][b0]
                obs[k][off + n:, j] = e[k][b0 + n - 1]
            lab[off:off + n, j] = e[LABEL_KEY][b0:b0 + n]
            if GOAL_KEY in e:
                goal[off:off + n, j] = e[GOAL_KEY][b0:b0 + n]
            valid[off:off + n, j] = True
            valid[:B, j] = False
            start[off, j] = 1.0
        return obs, lab, goal, valid, start

    def stream_batch(self) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        obs, lab, goal, valid, start = self._empty(self.L)
        for j in range(self.K):
            for i in range(self.L):
                if self._slot_ep[j] < 0 or self._slot_pos[j] >= len(self.eps[self._slot_ep[j]][LABEL_KEY]):
                    self._slot_ep[j] = int(self.rng.integers(len(self.eps)))
                    self._slot_pos[j] = 0
                e, p = self.eps[self._slot_ep[j]], self._slot_pos[j]
                for k in obs:
                    obs[k][i, j] = e[k][p]
                lab[i, j] = e[LABEL_KEY][p]
                if GOAL_KEY in e:
                    goal[i, j] = e[GOAL_KEY][p]
                valid[i, j] = True
                start[i, j] = 1.0 if p == 0 else 0.0
                self._slot_pos[j] += 1
        return obs, lab, goal, valid, start

    def loss(self, model: Any, goal_coef: float = 0.0) -> tuple[Any, dict[str, float]]:
        import torch
        import torch.nn.functional as F
        from .obs_tensors import obs_to_tensors
        dev = self.device
        if not self._checked:
            check_model_keys(model, self.keys)
            self._checked = True
        if self.mode == "stream":
            obs, lab, goal, valid, start = self.stream_batch()
            h0 = self._h if self._h is not None else model.initial_state(self.K, dev)
            out, h = model.forward_sequence(obs_to_tensors(obs, dev), h0, torch.as_tensor(start, device=dev))
            self._h = h.detach()
        else:
            obs, lab, goal, valid, start = self.batch()
            B = self.burn
            o = obs_to_tensors(obs, dev)
            st = torch.as_tensor(start, device=dev)
            h0 = model.initial_state(self.K, dev)
            if B:
                with torch.no_grad():
                    _, h0 = model.forward_sequence({k: v[:B] for k, v in o.items()}, h0, st[:B])
            out, _ = model.forward_sequence({k: v[B:] for k, v in o.items()}, h0, st[B:])
            lab, goal, valid = lab[B:], goal[B:], valid[B:]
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


def episode_loss(model: Any, episodes: list[dict], device: Any = "cpu", max_episodes: int | None = None) -> float:
    """Mean per-step summed head CE over WHOLE episodes, each from a zero state with
    episode_start=1 at t=0: the deployment condition, so every BC mode is compared on it."""
    import torch
    import torch.nn.functional as F
    from .obs_tensors import obs_to_tensors
    if not episodes:
        return float("nan")
    keys = episode_obs_keys(episodes)
    check_model_keys(model, keys)
    tot, n = 0.0, 0
    with torch.no_grad():
        for e in episodes[:max_episodes]:
            t = len(e[LABEL_KEY])
            o = obs_to_tensors({k: e[k][:, None] for k in keys}, device)
            st = torch.zeros(t, 1, device=device)
            st[0] = 1.0
            out, _ = model.forward_sequence(o, model.initial_state(1, device), st)
            lab = torch.as_tensor(e[LABEL_KEY], device=device).long()
            ce = sum(F.cross_entropy(lg.reshape(t, -1), lab[:, h], reduction="sum") for h, lg in enumerate(out.logits))
            tot += float(ce)
            n += t
    return tot / max(n, 1)
