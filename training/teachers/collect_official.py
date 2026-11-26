"""Teacher gate and dataset collection through the OFFICIAL doom_env (TRAINING ONLY).

    python -m teachers.collect_official --teacher route|explore --stages S2 S3
        [--maps-per-stage N] [--episodes-per-map E] [--episode-ticks 4200]
        [--noise 0.1 --burst-max 3 --clean-every 2] [--workers 2] [--seed 0]
        [--out DIR] [--no-save] [--keep-failures] [--batches 2 3]

Maps: the generated TRAIN maps (maps/train/<id>.wad + .json, MAP01, train split only:
the ids come from maps/splits.json through maps.loader.resolve, which refuses val and
held-out maps). Each episode builds `doom_env.make_env(wad, "MAP01", episode_ticks=...)`
(skill 3, frame skip 4, vanilla rules) and closes it after the episode.

Noise: as teachers/collect.py (bursts of 1..B uniformly random EXECUTED actions with attack
and next_weapon 0; the label stays the teacher's).

Episode file `ep_<6 digits>.npz` (np.savez_compressed): the spec observation arrays of
official/spec.py (`rays_dist`, `rays_type`, `ent_feat`, `ent_type`, `ent_mask`, `vitals`,
`prev_action`; obs[t] is what label[t] was chosen from; prev_action = executed[t-1]),
`action` int64 (T, 6) teacher label in spec heads, `executed_action` int64 (T, 6),
`goal_mode` int64 (T,), `label_combat` bool (T,), `label_unstick` bool (T,),
`reward` float32 (T,) the env's default reward, `done` bool (T,) true on the last step.
`index.jsonl`: one row per saved episode; `summary.json`: per-stage results.

DAgger (`--student CKPT [--beta B] [--stall-tics 600] [--max-seconds S] [--max-gib G]`,
route teacher only): the student checkpoint (official.evaluate.load_policy, CPU, one torch
thread, sampled at T=1 through FactorizedCategorical, the decode path of official/evaluate.py)
acts every decision; with probability B the teacher's label is executed instead. The route
teacher runs with ControllerConfig.student_driven and labels EVERY state from the current
privileged pose (its anchors are distance fields over the whole grid; `_recover` re-targets
when off-field). Same file format, `action` = teacher label, `executed_action` = what ran,
plus `teacher_executed` bool (T,) (the beta draw). Every episode is saved (failures too).
An episode stops early after `stall_tics` without route progress (a new best distance on the
current anchor's field, a later anchor, a key or a kill); it is saved with `stalled` true.
Jobs are interleaved across stages, so a time / size stop leaves every stage represented.
meta.json gains "dagger": true, "student", "student_sha256", "beta".
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import queue
import random
import sys
import time
from dataclasses import asdict, dataclass

import numpy as np
import psutil

from teachers.goal_modes import N_GOAL_MODES

MAX_WORKERS = 4
MIN_AVAILABLE_GIB = 2.5
WAIT_MEMORY_S = 5.0
MAX_WAIT_MEMORY_S = 600.0
MAP_LUMP = "MAP01"

def _obs_keys() -> tuple[str, ...]:
    """Every observation key of the spec (official-2 adds "screen"), so the files never miss one."""
    from official import spec
    return tuple(spec.OBS_SHAPES)


OBS_KEYS = _obs_keys()


@dataclass(frozen=True)
class OffJob:
    episode: int
    map_id: str
    stage: str
    seed: int
    noise: float


@dataclass(frozen=True)
class OffConfig:
    teacher: str
    stages: tuple[str, ...]
    maps_per_stage: int = 0            # 0 = every train map of the stage
    episodes_per_map: int = 1
    episode_ticks: int = 4200
    noise: float = 0.0
    burst_max: int = 3
    clean_every: int = 0
    workers: int = 1
    seed: int = 0
    out: str | None = None
    save: bool = True
    keep_failures: bool = False
    batches: tuple[int, ...] = ()      # restrict to these generator batches (() = all)
    map_ids: tuple[str, ...] = ()
    stage_maps: tuple[tuple[str, int], ...] = ()   # per-stage map cap, overrides maps_per_stage
    stage_episodes: tuple[tuple[str, int], ...] = ()   # per-stage episodes per map, overrides episodes_per_map
    stage_exit_kind: tuple[tuple[str, str], ...] = ()  # keep only maps of this exit_kind for the stage
    # DAgger (student None = teacher-driven collection, unchanged)
    student: str | None = None         # student checkpoint; it acts, the teacher labels
    beta: float = 0.0                  # per-decision probability the teacher's label is executed
    stall_tics: int = 600              # stop a DAgger episode after this long without route progress
    max_seconds: float = 0.0           # 0 = no limit: workers take no new job after this
    max_gib: float = 0.0               # 0 = no limit: workers take no new job once out/ is this big


def train_maps(stages: tuple[str, ...], batches: tuple[int, ...] = (),
               exit_kind: dict[str, str] | None = None) -> list[tuple[str, str]]:
    """(map id, stage) of the train split, sorted; exit_kind: stage -> required exit_kind."""
    out = []
    for _, e in _splits().entries("train"):
        mid = e["id"]
        st = mid.split("-")[0]
        if st not in stages:
            continue
        if exit_kind and st in exit_kind and e.get("exit_kind") != exit_kind[st]:
            continue
        if batches:
            rec = _record(mid)
            if (rec.get("batch") or 1) not in batches:      # batch 1 records carry no batch
                continue
        out.append((mid, st))
    return sorted(out)


_SPLITS = None
_WADS: dict[str, str] = {}
_EXIT_KIND: dict[str, str] = {}


def exit_kind_of(map_id: str) -> str:
    """exit_kind ("switch" / "pad") from maps/splits.json, "?" when absent."""
    if not _EXIT_KIND:
        for _, e in _splits().entries("train"):
            _EXIT_KIND[e["id"]] = e.get("exit_kind") or "?"
    return _EXIT_KIND.get(map_id, "?")


def _splits():
    global _SPLITS
    if _SPLITS is None:
        from maps.loader import load_splits
        _SPLITS = load_splits()
    return _SPLITS


def train_wad(map_id: str) -> str:
    """Absolute WAD path through maps.loader.resolve (train mode: refuses val / held-out)."""
    if map_id not in _WADS:
        from maps.loader import resolve
        _WADS[map_id] = resolve(map_id, "train", _splits())
    return _WADS[map_id]


def _record(map_id: str) -> dict:
    with open(os.path.splitext(train_wad(map_id))[0] + ".json", encoding="utf-8") as f:
        return json.load(f)


def make_jobs(cfg: OffConfig) -> list[OffJob]:
    maps = [m for m in train_maps(cfg.stages, cfg.batches, dict(cfg.stage_exit_kind))
            if not cfg.map_ids or m[0] in cfg.map_ids]
    caps = dict(cfg.stage_maps)
    if cfg.maps_per_stage or caps:
        rng = random.Random(cfg.seed)
        sel = []
        for st in cfg.stages:
            ms = [m for m in maps if m[1] == st]
            rng.shuffle(ms)
            n = caps.get(st, cfg.maps_per_stage) or len(ms)
            sel += sorted(ms[:n])
        maps = sel
    if cfg.student:
        maps = interleave_stages(maps, cfg.stages)
    jobs, n = [], 0
    eps_of = dict(cfg.stage_episodes)
    for e in range(max([cfg.episodes_per_map, *eps_of.values()])):
        for mid, st in maps:
            if e >= eps_of.get(st, cfg.episodes_per_map):
                continue
            clean = cfg.clean_every > 0 and e % cfg.clean_every == 0
            jobs.append(OffJob(n, mid, st, cfg.seed * 1_000_003 + n, 0.0 if clean else cfg.noise))
            n += 1
    return jobs


def run_episode(job: OffJob, cfg: OffConfig, static_cache: dict) -> tuple[dict, dict]:
    from doom_env import make_env
    from official import spec
    from teachers.official_drive import OfficialExploreTeacher, OfficialRouteTeacher, teacher_info
    wad = train_wad(job.map_id)
    if job.map_id not in static_cache:
        static_cache.clear()
        if cfg.teacher == "explore":
            from teachers.explore import load_explore_map
            static_cache[job.map_id] = load_explore_map(wad, MAP_LUMP, map_id=job.map_id)
        else:
            from teachers.navigator import load_route
            static_cache[job.map_id] = load_route(wad, map_name=MAP_LUMP, map_id=job.map_id)
    static = static_cache[job.map_id]
    ctrl = (OfficialExploreTeacher(seed=job.seed) if cfg.teacher == "explore"
            else OfficialRouteTeacher(seed=job.seed))
    rng = np.random.default_rng(job.seed)
    env = make_env(wad, MAP_LUMP, episode_ticks=cfg.episode_ticks, render_buffers="screen" in OBS_KEYS)
    try:
        obs, info = env.reset(seed=job.seed % (2 ** 31))
        ctrl.reset(static)
        bufs = {k: [] for k in OBS_KEYS}
        labels, executed, modes, combat, unstick, rewards = [], [], [], [], [], []
        prev = np.zeros(spec.N_HEADS, np.int64)
        burst = noisy = 0
        term = trunc = False
        tinfo = teacher_info(env, obs)
        seen_mon: set[int] = set()
        while True:
            lab = ctrl.act(obs, tinfo)
            if burst == 0 and job.noise > 0 and rng.random() < job.noise:
                burst = int(rng.integers(1, cfg.burst_max + 1))
            if burst > 0:
                ex = np.array([rng.integers(n) for n in spec.HEAD_SIZES], np.int64)
                ex[3] = 0
                ex[5] = 0
                burst -= 1
                noisy += 1
            else:
                ex = lab.copy()
            arr = spec.obs_from_official(obs, prev)
            for k in OBS_KEYS:
                bufs[k].append(arr[k])
            labels.append(lab)
            executed.append(ex)
            modes.append(int(ctrl.goal_mode))
            combat.append(ctrl.label_source == "combat")
            unstick.append(ctrl.label_source == "unstick")
            seen_mon.update(m.id for m in tinfo["monsters"])
            obs, r, term, trunc, info = env.step(spec.heads_to_buttons(ex))
            rewards.append(float(r))
            ctrl.observe_executed(ex)
            prev = ex
            if term or trunc:
                break
            tinfo = teacher_info(env, obs)
        ps = env.privileged_state()
    finally:
        env.close()
    T = len(labels)
    arrays = {k: np.stack(v).astype(spec.OBS_SHAPES[k][1], copy=False) for k, v in bufs.items()}
    arrays["action"] = np.stack(labels).astype(np.int64)
    arrays["executed_action"] = np.stack(executed).astype(np.int64)
    arrays["goal_mode"] = np.asarray(modes, np.int64)
    arrays["label_combat"] = np.asarray(combat, bool)
    arrays["label_unstick"] = np.asarray(unstick, bool)
    arrays["reward"] = np.asarray(rewards, np.float32)
    done = np.zeros(T, bool)
    done[-1] = True
    arrays["done"] = done
    lab = arrays["action"]
    summ = {"episode": job.episode, "map_id": job.map_id, "stage": job.stage,
            "exit_kind": exit_kind_of(job.map_id), "seed": job.seed,
            "noise": job.noise, "teacher": cfg.teacher, "length": T, "tic": T * 4,
            "success": bool(ps["exit_reached"]), "dead": bool(ps["dead"]),
            "timeout": bool(ps["timeout"]) and not ps["exit_reached"], "noisy_decisions": noisy,
            "kills": int(ps["kills"]), "damage_taken": float(ps["damage_taken"]),
            "health": float(ps["health"]), "monsters_seen": len(seen_mon),
            "keys": int(np.sum(ps["keys"])),
            "use_labels": int(lab[:, 4].sum()), "attack_labels": int(lab[:, 3].sum()),
            "weapon_labels": int(lab[:, 5].sum()), "combat_decisions": int(sum(combat)),
            "unstick_labels": int(sum(unstick)), "anchor_reached": int(ctrl.k),
            "anchors": len(ctrl.route.anchors),
            "anchor_kind": ctrl.route.anchors[min(ctrl.k, len(ctrl.route.anchors) - 1)].kind,
            "final_pos": [round(float(ps["x"])), round(float(ps["y"]))],
            "goal_mode_counts": [int(v) for v in np.bincount(arrays["goal_mode"], minlength=N_GOAL_MODES)]}
    if not summ["success"]:
        summ["events"] = ctrl.events[-25:]
    return arrays, summ


def interleave_stages(maps: list[tuple[str, str]], stages: tuple[str, ...]) -> list[tuple[str, str]]:
    """Spread each stage's maps evenly over the job order (position i/n within its stage),
    so a run cut short by time or size still covers every stage in proportion."""
    keyed = []
    for si, st in enumerate(stages):
        ms = [m for m in maps if m[1] == st]
        keyed += [((i + 0.5) / len(ms), si, m) for i, m in enumerate(ms)]
    return [m for _, _, m in sorted(keyed)]


class StudentActor:
    """The DAgger student: an OfficialPolicy sampled at T=1 exactly as official/evaluate.py
    does (fresh hidden state and start flag 1 on an episode's first step, then 0)."""

    def __init__(self, policy, device: str = "cpu") -> None:
        self.policy, self.device = policy, device
        self.h = None
        self.start = None
        self.gen = None

    @classmethod
    def from_checkpoint(cls, path: str, device: str = "cpu") -> "StudentActor":
        from official.evaluate import load_policy
        return cls(load_policy(path, device), device)

    def begin(self, seed: int) -> None:
        import torch
        self.h = self.policy.initial_state(1, self.device)
        self.start = torch.ones(1, device=self.device)
        self.gen = torch.Generator().manual_seed(int(seed))

    def act(self, arr: dict[str, np.ndarray]) -> np.ndarray:
        """One sampled spec-head action (6,) int64 from the spec arrays of this state."""
        import torch
        from agent.distributions import FactorizedCategorical
        from agent.official_model import to_tensors
        from official import spec
        assert self.h is not None, "call begin(seed) at the start of every episode"
        with torch.no_grad():
            out, self.h = self.policy.step(to_tensors({k: v[None] for k, v in arr.items()}, self.device),
                                           self.h, self.start)
            a = FactorizedCategorical(out.logits).sample(self.gen)[0].cpu().numpy().astype(np.int64)
        self.start = torch.zeros(1, device=self.device)
        assert a.shape == (spec.N_HEADS,), f"student action shape {a.shape}, expected ({spec.N_HEADS},)"
        return a


def choose_executed(student_action: np.ndarray, label: np.ndarray, beta: float,
                    rng: np.random.Generator) -> tuple[np.ndarray, bool]:
    """(executed action, teacher_executed). With probability beta the label runs; beta 0
    draws nothing from rng."""
    if beta > 0.0 and rng.random() < beta:
        return np.asarray(label, np.int64).copy(), True
    return np.asarray(student_action, np.int64).copy(), False


class RouteProgress:
    """Route progress for the DAgger stall stop: a later anchor than ever, a new best cost-to-go
    on the current anchor's field, or more keys / kills. A circling student makes none."""

    def __init__(self) -> None:
        self.best: dict[int, float] = {}
        self.max_k = -1
        self.keys = self.kills = 0

    def update(self, ctrl, x: float, y: float, keys: int, kills: int) -> bool:
        k = int(ctrl.k)
        prog = k > self.max_k or keys > self.keys or kills > self.kills
        self.max_k, self.keys, self.kills = max(self.max_k, k), max(self.keys, keys), max(self.kills, kills)
        anchors = ctrl.route.anchors
        if k < len(anchors) and anchors[k].dist is not None:
            g = ctrl.route.grid
            cc = g.cell_of(x, y)
            if g.inside(*cc):
                d = float(anchors[k].dist[cc])
                if np.isfinite(d) and d < self.best.get(k, math.inf) - 1e-6:
                    self.best[k] = d
                    prog = True
        return prog


def run_dagger_episode(job: OffJob, cfg: OffConfig, static_cache: dict, student: StudentActor
                       ) -> tuple[dict, dict]:
    """One DAgger episode: the student acts, the route teacher labels every state."""
    from dataclasses import replace
    from doom_env import make_env
    from official import spec
    from teachers.navigator import load_route
    from teachers.official_drive import OFFICIAL_CONTROLLER, OfficialRouteTeacher, teacher_info
    if cfg.teacher != "route":
        raise ValueError("DAgger mode uses the route teacher")
    wad = train_wad(job.map_id)
    if job.map_id not in static_cache:
        static_cache.clear()
        static_cache[job.map_id] = load_route(wad, map_name=MAP_LUMP, map_id=job.map_id)
    ctrl = OfficialRouteTeacher(replace(OFFICIAL_CONTROLLER, student_driven=True), seed=job.seed)
    rng = np.random.default_rng(job.seed)
    stall_steps = max(1, cfg.stall_tics // 4)
    env = make_env(wad, MAP_LUMP, episode_ticks=cfg.episode_ticks, render_buffers="screen" in OBS_KEYS)
    try:
        obs, info = env.reset(seed=job.seed % (2 ** 31))
        ctrl.reset(static_cache[job.map_id])
        student.begin(job.seed)
        prog = RouteProgress()
        bufs = {k: [] for k in OBS_KEYS}
        labels, executed, by_teacher, modes, combat, unstick, rewards = [], [], [], [], [], [], []
        prev = np.zeros(spec.N_HEADS, np.int64)
        term = trunc = stalled = False
        since_prog = 0
        tinfo = teacher_info(env, obs)
        seen_mon: set[int] = set()
        while True:
            lab = ctrl.act(obs, tinfo)
            arr = spec.obs_from_official(obs, prev)
            s_act = student.act(arr)
            ex, tex = choose_executed(s_act, lab, cfg.beta, rng)
            for k in OBS_KEYS:
                bufs[k].append(arr[k])
            labels.append(lab)
            executed.append(ex)
            by_teacher.append(tex)
            modes.append(int(ctrl.goal_mode))
            combat.append(ctrl.label_source == "combat")
            unstick.append(ctrl.label_source == "unstick")
            seen_mon.update(m.id for m in tinfo["monsters"])
            obs, r, term, trunc, info = env.step(spec.heads_to_buttons(ex))
            rewards.append(float(r))
            ctrl.observe_executed(ex)
            prev = ex
            if term or trunc:
                break
            tinfo = teacher_info(env, obs)
            if prog.update(ctrl, tinfo["pos_x"], tinfo["pos_y"], sum(tinfo["keys_held"].values()),
                           tinfo["killcount"]):
                since_prog = 0
            else:
                since_prog += 1
                if since_prog >= stall_steps:
                    stalled = True
                    break
        ps = env.privileged_state()
    finally:
        env.close()
    T = len(labels)
    arrays = {k: np.stack(v).astype(spec.OBS_SHAPES[k][1], copy=False) for k, v in bufs.items()}
    arrays["action"] = np.stack(labels).astype(np.int64)
    arrays["executed_action"] = np.stack(executed).astype(np.int64)
    arrays["teacher_executed"] = np.asarray(by_teacher, bool)
    arrays["goal_mode"] = np.asarray(modes, np.int64)
    arrays["label_combat"] = np.asarray(combat, bool)
    arrays["label_unstick"] = np.asarray(unstick, bool)
    arrays["reward"] = np.asarray(rewards, np.float32)
    done = np.zeros(T, bool)
    done[-1] = True
    arrays["done"] = done
    lab, exa = arrays["action"], arrays["executed_action"]
    success = bool(ps["exit_reached"])
    summ = {"episode": job.episode, "map_id": job.map_id, "stage": job.stage,
            "exit_kind": exit_kind_of(job.map_id), "seed": job.seed, "noise": 0.0,
            "teacher": cfg.teacher, "dagger": True, "beta": cfg.beta, "length": T, "tic": T * 4,
            "success": success, "dead": bool(ps["dead"]), "stalled": stalled and not success,
            "timeout": bool(ps["timeout"]) and not success, "noisy_decisions": 0,
            "teacher_executed": int(sum(by_teacher)),
            "agree_all": round(float(np.mean(np.all(lab == exa, axis=1))), 4),
            "agree_per_head": [round(float(v), 4) for v in np.mean(lab == exa, axis=0)],
            "kills": int(ps["kills"]), "damage_taken": float(ps["damage_taken"]),
            "health": float(ps["health"]), "monsters_seen": len(seen_mon),
            "keys": int(np.sum(ps["keys"])),
            "use_labels": int(lab[:, 4].sum()), "attack_labels": int(lab[:, 3].sum()),
            "weapon_labels": int(lab[:, 5].sum()), "combat_decisions": int(sum(combat)),
            "unstick_labels": int(sum(unstick)), "anchor_reached": int(ctrl.k),
            "anchor_max": int(prog.max_k), "anchors": len(ctrl.route.anchors),
            "anchor_kind": ctrl.route.anchors[min(ctrl.k, len(ctrl.route.anchors) - 1)].kind,
            "final_pos": [round(float(ps["x"])), round(float(ps["y"]))],
            "goal_mode_counts": [int(v) for v in np.bincount(arrays["goal_mode"], minlength=N_GOAL_MODES)],
            "label_head_counts": [[int(v) for v in np.bincount(lab[:, h], minlength=n)]
                                  for h, n in enumerate(spec.HEAD_SIZES)]}
    if not success:
        summ["events"] = ctrl.events[-25:]
    return arrays, summ


def _dir_bytes(path: str) -> int:
    with os.scandir(path) as it:
        return sum(e.stat().st_size for e in it if e.is_file())


def sha256_of(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _wait_memory(stop, wid: int) -> bool:
    """Block until MIN_AVAILABLE_GIB is free (printing why); False after MAX_WAIT_MEMORY_S."""
    t0 = time.time()
    while (avail := psutil.virtual_memory().available) < MIN_AVAILABLE_GIB * 2 ** 30:
        if stop.is_set() or time.time() - t0 > MAX_WAIT_MEMORY_S:
            print(f"[collect_official] worker {wid}: gave up waiting for memory "
                  f"({avail / 2**30:.2f} GiB < {MIN_AVAILABLE_GIB})", flush=True)
            return False
        print(f"[collect_official] worker {wid}: waiting for memory {avail / 2**30:.2f} GiB "
              f"< {MIN_AVAILABLE_GIB}", flush=True)
        time.sleep(WAIT_MEMORY_S)
    return True


def _worker(wid: int, jobs, cfg: OffConfig, results, stop, deadline: float | None = None) -> None:
    try:
        from train.process_control import lower_tree_priority, set_below_normal
        set_below_normal()
    except Exception:
        lower_tree_priority = None
    cache: dict = {}
    student = None
    try:
        if cfg.student:
            import torch
            torch.set_num_threads(1)
            student = StudentActor.from_checkpoint(cfg.student, "cpu")
        while not stop.is_set():
            if deadline is not None and time.time() > deadline:
                print(f"[collect_official] worker {wid}: --max-seconds reached", flush=True)
                break
            if cfg.max_gib and cfg.out and _dir_bytes(cfg.out) > cfg.max_gib * 2 ** 30:
                print(f"[collect_official] worker {wid}: --max-gib reached", flush=True)
                break
            try:
                job = jobs.get(timeout=2.0)
            except queue.Empty:
                break
            if not _wait_memory(stop, wid):
                break
            try:
                if student is not None:
                    arrays, summ = run_dagger_episode(job, cfg, cache, student)
                else:
                    arrays, summ = run_episode(job, cfg, cache)
            except Exception as e:  # one bad map must not end the run
                results.put(("error", wid, f"{job.map_id}: {type(e).__name__}: {e}"))
                continue
            summ["saved"] = False
            if cfg.save and (summ["success"] or cfg.keep_failures or student is not None):
                from official.bc_data import validate_episode
                validate_episode(arrays, f"{job.map_id} ep {job.episode}")
                fname = f"ep_{job.episode:06d}.npz"
                np.savez_compressed(os.path.join(cfg.out, fname), **arrays)
                summ["file"], summ["saved"] = fname, True
            results.put(("episode", wid, summ))
    finally:
        results.put(("done", wid, None))


def stats(eps: list[dict], caps=(2100, 3150, 4200), key: str = "stage") -> dict:
    out = {}
    for st in sorted({str(e.get(key)) for e in eps}):
        sel = [e for e in eps if str(e.get(key)) == st]
        n = len(sel)
        ok = [e for e in sel if e["success"]]
        out[st] = {"episodes": n, "exit": len(ok), "exit_rate": round(len(ok) / n, 3),
                   "deaths": sum(e["dead"] for e in sel), "timeouts": sum(e["timeout"] for e in sel),
                   "exit_within_cap": {str(c): sum(e["tic"] <= c for e in ok) for c in caps},
                   "mean_tic_exit": round(float(np.mean([e["tic"] for e in ok])), 0) if ok else None,
                   "kills": sum(e["kills"] for e in sel), "decisions": sum(e["length"] for e in sel),
                   "saved": sum(e.get("saved", False) for e in sel),
                   "decisions_saved": sum(e["length"] for e in sel if e.get("saved"))}
    return out


def dagger_stats(eps: list[dict]) -> dict:
    """Per stage: student exit rate, mean length, stalls, deaths, label/executed agreement,
    label share per head value and goal-mode share (DAgger runs only)."""
    from official import spec
    out = {}
    for st in sorted({e["stage"] for e in eps}):
        sel = [e for e in eps if e["stage"] == st]
        n = len(sel)
        dec = sum(e["length"] for e in sel)
        heads = [np.sum([e["label_head_counts"][h] for e in sel], axis=0) for h in range(spec.N_HEADS)]
        gm = np.sum([e["goal_mode_counts"] for e in sel], axis=0)
        out[st] = {"episodes": n, "student_exit": sum(e["success"] for e in sel),
                   "student_exit_rate": round(sum(e["success"] for e in sel) / n, 3),
                   "deaths": sum(e["dead"] for e in sel), "stalled": sum(e["stalled"] for e in sel),
                   "timeouts": sum(e["timeout"] for e in sel),
                   "mean_length": round(dec / n, 1), "decisions": dec,
                   "decisions_saved": sum(e["length"] for e in sel if e.get("saved")),
                   "teacher_executed": sum(e["teacher_executed"] for e in sel),
                   "agree_all": round(float(np.average([e["agree_all"] for e in sel],
                                                       weights=[e["length"] for e in sel])), 4),
                   "label_share": {name: [round(float(v), 3) for v in heads[h] / max(dec, 1)]
                                   for h, (name, _) in enumerate(spec.HEADS)},
                   "goal_mode_share": [round(float(v), 3) for v in gm / max(dec, 1)],
                   "unstick_share": round(sum(e["unstick_labels"] for e in sel) / max(dec, 1), 4)}
    return out


def collect(cfg: OffConfig) -> dict:
    if not 1 <= cfg.workers <= MAX_WORKERS:
        raise ValueError(f"--workers must be 1..{MAX_WORKERS}")
    if cfg.out:
        os.makedirs(cfg.out, exist_ok=True)
        if cfg.save:
            from official import spec
            meta = {"spec_version": spec.SPEC_VERSION, "teacher": cfg.teacher,
                    "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "source": "teachers.collect_official", "config": asdict(cfg)}
            if cfg.student:
                meta.update(dagger=True, student=os.path.abspath(cfg.student),
                            student_sha256=sha256_of(cfg.student), beta=cfg.beta,
                            stall_tics=cfg.stall_tics, student_decode="sample T=1 (official/evaluate.py)")
            with open(os.path.join(cfg.out, "meta.json"), "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=1)
    if cfg.student and cfg.teacher != "route":
        raise ValueError("--student needs --teacher route")
    jobs = make_jobs(cfg)
    deadline = time.time() + cfg.max_seconds if cfg.max_seconds else None
    ctx = mp.get_context("spawn")
    jq, results, stop = ctx.Queue(), ctx.Queue(), ctx.Event()
    for j in jobs:
        jq.put(j)
    jq.cancel_join_thread()
    nw = min(cfg.workers, len(jobs))
    procs = [ctx.Process(target=_worker, args=(w, jq, cfg, results, stop, deadline), daemon=True)
             for w in range(nw)]
    t0 = time.time()
    for p in procs:
        p.start()
    eps, errors, alive, last = [], [], set(range(nw)), 0.0
    partial = open(os.path.join(cfg.out, "episodes.partial.jsonl"), "a", encoding="utf-8") if cfg.out else None
    while alive:
        try:
            kind, wid, payload = results.get(timeout=5.0)
        except queue.Empty:
            continue
        if kind == "episode":
            eps.append(payload)
            if partial:
                partial.write(json.dumps(payload) + "\n")
                partial.flush()
        elif kind == "error":
            errors.append(payload)
            print(f"[collect_official] error {payload}", flush=True)
        elif kind == "done":
            alive.discard(wid)
        if time.time() - last > 30 and eps:
            last = time.time()
            print(f"[collect_official] {len(eps)}/{len(jobs)} eps, exit {sum(e['success'] for e in eps)}, "
                  f"{time.time() - t0:.0f}s, avail {psutil.virtual_memory().available / 2**30:.1f} GiB",
                  flush=True)
    if partial:
        partial.close()
    for p in procs:
        p.join(timeout=30)
    eps.sort(key=lambda e: e["episode"])
    if cfg.out and cfg.save:
        with open(os.path.join(cfg.out, "index.jsonl"), "w", encoding="utf-8") as f:
            for e in eps:
                if e.get("saved"):
                    row = {k: e[k] for k in ("file", "map_id", "stage", "exit_kind", "length", "tic",
                                             "success", "seed", "noise", "teacher")}
                    row.update(wad=os.path.basename(train_wad(e["map_id"])), lump=MAP_LUMP,
                               episode_ticks=cfg.episode_ticks)
                    if cfg.student:
                        row.update(dagger=True, beta=cfg.beta, stalled=e["stalled"], dead=e["dead"],
                                   teacher_executed=e["teacher_executed"], agree_all=e["agree_all"])
                    f.write(json.dumps(row) + "\n")
    summary = {"config": asdict(cfg), "jobs": len(jobs), "episodes": len(eps),
               "wall_s": round(time.time() - t0, 1), "errors": errors, "by_stage": stats(eps),
               "by_stage_clean": stats([e for e in eps if e["noise"] == 0]),
               "by_exit_kind": stats(eps, key="exit_kind"),
               "by_stage_exit_kind": stats([dict(e, sx=f"{e['stage']}-{e.get('exit_kind')}") for e in eps],
                                           key="sx"),
               "failures": [{k: e.get(k) for k in ("map_id", "stage", "tic", "dead", "timeout",
                                                    "anchor_reached", "anchors", "anchor_kind",
                                                    "final_pos", "events")}
                            for e in eps if not e["success"]]}
    if cfg.student:
        summary["dagger_by_stage"] = dagger_stats(eps)
    if cfg.out:
        with open(os.path.join(cfg.out, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=1)
    return summary


def parse_args(argv=None) -> OffConfig:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--teacher", choices=("route", "explore"), required=True)
    ap.add_argument("--stages", nargs="+", required=True)
    ap.add_argument("--maps-per-stage", type=int, default=0)
    ap.add_argument("--episodes-per-map", type=int, default=1)
    ap.add_argument("--episode-ticks", type=int, default=4200)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--burst-max", type=int, default=3)
    ap.add_argument("--clean-every", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--keep-failures", action="store_true")
    ap.add_argument("--batches", nargs="*", type=int, default=[])
    ap.add_argument("--map-ids", nargs="*", default=[])
    ap.add_argument("--stage-maps", nargs="*", default=[], metavar="STAGE=N",
                    help="per-stage map cap, e.g. S2=150 (overrides --maps-per-stage)")
    ap.add_argument("--stage-episodes", nargs="*", default=[], metavar="STAGE=E",
                    help="per-stage episodes per map, e.g. S0=1 (overrides --episodes-per-map)")
    ap.add_argument("--stage-exit-kind", nargs="*", default=[], metavar="STAGE=KIND",
                    help="keep only maps with this exit_kind for the stage, e.g. S0=switch")
    ap.add_argument("--student", default=None, metavar="CKPT",
                    help="DAgger: this OfficialPolicy checkpoint acts, the route teacher labels")
    ap.add_argument("--beta", type=float, default=0.0, help="DAgger: P(teacher label executed) per decision")
    ap.add_argument("--stall-tics", type=int, default=600, help="DAgger: stop after this long without progress")
    ap.add_argument("--max-seconds", type=float, default=0.0, help="no new job after this (0 = none)")
    ap.add_argument("--max-gib", type=float, default=0.0, help="no new job once --out is this big (0 = none)")
    a = ap.parse_args(argv)
    stage_maps = tuple((k, int(v)) for k, v in (x.split("=") for x in a.stage_maps))
    stage_eps = tuple((k, int(v)) for k, v in (x.split("=") for x in a.stage_episodes))
    stage_ek = tuple((k, v) for k, v in (x.split("=") for x in a.stage_exit_kind))
    return OffConfig(a.teacher, tuple(a.stages), a.maps_per_stage, a.episodes_per_map, a.episode_ticks,
                     a.noise, a.burst_max, a.clean_every, a.workers, a.seed, a.out, not a.no_save,
                     a.keep_failures, tuple(a.batches), tuple(a.map_ids), stage_maps,
                     stage_eps, stage_ek, a.student, a.beta, a.stall_tics, a.max_seconds, a.max_gib)


def main(argv=None) -> int:
    s = collect(parse_args(argv))
    keys = ("episodes", "wall_s", "by_stage", "by_exit_kind", "errors") + (("dagger_by_stage",)
                                                                           if "dagger_by_stage" in s else ())
    print(json.dumps({k: s[k] for k in keys}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
