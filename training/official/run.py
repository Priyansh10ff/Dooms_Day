"""Training entry point on the organizers' `doom_env` (2026-11-26 port).

    python -m train.run_doom --env official --maps generated --shaping official_score
    python -m official.run --maps generated --shaping official_score      # same thing
    python -m train.run_doom --env official --workers 8 --envs-per-worker 4 --allow-multi-instance 32

Maps: the TRAIN bundle (`--bundle`, default train-all-b3) through maps.loader.training_bundle
(train mode: val / val2 / held-out refused, hashes verified) and a map per episode from
curriculum.scheduler (train/curriculum_vec_env.py; default curriculum/config_official_b4.json, whose
official_env block sets each episode's tick cap; without that block the cap is drawn in the env).
Throughput (reports/2026-11-26-official-throughput.md): each env requests a 1 ms Windows timer
(--win-timer-ms) and switches maps on the live engine (--no-hot-swap = rebuild per map).
Episode tick caps are sampled per episode from [--ticks-min, --ticks-max] (official 2100-4200).

Writes to the run dir: run_start.jsonl, metrics.jsonl (one line per update), episodes.jsonl
(one line per episode with the official score components: exit, keys, doors, unlocked,
cells, kills, damage, dead, ...), checkpoint.pt (+ numbered copies), train.log.
Safety: more than one engine needs --allow-multi-instance N (= workers x envs); below-normal
priority; the run saves and stops when the process tree exceeds --memory-cap-gb or system
free RAM drops below --min-free-gb. Top-level imports stay torch-free (spawned workers
re-import this module).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from typing import Any

from configs.train_config import GIB, PPOConfig, SafetyConfig

DEFAULT_RUNS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs", "official")
DEFAULT_CURRICULUM = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "curriculum",
                                  "config_official_b4.json")
SHAPINGS = ("official_score", "none")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = PPOConfig()
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--env", default="official", choices=("official",))
    a.add_argument("--maps", default="generated", choices=("generated",))
    a.add_argument("--shaping", default="official_score", choices=SHAPINGS)
    a.add_argument("--bundle", default=None, help="training bundle id; default: the curriculum config's bundle_id")
    a.add_argument("--win-timer-ms", type=int, default=1, help="Windows timer request per env (0 = none)")
    a.add_argument("--no-hot-swap", action="store_true", help="rebuild DoomEnv on every map change")
    a.add_argument("--hot-swap-rebuild-every", type=int, default=0, help="rebuild the engine after N hot swaps")
    a.add_argument("--curriculum-config", default=DEFAULT_CURRICULUM)
    a.add_argument("--workers", type=int, default=1)
    a.add_argument("--envs-per-worker", type=int, default=1)
    a.add_argument("--torch-threads", type=int, default=2)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--rollout-len", type=int, default=p.rollout_len)
    a.add_argument("--minibatches", type=int, default=None)
    a.add_argument("--epochs", "--ppo-epochs", dest="epochs", type=int, default=p.epochs)
    a.add_argument("--clip", type=float, default=p.clip)
    a.add_argument("--value-warmup-updates", type=int, default=0,
                   help="first N updates: policy-gradient and entropy x0, only value/aux heads train, BC off")
    a.add_argument("--lr-warmup-updates", type=int, default=0, help="linear LR warm-up over the first N policy updates")
    a.add_argument("--lr", type=float, default=p.lr)
    a.add_argument("--entropy-coef", type=float, default=0.005)
    a.add_argument("--kl-stop", type=float, default=0.0)
    a.add_argument("--ticks-min", type=int, default=2100)
    a.add_argument("--ticks-max", type=int, default=4200)
    a.add_argument("--allow-multi-instance", type=int, default=None, metavar="N")
    a.add_argument("--max-updates", type=int, default=10**9)
    a.add_argument("--max-seconds", type=float, default=float("inf"))
    a.add_argument("--checkpoint-interval", type=float, default=600.0, help="seconds between checkpoints")
    a.add_argument("--checkpoint-every-updates", type=int, default=0)
    a.add_argument("--memory-cap-gb", type=float, default=8.0)
    a.add_argument("--min-free-gb", type=float, default=1.5, help="save and stop below this free system RAM")
    a.add_argument("--run-dir", default=None)
    a.add_argument("--resume", default=None)
    a.add_argument("--init-from", default=None, help="model weights (BC output or checkpoint) for a fresh run")
    a.add_argument("--no-screen", action="store_true", help="fresh model without the screen encoder (official-1 layout)")
    a.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    a.add_argument("--bc-data", default=None, metavar="DIR[,DIR...]", help="official BC datasets (BC_FORMAT.md)")
    a.add_argument("--bc-coef", type=float, default=0.0)
    a.add_argument("--bc-coef-final", type=float, default=None, help="linear: value after --bc-decay-updates; exp: floor")
    a.add_argument("--bc-decay-mode", default="linear", choices=("linear", "exp"))
    a.add_argument("--bc-decay-updates", type=int, default=0)
    a.add_argument("--bc-decay-rate", type=float, default=0.999, help="exp mode: factor per policy update")
    a.add_argument("--goal-head-coef", type=float, default=0.0)
    a.add_argument("--bc-batch-seqs", type=int, default=8)
    a.add_argument("--bc-seq-len", type=int, default=64)
    a.add_argument("--bc-burn-in", type=int, default=16)
    a.add_argument("--bc-mode", default="window", choices=("window", "stream"))
    a.add_argument("--bc-max-gb", type=float, default=1.2,
                   help="cap on BC data held in the main process (GiB, all --bc-data dirs together; seeded subset)")
    ns = a.parse_args(argv)
    if (ns.bc_coef > 0 or ns.goal_head_coef > 0) and not ns.bc_data:
        a.error("--bc-coef / --goal-head-coef need --bc-data")
    if ns.bc_coef_final is None:
        ns.bc_coef_final = ns.bc_coef
    if ns.goal_head_coef > 0 and not ns.bc_coef > 0:
        a.error("--goal-head-coef is added inside the BC term (scaled by --bc-coef): give --bc-coef > 0 too")
    if ns.init_from and ns.resume:
        a.error("--init-from starts a fresh run; not with --resume")
    return ns


def default_minibatches(n: int, preferred: int) -> int:
    return max(d for d in range(1, max(1, min(preferred, n)) + 1) if n % d == 0)


def build_scheduler(config_path: str, bundle: str | None, seed: int) -> Any:
    from curriculum.scheduler import CurriculumScheduler, load_config
    cfg = load_config(config_path)
    if bundle:
        cfg["bundle_id"] = bundle
    os.environ.pop("DOOMSDAY_TRAIN_BUNDLE", None)   # the flag decides the bundle
    return CurriculumScheduler.from_bundle(cfg, seed=seed)


def main(argv: list[str] | None = None) -> int:
    ns = parse_args(argv)
    from train import process_control as PC
    from train.layout_guard import LayoutRefused, check_layout, plan_text
    safety = dataclasses.replace(SafetyConfig(), memory_cap_bytes=int(ns.memory_cap_gb * GIB))
    n_envs = ns.workers * ns.envs_per_worker
    try:
        check_layout(n_envs, ns.allow_multi_instance, ns.workers, ns.torch_threads, safety)
    except LayoutRefused as e:
        print(str(e), file=sys.stderr)
        return 4
    print(plan_text(ns.workers, n_envs, ns.torch_threads, safety))
    import psutil
    free = psutil.virtual_memory().available / GIB
    print(f"free RAM {free:.2f} GiB")
    if free < ns.min_free_gb:
        print(f"refusing to start: free RAM {free:.2f} GiB < --min-free-gb {ns.min_free_gb}", file=sys.stderr)
        return 2
    if safety.below_normal_priority:
        PC.set_below_normal()

    scheduler = build_scheduler(ns.curriculum_config, ns.bundle, ns.seed)
    lumps = tuple(sorted(l for s in scheduler.stages for l, _ in scheduler.pool[s]))
    from .env import OfficialEnvConfig, OfficialEnvFactory
    env_cfg = OfficialEnvConfig(wad=scheduler.bundle_path, lumps=lumps, default_lump=lumps[0],
                                ticks_min=ns.ticks_min, ticks_max=ns.ticks_max, seed=ns.seed,
                                shaping=None if ns.shaping == "none" else ns.shaping,
                                win_timer_ms=ns.win_timer_ms or None, hot_swap=not ns.no_hot_swap,
                                hot_swap_rebuild_every=ns.hot_swap_rebuild_every)
    sched_ticks = bool(scheduler.cfg.get("official_env", {}).get("episode_ticks"))
    if sched_ticks:
        et = scheduler.cfg["official_env"]["episode_ticks"]
        if not (ns.ticks_min <= int(et["min"]) and int(et["max"]) <= ns.ticks_max):
            print(f"refusing: curriculum episode_ticks {et} outside --ticks-min/--ticks-max", file=sys.stderr)
            return 2
    ns.bundle = scheduler.bundle_id
    print(f"tick caps from {'the curriculum config' if sched_ticks else 'the env generator'}; "
          f"timer {ns.win_timer_ms} ms; hot swap {not ns.no_hot_swap}")
    print(f"maps: bundle {ns.bundle} ({len(lumps)} train maps), stages {scheduler.stages}, "
          f"ticks {ns.ticks_min}-{ns.ticks_max}, shaping {ns.shaping}")
    run_dir = ns.run_dir or os.path.join(DEFAULT_RUNS_DIR, time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)

    from train.curriculum_vec_env import CurriculumVecEnv
    from train.subproc_vec_env import SubprocVecEnv
    from maps.loader import sha256_file
    venv = None
    rc = 0
    try:
        factory = OfficialEnvFactory(env_cfg)
        inner = SubprocVecEnv([[factory] * ns.envs_per_worker for _ in range(ns.workers)], safety,
                              allow_multi_instance=ns.allow_multi_instance, torch_threads=ns.torch_threads)
        venv = CurriculumVecEnv(inner, scheduler, 200, bundle_sha256=sha256_file(scheduler.bundle_path),
                                pass_episode_ticks=sched_ticks)
        blob = None
        if ns.resume:
            import torch
            blob = torch.load(ns.resume, map_location="cpu", weights_only=False)
            venv.load_state_json(blob["curriculum_json"])
        import torch
        from agent.official_config import OfficialModelConfig
        from .trainer import OfficialRunConfig, OfficialTrainer
        ppo = dataclasses.replace(PPOConfig(), rollout_len=ns.rollout_len, epochs=ns.epochs, lr=ns.lr,
                                  entropy_coef=ns.entropy_coef, kl_stop=ns.kl_stop, clip=ns.clip,
                                  value_warmup_updates=ns.value_warmup_updates,
                                  lr_warmup_updates=ns.lr_warmup_updates,
                                  num_minibatches=ns.minibatches or default_minibatches(n_envs, PPOConfig().num_minibatches))
        run = OfficialRunConfig(seed=ns.seed, num_workers=ns.workers, envs_per_worker=ns.envs_per_worker,
                                torch_threads=ns.torch_threads, device=ns.device, ppo=ppo,
                                shaping=env_cfg.shaping, bundle_id=ns.bundle, ticks_min=ns.ticks_min,
                                ticks_max=ns.ticks_max, bc=_bc_config(ns), bc_burn_in=ns.bc_burn_in,
                                bc_mode=ns.bc_mode, init_from=ns.init_from, min_free_gb=ns.min_free_gb)
        model_cfg = dataclasses.replace(OfficialModelConfig(), use_screen=not ns.no_screen)
        if blob is not None:
            model_cfg = OfficialModelConfig.from_json_dict(json.loads(blob["model_config_json"]))
        trainer = OfficialTrainer(venv, model_cfg, run)
        if ns.init_from:
            from agent.official_init import load_init_weights, state_from_blob
            src = torch.load(ns.init_from, map_location="cpu", weights_only=False)
            rep = load_init_weights(trainer.model, state_from_blob(src))
            print(f"init-from {ns.init_from}: {rep['copied']} tensors copied, grown {rep['grown']}, "
                  f"{len(rep['kept_init'])} new tensors (zero-read screen columns)")
        if ns.bc_data:
            from .bc_data import BCFormatError, BCSampler, load_datasets
            from .obs_tensors import model_uses_screen
            try:
                # one global cap over all dirs; screens loaded only when the model reads them
                eps = load_datasets([d.strip() for d in ns.bc_data.split(",") if d.strip()],
                                    need_screen=model_uses_screen(trainer.model.cfg),
                                    max_bytes=int(ns.bc_max_gb * GIB), seed=ns.seed + 5, log=print)
            except BCFormatError as e:
                print(f"refusing --bc-data: {e}", file=sys.stderr)
                return 9
            trainer.attach_bc(BCSampler(eps, ns.bc_seq_len, ns.bc_batch_seqs, ns.seed + 4, trainer.device,
                                        burn_in=ns.bc_burn_in, mode=ns.bc_mode))
            if ns.goal_head_coef > 0 and not any("goal_mode" in e for e in eps):
                print("refusing --goal-head-coef: no episode in --bc-data carries goal_mode", file=sys.stderr)
                return 8
            print(f"bc data: {len(eps)} episodes, {sum(len(e['action']) for e in eps)} steps")
        if blob is not None:
            trainer.load_state_dict(blob["trainer"])
            print(f"resumed {ns.resume} at update {trainer.update_idx}")
        with open(os.path.join(run_dir, "run_start.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "argv": list(argv or sys.argv[1:]),
                                "run": _jsonable(dataclasses.asdict(run)),
                                "model_config": _jsonable(dataclasses.asdict(model_cfg))}) + "\n")
        rc = _loop(trainer, venv, run_dir, ns, model_cfg, PC, safety)
    finally:
        if venv is not None:
            venv.close()
    return rc


def _bc_config(ns: argparse.Namespace) -> Any:
    from configs.train_config import BCAuxConfig
    if not ns.bc_data:
        return BCAuxConfig()
    dirs = tuple(os.path.abspath(d.strip()) for d in ns.bc_data.split(",") if d.strip())
    return BCAuxConfig(data_dirs=dirs, coef=ns.bc_coef, coef_final=ns.bc_coef_final, decay_mode=ns.bc_decay_mode,
                       decay_updates=ns.bc_decay_updates, decay_rate=ns.bc_decay_rate, batch_seqs=ns.bc_batch_seqs,
                       seq_len=ns.bc_seq_len, goal_coef=ns.goal_head_coef, max_bytes=int(ns.bc_max_gb * GIB))


def _tuples(d: dict) -> dict:
    return {k: tuple(v) if isinstance(v, list) else v for k, v in d.items()}


def _jsonable(x: Any) -> Any:
    return json.loads(json.dumps(x, default=str))


def save_checkpoint(path: str, trainer: Any, venv: Any, model_cfg: Any) -> None:
    import torch
    from train.checkpoint import atomic_torch_save
    from . import spec as S
    atomic_torch_save({"trainer": trainer.state_dict(), "curriculum_json": venv.state_json(),
                       "model_config_json": json.dumps(dataclasses.asdict(model_cfg)),
                       "run_config_json": json.dumps(_jsonable(dataclasses.asdict(trainer.run))),
                       "spec_version": S.SPEC_VERSION, "kind": "official_ppo"}, path)
    _ = torch


def _loop(trainer: Any, venv: Any, run_dir: str, ns: argparse.Namespace, model_cfg: Any, PC: Any,
          safety: SafetyConfig) -> int:
    import psutil
    import shutil
    ckpt = os.path.join(run_dir, "checkpoint.pt")
    t_start = last_ckpt = time.time()
    logf = open(os.path.join(run_dir, "train.log"), "a", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    def save(reason: str) -> None:
        save_checkpoint(ckpt, trainer, venv, model_cfg)
        shutil.copyfile(ckpt, os.path.join(run_dir, f"checkpoint_u{trainer.update_idx:06d}.pt"))
        log(f"checkpoint ({reason}) at update {trainer.update_idx}")

    reason = "max updates"
    with open(os.path.join(run_dir, "metrics.jsonl"), "a", encoding="utf-8") as mf, \
         open(os.path.join(run_dir, "episodes.jsonl"), "a", encoding="utf-8") as ef:
        try:
            while trainer.update_idx < ns.max_updates:
                stats = trainer.train_iteration()
                stats.update(venv.metrics())
                stats["wall_s"] = time.time() - t_start
                stats["tree_rss_gb"] = PC.tree_rss_bytes() / GIB
                stats["free_ram_gb"] = psutil.virtual_memory().available / GIB
                mf.write(json.dumps(stats) + "\n")
                mf.flush()
                for rec in trainer.pending:
                    ef.write(json.dumps(rec) + "\n")
                ef.flush()
                trainer.pending = []
                log(f"update {trainer.update_idx}: sample {stats['sample_dps']:.0f} dec/s, kl {stats.get('approx_kl', float('nan')):.4f}, "
                    f"clip {stats.get('clipfrac', float('nan')):.3f}, vloss {stats.get('v_loss', float('nan')):.4f}, "
                    f"bc {stats.get('bc_loss', float('nan')):.4f} x{stats.get('bc_coef', 0.0):.3f}, "
                    f"warm {int(stats.get('value_warmup_active', 0))}, "
                    f"ent {stats.get('entropy', float('nan')):.3f}, exit {stats.get('recent_exit', float('nan')):.3f}, "
                    f"yard {stats.get('recent_yardstick', float('nan')):.2f}, rss {stats['tree_rss_gb']:.2f} GiB, "
                    f"free {stats['free_ram_gb']:.2f} GiB")
                now = time.time()
                if stats["tree_rss_gb"] * GIB > safety.memory_cap_bytes or stats["free_ram_gb"] < ns.min_free_gb:
                    reason = "memory guard"
                    break
                if now - t_start >= ns.max_seconds:
                    reason = "max seconds"
                    break
                if (ns.checkpoint_every_updates and trainer.update_idx % ns.checkpoint_every_updates == 0) \
                        or now - last_ckpt >= ns.checkpoint_interval:
                    save("periodic")
                    last_ckpt = now
        except KeyboardInterrupt:
            reason = "interrupted"
        save(reason)
        log(f"stopped: {reason}; updates {trainer.update_idx}, decisions {trainer.decisions_done}")
    logf.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
