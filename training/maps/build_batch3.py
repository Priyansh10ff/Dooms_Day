"""Batch 3: ADD bigger, heavier-combat train maps (never touches earlier batches, val or
held-out), plus the small second validation split `val2`.

    python -m maps.build_batch3 gen --stages S3 --count 150 [--max-seeds 400]
    python -m maps.build_batch3 gen --split val2 --stages S0 S1 S2 S3 --count 5
    python -m maps.build_batch3 finalize           # train maps -> splits.json + bundle
    python -m maps.build_batch3 finalize-val2      # val2 maps  -> splits.json "val2"
    python -m maps.build_batch3 regen              # rebuild missing listed WADs, verify hashes

Same pattern as maps/build_batch2.py (additive, own seed block, same QA: static
structure + WAD search + plan search + one-engine check; every failure and rejection is
logged with its seed and error in reports/runs/<date>-maps-batch3[-val2]-<stage>.jsonl).
Config: maps/gen_config_b3.json (bigger maps, S3 6-14 monsters incl. demons, more
pickups; motivated by reports/eval/2026-11-26-freedoom1-diagnosis.md causes A and B).
Bundle `train-all-b3` = every `train-all-b2` member in the same order, then batch 3.

`val2` is EVALUATION ONLY: maps/val2/, val themes, seed block 61xxxx-64xxxx; the loader
refuses it in training mode exactly like `val` (maps/loader.py ALLOWED).

The functions take a BatchSpec so maps/build_batch4.py reuses them for batch 4.
One engine per `gen` process; the caller runs at most two processes at once.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import glob
import json
import os
import sys
import time
from dataclasses import dataclass

from maps import generator as G
from maps.bundle import pack_bundle
from maps.loader import REPO_ROOT, SPLITS_PATH, check_integrity, sha256_file
from maps.wad import iwad_resources, write_wad

STAGES = ("S0", "S1", "S2", "S3")
SPLIT_DIRS = {"train": "maps/train", "val2": "maps/val2"}


@dataclass(frozen=True)
class BatchSpec:
    batch: int
    cfg_rel: str
    bundle_id: str
    prev_bundle_id: str
    log_tag: str                  # reports/runs/<date>-maps-<log_tag>[-val2]-<stage>.jsonl

    @property
    def cfg_path(self) -> str:
        return os.path.join(REPO_ROOT, self.cfg_rel)

    @property
    def bundle_rel(self) -> str:
        return f"maps/bundles/{self.bundle_id}.wad"


SPEC = BatchSpec(3, "maps/gen_config_b3.json", "train-all-b3", "train-all-b2", "batch3")


def load_cfg(spec: BatchSpec) -> dict:
    with open(spec.cfg_path, encoding="utf-8") as f:
        return json.load(f)


def _tag(spec: BatchSpec, split: str) -> str:
    return spec.log_tag if split == "train" else f"{spec.log_tag}-{split}"


def log_path(spec: BatchSpec, split: str, stage: str, date: str) -> str:
    return os.path.join(REPO_ROOT, "reports", "runs", f"{date}-maps-{_tag(spec, split)}-{stage}.jsonl")


def _read_log(path: str) -> list[dict]:
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def all_logs(spec: BatchSpec, split: str, stage: str) -> list[dict]:
    out = []
    pat = os.path.join(REPO_ROOT, "reports", "runs", f"*-maps-{_tag(spec, split)}-{stage}.jsonl")
    for p in sorted(glob.glob(pat)):
        out.extend(_read_log(p))
    return out


def seed_base(cfg: dict, split: str, stage: str) -> int:
    key = "seed_base" if split == "train" else f"{split}_seed_base"
    return cfg["batch"][key][stage]


def gen(spec: BatchSpec, split: str, stages, count: int, max_seeds: int, date: str,
        no_engine: bool = False) -> None:
    cfg = load_cfg(spec)
    from env.config import iwad_path
    from maps.qa.validate import check_record, engine_check, load_map
    iwad = iwad_path("freedoom2")
    resources = iwad_resources(iwad)
    out_dir = os.path.join(REPO_ROOT, SPLIT_DIRS[split])
    os.makedirs(out_dir, exist_ok=True)
    for stage in stages:
        lp = log_path(spec, split, stage, date)
        done = all_logs(spec, split, stage)
        seen = {d["seed"] for d in done}
        passed = sum(d["result"] == "pass" for d in done)
        base = seed_base(cfg, split, stage)
        t0 = time.time()
        k = 0
        while passed < count and k < max_seeds:
            k += 1
            seed = base + k
            if seed in seen:
                continue
            mid = f"{stage}-{split}-{seed}"
            ev = {"id": mid, "stage": stage, "seed": seed, "split": split}
            try:
                lumps, rec = G.generate(cfg, split, stage, seed)
            except G.LayoutError as e:
                ev.update(result="generation_failure", error=str(e))
            else:
                path = os.path.join(out_dir, f"{mid}.wad")
                write_wad(path, lumps)
                m = load_map(path)
                static = check_record(m, rec, resources)
                eng = None if (static or no_engine) else engine_check(path, m, rec, iwad)
                problems = static + (eng["problems"] if eng else [])
                rec["validation"] = {"static_problems": static, "engine": eng}
                rec["batch"] = spec.batch
                rec["config_file"] = spec.cfg_rel
                if problems or (eng is None and not no_engine):
                    os.remove(path)
                    ev.update(result="rejected", problems=problems)
                else:
                    with open(path[:-4] + ".json", "w", encoding="utf-8") as f:
                        json.dump(rec, f, indent=1, sort_keys=True)
                    ev.update(result="pass", attempt=rec["attempt"], counts=rec["counts"],
                              engine_checked=eng is not None, failed_attempts=rec["failed_attempts"])
                    passed += 1
            with open(lp, "a", encoding="utf-8") as f:
                f.write(json.dumps(ev) + "\n")
        print(f"{split}/{stage}: {passed} passed after {k} seeds ({time.time() - t0:.0f} s)", flush=True)


def _records(spec: BatchSpec, split: str) -> list[tuple[dict, dict]]:
    """(log event, sidecar) for every passing map of this batch and split, stage then seed.
    A seed logged twice (resumed run) counts once."""
    out = []
    for stage in STAGES:
        evs = {}
        for ev in all_logs(spec, split, stage):     # the LAST event of a seed decides
            if ev["result"] == "pass":              # (a later engine re-check may reject it)
                evs[ev["seed"]] = ev
            else:
                evs.pop(ev["seed"], None)
        for seed in sorted(evs):
            ev = evs[seed]
            side = os.path.join(REPO_ROOT, SPLIT_DIRS[split], f"{ev['id']}.json")
            with open(side, encoding="utf-8") as f:
                out.append((ev, json.load(f)))
    return out


def _entry(spec: BatchSpec, split: str, ev: dict, rec: dict, h: str, cfg_sha: str) -> dict:
    e = {"id": ev["id"], "file": f"{SPLIT_DIRS[split]}/{ev['id']}.wad", "sha256": h,
         "stage": ev["stage"], "stage_name": rec["params"]["stage_name"], "seed": ev["seed"],
         "attempt": rec["attempt"], "map": "MAP01", "generator": G.GEN_NAME,
         "generator_version": G.GEN_VERSION, "config_file": spec.cfg_rel,
         "config_sha256": cfg_sha, "mods": [], "counts": rec["counts"],
         "exit_kind": rec["graph"]["exit_kind"], "lock_color": rec["graph"]["lock_color"],
         "batch": spec.batch}
    feats = rec.get("features")
    if feats:
        e["features"] = feats
    return e


def _load_splits_raw() -> dict:
    with open(SPLITS_PATH, encoding="utf-8") as f:
        return json.load(f)


def finalize(spec: BatchSpec, date: str) -> dict:
    data = _load_splits_raw()
    before = copy.deepcopy(data)
    prev = next(b for b in data["bundles"] if b["id"] == spec.prev_bundle_id)
    prev_hash = sha256_file(os.path.join(REPO_ROOT, prev["file"]))
    assert prev_hash == prev["sha256"], f"{spec.prev_bundle_id}.wad changed before finalize"
    later = [e["id"] for e in data["splits"]["train"] if e.get("batch", 1) > spec.batch]
    if later:
        raise RuntimeError(f"{len(later)} train maps of a later batch are listed; finalizing "
                           f"batch {spec.batch} again would reorder them; refusing")
    keep = [e for e in data["splits"]["train"] if e.get("batch", 1) < spec.batch]
    data["splits"]["train"] = list(keep)
    data["bundles"] = [b for b in data["bundles"] if b["id"] != spec.bundle_id]
    hashes = {e["sha256"]: e["id"] for s in data["splits"].values() for e in s}
    dropped = []
    cfg_sha = sha256_file(spec.cfg_path)
    for ev, rec in _records(spec, "train"):
        h = sha256_file(os.path.join(REPO_ROOT, SPLIT_DIRS["train"], f"{ev['id']}.wad"))
        if h in hashes:
            dropped.append({"id": ev["id"], "seed": ev["seed"], "reason": f"duplicate of {hashes[h]}"})
            continue
        hashes[h] = ev["id"]
        data["splits"]["train"].append(_entry(spec, "train", ev, rec, h, cfg_sha))
    by_id = {e["id"]: e for e in data["splits"]["train"]}
    new_ids = [e["id"] for e in data["splits"]["train"] if e.get("batch") == spec.batch]
    members = list(prev["members"]) + new_ids
    assert set(prev["members"]) == {e["id"] for e in keep}, "previous bundle != earlier batches"
    lumps = pack_bundle([os.path.join(REPO_ROOT, by_id[m]["file"]) for m in members],
                        os.path.join(REPO_ROOT, spec.bundle_rel))
    assert all(len(n) <= 8 and n.isascii() and n.isalnum() and n == n.upper() for n in lumps), lumps
    assert len(set(lumps)) == len(lumps)
    data["bundles"].append({"id": spec.bundle_id, "split": "train", "file": spec.bundle_rel,
                            "sha256": sha256_file(os.path.join(REPO_ROOT, spec.bundle_rel)),
                            "lumps": lumps, "members": members,
                            "note": f"{spec.prev_bundle_id} members (same order) then batch {spec.batch}"})
    data["written"] = datetime.date.today().isoformat()
    data.setdefault("generator_configs", {})[f"batch{spec.batch}"] = {
        "config_file": spec.cfg_rel, "config_sha256": cfg_sha}
    check_integrity(data)
    prev_listed = {e["id"] for e in before["splits"]["train"] if e.get("batch") == spec.batch}
    if not prev_listed <= set(new_ids):
        raise RuntimeError(f"finalize would drop {len(prev_listed - set(new_ids))} listed batch-"
                           f"{spec.batch} maps (logs missing?); refusing to write splits.json")
    _assert_untouched(before, data, keep, spec.batch)
    for b in before["bundles"]:
        if b["id"] != spec.bundle_id:
            assert next(x for x in data["bundles"] if x["id"] == b["id"]) == b, b["id"]
            assert sha256_file(os.path.join(REPO_ROOT, b["file"])) == b["sha256"], b["id"]
    with open(SPLITS_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    summary = {s: sum(e["stage"] == s for e in data["splits"]["train"] if e.get("batch") == spec.batch)
               for s in STAGES}
    rep = {"date": date, "bundle": spec.bundle_id, "bundle_maps": len(members),
           f"batch{spec.batch}_by_stage": summary, "dropped_duplicates": dropped,
           "logs": {s: _summ(all_logs(spec, "train", s)) for s in STAGES}}
    print(json.dumps(rep, indent=1))
    return rep


def _assert_untouched(before: dict, data: dict, keep: list, batch: int) -> None:
    for s in ("val", "heldout"):
        assert data["splits"][s] == before["splits"][s], s
    if "val2" in before["splits"] and batch is not None:
        assert data["splits"]["val2"] == before["splits"]["val2"], "val2"
    assert data["splits"]["train"][:len(keep)] == keep
    assert data["external_eval"] == before["external_eval"]


def finalize_val2(spec: BatchSpec, date: str) -> dict:
    """Append this batch's passing val2 maps to splits.json["splits"]["val2"]."""
    data = _load_splits_raw()
    before = copy.deepcopy(data)
    v2 = [e for e in data["splits"].get("val2", []) if e.get("batch") != spec.batch]
    hashes = {e["sha256"]: e["id"] for s in data["splits"].values() for e in s
              if e.get("batch") != spec.batch or s != "val2"}
    cfg_sha = sha256_file(spec.cfg_path)
    dropped = []
    for ev, rec in _records(spec, "val2"):
        h = sha256_file(os.path.join(REPO_ROOT, SPLIT_DIRS["val2"], f"{ev['id']}.wad"))
        if h in hashes:
            dropped.append({"id": ev["id"], "seed": ev["seed"], "reason": f"duplicate of {hashes[h]}"})
            continue
        hashes[h] = ev["id"]
        v2.append(_entry(spec, "val2", ev, rec, h, cfg_sha))
    data["splits"]["val2"] = v2
    data["written"] = datetime.date.today().isoformat()
    check_integrity(data)
    for s in ("train", "val", "heldout"):
        assert data["splits"][s] == before["splits"][s], s
    assert data["bundles"] == before["bundles"]
    assert data["external_eval"] == before["external_eval"]
    with open(SPLITS_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    rep = {"val2_by_stage": {s: sum(e["stage"] == s for e in v2) for s in STAGES},
           "val2_total": len(v2), "dropped_duplicates": dropped,
           "logs": {s: _summ(all_logs(spec, "val2", s)) for s in STAGES}}
    print(json.dumps(rep, indent=1))
    return rep


def _summ(evs: list[dict]) -> dict:
    out = {"seeds_tried": len(evs)}
    for r in ("pass", "generation_failure", "rejected"):
        out[r] = sum(e["result"] == r for e in evs)
    return out


def regen() -> int:
    """Rebuild every listed generated map whose file is missing; verify every hash
    (all splits, all batches, all bundles)."""
    from maps.loader import _abs
    data = _load_splits_raw()
    cfgs: dict = {}
    bad = 0
    n = 0
    for split, entries in data["splits"].items():
        for e in entries:
            p = _abs(e["file"])
            if not os.path.isfile(p):
                cf = e.get("config_file", "maps/gen_config.json")
                if cf not in cfgs:
                    with open(_abs(cf), encoding="utf-8") as f:
                        cfgs[cf] = json.load(f)
                lumps, rec = G.generate(cfgs[cf], split, e["stage"], e["seed"])
                os.makedirs(os.path.dirname(p), exist_ok=True)
                write_wad(p, lumps)
                print(f"rebuilt {e['file']}")
            n += 1
            if sha256_file(p) != e["sha256"]:
                print(f"HASH MISMATCH {e['file']}")
                bad += 1
    for b in data["bundles"]:
        n += 1
        if sha256_file(_abs(b["file"])) != b["sha256"]:
            print(f"HASH MISMATCH bundle {b['file']}")
            bad += 1
    print(f"verified {n} files, {bad} mismatches")
    return 1 if bad else 0


def wad_bytes(lumps) -> bytes:
    """The exact bytes write_wad would write (via a temporary file)."""
    import tempfile
    fd, tmp = tempfile.mkstemp(suffix=".wad")
    os.close(fd)
    try:
        write_wad(tmp, lumps)
        with open(tmp, "rb") as f:
            return f.read()
    finally:
        os.remove(tmp)


def regen_check(splits_path: str = SPLITS_PATH) -> list[str]:
    """Regenerate EVERY listed generated map in memory from its recorded config, split,
    stage and seed and compare the SHA-256 with splits.json. Proves the generator still
    reproduces every map byte for byte (unlike regen(), which only hashes files on disk).
    Returns the ids that differ (empty = all reproduce)."""
    import hashlib
    from maps.loader import _abs
    with open(splits_path, encoding="utf-8") as f:
        data = json.load(f)
    cfgs: dict = {}
    bad = []
    for split, entries in data["splits"].items():
        for e in entries:
            cf = e.get("config_file", "maps/gen_config.json")
            if cf not in cfgs:
                with open(_abs(cf), encoding="utf-8") as f:
                    cfgs[cf] = json.load(f)
            lumps, rec = G.generate(cfgs[cf], split, e["stage"], e["seed"])
            if rec["attempt"] != e.get("attempt", rec["attempt"]) or \
                    hashlib.sha256(wad_bytes(lumps)).hexdigest() != e["sha256"]:
                bad.append(e["id"])
    return bad


def main(argv=None, spec: BatchSpec = SPEC) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--split", default="train", choices=tuple(SPLIT_DIRS))
    g.add_argument("--stages", nargs="+", required=True, choices=STAGES)
    g.add_argument("--count", type=int, default=150)
    g.add_argument("--max-seeds", type=int, default=400)
    g.add_argument("--no-engine", action="store_true")
    g.add_argument("--date", default=datetime.date.today().isoformat())
    for name in ("finalize", "finalize-val2"):
        f = sub.add_parser(name)
        f.add_argument("--date", default=datetime.date.today().isoformat())
    sub.add_parser("regen")
    sub.add_parser("regen-check")
    a = ap.parse_args(argv)
    if a.cmd == "gen":
        gen(spec, a.split, a.stages, a.count, a.max_seeds, a.date, a.no_engine)
    elif a.cmd == "finalize":
        finalize(spec, a.date)
    elif a.cmd == "finalize-val2":
        finalize_val2(spec, a.date)
    elif a.cmd == "regen-check":
        bad = regen_check()
        print(f"in-memory regeneration: {len(bad)} maps differ {bad[:10]}")
        return 1 if bad else 0
    else:
        return regen()
    return 0


if __name__ == "__main__":
    sys.exit(main())
