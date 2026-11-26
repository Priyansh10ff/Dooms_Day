"""Batch 4: ADD train maps with the C features (switch-opened doors, walk-over-opened
doors, damaging floor patches; no decoys) for stages S1-S3, plus `val2` maps made with
the same settings. Never touches earlier batches, val or held-out.

    python -m maps.build_batch4 gen --stages S1 --count 40 [--no-engine]
    python -m maps.build_batch4 gen --stages S2 --count 50
    python -m maps.build_batch4 gen --stages S3 --count 60
    python -m maps.build_batch4 gen --split val2 --stages S1 S2 S3 --count 5
    python -m maps.build_batch4 engine-check [--split train|val2]   # maps made with --no-engine
    python -m maps.build_batch4 finalize          # train maps -> splits.json + train-all-b4
    python -m maps.build_batch4 finalize-val2     # val2 maps  -> splits.json "val2"
    python -m maps.build_batch4 regen-check       # every listed map regenerates byte for byte

Same machinery as maps/build_batch3.py (BatchSpec). Config: maps/gen_config_b4.json.
QA: static structure, WAD search and plan search gated by remote-door triggers, the
route-time estimate (route_check), and one engine check per map that also verifies
USE on a remote door does nothing, its trigger opens it, and each damaging special
hurts. Bundle `train-all-b4` = every `train-all-b3` member in order, then batch 4.
`val2` is evaluation only (maps/loader.py refuses it in training mode).
One engine per process; run at most two at once and only with >= 2.5 GiB free RAM.
"""
from __future__ import annotations

import datetime
import json
import os
import sys

from maps import build_batch3 as B3
from maps.build_batch3 import BatchSpec

SPEC = BatchSpec(4, "maps/gen_config_b4.json", "train-all-b4", "train-all-b3", "batch4")


def engine_check_logged(spec: BatchSpec, split: str, date: str) -> dict:
    """Engine-check every passing map of this batch/split that was made with --no-engine;
    a failure appends a "rejected" event (the last event of a seed decides) and deletes
    the WAD, so finalize skips it."""
    from env.config import iwad_path
    from maps.qa.validate import engine_check, load_map
    iwad = iwad_path("freedoom2")
    summary = {"checked": 0, "rejected": []}
    for stage in B3.STAGES:
        for ev, rec in B3._records(spec, split):
            if ev["stage"] != stage or (rec.get("validation", {}).get("engine") is not None):
                continue
            path = os.path.join(B3.REPO_ROOT, B3.SPLIT_DIRS[split], f"{ev['id']}.wad")
            eng = engine_check(path, load_map(path), rec, iwad)
            summary["checked"] += 1
            rec["validation"]["engine"] = eng
            side = path[:-4] + ".json"
            if eng["problems"]:
                os.remove(path)
                os.remove(side)
                bad = {"id": ev["id"], "stage": stage, "seed": ev["seed"], "split": split,
                       "result": "rejected", "problems": eng["problems"], "phase": "engine-check"}
                summary["rejected"].append(bad)
                with open(B3.log_path(spec, split, stage, date), "a", encoding="utf-8") as f:
                    f.write(json.dumps(bad) + "\n")
            else:
                with open(side, "w", encoding="utf-8") as f:
                    json.dump(rec, f, indent=1, sort_keys=True)
    print(json.dumps(summary, indent=1))
    return summary


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "engine-check":
        split = argv[argv.index("--split") + 1] if "--split" in argv else "train"
        engine_check_logged(SPEC, split, datetime.date.today().isoformat())
        return 0
    return B3.main(argv, spec=SPEC)


if __name__ == "__main__":
    sys.exit(main())
