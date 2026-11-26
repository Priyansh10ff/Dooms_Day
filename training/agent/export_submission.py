"""Export OfficialPolicy weights for submission/agent.py.

    python -m agent.export_submission --checkpoint <trainer checkpoint.pt | averaged file> --out ../submission/weights/
    python -m agent.export_submission --random-init --seed 0 --out ../submission/weights/

Reads a trainer-layout blob (`blob["trainer"]["model"]` + `blob["model_config_json"]`) or a plain
state_dict (then `--model-config` JSON, default = OfficialModelConfig()). Writes
  model.pt     plain {name: tensor} state_dict (loads with torch.load(weights_only=True) on any torch)
  config.json  {"spec_version", "model": OfficialModelConfig fields incl. use_screen, "decode", "seed", "source"}
The state_dict is checked by a strict load into OfficialPolicy before anything is written.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
from pathlib import Path
from typing import Any

import torch

from official import spec as S

from .official_config import OfficialModelConfig
from .official_model import build_official_policy

MODEL_FILE = "model.pt"
CONFIG_FILE = "config.json"
DECODE_MODES = ("sample", "argmax")


def load_source(path: str, model_config_path: str | None) -> tuple[dict[str, torch.Tensor], OfficialModelConfig]:
    blob: Any = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(blob, dict) and "trainer" in blob:
        state = blob["trainer"]["model"]
        cfg = OfficialModelConfig.from_json(blob["model_config_json"])
    elif isinstance(blob, dict) and all(isinstance(v, torch.Tensor) for v in blob.values()):
        state = blob
        cfg = (OfficialModelConfig.from_json(Path(model_config_path).read_text(encoding="utf-8"))
               if model_config_path else OfficialModelConfig())
        cfg = dataclasses.replace(cfg, use_screen=any(k.startswith("screen.") for k in state))
    else:
        raise ValueError(f"{path!r} is neither a trainer checkpoint nor a plain state_dict")
    return state, cfg


def export(state: dict[str, torch.Tensor], cfg: OfficialModelConfig, out_dir: str, decode: str,
           seed: int, source: str) -> Path:
    if decode not in DECODE_MODES:
        raise ValueError(f"decode must be one of {DECODE_MODES}, got {decode!r}")
    model = build_official_policy(cfg, seed=0)
    model.load_state_dict(state, strict=True)          # refuses a mismatched checkpoint
    clean = {k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / (MODEL_FILE + ".tmp")
    torch.save(clean, tmp)
    os.replace(tmp, out / MODEL_FILE)
    conf = {"spec_version": S.SPEC_VERSION, "model": cfg.to_json_dict(), "decode": decode,
            "seed": int(seed), "source": source}
    (out / CONFIG_FILE).write_text(json.dumps(conf, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", help="trainer checkpoint / averaged file / plain state_dict")
    src.add_argument("--random-init", action="store_true", help="export freshly initialised weights (walking skeleton)")
    ap.add_argument("--model-config", help="OfficialModelConfig JSON for a plain state_dict")
    ap.add_argument("--seed", type=int, default=0, help="init seed (--random-init) and the agent's sampling seed")
    ap.add_argument("--decode", choices=DECODE_MODES, default="sample")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.random_init:
        cfg = OfficialModelConfig()
        state = build_official_policy(cfg, seed=a.seed).state_dict()
        source = f"random-init seed {a.seed}"
    else:
        state, cfg = load_source(a.checkpoint, a.model_config)
        source = os.path.basename(a.checkpoint)  # file name only: config.json ships in a public repo
    out = export(state, cfg, a.out, a.decode, a.seed, source)
    n = sum(v.numel() for v in state.values())
    print(f"exported {n} values ({source}) -> {out / MODEL_FILE}, {out / CONFIG_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
