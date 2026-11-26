"""Evaluation entry point (docs/CONTRACT.md section 6). The scorer instantiates DoomAgent.

act(): official observation -> ddagent.spec.obs_from_official -> network forward pass ->
per-head sample (or argmax, set in weights/config.json) -> ddagent.spec.heads_to_buttons.
Every action comes from the network; no rule inspects the observation to change it.
Weights: weights/model.pt (plain tensor state_dict, loaded with weights_only=True) and
weights/config.json (model sizes + decoding), written by
`python -m agent.export_submission` (run from training/).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

SUBMISSION_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = SUBMISSION_DIR / "weights"
if str(SUBMISSION_DIR) not in sys.path:
    sys.path.insert(0, str(SUBMISSION_DIR))

from ddagent import spec as S  # noqa: E402
from ddagent.model import InferencePolicy, PolicyConfig  # noqa: E402

MODEL_FILE = "model.pt"
CONFIG_FILE = "config.json"
DECODE_MODES = ("sample", "argmax")


class DoomAgent:
    def __init__(self, observation_space, action_space, device: str):
        torch.set_num_threads(1)
        self.observation_space, self.action_space = observation_space, action_space
        self.device = torch.device("cuda" if device == "cuda" and torch.cuda.is_available() else "cpu")
        conf = json.loads((WEIGHTS_DIR / CONFIG_FILE).read_text(encoding="utf-8"))
        if conf.get("spec_version") != S.SPEC_VERSION:
            raise ValueError(f"weights were exported for spec {conf.get('spec_version')!r}, agent has {S.SPEC_VERSION!r}")
        self.decode = conf.get("decode", "sample")
        if self.decode not in DECODE_MODES:
            raise ValueError(f"decode must be one of {DECODE_MODES}, got {self.decode!r}")
        self.seed = int(conf.get("seed", 0))
        self.model = InferencePolicy(PolicyConfig.from_dict(conf["model"]))
        state = torch.load(WEIGHTS_DIR / MODEL_FILE, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()
        self.gen = torch.Generator(device="cpu")
        self.reset()
        with torch.no_grad():  # warm-up so the first act() is not the slow one
            self.model.step(self._tensors(self._zero_obs()), self.h)
        self.reset()

    def reset(self) -> None:
        self.h = self.model.initial_state(1, self.device)
        self.prev_action = np.zeros(S.N_HEADS, np.int64)
        self.gen.manual_seed(self.seed)

    def _zero_obs(self) -> dict[str, np.ndarray]:
        return {k: np.zeros(shape, dtype) for k, (shape, dtype) in S.OBS_SHAPES.items()}

    def _tensors(self, arrays: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
        return {k: torch.from_numpy(np.ascontiguousarray(arrays[k])).unsqueeze(0).to(self.device)
                for k in S.OBS_SHAPES}

    @torch.no_grad()
    def act(self, observation: dict) -> np.ndarray:
        arrays = S.obs_from_official(observation, self.prev_action)
        logits, self.h = self.model.step(self._tensors(arrays), self.h)
        heads = []
        for lg in logits:
            lg = lg[0].float().cpu()
            if self.decode == "argmax":
                heads.append(int(lg.argmax()))
            else:
                heads.append(int(torch.multinomial(torch.softmax(lg, -1), 1, generator=self.gen)))
        self.prev_action = np.asarray(heads, np.int64)
        return S.heads_to_buttons(self.prev_action).astype(np.int8)
