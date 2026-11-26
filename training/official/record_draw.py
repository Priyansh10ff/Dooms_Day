"""Pure drawing for official.record: one FrameInfo -> one (H, W, 3) uint8 BGR dashboard frame.

Display only; never on the path from observation to action. Panels: official rgb (upscaled),
ego-centric polar plot of the 64 rays coloured by hit type, the 30x40 screen the model sees,
per-head action probabilities with the chosen index, the sub-goal head's top mode, the value
line, vitals (health / armor / ammo / keys) and a header with the score components so far.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import spec as S

FONT = cv2.FONT_HERSHEY_SIMPLEX
LINE = cv2.LINE_AA
WHITE, GREY, DIM = (235, 235, 235), (150, 150, 150), (70, 70, 70)
# BGR per ray hit type: none, wall, door, locked, enemy, item
RAY_COLOURS: tuple[tuple[int, int, int], ...] = ((60, 60, 60), (210, 210, 210), (255, 200, 0), (200, 0, 255),
                                                 (40, 40, 255), (60, 220, 60))
RAY_NAMES = ("none", "wall", "door", "locked", "enemy", "item")
HEAD_LABELS: tuple[tuple[str, ...], ...] = (("-", "fwd", "back"), ("-", "left", "right"), ("-", "left", "right"),
                                            ("off", "ON"), ("off", "ON"), ("off", "ON"))
KEY_LABELS = ("BC", "YC", "RC", "BS", "YS", "RS")
KEY_COLOURS = ((255, 90, 40), (0, 220, 255), (40, 40, 255), (255, 90, 40), (0, 220, 255), (40, 40, 255))
V_HEALTH, V_ARMOR, V_AMMO, V_KEY0 = 0, 1, 3, 8


@dataclass(frozen=True)
class DrawConfig:
    width: int = 1280
    height: int = 720
    header_h: int = 56
    game_scale: int = 4                  # 160x120 -> 640x480
    margin: int = 12
    polar_size: int = 250
    model_screen_scale: int = 6          # 40x30 -> 240x180
    value_h: int = 150
    bg: tuple[int, int, int] = (22, 22, 26)


@dataclass
class FrameInfo:
    rgb: np.ndarray                      # (120, 160, 3) uint8 RGB, the official observation
    obs: dict                            # model arrays (spec.OBS_SHAPES) for this decision
    probs: list                          # 6 arrays, per-head probabilities
    action: np.ndarray                   # (6,) chosen head indices
    goal: tuple | None                   # (name, prob, all probs) or None
    values: list                         # value_ext history, last = this decision
    title: str
    step: int
    tic: int
    score: dict = field(default_factory=dict)   # privileged score tracker values (display only)
    banner: str | None = None


def _t(img: np.ndarray, s: str, xy: tuple[int, int], col=WHITE, scale: float = 0.5, th: int = 1) -> None:
    cv2.putText(img, s, xy, FONT, scale, col, th, LINE)


def draw_header(img: np.ndarray, fi: FrameInfo, dc: DrawConfig) -> None:
    cv2.rectangle(img, (0, 0), (dc.width, dc.header_h), (40, 40, 48), -1)
    _t(img, f"{fi.title}   step {fi.step}   tic {fi.tic}", (dc.margin, 22), WHITE, 0.6, 1)
    sc = fi.score
    comp = (f"exit {int(sc.get('exit', 0))}   keys {int(sc.get('keys', 0))}   doors {int(sc.get('doors', 0))}   "
            f"unlocked {int(sc.get('unlocked', 0))}   cells {int(sc.get('cells', 0))}   kills {int(sc.get('kills', 0))}")
    _t(img, comp, (dc.margin, 46), (120, 220, 255), 0.55, 1)
    _t(img, "score overlay: privileged, display only", (dc.width - 330, 46), GREY, 0.42)


def draw_game(img: np.ndarray, fi: FrameInfo, dc: DrawConfig) -> tuple[int, int]:
    big = cv2.resize(fi.rgb[:, :, ::-1], None, fx=dc.game_scale, fy=dc.game_scale, interpolation=cv2.INTER_NEAREST)
    y0, x0 = dc.header_h + dc.margin, dc.margin
    img[y0:y0 + big.shape[0], x0:x0 + big.shape[1]] = big
    _t(img, "official rgb (upscaled)", (x0 + 6, y0 + 18), WHITE, 0.45)
    return x0 + big.shape[1], y0 + big.shape[0]


def draw_polar(img: np.ndarray, fi: FrameInfo, x0: int, y0: int, dc: DrawConfig) -> None:
    n = dc.polar_size
    cv2.rectangle(img, (x0, y0), (x0 + n, y0 + n), (32, 32, 38), -1)
    cx, cy, rad = x0 + n // 2, y0 + n // 2 + 6, n // 2 - 18
    for f in (0.25, 0.5, 1.0):
        cv2.circle(img, (cx, cy), int(rad * f), DIM, 1, LINE)
    for s in (-1, 1):  # 90 degree field of view
        a = s * math.radians(45)
        cv2.line(img, (cx, cy), (int(cx - math.sin(a) * rad), int(cy - math.cos(a) * rad)), (90, 90, 50), 1, LINE)
    dist = np.asarray(fi.obs["rays_dist"], np.float32)
    typ = np.asarray(fi.obs["rays_type"], np.int64)
    for i in range(S.NUM_RAYS):
        a = i * 2.0 * math.pi / S.NUM_RAYS            # 0 = ahead, counter-clockwise = left
        r = math.sqrt(float(np.clip(dist[i], 0.0, 1.0))) * rad   # sqrt scale: near walls stay readable
        p = (int(cx - math.sin(a) * r), int(cy - math.cos(a) * r))
        col = RAY_COLOURS[int(typ[i]) if 0 <= typ[i] < len(RAY_COLOURS) else 0]
        cv2.line(img, (cx, cy), p, tuple(c // 3 for c in col), 1, LINE)
        cv2.circle(img, p, 3, col, -1, LINE)
    cv2.drawMarker(img, (cx, cy), (0, 255, 255), cv2.MARKER_TRIANGLE_UP, 10, 2)
    _t(img, "rays (ego, ahead = up, sqrt range)",(x0 + 6, y0 + 16), WHITE, 0.42)
    for j, name in enumerate(RAY_NAMES[1:]):
        _t(img, name, (x0 + 6 + j * 48, y0 + n - 6), RAY_COLOURS[j + 1], 0.38)


def draw_model_screen(img: np.ndarray, fi: FrameInfo, x0: int, y0: int, dc: DrawConfig) -> None:
    scr = np.asarray(fi.obs["screen"], np.uint8).transpose(1, 2, 0)[:, :, ::-1]
    big = cv2.resize(scr, None, fx=dc.model_screen_scale, fy=dc.model_screen_scale, interpolation=cv2.INTER_NEAREST)
    img[y0 + 22:y0 + 22 + big.shape[0], x0:x0 + big.shape[1]] = big
    _t(img, "model input screen 30x40", (x0, y0 + 16), WHITE, 0.42)


def draw_actions(img: np.ndarray, fi: FrameInfo, x0: int, y0: int, w: int) -> int:
    _t(img, "action heads (bar = probability, box = chosen)", (x0, y0 + 14), WHITE, 0.45)
    y = y0 + 26
    cell_w = (w - 100) // 3
    for hi, (name, _) in enumerate(S.HEADS):
        _t(img, name, (x0, y + 14), GREY, 0.42)
        for k, p in enumerate(fi.probs[hi]):
            bx = x0 + 100 + k * cell_w
            cv2.rectangle(img, (bx, y + 2), (bx + cell_w - 8, y + 18), (45, 45, 52), -1)
            cv2.rectangle(img, (bx, y + 2), (bx + int((cell_w - 8) * float(p)), y + 18), (90, 160, 90), -1)
            chosen = int(fi.action[hi]) == k
            if chosen:
                cv2.rectangle(img, (bx - 1, y + 1), (bx + cell_w - 7, y + 19), (0, 230, 255), 2)
            _t(img, f"{HEAD_LABELS[hi][k]} {float(p):.2f}", (bx + 4, y + 15), WHITE if chosen else GREY, 0.38)
        y += 22
    return y


def draw_goal(img: np.ndarray, fi: FrameInfo, x0: int, y0: int) -> int:
    if fi.goal is None:
        _t(img, "sub-goal head: none in this checkpoint", (x0, y0 + 16), GREY, 0.45)
        return y0 + 24
    name, p, _ = fi.goal
    _t(img, "sub-goal head:", (x0, y0 + 18), WHITE, 0.5)
    _t(img, f"{name.upper()}  p={p:.2f}", (x0 + 130, y0 + 18), (0, 200, 255), 0.6, 2)
    return y0 + 28


def draw_vitals(img: np.ndarray, fi: FrameInfo, x0: int, y0: int) -> None:
    v = fi.obs["vitals"] * S.VITALS_SCALE      # back to engine units for display
    hp, ar, am = float(v[V_HEALTH]), float(v[V_ARMOR]), float(v[V_AMMO])
    _t(img, f"health {hp:.0f}", (x0, y0 + 18), (80, 80, 255) if hp < 40 else (120, 255, 120), 0.55, 1)
    cv2.rectangle(img, (x0 + 110, y0 + 6), (x0 + 210, y0 + 20), (45, 45, 52), -1)
    cv2.rectangle(img, (x0 + 110, y0 + 6), (x0 + 110 + int(min(hp, 100)), y0 + 20), (80, 200, 80), -1)
    _t(img, f"armor {ar:.0f}   ammo {am:.0f}", (x0 + 225, y0 + 18), WHITE, 0.5)
    _t(img, "keys", (x0, y0 + 48), GREY, 0.45)
    for j, lab in enumerate(KEY_LABELS):
        held = float(v[V_KEY0 + j]) > 0.5
        bx = x0 + 48 + j * 30
        cv2.rectangle(img, (bx, y0 + 32), (bx + 26, y0 + 52), KEY_COLOURS[j] if held else DIM, -1 if held else 1)
        _t(img, lab, (bx + 3, y0 + 47), (0, 0, 0) if held else GREY, 0.36)


def draw_values(img: np.ndarray, fi: FrameInfo, x0: int, y0: int, w: int, h: int) -> None:
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (32, 32, 38), -1)
    vals = np.asarray(fi.values, np.float32)
    _t(img, f"value estimate  {vals[-1]:+.3f}" if len(vals) else "value estimate", (x0 + 6, y0 + 16), WHITE, 0.45)
    if len(vals) < 2:
        return
    lo, hi = float(vals.min()), float(vals.max())
    if hi - lo < 1e-6:
        hi = lo + 1e-6
    xs = np.linspace(x0 + 6, x0 + w - 6, len(vals))
    ys = y0 + h - 8 - (vals - lo) / (hi - lo) * (h - 32)
    pts = np.stack([xs, ys], 1).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [pts], False, (255, 180, 60), 2, LINE)
    _t(img, f"{hi:+.2f}", (x0 + w - 60, y0 + 30), GREY, 0.38)
    _t(img, f"{lo:+.2f}", (x0 + w - 60, y0 + h - 10), GREY, 0.38)


def draw_banner(img: np.ndarray, text: str, dc: DrawConfig) -> None:
    (tw, th), _ = cv2.getTextSize(text, FONT, 1.2, 3)
    x, y = (dc.width - tw) // 2, dc.height // 2
    cv2.rectangle(img, (x - 20, y - th - 20), (x + tw + 20, y + 20), (0, 0, 0), -1)
    _t(img, text, (x, y), (0, 230, 255), 1.2, 3)


def compose(fi: FrameInfo, dc: DrawConfig) -> np.ndarray:
    assert fi.rgb.shape == (120, 160, 3), f"rgb expected (120, 160, 3), got {fi.rgb.shape}"
    assert len(fi.probs) == S.N_HEADS, f"expected {S.N_HEADS} head probability arrays, got {len(fi.probs)}"
    img = np.empty((dc.height, dc.width, 3), np.uint8)
    img[:] = dc.bg
    draw_header(img, fi, dc)
    gx1, gy1 = draw_game(img, fi, dc)
    draw_values(img, fi, dc.margin, gy1 + dc.margin, gx1 - dc.margin, dc.height - gy1 - 2 * dc.margin)
    rx = gx1 + dc.margin * 2
    rw = dc.width - rx - dc.margin
    ry = dc.header_h + dc.margin
    draw_polar(img, fi, rx, ry, dc)
    draw_model_screen(img, fi, rx + dc.polar_size + dc.margin * 2, ry, dc)
    y = draw_goal(img, fi, rx, ry + dc.polar_size + 8)
    y = draw_actions(img, fi, rx, y + 4, rw)
    draw_vitals(img, fi, rx, y + 8)
    if fi.banner:
        draw_banner(img, fi.banner, dc)
    return img
