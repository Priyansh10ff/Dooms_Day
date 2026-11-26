"""Scripted teachers acting through the OFFICIAL `doom_env` wrapper (TRAINING-TIME ONLY).

The route teacher (teachers/controller.py) and the exploration teacher (teachers/explore.py)
were written for our old env (turn head in degrees per tic, run button, our info dict).
This module drives them unchanged through `doom_env.DoomEnv` and the official 9 buttons,
via the six spec heads of `official/spec.py` (move 3, strafe 3, turn 3, attack 2, use 2,
next_weapon 2). Everything here is PRIVILEGED labelling machinery; it is never imported by
`submission/` (tests/test_teachers_isolation.py).

Inputs the controllers need, and where they come from here:
  pose (pos_x, pos_y, angle)  env.privileged_state() (game variables)
  door_gaps                   sector ceiling - floor from env._game.get_state().sectors
  keys_held                   official vitals 8-13 (card or skull of a colour)
  monsters / projectiles      engine objects MATCHED to the official visible_entities rows
                              (enemy / projectile types), so the teacher reacts only to what
                              the student's observation shows; world positions then aim
  prev_action                 the executed spec-head action, in the controllers' own head
                              layout (head 5 = their speed head, always 0 here)

Turning (probe 2026-11-26, official env, frame skip 4): heading change per step of a held
turn button is 7.03 deg on the first step, 12.3 on the second, 14.06 from the third on;
releasing stops at once; switching direction keeps the fast rate. (The first one or two
steps after a reset turn less.) `TurnModel` predicts the change of pressing now, and the
controllers' 3-bin turn table is refreshed every decision to (0, -d/4, +d/4), so their own
"best bin" rule taps near the target and holds far from it.

USE comes from the controllers' state-based press rule (one edge on a closed door, never on
a moving or open one). Next weapon: one press edge while the selected weapon is not the
shotgun and shells > 0, at most every WEAPON_PRESS_GAP decisions and WEAPON_MAX_TRIES times.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from official import spec
from teachers.combat import CombatConfig, Sighting
from teachers.controller import ControllerConfig, TeacherController
from teachers.explore import KIND_DOOR, ExploreController
from teachers.use_label import door_gaps_of

FRAME_SKIP = 4
TURN_STEP_DEG = (7.03, 12.3, 14.06)     # change of step 1, 2, >=3 of a held turn
TURN_START_DEG = (1.0, 3.52)            # steps 0 and 1 after a reset (engine start lag)
WEAPON_SHOTGUN_SLOT = 3
WEAPON_FIST_SLOT = 1
WEAPON_PISTOL_SLOT = 2
WEAPON_PRESS_GAP = 12                   # decisions between two next-weapon presses
WEAPON_MAX_TRIES = 8
MATCH_TOL = 12.0                        # map units: entity row <-> engine object match
ENEMY_TYPES = (1, 2, 3)                 # official entity classes melee / hitscan / projectile
PROJECTILE_TYPE = 4
KEY_COLOURS = ("blue", "yellow", "red")
V_SEL_WEAPON, V_SEL_AMMO, V_BULLETS, V_SHELLS = 2, 3, 4, 5
V_KEYS = 8

# Aim with a 7-degree turn quantum: a 2.5-degree tolerance would oscillate around the target.
OFFICIAL_COMBAT = CombatConfig(aim_tol_min_deg=4.0, fire_turn_max_deg=8.0)
OFFICIAL_CONTROLLER = ControllerConfig(frame_skip=FRAME_SKIP, combat=OFFICIAL_COMBAT)


@dataclass
class TurnModel:
    """Predicted heading change (deg) of pressing a turn button now, from the executed history."""
    held: int = 0          # consecutive executed steps with a turn button down
    steps: int = 0         # executed steps since reset

    def reset(self) -> None:
        self.held, self.steps = 0, 0

    def expected(self) -> float:
        if self.steps < len(TURN_START_DEG):
            return TURN_START_DEG[self.steps]
        return TURN_STEP_DEG[min(self.held, len(TURN_STEP_DEG) - 1)]

    def update(self, executed_turn_head: int) -> None:
        self.held = self.held + 1 if int(executed_turn_head) != 0 else 0
        self.steps += 1

    def bins(self) -> tuple[float, float, float]:
        """Controller turn table: index 0 none, 1 left (+d deg, CCW), 2 right (-d deg).
        The controllers apply a heading change of -frame_skip * value."""
        d = self.expected() / FRAME_SKIP
        return (0.0, -d, d)


def keys_held_of(vitals: np.ndarray) -> dict[str, bool]:
    v = np.asarray(vitals)
    return {c: bool(v[V_KEYS + i] > 0.5 or v[V_KEYS + 3 + i] > 0.5) for i, c in enumerate(KEY_COLOURS)}


def visible_sightings(obs: dict, objects, px: float, py: float, ang_deg: float
                      ) -> tuple[list[Sighting], list[Sighting]]:
    """(monsters, projectiles): engine objects that match an official visible entity row of
    enemy / projectile class. Matching by the row's distance and relative angle."""
    ents = obs["visible_entities"]
    mask = np.asarray(ents["mask"]) > 0
    types = np.asarray(ents["entity_type"])
    feat = np.asarray(ents["features"], np.float64)
    want = mask & (np.isin(types, ENEMY_TYPES) | (types == PROJECTILE_TYPE))
    if not want.any() or objects is None:
        return [], []
    h = math.radians(ang_deg)
    cand = [o for o in objects if o.category != "Self"]
    if not cand:
        return [], []
    ox = np.array([o.position_x for o in cand])
    oy = np.array([o.position_y for o in cand])
    mons, proj, used = [], [], set()
    for i in np.flatnonzero(want):
        d = feat[i, 0] * 1024.0
        a = h + math.atan2(feat[i, 1], feat[i, 2])
        ex, ey = px + d * math.cos(a), py + d * math.sin(a)
        err = np.hypot(ox - ex, oy - ey)
        j = int(np.argmin(err))
        if err[j] > MATCH_TOL or j in used:
            continue
        used.add(j)
        o = cand[j]
        s = Sighting(int(o.id), str(o.name), float(o.position_x), float(o.position_y),
                     float(o.velocity_x), float(o.velocity_y), 1, 1, 1)
        (proj if int(types[i]) == PROJECTILE_TYPE else mons).append(s)
    return mons, proj


def teacher_info(env, obs: dict) -> dict:
    """The controllers' info dict from the official env (PRIVILEGED; labelling only)."""
    ps = env.privileged_state()
    st = env._game.get_state()
    x, y, ang = float(ps["x"]), float(ps["y"]), float(ps["angle"])
    mons, proj = visible_sightings(obs, None if st is None else st.objects, x, y, ang)
    import vizdoom as vd
    owned = env._game.get_game_variable(vd.GameVariable.WEAPON3) > 0
    return {"shotgun_owned": bool(owned), "pos_x": x, "pos_y": y, "angle": ang, "door_gaps": door_gaps_of(env._game),
            "keys_held": keys_held_of(obs["vitals"]), "monsters": mons, "projectiles": proj,
            "killcount": int(ps["kills"]), "damage_taken_total": float(ps["damage_taken"])}


class _OfficialMixin:
    """Shared plumbing: turn table refresh, prev_action translation, ammo, weapon switch."""

    def _off_reset(self) -> None:
        self.turn_model = TurnModel()
        self.vitals = np.zeros(spec.N_VITALS, np.float32)
        self.weapon_last = -10 ** 6
        self.weapon_tries = 0
        self.prev_exec = np.zeros(spec.N_HEADS, np.int64)
        self.n_dec = 0
        self.shotgun_owned = False

    def _ctrl_obs(self, obs: dict) -> dict:
        """prev_action in the controllers' layout (head 5 = speed): copy the controller's own
        last speed bit when the executed move heads equal its last label, so a clean step
        is never read as an override."""
        ex = self.prev_exec.copy()
        ll = self.last_label
        ex[5] = int(ll[5]) if ll is not None and np.array_equal(ex[:5], ll[:5]) else 0
        return {"prev_action": ex}

    def _has_ammo(self, obs: dict) -> bool:          # type: ignore[override]
        v = self.vitals
        return float(v[V_SEL_AMMO]) > 0.0 and int(round(float(v[V_SEL_WEAPON]))) != WEAPON_FIST_SLOT

    def _weapon_press(self) -> int:
        """Shotgun when owned and it has shells; off the fist when bullets remain."""
        v = self.vitals
        sel = int(round(float(v[V_SEL_WEAPON])))
        if self.shotgun_owned and float(v[V_SHELLS]) > 0:
            target = WEAPON_SHOTGUN_SLOT
        elif sel == WEAPON_FIST_SLOT and float(v[V_BULLETS]) > 0:
            target = WEAPON_PISTOL_SLOT
        else:
            return 0
        if sel == target:
            return 0
        if self.prev_exec[5] or self.n_dec - self.weapon_last < WEAPON_PRESS_GAP \
                or self.weapon_tries >= WEAPON_MAX_TRIES:
            return 0
        self.weapon_last = self.n_dec
        if not self._weapon_tries_on_exec():
            self.weapon_tries += 1
        return 1

    def _weapon_tries_on_exec(self) -> bool:
        """DAgger (cfg.student_driven): count next-weapon tries on EXECUTED presses, so labels
        the student ignores do not use up WEAPON_MAX_TRIES. Teacher-driven: count labels."""
        return bool(getattr(getattr(self, "cfg", None), "student_driven", False))

    def off_act(self, obs: dict, info: dict, base_act) -> np.ndarray:
        """One spec-head label (6,) int64 from the official observation."""
        self.vitals = np.asarray(obs["vitals"], np.float32)
        self.shotgun_owned = bool(info.get("shotgun_owned", False))
        self.turn_bins = self.turn_model.bins()
        a = base_act(self._ctrl_obs(obs), info)
        lab = np.asarray(a, np.int64).copy()
        lab[5] = self._weapon_press()
        self.n_dec += 1
        return lab

    def observe_executed(self, executed: np.ndarray) -> None:
        ex = np.asarray(executed, np.int64).reshape(spec.N_HEADS)
        self.prev_exec = ex.copy()
        self.turn_model.update(int(ex[2]))
        if ex[5] and self._weapon_tries_on_exec():
            self.weapon_tries += 1


class OfficialRouteTeacher(_OfficialMixin, TeacherController):
    def __init__(self, cfg: ControllerConfig = OFFICIAL_CONTROLLER, seed: int = 0) -> None:
        TeacherController.__init__(self, TurnModel().bins(), cfg, seed)

    def reset(self, route) -> None:            # type: ignore[override]
        TeacherController.reset(self, route)
        self._off_reset()

    def act(self, obs: dict, info: dict) -> np.ndarray:   # type: ignore[override]
        if "visible_entities" not in obs:
            return TeacherController.act(self, obs, info)
        return self.off_act(obs, info, lambda o, i: TeacherController.act(self, o, i))


class OfficialExploreTeacher(_OfficialMixin, ExploreController):
    """Exploration teacher. Lock knowledge: a door the player has seen is known locked with
    the colour of its lock (the official rays type a seen locked door as `locked_door`),
    replacing the old env's needs-key pulse."""

    def __init__(self, cfg: ControllerConfig = OFFICIAL_CONTROLLER, seed: int = 0) -> None:
        ExploreController.__init__(self, TurnModel().bins(), cfg, seed)
        self.spin_turn = 1                      # turn left

    def reset(self, xmap) -> None:             # type: ignore[override]
        self._off_reset()
        self._door_lock = {}
        L = xmap.use_lines
        for i in range(len(L)):
            if int(L.kind[i]) == KIND_DOOR and L.lock and L.lock[i]:
                self._door_lock[int(L.sector[i])] = L.lock[i]
        ExploreController.reset(self, xmap)

    def _learn_seen_locks(self) -> None:
        new = False
        for sec in self.kn.doors_seen:
            col = self._door_lock.get(int(sec))
            if col and self.kn.locked.get(int(sec)) != col:
                self.kn.locked[int(sec)] = col
                self.kn.version += 1
                self.locks_learned += 1
                new = True
        if new:
            self.use_lines = self._use_lines()
            self.dirty = True

    def act(self, obs: dict, info: dict) -> np.ndarray:   # type: ignore[override]
        if "visible_entities" not in obs:
            return ExploreController.act(self, obs, info)

        def base(o, i):
            self._learn_seen_locks()
            return ExploreController.act(self, o, i)
        return self.off_act(obs, info, base)
