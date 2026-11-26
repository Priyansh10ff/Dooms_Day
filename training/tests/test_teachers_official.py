"""Teachers driven through the official env (teachers/official_drive.py): engine-free tests."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from official import spec
from teachers.controller import turn_bin
from teachers.official_drive import (FRAME_SKIP, TURN_START_DEG, TURN_STEP_DEG, OfficialRouteTeacher,
                                     TurnModel, keys_held_of, visible_sightings)


def _model_after(executed_turns: list[int]) -> TurnModel:
    m = TurnModel()
    for t in executed_turns:
        m.update(t)
    return m


def test_turn_model_matches_probe() -> None:
    m = TurnModel()
    assert m.expected() == TURN_START_DEG[0]
    m = _model_after([0, 0])                      # past the start lag, nothing held
    assert m.expected() == TURN_STEP_DEG[0]       # a fresh tap: 7 deg
    m.update(1)
    assert m.expected() == TURN_STEP_DEG[1]
    m.update(1)
    assert m.expected() == TURN_STEP_DEG[2]
    m.update(2)                                   # direction switch keeps the fast rate
    assert m.expected() == TURN_STEP_DEG[2]
    m.update(0)                                   # release resets
    assert m.expected() == TURN_STEP_DEG[0]
    m.reset()
    assert m.expected() == TURN_START_DEG[0]


def test_turn_bins_sign_and_tap_threshold() -> None:
    bins = _model_after([0, 0]).bins()
    assert len(bins) == spec.HEAD_SIZES[2]
    # positive error = target to the left (counter-clockwise) -> head 1 (left)
    assert turn_bin(20.0, bins, FRAME_SKIP) == 1
    assert turn_bin(-20.0, bins, FRAME_SKIP) == 2
    assert turn_bin(3.0, bins, FRAME_SKIP) == 0      # under half a tap: no turn
    assert turn_bin(4.0, bins, FRAME_SKIP) == 1      # over half a tap: tap
    # the heading change the controller assumes for head 1 is +7.03 deg
    assert abs(-FRAME_SKIP * bins[1] - TURN_STEP_DEG[0]) < 1e-9


def test_keys_held_card_or_skull() -> None:
    v = np.zeros(spec.N_VITALS, np.float32)
    v[8] = 1          # blue card
    v[13] = 1         # red skull
    assert keys_held_of(v) == {"blue": True, "yellow": False, "red": True}


def _obj(i, name, x, y, cat="Monster"):
    return SimpleNamespace(id=i, name=name, category=cat, position_x=x, position_y=y,
                           velocity_x=0.0, velocity_y=0.0)


def _ents(rows):
    f = np.zeros((spec.MAX_ENTITIES, 5), np.float32)
    t = np.zeros(spec.MAX_ENTITIES, np.int64)
    m = np.zeros(spec.MAX_ENTITIES, np.int8)
    for k, (d, ang, typ) in enumerate(rows):
        f[k] = [d / 1024.0, np.sin(ang), np.cos(ang), 0, 0]
        t[k], m[k] = typ, 1
    return {"visible_entities": {"features": f, "entity_type": t, "mask": m}}


def test_visible_sightings_matches_rows_only() -> None:
    objs = [_obj(1, "DoomImp", 100.0, 0.0), _obj(2, "Zombieman", 0.0, 300.0),
            _obj(3, "Medikit", 50.0, 50.0, "Health"), _obj(9, "DoomPlayer", 0.0, 0.0, "Self")]
    # player at origin facing +x (angle 0). Row 0: imp straight ahead; row 1: health item;
    # row 2: an enemy row with no object near it (out of tolerance) -> dropped.
    obs = _ents([(100.0, 0.0, 3), (70.7, np.pi / 4, 5), (500.0, -1.0, 2)])
    mons, proj = visible_sightings(obs, objs, 0.0, 0.0, 0.0)
    assert [m.id for m in mons] == [1] and proj == []
    # the zombieman is not in view (no row) -> never a target
    assert all(m.id != 2 for m in mons)


def test_visible_sightings_deterministic_and_empty() -> None:
    objs = [_obj(1, "DoomImp", 100.0, 0.0)]
    obs = _ents([(100.0, 0.0, 3)])
    a = visible_sightings(obs, objs, 0.0, 0.0, 0.0)
    b = visible_sightings(obs, objs, 0.0, 0.0, 0.0)
    assert a == b
    assert visible_sightings(_ents([]), objs, 0.0, 0.0, 0.0) == ([], [])


def test_clean_step_is_not_an_override() -> None:
    t = OfficialRouteTeacher(seed=0)
    t._off_reset()
    t.last_label = np.array([1, 0, 1, 0, 0, 1], np.int64)     # controller label, speed 1
    t.observe_executed(np.array([1, 0, 1, 0, 0, 0], np.int64))  # executed spec heads (weapon 0)
    pa = t._ctrl_obs({})["prev_action"]
    assert np.array_equal(pa, t.last_label)
    t.observe_executed(np.array([2, 0, 0, 0, 0, 0], np.int64))  # a noise step differs
    assert not np.array_equal(t._ctrl_obs({})["prev_action"], t.last_label)


def test_switch_anchor_faces_the_switch_wall() -> None:
    from teachers.navigator import Anchor, NavConfig, _switch_anchor, _walk_standoff
    cfg = NavConfig()
    a = _switch_anchor({"switch_line": [224, 256, 224, 320], "switch_side": "E"}, 10, cfg)
    assert a.kind == "door_switch" and a.door_sector == 10
    assert (a.x, a.y) == (224 - cfg.switch_standoff, 288.0) and a.face == 0.0
    w = _switch_anchor({"switch_line": [0, 256, 0, 320], "switch_side": "W"}, 24, cfg)
    assert w.x == cfg.switch_standoff and w.face == 180.0
    # walk-over door approached from +x (travel -x), trigger at +48: stand-off moves inside it
    d = Anchor("door", -2140.0, 464.0, face=180.0, door_center=(-2192.0, 464.0), door_dir=(-1.0, 0.0))
    _walk_standoff(d, {"trigger_center": [-2144.0, 464.0]})
    assert -2192.0 < d.x < -2144.0 - 22.0     # within the stand-off tolerance, the trigger is crossed


def test_trigger_anchor_lies_beyond_the_trigger() -> None:
    from teachers.navigator import TRIGGER_BEYOND, _trigger_anchor
    a = _trigger_anchor({"door_center": [2480.0, -672.0], "trigger_center": [2624.0, -672.0]}, 24)
    assert a.kind == "walk_trigger" and a.door_sector == 24
    assert (a.x, a.y) == (2624.0 + TRIGGER_BEYOND, -672.0)


def test_collect_official_stage_episodes_and_exit_kind_filter() -> None:
    """--stage-episodes / --stage-exit-kind: per-stage episode counts; filtered stages keep only that exit kind."""
    from collections import Counter

    from teachers.collect_official import exit_kind_of, make_jobs, parse_args, train_maps
    cfg = parse_args("--teacher route --stages S0 S2 --batches 1 --episodes-per-map 2 "
                     "--stage-episodes S0=1 --stage-exit-kind S0=switch --noise 0.1 --clean-every 2".split())
    jobs = make_jobs(cfg)
    n_s0 = len(train_maps(("S0",), (1,), {"S0": "switch"}))
    n_s2 = len(train_maps(("S2",), (1,)))
    assert n_s0 > 0 and n_s2 > 0
    per = Counter(j.stage for j in jobs)
    assert per == {"S0": n_s0, "S2": 2 * n_s2}
    assert all(exit_kind_of(j.map_id) == "switch" for j in jobs if j.stage == "S0")
    assert {exit_kind_of(j.map_id) for j in jobs if j.stage == "S2"} <= {"switch", "pad"}
    assert len({j.episode for j in jobs}) == len(jobs)
    assert make_jobs(cfg) == jobs                                   # deterministic
