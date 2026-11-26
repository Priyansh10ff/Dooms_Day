"""Batch 4 / C features: switch-opened and walk-over-opened doors, damaging floors,
route-time estimate, val2 refusal, official-env curriculum fields. Engine-free."""
from __future__ import annotations

import copy
import json
import os

import pytest

from curriculum.scheduler import CurriculumScheduler, EpisodeChoice
from maps import generator as G
from maps import loader as L
from maps.qa.validate import (REMOTE_SWITCH, REMOTE_WALK, check_record, plan_search,
                              remote_door_problems, remote_doors, wad_search)
from maps.wad import read_wad, unpack_map

ROOT = L.REPO_ROOT
B4 = os.path.join(ROOT, "maps", "gen_config_b4.json")


def _cfg():
    with open(B4, encoding="utf-8") as f:
        return json.load(f)


def _gen(stage="S2", k=1, split="train"):
    cfg = _cfg()
    key = "seed_base" if split == "train" else f"{split}_seed_base"
    lumps, rec = G.generate(cfg, split, stage, cfg["batch"][key][stage] + k)
    return lumps, rec


def _unpack(lumps):
    return unpack_map(lumps, "MAP01")


@pytest.fixture(scope="module")
def maps4():
    out = []
    for st in ("S1", "S2", "S3"):
        for k in range(1, 7):
            lumps, rec = _gen(st, k)
            out.append((_unpack(lumps), rec))
    return out


def test_b4_maps_pass_static_qa_and_have_remote_doors(maps4):
    n_sw = n_walk = n_hz = 0
    for m, rec in maps4:
        assert check_record(m, rec, None) == [], rec["seed"]
        f = rec["features"]
        assert f["decoys"] == []
        n_sw += len(f["switch_doors"])
        n_walk += len(f["walk_doors"])
        n_hz += len(f["hazards"])
        assert len(f["switch_doors"]) + len(f["walk_doors"]) >= 1
    assert n_sw and n_walk and n_hz


def test_remote_doors_have_no_use_special_and_are_tagged(maps4):
    for m, rec in maps4:
        remote, sw, walk = remote_doors(m)
        sides = m["sidedefs"]
        for ld in m["linedefs"]:
            if ld.back != 0xFFFF and sides[ld.back].sector in remote:
                assert ld.special == 0
        for d in rec["features"]["switch_doors"]:
            assert d["tag"] in sw and m["sectors"][d["door_sector"]].tag == d["tag"]
        for d in rec["features"]["walk_doors"]:
            assert d["tag"] in walk


def test_without_triggers_the_remote_doors_are_unreachable(maps4):
    """Negative test: zero every trigger special; the WAD search must no longer reach any
    remote door sector, and QA must report the missing trigger."""
    hit = 0
    for m, rec in maps4:
        remote, _, _ = remote_doors(m)
        m2 = copy.deepcopy(m)
        for ld in m2["linedefs"]:
            if ld.tag and (ld.special in REMOTE_SWITCH or ld.special in REMOTE_WALK):
                ld.special = 0
        w = wad_search(m2)
        assert not (set(remote) & w["reached_sectors"])
        assert any("no switch" in p or "no walk-over" in p or "remote doors in WAD" in p
                   for p in remote_door_problems(m2, rec))
        full = wad_search(m)
        assert set(remote) <= full["reached_sectors"]
        hit += 1
    assert hit


def test_plan_search_gates_remote_doors_by_trigger_room(maps4):
    fewer = 0
    for _, rec in maps4:
        p = plan_search(rec["graph"])
        assert p["exit_reachable"]
        assert p["rooms_reachable_without_triggers"] <= p["rooms_reachable"]
        fewer += p["rooms_reachable_without_triggers"] < p["rooms_reachable"]
        # a switch door's switch room is reachable without crossing that door
        for c in rec["graph"]["corridors"]:
            if c.get("opener") == "walk":
                assert c["trigger_room"] == c["a"]
    assert fewer


def test_hazards_are_vanilla_damage_specials_and_avoidable(maps4):
    for m, rec in maps4:
        for h in rec["features"]["hazards"]:
            sec = m["sectors"][h["sector"]]
            assert sec.special in (5, 7) and h["damage_pct"] in (5, 10)
            if h["where"] == "room":
                r = rec["graph"]["rooms"][h["room"]]
                x0, y0, w, hh = h["cells"]
                assert x0 >= r["x"] + 2 and x0 + w <= r["x"] + r["w"] - 2
                assert y0 >= r["y"] + 2 and y0 + hh <= r["y"] + r["h"] - 2
            else:
                assert min(h["cells"][2], h["cells"][3]) == 1   # one cell deep
        assert rec["route"]["hazard_cells_on_route"] <= 2
        for t in rec["things"]:
            for h in rec["features"]["hazards"]:
                x1, y1, x2, y2 = h["rect"]
                assert not (x1 <= t["x"] < x2 and y1 <= t["y"] < y2), (rec["seed"], t)


def test_route_estimate_fits_the_cap(maps4):
    cap = _cfg()["defaults"]["route_check"]["max_tics"]
    for _, rec in maps4:
        assert rec["route"]["reachable"]
        assert 0 < rec["route"]["route_tics_est"] <= cap


def test_b4_generation_is_deterministic():
    a, ra = _gen("S3", 3)
    b, rb = _gen("S3", 3)
    assert a == b and ra == rb


def test_c_feature_keys_default_off():
    """No C key in an old config -> no features, no hazards, no specials, no route."""
    with open(os.path.join(ROOT, "maps", "gen_config_b3.json"), encoding="utf-8") as f:
        cfg3 = json.load(f)
    lumps, rec = G.generate(cfg3, "train", "S2", 170001)
    m = _unpack(lumps)
    assert "features" not in rec and "route" not in rec
    assert all(s.special == 0 and s.tag == 0 for s in m["sectors"])
    assert not remote_doors(m)[0]


def test_every_listed_map_regenerates_byte_identically():
    from maps.build_batch3 import regen_check
    assert regen_check() == []


def test_val2_refused_in_training_and_disjoint():
    sp = L.load_splits()
    v2 = sp.data["splits"].get("val2", [])
    if not v2:
        pytest.skip("no val2 maps listed yet")
    e = v2[0]
    with pytest.raises((PermissionError, AssertionError)):
        L.resolve(e["id"], "train", sp)
    assert L.resolve(e["id"], "val", sp)
    hashes = [x["sha256"] for s in sp.data["splits"].values() for x in s]
    assert len(hashes) == len(set(hashes))
    b4 = next((b for b in sp.data["bundles"] if b["id"] == "train-all-b4"), None)
    if b4:
        assert not {x["id"] for x in v2} & set(b4["members"])


def test_b4_bundle_extends_b3_in_order():
    sp = L.load_splits()
    bs = {b["id"]: b for b in sp.data["bundles"]}
    if "train-all-b4" not in bs:
        pytest.skip("train-all-b4 not finalized yet")
    b3, b4 = bs["train-all-b3"], bs["train-all-b4"]
    assert b4["members"][:len(b3["members"])] == b3["members"]
    assert b4["lumps"][:len(b3["lumps"])] == b3["lumps"]
    new = b4["members"][len(b3["members"]):]
    by_id = {e["id"]: e for e in sp.data["splits"]["train"]}
    assert new and all(by_id[m]["batch"] == 4 for m in new)


# ---------------------------------------------------------------- curriculum
POOL = {"S0": [("DD0000", "a"), ("DD0001", "b")], "S1": [("DD0002", "c"), ("DD0003", "d")]}
BASE = {"stages": ["S0", "S1"],
        "promotion": {"threshold": {"S0": 0.5}, "window": 2, "count_replay_episodes": False},
        "replay": {"fraction": 0.3, "stage_weights": "uniform"}, "seed": 3}


def _official(cfg):
    c = copy.deepcopy(cfg)
    c["official_env"] = {"episode_ticks": {"min": 2100, "max": 4200, "step": 35}}
    return c


def _run(cfg, n=40):
    s = CurriculumScheduler(cfg, POOL)
    out = []
    for i in range(n):
        ch = s.next_episode()
        out.append(ch)
        s.record(ch, i % 3 != 0)
    return s, out


def test_episode_ticks_deterministic_in_range_and_do_not_change_map_choices():
    _, plain = _run(BASE)
    s, off = _run(_official(BASE))
    _, off2 = _run(_official(BASE))
    assert [c.episode_ticks for c in plain] == [None] * len(plain)
    assert [(c.stage, c.lump, c.replay) for c in plain] == [(c.stage, c.lump, c.replay) for c in off]
    ticks = [c.episode_ticks for c in off]
    assert ticks == [c.episode_ticks for c in off2]
    assert all(2100 <= t <= 4200 and (t - 2100) % 35 == 0 for t in ticks)
    assert len(set(ticks)) > 5
    s.bundle_path = "x.wad"
    assert s.official_env_args(off[0]) == {"wad": "x.wad", "map_name": off[0].lump,
                                           "episode_ticks": off[0].episode_ticks}


def test_episode_ticks_by_stage_and_state_roundtrip():
    cfg = _official(BASE)
    cfg["official_env"]["episode_ticks"]["by_stage"] = {"S0": {"min": 2100, "max": 2100}}
    s = CurriculumScheduler(cfg, POOL)
    ch = s.next_episode()
    assert ch.stage == "S0" and ch.episode_ticks == 2100
    sd = json.loads(json.dumps(s.state_dict()))
    s2 = CurriculumScheduler(cfg, POOL)
    s2.load_state_dict(sd)
    assert s2._pending[ch.episode] == ch
    # a state saved before the field existed still loads
    old = copy.deepcopy(sd)
    for c in old["pending"]:
        c.pop("episode_ticks")
    s3 = CurriculumScheduler(BASE, POOL)
    s3.load_state_dict(old)
    assert isinstance(next(iter(s3._pending.values())), EpisodeChoice)


def test_official_b4_config_selects_b4_bundle():
    with open(os.path.join(ROOT, "curriculum", "config_official_b4.json"), encoding="utf-8") as f:
        c = json.load(f)
    assert c["bundle_id"] == "train-all-b4"
    et = c["official_env"]["episode_ticks"]
    assert et["min"] == 2100 and et["max"] == 4200


def test_official_mapinfo_marks_remote_doors_as_unlocked_doors(tmp_path):
    """The official wrapper's door detection (doom_env.mapinfo, from line specials) sees
    every switch / walk-over door of a b4 map as a door (ray hit_type 2), lock 0."""
    mapinfo = pytest.importorskip("doom_env.mapinfo")
    from maps.wad import write_wad
    for st, k in (("S1", 1), ("S2", 2), ("S3", 3)):
        lumps, rec = _gen(st, k)
        p = tmp_path / f"{st}.wad"
        write_wad(str(p), lumps)
        mi = mapinfo.load_mapinfo(str(p), "MAP01")
        f = rec["features"]
        for d in f["switch_doors"] + f["walk_doors"]:
            assert mi.is_door(d["door_sector"]) and mi.lock(d["door_sector"]) == 0
        if rec["graph"]["lock_door_sector"] is not None:
            assert mi.lock(rec["graph"]["lock_door_sector"]) != 0
