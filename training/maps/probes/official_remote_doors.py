"""Verify batch-4 C features in the OFFICIAL wrapper (doom_env.make_env), map QA only.

For each chosen generated map (one engine at a time):
  * walking speed: hold MOVE_FORWARD, read vitals vel_forward (no run button);
  * every switch / walk-over door: stand before its near face, ray 0 (straight ahead)
    must read hit_type 2 (door); USE on it must NOT open it; then the trigger (USE the
    S1 switch, or walk across the W1 line) must raise the ceiling, after which ray 0
    passes through the doorway (no longer a door hit);
  * every damaging special: stand on a patch for 64 tics, health must drop.

QA only: it enables cheats (warp, give, god) and -nomonsters on the wrapper's own DoomGame by close() ->
add_game_args("+sv_cheats 1") -> init(), and steers with warp + turn buttons using
privileged position/angle. Nothing here is used in training or evaluation.

    python -m maps.probes.official_remote_doors maps/train/S3-train-197001.wad [...] --out x.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys

import numpy as np

from maps.qa.validate import REMOTE_SWITCH, REMOTE_WALK, load_map, wad_search
from maps.wad import NO_SIDE

FWD, BACK, SL, SR, TL, TR, ATK, USE, NXT = range(9)


def _act(**on):
    a = np.zeros(9, np.int8)
    for k in on:
        a[{"fwd": FWD, "use": USE, "tl": TL, "tr": TR}[k]] = 1
    return a


class Driver:
    def __init__(self, wad: str, ticks: int = 4200):
        from doom_env import make_env
        self.env = make_env(wad, "MAP01", episode_ticks=ticks, render_buffers=False)
        g = self.env._game
        g.close()
        g.add_game_args("+sv_cheats 1 -nomonsters")   # monsters do not affect door mechanics
        g.init()
        self.obs, _ = self.env.reset(seed=0)
        self.god(True)

    def god(self, on: bool):
        """Monsters must not end the probe; god mode is switched off for the damage test."""
        self.g.send_game_command("god")      # toggles
        self.step(_act())
        self.god_on = on

    @property
    def g(self):
        return self.env._game

    def step(self, a, n=1):
        for _ in range(n):
            self.obs, _, term, trunc, _ = self.env.step(a)
            if term or trunc:
                raise RuntimeError("episode ended during the probe")
        return self.obs

    def pose(self):
        p = self.env.privileged_state()
        return p["x"], p["y"], p["angle"]

    def warp(self, x, y):
        self.g.send_game_command(f"warp {x:.0f} {y:.0f}")
        self.step(_act())

    def face(self, deg):
        for _ in range(60):
            a = self.pose()[2]
            d = ((deg - a) + 180) % 360 - 180
            if abs(d) <= 4:
                return d
            self.step(_act(tl=1) if d > 0 else _act(tr=1))
            if abs(d) < 20:     # a held turn button accelerates; tap and settle
                self.step(_act())
        return d

    def stand_before(self, m, ld, dist=40.0, back=False):
        (x1, y1), (x2, y2) = m["vertices"][ld.v1], m["vertices"][ld.v2]
        L = math.hypot(x2 - x1, y2 - y1)
        nx, ny = (y2 - y1) / L, -(x2 - x1) / L
        if back:
            nx, ny = -nx, -ny
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        self.warp(mx + nx * dist, my + ny * dist)
        return self.face(math.degrees(math.atan2(-ny, -nx)) % 360)

    def ray0(self):
        r = self.obs["rays"]
        return int(r["hit_type"][0]), float(r["distance"][0]) * 1024.0

    def ceil(self, sec):
        return self.g.get_state().sectors[sec].ceiling_height

    def close(self):
        self.env.close()


def probe(wad: str, sidecar: dict) -> dict:
    m = load_map(wad)
    feats = sidecar.get("features") or {}
    sides, lines = m["sidedefs"], m["linedefs"]
    near = wad_search(m, use_triggers=False)["reached_sectors"]
    out = {"wad": wad, "doors": [], "hazards": [], "problems": []}
    d = Driver(wad)
    try:
        # walking speed in an open stretch: hold forward from the start
        # walking speed: from one end of the longest room, face along it, hold forward
        rooms = sidecar["graph"]["rooms"]
        hz_rooms = {h.get("room") for h in feats.get("hazards", [])}
        cand = [q for i, q in enumerate(rooms)
                if i != sidecar["graph"]["exit_room"] and i not in hz_rooms] or rooms
        r = max(cand, key=lambda q: max(q["w"], q["h"]))
        if r["w"] >= r["h"]:
            d.warp((r["x"] + 1) * 32, (r["y"] + r["h"] / 2) * 32)
            d.face(0.0)
        else:
            d.warp((r["x"] + r["w"] / 2) * 32, (r["y"] + 1) * 32)
            d.face(90.0)
        x0, y0, _ = d.pose()
        v = []
        for _ in range(12):
            d.step(_act(fwd=1))
            v.append(float(d.obs["vitals"][14]))
        x1, y1, _ = d.pose()
        out["walk_vel_forward_max"] = max(v)
        out["walk_test"] = {"room_len_units": max(r["w"], r["h"]) * 32, "tics": 48,
                            "units_moved": math.hypot(x1 - x0, y1 - y0), "vel_trace": v}
        for kind in ("switch_doors", "walk_doors"):
            for door in feats.get(kind, []):
                ds, tag = door["door_sector"], door["tag"]
                faces = [ld for ld in lines if ld.back != NO_SIDE and sides[ld.back].sector == ds]
                face = next((ld for ld in faces if sides[ld.front].sector in near), faces[0])
                r = {"kind": kind, "door_sector": ds, "tag": tag}
                for tries in range(3):     # warp can land a few units off; re-stand
                    r["face_err_deg"] = d.stand_before(m, face, dist=48.0)
                    d.step(_act())
                    r["ray0_closed"] = d.ray0()
                    if r["ray0_closed"][0] == 2:
                        break
                r["stand_tries"] = tries + 1
                h0 = d.ceil(ds)
                d.step(_act(use=1))
                d.step(_act(), 10)
                r["ray0_after_use_on_door"] = d.ray0()
                r["ceil_closed"], r["ceil_after_use_on_door"] = h0, d.ceil(ds)
                if kind == "switch_doors":
                    trig = next(ld for ld in lines if ld.tag == tag and ld.special in REMOTE_SWITCH)
                    d.stand_before(m, trig, dist=40.0)
                    d.step(_act(use=1))
                    d.step(_act(), 15)
                else:
                    trig = next(ld for ld in lines if ld.tag == tag and ld.special in REMOTE_WALK)
                    room_sec = sidecar["graph"]["room_sector"][door["trigger_room"]]
                    d.stand_before(m, trig, dist=48.0, back=sides[trig.front].sector != room_sec)
                    d.step(_act(fwd=1), 3)
                    d.step(_act(), 12)
                r["ceil_after_trigger"] = d.ceil(ds)
                for _ in range(3):
                    d.stand_before(m, face, dist=48.0)
                    d.step(_act())
                    r["ray0_after_trigger"] = d.ray0()
                    if r["ray0_after_trigger"][0] != 1 or r["ray0_after_trigger"][1] > 100:
                        break
                ok_closed = r["ray0_closed"][0] == 2
                ok_use = r["ceil_after_use_on_door"] == h0 and r["ray0_after_use_on_door"][0] == 2
                # open: ceiling up, and ray 0 now passes the doorway (it may hit a farther door)
                ok_open = r["ceil_after_trigger"] > h0 + 56 and (
                    r["ray0_after_trigger"][0] != 2
                    or r["ray0_after_trigger"][1] > r["ray0_closed"][1] + 32)
                r["ok"] = bool(ok_closed and ok_use and ok_open)
                if not r["ok"]:
                    out["problems"].append(f"{kind} {ds}: closed={ok_closed} use_noop={ok_use} "
                                           f"opened={ok_open}")
                out["doors"].append(r)
        d.god(False)
        seen = set()
        for h in feats.get("hazards", []):
            if h["special"] in seen:
                continue
            seen.add(h["special"])
            x1, y1, x2, y2 = h["rect"]
            d.g.send_game_command("give health")
            d.warp((x1 + x2) / 2, (y1 + y2) / 2)
            hp0 = float(d.obs["vitals"][0])
            d.step(_act(), 16)
            hp1 = float(d.obs["vitals"][0])
            out["hazards"].append({"special": h["special"], "damage_pct": h["damage_pct"],
                                   "health_before": hp0, "health_after_64_tics": hp1})
            if not hp1 < hp0:
                out["problems"].append(f"hazard special {h['special']} did no damage")
    finally:
        d.close()
    out["ok"] = not out["problems"]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("wads", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = []
    for w in a.wads:
        with open(w[:-4] + ".json", encoding="utf-8") as f:
            sc = json.load(f)
        try:
            r = probe(w, sc)
        except Exception as e:      # a probe failure is a result, not a crash
            r = {"wad": w, "ok": False, "problems": [f"probe error: {e!r}"], "doors": [], "hazards": []}
        print(json.dumps({k: r[k] for k in ("wad", "ok", "problems")}), flush=True)
        res.append(r)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    return 0 if all(r["ok"] for r in res) else 1


if __name__ == "__main__":
    sys.exit(main())
