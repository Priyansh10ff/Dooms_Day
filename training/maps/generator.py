"""Seeded procedural map generator (our own design, written during the hackathon).

Pipeline for one map: (stage params, split, seed) ->
  1. layout: rectangular rooms grown as a tree from room 0 along straight corridors
     on a 32-unit lattice, every space separated from every other by at least one
     void cell (so no unintended openings), plus optional loop corridors;
  2. roles: start = room 0, exit = deepest leaf; for keyed stages a locked door on
     the start->exit path and the key in a side branch off that path;
  3. heights, textures, lights (per room / corridor, from the split's themes);
  4. rasterise to cells -> sector ids, trace cell-edge boundaries into linedefs
     (one-sided against void, two-sided between sectors), merge collinear runs;
  5. things (one player-1 start, key, monsters, pickups) on interior cells;
  6. pack as a vanilla Doom-format PWAD with empty node lumps (the engine builds
     nodes on load; probe in docs/reference/map-format.md).

Reproducibility: the RNG is `random.Random(int)` with the int derived by SHA-256 from
(GEN_VERSION, split, stage, seed, attempt). No set iteration order, no `hash()`, no
time. Same inputs give a byte-identical WAD (tested across two subprocesses).

Vanilla features only: DR doors (1), DR keyed doors (26/27/28), W1 exit (52), S1
exit switch (11), S1/W1 door open stay (103/2, C features). No ACS, no BEHAVIOR lump,
no MAPINFO.

C features (2026-11-26, Freedoom diagnosis cause C), each gated by a config key that
is absent from every older config, and drawing NO random numbers when absent, so every
earlier map still regenerates byte for byte (python -m maps.build_batch3 regen-check):
  * "decoys": [lo, hi]   closed door-looking sectors (floor == ceiling, door texture)
                         with no special and no tag, off a room wall into void: USE
                         there does nothing, nothing is behind them.
  * "switch_door_prob"   a normal tree-corridor door gets no USE special; an S1 switch
                         (103, open stay) with its sector tag sits on a room wall reachable
                         from the start without crossing that door or any gated door.
  * "walk_door_prob"     a normal tree-corridor door gets no USE special; the room/corridor
                         mouth on room a's side carries W1 open-stay (2) with its tag.
  * "min_remote_doors"   at least this many switch/walk doors per map.
Positions are recorded in the sidecar under "features" (FEATURE_VERSION).
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import deque
from dataclasses import asdict, dataclass, field

from maps import themes as T
from maps.wad import (ML_BLOCKING, ML_DONTPEGBOTTOM, ML_TWOSIDED, NO_SIDE, Linedef, Sector,
                      Sidedef, Thing, pack_map)

GEN_NAME = "doomsday-mapgen"
GEN_VERSION = "0.1.1"   # never bump casually: derive_seed hashes it (old maps change)
FEATURE_VERSION = "c2"  # version of the C features (sidecar only; not in the seed); c2 = + hazards
CELL = 32  # map units per lattice cell


class LayoutError(RuntimeError):
    """The sampled layout cannot satisfy the stage's constraints; retry with a new attempt."""


# ------------------------------------------------------------------ geometry types
@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    w: int
    h: int

    def cells(self):
        return [(i, j) for i in range(self.x, self.x + self.w) for j in range(self.y, self.y + self.h)]

    def grow(self, d: int) -> "Rect":
        return Rect(self.x - d, self.y - d, self.w + 2 * d, self.h + 2 * d)


@dataclass
class Corridor:
    a: int                 # room index (corridor floor follows room a)
    b: int
    rect: Rect
    axis: str              # "x": runs east-west, "y": runs north-south
    a_is_low: bool         # room a is at the low-coordinate end of the corridor
    loop: bool = False
    door: str | None = None   # None, "normal", or a key colour
    door_index: int = 0       # cell index along the axis, counted from room a's end
    # C features (batch 4; only set when the config enables them): a "normal" door with
    # no USE special, opened remotely by a switch ("switch") or a walk-over line
    # ("walk") through its sector tag.
    opener: str | None = None
    trigger_room: int | None = None
    switch_cands: tuple = ()


@dataclass
class SectorSpec:
    kind: str              # room | corridor | door | pad
    floor: int
    ceil: int
    floor_flat: str
    ceil_flat: str
    light: int
    wall: str
    owner: int             # room index or corridor index
    door_special: int = 0
    jamb: str = T.DOOR_TRACK
    tag: int = 0
    special: int = 0       # sector special (C features: damaging floor patches only)


@dataclass
class Plan:
    rooms: list[Rect]
    corridors: list[Corridor]
    start_room: int = 0
    exit_room: int = 0
    exit_kind: str = "pad"
    lock: int | None = None       # corridor index of the locked door
    lock_color: str | None = None
    key_room: int | None = None
    room_floor: list[int] = field(default_factory=list)
    features: dict = field(default_factory=dict)   # C features (sidecar "features")


# ------------------------------------------------------------------ seeding
def derive_seed(split: str, stage: str, seed: int, attempt: int) -> int:
    s = f"{GEN_NAME}|{GEN_VERSION}|{split}|{stage}|{seed}|{attempt}".encode()
    return int.from_bytes(hashlib.sha256(s).digest()[:8], "little")


def _rint(rng: random.Random, lo_hi) -> int:
    lo, hi = lo_hi
    return rng.randint(int(lo), int(hi))


# ------------------------------------------------------------------ layout
def _free(occ: set, cells) -> bool:
    return not any(c in occ for c in cells)


def _corridor_ring(rect: Rect, axis: str):
    if axis == "x":
        return [(i, rect.y - 1) for i in range(rect.x, rect.x + rect.w)] + \
               [(i, rect.y + rect.h) for i in range(rect.x, rect.x + rect.w)]
    return [(rect.x - 1, j) for j in range(rect.y, rect.y + rect.h)] + \
           [(rect.x + rect.w, j) for j in range(rect.y, rect.y + rect.h)]


def grow_tree(rng: random.Random, P: dict) -> tuple[list[Rect], list[Corridor], set]:
    n_rooms = _rint(rng, P["rooms"])
    rw, rh = _rint(rng, P["room_size"]), _rint(rng, P["room_size"])
    rooms = [Rect(0, 0, rw, rh)]
    corrs: list[Corridor] = []
    occ = set(rooms[0].cells())
    tries = 0
    while len(rooms) < n_rooms and tries < P["layout_tries"]:
        tries += 1
        parent = len(rooms) - 1 if rng.random() < P["chain_bias"] else rng.randrange(len(rooms))
        d = rng.choice("ENWS")
        cw, L = _rint(rng, P["corr_width"]), _rint(rng, P["corr_len"])
        w, h = _rint(rng, P["room_size"]), _rint(rng, P["room_size"])
        pr = rooms[parent]
        if d in "EW":
            if pr.h < cw + 2 or h < cw + 2:
                continue
            cy = rng.randint(pr.y + 1, pr.y + pr.h - 1 - cw)
            ny = rng.randint(cy + cw + 1 - h, cy - 1)
            if d == "E":
                corr, nx = Rect(pr.x + pr.w, cy, L, cw), pr.x + pr.w + L
            else:
                corr, nx = Rect(pr.x - L, cy, L, cw), pr.x - L - w
            child, axis, a_low = Rect(nx, ny, w, h), "x", d == "E"
        else:
            if pr.w < cw + 2 or w < cw + 2:
                continue
            cx = rng.randint(pr.x + 1, pr.x + pr.w - 1 - cw)
            nx = rng.randint(cx + cw + 1 - w, cx - 1)
            if d == "N":
                corr, ny = Rect(cx, pr.y + pr.h, cw, L), pr.y + pr.h + L
            else:
                corr, ny = Rect(cx, pr.y - L, cw, L), pr.y - L - h
            child, axis, a_low = Rect(nx, ny, w, h), "y", d == "N"
        if not _free(occ, child.grow(1).cells()):
            continue
        if not _free(occ, corr.cells()) or not _free(occ, _corridor_ring(corr, axis)):
            continue
        rooms.append(child)
        corrs.append(Corridor(parent, len(rooms) - 1, corr, axis, a_low))
        occ.update(child.cells())
        occ.update(corr.cells())
    if len(rooms) < P["rooms"][0]:
        raise LayoutError(f"placed {len(rooms)} rooms, need at least {P['rooms'][0]}")
    return rooms, corrs, occ


def add_loops(rng: random.Random, P: dict, rooms, corrs, occ, label: list[int],
              forbid: set[int]) -> None:
    """Extra corridors between rooms that face each other across a gap, only within the
    same component label and never touching a room in `forbid`."""
    n_added = 0
    pairs = [(i, j) for i in range(len(rooms)) for j in range(len(rooms)) if i != j]
    rng.shuffle(pairs)
    linked = {(c.a, c.b) for c in corrs} | {(c.b, c.a) for c in corrs}
    for i, j in pairs:
        if n_added >= P["max_loops"]:
            break
        if (i, j) in linked or i in forbid or j in forbid or label[i] != label[j]:
            continue
        if rng.random() >= P["loop_prob"]:
            continue
        a, b = rooms[i], rooms[j]
        cw = _rint(rng, P["corr_width"])
        if a.x + a.w < b.x and b.x - (a.x + a.w) <= P["corr_len"][1]:
            lo, hi = max(a.y, b.y) + 1, min(a.y + a.h, b.y + b.h) - 1 - cw
            if hi < lo:
                continue
            cy = rng.randint(lo, hi)
            corr, axis = Rect(a.x + a.w, cy, b.x - (a.x + a.w), cw), "x"
        elif a.y + a.h < b.y and b.y - (a.y + a.h) <= P["corr_len"][1]:
            lo, hi = max(a.x, b.x) + 1, min(a.x + a.w, b.x + b.w) - 1 - cw
            if hi < lo:
                continue
            cx = rng.randint(lo, hi)
            corr, axis = Rect(cx, a.y + a.h, cw, b.y - (a.y + a.h)), "y"
        else:
            continue
        if not _free(occ, corr.cells()) or not _free(occ, _corridor_ring(corr, axis)):
            continue
        corrs.append(Corridor(i, j, corr, axis, True, loop=True))
        linked |= {(i, j), (j, i)}
        occ.update(corr.cells())
        n_added += 1


def _adjacency(n: int, corrs, skip: int | None = None):
    adj = [[] for _ in range(n)]
    for k, c in enumerate(corrs):
        if k == skip:
            continue
        adj[c.a].append((c.b, k))
        adj[c.b].append((c.a, k))
    return adj


def bfs_path(n: int, corrs, src: int, dst: int, skip: int | None = None):
    """Room path (list of room indices) from src to dst, or None. Generator bookkeeping
    and map QA only; never used by the agent."""
    adj = _adjacency(n, corrs, skip)
    prev = {src: None}
    q = deque([src])
    while q:
        u = q.popleft()
        if u == dst:
            break
        for v, _ in adj[u]:
            if v not in prev:
                prev[v] = u
                q.append(v)
    if dst not in prev:
        return None
    path, u = [], dst
    while u is not None:
        path.append(u)
        u = prev[u]
    return path[::-1]


def _component(n, corrs, src, skip):
    adj = _adjacency(n, corrs, skip)
    seen, q = {src}, deque([src])
    while q:
        u = q.popleft()
        for v, _ in adj[u]:
            if v not in seen:
                seen.add(v)
                q.append(v)
    return seen


def make_plan(rng: random.Random, P: dict) -> tuple[Plan, set]:
    rooms, corrs, occ = grow_tree(rng, P)
    n = len(rooms)
    # depth over the tree (loops not yet added)
    depth = {0: 0}
    q = deque([0])
    adj = _adjacency(n, corrs)
    while q:
        u = q.popleft()
        for v, _ in adj[u]:
            if v not in depth:
                depth[v] = depth[u] + 1
                q.append(v)
    degree = [len(a) for a in adj]
    leaves = [r for r in range(1, n) if degree[r] == 1]
    if not leaves:
        raise LayoutError("no leaf room for the exit")
    dmax = max(depth[r] for r in leaves)
    exit_room = rng.choice([r for r in leaves if depth[r] == dmax])
    plan = Plan(rooms, corrs, 0, exit_room)
    label = [0] * n
    forbid = {exit_room}
    if P["keys"]:
        path = bfs_path(n, corrs, 0, exit_room)
        path_edges = [next(k for k, c in enumerate(corrs) if {c.a, c.b} == {path[i], path[i + 1]})
                      for i in range(len(path) - 1)]
        rng.shuffle(path_edges)
        chosen = None
        for k in path_edges:
            near = _component(n, corrs, 0, skip=k)
            c = corrs[k]
            near_room = c.a if c.a in near else c.b
            to_lock = bfs_path(n, corrs, 0, near_room, skip=k)
            cands = sorted(r for r in near if r not in to_lock and r != 0)
            if cands:
                leaf_c = [r for r in cands if degree[r] == 1]
                chosen = (k, rng.choice(leaf_c or cands), near)
                break
        if chosen is None:
            raise LayoutError("no side branch for the key off the start->lock path")
        k, key_room, near = chosen
        plan.lock, plan.key_room = k, key_room
        plan.lock_color = rng.choice(P["key_colors"])
        corrs[k].door = plan.lock_color
        label = [0 if r in near else 1 for r in range(n)]
        forbid = {exit_room}
    plan.exit_kind = rng.choice(P["exit_kinds"])
    # floors over the tree, then loops only where the step is walkable
    floor = [0] * n
    seen = {0}
    q = deque([0])
    while q:
        u = q.popleft()
        for v, _ in adj[u]:
            if v not in seen:
                seen.add(v)
                floor[v] = floor[u] + rng.choice(P["floor_steps"])
                q.append(v)
    plan.room_floor = floor
    n_tree = len(corrs)
    add_loops(rng, P, rooms, corrs, occ, label, forbid)
    corrs[n_tree:] = [c for c in corrs[n_tree:] if abs(floor[c.a] - floor[c.b]) <= 24]
    # doors
    for k, c in enumerate(corrs):
        if c.door is None and rng.random() < P["door_prob"]:
            c.door = "normal"
    if P["door_prob"] > 0 and not any(c.door == "normal" for c in corrs):
        free = [c for c in corrs if c.door is None]   # never overwrite the locked door
        if free:
            rng.choice(free).door = "normal"
    for c in corrs:
        length = c.rect.w if c.axis == "x" else c.rect.h
        c.door_index = rng.randrange(length)
    if P.get("switch_door_prob", 0) or P.get("walk_door_prob", 0) or P.get("min_remote_doors", 0):
        _assign_openers(rng, P, plan)
    return plan, occ


def _ungated_reach(n: int, corrs, src: int, skip: int) -> set:
    """Rooms reachable from src over corridors with no door or a plain USE door."""
    adj = [[] for _ in range(n)]
    for k, c in enumerate(corrs):
        if k != skip and (c.door is None or (c.door == "normal" and c.opener is None)):
            adj[c.a].append(c.b)
            adj[c.b].append(c.a)
    seen, q = {src}, deque([src])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                q.append(v)
    return seen


def _assign_openers(rng: random.Random, P: dict, plan: Plan) -> None:
    corrs = plan.corridors
    walk_p, sw_p = P.get("walk_door_prob", 0.0), P.get("switch_door_prob", 0.0)
    cands = [k for k, c in enumerate(corrs) if not c.loop and k != plan.lock]

    def length(c):
        return c.rect.w if c.axis == "x" else c.rect.h

    def make(c, kind):
        c.door, c.opener = "normal", kind
        if kind == "walk":
            c.door_index = rng.randint(1, length(c) - 1)   # leave a mouth before the door
            c.trigger_room = c.a

    for k in cands:
        c = corrs[k]
        if c.door != "normal":
            continue
        r = rng.random()
        if r < walk_p and length(c) >= 2:
            make(c, "walk")
        elif r < walk_p + sw_p:
            make(c, "switch")
    need = int(P.get("min_remote_doors", 0)) - sum(c.opener is not None for c in corrs)
    free = [k for k in cands if corrs[k].opener is None and corrs[k].door in (None, "normal")]
    rng.shuffle(free)
    for k in free:
        if need <= 0:
            break
        c = corrs[k]
        kinds = ["switch"] + (["walk"] if length(c) >= 2 else [])
        make(c, rng.choice(kinds))
        need -= 1
    for k, c in enumerate(corrs):
        if c.opener != "switch":
            continue
        reach = sorted(_ungated_reach(len(plan.rooms), corrs, plan.start_room, k))
        rng.shuffle(reach)
        c.switch_cands = tuple(reach)
    if int(P.get("min_remote_doors", 0)) > sum(c.opener is not None for c in corrs):
        raise LayoutError("could not place the minimum number of switch/walk-over doors")


# ------------------------------------------------------------------ raster
def _corridor_cells_by_index(c: Corridor):
    """Corridor cells grouped by index along the axis, index 0 at room a's end."""
    r = c.rect
    length = r.w if c.axis == "x" else r.h
    out = []
    for k in range(length):
        kk = k if c.a_is_low else length - 1 - k
        if c.axis == "x":
            out.append([(r.x + kk, j) for j in range(r.y, r.y + r.h)])
        else:
            out.append([(i, r.y + kk) for i in range(r.x, r.x + r.w)])
    return out


def rasterise(rng: random.Random, P: dict, plan: Plan, theme_names: tuple[str, ...]):
    theme = T.THEMES[rng.choice(theme_names)]
    alt_theme = T.THEMES[rng.choice(theme_names)]
    cells: dict = {}
    secs: list[SectorSpec] = []

    def pick(kind):
        th = alt_theme if rng.random() < P["alt_theme_prob"] else theme
        return rng.choice(th[kind])

    room_sec = []
    door_sec: dict = {}
    for i, r in enumerate(plan.rooms):
        f = plan.room_floor[i]
        secs.append(SectorSpec("room", f, f + rng.choice(P["room_heights"]), pick("floors"),
                               pick("ceils"), _rint(rng, P["light"]), pick("walls"), i))
        room_sec.append(len(secs) - 1)
        for cc in r.cells():
            cells[cc] = room_sec[-1]
    for k, c in enumerate(plan.corridors):
        fa, fb = plan.room_floor[c.a], plan.room_floor[c.b]
        ceil = max(fa, fb) + rng.choice(P["corr_heights"])
        light, wall, ff, cf = _rint(rng, P["light"]), pick("walls"), pick("floors"), pick("ceils")
        groups = _corridor_cells_by_index(c)
        if c.door is None:
            parts = [(groups, "corridor")]
        else:
            parts = [(groups[:c.door_index], "corridor"), ([groups[c.door_index]], "door"),
                     (groups[c.door_index + 1:], "corridor")]
        for gl, kind in parts:
            if not gl:
                continue
            if kind == "door":
                keyed = c.door != "normal"
                spec = SectorSpec("door", fa, fa, ff, cf, light, rng.choice(T.DOOR_TEXTURES), k,
                                  door_special=T.SPECIAL_KEYED[c.door] if keyed else T.SPECIAL_DOOR,
                                  jamb=T.KEY_JAMB[c.door] if keyed else T.DOOR_TRACK)
                if c.opener is not None:          # remote door: no USE special, tagged
                    spec.door_special = 0
                    spec.tag = 1 + sum(o.opener is not None for o in plan.corridors[:k])
                door_sec[k] = len(secs)
            else:
                spec = SectorSpec("corridor", fa, ceil, ff, cf, light, wall, k)
            secs.append(spec)
            for g in gl:
                for cc in g:
                    cells[cc] = len(secs) - 1
    # exit pad / switch inside the exit room
    er = plan.rooms[plan.exit_room]
    switch_edges: dict = {}
    pad_cells: list = []
    if plan.exit_kind == "pad":
        px = rng.randint(er.x + 1, er.x + er.w - 3)
        py = rng.randint(er.y + 1, er.y + er.h - 3)
        base = secs[room_sec[plan.exit_room]]
        secs.append(SectorSpec("pad", base.floor, base.ceil, rng.choice(T.EXIT_PAD_FLATS),
                               base.ceil_flat, min(255, base.light + 32), base.wall,
                               plan.exit_room))
        pad_cells = [(px, py), (px + 1, py), (px, py + 1), (px + 1, py + 1)]
        for cc in pad_cells:
            cells[cc] = len(secs) - 1
    else:
        sides = []
        for side in "NSEW":
            if side in "NS":
                yy = er.y + er.h - 1 if side == "N" else er.y
                out = yy + 1 if side == "N" else yy - 1
                for x in range(er.x + 1, er.x + er.w - 2):
                    if (x, out) not in cells and (x + 1, out) not in cells:
                        sides.append((side, x, yy))
            else:
                xx = er.x + er.w - 1 if side == "E" else er.x
                out = xx + 1 if side == "E" else xx - 1
                for y in range(er.y + 1, er.y + er.h - 2):
                    if (out, y) not in cells and (out, y + 1) not in cells:
                        sides.append((side, xx, y))
        if not sides:
            raise LayoutError("no free wall for the exit switch")
        side, a, b = rng.choice(sides)
        for t in (0, 1):
            if side == "N":
                switch_edges[("H", b + 1, a + t)] = "exit_switch"
            elif side == "S":
                switch_edges[("H", b, a + t)] = "exit_switch"
            elif side == "E":
                switch_edges[("V", a + 1, b + t)] = "exit_switch"
            else:
                switch_edges[("V", a, b + t)] = "exit_switch"
    if P.get("decoys") or any(c.opener for c in plan.corridors) or P.get("hazards"):
        plan.features = {"feature_version": FEATURE_VERSION, "decoys": [], "switch_doors": [],
                         "walk_doors": []}
        if P.get("decoys"):
            _place_decoys(rng, P, plan, cells, secs, room_sec, switch_edges)
        _place_openers(rng, plan, cells, secs, door_sec, switch_edges)
        if P.get("hazards"):
            plan.features["hazards"] = []
            _place_hazards(rng, P["hazards"], plan, cells, secs, room_sec, door_sec, pad_cells)
    return cells, secs, room_sec, switch_edges, pad_cells


# ------------------------------------------------------------------ C features
_NB8 = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx, dy) != (0, 0)]


def _wall_spots(r: Rect, width: int):
    """(side, a, b) wall runs of `width` cells along a room's inner boundary, away from
    the corners; for N/S a = first x, b = boundary row y; for E/W a = boundary column x,
    b = first y. Same convention as the exit switch."""
    out = []
    for side in "NSEW":
        if side in "NS":
            yy = r.y + r.h - 1 if side == "N" else r.y
            for x in range(r.x + 1, r.x + r.w - width):
                out.append((side, x, yy))
        else:
            xx = r.x + r.w - 1 if side == "E" else r.x
            for y in range(r.y + 1, r.y + r.h - width):
                out.append((side, xx, y))
    return out


def _spot_geometry(side: str, a: int, b: int, width: int):
    """Outside cells, boundary edge keys, line [x1, y1, x2, y2] in map units."""
    if side in "NS":
        out_row = b + 1 if side == "N" else b - 1
        line_y = b + 1 if side == "N" else b
        cells = [(a + t, out_row) for t in range(width)]
        edges = [("H", line_y, a + t) for t in range(width)]
        line = [a * CELL, line_y * CELL, (a + width) * CELL, line_y * CELL]
    else:
        out_col = a + 1 if side == "E" else a - 1
        line_x = a + 1 if side == "E" else a
        cells = [(out_col, b + t) for t in range(width)]
        edges = [("V", line_x, b + t) for t in range(width)]
        line = [line_x * CELL, b * CELL, line_x * CELL, (b + width) * CELL]
    return cells, edges, line


def _center(cells_list) -> list:
    xs = [c[0] for c in cells_list]
    ys = [c[1] for c in cells_list]
    return [(min(xs) + max(xs) + 1) * CELL / 2, (min(ys) + max(ys) + 1) * CELL / 2]


def _place_decoys(rng, P, plan: Plan, cells, secs, room_sec, switch_edges) -> None:
    lo, hi = P["decoys"]
    want = _rint(rng, (lo, hi))
    placed = 0
    for _ in range(8 * max(1, want)):
        if placed >= want:
            break
        ri = rng.randrange(len(plan.rooms))
        r = plan.rooms[ri]
        width = rng.choice((2, 3))
        room_cells = set(r.cells())
        spots = []
        for side, a, b in _wall_spots(r, width):
            dc, edges, _ = _spot_geometry(side, a, b, width)
            if any(e in switch_edges for e in edges):
                continue
            ok = all(c not in cells for c in dc) and all(
                (c[0] + dx, c[1] + dy) in room_cells or (c[0] + dx, c[1] + dy) in dc
                or (c[0] + dx, c[1] + dy) not in cells for c in dc for dx, dy in _NB8)
            if ok:
                spots.append((side, a, b))
        if not spots:
            continue
        side, a, b = rng.choice(spots)
        dc, edges, line = _spot_geometry(side, a, b, width)
        base = secs[room_sec[ri]]
        secs.append(SectorSpec("door", base.floor, base.floor, base.floor_flat, base.ceil_flat,
                               base.light, rng.choice(T.DOOR_TEXTURES), -1 - placed))
        for c in dc:
            cells[c] = len(secs) - 1
        plan.features["decoys"].append({"sector": len(secs) - 1, "room": ri, "side": side,
                                        "face_line": line, "center": _center(dc)})
        placed += 1
    if placed < lo:
        raise LayoutError(f"placed {placed} decoys, need at least {lo}")


def _mouth_edges(c: Corridor):
    """Boundary edges between room a and the first corridor cells (walk-over trigger)."""
    r = c.rect
    if c.axis == "x":
        coord = r.x if c.a_is_low else r.x + r.w
        return ([("V", coord, j) for j in range(r.y, r.y + r.h)],
                [coord * CELL, r.y * CELL, coord * CELL, (r.y + r.h) * CELL])
    coord = r.y if c.a_is_low else r.y + r.h
    return ([("H", coord, i) for i in range(r.x, r.x + r.w)],
            [r.x * CELL, coord * CELL, (r.x + r.w) * CELL, coord * CELL])


def _place_openers(rng, plan: Plan, cells, secs, door_sec, switch_edges) -> None:
    for k, c in enumerate(plan.corridors):
        if c.opener is None:
            continue
        ds = door_sec[k]
        tag = secs[ds].tag
        door_cells = [cc for cc, si in sorted(cells.items()) if si == ds]
        info = {"corridor": k, "door_sector": ds, "tag": tag, "door_center": _center(door_cells)}
        if c.opener == "walk":
            edges, line = _mouth_edges(c)
            for e in edges:
                switch_edges[e] = ("trig", T.SPECIAL_DOOR_W1_OPEN, tag, "-")
            info.update(trigger_room=c.trigger_room, trigger_line=line,
                        trigger_center=[(line[0] + line[2]) / 2, (line[1] + line[3]) / 2])
            plan.features["walk_doors"].append(info)
            continue
        tex = rng.choice(T.DOOR_SWITCHES)
        chosen = None
        for ri in c.switch_cands:
            spots = []
            for side, a, b in _wall_spots(plan.rooms[ri], 2):
                oc, edges, _ = _spot_geometry(side, a, b, 2)
                if any(e in switch_edges for e in edges) or any(o in cells for o in oc):
                    continue
                spots.append((side, a, b))
            if spots:
                chosen = (ri, rng.choice(spots))
                break
        if chosen is None:
            raise LayoutError(f"no free wall for the switch of door {k}")
        ri, (side, a, b) = chosen
        _, edges, line = _spot_geometry(side, a, b, 2)
        for e in edges:
            switch_edges[e] = ("sw", T.SPECIAL_DOOR_S1_OPEN, tag, tex)
        c.trigger_room = ri
        info.update(switch_room=ri, switch_line=line, switch_side=side, switch_texture=tex,
                    switch_center=[(line[0] + line[2]) / 2, (line[1] + line[3]) / 2])
        plan.features["switch_doors"].append(info)


def _place_hazards(rng, H: dict, plan: Plan, cells, secs, room_sec, door_sec, pad_cells) -> None:
    """Damaging floor patches (vanilla sector specials, e.g. 7 = 5%, 5 = 10% every 32 tics).

    * room patches: a size x size rectangle inside one room with `margin` (>= 2) clear
      cells to every wall, so a ring of floor at least 64 units wide surrounds it and the
      route can always walk round it (one patch per room, never on the exit pad);
    * corridor strips: one cell deep, the full corridor width, on a door-less tree or
      loop corridor at least `min_corridor_len` cells long, never at either mouth: the
      route crosses about one cell (32 units) of it.
    Things never land on or next to a patch (place_things gets the cells as used)."""
    names = sorted(H["specials"], key=int)
    weights = [H["specials"][k] for k in names]
    margin = max(2, int(H.get("margin", 2)))
    out = plan.features["hazards"]

    def new_sector(base: SectorSpec, owner: int) -> int:
        sp = int(rng.choices(names, weights)[0])
        secs.append(SectorSpec("hazard", base.floor, base.ceil, rng.choice(T.HAZARD_FLATS[sp]),
                               base.ceil_flat, base.light, base.wall, owner, special=sp))
        return len(secs) - 1

    order = list(range(len(plan.rooms)))
    rng.shuffle(order)
    want = _rint(rng, H.get("room_patches", (0, 0)))
    pads = set(pad_cells)
    for ri in order:
        if sum(h["where"] == "room" for h in out) >= want:
            break
        r = plan.rooms[ri]
        pw, ph = _rint(rng, H["size"]), _rint(rng, H["size"])
        if r.w - 2 * margin < pw or r.h - 2 * margin < ph:
            continue
        x0 = rng.randint(r.x + margin, r.x + r.w - margin - pw)
        y0 = rng.randint(r.y + margin, r.y + r.h - margin - ph)
        pc = [(x, y) for x in range(x0, x0 + pw) for y in range(y0, y0 + ph)]
        ring = [(x + dx, y + dy) for x, y in pc for dx, dy in _NB8]
        if any(cells.get(c) != room_sec[ri] or c in pads for c in pc + ring):
            continue
        si = new_sector(secs[room_sec[ri]], ri)
        for c in pc:
            cells[c] = si
        out.append({"sector": si, "where": "room", "room": ri, "special": secs[si].special,
                    "damage_pct": T.HAZARD_DAMAGE[secs[si].special], "flat": secs[si].floor_flat,
                    "cells": [x0, y0, pw, ph],
                    "rect": [x0 * CELL, y0 * CELL, (x0 + pw) * CELL, (y0 + ph) * CELL]})
    want_c = _rint(rng, H.get("corridor_strips", (0, 0)))
    min_len = max(3, int(H.get("min_corridor_len", 3)))
    cands = [k for k, c in enumerate(plan.corridors)
             if c.door is None and (c.rect.w if c.axis == "x" else c.rect.h) >= min_len]
    rng.shuffle(cands)
    for k in cands[:want_c]:
        c = plan.corridors[k]
        groups = _corridor_cells_by_index(c)
        idx = rng.randint(1, len(groups) - 2)
        base = secs[cells[groups[idx][0]]]
        si = new_sector(base, k)
        for cc in groups[idx]:
            cells[cc] = si
        xs, ys = [cc[0] for cc in groups[idx]], [cc[1] for cc in groups[idx]]
        out.append({"sector": si, "where": "corridor", "corridor": k, "special": secs[si].special,
                    "damage_pct": T.HAZARD_DAMAGE[secs[si].special], "flat": secs[si].floor_flat,
                    "cells": [min(xs), min(ys), max(xs) - min(xs) + 1, max(ys) - min(ys) + 1],
                    "rect": [min(xs) * CELL, min(ys) * CELL, (max(xs) + 1) * CELL, (max(ys) + 1) * CELL]})
    if len(out) < int(H.get("min_total", 0)):
        raise LayoutError(f"placed {len(out)} damage patches, need {H['min_total']}")


# ------------------------------------------------------------------ route estimate
# Optimal-route time estimate (map QA / tic-cap fit only; never used by the agent). Walking
# speed: the official action set has no run button; vanilla walking top speed is
# forwardmove 25 -> about 8.3 units/tic in theory, but MEASURED in the official wrapper
# (maps/probes/official_remote_doors.py, 19 maps): vel_forward 7.48-7.49 after 48 tics of
# MOVE_FORWARD, converging near 7.5. 7.5 is used.
WALK_UNITS_PER_TIC = 7.5
DOOR_WAIT_TICS = 35          # USE + door rising far enough to pass (about 1 s)
HAZARD_AVOID_TICS = 64.0     # search penalty per damaging cell (so the route avoids them)


def _edge_cells(edge, cells) -> list:
    ax, a, b = edge
    cand = [(b, a - 1), (b, a)] if ax == "H" else [(a - 1, b), (a, b)]
    return [c for c in cand if c in cells]


def route_estimate(plan: Plan, cells, secs, switch_edges, pad_cells, expected) -> dict:
    """Least-time walk start -> (key, triggers as needed) -> exit over the cell raster,
    8-neighbour, doors gated (keyed: key held; switch/walk: its trigger reached).
    QA bookkeeping only (tic-cap fit); never used by the agent."""
    import heapq
    door_kind: dict = {}
    for si, s in enumerate(secs):
        if s.kind == "door" and s.owner >= 0:
            c = plan.corridors[s.owner]
            if c.opener:
                door_kind[si] = ("remote", s.tag)
            else:
                door_kind[si] = ("key", 0) if c.door in T.KEY_JAMB else ("use", 0)
    tags = sorted({t for k, t in door_kind.values() if k == "remote"})
    bit = {t: 1 << i for i, t in enumerate(tags)}
    trig: dict = {}
    exits = set(pad_cells)
    for e, ov in switch_edges.items():
        if ov == "exit_switch":
            exits.update(_edge_cells(e, cells))
        elif isinstance(ov, tuple):
            for c in _edge_cells(e, cells):
                trig[c] = trig.get(c, 0) | bit[ov[2]]

    def cell_of(e):
        return (int(e["x"]) // CELL, int(e["y"]) // CELL)

    start = cell_of(next(e for e in expected if e["role"] == "start"))
    key = next((cell_of(e) for e in expected if e["role"] == "key"), None)
    hazard = {si for si, s in enumerate(secs) if s.kind == "hazard"}

    def ok(c, hk, m):
        si = cells.get(c)
        if si is None:
            return False
        d = door_kind.get(si)
        return d is None or d[0] == "use" or (d[0] == "key" and hk) or \
            (d[0] == "remote" and bool(m & bit[d[1]]))

    def enter(c, hk, m):
        return (hk or c == key), m | trig.get(c, 0)

    hk0, m0 = enter(start, False, 0)
    s0 = (start, hk0, m0)
    dist = {s0: 0.0}
    info = {s0: (0.0, 0, 0)}   # (pure tics, doors entered, hazard cells entered)
    pq = [(0.0, 0, s0)]
    n = 0
    goal = None
    while pq:
        d, _, st = heapq.heappop(pq)
        if d > dist.get(st, 1e18):
            continue
        c, hk, m = st
        if c in exits:
            goal = st
            break
        for dx, dy in _NB8:
            nc = (c[0] + dx, c[1] + dy)
            if not ok(nc, hk, m):
                continue
            if dx and dy and not (ok((c[0] + dx, c[1]), hk, m) and ok((c[0], c[1] + dy), hk, m)):
                continue
            step = (1.4142 if dx and dy else 1.0) * CELL / WALK_UNITS_PER_TIC
            into_door = cells[nc] in door_kind and cells[c] not in door_kind
            pure = step + (DOOR_WAIT_TICS if into_door else 0)
            haz = cells[nc] in hazard
            nst = (nc, *enter(nc, hk, m))
            nd = d + pure + (HAZARD_AVOID_TICS if haz else 0.0)
            if nd < dist.get(nst, 1e18):
                dist[nst] = nd
                t, ndoor, nh = info[st]
                info[nst] = (t + pure, ndoor + into_door, nh + haz)
                n += 1
                heapq.heappush(pq, (nd, n, nst))
    if goal is None:
        return {"reachable": False}
    t, ndoor, nh = info[goal]
    return {"reachable": True, "route_tics_est": round(t, 1),
            "route_units_est": round((t - ndoor * DOOR_WAIT_TICS) * WALK_UNITS_PER_TIC, 1),
            "doors_on_route": ndoor, "hazard_cells_on_route": nh,
            "walk_units_per_tic": WALK_UNITS_PER_TIC, "door_wait_tics": DOOR_WAIT_TICS}


# ------------------------------------------------------------------ trace
def trace(cells: dict, secs: list[SectorSpec], switch_edges: dict):
    """Cell-edge boundaries -> merged linedefs. Returns (vertices, linedefs, sidedefs)."""
    units = []  # (axis, coord, pos, front, back, special, override)
    for (x, y) in sorted(cells):
        s = cells[(x, y)]
        e, w, nn, so = cells.get((x + 1, y)), cells.get((x - 1, y)), cells.get((x, y + 1)), cells.get((x, y - 1))
        if e != s:
            units.append(("V", x + 1, y, s, e))       # A = west (s), B = east (e)
        if w is None:
            units.append(("V", x, y, None, s))
        if nn != s:
            units.append(("H", y + 1, x, s, nn))      # A = south (s), B = north (nn)
        if so is None:
            units.append(("H", y, x, None, s))
    recs = []
    for axis, coord, pos, a, b in units:
        if a is None or b is None:
            front, back = (a if b is None else b), None
        elif secs[b].kind == "door":
            front, back = a, b
        elif secs[a].kind == "door":
            front, back = b, a
        else:
            front, back = min(a, b), max(a, b)
        front_is_A = front == a
        special, override = 0, switch_edges.get((axis, coord, pos))
        if back is not None and secs[back].kind == "door":
            special = secs[back].door_special
        elif back is not None and "pad" in (secs[front].kind, secs[back].kind):
            special = T.SPECIAL_EXIT_W1
        if override == "exit_switch":
            special = T.SPECIAL_EXIT_S1
        elif isinstance(override, tuple):          # C features: ("sw"|"trig", special, tag, tex)
            special = override[1]
        recs.append(((axis, coord, front, back, special, override, front_is_A), pos))
    # merge contiguous runs with identical keys
    recs.sort(key=lambda r: (r[0][0], r[0][1], str(r[0][2:]), r[1]))
    runs = []
    for key, pos in recs:
        if runs and runs[-1][0] == key and runs[-1][2] == pos:
            runs[-1][2] = pos + 1
        else:
            runs.append([key, pos, pos + 1])
    # split runs at vertices used by other runs (no T-junctions)
    def ends(run):
        (axis, coord, *_), p0, p1 = run
        return [(p0, coord), (p1, coord)] if axis == "H" else [(coord, p0), (coord, p1)]
    endpoints = set()
    for r in runs:
        endpoints.update(ends(r))
    pieces = []
    for key, p0, p1 in runs:
        axis, coord = key[0], key[1]
        cuts = [p0] + [p for p in range(p0 + 1, p1)
                       if ((p, coord) if axis == "H" else (coord, p)) in endpoints] + [p1]
        for i in range(len(cuts) - 1):
            pieces.append((key, cuts[i], cuts[i + 1]))
    vid: dict = {}
    verts, lines, sides = [], [], []

    def v(pt):
        if pt not in vid:
            vid[pt] = len(verts)
            verts.append((pt[0] * CELL, pt[1] * CELL))
        return vid[pt]

    def side(sec_i, up, lo, mid):
        sides.append(Sidedef(0, 0, up, lo, mid, sec_i))
        return len(sides) - 1

    for (axis, coord, front, back, special, override, front_is_A), p0, p1 in pieces:
        # orientation: front sector on the right of v1 -> v2
        if axis == "V":   # A = west, B = east; front west -> go south, front east -> go north
            a_pt, b_pt = (coord, p0), (coord, p1)
            v1, v2 = (b_pt, a_pt) if front_is_A else (a_pt, b_pt)
        else:             # A = south, B = north; front south -> go east, front north -> go west
            a_pt, b_pt = (p0, coord), (p1, coord)
            v1, v2 = (a_pt, b_pt) if front_is_A else (b_pt, a_pt)
        fs = secs[front]
        tag = override[2] if isinstance(override, tuple) else 0
        if back is None:
            if override == "exit_switch":
                mid = T.EXIT_SWITCHES[0]
            elif isinstance(override, tuple) and override[0] == "sw":
                mid = override[3]
            elif fs.kind == "door":
                mid = fs.jamb
            else:
                mid = fs.wall
            flags = ML_BLOCKING | (ML_DONTPEGBOTTOM if fs.kind == "door" else 0)
            lines.append(Linedef(v(v1), v(v2), flags, special, tag, side(front, "-", "-", mid)))
        else:
            bs = secs[back]
            f_up = bs.wall if bs.kind == "door" else fs.wall
            fsd = side(front, f_up, fs.wall, "-")
            bsd = side(back, bs.wall, bs.wall, "-")
            lines.append(Linedef(v(v1), v(v2), ML_TWOSIDED, special, tag, fsd, bsd))
    return verts, lines, sides


# ------------------------------------------------------------------ things
def place_things(rng: random.Random, P: dict, plan: Plan, pad_cells, stage_has_monsters: bool):
    used: set = set(pad_cells)
    things: list[Thing] = []
    expected: list[dict] = []

    def interior(ri):
        r = plan.rooms[ri]
        return [(i, j) for i in range(r.x + 1, r.x + r.w - 1) for j in range(r.y + 1, r.y + r.h - 1)]

    def take(ri):
        free = [c for c in interior(ri)
                if all((c[0] + dx, c[1] + dy) not in used for dx in (-1, 0, 1) for dy in (-1, 0, 1))]
        if not free:
            raise LayoutError(f"no free cell in room {ri}")
        c = rng.choice(free)
        used.add(c)
        return c

    def put(c, ttype, role, room):
        ang = 45 * rng.randrange(8)
        things.append(Thing(c[0] * CELL + CELL // 2, c[1] * CELL + CELL // 2, ang, ttype, 7))
        expected.append({"type": ttype, "class": T.THING_CLASS[ttype], "role": role, "room": room,
                         "x": things[-1].x, "y": things[-1].y})

    put(take(plan.start_room), T.THING_PLAYER1, "start", plan.start_room)
    if plan.key_room is not None:
        card, skull = T.KEY_THINGS[plan.lock_color]
        put(take(plan.key_room), skull if rng.random() < P["skull_key_prob"] else card, "key",
            plan.key_room)
    if stage_has_monsters:
        others = [r for r in range(len(plan.rooms)) if r != plan.start_room]
        names = sorted(P["monster_weights"])
        weights = [P["monster_weights"][k] for k in names]
        for _ in range(_rint(rng, P["monsters"])):
            name = rng.choices(names, weights)[0]
            ri = rng.choice(others)
            put(take(ri), T.MONSTERS[name], "monster", ri)
    pk_names = sorted(P["pickup_weights"])
    pk_w = [P["pickup_weights"][k] for k in pk_names]
    for _ in range(_rint(rng, P["pickups"])):
        name = rng.choices(pk_names, pk_w)[0]
        ri = rng.randrange(len(plan.rooms))
        put(take(ri), T.PICKUPS[name], "pickup", ri)
    return things, expected


# ------------------------------------------------------------------ top level
def stage_params(gen_cfg: dict, split: str, stage: str) -> dict:
    """Merged parameters: defaults <- stage <- split overrides <- split/stage overrides."""
    P = json.loads(json.dumps(gen_cfg["defaults"]))
    P.update(gen_cfg["stages"][stage])
    sp = gen_cfg["splits"][split]
    P.update(sp.get("params", {}))
    P.update(sp.get("stage_params", {}).get(stage, {}))
    return P


def _corr_json(c: Corridor) -> dict:
    d = {"a": c.a, "b": c.b, "door": c.door, "loop": c.loop}
    if c.opener is not None:                       # C features only (older maps unchanged)
        d.update(opener=c.opener, trigger_room=c.trigger_room)
    return d


def generate(gen_cfg: dict, split: str, stage: str, seed: int, map_name: str = "MAP01",
             with_route: bool = False):
    """Return (lumps, record). Raises LayoutError after `max_attempts` failed attempts,
    with every attempt's error in the message."""
    P = stage_params(gen_cfg, split, stage)
    theme_names = tuple(gen_cfg["splits"][split]["themes"])
    errors = []
    for attempt in range(P["max_attempts"]):
        rng = random.Random(derive_seed(split, stage, seed, attempt))
        try:
            plan, _ = make_plan(rng, P)
            cells, secs, room_sec, switch_edges, pad_cells = rasterise(rng, P, plan, theme_names)
            verts, lines, sides = trace(cells, secs, switch_edges)
            hz = [c for c, si in sorted(cells.items()) if secs[si].kind == "hazard"]
            things, expected = place_things(rng, P, plan, list(pad_cells) + hz, P["monsters"][1] > 0)
            route = None
            rc = P.get("route_check")
            if rc or with_route:
                route = route_estimate(plan, cells, secs, switch_edges, pad_cells, expected)
            if rc:
                if not route["reachable"]:
                    raise LayoutError("route estimate: exit not reachable")
                if route["route_tics_est"] > rc["max_tics"]:
                    raise LayoutError(f"route estimate {route['route_tics_est']} tics > "
                                      f"{rc['max_tics']}")
                if route["hazard_cells_on_route"] > rc.get("max_hazard_cells", 2):
                    raise LayoutError(f"route crosses {route['hazard_cells_on_route']} damaging cells")
        except LayoutError as e:
            errors.append(f"attempt {attempt}: {e}")
            continue
        sectors = [Sector(s.floor, s.ceil, s.floor_flat, s.ceil_flat, s.light, s.special, s.tag)
                   for s in secs]
        lumps = pack_map(map_name, verts, lines, sides, sectors, things)
        record = {
            "generator": GEN_NAME, "generator_version": GEN_VERSION,
            "split": split, "stage": stage, "seed": seed, "attempt": attempt,
            "params": P, "themes": list(theme_names),
            "mods": [],
            "counts": {"rooms": len(plan.rooms), "corridors": len(plan.corridors),
                       "loops": sum(c.loop for c in plan.corridors),
                       "doors": sum(c.door == "normal" for c in plan.corridors),
                       "locked_doors": sum(c.door in T.KEY_JAMB for c in plan.corridors),
                       "sectors": len(sectors), "linedefs": len(lines), "things": len(things),
                       "monsters": sum(e["role"] == "monster" for e in expected),
                       "pickups": sum(e["role"] == "pickup" for e in expected)},
            "graph": {
                "rooms": [asdict(r) for r in plan.rooms],
                "corridors": [_corr_json(c) for c in plan.corridors],
                "start_room": plan.start_room, "exit_room": plan.exit_room,
                "exit_kind": plan.exit_kind, "lock": plan.lock, "lock_color": plan.lock_color,
                "key_room": plan.key_room,
                "room_sector": room_sec,
                "lock_door_sector": next((i for i, s in enumerate(secs)
                                          if s.kind == "door" and s.owner == plan.lock), None),
            },
            "things": expected,
            "failed_attempts": errors,
        }
        if route is not None:
            record["route"] = route
        if plan.features:
            f = plan.features
            record["features"] = f
            record["counts"].update(decoys=len(f["decoys"]), switch_doors=len(f["switch_doors"]),
                                    walk_doors=len(f["walk_doors"]))
            if "hazards" in f:
                record["counts"]["hazards"] = len(f["hazards"])
        return lumps, record
    raise LayoutError(f"{split}/{stage} seed {seed}: all {P['max_attempts']} attempts failed: "
                      + "; ".join(errors))
