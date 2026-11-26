"""Door mechanisms beyond USE doors (TRAINING-TIME ONLY; see teachers/__init__.py).

Batch 4 (maps/generator.py, map-forge) adds three things the route / explore teachers
must handle; this module finds them in a map's own WAD data (one place, so both teachers
agree):

  * REMOTE doors: a sector that is closed at map load (ceiling - floor <= 0) whose tag is
    the tag of a trigger line with a vanilla "door open" special:
      - SWITCH triggers (S1 / SR, pressed with USE on the switch line's front side);
      - WALK triggers (W1 / WR, fired when the player's centre crosses the line).
    The door's own faces carry no special, so USE at the door does nothing.
  * DECOYS: a sector closed at map load that is neither a USE door (special in
    maps.qa.validate.DOOR_SPECIALS on a face) nor the target of any trigger. It never
    opens: the route teacher never routes through it; the explore teacher, which cannot
    tell a decoy from a door by looking, presses USE once and writes it off.

Special numbers are the vanilla Doom linedef table (doomwiki "Linedef type"): door-open
actions only (close-only and lift specials are not doors and are ignored here).
`mechanisms_of` cross-checks against the generator's JSON record when it lists decoys or
links, and raises on a disagreement so a format change cannot pass silently.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from maps.wad import NO_SIDE

# vanilla door-open line specials by trigger (doomwiki "Linedef type", Doom 1.9)
SWITCH_DOOR_SPECIALS = frozenset({29, 63, 103, 111, 112, 114, 115, 61, 99, 133, 134, 135, 136, 137})
WALK_DOOR_SPECIALS = frozenset({2, 4, 86, 90, 105, 106, 108, 109})
# switch / walk specials that leave the door open for good (no re-close)
STAY_OPEN_SPECIALS = frozenset({2, 86, 103, 61, 106, 109, 112, 114, 99, 133, 134, 135, 136, 137})
CLOSED_AT_LOAD = 0           # ceiling - floor at or below this at load = closed sector


@dataclass(frozen=True)
class Trigger:
    line: int                    # linedef index
    kind: str                    # "switch" | "walk"
    special: int
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def mid(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0

    @property
    def normal(self) -> tuple[float, float]:
        """Unit normal toward the FRONT side (right of v1 -> v2, Doom side 0)."""
        dx, dy = self.x2 - self.x1, self.y2 - self.y1
        L = max(math.hypot(dx, dy), 1e-9)
        return dy / L, -dx / L


@dataclass
class Mechanisms:
    remote: dict[int, list[Trigger]] = field(default_factory=dict)   # door sector -> triggers
    decoys: frozenset[int] = frozenset()
    switch_lines: dict[int, Trigger] = field(default_factory=dict)  # line -> trigger (switch)

    @property
    def any(self) -> bool:
        return bool(self.remote or self.decoys)

    @property
    def remote_sectors(self) -> frozenset[int]:
        return frozenset(self.remote)

    def stays_open(self, sector: int) -> bool:
        return all(t.special in STAY_OPEN_SPECIALS for t in self.remote.get(sector, ()))


def mechanisms_of(m: dict, door_specials, record: dict | None = None) -> Mechanisms:
    """Remote doors, their triggers, and decoys of an unpacked map (module docstring)."""
    lines, sides, secs, verts = m["linedefs"], m["sidedefs"], m["sectors"], m["vertices"]
    use_doors = {sides[ld.back].sector for ld in lines
                 if ld.back != NO_SIDE and ld.special in door_specials}
    closed = {i for i, s in enumerate(secs) if s.ceil - s.floor <= CLOSED_AT_LOAD}
    by_tag: dict[int, list[int]] = {}
    for i, s in enumerate(secs):
        if s.tag:
            by_tag.setdefault(int(s.tag), []).append(i)
    remote: dict[int, list[Trigger]] = {}
    switch_lines: dict[int, Trigger] = {}
    for li, ld in enumerate(lines):
        kind = ("switch" if ld.special in SWITCH_DOOR_SPECIALS
                else "walk" if ld.special in WALK_DOOR_SPECIALS else None)
        if kind is None or not ld.tag:
            continue
        (x1, y1), (x2, y2) = verts[ld.v1], verts[ld.v2]
        t = Trigger(li, kind, int(ld.special), float(x1), float(y1), float(x2), float(y2))
        for s in by_tag.get(int(ld.tag), ()):
            if s in use_doors:
                continue
            remote.setdefault(s, []).append(t)
        if kind == "switch":
            switch_lines[li] = t
    decoys = frozenset(s for s in closed if s not in use_doors and s not in remote)
    mech = Mechanisms(remote, decoys, switch_lines)
    _cross_check(mech, record)
    return mech


def _cross_check(mech: Mechanisms, record: dict | None) -> None:
    """If the generator record lists decoys / remote doors by sector, they must match."""
    if not record:
        return
    for key in ("decoy_sectors", "decoys"):
        v = record.get(key)
        if isinstance(v, list) and v and all(isinstance(s, int) for s in v):
            if set(v) != set(mech.decoys):
                raise ValueError(f"record {key} {sorted(v)} != WAD decoys {sorted(mech.decoys)}")
    for key in ("remote_door_sectors",):
        v = record.get(key)
        if isinstance(v, list) and v and all(isinstance(s, int) for s in v):
            if set(v) != set(mech.remote):
                raise ValueError(f"record {key} {sorted(v)} != WAD remote doors {sorted(mech.remote)}")


def crossed_line(t: Trigger, x0: float, y0: float, x1: float, y1: float) -> bool:
    """True if the segment (x0, y0) -> (x1, y1) crosses trigger line t (walk trigger)."""
    def side(px, py):
        return (t.x2 - t.x1) * (py - t.y1) - (t.y2 - t.y1) * (px - t.x1)
    s0, s1 = side(x0, y0), side(x1, y1)
    if (s0 > 0) == (s1 > 0) or s0 == 0 and s1 == 0:
        return False
    # the crossing point must lie within the line's extent
    dx, dy = x1 - x0, y1 - y0
    ex, ey = t.x2 - t.x1, t.y2 - t.y1
    den = dx * ey - dy * ex
    if abs(den) < 1e-12:
        return False
    u = ((t.x1 - x0) * dy - (t.y1 - y0) * dx) / den
    return -1e-9 <= u <= 1.0 + 1e-9


def sector_faces(m: dict, sectors) -> list[tuple[int, int]]:
    """(linedef index, sector) for every two-sided line with exactly one side in `sectors`.
    The returned sector is the one in the set; the caller orients the face."""
    lines, sides = m["linedefs"], m["sidedefs"]
    out = []
    ss = set(sectors)
    for li, ld in enumerate(lines):
        if ld.back == NO_SIDE:
            continue
        a, b = sides[ld.front].sector, sides[ld.back].sector
        if (a in ss) != (b in ss):
            out.append((li, a if a in ss else b))
    return out


def face_rows(m: dict, sectors, kind: int, lock_of=None) -> list[tuple]:
    """use_label rows (x1, y1, x2, y2, kind, sector, lock) for the faces of `sectors`,
    each oriented so its FRONT faces away from the sector (toward the player)."""
    lines, sides, verts = m["linedefs"], m["sidedefs"], m["vertices"]
    rows = []
    for li, s in sector_faces(m, sectors):
        ld = lines[li]
        (x1, y1), (x2, y2) = verts[ld.v1], verts[ld.v2]
        lock = lock_of(s) if lock_of else None
        if sides[ld.back].sector == s:        # front side is the outside already
            rows.append((x1, y1, x2, y2, kind, s, lock))
        else:                                 # reverse so the outside is on the right
            rows.append((x2, y2, x1, y1, kind, s, lock))
    return rows


def trigger_points(t: Trigger, standoff: float) -> tuple[tuple[float, float], tuple[float, float]]:
    """(front point, back point): `standoff` units off the line's midpoint on each side."""
    (mx, my), (nx, ny) = t.mid, t.normal
    return (mx + nx * standoff, my + ny * standoff), (mx - nx * standoff, my - ny * standoff)


def as_array(ts) -> np.ndarray:
    return np.asarray([(t.x1, t.y1, t.x2, t.y2) for t in ts], np.float64).reshape(-1, 4)
