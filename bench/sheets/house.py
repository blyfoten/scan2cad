"""Invent a house: rooms, walls, doors and windows as a Plan in millimetres, y pointing up.

A layout only decides which rectangles are rooms. Walls follow from that: an edge with a room on one
side is an exterior wall, an edge with rooms on both sides an interior one. So any layout is closed.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from shapely.geometry import box
from shapely.ops import unary_union

from scan2cad.cad.dxf import iter_polygons
from scan2cad.cad.plan import Opening, Plan, Room, Wall

Rect = tuple[float, float, float, float]


@dataclass
class Locale:
    name: str
    grid: float  # splits and openings land on multiples of this
    exterior: list[float]
    bearing: list[float]
    partition: list[float]
    door_widths: list[float]
    entrance_widths: list[float]
    window_widths: list[float]
    rooms: dict[str, list[str]]


INCH = 25.4
LOCALES = {
    "se": Locale(
        "se", 100, [250, 300, 350, 400, 450], [145, 195], [70, 95, 120], [710, 810, 910], [1010, 1110],
        [600, 900, 1000, 1200, 1500, 1800],
        {"living": ["VARDAGSRUM", "ALLRUM"], "kitchen": ["KÖK", "KÖK/MATPLATS"], "bedroom": ["SOVRUM", "SOV 1", "SOV 2",
         "SOV 3", "GÄSTRUM"], "bath": ["WC/D", "BAD", "DUSCH/WC"], "laundry": ["TVÄTT", "GROVENTRÉ"],
         "hall": ["HALL"], "office": ["KONTOR", "ARBETSRUM"], "storage": ["KLK", "FÖRRÅD", "KLÄDVÅRD"],
         "garage": ["GARAGE", "VERKSTAD"]}),
    "en": Locale(
        "en", 50, [250, 300, 325, 350], [150, 200], [75, 100, 125], [726, 762, 826], [926, 1000],
        [600, 900, 1200, 1350, 1800],
        {"living": ["Living Room", "Lounge"], "kitchen": ["Kitchen", "Kitchen / Diner"], "bedroom": ["Bedroom 1",
         "Bedroom 2", "Bedroom 3", "Guest Room"], "bath": ["Bathroom", "Shower Room", "WC"], "laundry": ["Utility"],
         "hall": ["Hall"], "office": ["Study"], "storage": ["Store", "Cupboard"], "garage": ["Garage", "Workshop"]}),
    "us": Locale(
        "us", 6 * INCH, [6.5 * INCH, 8 * INCH, 10 * INCH], [6.5 * INCH], [4.5 * INCH], [28 * INCH, 30 * INCH, 32 * INCH],
        [36 * INCH], [24 * INCH, 36 * INCH, 48 * INCH, 60 * INCH, 72 * INCH],
        {"living": ["LIVING RM", "GREAT RM"], "kitchen": ["KITCHEN"], "bedroom": ["BEDRM 1", "BEDRM 2", "MASTER BEDRM"],
         "bath": ["BATH", "MASTER BATH"], "laundry": ["LAUNDRY"], "hall": ["HALL"], "office": ["DEN", "OFFICE"],
         "storage": ["CLOSET", "STORAGE"], "garage": ["GARAGE", "SHOP"]}),
}


@dataclass
class Space:
    """A room as built: `clear` is the rectangle between its wall faces."""

    kind: str
    name: str
    clear: Rect
    doors: list[str] = field(default_factory=list)

    @property
    def area(self) -> float:
        return (self.clear[2] - self.clear[0]) * (self.clear[3] - self.clear[1]) / 1e6


@dataclass
class House:
    plan: Plan
    spaces: list[Space]
    locale: Locale
    layout: str


# --- which rectangles are rooms --------------------------------------------------------------------


def _row(rng: random.Random, x0: float, x1: float, wants: list[tuple[str, float]], grid: float) -> list[tuple[str, float, float]]:
    """Share a stretch between rooms, roughly in proportion to the widths they want."""
    k = (x1 - x0) / sum(w for _, w in wants)
    out, x, at = [], x0, x0
    for i, (kind, w) in enumerate(wants):
        x += w * k
        end = x1 if i == len(wants) - 1 else round(x / grid) * grid
        out.append((kind, at, end))
        at = end
    return out


def _fill(rng: random.Random, length: float, first: list[tuple[str, float]], extra: list[tuple[str, float]]) -> list[tuple[str, float]]:
    """Rooms for a row: the ones it must have, then more while there is space."""
    row = [(k, w * rng.uniform(0.9, 1.15)) for k, w in first]
    for k, w in rng.sample(extra, len(extra)):
        if sum(v for _, v in row) + w * 0.9 <= length:
            row.append((k, w))
    rng.shuffle(row)
    return row


def _cells(rng: random.Random, layout: str, W: float, D: float, grid: float) -> list[tuple[str, Rect]]:
    snap = lambda v: round(v / grid) * grid  # noqa: E731
    cells: list[tuple[str, Rect]] = []
    row = lambda y0, y1, x0, x1, rooms: cells.extend(  # noqa: E731
        (k, (a, y0, b, y1)) for k, a, b in _row(rng, x0, x1, rooms, grid))
    if layout == "compact":
        y = snap(D * rng.uniform(0.48, 0.6))
        row(0, y, 0, W, _fill(rng, W, [("living", 4600), ("kitchen", 3400)], [("bedroom", 3000)]))
        row(y, D, 0, W, _fill(rng, W, [("bedroom", 3300), ("bath", 2300), ("hall", 2200)], [("bedroom", 3000)]))
        return cells
    y0 = snap(D * rng.uniform(0.42, 0.5))
    y1 = snap(y0 + rng.uniform(1350, 1900))
    right = W
    if layout == "endroom":  # the living room takes one whole end of the house
        right = snap(W - rng.uniform(4300, 5300))
        cells.append(("living", (right, 0, W, D)))
        south = _fill(rng, right, [("kitchen", 3700)], [("bedroom", 3100), ("office", 2700), ("laundry", 2200)])
    else:
        south = _fill(rng, W, [("living", 5000), ("kitchen", 3700)], [("office", 2800), ("laundry", 2200), ("bedroom", 3200)])
    row(0, y0, 0, right, south)
    cells.append(("hall", (0, y0, right, y1)))
    row(y1, D, 0, right, _fill(rng, right, [("bedroom", 3200), ("bath", 2300)],
                               [("bedroom", 3000), ("bedroom", 2900), ("storage", 1600), ("laundry", 2100)]))
    if layout == "wing":  # an extra part in front of one of the rooms
        depth, kind = snap(rng.uniform(3400, 5200)), rng.choice(["garage", "living", "bedroom"])
        west = rng.random() < 0.5
        host = min((c for c in cells if c[1][1] == 0), key=lambda c: c[1][0] if west else -c[1][2])[1]
        width = max(host[2] - host[0], snap(rng.uniform(3600, 5200)))
        cells.append((kind, (0, -depth, width, 0) if west else (W - width, -depth, W, 0)))
    return cells


# --- walls and openings ----------------------------------------------------------------------------


def _walls(rng: random.Random, cells: list[tuple[str, Rect]], loc: Locale) -> list[Wall]:
    t_ext, t_part, t_bear = rng.choice(loc.exterior), rng.choice(loc.partition), rng.choice(loc.bearing)
    long_bearing = rng.random() < 0.7
    walls: list[Wall] = []
    for axis in (0, 1):  # 0: walls at constant x, 1: at constant y
        other = 1 - axis
        for c in sorted({r[i] for _, r in cells for i in (axis, axis + 2)}):
            cuts = sorted({r[i] for _, r in cells for i in (other, other + 2)})
            runs: list[list] = []
            for lo, hi in zip(cuts, cuts[1:]):
                mid = (lo + hi) / 2
                sides = [sum(r[axis + side] == c and r[other] < mid < r[other + 2] for _, r in cells) for side in (0, 2)]
                if not any(sides):
                    continue
                exterior = not all(sides)
                if runs and runs[-1][1] == lo and runs[-1][2] == exterior:
                    runs[-1][1] = hi
                else:
                    runs.append([lo, hi, exterior])
            outside = any(r[2] for r in runs)
            for lo, hi, exterior in runs:
                # Where an outer wall continues indoors (the way into a wing) it keeps its thickness.
                t = t_ext if outside else t_bear if axis == 1 and long_bearing else t_part
                a, b = ((c, lo), (c, hi)) if axis == 0 else ((lo, c), (hi, c))
                walls.append(Wall(f"{'E' if exterior else 'I'}{len(walls)}", a, b, t, exterior))
    return walls


class _Openings:
    def __init__(self, rng: random.Random, plan: Plan, loc: Locale):
        self.rng, self.plan, self.loc = rng, plan, loc

    def _wall_between(self, a: Rect, b: Rect | None, side: int) -> tuple[Wall, float, float] | None:
        """Wall on `side` (0 west, 1 south, 2 east, 3 north) of clear rect a, and the stretch b shares."""
        axis = side % 2
        lo, hi = a[1 - axis], a[3 - axis]
        if b is not None:
            lo, hi = max(lo, b[1 - axis]), min(hi, b[3 - axis])
        for w in self.plan.walls:
            if (w.a[axis] == w.b[axis]) and abs(abs(w.a[axis] - a[side]) - w.thickness / 2) < 1 and \
                    w.exterior == (b is None) and w.a[1 - axis] < (lo + hi) / 2 < w.b[1 - axis]:
                return w, max(lo, w.a[1 - axis]), min(hi, w.b[1 - axis])
        return None

    def add(self, kind: str, a: Space, b: Space | None, side: int, width: float, inwards: bool = True,
            centred: bool = False) -> bool:
        found = self._wall_between(a.clear, b.clear if b else None, side)
        if not found:
            return False
        wall, lo, hi = found
        axis = side % 2
        start = wall.a[1 - axis]
        gap = 100 if kind == "door" else 250
        blocked = [(p[1 - axis], w.thickness / 2 + 80) for w in self.plan.walls if w is not wall
                   for p in (w.a, w.b) if abs(p[axis] - wall.a[axis]) < 1]
        blocked += [(start + o.offset, o.width / 2 + 250) for o in self.plan.openings if o.wall == wall.id]
        half = width / 2
        for attempt in range(40):
            if hi - lo < width + 2 * gap:
                return False
            c = (lo + hi) / 2 if centred and attempt == 0 else self.rng.uniform(lo + gap + half, hi - gap - half)
            step = self.loc.grid / 10 if self.loc.name != "us" else 3 * INCH
            c = round(c / step) * step
            if c - half < lo + gap - step or c + half > hi - gap + step:
                continue
            if all(abs(c - p) > half + r for p, r in blocked):
                into_a = 1 if side in (0, 3) else -1  # is room a on the wall's right-hand side?
                swing = -into_a if inwards else into_a
                self.plan.openings.append(Opening(f"O{len(self.plan.openings)}", kind, wall.id, c - start, width,
                                                  swing=swing, hinge_at_start=self.rng.random() < 0.5,
                                                  frame_width=45.0 if kind == "door" else 0.0))
                a.doors.append(self.plan.openings[-1].id)
                if b:
                    b.doors.append(self.plan.openings[-1].id)
                return True
        return False


def _neighbours(a: Rect, b: Rect) -> int | None:
    """Side of a that b lies on, if they share enough wall for a door."""
    for side in range(4):
        axis = side % 2
        gap = (a[side] - b[side + 2]) if side < 2 else (b[side - 2] - a[side])
        if 0 < gap < 500 and min(a[3 - axis], b[3 - axis]) - max(a[1 - axis], b[1 - axis]) > 1000:
            return side
    return None


def _place_openings(rng: random.Random, plan: Plan, spaces: list[Space], loc: Locale) -> None:
    put = _Openings(rng, plan, loc)
    rank = {"hall": 0, "living": 1, "kitchen": 2, "laundry": 4, "office": 5, "bedroom": 5, "garage": 7, "storage": 8, "bath": 9}
    # Kitchens are often open to the living room.
    for a in spaces:
        for b in spaces:
            if (a.kind, b.kind) == ("kitchen", "living") and (side := _neighbours(a.clear, b.clear)) is not None:
                put.add("opening", a, b, side, round(rng.uniform(1400, 2000) / loc.grid) * loc.grid)
    # Grow a tree of doors from the hall, so that every room can be reached.
    reached = [min(spaces, key=lambda s: rank[s.kind])]
    while len(reached) < len(spaces):
        ways = [(rank[a.kind], rng.random(), a, b) for a in reached for b in spaces
                if b not in reached and _neighbours(b.clear, a.clear) is not None]
        for _, _, a, b in sorted(ways, key=lambda w: w[:2]):
            if set(a.doors) & set(b.doors):
                reached.append(b)
                break
            width = rng.choice(loc.door_widths[:2] if b.kind in ("bath", "storage") else loc.door_widths)
            if put.add("door", b, a, _neighbours(b.clear, a.clear), width, inwards=b.kind not in ("bath", "storage")):
                reached.append(b)
                break
        else:
            break  # nothing more fits; a sealed cupboard is no problem for a test drawing
    outside = lambda s: [d for d in rng.sample(range(4), 4) if put._wall_between(s.clear, None, d)]  # noqa: E731
    for s in sorted(spaces, key=lambda s: rank[s.kind]):
        if s.kind in ("hall", "laundry", "kitchen", "living") and any(
                put.add("door", s, None, d, rng.choice(loc.entrance_widths), inwards=False) for d in outside(s)):
            break
    for s in spaces:
        if s.kind == "garage":
            any(put.add("garage_door", s, None, d, round(2500 / loc.grid) * loc.grid, centred=True) for d in outside(s))
        if s.kind == "living":
            if rng.random() < 0.6:
                any(put.add("sliding_door", s, None, d, round(2400 / loc.grid) * loc.grid) for d in outside(s))
        if s.kind in ("storage", "hall"):
            continue
        for d in outside(s):
            span = s.clear[2 + (1 - d % 2)] - s.clear[1 - d % 2]
            for _ in range(2 if span > 4800 else 1):
                fits = [w for w in loc.window_widths if w < (900 if s.kind == "bath" else span - 900)] or loc.window_widths[:1]
                put.add("window", s, None, d, rng.choice(fits), centred=rng.random() < 0.5)


def generate_house(rng: random.Random, locale: str = "se", layout: str | None = None) -> House:
    loc = LOCALES[locale]
    layout = layout or rng.choice(["corridor", "endroom", "wing", "compact"])
    g = 2 * loc.grid
    size = {"compact": ((8000, 11000), (6600, 8200)), "endroom": ((12500, 16500), (7800, 9600))}.get(
        layout, ((10000, 14500), (8000, 10000)))
    W, D = (round(rng.uniform(*s) / g) * g for s in size)
    cells = _cells(rng, layout, W, D, loc.grid)
    plan = Plan(walls=_walls(rng, cells, loc))
    solid = unary_union([w.polygon() for w in plan.walls])
    used: dict[str, list[str]] = {}
    spaces = []
    for kind, r in cells:
        clear = max(iter_polygons(box(*r).difference(solid)), key=lambda p: p.area).bounds
        names = [n for n in loc.rooms[kind] if n not in used.get(kind, [])] or loc.rooms[kind]
        used.setdefault(kind, []).append(rng.choice(names[:2]))
        spaces.append(Space(kind, used[kind][-1], clear))
        plan.rooms.append(Room(spaces[-1].name, [(clear[0], clear[1]), (clear[2], clear[1]), (clear[2], clear[3]),
                                                 (clear[0], clear[3])]))
    _place_openings(rng, plan, spaces, loc)
    # Put the outer corner of the building at the origin.
    x, y = plan.bounds()[:2]
    move = lambda p: (p[0] - x, p[1] - y)  # noqa: E731
    for w in plan.walls:
        w.a, w.b = move(w.a), move(w.b)
    for r in plan.rooms:
        r.polygon = [move(p) for p in r.polygon]
    for s in spaces:
        s.clear = (*move(s.clear[:2]), *move(s.clear[2:]))
    return House(plan, spaces, loc, layout)
