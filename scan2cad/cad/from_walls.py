"""A parametric plan from walls that another program already knows exactly, such as a sketch on the whiteboard.

Nothing is read or guessed here. A wall is a centre line and a thickness in mm, with y up. Its ends are where the centre
lines of walls that meet cross each other, or where the wall stops if it meets none. An opening's offset counts from there.
"""

from __future__ import annotations

import math
from dataclasses import replace

from scan2cad.cad.constrain import constrain
from scan2cad.cad.datum import DatumModel, PageTransform, Provenance, RoomRecord, lift_from_plan
from scan2cad.cad.plan import JOIN_MM, Opening, Plan, Pt, Wall

EXACT = 0.5  # mm; the positions are exact, so only rounding may put two walls on one line
LEVEL = 0.03  # the slope up to which lift_from_plan() makes a wall level or plumb
PAGE_PX = 1600  # the longer side of the white page the plan is shown on
MARGIN = 0.15  # of the plan's longer side, on every side of the page


def _straight(w: Wall) -> bool:
    dx, dy = abs(w.b[0] - w.a[0]), abs(w.b[1] - w.a[1])
    return min(dx, dy) <= LEVEL * max(dx, dy)


def _touches(p: Pt, w: Wall) -> bool:
    ux, uy = w.direction
    along = min(max((p[0] - w.a[0]) * ux + (p[1] - w.a[1]) * uy, 0.0), w.length)
    return math.dist(p, w.point_at(along)) <= JOIN_MM


def _drawn_ends(w: Wall, walls: list[Wall]) -> Wall:
    """Level and plumb walls are drawn half their own thickness longer at both ends. Move the ends so that the wall then
    stops at the far side of the wall it meets, however thick that is, or exactly where a loose end is."""
    if not _straight(w):
        return w
    ux, uy = w.direction
    level = abs(ux) > abs(uy)
    ends = []
    for p, sign in ((w.a, 1), (w.b, -1)):
        met = [v for v in walls if v is not w and _touches(p, v)]
        if any(not _straight(v) for v in met):  # wall_polygons() shapes these corners
            ends.append(0.0)
            continue
        across = [v.thickness / 2 for v in met if (abs(v.direction[0]) > abs(v.direction[1])) != level]
        ends.append(sign * (w.thickness / 2 - max(across, default=0.0)))
    a, b = ends[0], w.length + ends[1]
    if b - a < 2:  # shorter than it is thick
        a = b = (a + b) / 2
        a, b = a - 1, b + 1
    return replace(w, a=w.point_at(a), b=w.point_at(b))


def plan_from_walls(walls: list[Wall], lines: list[list[Pt]] = (), title: str = "", openings: list[Opening] = (),
                    rooms: list[tuple[str, Pt]] = ()) -> DatumModel:
    """lines: other linework, which is exported as it is. rooms: names, each with a point inside its room.
    The plan is moved so that its page starts at (0, 0)."""
    points = [p for w in walls for p in (w.a, w.b)] + [p for line in lines for p in line]
    x0, y0 = min(p[0] for p in points), min(p[1] for p in points)
    width, height = max(p[0] for p in points) - x0, max(p[1] for p in points) - y0
    margin = MARGIN * max(width, height) + max(w.thickness for w in walls)
    k = (max(width, height) + 2 * margin) / PAGE_PX
    move = lambda p: (p[0] - x0 + margin, p[1] - y0 + margin)  # noqa: E731

    moved = [replace(w, a=move(w.a), b=move(w.b)) for w in walls]
    drawn = [_drawn_ends(w, moved) for w in moved]
    longer = {w.id: (w.a[0] - d.a[0]) * w.direction[0] + (w.a[1] - d.a[1]) * w.direction[1] for w, d in zip(moved, drawn)}
    flat = Plan(walls=drawn, openings=[replace(o, offset=o.offset + longer[o.wall]) for o in openings],
                lines=[[move(p) for p in line] for line in lines],
                meta={"title": title, "problems": []})
    page = PageTransform(k, k, round((height + 2 * margin) / k), round((width + 2 * margin) / k),
                         scale_source="given with the walls")
    model = lift_from_plan(flat, page, title, merge_tol_mm=EXACT, thickness_tol_mm=EXACT)
    for name, at in rooms:
        rid = model.next_id("R")
        model.rooms[rid] = RoomRecord(rid, name, label_mm=move(at), provenance=Provenance("given"))
    constrain(model)
    return model
