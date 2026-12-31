"""Turn a measured reading into the parametric plan of scan2cad/cad.

The reading knows walls only as the space between rooms. Here that space is cut into straight walls with a
centre line and a thickness, openings are hung on them, and printed dimensions become constraints.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from scan2cad.cad import dimensions, printed
from scan2cad.cad import plan as cad
from scan2cad.cad.constrain import constrain
from scan2cad.cad.datum import DatumModel, FaceRef, PageTransform, ZoneDivider, lift_from_plan
from scan2cad.cad.dim_chains import DimChainCandidate, DimStopCandidate, promote_candidates
from scan2cad.reading.measure import Plan

HAIR = 4.0  # mm
THINNEST = 30.0  # mm; steps in a wall smaller than this are not walls of their own
LEVEL = 0.04  # slope under which an edge counts as level or plumb
MAX_WALL = 0.06  # of the plan's larger side: anything thicker is a block, not a wall
ROUGH_STEP = 0.004  # of the plan's larger side: steps smaller than this in a photographed wall are not real
SLIVER = 0.007  # of the plan's larger side: strips thinner than this along another wall are not walls in a photo
DIM_REACH = 0.012  # of the plan's larger side: how far a dimension's end may be from the face it measures


def _rough(plan: Plan) -> bool:
    return plan.sheet is not None and (plan.sheet.rough_paper or not plan.sheet.paper_mm_per_px)


def _polygons(g) -> list[Polygon]:
    return [p for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon" and p.area > 1]


def _cluster(lines: list[tuple[float, float]], tol: float) -> list[float]:
    """Positions of parallel edges, with those that are within tol of each other put on their weighted mean."""
    groups: list[list[float]] = []  # position, weight
    for pos, weight in sorted(lines):
        if groups and pos - groups[-1][0] <= tol:
            g = groups[-1]
            g[0] = (g[0] * g[1] + pos * weight) / (g[1] + weight)
            g[1] += weight
        else:
            groups.append([pos, weight])
    return [g[0] for g in groups]


def _edges(solid) -> list[tuple[np.ndarray, np.ndarray]]:
    out = []
    for p in _polygons(solid):
        p = orient(p)  # solid on the left of every edge
        for ring in (p.exterior, *p.interiors):
            c = np.asarray(ring.coords)
            out += [(a, b) for a, b in zip(c, c[1:]) if math.dist(a, b) > 1]
    return out


def _without_slivers(walls: list[tuple[float, float, float, float]], thin: float) -> list[tuple[float, float, float, float]]:
    """Leaves out strips thinner than `thin` that lie along a thicker wall: that wall, measured twice."""
    def along(w, other) -> float:
        i = 0 if w[2] - w[0] > w[3] - w[1] else 1  # the long way
        j = 1 - i
        touching = other[j] <= w[j + 2] + HAIR and other[j + 2] >= w[j] - HAIR
        return max(0.0, min(w[i + 2], other[i + 2]) - max(w[i], other[i])) if touching else 0.0

    size = lambda w: (min(w[2] - w[0], w[3] - w[1]), max(w[2] - w[0], w[3] - w[1]))  # noqa: E731
    # Walls that only cross or end at the strip touch it for no longer than they are thick.
    beside = lambda w: sum(along(w, o) for o in walls if size(o)[0] > size(w)[0]  # noqa: E731
                           and (o[2] - o[0] > o[3] - o[1]) == (w[2] - w[0] > w[3] - w[1]))
    return [w for w in walls if size(w)[0] >= thin or beside(w) < 0.5 * size(w)[1]]


def _straight_walls(solid, tol: float, thickest: float) -> list[tuple[float, float, float, float]]:
    """Rectangles x0, y0, x1, y1 that together cover the level and plumb part of the solid."""
    faces: dict[tuple[int, bool], list] = {(axis, up): [] for axis in (0, 1) for up in (True, False)}
    for a, b in _edges(solid):
        d = b - a
        for axis in (0, 1):  # the coordinate that stays the same along the edge
            if abs(d[axis]) <= LEVEL * abs(d[1 - axis]):
                # Opposite faces of a thin wall are never merged, however close they are.
                faces[axis, bool(d[1 - axis] > 0)].append(((a[axis] + b[axis]) / 2, abs(d[1 - axis])))
    xs, ys = (_cluster([(p, 1.0) for up in (True, False) for p in _cluster(faces[axis, up], tol)], HAIR)
              for axis in (0, 1))
    if len(xs) < 2 or len(ys) < 2:
        return []
    size = np.outer(np.diff(ys), np.diff(xs))
    full = np.zeros(size.shape, bool)
    for j in range(len(ys) - 1):
        row = solid.intersection(box(xs[0], ys[j], xs[-1], ys[j + 1]))
        for i in range(len(xs) - 1):
            full[j, i] = row.intersection(box(xs[i], ys[j], xs[i + 1], ys[j + 1])).area > 0.5 * size[j, i]

    found = set()
    for grid, across, flip in ((full, ys, False), (full.T, xs, True)):
        for j0 in range(len(across) - 1):
            for j1 in range(j0 + 1, len(across)):
                if across[j1] - across[j0] > thickest:
                    break
                if across[j1] - across[j0] < THINNEST:
                    continue
                run = np.r_[False, grid[j0:j1].all(axis=0), False].astype(int)
                for i0, i1 in zip(np.flatnonzero(np.diff(run) == 1), np.flatnonzero(np.diff(run) == -1)):
                    if (xs if not flip else ys)[i1] - (xs if not flip else ys)[i0] < across[j1] - across[j0]:
                        continue  # wider than long: it is found the other way round
                    found.add((j0, j1, i0, i1) if not flip else (i0, i1, j0, j1))
    left, walls = size * full, []
    while found and left.sum() > 1:
        def gain(r):
            j0, j1, i0, i1 = r
            return left[j0:j1, i0:i1].sum() / min(ys[j1] - ys[j0], xs[i1] - xs[i0])  # uncovered length

        found = {r for r in found if gain(r) >= 2 * tol}
        if not found:
            break
        # A side that runs inside the solid is not a face of the wall: that strip is only a part of a thicker wall.
        best = max(found, key=lambda r: (round(gain(r) - _inside(full, left, xs, ys, r)), round(gain(r)), -(r[1] - r[0]) * (r[3] - r[2])))
        j0, j1, i0, i1 = best
        walls += _uncovered_parts(left, xs, ys, best, thickest)
        left[j0:j1, i0:i1] = 0
        found.discard(best)
    return walls


def _inside(full, left, xs, ys, r) -> float:
    """How much of the uncovered length of a strip has more solid beside it."""
    j0, j1, i0, i1 = r
    if xs[i1] - xs[i0] < ys[j1] - ys[j0]:
        full, left, xs, (j0, j1, i0, i1) = full.T, left.T, ys, (i0, i1, j0, j1)
    beside = np.zeros(i1 - i0, bool)
    for j in (j0 - 1, j1):
        if 0 <= j < len(full):
            beside |= full[j, i0:i1]
    return float(np.diff(xs[i0:i1 + 1])[beside & left[j0:j1, i0:i1].any(axis=0)].sum())


def _uncovered_parts(left, xs, ys, r, thickest: float) -> list[tuple[float, float, float, float]]:
    """A strip without the long stretches where a thicker wall already is. Walls that only cross it are no such stretch."""
    j0, j1, i0, i1 = r
    flip = xs[i1] - xs[i0] < ys[j1] - ys[j0]
    at, side = (ys[j0:j1 + 1], (xs[i0], xs[i1])) if flip else (xs[i0:i1 + 1], (ys[j0], ys[j1]))
    bare = left[j0:j1, i0:i1].any(axis=1 if flip else 0)
    runs = [[at[k], at[k + 1]] for k in np.flatnonzero(bare)]
    parts = [runs[0]]
    for a, b in runs[1:]:
        if a - parts[-1][1] <= thickest:
            parts[-1][1] = b
        else:
            parts.append([a, b])
    reach = side[1] - side[0]  # into the thicker wall, so that they are joined
    lo, hi = at[0], at[-1]
    parts = [(lo if a - lo <= thickest else a - reach, hi if hi - b <= thickest else b + reach) for a, b in parts]
    return [(side[0], a, side[1], b) if flip else (a, side[0], b, side[1]) for a, b in parts]


def _angled_walls(solid, thickest: float) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Centre line and thickness of the walls between two facing edges that are neither level nor plumb."""
    edges = []
    for a, b in _edges(solid):
        d = np.abs(b - a)
        if min(d) > LEVEL * max(d):
            edges.append((a, b, math.dist(a, b)))
    out = []
    for i, (a, b, la) in enumerate(edges):
        u = (b - a) / la
        n = np.array([-u[1], u[0]])  # into the solid
        for c, d, lc in edges[i + 1:]:
            if float(np.dot((d - c) / lc, u)) > -0.998:
                continue
            t = float(np.dot((c + d) / 2 - a, n))
            s0, s1 = max(0.0, float(np.dot(d - a, u))), min(la, float(np.dot(c - a, u)))
            if 0 < t <= thickest and s1 - s0 > t and solid.buffer(1).contains(Point(a + u * (s0 + s1) / 2 + n * t / 2)):
                out.append((a + u * s0 + n * t / 2, a + u * s1 + n * t / 2, t))
    return _joined(out)


def _joined(walls: list[tuple[np.ndarray, np.ndarray, float]]) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Pieces of one wall, cut where another wall meets it, put back together."""
    todo, out = sorted(walls, key=lambda w: -math.dist(w[0], w[1])), []
    while todo:
        a, b, t = todo.pop(0)
        i = 0
        while i < len(todo):
            c, d, tc = todo[i]
            u = (b - a) / math.dist(a, b)
            n = np.array([-u[1], u[0]])
            s = sorted(float(np.dot(p - a, u)) for p in (c, d))
            off = max(abs(float(np.dot(p - a, n))) for p in (c, d))
            gap = max(s[0] - math.dist(a, b), -s[1])
            if off < 0.2 * t and abs(t - tc) < 0.2 * t and gap < 2 * t:
                lo, hi = min(0.0, s[0]), max(math.dist(a, b), s[1])
                a, b = a + u * lo, a + u * hi
                todo.pop(i)
                i = 0
            else:
                i += 1
        out.append((a, b, t))
    return out


def to_plan(plan: Plan) -> cad.Plan:
    """The reading as walls, openings and rooms, in mm with y up and the picture's lower left corner at (0, 0)."""
    k, (ox, oy) = plan.mm_per_px, plan.origin_px
    height = plan.sheet.size[1] * k if plan.sheet else plan.outline.bounds[3] + oy * k
    up = lambda x, y: (float(x + ox * k), float(height - oy * k - y))  # noqa: E731

    def flip(g):
        import shapely

        return shapely.transform(g, lambda c: np.column_stack([c[:, 0] + ox * k, height - oy * k - c[:, 1]]))

    outline = flip(plan.outline)
    span = max(outline.bounds[2] - outline.bounds[0], outline.bounds[3] - outline.bounds[1])
    tol = ROUGH_STEP * span if _rough(plan) else min(25.0, max(12.0, 1.5 * k))
    # Openings are cut out of the walls later, so here they are filled. Closing and opening by a hair's
    # breadth removes the slits and burrs this leaves, which would otherwise split walls in pieces.
    solid = unary_union([flip(plan.walls), *(flip(o.shape) for o in plan.openings)])
    hair = max(HAIR, 0.75 * k)
    for d in (hair, -2 * hair, hair):
        solid = solid.buffer(d, join_style="mitre")

    out = cad.Plan(meta={"title": plan.title, "scale": {"sx": k, "sy": k, "source": plan.scale_source}})
    angled = _angled_walls(solid, MAX_WALL * span)
    slanted = unary_union([LineString([a, b]).buffer(t / 2 + 1, cap_style="flat") for a, b, t in angled]) if angled else None
    pieces = []
    straight = _straight_walls(solid.difference(slanted) if angled else solid, tol, MAX_WALL * span)
    for x0, y0, x1, y1 in _without_slivers(straight, SLIVER * span) if _rough(plan) else straight:
        t = min(x1 - x0, y1 - y0)
        # cad.Wall is drawn half a thickness longer at both ends.
        if x1 - x0 >= y1 - y0:
            a, b = (x0 + t / 2, (y0 + y1) / 2), (max(x1 - t / 2, x0 + t / 2 + 2), (y0 + y1) / 2)
        else:
            a, b = ((x0 + x1) / 2, y0 + t / 2), ((x0 + x1) / 2, max(y1 - t / 2, y0 + t / 2 + 2))
        pieces.append((a, b, t))
    pieces += [(tuple(map(float, a)), tuple(map(float, b)), t) for a, b, t in angled]
    skin = outline.exterior.buffer(max(tol, 30.0))
    for i, (a, b, t) in enumerate(pieces):
        wall = cad.Wall(f"W{i}", a, b, float(t), False)
        (ux, uy), h = wall.direction, t / 2
        sides = [LineString([(p[0] - s * uy * h, p[1] + s * ux * h) for p in (a, b)]) for s in (1, -1)]
        wall.exterior = max(s.intersection(skin).length for s in sides) > 0.4 * wall.length
        out.walls.append(wall)

    shapes = {w.id: w.polygon() for w in out.walls}
    problems = []
    for i, o in enumerate(plan.openings):
        shape = flip(o.shape)
        hosts = [(shapes[w.id].intersection(shape).area, w.length, w) for w in out.walls]
        area, _, wall = max(hosts, key=lambda h: (round(h[0] / shape.area, 1), h[1]), default=(0, 0, None))
        if area < 0.25 * shape.area:
            problems.append(f"A {o.kind} near ({shape.centroid.x:.0f}, {shape.centroid.y:.0f}) mm has no straight wall.")
            continue
        ux, uy = wall.direction
        along = [(x - wall.a[0]) * ux + (y - wall.a[1]) * uy for x, y in shape.exterior.coords]
        opening = cad.Opening(f"O{i}", o.kind, wall.id, (min(along) + max(along)) / 2, max(along) - min(along))
        if o.swing:
            hinge, tip = (up(*p) for p in o.swing)
            opening.swing = 1 if ux * (tip[1] - hinge[1]) - uy * (tip[0] - hinge[0]) > 0 else -1
            opening.hinge_at_start = (hinge[0] - wall.a[0]) * ux + (hinge[1] - wall.a[1]) * uy < opening.offset
        elif o.kind == "door":
            problems.append(f"The swing of door O{i} is a guess; it could not be seen on the sheet.")
        out.openings.append(opening)
    for r in plan.rooms:
        for p in _polygons(flip(r.shape)):
            out.rooms.append(cad.Room(r.name or "RUM", list(p.exterior.coords)[:-1]))

    lost = unary_union(list(shapes.values())).symmetric_difference(solid).area / max(solid.area, 1)
    if lost > 0.08:
        problems.append(f"{lost:.0%} of the wall area could not be turned into straight walls.")
    out.meta["problems"] = plan.problems + problems
    return out


def _dividers(plan: cad.Plan, reach: float) -> list[LineString]:
    """Where two rooms meet with no wall between them."""
    walls = unary_union([w.polygon() for w in plan.walls])
    shapes = [Polygon(r.polygon) for r in plan.rooms]
    out = []
    for i, a in enumerate(shapes):
        for b in shapes[i + 1:]:
            if a.distance(b) > reach:
                continue
            shared = a.exterior.intersection(b.buffer(reach, join_style="mitre")).difference(walls)
            for part in getattr(shared, "geoms", [shared]):
                c = list(part.coords) if part.geom_type == "LineString" else []
                for p, q in zip(c, c[1:]):
                    d = math.dist(p, q)
                    if d > 4 * reach:
                        ex, ey = (q[0] - p[0]) / d * reach, (q[1] - p[1]) / d * reach  # reach into the walls
                        out.append(LineString([(p[0] - ex, p[1] - ey), (q[0] + ex, q[1] + ey)]))
    return out


def _measured_faces(model: DatumModel, orientation: str, ends: list[float], value: float, reach: float,
                    trust: float) -> list[tuple[FaceRef, float]] | None:
    """The two wall faces a printed dimension measures between, and how far its ends were from them.

    The nearest face is often the wrong side of the wall, so the printed value has a say too. trust: how close
    to the truth lengths on the plan are by now, as a share.
    """
    faces = [(model.wall_face_mm(wid, side), FaceRef("wall_face", wid, side)) for wid, w in model.walls.items()
             if w.axis_id in model.axes and model.axes[w.axis_id].orientation == orientation
             for side in ("neg", "pos", "center")]
    near = [[(at, ref, abs(at - end)) for at, ref in faces if abs(at - end) <= reach] for end in ends]
    best = min(((((ea / reach) ** 2 + (eb / reach) ** 2) * 4 + ((b - a - value) / max(15.0, trust * value)) ** 2
                 + 1.0 * ((ra.face == "center") + (rb.face == "center")), i, j)  # most are measured between faces
                for i, (a, ra, ea) in enumerate(near[0]) for j, (b, rb, eb) in enumerate(near[1]) if b - a > THINNEST),
               default=None)
    return best and [near[0][best[1]][1:], near[1][best[2]][1:]]


def _close_corners(model: DatumModel) -> None:
    """End each outer wall at the outside of the outer wall it meets, whichever axis lies nearest, so that the building
    keeps its size when the dimensions are made exact."""
    spans = {}
    for w in model.walls.values():
        if w.exterior and w.outer_sign and model.axes[w.axis_id].orientation in ("v", "h"):
            v = model.axes[w.axis_id].orientation == "v"
            a, b = model.wall_endpoints_mm(w.id)
            spans[w.id] = v, a[0 if v else 1], a[1 if v else 0], b[1 if v else 0], model.wall_thickness(w.id)
    for wid, (v, centre, a, b, t) in spans.items():
        for name, at, out in (("start", a, math.copysign(1, a - b)), ("end", b, math.copysign(1, b - a))):
            gaps = {}
            for oid, (ov, _, lo, hi, ot) in spans.items():
                other = model.walls[oid]
                if ov != v and other.outer_sign == out and min(lo, hi) - ot <= centre <= max(lo, hi) + ot:
                    gap = abs(model.wall_face_mm(oid, "outer") - (at + out * t / 2))
                    if gap < 0.5 * max(t, ot):
                        gaps[gap] = other
            if gaps:
                end = getattr(model.walls[wid], name)
                other = gaps[min(gaps)]
                end.axis_id, end.free_mm = other.axis_id, None
                end.offset_mm = model.wall_face_mm(other.id, "outer") - out * t / 2 - model.axes[other.axis_id].pos_mm


def _printed(plan: Plan) -> list[printed.Printed]:
    if plan.sheet is None:
        return []
    k, (ox, oy) = plan.mm_per_px, plan.origin_px
    x0, y0, x1, y1 = (v / k for v in plan.outline.bounds)
    room = 0.3 * max(x1 - x0, y1 - y0)
    return printed.find(plan.sheet.gray, k, (x0 + ox - room, y0 + oy - room, x1 + ox + room, y1 + oy + room), 0.015 if _rough(plan) else 0.006)


def to_datum(plan: Plan, filename: str = "") -> DatumModel:
    """The reading as a solved parametric plan. Printed dimensions that fit each other are made exact.

    The model gives only the longest of them, and only what they measure. All of them, and where they are, are read
    from the picture here."""
    flat = to_plan(plan)
    k, (ox, oy) = plan.mm_per_px, plan.origin_px
    W, H = plan.sheet.size if plan.sheet else (0, plan.outline.bounds[3] / k + oy)
    areas = [((c.x, c.y), r.printed_area_m2) for r, c in
             zip(flat.rooms, (Polygon(r.polygon).representative_point() for r in flat.rooms)) for r in
             [next(q for q in plan.rooms if (q.name or "RUM") == r.name)] if r.printed_area_m2]
    model = lift_from_plan(flat, PageTransform(k, k, H, W, scale_source=plan.scale_source), filename,
                           written_areas=areas)
    # Walls that share a thickness now have its average. Their ends must follow, or corners would stick out.
    for w in model.walls.values():
        half = model.thickness_classes[w.thickness_class_id].thickness_mm / 2
        for end in (w.start, w.end):
            if end.axis_id and abs(abs(end.offset_mm) - half) < 0.1 * half:
                end.offset_mm = math.copysign(half, end.offset_mm)
    _close_corners(model)
    span = max(plan.outline.bounds[2], plan.outline.bounds[3])
    for line in _dividers(flat, 0.005 * span):
        did = model.next_id("D")
        model.dividers[did] = ZoneDivider(did, *line.coords)

    places = printed.bind(model, _printed(plan), 0.5 * DIM_REACH * span if _rough(plan) else 0.0)
    candidates = []
    for value, a, b in plan.dimensions:
        dx, dy = abs(b[0] - a[0]), abs(b[1] - a[1])
        if min(dx, dy) > LEVEL * max(dx, dy) or abs(math.hypot(dx, dy) / value - 1) > 0.05:
            continue
        orientation = "v" if dx > dy else "h"
        ends = [p[0] + ox * k if dx > dy else H * k - oy * k - p[1] for p in (a, b)]
        if printed.repeats(model, orientation, ends, value, DIM_REACH * span):
            continue
        faces = _measured_faces(model, orientation, sorted(ends), value, DIM_REACH * span, 0.004 if _rough(plan) else 0.01)
        if faces and (_rough(plan) or places):  # by now lengths are good to a percent: the reading has this one wrong
            a, b = (model.wall_face_mm(ref.target_id, ref.face) for ref, _ in faces)
            if abs(b - a - value) > 25.0 + 0.01 * value:
                continue
        if faces:
            stops = [DimStopCandidate(at / k, at, ref, err) for at, (ref, err) in zip(sorted(ends), faces)]
            candidates.append(DimChainCandidate(orientation, 0.0, stops, [float(value)], [f"{value:g}"], 0.9, "reading"))
    promote_candidates(model, sorted(candidates, key=lambda c: sum(s.snap_err_mm for s in c.stops)))
    constrain(model)
    dimensions.place(model, places)
    return model


def to_result(plan: Plan, filename: str = ""):
    """The reading as a job for the web app, with its picture no larger than the app handles well."""
    from scan2cad.cad.convert import result_from_datum
    from scan2cad.cad.raster import MAX_SIDE

    gray = plan.sheet.gray
    shrink = min(1.0, MAX_SIDE / max(gray.shape))
    if shrink < 1:
        gray = cv2.resize(gray, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
        plan = replace(plan, sheet=replace(plan.sheet, gray=gray), mm_per_px=plan.mm_per_px / shrink,
                       origin_px=tuple(v * shrink for v in plan.origin_px))
    return result_from_datum(to_datum(plan, filename), gray)


def write_cad(plan: Plan, stem: Path) -> cad.Plan:
    """Write stem.dxf, stem.dwg and the editable stem.d2c.json."""
    from scan2cad.cad.dwg import write_plan

    model = to_datum(plan)
    flat = model.compile_to_plan()
    for ending in (".dxf", ".dwg"):
        write_plan(flat, stem.with_name(stem.name + ending))
    model.save(stem.with_name(stem.name + ".d2c.json"))
    return flat
