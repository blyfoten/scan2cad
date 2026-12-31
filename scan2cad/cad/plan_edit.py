"""Edits made directly on a parametric plan (`DatumModel`): one read by AI, or one opened from a file.

Everything an edit does not name stays exactly where it was, with the same ids. Doors and windows keep their place in
the building when the wall under them changes. An edit that can not be done raises `EditError` and changes nothing.

Positions in the actions are page pixels (y down); sizes are millimetres. The action format is the one of
`agent.apply_edit`, which calls `apply()` for these plans.
"""

from __future__ import annotations

import math
import re
from copy import deepcopy
from typing import Callable, Iterator

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box

from scan2cad.cad.datum import (Axis, DatumConstraint, DatumFixture, DatumModel, DatumOpening, FaceRef, FreeWall, Provenance,
                                Pt, RoomRecord, WallEnd, WallSpan)
from scan2cad.cad.datum_solver import solve_datum
from scan2cad.cad.dim_chains import _eval_faceref, _snap_coord_to_model
from scan2cad.cad.scene import Fixture, Node, OpeningAnchor, Scene, WallEdge, parse_module_width
from scan2cad.cad.solver import snap_segment_to_ink

LEVEL = 0.03  # slope under which a wall counts as level or plumb, as in lift_from_plan
REACH = 150.0  # mm; how far past a wall an opening's point, or short of a wall another wall's end, may be
FACES = {"center": "center", "min": "neg", "max": "pos", "neg": "neg", "pos": "pos", "outer": "outer", "inner": "inner"}
OPENING_KINDS = ("door", "sliding_door", "window", "garage_door", "opening")


class EditError(ValueError):
    """The edit can not be done; the message says why and what to do instead."""


def as_scene(dm: DatumModel) -> Scene:
    """The plan as a `Scene` with the same ids, for the views and checks that read one. Never edit it."""
    scene = Scene(dm.transform.sx, dm.transform.sy, round(dm.transform.page_height_px), edited=True)
    for wid in [*dm.walls, *dm.free_walls]:
        w = dm.wall_as_plan_wall(wid)
        ends = [Node(f"{wid}.{i}", *p) for i, p in enumerate((w.a, w.b))]
        scene.nodes.update({n.id: n for n in ends})
        scene.walls[wid] = WallEdge(wid, ends[0].id, ends[1].id, w.thickness, w.exterior)
    for o in dm.openings.values():
        if o.wall_id in scene.walls:
            scene.openings[o.id] = OpeningAnchor(o.id, o.wall_id, o.kind, o.offset_mm, o.width_mm, 1 if o.side == "left" else -1,
                                                 o.hinge == "start", o.module_code, o.frame_width_mm)
    for f in dm.fixtures.values():
        scene.fixtures[f.id] = Fixture(f.id, f.kind, f.pos_mm, f.angle_deg, f.length_mm, f.depth_mm,
                                       1 if f.side == "left" else -1, f.count, f.label, f.host_wall_id)
    return scene


# --- geometry -------------------------------------------------------------------------------------


def _line(dm: DatumModel, wid: str) -> tuple[np.ndarray, np.ndarray, float]:
    """Start, direction and length of a wall's centre line."""
    a, b = (np.array(p, float) for p in dm.wall_endpoints_mm(wid))
    length = float(math.dist(a, b))
    return a, (b - a) / length if length > 1e-6 else np.array([1.0, 0.0]), length


def visible_ends(dm: DatumModel, wid: str) -> tuple[Pt, Pt]:
    """Where a wall is seen to end. Level and plumb walls are drawn half a thickness past their centre line."""
    a, u, length = _line(dm, wid)
    past = dm.wall_thickness(wid) / 2 if wid in dm.walls else 0.0
    return tuple(a - u * past), tuple(a + u * (length + past))


def _orientation(p: Pt, q: Pt) -> str:
    dx, dy = abs(q[0] - p[0]), abs(q[1] - p[1])
    return "h" if dy <= LEVEL * dx else "v" if dx <= LEVEL * dy else "a"


def _along(orientation: str) -> int:
    """Which coordinate runs along a wall of this orientation."""
    return 0 if orientation == "h" else 1


def _spans(dm: DatumModel, orientation: str) -> Iterator[tuple[WallSpan, float, float, float, float]]:
    """Walls of one orientation: the wall, its centre, its thickness, and where it is seen to begin and end."""
    i = _along(orientation)
    for w in dm.walls.values():
        if dm.axes[w.axis_id].orientation == orientation:
            lo, hi = sorted(p[i] for p in visible_ends(dm, w.id))
            yield w, dm.wall_face_mm(w.id), dm.wall_thickness(w.id), lo, hi


def _low_high(dm: DatumModel, w: WallSpan) -> tuple[str, str]:
    """Which of "start" and "end" has the lower coordinate."""
    a, b = dm.wall_endpoints_mm(w.id)
    i = _along(dm.axes[w.axis_id].orientation)
    return ("start", "end") if a[i] <= b[i] else ("end", "start")


def _anchor(dm: DatumModel, across: str, at: float, thickness: float) -> WallEnd:
    """A wall end at a coordinate, hung on a nearby crossing axis so that it follows when that moves."""
    near = min((a for a in dm.axes.values() if a.orientation == across), key=lambda a: abs(a.pos_mm - at), default=None)
    if near is not None and abs(near.pos_mm - at) <= 0.75 * thickness + 100:
        return WallEnd(near.id, at - near.pos_mm)
    return WallEnd(free_mm=at)


def _fit_end(dm: DatumModel, orientation: str, centre: float, at: float, out: int, t: float, skip: str = "", exact: bool = False) -> WallEnd:
    """The end of a wall seen to stop at `at`; `out` is the direction it points in. A wall it meets is met properly:
    corners are filled, and nothing sticks out on the other side. With `exact` it must reach that wall by itself."""
    across = "v" if orientation == "h" else "h"
    best = None
    for w, c, wt, lo, hi in _spans(dm, across):
        reach = max(REACH, wt / 2 + 50)
        gap = min(abs(at - c), abs(at - (c - out * wt / 2)))
        meets = abs(at - c) <= wt / 2 + 1 if exact else gap <= reach
        if w.id != skip and meets and lo - REACH <= centre <= hi + REACH and (best is None or gap < best[0]):
            best = gap, w, c, wt, lo, hi
    if best is None:
        for fid in dm.free_walls:  # up to the centre line of a wall at an angle
            a, u, length = _line(dm, fid)
            i = _along(orientation)
            if fid != skip and abs(u[1 - i]) > 0.1:
                s = (centre - a[1 - i]) / u[1 - i]
                hit = float(a[i] + u[i] * s)
                if -REACH <= s <= length + REACH and abs(hit - at) <= max(0 if exact else REACH, dm.wall_thickness(fid)):
                    return WallEnd(free_mm=hit)
        return _anchor(dm, across, at - out * t / 2, t)
    _, w, c, wt, lo, hi = best
    corner = centre + t / 2 > hi - 1 or centre - t / 2 < lo + 1
    if corner:
        side = 1 if abs(hi - centre) < abs(lo - centre) else -1
        short = (centre - side * t / 2 - (hi if side > 0 else lo)) * side
        if short > 0:  # the other wall stops before this one: let it reach the corner
            which = _low_high(dm, w)[1 if side > 0 else 0]
            setattr(w, which, _anchor(dm, orientation, centre + side * (t - wt) / 2, wt))
    stop = c + out * (wt - t) / 2 if corner or t > wt else c
    return WallEnd(w.axis_id, stop - dm.axes[w.axis_id].pos_mm)


def _outer_sign(dm: DatumModel, orientation: str, centre: float) -> int:
    i = 1 - _along(orientation)
    ends = [p[i] for wid in [*dm.walls, *dm.free_walls] for p in dm.wall_endpoints_mm(wid)
            if (dm.walls.get(wid) or dm.free_walls[wid]).exterior]
    return 1 if not ends or centre >= (min(ends) + max(ends)) / 2 else -1


def _evidence(dm: DatumModel, ax: Axis) -> None:
    """The user or agent put the axis here, so this is where the picture says it is."""
    if ax.orientation in ("v", "h"):
        i = 0 if ax.orientation == "v" else 1
        ax.evidence_px = dm.transform.to_px(*((ax.pos_mm, 0.0) if i == 0 else (0.0, ax.pos_mm)))[i]


def _host(dm: DatumModel, orientation: str, centre: float, t: float, exterior: bool, by: str) -> tuple[str, str, int]:
    """Axis, face on the axis and outer side for a wall at `centre`. Faces nearly in line with an axis are put on it."""
    tol = min(25.0, max(12.0, 1.5 * dm.transform.mean_scale))
    outer = _outer_sign(dm, orientation, centre) if exterior else 0
    refs = {"neg": -t / 2, "center": 0.0, "pos": t / 2}
    if exterior:
        only = "pos" if outer > 0 else "neg"
        refs = {only: refs[only]}
    found = min(((abs(a.pos_mm - centre - d), ref == "center", a.id, ref) for a in dm.axes.values() if a.orientation == orientation
                 for ref, d in refs.items() if abs(a.pos_mm - centre - d) <= tol), default=None)
    if found:
        return found[2], found[3], outer
    ref = next(iter(refs)) if exterior else "center"
    ax = Axis(dm.next_id("X" if orientation == "v" else "Y"), orientation, centre + refs[ref], provenance=Provenance(by))
    dm.axes[ax.id] = ax
    _evidence(dm, ax)
    return ax.id, ref, outer


# --- openings keep their place --------------------------------------------------------------------


def _in_building(dm: DatumModel, o: DatumOpening) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centre of an opening, the direction from its hinge along the wall, and the side it opens to."""
    a, u, _ = _line(dm, o.wall_id)
    n = np.array([-u[1], u[0]])
    return a + u * o.offset_mm, u if o.hinge == "start" else -u, n if o.side == "left" else -n


def _overhang(dm: DatumModel, o: DatumOpening, wid: str, at: float) -> float:
    """How far an opening would stick out past the visible end of a wall."""
    past = dm.wall_thickness(wid) / 2
    return max(0.0, o.width_mm / 2 - at - past, at + o.width_mm / 2 - _line(dm, wid)[2] - past)


def _put(dm: DatumModel, o: DatumOpening, wid: str, place: tuple[np.ndarray, np.ndarray, np.ndarray], allow: float = 0.0) -> bool:
    """Hang an opening on a wall at a place in the building; False if the wall does not reach there.
    allow: how far it may stick out past the wall, because it did so already."""
    a, u, _ = _line(dm, wid)
    centre, from_hinge, side = place
    at = float(np.dot(centre - a, u))
    if _overhang(dm, o, wid, at) > allow + 5:
        return False
    o.wall_id, o.offset_mm, o.anchor_mode = wid, at, "offset"
    o.hinge = "start" if np.dot(from_hinge, u) >= 0 else "end"
    o.side = "left" if np.dot(side, [-u[1], u[0]]) >= 0 else "right"
    return True


def hold_openings(dm: DatumModel) -> Callable[[], list[str]]:
    """Remember where all openings are. Calling the result puts them back there after walls have changed, and returns
    the ids of those that had to go because their wall no longer reaches them. On a wall that moved sideways they follow it."""
    places = {o.id: (_in_building(dm, o), _overhang(dm, o, o.wall_id, o.offset_mm)) for o in dm.openings.values()
              if o.anchor_mode == "offset" and (o.wall_id in dm.walls or o.wall_id in dm.free_walls)}

    def back() -> list[str]:
        gone = []
        for oid, place in places.items():
            o = dm.openings.get(oid)
            if o is not None and not _put(dm, o, o.wall_id, *place):
                gone.append(oid)
                del dm.openings[oid]
        return gone

    return back


# --- walls ----------------------------------------------------------------------------------------


def _wall(dm: DatumModel, wid) -> WallSpan | FreeWall:
    w = dm.walls.get(wid) or dm.free_walls.get(wid)
    if w is None:
        raise EditError(f"there is no wall {wid!r}; list_items shows the ids")
    return w


def _mm(dm: DatumModel, a: dict, x: str = "x", y: str = "y") -> Pt | None:
    return dm.transform.to_mm(float(a[x]), float(a[y])) if a.get(x) is not None and a.get(y) is not None else None


def _describe(dm: DatumModel, wid: str) -> str:
    (x0, y0), (x1, y1) = (dm.transform.to_px(*p) for p in visible_ends(dm, wid))
    return f"{wid} ({x0:.0f},{y0:.0f})->({x1:.0f},{y1:.0f}) px, {dm.wall_thickness(wid):.0f} mm"


def _new_wall(dm: DatumModel, p: Pt, q: Pt, t: float, exterior: bool, by: str, wid: str = "", exact_end: bool = False) -> str:
    """A wall seen to run from p to q. With `exact_end` it is not made longer or shorter at q to meet a wall nearby."""
    orientation = _orientation(p, q)
    wid = wid or dm.next_id("W")
    layer = dm.layer_name("wall_ext" if exterior else "wall_int")
    if orientation == "a":
        dm.free_walls[wid] = FreeWall(wid, tuple(map(float, p)), tuple(map(float, q)), t, exterior, layer, Provenance(by))
        return wid
    i = _along(orientation)
    centre, (lo, hi) = (p[1 - i] + q[1 - i]) / 2, sorted((p[i], q[i]))
    cls = dm.add_thickness_class("exterior" if exterior else "interior", t, provenance=Provenance(by))
    t = cls.thickness_mm
    axis, ref, outer = _host(dm, orientation, centre, t, exterior, by)
    w = WallSpan(wid, axis, WallEnd(free_mm=lo), WallEnd(free_mm=hi), cls.id, ref, exterior, outer, layer, Provenance(by))
    centre = dm.axes[axis].pos_mm + w.face_coeff("center") * t
    w.start = _fit_end(dm, orientation, centre, lo, -1, t, exact=exact_end and q[i] < p[i])
    w.end = _fit_end(dm, orientation, centre, hi, 1, t, exact=exact_end and q[i] > p[i])
    dm.walls[wid] = w
    if _line(dm, wid)[2] < 1 or dm.wall_endpoints_mm(wid)[0][i] > dm.wall_endpoints_mm(wid)[1][i]:
        raise EditError("the wall is too short: both ends meet the same wall")
    return wid


def _add_wall(dm: DatumModel, a: dict, ink, by: str) -> str:
    p, q, t = (float(a["x0"]), float(a["y0"])), (float(a["x1"]), float(a["y1"])), float(a.get("thickness_mm") or 95)
    if t <= 0:
        raise EditError("thickness_mm must be positive")
    dx, dy = abs(q[0] - p[0]), abs(q[1] - p[1])
    if a.get("orthogonal", min(dx, dy) <= max(2.0, LEVEL * max(dx, dy))):
        if dx <= dy:
            p, q = ((p[0] + q[0]) / 2, p[1]), ((p[0] + q[0]) / 2, q[1])
        else:
            p, q = (p[0], (p[1] + q[1]) / 2), (q[0], (p[1] + q[1]) / 2)
    note = ""
    if a.get("snap_to_ink", True) and ink is not None and ink.any():
        p, q, shift = snap_segment_to_ink(p, q, ink, t / dm.transform.mean_scale, max(1, round(float(a.get("snap_radius_px") or 4))))
        note = f", snapped {shift:+.1f} px onto the drawn wall" if abs(shift) >= 0.5 else ""
    p, q = dm.transform.to_mm(*p), dm.transform.to_mm(*q)
    new = LineString([p, q]).buffer(t / 2, cap_style="flat")
    for wid in [*dm.walls, *dm.free_walls]:
        if new.area and new.intersection(dm.wall_as_plan_wall(wid).polygon()).area > 0.7 * new.area:
            raise EditError(f"wall {wid} is already there; use modify_wall to change it")
    return f"added wall {_describe(dm, _new_wall(dm, p, q, t, bool(a.get('exterior', False)), by, exact_end=bool(a.get('exact_end'))))}{note}"


def _retire(dm: DatumModel, ids) -> None:
    """Ids are never used again, so that a note about W7 can not come to mean another wall."""
    numbers = [int(m.group()) + 1 for i in ids if (m := re.search(r"\d+$", i))]
    dm._seq = max([dm._seq, *numbers])


def _drop_walls(dm: DatumModel, ids: list[str]) -> str:
    """Remove walls with their openings. Dimensions are tied to another face at the same place, if there is one."""
    lost = []
    where = {(cid, i): _eval_faceref(dm, s) for cid, c in dm.constraints.items() for i, s in enumerate(c.stops)
             if s.kind == "wall_face" and s.target_id in ids}
    doors = [o.id for o in dm.openings.values() if o.wall_id in ids]
    for wid in ids:
        dm.walls.pop(wid, None)
        dm.free_walls.pop(wid, None)
    for oid in doors:
        del dm.openings[oid]
    _retire(dm, [*ids, *doors])
    for f in dm.fixtures.values():
        f.host_wall_id = None if f.host_wall_id in ids else f.host_wall_id
    for (cid, i), at in where.items():
        c = dm.constraints.get(cid)
        if c is None:
            continue
        ref, _ = _snap_coord_to_model(dm, c.orientation, at, 1.0)
        if ref is None or ref.kind == "axis" and not any(w.axis_id == ref.target_id for w in dm.walls.values()):
            lost.append(cid)
            del dm.constraints[cid]
        else:
            c.stops[i] = ref
    return (f", with openings {doors}" if doors else "") + (f"; dimensions {lost} measured to it and are gone too" if lost else "")


def _tidy(dm: DatumModel) -> None:
    """Remove axes and thickness classes that nothing uses any more."""
    used = {w.axis_id for w in dm.walls.values()} | {e.axis_id for w in dm.walls.values() for e in (w.start, w.end)}
    used |= {s.target_id for c in dm.constraints.values() for s in c.stops if s.kind == "axis"}
    used |= {o.anchor_axis_id for o in dm.openings.values()}
    dm.axes = {k: v for k, v in dm.axes.items() if k in used}
    for orientation in "vh":
        mine = [x for x in dm.axes.values() if x.orientation == orientation]
        if mine and not any(x.pinned for x in mine):
            min(mine, key=lambda x: x.pos_mm).pinned = True
    classes = {w.thickness_class_id for w in dm.walls.values()} | {s.target_id for c in dm.constraints.values()
                                                                   if c.kind == "thickness" for s in c.stops}
    dm.thickness_classes = {k: v for k, v in dm.thickness_classes.items() if k in classes}


def _remove_walls(dm: DatumModel, a: dict) -> str:
    if a.get("ids"):
        ids = [_wall(dm, wid).id for wid in a["ids"]]
        return f"removed walls {ids}" + _drop_walls(dm, ids)
    area = _region(dm, a)
    hit = cut = 0
    notes, doors_before = "", set(dm.openings)
    for wid in [*dm.walls, *dm.free_walls]:
        if wid not in dm.walls and wid not in dm.free_walls:
            continue
        w, t = _wall(dm, wid), dm.wall_thickness(wid)
        ends = visible_ends(dm, wid)
        if not LineString(ends).intersects(area):
            continue
        rest = LineString(ends).difference(area)
        pieces = sorted((g for g in getattr(rest, "geoms", [rest]) if g.length > t), key=lambda g: -g.length)
        hit += 1
        if not pieces:
            notes += _drop_walls(dm, [wid])
            continue
        cut += 1
        places = {o.id: (_in_building(dm, o), _overhang(dm, o, wid, o.offset_mm)) for o in dm.openings.values() if o.wall_id == wid}
        old_a, u, _ = _line(dm, wid)
        homes, whole = [wid], LineString(ends).length
        for g in pieces[1:]:
            twin = deepcopy(w)
            twin.id = dm.next_id("W")
            (dm.walls if wid in dm.walls else dm.free_walls)[twin.id] = twin
            homes.append(twin.id)
        for home, g in zip(homes, pieces):
            piece = _wall(dm, home)
            s = sorted((float(np.dot(np.array(c) - old_a, u)) for c in g.coords))
            past = t / 2 if home in dm.walls else 0.0
            for which, at, sign, uncut in (("start", s[0], -1, s[0] < -past + 1), ("end", s[1], 1, s[1] > whole - past - 1)):
                if uncut:
                    continue
                p = old_a + u * (at - sign * past)
                if home in dm.walls:
                    orientation = dm.axes[piece.axis_id].orientation
                    setattr(piece, which, _anchor(dm, "v" if orientation == "h" else "h", float(p[_along(orientation)]), t))
                else:
                    setattr(piece, "a_mm" if which == "start" else "b_mm", (float(p[0]), float(p[1])))
        for oid, place in places.items():
            o = dm.openings[oid]
            if area.contains(Point(place[0][0])) or not any(_put(dm, o, home, *place) for home in homes):
                del dm.openings[oid]
    gone = sorted(doors_before - set(dm.openings))
    return f"cut {hit} walls inside the region ({cut} go on outside it)" + (f"; removed openings {gone}" if gone else "") + notes


def _modify_wall(dm: DatumModel, a: dict, by: str) -> str:
    wid = a["id"]
    w = _wall(dm, wid)
    changes, back = [], hold_openings(dm)
    exterior = w.exterior if a.get("exterior") is None else bool(a["exterior"])
    t = float(a["thickness_mm"]) if a.get("thickness_mm") else None
    if t is not None and t <= 0:
        raise EditError("thickness_mm must be positive")
    if exterior != w.exterior:
        changes.append("exterior" if exterior else "interior")
        w.exterior, w.layer = exterior, dm.layer_name("wall_ext" if exterior else "wall_int")
    if t:
        changes.append(f"{t:.0f} mm thick")
    if isinstance(w, FreeWall):
        w.thickness_mm = t or w.thickness_mm
    elif changes:
        size = t or dm.wall_thickness(wid)
        w.outer_sign = _outer_sign(dm, dm.axes[w.axis_id].orientation, dm.wall_face_mm(wid)) if exterior else 0
        w.thickness_class_id = dm.add_thickness_class("exterior" if exterior else "interior", size, tol_mm=1.0, provenance=Provenance(by)).id
        for c in dm.constraints.values():
            if t and c.kind == "distance" and all(s.kind == "wall_face" and s.target_id == wid for s in c.stops):
                c.values_mm, c.provenance = [dm.wall_thickness(wid)], Provenance(by)  # the thickness as it was printed
    p, q = _mm(dm, a, "x0", "y0"), _mm(dm, a, "x1", "y1")
    if p or q:
        old = visible_ends(dm, wid)
        p, q = p or old[0], q or old[1]
        turned = _orientation(p, q)
        if isinstance(w, FreeWall) and turned == "a":
            w.a_mm, w.b_mm = p, q
        elif isinstance(w, FreeWall) or turned != dm.axes[w.axis_id].orientation:
            raise EditError(f"wall {wid} would turn; remove it and add a new one")
        else:
            i, size = _along(turned), dm.wall_thickness(wid)
            centre, at = (p[1 - i] + q[1 - i]) / 2, dm.wall_face_mm(wid)
            if abs(centre - at) > max(25.0, 2 * dm.transform.mean_scale):
                raise EditError(f"that also moves wall {wid} sideways by {centre - at:+.0f} mm; use move_wall for that")
            for which, new, was in (("start", p, old[0]), ("end", q, old[1])):
                if abs(new[i] - was[i]) > 1:
                    out = 1 if (which == "end") == (q[i] >= p[i]) else -1
                    setattr(w, which, _fit_end(dm, turned, at, new[i], out, size, skip=wid))
            before = np.sign(old[1][i] - old[0][i])
            a1, b1 = dm.wall_endpoints_mm(wid)
            if np.sign(b1[i] - a1[i]) != before:
                raise EditError("the wall would have no length left")
        changes.append("new ends")
    gone = back()
    return (f"changed wall {_describe(dm, wid)}: {', '.join(changes) or 'nothing'}"
            + (f"; removed openings {gone}, which are no longer on it" if gone else ""))


def _merge_walls(dm: DatumModel, a: dict) -> str:
    ids = list(dict.fromkeys(a.get("ids") or []))
    if len(ids) < 2 or any(wid not in dm.walls for wid in ids):
        raise EditError("merge_walls needs at least two level or plumb walls that exist")
    walls = sorted((dm.walls[wid] for wid in ids), key=lambda w: -dm.wall_length_mm(w.id))
    keep, rest = walls[0], walls[1:]
    orientation, i = dm.axes[keep.axis_id].orientation, _along(dm.axes[keep.axis_id].orientation)
    for w in rest:
        off = abs(dm.wall_face_mm(w.id) - dm.wall_face_mm(keep.id))
        if dm.axes[w.axis_id].orientation != orientation or off > dm.wall_thickness(keep.id) / 2 + 25:
            raise EditError(f"walls {keep.id} and {w.id} are not in line")
    ends = []
    for w in walls:
        names, seen = _low_high(dm, w), sorted(p[i] for p in visible_ends(dm, w.id))
        ends += [(seen[0], getattr(w, names[0]), dm.wall_thickness(w.id)), (seen[1], getattr(w, names[1]), dm.wall_thickness(w.id))]
    places = {o.id: _in_building(dm, o) for o in dm.openings.values() if o.wall_id in ids}
    names, t = _low_high(dm, keep), dm.wall_thickness(keep.id)
    for name, (_, end, wt), out in ((names[0], min(ends, key=lambda e: e[0]), -1), (names[1], max(ends, key=lambda e: e[0]), 1)):
        end = deepcopy(end)
        if end.axis_id:
            end.offset_mm += out * (wt - t) / 2
        else:
            end.free_mm = (end.free_mm or 0.0) + out * (wt - t) / 2
        setattr(keep, name, end)
    for oid, (centre, along, side) in places.items():
        line, u, _ = _line(dm, keep.id)
        _put(dm, dm.openings[oid], keep.id, (line + u * np.dot(centre - line, u), along, side), math.inf)
    for f in dm.fixtures.values():
        f.host_wall_id = keep.id if f.host_wall_id in ids else f.host_wall_id
    note = _drop_walls(dm, [w.id for w in rest])
    return f"merged {ids} into {_describe(dm, keep.id)}{note}"


def split_off(dm: DatumModel, wid: str, by: str) -> list[str]:
    """Give a wall an axis of its own, taking along the walls that end at it. Nothing moves yet. Returns the walls that
    were in line with it."""
    ax = dm.axes[dm.walls[wid].axis_id]
    stay = sorted(o.id for o in dm.walls.values() if o.axis_id == ax.id and o.id != wid)
    if not stay:
        return []
    i, t, centre = _along(ax.orientation), dm.wall_thickness(wid), dm.wall_face_mm(wid)
    lo, hi = sorted(p[i] for p in visible_ends(dm, wid))
    old, ax = ax, dm.split_axis(ax.id, [wid])
    ax.provenance = Provenance(by)
    for o in dm.walls.values():  # walls that end at this one follow it
        if dm.axes[o.axis_id].orientation in ("v", "h") and dm.axes[o.axis_id].orientation != ax.orientation:
            near = [p for p in dm.wall_endpoints_mm(o.id)]
            for name, p in zip(("start", "end"), near):
                end = getattr(o, name)
                if end.axis_id == old.id and lo - 1 <= p[i] <= hi + 1 and abs(p[1 - i] - centre) <= t + dm.wall_thickness(o.id):
                    end.axis_id = ax.id
    return stay


def _move_wall(dm: DatumModel, a: dict, by: str) -> tuple[str, str, float]:
    """Returns the note, the wall, and where its centre should end up."""
    wid = a["id"]
    w = _wall(dm, wid)
    if isinstance(w, FreeWall):
        raise EditError(f"wall {wid} is at an angle; change its ends with modify_wall")
    ax, tr = dm.axes[w.axis_id], dm.transform
    centre, plumb = dm.wall_face_mm(wid), ax.orientation == "v"
    if a.get("target_px") is not None:
        shift = (tr.to_mm(float(a["target_px"]), 0)[0] if plumb else tr.to_mm(0, float(a["target_px"]))[1]) - centre
    elif a.get("delta_px") is not None:
        shift = float(a["delta_px"]) * (tr.sx if plumb else -tr.sy)
    else:
        shift = float(a["delta_mm"])
    stay = split_off(dm, wid, by)
    ax = dm.axes[w.axis_id]
    ax.pos_mm += shift
    _evidence(dm, ax)
    note = f"moved wall {wid}" + (f" away from {stay}, which were in line with it (move_axis moves them together)" if stay else "")
    return note, wid, centre + shift


# --- openings, fixtures, rooms, constraints -------------------------------------------------------


def _region(dm: DatumModel, a: dict) -> Polygon:
    if not a.get("region"):
        raise EditError("give ids or a region")
    x0, y0, x1, y1 = (float(v) for v in a["region"])
    (ax, ay), (bx, by) = dm.transform.to_mm(x0, y0), dm.transform.to_mm(x1, y1)
    return box(min(ax, bx), min(ay, by), max(ax, bx), max(ay, by))


def _turn(dm: DatumModel, o: DatumOpening, a: dict) -> None:
    if a.get("flip") == "side":
        o.side = "right" if o.side == "left" else "left"
    elif a.get("flip") == "hinge":
        o.hinge = "end" if o.hinge == "start" else "start"
    line, u, _ = _line(dm, o.wall_id)
    swing, hinge = _mm(dm, a, "swing_x", "swing_y"), _mm(dm, a, "hinge_x", "hinge_y")
    if swing:
        o.side = "left" if np.dot(np.array(swing) - line, [-u[1], u[0]]) >= 0 else "right"
    if hinge:
        o.hinge = "start" if np.dot(np.array(hinge) - line, u) <= o.offset_mm else "end"
    elif a.get("hinge_at_start") is not None:
        o.hinge = "start" if a["hinge_at_start"] else "end"


def _wall_at(dm: DatumModel, pt: Pt, wid: str | None) -> str:
    if wid:
        _wall(dm, wid)
    far = lambda k: LineString(visible_ends(dm, k)).distance(Point(pt)) - dm.wall_thickness(k) / 2  # noqa: E731
    ids = [wid] if wid else [*dm.walls, *dm.free_walls]
    best = min(ids, key=far, default=None)
    if best is None or far(best) > REACH:
        raise EditError(f"no wall{' ' + wid if wid else ''} at that point; put x, y on the wall's centre line")
    return best


def _in_the_way(dm: DatumModel, o: DatumOpening) -> tuple[float, str]:
    """How many mm of an opening lie in a wall that crosses or meets its own, and which wall that is."""
    line, u, _ = _line(dm, o.wall_id)
    t, h = dm.wall_thickness(o.wall_id), o.width_mm / 2
    hole = LineString([line + u * (o.offset_mm - h), line + u * (o.offset_mm + h)]).buffer(t / 2, cap_style="flat")
    return max(((dm.wall_as_plan_wall(w).polygon().intersection(hole).area / t, w) for w in [*dm.walls, *dm.free_walls]
                if w != o.wall_id and abs(np.dot(_line(dm, w)[1], u)) < 0.9), default=(0.0, ""))


def _hang(dm: DatumModel, o: DatumOpening, wid: str, pt: Pt, blocked: float = 0.0) -> None:
    """Put an opening on a wall at a point, keeping which way it opens. blocked: how much of it already was in another wall."""
    line, u, length = _line(dm, wid)
    centre = line + u * float(np.dot(np.array(pt) - line, u))
    old = _in_building(dm, o) if o.wall_id else (centre, u, np.array([-u[1], u[0]]))
    if not _put(dm, o, wid, (centre, *old[1:])):
        raise EditError(f"an opening of {o.width_mm:.0f} mm there would stick out past the end of wall {wid}")
    inside, other = _in_the_way(dm, o)
    if inside > blocked + max(40.0, 2 * dm.transform.mean_scale):
        raise EditError(f"an opening of {o.width_mm:.0f} mm there would run {inside:.0f} mm into wall {other}")
    for other in dm.openings.values():
        if other.id != o.id and other.wall_id == wid:
            shared = min(other.offset_mm + other.width_mm / 2, o.offset_mm + o.width_mm / 2) - max(
                other.offset_mm - other.width_mm / 2, o.offset_mm - o.width_mm / 2)
            if shared > 0.5 * min(other.width_mm, o.width_mm):
                raise EditError(f"{other.kind} {other.id} is already there; use modify_opening to change it")


def _size(a: dict, kind: str) -> tuple[float, str | None] | None:
    spec = a.get("module") or a.get("width_mm")
    if spec is None:
        return None
    width, code = parse_module_width(spec, kind)
    if not 100 <= width <= 20000:
        raise EditError(f"an opening can not be {width:.0f} mm wide")
    return width, code


def _kind(a: dict, default: str) -> str:
    kind = a.get("kind") or default
    if kind not in OPENING_KINDS:
        raise EditError(f"kind must be one of {', '.join(OPENING_KINDS)}")
    return kind


def _opening_note(dm: DatumModel, o: DatumOpening) -> str:
    centre, from_hinge, _ = _in_building(dm, o)
    x, y = dm.transform.to_px(*centre)
    note = f"{o.kind} {o.id} on wall {o.wall_id}, {o.width_mm:.0f} mm, centre ({x:.0f},{y:.0f}) px"
    if o.kind == "door":
        x, y = dm.transform.to_px(*(centre - from_hinge * o.width_mm / 2))
        note += f", hinge ({x:.0f},{y:.0f}) px"
    return note


def _add_opening(dm: DatumModel, a: dict, by: str) -> str:
    pt, kind = _mm(dm, a), _kind(a, "door")
    if pt is None:
        raise EditError("add_opening needs x and y")
    width, code = _size(a, kind) or (910.0, None)
    o = DatumOpening(dm.next_id("O"), "", kind, width, 0.0, code, provenance=Provenance(by),
                     layer=dm.layer_name("window" if kind == "window" else "door"))
    if a.get("frame_width_mm") is not None:
        o.frame_width_mm = max(0.0, float(a["frame_width_mm"]))
    _hang(dm, o, _wall_at(dm, pt, a.get("wall_id")), pt)
    _turn(dm, o, a)
    dm.openings[o.id] = o
    return "added " + _opening_note(dm, o)


def _modify_opening(dm: DatumModel, a: dict) -> str:
    o = dm.openings.get(a["id"])
    if o is None:
        raise EditError(f"there is no opening {a['id']!r}; list_items shows the ids")
    centre, (blocked, _) = tuple(_in_building(dm, o)[0]), _in_the_way(dm, o)
    o.kind = _kind(a, o.kind)
    o.layer = dm.layer_name("window" if o.kind == "window" else "door")
    size = _size(a, o.kind)
    if size:
        o.width_mm, o.module_code = size
    if a.get("frame_width_mm") is not None:
        o.frame_width_mm = max(0.0, float(a["frame_width_mm"]))
    pt = _mm(dm, a)
    if pt or size or a.get("wall_id"):
        wid = _wall_at(dm, pt or centre, a["wall_id"]) if a.get("wall_id") else o.wall_id
        if pt and not a.get("wall_id"):
            try:
                wid = _wall_at(dm, pt, o.wall_id)
            except EditError:
                wid = _wall_at(dm, pt, None)
        _hang(dm, o, wid, pt or centre, blocked)
    _turn(dm, o, a)
    return "changed " + _opening_note(dm, o)


def _remove(items: dict, a: dict, dm: DatumModel, where: Callable, what: str) -> str:
    if a.get("ids"):
        unknown = [i for i in a["ids"] if i not in items]
        if unknown:
            raise EditError(f"there are no {what} {unknown}; list_items shows the ids")
        ids = list(a["ids"])
    else:
        area = _region(dm, a)
        ids = [k for k, v in items.items() if area.contains(Point(where(v)))]
    for i in ids:
        items.pop(i, None)
    _retire(dm, ids)
    return f"removed {what} {ids}"


def _place_fixture(dm: DatumModel, a: dict, by: str) -> str:
    near, side = _mm(dm, a), _mm(dm, a, "side_x", "side_y")
    host = a.get("wall_id")
    if host:
        _wall(dm, host)
    elif near is None:
        raise EditError("place_fixture needs x and y, or a wall_id")
    elif a.get("attach_to_wall"):
        host = _wall_at(dm, near, None)
    count = int(a.get("count") or 1)
    f = as_scene(dm).place_fixture(a["kind"], host, side, near, float(a.get("length_mm") or 600 * count), float(a.get("depth_mm") or 600),
                                   count, str(a.get("label") or ""), -float(a.get("angle_deg") or 0))
    if not host and near is not None:  # exactly there, not on the nearest 5 mm, so that it can stand against a wall
        c = f.outline_polygon().centroid
        f.pos_mm = f.pos_mm[0] + near[0] - c.x, f.pos_mm[1] + near[1] - c.y
    f.id = dm.next_id("F")
    dm.fixtures[f.id] = DatumFixture(f.id, f.kind, f.pos_mm, f.angle_deg, f.length_mm, f.depth_mm, "left" if f.side > 0 else "right",
                                     f.count, f.label, f.host_wall_id, layer=dm.layer_name("fixture"), provenance=Provenance(by))
    px = [dm.transform.to_px(*c) for c in f.outline_polygon().exterior.coords]
    corners = [round(fn(p[i] for p in px)) for fn in (min, max) for i in (0, 1)]
    return f"placed {f.kind} {f.id} ({f.length_mm:.0f}x{f.depth_mm:.0f} mm){f' on wall {host}' if host else ''}, page px box {corners}"


def _modify_fixture(dm: DatumModel, a: dict) -> str:
    """Move a fixture to have its centre at x, y, turn it, or give it another size. Its centre stays where it is otherwise."""
    f = dm.fixtures.get(a["id"])
    if f is None:
        raise EditError(f"there is no fixture {a['id']!r}; list_items shows the ids")
    centre = _mm(dm, a) or as_scene(dm).fixtures[f.id].outline_polygon().centroid.coords[0]
    for key, name in (("length_mm", "length_mm"), ("depth_mm", "depth_mm")):
        if a.get(key) is not None:
            if not 50 <= float(a[key]) <= 20000:
                raise EditError(f"a fixture can not be {float(a[key]):.0f} mm")
            setattr(f, name, float(a[key]))
    if a.get("turn_deg"):
        f.angle_deg = (f.angle_deg + float(a["turn_deg"])) % 360
    now = as_scene(dm).fixtures[f.id].outline_polygon().centroid
    f.pos_mm = f.pos_mm[0] + centre[0] - now.x, f.pos_mm[1] + centre[1] - now.y
    f.host_wall_id = None
    return f"changed {f.kind} {f.id}: {f.length_mm:.0f}x{f.depth_mm:.0f} mm"


def _room_at(dm: DatumModel, pt: Pt | None) -> tuple[Polygon | None, list[RoomRecord]]:
    if pt is None:
        raise EditError("give x and y inside the room")
    shape = next((h for h in dm.derive_rooms() if h.contains(Point(pt))), None)
    return shape, [r for r in dm.rooms.values() if shape is not None and r.label_mm is not None and shape.contains(Point(r.label_mm))]


def _room(dm: DatumModel, pt: Pt | None, by: str) -> RoomRecord:
    shape, known = _room_at(dm, pt)
    if shape is None:
        raise EditError("there is no closed room at that point; close its walls first")
    if known:
        return known[0]
    rid = dm.next_id("R")
    dm.rooms[rid] = RoomRecord(rid, "RUM", label_mm=pt, provenance=Provenance(by))
    return dm.rooms[rid]


def _add_constraint(dm: DatumModel, a: dict, by: str) -> str:
    kind = a["kind"]
    if kind == "room_area":
        r = _room(dm, _mm(dm, a), by)
        r.written_area_m2 = float(a["area_m2"])
        return f"noted that the sheet says {r.written_area_m2:g} m² in {r.name}; the checks compare it with the plan"
    if kind == "scale":
        k = float(a["scale_mm_per_px"])
        if k <= 0:
            raise EditError("scale_mm_per_px must be positive")
        dm.rescale(k / dm.transform.mean_scale)
        dm.transform.scale_source = by
        return f"set the scale to {k:.4f} mm/px; all dimensions are now only checks (priority reference)"
    if kind not in ("distance", "collinear", "flush"):
        raise EditError("kind must be distance, collinear, flush, room_area or scale")
    ids = [a["wall_a"], a["wall_b"]]
    if ids[0] == ids[1]:
        raise EditError("give two different walls; modify_wall sets a thickness")
    for wid in ids:
        if isinstance(_wall(dm, wid), FreeWall):
            raise EditError(f"wall {wid} is at an angle; dimensions can only be tied to level and plumb walls")
    orientation = dm.axes[dm.walls[ids[0]].axis_id].orientation
    if orientation != dm.axes[dm.walls[ids[1]].axis_id].orientation:
        raise EditError(f"walls {ids[0]} and {ids[1]} are not parallel")
    faces = [a.get("face_a") or "center", a.get("face_b") or "center"]
    if kind != "distance":
        faces = ["center"] * 2 if kind == "collinear" else [a.get("face") or "outer"] * 2
        if faces[0] in ("outer", "inner") and 0 in (dm.walls[w].outer_sign for w in ids):  # an inner wall: the faces already closest
            faces = [min(("neg", "pos"), key=lambda f: abs(dm.wall_face_mm(ids[0], f) - dm.wall_face_mm(ids[1], f)))] * 2
    if any(f not in FACES for f in faces):
        raise EditError(f"a face must be one of {', '.join(FACES)}")
    value = float(a["mm"]) if kind == "distance" else 0.0
    if value < 0 or kind == "distance" and value == 0:
        raise EditError("mm must be positive")
    stops = sorted((FaceRef("wall_face", w, FACES[f]) for w, f in zip(ids, faces)), key=lambda s: _eval_faceref(dm, s))
    cid = dm.next_id("C")
    dm.constraints[cid] = DatumConstraint(cid, "distance", orientation, a.get("priority") or "hard", stops, [value], provenance=Provenance(by))
    return f"added constraint {cid}: {stops[0].target_id}.{stops[0].face} to {stops[1].target_id}.{stops[1].face} = {value:.0f} mm"


# --- the entry point ------------------------------------------------------------------------------


def axis_shifts(dm: DatumModel, before: dict[str, float], but: str = "") -> str:
    """Which axes the solver moved, so that no edit has silent side effects."""
    moved = [f"{k} {x.pos_mm - before[k]:+.0f}" for k, x in dm.axes.items() if k in before and k != but and abs(x.pos_mm - before[k]) > 1]
    return f"; dimensions also moved axes by (mm): {', '.join(moved)}" if moved else ""


def _stay(dm: DatumModel, axes: dict[str, float], sizes: dict[str, float]) -> None:
    """Keep what is in place when a dimension went with its wall. The picture alone says less well where the other walls
    are than the printed dimension did, so they must not fall back to it."""
    for k, x in dm.axes.items():
        if k in axes and abs(x.pos_mm - axes[k]) > 0.1:
            x.pos_mm = axes[k]
            _evidence(dm, x)
    for k, c in dm.thickness_classes.items():
        if k in sizes and abs(c.thickness_mm - sizes[k]) > 0.1:
            dm.set_thickness(k, sizes[k])
            c.measured_mm = sizes[k]


def apply(dm: DatumModel, a: dict, ink: np.ndarray | None = None, by: str = "agent") -> str:
    """Do one edit and solve the plan again. Returns what was done; raises EditError and changes nothing if it can't be."""
    saved = deepcopy(dm.__dict__)
    before = {k: x.pos_mm for k, x in dm.axes.items()}
    sizes = {k: c.thickness_mm for k, c in dm.thickness_classes.items()}
    op = a.get("op")
    back, target = None, None
    try:
        if op == "add_wall":
            back = hold_openings(dm)
            note = _add_wall(dm, a, ink, by)
        elif op == "remove_walls":
            note = _remove_walls(dm, a)
        elif op == "modify_wall":
            note = _modify_wall(dm, a, by)
            back = hold_openings(dm)
        elif op == "merge_walls":
            note = _merge_walls(dm, a)
        elif op == "move_wall":
            back = hold_openings(dm)
            note, *target = _move_wall(dm, a, by)
        elif op == "add_opening":
            note = _add_opening(dm, a, by)
        elif op == "modify_opening":
            note = _modify_opening(dm, a)
        elif op == "remove_openings":
            note = _remove(dm.openings, a, dm, lambda o: _in_building(dm, o)[0], "openings")
        elif op == "place_fixture":
            note = _place_fixture(dm, a, by)
        elif op == "modify_fixture":
            note = _modify_fixture(dm, a)
        elif op == "remove_fixtures":
            outlines = as_scene(dm).fixtures
            note = _remove(dm.fixtures, a, dm, lambda f: outlines[f.id].outline_polygon().representative_point(), "fixtures")
        elif op == "rename_room":
            r = _room(dm, _mm(dm, a), by)
            note, r.name = f"renamed room {r.name} to {a['name']}", str(a["name"])
        elif op == "add_constraint":
            note = _add_constraint(dm, a, by)
            before = {} if a["kind"] == "scale" else before
        else:
            raise EditError("unknown edit")
        _tidy(dm)
        sc = solve_datum(dm)
        if op != "add_constraint" and dm.constraints != saved["constraints"]:
            _stay(dm, before, sizes)
            sc = solve_datum(dm)
        if len(sc.thickness_violations) > len(saved["solve_cache"].thickness_violations if saved["solve_cache"] else []):
            raise EditError(f"it does not fit the other dimensions: {sc.thickness_violations[-1]}")
        if op == "move_wall" and sc.conflicts:
            raise EditError(f"printed dimensions do not allow it: {sc.conflicts[0].message}")
        gone = back() if back else []
        if gone:
            note += f"; removed openings {gone}, whose wall no longer reaches them"
        if target:
            wid, wanted = target
            at = dm.wall_face_mm(wid)
            axis = dm.walls[wid].axis_id
            note += f", centre now at {at:.0f} mm"
            if abs(at - wanted) > 1:
                ties = [cid for cid, c in dm.constraints.items() if c.priority != "reference" and any(
                    s.target_id == axis or s.target_id in dm.walls and dm.walls[s.target_id].axis_id == axis for s in c.stops)]
                note += (f": {wanted - at:+.0f} mm short of where you asked, because dimensions {ties or 'elsewhere'} hold it. If one was"
                         " misread, change it with modify_constraint or remove_constraints")
            note += axis_shifts(dm, before, axis)
        else:
            note += axis_shifts(dm, before)
        if sc.conflicts:
            note += "; CONFLICTS: " + " | ".join(c.message for c in sc.conflicts)
        return note
    except BaseException as e:
        dm.__dict__.clear()
        dm.__dict__.update(saved)
        if isinstance(e, EditError) or not isinstance(e, (KeyError, ValueError, TypeError)):
            raise
        raise EditError(f"missing or bad argument {e}") from e
