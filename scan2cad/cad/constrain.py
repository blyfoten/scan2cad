"""Gives a plan exactly the constraints it needs, so that changing one dimension adjusts the rest.

That walls are level, plumb, in line with each other and end on each other is built into the plan: walls hang on axes,
and wall ends on the axes they meet. What is left to fix is where each axis is and how thick the walls are, one number
each. constrain() picks one constraint for each such number, no more and no fewer:

1. wall thicknesses, so that a changed dimension moves walls and does not swell them;
2. printed dimensions, short ones first. Those that follow from the others, such as totals and repeats, are "derived":
   they show the result and decide nothing;
3. construction dimensions, which are not printed, between walls that face each other.

Doors, windows, angled walls and loose wall ends hang on those walls; constrain_parts.py has their constraints.

release() takes this away again for edits to the walls themselves. set_dimension() lets a changed dimension decide, and
move_wall() lets a person put a wall somewhere else, which the dimensions then follow.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy

import numpy as np

from scan2cad.cad.constrain_parts import KINDS, parts
from scan2cad.cad.datum import DatumConstraint, DatumModel, FaceRef, Provenance, Pt
from scan2cad.cad.datum_solver import _build_var_map, _constraint_rows, explain_conflicts, solve_datum
from scan2cad.cad.plan_edit import (EditError, _evidence, _in_building, _in_the_way, _line, _overhang, _put, _spans, _tidy, _wall, apply,
                                    split_off, visible_ends)

FREE = 1e-6  # a row that adds less than this to the others follows from them
AGREE_MM = 0.5


class _Basis:
    """The numbers fixed so far. add() says whether a row fixes a new one."""

    def __init__(self, n: int):
        self.q = np.zeros((0, n))

    def add(self, row: np.ndarray) -> bool:
        row = row / np.linalg.norm(row)
        for _ in range(2):  # twice, for the rounding
            row = row - self.q.T @ (self.q @ row)
        size = np.linalg.norm(row)
        if size > FREE:
            self.q = np.vstack([self.q, row / size])
        return size > FREE


def _row(dm: DatumModel, c: DatumConstraint) -> np.ndarray | None:
    vmap, u0, *_ = _build_var_map(dm)
    rows = _constraint_rows(dm, vmap, u0, c)
    return rows[0][0] if rows else None


def _fixed_rows(dm: DatumModel) -> list[np.ndarray]:
    vmap, u0, axes, classes = _build_var_map(dm)
    unit = np.eye(len(u0))
    return ([unit[vmap["axis", a]] for a in axes if dm.axes[a].pinned]
            + [unit[vmap["thickness", t]] for t in classes if dm.thickness_classes[t].locked])


def _at(dm: DatumModel, ref: FaceRef) -> float:
    return dm.axes[ref.target_id].pos_mm if ref.kind == "axis" else dm.wall_face_mm(ref.target_id, ref.face)


def _between(dm: DatumModel, orientation: str) -> list[DatumConstraint]:
    """Dimensions that could be drawn between two walls, those a person would choose first: the clear distance to the
    nearest wall alongside."""
    walls = [(at, t, lo, hi, w.id) for w, at, t, lo, hi in _spans(dm, orientation)]
    options = []
    for i, (a, ta, a0, a1, wa) in enumerate(sorted(walls)):
        for b, tb, b0, b1, wb in sorted(walls)[i + 1:]:
            if dm.walls[wa].axis_id == dm.walls[wb].axis_id:
                continue
            gap = (b - tb / 2) - (a + ta / 2)
            faces = ("pos", "neg") if gap > 1 else min(("neg", "neg"), ("pos", "pos"),  # a step in a facade
                                                       key=lambda f: -abs(dm.wall_face_mm(wb, f[1]) - dm.wall_face_mm(wa, f[0])))
            alongside = min(a1, b1) - max(a0, b0) > 0
            options.append((not alongside, abs(gap), wa, wb, faces))
    out = []
    for _, _, wa, wb, (fa, fb) in sorted(options):
        stops = sorted((FaceRef("wall_face", wa, fa), FaceRef("wall_face", wb, fb)), key=lambda s: _at(dm, s))
        out.append(DatumConstraint(f"K_{stops[0].target_id}{stops[0].face}_{stops[1].target_id}{stops[1].face}", "distance",
                                   orientation, "hard", stops, [_at(dm, stops[1]) - _at(dm, stops[0])],
                                   provenance=Provenance("construction"), construction=True))
    walled = {w.axis_id for w in dm.walls.values()}
    axes = sorted((x for x in dm.axes.values() if x.orientation == orientation), key=lambda x: x.pos_mm)
    for a, b in zip(axes, axes[1:]):  # an axis that only carries a wall end or a dimension
        if not {a.id, b.id} <= walled:
            out.append(DatumConstraint(f"K_{a.id}_{b.id}", "distance", orientation, "hard", [FaceRef("axis", a.id), FaceRef("axis", b.id)],
                                       [b.pos_mm - a.pos_mm], provenance=Provenance("construction"), construction=True))
    return out


def release(dm: DatumModel) -> None:
    """Only what the drawing or a person says: printed dimensions all count again, and the rest is free."""
    dm.constraints = {k: c for k, c in dm.constraints.items() if not c.construction}
    for c in dm.constraints.values():
        if c.derived:
            c.priority, c.derived = "hard", False


def _tie_ends(dm: DatumModel) -> None:
    """Hang each wall end on the wall it touches, which is not always the nearest axis. Nothing moves."""
    for orientation in "vh":
        others = list(_spans(dm, "h" if orientation == "v" else "v"))
        for w, centre, *_ in list(_spans(dm, orientation)):
            i = 1 if orientation == "v" else 0
            for end, p in zip((w.start, w.end), dm.wall_endpoints_mm(w.id)):
                touching = [(abs(p[i] - at), v.axis_id) for v, at, t, lo, hi in others
                            if abs(p[i] - at) <= t / 2 + dm.wall_thickness(w.id) / 2 + 1 and lo - 1 <= centre <= hi + 1]
                if touching and end.axis_id not in {a for _, a in touching}:
                    end.axis_id, end.free_mm = min(touching)[1], None
                    end.offset_mm = p[i] - dm.axes[end.axis_id].pos_mm


def _split_chains(dm: DatumModel) -> None:
    for k, c in list(dm.constraints.items()):
        if c.kind == "dim_chain":
            del dm.constraints[k]
            for i, v in enumerate(c.values_mm):
                part = deepcopy(c)
                part.id, part.kind, part.stops, part.values_mm = k if i == 0 else dm.next_id("C"), "distance", c.stops[i:i + 2], [v]
                dm.constraints[part.id] = part


def _drop_conflicts(dm: DatumModel, keep: str | None) -> list[str]:
    """Dimensions that can't all hold: make those a check only without which most of the others agree."""
    dropped = []
    while True:
        solved = solve_datum(dm)
        if not solved.conflicts:
            return dropped
        vmap, u0, *_ = _build_var_map(dm)
        rows = {k: [(r, b) for r, b, _ in _constraint_rows(dm, vmap, u0, c)] for k, c in dm.constraints.items() if c.priority == "hard"}
        rows = {k: r for k, r in rows.items() if r}
        fixed = [(r, float(r @ u0)) for r in _fixed_rows(dm)]

        def left(cid: str) -> float:
            found = explain_conflicts(dm, {k: r for k, r in rows.items() if k != cid}, fixed, u0)
            return max((c.max_residual_mm for c in found), default=0.0)

        among = [c for c in solved.conflicts[0].constraint_ids if c != keep]
        if not among:
            return dropped
        worst = min(among, key=lambda c: (left(c), dm.constraints[c].provenance.confidence))
        dm.constraints[worst].priority = "reference"
        dropped.append(worst)


def constrain(dm: DatumModel, keep: str | None = None) -> list[str]:
    """Fix every axis and thickness once, where they are now. Returns printed dimensions that contradict the others and
    are therefore only checks; `keep` is never one of them."""
    release(dm)
    _split_chains(dm)
    dropped = _drop_conflicts(dm, keep)
    _tie_ends(dm)
    for t in dm.thickness_classes.values():
        t.locked = False  # older plans; the constraint added below takes over and can be changed
    basis = _Basis(len(dm.axes) + len(dm.thickness_classes))
    for row in _fixed_rows(dm):
        basis.add(row)
    for tid, t in dm.thickness_classes.items():
        c = DatumConstraint(f"K_{tid}", "thickness", "t", "hard", [FaceRef("thickness", tid)], [t.thickness_mm],
                            provenance=Provenance("construction"), construction=True)
        if basis.add(_row(dm, c)):
            dm.constraints[c.id] = c
    given = [c for c in dm.constraints.values() if c.priority == "hard" and not c.construction]
    for c in sorted(given, key=lambda c: c.values_mm[0] if c.values_mm else 0.0):
        row = _row(dm, c)
        if row is None:  # in line already, or its wall is gone
            c.priority = "reference"
        elif not basis.add(row):
            c.priority, c.derived = "reference", True
    for orientation in "vh":
        for c in _between(dm, orientation):
            if basis.add(_row(dm, c)):
                dm.constraints[c.id] = c
    solve_datum(dm)
    dm.constraints.update((c.id, c) for c in parts(dm).constraints)
    return dropped


# --- what does not hang on an axis follows the nearest wall ---------------------------------------


def _hold(dm: DatumModel) -> Callable[[], None]:
    """Remember how far dividers, fixtures and names are from the nearest wall. Calling the result, after walls
    have moved, puts them at the same distance."""
    spans = {o: [(w.id, f, dm.wall_face_mm(w.id, f), lo - t, hi + t) for w, _, t, lo, hi in _spans(dm, o) for f in ("neg", "pos")]
             for o in "vh"}

    def tie(orientation: str, at: float, across: float) -> Callable[[], float]:
        faces = spans[orientation]
        if not faces:
            return lambda: 0.0
        wid, face, was, *_ = min(faces, key=lambda f: (not f[3] <= across <= f[4], abs(f[2] - at)))
        return lambda: dm.wall_face_mm(wid, face) - was

    def point(p: Pt) -> Callable[[], Pt]:
        dx, dy = tie("v", p[0], p[1]), tie("h", p[1], p[0])
        return lambda: (float(p[0] + dx()), float(p[1] + dy()))

    todo: list[Callable[[], None]] = []

    def follow(owner, name: str) -> None:
        if getattr(owner, name) is not None:
            to = point(getattr(owner, name))
            todo.append(lambda: setattr(owner, name, to()))

    for d in dm.dividers.values():
        follow(d, "a_mm"), follow(d, "b_mm")
    for f in dm.fixtures.values():
        follow(f, "pos_mm")
    for r in dm.rooms.values():
        follow(r, "label_mm")
    for t in dm.texts:
        follow(t, "pos")
    lines = [(i, point(tuple(np.mean(line, axis=0))), np.mean(line, axis=0)) for i, line in enumerate(dm.lines) if line]

    def back() -> None:
        for act in todo:
            act()
        for i, to, was in lines:
            d = np.array(to()) - was
            dm.lines[i] = [(float(x + d[0]), float(y + d[1])) for x, y in dm.lines[i]]

    return back


# --- changing a dimension -------------------------------------------------------------------------


def _order(dm: DatumModel) -> dict[tuple[str, str], bool]:
    """Which of two parallel walls that pass each other lies first. Walls that meet the same crossing wall from both sides
    overlap by its thickness, and may slide past each other."""
    out = {}
    slack = 1.5 * max((dm.wall_thickness(w) for w in dm.walls), default=0.0)
    for orientation in "vh":
        walls = list(_spans(dm, orientation))
        for i, (w, at, _, lo, hi) in enumerate(walls):
            for v, bt, _, vlo, vhi in walls[i + 1:]:
                if min(hi, vhi) - max(lo, vlo) > slack and abs(at - bt) > 1:
                    out[w.id, v.id] = at < bt
    return out


def _gives_way(dm: DatumModel, c: DatumConstraint, fixed: str) -> DatumConstraint:
    """The dimension that must stop deciding when the derived dimension `c` starts to."""
    owners, rows = [], []
    for k in dm.constraints.values():
        if k.priority == "hard" and (row := _row(dm, k)) is not None:
            owners.append(k)
            rows.append(row)
    pins = _fixed_rows(dm)
    share, *_ = np.linalg.lstsq(np.vstack(rows + pins).T, _row(dm, c), rcond=None)
    part = [k for k, s in zip(owners, share) if abs(s) > 1e-6 and k.kind == "distance" and k.values_mm[0] > 0]
    if not part:
        raise EditError("only wall thicknesses decide this dimension; change those instead")
    far = 1 if fixed == "start" else -1
    return max(part, key=lambda k: (k.construction, far * sum(_at(dm, s) for s in k.stops)))


def _fits(dm: DatumModel) -> dict[str, tuple[float, float, set[str]]]:
    """For each opening: how far it sticks out of its wall, how much of it is in a crossing wall, and which openings it overlaps."""
    out = {}
    for o in dm.openings.values():
        over = {p.id for p in dm.openings.values() if p.id != o.id and p.wall_id == o.wall_id
                and abs(p.offset_mm - o.offset_mm) < (p.width_mm + o.width_mm) / 2 - 1}
        out[o.id] = _overhang(dm, o, o.wall_id, o.offset_mm), _in_the_way(dm, o)[0], over
    return out


def _decide(dm: DatumModel, c: DatumConstraint, value: float, fixed: str, by: str) -> None:
    """Move the axes so that dimension `c` gets its new value."""
    if c.priority != "hard":
        row = _row(dm, c)
        if row is None:
            raise EditError(f"{c.id} measures a wall that is gone")
        c.values_mm = [_at(dm, c.stops[1]) - _at(dm, c.stops[0])]
        gave = _gives_way(dm, c, fixed)
        if gave.construction:
            del dm.constraints[gave.id]
        else:
            gave.priority, gave.derived = "reference", True
    if c.kind == "distance":
        mine = [x for x in dm.axes.values() if x.orientation == c.orientation]
        for x in mine:
            x.pinned = False
        (min if fixed == "start" else max)(mine, key=lambda x: x.pos_mm).pinned = True
    c.values_mm, c.priority, c.derived, c.provenance = [float(value)], "hard", False, Provenance(by)
    solved = solve_datum(dm)
    if solved.conflicts or solved.thickness_violations:
        raise EditError("the other dimensions leave no room for that")


def _follow(dm: DatumModel, change: Callable[[dict[str, float]], None], doors_stay: bool = False) -> None:
    """Make a change to axes, thicknesses or the values of what hangs on the walls, and let everything on them follow.
    With `doors_stay`, doors and windows only follow the nearest wall when they would otherwise be in its way.
    Raises EditError when the result is no longer the same building."""
    places = {o.id: _in_building(dm, o) for o in dm.openings.values()}
    order, back, hung = _order(dm), _hold(dm), parts(dm)
    values, fits = hung.values(), _fits(dm)
    change(values)
    back()
    try:
        hung.place(values)
    except ValueError as e:
        raise EditError(str(e)) from e
    if doors_stay:
        followed = {k: (o.offset_mm, o.side, o.hinge) for k, o in dm.openings.items()}
        stay = {k for k, o in dm.openings.items() if _put(dm, o, o.wall_id, places[k], fits[k][0])}
        while blocked := {k for k, (past, inside, over) in _fits(dm).items() if k in stay and (
                past > fits[k][0] + 5 or inside > fits[k][1] + 5 or over - fits[k][2])}:
            for k in blocked:
                o = dm.openings[k]
                o.offset_mm, o.side, o.hinge = followed[k]
            stay -= blocked
    now = _order(dm)
    crossed = [k for k, first in order.items() if now.get(k, first) != first]
    if crossed:
        raise EditError(f"wall {crossed[0][0]} would end up on the other side of wall {crossed[0][1]}")
    for wid in [*dm.walls, *dm.free_walls]:
        if _line(dm, wid)[2] < 1:
            raise EditError(f"wall {wid} would disappear")
    for oid, (past, inside, over) in _fits(dm).items():
        name = f"{dm.openings[oid].kind} {oid}"
        if past > fits[oid][0] + 5:
            raise EditError(f"{name} would no longer fit in its wall")
        if inside > fits[oid][1] + 5:
            raise EditError(f"{name} would run into a crossing wall")
        if over - fits[oid][2]:
            raise EditError(f"{name} would overlap {min(over - fits[oid][2])}")
    for x in dm.axes.values():
        _evidence(dm, x)
    for t in dm.thickness_classes.values():
        t.measured_mm = t.thickness_mm


def set_dimension(dm: DatumModel, cid: str, value: float, fixed: str = "start", by: str = "user") -> str:
    """Give one dimension a new length and let the plan follow. `fixed` is the side of the building that stays where it
    is: "start" is left or bottom, "end" right or top. When the dimension is derived, the part of it farthest from that
    side takes up the change. Changes nothing if the plan can't follow."""
    c = dm.constraints[cid]
    if c.kind not in KINDS | {"distance", "thickness"}:
        raise EditError(f"{cid} has no length to change")
    if value < 0 or value == 0 and c.kind not in ("opening_at", "wall_at"):
        raise EditError("a length must be positive")
    if c.kind == "angle" and not 0 < value < 90:
        raise EditError("give the angle to level, between 0 and 90 degrees")
    saved, old = deepcopy(dm.__dict__), c.values_mm[0]
    try:
        def change(values: dict[str, float]) -> None:
            if c.kind in KINDS:
                values[cid] = float(value)
            else:
                _decide(dm, c, value, fixed, by)

        _follow(dm, change)
        followed = []
        for k in dm.constraints.values():
            if k.derived:
                new = _at(dm, k.stops[1]) - _at(dm, k.stops[0])
                if abs(new - k.values_mm[0]) > AGREE_MM:
                    followed.append(f"{k.id} {k.values_mm[0]:.0f} -> {new:.0f}")
                k.values_mm = [new]
        solve_datum(dm)
        now_hung = parts(dm).constraints
        dm.constraints = {k: v for k, v in dm.constraints.items() if v.kind not in KINDS} | {k.id: k for k in now_hung}
        return f"{cid}: {old:.0f} -> {value:.0f} {'degrees' if c.kind == 'angle' else 'mm'}" + (f"; these dimensions followed: {', '.join(followed)}" if followed else "")
    except BaseException:
        dm.__dict__.clear()
        dm.__dict__.update(saved)
        raise


def _line_up(dm: DatumModel, aid: str) -> None:
    """Put the walls of an axis on another axis when they are exactly in line with it, so that they stay in line."""
    mine = [w for w in dm.walls.values() if w.axis_id == aid]
    if any(s.kind == "axis" and s.target_id == aid for c in dm.constraints.values() if not c.construction for s in c.stops):
        return
    for x in dm.axes.values():
        if x.id == aid or x.orientation != dm.axes[aid].orientation:
            continue
        refs = {w.id: ref for w in mine for ref, half in (("neg", -0.5), ("pos", 0.5), ("center", 0.0))
                if abs(dm.wall_face_mm(w.id) + half * dm.wall_thickness(w.id) - x.pos_mm) < AGREE_MM}
        if len(refs) < len(mine):
            continue
        shift = dm.axes[aid].pos_mm - x.pos_mm
        for w in mine:
            w.ref = refs[w.id]
        for w in dm.walls.values():
            for end in (w.start, w.end):
                if end.axis_id == aid:
                    end.offset_mm += shift
        dm.merge_axes(x.id, aid)
        return


def move_wall(dm: DatumModel, wid: str, shift: float, alone: bool = False, by: str = "user") -> str:
    """Move a wall sideways, together with the walls in line with it unless `alone`. All other walls stay, and so
    do the doors and windows in them unless they are in its way. The dimensions to it follow, also printed ones: a person put the wall there. Changes nothing if the plan can't follow."""
    if wid not in dm.walls:
        _wall(dm, wid)
        raise EditError(f"wall {wid} is at an angle; move its ends instead")
    saved = deepcopy(dm.__dict__)
    try:
        if alone:
            release(dm)
            split_off(dm, wid, by)
            constrain(dm)
        aid = dm.walls[wid].axis_id

        def change(_) -> None:
            dm.axes[aid].pos_mm += shift

        _follow(dm, change, doors_stay=True)
        followed = []
        for c in dm.constraints.values():
            if c.kind != "distance" or c.priority != "hard" and not c.derived:
                continue
            new = _at(dm, c.stops[1]) - _at(dm, c.stops[0])
            if abs(new - c.values_mm[0]) > 1e-6:
                if not c.construction:
                    followed.append(f"{c.id} {c.values_mm[0]:.0f} -> {abs(new):.0f}")
                    c.provenance = Provenance(by)
                if new < 0:
                    c.stops.reverse()
                c.values_mm = [abs(new)]
        _line_up(dm, aid)
        _tidy(dm)
        constrain(dm)
        return f"moved wall {wid} by {shift:+.0f} mm" + (f"; these dimensions followed: {', '.join(followed)}" if followed else "")
    except BaseException:
        dm.__dict__.clear()
        dm.__dict__.update(saved)
        raise


def joints(dm: DatumModel) -> dict[str, list[tuple[str, bool] | None]]:
    """For both ends of each level or plumb wall: the crossing wall it is joined to, and whether that is a corner, where
    the crossing wall ends too, rather than somewhere along it. None for an end that meets no crossing wall."""
    out: dict[str, list[tuple[str, bool] | None]] = {}
    spans = {o: list(_spans(dm, o)) for o in "vh"}
    for orientation, i in (("v", 1), ("h", 0)):
        others = spans["h" if orientation == "v" else "v"]
        for w, centre, t, *_ in spans[orientation]:
            out[w.id] = []
            for p in dm.wall_endpoints_mm(w.id):
                met = [(abs(p[i] - at), v.id, v.axis_id, vt) for v, at, vt, lo, hi in others
                       if abs(p[i] - at) <= (vt + t) / 2 + 1 and lo - 1 <= centre <= hi + 1]
                if not met:
                    out[w.id].append(None)
                    continue
                _, vid, aid, vt = min(met)
                line = [(lo, hi) for v, _, _, lo, hi in others if v.axis_id == aid]  # a long wall can be in pieces
                past = (t + vt) / 2 + 1
                goes_on = any(lo < centre - past and hi > centre - t / 2 - 1 for lo, hi in line) and any(
                    hi > centre + past and lo < centre + t / 2 + 1 for lo, hi in line)
                out[w.id].append((vid, not goes_on))
    return out


def move_end(dm: DatumModel, wid: str, end: int, along: float, across: float, alone: bool = False, by: str = "user") -> str:
    """Move the start (0) or end (1) of a level or plumb wall and keep it joined. `along` and `across` are mm to the right
    or up, along the wall and square to it. At a corner the crossing wall comes along, and an end somewhere on a wall
    slides on it. An end that meets nothing makes the wall longer or shorter. `alone` leaves the walls in line with it. Changes nothing if the plan can't follow."""
    if wid not in dm.walls:
        _wall(dm, wid)
        raise EditError(f"wall {wid} is at an angle")
    saved, notes = deepcopy(dm.__dict__), []
    try:
        joint = joints(dm)[wid][end]
        if abs(across) > 0.05:
            notes.append(move_wall(dm, wid, across, alone, by))
        if abs(along) > 0.05 and joint is not None and joint[1]:
            notes.append(move_wall(dm, joint[0], along, by=by))
        elif abs(along) > 0.05 and joint is None:
            p = list(visible_ends(dm, wid)[end])
            p[0 if dm.axes[dm.walls[wid].axis_id].orientation == "h" else 1] += along
            x, y = dm.transform.to_px(*p)
            release(dm)
            notes.append(apply(dm, {"op": "modify_wall", "id": wid, f"x{end}": x, f"y{end}": y}, None, by))
            constrain(dm)
        if joint is not None and joints(dm)[wid][end] is None:
            raise EditError(f"wall {wid} would slide off wall {joint[0]}")
        return "; ".join(notes) or "nothing to move: that end stays on its wall"
    except BaseException:
        dm.__dict__.clear()
        dm.__dict__.update(saved)
        raise


# --- showing the constraints ----------------------------------------------------------------------


def marks(dm: DatumModel) -> list[dict]:
    """What holds the plan together, as symbols in mm: level and plumb walls, walls in line, wall ends on walls, angles,
    fixed axes, and the dimensions with their role."""
    out = []
    line_up: dict[str, list[tuple[float, float]]] = {}
    for orientation in "vh":
        def at(along: float, across: float, turned: bool = orientation == "h") -> Pt:
            return (along, across) if turned else (across, along)

        for w, centre, _, lo, hi in _spans(dm, orientation):
            out.append({"kind": "level" if orientation == "h" else "plumb", "at": at((lo + hi) / 2, centre), "id": w.id})
            line_up.setdefault(w.axis_id, []).append((lo, hi))
            for end, p in zip((w.start, w.end), dm.wall_endpoints_mm(w.id)):
                if end.axis_id:
                    out.append({"kind": "on_edge", "at": p, "id": w.id})
        for aid, x in dm.axes.items():
            if x.orientation == orientation and aid in line_up:
                pieces = sorted(line_up[aid])
                out += [{"kind": "in_line", "at": at(b, x.pos_mm), "to": at(c, x.pos_mm), "id": aid}
                        for (_, b), (c, _) in zip(pieces, pieces[1:]) if c > b]
                if x.pinned:
                    out.append({"kind": "fixed", "at": at(pieces[0][0], x.pos_mm), "id": aid})
        spans = {w.id: (lo, hi) for w, _, _, lo, hi in _spans(dm, orientation)}
        shown: set[tuple[int, int]] = set()  # repeats are drawn once
        for c in sorted(dm.constraints.values(), key=lambda c: c.derived):
            if c.kind == "distance" and c.orientation == orientation and all(s.kind == "axis" or s.target_id in dm.walls for s in c.stops):
                ends = tuple(round(_at(dm, s)) for s in c.stops)
                if ends in shown:
                    continue
                shown.add(ends)
                near = [spans[s.target_id] for s in c.stops if s.target_id in spans]
                lo, hi = max((a for a, _ in near), default=0.0), min((b for _, b in near), default=0.0)
                place = lo + (hi - lo) * (0.2 + 0.6 * (len(shown) * 0.382 % 1))  # spread, so that they can be told apart
                a, b = (at(place, _at(dm, s)) for s in c.stops)
                role = "construction" if c.construction else "derived" if c.derived else "check" if c.priority == "reference" else "decides"
                out.append({"kind": "distance", "at": a, "to": b, "id": c.id, "role": role, "mm": round(c.values_mm[0], 1)})
    return out + parts(dm).marks
