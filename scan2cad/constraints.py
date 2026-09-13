"""Axis-based constraint solving: where coordinates stop being measurements and become decisions.

Every stage before this one measures. Measurements disagree: two walls that are one wall in the
building arrive 1.4 mm apart, a corner that closes in the building leaves a 90 mm gap, and a
3000 mm room measures 3002.75. Snapping each number independently does not fix that -- round five
rooms in a row to the nearest 100 mm and they can sum to 15000 while the exterior wall you
rounded separately says 15100. You get prettier numbers and a broken drawing.

So the coordinates are solved, not rounded:

  1. **Axes.** Every vertical wall's centre X is clustered onto a shared axis, every horizontal
     wall's centre Y likewise. Walls then *reference* an axis rather than carrying their own
     float, which makes collinearity exact by construction instead of something to repair.
  2. **Spacings.** The gaps between adjacent axes -- not their absolute positions, since the
     sheet origin is an arbitrary image corner -- are snapped to the 100 mm building module
     where the residual is small enough to believe, and left alone where it is not.
  3. **Junctions.** Wall ends are extended or trimmed to the perpendicular axis they nearly
     meet, so a corner closes exactly rather than within a tolerance.

Provenance travels with every axis. A coordinate that moved because a dimension string said so
is different in kind from one that moved because it was within 12 mm of a module line, and a
caller that cannot tell them apart cannot tell you which numbers to trust.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

from scan2cad import standards
from scan2cad.models import LineSegment, Point2D, Wall, WallType


class Provenance(str, Enum):
    """Why an axis sits where it does."""

    MEASURED = "measured"      # the mean of what was observed, unmoved
    SNAPPED = "snapped"        # moved onto the module grid, because it was already close
    READ = "read"              # fixed by a dimension string on the sheet


@dataclass
class Axis:
    """One grid line: a shared coordinate that some number of walls all lie on."""

    id: int
    horizontal: bool           # True: a Y axis holding horizontal walls
    position: float            # in frame units
    measured: float            # where the observations put it, before any snap
    members: int = 0
    provenance: Provenance = Provenance.MEASURED

    @property
    def moved(self) -> float:
        return self.position - self.measured


@dataclass
class SolveReport:
    """What the solve did, in terms a reader can check against the drawing."""

    x_axes: int = 0
    y_axes: int = 0
    walls_in: int = 0
    walls_out: int = 0
    spacings_snapped: int = 0
    spacings_total: int = 0
    junctions_closed: int = 0
    max_move_mm: float = 0.0
    median_snap_residual_mm: float = 0.0
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "x_axes": self.x_axes,
            "y_axes": self.y_axes,
            "walls_in": self.walls_in,
            "walls_out": self.walls_out,
            "spacings_snapped": self.spacings_snapped,
            "spacings_total": self.spacings_total,
            "junctions_closed": self.junctions_closed,
            "max_move_mm": round(self.max_move_mm, 1),
            "median_snap_residual_mm": round(self.median_snap_residual_mm, 2),
            "notes": self.notes,
        }


def prune_isolated(
    walls: Sequence[Wall],
    mm_per_unit: float,
    join_tolerance_mm: float = 250.0,
    keep_fraction: float = 0.40,
) -> Tuple[List[Wall], List[Wall]]:
    """Keeps the connected wall network and discards what merely looks like walls.

    This is the architectural fact the vectorizer does not know: a wall is part of a network. It
    meets other walls, and together they enclose the building. A bed, a sofa, a kitchen island
    and a dining table are closed rectangles that touch nothing -- drawn at a similar pen weight,
    indistinguishable stroke by stroke, and obvious the moment connectivity is considered.

    On the villa sheet the reconstruction traced the bed, the sofa and the dining chairs as walls
    while missing real ones, and no threshold on stroke width separates them: the drawing uses
    the same weight for both. Connectivity does, in one step and with nothing to tune.

    Size alone cannot decide it: a large bed and a small detached garage have similar total
    wall length. Position can. Furniture sits *inside* the building footprint; an outbuilding
    sits beside it. So a small component is discarded only when it lies within the footprint of
    the largest one, and a detached structure outside that footprint is kept whatever its size.

    Returns (kept, discarded).
    """
    if not walls:
        return [], []

    tolerance = join_tolerance_mm / mm_per_unit if mm_per_unit > 0 else 20.0

    # Union-find over walls that touch. Segment proximity rather than endpoint equality: a
    # T-junction meets the middle of its partner, not its end.
    parent = list(range(len(walls)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    for i, wall in enumerate(walls):
        for j in range(i + 1, len(walls)):
            other = walls[j]
            if (other.centerline.distance_to_point(wall.centerline.start) <= tolerance
                    or other.centerline.distance_to_point(wall.centerline.end) <= tolerance
                    or wall.centerline.distance_to_point(other.centerline.start) <= tolerance
                    or wall.centerline.distance_to_point(other.centerline.end) <= tolerance):
                union(i, j)

    components: Dict[int, List[int]] = {}
    for i in range(len(walls)):
        components.setdefault(find(i), []).append(i)

    lengths = {root: sum(walls[i].centerline.length for i in members)
               for root, members in components.items()}

    def bounds(members: Sequence[int]) -> Tuple[float, float, float, float]:
        xs = [v for i in members for v in (walls[i].centerline.start.x, walls[i].centerline.end.x)]
        ys = [v for i in members for v in (walls[i].centerline.start.y, walls[i].centerline.end.y)]
        return min(xs), min(ys), max(xs), max(ys)

    main_root = max(lengths, key=lambda r: lengths[r])
    largest = lengths[main_root]
    mx0, my0, mx1, my1 = bounds(components[main_root])

    kept: List[Wall] = []
    discarded: List[Wall] = []
    for root, members in components.items():
        if root == main_root or lengths[root] >= keep_fraction * largest:
            kept.extend(walls[i] for i in members)
            continue

        x0, y0, x1, y1 = bounds(members)
        inside = (x0 >= mx0 - tolerance and y0 >= my0 - tolerance
                  and x1 <= mx1 + tolerance and y1 <= my1 + tolerance)
        target = discarded if inside else kept
        target.extend(walls[i] for i in members)

    return kept, discarded


def snap_lengths(
    walls: Sequence[Wall],
    mm_per_unit: float,
    quantum_mm: float = 10.0,
) -> List[Wall]:
    """Rounds every wall endpoint to the nearest `quantum_mm` of building.

    The last step, after the axes are solved, so it tidies coordinates that are already
    consistent rather than pulling apart ones that agree. A drawing that reads 3002.754 is not
    more accurate than one that reads 3000 -- the extra digits are noise from the raster, and
    they make the DXF unpleasant to work with in a way that is out of all proportion to their
    size.
    """
    if mm_per_unit <= 0 or quantum_mm <= 0:
        return list(walls)

    quantum = quantum_mm / mm_per_unit

    def snap(value: float) -> float:
        return round(value / quantum) * quantum

    snapped: List[Wall] = []
    for wall in walls:
        line = wall.centerline
        rebuilt = Wall(
            id=wall.id,
            centerline=LineSegment(Point2D(snap(line.start.x), snap(line.start.y)),
                                   Point2D(snap(line.end.x), snap(line.end.y))),
            thickness=wall.thickness,
            thickness_px=wall.thickness_px,
            wall_type=wall.wall_type,
        )
        rebuilt.generate_boundary()
        snapped.append(rebuilt)
    return snapped


def snap_thicknesses(
    walls: Sequence[Wall],
    mm_per_unit: float,
    tolerance_mm: float = 45.0,
) -> List[Wall]:
    """Rounds each wall to the nearest thickness a Swedish wall is actually built at.

    Walls come in a small set of thicknesses because they are built from standard studs and
    boards, so a measured 181.3 mm is a 170 mm wall read through a raster, not a wall anybody
    built. Snapping is also what makes the wall *boundary* land on round numbers -- the faces
    sit at the centreline plus half the thickness, so an unsnapped thickness leaves every
    polygon corner ragged however carefully the centreline was solved.

    A measurement further than `tolerance_mm` from any standard value is left alone. It is more
    likely to be two walls read as one, or a wall abutting furniture, than a wall of an unheard-of
    thickness -- and either way inventing a thickness for it would hide the problem.
    """
    if mm_per_unit <= 0:
        return list(walls)

    snapped: List[Wall] = []
    for wall in walls:
        thickness_mm = wall.thickness_px * mm_per_unit
        result = standards.snap_to_set(thickness_mm, standards.WALL_THICKNESS_MM, tolerance_mm)
        corrected_mm = result.corrected

        rebuilt = Wall(
            id=wall.id,
            centerline=wall.centerline,
            thickness=corrected_mm / 1000.0,
            thickness_px=corrected_mm / mm_per_unit,
            wall_type=(WallType.EXTERIOR if corrected_mm >= standards.EXTERIOR_THRESHOLD_MM
                       else WallType.INTERIOR),
        )
        rebuilt.generate_boundary()
        snapped.append(rebuilt)
    return snapped


def _cluster(values: Sequence[Tuple[int, float]], tolerance: float) -> List[List[Tuple[int, float]]]:
    """Groups (index, coordinate) pairs whose coordinates lie within `tolerance` of the run."""
    if not values:
        return []
    ordered = sorted(values, key=lambda item: item[1])
    groups: List[List[Tuple[int, float]]] = [[ordered[0]]]
    for item in ordered[1:]:
        if item[1] - groups[-1][-1][1] <= tolerance:
            groups[-1].append(item)
        else:
            groups.append([item])
    return groups


def solve(
    walls: Sequence[Wall],
    mm_per_unit: float,
    cluster_tolerance_mm: float = 120.0,
    grid_mm: float = standards.MODULE_MM,
    snap_tolerance_mm: float = 25.0,
    junction_reach_mm: float = 400.0,
    orthogonal_tolerance_deg: float = 12.0,
) -> Tuple[List[Wall], List[Axis], SolveReport]:
    """Solves wall coordinates onto a consistent axis grid and closes the junctions.

    `cluster_tolerance_mm` is the width of "these are the same wall line". A wall thickness is
    the natural scale: two centrelines closer together than one wall is thick cannot be two
    separate walls. `snap_tolerance_mm` is how far a spacing may be moved to reach the module --
    deliberately much smaller, because moving a spacing 90 mm to make it look tidy is inventing
    a dimension, not correcting one.

    Diagonal walls are passed through untouched rather than forced orthogonal. A staircase or a
    splayed bay is real geometry, and this solver has nothing true to say about it.
    """
    report = SolveReport(walls_in=len(walls))
    if not walls or mm_per_unit <= 0:
        report.notes.append("nothing to solve")
        return list(walls), [], report

    cluster_units = cluster_tolerance_mm / mm_per_unit
    snap_units = snap_tolerance_mm / mm_per_unit
    reach_units = junction_reach_mm / mm_per_unit

    vertical: List[Tuple[int, float]] = []
    horizontal: List[Tuple[int, float]] = []
    diagonal: List[int] = []
    for index, wall in enumerate(walls):
        line = wall.centerline
        if line.length < 1e-9:
            continue
        if line.is_vertical(orthogonal_tolerance_deg):
            vertical.append((index, (line.start.x + line.end.x) / 2.0))
        elif line.is_horizontal(orthogonal_tolerance_deg):
            horizontal.append((index, (line.start.y + line.end.y) / 2.0))
        else:
            diagonal.append(index)

    axes: List[Axis] = []
    axis_of: Dict[int, Axis] = {}

    for members, is_horizontal in ((vertical, False), (horizontal, True)):
        for group in _cluster(members, cluster_units):
            position = sum(coord for _, coord in group) / len(group)
            axis = Axis(id=len(axes), horizontal=is_horizontal, position=position,
                        measured=position, members=len(group))
            axes.append(axis)
            for index, _ in group:
                axis_of[index] = axis

    x_axes = [a for a in axes if not a.horizontal]
    y_axes = [a for a in axes if a.horizontal]
    report.x_axes, report.y_axes = len(x_axes), len(y_axes)

    residuals = _snap_spacings(x_axes, grid_mm, snap_units, mm_per_unit, report)
    residuals += _snap_spacings(y_axes, grid_mm, snap_units, mm_per_unit, report)
    if residuals:
        residuals.sort()
        report.median_snap_residual_mm = residuals[len(residuals) // 2]

    solved = _rebuild(walls, axis_of, diagonal, reach_units, x_axes, y_axes, report)
    report.max_move_mm = max((abs(a.moved) * mm_per_unit for a in axes), default=0.0)
    report.walls_out = len(solved)
    return solved, axes, report


def _snap_spacings(
    axes: List[Axis],
    grid_mm: float,
    snap_units: float,
    mm_per_unit: float,
    report: SolveReport,
) -> List[float]:
    """Moves axes so the gaps between adjacent ones land on the module, where they nearly do.

    Spacings rather than positions: the origin of a scanned sheet means nothing, so only the
    distances between axes can be tested against a grid. Each axis is moved by the accumulated
    correction of every spacing before it, which keeps a chain of rooms summing to the same
    total as the wall that encloses them -- the thing independent rounding destroys.
    """
    if len(axes) < 2:
        return []

    axes.sort(key=lambda a: a.position)
    residuals: List[float] = []
    accumulated = 0.0

    for previous, current in zip(axes, axes[1:]):
        gap_units = current.measured - previous.measured
        gap_mm = gap_units * mm_per_unit
        report.spacings_total += 1

        if gap_mm >= grid_mm / 2.0:
            snap = standards.snap_to_grid(gap_mm, snap_tolerance_mm_for(snap_units, mm_per_unit), grid_mm)
            if snap.matched:
                accumulated += (snap.value - gap_mm) / mm_per_unit
                residuals.append(snap.residual)
                report.spacings_snapped += 1
                current.provenance = Provenance.SNAPPED

        current.position = current.measured + accumulated

    return residuals


def snap_tolerance_mm_for(snap_units: float, mm_per_unit: float) -> float:
    return snap_units * mm_per_unit


def _rebuild(
    walls: Sequence[Wall],
    axis_of: Dict[int, Axis],
    diagonal: Sequence[int],
    reach_units: float,
    x_axes: Sequence[Axis],
    y_axes: Sequence[Axis],
    report: SolveReport,
) -> List[Wall]:
    """Re-lays every wall on its axis and extends its ends to the axes it nearly reaches.

    The extension is what closes corners. A centreline derived from two wall faces stops where
    the faces stop, which at a corner is short of the meeting point by up to half a wall
    thickness -- so the walls look adjacent and share no endpoint. Snapping the end onto the
    crossing axis makes the junction exact rather than close.
    """
    diagonal_set = set(diagonal)

    # Pass one: lay each wall on its own axis, keeping its extent along the run.
    laid: Dict[int, Tuple[Axis, float, float]] = {}
    for index, wall in enumerate(walls):
        if index in diagonal_set:
            continue
        axis = axis_of.get(index)
        if axis is None:
            continue
        line = wall.centerline
        if axis.horizontal:
            laid[index] = (axis, min(line.start.x, line.end.x), max(line.start.x, line.end.x))
        else:
            laid[index] = (axis, min(line.start.y, line.end.y), max(line.start.y, line.end.y))

    # Pass two: what each axis actually carries. An axis is an infinite line, but a junction
    # needs a wall to meet -- snapping an end onto a crossing axis where no wall spans that
    # point moves the geometry and closes nothing, which is exactly what it did: 197 ends
    # "closed" and the connected fraction unchanged at 0.13.
    spans: Dict[int, List[Tuple[float, float]]] = {}
    for axis, start, end in laid.values():
        spans.setdefault(axis.id, []).append((start, end))

    solved: List[Wall] = []
    for index, wall in enumerate(walls):
        entry = laid.get(index)
        if entry is None:
            solved.append(wall)
            continue

        axis, start, end = entry
        crossing = x_axes if axis.horizontal else y_axes
        start, closed_start = _reach(start, axis.position, crossing, spans, reach_units)
        end, closed_end = _reach(end, axis.position, crossing, spans, reach_units)

        if axis.horizontal:
            new_line = LineSegment(Point2D(start, axis.position), Point2D(end, axis.position))
        else:
            new_line = LineSegment(Point2D(axis.position, start), Point2D(axis.position, end))

        report.junctions_closed += int(closed_start) + int(closed_end)

        rebuilt = Wall(
            id=wall.id,
            centerline=new_line,
            thickness=wall.thickness,
            thickness_px=wall.thickness_px,
            wall_type=wall.wall_type,
        )
        rebuilt.generate_boundary()
        solved.append(rebuilt)

    return solved


def _reach(
    coordinate: float,
    own_position: float,
    crossing: Sequence[Axis],
    spans: Dict[int, List[Tuple[float, float]]],
    reach_units: float,
) -> Tuple[float, bool]:
    """Extends one wall end to the nearest crossing axis that actually carries a wall here.

    `own_position` is where this wall sits on its own axis, and a crossing axis only counts if
    one of its walls spans that position -- otherwise the two would cross on paper and never
    touch.
    """
    best: Optional[Axis] = None
    best_distance = reach_units
    for axis in crossing:
        distance = abs(axis.position - coordinate)
        if distance >= best_distance:
            continue
        # Allow the partner to fall short by the same reach: both ends are being extended.
        if not any(low - reach_units <= own_position <= high + reach_units
                   for low, high in spans.get(axis.id, ())):
            continue
        best, best_distance = axis, distance
    if best is None:
        return coordinate, False
    return best.position, True
