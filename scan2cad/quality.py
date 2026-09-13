"""Reference-free quality metrics: is this a usable drawing, regardless of what it came from.

`self_improvement.metrics.MetricEvaluator` scores reconstructed walls against a reference mask.
That answers "does this look like the input", and it needs a reference -- which exists for six
files in the corpus and not for the other eleven.

These metrics answer a different question, and need no reference at all:

  - do the walls actually meet each other, or are they loose segments that merely look connected
  - is the plan enclosed by closed rooms
  - does the geometry agree with the dimension strings written on the sheet
  - do the spacings between walls land on the 100 mm building module
  - are the wall thicknesses drawn at real thicknesses

A drawing can score well against a reference mask and fail every one of these -- pixel overlap
is indifferent to whether two walls share a corner. These are the properties that decide whether
the DXF can be opened and worked on, so they are the ones worth optimising, and they run on all
seventeen corpus sheets rather than the six with ground truth.

Availability is reported, never assumed. A metric with no evidence behind it -- no dimension
strings on the sheet, no rooms closed -- returns `available=False` and is excluded from the
aggregate rather than scoring 1.0 for lack of a chance to fail.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import median
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from scan2cad import standards
from scan2cad.models import FloorPlanData, Point2D, UnitType, Wall

# Real-world millimetres per unit, for turning whatever the pipeline reported into one scale.
_TO_MM: Dict[UnitType, float] = {
    UnitType.METERS: 1000.0,
    UnitType.MILLIMETERS: 1.0,
    UnitType.CENTIMETERS: 10.0,
    UnitType.FEET: 304.8,
    UnitType.INCHES: 25.4,
}

# Weights over the five metrics. They sum to 1.0, and are renormalised across whichever ones
# actually have evidence, so a sheet without dimension strings is not punished for lacking them.
# A tolerance wider than the gap between the values being tested matches everything, and the
# metric then reports a perfect score precisely when the drawing is worst. Both tolerances below
# grow with millimetres per pixel, so on a sheet whose scale is wrong by an order of magnitude
# they would grow without limit. Past these caps the honest answer is "cannot measure", not
# "passes" -- the first corpus run produced 1.00 on both for a sheet whose scale was 10x out.
MAX_GRID_TOLERANCE_FRACTION = 0.35      # of one module
MAX_THICKNESS_TOLERANCE_MM = 40.0       # standard thicknesses are 20-25 mm apart
MAX_DIMENSION_TOLERANCE_MM = 50.0       # beyond this the 1% relative test is doing all the work

WEIGHTS: Dict[str, float] = {
    "junction_closure": 0.30,
    "room_closure": 0.20,
    "dimension_agreement": 0.25,
    "grid_conformance": 0.15,
    "thickness_conformance": 0.10,
}


@dataclass
class Metric:
    """One measurement, with the evidence count that produced it.

    `value` is normalised to [0, 1] where 1 is good. `available` False means the drawing gave
    this metric nothing to measure; `value` is then None and the metric is skipped in the
    aggregate. `detail` carries the raw quantities -- millimetres of error, counts -- because
    the normalised figure alone is not actionable when something is wrong.
    """

    name: str
    value: Optional[float]
    available: bool
    sample_size: int
    detail: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def unavailable(cls, name: str, reason: str) -> "Metric":
        return cls(name=name, value=None, available=False, sample_size=0, detail={"reason": reason})

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "value": None if self.value is None else round(self.value, 4),
            "available": self.available,
            "sample_size": self.sample_size,
            "detail": self.detail,
        }


@dataclass
class QualityReport:
    """Reference-free quality for one reconstruction."""

    name: str
    metrics: Dict[str, Metric]
    score: Optional[float]           # 0-100 over available metrics, None when none are available
    coverage: float                  # fraction of the metric weight that had evidence
    mm_per_pixel: float
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "score": None if self.score is None else round(self.score, 2),
            "coverage": round(self.coverage, 4),
            "mm_per_pixel": round(self.mm_per_pixel, 5),
            "metrics": {k: m.to_dict() for k, m in self.metrics.items()},
            "notes": self.notes,
        }

    def summary_line(self) -> str:
        parts = []
        for key in WEIGHTS:
            metric = self.metrics.get(key)
            if metric is None or not metric.available or metric.value is None:
                parts.append(f"{key[:4]}=  -- ")
            else:
                parts.append(f"{key[:4]}={metric.value:5.2f}")
        score = "  n/a" if self.score is None else f"{self.score:5.1f}"
        return f"{self.name[:34]:34s} score={score}  cov={self.coverage:4.2f}  " + " ".join(parts)


def mm_per_pixel(plan: FloorPlanData) -> float:
    """Millimetres of real world per image pixel, from whatever unit the scale was reported in."""
    factor = _TO_MM.get(plan.scale.unit, 1000.0)
    return float(plan.scale.units_per_pixel) * factor


def extract_axes(
    walls: Sequence[Wall],
    tolerance_px: float,
    orthogonal_tolerance_deg: float = 12.0,
) -> Tuple[List[float], List[float]]:
    """Collapses wall centrelines onto shared X and Y axes by 1D clustering.

    This is the primitive the constraint solver will be built on: once every vertical wall
    references one of a handful of X values, collinearity is exact by construction rather than
    something to repair afterwards. Here it is used only to measure -- the gaps between adjacent
    axes are what `grid_conformance` tests against the building module.

    Returns (x_axes, y_axes): X from vertical walls, Y from horizontal walls.
    """
    xs: List[float] = []
    ys: List[float] = []
    for wall in walls:
        line = wall.centerline
        if line.length < 1e-6:
            continue
        if line.is_vertical(orthogonal_tolerance_deg):
            xs.append((line.start.x + line.end.x) / 2.0)
        elif line.is_horizontal(orthogonal_tolerance_deg):
            ys.append((line.start.y + line.end.y) / 2.0)
    return _cluster(xs, tolerance_px), _cluster(ys, tolerance_px)


def _cluster(values: List[float], tolerance: float) -> List[float]:
    """Single-pass 1D clustering: sorted values within `tolerance` of the running group merge."""
    if not values:
        return []
    ordered = sorted(values)
    groups: List[List[float]] = [[ordered[0]]]
    for value in ordered[1:]:
        if value - groups[-1][-1] <= tolerance:
            groups[-1].append(value)
        else:
            groups.append([value])
    return [sum(group) / len(group) for group in groups]


def _polygon_area(points: Sequence[Point2D]) -> float:
    """Shoelace area in square pixels."""
    if len(points) < 3:
        return 0.0
    total = 0.0
    for i in range(len(points)):
        a, b = points[i], points[(i + 1) % len(points)]
        total += a.x * b.y - b.x * a.y
    return abs(total) / 2.0


def _junction_tolerance_px(walls: Sequence[Wall]) -> float:
    """Two endpoints belong to the same junction when they are within a wall thickness.

    A fixed pixel tolerance cannot serve a 900 px sheet and a 5000 px one at once. Wall
    thickness is the natural length scale here: corners are mitred to it, and anything further
    apart than the wall is thick is a genuine gap rather than a rounding difference.
    """
    thicknesses = [w.thickness_px for w in walls if w.thickness_px > 0]
    if not thicknesses:
        return 6.0
    return max(4.0, float(median(thicknesses)))


# -- individual metrics --------------------------------------------------------------------


def junction_closure(plan: FloorPlanData) -> Metric:
    """Fraction of wall endpoints that actually meet another wall.

    The single most important property of a CAD drawing that will be worked on downstream: a
    dangling endpoint is a wall that does not bound anything, and no amount of pixel overlap
    with the source image makes it usable.
    """
    walls = plan.walls
    if not walls:
        return Metric.unavailable("junction_closure", "no walls")

    tolerance = _junction_tolerance_px(walls)
    connected = 0
    dangling: List[Dict[str, Any]] = []

    for i, wall in enumerate(walls):
        for point in (wall.centerline.start, wall.centerline.end):
            hit = False
            for j, other in enumerate(walls):
                if i == j:
                    continue
                if other.centerline.distance_to_point(point) <= tolerance:
                    hit = True
                    break
            if hit:
                connected += 1
            elif len(dangling) < 40:
                dangling.append({"x": round(point.x, 1), "y": round(point.y, 1), "wall": wall.id})

    total = len(walls) * 2
    return Metric(
        name="junction_closure",
        value=connected / total,
        available=True,
        sample_size=total,
        detail={
            "connected_endpoints": connected,
            "dangling_endpoints": total - connected,
            "tolerance_px": round(tolerance, 2),
            "examples": dangling[:10],
        },
    )


def room_closure(plan: FloorPlanData) -> Metric:
    """Fraction of the plan footprint that is enclosed by closed room polygons.

    The footprint is the convex hull of the wall endpoints, which overstates the real area for
    an L-shaped or U-shaped plan -- so this reads low on those even when every room is closed.
    It is a floor on enclosure, not an exact figure, and comparisons between backends on the
    same sheet stay fair because the denominator depends only on the walls.
    """
    if not plan.walls:
        return Metric.unavailable("room_closure", "no walls")

    points = []
    for wall in plan.walls:
        points.append([wall.centerline.start.x, wall.centerline.start.y])
        points.append([wall.centerline.end.x, wall.centerline.end.y])

    try:
        import cv2

        hull = cv2.convexHull(np.asarray(points, dtype=np.float32))
        hull_area = float(cv2.contourArea(hull))
    except Exception:
        arr = np.asarray(points, dtype=np.float64)
        hull_area = float((arr[:, 0].max() - arr[:, 0].min()) * (arr[:, 1].max() - arr[:, 1].min()))

    if hull_area <= 1.0:
        return Metric.unavailable("room_closure", "degenerate wall footprint")

    room_area = sum(_polygon_area(r.boundary) for r in plan.rooms if len(r.boundary) >= 3)
    ratio = room_area / hull_area

    # Rooms cannot enclose more area than the walls that bound them. When they do, the cavity
    # search leaked past a gap in the wall network and flooded the sheet -- which capping the
    # ratio at 1.0 would report as perfect closure. One sparse reconstruction scored 1.00 here
    # with rooms 1.57x the size of its own wall footprint.
    if ratio > 1.05:
        return Metric.unavailable(
            "room_closure",
            f"room polygons cover {ratio:.2f}x the wall footprint, so the cavity search "
            f"leaked past a gap rather than closing rooms",
        )
    ratio = min(1.0, ratio)

    return Metric(
        name="room_closure",
        value=ratio,
        available=True,
        sample_size=len(plan.rooms),
        detail={
            "rooms": len(plan.rooms),
            "room_area_px2": round(room_area, 1),
            "hull_area_px2": round(hull_area, 1),
        },
    )


def dimension_agreement(plan: FloorPlanData, tolerance_mm: Optional[float] = None) -> Metric:
    """How closely the modelled geometry matches the dimension strings written on the sheet.

    This is the only metric here that compares against something external -- the numbers the
    draughtsman wrote -- which makes it the best available check on whether the scale is right.

    It is self-referential when the scale was itself estimated from these same dimensions, which
    is the default path (`ScaleAndDimensionAnalyzer.estimate_scale`). The note is recorded rather
    than the metric suppressed: it still catches inconsistency *between* dimensions, just not a
    uniform scale error.
    """
    usable = [d for d in plan.dimensions if d.value and d.value > 0 and d.distance > 1.0]
    if not usable:
        return Metric.unavailable("dimension_agreement", "no parsed dimension strings")

    mm_px = mm_per_pixel(plan)
    if mm_px <= 0:
        return Metric.unavailable("dimension_agreement", "no usable scale")

    if tolerance_mm is None:
        # Ten millimetres, or two pixels of measurement noise, whichever is larger.
        tolerance_mm = max(10.0, _quantisation_mm(plan))
    if tolerance_mm > MAX_DIMENSION_TOLERANCE_MM:
        return Metric.unavailable(
            "dimension_agreement",
            f"scale too coarse to verify a dimension: {mm_px:.0f} mm/px needs a "
            f"{tolerance_mm:.0f} mm tolerance",
        )

    errors: List[float] = []
    relative: List[float] = []
    within = 0
    for dim in usable:
        stated_mm = float(dim.value) * _TO_MM.get(dim.unit, 1000.0)
        measured_mm = dim.distance * mm_px
        error = abs(measured_mm - stated_mm)
        errors.append(error)
        if stated_mm > 0:
            relative.append(error / stated_mm)
        # A long dimension is allowed proportionally more slack than a short one.
        if error <= max(tolerance_mm, 0.01 * stated_mm):
            within += 1

    source = (plan.scale.source or "").upper()
    self_referential = "OCR" in source or source in {"AUTO", "ESTIMATED", "FALLBACK"}

    return Metric(
        name="dimension_agreement",
        value=within / len(usable),
        available=True,
        sample_size=len(usable),
        detail={
            "median_error_mm": round(median(errors), 1),
            "max_error_mm": round(max(errors), 1),
            "median_relative_error": round(median(relative), 4) if relative else None,
            "tolerance_mm": round(tolerance_mm, 1),
            "scale_source": plan.scale.source,
            "self_referential": self_referential,
        },
    )


def _quantisation_mm(plan: FloorPlanData) -> float:
    """Measurement noise from the coordinate frame, in millimetres.

    Zero for a backend whose coordinates are exact. A raster render quantises to pixel centres
    and earns a couple of units of slack; a vector PDF does not, and giving it that slack at
    35 mm per point made every millimetre metric decline as unmeasurable.
    """
    if plan.metadata.get("exact_coordinates"):
        return 0.0
    return 2.0 * mm_per_pixel(plan)


def _scale_is_fabricated(plan: FloorPlanData) -> bool:
    """True when the scale was assumed rather than read from anything on the sheet.

    `observation.assemble` falls back to "the plan is 12 m across" when no backend figure and no
    dimension string is available. Millimetres derived from that are invented, so any metric
    stated in millimetres is measuring the assumption rather than the drawing.
    """
    return (plan.scale.source or "").upper().startswith("FALLBACK")


def grid_conformance(plan: FloorPlanData, grid_mm: float = standards.MODULE_MM) -> Metric:
    """Whether the spacings between parallel walls land on the building module.

    Distances between axes, not absolute coordinates: the origin of a scanned sheet is an
    arbitrary image corner and has no relationship to any grid. This is what "3002.754 should
    read 3000" means, stated as something measurable.
    """
    if len(plan.walls) < 2:
        return Metric.unavailable("grid_conformance", "fewer than two walls")

    mm_px = mm_per_pixel(plan)
    if mm_px <= 0:
        return Metric.unavailable("grid_conformance", "no usable scale")
    if _scale_is_fabricated(plan):
        return Metric.unavailable(
            "grid_conformance",
            f"scale was assumed, not measured ({plan.scale.source}); millimetre spacings "
            f"derived from it say nothing about the module",
        )

    tolerance_px = _junction_tolerance_px(plan.walls)
    x_axes, y_axes = extract_axes(plan.walls, tolerance_px)

    gaps_mm: List[float] = []
    for axes in (x_axes, y_axes):
        for a, b in zip(axes, axes[1:]):
            gap = (b - a) * mm_px
            if gap >= grid_mm / 2.0:      # sub-module gaps carry no information about the module
                gaps_mm.append(gap)

    if not gaps_mm:
        return Metric.unavailable("grid_conformance", "no axis spacings above half a module")

    # Half a module would match everything; a tenth is tight enough to mean something, but never
    # tighter than the measurement noise of a couple of pixels.
    tolerance_mm = max(grid_mm * 0.1, _quantisation_mm(plan))
    if tolerance_mm > grid_mm * MAX_GRID_TOLERANCE_FRACTION:
        return Metric.unavailable(
            "grid_conformance",
            f"scale too coarse to test the module: {mm_px:.0f} mm/px needs a "
            f"{tolerance_mm:.0f} mm tolerance, which would match any spacing",
        )

    snaps = [standards.snap_to_grid(g, tolerance_mm, grid_mm) for g in gaps_mm]
    matched = sum(1 for s in snaps if s.matched)

    return Metric(
        name="grid_conformance",
        value=matched / len(snaps),
        available=True,
        sample_size=len(snaps),
        detail={
            "x_axes": len(x_axes),
            "y_axes": len(y_axes),
            "median_residual_mm": round(median(s.residual for s in snaps), 2),
            "tolerance_mm": round(tolerance_mm, 2),
            "grid_mm": grid_mm,
        },
    )


def thickness_conformance(plan: FloorPlanData) -> Metric:
    """Fraction of walls drawn at a thickness a Swedish wall is actually built at.

    A vectorizer that traced wall faces instead of centrelines reports stroke width as thickness,
    which shows up here as a mass of 30-60 mm walls -- thinner than any real partition. That
    failure is invisible to a pixel-overlap metric.
    """
    if not plan.walls:
        return Metric.unavailable("thickness_conformance", "no walls")

    # Assembly fills in a nominal thickness for a backend that cannot measure one. Scoring that
    # against the standard thicknesses is circular -- the nominal value is taken from the same
    # list, so it would pass by construction and report a measurement that never happened.
    if plan.metadata.get("wall_thickness_measured") is False:
        return Metric.unavailable(
            "thickness_conformance",
            "backend did not measure wall thickness; assembly used a nominal value",
        )
    if _scale_is_fabricated(plan):
        return Metric.unavailable(
            "thickness_conformance",
            f"scale was assumed, not measured ({plan.scale.source}); a thickness in "
            f"millimetres derived from it is not a measurement",
        )

    mm_px = mm_per_pixel(plan)
    factor = _TO_MM.get(plan.scale.unit, 1000.0)

    thicknesses_mm: List[float] = []
    for wall in plan.walls:
        # `thickness` is in the plan's real units; fall back to the pixel figure when it is unset.
        value = wall.thickness * factor if wall.thickness > 0 else wall.thickness_px * mm_px
        if value > 0:
            thicknesses_mm.append(value)

    if not thicknesses_mm:
        return Metric.unavailable("thickness_conformance", "no wall thicknesses recorded")

    tolerance_mm = max(20.0, 0.75 * _quantisation_mm(plan))
    if tolerance_mm > MAX_THICKNESS_TOLERANCE_MM:
        return Metric.unavailable(
            "thickness_conformance",
            f"scale too coarse to test thickness: {mm_px:.0f} mm/px needs a "
            f"{tolerance_mm:.0f} mm tolerance, wider than the gaps in the standard set",
        )

    snaps = [standards.snap_to_set(t, standards.WALL_THICKNESS_MM, tolerance_mm) for t in thicknesses_mm]
    matched = sum(1 for s in snaps if s.matched)
    implausible = sum(1 for t in thicknesses_mm if t < min(standards.WALL_THICKNESS_MM))

    return Metric(
        name="thickness_conformance",
        value=matched / len(snaps),
        available=True,
        sample_size=len(snaps),
        detail={
            "median_thickness_mm": round(median(thicknesses_mm), 1),
            "median_residual_mm": round(median(s.residual for s in snaps), 1),
            "implausibly_thin_walls": implausible,
            "tolerance_mm": round(tolerance_mm, 1),
        },
    )


# -- aggregate -----------------------------------------------------------------------------


def evaluate(plan: FloorPlanData, name: str = "plan", grid_mm: float = standards.MODULE_MM) -> QualityReport:
    """Runs every reference-free metric and aggregates the ones that had evidence."""
    metrics = {
        "junction_closure": junction_closure(plan),
        "room_closure": room_closure(plan),
        "dimension_agreement": dimension_agreement(plan),
        "grid_conformance": grid_conformance(plan, grid_mm=grid_mm),
        "thickness_conformance": thickness_conformance(plan),
    }

    available_weight = sum(WEIGHTS[k] for k, m in metrics.items() if m.available)
    if available_weight <= 0:
        score = None
    else:
        weighted = sum(
            WEIGHTS[k] * m.value
            for k, m in metrics.items()
            if m.available and m.value is not None
        )
        score = 100.0 * weighted / available_weight

    notes: List[str] = []
    for key, metric in metrics.items():
        if not metric.available:
            notes.append(f"{key}: not measured ({metric.detail.get('reason')})")
    if metrics["dimension_agreement"].available and metrics["dimension_agreement"].detail.get("self_referential"):
        notes.append("dimension_agreement: scale was derived from these same dimensions, so a "
                     "uniform scale error would not show up here")

    return QualityReport(
        name=name,
        metrics=metrics,
        score=score,
        coverage=available_weight,
        mm_per_pixel=mm_per_pixel(plan),
        notes=notes,
    )
