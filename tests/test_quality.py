"""Tests for the reference-free quality metrics.

The load-bearing tests here are the vacuity guards. Every tolerance in `quality` grows with
millimetres per pixel, so on a sheet whose scale is badly wrong the tolerances grow until they
match anything and the metric reports a perfect score for the worst drawing in the corpus. That
happened on the first real run -- `grid_conformance` and `thickness_conformance` both returned
1.00 for a sheet scaled 10x out -- so each cap has a test pinning it.
"""

from __future__ import annotations

import pytest

from scan2cad import quality, standards
from scan2cad.models import (
    DimensionAnnotation,
    FloorPlanData,
    LineSegment,
    Point2D,
    Room,
    ScaleInfo,
    UnitType,
    Wall,
)


def make_wall(index: int, x0: float, y0: float, x1: float, y1: float,
              thickness_mm: float = 120.0, mm_per_px: float = 10.0) -> Wall:
    wall = Wall(
        id=f"W{index}",
        centerline=LineSegment(Point2D(x0, y0), Point2D(x1, y1)),
        thickness=thickness_mm / 1000.0,
        thickness_px=thickness_mm / mm_per_px,
    )
    wall.generate_boundary()
    return wall


def make_plan(walls, rooms=None, dimensions=None, mm_per_px: float = 10.0,
              source: str = "MANUAL_CUSTOM") -> FloorPlanData:
    return FloorPlanData(
        image_width=800,
        image_height=600,
        scale=ScaleInfo(units_per_pixel=mm_per_px / 1000.0, unit=UnitType.METERS, source=source),
        walls=walls,
        rooms=rooms or [],
        dimensions=dimensions or [],
    )


@pytest.fixture
def clean_plan() -> FloorPlanData:
    """A closed 6000 x 4000 mm room at 10 mm per pixel, with one matching dimension string."""
    walls = [
        make_wall(1, 0, 0, 600, 0),
        make_wall(2, 600, 0, 600, 400),
        make_wall(3, 600, 400, 0, 400),
        make_wall(4, 0, 400, 0, 0),
    ]
    room = Room(
        id="R1", name="SOV",
        boundary=[Point2D(0, 0), Point2D(600, 0), Point2D(600, 400), Point2D(0, 400)],
        centroid=Point2D(300, 200), area=24.0,
    )
    dimension = DimensionAnnotation(
        id="D1", text="6000", value=6.0, unit=UnitType.METERS,
        start_point=Point2D(0, -30), end_point=Point2D(600, -30),
        text_position=Point2D(300, -40),
    )
    return make_plan(walls, [room], [dimension])


def test_clean_plan_scores_full_marks(clean_plan):
    report = quality.evaluate(clean_plan, "clean")
    assert report.score == pytest.approx(100.0)
    assert report.coverage == pytest.approx(1.0)
    assert all(m.available for m in report.metrics.values())


def test_every_failure_mode_is_visible_separately():
    """Gaps at the corners, off-module spacings and stroke-width thicknesses each cost points."""
    walls = [
        make_wall(1, 0, 0, 583, 0, thickness_mm=38.0),
        make_wall(2, 614, 7, 614, 392, thickness_mm=38.0),
        make_wall(3, 597, 417, 12, 417, thickness_mm=38.0),
        make_wall(4, 0, 400, 0, 31, thickness_mm=38.0),
    ]
    report = quality.evaluate(make_plan(walls), "degraded")

    assert report.score is not None and report.score < 30.0
    assert report.metrics["junction_closure"].value < 0.3
    assert report.metrics["junction_closure"].detail["dangling_endpoints"] >= 6
    assert report.metrics["room_closure"].value == 0.0
    assert report.metrics["thickness_conformance"].value == 0.0
    # 38 mm is thinner than any real partition, which is the signature of a vectorizer that
    # traced wall faces and reported stroke width as thickness.
    assert report.metrics["thickness_conformance"].detail["implausibly_thin_walls"] == 4


# -- the vacuity guards ---------------------------------------------------------------------


def test_absurd_scale_makes_metrics_unavailable_rather_than_perfect():
    """A scale an order of magnitude out must not buy a perfect score.

    At 258 mm per pixel -- what one corpus sheet produced before the implied-size guard -- the
    grid tolerance reaches 515 mm and the thickness tolerance 387 mm, so every spacing lands on
    the module and every wall matches a standard thickness. Reporting 1.00 there is worse than
    reporting nothing.
    """
    walls = [
        make_wall(1, 0, 0, 600, 0, thickness_mm=120.0, mm_per_px=258.0),
        make_wall(2, 600, 0, 600, 400, thickness_mm=120.0, mm_per_px=258.0),
        make_wall(3, 600, 400, 0, 400, thickness_mm=120.0, mm_per_px=258.0),
    ]
    report = quality.evaluate(make_plan(walls, mm_per_px=258.0), "absurd-scale")

    assert not report.metrics["grid_conformance"].available
    assert not report.metrics["thickness_conformance"].available
    assert "too coarse" in report.metrics["grid_conformance"].detail["reason"]
    assert report.coverage < 1.0


def test_dimension_agreement_declines_a_scale_too_coarse_to_verify():
    dimension = DimensionAnnotation(
        id="D1", text="6000", value=6.0, unit=UnitType.METERS,
        start_point=Point2D(0, 0), end_point=Point2D(23, 0), text_position=Point2D(11, -5),
    )
    plan = make_plan([make_wall(1, 0, 0, 600, 0, mm_per_px=258.0)],
                     dimensions=[dimension], mm_per_px=258.0)
    metric = quality.dimension_agreement(plan)
    assert not metric.available
    assert "too coarse" in metric.detail["reason"]


def test_unavailable_metrics_are_excluded_not_counted_as_passes():
    """A sheet with no dimension strings must not be scored as if it had perfect ones.

    Four walls, not two: a single wall in each direction yields one axis per direction and so
    no spacings, which makes `grid_conformance` decline as well and muddies what is being tested.
    """
    walls = [
        make_wall(1, 0, 0, 600, 0),
        make_wall(2, 600, 0, 600, 400),
        make_wall(3, 600, 400, 0, 400),
        make_wall(4, 0, 400, 0, 0),
    ]
    report = quality.evaluate(make_plan(walls), "no-dimensions")

    assert not report.metrics["dimension_agreement"].available
    assert report.metrics["dimension_agreement"].value is None
    assert report.coverage == pytest.approx(1.0 - quality.WEIGHTS["dimension_agreement"])
    assert any("dimension_agreement" in note for note in report.notes)


def test_score_is_renormalised_over_available_metrics_only():
    """Two sheets that pass everything they can measure must score the same, not be penalised
    for how much evidence each carried."""
    walls = [
        make_wall(1, 0, 0, 600, 0),
        make_wall(2, 600, 0, 600, 400),
        make_wall(3, 600, 400, 0, 400),
        make_wall(4, 0, 400, 0, 0),
    ]
    room = Room(id="R1", name="KOK",
                boundary=[Point2D(0, 0), Point2D(600, 0), Point2D(600, 400), Point2D(0, 400)],
                centroid=Point2D(300, 200), area=24.0)
    report = quality.evaluate(make_plan(walls, [room]), "no-dimensions-but-otherwise-clean")

    assert report.score == pytest.approx(100.0)
    assert report.coverage < 1.0


def test_self_referential_scale_is_flagged():
    dimension = DimensionAnnotation(
        id="D1", text="6000", value=6.0, unit=UnitType.METERS,
        start_point=Point2D(0, 0), end_point=Point2D(600, 0), text_position=Point2D(300, -10),
    )
    plan = make_plan([make_wall(1, 0, 0, 600, 0)], dimensions=[dimension], source="AUTO_OCR")
    metric = quality.dimension_agreement(plan)
    assert metric.detail["self_referential"] is True


# -- primitives -----------------------------------------------------------------------------


def test_axes_collapse_near_parallel_walls_onto_one_line():
    walls = [
        make_wall(1, 100, 0, 100, 300),
        make_wall(2, 103, 320, 103, 500),      # same axis, 3 px off
        make_wall(3, 400, 0, 400, 500),
    ]
    x_axes, y_axes = quality.extract_axes(walls, tolerance_px=12.0)
    assert len(x_axes) == 2
    assert y_axes == []
    assert x_axes[0] == pytest.approx(101.5)


def test_grid_conformance_measures_spacings_not_absolute_positions():
    """The sheet origin is an arbitrary image corner, so only the gaps can be tested."""
    offset = 37.0       # an origin deliberately off the module
    walls = [
        make_wall(1, offset, 0, offset, 400),
        make_wall(2, offset + 300, 0, offset + 300, 400),     # exactly 3000 mm apart
        make_wall(3, offset + 550, 0, offset + 550, 400),     # exactly 2500 mm further
    ]
    metric = quality.grid_conformance(make_plan(walls))
    assert metric.available
    assert metric.value == pytest.approx(1.0)


def test_snap_to_grid_reports_the_residual_and_does_not_force_a_match():
    near = standards.snap_to_grid(3002.754, tolerance_mm=15.0)
    assert near.matched and near.corrected == pytest.approx(3000.0)

    far = standards.snap_to_grid(3047.0, tolerance_mm=15.0)
    assert not far.matched
    # An unmatched measurement must come back untouched; snapping it anyway would fabricate.
    assert far.corrected == pytest.approx(3047.0)
    assert far.value == pytest.approx(3000.0)


def test_wall_thickness_classification_splits_interior_from_exterior():
    _, interior = standards.classify_wall_thickness(122.0)
    _, exterior = standards.classify_wall_thickness(248.0)
    assert interior == "interior"
    assert exterior == "exterior"


def test_empty_plan_scores_nothing_rather_than_zero():
    report = quality.evaluate(make_plan([]), "empty")
    assert report.score is None
    assert report.coverage == 0.0


def test_rooms_larger_than_the_wall_footprint_are_leakage_not_closure():
    """Capping the ratio at 1.0 reported perfect closure for a reconstruction whose rooms
    covered 1.57x its own wall footprint -- the cavity search had flooded past a gap."""
    walls = [
        make_wall(1, 100, 100, 300, 100),
        make_wall(2, 300, 100, 300, 300),
    ]
    huge = Room(id="R1", name="?",
                boundary=[Point2D(0, 0), Point2D(800, 0), Point2D(800, 600), Point2D(0, 600)],
                centroid=Point2D(400, 300), area=100.0)
    metric = quality.room_closure(make_plan(walls, [huge]))

    assert not metric.available
    assert "leaked" in metric.detail["reason"]


def test_an_assumed_scale_is_not_measured_against():
    """`assemble` falls back to "the plan is 12 m across" when nothing on the sheet gives a
    scale. Millimetres from that are invented, so millimetre metrics must decline."""
    walls = [
        make_wall(1, 0, 0, 600, 0),
        make_wall(2, 600, 0, 600, 400),
        make_wall(3, 300, 0, 300, 400),
    ]
    plan = make_plan(walls, source="FALLBACK_12M")

    assert not quality.grid_conformance(plan).available
    assert not quality.thickness_conformance(plan).available
    assert "assumed" in quality.grid_conformance(plan).detail["reason"]
    # Junction closure is pixel geometry and needs no scale, so it still reports.
    assert quality.junction_closure(plan).available
