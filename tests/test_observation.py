"""Tests for the perception seam and the shared assembly step.

Two things are being protected here. First, that `ObservationSet` survives a round trip through
JSON, because the model backend caches responses on disk and a lossy round trip would make a
cached run disagree with a fresh one. Second, that assembly refuses to invent what it was not
given -- a dimension with no line to attach to, or a scale implying a 400 metre building.
"""

from __future__ import annotations

import pytest

from scan2cad.models import Point2D
from scan2cad.observation import (
    ObsClass,
    ObservationSet,
    ObservedSegment,
    ObservedSymbol,
    ObservedText,
    _fallback_scale,
    _host_segment,
    assemble,
)


def segment(x0, y0, x1, y1, width=10.0, obs_class=ObsClass.WALL,
            thickness=None) -> ObservedSegment:
    return ObservedSegment(p0=Point2D(x0, y0), p1=Point2D(x1, y1), width_px=width,
                           obs_class=obs_class, thickness_px=thickness)


def box_observation(mm_per_pixel=10.0) -> ObservationSet:
    """A closed 6000 x 4000 mm box of 120 mm walls at 10 mm per pixel."""
    return ObservationSet(
        width=800, height=600,
        segments=[
            segment(0, 0, 600, 0, width=12.0, thickness=12.0),
            segment(600, 0, 600, 400, width=12.0, thickness=12.0),
            segment(600, 400, 0, 400, width=12.0, thickness=12.0),
            segment(0, 400, 0, 0, width=12.0, thickness=12.0),
        ],
        mm_per_pixel=mm_per_pixel,
        source="test",
    )


# -- the interface --------------------------------------------------------------------------


def test_observation_set_round_trips_through_json():
    original = ObservationSet(
        width=1200, height=900,
        segments=[segment(0, 0, 100, 0, thickness=9.0),
                  segment(5, 5, 5, 90, obs_class=ObsClass.DIMENSION_LINE)],
        texts=[ObservedText(text="3000", position=Point2D(50, 20), value_mm=3000.0)],
        symbols=[ObservedSymbol(kind="door", box=(10.0, 10.0, 40.0, 40.0))],
        plan_region=(0.1, 0.1, 0.9, 0.8),
        mm_per_pixel=12.5,
        source="test",
        meta={"plot_scale": 50},
    )
    restored = ObservationSet.from_dict(original.to_dict())

    assert restored.width == original.width
    assert len(restored.segments) == 2
    assert restored.segments[1].obs_class == ObsClass.DIMENSION_LINE
    assert restored.segments[0].thickness_px == pytest.approx(9.0)
    assert restored.segments[1].thickness_px is None
    assert restored.texts[0].value_mm == 3000.0
    assert restored.symbols[0].kind == "door"
    assert restored.plan_region == original.plan_region
    assert restored.mm_per_pixel == 12.5
    assert restored.meta["plot_scale"] == 50


def test_class_histogram_counts_what_the_backend_claimed():
    observation = ObservationSet(
        width=100, height=100,
        segments=[segment(0, 0, 10, 0), segment(0, 0, 0, 10),
                  segment(5, 5, 15, 5, obs_class=ObsClass.DIMENSION_LINE),
                  segment(1, 1, 2, 2, obs_class=ObsClass.UNKNOWN)],
    )
    assert observation.class_histogram() == {"wall": 2, "dimension_line": 1, "unknown": 1}
    assert len(observation.of_class(ObsClass.WALL)) == 2


# -- dimension hosting ----------------------------------------------------------------------


def test_host_segment_prefers_the_longest_line_not_the_nearest():
    """The regression that put one corpus building at 296 metres wide.

    A dimension string sits on its own line, but it also sits on that line's tick marks, which
    are shorter and marginally closer. Pairing "3000" with a 6 px tick reads as 500 mm/px.
    """
    tick = segment(300, 48, 300, 54, obs_class=ObsClass.DIMENSION_LINE)
    dimension_line = segment(0, 50, 600, 50, obs_class=ObsClass.DIMENSION_LINE)
    text_position = Point2D(300, 45)

    assert tick.as_line().distance_to_point(text_position) < \
        dimension_line.as_line().distance_to_point(text_position)

    host = _host_segment(text_position, [tick, dimension_line])
    assert host is dimension_line


def test_host_segment_ignores_lines_that_are_too_short_to_be_dimensions():
    assert _host_segment(Point2D(10, 10), [segment(9, 12, 12, 12,
                                                   obs_class=ObsClass.DIMENSION_LINE)]) is None


def test_dimension_without_a_host_line_is_dropped_not_invented():
    """A fabricated endpoint would let `dimension_agreement` score itself and report success."""
    observation = box_observation()
    observation.texts = [ObservedText(text="3000", position=Point2D(300, 500), value_mm=3000.0)]
    plan = assemble(observation)
    assert plan.dimensions == []


def test_dimension_is_kept_when_a_real_line_hosts_it():
    observation = box_observation()
    observation.segments.append(segment(0, 500, 600, 500, width=1.0,
                                        obs_class=ObsClass.DIMENSION_LINE))
    observation.texts = [ObservedText(text="6000", position=Point2D(300, 492), value_mm=6000.0)]
    plan = assemble(observation)

    assert len(plan.dimensions) == 1
    assert plan.dimensions[0].value == pytest.approx(6.0)      # metres on the model
    assert plan.dimensions[0].distance == pytest.approx(600.0)


# -- scale ----------------------------------------------------------------------------------


def test_backend_scale_is_preferred_over_inference():
    scale, source = _fallback_scale(box_observation(mm_per_pixel=7.5))
    assert scale == pytest.approx(7.5)
    assert source == "BACKEND"


def test_implausible_implied_building_size_is_rejected():
    """258 mm per pixel over a 1683 pt sheet is a 434 metre building -- refuse it.

    Accepting it is not a cosmetic error: every tolerance downstream scales with mm/px, so a
    scale this wrong makes the grid and thickness metrics pass anything at all.
    """
    observation = ObservationSet(
        width=1683, height=1190,
        segments=[segment(0, 100, 60, 100, width=1.0, obs_class=ObsClass.DIMENSION_LINE)],
        texts=[ObservedText(text="15000", position=Point2D(30, 95), value_mm=15000.0)],
        source="test",
    )
    scale, source = _fallback_scale(observation)

    assert source == "FALLBACK_12M"
    assert scale * observation.width < 200_000


def test_plausible_dimension_derived_scale_is_accepted():
    observation = ObservationSet(
        width=800, height=600,
        segments=[segment(0, 500, 600, 500, width=1.0, obs_class=ObsClass.DIMENSION_LINE)],
        texts=[ObservedText(text="6000", position=Point2D(300, 492), value_mm=6000.0)],
        source="test",
    )
    scale, source = _fallback_scale(observation)

    assert source == "OCR_DIMENSIONS"
    assert scale == pytest.approx(10.0)


# -- assembly -------------------------------------------------------------------------------


def test_assembly_builds_walls_and_classifies_thickness():
    plan = assemble(box_observation())

    assert len(plan.walls) >= 4
    assert plan.metadata["wall_thickness_measured"] is True
    assert all(w.thickness == pytest.approx(0.12, abs=0.02) for w in plan.walls)
    assert all(w.wall_type.value == "INTERIOR" for w in plan.walls)
    assert plan.metadata["backend"] == "test"
    assert plan.metadata["scale_source"] == "BACKEND"


def test_thick_walls_are_classified_exterior():
    observation = box_observation()
    for seg in observation.segments:
        seg.thickness_px = 25.0        # 250 mm at 10 mm per pixel
    plan = assemble(observation)
    assert all(w.wall_type.value == "EXTERIOR" for w in plan.walls)
    assert plan.metadata["wall_thickness_measured"] is True


def test_pen_weight_alone_does_not_make_a_wall_exterior():
    """A pen weight is not a thickness. A backend reporting only stroke weight must not have it
    read as a 250 mm exterior wall -- that put 68 impossible walls on one corpus sheet."""
    observation = box_observation()
    for seg in observation.segments:
        seg.width_px = 25.0
        seg.thickness_px = None
    plan = assemble(observation)

    assert plan.metadata["wall_thickness_measured"] is False
    assert all(w.wall_type.value == "INTERIOR" for w in plan.walls)


def test_unmeasured_thickness_is_not_scored_against_the_standard_set():
    """Assembly substitutes a nominal 120 mm, which is itself a standard thickness -- scoring it
    would pass by construction and report a measurement that never happened."""
    from scan2cad import quality

    observation = box_observation()
    for seg in observation.segments:
        seg.thickness_px = None
    metric = quality.thickness_conformance(assemble(observation))

    assert not metric.available
    assert "nominal" in metric.detail["reason"]


def test_only_wall_class_segments_become_walls():
    """A backend that declines to classify a stroke must not have it promoted to a wall."""
    observation = box_observation()
    observation.segments.append(segment(100, 100, 500, 100, obs_class=ObsClass.UNKNOWN))
    observation.segments.append(segment(100, 200, 500, 200, obs_class=ObsClass.DIMENSION_LINE))
    before = len(assemble(box_observation()).walls)
    assert len(assemble(observation).walls) == before


def test_assembly_survives_an_empty_observation_set():
    plan = assemble(ObservationSet(width=100, height=100, source="empty"))
    assert plan.walls == []
    assert plan.rooms == []
    assert plan.dimensions == []


def test_an_assumed_scale_does_not_drive_millimetre_tolerances():
    """Converting a millimetre tolerance through an invented scale invents the tolerance.

    Under the 12 m fallback a 3500 px render turned a 300 mm minimum wall length into an 87 px
    filter -- five times the legacy 18 px and worse at higher resolution -- which cut the raster
    backend from a hundred walls a sheet to eleven.
    """
    observation = ObservationSet(
        width=3500, height=2400,
        segments=[segment(0, 0, 600, 0, thickness=12.0),
                  segment(600, 0, 600, 400, thickness=12.0),
                  segment(600, 400, 0, 400, thickness=12.0),
                  segment(0, 400, 0, 0, thickness=12.0)],
        source="test",      # no mm_per_pixel and no dimensions: scale will be assumed
    )
    plan = assemble(observation)

    assert plan.metadata["scale_is_real"] is False
    assert plan.metadata["assembly_tolerances_px"]["min_wall_len"] == pytest.approx(18.0)
    # The module solve is meaningless without a real scale, so it must not have run.
    assert plan.metadata["constraint_solve"] is None


def test_a_real_scale_does_drive_millimetre_tolerances():
    plan = assemble(box_observation(mm_per_pixel=10.0))
    assert plan.metadata["scale_is_real"] is True
    assert plan.metadata["assembly_tolerances_px"]["min_wall_len"] == pytest.approx(30.0)
    assert plan.metadata["constraint_solve"] is not None
