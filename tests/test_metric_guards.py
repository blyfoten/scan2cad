"""Regression tests for the benchmark metric.

These lock in the fixes for three defects found when auditing iteration 006:
ratios that could exceed 1.0, an opening-validity check that was always true,
and a self-referential reference mask that scored preprocessing failure as success.
"""

import numpy as np
import cv2
import pytest

from scan2cad.models import (
    FloorPlanData,
    Wall,
    LineSegment,
    Point2D,
    WallType,
    Opening,
    OpeningType,
    DoorSwing,
    ScaleInfo,
    UnitType,
)
from scan2cad.self_improvement.metrics import MetricEvaluator


H, W = 400, 600
SCALE = ScaleInfo(units_per_pixel=0.01, unit=UnitType.METERS)


def _rect_walls():
    return [
        Wall(id="W1", centerline=LineSegment(Point2D(50, 50), Point2D(550, 50)), thickness=0.12, thickness_px=12, wall_type=WallType.EXTERIOR),
        Wall(id="W2", centerline=LineSegment(Point2D(550, 50), Point2D(550, 350)), thickness=0.12, thickness_px=12, wall_type=WallType.EXTERIOR),
        Wall(id="W3", centerline=LineSegment(Point2D(550, 350), Point2D(50, 350)), thickness=0.12, thickness_px=12, wall_type=WallType.EXTERIOR),
        Wall(id="W4", centerline=LineSegment(Point2D(50, 350), Point2D(50, 50)), thickness=0.12, thickness_px=12, wall_type=WallType.EXTERIOR),
    ]


def _dense_reference():
    mask = np.zeros((H, W), dtype=np.uint8)
    cv2.rectangle(mask, (50, 50), (550, 350), 255, 12)
    return mask


def _evaluate(floor_plan, geometry_mask, reference_mask=None):
    return MetricEvaluator().evaluate(
        image_name="sample.png",
        original_bgr=np.ones((H, W, 3), dtype=np.uint8) * 255,
        binary_mask=geometry_mask,
        geometry_mask=geometry_mask,
        floor_plan=floor_plan,
        reference_mask=reference_mask,
    )


def test_ratios_never_exceed_one():
    """Intersection, union and the recall denominator must share one dilated reference."""
    fp = FloorPlanData(image_width=W, image_height=H, scale=SCALE, walls=_rect_walls())
    # Thick reconstructed walls over a thin reference is the case that produced recall 1.056.
    for wall in fp.walls:
        wall.thickness_px = 40
    res = _evaluate(fp, _dense_reference())

    assert 0.0 <= res.wall_recall <= 1.0
    assert 0.0 <= res.wall_precision <= 1.0
    assert 0.0 <= res.wall_iou <= 1.0
    assert 0.0 <= res.overall_score <= 100.0


def test_collapsed_reference_does_not_score_as_success():
    """A near-empty geometry_mask means preprocessing failed; it must not read as a high score."""
    collapsed = np.zeros((H, W), dtype=np.uint8)
    cv2.line(collapsed, (300, 100), (300, 140), 255, 3)  # ~0.05% coverage

    two_walls = [
        Wall(id="W1", centerline=LineSegment(Point2D(300, 100), Point2D(300, 140)), thickness=0.12, thickness_px=6, wall_type=WallType.INTERIOR),
        Wall(id="W2", centerline=LineSegment(Point2D(300, 120), Point2D(320, 120)), thickness=0.12, thickness_px=6, wall_type=WallType.INTERIOR),
    ]
    fp = FloorPlanData(image_width=W, image_height=H, scale=SCALE, walls=two_walls)
    collapsed_res = _evaluate(fp, collapsed)

    full_fp = FloorPlanData(image_width=W, image_height=H, scale=SCALE, walls=_rect_walls())
    full_res = _evaluate(full_fp, _dense_reference())

    assert collapsed_res.degenerate_reference is True
    assert full_res.degenerate_reference is False
    # The whole point: reconstructing the building must outrank reconstructing nothing.
    assert collapsed_res.overall_score < full_res.overall_score


def test_explicit_ground_truth_reference_is_trusted():
    """An explicit reference is authoritative and never flagged degenerate."""
    fp = FloorPlanData(image_width=W, image_height=H, scale=SCALE, walls=_rect_walls())
    sparse_geometry = np.zeros((H, W), dtype=np.uint8)  # pipeline lost the sheet

    res = _evaluate(fp, sparse_geometry, reference_mask=_dense_reference())

    assert res.scored_against_ground_truth is True
    assert res.degenerate_reference is False
    assert res.wall_recall > 0.5  # scored against real geometry, not against nothing


def test_opening_validity_rejects_unhosted_and_full_circles():
    """Openings off the walls, or sweeping a full circle, are not valid doors."""
    walls = _rect_walls()
    hosted_door = Opening(
        id="D1", opening_type=OpeningType.DOOR, center=Point2D(200, 50), width=0.9,
        swing=DoorSwing(hinge=Point2D(200, 50), radius=40, start_angle=0.0, end_angle=90.0),
    )
    floating_door = Opening(
        id="D2", opening_type=OpeningType.DOOR, center=Point2D(300, 200), width=0.9,
        swing=DoorSwing(hinge=Point2D(300, 200), radius=40, start_angle=0.0, end_angle=90.0),
    )
    furniture_circle = Opening(
        id="D3", opening_type=OpeningType.DOOR, center=Point2D(250, 50), width=0.9,
        swing=DoorSwing(hinge=Point2D(250, 50), radius=40, start_angle=0.0, end_angle=359.0),
    )

    fp = FloorPlanData(
        image_width=W, image_height=H, scale=SCALE, walls=walls,
        openings=[hosted_door, floating_door, furniture_circle],
    )
    res = _evaluate(fp, _dense_reference())

    # Only the hosted, quarter-sweep door counts.
    assert res.door_window_validity == pytest.approx(1.0 / 3.0, abs=0.01)
    assert res.metrics_breakdown["valid_openings"] == 1


def test_false_doors_and_open_rooms_cost_points():
    """Opening validity and room closure must actually influence overall_score."""
    walls = _rect_walls()
    reference = _dense_reference()

    clean = FloorPlanData(image_width=W, image_height=H, scale=SCALE, walls=walls)
    spammed = FloorPlanData(
        image_width=W, image_height=H, scale=SCALE, walls=walls,
        openings=[
            Opening(id=f"D{i}", opening_type=OpeningType.DOOR, center=Point2D(200 + i, 200), width=0.9,
                    swing=DoorSwing(hinge=Point2D(200 + i, 200), radius=30, start_angle=0.0, end_angle=359.0))
            for i in range(20)
        ],
    )

    assert _evaluate(spammed, reference).overall_score < _evaluate(clean, reference).overall_score


def test_console_output_is_encodable_on_a_legacy_windows_console():
    """No print may contain characters a cp1252 console cannot render.

    A single emoji in the auto-tune success message raised UnicodeEncodeError mid-sweep and
    discarded ~30 minutes of compute, including the improvement it had just found.
    """
    import pathlib

    offenders = []
    for path in sorted(pathlib.Path("scan2cad").rglob("*.py")):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if "print(" not in line:
                continue
            try:
                line.encode("cp1252")
            except UnicodeEncodeError:
                offenders.append(f"{path}:{lineno}")

    assert not offenders, "print statements unrenderable on a cp1252 console: " + ", ".join(offenders)


def test_line_weight_threshold_splits_two_pen_weights():
    """Walls are drawn heavier than furniture; the split is measurable from the drawing."""
    from scan2cad.sdf_vectorizer import SDFVectorizer

    thicknesses = [2.0] * 40 + [10.0] * 40          # annotation vs wall weight
    lengths = [30.0] * 40 + [300.0] * 40
    threshold = SDFVectorizer._line_weight_threshold(thicknesses, lengths)

    assert threshold is not None
    assert 2.0 < threshold < 10.0


def test_line_weight_threshold_declines_on_one_pen_weight():
    """A single population must not be split down the middle."""
    from scan2cad.sdf_vectorizer import SDFVectorizer

    assert SDFVectorizer._line_weight_threshold([4.0] * 50, [100.0] * 50) is None
    assert SDFVectorizer._line_weight_threshold([4.0, 4.1], [10.0, 10.0]) is None
