"""Unit tests for the Medial Axis SDF Vectorizer and Semantic Layerizer."""

import numpy as np
import cv2
import pytest

from scan2cad.models import Point2D, LineSegment, Wall, WallType, ScaleInfo, UnitType
from scan2cad.sdf_vectorizer import (
    SDFField,
    ManhattanContourRegularizer,
    PlanarGraphEngine,
    SDFVectorizer,
)
from scan2cad.semantic_layerizer import SemanticLayerizer


def test_sdf_distance_transform_and_ridges():
    # Create a synthetic 200x200 image with a horizontal wall (thickness 20px)
    mask = np.zeros((200, 200), dtype=np.uint8)
    mask[90:110, 20:180] = 255  # 20px thick wall

    sdf = SDFField(min_ridge_dist_px=2.0)
    dist = sdf.compute_distance_transform(mask)

    assert dist.shape == (200, 200)
    # Peak at centerline y=100 should be approx 10.0 (half of 20px)
    assert 8.0 <= dist[100, 100] <= 11.0

    ridge_mask, segments, thickness_map = sdf.extract_medial_axis_ridges(dist, mask)
    assert len(segments) >= 1
    # Check that estimated thickness is close to 20px
    assert 16.0 <= thickness_map[0] <= 24.0


def test_manhattan_contour_regularizer():
    regularizer = ManhattanContourRegularizer(
        orthogonal_tolerance_deg=15.0,
        snap_distance_px=20.0,
        collinear_max_gap_px=30.0,
        min_wall_len_px=10.0,
    )

    # Slightly tilted lines (e.g. 2 deg off horizontal)
    seg1 = LineSegment(Point2D(10.0, 50.0), Point2D(100.0, 52.0))
    seg2 = LineSegment(Point2D(110.0, 52.0), Point2D(200.0, 50.0))

    snapped, thickness = regularizer.regularize_segments([seg1, seg2], {0: 15.0, 1: 15.0})

    # Should be merged into a single horizontal segment
    assert len(snapped) == 1
    assert snapped[0].is_horizontal
    assert snapped[0].start.x <= 10.0
    assert snapped[0].end.x >= 200.0


def test_planar_graph_room_extraction():
    scale = ScaleInfo(0.02, UnitType.METERS)
    engine = PlanarGraphEngine(min_room_area_m2=0.5)

    # Create 4 walls forming a closed box 200x200px (4m x 4m = 16m2)
    w1 = Wall(id="w1", centerline=LineSegment(Point2D(50, 50), Point2D(250, 50)), thickness=0.2)
    w2 = Wall(id="w2", centerline=LineSegment(Point2D(250, 50), Point2D(250, 250)), thickness=0.2)
    w3 = Wall(id="w3", centerline=LineSegment(Point2D(250, 250), Point2D(50, 250)), thickness=0.2)
    w4 = Wall(id="w4", centerline=LineSegment(Point2D(50, 250), Point2D(50, 50)), thickness=0.2)

    rooms = engine.extract_rooms([w1, w2, w3, w4], scale, (300, 300))
    assert len(rooms) >= 1
    assert 10.0 <= rooms[0].area <= 22.0


def test_semantic_layerizer():
    layerizer = SemanticLayerizer(exterior_thickness_threshold_m=0.20)
    scale = ScaleInfo(0.02, UnitType.METERS)

    ext_wall = Wall(id="w_ext", centerline=LineSegment(Point2D(0, 0), Point2D(100, 0)), thickness=0.30)
    int_wall = Wall(id="w_int", centerline=LineSegment(Point2D(50, 0), Point2D(50, 100)), thickness=0.12)

    res = layerizer.classify_and_layerize([ext_wall, int_wall], [], [], scale)

    assert len(res["exterior_walls"]) == 1
    assert res["exterior_walls"][0].wall_type == WallType.EXTERIOR
    assert len(res["interior_walls"]) == 1
    assert res["interior_walls"][0].wall_type == WallType.INTERIOR
