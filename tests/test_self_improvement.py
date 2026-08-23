"""Tests for Scan2CAD Self-Improvement, Metrics, and Visual Discrepancy Engine."""

import os
import tempfile
import numpy as np
import cv2

from scan2cad.models import FloorPlanData, Wall, LineSegment, Point2D, WallType, ScaleInfo, UnitType
from scan2cad.self_improvement.metrics import MetricEvaluator, EvaluationResult
from scan2cad.self_improvement.visual_diff import VisualDiffEngine
from scan2cad.self_improvement.optimizer import HyperparameterOptimizer, save_config, load_config


def test_metric_evaluator():
    """Tests quantitative metric evaluation logic."""
    h, w = 400, 600
    geometry_mask = np.zeros((h, w), dtype=np.uint8)
    # Draw reference wall rectangle
    cv2.rectangle(geometry_mask, (50, 50), (550, 350), 255, 12)

    # Mock CAD walls matching the rectangle
    scale = ScaleInfo(units_per_pixel=0.01, unit=UnitType.METERS)
    walls = [
        Wall(id="W1", centerline=LineSegment(Point2D(50, 50), Point2D(550, 50)), thickness=0.12, thickness_px=12, wall_type=WallType.EXTERIOR),
        Wall(id="W2", centerline=LineSegment(Point2D(550, 50), Point2D(550, 350)), thickness=0.12, thickness_px=12, wall_type=WallType.EXTERIOR),
        Wall(id="W3", centerline=LineSegment(Point2D(550, 350), Point2D(50, 350)), thickness=0.12, thickness_px=12, wall_type=WallType.EXTERIOR),
        Wall(id="W4", centerline=LineSegment(Point2D(50, 350), Point2D(50, 50)), thickness=0.12, thickness_px=12, wall_type=WallType.EXTERIOR),
    ]

    fp = FloorPlanData(
        image_width=w,
        image_height=h,
        scale=scale,
        walls=walls,
    )

    evaluator = MetricEvaluator()
    orig_bgr = np.ones((h, w, 3), dtype=np.uint8) * 255
    res = evaluator.evaluate(
        image_name="test_sample.png",
        original_bgr=orig_bgr,
        binary_mask=geometry_mask,
        geometry_mask=geometry_mask,
        floor_plan=fp,
    )

    assert res.wall_iou > 0.60, f"Expected high IoU for matching rectangle, got {res.wall_iou}"
    assert res.wall_precision > 0.70
    assert res.topological_connectivity >= 0.90, "All 4 corners should be topologically connected"
    assert res.overall_score >= 70.0


def test_visual_diff_engine():
    """Tests 3-panel comparison sheet and heatmap generation."""
    h, w = 300, 400
    orig_bgr = np.ones((h, w, 3), dtype=np.uint8) * 255
    geom_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.line(geom_mask, (50, 50), (350, 50), 255, 10)

    walls = [
        Wall(id="W1", centerline=LineSegment(Point2D(50, 50), Point2D(350, 50)), thickness=0.10, thickness_px=10, wall_type=WallType.EXTERIOR),
    ]
    fp = FloorPlanData(image_width=w, image_height=h, scale=ScaleInfo(0.01, UnitType.METERS), walls=walls)

    diff_engine = VisualDiffEngine()
    heatmap = diff_engine.create_discrepancy_heatmap(orig_bgr, geom_mask, fp)
    assert heatmap.shape == (h, w, 3)

    with tempfile.TemporaryDirectory() as tmp:
        out_comp = os.path.join(tmp, "comparison.jpg")
        panel = diff_engine.create_three_panel_comparison(orig_bgr, fp, geom_mask, output_path=out_comp)
        assert os.path.exists(out_comp)
        assert panel.shape[1] == w * 3


def test_optimizer_config():
    """Tests hyperparameter optimizer configuration persistence."""
    with tempfile.TemporaryDirectory() as tmp:
        cfg_file = os.path.join(tmp, "config.json")
        saved_params = {"endpoint_snap_dist_px": 22.5, "min_wall_len_px": 28.0}
        save_config(saved_params, benchmark_score=82.5, config_path=cfg_file)

        loaded = load_config(cfg_file)
        assert loaded["endpoint_snap_dist_px"] == 22.5
        assert loaded["min_wall_len_px"] == 28.0
