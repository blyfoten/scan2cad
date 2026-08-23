"""Unit tests for Distortion Generator, Reward Engine, and Ground Truth Benchmarker."""

import os
import tempfile
import numpy as np
import cv2

from scan2cad.models import FloorPlanData, ScaleInfo, UnitType
from scan2cad.pipeline import FloorPlanReconstructor
from scan2cad.self_improvement.distortion_generator import SyntheticDistortionEngine, DistortionConfig
from scan2cad.self_improvement.reward_engine import RewardEngine
from scan2cad.self_improvement.ground_truth_evaluator import GroundTruthBenchmarker
from scan2cad.self_improvement.agentic_evolver import AgenticEvolver
from scan2cad.self_improvement.metrics import MetricEvaluator


def test_synthetic_distortion_engine():
    # Create clean synthetic image
    clean = np.ones((400, 500, 3), dtype=np.uint8) * 255
    cv2.rectangle(clean, (50, 50), (450, 350), (0, 0, 0), 4)

    config = DistortionConfig(
        rotation_deg_range=(-3.0, 3.0),
        perspective_jitter=0.03,
        lens_distortion_k1=0.05,
        lens_flare=True,
        noise_level=10.0,
    )
    engine = SyntheticDistortionEngine(config)
    distorted, meta = engine.apply_all_distortions(clean, seed=123)

    assert distorted.shape == (400, 500, 3)
    assert meta["perspective_applied"] is True
    assert "rotation_deg" in meta
    assert meta["lighting_effects"] is True


def test_reward_engine_computation():
    engine = RewardEngine()
    
    # Create dummy floorplan
    rec = FloorPlanReconstructor(use_ai=False)
    img = np.ones((300, 300, 3), dtype=np.uint8) * 255
    cv2.rectangle(img, (50, 50), (250, 250), (0, 0, 0), 4)
    fp, debug = rec.reconstruct(img)

    evaluator = MetricEvaluator()
    eval_res = evaluator.evaluate("dummy", img, debug["preprocessed"]["binary"], debug["preprocessed"]["geometry_mask"], fp)

    reward_data = engine.compute_composite_reward(fp, eval_res)
    assert 0.0 <= reward_data["total_reward"] <= 100.0
    assert "fidelity" in reward_data["terms"]
    assert "topology" in reward_data["terms"]
    assert "room_plausibility" in reward_data["terms"]
    assert "cleanliness" in reward_data["terms"]
    assert "ai_architectural_sanity" in reward_data["terms"]


def test_ground_truth_benchmarker():
    with tempfile.TemporaryDirectory() as tmp_dir:
        gt_dir = os.path.join(tmp_dir, "gt")
        out_dir = os.path.join(tmp_dir, "out")
        benchmarker = GroundTruthBenchmarker(gt_dir=gt_dir, output_dir=out_dir)

        sample_dxf = os.path.join(gt_dir, "sample.dxf")
        benchmarker.generate_synthetic_ground_truth_cad(sample_dxf)
        assert os.path.exists(sample_dxf)

        render = benchmarker.render_cad_to_image(sample_dxf, 400, 300)
        assert render.shape == (300, 400, 3)

        rec = FloorPlanReconstructor(use_ai=False)
        eval_res = benchmarker.run_ground_truth_evaluation(rec)
        assert eval_res["mean_reward"] >= 0.0
        assert len(eval_res["results"]) >= 1


def test_agentic_evolver_prompt():
    evolver = AgenticEvolver()
    prompt = evolver.build_agentic_evolution_prompt(
        current_benchmark_summary={"mean_score": 78.5},
        gt_benchmark_summary={"mean_reward": 82.0},
    )
    assert "CORE OBJECTIVES & REWARD METRIC" in prompt
    assert "scan2cad/sdf_vectorizer.py" in prompt
    assert "proposed_code_patch" in prompt
