"""Unit tests for the Source Code Aware Self-Improvement System."""

import os
import json
from scan2cad.self_improvement.codebase_reader import CodebaseReader
from scan2cad.self_improvement.code_improver import CodeImprover
from scan2cad.self_improvement.ai_critic import AICritic
from scan2cad.self_improvement.metrics import EvaluationResult


def test_codebase_reader():
    reader = CodebaseReader()
    sources = reader.get_all_core_sources()
    assert len(sources) >= 5
    assert "scan2cad/detection.py" in sources
    assert "scan2cad/preprocess.py" in sources

    # The critic must see the module that actually produces walls and rooms. Its absence is
    # why proposed wall fixes kept landing on extract_wall_mask, which only feeds door detection.
    assert "scan2cad/sdf_vectorizer.py" in sources
    assert "scan2cad/semantic_layerizer.py" in sources

    # Modules the pipeline never calls must stay out: patches there cannot change output.
    assert "scan2cad/vectorizer.py" not in sources
    assert "scan2cad/ai_precision_reconstructor.py" not in sources

    context_prompt = reader.build_codebase_context_prompt(max_chars_per_file=500)
    assert "### SCAN2CAD SOURCE CODE ARCHITECTURE" in context_prompt
    assert "SDFVectorizer" in context_prompt or "scan2cad/sdf_vectorizer.py" in context_prompt


def test_code_improver_record(tmp_path):
    improver = CodeImprover(history_dir=str(tmp_path))
    
    mock_critique = [{
        "critical_discrepancies": ["Over-segmentation on dashed lines"],
        "target_source_files_involved": ["scan2cad/detection.py"],
        "algorithmic_code_adjustments": ["Increase min_wall_length_px from 15 to 25"],
        "proposed_code_patches": [
            {
                "target_file": "scan2cad/detection.py",
                "function_or_class": "FeatureDetector.detect_line_segments",
                "description": "Filter tiny line fragments",
                "code_diff": "if seg.length >= 25.0: lines.append(seg)"
            }
        ]
    }]

    record = improver.record_improvement_cycle(
        benchmark_mean_score=82.5,
        critique_diagnoses=mock_critique,
        applied_parameters={"min_wall_len_px": 25.0}
    )

    assert record["mean_benchmark_score"] == 82.5
    assert len(record["proposed_code_patches"]) == 1
    assert os.path.exists(improver.history_file)

    history = improver.load_history()
    assert len(history) == 1
    assert history[0]["iteration_id"] == record["iteration_id"]


def test_ai_critic_has_codebase_reader():
    critic = AICritic()
    assert critic.codebase_reader is not None
    
    # Verify prompt contains codebase context
    dummy_eval = EvaluationResult(
        image_name="test.png",
        wall_iou=0.35,
        wall_precision=0.8,
        wall_recall=0.8,
        topological_connectivity=0.9,
        fragmentation_score=0.9,
        noise_rejection_score=0.9,
        door_window_validity=0.9,
        room_closure_rate=0.9,
        overall_score=75.0,
        metrics_breakdown={},
    )
    prompt = critic._build_prompt(dummy_eval)
    assert "SCAN2CAD SOURCE CODE ARCHITECTURE" in prompt
    assert "proposed_code_patches" in prompt
