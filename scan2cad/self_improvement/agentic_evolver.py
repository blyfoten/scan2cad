"""Agentic AI Evolution Orchestration: prompts, reward guidance, and self-improvement loop for coding agents."""

from __future__ import annotations
import os
import json
import time
from typing import Dict, Any, List, Optional

from scan2cad.self_improvement.codebase_reader import CodebaseReader
from scan2cad.self_improvement.reward_engine import RewardEngine
from scan2cad.self_improvement.ground_truth_evaluator import GroundTruthBenchmarker
from scan2cad.pipeline import FloorPlanReconstructor


class AgenticEvolver:
    """Orchestrates autonomous evolutionary code refinement loops for AI coding agents."""

    EVOLUTION_SYSTEM_PROMPT = """You are an Autonomous Principal CAD Algorithm Architect & Research Engineer.

Your objective is to systematically optimize and evolve the Python source code of Scan2CAD to achieve near-perfect vectorization across real-world blueprint scans and synthetically distorted ground-truth drawings.

### CORE OBJECTIVES & REWARD METRIC:
Maximize the Multi-Objective Composite Reward Score R in [0, 100]:
  R = 0.35 * R_fidelity (Wall IoU & Chamfer) 
    + 0.25 * R_topology (Watertight L/T junction corner closure) 
    + 0.20 * R_rooms (Valid closed room polygons with realistic area) 
    + 0.10 * R_cleanliness (Penalizes micro-splinters & duplicate noise) 
    + 0.10 * R_ai_sanity (Architectural plausibility check by SOTA Vision Model)

### CODEBASE MODULES ACCESSIBLE FOR EVOLUTION:
1. `scan2cad/sdf_vectorizer.py`: Euclidean Distance Transform (SDF), Medial Axis Ridge Tracing, Manhattan Regularizer, Planar Graph Engine.
2. `scan2cad/preprocess.py`: Image deskew, morphological cleaning, text/geometry separation.
3. `scan2cad/detection.py`: Multi-scale line detectors, wall thickness estimation, door swing arcs.
4. `scan2cad/semantic_layerizer.py`: Architectural layer classification (A-WALL-EXTR, A-WALL-INTR, A-DOOR, A-GLAZ, A-FLOR-ROOM).
5. `scan2cad/config.json`: Dynamic hyperparameters.

### EVOLUTION WORKFLOW RULES:
1. Never compromise test coverage: All 11+ unit tests in `pytest tests/` must pass 100%.
2. Always formulate a clear algorithmic hypothesis before writing code diffs.
3. Quantify progress by calculating the reward delta ΔR = R_new - R_baseline.
4. If ΔR > 0 and tests pass, commit the code patch into the active pipeline.
"""

    def __init__(
        self,
        gt_dir: str = "examples/ground_truth",
        output_dir: str = "examples/benchmark_results/evolution",
    ):
        self.gt_dir = os.path.abspath(gt_dir)
        self.output_dir = os.path.abspath(output_dir)
        self.reader = CodebaseReader()
        self.reward_engine = RewardEngine()
        self.gt_benchmarker = GroundTruthBenchmarker(gt_dir=self.gt_dir, output_dir=self.output_dir)

        os.makedirs(self.output_dir, exist_ok=True)

    def build_agentic_evolution_prompt(
        self,
        current_benchmark_summary: Dict[str, Any],
        gt_benchmark_summary: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Constructs the comprehensive prompt for coding agents to evaluate and evolve the source code."""
        code_context = self.reader.build_codebase_context_prompt(max_chars_per_file=2500)

        prompt = f"""{self.EVOLUTION_SYSTEM_PROMPT}

=======================================================
CURRENT BENCHMARK REWARD SUMMARY:
- Real-World Blueprint Score: {current_benchmark_summary.get('mean_score', 0.0):.1f} / 100
- Ground Truth Distorted CAD Reward: {gt_benchmark_summary.get('mean_reward', 0.0) if gt_benchmark_summary else 'N/A'} / 100
=======================================================

{code_context}

Analyze the current metrics, visual heatmaps, and underlying algorithms above.
Propose the next concrete Python algorithmic code patch to improve the reward function R.
Respond in valid JSON format:
{{
  "diagnosis_and_hypothesis": "Clear explanation of the current mathematical bottleneck and why the proposed fix works",
  "target_file": "scan2cad/sdf_vectorizer.py",
  "target_class_or_function": "ManhattanContourRegularizer.regularize_segments",
  "proposed_code_patch": "Python code replacement block",
  "expected_reward_gain": (float between 1.0 and 15.0)
}}"""
        return prompt
