"""Self-Improvement and SOTA AI-Driven Benchmarking Engine for Scan2CAD."""

from scan2cad.self_improvement.metrics import MetricEvaluator, EvaluationResult
from scan2cad.self_improvement.visual_diff import VisualDiffEngine
from scan2cad.self_improvement.ai_critic import AICritic
from scan2cad.self_improvement.optimizer import HyperparameterOptimizer
from scan2cad.self_improvement.runner import BenchmarkRunner

__all__ = [
    "MetricEvaluator",
    "EvaluationResult",
    "VisualDiffEngine",
    "AICritic",
    "HyperparameterOptimizer",
    "BenchmarkRunner",
]
