"""Hyperparameter optimizer and configuration persistence for Scan2CAD."""

from __future__ import annotations
import os
import json
from typing import Dict, Any, List, Optional, Tuple

DEFAULT_CONFIG_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "config.json"))

DEFAULT_PARAMETERS = {
    "orthogonal_snap_deg": 8.0,
    "endpoint_snap_dist_px": 20.0,
    "min_wall_len_px": 25.0,
    "collinear_gap_max_px": 35.0,
    "wall_pairing_tolerance_px": 30.0,
    "deskew": True,
}


def load_config(config_path: str = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    """Loads active hyperparameters from JSON config file or returns defaults."""
    if os.path.exists(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                config = DEFAULT_PARAMETERS.copy()
                config.update(data.get("parameters", data))
                return config
        except Exception:
            pass
    return DEFAULT_PARAMETERS.copy()


def save_config(
    parameters: Dict[str, Any],
    benchmark_score: float,
    critic_notes: Optional[str] = None,
    config_path: str = DEFAULT_CONFIG_PATH,
) -> str:
    """Saves tuned hyperparameters and benchmark metadata to JSON config."""
    payload = {
        "benchmark_score": round(benchmark_score, 2),
        "parameters": parameters,
        "notes": critic_notes or "Optimized by SOTA AI Self-Improvement Engine",
    }
    os.makedirs(os.path.dirname(os.path.abspath(config_path)), exist_ok=True)
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return config_path


class HyperparameterOptimizer:
    """Explores and benchmarks candidate parameter sets across sample drawings."""

    def __init__(self, config_path: str = DEFAULT_CONFIG_PATH):
        self.config_path = config_path
        self.current_config = load_config(config_path)

    def generate_tuning_candidates(
        self,
        ai_critic_suggestions: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """Generates candidate parameter configurations to evaluate."""
        candidates = [self.current_config.copy()]

        # Include AI-suggested parameter sets if provided
        if ai_critic_suggestions:
            for sugg in ai_critic_suggestions:
                cand = self.current_config.copy()
                for k, v in sugg.items():
                    if k in cand and isinstance(v, (int, float)):
                        cand[k] = float(v)
                if cand not in candidates:
                    candidates.append(cand)

        # Add systematic grid variations around current best
        variations = [
            {"endpoint_snap_dist_px": 15.0, "collinear_gap_max_px": 28.0},
            {"endpoint_snap_dist_px": 25.0, "collinear_gap_max_px": 45.0},
            {"min_wall_len_px": 18.0, "orthogonal_snap_deg": 10.0},
            {"min_wall_len_px": 30.0, "endpoint_snap_dist_px": 22.0},
        ]
        for var in variations:
            cand = self.current_config.copy()
            cand.update(var)
            if cand not in candidates:
                candidates.append(cand)

        return candidates
