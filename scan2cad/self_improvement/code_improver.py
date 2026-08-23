"""Code Improver engine: logs, tracks, and applies AI-suggested algorithmic code improvements over time."""

from __future__ import annotations
import os
import json
import time
from typing import Dict, Any, List, Optional

from scan2cad.self_improvement.codebase_reader import CodebaseReader


class CodeImprover:
    """Manages AI-driven code patches and self-improvement tracking over time."""

    def __init__(self, history_dir: str = "examples/benchmark_results"):
        self.history_dir = os.path.abspath(history_dir)
        self.history_file = os.path.join(self.history_dir, "code_improvement_history.json")
        self.patches_dir = os.path.join(self.history_dir, "code_patches")
        self.reader = CodebaseReader()

        os.makedirs(self.patches_dir, exist_ok=True)

    def load_history(self) -> List[Dict[str, Any]]:
        """Loads previous improvement iterations and code proposals."""
        if os.path.exists(self.history_file):
            try:
                with open(self.history_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return []

    def record_improvement_cycle(
        self,
        benchmark_mean_score: float,
        critique_diagnoses: List[Dict[str, Any]],
        applied_parameters: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Records an improvement cycle with code insights, file diagnoses, and patch proposals."""
        history = self.load_history()
        iteration_id = f"iter_{len(history) + 1:03d}_{int(time.time())}"

        code_proposals: List[Dict[str, Any]] = []
        for crit in critique_diagnoses:
            patches = crit.get("proposed_code_patches", [])
            for p in patches:
                if p not in code_proposals:
                    code_proposals.append(p)

        record = {
            "iteration_id": iteration_id,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "mean_benchmark_score": round(benchmark_mean_score, 2),
            "applied_parameters": applied_parameters or {},
            "codebase_modules_analyzed": list(self.reader.get_all_core_sources().keys()),
            "identified_discrepancies": [
                disc for crit in critique_diagnoses for disc in crit.get("critical_discrepancies", [])
            ],
            "algorithmic_suggestions": [
                sugg for crit in critique_diagnoses for sugg in crit.get("algorithmic_code_adjustments", [])
            ],
            "proposed_code_patches": code_proposals,
        }

        history.append(record)
        with open(self.history_file, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        # Save individual patch markdown files
        if code_proposals:
            patch_md_path = os.path.join(self.patches_dir, f"{iteration_id}_proposals.md")
            with open(patch_md_path, "w", encoding="utf-8") as f:
                f.write(f"# Scan2CAD Improvement Proposals - {iteration_id}\n\n")
                f.write(f"**Benchmark Score**: {benchmark_mean_score:.1f}/100\n\n")
                f.write("## Proposed Code Patches\n\n")
                for idx, p in enumerate(code_proposals, 1):
                    target = p.get("target_file", "Unknown")
                    desc = p.get("description", "")
                    diff = p.get("code_diff", "")
                    f.write(f"### Patch {idx}: `{target}`\n\n")
                    f.write(f"**Rationale**: {desc}\n\n")
                    f.write(f"```python\n{diff}\n```\n\n")

        return record
