"""Source Code Reader and Context Builder for the Scan2CAD Self-Improvement Engine."""

from __future__ import annotations
import os
import re
from typing import Dict, Any, List, Optional


class CodebaseReader:
    """Reads, indexes, and packages Scan2CAD source code files for the AI Improvement Model."""

    # Modules actually on the reconstruction call path. sdf_vectorizer.py produces every wall
    # and every room, and was previously absent here -- so the critic proposed wall fixes against
    # extract_wall_mask (door/window detection only) and could not reach the real vectorizer.
    # vectorizer.py and ai_precision_reconstructor.py are deliberately excluded: the pipeline
    # does not call them, so patches landing there cannot change output.
    CORE_MODULES = [
        "scan2cad/preprocess.py",
        "scan2cad/detection.py",
        "scan2cad/sdf_vectorizer.py",
        "scan2cad/semantic_layerizer.py",
        "scan2cad/ai_analyzer.py",
        "scan2cad/pipeline.py",
        "scan2cad/cad_exporter.py",
        "scan2cad/config.json",
    ]

    def __init__(self, repo_root: Optional[str] = None):
        if repo_root is None:
            repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        self.repo_root = os.path.abspath(repo_root)

    def get_file_content(self, relative_path: str) -> Optional[str]:
        """Returns the full text content of a source file."""
        abs_path = os.path.join(self.repo_root, relative_path)
        if os.path.exists(abs_path):
            try:
                with open(abs_path, "r", encoding="utf-8") as f:
                    return f.read()
            except Exception as e:
                print(f"[CodebaseReader] Error reading {relative_path}: {e}")
        return None

    def get_all_core_sources(self) -> Dict[str, str]:
        """Returns a mapping of relative file paths to their full source code."""
        sources: Dict[str, str] = {}
        for rel_path in self.CORE_MODULES:
            content = self.get_file_content(rel_path)
            if content:
                sources[rel_path] = content
        return sources

    def build_codebase_context_prompt(self, max_chars_per_file: int = 4000) -> str:
        """Constructs a formatted context block containing all core algorithms for AI model prompting."""
        sources = self.get_all_core_sources()
        sections: List[str] = [
            "### SCAN2CAD SOURCE CODE ARCHITECTURE & IMPLEMENTATION FILES ###\n",
            "You have direct access to the actual Python source code of the Scan2CAD vectorization engine:\n",
        ]

        for rel_path, code in sources.items():
            sections.append(f"--- FILE: `{rel_path}` ---")
            if len(code) > max_chars_per_file:
                # Include first portion and key methods if file is large
                truncated = code[:max_chars_per_file] + f"\n... [Truncated: {len(code)} total chars] ..."
                sections.append(f"```python\n{truncated}\n```\n")
            else:
                sections.append(f"```python\n{code}\n```\n")

        return "\n".join(sections)

    def get_module_outline(self) -> Dict[str, List[str]]:
        """Returns a summarized outline of classes and functions across all core modules."""
        outline: Dict[str, List[str]] = {}
        sources = self.get_all_core_sources()
        for rel_path, code in sources.items():
            if rel_path.endswith(".py"):
                defs = re.findall(r"^(?:class|def)\s+([a-zA-Z0-9_]+)", code, re.MULTILINE)
                outline[rel_path] = defs
        return outline
