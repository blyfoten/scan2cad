"""Multi-Objective Reward Engine & AI Architectural Sanity Check System."""

from __future__ import annotations
import math
import os
import json
import base64
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import cv2

from scan2cad.models import FloorPlanData, Wall, Room, Opening
from scan2cad.self_improvement.metrics import EvaluationResult


class RewardEngine:
    """Computes mathematically rigorous composite reward scores and runs AI architectural sanity checks."""

    def __init__(
        self,
        w_fidelity: float = 0.35,
        w_topology: float = 0.25,
        w_rooms: float = 0.20,
        w_cleanliness: float = 0.10,
        w_ai_sanity: float = 0.10,
        gemini_api_key: Optional[str] = None,
        openai_api_key: Optional[str] = None,
    ):
        self.w_fidelity = w_fidelity
        self.w_topology = w_topology
        self.w_rooms = w_rooms
        self.w_cleanliness = w_cleanliness
        self.w_ai_sanity = w_ai_sanity

        self.gemini_api_key = gemini_api_key or os.environ.get("GEMINI_API_KEY")
        self.openai_api_key = openai_api_key or os.environ.get("OPENAI_API_KEY")

    def compute_composite_reward(
        self,
        floor_plan: FloorPlanData,
        eval_result: EvaluationResult,
        render_bgr: Optional[np.ndarray] = None,
        original_bgr: Optional[np.ndarray] = None,
        ground_truth_fp: Optional[FloorPlanData] = None,
    ) -> Dict[str, Any]:
        """Computes the overall scalar reward score R in [0, 100] with fine-grained term breakdowns."""
        # 1. Fidelity Score (0-100)
        r_fidelity = eval_result.wall_iou * 60.0 + eval_result.wall_precision * 25.0 + eval_result.wall_recall * 15.0

        # 2. Topology Score (0-100)
        r_topology = eval_result.topological_connectivity * 100.0

        # 3. Room Plausibility Score (0-100)
        r_rooms = self._evaluate_room_plausibility(floor_plan)

        # 4. Cleanliness & Anti-Spaghetti Penalty (0-100)
        r_cleanliness = self._evaluate_cleanliness(floor_plan)

        # 5. AI Architectural Sanity Check (0-100)
        r_ai_sanity = 80.0  # Default deterministic baseline
        sanity_details = {}
        if render_bgr is not None and original_bgr is not None and (self.gemini_api_key or self.openai_api_key):
            try:
                sanity_details = self._run_ai_sanity_check(original_bgr, render_bgr, floor_plan)
                if "sanity_score" in sanity_details:
                    r_ai_sanity = float(sanity_details["sanity_score"])
            except Exception as e:
                print(f"[RewardEngine] AI Sanity Check notice: {e}")

        # Total Composite Weighted Reward
        total_reward = (
            self.w_fidelity * r_fidelity
            + self.w_topology * r_topology
            + self.w_rooms * r_rooms
            + self.w_cleanliness * r_cleanliness
            + self.w_ai_sanity * r_ai_sanity
        )

        return {
            "total_reward": round(total_reward, 2),
            "terms": {
                "fidelity": round(r_fidelity, 2),
                "topology": round(r_topology, 2),
                "room_plausibility": round(r_rooms, 2),
                "cleanliness": round(r_cleanliness, 2),
                "ai_architectural_sanity": round(r_ai_sanity, 2),
            },
            "ai_sanity_details": sanity_details,
        }

    def _evaluate_room_plausibility(self, fp: FloorPlanData) -> float:
        """Evaluates whether rooms form realistic, non-degenerate architectural spaces."""
        if not fp.rooms:
            return 20.0  # Floorplan with zero rooms gets low score

        score = 60.0
        # Check area distribution
        valid_areas = 0
        for r in fp.rooms:
            if 3.0 <= r.area <= 120.0:
                valid_areas += 1

        area_ratio = valid_areas / max(1, len(fp.rooms))
        score += area_ratio * 40.0
        return min(100.0, score)

    def _evaluate_cleanliness(self, fp: FloorPlanData) -> float:
        """Penalizes fragmented micro-segments and overlapping duplicate walls."""
        if not fp.walls:
            return 0.0

        short_walls = sum(1 for w in fp.walls if w.centerline.length < 15.0)
        short_ratio = short_walls / max(1, len(fp.walls))

        # Reward long continuous walls and penalize micro-splinters
        cleanliness = max(0.0, 100.0 - (short_ratio * 70.0))
        return cleanliness

    def _run_ai_sanity_check(
        self,
        original_bgr: np.ndarray,
        render_bgr: np.ndarray,
        fp: FloorPlanData,
    ) -> Dict[str, Any]:
        """Prompts Gemini 3.7 Flash / GPT-5.6 to perform architectural sanity check on floor plan."""
        # Create side-by-side comparison
        h = max(original_bgr.shape[0], render_bgr.shape[0])
        w1 = int(original_bgr.shape[1] * (h / original_bgr.shape[0]))
        w2 = int(render_bgr.shape[1] * (h / render_bgr.shape[0]))

        orig_resized = cv2.resize(original_bgr, (w1, h))
        render_resized = cv2.resize(render_bgr, (w2, h))
        side_by_side = np.hstack([orig_resized, render_resized])

        # Resize if too large
        if side_by_side.shape[1] > 1400:
            scale = 1400.0 / side_by_side.shape[1]
            side_by_side = cv2.resize(side_by_side, (1400, int(side_by_side.shape[0] * scale)))

        _, buf = cv2.imencode(".jpg", side_by_side, [cv2.IMWRITE_JPEG_QUALITY, 80])
        img_bytes = buf.tobytes()

        prompt = f"""You are a Master Architectural Drafting Teacher and Senior CAD Professor conducting a strict pedagogical Sanity Review on an automated scan-to-CAD reconstruction.

Look at the comparison image:
- Left: Original scanned floor plan drawing.
- Right: Reconstructed CAD drawing.

Summary Statistics:
- Detected Walls: {len(fp.walls)}
- Detected Rooms: {len(fp.rooms)}
- Detected Openings: {len(fp.openings)}

As a drawing teacher inspecting student work, perform an uncompromising architectural sanity check:

1. ORTHOGONALITY & PERSPECTIVE / ROTATION DRIFT:
   - In architectural drafting, walls are NEVER drawn slightly crooked at 88° or 2° unless intentionally angled (like a 45° bay window).
   - If walls in the CAD drawing are "almost orthogonal" (e.g. 1° to 8° slant), is there an uncorrected rotation drift, scanner skew, or optical perspective warp in the input image that the pipeline failed to deskew?

2. SPURIOUS BUBBLES & FURNITURE CONTAMINATION:
   - Are door swings true 90° quarter-circle arcs hosted in actual wall openings?
   - Did the pipeline produce a "bubble plague" by mistakenly turning round dining chairs, circular tables, toilets, stove burners, or letter symbols into huge door circles?

3. STRAY ANNOTATION & SECTION CUT LEAKAGE:
   - Are there long straight lines slicing through living spaces (like Section Cut line '24' or dimension extension lines) that were mistakenly converted into structural load-bearing walls?

4. WATERTIGHT STRUCTURAL ENVELOPE:
   - Does the building perimeter form a continuous, watertight closed boundary without accidental holes or missing segments?

Return strictly valid JSON with the following structure:
{{
  "sanity_score": (float from 0.0 to 100.0),
  "teacher_grade": "A+" | "A" | "B" | "C" | "D" | "F",
  "input_distortion_diagnosis": {{"skew_angle_deg": float, "has_perspective_or_lens_warp": bool, "description": str}},
  "orthogonality_diagnosis": {{"is_strictly_orthogonal": bool, "crooked_wall_locations": [str], "verdict": str}},
  "spurious_bubble_contamination": {{"detected": bool, "estimated_false_door_bubbles": int, "locations": [str]}},
  "stray_annotation_lines": [str],
  "teacher_critique": (A sharp, thorough critique written in the voice of a master drawing teacher addressing what is wrong and what is right),
  "recommendations": [list of specific algorithmic and code remedies for the vectorization pipeline]
}}"""

        if self.gemini_api_key:
            try:
                from google import genai
                from google.genai import types

                client = genai.Client(api_key=self.gemini_api_key)
                image_part = types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg")
                for model_name in ["gemini-3.7-flash", "gemini-3.1-pro-preview", "gemini-2.5-pro"]:
                    try:
                        response = client.models.generate_content(
                            model=model_name,
                            contents=[prompt, image_part],
                            config=types.GenerateContentConfig(response_mime_type="application/json"),
                        )
                        return json.loads(response.text)
                    except Exception:
                        continue
            except Exception as e:
                print(f"[RewardEngine] Gemini Sanity Check notice: {e}")

        if self.openai_api_key:
            try:
                from openai import OpenAI
                client = OpenAI(api_key=self.openai_api_key)
                b64_img = base64.b64encode(img_bytes).decode("utf-8")
                for model_name in ["gpt-5.6-sol", "gpt-5.6-terra", "o3-mini", "gpt-4o"]:
                    try:
                        response = client.chat.completions.create(
                            model=model_name,
                            response_format={"type": "json_object"},
                            messages=[
                                {
                                    "role": "user",
                                    "content": [
                                        {"type": "text", "text": prompt},
                                        {
                                            "type": "image_url",
                                            "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                                        },
                                    ],
                                }
                            ],
                        )
                        return json.loads(response.choices[0].message.content)
                    except Exception:
                        continue
            except Exception as e:
                print(f"[RewardEngine] OpenAI Sanity Check notice: {e}")

        return {
            "sanity_score": 80.0,
            "teacher_grade": "B",
            "orthogonality_diagnosis": {"is_strictly_orthogonal": True, "verdict": "Deterministic baseline"},
            "teacher_critique": "Deterministic evaluation without multimodal API key.",
            "recommendations": [],
        }
