"""SOTA Multimodal AI Critic Agent leveraging Gemini 3.7 Flash and GPT-5.6 Sol."""

from __future__ import annotations
import os
import json
import base64
import re
from typing import Dict, Any, Optional, List
import numpy as np
import cv2

from scan2cad.self_improvement.metrics import EvaluationResult
from scan2cad.self_improvement.codebase_reader import CodebaseReader


class AICritic:
    """Uses SOTA Vision Models (Gemini 3.7 Flash / GPT-5.6 Sol) with direct source code access to critique CAD vectorization results and propose code modifications."""

    def __init__(
        self,
        gemini_api_key: Optional[str] = None,
        openai_api_key: Optional[str] = None,
        prefer_model: str = "gemini-3.7-flash",
    ):
        self.gemini_api_key = gemini_api_key or os.environ.get("GEMINI_API_KEY")
        self.openai_api_key = openai_api_key or os.environ.get("OPENAI_API_KEY")
        self.prefer_model = prefer_model
        self.codebase_reader = CodebaseReader()

    def is_available(self) -> bool:
        return bool(self.gemini_api_key or self.openai_api_key)

    def critique(
        self,
        three_panel_img: np.ndarray,
        eval_result: EvaluationResult,
    ) -> Dict[str, Any]:
        """Critiques the reconstruction against the 3-panel comparison and quantitative metrics."""
        if not self.is_available():
            return self._default_fallback(eval_result)

        h, w = three_panel_img.shape[:2]
        if max(h, w) > 1600:
            scale = 1600.0 / max(h, w)
            proc_img = cv2.resize(three_panel_img, (int(w * scale), int(h * scale)))
        else:
            proc_img = three_panel_img

        _, buf = cv2.imencode(".jpg", proc_img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        img_bytes = buf.tobytes()

        # 1. Try Gemini SOTA models (Gemini 3.7 Flash, Gemini 3.1 Pro)
        if self.gemini_api_key:
            try:
                res = self._call_gemini(img_bytes, eval_result)
                if res:
                    return res
            except Exception as e:
                print(f"[AICritic] Gemini call notice: {e}")

        # 2. Try OpenAI SOTA models (GPT-5.6 Sol, o3-mini, GPT-4o)
        if self.openai_api_key:
            try:
                res = self._call_openai(img_bytes, eval_result)
                if res:
                    return res
            except Exception as e:
                print(f"[AICritic] OpenAI call notice: {e}")

        return self._default_fallback(eval_result)

    def _call_gemini(self, img_bytes: bytes, eval_res: EvaluationResult) -> Optional[Dict[str, Any]]:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.gemini_api_key)
        prompt = self._build_prompt(eval_res)
        image_part = types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg")

        for model_name in ["gemini-3.7-flash", "gemini-3.1-pro-preview", "gemini-2.5-pro", "gemini-2.5-flash"]:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[prompt, image_part],
                    config=types.GenerateContentConfig(response_mime_type="application/json"),
                )
                text = response.text
                return self._parse_json(text)
            except Exception:
                continue
        return None

    def _call_openai(self, img_bytes: bytes, eval_res: EvaluationResult) -> Optional[Dict[str, Any]]:
        from openai import OpenAI
        client = OpenAI(api_key=self.openai_api_key)

        b64_img = base64.b64encode(img_bytes).decode("utf-8")
        prompt = self._build_prompt(eval_res)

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
                    max_completion_tokens=1200,
                )
                text = response.choices[0].message.content
                return self._parse_json(text)
            except Exception:
                continue
        return None

    def _build_prompt(self, eval_res: EvaluationResult) -> str:
        code_context = self.codebase_reader.build_codebase_context_prompt(max_chars_per_file=3000)

        return f"""You are a Master Architectural Drawing Teacher and Senior CAD Vectorization Engineer with full access to the Scan2CAD codebase.

Attached is a 3-panel visual diagnostic sheet:
- Panel 1 (Left): Original scanned architectural blueprint.
- Panel 2 (Middle): Reconstructed CAD vector overlay.
- Panel 3 (Right): Error discrepancy heatmap (Green = Matched CAD walls, Red = Missing/broken walls, Blue = False positive noise/MEP).

Current quantitative metrics:
- Overall Score: {eval_res.overall_score}/100
- Wall IoU: {eval_res.wall_iou:.3f}
- Wall Precision: {eval_res.wall_precision:.3f}
- Wall Recall: {eval_res.wall_recall:.3f}
- Topological Connectivity: {eval_res.topological_connectivity:.3f}
- Detected Walls: {eval_res.metrics_breakdown.get('cad_walls_count', 0)}
- Detected Doors: {eval_res.metrics_breakdown.get('doors_count', 0)}

{code_context}

As a drawing teacher inspecting student architectural work, critically diagnose:
1. ORTHOGONALITY & PERSPECTIVE / ROTATION WARP:
   - Are walls strictly 90.0° / 0.0° orthogonal? If walls are "almost orthogonal" (e.g. 1° to 8° slant), diagnose whether this is due to an uncorrected paper rotation, scanner skew, or optical perspective warp in the input that the preprocessor failed to deskew.
2. SPURIOUS BUBBLES & FURNITURE ARCS:
   - Are door swings true 90° quarter-circle arcs hosted in actual wall openings, or did the pipeline produce a "bubble plague" by turning round dining chairs, tables, toilets, or text symbols into door circles?
3. STRAY ANNOTATION & SECTION CUT LEAKAGE:
   - Are there long lines slicing through living spaces (like Section Cut '24' or dimension lines) that were converted to walls?
4. STRUCTURAL PERIMETER INTEGRITY:
   - Does the building perimeter form a continuous closed boundary without gaps?

Return strictly valid JSON with:
1. "teacher_critique": A sharp, pedagogical review in the voice of a master drawing teacher addressing what is wrong and what is right.
2. "input_distortion_diagnosis": {{"skew_angle_deg": float, "has_perspective_or_lens_warp": bool, "description": str}}
3. "visual_assessment_summary": A concise 2-sentence summary of vectorization quality.
4. "critical_discrepancies": A list of specific identified errors.
5. "target_source_files_involved": List of Scan2CAD files responsible (e.g. ["scan2cad/cad_exporter.py", "scan2cad/detection.py", "scan2cad/sdf_vectorizer.py"]).
6. "recommended_parameter_tuning": A dictionary with recommended numeric hyperparameter values:
   - "endpoint_snap_dist_px": (float between 10.0 and 35.0)
   - "min_wall_len_px": (float between 15.0 and 50.0)
   - "collinear_gap_max_px": (float between 15.0 and 60.0)
   - "orthogonal_tolerance_deg": (float between 5.0 and 15.0)
7. "proposed_code_patches": A list of concrete code refactoring proposals:
   [{{"target_file": str, "function_or_class": str, "description": str, "code_diff": str}}]

Respond strictly in valid JSON format."""

    def _parse_json(self, text: str) -> Optional[Dict[str, Any]]:
        try:
            clean = re.sub(r"^```json\s*", "", text.strip())
            clean = re.sub(r"\s*```$", "", clean)
            data = json.loads(clean)
            return data
        except Exception:
            return None

    def _default_fallback(self, eval_res: EvaluationResult) -> Dict[str, Any]:
        return {
            "visual_assessment_summary": f"Automated geometric evaluation completed with quality score {eval_res.overall_score}/100 and IoU {eval_res.wall_iou:.2f}.",
            "critical_discrepancies": [
                "Inspect red regions on discrepancy heatmap for missing wall segments.",
                "Inspect cyan/blue regions for MEP or text annotations that may have been vectorized as walls."
            ],
            "recommended_parameter_tuning": {
                "endpoint_snap_dist_px": 20.0,
                "min_wall_len_px": 25.0,
                "collinear_gap_max_px": 35.0,
                "orthogonal_tolerance_deg": 8.0,
            },
            "algorithmic_code_adjustments": [
                "Refine collinear line interval gap bridging across plumbing symbols.",
                "Enforce strict perpendicular corner snapping on exterior perimeter walls."
            ],
        }
