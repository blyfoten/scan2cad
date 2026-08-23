"""AI-powered multimodal vision analyzer using official google-genai SDK and OpenAI GPT-4o."""

from __future__ import annotations
import os
import io
import json
import base64
import re
from typing import Dict, Any, Optional, Tuple, List
import numpy as np
import cv2
from PIL import Image

# Load environment variables from .env if present
def _load_env():
    env_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".env"))
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    k = k.strip()
                    v = v.strip().strip("'\"")
                    if k not in os.environ:
                        os.environ[k] = v

_load_env()


class AIAnalyzer:
    """Uses official Google GenAI SDK (google-genai) and OpenAI GPT-4o to inspect, orient, crop, and semantically analyze floor plans."""

    def __init__(
        self,
        gemini_api_key: Optional[str] = None,
        openai_api_key: Optional[str] = None,
        prefer_provider: str = "gemini",
    ):
        self.gemini_api_key = gemini_api_key or os.environ.get("GEMINI_API_KEY")
        self.openai_api_key = openai_api_key or os.environ.get("OPENAI_API_KEY")
        self.prefer_provider = prefer_provider

    def is_available(self) -> bool:
        return bool(self.gemini_api_key or self.openai_api_key)

    def analyze_drawing(self, image_bgr: np.ndarray) -> Dict[str, Any]:
        """Analyzes blueprint image using official google-genai SDK or OpenAI.

        Returns:
            {
                "rotation_deg": int (0, 90, 180, 270),
                "crop_box_normalized": [ymin, xmin, ymax, xmax] (0.0 to 1.0),
                "scale": str (e.g. "1:50"),
                "sheet_size": str (e.g. "A2"),
                "rooms": [{"name": "LIVING ROOM", "center_normalized": [y, x]}],
                "has_mep_overlay": bool
            }
        """
        if not self.is_available():
            return self._default_fallback()

        h, w = image_bgr.shape[:2]
        max_dim = max(h, w)
        if max_dim > 1600:
            scale = 1600.0 / max_dim
            proc_img = cv2.resize(image_bgr, (int(w * scale), int(h * scale)))
        else:
            proc_img = image_bgr

        _, buf = cv2.imencode(".jpg", proc_img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        img_bytes = buf.tobytes()

        # 1. Try official google-genai SDK
        if self.gemini_api_key:
            try:
                res = self._call_google_genai(img_bytes)
                if res:
                    return res
            except Exception as e:
                print(f"[AIAnalyzer] google-genai call failed: {e}")

        # 2. Fallback to OpenAI
        if self.openai_api_key:
            try:
                res = self._call_openai(img_bytes)
                if res:
                    return res
            except Exception as e:
                print(f"[AIAnalyzer] OpenAI call failed: {e}")

        return self._default_fallback()

    def _call_google_genai(self, img_bytes: bytes) -> Optional[Dict[str, Any]]:
        """Calls latest official Google GenAI SDK (google-genai)."""
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.gemini_api_key)
        prompt = self._build_prompt()

        image_part = types.Part.from_bytes(
            data=img_bytes,
            mime_type="image/jpeg",
        )

        for model_name in ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash"]:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[prompt, image_part],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                    ),
                )
                text = response.text
                return self._parse_json_response(text)
            except Exception as ex:
                continue

        return None

    def _call_openai(self, img_bytes: bytes) -> Optional[Dict[str, Any]]:
        """Calls OpenAI GPT-4o Vision API."""
        from openai import OpenAI
        client = OpenAI(api_key=self.openai_api_key)

        b64_img = base64.b64encode(img_bytes).decode("utf-8")
        prompt = self._build_prompt()

        response = client.chat.completions.create(
            model="gpt-4o",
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
            max_tokens=1000,
        )

        text = response.choices[0].message.content
        return self._parse_json_response(text)

    def _build_prompt(self) -> str:
        return """You are an expert architectural blueprint and CAD drawing analyzer.
Analyze the attached scanned architectural drawing image and extract the following structural and metadata details in valid JSON:

1. "rotation_deg": Detect if the drawing/floor plan needs rotation to be upright (0, 90, 180, or 270 degrees clockwise) so text reads normally and exterior walls align horizontally/vertically.
2. "crop_box_normalized": The normalized bounding box [ymin, xmin, ymax, xmax] (values 0.0 to 1.0) of the main house floor plan layout (excluding the title block, connection schedule tables, and outer sheet borders).
3. "scale": The drawing scale text if visible (e.g. "1:50", "1:100", "1/4\"=1'").
4. "sheet_size": The sheet format if visible (e.g. "A2 594x420", "A3").
5. "unit": Target measurement unit (e.g. "m" or "mm").
6. "rooms": A list of all identified rooms with their names and approximate normalized center coordinates [y, x] (values 0.0 to 1.0). e.g.:
   [
     {"name": "KÖK/VARDAGSRUM", "center_normalized": [0.35, 0.65]},
     {"name": "SOV/ARB.RUM", "center_normalized": [0.35, 0.25]},
     {"name": "ENTRÉ", "center_normalized": [0.78, 0.60]},
     {"name": "WC/D", "center_normalized": [0.68, 0.50]},
     {"name": "TM", "center_normalized": [0.75, 0.25]}
   ]
7. "has_mep_overlay": Boolean true if there are plumbing, electrical, or ventilation lines overlaid on top of the walls.

Respond ONLY with valid JSON."""

    def _parse_json_response(self, text: str) -> Optional[Dict[str, Any]]:
        try:
            clean = re.sub(r"^```json\s*", "", text.strip())
            clean = re.sub(r"\s*```$", "", clean)
            data = json.loads(clean)
            return data
        except Exception:
            return None

    def _default_fallback(self) -> Dict[str, Any]:
        return {
            "rotation_deg": 0,
            "crop_box_normalized": [0.0, 0.0, 1.0, 1.0],
            "scale": "1:50",
            "sheet_size": "A2",
            "unit": "m",
            "rooms": [],
            "has_mep_overlay": False,
        }
