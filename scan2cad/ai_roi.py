"""AI region proposals: ask a vision model where to look, not what the geometry is.

The division of labour matters, and the repository already contains the other version of this
idea. `ai_precision_reconstructor.py` asks a model for the full parametric layout -- exact wall
coordinates, room polygons -- and is not on the call path. Models are poor at pixel-accurate
coordinates; they are good at "there is a door swing symbol about here".

So this module returns attention, not geometry:

  - which part of the sheet is the floor plan, as opposed to title block, legend or schedule
  - approximate boxes around door, window and stair symbols

The exact hinge, radius and sweep still come from RANSAC arc fitting in `detection.py`, run
inside the proposed region. That inverts the precision/recall bind of a global scan: thresholds
that must serve a whole sheet have to be conservative, while inside a small box already believed
to hold a door they can be permissive, so recall and precision improve together.

Responses are cached on disk by image hash. A benchmark run must stay reproducible, and one
call per drawing forever is the difference between a usable tool and a slow, drifting one.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from scan2cad.ai_analyzer import _load_env

_load_env()

DEFAULT_CACHE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".roi_cache"))

SYMBOL_TYPES = ("door", "window", "stair", "fixture")

PROMPT = """You are analysing a scanned architectural floor plan.

Return STRICT JSON, no prose, with normalized coordinates in [0,1] as [ymin, xmin, ymax, xmax]:

{
  "plan_region": [ymin, xmin, ymax, xmax],
  "excluded_regions": [{"kind": "title_block"|"legend"|"schedule"|"north_arrow"|"scale_bar",
                        "box": [ymin, xmin, ymax, xmax]}],
  "symbols": [{"type": "door"|"window"|"stair"|"fixture",
               "box": [ymin, xmin, ymax, xmax]}]
}

Definitions:
- plan_region: the smallest box containing ONLY the building floor plan itself.
- excluded_regions: drawing furniture that is not building geometry.
- symbols: one box per symbol instance. A door is a quarter-circle swing arc with its leaf. A
  window is a gap in a wall crossed by thin parallel glazing lines. Box a door so it contains
  the whole arc AND its hinge. Be generous with box size; approximate boxes are fine and
  expected. Prefer listing a doubtful symbol over omitting it.

Report every door and window you can see, even if there are many."""


@dataclass
class RegionProposals:
    """Attention hints for one drawing, in normalized [0,1] coordinates."""

    plan_region: Optional[Tuple[float, float, float, float]] = None
    excluded_regions: List[Dict[str, Any]] = field(default_factory=list)
    symbols: List[Dict[str, Any]] = field(default_factory=list)
    source: str = "none"

    def is_empty(self) -> bool:
        return self.plan_region is None and not self.symbols

    def symbols_of(self, kind: str) -> List[Dict[str, Any]]:
        return [s for s in self.symbols if s.get("type") == kind]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "plan_region": list(self.plan_region) if self.plan_region else None,
            "excluded_regions": self.excluded_regions,
            "symbols": self.symbols,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RegionProposals":
        box = data.get("plan_region")
        return cls(
            plan_region=tuple(box) if box and len(box) == 4 else None,
            excluded_regions=data.get("excluded_regions", []) or [],
            symbols=data.get("symbols", []) or [],
            source=data.get("source", "cache"),
        )


def boxes_to_pixels(
    boxes: List[Tuple[float, float, float, float]],
    shape: Tuple[int, int],
    pad_frac: float = 0.25,
) -> List[Tuple[int, int, int, int]]:
    """Converts normalized [ymin,xmin,ymax,xmax] boxes to padded pixel (x0, y0, x1, y1).

    Padding is deliberate: a model's box is approximate, and the geometric fit inside it needs
    the whole arc. Coordinates from the model are a hint, never the answer.
    """
    h, w = shape[:2]
    out = []
    for box in boxes:
        if box is None or len(box) != 4:
            continue
        ymin, xmin, ymax, xmax = [float(v) for v in box]
        if ymax < ymin:
            ymin, ymax = ymax, ymin
        if xmax < xmin:
            xmin, xmax = xmax, xmin

        pad_y = (ymax - ymin) * pad_frac
        pad_x = (xmax - xmin) * pad_frac
        # Round rather than truncate: 0.65 * 200 lands on 129.99999 in binary floating point,
        # and int() would quietly shave a pixel off every padded region.
        y0 = int(max(0, round((ymin - pad_y) * h)))
        y1 = int(min(h, round((ymax + pad_y) * h)))
        x0 = int(max(0, round((xmin - pad_x) * w)))
        x1 = int(min(w, round((xmax + pad_x) * w)))
        if y1 > y0 and x1 > x0:
            out.append((x0, y0, x1, y1))
    return out


def transform_boxes(
    boxes_px: List[Tuple[int, int, int, int]],
    matrix: Optional[np.ndarray],
    out_shape: Tuple[int, int],
) -> List[Tuple[int, int, int, int]]:
    """Maps pixel boxes through an affine (the deskew) into the frame fitting happens in.

    Without this the regions describe the image as loaded, while the walls are vectorized in the
    deskewed frame, and every region silently points at the wrong part of the drawing.
    """
    if matrix is None:
        return boxes_px

    h, w = out_shape[:2]
    result = []
    for x0, y0, x1, y1 in boxes_px:
        corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
        ones = np.ones((4, 1))
        mapped = (np.hstack([corners, ones]) @ np.asarray(matrix, dtype=np.float64).T)
        nx0 = int(max(0, np.floor(mapped[:, 0].min())))
        nx1 = int(min(w, np.ceil(mapped[:, 0].max())))
        ny0 = int(max(0, np.floor(mapped[:, 1].min())))
        ny1 = int(min(h, np.ceil(mapped[:, 1].max())))
        if nx1 > nx0 and ny1 > ny0:
            result.append((nx0, ny0, nx1, ny1))
    return result


def build_content_mask(
    shape: Tuple[int, int],
    plan_region_px: Optional[Tuple[int, int, int, int]] = None,
    excluded_px: Optional[List[Tuple[int, int, int, int]]] = None,
) -> np.ndarray:
    """Builds a mask of the drawing worth vectorizing: inside the plan, outside the furniture.

    Title blocks, schedules, legends and scale bars are dense orthogonal linework, which is
    exactly what a wall vectorizer is built to find. On one sheet the plan occupies 35% of the
    page, so most of what was being turned into walls was never architecture at all.
    """
    h, w = shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    if plan_region_px:
        x0, y0, x1, y1 = plan_region_px
        mask[max(0, y0):min(h, y1), max(0, x0):min(w, x1)] = 255
    else:
        mask[:] = 255

    for x0, y0, x1, y1 in (excluded_px or []):
        mask[max(0, y0):min(h, y1), max(0, x0):min(w, x1)] = 0

    return mask


def apply_content_mask(
    geometry_mask: np.ndarray,
    binary_mask: np.ndarray,
    content_mask: np.ndarray,
    min_retained_frac: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Restricts the masks used for wall extraction, refusing to apply a destructive crop.

    The guard is not optional. Losing the drawing before vectorization is the single most
    damaging failure this pipeline has had, and a confidently wrong region box would do exactly
    that -- silently, and with a plausible-looking score attached.
    """
    before = int((geometry_mask > 0).sum())
    if before == 0:
        return geometry_mask, binary_mask, {"applied": False, "reason": "empty geometry"}

    masked_geometry = cv2.bitwise_and(geometry_mask, content_mask)
    retained = int((masked_geometry > 0).sum())
    fraction = retained / before

    if fraction < min_retained_frac:
        return geometry_mask, binary_mask, {
            "applied": False,
            "reason": f"would discard {100 * (1 - fraction):.1f}% of geometry",
            "retained_fraction": round(fraction, 4),
        }

    masked_binary = cv2.bitwise_and(binary_mask, content_mask)
    return masked_geometry, masked_binary, {
        "applied": True,
        "retained_fraction": round(fraction, 4),
        "discarded_geometry_px": before - retained,
    }


class AIRegionProposer:
    """Proposes regions of interest for one drawing, with on-disk caching."""

    def __init__(
        self,
        gemini_api_key: Optional[str] = None,
        openai_api_key: Optional[str] = None,
        cache_dir: str = DEFAULT_CACHE_DIR,
        max_dim: int = 1600,
    ):
        # `None` means "look in the environment"; an explicit "" means "no key", which is how
        # a caller disables a provider. Treating both as falsy would ignore that intent.
        self.gemini_api_key = os.environ.get("GEMINI_API_KEY") if gemini_api_key is None else gemini_api_key
        self.openai_api_key = os.environ.get("OPENAI_API_KEY") if openai_api_key is None else openai_api_key
        self.cache_dir = cache_dir
        self.max_dim = max_dim

    def is_available(self) -> bool:
        return bool(self.gemini_api_key or self.openai_api_key)

    # -- caching ---------------------------------------------------------------

    @staticmethod
    def image_key(image_bgr: np.ndarray) -> str:
        return hashlib.sha256(np.ascontiguousarray(image_bgr).tobytes()).hexdigest()[:32]

    def _cache_path(self, key: str) -> str:
        return os.path.join(self.cache_dir, f"{key}.json")

    def load_cached(self, key: str) -> Optional[RegionProposals]:
        path = self._cache_path(key)
        if not os.path.exists(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return RegionProposals.from_dict(json.load(fh))
        except Exception:
            return None

    def store(self, key: str, proposals: RegionProposals) -> None:
        try:
            os.makedirs(self.cache_dir, exist_ok=True)
            with open(self._cache_path(key), "w", encoding="utf-8") as fh:
                json.dump(proposals.to_dict(), fh, indent=2)
        except OSError:
            pass  # a cache that cannot be written is not a reason to fail a conversion

    # -- proposal --------------------------------------------------------------

    def propose(self, image_bgr: np.ndarray, use_cache: bool = True) -> RegionProposals:
        """Returns regions of interest, from cache when available.

        Never raises: with no key, no network, or an unparseable answer the result is empty and
        the caller falls back to the global geometric scan.
        """
        key = self.image_key(image_bgr)
        if use_cache:
            cached = self.load_cached(key)
            if cached is not None:
                return cached

        if not self.is_available():
            return RegionProposals(source="unavailable")

        img_bytes = self._encode(image_bgr)
        raw = None
        for attempt in (self._call_gemini, self._call_openai):
            try:
                raw = attempt(img_bytes)
                if raw:
                    break
            except Exception as e:
                print(f"[AIRegionProposer] {attempt.__name__} notice: {e}")

        if not raw:
            return RegionProposals(source="failed")

        proposals = self._parse(raw)
        if use_cache and not proposals.is_empty():
            self.store(key, proposals)
        return proposals

    def _encode(self, image_bgr: np.ndarray) -> bytes:
        h, w = image_bgr.shape[:2]
        if max(h, w) > self.max_dim:
            scale = self.max_dim / max(h, w)
            image_bgr = cv2.resize(image_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise RuntimeError("could not encode image")
        return buf.tobytes()

    def _call_gemini(self, img_bytes: bytes, prompt: Optional[str] = None) -> Optional[str]:
        if not self.gemini_api_key:
            return None
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.gemini_api_key)
        for model_name in ["gemini-3.7-flash", "gemini-3.1-pro-preview", "gemini-2.5-pro"]:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[
                        types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
                        prompt or PROMPT,
                    ],
                )
                if response and response.text:
                    return response.text
            except Exception:
                continue
        return None

    def _call_openai(self, img_bytes: bytes, prompt: Optional[str] = None) -> Optional[str]:
        if not self.openai_api_key:
            return None
        from openai import OpenAI

        client = OpenAI(api_key=self.openai_api_key)
        b64 = base64.b64encode(img_bytes).decode()
        for model_name in ["gpt-5.6-sol", "gpt-5.6-terra", "gpt-4o"]:
            try:
                response = client.chat.completions.create(
                    model=model_name,
                    messages=[{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt or PROMPT},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        ],
                    }],
                )
                text = response.choices[0].message.content
                if text:
                    return text
            except Exception:
                continue
        return None

    @staticmethod
    def _parse(text: str) -> RegionProposals:
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            return RegionProposals(source="unparseable")
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return RegionProposals(source="unparseable")

        def clean_box(box: Any) -> Optional[Tuple[float, float, float, float]]:
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                return None
            try:
                vals = [float(v) for v in box]
            except (TypeError, ValueError):
                return None
            if any(not np.isfinite(v) for v in vals):
                return None
            # Tolerate a model that answered in percent or in pixels of the resized image.
            if max(vals) > 1.5:
                scale = 100.0 if max(vals) <= 100.0 else max(vals)
                vals = [v / scale for v in vals]
            return tuple(min(1.0, max(0.0, v)) for v in vals)

        symbols = []
        for item in data.get("symbols", []) or []:
            if not isinstance(item, dict):
                continue
            box = clean_box(item.get("box"))
            kind = str(item.get("type", "")).lower()
            if box and kind in SYMBOL_TYPES:
                symbols.append({"type": kind, "box": list(box)})

        excluded = []
        for item in data.get("excluded_regions", []) or []:
            if not isinstance(item, dict):
                continue
            box = clean_box(item.get("box"))
            if box:
                excluded.append({"kind": str(item.get("kind", "unknown")), "box": list(box)})

        return RegionProposals(
            plan_region=clean_box(data.get("plan_region")),
            excluded_regions=excluded,
            symbols=symbols,
            source="model",
        )
