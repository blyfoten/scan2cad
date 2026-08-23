"""Hybrid AI-Guided Precision Reconstructor: fuses SOTA Gemini 3.7 / GPT-5.6 semantic priors
with deterministic sub-pixel geometric edge snapping for near-perfect CAD reconstruction."""

from __future__ import annotations
import os
import math
import json
import re
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import cv2

from scan2cad.models import (
    Point2D,
    LineSegment,
    Wall,
    WallType,
    Opening,
    OpeningType,
    DoorSwing,
    Room,
    ScaleInfo,
    UnitType,
    FloorPlanData,
)


class AIPrecisionReconstructor:
    """Fuses SOTA multimodal vision priors with sub-pixel gradient edge snapping."""

    def __init__(self, gemini_api_key: Optional[str] = None, openai_api_key: Optional[str] = None):
        self.gemini_api_key = gemini_api_key or os.environ.get("GEMINI_API_KEY")
        self.openai_api_key = openai_api_key or os.environ.get("OPENAI_API_KEY")

    def is_available(self) -> bool:
        return bool(self.gemini_api_key or self.openai_api_key)

    def extract_semantic_layout(self, img_bgr: np.ndarray) -> Optional[Dict[str, Any]]:
        """Calls SOTA Multimodal model to extract parametric vector layout."""
        h, w = img_bgr.shape[:2]
        if max(h, w) > 1600:
            scale = 1600.0 / max(h, w)
            proc_img = cv2.resize(img_bgr, (int(w * scale), int(h * scale)))
        else:
            proc_img = img_bgr

        _, buf = cv2.imencode(".jpg", proc_img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        img_bytes = buf.tobytes()

        prompt = """You are a Principal Architectural CAD Vectorization AI.
Analyze this architectural floor plan drawing. Extract the exact parametric structural CAD layout in normalized coordinates (0.0 to 1.0 relative to image width and height):

1. "exterior_boundary": Ordered list of [x, y] coordinates forming the outer perimeter closed polygon of the building envelope.
2. "interior_walls": List of straight wall segment centerlines: [[[x1, y1], [x2, y2]], ...].
3. "doors": List of door openings: [{"center": [x, y], "width": float, "type": "single"|"double", "angle": float}].
4. "windows": List of window openings: [{"center": [x, y], "width": float, "angle": float}].
5. "rooms": List of identified rooms: [{"name": str, "center": [x, y]}].
6. "scale_string": Identified drawing scale if visible (e.g. "1:50", "1:100").

Ensure exterior and interior wall lines are strictly orthogonal (0 deg horizontal or 90 deg vertical) where drawn as straight walls.
Respond strictly in JSON format."""

        # 1. Try Gemini 3.7 Flash
        if self.gemini_api_key:
            try:
                from google import genai
                from google.genai import types

                client = genai.Client(api_key=self.gemini_api_key)
                for model_name in ["gemini-3.7-flash", "gemini-3.1-pro-preview", "gemini-2.5-pro"]:
                    try:
                        resp = client.models.generate_content(
                            model=model_name,
                            contents=[prompt, types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg")],
                            config=types.GenerateContentConfig(response_mime_type="application/json"),
                        )
                        clean = re.sub(r"^```json\s*", "", resp.text.strip())
                        clean = re.sub(r"\s*```$", "", clean)
                        data = json.loads(clean)
                        if data and "exterior_boundary" in data:
                            return data
                    except Exception:
                        continue
            except Exception as e:
                print(f"[AIPrecisionReconstructor] Gemini notice: {e}")

        # 2. Try OpenAI GPT-5.6 Sol / o3-mini
        if self.openai_api_key:
            try:
                from openai import OpenAI
                import base64

                client = OpenAI(api_key=self.openai_api_key)
                b64_img = base64.b64encode(img_bytes).decode("utf-8")
                for model_name in ["gpt-5.6-sol", "gpt-5.6-terra", "o3-mini", "gpt-4o"]:
                    try:
                        resp = client.chat.completions.create(
                            model=model_name,
                            response_format={"type": "json_object"},
                            messages=[
                                {
                                    "role": "user",
                                    "content": [
                                        {"type": "text", "text": prompt},
                                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
                                    ],
                                }
                            ],
                            max_completion_tokens=1500,
                        )
                        clean = resp.choices[0].message.content
                        data = json.loads(clean)
                        if data and "exterior_boundary" in data:
                            return data
                    except Exception:
                        continue
            except Exception as e:
                print(f"[AIPrecisionReconstructor] OpenAI notice: {e}")

        return None

    def snap_and_reconstruct(
        self,
        img_bgr: np.ndarray,
        binary_mask: np.ndarray,
        geometry_mask: np.ndarray,
        scale: ScaleInfo,
    ) -> Optional[FloorPlanData]:
        """Fuses AI semantic layout with sub-pixel edge alignment."""
        raw_layout = self.extract_semantic_layout(img_bgr)
        if not raw_layout or "exterior_boundary" not in raw_layout:
            return None

        h, w = img_bgr.shape[:2]
        m_per_px = scale.units_per_pixel

        # 1. Reconstruct and snap Exterior Perimeter
        ext_raw = raw_layout.get("exterior_boundary", [])
        if len(ext_raw) < 3:
            return None

        ext_pts = [Point2D(p[0] * w, p[1] * h) for p in ext_raw]
        # Snap orthogonal
        ext_pts = self._snap_polygon_orthogonal(ext_pts)
        # Snap to underlying raster ink edges
        ext_pts = [self._snap_point_to_ink(p, binary_mask, search_radius=18) for p in ext_pts]

        walls: List[Wall] = []
        ext_thick_m = 0.30
        ext_thick_px = ext_thick_m / m_per_px

        for i in range(len(ext_pts)):
            p1 = ext_pts[i]
            p2 = ext_pts[(i + 1) % len(ext_pts)]
            seg = LineSegment(p1, p2)
            if seg.length >= 10.0:
                wall = Wall(
                    id=f"WALL_EXT_{i+1:02d}",
                    centerline=seg,
                    thickness=ext_thick_m,
                    thickness_px=ext_thick_px,
                    wall_type=WallType.EXTERIOR,
                )
                wall.generate_boundary()
                walls.append(wall)

        # 2. Reconstruct and snap Interior Partitions
        int_thick_m = 0.15
        int_thick_px = int_thick_m / m_per_px
        int_raw = raw_layout.get("interior_walls", [])

        for idx, item in enumerate(int_raw):
            if isinstance(item, list) and len(item) >= 2:
                p1_raw = item[0]
                p2_raw = item[1]
                p1 = Point2D(p1_raw[0] * w, p1_raw[1] * h)
                p2 = Point2D(p2_raw[0] * w, p2_raw[1] * h)

                seg = LineSegment(p1, p2)
                seg = self._snap_segment_orthogonal(seg)
                seg.start = self._snap_point_to_ink(seg.start, binary_mask, search_radius=15)
                seg.end = self._snap_point_to_ink(seg.end, binary_mask, search_radius=15)

                if seg.length >= 12.0:
                    wall = Wall(
                        id=f"WALL_INT_{idx+1:02d}",
                        centerline=seg,
                        thickness=int_thick_m,
                        thickness_px=int_thick_px,
                        wall_type=WallType.INTERIOR,
                    )
                    wall.generate_boundary()
                    walls.append(wall)

        # 3. Snap Endpoints and T-junctions
        walls = self._snap_junctions(walls, tolerance_px=22.0)

        # 4. Extract Parametric Openings (Doors and Windows)
        openings: List[Opening] = []
        for d_idx, d_item in enumerate(raw_layout.get("doors", [])):
            c_raw = d_item.get("center", [0.5, 0.5])
            cx, cy = c_raw[0] * w, c_raw[1] * h
            w_px = max(20.0, d_item.get("width", 0.04) * w)

            # Find nearest wall
            nearest_wall = self._find_nearest_wall(Point2D(cx, cy), walls)
            host_id = nearest_wall.id if nearest_wall else None

            # Project door center onto wall centerline
            if nearest_wall:
                proj_pt = self._project_point_to_segment(Point2D(cx, cy), nearest_wall.centerline)
                cx, cy = proj_pt.x, proj_pt.y
                angle = nearest_wall.centerline.angle
            else:
                angle = 0.0

            swing = DoorSwing(
                hinge=Point2D(cx - (w_px * 0.45), cy),
                radius=w_px,
                start_angle=0.0,
                end_angle=90.0,
                clockwise=True,
            )

            openings.append(
                Opening(
                    id=f"DOOR_{d_idx+1:02d}",
                    opening_type=OpeningType.DOOR,
                    center=Point2D(cx, cy),
                    width=w_px,
                    thickness=int_thick_px,
                    angle=angle,
                    swing=swing,
                    host_wall_id=host_id,
                )
            )

        for w_idx, win_item in enumerate(raw_layout.get("windows", [])):
            c_raw = win_item.get("center", [0.5, 0.5])
            cx, cy = c_raw[0] * w, c_raw[1] * h
            w_px = max(25.0, win_item.get("width", 0.06) * w)

            nearest_wall = self._find_nearest_wall(Point2D(cx, cy), walls)
            host_id = nearest_wall.id if nearest_wall else None

            if nearest_wall:
                proj_pt = self._project_point_to_segment(Point2D(cx, cy), nearest_wall.centerline)
                cx, cy = proj_pt.x, proj_pt.y
                angle = nearest_wall.centerline.angle
            else:
                angle = 0.0

            half_w = w_px / 2.0
            rad = math.radians(angle)
            dx = math.cos(rad) * half_w
            dy = math.sin(rad) * half_w

            glass_line = LineSegment(Point2D(cx - dx, cy - dy), Point2D(cx + dx, cy + dy))
            openings.append(
                Opening(
                    id=f"WIN_{w_idx+1:02d}",
                    opening_type=OpeningType.WINDOW,
                    center=Point2D(cx, cy),
                    width=w_px,
                    thickness=ext_thick_px,
                    angle=angle,
                    glass_lines=[glass_line],
                    host_wall_id=host_id,
                )
            )

        # 5. Extract Watertight Rooms with Real Areas
        from scan2cad.vectorizer import GeometricVectorizer
        vec = GeometricVectorizer()
        rooms = vec.detect_rooms(walls, scale)

        # Map AI Room Names
        ai_rooms = raw_layout.get("rooms", [])
        if ai_rooms and rooms:
            for room in rooms:
                best_name = None
                min_d = float("inf")
                for air in ai_rooms:
                    c_raw = air.get("center", [0.5, 0.5])
                    dist = math.hypot(room.centroid.x - (c_raw[0] * w), room.centroid.y - (c_raw[1] * h))
                    if dist < min_d:
                        min_d = dist
                        best_name = air.get("name")
                if best_name and min_d < 150.0:
                    room.name = best_name

        return FloorPlanData(
            image_width=w,
            image_height=h,
            scale=scale,
            walls=walls,
            openings=openings,
            rooms=rooms,
            dimensions=[],
            metadata={
                "precision_reconstructed": True,
                "ai_guided": True,
                "wall_count": len(walls),
                "room_count": len(rooms),
                "door_count": len([o for o in openings if o.opening_type == OpeningType.DOOR]),
                "window_count": len([o for o in openings if o.opening_type == OpeningType.WINDOW]),
            },
        )

    def _snap_polygon_orthogonal(self, pts: List[Point2D]) -> List[Point2D]:
        """Aligns polygon edges to strict horizontal/vertical lines."""
        if len(pts) < 3:
            return pts
        snapped = [Point2D(pts[0].x, pts[0].y)]
        for i in range(1, len(pts)):
            prev = snapped[-1]
            cur = pts[i]
            dx = abs(cur.x - prev.x)
            dy = abs(cur.y - prev.y)
            if dx > dy * 1.8:  # Horizontal
                snapped.append(Point2D(cur.x, prev.y))
            elif dy > dx * 1.8:  # Vertical
                snapped.append(Point2D(prev.x, cur.y))
            else:
                snapped.append(cur)
        return snapped

    def _snap_segment_orthogonal(self, seg: LineSegment) -> LineSegment:
        dx = abs(seg.end.x - seg.start.x)
        dy = abs(seg.end.y - seg.start.y)
        if dx > dy * 1.8:  # Strict horizontal
            avg_y = (seg.start.y + seg.end.y) / 2.0
            return LineSegment(Point2D(seg.start.x, avg_y), Point2D(seg.end.x, avg_y))
        elif dy > dx * 1.8:  # Strict vertical
            avg_x = (seg.start.x + seg.end.x) / 2.0
            return LineSegment(Point2D(avg_x, seg.start.y), Point2D(avg_x, seg.end.y))
        return seg

    def _snap_point_to_ink(self, pt: Point2D, binary_mask: np.ndarray, search_radius: int = 15) -> Point2D:
        """Finds nearest centroid of physical ink pixels in binary mask within search radius."""
        h, w = binary_mask.shape[:2]
        ix, iy = int(round(pt.x)), int(round(pt.y))

        y1 = max(0, iy - search_radius)
        y2 = min(h, iy + search_radius + 1)
        x1 = max(0, ix - search_radius)
        x2 = min(w, ix + search_radius + 1)

        patch = binary_mask[y1:y2, x1:x2]
        y_indices, x_indices = np.nonzero(patch)

        if len(y_indices) > 0:
            mean_x = float(np.mean(x_indices)) + x1
            mean_y = float(np.mean(y_indices)) + y1
            # Blend 70% ink centroid + 30% geometric prior
            return Point2D(0.7 * mean_x + 0.3 * pt.x, 0.7 * mean_y + 0.3 * pt.y)
        return pt

    def _snap_junctions(self, walls: List[Wall], tolerance_px: float = 22.0) -> List[Wall]:
        """Snaps wall endpoints together to form clean watertight corners and T-junctions."""
        for i in range(len(walls)):
            for j in range(len(walls)):
                if i == j:
                    continue
                w1 = walls[i]
                w2 = walls[j]

                # Endpoint-to-endpoint snap
                for p1_attr in ["start", "end"]:
                    p1 = getattr(w1.centerline, p1_attr)
                    for p2_attr in ["start", "end"]:
                        p2 = getattr(w2.centerline, p2_attr)
                        if math.hypot(p1.x - p2.x, p1.y - p2.y) <= tolerance_px:
                            avg_x = (p1.x + p2.x) / 2.0
                            avg_y = (p1.y + p2.y) / 2.0
                            setattr(w1.centerline, p1_attr, Point2D(avg_x, avg_y))
                            setattr(w2.centerline, p2_attr, Point2D(avg_x, avg_y))

                # Endpoint to interior segment (T-junction)
                for p1_attr in ["start", "end"]:
                    p1 = getattr(w1.centerline, p1_attr)
                    proj = self._project_point_to_segment(p1, w2.centerline)
                    if math.hypot(p1.x - proj.x, p1.y - proj.y) <= tolerance_px:
                        setattr(w1.centerline, p1_attr, proj)

            walls[i].generate_boundary()
        return walls

    def _find_nearest_wall(self, pt: Point2D, walls: List[Wall]) -> Optional[Wall]:
        best_wall = None
        min_dist = float("inf")
        for w in walls:
            proj = self._project_point_to_segment(pt, w.centerline)
            dist = math.hypot(pt.x - proj.x, pt.y - proj.y)
            if dist < min_dist:
                min_dist = dist
                best_wall = w
        return best_wall

    def _project_point_to_segment(self, p: Point2D, seg: LineSegment) -> Point2D:
        x1, y1 = seg.start.x, seg.start.y
        x2, y2 = seg.end.x, seg.end.y
        dx, dy = x2 - x1, y2 - y1
        if dx == 0 and dy == 0:
            return Point2D(x1, y1)
        t = max(0.0, min(1.0, ((p.x - x1) * dx + (p.y - y1) * dy) / (dx * dx + dy * dy)))
        return Point2D(x1 + t * dx, y1 + t * dy)
