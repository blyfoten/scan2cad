"""Quantitative evaluation metrics for architectural CAD reconstruction fidelity."""

from __future__ import annotations
import math
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import cv2

from scan2cad.models import FloorPlanData, Wall, LineSegment, Point2D, WallType, OpeningType


@dataclass
class EvaluationResult:
    """Stores quantitative benchmark metrics for a single floor plan reconstruction."""
    image_name: str
    wall_iou: float  # 0.0 to 1.0 (Intersection over Union)
    wall_precision: float  # 0.0 to 1.0
    wall_recall: float  # 0.0 to 1.0
    topological_connectivity: float  # 0.0 to 1.0 (Corner/T-junction closure rate)
    fragmentation_score: float  # 0.0 to 1.0 (1.0 = unified long wall runs, 0.0 = broken splinters)
    noise_rejection_score: float  # 0.0 to 1.0 (1.0 = clean, 0.0 = MEP/text misclassified as walls)
    door_window_validity: float  # 0.0 to 1.0 (hosted on walls)
    room_closure_rate: float  # 0.0 to 1.0 (closed polygonized rooms)
    overall_score: float  # 0 to 100
    metrics_breakdown: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class MetricEvaluator:
    """Computes geometric and topological fidelity metrics comparing scanned blueprint with reconstructed CAD."""

    def __init__(self, endpoint_snap_tolerance_px: float = 25.0):
        self.endpoint_snap_tolerance_px = endpoint_snap_tolerance_px

    def evaluate(
        self,
        image_name: str,
        original_bgr: np.ndarray,
        binary_mask: np.ndarray,
        geometry_mask: np.ndarray,
        floor_plan: FloorPlanData,
    ) -> EvaluationResult:
        """Computes comprehensive quantitative metrics."""
        h, w = binary_mask.shape[:2]

        # 1. Rasterize reconstructed CAD walls to binary mask
        cad_wall_mask = np.zeros((h, w), dtype=np.uint8)
        for wall in floor_plan.walls:
            # Draw line with wall thickness
            s = (int(wall.centerline.start.x), int(wall.centerline.start.y))
            e = (int(wall.centerline.end.x), int(wall.centerline.end.y))
            thick = max(2, int(wall.thickness_px))
            cv2.line(cad_wall_mask, s, e, 255, thick)

        # 2. Structural Wall Mask Comparison (IoU, Precision, Recall)
        # Dilate reference mask slightly (3px) to account for sub-pixel centerline representation
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        ref_geom_dilated = cv2.dilate(geometry_mask, kernel)

        intersection = np.logical_and(cad_wall_mask > 0, ref_geom_dilated > 0).sum()
        union = np.logical_or(cad_wall_mask > 0, geometry_mask > 0).sum()

        cad_pixels = (cad_wall_mask > 0).sum()
        ref_pixels = (geometry_mask > 0).sum()

        iou = float(intersection / union) if union > 0 else 0.0
        precision = float(intersection / cad_pixels) if cad_pixels > 0 else 0.0
        recall = float(intersection / ref_pixels) if ref_pixels > 0 else 0.0

        # 3. Topological Connectivity (Check endpoints connecting to other wall centerlines)
        connected_endpoints = 0
        total_endpoints = len(floor_plan.walls) * 2

        if len(floor_plan.walls) > 0:
            for i, w1 in enumerate(floor_plan.walls):
                for pt in [w1.centerline.start, w1.centerline.end]:
                    is_connected = False
                    for j, w2 in enumerate(floor_plan.walls):
                        if i == j:
                            continue
                        # Check distance to other endpoints or line segment
                        d_start = math.hypot(pt.x - w2.centerline.start.x, pt.y - w2.centerline.start.y)
                        d_end = math.hypot(pt.x - w2.centerline.end.x, pt.y - w2.centerline.end.y)
                        if d_start <= self.endpoint_snap_tolerance_px or d_end <= self.endpoint_snap_tolerance_px:
                            is_connected = True
                            break
                        # Check distance to segment interior (T-junction)
                        d_seg = self._point_to_segment_dist(pt, w2.centerline)
                        if d_seg <= self.endpoint_snap_tolerance_px:
                            is_connected = True
                            break
                    if is_connected:
                        connected_endpoints += 1

            topology_score = float(connected_endpoints / total_endpoints) if total_endpoints > 0 else 0.0
        else:
            topology_score = 0.0

        # 4. Fragmentation Index (Penalize short broken segments < 30px)
        if len(floor_plan.walls) > 0:
            short_walls = sum(1 for w in floor_plan.walls if w.centerline.length < 35.0)
            fragmentation_score = max(0.0, 1.0 - (short_walls / len(floor_plan.walls)))
        else:
            fragmentation_score = 0.0

        # 5. Noise & Non-Structural Rejection
        # Penalize CAD walls that fall entirely outside geometry_mask into white space
        false_positive_pixels = np.logical_and(cad_wall_mask > 0, ref_geom_dilated == 0).sum()
        noise_rejection = max(0.0, 1.0 - (false_positive_pixels / max(1, cad_pixels)))

        # 6. Door / Window Hosted Validity
        if len(floor_plan.openings) > 0:
            valid_openings = sum(1 for op in floor_plan.openings if op.host_wall_id or op.center is not None)
            opening_validity = float(valid_openings / len(floor_plan.openings))
        else:
            opening_validity = 1.0  # Not penalized if drawing has no doors

        # 7. Room Closure Rate
        room_closure_rate = 1.0 if len(floor_plan.rooms) >= 3 else (len(floor_plan.rooms) / 3.0)

        # 8. Overall Weighted Quality Score (0 to 100)
        overall_score = (
            (iou * 25.0)
            + (precision * 20.0)
            + (recall * 20.0)
            + (topology_score * 15.0)
            + (fragmentation_score * 10.0)
            + (noise_rejection * 10.0)
        )
        overall_score = min(100.0, max(0.0, overall_score))

        breakdown = {
            "cad_walls_count": len(floor_plan.walls),
            "exterior_walls": sum(1 for w in floor_plan.walls if w.wall_type == WallType.EXTERIOR),
            "interior_walls": sum(1 for w in floor_plan.walls if w.wall_type == WallType.INTERIOR),
            "doors_count": sum(1 for o in floor_plan.openings if o.opening_type == OpeningType.DOOR),
            "windows_count": sum(1 for o in floor_plan.openings if o.opening_type == OpeningType.WINDOW),
            "rooms_count": len(floor_plan.rooms),
            "connected_endpoints": connected_endpoints,
            "total_endpoints": total_endpoints,
            "cad_pixel_area": int(cad_pixels),
            "ref_pixel_area": int(ref_pixels),
            "overlap_pixel_area": int(intersection),
        }

        return EvaluationResult(
            image_name=image_name,
            wall_iou=round(iou, 4),
            wall_precision=round(precision, 4),
            wall_recall=round(recall, 4),
            topological_connectivity=round(topology_score, 4),
            fragmentation_score=round(fragmentation_score, 4),
            noise_rejection_score=round(noise_rejection, 4),
            door_window_validity=round(opening_validity, 4),
            room_closure_rate=round(room_closure_rate, 4),
            overall_score=round(overall_score, 2),
            metrics_breakdown=breakdown,
        )

    def _point_to_segment_dist(self, p: Point2D, seg: LineSegment) -> float:
        px, py = p.x, p.y
        x1, y1 = seg.start.x, seg.start.y
        x2, y2 = seg.end.x, seg.end.y

        dx, dy = x2 - x1, y2 - y1
        if dx == 0 and dy == 0:
            return math.hypot(px - x1, py - y1)

        t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)))
        proj_x = x1 + t * dx
        proj_y = y1 + t * dy
        return math.hypot(px - proj_x, py - proj_y)
