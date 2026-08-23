"""Visual discrepancy heatmap engine for CAD reconstruction error diagnosis."""

from __future__ import annotations
import os
from typing import Dict, Any, Optional, Tuple
import numpy as np
import cv2

from scan2cad.models import FloorPlanData, WallType, OpeningType
from scan2cad.self_improvement.metrics import EvaluationResult


class VisualDiffEngine:
    """Renders diagnostic error heatmaps and 3-panel comparison sheets for visual inspection."""

    def __init__(self):
        pass

    def create_discrepancy_heatmap(
        self,
        original_bgr: np.ndarray,
        geometry_mask: np.ndarray,
        floor_plan: FloorPlanData,
    ) -> np.ndarray:
        """Generates a color-coded discrepancy heatmap:
        - Green: Correctly detected CAD walls (True Positives)
        - Red: Missing structural walls in drawing (False Negatives)
        - Cyan / Blue: Erroneously detected CAD lines / false alarms (False Positives)
        - Yellow: Door swings & windows
        """
        h, w = original_bgr.shape[:2]

        # 1. Rasterize CAD walls
        cad_wall_mask = np.zeros((h, w), dtype=np.uint8)
        for wall in floor_plan.walls:
            s = (int(wall.centerline.start.x), int(wall.centerline.end.x))
            e = (int(wall.centerline.start.y), int(wall.centerline.end.y))
            thick = max(2, int(wall.thickness_px))
            cv2.line(cad_wall_mask, (int(wall.centerline.start.x), int(wall.centerline.start.y)),
                     (int(wall.centerline.end.x), int(wall.centerline.end.y)), 255, thick)

        # 2. Dark background canvas
        heatmap = np.zeros((h, w, 3), dtype=np.uint8)
        heatmap[:] = (20, 24, 30)  # Dark slate background

        # 3. Identify matches and discrepancies
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        ref_dilated = cv2.dilate(geometry_mask, kernel)

        true_positives = np.logical_and(cad_wall_mask > 0, ref_dilated > 0)
        false_negatives = np.logical_and(geometry_mask > 0, cv2.dilate(cad_wall_mask, kernel) == 0)
        false_positives = np.logical_and(cad_wall_mask > 0, ref_dilated == 0)

        # Apply colors (BGR format)
        heatmap[false_negatives] = (40, 50, 240)    # Red: Missed structural walls
        heatmap[false_positives] = (255, 180, 0)    # Cyan/Blue: False positive lines
        heatmap[true_positives] = (80, 240, 100)    # Green: Accurate CAD walls

        # 4. Draw Door Swings and Windows
        for op in floor_plan.openings:
            if op.opening_type == OpeningType.DOOR and op.swing:
                hx, hy = int(op.swing.hinge.x), int(op.swing.hinge.y)
                r = int(op.swing.radius)
                cv2.circle(heatmap, (hx, hy), 4, (0, 220, 255), -1)
                cv2.ellipse(heatmap, (hx, hy), (r, r), 0, int(op.swing.start_angle), int(op.swing.end_angle), (0, 255, 255), 2)
            elif op.opening_type == OpeningType.WINDOW:
                cx, cy = int(op.center.x), int(op.center.y)
                cv2.circle(heatmap, (cx, cy), 5, (255, 140, 0), -1)

        # 5. Add Legend Box at bottom-left
        legend_h = 75
        legend_w = 260
        if h > legend_h + 20 and w > legend_w + 20:
            sub = heatmap[h - legend_h - 10:h - 10, 10:10 + legend_w]
            cv2.rectangle(heatmap, (10, h - legend_h - 10), (10 + legend_w, h - 10), (35, 40, 50), -1)
            cv2.rectangle(heatmap, (10, h - legend_h - 10), (10 + legend_w, h - 10), (70, 80, 95), 1)

            # Legend items
            items = [
                ((80, 240, 100), "Matched CAD Walls"),
                ((40, 50, 240), "Missing / Broken Walls"),
                ((255, 180, 0), "False Alarms / Noise"),
            ]
            for idx, (col, lbl) in enumerate(items):
                y_pos = h - legend_h - 10 + 20 + (idx * 20)
                cv2.rectangle(heatmap, (20, y_pos - 8), (35, y_pos + 4), col, -1)
                cv2.putText(heatmap, lbl, (45, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 225, 230), 1)

        return heatmap

    def create_three_panel_comparison(
        self,
        original_bgr: np.ndarray,
        floor_plan: FloorPlanData,
        geometry_mask: np.ndarray,
        eval_result: Optional[EvaluationResult] = None,
        output_path: Optional[str] = None,
    ) -> np.ndarray:
        """Builds a 3-panel comparison sheet:
        [ 1. Original Drawing | 2. Reconstructed CAD Overlay | 3. Discrepancy Heatmap ]
        with a top diagnostic header bar.
        """
        h, w = original_bgr.shape[:2]

        # Panel 1: Original Scanned Blueprint
        p1 = original_bgr.copy()

        # Panel 2: CAD Overlay on Original
        p2_overlay = original_bgr.copy()
        for wall in floor_plan.walls:
            col = (0, 220, 255) if wall.wall_type == WallType.EXTERIOR else (0, 255, 120)
            thick = max(2, int(wall.thickness_px))
            s = (int(wall.centerline.start.x), int(wall.centerline.start.y))
            e = (int(wall.centerline.end.x), int(wall.centerline.end.y))
            cv2.line(p2_overlay, s, e, col, thick)

        alpha = 0.65
        p2 = cv2.addWeighted(p2_overlay, alpha, original_bgr, 1 - alpha, 0)

        for op in floor_plan.openings:
            if op.opening_type == OpeningType.DOOR and op.swing:
                hx, hy = int(op.swing.hinge.x), int(op.swing.hinge.y)
                r = int(op.swing.radius)
                cv2.circle(p2, (hx, hy), 4, (0, 200, 255), -1)
                cv2.ellipse(p2, (hx, hy), (r, r), 0, int(op.swing.start_angle), int(op.swing.end_angle), (0, 255, 255), 2)

        for room in floor_plan.rooms:
            cx, cy = int(room.centroid.x), int(room.centroid.y)
            cv2.putText(p2, f"{room.name}", (cx - 40, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 120, 0), 2)

        # Panel 3: Error Discrepancy Heatmap
        p3 = self.create_discrepancy_heatmap(original_bgr, geometry_mask, floor_plan)

        # Stack horizontally
        combined_panels = np.hstack([p1, p2, p3])
        comb_h, comb_w = combined_panels.shape[:2]

        # Add top banner
        banner_h = 60
        canvas = np.zeros((comb_h + banner_h, comb_w, 3), dtype=np.uint8)
        canvas[:banner_h] = (15, 20, 28)
        canvas[banner_h:] = combined_panels

        # Draw panel titles & scores
        cv2.putText(canvas, "1. ORIGINAL BLUEPRINT", (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 210, 225), 2)
        cv2.putText(canvas, "2. RECONSTRUCTED CAD OVERLAY", (w + 20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 180), 2)

        score_text = f"SCORE: {eval_result.overall_score:.1f}/100 (IoU: {eval_result.wall_iou:.2f})" if eval_result else "DIAGNOSTIC HEATMAP"
        cv2.putText(canvas, f"3. {score_text}", (2 * w + 20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 180, 255), 2)

        # Divider lines
        cv2.line(canvas, (w, 0), (w, comb_h + banner_h), (50, 60, 75), 2)
        cv2.line(canvas, (2 * w, 0), (2 * w, comb_h + banner_h), (50, 60, 75), 2)
        cv2.line(canvas, (0, banner_h), (comb_w, banner_h), (50, 60, 75), 2)

        if output_path:
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            cv2.imwrite(output_path, canvas)

        return canvas
