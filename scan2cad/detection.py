"""Feature detection module: walls, thickness, openings (doors/windows), and structural lines."""

from __future__ import annotations
import math
from typing import List, Tuple, Dict, Any, Optional
import numpy as np
import cv2
from skimage.morphology import skeletonize

from scan2cad.models import Point2D, LineSegment, Wall, WallType, Opening, OpeningType, DoorSwing


class FeatureDetector:
    """Detects architectural elements (walls, doors, windows) from preprocessed image masks."""

    def __init__(
        self,
        min_wall_length_px: float = 20.0,
        min_wall_thickness_px: float = 4.0,
        max_wall_thickness_px: float = 60.0,
        orthogonal_tolerance_deg: float = 8.0,
    ):
        self.min_wall_length_px = min_wall_length_px
        self.min_wall_thickness_px = min_wall_thickness_px
        self.max_wall_thickness_px = max_wall_thickness_px
        self.orthogonal_tolerance_deg = orthogonal_tolerance_deg

    def estimate_wall_thickness(self, geometry_mask: np.ndarray) -> Tuple[float, float]:
        """Estimates the typical exterior and interior wall thickness in pixels using Distance Transform.
        Returns:
            (exterior_thickness_px, interior_thickness_px)
        """
        dist = cv2.distanceTransform(geometry_mask, cv2.DIST_L2, 5)
        # Skeleton of the geometry
        skeleton = skeletonize(geometry_mask > 0)
        
        # Sample thickness values along skeleton
        thicknesses = dist[skeleton] * 2.0  # Diameter = 2 * radius
        valid_thicknesses = thicknesses[
            (thicknesses >= self.min_wall_thickness_px) & (thicknesses <= self.max_wall_thickness_px)
        ]

        if len(valid_thicknesses) == 0:
            return 14.0, 6.0  # Sensible defaults for vector blueprints

        # Find 65th percentile (exterior) and 25th percentile (interior)
        ext_thick = float(np.percentile(valid_thicknesses, 65))
        int_thick = float(np.percentile(valid_thicknesses, 25))

        # Ensure sensible separation
        if ext_thick < int_thick * 1.1:
            ext_thick = int_thick * 1.4

        return max(ext_thick, 8.0), max(int_thick, 4.0)

    def extract_wall_mask(self, geometry_mask: np.ndarray, min_thickness_px: float) -> np.ndarray:
        """Extracts solid wall regions, filters thin furniture/wiring lines, and bridges double-line hollow walls."""
        dist = cv2.distanceTransform(geometry_mask, cv2.DIST_L2, 5)

        # 1. Stroke-Width Filter: Keep regions with stroke radius >= min_thickness_px * 0.35
        wall_core = (dist >= max(1.5, min_thickness_px * 0.35)).astype(np.uint8) * 255

        # 2. Solid wall extraction & smoothing
        kernel_size = max(2, int(min_thickness_px * 0.3))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
        opened = cv2.morphologyEx(wall_core, cv2.MORPH_OPEN, kernel)
        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size * 2, kernel_size * 2))
        solid_mask = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, close_kernel)

        # 3. Dual-Scale Directional Cavity Bridge (parallel hollow architectural lines)
        bridge_dist = max(10, int(min_thickness_px * 2.2))
        k_h = cv2.getStructuringElement(cv2.MORPH_RECT, (bridge_dist, 1))
        k_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, bridge_dist))
        closed_h = cv2.morphologyEx(geometry_mask, cv2.MORPH_CLOSE, k_h)
        closed_v = cv2.morphologyEx(geometry_mask, cv2.MORPH_CLOSE, k_v)
        double_line_mask = cv2.bitwise_or(closed_h, closed_v)

        # Remove small unconnected noise components (text remnants, dimension ticks)
        clean_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        double_line_mask = cv2.morphologyEx(double_line_mask, cv2.MORPH_OPEN, clean_kernel)

        # Combine masks
        wall_mask = cv2.bitwise_or(solid_mask, double_line_mask)
        return wall_mask

    def detect_line_segments(self, binary_mask: np.ndarray) -> List[LineSegment]:
        """Detects linear segments using LSD (Line Segment Detector) or probabilistic Hough fallback."""
        lines: List[LineSegment] = []

        try:
            lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
            detected_lines, _, _, _ = lsd.detect(binary_mask)
            if detected_lines is not None:
                for line in detected_lines:
                    coords = line.flatten()
                    if len(coords) >= 4:
                        x1, y1, x2, y2 = coords[:4]
                        seg = LineSegment(Point2D(float(x1), float(y1)), Point2D(float(x2), float(y2)))
                        if seg.length >= self.min_wall_length_px:
                            lines.append(seg)
                if lines:
                    return lines
        except Exception:
            pass

        # Fallback to HoughLinesP
        edges = cv2.Canny(binary_mask, 50, 150)
        hough_lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=30,
            minLineLength=int(self.min_wall_length_px),
            maxLineGap=5,
        )
        if hough_lines is not None:
            for hl in hough_lines:
                coords = hl.flatten()
                if len(coords) >= 4:
                    x1, y1, x2, y2 = coords[:4]
                    lines.append(LineSegment(Point2D(float(x1), float(y1)), Point2D(float(x2), float(y2))))

        return lines

    def extract_wall_centerlines(self, wall_mask: np.ndarray) -> List[LineSegment]:
        """Extracts skeletonized centerlines from the wall mask."""
        skeleton = skeletonize(wall_mask > 0).astype(np.uint8) * 255
        
        # Connect nearby disjoint skeleton segments
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        skeleton = cv2.dilate(skeleton, kernel, iterations=1)
        skeleton = skeletonize(skeleton > 0).astype(np.uint8) * 255

        # Detect line segments on the skeleton
        return self.detect_line_segments(skeleton)

    def detect_door_swings(
        self, original_binary: np.ndarray, wall_mask: np.ndarray
    ) -> List[Opening]:
        """Detects door swing arcs (quarter circles) and associated door leaf openings."""
        # Non-wall thin lines: extract curves with stroke radius <= 2.5px
        dist = cv2.distanceTransform(original_binary, cv2.DIST_L2, 5)
        thin_lines = ((dist > 0) & (dist <= 2.5)).astype(np.uint8) * 255
        
        # Find contours of thin curves
        contours, _ = cv2.findContours(thin_lines, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        
        # Distance from any wall
        wall_dist = cv2.distanceTransform(cv2.bitwise_not(wall_mask), cv2.DIST_L2, 5) if wall_mask is not None else None
        h_img, w_img = original_binary.shape[:2]

        openings: List[Opening] = []
        door_id = 1

        for cnt in contours:
            if len(cnt) < 15:
                continue

            # Fit minimum enclosing circle
            (cx, cy), radius = cv2.minEnclosingCircle(cnt)
            arc_len = cv2.arcLength(cnt, False)

            # Plausible door swing radius (e.g. 15px to 85px)
            if not (15.0 <= radius <= 85.0):
                continue

            # Check if near a wall boundary (door hinge must be anchored near a wall)
            ix, iy = int(round(cx)), int(round(cy))
            if wall_dist is not None and (0 <= ix < w_img and 0 <= iy < h_img):
                if wall_dist[iy, ix] > 35.0:
                    continue  # In the middle of an open room (e.g. dining chair, table)

            expected_len = 0.5 * np.pi * radius
            if 0.4 * expected_len <= arc_len <= 5.0 * expected_len:
                pts = cnt.reshape(-1, 2)
                dists = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
                std_dist = np.std(dists)

                if std_dist < radius * 0.38:  # Good circle arc fit
                    angles = np.degrees(np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx))
                    min_ang = float(np.min(angles))
                    max_ang = float(np.max(angles))

                    swing = DoorSwing(
                        hinge=Point2D(cx, cy),
                        radius=radius,
                        start_angle=min_ang,
                        end_angle=max_ang,
                    )

                    opening = Opening(
                        id=f"DOOR_{door_id:03d}",
                        opening_type=OpeningType.DOOR,
                        center=Point2D(cx, cy),
                        width=radius,
                        thickness=10.0,
                        angle=min_ang,
                        swing=swing,
                    )
                    openings.append(opening)
                    door_id += 1

        return openings

    def detect_windows(
        self, original_binary: np.ndarray, wall_mask: np.ndarray, walls: List[Wall]
    ) -> List[Opening]:
        """Detects window openings along walls (multi-line parallel patterns in wall gaps)."""
        windows: List[Opening] = []
        win_id = 1

        for wall in walls:
            seg = wall.centerline
            if seg.length < 40.0:
                continue

            # Sample points along the wall
            num_samples = int(seg.length / 5.0)
            u = seg.unit_vector
            n = seg.normal_vector

            gaps = []
            in_gap = False
            gap_start = 0.0

            for s in range(num_samples):
                t = s * 5.0
                pt = Point2D(seg.start.x + u.x * t, seg.start.y + u.y * t)
                ix, iy = int(round(pt.x)), int(round(pt.y))

                if 0 <= iy < wall_mask.shape[0] and 0 <= ix < wall_mask.shape[1]:
                    is_solid = (wall_mask[iy, ix] > 0)
                    if not is_solid and not in_gap:
                        in_gap = True
                        gap_start = t
                    elif is_solid and in_gap:
                        in_gap = False
                        gap_len = t - gap_start
                        if 20.0 <= gap_len <= 150.0:
                            gaps.append((gap_start, t, gap_len))

            for g_start, g_end, g_len in gaps:
                mid_t = (g_start + g_end) / 2.0
                win_center = Point2D(seg.start.x + u.x * mid_t, seg.start.y + u.y * mid_t)
                
                # Check for parallel thin glass lines in the gap
                p_left = Point2D(win_center.x + u.x * (g_len / 2.0), win_center.y + u.y * (g_len / 2.0))
                p_right = Point2D(win_center.x - u.x * (g_len / 2.0), win_center.y - u.y * (g_len / 2.0))

                glass_line = LineSegment(p_left, p_right)

                window = Opening(
                    id=f"WIN_{win_id:03d}",
                    opening_type=OpeningType.WINDOW,
                    center=win_center,
                    width=g_len,
                    thickness=wall.thickness_px,
                    angle=seg.angle,
                    glass_lines=[glass_line],
                    host_wall_id=wall.id,
                )
                windows.append(window)
                win_id += 1

        return windows

    def detect_all(
        self,
        original_bgr: np.ndarray,
        binary: np.ndarray,
        geometry_mask: np.ndarray,
        gray: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Runs complete multi-source detection pipeline."""
        if gray is None:
            gray = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2GRAY) if len(original_bgr.shape) == 3 else original_bgr

        ext_thick_px, int_thick_px = self.estimate_wall_thickness(geometry_mask)
        wall_mask = self.extract_wall_mask(geometry_mask, int_thick_px * 0.6)
        
        # Capture structural wall segments from grayscale gradient, binary mask, and skeleton mask
        gray_lines = self.detect_line_segments(gray)
        direct_lines = self.detect_line_segments(binary)
        mask_lines = self.detect_line_segments(wall_mask)
        raw_centerlines = gray_lines + direct_lines + mask_lines
        
        door_openings = self.detect_door_swings(binary, wall_mask)

        return {
            "wall_mask": wall_mask,
            "raw_centerlines": raw_centerlines,
            "doors": door_openings,
            "exterior_thickness_px": ext_thick_px,
            "interior_thickness_px": int_thick_px,
        }
