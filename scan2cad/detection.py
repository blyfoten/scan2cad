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

    @staticmethod
    def _fit_circle(pts: np.ndarray, refine_iterations: int = 2) -> Optional[Tuple[float, float, float, np.ndarray]]:
        """Least-squares circle through a point set: returns (cx, cy, radius, inlier_mask).

        cv2.minEnclosingCircle does NOT give the centre of an arc -- for a quarter circle it
        lands near the chord, not the hinge. Everything derived from it was therefore wrong:
        the radius was not the door radius, the "hinge near a wall" test probed the wrong
        pixel, and angles measured about it spanned ~200 degrees for a true 90-degree swing.

        Solves the linear form 2ax + 2by + c = x^2 + y^2, then refits on points near the fitted
        radius so a door leaf drawn with the arc does not drag the centre off.
        """
        pts = np.asarray(pts, dtype=np.float64)
        if len(pts) < 6:
            return None

        active = pts
        cx = cy = r = 0.0
        for _ in range(max(1, refine_iterations)):
            if len(active) < 6:
                break
            x, y = active[:, 0], active[:, 1]
            A = np.column_stack([2.0 * x, 2.0 * y, np.ones(len(active))])
            b = x * x + y * y
            try:
                sol, *_ = np.linalg.lstsq(A, b, rcond=None)
            except np.linalg.LinAlgError:
                return None
            cx, cy, c = float(sol[0]), float(sol[1]), float(sol[2])
            radius_sq = c + cx * cx + cy * cy
            if radius_sq <= 1.0:
                return None
            r = float(np.sqrt(radius_sq))

            d_all = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
            inliers = np.abs(d_all - r) <= 0.20 * r
            if inliers.sum() < 6:
                break
            active = pts[inliers]

        d_all = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
        return (cx, cy, r, np.abs(d_all - r) <= 0.20 * r)

    @staticmethod
    def _fit_circle_ransac(
        pts: np.ndarray,
        tolerance_px: float = 2.0,
        min_radius: float = 8.0,
        max_radius: float = 1e6,
        iterations: int = 200,
        seed: int = 0,
    ) -> Optional[Tuple[float, float, float, np.ndarray]]:
        """RANSAC circle fit: returns (cx, cy, radius, inlier_mask).

        A door symbol is an arc joined end to end with its straight leaf, and an endpoint join
        is not a skeleton junction, so both stay in one branch. Least squares averages through
        the leaf and converges on a wrong circle -- measured radius 24.8 for a true radius of 50.
        Sampling triples and scoring inliers finds the arc and ignores the leaf.

        The tolerance is absolute, in pixels. A tolerance proportional to the radius rewards
        enormous circles, which approximate any point set as a near-straight line: with a 12%
        band the winning fit here was radius 564 with all 119 branch points as inliers.
        Bounding the radius while sampling matters for the same reason.
        """
        pts = np.asarray(pts, dtype=np.float64)
        n = len(pts)
        if n < 12:
            return None

        rng = np.random.default_rng(seed)
        best_inliers: Optional[np.ndarray] = None
        best_count = 0

        for _ in range(iterations):
            idx = rng.choice(n, size=3, replace=False)
            (x1, y1), (x2, y2), (x3, y3) = pts[idx]

            # Circumcircle of the sampled triple.
            d = 2.0 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
            if abs(d) < 1e-6:
                continue  # collinear
            s1, s2, s3 = x1 * x1 + y1 * y1, x2 * x2 + y2 * y2, x3 * x3 + y3 * y3
            cx = (s1 * (y2 - y3) + s2 * (y3 - y1) + s3 * (y1 - y2)) / d
            cy = (s1 * (x3 - x2) + s2 * (x1 - x3) + s3 * (x2 - x1)) / d
            r = math.hypot(x1 - cx, y1 - cy)
            if not (min_radius <= r <= max_radius):
                continue

            residual = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
            inliers = residual <= tolerance_px
            count = int(inliers.sum())
            if count > best_count:
                best_count = count
                best_inliers = inliers

        if best_inliers is None or best_count < 10:
            return None

        # Refine on the consensus set only.
        refined = FeatureDetector._fit_circle(pts[best_inliers], refine_iterations=2)
        if refined is None:
            return None
        cx, cy, r, _ = refined
        if not (min_radius <= r <= max_radius):
            return None
        residual = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
        return (cx, cy, r, residual <= tolerance_px)

    @staticmethod
    def _angular_span(angles_deg: np.ndarray) -> Tuple[float, float, float]:
        """Returns (span, start, end) of a set of angles, in degrees, wrap-safe.

        min()/max() of atan2 output is wrong twice over: an arc straddling +/-180 reports a
        near-360 span, and a closed circle reports 360 and reads as a valid door swing. The
        span is instead 360 minus the largest empty gap between consecutive sorted angles.
        """
        if angles_deg.size < 2:
            return (0.0, 0.0, 0.0)

        ordered = np.sort(angles_deg % 360.0)
        gaps = np.diff(ordered)
        wrap_gap = (ordered[0] + 360.0) - ordered[-1]

        largest = max(float(gaps.max()) if gaps.size else 0.0, float(wrap_gap))
        span = 360.0 - largest

        if largest == wrap_gap:
            return (span, float(ordered[0]), float(ordered[-1]))
        idx = int(np.argmax(gaps))
        return (span, float(ordered[idx + 1]), float(ordered[idx]))

    def detect_door_swings(
        self,
        original_binary: np.ndarray,
        wall_mask: np.ndarray,
        wall_thickness_px: Optional[float] = None,
        regions: Optional[List[Tuple[int, int, int, int]]] = None,
    ) -> List[Opening]:
        """Detects door swing arcs by fitting circles to skeleton branches.

        Two earlier approaches failed for reasons worth recording, because both look reasonable:

        1. Contours of thin strokes. cv2.findContours traces the perimeter of a stroke, out along
           one edge and back along the other, so its length is twice the stroke and its
           minEnclosingCircle centre sits near the chord rather than the arc centre. Angles
           measured about that point spanned ~200 degrees for a true 90-degree swing.
        2. Connected components of thin strokes. On a real drawing the swing arc touches its door
           leaf, which touches the wall, which touches everything else: on the villa sample all
           the arcs lived inside one 36,029-pixel component.

        Skeletonizing and deleting junction pixels cuts the drawing into simple branches, so an
        arc becomes its own branch and a least-squares circle through its pixels is meaningful.
        Detection is deliberately conservative: a missing door is easy to add in CAD, while
        hundreds of phantom doors make the export unusable.

        `regions` are pixel boxes (x0, y0, x1, y1) where a door is already believed to be, from
        AI region proposals. Inside one, thresholds relax: the global scan has to survive an
        entire sheet of clutter, so it must reject anything doubtful, whereas a box that is
        already believed to hold a door can afford to accept one. That is how recall and
        precision improve together instead of trading off.
        """
        h_img, w_img = original_binary.shape[:2]
        thickness = wall_thickness_px if (wall_thickness_px and wall_thickness_px > 1.0) else 4.0

        # 1. Skeletonize first, then filter by stroke width. On the skeleton the distance value
        #    IS the stroke half-width, so thin annotation curves separate cleanly from walls.
        #    Thresholding the raw distance instead keeps the edges of thick strokes (every wall
        #    contributes a rim of low-distance pixels), and subtracting the wall mask overshoots
        #    the other way: its morphological bridging swallows the swing arc drawn beside a wall.
        dist = cv2.distanceTransform(original_binary, cv2.DIST_L2, 5)
        full_skeleton = skeletonize(original_binary > 0)
        skel = (full_skeleton & (dist <= max(1.5, thickness * 0.45))).astype(np.uint8)
        if skel.sum() == 0:
            return []

        # 2. Cut at junctions so each branch is a single simple curve.
        neighbour_kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.uint8)
        neighbours = cv2.filter2D(skel, -1, neighbour_kernel, borderType=cv2.BORDER_CONSTANT)
        branches = skel.copy()
        branches[(skel == 1) & (neighbours > 2)] = 0

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(branches, connectivity=8)

        wall_dist = (
            cv2.distanceTransform(cv2.bitwise_not(wall_mask), cv2.DIST_L2, 5)
            if wall_mask is not None else None
        )

        min_radius = max(8.0, 2.5 * thickness)
        max_radius = min(0.2 * min(h_img, w_img), 18.0 * thickness)
        hinge_tolerance = max(10.0, 3.5 * thickness)
        min_branch_px = max(12, int(3.5 * thickness))

        region_boxes = list(regions or [])

        def region_of(x: float, y: float) -> bool:
            return any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in region_boxes)

        openings: List[Opening] = []
        door_id = 1

        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] < min_branch_px:
                continue

            ys, xs = np.where(labels == i)
            pts = np.column_stack([xs, ys]).astype(np.float64)
            in_region = bool(region_boxes) and region_of(float(xs.mean()), float(ys.mean()))

            # Reject straight branches: walls, door leaves, dimension lines, witness lines.
            centred = pts - pts.mean(axis=0)
            eigenvalues = np.sort(np.linalg.eigvalsh(np.cov(centred.T)))
            straightness_floor = 0.004 if in_region else 0.015
            if eigenvalues[1] <= 0 or eigenvalues[0] / eigenvalues[1] < straightness_floor:
                continue

            fit = self._fit_circle_ransac(
                pts,
                tolerance_px=max(1.5, thickness * 0.5),
                min_radius=min_radius,
                max_radius=max_radius,
                seed=i,
            )
            if fit is None:
                continue
            cx, cy, radius, inliers = fit
            # A door symbol is arc plus leaf, joined end to end, and an endpoint join is not a
            # junction so the two stay in one branch. Judge the arc on its own inliers, but
            # require enough of them that a stray curve cannot pass as a swing.
            arc_px = int(inliers.sum())
            min_inlier_frac = 0.35 if in_region else 0.55
            min_arc_px = max(8, int(0.7 * radius)) if in_region else max(10, int(1.2 * radius))
            if inliers.mean() < min_inlier_frac or arc_px < min_arc_px:
                continue

            angles = np.degrees(np.arctan2(pts[inliers, 1] - cy, pts[inliers, 0] - cx))
            span, start_angle, end_angle = self._angular_span(angles)
            span_lo, span_hi = (35.0, 170.0) if in_region else (50.0, 140.0)
            if not (span_lo <= span <= span_hi):  # a door swings a quarter turn, give or take
                continue

            ix, iy = int(round(cx)), int(round(cy))
            if not (0 <= ix < w_img and 0 <= iy < h_img):
                continue
            hinge_limit = hinge_tolerance * (3.0 if in_region else 1.0)
            if wall_dist is not None and wall_dist[iy, ix] > hinge_limit:
                continue  # hinge floating in open space: furniture, fixture, stair nosing

            openings.append(Opening(
                id=f"DOOR_{door_id:03d}",
                opening_type=OpeningType.DOOR,
                center=Point2D(cx, cy),
                width=radius,
                thickness=10.0,
                angle=start_angle,
                swing=DoorSwing(
                    hinge=Point2D(cx, cy),
                    radius=radius,
                    start_angle=start_angle,
                    end_angle=end_angle,
                ),
            ))
            door_id += 1

        return self._deduplicate_openings(openings)

    @staticmethod
    def _deduplicate_openings(openings: List[Opening], min_separation_px: float = 12.0) -> List[Opening]:
        """Collapses arcs detected several times over -- inner and outer edge of one drawn swing.

        A door swing drawn as a stroke of any width yields two contours, and thresholding often
        fragments it into more. Without this, one door on the sheet becomes three in the DXF.
        """
        kept: List[Opening] = []
        for op in sorted(openings, key=lambda o: -o.width):
            duplicate = False
            for existing in kept:
                gap = math.hypot(op.center.x - existing.center.x, op.center.y - existing.center.y)
                if gap <= max(min_separation_px, 0.35 * existing.width):
                    duplicate = True
                    break
            if not duplicate:
                kept.append(op)

        for idx, op in enumerate(kept, 1):
            op.id = f"DOOR_{idx:03d}"
        return kept

    def detect_windows(
        self,
        original_binary: np.ndarray,
        wall_mask: np.ndarray,
        walls: List[Wall],
        doors: Optional[List[Opening]] = None,
    ) -> List[Opening]:
        """Detects window openings: gaps in a wall that are glazed rather than empty.

        Previously any gap in the wall mask between 20 and 150 px became a window, with no test
        that it was one -- the code built a "glass line" without ever looking for glazing. Every
        doorway, every junction artefact and every ragged wall end therefore exported as a
        window: 196 of them on one house plan.

        A window in plan is drawn as lines spanning the opening; a doorway is empty. Measuring
        the ink inside the gap separates them, and gap length scales with wall thickness so the
        test does not change meaning with scan resolution.
        """
        windows: List[Opening] = []
        win_id = 1
        h_img, w_img = original_binary.shape[:2]

        door_points = [d.center for d in (doors or [])]

        for wall in walls:
            seg = wall.centerline
            thickness = max(3.0, wall.thickness_px)
            if seg.length < max(40.0, 6.0 * thickness):
                continue

            # A window is roughly 0.6-2.5 m against a 0.1-0.25 m wall.
            min_gap = max(12.0, 3.0 * thickness)
            max_gap = min(0.6 * seg.length, 26.0 * thickness)
            if max_gap <= min_gap:
                continue

            step = max(2.0, thickness * 0.5)
            num_samples = int(seg.length / step)
            u = seg.unit_vector

            gaps = []
            in_gap = False
            gap_start = 0.0

            for s_idx in range(num_samples):
                t = s_idx * step
                pt = Point2D(seg.start.x + u.x * t, seg.start.y + u.y * t)
                ix, iy = int(round(pt.x)), int(round(pt.y))
                if not (0 <= iy < h_img and 0 <= ix < w_img):
                    continue

                is_solid = wall_mask[iy, ix] > 0
                if not is_solid and not in_gap:
                    in_gap = True
                    gap_start = t
                elif is_solid and in_gap:
                    in_gap = False
                    gap_len = t - gap_start
                    if min_gap <= gap_len <= max_gap:
                        gaps.append((gap_start, t, gap_len))

            for g_start, g_end, g_len in gaps:
                mid_t = (g_start + g_end) / 2.0
                win_center = Point2D(seg.start.x + u.x * mid_t, seg.start.y + u.y * mid_t)

                # A doorway is an empty gap; a window carries glazing lines across it.
                if self._gap_ink_ratio(original_binary, win_center, u, g_len, thickness) < 0.12:
                    continue

                # Do not export a window where a door swing was already found.
                if any(math.hypot(win_center.x - d.x, win_center.y - d.y) < max(g_len, 2.0 * thickness)
                       for d in door_points):
                    continue

                half = g_len / 2.0
                glass_line = LineSegment(
                    Point2D(win_center.x + u.x * half, win_center.y + u.y * half),
                    Point2D(win_center.x - u.x * half, win_center.y - u.y * half),
                )

                windows.append(Opening(
                    id=f"WIN_{win_id:03d}",
                    opening_type=OpeningType.WINDOW,
                    center=win_center,
                    width=g_len,
                    thickness=wall.thickness_px,
                    angle=seg.angle,
                    glass_lines=[glass_line],
                    host_wall_id=wall.id,
                ))
                win_id += 1

        return windows

    @staticmethod
    def _gap_ink_ratio(
        binary: np.ndarray,
        center: Point2D,
        direction: Point2D,
        length: float,
        thickness: float,
    ) -> float:
        """Fraction of the opening that is drawn on. Glazing lines score high, a doorway low."""
        h_img, w_img = binary.shape[:2]
        normal = Point2D(-direction.y, direction.x)
        half_len = length / 2.0
        half_band = max(2.0, thickness * 0.6)

        samples = 0
        ink = 0
        steps_along = max(4, int(length))
        steps_across = max(3, int(half_band * 2))
        for i in range(steps_along):
            t = -half_len + (i + 0.5) * (length / steps_along)
            for j in range(steps_across):
                d = -half_band + (j + 0.5) * (2 * half_band / steps_across)
                x = int(round(center.x + direction.x * t + normal.x * d))
                y = int(round(center.y + direction.y * t + normal.y * d))
                if 0 <= y < h_img and 0 <= x < w_img:
                    samples += 1
                    if binary[y, x] > 0:
                        ink += 1
        return (ink / samples) if samples else 0.0

    def detect_all(
        self,
        original_bgr: np.ndarray,
        binary: np.ndarray,
        geometry_mask: np.ndarray,
        gray: Optional[np.ndarray] = None,
        door_regions: Optional[List[Tuple[int, int, int, int]]] = None,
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
        
        door_openings = self.detect_door_swings(
            binary, wall_mask, wall_thickness_px=int_thick_px, regions=door_regions
        )

        return {
            "wall_mask": wall_mask,
            "raw_centerlines": raw_centerlines,
            "doors": door_openings,
            "exterior_thickness_px": ext_thick_px,
            "interior_thickness_px": int_thick_px,
        }
