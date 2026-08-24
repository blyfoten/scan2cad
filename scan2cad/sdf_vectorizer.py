"""Medial Axis Signed Distance Field (SDF) and Manhattan Contour Vectorization Engine."""

from __future__ import annotations
import math
from typing import Dict, Any, List, Tuple, Optional, Set
import numpy as np
import cv2

from scan2cad.models import (
    Point2D,
    LineSegment,
    Wall,
    WallType,
    Room,
    Opening,
    OpeningType,
    ScaleInfo,
    UnitType,
    FloorPlanData,
)


class SDFField:
    """Computes exact Euclidean Distance Transform and extracts medial axis centerlines with continuous thickness."""

    def __init__(self, min_ridge_dist_px: float = 2.0, max_ridge_dist_px: float = 80.0):
        self.min_ridge_dist_px = min_ridge_dist_px
        self.max_ridge_dist_px = max_ridge_dist_px

    def compute_distance_transform(self, binary_mask: np.ndarray) -> np.ndarray:
        """Computes Euclidean Distance Transform (L2) with dual-scale cavity wall bridging."""
        # Ensure binary mask is uint8 with 255 for ink/walls and 0 for background
        if binary_mask.dtype != np.uint8:
            mask = (binary_mask > 0).astype(np.uint8) * 255
        else:
            mask = binary_mask.copy()

        # Invert if walls are black (0) on white (255)
        if np.mean(mask) > 127:
            mask = cv2.bitwise_not(mask)

        # Dual-Scale Directional Cavity Bridging: Bridge hollow double-line walls (e.g. 10-25px gap)
        # Apply directional closing along horizontal and vertical axes
        k_h = cv2.getStructuringElement(cv2.MORPH_RECT, (18, 1))
        k_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 18))
        bridged_h = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_h)
        bridged_v = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_v)
        enhanced_mask = cv2.bitwise_or(mask, cv2.bitwise_and(bridged_h, bridged_v))

        dist = cv2.distanceTransform(enhanced_mask, cv2.DIST_L2, 5)
        return dist

    def extract_medial_axis_ridges(
        self,
        dist_transform: np.ndarray,
        binary_mask: np.ndarray,
    ) -> Tuple[np.ndarray, List[LineSegment], Dict[int, float]]:
        """Extracts continuous ridge centerlines from distance transform peaks.
        
        Returns:
            skeleton_mask: uint8 image of medial axis ridges
            raw_segments: list of LineSegments traced along ridges
            thickness_map: mapping from segment index to estimated physical thickness in pixels
        """
        h, w = dist_transform.shape[:2]
        
        # 1. Morphological morphological thinning constrained by distance transform peaks
        # Compute Laplacian of distance transform (peaks have negative Laplacian)
        blurred_dist = cv2.GaussianBlur(dist_transform, (5, 5), 1.0)
        laplacian = cv2.Laplacian(blurred_dist, cv2.CV_32F, ksize=3)
        
        # Ridge mask: high distance values where Laplacian is negative (local maximum)
        ridge_mask = np.zeros((h, w), dtype=np.uint8)
        valid_dist = (dist_transform >= self.min_ridge_dist_px) & (dist_transform <= self.max_ridge_dist_px)
        ridge_mask[(laplacian < -0.05) & valid_dist] = 255

        # Also combine with morphological skeleton of binary mask
        skel = np.zeros((h, w), dtype=np.uint8)
        temp_img = binary_mask.copy()
        kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        for _ in range(30):
            eroded = cv2.erode(temp_img, kernel)
            temp = cv2.dilate(eroded, kernel)
            temp = cv2.subtract(temp_img, temp)
            skel = cv2.bitwise_or(skel, temp)
            temp_img = eroded.copy()
            if cv2.countNonZero(temp_img) == 0:
                break
        ridge_mask = cv2.bitwise_or(ridge_mask, skel)

        # 2. Extract line segments from the medial axis ridge network using LSD and contour tracking
        lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        lines, _, _, _ = lsd.detect(ridge_mask)

        raw_segments: List[LineSegment] = []
        thickness_map: Dict[int, float] = {}

        if lines is not None:
            for i, line in enumerate(lines):
                coords = line.ravel()
                x1, y1, x2, y2 = float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3])
                length = math.hypot(x2 - x1, y2 - y1)
                if length < 8.0:
                    continue

                # Sample distance transform along segment to compute continuous wall thickness: Thickness = 2 * Dist
                num_samples = max(3, int(length / 5.0))
                samples = []
                for s in range(num_samples):
                    t = s / max(1, num_samples - 1)
                    sx = int(round(x1 + t * (x2 - x1)))
                    sy = int(round(y1 + t * (y2 - y1)))
                    if 0 <= sx < w and 0 <= sy < h:
                        # Local maximum peak search in 7x7 neighborhood
                        y_min, y_max = max(0, sy - 3), min(h, sy + 4)
                        x_min, x_max = max(0, sx - 3), min(w, sx + 4)
                        d_val = float(np.max(dist_transform[y_min:y_max, x_min:x_max]))
                        if d_val > 0.5:
                            samples.append(d_val * 2.0)

                avg_thickness = float(np.percentile(samples, 85)) if samples else 10.0
                seg = LineSegment(Point2D(float(x1), float(y1)), Point2D(float(x2), float(y2)))
                raw_segments.append(seg)
                thickness_map[len(raw_segments) - 1] = avg_thickness

        return ridge_mask, raw_segments, thickness_map


class ManhattanContourRegularizer:
    """Regularizes noisy raster contours into strict CAD geometry via Manhattan Energy Minimization."""

    def __init__(
        self,
        orthogonal_tolerance_deg: float = 12.0,
        snap_distance_px: float = 18.0,
        collinear_max_gap_px: float = 30.0,
        collinear_max_dist_px: float = 12.0,
        min_wall_len_px: float = 15.0,
    ):
        self.orthogonal_tolerance_deg = orthogonal_tolerance_deg
        self.snap_distance_px = snap_distance_px
        self.collinear_max_gap_px = collinear_max_gap_px
        self.collinear_max_dist_px = collinear_max_dist_px
        self.min_wall_len_px = min_wall_len_px

    def regularize_segments(
        self,
        segments: List[LineSegment],
        thickness_map: Optional[Dict[int, float]] = None,
    ) -> Tuple[List[LineSegment], Dict[int, float]]:
        """Applies Manhattan angle snapping, collinear extension merging, and junction node closure."""
        if not segments:
            return [], {}

        # 1. Snap orientation to primary Manhattan angles (0, 45, 90, 135, 180)
        snapped_segs: List[LineSegment] = []
        new_thickness_map: Dict[int, float] = {}
        snap_tol = max(16.0, self.orthogonal_tolerance_deg)

        for i, seg in enumerate(segments):
            angle = seg.angle % 180.0
            p1, p2 = seg.start, seg.end
            thick = thickness_map.get(i, 12.0) if thickness_map else 12.0

            is_manhattan = False
            # Horizontal snap (0 or 180 deg)
            if angle <= snap_tol or angle >= 180.0 - snap_tol:
                avg_y = (p1.y + p2.y) / 2.0
                new_seg = LineSegment(Point2D(min(p1.x, p2.x), avg_y), Point2D(max(p1.x, p2.x), avg_y))
                is_manhattan = True
            # Vertical snap (90 deg)
            elif abs(angle - 90.0) <= snap_tol:
                avg_x = (p1.x + p2.x) / 2.0
                new_seg = LineSegment(Point2D(avg_x, min(p1.y, p2.y)), Point2D(avg_x, max(p1.y, p2.y)))
                is_manhattan = True
            # Diagonal snap (45 or 135 deg)
            elif abs(angle - 45.0) <= snap_tol:
                mid = seg.midpoint
                half_d = seg.length / (2.0 * math.sqrt(2.0))
                new_seg = LineSegment(
                    Point2D(mid.x - half_d, mid.y - half_d),
                    Point2D(mid.x + half_d, mid.y + half_d),
                )
                is_manhattan = True
            elif abs(angle - 135.0) <= snap_tol:
                mid = seg.midpoint
                half_d = seg.length / (2.0 * math.sqrt(2.0))
                new_seg = LineSegment(
                    Point2D(mid.x + half_d, mid.y - half_d),
                    Point2D(mid.x - half_d, mid.y + half_d),
                )
                is_manhattan = True
            else:
                # Discard arbitrary non-orthogonal lines (stray dimension lines, section cuts, stair noise)
                continue

            if new_seg.length >= self.min_wall_len_px:
                snapped_segs.append(new_seg)
                new_thickness_map[len(snapped_segs) - 1] = thick

        # 2. Merge collinear segments
        merged_segs, merged_thickness = self._merge_collinear_runs(snapped_segs, new_thickness_map)

        # 3. Form watertight topological junctions (L-corners, T-junctions, Cross-junctions)
        noded_segs = self._node_junctions(merged_segs)

        return noded_segs, merged_thickness

    def _merge_collinear_runs(
        self,
        segments: List[LineSegment],
        thickness_map: Dict[int, float],
    ) -> Tuple[List[LineSegment], Dict[int, float]]:
        """Merges broken collinear wall segments separated by small gaps."""
        if not segments:
            return [], {}

        merged: List[LineSegment] = []
        out_thickness: Dict[int, float] = {}
        used = [False] * len(segments)

        for i in range(len(segments)):
            if used[i]:
                continue
            used[i] = True
            current_seg = segments[i]
            current_thick = thickness_map.get(i, 12.0)
            thick_samples = [current_thick]

            extended = True
            while extended:
                extended = False
                for j in range(len(segments)):
                    if used[j]:
                        continue
                    other_seg = segments[j]
                    
                    # Check collinearity and proximity
                    if self._can_merge(current_seg, other_seg):
                        used[j] = True
                        current_seg = self._combine_collinear(current_seg, other_seg)
                        thick_samples.append(thickness_map.get(j, 12.0))
                        extended = True

            merged.append(current_seg)
            out_thickness[len(merged) - 1] = float(np.mean(thick_samples))

        return merged, out_thickness

    def _can_merge(self, seg1: LineSegment, seg2: LineSegment) -> bool:
        """Returns True if two segments lie along the same line and are within collinear gap distance."""
        # Angle similarity
        a1 = seg1.angle % 180.0
        a2 = seg2.angle % 180.0
        diff = abs(a1 - a2)
        if diff > 6.0 and abs(diff - 180.0) > 6.0:
            return False

        # Horizontal check
        if seg1.is_horizontal() and seg2.is_horizontal():
            if abs(seg1.start.y - seg2.start.y) > self.collinear_max_dist_px:
                return False
            min1_x, max1_x = min(seg1.start.x, seg1.end.x), max(seg1.start.x, seg1.end.x)
            min2_x, max2_x = min(seg2.start.x, seg2.end.x), max(seg2.start.x, seg2.end.x)
            gap = max(0.0, max(min1_x, min2_x) - min(max1_x, max2_x))
            return gap <= self.collinear_max_gap_px

        # Vertical check
        if seg1.is_vertical() and seg2.is_vertical():
            if abs(seg1.start.x - seg2.start.x) > self.collinear_max_dist_px:
                return False
            min1_y, max1_y = min(seg1.start.y, seg1.end.y), max(seg1.start.y, seg1.end.y)
            min2_y, max2_y = min(seg2.start.y, seg2.end.y), max(seg2.start.y, seg2.end.y)
            gap = max(0.0, max(min1_y, min2_y) - min(max1_y, max2_y))
            return gap <= self.collinear_max_gap_px

        # General distance check
        p_dist1 = seg1.distance_to_point(seg2.start)
        p_dist2 = seg1.distance_to_point(seg2.end)
        return min(p_dist1, p_dist2) <= self.collinear_max_dist_px

    def _combine_collinear(self, seg1: LineSegment, seg2: LineSegment) -> LineSegment:
        """Combines two collinear segments into a single bounding segment."""
        pts = [seg1.start, seg1.end, seg2.start, seg2.end]
        if seg1.is_horizontal():
            pts_sorted = sorted(pts, key=lambda p: p.x)
            avg_y = (seg1.start.y + seg2.start.y) / 2.0
            return LineSegment(Point2D(pts_sorted[0].x, avg_y), Point2D(pts_sorted[-1].x, avg_y))
        elif seg1.is_vertical():
            pts_sorted = sorted(pts, key=lambda p: p.y)
            avg_x = (seg1.start.x + seg2.start.x) / 2.0
            return LineSegment(Point2D(avg_x, pts_sorted[0].y), Point2D(avg_x, pts_sorted[-1].y))
        else:
            # Sort along principal direction
            dx = seg1.end.x - seg1.start.x
            dy = seg1.end.y - seg1.start.y
            pts_sorted = sorted(pts, key=lambda p: p.x * dx + p.y * dy)
            return LineSegment(pts_sorted[0], pts_sorted[-1])

    @staticmethod
    def _axis_of(seg: LineSegment) -> Optional[str]:
        """'h', 'v', or None -- the axis a snapped segment lies on."""
        dx = abs(seg.end.x - seg.start.x)
        dy = abs(seg.end.y - seg.start.y)
        if dy <= 1e-6 and dx > 1e-6:
            return "h"
        if dx <= 1e-6 and dy > 1e-6:
            return "v"
        return None

    def _node_junctions(self, segments: List[LineSegment]) -> List[LineSegment]:
        """Snaps endpoints to shared junction nodes WITHOUT breaking axis alignment.

        This step used to undo the Manhattan snapping that precedes it. Endpoints were moved to
        a cluster centroid in any direction, by up to snap_distance_px, which both tilted the
        segment and dragged it off the wall it was tracing -- 26% of output walls came out
        non-orthogonal, and centrelines sat parallel to the wall bands instead of on them.

        A junction only ever needs the endpoint to travel ALONG the wall: a horizontal wall
        extends or trims in x while keeping its y, and vice versa. That closes corners and
        T-junctions while leaving orientation and offset untouched.
        """
        if not segments:
            return []

        axes = [self._axis_of(seg) for seg in segments]

        vertices: List[Point2D] = []
        for seg in segments:
            vertices.append(seg.start)
            vertices.append(seg.end)

        clustered_pts: List[Point2D] = []
        cluster_map: Dict[int, Point2D] = {}
        for i, v in enumerate(vertices):
            found = False
            for c_pt in clustered_pts:
                if v.distance_to(c_pt) <= self.snap_distance_px:
                    cluster_map[i] = c_pt
                    found = True
                    break
            if not found:
                clustered_pts.append(Point2D(v.x, v.y))
                cluster_map[i] = clustered_pts[-1]

        def constrain(original: Point2D, target: Point2D, axis: Optional[str]) -> Point2D:
            if axis == "h":
                return Point2D(target.x, original.y)   # slide along the wall, hold the offset
            if axis == "v":
                return Point2D(original.x, target.y)
            return target

        noded: List[LineSegment] = []
        noded_axes: List[Optional[str]] = []
        for s_idx, seg in enumerate(segments):
            axis = axes[s_idx]
            start_v = constrain(seg.start, cluster_map[s_idx * 2], axis)
            end_v = constrain(seg.end, cluster_map[s_idx * 2 + 1], axis)
            if start_v.distance_to(end_v) >= self.min_wall_len_px:
                noded.append(LineSegment(start_v, end_v))
                noded_axes.append(axis)

        # T-junctions: an endpoint near another wall's interior extends onto it, again only
        # along its own axis.
        final_segs: List[LineSegment] = []
        for i, seg in enumerate(noded):
            axis = noded_axes[i]
            p1, p2 = seg.start, seg.end
            for j, other in enumerate(noded):
                if i == j:
                    continue
                if 0.5 < other.distance_to_point(p1) <= self.snap_distance_px:
                    proj = self._project_point_on_segment(p1, other)
                    if proj:
                        p1 = constrain(p1, proj, axis)
                if 0.5 < other.distance_to_point(p2) <= self.snap_distance_px:
                    proj = self._project_point_on_segment(p2, other)
                    if proj:
                        p2 = constrain(p2, proj, axis)
            if p1.distance_to(p2) >= self.min_wall_len_px:
                final_segs.append(LineSegment(p1, p2))

        return final_segs

    def _project_point_on_segment(self, pt: Point2D, seg: LineSegment) -> Optional[Point2D]:
        """Projects a point onto a line segment if the projection lies strictly within the segment bounds."""
        x1, y1 = seg.start.x, seg.start.y
        x2, y2 = seg.end.x, seg.end.y
        dx = x2 - x1
        dy = y2 - y1
        length_sq = dx * dx + dy * dy
        if length_sq < 1e-6:
            return None
        t = max(0.0, min(1.0, ((pt.x - x1) * dx + (pt.y - y1) * dy) / length_sq))
        # Ensure projection is inside segment interior (not at existing endpoints)
        if 0.05 < t < 0.95:
            return Point2D(x1 + t * dx, y1 + t * dy)
        return None


class PlanarGraphEngine:
    """Builds a planar topology graph and extracts closed watertight room polygons via cycle basis."""

    def __init__(self, min_room_area_m2: float = 1.5, max_room_area_m2: float = 300.0):
        self.min_room_area_m2 = min_room_area_m2
        self.max_room_area_m2 = max_room_area_m2

    def extract_rooms(
        self,
        walls: List[Wall],
        scale: ScaleInfo,
        image_shape: Tuple[int, int],
    ) -> List[Room]:
        """Extracts closed rooms by finding connected cycles in the wall planar graph."""
        if not walls:
            return []

        h, w = image_shape[:2]
        wall_canvas = np.zeros((h, w), dtype=np.uint8)

        # Draw all wall centerlines on binary raster
        for wall in walls:
            p1 = (int(round(wall.centerline.start.x)), int(round(wall.centerline.start.y)))
            p2 = (int(round(wall.centerline.end.x)), int(round(wall.centerline.end.y)))
            thick_px = max(2, int(round(wall.thickness / scale.units_per_pixel)))
            cv2.line(wall_canvas, p1, p2, 255, thick_px)

        # Invert to find enclosed room cavities
        cavities = cv2.bitwise_not(wall_canvas)

        # Find connected components of room cavities
        contours, hierarchy = cv2.findContours(cavities, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        rooms: List[Room] = []
        room_idx = 1

        for i, cnt in enumerate(contours):
            area_px = cv2.contourArea(cnt)
            area_m2 = area_px * (scale.units_per_pixel ** 2)

            # Filter out external background and tiny noise pockets
            if self.min_room_area_m2 <= area_m2 <= self.max_room_area_m2:
                # Check if contour touches image border (external cavity)
                x, y, cw, ch = cv2.boundingRect(cnt)
                if x <= 5 or y <= 5 or (x + cw) >= w - 5 or (y + ch) >= h - 5:
                    continue

                # Approximate contour to clean polygon
                peri = cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, 0.015 * peri, True)

                poly_pts = [Point2D(float(pt[0][0]), float(pt[0][1])) for pt in approx]
                if len(poly_pts) >= 3:
                    room_name = f"Room {room_idx}"
                    rooms.append(
                        Room(
                            id=f"room_{room_idx}",
                            name=room_name,
                            boundary=poly_pts,
                            centroid=Point2D(float(x + cw / 2), float(y + ch / 2)),
                            area=area_m2,
                            perimeter=float(peri * scale.units_per_pixel),
                        )
                    )
                    room_idx += 1

        return rooms


class SDFVectorizer:
    """High-level Vectorization Engine combining SDF Distance Fields, Manhattan Regularization, and Planar Topology."""

    # A line-weight threshold is accepted only if the geometry it keeps still accounts for this
    # fraction of total drawn length. Measured on the sample corpus, the Otsu split retains
    # 11-17% -- it cuts into the building itself -- while 0.6x the measured wall thickness
    # retains 36-85%. The floor sits between the two so the aggressive cut is rejected in favour
    # of the milder one rather than being taken on trust.
    MIN_RETAINED_LENGTH_FRAC = 0.25

    def __init__(
        self,
        orthogonal_tolerance_deg: float = 10.0,
        snap_distance_px: float = 20.0,
        collinear_max_gap_px: float = 35.0,
        min_wall_len_px: float = 18.0,
    ):
        self.sdf = SDFField()
        self.regularizer = ManhattanContourRegularizer(
            orthogonal_tolerance_deg=orthogonal_tolerance_deg,
            snap_distance_px=snap_distance_px,
            collinear_max_gap_px=collinear_max_gap_px,
            min_wall_len_px=min_wall_len_px,
        )
        self.graph_engine = PlanarGraphEngine()

    @staticmethod
    def _line_weight_threshold(
        thicknesses: List[float],
        lengths: List[float],
        bins: int = 64,
    ) -> Optional[float]:
        """Otsu split of a length-weighted stroke-thickness histogram, or None if unimodal.

        Architectural drawings use two pen weights inside the plan: heavy for walls, light for
        furniture, fixtures and annotation. That makes the thickness distribution bimodal, so the
        cut can be measured from the drawing itself.

        Deriving it instead from FeatureDetector.estimate_wall_thickness does not work: that
        takes the 25th percentile of skeleton thickness, which on a sheet dominated by thin
        annotation measures the annotation, and it bottoms out at its own 4.0px clamp -- which is
        exactly what it returned for two of the four sample sheets.
        """
        if len(thicknesses) < 8:
            return None

        t = np.asarray(thicknesses, dtype=np.float64)
        w = np.asarray(lengths, dtype=np.float64)
        w = np.clip(w, 1e-6, None)

        lo, hi = float(t.min()), float(t.max())
        if hi - lo < 1e-3:
            return None

        hist, edges = np.histogram(t, bins=bins, range=(lo, hi), weights=w)
        total = hist.sum()
        if total <= 0:
            return None

        prob = hist / total
        centres = (edges[:-1] + edges[1:]) / 2.0
        omega = np.cumsum(prob)
        mu = np.cumsum(prob * centres)
        mu_total = mu[-1]

        denom = omega * (1.0 - omega)
        with np.errstate(divide="ignore", invalid="ignore"):
            variance = np.where(denom > 1e-12, (mu_total * omega - mu) ** 2 / denom, 0.0)

        best = int(np.argmax(variance))
        if variance[best] <= 0:
            return None

        # A real split needs mass on both sides; otherwise the population is one pen weight.
        if omega[best] < 0.05 or omega[best] > 0.95:
            return None

        return float(centres[best])

    def vectorize(
        self,
        binary_mask: np.ndarray,
        geometry_mask: np.ndarray,
        scale: ScaleInfo,
        wall_thickness_px: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Vectorizes a binary floor plan drawing into watertight CAD walls and rooms.

        wall_thickness_px is the measured typical wall thickness. Architectural drawings use a
        line-weight hierarchy -- walls are drawn heavier than furniture, fixtures, leader lines
        and dimension lines -- and the medial axis carries each ridge's own thickness, so that
        convention is directly measurable. Without it every bed, kitchen table, wardrobe and
        dimension leader inside the plan becomes a wall: overlaying the output on the villa
        sample, every segment thinner than the median was furniture or an annotation line.
        """
        h, w = binary_mask.shape[:2]

        # 1. Compute Euclidean Distance Transform (SDF)
        dist_transform = self.sdf.compute_distance_transform(binary_mask)

        # 2. Extract continuous medial axis ridges with thickness
        ridge_mask, raw_segments, thickness_map = self.sdf.extract_medial_axis_ridges(
            dist_transform, geometry_mask
        )

        # 3. Regularize geometry with Manhattan Energy Minimization
        snapped_segments, regularized_thickness = self.regularizer.regularize_segments(
            raw_segments, thickness_map
        )

        # 4. Construct Wall entities with physical scale, keeping only wall-weight strokes.
        candidates = []
        for idx, seg in enumerate(snapped_segments):
            candidates.append((seg, regularized_thickness.get(idx, 14.0)))

        # Prefer a threshold measured from this drawing's own two pen weights.
        # Two independent estimates of where wall weight begins, and they fail in opposite
        # directions: the measured estimate bottoms out at its 4.0px clamp on sheets whose
        # linework is mostly annotation, while the Otsu split lands too low on sheets whose
        # pen weights are close together. Taking the stricter of the two covers both.
        otsu = self._line_weight_threshold(
            [t for _, t in candidates], [seg.length for seg, _ in candidates]
        )
        from_estimate = 0.6 * wall_thickness_px if (wall_thickness_px and wall_thickness_px > 1.0) else None

        # Try the stricter cut first and step down if it would gut the drawing, rather than
        # abandoning filtering altogether. Refusing a bad threshold must not mean keeping every
        # furniture outline; a bad estimate must never do what the binarization bug did and
        # delete the plan before it reaches the exporter.
        labelled = [(v, name) for v, name in ((otsu, "otsu"), (from_estimate, "estimate")) if v is not None]
        labelled.sort(reverse=True)

        # Judge a candidate threshold by the drawing length it keeps, not the segment count.
        # Furniture and annotation are many and short; walls are few and long, so a count-based
        # floor happily accepts a cut that deletes the building and keeps the chairs.
        total_length = sum(seg.length for seg, _ in candidates) or 1.0
        kept = candidates
        min_thickness_px = 0.0
        threshold_source = "none"
        thickness_filter_applied = False

        for value, name in labelled:
            trial = [(seg, t) for seg, t in candidates if t >= value]
            if len(trial) < 4:
                continue
            retained_length = sum(seg.length for seg, _ in trial) / total_length
            if retained_length >= self.MIN_RETAINED_LENGTH_FRAC:
                kept = trial
                min_thickness_px = value
                threshold_source = name
                thickness_filter_applied = True
                break

        walls: List[Wall] = []
        for idx, (seg, thick_px) in enumerate(kept):
            thick_m = thick_px * scale.units_per_pixel
            wall_type = WallType.EXTERIOR if thick_m >= 0.18 else WallType.INTERIOR
            wall = Wall(
                id=f"wall_{idx+1}",
                centerline=seg,
                thickness=thick_m,
                thickness_px=thick_px,
                wall_type=wall_type,
            )
            wall.generate_boundary()
            walls.append(wall)

        # 5. Extract closed watertight room polygons
        rooms = self.graph_engine.extract_rooms(walls, scale, (h, w))

        return {
            "walls": walls,
            "rooms": rooms,
            "ridge_mask": ridge_mask,
            "dist_transform": dist_transform,
            "raw_segments_count": len(raw_segments),
            "snapped_walls_count": len(walls),
            "thickness_filter_px": round(min_thickness_px, 2),
            "thickness_filter_source": threshold_source,
            "thickness_filter_applied": thickness_filter_applied,
            "discarded_light_strokes": len(candidates) - len(kept),
            "rooms_count": len(rooms),
        }
