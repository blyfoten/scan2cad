"""Geometric vectorizer: orthogonal snapping, collinear merging, double-wall pairing, and room detection."""

from __future__ import annotations
import math
from typing import List, Tuple, Dict, Any, Optional, Set
import numpy as np
import networkx as nx
from shapely.geometry import LineString, MultiLineString, Polygon, Point
from shapely.ops import polygonize, unary_union

from scan2cad.models import (
    Point2D,
    LineSegment,
    Wall,
    WallType,
    Opening,
    OpeningType,
    Room,
    ScaleInfo,
)


class GeometricVectorizer:
    """Cleans up raw detected lines, enforces architectural orthogonality, resolves junctions, and builds rooms."""

    def __init__(
        self,
        orthogonal_snap_deg: float = 8.0,
        endpoint_snap_dist_px: float = 20.0,
        collinear_max_gap_px: float = 40.0,
        collinear_max_dist_px: float = 12.0,
        min_wall_len_px: float = 30.0,
    ):
        self.orthogonal_snap_deg = orthogonal_snap_deg
        self.endpoint_snap_dist_px = endpoint_snap_dist_px
        self.collinear_max_gap_px = collinear_max_gap_px
        self.collinear_max_dist_px = collinear_max_dist_px
        self.min_wall_len_px = min_wall_len_px

    def snap_to_orthogonal(self, segment: LineSegment) -> LineSegment:
        """Snaps line segment to exact horizontal (0°), vertical (90°), or 45° angle if close."""
        p1 = segment.start
        p2 = segment.end
        dx = p2.x - p1.x
        dy = p2.y - p1.y
        length = math.hypot(dx, dy)

        if length < 1e-3:
            return segment

        angle_deg = math.degrees(math.atan2(dy, dx)) % 180

        # Check horizontal (0° or 180°)
        if angle_deg <= self.orthogonal_snap_deg or angle_deg >= 180 - self.orthogonal_snap_deg:
            avg_y = (p1.y + p2.y) / 2.0
            return LineSegment(Point2D(min(p1.x, p2.x), avg_y), Point2D(max(p1.x, p2.x), avg_y))

        # Check vertical (90°)
        if abs(angle_deg - 90.0) <= self.orthogonal_snap_deg:
            avg_x = (p1.x + p2.x) / 2.0
            return LineSegment(Point2D(avg_x, min(p1.y, p2.y)), Point2D(avg_x, max(p1.y, p2.y)))

        # Check 45° / 135°
        if abs(angle_deg - 45.0) <= self.orthogonal_snap_deg:
            mid = segment.midpoint
            half_d = length / (2.0 * math.sqrt(2.0))
            return LineSegment(
                Point2D(mid.x - half_d, mid.y - half_d),
                Point2D(mid.x + half_d, mid.y + half_d),
            )
        elif abs(angle_deg - 135.0) <= self.orthogonal_snap_deg:
            mid = segment.midpoint
            half_d = length / (2.0 * math.sqrt(2.0))
            return LineSegment(
                Point2D(mid.x + half_d, mid.y - half_d),
                Point2D(mid.x - half_d, mid.y + half_d),
            )

        return segment

    def merge_1d_lines(
        self,
        lines: List[Tuple[float, float, float, float]],
        pos_tol: float = 12.0,
        gap_tol: float = 40.0,
    ) -> List[Tuple[float, float, float]]:
        """Merges 1D collinear line intervals.
        lines: list of (min_coord, max_coord, orthogonal_pos, length)
        Returns:
            list of (start, end, pos)
        """
        if not lines:
            return []

        clusters: List[Dict[str, Any]] = []
        for l in sorted(lines, key=lambda x: x[2]):
            found = False
            for c in clusters:
                if abs(c["pos"] - l[2]) <= pos_tol:
                    c["lines"].append(l)
                    # Update weighted pos
                    c["pos"] = sum(x[2] * x[3] for x in c["lines"]) / sum(x[3] for x in c["lines"])
                    found = True
                    break
            if not found:
                clusters.append({"pos": l[2], "lines": [l]})

        merged: List[Tuple[float, float, float]] = []
        for c in clusters:
            pos = c["pos"]
            intervals = sorted([(l[0], l[1]) for l in c["lines"]], key=lambda x: x[0])
            cur_start, cur_end = intervals[0]
            for n_start, n_end in intervals[1:]:
                if n_start <= cur_end + gap_tol:
                    cur_end = max(cur_end, n_end)
                else:
                    if cur_end - cur_start >= self.min_wall_len_px:
                        merged.append((cur_start, cur_end, pos))
                    cur_start, cur_end = n_start, n_end
            if cur_end - cur_start >= self.min_wall_len_px:
                merged.append((cur_start, cur_end, pos))

        return merged

    def pair_double_walls(
        self,
        merged_lines: List[Tuple[float, float, float]],
        min_gap: float = 4.0,
        max_gap: float = 30.0,
    ) -> List[Tuple[float, float, float, float]]:
        """Pairs parallel double-line walls to extract accurate centerlines and thickness.
        Returns:
            list of (start, end, center_pos, thickness_px)
        """
        paired = []
        used = [False] * len(merged_lines)

        for i in range(len(merged_lines)):
            if used[i]:
                continue
            s1, e1, p1 = merged_lines[i]
            best_j = -1
            best_overlap = 0.0

            for j in range(len(merged_lines)):
                if i == j or used[j]:
                    continue
                s2, e2, p2 = merged_lines[j]
                dist = abs(p1 - p2)
                if min_gap <= dist <= max_gap:
                    overlap = max(0.0, min(e1, e2) - max(s1, s2))
                    if overlap > best_overlap and overlap > 20.0:
                        best_overlap = overlap
                        best_j = j

            if best_j != -1:
                s2, e2, p2 = merged_lines[best_j]
                center_pos = (p1 + p2) / 2.0
                thick = abs(p1 - p2)
                start = min(s1, s2)
                end = max(e1, e2)
                paired.append((start, end, center_pos, thick))
                used[i] = True
                used[best_j] = True
            else:
                paired.append((s1, e1, p1, 12.0))
                used[i] = True

        return paired

    def build_wall_topology(self, segments: List[LineSegment]) -> List[LineSegment]:
        """Snaps endpoints together and merges wall lines into clean continuous runs."""
        h_lines: List[Tuple[float, float, float, float]] = []
        v_lines: List[Tuple[float, float, float, float]] = []
        other_lines: List[LineSegment] = []

        for s in segments:
            deg = s.angle
            dx = s.end.x - s.start.x
            dy = s.end.y - s.start.y
            length = math.hypot(dx, dy)

            if length < 15.0:
                continue

            if deg <= self.orthogonal_snap_deg or deg >= 180 - self.orthogonal_snap_deg:
                min_x = min(s.start.x, s.end.x)
                max_x = max(s.start.x, s.end.x)
                avg_y = (s.start.y + s.end.y) / 2.0
                h_lines.append((min_x, max_x, avg_y, length))
            elif abs(deg - 90.0) <= self.orthogonal_snap_deg:
                min_y = min(s.start.y, s.end.y)
                max_y = max(s.start.y, s.end.y)
                avg_x = (s.start.x + s.end.x) / 2.0
                v_lines.append((min_y, max_y, avg_x, length))
            else:
                other_lines.append(s)

        # Merge intervals & pair double walls
        merged_h = self.merge_1d_lines(h_lines, pos_tol=self.collinear_max_dist_px, gap_tol=self.collinear_max_gap_px)
        merged_v = self.merge_1d_lines(v_lines, pos_tol=self.collinear_max_dist_px, gap_tol=self.collinear_max_gap_px)

        paired_h = self.pair_double_walls(merged_h)
        paired_v = self.pair_double_walls(merged_v)

        final_segments: List[LineSegment] = []
        for s, e, p, th in paired_h:
            final_segments.append(LineSegment(Point2D(s, p), Point2D(e, p)))
        for s, e, p, th in paired_v:
            final_segments.append(LineSegment(Point2D(p, s), Point2D(p, e)))
        for o in other_lines:
            final_segments.append(o)

        # Snap intersecting T-junctions and L-corners
        for i in range(len(final_segments)):
            for j in range(len(final_segments)):
                if i == j:
                    continue
                s1 = final_segments[i]
                s2 = final_segments[j]

                # Check if s1 is horizontal and s2 is vertical
                if s1.is_horizontal() and s2.is_vertical():
                    hy = s1.start.y
                    vx = s2.start.x

                    # Check if s1 endpoint is near vertical line s2
                    if abs(s1.start.x - vx) <= self.endpoint_snap_dist_px and min(s2.start.y, s2.end.y) - 10 <= hy <= max(s2.start.y, s2.end.y) + 10:
                        s1.start = Point2D(vx, hy)
                    if abs(s1.end.x - vx) <= self.endpoint_snap_dist_px and min(s2.start.y, s2.end.y) - 10 <= hy <= max(s2.start.y, s2.end.y) + 10:
                        s1.end = Point2D(vx, hy)

                    # Check if s2 endpoint is near horizontal line s1
                    if abs(s2.start.y - hy) <= self.endpoint_snap_dist_px and min(s1.start.x, s1.end.x) - 10 <= vx <= max(s1.start.x, s1.end.x) + 10:
                        s2.start = Point2D(vx, hy)
                    if abs(s2.end.y - hy) <= self.endpoint_snap_dist_px and min(s1.start.x, s1.end.x) - 10 <= vx <= max(s1.start.x, s1.end.x) + 10:
                        s2.end = Point2D(vx, hy)

        return final_segments

    def create_walls(
        self,
        centerlines: List[LineSegment],
        exterior_thick_px: float,
        interior_thick_px: float,
        scale: ScaleInfo,
    ) -> List[Wall]:
        """Creates parametric Wall entities with thickness and boundary polygons."""
        walls: List[Wall] = []
        m_per_px = scale.units_per_pixel

        if not centerlines:
            return []

        min_x = min(min(s.start.x, s.end.x) for s in centerlines)
        max_x = max(max(s.start.x, s.end.x) for s in centerlines)
        min_y = min(min(s.start.y, s.end.y) for s in centerlines)
        max_y = max(max(s.start.y, s.end.y) for s in centerlines)

        bbox_margin = 0.15 * max(max_x - min_x, max_y - min_y)

        for i, cl in enumerate(centerlines):
            mid = cl.midpoint
            is_near_perimeter = (
                mid.x - min_x < bbox_margin
                or max_x - mid.x < bbox_margin
                or mid.y - min_y < bbox_margin
                or max_y - mid.y < bbox_margin
            )

            if is_near_perimeter and cl.length > 50.0:
                wall_type = WallType.EXTERIOR
                thick_px = max(16.0, exterior_thick_px)
                thick_real = thick_px * m_per_px
            else:
                wall_type = WallType.INTERIOR
                thick_px = max(10.0, interior_thick_px)
                thick_real = thick_px * m_per_px

            # Real-world architectural bounds
            if thick_real < 0.10:
                thick_real = 0.15 if wall_type == WallType.INTERIOR else 0.25
            elif thick_real > 0.60:
                thick_real = 0.20 if wall_type == WallType.INTERIOR else 0.30

            wall = Wall(
                id=f"WALL_{i+1:03d}",
                centerline=cl,
                thickness=thick_real,
                thickness_px=thick_px,
                wall_type=wall_type,
            )
            wall.generate_boundary()
            walls.append(wall)

        return walls

    def detect_rooms(self, walls: List[Wall], scale: ScaleInfo) -> List[Room]:
        """Finds closed room polygons from the wall planar graph and computes real floor areas."""
        lines = []
        for w in walls:
            s, e = w.centerline.start, w.centerline.end
            lines.append(LineString([(s.x, s.y), (e.x, e.y)]))

        if not lines:
            return []

        multi_line = MultiLineString(lines)
        noded_lines = unary_union(multi_line)
        polygons = list(polygonize(noded_lines))

        rooms: List[Room] = []
        m_per_px = scale.units_per_pixel
        area_scale = m_per_px * m_per_px

        default_names = ["KÖK/VARDAGSRUM", "SOV/ARB.RUM", "ENTRÉ", "WC/D", "TM", "HALLWAY", "BEDROOM 2"]
        room_idx = 0

        for poly in polygons:
            area_px = poly.area
            real_area_m2 = area_px * area_scale

            if 2.5 <= real_area_m2 <= 180.0:
                coords = list(poly.exterior.coords)
                boundary_pts = [Point2D(c[0], c[1]) for c in coords]
                c_pt = poly.centroid
                centroid = Point2D(c_pt.x, c_pt.y)
                perimeter_m = poly.length * m_per_px

                name = default_names[room_idx % len(default_names)]
                rooms.append(
                    Room(
                        id=f"ROOM_{room_idx+1:02d}",
                        name=name,
                        boundary=boundary_pts,
                        centroid=centroid,
                        area=real_area_m2,
                        perimeter=perimeter_m,
                    )
                )
                room_idx += 1

        return rooms
