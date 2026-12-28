"""Direct vector-PDF -> parametric `Scene` extractor.

Operates directly on exact floating-point PDF geometry (`Page.vector_paths`) instead of
rasterizing vector linework back into pixels. Supports:
- Filled wall polygons/rectangles AND parallel opposing double-line walls at ANY angle (0°, 90°, 45°, …);
- Exact door swing detection from PDF cubic Bezier arcs + straight leaf segments;
- Exact window detection from parallel glass strokes along exterior walls;
- Automatic filtering of dashed lines (furniture, overhead beams, hidden lines) onto `A-OVRIGT`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from scan2cad.cad.raster import Page, VectorPath, Word
from scan2cad.cad.scale import Scale
from scan2cad.cad.scene import ScalePrior, Scene


@dataclass
class _Seg:
    p0: np.ndarray  # (2,) float64 px
    p1: np.ndarray  # (2,) float64 px
    u: np.ndarray  # unit direction (cos, sin) with theta in [0, pi)
    n: np.ndarray  # unit left-normal (-sin, cos)
    theta: float  # angle in [0, pi)
    t0: float  # projection along u
    t1: float  # projection along u (t1 >= t0)
    d: float  # signed perpendicular coordinate along n
    width_pt: float

    @property
    def length(self) -> float:
        return self.t1 - self.t0


@dataclass
class VecWall:
    a_px: tuple[float, float]
    b_px: tuple[float, float]
    thickness_px: float
    exterior: bool = False
    outer_sign: int = 0  # +1 = left of a->b is outside (image coords), -1 = right
    openings: list[VecOpening] = field(default_factory=list)

    @property
    def length(self) -> float:
        return math.dist(self.a_px, self.b_px)

    @property
    def direction(self) -> tuple[float, float]:
        L = max(self.length, 1e-6)
        return (self.b_px[0] - self.a_px[0]) / L, (self.b_px[1] - self.a_px[1]) / L

    def polygon_px(self) -> Polygon:
        return LineString([self.a_px, self.b_px]).buffer(self.thickness_px / 2.0, cap_style="square", join_style="mitre")


@dataclass
class VecOpening:
    kind: str  # "door" | "window" | "sliding_door" | "opening"
    c0_px: float  # offset along wall from a_px
    c1_px: float
    side: int = 1  # +1 = left of a->b in image coords, -1 = right
    hinge_lo: bool = True
    frame_px: float | None = None  # measured jamb frame (karm) width per side, px
    leaf_px: float | None = None  # exact door leaf / swing arc radius, px


@dataclass
class _DoorArc:
    hinge: np.ndarray  # (2,) px
    leaf_end: np.ndarray  # (2,) px
    closed_end: np.ndarray  # (2,) px
    radius: float


@dataclass
class VectorExtractResult:
    walls: list[VecWall]
    footprint_mask: np.ndarray
    wall_pens: set[float]
    other_lines_px: list[np.ndarray]
    note: str


def _make_seg(p0: np.ndarray, p1: np.ndarray, width_pt: float) -> _Seg | None:
    dx, dy = float(p1[0] - p0[0]), float(p1[1] - p0[1])
    L = math.hypot(dx, dy)
    if L < 1.5:
        return None
    theta = math.atan2(dy, dx) % math.pi
    if theta > math.pi - 1e-4:
        theta = 0.0
    u = np.array([math.cos(theta), math.sin(theta)], dtype=float)
    n = np.array([-u[1], u[0]], dtype=float)
    t0 = float(np.dot(p0, u))
    t1 = float(np.dot(p1, u))
    if t1 < t0:
        p0, p1 = p1, p0
        t0, t1 = t1, t0
    d = float(np.dot(p0, n))
    return _Seg(p0.copy(), p1.copy(), u, n, theta, t0, t1, d, width_pt)


def _merge_collinear_segs(segs: list[_Seg], d_tol: float = 1.5, gap_tol: float = 2.0) -> list[_Seg]:
    """Merge collinear segments of matching angle that touch or overlap."""
    if not segs:
        return []
    # Bin by quantized angle (1-degree bins)
    bins: dict[int, list[_Seg]] = {}
    for s in segs:
        b = int(round(math.degrees(s.theta))) % 180
        bins.setdefault(b, []).append(s)
    out: list[_Seg] = []
    for _, grp in bins.items():
        grp.sort(key=lambda s: (round(s.d / max(d_tol, 0.5)), s.t0))
        merged: list[_Seg] = []
        for s in grp:
            placed = False
            for m in reversed(merged):
                if abs(m.d - s.d) <= d_tol and s.t0 <= m.t1 + gap_tol:
                    if s.t1 > m.t1:
                        m.t1 = s.t1
                        m.p1 = m.u * m.t1 + m.n * m.d
                    if s.t0 < m.t0:
                        m.t0 = s.t0
                        m.p0 = m.u * m.t0 + m.n * m.d
                    placed = True
                    break
                if abs(m.d - s.d) > 3 * d_tol:
                    break
            if not placed:
                merged.append(s)
        out.extend(merged)
    return out


def _extract_filled_walls(
    vpaths: list[VectorPath],
    min_t_px: float,
    max_t_px: float,
    region: tuple[float, float, float, float] | None,
) -> list[VecWall]:
    """Extract walls drawn as solid dark/grey filled polygons or rectangles."""
    walls: list[VecWall] = []
    for vp in vpaths:
        if not vp.filled or vp.dashed or vp.is_curve:
            continue
        if vp.fill_gray is not None and vp.fill_gray > 0.88:
            continue  # white fill (masking / background)
        pts = vp.pts
        if len(pts) < 4:
            continue
        mx, my = float(pts[:, 0].mean()), float(pts[:, 1].mean())
        if region and not (region[0] <= mx <= region[2] and region[1] <= my <= region[3]):
            continue
        # Fit minimum-area rotated rectangle (works for any wall angle!).
        rect = cv2.minAreaRect(pts.astype(np.float32))
        (cx, cy), (rw, rh), ang_deg = rect
        t_px, length_px = (rw, rh) if rw <= rh else (rh, rw)
        if not (min_t_px <= t_px <= max_t_px and length_px >= max(1.15 * t_px, 8.0)):
            continue
        # Verify the polygon actually fills most of its bounding rectangle (reject L-shapes/triangles).
        area_rect = max(rw * rh, 1.0)
        poly = Polygon(pts)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.area / area_rect < 0.78:
            continue
        rad = math.radians(ang_deg + (90.0 if rw <= rh else 0.0))
        ux, uy = math.cos(rad), math.sin(rad)
        half_l = length_px / 2.0
        a = (cx - ux * half_l, cy - uy * half_l)
        b = (cx + ux * half_l, cy + uy * half_l)
        walls.append(VecWall(a, b, float(t_px)))
    return walls


def _auto_wall_pens(vpaths: list[VectorPath], min_len_px: float) -> set[float] | None:
    """Select structural wall pen widths automatically when the user/agent did not specify `wall_pens`.

    CAD PDFs typically draw outer/inner wall faces with thicker pens (e.g. 0.72–1.44 pt) and
    dimension lines, ticks, hatching and text boxes with thin pens (0.18–0.35 pt). We also filter
    out AutoCAD SHX stroke-font text pens (>80% tiny glyph strokes shorter than `min_len_px`).
    """
    pen_stats: dict[float, list[float]] = {}  # width_pt -> [count_total, count_long, total_len]
    for vp in vpaths:
        if not vp.stroked or vp.dashed or vp.is_curve or vp.width_pt <= 0:
            continue
        pts = vp.pts
        if len(pts) < 2:
            continue
        L = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        st = pen_stats.setdefault(vp.width_pt, [0.0, 0.0, 0.0])
        st[0] += 1.0
        if L >= min_len_px:
            st[1] += 1.0
            st[2] += L
    if len(pen_stats) <= 1:
        return None
    # Candidate structural pens: >= 4 non-trivial segments, and not dominated by tiny text glyphs.
    substantial = [
        w for w, (tot, lng, _) in pen_stats.items()
        if lng >= 4 and not (tot >= 40 and lng / max(tot, 1.0) < 0.20)
    ]
    if not substantial:
        substantial = [w for w, (_, lng, _) in pen_stats.items() if lng >= 4]
    if not substantial:
        return None
    max_w = max(substantial)
    chosen = {w for w in substantial if w >= 0.42 * max_w}
    return chosen if chosen and len(chosen) < len(pen_stats) else None


def _extend_walls_to_corners(walls: list[VecWall], max_ext_factor: float = 1.45) -> list[VecWall]:
    """Extend wall centerlines to their exact L-corner and T-junction intersections.

    Double-line wall pairing clips each wall to the overlap of its inner and outer face lines,
    which stops `t/2` short of an L-corner centerline intersection (carving a `(t/2) x (t/2)`
    square notch out of every outer corner). Extending meeting centerlines to their intersection
    point fills every L-corner and T-junction cleanly and restores exact outer dimensions.
    """
    if len(walls) < 2:
        return walls
    # Record adjustments per wall endpoint: (wall_idx, end_is_b) -> (priority, dist, new_pt)
    # priority 0 = exterior-to-exterior (never let an offset interior wall hijack an exterior corner),
    # priority 1 = all other junctions.
    adj: dict[tuple[int, bool], tuple[int, float, tuple[float, float]]] = {}
    for i, wa in enumerate(walls):
        ua = np.array(wa.direction, dtype=float)
        pa0, pa1 = np.array(wa.a_px, dtype=float), np.array(wa.b_px, dtype=float)
        La = wa.length
        for j in range(i + 1, len(walls)):
            wb = walls[j]
            ub = np.array(wb.direction, dtype=float)
            # Only intersect non-parallel walls (cross product magnitude >= sin(15 deg)).
            det = float(ua[0] * ub[1] - ua[1] * ub[0])
            if abs(det) < 0.25:
                continue
            pb0, pb1 = np.array(wb.a_px, dtype=float), np.array(wb.b_px, dtype=float)
            Lb = wb.length
            # Solve pa0 + ta * ua = pb0 + tb * ub
            rhs = pb0 - pa0
            ta = float((rhs[0] * ub[1] - rhs[1] * ub[0]) / det)
            tb = float((rhs[0] * ua[1] - rhs[1] * ua[0]) / det)
            base_reach = max_ext_factor * max(wa.thickness_px, wb.thickness_px) + 4.0
            reach = max(base_reach, 45.0) if (not wa.exterior or not wb.exterior) else base_reach
            # Check if intersection lies within `reach` of both segments.
            if not (-reach <= ta <= La + reach and -reach <= tb <= Lb + reach):
                continue
            inter = pa0 + ta * ua
            pt = (float(inter[0]), float(inter[1]))
            prio_a = 0 if (wa.exterior and wb.exterior) else 1
            prio_b = 0 if (wb.exterior and wa.exterior) else 1
            # Extend wa if intersection is slightly past one of its endpoints (not deep inside).
            if -reach <= ta < 0.0:
                d = -ta
                cand = (prio_a, d, pt)
                if (i, False) not in adj or cand[:2] < adj[(i, False)][:2]:
                    adj[(i, False)] = cand
            elif La < ta <= La + reach:
                d = ta - La
                cand = (prio_a, d, pt)
                if (i, True) not in adj or cand[:2] < adj[(i, True)][:2]:
                    adj[(i, True)] = cand
            # Extend wb similarly if intersection is slightly past one of its endpoints.
            if -reach <= tb < 0.0:
                d = -tb
                cand = (prio_b, d, pt)
                if (j, False) not in adj or cand[:2] < adj[(j, False)][:2]:
                    adj[(j, False)] = cand
            elif Lb < tb <= Lb + reach:
                d = tb - Lb
                cand = (prio_b, d, pt)
                if (j, True) not in adj or cand[:2] < adj[(j, True)][:2]:
                    adj[(j, True)] = cand

    for (idx, is_b), (_, _, pt) in adj.items():
        w = walls[idx]
        if is_b:
            w.b_px = pt
        else:
            shift = math.dist(pt, w.a_px)
            w.a_px = pt
            for o in w.openings:
                o.c0_px += shift
                o.c1_px += shift
    return walls


def _extract_paired_walls(
    vpaths: list[VectorPath],
    min_t_px: float,
    max_t_px: float,
    min_len_px: float,
    wall_pens: set[float] | None,
    region: tuple[float, float, float, float] | None,
    words: list[Word] | None = None,
    dim_lines: list | None = None,
) -> list[VecWall]:
    """Extract double-line walls at ANY angle by pairing opposing parallel continuous stroked segments."""
    boxes = [wd.box for wd in (words or [])]
    segs: list[_Seg] = []
    for vp in vpaths:
        if not vp.stroked or vp.dashed or vp.is_curve or vp.width_pt < 0:
            continue
        if wall_pens is not None and vp.width_pt not in wall_pens:
            continue
        pts = vp.pts
        if len(pts) < 2:
            continue
        for p, q in zip(pts[:-1], pts[1:]):
            mx, my = 0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1])
            if region and not (region[0] <= mx <= region[2] and region[1] <= my <= region[3]):
                continue
            if any(b[0] - 2 <= mx <= b[2] + 2 and b[1] - 2 <= my <= b[3] + 2 for b in boxes):
                continue
            # Skip segments lying right on a detected dimension line.
            if dim_lines:
                on_dim = False
                for horiz, pos, da, db in dim_lines:
                    if horiz and abs(p[1] - pos) <= 3.5 and abs(q[1] - pos) <= 3.5 and da - 10 <= mx <= db + 10:
                        on_dim = True
                        break
                    if not horiz and abs(p[0] - pos) <= 3.5 and abs(q[0] - pos) <= 3.5 and da - 10 <= my <= db + 10:
                        on_dim = True
                        break
                if on_dim:
                    continue
            s = _make_seg(p, q, vp.width_pt)
            if s is not None and s.length >= max(4.0, 0.5 * min_t_px):
                segs.append(s)

    segs = _merge_collinear_segs(segs)
    if not segs:
        return []

    # Group by orientation (1.5 deg tolerance) so parallel segments at any angle pair cleanly.
    bins: dict[int, list[_Seg]] = {}
    for s in segs:
        b = int(round(math.degrees(s.theta))) % 180
        bins.setdefault(b, []).append(s)

    walls: list[VecWall] = []
    for _, grp in bins.items():
        grp.sort(key=lambda s: s.d)
        # For each segment, find its closest opposing partner on the +d side within [min_t_px, max_t_px].
        for i, sa in enumerate(grp):
            for j in range(i + 1, len(grp)):
                sb = grp[j]
                dist = sb.d - sa.d
                if dist < min_t_px:
                    continue
                if dist > max_t_px:
                    break
                ov0 = max(sa.t0, sb.t0)
                ov1 = min(sa.t1, sb.t1)
                ov = ov1 - ov0
                if ov < max(min_len_px, 0.8 * dist):
                    continue
                # Ensure no closer segment sits strictly between sa and sb over the same overlap span
                # (prevents pairing across a whole room or a wall+cabinet).
                blocked = False
                for k in range(i + 1, j):
                    sc = grp[k]
                    if min(sc.t1, ov1) - max(sc.t0, ov0) > 0.6 * ov:
                        # Allow thin window glass lines if pen is strictly thinner than wall pen.
                        if wall_pens is None or sc.width_pt in wall_pens:
                            blocked = True
                            break
                if blocked:
                    continue
                d_mid = 0.5 * (sa.d + sb.d)
                a = sa.u * ov0 + sa.n * d_mid
                b = sa.u * ov1 + sa.n * d_mid
                walls.append(VecWall((float(a[0]), float(a[1])), (float(b[0]), float(b[1])), float(dist)))
    return walls


def _dedup_and_merge_walls(walls: list[VecWall], tol_px: float = 2.5) -> list[VecWall]:
    """Merge collinear touching/overlapping VecWalls of matching thickness and drop duplicates."""
    if not walls:
        return []
    # Canonicalize direction to theta in [0, pi)
    normed: list[tuple[int, float, float, float, float, VecWall]] = []
    for w in walls:
        dx, dy = w.b_px[0] - w.a_px[0], w.b_px[1] - w.a_px[1]
        L = math.hypot(dx, dy)
        if L < 2.0:
            continue
        theta = math.atan2(dy, dx) % math.pi
        if theta > math.pi - 1e-4:
            theta = 0.0
        u = np.array([math.cos(theta), math.sin(theta)])
        n = np.array([-u[1], u[0]])
        ta, tb = float(np.dot(w.a_px, u)), float(np.dot(w.b_px, u))
        if tb < ta:
            w = VecWall(w.b_px, w.a_px, w.thickness_px, w.exterior, -w.outer_sign)
            ta, tb = tb, ta
        d = float(np.dot(w.a_px, n))
        ang_bin = int(round(math.degrees(theta))) % 180
        normed.append((ang_bin, d, ta, tb, w.thickness_px, w))

    normed.sort(key=lambda it: (it[0], round(it[1] / tol_px), round(it[4] / tol_px), it[2]))
    merged: list[tuple[int, float, float, float, float, np.ndarray, np.ndarray]] = []
    for ang_bin, d, ta, tb, t_px, w in normed:
        rad = math.radians(ang_bin)
        u = np.array([math.cos(rad), math.sin(rad)])
        n = np.array([-u[1], u[0]])
        joined = False
        for idx in range(len(merged) - 1, -1, -1):
            ma, md, m0, m1, mt, mu, mn = merged[idx]
            if ma != ang_bin:
                break
            if abs(md - d) <= tol_px and abs(mt - t_px) <= max(tol_px, 0.15 * mt) and ta <= m1 + max(tol_px, 0.5 * mt):
                merged[idx] = (ma, 0.5 * (md + d), min(m0, ta), max(m1, tb), 0.5 * (mt + t_px), mu, mn)
                joined = True
                break
        if not joined:
            merged.append((ang_bin, d, ta, tb, t_px, u, n))

    out: list[VecWall] = []
    for _, d, t0, t1, t_px, u, n in merged:
        a = u * t0 + n * d
        b = u * t1 + n * d
        out.append(VecWall((float(a[0]), float(a[1])), (float(b[0]), float(b[1])), float(t_px)))

    # Drop shorter duplicate walls heavily overlapping a longer parallel wall.
    keep: list[VecWall] = []
    for w in sorted(out, key=lambda w: -w.length):
        poly = w.polygon_px()
        dup = False
        for k in keep:
            if poly.intersection(k.polygon_px()).area >= 0.65 * max(poly.area, 1.0):
                dup = True
                break
        if not dup:
            keep.append(w)
    return keep


def _fit_circle(pts: np.ndarray) -> tuple[np.ndarray, float, float] | None:
    """Algebraic least-squares circle fit returning `(center, radius, max_rel_err)`."""
    if len(pts) < 4:
        return None
    x, y = pts[:, 0], pts[:, 1]
    A = np.column_stack([2 * x, 2 * y, np.ones(len(x))])
    b = x * x + y * y
    sol, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    if rank < 3:
        return None
    cx, cy, c = sol
    r2 = c + cx * cx + cy * cy
    if r2 <= 4.0:
        return None
    r = math.sqrt(r2)
    dists = np.hypot(x - cx, y - cy)
    max_err = float(np.max(np.abs(dists - r))) / r
    return np.array([cx, cy], dtype=float), r, max_err


def _detect_door_arcs(vpaths: list[VectorPath], min_r_px: float, max_r_px: float) -> list[_DoorArc]:
    """Detect 90-degree door swing arcs directly from PDF Bezier curves and polygonal arcs."""
    # Collect straight non-dashed candidate leaf segments.
    leaves: list[tuple[np.ndarray, np.ndarray, float]] = []
    for vp in vpaths:
        if not vp.stroked or vp.dashed or vp.is_curve:
            continue
        if len(vp.pts) >= 2:
            for p, q in zip(vp.pts[:-1], vp.pts[1:]):
                L = float(np.linalg.norm(q - p))
                if 0.75 * min_r_px <= L <= 1.25 * max_r_px:
                    leaves.append((p, q, L))

    doors: list[_DoorArc] = []
    for vp in vpaths:
        if not vp.stroked or vp.dashed:
            continue
        pts = vp.pts
        if not (vp.is_curve or len(pts) >= 6):
            continue
        fit = _fit_circle(pts)
        if fit is None:
            continue
        center, r, rel_err = fit
        if not (min_r_px <= r <= max_r_px) or rel_err > 0.04:
            continue
        # Verify ~90-degree sweep angle (65..115 deg).
        v0 = pts[0] - center
        v1 = pts[-1] - center
        dot = float(np.dot(v0, v1)) / max(np.linalg.norm(v0) * np.linalg.norm(v1), 1e-6)
        ang_deg = math.degrees(math.acos(max(-1.0, min(1.0, dot))))
        if not (65.0 <= ang_deg <= 115.0):
            continue
        # Check for a matching straight door leaf connecting `center` (hinge) to one arc endpoint.
        tol = max(4.0, 0.16 * r)
        for p, q, L in leaves:
            if abs(L - r) > 0.22 * r:
                continue
            for h_pt, tip_pt in ((p, q), (q, p)):
                if np.linalg.norm(h_pt - center) <= tol:
                    if np.linalg.norm(tip_pt - pts[0]) <= tol:
                        doors.append(_DoorArc(center, pts[0], pts[-1], r))
                        break
                    if np.linalg.norm(tip_pt - pts[-1]) <= tol:
                        doors.append(_DoorArc(center, pts[-1], pts[0], r))
                        break
            else:
                continue
            break
    # Deduplicate overlapping door arcs (stitched path + single Bezier may both match the same door).
    uniq: list[_DoorArc] = []
    for d in doors:
        if not any(np.linalg.norm(d.hinge - u.hinge) < 0.25 * max(d.radius, u.radius)
                   and abs(d.radius - u.radius) < 0.2 * max(d.radius, u.radius) for u in uniq):
            uniq.append(d)
    return uniq


def _attach_openings_and_bridge(
    walls: list[VecWall],
    vpaths: list[VectorPath],
    door_arcs: list[_DoorArc],
    max_gap_px: float,
    wall_pens: set[float] | None,
    min_win_px: float = 12.0,
    frame_px_default: float = 7.5,
) -> list[VecWall]:
    """Bridge collinear wall gaps, attach exact vector door arcs and vector window glass lines."""
    # 1. Bridge collinear wall pieces across door/window gaps.
    tol_d = 3.0
    grouped: list[VecWall] = []
    # Sort by angle bin, perpendicular position, then along-wall coordinate.
    def _key(w: VecWall):
        dx, dy = w.b_px[0] - w.a_px[0], w.b_px[1] - w.a_px[1]
        theta = math.atan2(dy, dx) % math.pi
        u = np.array([math.cos(theta), math.sin(theta)])
        n = np.array([-u[1], u[0]])
        return (int(round(math.degrees(theta))) % 180, round(float(np.dot(w.a_px, n)) / tol_d), float(np.dot(w.a_px, u)))

    # Collect non-dashed straight strokes for window glass checking.
    all_segs: list[_Seg] = []
    for vp in vpaths:
        if not vp.stroked or vp.dashed or vp.is_curve:
            continue
        for p, q in zip(vp.pts[:-1], vp.pts[1:]):
            s = _make_seg(p, q, vp.width_pt)
            if s is not None:
                all_segs.append(s)

    used_arcs: set[int] = set()

    def _classify_vector_gap(w: VecWall, g0: float, g1: float) -> VecOpening:
        ux, uy = w.direction
        nx, ny = -uy, ux
        c_mid = np.array([w.a_px[0] + ux * 0.5 * (g0 + g1), w.a_px[1] + uy * 0.5 * (g0 + g1)])
        gap_w = g1 - g0
        # Check exact Bezier/polyline door arcs first! Remember a door leaf radius `da.radius` is
        # typically `gap_w - 2 * frame` (with ~45 mm karm jambs on each side of the rough opening).
        for arc_idx, da in enumerate(door_arcs):
            if arc_idx in used_arcs:
                continue
            if not (0.65 * gap_w <= da.radius <= 1.15 * gap_w):
                continue
            door_dir = da.closed_end - da.hinge
            dn = max(float(np.linalg.norm(door_dir)), 1e-6)
            if abs((door_dir[0] * ux + door_dir[1] * uy) / dn) < 0.85:
                continue
            p_lo = np.array([w.a_px[0] + ux * g0, w.a_px[1] + uy * g0])
            p_hi = np.array([w.a_px[0] + ux * g1, w.a_px[1] + uy * g1])
            d_lo = float(np.linalg.norm(da.hinge - p_lo))
            d_hi = float(np.linalg.norm(da.hinge - p_hi))
            if min(d_lo, d_hi) <= w.thickness_px + max(10.0, 0.30 * gap_w):
                used_arcs.add(arc_idx)
                hinge_lo = bool(d_lo <= d_hi)
                leaf_vec = da.leaf_end - da.hinge
                side = 1 if (leaf_vec[0] * nx + leaf_vec[1] * ny) >= 0 else -1
                est_frame = max(0.0, min(0.15 * gap_w, 0.5 * (gap_w - da.radius)))
                return VecOpening("door", g0, g1, side=side, hinge_lo=hinge_lo,
                                  frame_px=est_frame if est_frame >= 1.5 else frame_px_default,
                                  leaf_px=da.radius)
        # Check window: >= 2 parallel strokes running along the gap between the wall faces.
        if w.exterior:
            ang_w = math.atan2(uy, ux) % math.pi
            d_w = float(c_mid[0] * nx + c_mid[1] * ny)
            t_mid = float(c_mid[0] * ux + c_mid[1] * uy)
            par_hits = 0
            for s in all_segs:
                if min(abs(s.theta - ang_w), math.pi - abs(s.theta - ang_w)) > math.radians(3.0):
                    continue
                # Project s onto wall frame
                sd = float(s.p0[0] * nx + s.p0[1] * ny)
                if abs(sd - d_w) > 0.65 * w.thickness_px:
                    continue
                st0 = float(min(s.p0[0] * ux + s.p0[1] * uy, s.p1[0] * ux + s.p1[1] * uy))
                st1 = float(max(s.p0[0] * ux + s.p0[1] * uy, s.p1[0] * ux + s.p1[1] * uy))
                ov = min(st1, t_mid + gap_w / 2) - max(st0, t_mid - gap_w / 2)
                if ov >= 0.55 * gap_w:
                    par_hits += 1
            if par_hits >= 2:
                return VecOpening("window", g0, g1)
        return VecOpening("opening", g0, g1)

    for w in sorted(walls, key=_key):
        merged_into = False
        for prev in reversed(grouped):
            ux, uy = prev.direction
            wx, wy = w.direction
            if abs(ux * wx + uy * wy) < 0.998:
                continue
            if prev.exterior != w.exterior or abs(prev.thickness_px - w.thickness_px) > max(3.0, 0.2 * prev.thickness_px):
                continue
            nx, ny = -uy, ux
            perp = abs((w.a_px[0] - prev.a_px[0]) * nx + (w.a_px[1] - prev.a_px[1]) * ny)
            if perp > tol_d:
                continue
            # Project w onto prev
            t_a = (w.a_px[0] - prev.a_px[0]) * ux + (w.a_px[1] - prev.a_px[1]) * uy
            t_b = (w.b_px[0] - prev.a_px[0]) * ux + (w.b_px[1] - prev.a_px[1]) * uy
            lo, hi = min(t_a, t_b), max(t_a, t_b)
            prev_len = prev.length
            gap = lo - prev_len
            if -tol_d <= gap <= max_gap_px and hi > prev_len:
                if gap > max(2.0, 0.5 * prev.thickness_px):
                    prev.openings.append(_classify_vector_gap(prev, prev_len, lo))
                prev.b_px = (prev.a_px[0] + ux * hi, prev.a_px[1] + uy * hi)
                merged_into = True
                break
        if not merged_into:
            grouped.append(w)

    # 2. Also detect windows drawn INSIDE continuous outlined exterior walls (parallel glass strokes
    # strictly between outer and inner faces).
    for w in grouped:
        if not w.exterior or w.length < 2.0 * w.thickness_px:
            continue
        ux, uy = w.direction
        nx, ny = -uy, ux
        ang_w = math.atan2(uy, ux) % math.pi
        d_w = w.a_px[0] * nx + w.a_px[1] * ny
        t_a0 = w.a_px[0] * ux + w.a_px[1] * uy
        inner_spans: list[tuple[float, float]] = []
        for s in all_segs:
            if min(abs(s.theta - ang_w), math.pi - abs(s.theta - ang_w)) > math.radians(3.0):
                continue
            sd = float(s.p0[0] * nx + s.p0[1] * ny)
            if abs(sd - d_w) <= 0.30 * w.thickness_px:
                st0 = float(min(s.p0[0] * ux + s.p0[1] * uy, s.p1[0] * ux + s.p1[1] * uy)) - t_a0
                st1 = float(max(s.p0[0] * ux + s.p0[1] * uy, s.p1[0] * ux + s.p1[1] * uy)) - t_a0
                lo, hi = max(w.thickness_px * 0.5, st0), min(w.length - w.thickness_px * 0.5, st1)
                if hi - lo >= max(0.8 * w.thickness_px, min_win_px):
                    inner_spans.append((lo, hi))
        if len(inner_spans) >= 2:
            inner_spans.sort()
            # Group overlapping glass line spans (a window has >= 2 overlapping interior glass strokes).
            clusters: list[tuple[float, float, int]] = []
            for lo, hi in inner_spans:
                if clusters and lo <= clusters[-1][1] + 2.0:
                    c0, c1, cnt = clusters[-1]
                    clusters[-1] = (min(c0, lo), max(c1, hi), cnt + 1)
                else:
                    clusters.append((lo, hi, 1))
            for c0, c1, cnt in clusters:
                if cnt >= 2 and (c1 - c0) >= min_win_px and not any(o.c0_px - 2 < c1 and c0 < o.c1_px + 2 for o in w.openings):
                    w.openings.append(VecOpening("window", c0, c1))
            w.openings.sort(key=lambda o: o.c0_px)

    # 3. Also attach remaining door arcs sitting at a wall end next to a perpendicular wall.
    for arc_idx, da in enumerate(door_arcs):
        if arc_idx in used_arcs:
            continue
        # Match to a wall whose endpoint is near `da.hinge` or `da.closed_end` (allowing for a ~45 mm frame jamb).
        best = None
        for w in grouped:
            ux, uy = w.direction
            nx, ny = -uy, ux
            # Door opening direction (hinge -> closed_end) must be roughly parallel to this wall!
            door_dir = da.closed_end - da.hinge
            dn = max(float(np.linalg.norm(door_dir)), 1e-6)
            if abs((door_dir[0] * ux + door_dir[1] * uy) / dn) < 0.85:
                continue
            # Also verify hinge sits close to the wall's centerline line.
            perp_h = abs((da.hinge[0] - w.a_px[0]) * nx + (da.hinge[1] - w.a_px[1]) * ny)
            if perp_h > w.thickness_px + 14.0:
                continue
            for end_is_hi, end_pt in ((False, np.array(w.a_px)), (True, np.array(w.b_px))):
                d_h = float(np.linalg.norm(da.hinge - end_pt))
                d_c = float(np.linalg.norm(da.closed_end - end_pt))
                d_min = min(d_h, d_c)
                if d_min <= w.thickness_px + 2.5 * frame_px_default + 10.0 and (best is None or d_min < best[0]):
                    best = (d_min, w, end_is_hi, d_h <= d_c)
        if best is not None:
            _, w, end_is_hi, hinge_at_end = best
            used_arcs.add(arc_idx)
            ux, uy = w.direction
            nx, ny = -uy, ux
            leaf_vec = da.leaf_end - da.hinge
            side = 1 if (leaf_vec[0] * nx + leaf_vec[1] * ny) >= 0 else -1
            # Project the exact hinge and closed-leaf positions onto the wall axis so the
            # door opening sits at the exact drawn position (including karm frames on both sides).
            t_h = (da.hinge[0] - w.a_px[0]) * ux + (da.hinge[1] - w.a_px[1]) * uy
            t_c = (da.closed_end[0] - w.a_px[0]) * ux + (da.closed_end[1] - w.a_px[1]) * uy
            o_lo = min(t_h, t_c) - frame_px_default
            o_hi = max(t_h, t_c) + frame_px_default
            hinge_lo = bool(t_h <= t_c)
            if end_is_hi:
                new_len = max(w.length, o_hi)
                w.b_px = (w.a_px[0] + ux * new_len, w.a_px[1] + uy * new_len)
                w.openings.append(VecOpening("door", o_lo, o_hi, side=side, hinge_lo=hinge_lo,
                                             frame_px=frame_px_default, leaf_px=da.radius))
            else:
                shift = max(0.0, -o_lo)
                if shift > 0:
                    w.a_px = (w.a_px[0] - ux * shift, w.a_px[1] - uy * shift)
                    for o in w.openings:
                        o.c0_px += shift
                        o.c1_px += shift
                w.openings.append(VecOpening("door", o_lo + shift, o_hi + shift, side=side, hinge_lo=hinge_lo,
                                             frame_px=frame_px_default, leaf_px=da.radius))
            w.openings.sort(key=lambda o: o.c0_px)

    return grouped


def extract_vector_pdf(
    page: Page,
    scale: Scale,
    words: list[Word],
    room_points: list[tuple[float, float]] | None = None,
    wall_pens: set[float] | None = None,
    region: tuple[float, float, float, float] | None = None,
    min_wall_mm: float = 55.0,
    max_wall_mm: float = 520.0,
    bridge_mm: float = 3200.0,
    max_door_mm: float = 1300.0,
) -> VectorExtractResult | None:
    """Directly extract walls (at any angle!), doors, windows, and footprint from PDF vectors."""
    if not page.vector_paths:
        return None
    s = max(scale.mean, 1e-6)
    min_t_px = max(2.0, min_wall_mm / s)
    max_t_px = max_wall_mm / s
    min_len_px = max(6.0, 120.0 / s)
    bridge_px = max(20.0, bridge_mm / s)
    min_door_px = max(10.0, 550.0 / s)
    max_door_px = max(20.0, max_door_mm / s)

    vpaths = page.vector_paths
    chosen_pens = wall_pens if wall_pens is not None else _auto_wall_pens(vpaths, min_len_px)
    filled_walls = _extract_filled_walls(vpaths, min_t_px, max_t_px, region)
    paired_walls = _extract_paired_walls(
        vpaths, min_t_px, max_t_px, min_len_px, chosen_pens, region, words=words, dim_lines=scale.dim_lines
    )
    if not (filled_walls or paired_walls) and chosen_pens is not None and wall_pens is None:
        # Fallback to all non-dashed pens if thick-pen heuristic found no walls.
        chosen_pens = None
        paired_walls = _extract_paired_walls(
            vpaths, min_t_px, max_t_px, min_len_px, None, region, words=words, dim_lines=scale.dim_lines
        )
    walls = _dedup_and_merge_walls(filled_walls + paired_walls)
    if not walls:
        return None
    walls = _extend_walls_to_corners(walls)

    # Build building footprint from extracted vector walls (bridging door/window gaps along axes).
    H, W = page.gray.shape
    m = np.zeros((H, W), np.uint8)
    for w in walls:
        poly = w.polygon_px()
        pts = np.round(np.asarray(poly.exterior.coords)).astype(np.int32)
        cv2.fillPoly(m, [pts], 255)
    walls_only = m.copy()
    # Bridge gaps along each wall's direction up to bridge_px.
    for i, wa in enumerate(walls):
        ux, uy = wa.direction
        nx, ny = -uy, ux
        for wb in walls[i + 1:]:
            wx, wy = wb.direction
            if abs(ux * wx + uy * wy) < 0.995:
                continue
            perp = abs((wb.a_px[0] - wa.a_px[0]) * nx + (wb.a_px[1] - wa.a_px[1]) * ny)
            if perp > 0.6 * max(wa.thickness_px, wb.thickness_px):
                continue
            ta0, ta1 = 0.0, wa.length
            tb0 = (wb.a_px[0] - wa.a_px[0]) * ux + (wb.a_px[1] - wa.a_px[1]) * uy
            tb1 = (wb.b_px[0] - wa.a_px[0]) * ux + (wb.b_px[1] - wa.a_px[1]) * uy
            lo_b, hi_b = min(tb0, tb1), max(tb0, tb1)
            gap = lo_b - ta1 if lo_b >= ta1 else ta0 - hi_b
            if 0 < gap <= bridge_px:
                g0, g1 = (ta1, lo_b) if lo_b >= ta1 else (hi_b, ta0)
                p0 = (wa.a_px[0] + ux * g0, wa.a_px[1] + uy * g0)
                p1 = (wa.a_px[0] + ux * g1, wa.a_px[1] + uy * g1)
                bp = LineString([p0, p1]).buffer(max(wa.thickness_px, wb.thickness_px) / 2.0, cap_style="flat")
                cv2.fillPoly(m, [np.round(np.asarray(bp.exterior.coords)).astype(np.int32)], 255)
    k_small = max(5, min(25, int(bridge_px // 8)))
    m_closed = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k_small, k_small)))
    contours, _ = cv2.findContours(m_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    fp = np.zeros((H, W), np.uint8)
    kept_c = []
    for c in contours:
        one = np.zeros_like(fp)
        cv2.drawContours(one, [c], -1, 255, -1)
        if np.count_nonzero(one) < 2 * np.count_nonzero(walls_only & one):
            continue
        rm = sum(1 for x, y in room_points or [] if cv2.pointPolygonTest(c, (float(x), float(y)), False) >= 0)
        kept_c.append((rm, np.count_nonzero(one), one))
    if kept_c:
        if any(r for r, _, _ in kept_c):
            for r, _, one in kept_c:
                if r:
                    fp |= one
        else:
            biggest = max(a for _, a, _ in kept_c)
            for _, a, one in kept_c:
                if a >= 0.25 * biggest:
                    fp |= one
    if np.count_nonzero(fp) == 0:
        # Fallback: accept the convex/closed hull of walls so vector extraction never returns empty.
        k_fb = max(5, int(bridge_px))
        m_fb = cv2.morphologyEx(walls_only, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k_fb, k_fb)))
        contours, _ = cv2.findContours(m_fb, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            cv2.drawContours(fp, [c], -1, 255, -1)

    # Filter walls to those inside the building outline & classify exterior vs interior.
    near = cv2.dilate(fp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    in_walls: list[VecWall] = []
    for w in walls:
        pts = np.linspace(w.a_px, w.b_px, max(5, int(w.length / 4)))
        xs = np.clip(np.round(pts[:, 0]).astype(int), 0, W - 1)
        ys = np.clip(np.round(pts[:, 1]).astype(int), 0, H - 1)
        if (near[ys, xs] > 0).mean() < 0.6:
            continue
        ux, uy = w.direction
        nx, ny = -uy, ux
        off = 0.5 * w.thickness_px + 4.0
        best_frac, best_side = 0.0, 0
        for side in (-1, 1):
            sx_pts = pts[:, 0] + side * nx * off
            sy_pts = pts[:, 1] + side * ny * off
            xi = np.clip(np.round(sx_pts).astype(int), 0, W - 1)
            yi = np.clip(np.round(sy_pts).astype(int), 0, H - 1)
            out_frac = float(((fp[yi, xi] == 0) | (sx_pts < 0) | (sy_pts < 0) | (sx_pts >= W) | (sy_pts >= H)).mean())
            if out_frac > best_frac:
                best_frac, best_side = out_frac, side
        if best_frac >= 0.5:
            w.exterior = True
            w.outer_sign = best_side
        in_walls.append(w)

    if not in_walls:
        return None

    door_arcs = _detect_door_arcs(vpaths, min_door_px, max_door_px)
    min_win_px = max(10.0, 450.0 / s)  # Swedish windows start at 5M (500 mm); ignores narrow tick clusters
    frame_px_def = 45.0 / s
    in_walls = _attach_openings_and_bridge(
        in_walls, vpaths, door_arcs, bridge_px, chosen_pens,
        min_win_px=min_win_px, frame_px_default=frame_px_def,
    )
    in_walls = _extend_walls_to_corners(in_walls)

    # Collect non-wall vector linework (dashed furniture, fixtures, stairs) inside the building.
    wall_union = unary_union([w.polygon_px().buffer(2.0) for w in in_walls])
    other_lines: list[np.ndarray] = []
    boxes = [wd.box for wd in words]
    for vp in vpaths:
        if len(vp.pts) < 2:
            continue
        mx, my = float(vp.pts[:, 0].mean()), float(vp.pts[:, 1].mean())
        if not (0 <= mx < W and 0 <= my < H) or fp[int(my), int(mx)] == 0:
            continue
        if any(b[0] <= mx <= b[2] and b[1] <= my <= b[3] for b in boxes):
            continue
        if not vp.dashed and LineString(vp.pts).within(wall_union):
            continue
        other_lines.append(vp.pts)

    used_pens = set(chosen_pens) if chosen_pens else {
        vp.width_pt for vp in vpaths if vp.stroked and not vp.dashed and vp.width_pt >= 0
    }
    pens_txt = f" pens {sorted(used_pens)}" if used_pens else ""
    note = (f"direct vector PDF{pens_txt}: {len(in_walls)} walls ({sum(w.exterior for w in in_walls)} ext, "
            f"{sum(not w.exterior for w in in_walls)} int), {len(door_arcs)} Bezier door arcs")
    return VectorExtractResult(in_walls, fp, used_pens, other_lines, note)


def vector_result_to_scene(
    vres: VectorExtractResult,
    scale: Scale,
    page: Page,
    snap_standards: bool = True,
    words: list[Word] | None = None,
) -> Scene:
    """Build a parametric `Scene` directly from exact floating-point `VectorExtractResult`."""
    from scan2cad.cad.convert import snap_width
    from scan2cad.cad.scene import apply_printed_wall_thicknesses, attach_written_constraints

    H = page.gray.shape[0]
    scene = Scene(sx=scale.sx, sy=scale.sy, page_height_px=H)
    ordered = sorted(vres.walls, key=lambda w: (not w.exterior, -w.length))
    for w in ordered:
        p0 = scene.to_mm(*w.a_px)
        p1 = scene.to_mm(*w.b_px)
        # On a vector PDF, the distance between wall strokes is geometrically exact (e.g. 265 mm,
        # 183 mm, 133 mm): preserve exact 1-mm precision instead of rounding to coarse 50-mm buckets.
        t_mm = float(round(w.thickness_px * scale.mean))
        # Image Y-down flips left/right normals when converting to CAD Y-up!
        cad_outer = -w.outer_sign
        try:
            # Vector PDF wall intersections are already computed to sub-mm floating-point precision
            # by `_extend_walls_to_corners`, so use a tight 25 mm snap tolerance: never snap
            # distinct offset walls (e.g. a 265 mm exterior wall and a flush 183 mm interior wall
            # whose centerlines sit 41 mm apart, or a 120 mm wall next to a 213 mm cabinet wall).
            we = scene.add_wall(
                p0, p1, t_mm, w.exterior,
                snap_tol=25.0,
                ortho_snap=True,
                outer_sign=cad_outer,
                obs_px=(w.a_px[0], w.a_px[1], w.b_px[0], w.b_px[1]),
                add_anchor=True,
                anchor_weight=6.0,
            )
            we.thickness_locked = True
        except ValueError:
            continue
        # Attach openings directly onto the (possibly split) wall segments.
        ux, uy = w.direction
        for op in w.openings:
            mid_off = 0.5 * (op.c0_px + op.c1_px)
            c_px = (w.a_px[0] + ux * mid_off, w.a_px[1] + uy * mid_off)
            c_mm = scene.to_mm(*c_px)
            raw_w_mm = (op.c1_px - op.c0_px) * scale.mean
            width_mm = snap_width(raw_w_mm, op.kind) if snap_standards else round(raw_w_mm)
            if op.leaf_px is not None and op.kind == "door":
                frame_mm = float(round(0.5 * (width_mm - op.leaf_px * scale.mean)))
                frame_mm = max(20.0, min(65.0, frame_mm))
            else:
                frame_mm = float(round(op.frame_px * scale.mean)) if op.frame_px is not None else 45.0
                frame_mm = max(0.0, min(65.0, frame_mm))
            best_wid = min(scene.walls, key=lambda k: LineString(scene.wall_pts(k)).distance(Point(c_mm)))
            swing_cad = -op.side
            try:
                scene.add_opening(best_wid, op.kind, pt_mm=c_mm, width_spec=width_mm,
                                  swing=swing_cad, hinge_at_start=op.hinge_lo, frame_width_mm=frame_mm)
            except ValueError:
                pass

    # Route non-wall vector lines cleanly into scene.lines.
    for pts in vres.other_lines_px[:4000]:
        scene.lines.append([(round(scene.to_mm(float(x), float(y))[0]),
                             round(scene.to_mm(float(x), float(y))[1])) for x, y in pts])

    lock = scale.source == "user" or "known sheet size" in scale.source
    scene.constraints.append(ScalePrior(scale.sx, scale.sy, weight=5.0 if lock else 2.5,
                                        source=scale.source, lock=lock))
    if words:
        apply_printed_wall_thicknesses(scene, words)
        attach_written_constraints(scene, words, vector_exact=True)
    return scene
