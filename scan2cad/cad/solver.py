"""Robust 2D geometric constraint solver and sub-pixel image snapper for `Scene`.

Jointly optimizes wall junction coordinates and per-axis scale `(sx, sy)` using robust
nonlinear least squares (`scipy.optimize.least_squares` with `soft_l1` loss), so:
- exact written dimensions (overall & chains, face-aware) pull walls to exact mm,
- written room areas (for dimensionless plans) jointly constrain scale and interior walls,
- soft pixel-edge anchors keep undimensioned walls locked to the drawing and prevent rank deficiency,
- gross OCR/binding outliers are downweighted and flagged as contradictions rather than distorting the plan.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import least_squares
from shapely.geometry import Point, Polygon

from scan2cad.cad.scene import (
    CollinearConstraint,
    DistanceConstraint,
    EdgeAnchor,
    OrthoConstraint,
    RoomAreaConstraint,
    ScalePrior,
    Scene,
)


@dataclass
class Contradiction:
    kind: str  # "distance" | "room_area" | "merged_room" | "wall_shift"
    id: str
    message: str
    residual: float  # mm or m²
    severity: str = "major"  # "minor" | "major"


@dataclass
class SolveReport:
    converged: bool
    iterations: int
    old_scale: tuple[float, float]
    new_scale: tuple[float, float]
    max_node_shift_mm: float = 0.0
    distance_errors_mm: dict[str, float] = field(default_factory=dict)
    area_errors_m2: dict[str, tuple[float, float]] = field(default_factory=dict)  # id -> (actual, target)
    contradictions: list[Contradiction] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "converged": self.converged,
            "iterations": self.iterations,
            "scale_before": [round(self.old_scale[0], 4), round(self.old_scale[1], 4)],
            "scale_after": [round(self.new_scale[0], 4), round(self.new_scale[1], 4)],
            "max_node_shift_mm": round(self.max_node_shift_mm, 1),
            "contradictions": [
                {"kind": c.kind, "id": c.id, "severity": c.severity, "residual": round(c.residual, 2), "message": c.message}
                for c in self.contradictions
            ],
        }


def _face_offset(scene: Scene, wall_id: str, face: str, axis: str) -> float:
    """Signed offset (mm) from wall centerline to requested face along `axis`."""
    w = scene.walls[wall_id]
    if face == "center":
        return 0.0
    half = w.thickness / 2.0
    if face == "min":
        return -half
    if face == "max":
        return half
    a, b = scene.wall_pts(wall_id)
    dx, dy = b[0] - a[0], b[1] - a[1]
    L = math.hypot(dx, dy)
    if L < 1e-6 or w.outer_sign == 0:
        return 0.0
    nx, ny = (-dy / L) * w.outer_sign, (dx / L) * w.outer_sign
    comp = nx if axis == "x" else ny
    sign = 1.0 if comp >= 0 else -1.0
    return sign * half if face == "outer" else -sign * half


def _bind_room_area_constraints(
    scene: Scene,
    fallback_footprint: Polygon | None = None,
) -> tuple[list[tuple[RoomAreaConstraint, list[tuple[str, float, float]]]], list[Contradiction]]:
    """Bind each single-area room polygon's vertices to `(nearest_node_id, dx_offset, dy_offset)`.

    Because wall thicknesses are fixed during a solve, inner room corners move rigidly with their
    host junction nodes, making exact inner-face shoelace area smooth and fast to evaluate.
    """
    area_cons = [c for c in scene.constraints if isinstance(c, RoomAreaConstraint)]
    if not area_cons or not scene.nodes:
        return [], []
    holes = scene.derive_room_polygons(fallback_footprint)
    bound: list[tuple[RoomAreaConstraint, list[tuple[str, float, float]]]] = []
    contradictions: list[Contradiction] = []
    used_ids: set[str] = set()
    node_items = list(scene.nodes.items())
    for poly in holes:
        inside = [c for c in area_cons if poly.contains(Point(c.hint_mm))]
        if len(inside) > 1:
            vals = [c.target_m2 for c in inside]
            tot = sum(vals)
            actual = poly.area / 1e6
            used_ids.update(c.id for c in inside)
            # An open-plan space (e.g. KÖK/VARDAGSRUM + HALL + ENTRÉ) has no walls between zones,
            # so its solved area closely matches the sum of the written zone areas.
            if abs(actual - tot) > max(0.8, 0.05 * tot):
                contradictions.append(Contradiction(
                    kind="merged_room",
                    id="+".join(c.id for c in inside),
                    message=f"Single enclosed space ({actual:.1f} m²) contains multiple written areas {vals}: "
                            f"a partition wall between them is likely missing",
                    residual=actual - tot,
                    severity="major",
                ))
            continue
        if len(inside) == 1:
            c = inside[0]
            used_ids.add(c.id)
            verts: list[tuple[str, float, float]] = []
            ok = True
            for vx, vy in list(poly.exterior.coords)[:-1]:
                best_nid, best_d = min(
                    ((nid, math.hypot(vx - n.x, vy - n.y)) for nid, n in node_items),
                    key=lambda kv: kv[1],
                )
                if best_d > 800.0:
                    ok = False
                    break
                n = scene.nodes[best_nid]
                verts.append((best_nid, vx - n.x, vy - n.y))
            if ok and len(verts) >= 3:
                bound.append((c, verts))
    for c in area_cons:
        if c.id not in used_ids:
            contradictions.append(Contradiction(
                kind="room_area",
                id=c.id,
                message=f"Written area {c.target_m2:.1f} m² ({c.id}) lies outside every closed room (open boundary?)",
                residual=c.target_m2,
                severity="minor",
            ))
    return bound, contradictions


def solve(
    scene: Scene,
    fallback_footprint: Polygon | None = None,
    max_nfev: int = 80,
) -> SolveReport:
    """Jointly solve node coordinates and `(sx, sy)` on `scene` in-place; return a `SolveReport`."""
    old_scale = (scene.sx, scene.sy)
    if not scene.nodes or not scene.walls:
        return SolveReport(True, 0, old_scale, old_scale)

    priors = [c for c in scene.constraints if isinstance(c, ScalePrior)]
    lock_scale = any(p.lock for p in priors)
    prior_sx = priors[-1].sx if priors else scene.sx
    prior_sy = priors[-1].sy if priors else scene.sy
    prior_w = priors[-1].weight if priors else 10.0

    # Save initial pixel coordinates of every node as a weak regularization anchor so free
    # wall ends cannot drift along their unconstrained axis.
    H = scene.page_height_px
    node_ids = [nid for nid, n in scene.nodes.items() if not n.fixed]
    if not node_ids:
        return SolveReport(True, 0, old_scale, old_scale)
    node_idx = {nid: i for i, nid in enumerate(node_ids)}
    node_obs_px = {nid: scene.to_px(scene.nodes[nid].x, scene.nodes[nid].y) for nid in scene.nodes}
    init_xy = {nid: scene.nodes[nid].pt for nid in scene.nodes}

    # Pre-bind room areas before optimization.
    bound_areas, pre_contradictions = _bind_room_area_constraints(scene, fallback_footprint)

    # Filter constraints to valid wall references.
    edge_anchors = [c for c in scene.constraints if isinstance(c, EdgeAnchor) and c.wall_id in scene.walls]
    orthos = [c for c in scene.constraints if isinstance(c, OrthoConstraint) and c.wall_id in scene.walls]
    collinears = [
        c for c in scene.constraints
        if isinstance(c, CollinearConstraint) and c.wall_a in scene.walls and c.wall_b in scene.walls
    ]
    dists = [
        c for c in scene.constraints
        if isinstance(c, DistanceConstraint) and c.ref_a[0] in scene.walls and c.ref_b[0] in scene.walls
    ]
    dist_offsets = [
        (_face_offset(scene, c.ref_a[0], c.ref_a[1], c.axis), _face_offset(scene, c.ref_b[0], c.ref_b[1], c.axis))
        for c in dists
    ]

    # Build initial parameter vector u.
    if lock_scale:
        u0 = np.array([v for nid in node_ids for v in scene.nodes[nid].pt], dtype=float)
        lb = np.full_like(u0, -1e7)
        ub = np.full_like(u0, 1e7)
    else:
        u0 = np.array([scene.sx, scene.sy] + [v for nid in node_ids for v in scene.nodes[nid].pt], dtype=float)
        lb = np.full_like(u0, -1e7)
        ub = np.full_like(u0, 1e7)
        lb[0], ub[0] = max(0.05, 0.35 * prior_sx), 3.0 * prior_sx
        lb[1], ub[1] = max(0.05, 0.35 * prior_sy), 3.0 * prior_sy

    def unpack(u: np.ndarray) -> tuple[float, float, dict[str, tuple[float, float]]]:
        if lock_scale:
            sx, sy = scene.sx, scene.sy
            off = 0
        else:
            sx, sy = float(u[0]), float(u[1])
            off = 2
        coords: dict[str, tuple[float, float]] = {}
        for nid, n in scene.nodes.items():
            if n.fixed:
                coords[nid] = (n.x, n.y)
            else:
                k = off + 2 * node_idx[nid]
                coords[nid] = (float(u[k]), float(u[k + 1]))
        return sx, sy, coords

    # Reference scale factor to express dimensionless scale residuals in mm (~5 m span).
    scale_ref_mm = 5000.0
    iso_w = 3.0  # penalize >1-2% anisotropic distortion unless dimensions demand it

    def residuals(u: np.ndarray) -> np.ndarray:
        sx, sy, coords = unpack(u)
        res: list[float] = []

        # 1. Weak node regularization (prevents unconstrained drift along wall axes).
        for nid in node_ids:
            ox, oy = node_obs_px[nid]
            nx, ny = coords[nid]
            res.append(0.25 * (nx - ox * sx))
            res.append(0.25 * (ny - (H - oy) * sy))

        # 2. Soft wall edge anchors (perpendicular to wall).
        for c in edge_anchors:
            w = scene.walls[c.wall_id]
            p0, p1 = coords[w.n0], coords[w.n1]
            if c.axis == "x":
                target = c.obs_px * sx
                res.append(c.weight * (0.5 * (p0[0] + p1[0]) - target))
            else:
                target = (H - c.obs_px) * sy
                res.append(c.weight * (0.5 * (p0[1] + p1[1]) - target))

        # 3. Orthogonality constraints.
        for c in orthos:
            w = scene.walls[c.wall_id]
            p0, p1 = coords[w.n0], coords[w.n1]
            res.append(c.weight * ((p1[1] - p0[1]) if c.axis == "h" else (p1[0] - p0[0])))

        # 4. Collinearity constraints.
        for c in collinears:
            wa, wb = scene.walls[c.wall_a], scene.walls[c.wall_b]
            a0, a1 = coords[wa.n0], coords[wa.n1]
            b0, b1 = coords[wb.n0], coords[wb.n1]
            if c.axis == "h":
                res.append(c.weight * (0.5 * (a0[1] + a1[1]) - 0.5 * (b0[1] + b1[1])))
            else:
                res.append(c.weight * (0.5 * (a0[0] + a1[0]) - 0.5 * (b0[0] + b1[0])))

        # 5. Face-aware distance constraints.
        for c, (oa, ob) in zip(dists, dist_offsets):
            wa, wb = scene.walls[c.ref_a[0]], scene.walls[c.ref_b[0]]
            a0, a1 = coords[wa.n0], coords[wa.n1]
            b0, b1 = coords[wb.n0], coords[wb.n1]
            idx = 0 if c.axis == "x" else 1
            pa = 0.5 * (a0[idx] + a1[idx]) + oa
            pb = 0.5 * (b0[idx] + b1[idx]) + ob
            err = (pb - pa) if c.target_mm == 0.0 else (abs(pb - pa) - c.target_mm)
            res.append(c.weight * err)

        # 6. Room area constraints (sqrt-area residual in mm: linear in scale and wall positions).
        for c, verts in bound_areas:
            xs = [coords[nid][0] + dx for nid, dx, _ in verts]
            ys = [coords[nid][1] + dy for nid, _, dy in verts]
            area2 = 0.0
            m = len(xs)
            for i in range(m):
                j = (i + 1) % m
                area2 += xs[i] * ys[j] - xs[j] * ys[i]
            area = max(1.0, 0.5 * abs(area2))
            res.append(c.weight * (math.sqrt(area) - math.sqrt(c.target_m2 * 1e6)))

        # 7. Scale prior + aspect-ratio isotropy prior (expressed in mm over a ~5 m building span).
        if not lock_scale:
            res.append(prior_w * ((sx - prior_sx) / max(prior_sx, 1e-6)) * scale_ref_mm)
            res.append(prior_w * ((sy - prior_sy) / max(prior_sy, 1e-6)) * scale_ref_mm)
            res.append(iso_w * ((sx - sy) / max(0.5 * (prior_sx + prior_sy), 1e-6)) * scale_ref_mm)

        return np.asarray(res, dtype=float)

    # Robust soft_l1 loss downweights gross OCR/binding outliers (beyond ~80 mm equivalent)
    # instead of stretching the whole drawing.
    opt = least_squares(residuals, u0, bounds=(lb, ub), loss="soft_l1", f_scale=80.0, max_nfev=max_nfev)
    new_sx, new_sy, new_coords = unpack(opt.x)

    # Apply solved coordinates and scale back onto `scene`.
    old_sx, old_sy = scene.sx, scene.sy
    scene.sx, scene.sy = new_sx, new_sy
    max_shift = 0.0
    for nid, (nx, ny) in new_coords.items():
        scene.nodes[nid].x = nx
        scene.nodes[nid].y = ny
        # Measure shift relative to pure rescaling of the initial point.
        ox, oy = init_xy[nid]
        rescaled = (ox * (new_sx / old_sx), oy * (new_sy / old_sy))
        max_shift = max(max_shift, math.hypot(nx - rescaled[0], ny - rescaled[1]))

    # Keep opening offsets proportional if a host wall changed length.
    for o in scene.openings.values():
        if o.wall_id in scene.walls:
            w = scene.walls[o.wall_id]
            L = scene.wall_length(w.id)
            if L > o.width_mm:
                o.offset_mm = max(o.width_mm / 2.0, min(L - o.width_mm / 2.0, o.offset_mm))

    # --- Audit constraints & build contradiction report ---
    contradictions = list(pre_contradictions)
    dist_errs: dict[str, float] = {}
    for c, (oa, ob) in zip(dists, dist_offsets):
        wa, wb = scene.walls[c.ref_a[0]], scene.walls[c.ref_b[0]]
        a0, a1 = scene.wall_pts(wa.id)
        b0, b1 = scene.wall_pts(wb.id)
        idx = 0 if c.axis == "x" else 1
        pa = 0.5 * (a0[idx] + a1[idx]) + oa
        pb = 0.5 * (b0[idx] + b1[idx]) + ob
        err = (pb - pa) if c.target_mm == 0.0 else (abs(pb - pa) - c.target_mm)
        dist_errs[c.id] = err
        tol = max(45.0, 0.015 * c.target_mm)
        if abs(err) > tol:
            contradictions.append(Contradiction(
                kind="distance",
                id=c.id,
                message=f"Distance {c.ref_a[0]}.{c.ref_a[1]} <-> {c.ref_b[0]}.{c.ref_b[1]} "
                        f"solved to {abs(pb - pa):.0f} mm vs target {c.target_mm:.0f} mm (error {err:+.0f} mm)",
                residual=err,
                severity="major" if abs(err) > 150 else "minor",
            ))

    area_errs: dict[str, tuple[float, float]] = {}
    for c, verts in bound_areas:
        xs = [scene.nodes[nid].x + dx for nid, dx, _ in verts]
        ys = [scene.nodes[nid].y + dy for nid, _, dy in verts]
        area2 = sum(xs[i] * ys[(i + 1) % len(xs)] - xs[(i + 1) % len(xs)] * ys[i] for i in range(len(xs)))
        actual_m2 = 0.5 * abs(area2) / 1e6
        area_errs[c.id] = (actual_m2, c.target_m2)
        err_m2 = actual_m2 - c.target_m2
        if abs(err_m2) > max(0.6, 0.08 * c.target_m2):
            contradictions.append(Contradiction(
                kind="room_area",
                id=c.id,
                message=f"Room area {c.id} ({c.label or 'room'}) solved to {actual_m2:.1f} m² "
                        f"vs written {c.target_m2:.1f} m² ({err_m2:+.1f} m²)",
                residual=err_m2,
                severity="major" if abs(err_m2) > max(1.5, 0.15 * c.target_m2) else "minor",
            ))

    for c in edge_anchors:
        w = scene.walls[c.wall_id]
        a, b = scene.wall_pts(w.id)
        if c.axis == "x":
            obs_mm = c.obs_px * new_sx
            diff = 0.5 * (a[0] + b[0]) - obs_mm
        else:
            obs_mm = (H - c.obs_px) * new_sy
            diff = 0.5 * (a[1] + b[1]) - obs_mm
        if abs(diff) > max(140.0, 0.75 * w.thickness):
            contradictions.append(Contradiction(
                kind="wall_shift",
                id=w.id,
                message=f"Wall {w.id} moved {diff:+.0f} mm away from its image edge to satisfy constraints",
                residual=diff,
                severity="minor",
            ))

    return SolveReport(
        converged=bool(opt.success),
        iterations=int(opt.nfev),
        old_scale=old_scale,
        new_scale=(new_sx, new_sy),
        max_node_shift_mm=max_shift,
        distance_errors_mm=dist_errs,
        area_errors_m2=area_errs,
        contradictions=contradictions,
    )


# --- Sub-pixel / local ink snapping for semantic wall placement -----------------------------------


def snap_segment_to_ink(
    p0_px: tuple[float, float],
    p1_px: tuple[float, float],
    ink: np.ndarray,
    thickness_px: float,
    search_px: int = 18,
) -> tuple[tuple[float, float], tuple[float, float], float]:
    """Shift an approximate wall centerline perpendicularly onto the strongest drawn wall ink peak.

    Works for both filled walls (single peak of width `thickness_px`) and outlined double-line walls
    (matched filter for two parallel dark strokes separated by `thickness_px`).
    Returns `(snapped_p0_px, snapped_p1_px, shift_px)`.
    """
    H, W = ink.shape
    dx, dy = p1_px[0] - p0_px[0], p1_px[1] - p0_px[1]
    L = math.hypot(dx, dy)
    if L < 8.0 or search_px <= 0:
        return p0_px, p1_px, 0.0
    ux, uy = dx / L, dy / L
    nx, ny = -uy, ux
    n_along = max(12, min(200, int(round(L / 2.0))))
    ts = np.linspace(0.05, 0.95, n_along)
    bx = p0_px[0] + dx * ts
    by = p0_px[1] + dy * ts

    half_t = max(1.0, thickness_px / 2.0)
    r_int = max(1, int(round(half_t)))
    # Look half a thickness past the shifts that are allowed, or the faces of an outlined wall are never seen.
    offsets = np.arange(-search_px - r_int, search_px + r_int + 1, dtype=float)
    # Sample ink density along each parallel offset line.
    profile = np.zeros(len(offsets), dtype=float)
    for i, off in enumerate(offsets):
        xs = np.round(bx + nx * off).astype(int)
        ys = np.round(by + ny * off).astype(int)
        valid = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
        if valid.any():
            profile[i] = float((ink[ys[valid], xs[valid]] > 0).mean())

    # Score each candidate centerline shift by combining solid fill + parallel-face response.
    best_off, best_score = 0.0, 0.0
    base_score = 0.0
    for i, off in enumerate(offsets):
        if abs(off) > search_px:
            continue
        lo = max(0, i - r_int)
        hi = min(len(offsets), i + r_int + 1)
        solid_resp = float(profile[lo:hi].mean())
        i_lo = i - r_int
        i_hi = i + r_int
        face_resp = 0.5 * (profile[i_lo] + profile[i_hi]) if (0 <= i_lo and i_hi < len(offsets)) else 0.0
        # Slight preference for staying close to the user/agent's requested position on ties.
        score = max(solid_resp, 0.95 * face_resp) - 0.002 * abs(off)
        if off == 0.0:
            base_score = score
        if score > best_score:
            best_score, best_off = score, float(off)

    if best_score < max(0.15, base_score + 0.03):
        return p0_px, p1_px, 0.0
    return (
        (p0_px[0] + nx * best_off, p0_px[1] + ny * best_off),
        (p1_px[0] + nx * best_off, p1_px[1] + ny * best_off),
        best_off,
    )
