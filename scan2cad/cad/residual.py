"""Explain-away residual-ink analysis and visualization.

Compares the reconstructed parametric `Scene` (walls, openings, fixtures) against the original
drawing's ink (minus text and dimension lines) inside the building region:
- Green: drawing ink explained by placed walls, openings or fixtures.
- Red: unexplained drawing ink (missed interior walls, missed doors/windows, unplaced fixtures).
- Blue: phantom model geometry placed where the drawing has blank paper.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import cv2
import numpy as np
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from scan2cad.cad.dxf import door_frames, door_symbol, iter_polygons, window_symbol
from scan2cad.cad.scene import Scene

if TYPE_CHECKING:
    from scan2cad.cad.convert import Result


@dataclass
class UnexplainedSegment:
    p0_px: tuple[float, float]
    p1_px: tuple[float, float]
    length_mm: float
    orientation: str  # "horizontal" | "vertical" | "angled"
    room: str = ""

    def to_dict(self) -> dict:
        return {
            "p0_px": [round(self.p0_px[0]), round(self.p0_px[1])],
            "p1_px": [round(self.p1_px[0]), round(self.p1_px[1])],
            "length_mm": round(self.length_mm),
            "orientation": self.orientation,
            "room": self.room,
        }


@dataclass
class PhantomWall:
    wall_id: str
    ink_support: float  # 0..1 fraction of wall area backed by drawing ink
    p0_px: tuple[float, float]
    p1_px: tuple[float, float]

    def to_dict(self) -> dict:
        return {
            "wall_id": self.wall_id,
            "ink_support": round(self.ink_support, 2),
            "p0_px": [round(self.p0_px[0]), round(self.p0_px[1])],
            "p1_px": [round(self.p1_px[0]), round(self.p1_px[1])],
        }


@dataclass
class ResidualReport:
    explained_ratio: float  # 0..1 share of plan ink explained by the model
    unexplained_segments: list[UnexplainedSegment] = field(default_factory=list)
    phantom_walls: list[PhantomWall] = field(default_factory=list)
    explained_mask: np.ndarray | None = field(default=None, repr=False)
    unexplained_mask: np.ndarray | None = field(default=None, repr=False)
    phantom_mask: np.ndarray | None = field(default=None, repr=False)

    def to_dict(self) -> dict:
        return {
            "explained_pct": round(100.0 * self.explained_ratio, 1),
            "unexplained_segments": [s.to_dict() for s in self.unexplained_segments[:15]],
            "phantom_walls": [w.to_dict() for w in self.phantom_walls[:15]],
        }


def _render_scene_masks(scene: Scene, shape: tuple[int, int], pen: float) -> tuple[np.ndarray, np.ndarray]:
    """Render the scene onto `(wall_mask, full_model_mask)` in page pixels (uint8 0/255)."""
    H, W = shape
    wall_mask = np.zeros((H, W), np.uint8)
    full_mask = np.zeros((H, W), np.uint8)
    stroke = max(1, int(round(pen)))

    def P(pt) -> tuple[int, int]:
        x, y = scene.to_px(*pt)
        return int(round(x)), int(round(y))

    plan_walls = {wid: scene.wall_as_plan_wall(w) for wid, w in scene.walls.items() if scene.wall_length(wid) >= 1.0}
    if plan_walls:
        solid = unary_union([pw.polygon() for pw in plan_walls.values()])
        cuts = []
        for o in scene.openings.values():
            pw = plan_walls.get(o.wall_id)
            if pw is not None:
                from scan2cad.cad.plan import Opening

                cuts.append(Opening(o.id, o.kind, o.wall_id, o.offset_mm, o.width_mm, o.swing, o.hinge_at_start).cut(pw))
        if cuts:
            solid = solid.difference(unary_union(cuts))
        for poly in iter_polygons(solid):
            ext = np.array([P(c) for c in poly.exterior.coords], dtype=np.int32)
            cv2.fillPoly(wall_mask, [ext], 255)
            for hole in poly.interiors:
                h_pts = np.array([P(c) for c in hole.coords], dtype=np.int32)
                cv2.fillPoly(wall_mask, [h_pts], 0)
        full_mask |= wall_mask

    # Render openings (doors, sliding doors, windows, garage doors).
    from scan2cad.cad.plan import Opening

    for o in scene.openings.values():
        pw = plan_walls.get(o.wall_id)
        if pw is None:
            continue
        po = Opening(o.id, o.kind, o.wall_id, o.offset_mm, o.width_mm, o.swing, o.hinge_at_start)
        if o.kind == "door":
            for frame in door_frames(pw, po):
                cv2.polylines(full_mask, [np.array([P(pt) for pt in frame], dtype=np.int32)], True, 255, stroke + 1)
            hinge, leaf, closed = door_symbol(pw, po)
            ph, pl, pc = P(hinge), P(leaf), P(closed)
            cv2.line(full_mask, ph, pl, 255, stroke + 1)
            a0 = math.degrees(math.atan2(pl[1] - ph[1], pl[0] - ph[0]))
            a1 = math.degrees(math.atan2(pc[1] - ph[1], pc[0] - ph[0]))
            if (a1 - a0) % 360 > 180:
                a0, a1 = a1, a0
            r_px = max(1, int(round(math.dist(hinge, leaf) / max(0.5 * (scene.sx + scene.sy), 1e-6))))
            cv2.ellipse(full_mask, ph, (r_px, r_px), 0, a0, a0 + (a1 - a0) % 360, 255, stroke + 1)
        elif o.kind in ("window", "sliding_door", "garage_door"):
            for p, q in window_symbol(pw, po):
                cv2.line(full_mask, P(p), P(q), 255, stroke + 1)

    # Render placed fixtures (counters, wardrobes, appliances, stairs, chimneys, sanitary).
    for fx in scene.fixtures.values():
        poly = fx.outline_polygon()
        pts = np.array([P(c) for c in poly.exterior.coords], dtype=np.int32)
        cv2.fillPoly(full_mask, [pts], 255)
        for pl in fx.polylines():
            arr = np.array([P(c) for c in pl], dtype=np.int32)
            if len(arr) >= 2:
                cv2.polylines(full_mask, [arr], False, 255, stroke + 1)

    return wall_mask, full_mask


def _active_roi(scene: Scene, res: Result) -> np.ndarray:
    """Mask of the building area where residual ink should be audited (ignores title block & legend)."""
    H, W = res.page.gray.shape
    roi = np.zeros((H, W), np.uint8)
    if res.params.region is not None:
        x0, y0, x1, y1 = (int(round(v)) for v in res.params.region)
        roi[max(0, y0):min(H, y1), max(0, x0):min(W, x1)] = 255
        return roi
    if np.count_nonzero(res.walls.footprint):
        k = max(15, int(round(2.0 * res.walls.t_max))) | 1
        return cv2.dilate(res.walls.footprint, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    # Fall back to bounding box of scene walls.
    if scene.walls:
        xs, ys = [], []
        for wid in scene.walls:
            a, b = scene.wall_pts(wid)
            for pt in (a, b):
                px, py = scene.to_px(*pt)
                xs.append(px)
                ys.append(py)
        m = 60
        roi[max(0, int(min(ys)) - m):min(H, int(max(ys)) + m),
            max(0, int(min(xs)) - m):min(W, int(max(xs)) + m)] = 255
        return roi
    roi[:] = 255
    return roi


def compute_residual(scene: Scene, res: Result, include_masks: bool = True) -> ResidualReport:
    """Compute explain-away residual masks plus structured unexplained segments and phantom walls."""
    shape = res.page.gray.shape
    pen = max(1.0, res.walls.pen)
    wall_mask, full_mask = _render_scene_masks(scene, shape, pen)
    roi = _active_roi(scene, res)

    # Target ink = drawing ink inside ROI minus OCR text boxes and dimension lines.
    target = cv2.bitwise_and(res.walls.clean, roi)
    for w in res.words:
        x0, y0, x1, y1 = (int(round(v)) for v in w.box)
        target[max(0, y0 - 2):y1 + 3, max(0, x0 - 2):x1 + 3] = 0
    if res.scale and res.scale.dim_lines:
        r_dim = int(2 * pen + 2)
        for horizontal, pos, a, b in res.scale.dim_lines:
            if horizontal:
                target[max(0, int(pos) - r_dim):int(pos) + r_dim + 1, max(0, int(a) - r_dim):int(b) + r_dim] = 0
            else:
                target[max(0, int(a) - r_dim):int(b) + r_dim, max(0, int(pos) - r_dim):int(pos) + r_dim + 1] = 0

    tol = max(3, int(round(2.5 * pen + 1)))
    k_tol = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    model_dil = cv2.dilate(full_mask, k_tol)
    ink_dil = cv2.dilate(res.page.ink, k_tol)

    explained = cv2.bitwise_and(target, model_dil)
    unexplained = cv2.bitwise_and(target, cv2.bitwise_not(model_dil))
    phantom = cv2.bitwise_and(wall_mask, cv2.bitwise_not(ink_dil))

    total_ink = max(1, int(np.count_nonzero(target)))
    ratio = float(np.count_nonzero(explained)) / total_ink

    # 1. Detect phantom walls (placed walls with very little ink support on the drawing).
    phantom_walls: list[PhantomWall] = []
    for wid, we in scene.walls.items():
        if scene.wall_length(wid) < 100.0:
            continue
        pw = scene.wall_as_plan_wall(we)
        poly = pw.polygon()
        if poly.is_empty:  # contradicting dimensions can leave a wall without thickness
            continue
        pts = np.array([[int(round(scene.to_px(*c)[0])), int(round(scene.to_px(*c)[1]))]
                        for c in poly.exterior.coords], dtype=np.int32)
        x0, y0 = np.maximum(0, pts.min(axis=0))
        x1, y1 = np.minimum((shape[1], shape[0]), pts.max(axis=0) + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        sub = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(sub, [pts - np.array([x0, y0])], 255)
        area = int(np.count_nonzero(sub))
        if area < 10:
            continue
        support = float(np.count_nonzero(sub & ink_dil[y0:y1, x0:x1])) / area
        if support < 0.25:
            a, b = scene.wall_pts(wid)
            phantom_walls.append(PhantomWall(wid, support, scene.to_px(*a), scene.to_px(*b)))
    phantom_walls.sort(key=lambda pw: pw.ink_support)

    # 2. Extract prominent unexplained linear strokes (strong candidates for missed interior walls).
    mean_s = max(0.5 * (scene.sx + scene.sy), 1e-6)
    min_len_px = max(18, int(round(550.0 / mean_s)))
    raw_segs = cv2.HoughLinesP(
        unexplained, 1, np.pi / 180,
        threshold=max(12, int(round(0.6 * min_len_px))),
        minLineLength=min_len_px,
        maxLineGap=max(4, int(round(3.0 * pen))),
    )
    rooms = [(r.name, Polygon(r.polygon)) for r in res.plan.rooms]
    unexplained_segs: list[UnexplainedSegment] = []
    if raw_segs is not None:
        # Cluster and deduplicate near-parallel overlapping unexplained segments.
        cands = []
        for x0, y0, x1, y1 in raw_segs.reshape(-1, 4):
            dx, dy = float(x1 - x0), float(y1 - y0)
            L_px = math.hypot(dx, dy)
            if L_px < min_len_px:
                continue
            ang = abs(math.degrees(math.atan2(dy, dx))) % 180
            orient = "horizontal" if (ang < 10 or ang > 170) else ("vertical" if 80 < ang < 100 else "angled")
            p0_mm, p1_mm = scene.to_mm(x0, y0), scene.to_mm(x1, y1)
            L_mm = math.dist(p0_mm, p1_mm)
            cands.append((L_mm, (float(x0), float(y0)), (float(x1), float(y1)), orient))
        cands.sort(key=lambda it: -it[0])
        kept_mid: list[tuple[float, float, str]] = []
        for L_mm, p0, p1, orient in cands:
            mx, my = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
            if any(o == orient and math.hypot(mx - kx, my - ky) < max(20.0, 450.0 / mean_s) for kx, ky, o in kept_mid):
                continue
            kept_mid.append((mx, my, orient))
            mid_mm = Point(*scene.to_mm(mx, my))
            rname = next((nm for nm, poly in rooms if poly.contains(mid_mm)), "")
            unexplained_segs.append(UnexplainedSegment(p0, p1, L_mm, orient, rname))
            if len(unexplained_segs) >= 15:
                break

    return ResidualReport(
        explained_ratio=ratio,
        unexplained_segments=unexplained_segs,
        phantom_walls=phantom_walls,
        explained_mask=explained if include_masks else None,
        unexplained_mask=unexplained if include_masks else None,
        phantom_mask=phantom if include_masks else None,
    )


def render_residual_image(scene: Scene, res: Result, region=None, max_side: int = 1400) -> tuple[bytes, str]:
    """Render a 3-color explain-away diff PNG (green=explained, red=unexplained, blue=phantom) with px grid."""
    from scan2cad.cad.agent import _crop_box, _grid

    rep = compute_residual(scene, res, include_masks=True)
    gray = res.page.gray
    x0, y0, x1, y1 = _crop_box(gray.shape, region)

    # Soft faded drawing canvas so green/red/blue pop clearly.
    crop_g = gray[y0:y1, x0:x1]
    base = (crop_g.astype(np.float32) * 0.25 + 190.0).astype(np.uint8)
    vis = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)

    exp = rep.explained_mask[y0:y1, x0:x1] > 0
    unexp = rep.unexplained_mask[y0:y1, x0:x1] > 0
    phan = rep.phantom_mask[y0:y1, x0:x1] > 0

    # BGR colors: green = explained, vivid red = unexplained, vivid blue = phantom.
    vis[exp] = (60, 175, 75)
    vis[phan] = (230, 110, 20)
    vis[unexp] = (35, 35, 235)

    k = min(4.0, max_side / max(1, max(x1 - x0, y1 - y0)))
    if abs(k - 1.0) > 0.02:
        interp = cv2.INTER_AREA if k < 1 else cv2.INTER_NEAREST
        vis = cv2.resize(vis, (int(round(vis.shape[1] * k)), int(round(vis.shape[0] * k))), interpolation=interp)
    _grid(vis, x0, y0, k)
    ok, png = cv2.imencode(".png", vis)
    cap = (f"explain-away residual view x {x0}..{x1}, y {y0}..{y1} "
           f"(green=explained {rep.explained_ratio * 100:.1f}%, red=unexplained ink, blue=phantom model; "
           f"{len(rep.unexplained_segments)} unexplained strokes, {len(rep.phantom_walls)} phantom walls)")
    return png.tobytes(), cap
