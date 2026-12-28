"""Take the last waves out of a photographed plan.

Paper in a photo is folded and curled, so even after its corners are squared up, walls that are level in
the drawing come out slightly slanted. Nearly every wall in a plan is meant to be level or plumb, so this
finds the gentlest bend of the whole sheet that makes the edges of the reading so.
"""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
import shapely

from scan2cad.reading.measure import Opening, Plan, Room
from scan2cad.reading.sheet import Sheet

KNOTS = 7  # control points along each side of the plan
MAX_SLANT = 0.12  # slope; steeper edges are real angled walls
STIFFNESS = 0.05  # how much the bend resists curving


class Bend:
    """A smooth shift of x and of y, given by bilinear interpolation between control points."""

    def __init__(self, box: tuple[float, float, float, float]):
        self.x0, self.y0, x1, y1 = box
        self.step = max(x1 - self.x0, y1 - self.y0) / (KNOTS - 1)
        self.dx = np.zeros(KNOTS * KNOTS)
        self.dy = np.zeros(KNOTS * KNOTS)

    def weights(self, pts: np.ndarray) -> np.ndarray:
        g = np.clip((pts - [self.x0, self.y0]) / self.step, 0, KNOTS - 1)
        i = np.minimum(g.astype(int), KNOTS - 2)
        f = g - i
        w = np.zeros((len(pts), KNOTS * KNOTS))
        rows = np.arange(len(pts))
        for a in (0, 1):
            for b in (0, 1):
                part = np.where(a, f[:, 0], 1 - f[:, 0]) * np.where(b, f[:, 1], 1 - f[:, 1])
                w[rows, (i[:, 1] + b) * KNOTS + i[:, 0] + a] += part
        return w

    def __call__(self, pts: np.ndarray) -> np.ndarray:
        w = self.weights(pts)
        return pts + np.column_stack([w @ self.dx, w @ self.dy])


def _edges(plan: Plan) -> np.ndarray:
    rings = []
    for g in (plan.outline, *(r.shape for r in plan.rooms)):
        for p in getattr(g, "geoms", [g]):
            rings.append(np.asarray(p.exterior.coords))
    return np.vstack([np.hstack([r[:-1], r[1:]]) for r in rings])


def find_bend(plan: Plan) -> Bend:
    bend = Bend(plan.outline.bounds)
    e = _edges(plan)
    p, q = e[:, :2], e[:, 2:]
    d = np.abs(q - p)
    index = np.arange(KNOTS * KNOTS).reshape(KNOTS, KNOTS)
    curve = []
    for lines in (index, index.T):
        for line in lines:
            for a, b, c in zip(line, line[1:], line[2:]):
                row = np.zeros(KNOTS * KNOTS)
                row[[a, b, c]] = 1, -2, 1
                curve.append(row)
    size = np.sqrt(d.sum(1).mean())
    hold = np.vstack([np.array(curve) * STIFFNESS, np.eye(KNOTS * KNOTS) * 0.01]) * size
    for along, across in ((0, 1), (1, 0)):
        use = (d[:, across] < MAX_SLANT * d[:, along]) & (d[:, along] > 0)
        if not use.any():
            continue
        # The two ends of a level edge should end up equally high.
        weight = np.sqrt(d[use, along])[:, None] / 10
        rows = (bend.weights(q[use]) - bend.weights(p[use])) * weight
        want = -(q[use, across] - p[use, across])[:, None] * weight
        shift = np.linalg.lstsq(np.vstack([rows, hold]), np.vstack([want, np.zeros((len(hold), 1))]), rcond=None)[0][:, 0]
        shift -= np.median(bend.weights(np.vstack([p, q])) @ shift)
        if across:
            bend.dy = shift
        else:
            bend.dx = shift
    return bend


def flatten(plan: Plan) -> Plan:
    """The plan and its picture with the bend taken out. Plans that are level already come back unchanged."""
    bend = find_bend(plan)
    if max(np.abs(bend.dx).max(), np.abs(bend.dy).max()) < plan.mm_per_px:
        return plan

    def move(g):
        return shapely.transform(g, bend)

    points = lambda pts: tuple(tuple(map(float, p)) for p in bend(np.array(pts, float)))  # noqa: E731
    sheet = plan.sheet
    if sheet is not None:
        H, W = sheet.gray.shape
        k, (ox, oy) = plan.mm_per_px, plan.origin_px
        # remap needs the way back; the bend is gentle, so stepping back by it a few times finds that.
        ys, xs = np.mgrid[0:H + 16:16, 0:W + 16:16]
        goal = np.column_stack([(xs.ravel() - ox) * k, (ys.ravel() - oy) * k]).astype(float)
        src = goal.copy()
        for _ in range(8):
            src += goal - bend(src)
        grid = lambda c, o: cv2.resize((src[:, c] / k + o).reshape(xs.shape).astype(np.float32), None,  # noqa: E731
                                       fx=16, fy=16, interpolation=cv2.INTER_LINEAR)
        # cv2.resize lines up pixel edges, not centres.
        shift = np.float32([[1, 0, 7.5], [0, 1, 7.5]])
        maps = [cv2.warpAffine(grid(c, o), shift, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
                for c, o in ((0, ox), (1, oy))]
        sheet = Sheet(cv2.remap(sheet.gray, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE),
                      sheet.paper_mm_per_px, sheet.rough_paper)
    return replace(
        plan, walls=move(plan.walls), outline=move(plan.outline), sheet=sheet,
        rooms=[Room(r.name, r.printed_area_m2, move(r.shape)) for r in plan.rooms],
        openings=[Opening(o.kind, move(o.shape), points(o.swing) if o.swing else None) for o in plan.openings],
        dimensions=[(v, *points((a, b))) for v, a, b in plan.dimensions])
