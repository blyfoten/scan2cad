"""Take the last waves out of a photographed plan.

Paper in a photo is folded and curled, so even after its corners are squared up, walls that are level in
the drawing come out slightly slanted. Nearly every wall in a plan is meant to be level or plumb, so this
finds the gentlest bend of the whole sheet that makes the edges of the reading so. Printed dimensions say how
far apart walls should be, which takes out what is stretched more in one place or direction than another.
"""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np
from scipy.optimize import least_squares

from scan2cad.reading.measure import Plan, measure
from scan2cad.reading.schema import map_points
from scan2cad.reading.sheet import Sheet

ROUNDS = 2  # times the picture is flattened; every time the lines are found better
NOISE = 0.001  # of the plan's larger side: how far a point is normally off a line it was traced on
DIMENSION_NOISE = 0.005  # ... and a printed dimension off what is left of the bend
KNOTS = 7  # control points along each side of the plan
MAX_SLANT = 0.12  # slope; steeper edges are real angled walls
MAX_LEAN = 0.4  # slope up to which an edge can be a level or plumb wall on a badly flattened sheet
LEANS = 0.03  # slope of the walls from which a plan is squared up before anything else
STIFFNESS = 0.3  # how much the bend resists curving
DIMENSION_WEIGHT = 1.0  # of a printed dimension, against a point on a wall
MISREAD = 0.08  # dimensions further than this from what the others say are left out
END_REACH = 0.012  # of the plan's larger side: how far a dimension's end may be from the face it measures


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
        # Rounded, or the first and last point of a ring can end up a hair apart.
        return np.round(pts + np.column_stack([w @ self.dx, w @ self.dy]), 6)


def _edges(plan: Plan) -> np.ndarray:
    rings = []
    for g in (plan.outline, *(r.shape for r in plan.rooms)):
        for p in getattr(g, "geoms", [g]):
            rings.append(np.asarray(p.exterior.coords))
    return np.vstack([np.hstack([r[:-1], r[1:]]) for r in rings])


def _known_lengths(plan: Plan, bend: Bend, edges: np.ndarray, along: int, trust: float) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Printed dimensions in one direction, as two points on the plan and their true distance.

    Where the ends of a dimension are near wall faces that are about as far apart as it says, those faces are
    used: they were measured on the drawn lines themselves. trust: how close lengths on the plan are, as a share.
    """
    aside = 1 - along
    p, q = bend(edges[:, :2]), bend(edges[:, 2:])
    d = q - p
    use = (np.abs(d[:, along]) < MAX_SLANT * np.abs(d[:, aside])) & (np.abs(d[:, aside]) > 0)
    p, d, raw = p[use], d[use], edges[use]
    reach = END_REACH * max(plan.outline.bounds[2:])

    def faces(point: np.ndarray) -> list[tuple[float, float, np.ndarray]]:
        """Position, cost and point on the plan of the faces near an end of a dimension."""
        at = bend(point[None])[0]
        t = np.clip((at - p)[:, aside] / d[:, aside], 0, 1)
        on = p + t[:, None] * d
        gap = np.abs(on - at)
        # The far end of a long house is a worse place to measure than the wall right beside the dimension.
        cost = 4 * (gap[:, along] / reach) ** 2 + 0.05 * gap[:, aside] / max(plan.outline.bounds[2:])
        return [(on[i, along], cost[i], raw[i, :2] + t[i] * (raw[i, 2:] - raw[i, :2]))
                for i in np.flatnonzero(gap[:, along] < reach)]

    dims = []
    for value, a, b in plan.dimensions:
        a, b = np.array(a, float), np.array(b, float)
        if value > 0 and abs(b - a)[aside] <= MAX_SLANT * abs(b - a)[along]:
            dims.append((float(value), a, b) if b[along] > a[along] else (float(value), b, a))
    if not dims:
        return []
    stretch = float(np.median([v / max(np.diff(bend(np.array([a, b])), axis=0)[0, along], 1.0) for v, a, b in dims]))
    out = []
    for v, a, b in dims:
        pairs = [(ca + cb + (((xb - xa) * stretch - v) / max(25.0, trust * v)) ** 2, pa, pb)
                 for xa, ca, pa in faces(a) for xb, cb, pb in faces(b) if xb > xa]
        out.append((*min(pairs, key=lambda c: c[0])[1:], v) if pairs else (a, b, v))
    return out


def find_bend(plan: Plan) -> Bend:
    bend = Bend(plan.outline.bounds)
    e = _edges(plan)
    ends = np.vstack([e[:, :2], e[:, 2:]])
    # Each line that is level or plumb in the drawing, as points that should end up equally high or equally far right.
    lines: tuple[list, list] = ([], [])
    for t in plan.traces or [np.array([a[:2], a[2:]]) for a in e]:
        d = np.abs(t[-1] - t[0])
        for across in (0, 1):
            if d[across] < MAX_SLANT * d[1 - across]:
                lines[across].append(t)
    index = np.arange(KNOTS * KNOTS).reshape(KNOTS, KNOTS)
    curve = []
    for grid in (index, index.T):
        for line in grid:
            for a, b, c in zip(line, line[1:], line[2:]):
                row = np.zeros(KNOTS * KNOTS)
                row[[a, b, c]] = 1, -2, 1
                curve.append(row)
    hold = np.vstack([np.array(curve) * STIFFNESS, np.eye(KNOTS * KNOTS) * 0.01])
    knots = np.array([(bend.x0 + i * bend.step, bend.y0 + j * bend.step) for j in range(KNOTS) for i in range(KNOTS)])
    span = max(plan.outline.bounds[2:])
    for trust in (0.03, 0.02, 0.01):  # each time the dimensions find their walls better
        shifts = []
        for across in (0, 1):  # x is shifted to make lines plumb, y to make them level
            rows, want = [np.zeros((0, KNOTS * KNOTS))], [np.zeros(0)]
            for t in lines[across]:
                w = bend.weights(t)
                rows.append(w - w.mean(0))
                want.append(t[:, across].mean() - t[:, across])
            noise = [np.full(sum(map(len, want)), NOISE * span)]
            known = _known_lengths(plan, bend, e, across, trust)
            stretch, sized = 1.0, False
            if len(known) >= 2:
                ratio = np.array([v / max(b[across] - a[across], 1.0) for a, b, v in known])
                stretch = float(np.median(ratio))
                good = [k for k, r in zip(known, ratio) if abs(r / stretch - 1) < MISREAD]
                if len(good) >= max(2, len(known) / 2):
                    a, b, v = (np.array(c) for c in zip(*good))
                    rows.append((bend.weights(b) - bend.weights(a)) * DIMENSION_WEIGHT)
                    want.append((v - (b - a)[:, across]) * DIMENSION_WEIGHT)
                    noise.append(np.full(len(v), DIMENSION_NOISE * span))
                    sized = True
                else:
                    stretch = 1.0
            base = (stretch - 1) * (knots[:, across] - knots[:, across].mean())
            rows, want = np.vstack(rows), np.concatenate(want)
            noise = np.concatenate(noise)
            want, weight, shift = want - rows @ base, np.ones(len(want)), base
            for _ in range(6):  # pieces that were traced along another line count less and less
                m = np.vstack([rows * weight[:, None], hold])
                shift = np.linalg.lstsq(m, np.r_[want * weight, np.zeros(len(hold))], rcond=None)[0]
                weight = 1 / (1 + ((rows @ shift - want) / noise) ** 2)
            shift = shift + base
            if not sized:  # a smaller plan has smaller errors too, so without dimensions the fit always shrinks it
                at = bend.weights(ends) @ shift
                shift = shift - np.polyfit(ends[:, across], at, 1)[0] * knots[:, across]
            shifts.append(shift - np.median(bend.weights(ends) @ shift))
        bend.dx, bend.dy = shifts
    return bend


def unbend(plan: Plan, bend: Bend, reading: dict) -> tuple[Sheet, dict, Callable]:
    """The picture with the bend taken out, the reading on that picture, and the way from there to the old picture."""
    k, o = plan.mm_per_px, np.array(plan.origin_px)
    return _redraw(plan.sheet, lambda p: bend((p - o) * k) / k + o, reading)


def unfold(sheet: Sheet, reading: dict) -> tuple[Sheet, dict, Callable]:
    """The same for the folds that were found over the whole sheet, keeping the plan where it is and as it is turned."""
    pts = np.array([(q["x"], q["y"]) for q in reading["outline"]], float)
    goal = sheet.unfold(pts)
    a, b = (pts - pts.mean(0)) @ [1, 1j], (goal - goal.mean(0)) @ [1, 1j]
    turn = np.vdot(b, a)
    turn /= abs(turn)

    def there(p: np.ndarray) -> np.ndarray:
        z = (sheet.unfold(p) - goal.mean(0)) @ [1, 1j] * turn
        return np.column_stack([z.real, z.imag]) + pts.mean(0)

    return _redraw(sheet, there, reading)


def _redraw(sheet: Sheet, there: Callable, reading: dict) -> tuple[Sheet, dict, Callable]:
    W, H = sheet.size
    rim = np.array([(x, y) for t in np.linspace(0, 1, 9) for x, y in ((t * W, 0), (t * W, H), (0, t * H), (W, t * H))])
    corner = np.floor(there(rim).min(0))
    w, h = np.ceil(there(rim).max(0) - corner).astype(int)

    def back(p: np.ndarray) -> np.ndarray:
        goal = np.asarray(p, float) + corner
        src = goal.copy()  # the bend is gentle, so stepping back by it a few times finds the way back
        for _ in range(12):
            src += goal - there(src)
        return src

    ys, xs = np.mgrid[0:h + 16:16, 0:w + 16:16]
    src = back(np.column_stack([xs.ravel(), ys.ravel()])).reshape(*xs.shape, 2)
    # cv2.resize lines up pixel edges, not centres.
    shift = np.float32([[1, 0, 7.5], [0, 1, 7.5]])
    maps = [cv2.warpAffine(cv2.resize(src[..., c].astype(np.float32), None, fx=16, fy=16, interpolation=cv2.INTER_LINEAR),
                           shift, (int(w), int(h)), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) for c in (0, 1)]
    gray = cv2.remap(sheet.gray, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    flat = Sheet(gray, sheet.paper_mm_per_px, sheet.rough_paper, lambda p: sheet.to_file(back(p)))
    return flat, map_points(reading, lambda x, y: tuple(map(float, there(np.array([[x, y]]))[0] - corner))), back


def upright(reading: dict, sheet: Sheet) -> tuple[Sheet, dict, Callable] | None:
    """The sheet with a plan that leans or narrows made square again, or None when it is square enough already.

    Paper corners in a photo are sometimes misplaced, and flattening the paper from them then skews the plan. Most
    walls of a building are at right angles, so the edges of the reading show how to undo that.
    """
    rings = [reading.get("outline", []), *(room["polygon"] for room in reading.get("rooms", []))]
    rings = [np.array([(q["x"], q["y"]) for q in ring], float) for ring in rings if len(ring) > 2]
    if not rings:
        return None
    e = np.vstack([np.hstack([c, np.roll(c, -1, axis=0)]) for c in rings])
    middle, half = (rings[0].min(0) + rings[0].max(0)) / 2, np.ptp(rings[0], axis=0).max() / 2
    p, q = (e[:, :2] - middle) / half, (e[:, 2:] - middle) / half
    d = np.abs(q - p)
    families = [np.flatnonzero((d[:, i] < MAX_LEAN * d[:, 1 - i]) & (d[:, 1 - i] > 0.1)) for i in (0, 1)]  # plumb, level
    if min(map(len, families)) < 3:
        return None

    def lean(p, q) -> float:
        out = []
        for i, use in enumerate(families):
            slope, length = (q - p)[use, i] / (q - p)[use, 1 - i], np.abs(q - p)[use, 1 - i]
            order = np.argsort(slope)
            out.append(abs(slope[order][np.searchsorted(np.cumsum(length[order]), length.sum() / 2)]))
        return max(out)

    if lean(p, q) < LEANS:
        return None
    matrix = lambda v: np.array([[1, v[0], 0], [v[1], 1, 0], [v[2], v[3], 1]])  # noqa: E731

    def moved(m, pts):
        h = np.column_stack([pts, np.ones(len(pts))]) @ m.T
        return h[:, :2] / h[:, 2:]

    def off(v):
        a, b = moved(matrix(v), p), moved(matrix(v), q)
        return np.r_[(np.concatenate([(b - a)[use, i] for i, use in enumerate(families)])), 0.03 * v[2:]]

    found = least_squares(off, np.zeros(4), loss="soft_l1", f_scale=0.01, bounds=(-0.5, 0.5))
    m = matrix(found.x)
    if lean(moved(m, p), moved(m, q)) > LEANS / 2:
        return None
    to_unit = np.array([[1 / half, 0, -middle[0] / half], [0, 1 / half, -middle[1] / half], [0, 0, 1]])
    m = np.linalg.inv(to_unit) @ m @ to_unit
    # Only the surroundings of the plan are kept: far away from it the correction can grow without limit.
    lo, hi = rings[0].min(0) - half, rings[0].max(0) + half
    lo, hi = np.maximum(lo, 0), np.minimum(hi, sheet.size)
    rim = moved(m, np.array([lo, (hi[0], lo[1]), hi, (lo[0], hi[1])]))
    corner = np.floor(rim.min(0))
    w, h = np.ceil(rim.max(0) - corner).astype(int)
    m = np.array([[1, 0, -corner[0]], [0, 1, -corner[1]], [0, 0, 1]]) @ m
    back = np.linalg.inv(m)
    gray = cv2.warpPerspective(sheet.gray, m, (int(w), int(h)), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    flat = Sheet(gray, sheet.paper_mm_per_px, sheet.rough_paper, lambda pts: sheet.to_file(moved(back, pts)))
    return flat, map_points(reading, lambda x, y: tuple(map(float, moved(m, np.array([[x, y]]))[0]))), lambda pts: moved(back, pts)


def settle(reading: dict, sheet: Sheet, scale_note: float | None = None, title: str = "", describe=None) -> Plan:
    """Measure a plan on a scan or photo, flattening its picture until the lines in it are straight."""
    describe = describe or (lambda x, y: (x, y))
    through = lambda then, back: lambda x, y: then(*back(np.array([[x, y]]))[0])  # noqa: E731
    if sheet.unfold and len(reading["outline"]) > 2:
        sheet, reading, back = unfold(sheet, reading)
        describe = through(describe, back)
    squared = upright(reading, sheet)
    if squared:
        sheet, reading, back = squared
        describe = through(describe, back)
    for look in range(ROUNDS + 1):
        plan = measure(reading, sheet.gray, sheet.paper_mm_per_px, scale_note, title, describe, sheet.rough_paper)
        plan.sheet = sheet
        if look == ROUNDS:
            break
        bend = find_bend(plan)
        if max(np.abs(bend.dx).max(), np.abs(bend.dy).max()) < plan.mm_per_px:
            break
        sheet, reading, back = unbend(plan, bend, reading)
        describe = through(describe, back)
    return plan
