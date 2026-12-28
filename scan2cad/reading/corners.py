"""Move the paper corners that a model pointed out onto the real edges of the paper in the photo."""

from __future__ import annotations

import cv2
import numpy as np

WORK = 1600  # longer side of the picture that edges are looked for in
REACH = 0.025  # of the longer side: how far off a corner can be
STRETCH = (0.02, 0.22)  # part of a side, from the corner, that is followed; further on, bent paper has left the line
BAND = 0.005  # of the longer side: brightness is compared over this width on both sides of an edge
CONTRAST = 10.0  # grey levels that the paper must differ by from what is around it
CLEAR = 0.7  # 1 is a perfect edge all along
FAR = 0.5  # how much less an edge counts at the end of the reach: a page or binder below the sheet has edges too


def _edge(gray: np.ndarray, corner: np.ndarray, other: np.ndarray, out: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """The side of the paper near one corner, as two points, or None if there is no clear edge.

    out: unit vector square to the side, pointing away from the paper.
    """
    reach, band = int(REACH * WORK), max(3, int(BAND * WORK))
    t = np.linspace(*STRETCH, 60)[:, None]
    base = corner + t * (other - corner)
    off = np.arange(-reach - band, reach + band + 1)
    pts = (base[:, None] + off[None, :, None] * out).astype(np.float32)
    rows = cv2.remap(gray, pts[..., 0], pts[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    total = np.cumsum(np.hstack([np.zeros((len(rows), 1)), rows]), axis=1)
    inner = (total[:, band:-band - 1] - total[:, :-2 * band - 1]) / band
    outer = (total[:, 2 * band + 1:] - total[:, band + 1:-band]) / band
    step = inner - outer  # one row per point along the side, one column per shift
    if np.isnan(step).mean() > 0.2:
        return None  # the edge is hardly in the picture
    step = np.nan_to_num(step)
    step /= np.maximum(np.abs(step).max(1, keepdims=True), CONTRAST)  # no stretch of table counts for more than another
    n = step.shape[1]
    k = np.linspace(0, 1, len(t))
    a, b = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    near = np.abs(a - b) < reach / 2  # the two ends of this short piece are off by about the same
    score = np.zeros((n, n))
    for row, f in zip(step, k):
        score += row[np.rint(a * (1 - f) + b * f).astype(int)]
    far = (np.abs(a - n // 2) + np.abs(b - n // 2)) / n
    score = np.where(near, np.abs(score) / len(t) * (1 - FAR * far), 0)
    i, j = np.unravel_index(int(score.argmax()), score.shape)
    if score[i, j] < CLEAR:
        return None
    return base[0] + (i - n // 2) * out, base[-1] + (j - n // 2) * out


def refine_corners(photo: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Corners (4 x 2, in order around the paper) moved to where the paper's edges cross. Ones with no clear edge stay."""
    shrink = min(1.0, WORK / max(photo.shape))
    small = cv2.resize(photo, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    gray = cv2.medianBlur(small, 5).astype(np.float32)
    c = np.asarray(corners, float) * shrink
    middle, out = c.mean(0), c.copy()
    for i in range(4):
        sides = []
        for other in (c[i - 1], c[(i + 1) % 4]):
            u = (other - c[i]) / np.linalg.norm(other - c[i])
            n = np.array([-u[1], u[0]])
            sides.append(_edge(gray, c[i], other, n if n @ (c[i] - middle) > 0 else -n))
        if None in sides:
            continue
        (p, q), (r, s) = sides
        m = np.column_stack([q - p, r - s])
        if abs(np.linalg.det(m)) < 0.3 * np.linalg.norm(q - p) * np.linalg.norm(r - s):
            continue
        at = p + np.linalg.solve(m, r - p)[0] * (q - p)
        if np.linalg.norm(at - c[i]) < 2 * REACH * WORK:
            out[i] = at
    return (out / shrink).astype(np.float32)
