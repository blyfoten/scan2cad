"""Work out how high a photographed sheet stands off the table, from the straight lines drawn on it.

Folds bring some parts of the paper closer to the camera than others. A point that stands off the table is seen too
far from the spot right below the camera, by a distance that grows with its height. So one unknown, the height,
moves points both sideways and lengthways: where frames, walls and tables bend sideways, they also tell how much the
sheet is stretched or squeezed lengthways, which no single line shows by itself.
"""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

KNOTS = 19  # heights along the longer side of the sheet
SHORTEST = 0.015  # of the photo's longer side: lines shorter than this are mostly letters
MAX_SLANT = 0.09  # slope; steeper lines are not meant to be level or plumb
STIFFNESS = 0.03  # how much the paper resists bending
FLATNESS = 0.003  # how much it wants to lie on the table
NOISE = 0.00025  # of the sheet's longer side: how far the end of a drawn line is normally off
FOCAL = 0.9  # of the photo's longer side; phones have 0.7 to 1.1, and the result hardly depends on it
ENOUGH = 60  # lines in each direction
MISPLACED = 0.02  # of the sheet's longer side: how far off the paper corners easily are


def _grid_weights(pts: np.ndarray, size: tuple[float, float], shape: tuple[int, int]) -> np.ndarray:
    """What each knot of a grid over the sheet adds to the bilinear value at each point."""
    nx, ny = shape
    g = np.clip(pts / size, 0, 1) * [nx - 1, ny - 1]
    i = np.minimum(g.astype(int), [nx - 2, ny - 2])
    f = g - i
    w = np.zeros((len(pts), nx * ny))
    for a in (0, 1):
        for b in (0, 1):
            w[np.arange(len(pts)), (i[:, 1] + b) * nx + i[:, 0] + a] = (
                np.where(a, f[:, 0], 1 - f[:, 0]) * np.where(b, f[:, 1], 1 - f[:, 1]))
    return w


def camera(there: np.ndarray, photo: tuple[int, int]) -> tuple[np.ndarray, float, np.ndarray]:
    """The spot of the table right below the camera and the camera's height, in pixels of the flattened sheet.

    Third, how long a pixel of that sheet really is across and down: only their ratio means anything.
    """
    w, h = photo
    f = FOCAL * max(w, h)
    b = np.linalg.inv([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]]) @ np.linalg.inv(there)
    pixel = np.linalg.norm(b[:, :2], axis=0)
    b /= np.sqrt(pixel[0] * pixel[1])
    at = -np.linalg.solve(np.column_stack([b[:, 0], b[:, 1], np.cross(b[:, 0], b[:, 1])]), b[:, 2])
    return at[:2], abs(float(at[2])), pixel


def find_relief(photo: np.ndarray, there: np.ndarray, size: tuple[int, int]) -> Callable[[np.ndarray], np.ndarray] | None:
    """Where points of the flattened sheet belong once its folds are taken out, or None if too few lines show it.

    there: 3 x 3 matrix that flattened the photo onto a sheet of this size, as if the paper were level.
    """
    found = cv2.createLineSegmentDetector().detect(photo)[0]
    lines = np.zeros((0, 4)) if found is None else np.reshape(found, (-1, 4)).astype(float)
    lines = lines[np.hypot(*(lines[:, 2:] - lines[:, :2]).T) > SHORTEST * max(photo.shape)]
    if not len(lines):
        return None

    def flat(p):
        q = np.column_stack([p, np.ones(len(p))]) @ there.T
        return q[:, :2] / q[:, 2:]

    a, b = flat(lines[:, :2]), flat(lines[:, 2:])
    inside = ((np.minimum(a, b) >= 0) & (np.maximum(a, b) <= size)).all(1)
    a, b = a[inside], b[inside]
    d = np.abs(b - a)
    level, plumb = d[:, 1] < MAX_SLANT * d[:, 0], d[:, 0] < MAX_SLANT * d[:, 1]
    if min(level.sum(), plumb.sum()) < ENOUGH:
        return None

    below, height, _ = camera(there, photo.shape[::-1])
    unit = max(size)
    shape = tuple(max(3, round((KNOTS - 1) * s / unit) + 1) for s in size)
    index = np.arange(shape[0] * shape[1]).reshape(shape[::-1])

    def moves(p: np.ndarray, across: int) -> np.ndarray:
        """How far every unknown moves the points across: the heights, and three ways in which the corners can be off."""
        c = (p - np.array(size) / 2) / unit
        lean = [c[:, 1 - across] * (across == 0), c[:, across] * c[:, 0], c[:, across] * c[:, 1]]
        return np.column_stack([_grid_weights(p, size, shape) * (below - p)[:, [across]] / height, np.transpose(lean) * unit])

    rows, want = [], []
    for use, across in ((level, 1), (plumb, 0)):  # both ends of a level line should come out equally high
        rows.append((moves(b, across) - moves(a, across))[use])
        want.append((a - b)[use, across])
    rows, want = np.vstack(rows), np.concatenate(want)

    total = index.size + 3
    at_corners = np.eye(total)[index[[0, 0, -1, -1], [0, -1, 0, -1]]]  # the sheet was flattened from its corners: height zero
    hold = [np.diag(np.r_[np.full(index.size, FLATNESS), np.full(3, unit * NOISE / MISPLACED)]), at_corners]
    for grid in (index, index.T):
        for line in grid:
            curve = np.zeros((len(line) - 2, total))
            for k, col in ((0, 1), (1, -2), (2, 1)):
                curve[np.arange(len(line) - 2), line[k:len(line) - 2 + k]] = col
            hold.append(curve * STIFFNESS)
    hold = np.vstack(hold)
    stiff = hold.T @ hold
    weight = np.ones(len(want))
    for _ in range(12):  # lines that really are a little slanted count less and less
        m = rows * weight[:, None]
        z = np.linalg.solve(m.T @ m + stiff, m.T @ (want * weight))
        weight = 1 / (1 + ((rows @ z - want) / (NOISE * unit)) ** 2)
    # Paper that climbs and drops is longer than it looks from above. It is as long as its size says between the corners,
    # so it is the level parts that look too long.
    heights = z[:index.size].reshape(index.shape)
    longer = []
    for across in (0, 1):
        step = size[across] / (shape[across] - 1)
        rise = np.diff(heights, axis=1 - across)
        path = np.cumsum(np.hypot(rise, step) - step, axis=1 - across)
        path = np.insert(path, 0, 0.0, axis=1 - across)
        total_path = path.take(-1, axis=1 - across).mean()
        longer.append((path - total_path / 2, 1 + total_path / size[across]))

    def unfold(p: np.ndarray) -> np.ndarray:
        grid, out = _grid_weights(p, size, shape), []
        for across, (path, stretch) in enumerate(longer):
            seen = p[:, across] + moves(p, across) @ z + grid @ path.ravel()
            out.append((seen - size[across] / 2) / stretch + size[across] / 2)
        return np.column_stack(out)

    return unfold
