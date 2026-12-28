"""Load a sheet (PDF page or image) as grey pixels, remembering its paper size when that is known."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np

from scan2cad.reading.corners import refine_corners
from scan2cad.reading.relief import camera, find_relief
from scan2cad.reading.schema import PAPER_SIZES

PDF_DPI = 300  # 0.085 mm of paper per pixel: about 4 mm in a 1:50 drawing
MM_PER_INCH = 25.4
NEGATIVE = 0.8  # an image with more dark than this is a blueprint or a negative: light lines on a dark ground
MAX_SKEW = 0.06  # slope; steeper lines are not meant to be level or plumb
MIN_SKEW = 0.0008  # 1 px over a 1250 px wall
ISO_SHAPE = 0.05  # paper of unknown size whose sides are this close to 1 : 1.41 is taken to be A-something


@dataclass
class Sheet:
    gray: np.ndarray
    paper_mm_per_px: float | None  # None for images whose paper size is unknown
    rough_paper: bool = False  # True when the paper size was worked out from a photo, good to about 1 %
    to_file: Callable[[np.ndarray], np.ndarray] = staticmethod(lambda p: p)  # N x 2 pixels here -> pixels of the file
    unfold: Callable[[np.ndarray], np.ndarray] | None = None  # pixels here -> where they belong on paper without folds

    @property
    def size(self) -> tuple[int, int]:
        return self.gray.shape[1], self.gray.shape[0]


def page_count(path: Path) -> int:
    if Path(path).suffix.lower() != ".pdf":
        return 1
    import pymupdf

    with pymupdf.open(path) as doc:
        return len(doc)


def load(path: Path, page: int = 0) -> Sheet:
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        import pymupdf

        with pymupdf.open(path) as doc:
            pix = doc[page].get_pixmap(dpi=PDF_DPI, colorspace=pymupdf.csGRAY, alpha=False)
        gray = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.stride)[:, :pix.w].copy()
        return Sheet(gray, MM_PER_INCH / PDF_DPI)
    data = np.fromfile(path, np.uint8)
    gray = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"{path} is not a readable image (a Git LFS pointer, perhaps?)")
    if (gray < 90).mean() > NEGATIVE:
        gray = 255 - gray
    return Sheet(gray, None)


def fit_size(w: int, h: int, max_edge: int = 2576, max_tokens: int = 4784) -> tuple[int, int]:
    """Largest size a Claude model reads without shrinking the image itself (28 px per token)."""
    def fits(k: float) -> bool:
        cw, ch = math.ceil(w * k / 28), math.ceil(h * k / 28)
        return max(cw, ch) * 28 <= max_edge and cw * ch <= max_tokens

    if fits(1.0):
        return w, h
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if fits(mid) else (lo, mid)
    return max(1, int(w * lo)), max(1, int(h * lo))


def straighten(sheet: Sheet, photo: dict) -> Sheet:
    """Flatten a photographed sheet from its paper corners, and turn it so that the text reads upright.

    photo is the model's answer to prompts.PHOTO, with points in sheet pixels.
    """
    gray, mm_per_px, to_file, unfold = sheet.gray, sheet.paper_mm_per_px, sheet.to_file, None
    corners = np.array([[p["x"], p["y"]] for p in photo["paper_corners"]], np.float32)
    if len(corners) == 4 and cv2.isContourConvex(corners) and cv2.contourArea(corners) > 0.3 * gray.size:
        middle = corners.mean(0)
        corners = corners[np.argsort(np.arctan2(corners[:, 1] - middle[1], corners[:, 0] - middle[0]))]
        corners = refine_corners(gray, corners)
        sides = [float(np.linalg.norm(b - a)) for a, b in pairwise([*corners, corners[0]])]
        w, h = max(sides[0], sides[2]), max(sides[1], sides[3])
        if photo["paper_size"] in PAPER_SIZES:
            short, long = PAPER_SIZES[photo["paper_size"]]
            px = max(w, h)
            w, h = (px, px * short / long) if w > h else (px * short / long, px)
            mm_per_px = long / px
        else:
            w, h = _paper_shape(corners, w, h, sheet.size)
        w, h = round(w), round(h)
        flat = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
        there = cv2.getPerspectiveTransform(corners, flat)
        unfold = find_relief(gray, there, (w, h))
        gray = cv2.warpPerspective(gray, there, (w, h), flags=cv2.INTER_AREA, borderValue=255)
        to_file = _then(to_file, np.linalg.inv(there))
    turns = ["up", "right", "down", "left"].index(photo["text_top_points"])  # quarter turns anticlockwise
    h, w = gray.shape
    unturn = [np.eye(3), [[0, -1, w - 1], [1, 0, 0], [0, 0, 1]], [[-1, 0, w - 1], [0, -1, h - 1], [0, 0, 1]],
              [[0, 1, 0], [-1, 0, h - 1], [0, 0, 1]]][turns]
    return Sheet(np.ascontiguousarray(np.rot90(gray, turns)), mm_per_px, mm_per_px is not None, _then(to_file, np.array(unturn)),
                 unfold and _then(unfold, np.array(unturn)))


def _paper_shape(corners: np.ndarray, w: float, h: float, photo: tuple[int, int]) -> tuple[float, float]:
    """Width and height of paper of unknown size. Seen at an angle, one pair of sides looks too short for the other."""
    there = cv2.getPerspectiveTransform(corners, np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32))
    across, down = camera(there, photo)[2]
    ratio = w * across / (h * down)
    iso = math.sqrt(2) if ratio > 1 else 1 / math.sqrt(2)
    if abs(ratio / iso - 1) < ISO_SHAPE:
        ratio = iso
    return (w, w / ratio) if w > h else (h * ratio, h)


def _then(to_file, m: np.ndarray):
    """to_file for a picture whose pixels go to the old picture through the 3 x 3 matrix m."""
    def go(p):
        q = np.column_stack([p, np.ones(len(p))]) @ np.asarray(m, float).T
        return to_file(q[:, :2] / q[:, 2:])
    return go


def square_up(sheet: Sheet, box: tuple[float, float, float, float], margin: float = 0.04) -> Sheet:
    """The part of a scan or photo around one plan, with its long lines made level and plumb.

    Paper is never flat in a photo, so what is left after straighten() is corrected for each plan on its own.
    """
    x0, y0, x1, y1 = _with_margin(sheet, box, margin)
    gray = sheet.gray[y0:y1, x0:x1]
    crop = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]])
    h, w = gray.shape
    shrink = min(1.0, 2000 / max(h, w))
    small = cv2.resize(gray, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    lines = cv2.createLineSegmentDetector().detect(small)[0]
    lines = np.zeros((0, 4)) if lines is None else np.reshape(lines, (-1, 4))  # the shape differs by OpenCV version
    slopes = []
    for along in (0, 1):  # level lines, then plumb lines
        d = lines[:, 2:] - lines[:, :2]
        d = d[np.abs(d[:, along]) > 0.04 * max(small.shape)]
        s = d[:, 1 - along] / d[:, along]
        near = np.abs(s) < MAX_SKEW
        s, weight = s[near], np.abs(d[near, along])
        if len(s) < 6:
            return _part(sheet, gray, crop)
        order = np.argsort(s)
        slopes.append(float(s[order][np.searchsorted(np.cumsum(weight[order]), weight.sum() / 2)]))
    if max(map(abs, slopes)) < MIN_SKEW:
        return _part(sheet, gray, crop)
    level, plumb = slopes
    tilt = np.array([[1, plumb], [level, 1]]) / np.sqrt([1 + level ** 2, 1 + plumb ** 2])
    back = np.linalg.inv(tilt)
    middle = np.array([w / 2, h / 2])
    move = np.hstack([back, (middle - back @ middle)[:, None]])
    gray = cv2.warpAffine(gray, move, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return _part(sheet, gray, crop @ np.linalg.inv(np.vstack([move, [0, 0, 1]])))


def _part(sheet: Sheet, gray: np.ndarray, m: np.ndarray) -> Sheet:
    """A picture made from the sheet, whose pixels go to those of the sheet through the 3 x 3 matrix m."""
    return Sheet(gray, sheet.paper_mm_per_px, sheet.rough_paper, _then(sheet.to_file, m), sheet.unfold and _then(sheet.unfold, m))


def _with_margin(sheet: Sheet, box, margin: float) -> tuple[int, int, int, int]:
    W, H = sheet.size
    mx, my = (box[2] - box[0]) * margin, (box[3] - box[1]) * margin
    return (int(max(0, box[0] - mx)), int(max(0, box[1] - my)),
            int(min(W, box[2] + mx)), int(min(H, box[3] + my)))


@dataclass
class View:
    """A crop of the sheet, resized for the model, that can map points back to sheet pixels."""

    image: np.ndarray
    x0: float
    y0: float
    kx: float  # view pixels per sheet pixel
    ky: float

    @property
    def size(self) -> tuple[int, int]:
        return self.image.shape[1], self.image.shape[0]

    def to_sheet(self, x: float, y: float) -> tuple[float, float]:
        return x / self.kx + self.x0, y / self.ky + self.y0

    def from_sheet(self, x: float, y: float) -> tuple[float, float]:
        return (x - self.x0) * self.kx, (y - self.y0) * self.ky


def view(sheet: Sheet, box: tuple[float, float, float, float] | None = None, margin: float = 0.04) -> View:
    W, H = sheet.size
    x0, y0, x1, y1 = box or (0, 0, W, H)
    if box:
        mx, my = (x1 - x0) * margin, (y1 - y0) * margin
        x0, y0, x1, y1 = x0 - mx, y0 - my, x1 + mx, y1 + my
    x0, y0 = int(max(0, x0)), int(max(0, y0))
    x1, y1 = int(min(W, x1)), int(min(H, y1))
    if x1 - x0 < 10 or y1 - y0 < 10:
        raise ValueError(f"empty crop {box} on a {W} x {H} sheet")
    crop = sheet.gray[y0:y1, x0:x1]
    w, h = fit_size(x1 - x0, y1 - y0)
    if (w, h) != (x1 - x0, y1 - y0):
        crop = cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA)
        # Averaging fades hairlines to light grey; bring them back so the model can see them.
        crop = np.clip(255 - (255 - crop.astype(np.float32)) * 1.6, 0, 255).astype(np.uint8)
    return View(crop, x0, y0, w / (x1 - x0), h / (y1 - y0))
