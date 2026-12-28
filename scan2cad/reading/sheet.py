"""Load a sheet (PDF page or image) as grey pixels, remembering its paper size when that is known."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

PDF_DPI = 300  # 0.085 mm of paper per pixel: about 4 mm in a 1:50 drawing
MM_PER_INCH = 25.4


@dataclass
class Sheet:
    gray: np.ndarray
    paper_mm_per_px: float | None  # None for photos and images without a trustworthy size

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
