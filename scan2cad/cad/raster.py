"""Loading PDFs and images into a clean, deskewed, binarised page."""

from __future__ import annotations

import io
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

MAX_SIDE = 5000  # px; larger inputs are downscaled (detail beyond this does not help)
PDF_DPI = 300


@dataclass
class Word:
    """A piece of text with its pixel box (x0, y0, x1, y1) in the page image."""

    text: str
    box: tuple[float, float, float, float]
    conf: float = 1.0
    vertical: bool = False  # reads bottom-to-top (vertical dimension text)

    @property
    def center(self) -> tuple[float, float]:
        return (self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2

    @property
    def size(self) -> float:
        """Text height in px (across the reading direction)."""
        w, h = self.box[2] - self.box[0], self.box[3] - self.box[1]
        return w if self.vertical else h


@dataclass
class VectorPath:
    """A single PDF vector primitive in page pixel coordinates with full stroke/fill/dash metadata."""

    pts: np.ndarray  # N x 2 float64 in page px
    width_pt: float  # stroke width in pt (-1.0 for fill-only)
    stroked: bool = True
    filled: bool = False
    dashed: bool = False
    is_curve: bool = False
    closed: bool = False
    fill_gray: float | None = None  # 0.0 (black) .. 1.0 (white) when filled


@dataclass
class Page:
    gray: np.ndarray  # uint8, white paper, dark ink, deskewed
    ink: np.ndarray  # uint8 0/255, 255 = ink
    dpi: float | None  # known pixel density (PDF render or trustworthy image metadata)
    paper_mm: tuple[float, float] | None  # known paper size (PDFs)
    words: list[Word] = field(default_factory=list)  # embedded text (vector PDFs)
    skew_deg: float = 0.0
    source: str = "image"
    pages: int = 1
    # Vector PDFs: stroked linework as (pen width in pt, N x 2 points in page px).
    vectors: list[tuple[float, np.ndarray]] = field(default_factory=list)
    # Rich vector PDF primitives (preserves dashes, curves, fills, colors for direct vector extraction).
    vector_paths: list[VectorPath] = field(default_factory=list)
    # PDFs: the document itself, so any region can be re-rendered sharply (see render_region).
    pdf: bytes | None = None
    pdf_index: int = 0
    px_per_pt: float = 1.0  # page px per PDF point
    rotation_deg: int = 0  # coarse 90/180/270 auto-rotation applied during load
    dewarped: bool = False  # True if perspective homography sheet rectification was applied
    printed: dict = field(default_factory=dict)  # the printed dimensions found before, by scale and place


def load(data: bytes, filename: str, page: int = 0) -> Page:
    vectors: list[tuple[float, np.ndarray]] = []
    vpaths: list[VectorPath] = []
    pdf, px_per_pt = None, 1.0
    rot_deg, dewarped = 0, False
    if data[:5] == b"%PDF-" or filename.lower().endswith(".pdf"):
        gray, dpi, paper, words, pages, vectors, vpaths = _load_pdf(data, page)
        source, pdf, px_per_pt = "pdf", data, dpi / 72
    else:
        gray, dpi = _load_image(data)
        paper, words, pages, source = None, [], 1, "image"
    scale = min(1.0, MAX_SIDE / max(gray.shape))
    if scale < 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        dpi = dpi * scale if dpi else None
        words = [Word(w.text, tuple(v * scale for v in w.box), w.conf, w.vertical) for w in words]
        vectors = [(w, pts * scale) for w, pts in vectors]
        vpaths = [VectorPath(vp.pts * scale, vp.width_pt, vp.stroked, vp.filled, vp.dashed,
                             vp.is_curve, vp.closed, vp.fill_gray) for vp in vpaths]
        px_per_pt *= scale
    if source == "image":
        from scan2cad.cad.preprocess import auto_orient, dewarp_sheet

        gray, rot_deg = auto_orient(gray)
        # Only attempt homography sheet dewarping when no trusted scan DPI is present (camera photos).
        if dpi is None:
            gray, dewarped = dewarp_sheet(gray)
    gray = normalize_background(gray)
    skew = estimate_skew(gray)
    if abs(skew) > 0.05:
        gray, words = rotate(gray, words, skew)
        vectors = []  # a rotated vector PDF is rare; fall back to the raster rather than transform
        vpaths = []
        pdf = None
    return Page(gray=gray, ink=binarize(gray), dpi=dpi, paper_mm=paper, words=words, skew_deg=skew,
                source=source, pages=pages, vectors=vectors, vector_paths=vpaths, pdf=pdf,
                pdf_index=page, px_per_pt=px_per_pt, rotation_deg=rot_deg, dewarped=dewarped)


def render_region(page: Page, box: tuple[int, int, int, int], zoom: float) -> np.ndarray | None:
    """Grey image of page px box (x0, y0, x1, y1) at `zoom` output px per page px, rendered from the
    PDF's vectors (real detail, not an enlarged raster). None if the page is not a usable PDF."""
    if page.pdf is None:
        return None
    import pymupdf

    x0, y0, x1, y1 = box
    doc = pymupdf.open(stream=page.pdf, filetype="pdf")
    pg = doc[min(page.pdf_index, len(doc) - 1)]
    k = page.px_per_pt
    clip = pymupdf.Rect(x0 / k, y0 / k, x1 / k, y1 / k)
    pix = pg.get_pixmap(clip=clip, dpi=max(72, int(round(72 * k * zoom))), colorspace=pymupdf.csGRAY, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    w, h = int(round((x1 - x0) * zoom)), int(round((y1 - y0) * zoom))
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA) if (img.shape[1], img.shape[0]) != (w, h) else img.copy()


def _load_pdf(data: bytes, index: int):
    import pymupdf

    doc = pymupdf.open(stream=data, filetype="pdf")
    page = doc[min(index, len(doc) - 1)]
    w_mm, h_mm = page.rect.width * 25.4 / 72, page.rect.height * 25.4 / 72
    dpi = min(PDF_DPI, MAX_SIDE / (max(w_mm, h_mm) / 25.4))
    pix = page.get_pixmap(dpi=int(dpi), colorspace=pymupdf.csGRAY, alpha=False)
    gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width).copy()
    real_dpi = pix.width / (w_mm / 25.4)
    k = real_dpi / 72
    words = []
    for x0, y0, x1, y1, text, *_ in page.get_text("words"):
        vertical = (y1 - y0) > 1.5 * (x1 - x0) and len(text) > 1
        words.append(Word(text, (x0 * k, y0 * k, x1 * k, y1 * k), 1.0, vertical))
    vectors, vpaths = _vector_lines(page, k)
    return gray, real_dpi, (w_mm, h_mm), merge_number_words(words), len(doc), vectors, vpaths


def _color_gray(col) -> float | None:
    if col is None:
        return None
    if isinstance(col, (int, float)):
        return float(col)
    if len(col) == 1:
        return float(col[0])
    if len(col) >= 3:
        return float(0.299 * col[0] + 0.587 * col[1] + 0.114 * col[2])
    return None


def _is_dashed(dashes) -> bool:
    if not dashes:
        return False
    s = str(dashes).strip()
    return bool(s and s != "[] 0" and not s.startswith("[]"))


def _vector_lines(page, k: float) -> tuple[list[tuple[float, np.ndarray]], list[VectorPath]]:
    """Paths of a PDF page as polylines in px, tagged with pen width and full stroke/fill/dash metadata.

    Fill-only paths (window glass, poché) are tagged -1 so they never mix with a stroke pen."""
    t = np.linspace(0, 1, 16)[:, None]
    out: list[tuple[float, np.ndarray]] = []
    vpaths: list[VectorPath] = []
    for path in page.get_drawings():
        kind = path.get("type") or ""
        stroked = "s" in kind
        filled = "f" in kind
        width = round(float(path.get("width") or 0), 2) if stroked else -1.0
        dashed = _is_dashed(path.get("dashes"))
        fill_gray = _color_gray(path.get("fill")) if filled else None
        closed_path = bool(path.get("closePath"))
        items = path["items"]
        # Collect multi-segment filled polygons as one closed VectorPath in addition to individual edges.
        if filled and len(items) >= 3 and all(it[0] == "l" for it in items):
            poly_pts = [[items[0][1].x, items[0][1].y]] + [[it[2].x, it[2].y] for it in items]
            arr = np.asarray(poly_pts, dtype=float) * k
            vpaths.append(VectorPath(arr, width, stroked=stroked, filled=True, dashed=dashed,
                                     is_curve=False, closed=True, fill_gray=fill_gray))
        stitched: list[np.ndarray] = []
        has_curve = False
        for it in items:
            op = it[0]
            is_curve = False
            closed = closed_path
            if op == "l":
                pts = np.array([[it[1].x, it[1].y], [it[2].x, it[2].y]], dtype=float)
            elif op == "c":  # cubic Bezier
                p0, p1, p2, p3 = (np.array([p.x, p.y], dtype=float) for p in it[1:5])
                pts = (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3
                is_curve = True
                has_curve = True
            elif op == "re":
                r = it[1]
                pts = np.array([[r.x0, r.y0], [r.x1, r.y0], [r.x1, r.y1], [r.x0, r.y1], [r.x0, r.y0]], dtype=float)
                closed = True
            elif op == "qu":
                q = it[1]
                pts = np.array([[q.ul.x, q.ul.y], [q.ur.x, q.ur.y], [q.lr.x, q.lr.y], [q.ll.x, q.ll.y], [q.ul.x, q.ul.y]], dtype=float)
                closed = True
            else:
                continue
            spts = pts * k
            out.append((width, spts))
            vpaths.append(VectorPath(spts, width, stroked=stroked, filled=filled, dashed=dashed,
                                     is_curve=is_curve, closed=closed, fill_gray=fill_gray))
            if stroked and not dashed and op in ("l", "c"):
                if stitched and np.linalg.norm(stitched[-1][-1] - spts[0]) <= max(1.5, 0.5 * k):
                    stitched.append(spts[1:])
                else:
                    if len(stitched) >= 2:
                        chain = np.vstack(stitched)
                        if len(chain) >= 6:
                            vpaths.append(VectorPath(chain, width, stroked=True, filled=False, dashed=False,
                                                     is_curve=has_curve or len(chain) >= 6, closed=False))
                    stitched = [spts]
        if len(stitched) >= 2:
            chain = np.vstack(stitched)
            if len(chain) >= 6:
                vpaths.append(VectorPath(chain, width, stroked=True, filled=False, dashed=False,
                                         is_curve=has_curve or len(chain) >= 6, closed=False))
    return out, vpaths


def render_vectors(vectors: list[tuple[float, np.ndarray]], widths: set[float], shape: tuple[int, int],
                   thickness: int = 2) -> np.ndarray:
    """Ink image (255 = ink) of only the vector lines drawn with the given pen widths."""
    img = np.zeros(shape, np.uint8)
    lines = [np.round(pts).astype(np.int32) for w, pts in vectors if w in widths]
    if lines:
        cv2.polylines(img, lines, False, 255, thickness)
    return img


def _load_image(data: bytes) -> tuple[np.ndarray, float | None]:
    img = Image.open(io.BytesIO(data))
    dpi = None
    info_dpi = img.info.get("dpi")
    if info_dpi:
        d = float(info_dpi[0])
        # 72 and 96 are software defaults, not real scan resolutions.
        if 100 <= d <= 2400 and round(d) not in (72, 96):
            dpi = d
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    gray = np.asarray(img.convert("L"))
    return gray, dpi


def merge_number_words(words: list[Word]) -> list[Word]:
    """Join "13" + "400" into "13 400" when they sit next to each other on one line."""
    out: list[Word] = []
    for w in sorted(words, key=lambda w: (w.vertical, round(w.center[1] if not w.vertical else w.center[0]), w.box[0])):
        if out and not w.vertical and not out[-1].vertical and w.text.isdigit() and out[-1].text.replace(" ", "").isdigit():
            p = out[-1]
            h = p.box[3] - p.box[1]
            same_line = abs(w.center[1] - p.center[1]) < 0.4 * h
            close = 0 <= w.box[0] - p.box[2] < 0.8 * h
            if same_line and close and len(w.text) == 3:
                out[-1] = Word(f"{p.text} {w.text}", (p.box[0], min(p.box[1], w.box[1]), w.box[2], max(p.box[3], w.box[3])),
                               min(p.conf, w.conf))
                continue
        out.append(w)
    return out


def normalize_background(gray: np.ndarray) -> np.ndarray:
    """Flatten uneven paper tone and lighting so one threshold fits the whole page."""
    k = max(15, (min(gray.shape) // 60) | 1)
    bg = cv2.dilate(gray, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    bg = cv2.GaussianBlur(bg, (0, 0), k / 2)
    norm = gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 1) * 255
    return np.clip(norm, 0, 255).astype(np.uint8)


def binarize(gray: np.ndarray) -> np.ndarray:
    # Mild smoothing only for estimating paper noise; threshold the sharper image so thin
    # 1-2 px lines on scans and low-res plans do not swell or wash out.
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    otsu, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    paper = float(np.median(gray))
    noise = 1.4826 * float(np.median(np.abs(gray[gray > paper - 25] - paper)))
    # On rough scans, faint thin lines may sit ~25-35 grey levels below paper after downsampling.
    t = max(min(otsu, 205), paper - max(24.0, 4.5 * noise))
    # Use a 3x3 median/light check only when paper is very noisy; otherwise threshold directly.
    src = blur if noise > 7.5 else gray
    ink = np.where(src < t, 255, 0).astype(np.uint8)
    if noise > 7.5:
        # Recover thin dark lines that 3x3 Gaussian blur diluted below t on rough scans.
        t_sharp = paper - max(28.0, 5.0 * noise)
        ink = np.where((ink > 0) | (gray < t_sharp), 255, 0).astype(np.uint8)
    return ink


def estimate_skew(gray: np.ndarray, max_deg: float = 6.0) -> float:
    """Dominant small rotation of long straight lines (degrees, counter-clockwise positive)."""
    # LSD works on grey levels; on a binarised scan it only finds short jagged pieces.
    scale = min(1.0, 2000 / max(gray.shape))
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lines = lsd.detect(small)[0]
    if lines is None or len(lines) == 0:
        return 0.0
    l = lines.reshape(-1, 4)
    dx, dy = l[:, 2] - l[:, 0], l[:, 3] - l[:, 1]
    length = np.hypot(dx, dy)
    ang = np.degrees(np.arctan2(dy, dx))
    ang = (ang + 45) % 90 - 45  # fold to [-45, 45): horizontal and vertical lines agree
    keep = (length > 0.02 * max(small.shape)) & (np.abs(ang) < max_deg)
    if keep.sum() < 5:
        return 0.0
    a, w = ang[keep], length[keep]
    order = np.argsort(a)
    cum = np.cumsum(w[order])
    # Weighted median. A line drawn rotated counter-clockwise has a negative angle here (image y
    # points down), and cv2's positive angle rotates counter-clockwise, so the median is the fix.
    return float(a[order][np.searchsorted(cum, cum[-1] / 2)])


def rotate(gray: np.ndarray, words: list[Word], deg: float) -> tuple[np.ndarray, list[Word]]:
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    out = cv2.warpAffine(gray, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=255)
    moved = []
    for wd in words:
        cx, cy = wd.center
        nx, ny = M @ np.array([cx, cy, 1.0])
        hw, hh = (wd.box[2] - wd.box[0]) / 2, (wd.box[3] - wd.box[1]) / 2
        moved.append(Word(wd.text, (nx - hw, ny - hh, nx + hw, ny + hh), wd.conf, wd.vertical))
    return out, moved


def pen_width(ink: np.ndarray) -> float:
    """Most common thin-stroke width in px (from horizontal and vertical ink run lengths)."""
    runs = []
    for arr in (ink, ink.T):
        b = (arr > 0).astype(np.int8)
        d = np.diff(np.pad(b, ((0, 0), (1, 1))), axis=1)
        starts = np.argwhere(d == 1)
        ends = np.argwhere(d == -1)
        r = ends[:, 1] - starts[:, 1]
        # Only thin strokes (not filled walls) define the drafting pen width.
        runs.append(r[(r > 0) & (r <= 12)])
    r = np.concatenate(runs)
    if len(r) == 0:
        return 2.0
    counts = np.bincount(r)
    # Ignore 1-px speckles if 2-px strokes are nearly as common, and avoid over-estimating
    # when filled thin walls (e.g. 4-5 px) happen to outnumber thin lines.
    mode = int(np.argmax(counts[1:])) + 1
    p30 = float(np.percentile(r, 30))
    return float(max(1.0, min(mode, max(2.0, round(p30)))))
