"""Direct vector-PDF to DXF conversion.

Most "scanned" architectural PDFs are not scans. They are CAD drawings plotted straight to PDF,
and they still contain the original vector geometry: 5,000-12,000 real paths per sheet in the
sample corpus, razor sharp, with a live text layer. For those, computer vision is the wrong tool
entirely -- there is nothing to reconstruct, only a coordinate system to convert.

That also fixes scale, which the raster pipeline can only estimate. A PDF point is exactly
1/72 inch, so page millimetres are known; multiply by the plot scale from the title block
("SKALA 1:50", read from the text layer rather than OCR) and the output is in real millimetres.

Use `classify_pdf` to decide which path a file should take. A true raster scan still belongs in
the CV pipeline.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import ezdxf

PT_TO_MM = 25.4 / 72.0

# "SKALA 1:50", "Scale 1:100", "1:50" -- the plot ratio in a title block.
SCALE_PATTERN = re.compile(r"(?:skala|scale|målestokk|mittakaava)?\s*1\s*[:/]\s*(\d{1,4})", re.IGNORECASE)

BEZIER_STEPS = 12


@dataclass
class PdfProfile:
    """What a PDF page actually contains, and therefore how it should be converted."""

    path: str
    page_count: int = 0
    vector_paths: int = 0
    image_count: int = 0
    text_chars: int = 0
    raster_coverage: float = 0.0
    width_pt: float = 0.0
    height_pt: float = 0.0
    plot_scale: Optional[int] = None

    @property
    def is_vector(self) -> bool:
        """True when the page carries real geometry rather than a photograph of a drawing."""
        return self.vector_paths >= 200 and self.raster_coverage < 0.5

    @property
    def page_size_mm(self) -> Tuple[float, float]:
        return (self.width_pt * PT_TO_MM, self.height_pt * PT_TO_MM)

    def describe(self) -> str:
        w, h = self.page_size_mm
        kind = "vector CAD" if self.is_vector else "raster scan"
        scale = f"1:{self.plot_scale}" if self.plot_scale else "unknown scale"
        return (f"{os.path.basename(self.path)}: {kind}, {self.vector_paths} paths, "
                f"{w:.0f}x{h:.0f} mm, {scale}")


def _require_pymupdf():
    try:
        import pymupdf
    except ImportError as e:  # pragma: no cover - environment dependent
        raise RuntimeError("Vector PDF support needs PyMuPDF: pip install pymupdf") from e
    return pymupdf


def detect_plot_scale(text: str) -> Optional[int]:
    """Reads the plot ratio from a page's text layer, e.g. 'SKALA 1:50' -> 50.

    This is the real text a CAD program wrote, not OCR of a picture of it, so it is exact.
    Architectural ratios only: 1:20 through 1:500, which excludes stray numbers like '1:1'
    scale-bar labels and revision codes.
    """
    best = None
    for match in SCALE_PATTERN.finditer(text or ""):
        try:
            ratio = int(match.group(1))
        except ValueError:
            continue
        if 20 <= ratio <= 500:
            # Prefer the first plausible ratio; title blocks put the drawing scale first.
            best = ratio if best is None else min(best, ratio)
    return best


def read_plot_scale_via_vision(
    pdf_path: str,
    page_index: int = 0,
    cache_dir: Optional[str] = None,
) -> Optional[int]:
    """Reads the plot ratio off the rendered title block with one cached vision call.

    These title blocks plot their text as vector outlines, so `SKALA 1:100` is drawn geometry
    rather than characters and the text layer cannot supply it. Guessing instead is worse than
    it sounds: one sheet set here mixes 1:50 plans with 1:100 sheets, and a wrong ratio scales
    the whole drawing while still looking entirely reasonable.
    """
    try:
        from scan2cad.ai_roi import AIRegionProposer
    except ImportError:
        return None

    pymupdf = _require_pymupdf()
    proposer = AIRegionProposer(cache_dir=cache_dir) if cache_dir else AIRegionProposer()

    with pymupdf.open(pdf_path) as doc:
        if doc.page_count == 0:
            return None
        page = doc[min(page_index, doc.page_count - 1)]
        pix = page.get_pixmap(dpi=140)

    import numpy as np
    buf = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    image = buf[:, :, :3][:, :, ::-1].copy()   # RGB -> BGR

    key = "scale_" + proposer.image_key(image)
    cached = proposer.load_cached(key)
    if cached is not None:
        ratio = (cached.excluded_regions or [{}])[0].get("plot_scale")
        return int(ratio) if ratio else None

    if not proposer.is_available():
        return None

    prompt = ("This is an architectural drawing sheet. Find the title block and read the drawing "
              "scale (Swedish 'SKALA', e.g. 1:50 or 1:100). Reply with STRICT JSON only: "
              '{\"plot_scale\": <integer denominator>} , or {\"plot_scale\": null} if absent.')

    try:
        img_bytes = proposer._encode(image)
        raw = proposer._call_gemini(img_bytes, prompt) or proposer._call_openai(img_bytes, prompt)
    except Exception:
        return None
    if not raw:
        return None

    match = re.search(r'"plot_scale"\s*:\s*(\d{1,4})', raw)
    ratio = int(match.group(1)) if match else None
    if ratio is not None and not (10 <= ratio <= 1000):
        ratio = None

    from scan2cad.ai_roi import RegionProposals
    proposer.store(key, RegionProposals(excluded_regions=[{"kind": "title_block",
                                                          "plot_scale": ratio}], source="model"))
    return ratio


def classify_pdf(pdf_path: str, page_index: int = 0) -> PdfProfile:
    """Inspects a PDF page and reports whether it holds vector geometry or a raster scan."""
    pymupdf = _require_pymupdf()

    profile = PdfProfile(path=pdf_path)
    with pymupdf.open(pdf_path) as doc:
        profile.page_count = doc.page_count
        if doc.page_count == 0:
            return profile

        page = doc[min(page_index, doc.page_count - 1)]
        profile.width_pt = float(page.rect.width)
        profile.height_pt = float(page.rect.height)
        profile.vector_paths = len(page.get_drawings())

        images = page.get_images(full=True)
        profile.image_count = len(images)
        page_area = max(1e-6, page.rect.width * page.rect.height)
        for img in images:
            for rect in page.get_image_rects(img[0]) or []:
                profile.raster_coverage = max(
                    profile.raster_coverage, (rect.width * rect.height) / page_area
                )

        text = page.get_text()
        profile.text_chars = len(text.strip())
        profile.plot_scale = detect_plot_scale(text)

    return profile



def implied_building_size(pdf_path: str, plot_scale: int, page_index: int = 0) -> Optional[float]:
    """Longest straight run in the drawing area, in metres at the given plot scale.

    A blanket plot scale is a trap: a set of sheets for one house usually mixes a 1:50 plan with
    1:20 details and 1:100 site plans. If the longest wall on a "1:50" sheet comes out at 4 m,
    the ratio is wrong, and every measurement taken from the DXF will be wrong with it.
    """
    pymupdf = _require_pymupdf()
    with pymupdf.open(pdf_path) as doc:
        if doc.page_count == 0:
            return None
        page = doc[min(page_index, doc.page_count - 1)]
        width, height = page.rect.width, page.rect.height
        longest = 0.0
        for path in page.get_drawings():
            for item in path.get("items", []):
                if item[0] != "l":
                    continue
                a, b = item[1], item[2]
                # Ignore the sheet frame and title block: only the drawing area is informative.
                if not (0.03 * width < min(a.x, b.x) and max(a.x, b.x) < 0.72 * width):
                    continue
                if not (0.03 * height < min(a.y, b.y) and max(a.y, b.y) < 0.85 * height):
                    continue
                dx, dy = abs(b.x - a.x), abs(b.y - a.y)
                if dx < 0.4 or dy < 0.4:
                    longest = max(longest, dx, dy)
    if longest <= 0:
        return None
    return longest * PT_TO_MM * plot_scale / 1000.0


def _flatten_cubic(p0, p1, p2, p3, steps: int = BEZIER_STEPS) -> List[Tuple[float, float]]:
    pts = []
    for i in range(1, steps + 1):
        t = i / steps
        u = 1.0 - t
        x = u**3 * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t**3 * p3[0]
        y = u**3 * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t**3 * p3[1]
        pts.append((x, y))
    return pts


def _polylines_from_path(path: Dict[str, Any]) -> List[List[Tuple[float, float]]]:
    """Converts one PyMuPDF drawing path into polylines in PDF point coordinates."""
    polylines: List[List[Tuple[float, float]]] = []
    current: List[Tuple[float, float]] = []

    def flush():
        nonlocal current
        if len(current) > 1:
            polylines.append(current)
        current = []

    for item in path.get("items", []):
        op = item[0]
        if op == "l":                       # line: (op, p1, p2)
            p1, p2 = item[1], item[2]
            if not current:
                current = [(p1.x, p1.y)]
            elif abs(current[-1][0] - p1.x) > 1e-6 or abs(current[-1][1] - p1.y) > 1e-6:
                flush()
                current = [(p1.x, p1.y)]
            current.append((p2.x, p2.y))
        elif op == "c":                     # cubic bezier: (op, p1, p2, p3, p4)
            p1, p2, p3, p4 = item[1], item[2], item[3], item[4]
            if not current:
                current = [(p1.x, p1.y)]
            current.extend(_flatten_cubic((p1.x, p1.y), (p2.x, p2.y), (p3.x, p3.y), (p4.x, p4.y)))
        elif op == "re":                    # rectangle: (op, rect, orientation)
            rect = item[1]
            flush()
            polylines.append([
                (rect.x0, rect.y0), (rect.x1, rect.y0),
                (rect.x1, rect.y1), (rect.x0, rect.y1), (rect.x0, rect.y0),
            ])
        elif op == "qu":                    # quad: (op, quad)
            quad = item[1]
            flush()
            polylines.append([
                (quad.ul.x, quad.ul.y), (quad.ur.x, quad.ur.y),
                (quad.lr.x, quad.lr.y), (quad.ll.x, quad.ll.y), (quad.ul.x, quad.ul.y),
            ])

    flush()
    if path.get("closed") and polylines and len(polylines[-1]) > 2:
        last = polylines[-1]
        if last[0] != last[-1]:
            last.append(last[0])
    return polylines


def convert(
    pdf_path: str,
    output_path: str,
    page_index: int = 0,
    plot_scale: Optional[int] = None,
    unit: str = "mm",
    include_text: bool = True,
    min_segment_mm: float = 0.05,
    calibration: float = 1.0,
) -> Dict[str, Any]:
    """Converts a vector PDF page to DXF at real-world scale.

    Geometry is transferred, not reconstructed: every path in the PDF becomes a polyline in the
    DXF, so the result is as accurate as the original plot. Y is flipped because PDF and
    PyMuPDF put the origin at the top-left while CAD puts it at the bottom-left.
    """
    pymupdf = _require_pymupdf()

    profile = classify_pdf(pdf_path, page_index)
    scale_ratio = plot_scale or profile.plot_scale
    if scale_ratio is None:
        scale_ratio = 1  # paper-size output; the caller can rescale once the ratio is known

    # Millimetres by default: architectural CAD is drawn in mm, and a drawing handed over in
    # metres reads 1000x too small against its own dimension strings.
    unit_divisor = {"mm": 1.0, "cm": 10.0, "m": 1000.0}.get(unit, 1.0)
    # point -> paper mm -> real mm -> requested unit
    #
    # `calibration` absorbs the difference between the nominal plot ratio and the one the sheet
    # was actually plotted at. A drawing plotted "to fit" lands a fraction of a percent off, which
    # is invisible on paper and shows up as a 5000 mm dimension measuring 5003.8. Measure one
    # known dimension in the output and pass true/measured; the whole sheet then lands exactly.
    factor = PT_TO_MM * scale_ratio * calibration / unit_divisor

    doc = ezdxf.new("R2018", setup=True)
    msp = doc.modelspace()
    for layer, colour in (("PDF_GEOMETRY", 7), ("PDF_TEXT", 3)):
        if layer not in doc.layers:
            doc.layers.new(name=layer, dxfattribs={"color": colour})

    # Stamp the drawing units so CAD software opens it at the right size rather than assuming.
    doc.units = {"mm": ezdxf.units.MM, "cm": ezdxf.units.CM, "m": ezdxf.units.M}.get(unit, ezdxf.units.MM)

    stats = {"polylines": 0, "vertices": 0, "texts": 0}
    min_segment = min_segment_mm * scale_ratio / unit_divisor

    with pymupdf.open(pdf_path) as pdf:
        page = pdf[min(page_index, pdf.page_count - 1)]
        height_pt = page.rect.height

        def to_cad(pt: Tuple[float, float]) -> Tuple[float, float]:
            return (pt[0] * factor, (height_pt - pt[1]) * factor)

        for path in page.get_drawings():
            for polyline in _polylines_from_path(path):
                points = [to_cad(p) for p in polyline]
                # Drop degenerate paths: plotted hairline artefacts and zero-length moves.
                if len(points) < 2:
                    continue
                span = max(
                    math.hypot(b[0] - a[0], b[1] - a[1])
                    for a, b in zip(points, points[1:])
                )
                if span < min_segment:
                    continue
                msp.add_lwpolyline(points, dxfattribs={"layer": "PDF_GEOMETRY"})
                stats["polylines"] += 1
                stats["vertices"] += len(points)

        if include_text:
            for block in page.get_text("dict").get("blocks", []):
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        content = span.get("text", "").strip()
                        if not content:
                            continue
                        origin = span.get("origin", (span["bbox"][0], span["bbox"][3]))
                        x, y = to_cad((origin[0], origin[1]))
                        height = max(1e-6, span.get("size", 8.0) * factor)
                        entity = msp.add_text(
                            content,
                            dxfattribs={"layer": "PDF_TEXT", "height": height},
                        )
                        entity.set_placement((x, y))
                        stats["texts"] += 1

    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
    doc.saveas(output_path)

    return {
        "output": output_path,
        "profile": profile,
        "plot_scale": scale_ratio,
        "calibration": calibration,
        "effective_scale": scale_ratio * calibration,
        "unit": unit,
        "units_per_point": factor,
        **stats,
    }
