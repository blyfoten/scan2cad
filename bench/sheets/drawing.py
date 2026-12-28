"""A drawing as a list of strokes, fills and texts on named layers, written to DXF and to PDF.

Positions are millimetres in the building with y up, like the plan. Pen widths, dashes and text heights are
millimetres on paper, because that is what makes a 1:50 and a 1:100 sheet look different.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pymupdf

from scan2cad.cad.dxf import new_doc
from scan2cad.cad.plan import Pt

FONTS = Path(__file__).parent / "fonts"
PT = 72 / 25.4  # points per mm
RGB = tuple[float, float, float]
BLACK: RGB = (0, 0, 0)


@dataclass
class Stroke:
    layer: str
    pts: list[Pt]
    pen: float = 0.18
    dash: tuple[float, ...] = ()
    color: RGB = BLACK
    closed: bool = False


@dataclass
class Fill:
    layer: str
    rings: list[list[Pt]]  # outer ring first, then holes
    color: RGB = BLACK


@dataclass
class Label:
    layer: str
    text: str
    pos: Pt  # middle of the text
    height: float  # capital height on paper
    angle: float = 0.0
    color: RGB = BLACK
    align: str = "middle"  # "left": pos is the left end


@dataclass
class Drawing:
    scale: float  # 1:scale
    paper: tuple[float, float]  # mm, wide and high
    origin: Pt = (0.0, 0.0)  # where the building's origin lies on the paper, mm from bottom left
    font: str = "Lato-Regular"
    items: list = field(default_factory=list)

    def line(self, layer: str, *pts: Pt, **kw) -> None:
        self.items.append(Stroke(layer, [tuple(map(float, p)) for p in pts], **kw))

    def circle(self, layer: str, c: Pt, r: float, **kw) -> None:
        self.arc(layer, c, r, 0, 360, closed=True, **kw)

    def arc(self, layer: str, c: Pt, r: float, a0: float, a1: float, **kw) -> None:
        n = max(6, int(abs(a1 - a0) / 7.5))
        angles = [math.radians(a0 + (a1 - a0) * i / n) for i in range(n + 1)]
        self.line(layer, *[(c[0] + r * math.cos(a), c[1] + r * math.sin(a)) for a in angles], **kw)

    def fill(self, layer: str, *rings: list[Pt], color: RGB = BLACK) -> None:
        self.items.append(Fill(layer, [[tuple(map(float, p)) for p in r] for r in rings], color))

    def text(self, layer: str, text: str, pos: Pt, height: float = 2.5, **kw) -> None:
        self.items.append(Label(layer, text, pos, height, **kw))

    def text_width(self, text: str, height: float) -> float:
        """Width in building mm."""
        return _font(self.font).text_length(text, _size(self.font, height)) / PT * self.scale

    def to_page(self, p: Pt) -> Pt:
        """Building mm to paper mm from the top left, before any printer has touched it."""
        return self.origin[0] + p[0] / self.scale, self.paper[1] - self.origin[1] - p[1] / self.scale

    def from_page(self, x: float, y: float) -> Pt:
        """Paper mm from the bottom left to building mm. Frames and title blocks are placed with this."""
        return (x - self.origin[0]) * self.scale, (y - self.origin[1]) * self.scale


_fonts: dict[str, pymupdf.Font] = {}


def _font(name: str) -> pymupdf.Font:
    if name not in _fonts:
        _fonts[name] = pymupdf.Font(fontfile=str(FONTS / f"{name}.ttf"))
    return _fonts[name]


def _size(font: str, height: float) -> float:
    """Font size in points that gives capitals of this height in mm."""
    return height * PT / 0.7


# --- DXF -------------------------------------------------------------------------------------------


def write_dxf(d: Drawing, path: Path) -> None:
    from ezdxf.enums import TextEntityAlignment

    doc = new_doc()
    doc.header["$LTSCALE"] = 1.0
    doc.styles.add("SHEET", font=f"{d.font}.ttf")
    msp = doc.modelspace()
    linetypes: dict[tuple, str] = {(): "BYLAYER"}
    for it in d.items:
        if it.layer not in doc.layers:
            doc.layers.add(it.layer)
        attribs = {"layer": it.layer}
        if it.color != BLACK:
            attribs["true_color"] = sum(int(round(c * 255)) << s for c, s in zip(it.color, (16, 8, 0)))
        if isinstance(it, Stroke):
            if it.dash not in linetypes:
                linetypes[it.dash] = f"DASH{len(linetypes)}"
                pattern = [v * d.scale * (1 if i % 2 == 0 else -1) for i, v in enumerate(it.dash)]
                doc.linetypes.add(linetypes[it.dash], [sum(map(abs, pattern)), *pattern])
            pts = it.pts[:-1] if it.closed and it.pts[0] == it.pts[-1] else it.pts
            msp.add_lwpolyline(pts, close=it.closed, dxfattribs={
                **attribs, "linetype": linetypes[it.dash], "lineweight": _lineweight(it.pen)})
        elif isinstance(it, Fill):
            hatch = msp.add_hatch(dxfattribs=attribs)
            hatch.set_solid_fill()
            for i, ring in enumerate(it.rings):
                hatch.paths.add_polyline_path(ring, is_closed=True, flags=1 if i == 0 else 16)
        else:
            align = TextEntityAlignment.MIDDLE_LEFT if it.align == "left" else TextEntityAlignment.MIDDLE_CENTER
            msp.add_text(it.text, height=it.height * d.scale, rotation=it.angle,
                         dxfattribs={**attribs, "style": "SHEET"}).set_placement(it.pos, align=align)
    doc.saveas(path)


def _lineweight(pen: float) -> int:
    from ezdxf.lldxf.const import VALID_DXF_LINEWEIGHTS

    return min((w for w in VALID_DXF_LINEWEIGHTS if w >= 0), key=lambda w: abs(w - pen * 100))


# --- PDF -------------------------------------------------------------------------------------------


@dataclass
class Printer:
    """What printing to PDF does to a drawing: the wrong size, a slight stretch, coordinates on a grid."""

    stretch: tuple[float, float] = (1.0, 1.0)
    offset: tuple[float, float] = (0.0, 0.0)  # mm
    dpi: float | None = None  # coordinates land on multiples of 1/dpi inch

    def __call__(self, p: Pt) -> Pt:
        return p[0] * self.stretch[0] + self.offset[0], p[1] * self.stretch[1] + self.offset[1]

    def snap(self, p: Pt) -> pymupdf.Point:
        x, y = (v * PT for v in self(p))
        if self.dpi:
            g = 72 / self.dpi
            x, y = round(x / g) * g, round(y / g) * g
        return pymupdf.Point(x, y)


def _by_hand(pts: list[Pt], rng: random.Random, wobble: float, closed: bool) -> list[Pt]:
    """Redraw a polyline (paper mm) with a slightly unsteady hand that overshoots its corners."""
    out: list[Pt] = []
    for p, q in zip(pts, pts[1:]):
        n = math.dist(p, q)
        if n < 1e-6:
            continue
        ux, uy = (q[0] - p[0]) / n, (q[1] - p[1]) / n
        over = rng.uniform(0, 0.6) if n > 8 and len(pts) < 8 else 0.0
        steps = max(1, int(n / 4))
        phase, waves, amp = rng.uniform(0, 6.3), rng.uniform(0.8, 2.2), wobble * rng.uniform(0.4, 1) * min(1, n / 25)
        for i in range(steps + 1):
            t = i / steps
            off = amp * math.sin(phase + waves * 6.283 * t)
            along = -over + (n + 2 * over) * t
            out.append((p[0] + ux * along - uy * off, p[1] + uy * along + ux * off))
    return out


def write_pdf(d: Drawing, path: Path, printer: Printer | None = None, wobble: float = 0.0, seed: int = 0) -> None:
    """wobble > 0 (mm on paper) makes it look drawn by hand."""
    printer = printer or Printer()
    rng = random.Random(seed)
    doc = pymupdf.open()
    page = doc.new_page(width=d.paper[0] * PT, height=d.paper[1] * PT)
    page.insert_font(fontname="F0", fontfile=str(FONTS / f"{d.font}.ttf"))
    shape = page.new_shape()

    def draw(pts: list[Pt]) -> None:
        shape.draw_polyline([printer.snap(p) for p in pts])

    for it in d.items:
        if isinstance(it, Stroke):
            pts = [d.to_page(p) for p in it.pts]
            closed = it.closed
            if closed and pts[0] != pts[-1]:
                pts.append(pts[0])
            if wobble:
                pts, closed = _by_hand(pts, rng, wobble, closed), False
            if len(pts) < 2:
                continue
            draw(pts)
            dash = f"[{' '.join(f'{v * PT:.2f}' for v in it.dash)}] 0" if it.dash else None
            shape.finish(width=it.pen * PT, color=it.color, closePath=closed, dashes=dash,
                         lineCap=1 if not it.dash else 0, lineJoin=0 if closed else 1)
        elif isinstance(it, Fill):
            for ring in it.rings:
                draw([d.to_page(p) for p in ring] + [d.to_page(ring[0])])
            shape.finish(width=0, color=None, fill=it.color, even_odd=True)
        else:
            size = _size(d.font, it.height)
            length = _font(d.font).text_length(it.text, size)
            x, y = (v * PT for v in printer(d.to_page(it.pos)))
            start = pymupdf.Point(x - (length / 2 if it.align == "middle" else 0), y + it.height * PT / 2)
            m = pymupdf.Matrix(printer.stretch[0], printer.stretch[1]).prerotate(it.angle)
            shape.insert_text(start, it.text, fontname="F0", fontsize=size, color=it.color,
                              morph=(pymupdf.Point(x, y), m))
    shape.commit()
    doc.subset_fonts()
    doc.save(path, garbage=3, deflate=True, no_new_id=True)
    doc.close()


def render(pdf: Path, dpi: float) -> np.ndarray:
    """First page as an RGB image."""
    with pymupdf.open(pdf) as doc:
        pix = doc[0].get_pixmap(dpi=round(dpi), alpha=False)
        return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).copy()
