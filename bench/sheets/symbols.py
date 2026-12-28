"""Furniture and installation symbols, drawn in a box of w by d mm whose back (y = 0) stands against a wall."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from bench.sheets.drawing import Drawing
from scan2cad.cad.plan import Opening, Pt, Wall


@dataclass
class Pen:
    """Draws in a box's own coordinates. `turn` is degrees counter-clockwise; `at` is the box's corner."""

    d: Drawing
    layer: str
    at: Pt
    turn: float
    style: dict

    def P(self, x: float, y: float) -> Pt:
        a = math.radians(self.turn)
        return (self.at[0] + x * math.cos(a) - y * math.sin(a), self.at[1] + x * math.sin(a) + y * math.cos(a))

    def line(self, *pts: Pt, closed: bool = False, **kw) -> None:
        self.d.line(self.layer, *[self.P(*p) for p in pts], closed=closed, **{**self.style, **kw})

    def rect(self, x0: float, y0: float, x1: float, y1: float, **kw) -> None:
        self.line((x0, y0), (x1, y0), (x1, y1), (x0, y1), closed=True, **kw)

    def ellipse(self, x: float, y: float, rx: float, ry: float | None = None, a0: float = 0, a1: float = 360, **kw) -> None:
        ry = ry or rx
        n = max(8, int((a1 - a0) / 12))
        pts = [(x + rx * math.cos(math.radians(a0 + (a1 - a0) * i / n)), y + ry * math.sin(math.radians(a0 + (a1 - a0) * i / n)))
               for i in range(n + 1)]
        self.line(*pts, closed=a1 - a0 == 360, **kw)

    def text(self, s: str, x: float, y: float, height: float = 1.6) -> None:
        self.d.text(self.layer, s, self.P(x, y), height, color=self.style.get("color", (0, 0, 0)))


def bed(p: Pen, w: float, d: float) -> None:
    p.rect(0, 0, w, d)
    n = 2 if w > 1300 else 1
    for i in range(n):
        p.rect(w / n * i + 70, 70, w / n * (i + 1) - 70, 480)
    p.line((0, 700), (w, 700))
    p.line((w, 700), (w * 0.55, 1150), (0, 700))


def sofa(p: Pen, w: float, d: float) -> None:
    p.rect(0, 0, w, d)
    p.line((0, 220), (w, 220))
    p.line((180, 220), (180, d))
    p.line((w - 180, 220), (w - 180, d))
    for i in range(1, round(w / 800)):
        p.line((w * i / round(w / 800), 220), (w * i / round(w / 800), d))


def table(p: Pen, w: float, d: float) -> None:
    p.rect(0, 450, w, d - 450)
    n = max(1, int(w // 600))
    for i in range(n):
        x = w * (i + 0.5) / n
        p.rect(x - 210, 0, x + 210, 400)
        p.rect(x - 210, d - 400, x + 210, d)


def round_table(p: Pen, w: float, d: float) -> None:
    p.ellipse(w / 2, d / 2, w / 2 - 420)
    for a in range(0, 360, 90):
        x, y = w / 2 + (w / 2 - 200) * math.cos(math.radians(a)), d / 2 + (d / 2 - 200) * math.sin(math.radians(a))
        p.ellipse(x, y, 190)


def desk(p: Pen, w: float, d: float) -> None:
    p.rect(0, 0, w, 700)
    p.ellipse(w / 2, 950, 230)


def wardrobe(p: Pen, w: float, d: float) -> None:
    p.rect(0, 0, w, d)
    n = max(1, round(w / 600))
    for i in range(1, n):
        p.line((w * i / n, 0), (w * i / n, d))
    for i in range(n):
        p.text("G", w * (i + 0.5) / n, d / 2)
    p.line((0, d / 2), (w, d / 2), dash=(1.2, 0.8))


def counter(p: Pen, w: float, d: float) -> None:
    """Kitchen run: fridge, cooker, sink."""
    p.rect(0, 0, w, d)
    p.line((600, 0), (600, d))
    p.text("K/F", 300, d / 2)
    x = w * 0.42
    p.rect(x, 40, x + 560, d - 40)
    for i in (0, 1):
        for j in (0, 1):
            p.ellipse(x + 150 + 260 * i, 170 + 260 * j, 90 if i == j else 65)
    p.rect(w - 1000, 90, w - 560, d - 100)
    p.rect(w - 520, 90, w - 200, d - 100)
    p.ellipse(w - 780, d / 2, 40)


def wc(p: Pen, w: float, d: float) -> None:
    p.rect(20, 0, w - 20, 190)
    p.ellipse(w / 2, 430, w / 2 - 20, 250)


def basin(p: Pen, w: float, d: float) -> None:
    p.rect(0, 0, w, d)
    p.ellipse(w / 2, d / 2 + 20, w * 0.36, d * 0.33)
    p.ellipse(w / 2, d / 2, 25)


def shower(p: Pen, w: float, d: float) -> None:
    p.rect(0, 0, w, d)
    p.line((0, 0), (w, d))
    p.line((w, 0), (0, d))
    p.ellipse(w / 2, d / 2, 60)


def bathtub(p: Pen, w: float, d: float) -> None:
    p.rect(0, 0, w, d)
    p.line((130, 80), (w - 300, 80))
    p.line((130, d - 80), (w - 300, d - 80))
    p.line((130, 80), (130, d - 80))
    p.ellipse(w - 300, d / 2, 230, d / 2 - 80, -90, 90)
    p.ellipse(260, d / 2, 30)


def machine(p: Pen, w: float, d: float) -> None:
    p.rect(0, 0, w, d)
    p.text("TM", w / 2, d / 2)


def shelf(p: Pen, w: float, d: float) -> None:
    p.rect(0, 0, w, d)
    p.line((0, 0), (w, d))


def car(p: Pen, w: float, d: float) -> None:
    p.rect(60, 0, w - 60, d, dash=(2.0, 1.0))
    p.rect(200, d * 0.3, w - 200, d * 0.72, dash=(2.0, 1.0))


def stairs(p: Pen, w: float, d: float) -> None:
    n = max(3, int(w // 250))
    p.rect(0, 0, w, d)
    for i in range(1, n):
        p.line((w * i / n, 0), (w * i / n, d))
    p.line((100, d / 2), (w - 150, d / 2))
    p.line((w - 400, d / 2 - 120), (w - 150, d / 2), (w - 400, d / 2 + 120))


# kind of room -> (symbol, name, width, depth, free space in front), most important first
Furniture = tuple[Callable, str, tuple[float, float], float, float]
FURNITURE: dict[str, list[Furniture]] = {
    "bedroom": [(bed, "bed", (900, 1800), 2050, 0), (wardrobe, "wardrobe", (1200, 2400), 600, 500), (desk, "desk", (1100, 1400), 1200, 0)],
    "living": [(sofa, "sofa", (1900, 2700), 900, 300), (table, "table", (1400, 2200), 1800, 0), (stairs, "stairs", (2600, 3400), 950, 300),
               (shelf, "shelf", (1200, 1800), 350, 300)],
    "kitchen": [(counter, "kitchen", (3000, 3600), 600, 700), (round_table, "table", (1900, 1900), 1900, 0)],
    "bath": [(wc, "wc", (400, 400), 700, 500), (basin, "basin", (600, 600), 480, 500), (shower, "shower", (900, 900), 900, 0),
             (bathtub, "bathtub", (1600, 1600), 700, 0), (machine, "washing_machine", (600, 600), 600, 300)],
    "laundry": [(machine, "washing_machine", (600, 600), 600, 400), (basin, "basin", (600, 600), 500, 400), (shelf, "shelf", (900, 1500), 400, 300)],
    "office": [(desk, "desk", (1400, 1800), 1200, 0), (shelf, "shelf", (1200, 1800), 350, 300)],
    "storage": [(shelf, "shelf", (800, 1400), 400, 200)],
    "garage": [(car, "car", (1900, 1900), 4500, 0), (shelf, "shelf", (1200, 1800), 500, 300)],
    "hall": [(wardrobe, "wardrobe", (1200, 1800), 600, 700)],
}


def sliding_door_symbol(wall: Wall, o: Opening) -> list[tuple[Pt, Pt]]:
    """Jambs plus two panels drawn as single lines. Our own CAD export draws them as outlines; the generated sheets
    keep this simpler style, so that saved AI readings and scores stay valid."""
    ux, uy = wall.direction
    nx, ny = -uy, ux
    cx, cy = o.center(wall)
    h, t = o.width / 2, wall.thickness / 2
    segs = []
    for k in (-1, 1):
        px, py = cx + k * ux * h, cy + k * uy * h
        segs.append(((px - nx * t, py - ny * t), (px + nx * t, py + ny * t)))
    # Two overlapping leaf tracks (55% each, offset across wall thickness)
    p1_a = (cx - ux * h + nx * t * 0.2, cy - uy * h + ny * t * 0.2)
    p1_b = (cx + ux * (h * 0.1) + nx * t * 0.2, cy + uy * (h * 0.1) + ny * t * 0.2)
    p2_a = (cx - ux * (h * 0.1) - nx * t * 0.2, cy - uy * (h * 0.1) - ny * t * 0.2)
    p2_b = (cx + ux * h - nx * t * 0.2, cy + uy * h - ny * t * 0.2)
    segs.extend([(p1_a, p1_b), (p2_a, p2_b)])
    return segs
