"""Vector SVG rasterizer for ground-truth CAD drawings.

The ground-truth benchmark is only as good as the render it scores against. The previous
renderer handled `<path>` elements with M/L/Z commands and nothing else, which on a real
architectural export meant:

  - `h`/`H` (12,170 occurrences in 1st_floor_architectural.svg) were not in its command
    regex, so their arguments were swallowed into the preceding command and produced wrong
    endpoints rather than missing ones;
  - 518 `A` arc commands and 206 `<circle>` elements were dropped;
  - 26 group `transform` attributes were ignored, drawing that geometry in the wrong place;
  - every stroke was drawn 2px wide regardless of the file's own 0.4-0.6 stroke-width, which
    at render scale is sub-pixel. That fattening is what hid hairline-stroke failures from
    the benchmark.

This module parses the full path grammar, composes group transforms, and honours stroke
width, so the raster actually resembles the drawing.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

Matrix = Tuple[float, float, float, float, float, float]  # a, b, c, d, e, f
IDENTITY: Matrix = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)

_NUM = re.compile(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")
_CMD = re.compile(r"([MmZzLlHhVvCcSsQqTtAa])([^MmZzLlHhVvCcSsQqTtAa]*)")
_TRANSFORM = re.compile(r"(matrix|translate|scale|rotate|skewX|skewY)\s*\(([^)]*)\)")

CURVE_STEPS = 12
ARC_STEPS = 16


def _numbers(text: str) -> List[float]:
    return [float(n) for n in _NUM.findall(text)]


def _multiply(m1: Matrix, m2: Matrix) -> Matrix:
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (
        a1 * a2 + c1 * b2,
        b1 * a2 + d1 * b2,
        a1 * c2 + c1 * d2,
        b1 * c2 + d1 * d2,
        a1 * e2 + c1 * f2 + e1,
        b1 * e2 + d1 * f2 + f1,
    )


def _apply(m: Matrix, x: float, y: float) -> Tuple[float, float]:
    a, b, c, d, e, f = m
    return (a * x + c * y + e, b * x + d * y + f)


def _scale_of(m: Matrix) -> float:
    """Average linear scale of a matrix, for converting stroke width into device pixels."""
    a, b, c, d, _, _ = m
    return math.sqrt(abs(a * d - b * c)) or 1.0


def parse_transform(text: str) -> Matrix:
    """Composes an SVG transform attribute into a single matrix."""
    result = IDENTITY
    for name, args_text in _TRANSFORM.findall(text or ""):
        v = _numbers(args_text)
        if name == "matrix" and len(v) >= 6:
            m = (v[0], v[1], v[2], v[3], v[4], v[5])
        elif name == "translate" and v:
            m = (1.0, 0.0, 0.0, 1.0, v[0], v[1] if len(v) > 1 else 0.0)
        elif name == "scale" and v:
            sx = v[0]
            sy = v[1] if len(v) > 1 else sx
            m = (sx, 0.0, 0.0, sy, 0.0, 0.0)
        elif name == "rotate" and v:
            ang = math.radians(v[0])
            cos, sin = math.cos(ang), math.sin(ang)
            m = (cos, sin, -sin, cos, 0.0, 0.0)
            if len(v) >= 3:
                cx, cy = v[1], v[2]
                m = _multiply((1.0, 0.0, 0.0, 1.0, cx, cy), _multiply(m, (1.0, 0.0, 0.0, 1.0, -cx, -cy)))
        elif name == "skewX" and v:
            m = (1.0, 0.0, math.tan(math.radians(v[0])), 1.0, 0.0, 0.0)
        elif name == "skewY" and v:
            m = (1.0, math.tan(math.radians(v[0])), 0.0, 1.0, 0.0, 0.0)
        else:
            continue
        result = _multiply(result, m)
    return result


def _arc_to_points(
    x1: float, y1: float, rx: float, ry: float, phi_deg: float,
    large_arc: bool, sweep: bool, x2: float, y2: float,
) -> List[Tuple[float, float]]:
    """Flattens an SVG elliptical arc using the endpoint -> center parameterization."""
    if rx == 0 or ry == 0 or (x1 == x2 and y1 == y2):
        return [(x2, y2)]

    rx, ry = abs(rx), abs(ry)
    phi = math.radians(phi_deg)
    cos_p, sin_p = math.cos(phi), math.sin(phi)

    dx2 = (x1 - x2) / 2.0
    dy2 = (y1 - y2) / 2.0
    x1p = cos_p * dx2 + sin_p * dy2
    y1p = -sin_p * dx2 + cos_p * dy2

    # Scale radii up if they cannot span the endpoints.
    lam = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry)
    if lam > 1:
        s = math.sqrt(lam)
        rx, ry = rx * s, ry * s

    num = rx * rx * ry * ry - rx * rx * y1p * y1p - ry * ry * x1p * x1p
    den = rx * rx * y1p * y1p + ry * ry * x1p * x1p
    coef = math.sqrt(max(0.0, num / den)) if den else 0.0
    if large_arc == sweep:
        coef = -coef
    cxp = coef * rx * y1p / ry
    cyp = -coef * ry * x1p / rx

    cx = cos_p * cxp - sin_p * cyp + (x1 + x2) / 2.0
    cy = sin_p * cxp + cos_p * cyp + (y1 + y2) / 2.0

    def angle(ux: float, uy: float, vx: float, vy: float) -> float:
        dot = ux * vx + uy * vy
        norm = math.hypot(ux, uy) * math.hypot(vx, vy)
        if norm == 0:
            return 0.0
        a = math.acos(max(-1.0, min(1.0, dot / norm)))
        return -a if (ux * vy - uy * vx) < 0 else a

    theta1 = angle(1.0, 0.0, (x1p - cxp) / rx, (y1p - cyp) / ry)
    delta = angle((x1p - cxp) / rx, (y1p - cyp) / ry, (-x1p - cxp) / rx, (-y1p - cyp) / ry)
    if not sweep and delta > 0:
        delta -= 2 * math.pi
    elif sweep and delta < 0:
        delta += 2 * math.pi

    pts = []
    for i in range(1, ARC_STEPS + 1):
        t = theta1 + delta * (i / ARC_STEPS)
        px = cos_p * rx * math.cos(t) - sin_p * ry * math.sin(t) + cx
        py = sin_p * rx * math.cos(t) + cos_p * ry * math.sin(t) + cy
        pts.append((px, py))
    return pts


def _bezier(p0, p1, p2, p3=None) -> List[Tuple[float, float]]:
    """Flattens a quadratic (p3 None) or cubic bezier."""
    pts = []
    for i in range(1, CURVE_STEPS + 1):
        t = i / CURVE_STEPS
        u = 1 - t
        if p3 is None:
            x = u * u * p0[0] + 2 * u * t * p1[0] + t * t * p2[0]
            y = u * u * p0[1] + 2 * u * t * p1[1] + t * t * p2[1]
        else:
            x = u**3 * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t**3 * p3[0]
            y = u**3 * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t**3 * p3[1]
        pts.append((x, y))
    return pts


def path_to_polylines(d: str) -> List[List[Tuple[float, float]]]:
    """Parses a path `d` attribute into flattened polylines in user space.

    Supports the full command set: M/m L/l H/h V/v C/c S/s Q/q T/t A/a Z/z.
    """
    polylines: List[List[Tuple[float, float]]] = []
    current: List[Tuple[float, float]] = []
    cx = cy = sx = sy = 0.0
    prev_cubic: Optional[Tuple[float, float]] = None
    prev_quad: Optional[Tuple[float, float]] = None

    for cmd, args_text in _CMD.findall(d or ""):
        args = _numbers(args_text)
        rel = cmd.islower()
        up = cmd.upper()

        if up == "M":
            for i in range(0, len(args) - 1, 2):
                nx = cx + args[i] if rel else args[i]
                ny = cy + args[i + 1] if rel else args[i + 1]
                if i == 0:
                    if len(current) > 1:
                        polylines.append(current)
                    current = [(nx, ny)]
                    sx, sy = nx, ny
                else:
                    current.append((nx, ny))  # subsequent pairs are implicit lineto
                cx, cy = nx, ny
            prev_cubic = prev_quad = None

        elif up == "L":
            for i in range(0, len(args) - 1, 2):
                cx = cx + args[i] if rel else args[i]
                cy = cy + args[i + 1] if rel else args[i + 1]
                current.append((cx, cy))
            prev_cubic = prev_quad = None

        elif up == "H":
            for v in args:
                cx = cx + v if rel else v
                current.append((cx, cy))
            prev_cubic = prev_quad = None

        elif up == "V":
            for v in args:
                cy = cy + v if rel else v
                current.append((cx, cy))
            prev_cubic = prev_quad = None

        elif up == "C":
            for i in range(0, len(args) - 5, 6):
                p1 = (cx + args[i] if rel else args[i], cy + args[i + 1] if rel else args[i + 1])
                p2 = (cx + args[i + 2] if rel else args[i + 2], cy + args[i + 3] if rel else args[i + 3])
                p3 = (cx + args[i + 4] if rel else args[i + 4], cy + args[i + 5] if rel else args[i + 5])
                current.extend(_bezier((cx, cy), p1, p2, p3))
                cx, cy = p3
                prev_cubic = p2
            prev_quad = None

        elif up == "S":
            for i in range(0, len(args) - 3, 4):
                p1 = (2 * cx - prev_cubic[0], 2 * cy - prev_cubic[1]) if prev_cubic else (cx, cy)
                p2 = (cx + args[i] if rel else args[i], cy + args[i + 1] if rel else args[i + 1])
                p3 = (cx + args[i + 2] if rel else args[i + 2], cy + args[i + 3] if rel else args[i + 3])
                current.extend(_bezier((cx, cy), p1, p2, p3))
                cx, cy = p3
                prev_cubic = p2
            prev_quad = None

        elif up == "Q":
            for i in range(0, len(args) - 3, 4):
                p1 = (cx + args[i] if rel else args[i], cy + args[i + 1] if rel else args[i + 1])
                p2 = (cx + args[i + 2] if rel else args[i + 2], cy + args[i + 3] if rel else args[i + 3])
                current.extend(_bezier((cx, cy), p1, p2))
                cx, cy = p2
                prev_quad = p1
            prev_cubic = None

        elif up == "T":
            for i in range(0, len(args) - 1, 2):
                p1 = (2 * cx - prev_quad[0], 2 * cy - prev_quad[1]) if prev_quad else (cx, cy)
                p2 = (cx + args[i] if rel else args[i], cy + args[i + 1] if rel else args[i + 1])
                current.extend(_bezier((cx, cy), p1, p2))
                cx, cy = p2
                prev_quad = p1
            prev_cubic = None

        elif up == "A":
            for i in range(0, len(args) - 6, 7):
                rx, ry, rot = args[i], args[i + 1], args[i + 2]
                large = bool(args[i + 3])
                sweep = bool(args[i + 4])
                ex = cx + args[i + 5] if rel else args[i + 5]
                ey = cy + args[i + 6] if rel else args[i + 6]
                current.extend(_arc_to_points(cx, cy, rx, ry, rot, large, sweep, ex, ey))
                cx, cy = ex, ey
            prev_cubic = prev_quad = None

        elif up == "Z":
            if current:
                current.append((sx, sy))
                polylines.append(current)
                current = [(sx, sy)]
            cx, cy = sx, sy
            prev_cubic = prev_quad = None

    if len(current) > 1:
        polylines.append(current)
    return polylines


def _shape_polylines(tag: str, attrib: Dict[str, str]) -> List[List[Tuple[float, float]]]:
    """Converts a basic SVG shape element into polylines in user space."""
    def f(key: str, default: float = 0.0) -> float:
        try:
            return float(attrib.get(key, default))
        except (TypeError, ValueError):
            return default

    if tag == "path":
        return path_to_polylines(attrib.get("d", ""))

    if tag == "line":
        return [[(f("x1"), f("y1")), (f("x2"), f("y2"))]]

    if tag in ("polyline", "polygon"):
        nums = _numbers(attrib.get("points", ""))
        pts = list(zip(nums[0::2], nums[1::2]))
        if tag == "polygon" and pts:
            pts = pts + [pts[0]]
        return [pts] if len(pts) > 1 else []

    if tag == "rect":
        x, y, w, h = f("x"), f("y"), f("width"), f("height")
        if w <= 0 or h <= 0:
            return []
        return [[(x, y), (x + w, y), (x + w, y + h), (x, y + h), (x, y)]]

    if tag in ("circle", "ellipse"):
        cx, cy = f("cx"), f("cy")
        rx = f("r") if tag == "circle" else f("rx")
        ry = rx if tag == "circle" else f("ry")
        if rx <= 0 or ry <= 0:
            return []
        steps = 32
        return [[(cx + rx * math.cos(2 * math.pi * i / steps), cy + ry * math.sin(2 * math.pi * i / steps))
                 for i in range(steps + 1)]]

    return []


def render_svg(
    svg_path: str,
    img_width: int = 1600,
    img_height: int = 1200,
    margin: int = 40,
    include_text: bool = False,
    min_stroke_px: int = 1,
    default_stroke_width: float = 0.5,
) -> np.ndarray:
    """Rasterizes an SVG drawing to a white BGR canvas.

    include_text is off by default: annotation glyphs are not building geometry, and a wall
    reference that contains them measures the vectorizer against text it should be ignoring.
    """
    root = ET.parse(svg_path).getroot()

    vb = _numbers(root.attrib.get("viewBox", ""))
    if len(vb) >= 4:
        min_x, min_y, vb_w, vb_h = vb[0], vb[1], vb[2], vb[3]
    else:
        min_x, min_y = 0.0, 0.0
        vb_w = float(_numbers(root.attrib.get("width", "1600"))[0])
        vb_h = float(_numbers(root.attrib.get("height", "1200"))[0])

    canvas = np.ones((img_height, img_width, 3), dtype=np.uint8) * 255
    scale = min((img_width - 2 * margin) / max(1.0, vb_w), (img_height - 2 * margin) / max(1.0, vb_h))

    # Centre the drawing in the canvas.
    off_x = (img_width - vb_w * scale) / 2.0
    off_y = (img_height - vb_h * scale) / 2.0

    def to_canvas(x: float, y: float) -> Tuple[int, int]:
        return (int(round(off_x + (x - min_x) * scale)), int(round(off_y + (y - min_y) * scale)))

    def walk(elem: ET.Element, matrix: Matrix, stroke_width: Optional[float]) -> None:
        tag = elem.tag.split("}")[-1]
        local = _multiply(matrix, parse_transform(elem.attrib.get("transform", "")))

        sw = stroke_width
        raw_sw = elem.attrib.get("stroke-width")
        if raw_sw is None and "style" in elem.attrib:
            m = re.search(r"stroke-width\s*:\s*([\d.]+)", elem.attrib["style"])
            raw_sw = m.group(1) if m else None
        if raw_sw is not None:
            try:
                sw = float(raw_sw)
            except ValueError:
                pass

        if tag == "text" and not include_text:
            return

        polylines = _shape_polylines(tag, elem.attrib)
        if polylines:
            width_user = sw if sw is not None else default_stroke_width
            # A stroke-width of 0 means a hairline, not an invisible line.
            device = width_user * _scale_of(local) * scale
            thickness = max(min_stroke_px, int(round(device)))
            for pts in polylines:
                if len(pts) < 2:
                    continue
                mapped = np.array([to_canvas(*_apply(local, x, y)) for x, y in pts], dtype=np.int32)
                cv2.polylines(canvas, [mapped], False, (20, 20, 20), thickness, lineType=cv2.LINE_AA)

        for child in elem:
            walk(child, local, sw)

    walk(root, IDENTITY, None)
    return canvas
