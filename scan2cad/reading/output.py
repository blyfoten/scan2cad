"""Write a measured plan as DXF, JSON or a check picture."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from scan2cad.reading.measure import Plan

LAYERS = {  # name -> AutoCAD colour index
    "A-VAGG": 7, "A-DORR": 30, "A-FONSTER": 5, "A-OPPNING": 8, "A-RUM": 3,
}
OPENING_LAYER = {"door": "A-DORR", "sliding_door": "A-DORR", "garage_door": "A-DORR",
                 "window": "A-FONSTER", "opening": "A-OPPNING"}


def polygons(g):
    return [p for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon" and not p.is_empty]


def write_dxf(plan: Plan, path: Path) -> None:
    """Millimetres, y up, with the lower left corner of the outline at the origin."""
    import ezdxf

    doc = ezdxf.new("R2018", setup=True)
    doc.header["$INSUNITS"] = 4
    for name, colour in LAYERS.items():
        doc.layers.add(name, color=colour)
    msp = doc.modelspace()
    height = plan.outline.bounds[3]
    flip = lambda ring: [(x, height - y) for x, y in list(ring.coords)[:-1]]  # noqa: E731
    for p in polygons(plan.walls):
        for ring in (p.exterior, *p.interiors):
            msp.add_lwpolyline(flip(ring), close=True, dxfattribs={"layer": "A-VAGG"})
    for o in plan.openings:
        msp.add_lwpolyline(flip(o.shape.exterior), close=True, dxfattribs={"layer": OPENING_LAYER.get(o.kind, "A-OPPNING")})
    for r in plan.rooms:
        if r.name:
            c = r.shape.representative_point()
            text = f"{r.name}\\P{r.shape.area / 1e6:.1f} m2"
            msp.add_mtext(text, dxfattribs={"layer": "A-RUM", "char_height": 180, "insert": (c.x, height - c.y),
                                            "attachment_point": 5})
    doc.saveas(path)


def to_dict(plan: Plan) -> dict:
    ring = lambda r: [[round(x, 1), round(y, 1)] for x, y in list(r.coords)[:-1]]  # noqa: E731
    shape = lambda g: [{"outer": ring(p.exterior), "holes": [ring(h) for h in p.interiors]}  # noqa: E731
                       for p in polygons(g)]
    return {
        "title": plan.title, "units": "mm", "y_axis": "down",
        "mm_per_px": plan.mm_per_px, "scale_source": plan.scale_source,
        "walls": shape(plan.walls),
        "openings": [{"kind": o.kind, "width": round(o.width), "shape": ring(o.shape.exterior)} for o in plan.openings],
        "rooms": [{"name": r.name, "printed_area_m2": r.printed_area_m2, "area_m2": round(r.shape.area / 1e6, 2),
                   "shape": shape(r.shape)} for r in plan.rooms],
        "problems": plan.problems,
    }


def write_json(plan: Plan, path: Path) -> None:
    Path(path).write_text(json.dumps(to_dict(plan), ensure_ascii=False, indent=1), encoding="utf-8")


def draw_reading(image: np.ndarray, reading: dict) -> np.ndarray:
    """The reading drawn over the picture the model saw, for its second look and for people."""
    img = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    pt = lambda p: (int(round(p["x"])), int(round(p["y"])))  # noqa: E731

    def loop(points, colour):
        if len(points) > 1:
            cv2.polylines(img, [np.array([pt(p) for p in points], np.int32)], True, colour, 2, cv2.LINE_AA)

    for r in reading.get("rooms", []):
        loop(r["polygon"], (230, 120, 0))
    for w in reading.get("free_walls", []):
        loop(w["polygon"], (0, 140, 255))
    loop(reading.get("outline", []), (0, 0, 230))
    for o in reading.get("openings", []):
        cv2.line(img, pt(o["jamb_a"]), pt(o["jamb_b"]), (0, 170, 0), 4, cv2.LINE_AA)
    return img
