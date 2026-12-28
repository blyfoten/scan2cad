"""What the model is asked to return, as JSON Schema.

Rooms and the outer outline are polygons of wall *faces*, because those are the lines a reader can
actually see. Walls are what is left between them, so a reading is closed by construction.
Every point is an object with named x and y, which avoids the axis-order mix-ups models make with
bare number pairs.
"""

from __future__ import annotations


def _obj(props: dict) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def _arr(items: dict) -> dict:
    return {"type": "array", "items": items}


NUM = {"type": "number"}
STR = {"type": "string"}
MAYBE_NUM = {"anyOf": [{"type": "number"}, {"type": "null"}]}
POINT = _obj({"x": NUM, "y": NUM})

DRAWING_KINDS = ["floor_plan", "section", "elevation", "site_plan", "detail", "perspective", "table", "other"]
OPENING_KINDS = ["door", "sliding_door", "garage_door", "window", "opening"]

SHEET_SCHEMA = _obj({
    "drawings": _arr(_obj({
        "title": STR,
        "kind": {"type": "string", "enum": DRAWING_KINDS},
        "top_left": POINT,
        "bottom_right": POINT,
    })),
    "scale_denominator": MAYBE_NUM,
})

PAPER_SIZES = {"A0": (841, 1189), "A1": (594, 841), "A2": (420, 594), "A3": (297, 420), "A4": (210, 297)}

PHOTO_SCHEMA = _obj({
    "text_top_points": {"type": "string", "enum": ["up", "right", "down", "left"]},
    "paper_corners": _arr(POINT),
    "paper_size": {"type": "string", "enum": [*PAPER_SIZES, "unknown"]},
})

PLAN_SCHEMA = _obj({
    "outline": _arr(POINT),
    "rooms": _arr(_obj({"name": STR, "printed_area_m2": MAYBE_NUM, "polygon": _arr(POINT)})),
    "free_walls": _arr(_obj({"polygon": _arr(POINT)})),
    "openings": _arr(_obj({"kind": {"type": "string", "enum": OPENING_KINDS}, "jamb_a": POINT, "jamb_b": POINT})),
    "dimensions": _arr(_obj({"value_mm": NUM, "start": POINT, "end": POINT})),
})


def map_points(node, fn):
    """Copy of a reading with every {x, y} point passed through fn(x, y) -> (x, y)."""
    if isinstance(node, dict):
        if set(node) == {"x", "y"}:
            x, y = fn(float(node["x"]), float(node["y"]))
            return {"x": x, "y": y}
        return {k: map_points(v, fn) for k, v in node.items()}
    if isinstance(node, list):
        return [map_points(v, fn) for v in node]
    return node
