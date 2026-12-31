"""Write a Plan (mm) to a layered DWG.

The drawing is built once, by dxf.py, and translated entity by entity, so DXF and DWG always hold the same thing.
ezdwg writes the file itself; no CAD program or converter has to be installed. The format is AutoCAD 2000
(AC1015), because ezdwg can only write dimensions in that version. Every later AutoCAD reads it.
"""

from __future__ import annotations

import math
from pathlib import Path

import ezdwg
from ezdxf.document import Drawing
from ezdxf.tools.text_size import text_size

from scan2cad.cad.dxf import plan_to_doc, plan_to_dxf
from scan2cad.cad.plan import Plan

HEADER = {"$INSUNITS": "insunits", "$LUNITS": "lunits", "$LUPREC": "luprec",
          "$AUNITS": "aunits", "$AUPREC": "auprec", "$LTSCALE": "ltscale"}


def encodable(text: str) -> str:
    """AC1015 stores text in one code page. AutoCAD writes other characters as \\U+XXXX, and so do we."""
    out = []
    for ch in text:
        try:
            ch.encode("cp1252")
            out.append(ch)
        except UnicodeEncodeError:
            out.append(f"\\U+{ord(ch):04X}" if ord(ch) <= 0xFFFF else "?")
    return "".join(out)


def _text(e) -> dict:
    d = e.dxf
    data = {"text": encodable(d.text), "height": d.height, "rotation": d.rotation, "width": d.width,
            "style": d.style, "insert": d.insert}
    if d.halign or d.valign:
        data |= {"halign": d.halign, "valign": d.valign, "align_point": d.align_point}
        if (d.halign, d.valign) == (1, 2):
            # A DWG also stores where the first letter starts, which CAD programs may use as is.
            size, a = text_size(e), math.radians(d.rotation)
            x, y = -size.width / 2, -size.cap_height / 2
            data["insert"] = (d.align_point.x + x * math.cos(a) - y * math.sin(a),
                              d.align_point.y + x * math.sin(a) + y * math.cos(a), d.align_point.z)
    return data


def _add(target, e, drawing: ezdwg.Drawing) -> None:
    d, kind = e.dxf, e.dxftype()
    common = {"layer": d.layer, "color_index": d.color}
    if kind == "LINE":
        target.add_line(tuple(d.start), tuple(d.end), **common)
    elif kind == "LWPOLYLINE":
        target.add_lwpolyline(list(e.get_points("xy")), closed=e.closed, **common)
    elif kind == "ARC":
        target.add_arc(tuple(d.center), d.radius, d.start_angle, d.end_angle, **common)
    elif kind == "POINT":
        target.add_point(tuple(d.location), **common)
    elif kind == "TEXT":
        data = _text(e)
        for key in ("insert", "align_point"):
            if key in data:
                data[key] = tuple(data[key])
        target.add_entity("TEXT", data | common)
    elif kind == "MTEXT":
        a = math.radians(e.get_rotation())
        target.add_mtext(encodable(e.text), tuple(d.insert), d.char_height, style=d.style,
                         attachment_point=d.attachment_point, text_direction=(math.cos(a), math.sin(a), 0.0), **common)
    elif kind == "SOLID":  # the arrows of dimensions
        target.add_solid([tuple(p) for p in (d.vtx0, d.vtx1, d.vtx2, d.vtx3)], **common)
    elif kind == "INSERT":  # only the ends of dimensions
        for part in e.virtual_entities():
            _add(target, part, drawing)
    elif kind == "DIMENSION":
        # Programs show the block of a dimension and do not redraw it, so it needs ours.
        block = drawing.blocks.new(d.geometry)
        for part in e.get_geometry_block():
            _add(block, part, drawing)
        target.add_linear_dim(tuple(d.defpoint), tuple(d.defpoint2), tuple(d.defpoint3), d.angle, geometry=d.geometry,
                              text="", text_midpoint=tuple(d.text_midpoint), actual_measurement=e.get_measurement(),
                              attachment_point=5, **common)
    else:
        raise ValueError(f"{kind} cannot be written to DWG yet")


def doc_to_dwg(doc: Drawing, out: Path) -> None:
    drawing = ezdwg.new("AC1015")
    drawing.header |= {ours: doc.header[name] for name, ours in HEADER.items() if name in doc.header}
    for layer in doc.layers:
        drawing.layers[layer.dxf.name] = {"color_index": layer.color, "plot": bool(layer.dxf.plot)}
    for e in doc.modelspace():
        _add(drawing.modelspace(), e, drawing)
    used = {e.dxf["style"] for layout in (drawing.modelspace(), *drawing.blocks.values())
            for e in layout.iter_entities("TEXT MTEXT")}
    for name in used:
        drawing.text_styles[name] = {"font": doc.styles.get(name).dxf.font}
    drawing.save(out)


def plan_to_dwg(plan: Plan, out: Path) -> None:
    doc_to_dwg(plan_to_doc(plan), out)


def write_plan(plan: Plan, out: Path) -> None:
    """DWG or DXF, by the ending of the file name."""
    if Path(out).suffix.lower() == ".dwg":
        plan_to_dwg(plan, out)
    else:
        plan_to_dxf(plan, out)
