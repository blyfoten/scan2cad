"""The DWG must hold the same drawing as the DXF. Read back with ezdwg, which also wrote it: this guards our
translation, not the file format."""

import random
from collections import Counter

import ezdwg
import pytest

from bench.sheets.house import generate_house
from scan2cad.cad.dwg import doc_to_dwg, encodable, write_plan
from scan2cad.cad.dxf import new_doc, plan_to_doc
from scan2cad.cad.plan import DimChain, Text


def near(p):
    return tuple(round(v, 2) for v in tuple(p)[:2])


def dwg_shape(e):
    d = e.dxf
    return {"LINE": lambda: (near(d["start"]), near(d["end"])),
            "LWPOLYLINE": lambda: (d["closed"], *map(near, d["points"])),
            "ARC": lambda: (near(d["center"]), *(round(d[k], 2) for k in ("radius", "start_angle", "end_angle"))),
            "TEXT": lambda: (d["text"], near(d["align_point"]), d["height"], round(d["rotation"], 2)),
            "DIMENSION": lambda: tuple(near(d[k]) for k in ("defpoint", "defpoint2", "defpoint3"))}[e.dxftype]()


def dxf_shape(e):
    d = e.dxf
    return {"LINE": lambda: (near(d.start), near(d.end)),
            "LWPOLYLINE": lambda: (e.closed, *map(near, e.get_points("xy"))),
            "ARC": lambda: (near(d.center), *(
                round(v, 2) for v in (d.radius, d.start_angle, d.end_angle))),
            "TEXT": lambda: (d.text, near(d.align_point), d.height, round(d.rotation, 2)),
            "DIMENSION": lambda: tuple(near(p) for p in (d.defpoint, d.defpoint2, d.defpoint3))}[e.dxftype()]()


def test_dwg_holds_the_same_drawing_as_the_dxf(tmp_path):
    plan = generate_house(random.Random(0)).plan
    plan.texts.append(Text("Kök Łódź m²", (1000, -3000), 250, 90))
    plan.lines.append([(0, -5000), (3000, -5000), (3000, -6000)])
    plan.dims += [DimChain([(0, 0), (3500, 0), (7120, 0)], (0, -1500)), DimChain([(0, 0), (0, 4200)], (-1500, 0))]
    write_plan(plan, tmp_path / "house.dwg")

    doc = ezdwg.read(str(tmp_path / "house.dwg"))
    ours = plan_to_doc(plan)
    layers = {layer.handle: layer.name for layer in doc.layers}
    assert doc.units == "millimeters"
    got = list(doc.modelspace().query("LINE LWPOLYLINE ARC TEXT DIMENSION"))
    assert {e.dxftype for e in got} == {"LINE", "LWPOLYLINE", "ARC", "TEXT", "DIMENSION"}
    assert Counter((layers[e.dxf["layer_handle"]], e.dxftype, dwg_shape(e)) for e in got) == Counter(
        (e.dxf.layer, e.dxftype(), dxf_shape(e)) for e in ours.modelspace())
    assert sorted(round(e.dxf["actual_measurement"]) for e in got if e.dxftype == "DIMENSION") == [3500, 3620, 4200]


def test_characters_outside_the_code_page_are_escaped():
    assert encodable("Kök å m² Łódź") == "Kök å m² \\U+0141ód\\U+017A"
    assert encodable("🏠") == "?"


def test_an_entity_that_cannot_be_written_is_an_error(tmp_path):
    doc = new_doc()
    doc.modelspace().add_circle((0, 0), 5)
    with pytest.raises(ValueError, match="CIRCLE"):
        doc_to_dwg(doc, tmp_path / "x.dwg")
    assert not (tmp_path / "x.dwg").exists()
