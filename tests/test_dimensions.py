"""Dimensions on the drawing: changing one by its number, moving it, and choosing what goes into the DXF and DWG."""

from __future__ import annotations

import re

import ezdwg
import ezdxf
import pytest

from scan2cad.cad import constrain
from scan2cad.cad.convert import result_from_datum, sync_from_datum
from scan2cad.cad.datum import Axis, DatumConstraint, DatumModel, FaceRef
from scan2cad.cad.dimensions import dimensions
from scan2cad.cad.dwg import write_plan
from scan2cad.cad.dxf import plan_to_doc
from scan2cad.cad.from_walls import plan_from_walls
from scan2cad.cad.plan import Plan, Wall
from scan2cad.cad.plan_edit import visible_ends
from test_constrain import exactly_constrained
from test_hand_edits import App, app, reading, traced  # noqa: F401


@pytest.fixture
def house():
    """Outer size 9200 by 6200, with one inner wall."""
    p = [(0, 0), (9000, 0), (9000, 6000), (0, 6000)]
    walls = [Wall(f"W{i}", a, b, 200, True) for i, (a, b) in enumerate(zip(p, p[1:] + p[:1]))]
    return App(result_from_datum(plan_from_walls([*walls, Wall("M", (4500, 0), (4500, 6000), 100, False)])))


def dims(a):
    return {d["id"]: d for d in a.client.get(a.url).json()["overlay"]["dimension"]}


def drawn(a):
    return sorted(round(e.get_measurement()) for e in plan_to_doc(a.res.plan).modelspace().query("DIMENSION"))


def clear(a):
    """A construction dimension between the inner wall and an outer one."""
    return next(c for c in a.res.datum.constraints.values() if c.construction and c.kind == "distance" and round(c.values_mm[0]) == 4350)


@pytest.mark.parametrize("fixed, moves", [("start", 2), ("end", 0)])
def test_the_outer_measure_can_be_changed(house, fixed, moves):
    before = house.res.plan.bounds()
    assert (dims(house)["width"]["mm"], dims(house)["depth"]["mm"]) == (9200, 6200)
    out = house.edit(op="set_dimension", id="width", value="9,5 m", fixed=fixed)
    assert "NOT done" not in out["edit_notes"][0] and exactly_constrained(house.res.datum)
    after = house.res.plan.bounds()
    assert dims(house)["width"]["mm"] == pytest.approx(9500, abs=0.2) and dims(house)["width"]["role"] == "decides"
    assert [i for i in range(4) if abs(after[i] - before[i]) > 1] == [moves]
    house.edit(op="set_dimension", id="width", value="9600", fixed=fixed)  # the same constraint again
    assert drawn(house) == [6200, 9600] and exactly_constrained(house.res.datum)


def test_a_change_that_can_not_be_followed_changes_nothing(house):
    before = house.res.datum.to_dict(False)
    for value in ("50", "wide"):
        assert "NOT done" in house.edit(op="set_dimension", id="width", value=value)["edit_notes"][0]
        assert house.res.datum.to_dict(False) == before


def test_a_dimension_can_be_hidden_and_a_construction_one_shown(house):
    house.edit(op="show_dimension", id="depth", shown=False)
    assert drawn(house) == [9200] and not dims(house)["depth"]["shown"]
    out = house.edit(op="show_dimension", id=clear(house).id, shown=True)
    new = out["edit_notes"][0].split()[1]
    assert drawn(house) == [4350, 9200] and dims(house)[new]["shown"] and exactly_constrained(house.res.datum)
    house.edit(op="move_wall", id="W3", delta_mm=-500)
    house.edit(op="show_dimension", id="depth", shown=True)
    assert len(drawn(house)) == 3 and dims(house)[new]["shown"]  # it stays when construction dimensions are chosen again


def test_a_dimension_keeps_its_place_when_the_house_grows(house):
    y1 = house.res.plan.bounds()[3]
    house.edit(op="place_dimension", id="width", at_mm=y1 + 400)
    assert dims(house)["width"]["line"] == pytest.approx(y1 + 400, abs=0.1)
    top = next(w.id for w in house.res.plan.walls if w.ortho and min(w.a[1], w.b[1]) > y1 - 200)
    house.edit(op="move_wall", id=top, delta_mm=300)
    assert dims(house)["width"]["line"] == pytest.approx(y1 + 700, abs=0.1)
    house.edit(op="place_dimension", id="width", at_mm=y1 - 2000)  # between the walls, so without extension lines
    d = dims(house)["width"]
    assert d["line"] == pytest.approx(y1 - 2000, abs=0.1) and d["e1"][0] == d["e1"][1]
    house.edit(op="place_dimension", id="width", at_mm=house.res.plan.bounds()[1] - 600)
    assert house.res.plan.dims[0].offset == pytest.approx((0, -600), abs=0.1)


def test_choices_are_saved_with_the_plan(house):
    house.edit(op="show_dimension", id="depth", shown=False)
    house.edit(op="place_dimension", id="width", at_mm=12345)
    house.edit(op="style_dimensions", marks="arrow", text_mm=180)
    dm = house.res.datum
    again = DatumModel.from_dict(dm.to_dict())
    assert (again.dim_views, again.dim_style) == (dm.dim_views, dm.dim_style)
    assert [d.shown for d in dimensions(again, again.compile_to_plan()) if d.id in ("width", "depth")] == [True, False]
    house.step("undo")
    assert house.res.datum.dim_style.marks == "tick" and house.res.plan.dim_style.text_mm == 250


def test_ends_and_text_size_reach_the_dxf_and_dwg(house, tmp_path):
    def look():
        doc = plan_to_doc(house.res.plan)
        parts = [e for d in doc.modelspace().query("DIMENSION") for e in d.get_geometry_block()]
        return {e.dxf.name for e in parts if e.dxftype() == "INSERT"}, {e.dxf.char_height for e in parts if e.dxftype() == "MTEXT"}

    assert look() == ({"_OBLIQUE"}, {250})
    out = house.edit(op="style_dimensions", marks="arrow", text_mm=180)
    assert out["dim_style"] == {"marks": "arrow", "text_mm": 180} and look() == ({"_CLOSEDFILLED"}, {180})
    write_plan(house.res.plan, tmp_path / "a.dwg")
    ezdwg.read(str(tmp_path / "a.dwg")).export_dxf(str(tmp_path / "back.dxf"))
    assert [len(b.query("SOLID")) for b in ezdxf.readfile(tmp_path / "back.dxf").blocks if b.name in ("*D1", "*D2")] == [2, 2]
    for wrong in ({"marks": "dots"}, {"text_mm": 5}):
        assert "NOT done" in house.edit(op="style_dimensions", **wrong)["edit_notes"][0]


def test_a_printed_dimension_that_is_an_outer_measure_is_one_with_it(app):  # noqa: F811
    d = dims(app)["width"]
    assert d["constraint"] in app.res.datum.constraints and d["constraint"] not in dims(app)
    out = app.edit(op="show_dimension", id=d["constraint"], shown=False)
    assert out["edit_notes"] == ["dimension width is hidden"]


def test_a_dimension_a_person_adds_is_shown_until_it_is_hidden(house):
    house.edit(op="add_constraint", kind="distance", wall_a="W3", wall_b="M", face_a="center", face_b="center", mm=4400)
    assert 4400 in drawn(house) and len(drawn(house)) == 3
    new = next(k for k in dims(house) if k not in ("width", "depth"))
    house.edit(op="show_dimension", id=new, shown=False)
    assert 4400 not in drawn(house) and dims(house)[new]["mm"] == pytest.approx(4400, abs=0.1)


def test_a_traced_drawing_has_the_same_outer_measures(traced):  # noqa: F811
    assert set(dims(traced)) == {"width", "depth"}
    mm = dims(traced)["width"]["mm"]
    out = traced.edit(op="set_dimension", id="width", value=mm + 300)
    assert not out["traced"] and dims(traced)["width"]["mm"] == pytest.approx(mm + 300, abs=0.3)


def test_a_plan_keeps_its_dimensions_in_json(house, tmp_path):
    house.edit(op="style_dimensions", marks="arrow")
    house.res.plan.to_json(tmp_path / "p.json")
    again = Plan.from_json(tmp_path / "p.json")
    assert (again.dims, again.dim_style) == (house.res.plan.dims, house.res.plan.dim_style)


def test_dimensions_between_axes_can_be_drawn_and_changed(house):
    """Traced dimensions, and construction ones to an axis that carries no wall, hang on axes."""
    dm = house.res.datum
    outer, inner = (dm.walls[w].axis_id for w in ("W3", "M"))
    dm.axes["X99"] = Axis("X99", "v", dm.axes[inner].pos_mm + 1000)
    constrain.release(dm)
    mm = dm.axes[inner].pos_mm - dm.axes[outer].pos_mm
    dm.constraints["C98"] = DatumConstraint("C98", "distance", "v", "hard", [FaceRef("axis", outer), FaceRef("axis", inner)], [mm])
    constrain.constrain(dm)
    sync_from_datum(house.res)
    assert dims(house)["C98"]["mm"] == pytest.approx(mm, abs=0.1) and not dims(house)["C98"]["shown"]
    bare = next(c.id for c in dm.constraints.values() if c.construction and "X99" in [s.target_id for s in c.stops])
    for did in ("C98", bare):
        assert "is shown" in house.edit(op="show_dimension", id=did, shown=True)["edit_notes"][0]
    assert len(drawn(house)) == 4
    house.edit(op="set_dimension", id="C98", value=4000)
    assert dims(house)["C98"]["mm"] == pytest.approx(4000, abs=0.1) and exactly_constrained(house.res.datum)


def test_a_new_dimension_is_drawn_where_it_was_put_and_moves_nothing(house):
    before = house.res.plan.bounds()
    act = dict(op="add_constraint", kind="distance", wall_a="W3", face_a="max", wall_b="M", face_b="min", at_mm=2000.0)
    notes = house.edit(**act, mm=4350)["edit_notes"]
    cid = re.match(r"dimension (\w+) is shown", notes[0])[1]  # the page selects it by this
    new = dims(house)[cid]
    assert (new["mm"], new["line"], new["shown"]) == (4350, 2000, True) and house.res.plan.bounds() == before
    assert 4350 in drawn(house) and exactly_constrained(house.res.datum)
    house.client.post(f"{house.url}/undo")
    assert list(dims(house)) == ["width", "depth"]  # one step
    house.edit(**act, mm=4000)
    assert 4000 in drawn(house) and exactly_constrained(house.res.datum)


@pytest.mark.parametrize("exact, clear", [(False, 4350), (True, 4250)])
def test_a_wall_of_a_typed_length_keeps_it_near_another_wall(house, exact, clear):
    dm = house.res.datum
    start, known = dm.wall_face_mm("M", "center"), set(dm.walls)
    (x0, y0), (x1, y1) = dm.transform.to_px(start, 4000), dm.transform.to_px(start + 50 + 4250, 4000)  # 100 mm short of the outer wall
    house.edit(op="add_wall", x0=x0, y0=y0, x1=x1, y1=y1, thickness_mm=100, snap_to_ink=False, exact_end=exact)
    dm = house.res.datum
    (new,) = set(dm.walls) - known
    end = min(visible_ends(dm, new)[1][0], dm.wall_face_mm("W1", "neg"))
    assert end - dm.wall_face_mm("M", "pos") == pytest.approx(clear, abs=0.6) and exactly_constrained(dm)
