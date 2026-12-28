"""Doors, windows, walls at an angle and loose wall ends on a fully constrained plan."""

from __future__ import annotations

import math
from copy import deepcopy

import pytest

from scan2cad.cad.agent import apply_edits
from scan2cad.cad.constrain import marks, set_dimension
from scan2cad.cad.constrain_parts import KINDS, parts
from scan2cad.cad.datum import DatumModel, FreeWall
from scan2cad.cad.plan_edit import EditError
from scan2cad.cad.web.app import DatumEditRequest, _datum_summary, _edit_constraints
from scan2cad.reading.to_cad import to_result
from test_constrain import exactly_constrained, printed
from test_reading import reading_with_swing


@pytest.fixture(scope="module")
def reading():
    return to_result(reading_with_swing())


@pytest.fixture
def res(reading):
    return deepcopy(reading)


def corner(res):
    """Left, right, bottom and top of the space inside the outer walls."""
    dm = res.datum
    outer = [w for w in dm.walls.values() if w.exterior]
    x = sorted(dm.wall_face_mm(w.id) for w in outer if dm.axes[w.axis_id].orientation == "v")
    y = sorted(dm.wall_face_mm(w.id) for w in outer if dm.axes[w.axis_id].orientation == "h")
    return x[0], x[-1], y[0], y[-1]


def with_walls(res, *walls):
    """The plan with walls added, each from and to a place in mm."""
    for (x0, y0), (x1, y1) in walls:
        (a, b), (c, d) = (res.datum.transform.to_px(*p) for p in ((x0, y0), (x1, y1)))
        note, = apply_edits(res, [{"op": "add_wall", "x0": a, "y0": b, "x1": c, "y1": d, "thickness_mm": 100}])
        assert "NOT" not in note, note
    return res


def value(dm, cid):
    return dm.constraints[cid].values_mm[0]


def turn(w):
    return math.degrees(math.atan2(abs(w.b_mm[1] - w.a_mm[1]), abs(w.b_mm[0] - w.a_mm[0])))


def test_every_opening_has_a_place_and_a_width(res):
    dm = res.datum
    assert {c.id for c in dm.constraints.values() if c.kind in KINDS} == {f"K_{o}_{k}" for o in dm.openings for k in ("at", "width")}
    assert all(any(m["id"] == c.id for m in marks(dm)) for c in dm.constraints.values() if c.kind in KINDS)


def test_changing_an_opening_moves_only_that_opening(res):
    before = {o.id: (o.center(res.plan.wall(o.wall)), o.width) for o in res.plan.openings}
    for cid, c in res.datum.constraints.items():
        if c.kind not in KINDS:
            continue
        dm = deepcopy(res.datum)
        set_dimension(dm, cid, c.values_mm[0] + 100)
        plan = dm.compile_to_plan()
        after = {o.id: (o.center(plan.wall(o.wall)), o.width) for o in plan.openings}
        oid = cid.split("_")[1]
        assert value(dm, cid) == pytest.approx(c.values_mm[0] + 100) and exactly_constrained(dm)
        assert math.dist(after[oid][0], before[oid][0]) == pytest.approx(50 if c.kind == "opening_width" else 100, abs=0.2)
        assert after[oid][1] - before[oid][1] == pytest.approx(100 if c.kind == "opening_width" else 0, abs=0.2)
        assert all(after[k][0] == pytest.approx(before[k][0], abs=0.2) for k in after if k != oid)
        # the plan can be read back and changed again
        set_dimension(again := DatumModel.from_json(dm.to_json()), cid, c.values_mm[0])
        assert value(again, cid) == pytest.approx(c.values_mm[0])


def test_an_opening_that_would_not_fit_is_refused(res):
    dm = res.datum
    oid = next(iter(dm.openings))
    before = dm.to_dict(False)
    for cid, mm in ((f"K_{oid}_at", 50000), (f"K_{oid}_width", 50000), (f"K_{oid}_width", 0)):
        with pytest.raises(EditError):
            set_dimension(dm, cid, mm)
    assert dm.to_dict(False) == before


def test_a_wall_across_a_corner_keeps_its_angle(res):
    left, _, bottom, _ = corner(res)
    dm = with_walls(res, ((left, bottom + 1500), (left + 1500, bottom))).datum
    f, = dm.free_walls.values()
    angle = next(c.id for c in dm.constraints.values() if c.kind == "angle")
    assert value(dm, angle) == pytest.approx(45, abs=0.5)
    x, y = f.a_mm, f.b_mm
    set_dimension(dm, printed(dm, 10000).id, 10400, "end")  # the left wall moves
    assert turn(f) == pytest.approx(45, abs=0.5)
    assert math.dist(f.a_mm, x) == pytest.approx(400, abs=1) and math.dist(f.b_mm, y) == pytest.approx(400, abs=1)
    a = f.a_mm
    set_dimension(dm, angle, 60)
    assert turn(f) == pytest.approx(60) and value(dm, angle) == pytest.approx(60) and exactly_constrained(dm)
    ends = sorted((f.a_mm, f.b_mm), key=lambda p: math.dist(p, a))
    assert ends[0] == pytest.approx(a) and ends[1][1] == pytest.approx(y[1])  # still from wall to wall
    for degrees, why in ((90, "between 0 and 90"), (1, "reach")):
        with pytest.raises(EditError, match=why):
            set_dimension(dm, angle, degrees)
    assert turn(f) == pytest.approx(60)


def test_a_bay_of_angled_walls_stays_closed(res):
    left, right, bottom, _ = corner(res)
    x = (left + right) / 2
    with_walls(res, ((x - 1500, bottom), (x - 700, bottom - 800)), ((x - 700, bottom - 800), (x + 700, bottom - 800)),
               ((x + 700, bottom - 800), (x + 1500, bottom)))
    dm = res.datum

    def gaps():
        flat = next(w for w in dm.walls if dm.wall_endpoints_mm(w)[0][1] < bottom - 500)
        ends = dm.wall_endpoints_mm(flat)
        return [min(math.dist(p, q) for q in ends) for f in dm.free_walls.values() for p in [min((f.a_mm, f.b_mm), key=lambda p: p[1])]]

    assert len(dm.free_walls) == 2
    before = gaps()
    room = len(dm.compile_to_plan().rooms)
    for cid, c in list(dm.constraints.items()):
        if c.kind in ("angle", "wall_at") or c.kind == "distance" and not c.construction:
            m = deepcopy(dm)
            set_dimension(m, cid, c.values_mm[0] + (5 if c.kind == "angle" else 200))
            keep, dm = dm, m
            assert gaps() == pytest.approx(before, abs=60), cid
            assert exactly_constrained(m) and len(m.compile_to_plan().rooms) == room
            dm = keep


def test_angled_walls_that_only_touch_each_other_stay_joined(res):
    left, _, bottom, _ = corner(res)
    dm = res.datum
    p, q, r = (left + 1500, bottom + 1500), (left + 2300, bottom + 2100), (left + 2900, bottom + 1300)
    dm.free_walls["F1"], dm.free_walls["F2"] = FreeWall("F1", p, q, 100), FreeWall("F2", q, r, 100)
    hung = parts(dm)
    values = hung.values()
    assert {"K_F1_angle", "K_F1_length", "K_F2_angle", "K_F2_length"} <= set(values)
    assert "K_F2_x" not in values
    values["K_F1_length"] += 500
    hung.place(values)
    assert dm.free_walls["F2"].a_mm == pytest.approx(dm.free_walls["F1"].b_mm)
    assert math.dist(*[(f := dm.free_walls["F2"]).a_mm, f.b_mm]) == pytest.approx(1000)


def test_a_loose_wall_end_has_a_length(res):
    left, _, bottom, _ = corner(res)
    dm = with_walls(res, ((left + 1000, bottom), (left + 1000, bottom + 1200))).datum
    c = next(c for c in dm.constraints.values() if c.kind == "wall_length")
    wid = c.stops[1].target_id
    set_dimension(dm, c.id, 1700)
    a, b = dm.wall_endpoints_mm(wid)
    assert max(a[1], b[1]) + dm.wall_thickness(wid) / 2 - dm.wall_face_mm(c.stops[0].target_id, c.stops[0].face) == pytest.approx(1700)
    assert exactly_constrained(dm)
    set_dimension(dm, printed(dm, 10000).id, 10400, "end")
    assert value(dm, c.id) == pytest.approx(1700)


def test_the_web_app_takes_an_angle(res):
    left, _, bottom, _ = corner(res)
    with_walls(res, ((left, bottom + 1500), (left + 1500, bottom)))
    angle = next(c.id for c in res.datum.constraints.values() if c.kind == "angle")
    note = _edit_constraints(res, DatumEditRequest(op="set_constraint_value", id=angle, value="50,5°"))
    assert "degrees" in note and value(res.datum, angle) == pytest.approx(50.5)
    summary = _datum_summary(res)
    assert next(c for c in summary["constraints"] if c["id"] == angle)["values_mm"] == [50.5]
    assert next(m for m in summary["marks"] if m["id"] == angle)["deg"] == 50.5


def test_an_angled_wall_may_not_end_up_on_another_wall(res):
    """Moved past the end of the wall it stops at, it would touch a wall in line with that one instead."""
    left, _, bottom, _ = corner(res)
    y = bottom + 3000
    dm = with_walls(res, ((left, y), (left + 1500, y)), ((left + 1800, y), (left + 3400, y)), ((left, y - 1200), (left + 1000, y))).datum
    angle = next(c.id for c in dm.constraints.values() if c.kind == "angle")
    before = dm.to_dict(False)
    with pytest.raises(EditError, match="no longer reach"):
        set_dimension(dm, angle, 26)  # 2460 mm along, on the second wall
    assert dm.to_dict(False) == before
