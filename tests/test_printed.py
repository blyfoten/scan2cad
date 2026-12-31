"""The dimensions printed on a drawing: finding them, giving the plan those measures, and drawing them where they are printed."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from shapely.geometry import box
from shapely.ops import unary_union

from scan2cad.cad import printed
from scan2cad.cad.constrain import constrain
from scan2cad.cad.convert import carry_over, result_from_datum
from scan2cad.cad.datum import DatumModel, PageTransform, lift_from_plan
from scan2cad.cad.datum_solver import solve_datum
from scan2cad.cad.dimensions import dimensions, place
from scan2cad.cad.dxf import plan_to_doc
from scan2cad.cad.plan import Plan, Wall
from scan2cad.reading.to_cad import _straight_walls
from test_constrain import exactly_constrained
from test_hand_edits import App

K = 5.0  # mm per px
SIDE = 2200


class Sheet:
    """A house of 8000 by 6000 outside, drawn 1000 mm in from the lower left corner, with dimensions."""

    def __init__(self):
        self.img = np.full((SIDE, SIDE), 255, np.uint8)
        for x0, y0, x1, y1 in ((0, 0, 8000, 6000), (265, 265, 5000, 5735), (5095, 265, 7735, 5735)):
            cv2.rectangle(self.img, self.px(x0, y0), self.px(x1, y1), 0, 3)

    def px(self, x, y):
        return round((x + 1500) / K), round(SIDE - (y + 2000) / K)

    def number(self, text, at):
        cv2.putText(self.img, text, at, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 2, cv2.LINE_AA)

    def level(self, a, b, y, text, beside=False):
        (x0, py), (x1, _) = self.px(a, y), self.px(b, y)
        cv2.line(self.img, (x0 - 16, py), (x1 + 16, py), 0, 2)
        for x in (x0, x1):
            cv2.line(self.img, (x, py - 14), (x, py + 14), 0, 1)
            cv2.line(self.img, (x - 11, py + 11), (x + 11, py - 11), 0, 2)
        self.number(text, (x1 + 16 if beside else (x0 + x1) // 2 - 9 * len(text), py - 10))

    def plumb(self, a, b, x, text, beside=False):
        self.img = cv2.rotate(self.img, cv2.ROTATE_90_CLOCKWISE)
        px, self.px = self.px, lambda along, across: (SIDE - 1 - px(across, along)[1], px(across, along)[0])
        self.level(a, b, x, text, beside)
        self.px, self.img = px, cv2.rotate(self.img, cv2.ROTATE_90_COUNTERCLOCKWISE)


@pytest.fixture(scope="module")
def sheet():
    s = Sheet()
    s.level(0, 8000, 7000, "8000")
    s.level(0, 5000, 3000, "5000")
    s.level(5000, 5095, 2000, "95", beside=True)
    s.level(5095, 6500, 1200, "1405")  # to something that is no wall
    s.plumb(0, 6000, -800, "6000")
    s.plumb(0, 265, 2000, "265", beside=True)
    s.number("4711", (900, 1000))  # no dimension
    return s.img


def rough_plan():
    """The same house, read a few mm wrong."""
    walls = [Wall("L", (133, 133), (133, 5867), 266, True), Wall("R", (7870, 133), (7870, 5867), 266, True),
             Wall("B", (133, 133), (7867, 133), 266, True), Wall("T", (133, 5872), (7867, 5872), 266, True),
             Wall("M", (5049, 180), (5049, 5820), 93, False)]
    return lift_from_plan(Plan(walls=[Wall(w.id, (w.a[0] + 1500, w.a[1] + 2000), (w.b[0] + 1500, w.b[1] + 2000), w.thickness, w.exterior)
                                      for w in walls]), PageTransform(K, K, SIDE, SIDE))


@pytest.fixture(scope="module")
def read(sheet):
    dm = rough_plan()
    places = printed.bind(dm, printed.find(sheet, K))
    constrain(dm)
    place(dm, places)
    return dm


@pytest.fixture
def app(read, sheet):
    return App(result_from_datum(DatumModel.from_dict(read.to_dict()), sheet))


def measures(dm):
    return {(d.orientation, round(d.mm, 1)): d for d in dimensions(dm, dm.compile_to_plan())}


def test_all_printed_dimensions_are_found_and_nothing_else(sheet):
    found = {(p.orientation, p.mm): p for p in printed.find(sheet, K)}
    assert set(found) == {("v", 8000), ("v", 5000), ("v", 95), ("v", 1405), ("h", 6000), ("h", 265)}
    thin = found["v", 95]
    assert thin.ends == pytest.approx((1300, 1319), abs=1.5) and thin.line == pytest.approx(1400, abs=1)
    assert thin.text_at > thin.ends[1]


@pytest.mark.parametrize("text, mm", [("4 165", [4165]), ("k120", [120]), ("3,50", [3500]), ("12'-6 1/2\"", [3822.7]),
                                      ("600-600", []), ("ENLIGT 4430", []), ("20", []), ("2.)", [])])
def test_what_a_text_says(text, mm):
    assert [v for v in printed.values(text) if v > 40] == pytest.approx(mm)


def test_the_plan_gets_exactly_the_printed_measures(read):
    assert exactly_constrained(read)
    assert {w: round(read.wall_thickness(w), 3) for w in read.walls} == {"L": 265, "R": 265, "B": 265, "T": 265, "M": 95}
    assert set(measures(read)) == {("v", 8000), ("v", 5000), ("v", 95), ("v", 1405), ("h", 6000), ("h", 265)}


def test_they_are_drawn_where_they_are_printed(read):
    found = measures(read)
    assert all(d.shown for d in found.values())
    where = {("v", 8000): 7000, ("v", 5000): 3000, ("v", 95): 2000, ("v", 1405): 1200, ("h", 6000): -800, ("h", 265): 2000}
    for key, at in where.items():
        assert found[key].line == pytest.approx(at + (2000 if key[0] == "v" else 1500), abs=15), key
    assert found["v", 8000].id == "width" and found["v", 95].text > 95
    drawn = plan_to_doc(read.compile_to_plan()).modelspace().query("DIMENSION")
    assert sorted(round(d.get_measurement()) for d in drawn) == [95, 265, 1405, 5000, 6000, 8000]


def test_places_are_saved(read):
    again = DatumModel.from_dict(read.to_dict())
    assert again.dim_views == read.dim_views and again.dim_style == read.dim_style


def test_a_printed_thickness_can_be_changed(app):
    did = measures(app.res.datum)["v", 95].id
    out = app.edit(op="set_dimension", id=did, value=120)
    assert "NOT done" not in out["edit_notes"][0]
    assert app.res.datum.wall_thickness("M") == pytest.approx(120) and app.res.datum.wall_thickness("L") == pytest.approx(265)
    app.edit(op="modify_wall", id="B", thickness_mm=300)  # in the panel, against what is printed
    assert app.res.datum.wall_thickness("B") == pytest.approx(300) and exactly_constrained(app.res.datum)
    assert {("v", 120), ("h", 300)} <= set(measures(app.res.datum))


def test_a_repeat_on_the_sheet_is_drawn_twice(sheet):
    dm = rough_plan()
    found = printed.find(sheet, K)
    thin = next(p for p in found if p.mm == 95)
    twice = printed.Printed(95, "95", "v", thin.ends, thin.line - 300, thin.text_at, thin.size)
    places = printed.bind(dm, [*found, twice])
    constrain(dm)
    place(dm, places)
    lines = [d.line for d in dimensions(dm, dm.compile_to_plan()) if round(d.mm) == 95]
    assert len(lines) == 2 and abs(lines[0] - lines[1]) == pytest.approx(300 * K, abs=5)


def test_dimensions_survive_lifting_a_traced_plan_again(sheet):
    old, new = rough_plan(), rough_plan()  # not fully constrained
    places = printed.bind(old, printed.find(sheet, K))
    solve_datum(old)
    place(old, places)
    assert carry_over(old, new) == []
    solve_datum(new)
    assert set(measures(new)) == set(measures(old)) and all(d.shown for d in measures(new).values())


def test_a_wall_that_gets_thinner_is_not_cut_lengthwise():
    solid = unary_union([box(0, 0, 183, 4000), box(0, -3000, 133, 0), box(-3000, 4000, 3000, 4265), box(-3000, -3265, 3000, -3000)])
    upright = sorted((round(x1 - x0), y0, y1) for x0, y0, x1, y1 in _straight_walls(solid, 12, 800) if y1 - y0 > x1 - x0)
    assert [t for t, *_ in upright] == [133, 183]
    (_, a0, a1), (_, b0, b1) = upright
    assert a0 <= -3000 and 0 <= a1 <= 200 and b0 == 0 and b1 >= 4000


def test_a_room_size_may_be_given_from_the_middle_of_a_wall():
    dm = rough_plan()
    ends = ((0 + 1500) / K, (5047.5 + 1500) / K)
    printed.bind(dm, [printed.Printed(5047.5, "5047,5", "v", ends, 1000.0, sum(ends) / 2, 20.0)])
    (c,) = (c for c in dm.constraints.values() if c.provenance.source == "printed")
    assert [(s.target_id, s.face) for s in c.stops] == [("L", "neg"), ("M", "center")]
