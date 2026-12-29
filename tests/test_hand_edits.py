"""Changes made by hand in the web app: moving walls, doors and fixtures, and undoing that."""

from __future__ import annotations

from copy import deepcopy

import pytest
from fastapi.testclient import TestClient

from scan2cad.cad.convert import Options, Prepared
from scan2cad.cad.web import app as web
from scan2cad.reading.to_cad import to_result
from test_constrain import exactly_constrained, printed
from test_plan_edits import door, inner, places, size
from test_reading import reading_with_swing


@pytest.fixture(scope="module")
def reading():
    return to_result(reading_with_swing())


class App:
    def __init__(self, res, prep=None):
        self.job = web.Job("house.png", prep, Options(use_ai=False), res, original=deepcopy(res.datum))
        self.url = f"/api/jobs/{web._store(self.job)}"
        self.client = TestClient(web.app)

    @property
    def res(self):
        return self.job.result

    def edit(self, **action):
        r = self.client.post(f"{self.url}/edit", json={"actions": [action]})
        assert r.status_code == 200, r.text
        return r.json()

    def step(self, name):
        r = self.client.post(f"{self.url}/{name}")
        assert r.status_code == 200, r.text
        return r.json()


@pytest.fixture
def app(reading):
    return App(deepcopy(reading))


@pytest.fixture
def traced(reading):
    """The same house as a traced drawing."""
    res = deepcopy(reading)
    res.direct = False
    return App(res, Prepared(page=res.page, words=[], ai=None, ai_error=None, timings={}))


def shape(res):
    return {w.id: (*w.a, *w.b, w.thickness) for w in res.plan.walls}


def test_a_dragged_wall_moves_alone_and_stays_constrained(app):
    before, wall, at = shape(app.res), inner(app.res).id, places(app.res)[door(app.res).id]
    app.edit(op="move_wall", id=wall, delta_mm=-700)
    after = shape(app.res)
    assert after.pop(wall)[0] == pytest.approx(before.pop(wall)[0] - 700, abs=0.1)
    assert after == {k: pytest.approx(v, abs=0.1) for k, v in before.items()}
    assert places(app.res)[door(app.res).id] == pytest.approx((at[0] - 700, at[1]), abs=0.1)
    assert exactly_constrained(app.res.datum)


def test_a_printed_dimension_follows_a_wall_moved_by_hand(app):
    total = printed(app.res.datum, 10000)
    right = max((w for w in app.res.plan.walls if abs(w.a[0] - w.b[0]) < 1), key=lambda w: w.a[0])
    note, = app.edit(op="move_wall", id=right.id, delta_mm=500)["edit_notes"]
    assert f"{total.id} 10000 -> 10500" in note
    assert size(app.res) == pytest.approx((10500, 8000), abs=0.5) and exactly_constrained(app.res.datum)


def test_a_wall_in_line_with_others_moves_with_them_or_alone(app):
    wall = inner(app.res)
    app.edit(op="remove_walls", region=[0, 0, 1, 1])  # nothing there
    ids = {w.id for w in app.res.plan.walls}
    dm = app.res.datum
    x, y = dm.transform.to_px(wall.a[0], 6500)
    app.edit(op="remove_walls", region=[x - 40, y - 40, x + 40, y + 40])
    other, = {w.id for w in app.res.plan.walls} - ids
    assert dm.walls[other].axis_id == dm.walls[wall.id].axis_id
    x0 = wall.a[0]
    app.edit(op="move_wall", id=other, delta_mm=300)
    assert [app.res.plan.wall(i).a[0] for i in (wall.id, other)] == pytest.approx([x0 + 300] * 2, abs=0.1)
    app.edit(op="move_wall", id=other, delta_mm=200, alone=True)
    assert [app.res.plan.wall(i).a[0] for i in (wall.id, other)] == pytest.approx([x0 + 300, x0 + 500], abs=0.1)
    assert exactly_constrained(app.res.datum)
    app.edit(op="move_wall", id=other, delta_mm=-200, alone=True)  # back in line: they belong together again
    assert app.res.datum.walls[other].axis_id == app.res.datum.walls[wall.id].axis_id
    assert exactly_constrained(app.res.datum)


def test_doors_in_other_walls_stay_until_the_wall_reaches_them(app):
    window = next(o.id for o in app.res.plan.openings if o.kind == "window")
    x, y = places(app.res)[window]
    left = min((w for w in app.res.plan.walls if abs(w.a[0] - w.b[0]) < 1), key=lambda w: w.a[0])
    app.edit(op="move_wall", id=left.id, delta_mm=500)
    assert places(app.res)[window] == pytest.approx((x, y), abs=0.1)
    app.edit(op="move_wall", id=left.id, delta_mm=1600)  # the wall is now where the window was
    assert places(app.res)[window][0] > x + 100 and exactly_constrained(app.res.datum)


def test_a_refused_move_changes_nothing(app):
    before = app.res.datum.to_dict()
    out = app.edit(op="move_wall", id=inner(app.res).id, delta_mm=6000)
    assert "NOT done" in out["edit_notes"][0] and not out["can_undo"]
    assert app.res.datum.to_dict() == before


def test_undo_and_redo(app):
    start, wall = shape(app.res), inner(app.res).id
    app.edit(op="move_wall", id=wall, delta_mm=-700)
    moved = shape(app.res)
    out = app.step("undo")
    assert shape(app.res) == start and (out["can_undo"], out["can_redo"]) == (False, True)
    out = app.step("redo")
    assert shape(app.res) == moved and (out["can_undo"], out["can_redo"]) == (True, False)
    app.step("undo")
    assert not app.edit(op="move_wall", id=wall, delta_mm=100)["can_redo"]


def test_a_door_is_flipped(app):
    o = door(app.res)
    app.edit(op="modify_opening", id=o.id, flip="side")
    app.edit(op="modify_opening", id=o.id, flip="hinge")
    now = door(app.res)
    assert (now.swing, now.hinge_at_start) == (-o.swing, not o.hinge_at_start) and (now.offset, now.width) == (o.offset, o.width)


def test_a_fixture_is_moved_turned_and_resized(app):
    app.edit(op="place_fixture", kind="counter", x=800, y=1000, length_mm=1800, depth_mm=600)

    def box():
        xs, ys = zip(*app.client.get(app.url).json()["items"]["fixtures"][0]["ring"])
        return (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys)

    fid, (x, y, *_) = next(iter(app.res.datum.fixtures)), box()
    app.edit(op="modify_fixture", id=fid, turn_deg=90)
    assert box() == pytest.approx((x, y, 600, 1800), abs=0.1)
    app.edit(op="modify_fixture", id=fid, x=900, y=1000)
    assert box()[2:] == pytest.approx((600, 1800), abs=0.1) and box()[0] == pytest.approx(app.res.to_mm(900, 1000)[0], abs=0.1)
    x, y, *_ = box()
    app.edit(op="modify_fixture", id=fid, length_mm=2400)
    assert box() == pytest.approx((x, y, 600, 2400), abs=0.1)


def test_a_traced_drawing_is_taken_over_by_the_first_edit(traced):
    before, wall = shape(traced.res), inner(traced.res).id
    assert traced.client.get(traced.url).json()["traced"]
    out = traced.edit(op="move_wall", id=wall, delta_mm=-700)
    assert not out["traced"] and out["datum"]["direct"] and exactly_constrained(traced.res.datum)
    after = shape(traced.res)
    assert after.pop(wall)[0] == pytest.approx(before[wall][0] - 700, abs=0.1)
    assert after == {k: pytest.approx(v, abs=0.1) for k, v in before.items() if k != wall}
    out = traced.step("undo")
    assert out["traced"] and not out["datum"]["direct"] and shape(traced.res) == before
    assert not traced.step("redo")["traced"]


def test_a_refused_first_edit_leaves_a_traced_drawing_traced(traced):
    out = traced.edit(op="move_wall", id=inner(traced.res).id, delta_mm=6000)
    assert "NOT done" in out["edit_notes"][0] and out["traced"] and not out["can_undo"]
