"""Changes made by hand in the web app: moving walls, doors and fixtures, and undoing that."""

from __future__ import annotations

import re
from copy import deepcopy

import pytest
from fastapi.testclient import TestClient

from scan2cad.cad.convert import Options, Prepared, result_from_datum
from scan2cad.cad.from_walls import plan_from_walls
from scan2cad.cad.plan import Wall
from scan2cad.cad.plan_edit import as_scene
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


@pytest.fixture
def outline():
    """Six outer walls in an L, all joined at the corners."""
    p = [(0, 1000), (0, 5000), (10000, 5000), (10000, 0), (5000, 0), (5000, 1000)]
    return App(result_from_datum(plan_from_walls([Wall(f"W{i}", a, b, 200, True) for i, (a, b) in enumerate(zip(p, p[1:] + p[:1]))])))


def walls(app):
    return {w["id"]: w for w in app.client.get(app.url).json()["items"]["walls"]}


def test_a_corner_takes_its_walls_along(outline):
    before = walls(outline)
    assert all(j["corner"] for w in before.values() for j in w["joints"])
    out = outline.edit(op="move_end", id="W1", end=0, along_mm=-900, across_mm=600)
    now = walls(outline)
    assert out["changed"] and exactly_constrained(outline.res.datum)
    assert {k: w["joints"] for k, w in now.items()} == {k: w["joints"] for k, w in before.items()}
    assert now["W1"]["a"] == pytest.approx([before["W1"]["a"][0] - 900, before["W1"]["a"][1] + 600], abs=0.1)
    assert now["W1"]["b"] == pytest.approx([before["W1"]["b"][0], before["W1"]["b"][1] + 600], abs=0.1)
    assert now["W0"]["a"] == pytest.approx([before["W0"]["a"][0] - 900, before["W0"]["a"][1]], abs=0.1)
    assert all(now[k][e] == pytest.approx(before[k][e], abs=0.1) for k in ("W3", "W4") for e in "ab")


def test_an_end_can_be_pulled_loose_and_joined_again(outline):
    before = walls(outline)["W1"]
    x, y = before["a"]
    outline.edit(op="modify_wall", id="W1", **dict(zip(("x0", "y0"), outline.res.to_px(x + 1200, y))))
    assert walls(outline)["W1"]["joints"][0] is None
    outline.edit(op="move_end", id="W1", end=0, along_mm=-300)
    assert walls(outline)["W1"]["a"] == pytest.approx([x + 900, y], abs=0.1)
    outline.edit(op="move_end", id="W1", end=0, along_mm=-900)
    assert walls(outline)["W1"]["joints"] == before["joints"] and exactly_constrained(outline.res.datum)


def test_an_end_on_a_wall_stays_on_it(app):
    wid, e, joint = next((k, e, j) for k, w in walls(app).items() for e, j in enumerate(w["joints"]) if j and not j["corner"])
    before = walls(app)
    app.edit(op="move_end", id=wid, end=e, along_mm=150, across_mm=100)
    now = walls(app)
    assert now[wid]["joints"][e] == joint and now[joint["wall"]] == before[joint["wall"]]
    i = 0 if before[wid]["way"] == "v" else 1
    assert now[wid]["a"][i] == pytest.approx(before[wid]["a"][i] + 100, abs=0.1)


def test_a_corner_that_can_not_move_changes_nothing(outline):
    before = shape(outline.res)
    out = outline.edit(op="move_end", id="W1", end=0, along_mm=100, across_mm=-4500)
    assert "NOT done" in out["edit_notes"][0] and shape(outline.res) == before and not out["changed"]


def test_starting_over_brings_back_the_plan_as_first_read(outline):
    before = shape(outline.res)
    outline.edit(op="move_wall", id="W0", delta_mm=-500)
    out = outline.client.post(f"{outline.url}/reset-scale").json()
    assert shape(outline.res) == before and not out["changed"] and out["can_undo"]


def test_an_end_can_not_slide_off_the_wall_it_is_on():
    p = [(0, 0), (6000, 0), (6000, 3000), (3000, 3000), (3000, 6000), (0, 6000)]
    outer = [Wall(f"W{i}", a, b, 200, True) for i, (a, b) in enumerate(zip(p, p[1:] + p[:1]))]
    app = App(result_from_datum(plan_from_walls(outer + [Wall("I0", (4500, 0), (4500, 3000), 100, False)])))
    before = shape(app.res)
    out = app.edit(op="move_end", id="I0", end=1, across_mm=-2500)  # W2, on which it ends, stops at 3000
    assert "slide off" in out["edit_notes"][0] and shape(app.res) == before
    assert "NOT done" not in app.edit(op="move_end", id="I0", end=1, across_mm=-500)["edit_notes"][0]


def test_an_end_can_move_without_the_walls_in_line():
    p = [(0, 0), (9000, 0), (9000, 6000), (0, 6000)]
    outer = [Wall(f"W{i}", a, b, 200, True) for i, (a, b) in enumerate(zip(p, p[1:] + p[:1]))]
    inner_walls = [Wall("M", (4500, 0), (4500, 6000), 100, False), Wall("L", (0, 3000), (4500, 3000), 100, False),
                   Wall("R", (4500, 3000), (9000, 3000), 100, False)]
    for alone in (True, False):
        app = App(result_from_datum(plan_from_walls(outer + inner_walls)))
        items = walls(app)
        l = next(w for w in items.values() if w["way"] == "h" and not w["exterior"])
        same = [k for k, w in items.items() if w["axis"] == l["axis"]]
        app.edit(op="move_end", id=l["id"], end=0, across_mm=400, alone=alone)
        now = walls(app)
        moved = {k for k in same if abs(now[k]["a"][1] - items[k]["a"][1]) > 1}
        assert len(same) == 2 and moved == ({l["id"]} if alone else set(same))


def test_an_update_reaches_browsers_that_have_the_old_script():
    client = TestClient(web.app)
    page = client.get("/")
    script, tools = (re.search(rf'src="(/static/{name}\.js\?v=\w+)"', page.text)[1] for name in ("edit", "tools"))
    for r in (page, client.get(script), client.get(tools), client.get("/static/view3d.js")):
        assert r.status_code == 200 and r.headers["cache-control"] == "no-cache"
    assert client.get(script, headers={"If-None-Match": client.get(script).headers["etag"]}).status_code == 304


def test_a_fixture_stands_exactly_where_it_is_put(app):
    dm = app.res.datum
    x, y = dm.transform.to_px(3001.5, 2002.5)
    app.edit(op="place_fixture", kind="counter", x=x, y=y, length_mm=1801, depth_mm=603, angle_deg=-90)
    c = list(as_scene(app.res.datum).fixtures.values())[-1].outline_polygon()
    assert c.centroid.coords[0] == pytest.approx((3001.5, 2002.5), abs=0.01)
    assert c.bounds[2] - c.bounds[0] == pytest.approx(603)
