"""Plans whose walls another program sends, instead of a drawing."""

from __future__ import annotations

import io
import math

import ezdxf
import pytest
from fastapi.testclient import TestClient
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from scan2cad.cad.convert import result_from_datum
from scan2cad.cad.from_walls import plan_from_walls
from scan2cad.cad.plan import Wall, wall_polygons
from scan2cad.cad.web import app as web
from test_constrain import exactly_constrained


def wall(name, a, b, thickness=200.0, exterior=False):
    return Wall(name, a, b, thickness, exterior)


def two_rooms(outer=200.0, inner=100.0):
    """8 x 4 m inside, with a wall in the middle."""
    h = outer / 2
    x0, y0, x1, y1 = -h, -h, 8000 + h, 4000 + h
    return [wall("N", (x0, y1), (x1, y1), outer, True), wall("E", (x1, y1), (x1, y0), outer, True),
            wall("S", (x1, y0), (x0, y0), outer, True), wall("W", (x0, y0), (x0, y1), outer, True),
            wall("M", (4000, y0), (4000, y1), inner)]


def solid(dm):
    """What is drawn as wall, moved back so that the inside of the building starts at (0, 0)."""
    return unary_union(wall_polygons(dm.compile_to_plan().walls))


def same(shape, expected):
    dx, dy = expected.bounds[0] - shape.bounds[0], expected.bounds[1] - shape.bounds[1]
    from shapely.affinity import translate
    return translate(shape, dx, dy).symmetric_difference(expected).area < 0.001 * expected.area


@pytest.mark.parametrize("outer, inner", [(200, 100), (300, 95), (100, 250), (120, 120)])
def test_the_rooms_get_exactly_the_given_size(outer, inner):
    dm = plan_from_walls(two_rooms(outer, inner))
    exactly_constrained(dm)
    h = inner / 2
    rooms = [box(0, 0, 4000 - h, 4000), box(4000 + h, 0, 8000, 4000)]
    assert same(solid(dm), box(-outer, -outer, 8000 + outer, 4000 + outer).difference(unary_union(rooms)))
    plan = result_from_datum(dm).plan
    assert sorted(round(Polygon(r.polygon).area) for r in plan.rooms) == [round(r.area) for r in rooms]


def test_a_corner_of_a_thick_and_a_thin_wall_is_square():
    dm = plan_from_walls([wall("A", (0, 0), (5000, 0), 300), wall("B", (0, 0), (0, 3000), 100)])
    assert same(solid(dm), unary_union([box(-50, -150, 5000, 150), box(-50, -150, 50, 3000)]))


def test_walls_in_line_keep_their_own_thickness_and_place():
    # 8 mm between the faces, and 8 mm between the thicknesses: exact values, not two readings of one wall
    dm = plan_from_walls([wall("A", (0, 0), (3000, 0), 100), wall("B", (3000, 0), (6000, 0), 108), wall("C", (0, 2000), (6000, 2008.0))])
    assert same(solid(dm).intersection(box(-1e5, 0, 1e5, solid(dm).bounds[1] + 1000)),
                unary_union([box(0, -50, 3000, 50), box(3000, -54, 6000, 54)]))


def test_an_angled_wall_meets_the_others():
    walls = [wall("A", (0, 0), (4000, 0), 200, True), wall("B", (4000, 0), (6000, 2000), 200, True),
             wall("C", (6000, 2000), (0, 2000), 200, True), wall("D", (0, 2000), (0, 0), 200, True)]
    dm = plan_from_walls(walls)
    centre = Polygon([(0, 0), (4000, 0), (6000, 2000), (0, 2000)])
    expected = centre.buffer(100, join_style="mitre").difference(centre.buffer(-100, join_style="mitre"))
    assert same(solid(dm), expected)
    assert len(result_from_datum(dm).plan.rooms) == 1


def send(**plan):
    return TestClient(web.app).post("/api/plan", json=plan)


def as_json(walls):
    return [{"a": w.a, "b": w.b, "thickness": w.thickness, "exterior": w.exterior} for w in walls]


def test_one_room_with_a_doorway_and_a_door_swing():
    """Only outer walls, so there is nothing to draw as inner wall."""
    h = 50
    walls = [wall("a", (1400, -h), (4000 + h, -h), 100, True), wall("b", (4000 + h, -h), (4000 + h, 3000 + h), 100, True),
             wall("c", (4000 + h, 3000 + h), (-h, 3000 + h), 100, True), wall("d", (-h, 3000 + h), (-h, -h), 100, True),
             wall("e", (-h, -h), (500, -h), 100, True)]
    swing = [(500 + 900 * math.cos(a / 20), 900 * math.sin(a / 20)) for a in range(32)]
    client = TestClient(web.app)
    job = client.post("/api/plan", json={"walls": as_json(walls), "lines": [swing]}).json()["id"]
    assert client.get(f"/api/jobs/{job}/drawing.dwg").content[:6] == b"AC1015"
    doc = ezdxf.read(io.StringIO(client.get(f"/api/jobs/{job}/drawing.dxf").text))
    drawn = list(doc.modelspace().query("LWPOLYLINE"))
    assert sorted(len(p) for p in drawn) == [12, 32]
    xs = sorted({round(x) for x, _ in max(drawn, key=lambda p: p.closed).get_points("xy")})
    assert [x - xs[0] for x in xs] == [0, 100, 600, 1500, 4100, 4200]


def test_the_web_app_draws_it():
    client = TestClient(web.app)
    r = send(name='Kitchen 🏠 "new" /v1.2', walls=as_json(two_rooms()), lines=[[(1000, 1000), (1500, 1000), (1500, 1500)]])
    assert r.status_code == 200, r.text
    got = r.json()
    assert (got["walls"], got["rooms"], got["warnings"]) == (5, 2, [])
    url = f"/api/jobs/{got['id']}"
    dxf = client.get(f"{url}/drawing.dxf")
    assert dxf.status_code == 200 and "v1.2.dxf" in dxf.headers["content-disposition"]
    doc = ezdxf.read(io.StringIO(dxf.content.decode("utf-8")))
    xs = [v[0] for e in doc.modelspace().query("LWPOLYLINE") for v in e.get_points() if "VAGG" in e.dxf.layer]
    assert xs and max(xs) - min(xs) == pytest.approx(8400, abs=0.2)
    assert client.get(f"{url}/drawing.dwg").content[:2] == b"AC"
    assert client.get(f"{url}/model3d").json()
    assert client.get(url).json()["items"]["walls"]
    # and it can be edited like any other plan
    at = lambda: next(w["a"][0] for w in client.get(url).json()["items"]["walls"] if w["id"] == "W4")  # noqa: E731
    before = at()
    r = client.post(f"{url}/edit", json={"actions": [{"op": "move_wall", "id": "W4", "delta_mm": 100}]})
    assert r.status_code == 200, r.text
    assert at() - before == pytest.approx(100, abs=0.2)


def test_a_kept_plan_opens_again_after_a_restart_and_a_download_leaves_nothing():
    client = TestClient(web.app)
    listed = lambda: [d["id"] for d in client.get("/api/drawings").json()["drawings"]]  # noqa: E731
    plan = {"name": "Cabin", "walls": as_json(two_rooms()), "lines": [[(1000, 1000), (1500, 1000), (1500, 1500)]]}
    kept, passing = send(**plan).json()["id"], send(**plan, keep=False).json()["id"]
    assert kept in listed() and passing not in listed()
    sizes = lambda jid: [[round(v) for p in e.get_points("xy") for v in p] for e in ezdxf.read(io.StringIO(  # noqa: E731
        client.get(f"/api/jobs/{jid}/drawing.dxf").text)).modelspace().query("LWPOLYLINE")]
    before = sizes(kept)
    assert before == sizes(passing) and len(before) == 6
    web.JOBS.clear()
    assert sizes(kept) == before
    assert client.get(f"/api/jobs/{passing}").status_code == 404


@pytest.mark.parametrize("plan", [
    {"walls": []}, {}, {"walls": [{"a": [0, 0], "b": [0, 1], "thickness": 100}]},
    {"walls": [{"a": [0, 0], "b": [1000, 0], "thickness": 0}]}, {"walls": [{"a": [0, 0], "b": [2e6, 0], "thickness": 100}]},
    {"walls": [{"a": [0, 0], "b": ["nan", 0], "thickness": 100}]}])
def test_what_is_no_plan_is_refused(plan):
    assert send(**plan).status_code == 422
