"""The 3D model of a plan, and how the web app hands it out."""

from __future__ import annotations

import random
from collections import Counter

import pytest
from shapely.geometry import Point

from bench.sheets.house import generate_house
from scan2cad.cad.datum import lift_from_plan
from scan2cad.cad.model3d import Heights, build_model, default_heights, floor_material, footprint
from scan2cad.cad.plan import Opening, Plan, Room, Wall
from scan2cad.cad.scene import Fixture

H = Heights(wall=2400, door=2100, sill=900, window=2100)


def house(*openings: Opening, rooms=("SOVRUM",)) -> Plan:
    """6 x 4 m between the centre lines, walls 200 mm thick."""
    corners = [(0, 0), (6000, 0), (6000, 4000), (0, 4000)]
    walls = [Wall(f"W{i}", corners[i], corners[(i + 1) % 4], 200, True) for i in range(4)]
    inside = [(100, 100), (5900, 100), (5900, 3900), (100, 3900)]
    return Plan(walls=walls, openings=list(openings), rooms=[Room(n, inside) for n in rooms])


def triangles(model, *materials):
    for part in model["parts"]:
        if not materials or part["material"] in materials:
            p = part["positions"]
            for i in range(0, len(p), 9):
                yield tuple(p[i:i + 3]), tuple(p[i + 3:i + 6]), tuple(p[i + 6:i + 9])


def volume(tris) -> float:
    """Of a closed shape in m3; positive when its triangles face outwards."""
    return sum(a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])
               for a, b, c in tris) / 6e9


WALLS = ("plaster", "facade", "cut")
AREA = 6.2 * 4.2 - 5.8 * 3.8  # m2 of wall seen from above


def test_walls_are_solid_and_openings_go_through_them():
    # The walls stand on the floor, at height 0, so the face missing there adds nothing to the volume.
    assert volume(triangles(build_model(house(), H), *WALLS)) == pytest.approx(AREA * 2.4, rel=1e-3)
    window = Opening("O1", "window", "W0", 3000, 1200)
    door = Opening("O2", "opening", "W2", 3000, 900)
    solid = volume(triangles(build_model(house(window, door), H), *WALLS))
    assert solid == pytest.approx(AREA * 2.4 - 1.2 * 0.2 * 1.2 - 0.9 * 0.2 * 2.1, rel=1e-3)


@pytest.mark.parametrize("seed", range(6))
def test_generated_houses(seed):
    plan = generate_house(random.Random(seed), ["se", "en", "us"][seed % 3]).plan
    model = build_model(plan, H)
    ground = footprint(plan)
    floor = [t for t in triangles(model, "wood", "tile") if all(p[2] == 0 for p in t)]
    covered = sum(abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / 2 for a, b, c in floor)
    assert covered == pytest.approx(ground.area, rel=1e-3)  # a floor everywhere, and nowhere twice
    assert all(ground.contains(Point(r.polygon[0]).buffer(-1)) or ground.distance(Point(r.polygon[0])) < 1 for r in plan.rooms)
    solid = plan.wall_solid()
    assert volume(triangles(model, *WALLS)) > solid.area * 2.4 / 1e6 * 0.999  # what stands beside the openings goes all the way up
    assert max(p[2] for t in triangles(model) for p in t) == 2400  # no roof


def test_outer_faces_are_facade_and_inner_faces_are_not():
    model = build_model(house(), H)
    for a, b, c in triangles(model, "facade"):
        x, y = (a[0] + b[0] + c[0]) / 3, (a[1] + b[1] + c[1]) / 3
        assert not (0 < x < 6000 and 0 < y < 4000)
    assert any(100 <= t[0][0] <= 5900 and 100 <= t[0][1] <= 3900 for t in triangles(model, "plaster"))


def test_outside_doors_are_shut_and_inside_doors_stand_open():
    plan = house(Opening("O1", "door", "W0", 1500, 1000), Opening("O2", "door", "M", 2000, 900))
    plan.walls.append(Wall("M", (3000, 0), (3000, 4000), 100, False))
    model = build_model(plan, H)
    front = [p for t in triangles(model, "front_door") for p in t]
    assert all(-101 <= y <= 101 for _, y, _ in front)  # within its wall
    leaf = [p for t in triangles(model, "door") for p in t]
    assert max(abs(x - 3000) for x, _, _ in leaf) > 700  # out into the room


def test_heights_that_can_not_be_built_are_refused():
    for bad in (Heights(2000, 2100, 900, 2000), Heights(2400, 2100, 2100, 2100), Heights(100, 50, 0, 90), Heights(2400, float("nan"), 900, 2100)):
        assert bad.problem()
        with pytest.raises(ValueError):
            build_model(house(), bad)
    for profile in ("se", "generic", "imperial", "unknown"):
        assert default_heights(profile).problem() is None


def test_floor_follows_the_room_name():
    names = {"BADRUM": "tile", "Gäst-WC": "tile", "Laundry": "tile", "GARAGE": "concrete", "Bedroom 2": "wood", "KÖK": "wood", "": "wood"}
    assert {n: floor_material(n) for n in names} == names


def test_fixtures_and_empty_plan():
    stair = Fixture("F1", "stair", (200, 200), 0, 2600, 900, 1, 10)
    counter = Fixture("F2", "counter", (3000, 200), 0, 1800, 600, 1)
    kinds = Counter(p["material"] for p in build_model(house(), H, [stair, counter])["parts"])
    assert kinds["counter"] and kinds["cabinet"]
    assert build_model(Plan(), H)["parts"] == []


def test_web_app_hands_out_the_model():
    from fastapi.testclient import TestClient
    from scan2cad.cad.web.app import app

    client = TestClient(app)
    saved = lift_from_plan(house(Opening("O1", "window", "W0", 3000, 1200))).to_json()
    jid = client.post("/api/convert", files={"file": ("h.d2c.json", saved)}).json()["id"]
    url = f"/api/jobs/{jid}/model3d"
    usual = client.get(url).json()
    assert usual["heights"] == usual["usual"] and any(p["material"] == "glass" for p in usual["parts"])
    changed = client.get(url, params={"wall": "3 m", "sill": "0"}).json()
    assert changed["heights"]["wall"] == 3000 and changed["heights"]["sill"] == 0
    assert client.get(url, params={"wall": "1500"}).status_code == 400
    assert client.get(url, params={"door": "high"}).status_code == 400
    assert client.get("/static/view3d.js").status_code == 200
    assert client.get("/static/vendor/render3d.js").status_code == 200
