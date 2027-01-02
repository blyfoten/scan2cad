"""The plan as a solid model in a STEP file. With SOLIDCRAFT_CLI set, real files are made too."""

from __future__ import annotations

import json
import os
import re
import subprocess

import pytest
from fastapi.testclient import TestClient

from scan2cad.cad import step
from scan2cad.cad.model3d import Heights
from scan2cad.cad.plan import Opening, Plan
from scan2cad.cad.web import app as web
from test_model3d import H, house

real = pytest.mark.skipif(not os.environ.get("SOLIDCRAFT_CLI"), reason="SOLIDCRAFT_CLI is not set")
DOOR = Opening("D", "door", "W0", 1500, 900)
WINDOW = Opening("N", "window", "W2", 3000, 1200)
WALLS = (6200 * 4200 - 5800 * 3800) * 2400  # mm3, without openings
FLOOR = 6200 * 4200 * 150
OPENINGS = 200 * (900 * 2100 + 1200 * (2100 - 900))


def test_the_volume_is_that_of_the_walls_without_their_openings_and_the_floor():
    assert step.commands(house(), H)[1] == pytest.approx(WALLS + FLOOR)
    script, volume = step.commands(house(DOOR, WINDOW), H)
    assert volume == pytest.approx(WALLS + FLOOR - OPENINGS)
    done = [(c["params"]["name"], c["params"]["operation"], c["params"]["distance"]) for c in script if c["command"] == "solid.extrude"]
    assert done == [("Walls", "new", "wall_height"), ("Doors", "cut", "door_height"),
                    ("Windows", "cut", "window_top - window_sill"), ("Floor", "new", "floor_thickness")]


def test_overlapping_openings_are_cut_once():
    both = house(DOOR, Opening("E", "door", "W0", 1900, 900))
    assert step.commands(both, H)[1] == pytest.approx(WALLS + FLOOR - 200 * 1300 * 2100)


def test_what_has_no_model_is_refused_in_words():
    with pytest.raises(step.StepError, match="no walls"):
        step.commands(Plan(), H)
    with pytest.raises(step.StepError, match="higher than the walls"):
        step.commands(house(), Heights(2000, 2100, 900, 2100))


@pytest.fixture
def stand_in(tmp_path, monkeypatch):
    """A program that answers with the given report instead of SolidCraft."""
    def make(volume, warning=None, closed=True, error=""):
        report = {"timeline": [{"warning": warning}], "bodies": [{"closed": closed}], "total": {"volume_mm3": volume}}
        (tmp_path / "report.json").write_text(json.dumps(report))
        cli = tmp_path / "cli"
        cli.write_text(f'#!/bin/sh\n[ -z "{error}" ] || {{ echo "{error}" >&2; exit 1; }}\n'
                       f'if [ "$1" = eval ]; then cat {tmp_path}/report.json; else env > plan.step; fi\n')
        cli.chmod(0o755)
        monkeypatch.setenv("SOLIDCRAFT_CLI", str(cli))
    return make


def test_only_a_model_that_is_surely_right_is_handed_out(stand_in, monkeypatch):
    monkeypatch.setenv("A_KEY_OF_THE_APP", "sesame")
    volume = WALLS + FLOOR
    stand_in(volume)
    made = step.write_solid(house(), H, "step")
    assert b"HOME=" in made and b"sesame" not in made
    for wrong, words in ((dict(volume=volume * 1.0001), "as it is in the plan"), (dict(volume=volume, closed=False), "as it is in the plan"),
                         (dict(volume=volume, warning="Boolean retry"), "not sure.*Boolean retry"),
                         (dict(volume=volume, error="error: step 3 (solid.extrude): no closed profiles"), "could not make this model: no closed")):
        stand_in(**wrong)
        with pytest.raises(step.StepError, match=words):
            step.write_solid(house(), H, "step")


def _job(client):
    corners = [(0, 0), (6000, 0), (6000, 4000), (0, 4000)]
    walls = [{"a": corners[i], "b": corners[(i + 1) % 4], "thickness": 200, "exterior": True} for i in range(4)]
    r = client.post("/api/plan", json={"name": "Stuga", "walls": walls, "openings": [{"wall": 0, "kind": "door", "at": 1500, "width": 900}]})
    assert r.status_code == 200, r.text
    return f"/api/jobs/{r.json()['id']}/model.step"


def test_the_web_app_says_why_there_is_no_file(monkeypatch):
    monkeypatch.delenv("SOLIDCRAFT_CLI", raising=False)
    client = TestClient(web.app)
    url = _job(client)
    r = client.get(url)
    assert (r.status_code, r.json()["detail"]) == (422, "SolidCraft is not set up on this server.")
    assert client.get(url, params={"wall": "1 m"}).status_code == 400
    assert client.get("/api/jobs/nothing/model.step").status_code == 404


@real
def test_solidcraft_makes_the_same_model_as_the_plan():
    made = step.write_solid(house(DOOR, WINDOW), H, "step").decode("latin1")
    assert made.startswith("ISO-10303-21") and set(re.findall(r"MANIFOLD_SOLID_BREP\('([^']*)'", made)) == {"Walls", "Floor"}
    z = {float(p) for p in re.findall(r"CARTESIAN_POINT\('[^']*',\s*\([^,]*,[^,]*,\s*([-\d.E+]+)\)", made)}
    assert {-150.0, 0.0, 900.0, 2100.0, 2400.0} <= z and min(z) == -150 and max(z) == 2400


@real
def test_the_heights_can_be_changed_in_the_solidcraft_design(tmp_path):
    (tmp_path / "a.sc").write_bytes(step.write_solid(house(DOOR, WINDOW), H, "sc"))
    subprocess.run([os.environ["SOLIDCRAFT_CLI"], "run", "--in", "a.sc", "--param", "wall_height=3 m", "--param", "door_height=2 m", "--param",
                    "window_sill=600 mm", "--quiet", "--out", "b.step", "--json-out", "b.json"], cwd=tmp_path, check=True, env={"HOME": str(tmp_path)})
    want = step.commands(house(DOOR, WINDOW), Heights(3000, 2000, 600, 2100))[1]
    assert json.loads((tmp_path / "b.json").read_text())["total"]["volume_mm3"] == pytest.approx(want, rel=1e-6)


@real
@pytest.mark.parametrize("plan, h", [
    (house(DOOR, WINDOW), Heights(2400, 2400, 0, 2400)),  # up to the top and down to the floor
    (house(Opening("D", "door", "W0", 100, 900)), H),  # round the corner
    (Plan(walls=[*house().walls, *house().walls[:1]]), H)])  # a wall drawn twice
def test_awkward_plans_come_out_right(plan, h):
    assert step.write_solid(plan, h, "step")


@real
def test_the_web_app_sends_the_file():
    client = TestClient(web.app)
    r = client.get(_job(client), params={"wall": "2,7 m"})
    assert r.status_code == 200, r.text
    assert "Stuga.step" in r.headers["content-disposition"] and b"2700." in r.content
