"""Edits straight on a plan that was read by AI, and the agent that makes them."""

from __future__ import annotations

import json
import math
import sys
import time

import cv2
import pytest

from scan2cad.cad import plan_edit
from scan2cad.cad.agent import PLAN_TOOLS, Session, apply_edits, checks, list_items, run_tool
from scan2cad.cad.datum import WallEnd
from scan2cad.cad.dxf import door_symbol
from scan2cad.cad.plan import wall_solids
from scan2cad.reading.to_cad import _close_corners, to_result
from test_reading import MM_PER_PX, px, reading_with_swing

SIZE = (10000, 8000)


@pytest.fixture(scope="module")
def reading():
    return to_result(reading_with_swing())


@pytest.fixture
def res(reading):
    from copy import deepcopy

    return deepcopy(reading)


def at(x, y, names=("x", "y")):
    """An action's point, from mm on the drawn house (y down)."""
    return dict(zip(names, px((x, y))))


def ends(x0, y0, x1, y1):
    return {**at(x0, y0, ("x0", "y0")), **at(x1, y1, ("x1", "y1"))}


def inner(res):
    return next(w for w in res.plan.walls if not w.exterior)


def door(res):
    return next(o for o in res.plan.openings if o.kind == "door")


def printed(res):
    return [k for k, c in res.datum.constraints.items() if not c.construction]


def size(res):
    x0, y0, x1, y1 = res.plan.bounds()
    return x1 - x0, y1 - y0


def places(res):
    return {o.id: o.center(res.plan.wall(o.wall)) for o in res.plan.openings}


def rooms(res):
    return {r.name for r in res.plan.rooms}


def test_an_edit_leaves_everything_else_alone(res):
    walls, dims = {w.id: w for w in res.plan.walls}, dict(res.datum.constraints)
    window = next(o for o in res.plan.openings if o.kind == "window")
    note, = apply_edits(res, [{"op": "modify_opening", "id": window.id, "width_mm": 1500}])
    assert "1500 mm" in note
    assert {w.id: w for w in res.plan.walls} == walls
    own = {f"K_{window.id}_at", f"K_{window.id}_width"}
    assert {k: c for k, c in res.datum.constraints.items() if k not in own} == {k: c for k, c in dims.items() if k not in own}
    assert next(o for o in res.plan.openings if o.id == window.id).width == 1500


def test_a_removed_wall_can_be_drawn_again(res):
    wall, solid, k = inner(res), res.plan.wall_solid(), MM_PER_PX
    note, = apply_edits(res, [{"op": "remove_walls", "ids": [wall.id]}])
    assert "with openings" in note and not any(o.kind == "door" for o in res.plan.openings)
    assert len(res.plan.rooms) == 1 and any("several rooms merged" in p for p in checks(res)["problems"])
    # Drawn 3 px beside the wall and ending at the outer walls' inner faces.
    note, = apply_edits(res, [{"op": "add_wall", **ends(6000 + 3 * k, 320, 6000 + 3 * k, 7680), "thickness_mm": 100}])
    assert "snapped" in note
    apply_edits(res, [{"op": "add_opening", "kind": "door", **at(6000, 3450), "width_mm": 900,
                       **at(6000, 3900, ("hinge_x", "hinge_y")), **at(6500, 3450, ("swing_x", "swing_y"))}])
    assert rooms(res) == {"LEFT", "RIGHT"} and inner(res).id != wall.id
    assert res.plan.wall_solid().symmetric_difference(solid).area < 0.02 * solid.area  # within 2 px
    hinge, leaf, closed = door_symbol(inner(res), door(res))
    assert leaf[0] - hinge[0] > 700 and hinge[1] < closed[1]


def test_a_moved_wall_takes_its_neighbours_along_but_not_their_doors(res):
    left = min(res.plan.walls, key=lambda w: w.a[0] + w.b[0])
    apply_edits(res, [{"op": "remove_constraints", "ids": printed(res)}])
    before, was = places(res), size(res)
    apply_edits(res, [{"op": "move_wall", "id": left.id, "delta_mm": -400}])
    assert size(res)[0] - was[0] == pytest.approx(400, abs=1) and size(res)[1] == pytest.approx(was[1], abs=1)
    for oid, p in places(res).items():
        assert p == pytest.approx(before[oid], abs=1)
    assert len(res.plan.rooms) == 2


def test_a_printed_dimension_holds_its_wall_and_the_note_says_so(res):
    left = min(res.plan.walls, key=lambda w: w.a[0] + w.b[0])
    note, = apply_edits(res, [{"op": "move_wall", "id": left.id, "delta_mm": 300}])
    assert size(res)[0] == pytest.approx(SIZE[0], abs=0.5)
    assert "short of where you asked" in note or "also moved" in note
    width = next(c.id for c in res.datum.constraints.values() if c.values_mm == [10000])
    note, = apply_edits(res, [{"op": "modify_constraint", "id": width, "values_mm": ["10.2 m"]}])
    assert size(res)[0] == pytest.approx(10200, abs=0.5)


def test_corners_stay_flush_when_a_dimension_changes_the_wall_thickness(res):
    walls = {w.id: w for w in res.plan.walls if w.exterior}
    left, right = min(walls, key=lambda i: walls[i].a[0] + walls[i].b[0]), max(walls, key=lambda i: walls[i].a[0] + walls[i].b[0])
    inside = SIZE[0] - 2 * walls[left].thickness - 40  # so each outer wall must be 20 mm thicker
    apply_edits(res, [{"op": "add_constraint", "kind": "distance", "wall_a": left, "face_a": "inner",
                       "wall_b": right, "face_b": "inner", "mm": inside}])
    assert res.plan.wall(left).thickness == pytest.approx(walls[left].thickness + 20, abs=0.5)
    shape = wall_solids([w for w in res.plan.walls if w.exterior])[0]
    x0, y0, x1, y1 = shape.bounds
    assert (x1 - x0, y1 - y0) == pytest.approx(SIZE, abs=0.3)


def test_an_outer_wall_ends_at_the_wall_it_meets_not_at_the_nearest_axis(res):
    dm = res.datum
    top = max((w for w in dm.walls.values() if w.exterior and dm.axes[w.axis_id].orientation == "h"), key=lambda w: dm.axes[w.axis_id].pos_mm)
    left = min((w for w in dm.walls.values() if w.exterior and dm.axes[w.axis_id].orientation == "v"), key=lambda w: dm.axes[w.axis_id].pos_mm)
    a, b = dm.wall_endpoints_mm(top.id)
    name = "start" if a[0] < b[0] else "end"
    setattr(top, name, WallEnd(free_mm=min(a[0], b[0]) - 30))  # sticks out 30 mm, and would not follow the corner
    _close_corners(dm)
    assert getattr(top, name).axis_id == left.axis_id
    x0, y0, x1, y1 = wall_solids([w for w in dm.compile_to_plan().walls if w.exterior])[0].bounds
    assert (x1 - x0, y1 - y0) == pytest.approx(SIZE, abs=0.3)


def test_a_misspelt_field_is_reported_not_ignored(res):
    cid = next(iter(res.datum.constraints))
    before = list(res.datum.constraints[cid].values_mm)
    misspelt, empty = apply_edits(res, [{"op": "modify_constraint", "id": cid, "value_mm": 9000},
                                        {"op": "modify_constraint", "id": cid}])
    assert "NOT done" in misspelt and "value_mm" in misspelt and "NOT done" in empty
    assert res.datum.constraints[cid].values_mm == before


def test_other_walls_stay_when_a_dimension_goes_with_its_wall(res):
    right = max(res.plan.walls, key=lambda w: w.a[0] + w.b[0])
    others = {w.id: (*w.a, *w.b) for w in res.plan.walls if w.id != right.id}
    note, = apply_edits(res, [{"op": "remove_walls", "ids": [right.id]}])
    assert "measured to it" in note and len(printed(res)) == 1
    for w in res.plan.walls:
        assert (*w.a, *w.b) == pytest.approx(others[w.id], abs=0.2)


def test_wall_ends_thickness_and_pieces(res):
    wall = inner(res)
    before = places(res)
    note, = apply_edits(res, [{"op": "modify_wall", "id": wall.id, "thickness_mm": 160}])
    assert inner(res).thickness == 160 and door(res).wall == wall.id
    # Cut a gap below the door, then close it again.
    apply_edits(res, [{"op": "remove_walls", "region": [*px((5700, 5000)), *px((6300, 6000))]}])
    pieces = [w for w in res.plan.walls if not w.exterior]
    assert len(pieces) == 2 and wall.id in {w.id for w in pieces}
    seen = sorted(p[1] for w in pieces for p in plan_edit.visible_ends(res.datum, w.id))
    assert seen[2] - seen[1] == pytest.approx(1000, abs=5)
    assert places(res)[door(res).id] == pytest.approx(before[door(res).id], abs=1)
    apply_edits(res, [{"op": "merge_walls", "ids": [w.id for w in pieces]}])
    assert len([w for w in res.plan.walls if not w.exterior]) == 1 and len(res.plan.rooms) == 2
    assert places(res)[door(res).id] == pytest.approx(before[door(res).id], abs=1)
    # Shortened from below to just past the door: the wall now ends in the open.
    w = inner(res)
    ys = [res.to_px(*p)[1] for p in plan_edit.visible_ends(res.datum, w.id)]
    which = ("x1", "y1") if ys[1] > ys[0] else ("x0", "y0")
    apply_edits(res, [{"op": "modify_wall", "id": w.id, **at(6000, 4500, which)}])
    low = max(res.to_px(*p)[1] for p in plan_edit.visible_ends(res.datum, w.id))
    assert low == pytest.approx(px((0, 4500))[1], abs=1) and len(res.plan.rooms) == 1


@pytest.mark.parametrize("action, why", [
    ({"op": "remove_walls", "ids": ["W99"]}, "no wall"),
    ({"op": "add_opening", "kind": "door", **at(3000, 4000), "width_mm": 900}, "no wall"),
    ({"op": "add_opening", "kind": "door", **at(6000, 3450), "width_mm": 900}, "already there"),
    ({"op": "add_opening", "kind": "door", **at(6000, 7500), "width_mm": 900}, "into wall"),
    ({"op": "add_wall", **ends(6000, 400, 6000, 7600), "thickness_mm": 100}, "already there"),
    ({"op": "add_constraint", "kind": "distance", "wall_a": "W0", "wall_b": "W0"}, "two different walls"),
    ({"op": "rename_room", **at(-500, -500), "name": "X"}, "no closed room"),
    ({"op": "move_wall"}, "argument"),
    ({"op": "remove_constraints", "ids": ["C99"]}, "no constraints"),
])
def test_an_edit_that_can_not_be_done_says_why_and_changes_nothing(res, action, why):
    before = res.datum.to_dict(include_solve_cache=False)
    note, = apply_edits(res, [action])
    assert "NOT done" in note and why in note
    assert res.datum.to_dict(include_solve_cache=False) == before


def test_checks_use_what_the_reading_knows(res):
    assert not [p for p in checks(res)["problems"] if "unexplained" not in p]
    wall = inner(res)
    apply_edits(res, [{"op": "move_wall", "id": wall.id, "delta_mm": 900}])
    assert any("the drawing says" in p for p in checks(res)["problems"])
    apply_edits(res, [{"op": "add_constraint", "kind": "distance", "wall_a": min(res.plan.walls, key=lambda w: w.a[0] + w.b[0]).id,
                       "wall_b": max(res.plan.walls, key=lambda w: w.a[0] + w.b[0]).id, "face_a": "min", "face_b": "max", "mm": 9000}])
    assert any("printed as [10000.0] mm" in p for p in checks(res)["problems"])
    assert wall.id in list_items(res, "walls")


def test_the_agent_gets_tools_for_correcting_not_for_tracing(res):
    s = Session.for_plan(res)
    names = {t["name"] for t in s.tools}
    assert s.tools is PLAN_TOOLS and "run_conversion" not in names and "edit_plan" in names
    assert "Correct this floor plan" in s.task() and "correct floor plans" in s.system
    assert "not available" in run_tool(s, "run_conversion", {})[0]["text"]
    out = run_tool(s, "edit_plan", {"actions": [{"op": "rename_room", **at(2000, 6000), "name": "KÖK"}]})
    assert "KÖK" in out[0]["text"] and out[-1]["type"] == "image"
    assert "KÖK" in rooms(s.result) and "KÖK" not in rooms(res)  # it works on a copy
    for mode in ("drawing", "overlay", "residual", "axes"):
        assert run_tool(s, "view_drawing", {"mode": mode})[-1]["type"] == "image"


FAKE_AGY = '''#!{python}
"""Stands in for the agy command line: finds the MCP server the way agy does, and makes prepared tool calls."""
import asyncio, json, os, pathlib
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

async def main():
    server = json.loads(pathlib.Path(".agents/mcp_config.json").read_text())["mcpServers"]["scan2cad"]
    params = StdioServerParameters(command=server["command"], args=server["args"], env=server.get("env"))
    async with stdio_client(params) as (r, w), ClientSession(r, w) as session:
        await session.initialize()
        tools = [t.name for t in (await session.list_tools()).tools]
        print(json.dumps({{"event": "step_update", "step_update": {{"step_index": 0, "state": "DONE", "text_delta": " ".join(tools)}}}}), flush=True)
        for name, args in json.loads(pathlib.Path({calls!r}).read_text()):
            await session.call_tool(name, args)
    print(json.dumps({{"event": "result", "result": {{"status": "SUCCESS"}}}}), flush=True)

asyncio.run(main())
'''


def test_the_web_app_lets_the_agent_correct_a_reading(tmp_path, monkeypatch, res):
    pytest.importorskip("mcp")
    from fastapi.testclient import TestClient

    from scan2cad.cad import agent_agy
    from scan2cad.cad.convert import Options
    from scan2cad.cad.feedback import FeedbackLog
    from scan2cad.cad.web import app as web

    monkeypatch.setattr(FeedbackLog.__init__, "__defaults__", (tmp_path / "feedback", None))
    monkeypatch.delenv("PYTHONPATH", raising=False)
    calls, exe = tmp_path / "calls.json", tmp_path / "agy"
    d = door(res)
    calls.write_text(json.dumps([
        ["view_drawing", {"mode": "overlay"}],
        ["edit_plan", {"actions": [{"op": "modify_opening", "id": d.id, **at(5500, 3450, ("swing_x", "swing_y"))},
                                   {"op": "rename_room", **at(2000, 6000), "name": "KÖK"}]}],
        ["finish", {"quality": "good", "summary": "Turned the door.", "tool_feedback": "-"}]]))
    exe.write_text(FAKE_AGY.format(python=sys.executable, calls=str(calls)))
    exe.chmod(0o755)
    monkeypatch.setattr(agent_agy, "agy_cli", lambda: str(exe))

    client = TestClient(web.app)
    jid = web._store(web.Job("house.png", None, Options(), res, original=res.datum))
    url = f"/api/jobs/{jid}"
    before = client.get(url).json()
    assert before["agent_blocked"] is None
    assert client.post(url + "/agent").status_code == 200
    assert client.post(url + "/edit", json={"actions": []}).status_code == 409  # one at a time
    deadline = time.time() + 90
    while (state := client.get(url + "/agent").json())["running"] and time.time() < deadline:
        time.sleep(0.2)
    assert not state["running"] and state["summary"] == "Turned the door.", state
    assert not [e for e in state["events"] if e["type"] == "error"]
    said = next(e["text"] for e in state["events"] if e["type"] == "say")
    assert "edit_plan" in said and "run_conversion" not in said
    after = client.get(url).json()
    swing = lambda j: (lambda s: s["leaf"][0] - s["hinge"][0])(j["overlay"]["door"][0])  # noqa: E731
    assert swing(before) * swing(after) < 0
    assert {r["name"] for r in after["rooms"]} == {"KÖK", "RIGHT"} and len(after["walls_meta"]) == 5
    undone = client.post(url + "/undo").json()  # the whole run at once
    assert undone["overlay"]["door"] == before["overlay"]["door"] and not undone["can_undo"]
    assert client.get(url + "/drawing.dxf").status_code == 200

    saved = client.post("/api/convert", files={"file": ("house.d2c.json", client.get(url + "/scene.d2c.json").content)}).json()
    assert "no picture" in saved["agent_blocked"]
    assert client.post(f"/api/jobs/{saved['id']}/agent").status_code == 400
