"""A plan that is fully constrained, and what happens when one of its dimensions is changed."""

from __future__ import annotations

from copy import deepcopy

import pytest

from scan2cad.cad.agent import apply_edits, list_items
from scan2cad.cad.constrain import _at, constrain, release, set_dimension
from scan2cad.cad.constrain_parts import KINDS
from scan2cad.cad.datum import DatumModel
from scan2cad.cad.plan_edit import EditError
from scan2cad.reading.to_cad import to_result
from test_plan_edits import places, size
from test_reading import reading_with_swing


@pytest.fixture(scope="module")
def reading():
    return to_result(reading_with_swing())


@pytest.fixture
def res(reading):
    return deepcopy(reading)


def printed(dm, mm):
    return next(c for c in dm.constraints.values() if not c.construction and c.values_mm == [pytest.approx(mm)])


def exactly_constrained(dm):
    s = dm.solve_cache
    return (s.remaining_dof, s.conflicts) == (0, []) and s.rank_hard == s.total_vars == (
        sum(c.priority == "hard" and c.kind not in KINDS for c in dm.constraints.values()) + sum(x.pinned for x in dm.axes.values()))


def test_a_reading_has_exactly_the_constraints_it_needs(res):
    assert exactly_constrained(res.datum)
    before = [(w.id, w.a, w.b, w.thickness) for w in res.plan.walls]
    constrain(res.datum)
    assert [(w.id, w.a, w.b, w.thickness) for w in res.datum.compile_to_plan().walls] == before


def test_every_dimension_can_be_changed_and_the_plan_follows(res):
    thick = {w.id: w.thickness for w in res.plan.walls}
    for cid, c in res.datum.constraints.items():
        if c.kind != "distance":
            continue
        for fixed in ("start", "end"):
            dm = deepcopy(res.datum)
            set_dimension(dm, cid, c.values_mm[0] + 400, fixed)
            a, b = (_at(dm, s) for s in dm.constraints[cid].stops)
            plan = dm.compile_to_plan()
            assert b - a == pytest.approx(c.values_mm[0] + 400, abs=0.01)
            assert exactly_constrained(dm)
            assert {w.id: w.thickness for w in plan.walls} == pytest.approx(thick, abs=0.2)
            assert sorted(r.name for r in plan.rooms) == sorted(r.name for r in res.plan.rooms)


def test_a_total_that_follows_decides_when_it_is_changed(res):
    dm = res.datum
    total = printed(dm, 10000)
    left, right = total.stops
    middle = next(w for w in res.plan.walls if not w.exterior)
    x = dm.wall_face_mm(middle.id)
    dm.constraints["C900"] = part = deepcopy(total)
    part.id, part.stops, part.values_mm = "C900", [left, type(left)("wall_face", middle.id, "center")], [x - _at(dm, left)]
    dm.constraints["C901"] = rest = deepcopy(total)
    rest.id, rest.stops, rest.values_mm = "C901", [type(left)("wall_face", middle.id, "center"), right], [_at(dm, right) - x]
    constrain(dm)
    assert dm.constraints[total.id].derived and exactly_constrained(dm)
    note = set_dimension(dm, total.id, 10600)
    assert "C901" in note and dm.constraints["C901"].derived  # left stays, so the right part grew
    assert dm.constraints["C900"].values_mm == part.values_mm and dm.wall_face_mm(middle.id) == pytest.approx(x)
    set_dimension(dm, "C901", dm.constraints["C901"].values_mm[0] + 100)
    assert dm.constraints[total.id].derived and dm.constraints[total.id].values_mm == [pytest.approx(10700)]


def test_either_side_can_stay_in_place(res):
    total = printed(res.datum, 10000)
    for fixed, still in (("start", 0), ("end", 1)):
        dm = deepcopy(res.datum)
        before = [_at(dm, s) for s in total.stops]
        set_dimension(dm, total.id, 10500, fixed)
        assert _at(dm, total.stops[still]) == pytest.approx(before[still])


def test_a_change_that_can_not_be_followed_changes_nothing(res):
    before = res.datum.to_dict()
    with pytest.raises(EditError):
        set_dimension(res.datum, printed(res.datum, 10000).id, 1500)
    assert res.datum.to_dict() == before


def test_it_survives_saving_and_edits_of_walls(res):
    again = DatumModel.from_dict(res.datum.to_dict())
    assert again.constraints == res.datum.constraints and exactly_constrained(res.datum)
    wall = next(w for w in res.plan.walls if not w.exterior)
    apply_edits(res, [{"op": "move_wall", "id": wall.id, "delta_mm": 250}])
    assert exactly_constrained(res.datum)
    apply_edits(res, [{"op": "remove_walls", "ids": [wall.id]}])
    assert exactly_constrained(res.datum) and wall.id not in str(res.datum.constraints)


def test_the_agent_sees_only_what_is_printed_and_which_dimension_is_wrong(res):
    assert "K_" not in list_items(res, "constraints")
    total = printed(res.datum, 10000)
    wall = {s.target_id for s in total.stops}
    a, b = sorted(wall)
    note, = apply_edits(res, [{"op": "add_constraint", "kind": "distance", "wall_a": a, "face_a": "outer", "wall_b": b, "face_b": "outer", "mm": 10300}])
    assert total.id in note and "only checks" in note
    old = res.datum.constraints[total.id]
    assert old.priority == "reference" and not old.derived and old.values_mm == [10000]
    assert size(res)[0] == pytest.approx(10300, abs=0.5) and exactly_constrained(res.datum)


def test_a_dimension_the_user_adds_decides(res):
    total = printed(res.datum, 10000)
    a, b = (s.target_id for s in total.stops)
    note, = apply_edits(res, [{"op": "add_constraint", "kind": "distance", "wall_a": a, "face_a": "outer", "wall_b": b, "face_b": "outer", "mm": 10300}], by="user")
    assert "NOT done" not in note and res.datum.constraints[total.id].values_mm == [pytest.approx(10300)]
    assert size(res)[0] == pytest.approx(10300, abs=0.5) and exactly_constrained(res.datum)


def test_doors_keep_their_distance_to_the_nearest_wall(res):
    dm = res.datum
    right = _at(dm, printed(dm, 10000).stops[1])
    before = places(res)
    apply_edits(res, [{"op": "modify_constraint", "id": printed(dm, 10000).id, "values_mm": [10500]}], by="user")
    for oid, (x, y) in places(res).items():
        assert (x - before[oid][0], y - before[oid][1]) in ((pytest.approx(0, abs=1), pytest.approx(0, abs=1)),
                                                            (pytest.approx(500, abs=1), pytest.approx(0, abs=1)))
        if abs(before[oid][0] - right) < 300:
            assert x - before[oid][0] == pytest.approx(500, abs=1)


def test_the_web_app_shows_and_changes_dimensions(res):
    from fastapi.testclient import TestClient

    from scan2cad.cad.web import app as web

    jid = "constrained"
    web.JOBS[jid] = web.Job("x.pdf", None, web.Options(), res)
    client = TestClient(web.app)
    cid = printed(res.datum, 10000).id
    out = client.post(f"/api/jobs/{jid}/datum/edit", json={"op": "set_constraint_value", "id": cid, "value": "10.4 m"}).json()
    assert out["datum"]["remaining_dof"] == 0 and size(res)[0] == pytest.approx(10400, abs=0.5)
    assert {"level", "plumb", "on_edge", "fixed", "distance"} <= {m["kind"] for m in out["datum"]["marks"]}
    bad = client.post(f"/api/jobs/{jid}/datum/edit", json={"op": "set_constraint_value", "id": cid, "value": "900"})
    assert bad.status_code == 400 and len(web.JOBS[jid].history) == 1
    client.post(f"/api/jobs/{jid}/undo")
    assert size(web.JOBS[jid].result)[0] == pytest.approx(10000, abs=0.5)
    outer = next(t.id for t in web.JOBS[jid].result.datum.thickness_classes.values() if t.role == "exterior")
    out = client.post(f"/api/jobs/{jid}/datum/edit", json={"op": "set_thickness_class", "id": outer, "value": 400}).json()
    assert size(web.JOBS[jid].result)[0] == pytest.approx(10000, abs=0.5) and out["datum"]["remaining_dof"] == 0


def test_a_locked_thickness_in_an_older_plan_can_be_changed(res):
    dm = res.datum
    tid = next(iter(dm.thickness_classes))
    release(dm)
    dm.thickness_classes[tid].locked = True
    constrain(dm)
    assert exactly_constrained(dm)
    set_dimension(dm, f"K_{tid}", 250)
    assert dm.thickness_classes[tid].thickness_mm == pytest.approx(250) and exactly_constrained(dm)
