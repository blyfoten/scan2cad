"""Drawings are saved by themselves and open again after the web app has been restarted."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from scan2cad.cad.web import app as web
from scan2cad.cad.web import saved
from test_hand_edits import App, reading, shape, traced  # noqa: F401 (fixtures)


@pytest.fixture(autouse=True)
def own_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("SCAN2CAD_DATA", str(tmp_path / "drawings"))


@pytest.fixture
def app(reading):  # noqa: F811
    return App(deepcopy(reading))


def jid(app):
    return app.url.rsplit("/", 1)[1]


def restart(app):
    """Everything in memory is gone. Returns the drawing opened again."""
    web.JOBS.clear()
    r = app.client.post(f"/api/drawings/{jid(app)}/open")
    assert r.status_code == 200, r.text
    app.job = web.JOBS[jid(app)]
    return r.json()


def names(app):
    return [d["name"] for d in app.client.get("/api/drawings").json()["drawings"]]


def close(a, b):
    return a.keys() == b.keys() and all(a[k] == pytest.approx(b[k], abs=0.01) for k in a)


def test_edits_survive_a_restart(app):
    wall = next(w for w in app.res.plan.walls if not w.exterior)
    first = shape(app.res)
    before = app.edit(op="move_wall", id=wall.id, delta_mm=200)
    moved, picture = shape(app.res), app.res.page.gray
    assert not close(moved, first)
    after = restart(app)
    assert close(shape(app.res), moved)
    assert np.array_equal(app.res.page.gray, picture)
    for key in ("name", "filename", "rooms", "scale", "warnings", "pages", "agent_blocked"):
        assert after[key] == before[key], key
    assert after["datum"]["remaining_dof"] == 0 and not after["can_undo"] and after["save_error"] is None
    # It is a plan like any other: it can be edited, undone, and downloaded, and that is saved too.
    app.edit(op="remove_openings", ids=[app.res.plan.openings[0].id])
    fewer = len(app.res.plan.openings)
    restart(app)
    assert len(app.res.plan.openings) == fewer
    assert app.client.get(f"{app.url}/drawing.dxf").status_code == 200


def test_undo_and_dimensions_are_saved(app):
    dim = next(c for c in web.summary(jid(app), app.job)["datum"]["constraints"] if c["values_mm"] == [10000])
    first = shape(app.res)
    r = app.client.post(f"{app.url}/datum/edit", json={"op": "set_constraint_value", "id": dim["id"], "value": "10.5 m"})
    assert r.status_code == 200
    wider = shape(app.res)
    restart(app)
    assert close(shape(app.res), wider) and not close(wider, first)
    app.client.post(f"{app.url}/datum/edit", json={"op": "set_constraint_value", "id": dim["id"], "value": "11 m"})
    app.step("undo")
    restart(app)
    assert close(shape(app.res), wider)


def test_the_scale_can_go_back_after_a_restart(app):
    k = app.res.scale.sx
    app.client.post(f"{app.url}/calibrate", json={"p1": [0, 0], "p2": [1000, 0], "mm": 500 * k})
    assert restart(app)["scale"]["sx"] == pytest.approx(k / 2)
    app.client.post(f"{app.url}/reset-scale")
    assert restart(app)["scale"]["sx"] == pytest.approx(k)


def test_a_traced_drawing_is_saved_without_being_changed(traced):  # noqa: F811
    assert traced.job.prep is not None and not traced.res.direct and traced.job.save_error is None
    walls = shape(traced.res)
    out = restart(traced)
    assert not out["traced"] and out["datum"]["direct"] and close(shape(traced.res), walls)


def test_a_page_left_open_goes_on_after_a_restart(app):
    web.JOBS.clear()
    assert app.client.get(app.url).status_code == 200
    assert app.client.get(f"{app.url}/image.png").status_code == 200


def test_list_rename_copy_and_delete(app):
    c, url = app.client, f"/api/drawings/{jid(app)}"
    assert names(app) == ["house"]
    assert c.post(f"{url}/rename", json={"name": "  "}).status_code == 400
    assert c.post(f"{url}/rename", json={"name": ' Hus "Ek" / 雪 '}).json()["name"] == 'Hus "Ek" / 雪'
    head = c.get(f"{app.url}/scene.d2c.json").headers["content-disposition"]
    assert "%E9%9B%AA.d2c.json" in head and "/" not in head
    copy = c.post(f"{url}/copy", json={"name": "Attempt 2.1"}).json()
    assert copy["id"] != jid(app) and names(app)[0] == "Attempt 2.1"
    # An edit of the copy leaves the first one alone.
    walls = shape(app.res)
    c.post(f"/api/jobs/{copy['id']}/edit", json={"actions": [{"op": "remove_openings", "ids": [copy["items"]["openings"][0]["id"]]}]})
    n = len(app.res.plan.openings)
    restart(app)
    assert close(shape(app.res), walls) and len(app.res.plan.openings) == n
    assert names(app)[0] == 'Hus "Ek" / 雪'  # opened last
    assert c.get(f"{url}/thumb.png").content[:4] == b"\x89PNG"
    assert c.delete(url).status_code == 200
    assert names(app) == ["Attempt 2.1"] and c.get(app.url).status_code == 404 and c.delete(url).status_code == 404
    web._save(jid(app), app.job)  # a save that comes too late
    assert names(app) == ["Attempt 2.1"]


def test_only_drawings_can_be_reached(app, tmp_path):
    for bad in ("..", "%2e%2e", "0" * 11, "x" * 12):
        assert app.client.get(f"/api/drawings/{bad}/thumb.png").status_code == 404
        assert app.client.delete(f"/api/drawings/{bad}").status_code in (404, 405)
    assert names(app) == ["house"]


def test_a_damaged_drawing_does_not_hide_the_others(app):
    other = App(deepcopy(app.res))
    (saved.folder(jid(other)) / "meta.json").write_text("{")
    assert names(app) == ["house"]
    (saved.folder(jid(app)) / "plan.d2c.json").write_text("{")
    web.JOBS.clear()
    assert app.client.get(app.url).status_code == 422


def test_work_goes_on_when_the_disk_does_not(app, monkeypatch):
    def full(*_):
        raise OSError("No space left on device")
    monkeypatch.setattr(saved, "_put", full)
    out = app.edit(op="remove_openings", ids=[app.res.plan.openings[0].id])
    assert "No space left" in out["save_error"]
    monkeypatch.undo()


def test_many_open_drawings_close_the_oldest_but_not_one_an_agent_works_on(app, monkeypatch):
    monkeypatch.setattr(web, "MAX_JOBS", 2)
    app.job.agent = {"running": True, "events": [], "version": 0}
    others = [App(deepcopy(app.res)) for _ in range(3)]
    assert list(web.JOBS) == [jid(app), jid(others[-1])]
    assert app.client.delete(f"/api/drawings/{jid(app)}").status_code == 409
    assert others[0].client.get(others[0].url).status_code == 200


@pytest.mark.parametrize("kept", ["exterior", "none"])
def test_plans_without_inner_walls_or_any_walls_are_saved(app, kept):
    gone = [w.id for w in app.res.plan.walls if kept == "none" or not w.exterior]
    out = app.edit(op="remove_walls", ids=gone)
    assert out["save_error"] is None and len(out["walls_meta"]) == (0 if kept == "none" else 4)
    assert len(restart(app)["walls_meta"]) == len(out["walls_meta"])


def test_a_picture_for_the_list_that_fails_does_not_stop_saving(app, monkeypatch):
    def broken(*_):
        raise ValueError
    monkeypatch.setattr(saved, "thumbnail", broken)
    n = len(app.res.plan.openings)
    assert app.edit(op="remove_openings", ids=[app.res.plan.openings[0].id])["save_error"] is None
    restart(app)
    assert len(app.res.plan.openings) == n - 1
