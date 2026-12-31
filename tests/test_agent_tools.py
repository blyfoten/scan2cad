"""Edit tools the agent relies on (regressions from its own bug reports)."""

from __future__ import annotations

import math

import pytest
from shapely.geometry import LineString

from bench.synth import make_case
from scan2cad.cad.agent import Session, apply_edit, recompute_rooms, run_tool
from scan2cad.cad.convert import Options, prepare


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    d = tmp_path_factory.mktemp("case")
    make_case(d, seed=1003, level="clean")
    data = (d / "image.png").read_bytes()
    s = Session(prepare(data, "image.png", Options(use_ai=False)))
    s.run()
    return s


def _longest_ext(res):
    return max((w for w in res.plan.walls if w.exterior), key=lambda w: w.length)


def test_ids_are_never_reused(session):
    res = session.run()
    plan = res.plan
    victim = plan.walls[0].id
    apply_edit(res, {"op": "remove_walls", "ids": [victim]})
    for _ in range(3):
        apply_edit(res, {"op": "add_wall", "x0": 100, "y0": 100, "x1": 300, "y1": 100, "thickness_mm": 95})
    ids = [w.id for w in plan.walls]
    assert len(ids) == len(set(ids))


def test_remove_region_cuts_only_inside(session):
    res = session.run()
    wall = _longest_ext(res)
    a, b = res.to_px(*wall.a), res.to_px(*wall.b)
    mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
    before = wall.length
    apply_edit(res, {"op": "remove_walls", "region": [mx - 20, my - 20, mx + 20, my + 20]})
    line = LineString([wall.a, wall.b])
    from shapely.geometry import Point

    rest = [w for w in res.plan.walls if w.exterior and line.distance(Point(w.a)) < 1 and line.distance(Point(w.b)) < 1]
    assert len(rest) == 2  # the parts on both sides of the cut stay
    assert before * 0.8 < sum(w.length for w in rest) < before


def test_opening_lands_on_the_wall_it_names(session):
    res = session.run()
    wall = _longest_ext(res)
    x, y = res.to_px(*wall.point_at(wall.length / 2))
    msg = apply_edit(res, {"op": "add_opening", "kind": "window", "x": x, "y": y, "width_mm": 1000})
    assert f"on wall {wall.id}" in msg
    o = res.plan.openings[-1]
    cx, cy = res.to_px(*o.center(res.plan.wall(o.wall)))
    assert abs(cx - x) < 2 and abs(cy - y) < 2


def test_opening_far_from_walls_is_rejected(session):
    res = session.run()
    assert "no wall" in apply_edit(res, {"op": "add_opening", "kind": "door", "x": 5, "y": 5, "width_mm": 900})


def test_room_names_survive_recompute(session):
    res = session.run()
    room = max(res.plan.rooms, key=lambda r: __import__("shapely").geometry.Polygon(r.polygon).area)
    from shapely.geometry import Polygon

    c = Polygon(room.polygon).representative_point()
    x, y = res.to_px(c.x, c.y)
    apply_edit(res, {"op": "rename_room", "x": x, "y": y, "name": "Testrum"})
    recompute_rooms(res)
    assert any(r.name == "TESTRUM" for r in res.plan.rooms)


def test_list_items_shows_ids(session):
    session.run()
    out = run_tool(session, "list_items", {"kind": "walls"})[0]["text"]
    assert "exterior" in out and out.split(":")[0].split()[0].isdigit()


def test_neon_default_and_dev_team_tool_feedback(session, tmp_path):
    import inspect
    from scan2cad.cad.feedback import FeedbackLog, latest_feedback
    from scan2cad.cad.web import app as webapp

    # Default agent backend on the API endpoint is Gemini 4 Neon (agy-neon).
    sig = inspect.signature(webapp.start_agent)
    assert sig.parameters["backend"].default == "agy-neon"
    st = webapp.status()
    if st["agy"]["available"]:
        assert st["default_backend"] == "agy-neon"

    # Reporting a tool/API issue + calling finish writes dev_feedback.md and REPORT.md.
    session.feedback = FeedbackLog("sample.pdf", "agy:gemini-4-neon-high", root=tmp_path)
    session.run()
    run_tool(session, "report_issue", {
        "category": "tools",
        "severity": "major",
        "problem": "No batch wall-thickness update op in edit_plan",
        "expected": "A set_wall_thickness action to update printed thicknesses cleanly",
        "suggestion": "Add edit_plan op='set_wall_thickness' taking {ids, thickness_mm}",
    })
    run_tool(session, "finish", {
        "quality": "good",
        "summary": "All walls and doors verified.",
        "tool_feedback": "Suggest adding set_wall_thickness and merge_walls actions to edit_plan.",
    })
    assert len(session.issues) == 1
    assert session.issues[0]["category"] == "tools"
    assert (session.feedback.dir / "dev_feedback.md").exists()
    assert (tmp_path / "REPORT.md").exists()
    md_text = (session.feedback.dir / "dev_feedback.md").read_text(encoding="utf-8")
    assert "No batch wall-thickness update op" in md_text
    assert "merge_walls" in md_text

    runs = latest_feedback(root=tmp_path)
    assert len(runs) == 1
    assert runs[0]["backend"] == "agy:gemini-4-neon-high"
    assert "merge_walls" in (runs[0]["tool_feedback"] or "")
    assert runs[0]["issues"][0]["category"] == "tools"


def test_neon_self_improvement_upgrades():
    """Regression suite covering every major tool & pipeline issue reported by Neon on villa-sandstrom."""
    from shapely.geometry import Polygon
    from scan2cad.cad.agent import apply_edit, checks, draw_plan, list_items
    from scan2cad.cad.convert import Result, room_spelling
    from scan2cad.cad.plan import Plan
    from scan2cad.cad.raster import Page, Word
    from scan2cad.cad.scale import Scale
    from scan2cad.cad.scene import Scene
    from scan2cad.cad.walls import WallResult
    import numpy as np

    assert room_spelling("BADRUM") == "BADRUM"

    # Build a U-shaped exterior house with an open north courtyard (x=3000..6000, y=5000..6000)
    # and a stale raster fallback_footprint that wrongly bridges across the courtyard!
    sc = Scene(sx=20.0, sy=20.0, page_height_px=500)
    sc.add_wall((0.0, 0.0), (9000.0, 0.0), 300.0, exterior=True, add_anchor=False)
    sc.add_wall((0.0, 0.0), (0.0, 6000.0), 300.0, exterior=True, add_anchor=False)
    sc.add_wall((0.0, 6000.0), (3000.0, 6000.0), 300.0, exterior=True, add_anchor=False)
    sc.add_wall((3000.0, 6000.0), (3000.0, 4500.0), 300.0, exterior=True, add_anchor=False)
    sc.add_wall((3000.0, 4500.0), (6000.0, 4500.0), 300.0, exterior=True, add_anchor=False)
    sc.add_wall((6000.0, 4500.0), (6000.0, 6000.0), 300.0, exterior=True, add_anchor=False)
    sc.add_wall((6000.0, 6000.0), (9000.0, 6000.0), 300.0, exterior=True, add_anchor=False)
    sc.add_wall((9000.0, 6000.0), (9000.0, 0.0), 300.0, exterior=True, add_anchor=False)
    # Add a false interior stub splitting the bottom wall into two segments, then remove it!
    stub = sc.add_wall((4500.0, 0.0), (4500.0, 1200.0), 100.0, exterior=False, add_anchor=False)
    assert len([w for w in sc.walls.values() if sc.wall_axis(w.id) == "h" and abs(sc.wall_pts(w.id)[0][1]) < 1]) == 2
    assert sc.remove_wall(stub.id)
    # Auto-coalescing degree-2 collinear walls merges the bottom wall back into one 9000 mm wall!
    bot_walls = [w for w in sc.walls.values() if sc.wall_axis(w.id) == "h" and abs(sc.wall_pts(w.id)[0][1]) < 1]
    assert len(bot_walls) == 1
    assert abs(sc.wall_length(bot_walls[0].id) - 9000.0) < 1.0

    # Place an opening right across where the old split vertex was, then modify it in place to garage_door!
    op = sc.add_opening(bot_walls[0].id, "window", pt_mm=(4500.0, 0.0), width_spec="30/21")
    assert op.width_mm == 3000.0
    sc.modify_opening(op.id, kind="garage_door")
    assert sc.openings[op.id].kind == "garage_door"

    # modify_wall changes thickness in place without dropping the hosted garage_door!
    sc.modify_wall(bot_walls[0].id, thickness_mm=370.0)
    assert sc.walls[bot_walls[0].id].thickness == 370.0
    assert op.id in sc.openings

    # Stale raster fallback_footprint bridging across the north courtyard must NOT create a phantom outdoor room once edited!
    stale_fp = Polygon([(0, 0), (9000, 0), (9000, 6000), (0, 6000)])
    sc.edited = True
    holes = sc.derive_room_polygons(fallback_footprint=stale_fp)
    assert len(holes) == 1  # only the interior house room, NO phantom north courtyard room!

    # Test move_wall with page-pixel delta_px (Y-down!) slides T-junction cleanly without kinking host wall.
    part = sc.add_wall((0.0, 3000.0), (9000.0, 3000.0), 120.0, exterior=False, add_anchor=False)
    gray = np.full((500, 500), 255, dtype=np.uint8)
    page = Page(gray=gray, ink=np.zeros_like(gray), dpi=150.0, paper_mm=None, source="image")
    wr = WallResult([], np.zeros_like(gray), np.zeros_like(gray), 2.0, 10.0, "test", np.zeros_like(gray))
    words = [
        Word("KÖK", (90.0, 255.0, 110.0, 265.0)),   # top room (x=2000, y=4800 mm)
        Word("RUM", (90.0, 395.0, 110.0, 405.0)),   # bottom room (x=2000, y=2000 mm)
        Word("24,0", (90.0, 415.0, 110.0, 425.0)),
    ]
    res = Result(sc.to_plan(words=words), page, Scale(20.0, 20.0, "user", 1.0), words, wr, [], scene=sc)
    y_px_before = sc.to_px(*sc.wall_pts(part.id)[0])[1]
    apply_edit(res, {"op": "move_wall", "id": part.id, "delta_px": 10.0})
    y_px_after = sc.to_px(*sc.wall_pts(part.id)[0])[1]
    assert abs((y_px_after - y_px_before) - 10.0) < 1.0  # +delta_px moved DOWN in page space!
    # Vertical east exterior wall stays strictly vertical (no diagonal kink)!
    for w in sc.walls.values():
        a, b = sc.wall_pts(w.id)
        if abs(a[0] - 9000.0) < 50.0 and abs(b[0] - 9000.0) < 50.0:
            assert abs(a[0] - b[0]) < 1.0

    # Test freestanding place_fixture centers at (x,y), does NOT hijack onto wall, returns bbox, and renders on overlay.
    msg = apply_edit(res, {
        "op": "place_fixture", "kind": "counter", "x": 200, "y": 250,
        "length_mm": 2000, "depth_mm": 600, "angle_deg": 90, "label": "ISLAND",
    })
    assert "freestanding" in msg and "bbox=" in msg
    flist = list_items(res, "fixtures")
    assert "ISLAND" in flist and "bbox=" in flist
    img = np.full((500, 500, 3), 255, dtype=np.uint8)
    draw_plan(img, res, 0, 0, 1.0, {"wall_ext", "wall_int", "fixture", "ids"})
    assert (img < 255).any()

    # Explicit 'RUM' label on the drawing must NOT trigger "has no name".
    chk = checks(res)
    assert not any("has no name" in p for p in chk["problems"])


def test_door_hinge_point_and_flush_thickness_step():
    """Verify hinge_x/hinge_y controls door hinge side and flush aligns stepped wall outer faces."""
    from scan2cad.cad.agent import apply_edit, list_items
    from scan2cad.cad.convert import Result
    from scan2cad.cad.raster import Page
    from scan2cad.cad.scale import Scale
    from scan2cad.cad.scene import Scene
    from scan2cad.cad.walls import WallResult
    import numpy as np

    sc = Scene(sx=10.0, sy=10.0, page_height_px=1000)
    w_top = sc.add_wall((1000.0, 8000.0), (5000.0, 8000.0), 300.0, exterior=True, add_anchor=False)
    # Two vertical exterior walls stepping in thickness (370 mm -> 300 mm) sharing a junction at y=5000.
    w_house = sc.add_wall((5000.0, 8000.0), (5000.0, 5000.0), 370.0, exterior=True, outer_sign=1, add_anchor=False)
    w_gar = sc.add_wall((5000.0, 5000.0), (5000.0, 2000.0), 300.0, exterior=True, outer_sign=1, add_anchor=False)

    gray = np.full((1000, 1000), 255, dtype=np.uint8)
    page = Page(gray=gray, ink=np.zeros_like(gray), dpi=150.0, paper_mm=None, source="image")
    wr = WallResult([], np.zeros_like(gray), np.zeros_like(gray), 2.0, 10.0, "test", np.zeros_like(gray))
    res = Result(sc.to_plan(), page, Scale(10.0, 10.0, "user", 1.0), [], wr, [], scene=sc)

    # Place door at x=300 px (3000 mm), y=200 px (8000 mm) with hinge on the RIGHT jamb (hinge_x=340).
    msg = apply_edit(res, {
        "op": "add_opening", "kind": "door", "wall_id": w_top.id,
        "x": 300, "y": 200, "module": "ID-9M", "hinge_x": 340, "hinge_y": 200, "swing_x": 300, "swing_y": 260,
    })
    assert "hinge at page px" in msg
    op = next(iter(sc.openings.values()))
    assert op.hinge_at_start is False  # right jamb (end of w_top)
    assert "hinge (" in list_items(res, "openings")

    # Flip hinge to LEFT jamb via modify_opening(hinge_x=260).
    apply_edit(res, {"op": "modify_opening", "id": op.id, "hinge_x": 260, "hinge_y": 200})
    assert sc.openings[op.id].hinge_at_start is True

    # Align garage 300 mm wall's max (east outer) face flush with house 370 mm wall's max face!
    apply_edit(res, {"op": "add_constraint", "kind": "flush", "wall_a": w_house.id, "wall_b": w_gar.id, "face": "max"})
    house_max = sc.wall_face_coord(w_house.id, "max", "x")
    gar_max = sc.wall_face_coord(w_gar.id, "max", "x")
    assert abs(house_max - gar_max) < 1.5





def test_scene_and_plan_use_the_same_ids(session):
    res = session.run()
    assert any(c.priority == "hard" for c in res.datum.constraints.values())  # the plan follows printed dimensions
    same = [w for w in res.plan.walls if w.id in res.scene.walls]
    assert len(same) >= 0.8 * len(res.plan.walls)  # the scene cuts a wall where another meets it: those have ids of their own
    for w in same:
        a, b = res.scene.wall_pts(w.id)
        assert min(math.dist(a, w.a) + math.dist(b, w.b), math.dist(a, w.b) + math.dist(b, w.a)) < 100
    for o in res.plan.openings:
        if o.id in res.scene.openings:
            assert res.scene.openings[o.id].kind == o.kind
