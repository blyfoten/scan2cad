"""Unit tests for the parametric scene graph, 2D constraint solver, and explain-away residual diff."""

from __future__ import annotations

import math

import numpy as np
import pytest
from shapely.geometry import Polygon

from bench.synth import make_case
from scan2cad.cad.agent import Session, apply_edit, run_tool
from scan2cad.cad.convert import Options, prepare
from scan2cad.cad.residual import compute_residual, render_residual_image
from scan2cad.cad.scene import ScalePrior, Scene, parse_module_width
from scan2cad.cad.solver import snap_segment_to_ink, solve


def test_parse_module_width_swedish_notation():
    assert parse_module_width("ID-9M", "door") == (910.0, "9M")
    assert parse_module_width("YD-10M", "door") == (1010.0, "10M")
    assert parse_module_width("9", "door") == (910.0, "9M")
    assert parse_module_width("SKJUTGLASPARTI-30M", "sliding_door") == (3000.0, "30M")
    assert parse_module_width("10/15", "window") == (1000.0, "10/15")
    assert parse_module_width("10/13 F", "window") == (1000.0, "10/13")
    assert parse_module_width("30/21", "garage_door") == (3000.0, "30/21")
    assert parse_module_width(1200, "window") == (1200.0, None)


def _rect_scene(W: float = 10000.0, D: float = 6000.0, t: float = 300.0, scale: float = 10.0) -> tuple[Scene, dict[str, str]]:
    """Build a 4-wall rectangular exterior box in a Scene (outer dimensions W x D mm)."""
    s = Scene(sx=scale, sy=scale, page_height_px=1200)
    h = t / 2.0
    x0, y0, x1, y1 = 1000 + h, 1000 + h, 1000 + W - h, 1000 + D - h
    w_s = s.add_wall((x0, y0), (x1, y0), t, exterior=True, outer_sign=-1)
    w_e = s.add_wall((x1, y0), (x1, y1), t, exterior=True, outer_sign=-1)
    w_n = s.add_wall((x1, y1), (x0, y1), t, exterior=True, outer_sign=-1)
    w_w = s.add_wall((x0, y1), (x0, y0), t, exterior=True, outer_sign=-1)
    return s, {"south": w_s.id, "east": w_e.id, "north": w_n.id, "west": w_w.id}


def test_t_junction_splits_host_wall_and_migrates_openings():
    scene, ids = _rect_scene(10000, 6000, 300)
    # Place two windows on the south wall before splitting it at midpoint.
    o_left = scene.add_opening(ids["south"], "window", offset_mm=2000, width_spec="10/15")
    o_right = scene.add_opening(ids["south"], "window", offset_mm=7500, width_spec="12/15")
    assert len(scene.walls) == 4
    # Add an interior vertical wall splitting the rectangle in two -> creates T-junctions on south & north.
    mid_x = 1000 + 5000
    wi = scene.add_wall((mid_x, 1000 + 150), (mid_x, 1000 + 6000 - 150), 95, exterior=False)
    assert len(scene.walls) == 7  # south split (2) + north split (2) + east + west + interior
    # Both openings should still live on valid (distinct) split halves of the south wall.
    assert o_left.wall_id in scene.walls and o_right.wall_id in scene.walls
    assert o_left.wall_id != o_right.wall_id
    # Derived rooms should automatically split into 2 closed rooms!
    plan = scene.to_plan()
    assert len(plan.rooms) == 2
    # Moving the interior wall by +500 mm shifts both its T-junction nodes and resizes both rooms!
    a0 = Polygon(plan.rooms[0].polygon).area / 1e6
    scene.move_wall(wi.id, +500.0)
    plan2 = scene.to_plan()
    assert len(plan2.rooms) == 2
    areas = sorted(Polygon(r.polygon).area / 1e6 for r in plan2.rooms)
    # Clear interior depth is 6000 - 2*300 = 5.4 m; shifting by +0.5 m makes rooms differ by 5.4 * 1.0 = 5.4 m².
    assert abs((areas[1] - areas[0]) - 5.4) < 0.05


def test_solver_enforces_exact_face_dimensions():
    # Start with a slightly off box (10250 x 6180 instead of 10000 x 6000) and enforce exact outer dims.
    scene, ids = _rect_scene(10250, 6180, 300, scale=10.0)
    scene.constraints.append(ScalePrior(10.0, 10.0, weight=5.0, lock=True))
    c_w = scene.add_distance_constraint(ids["west"], "min", ids["east"], "max", 10000.0, axis="x", weight=25.0)
    c_d = scene.add_distance_constraint(ids["south"], "min", ids["north"], "max", 6000.0, axis="y", weight=25.0)
    rep = solve(scene)
    assert rep.converged
    assert abs(rep.distance_errors_mm[c_w.id]) < 2.0
    assert abs(rep.distance_errors_mm[c_d.id]) < 2.0
    plan = scene.to_plan()
    x0, y0, x1, y1 = plan.bounds()
    assert abs((x1 - x0) - 10000.0) < 10.0
    assert abs((y1 - y0) - 6000.0) < 10.0


def test_solver_recovers_scale_from_room_areas_only():
    # True interior room: (10000 - 2*300) x (6000 - 2*300) = 9.4 x 5.4 = 50.76 m² at true scale = 12.0 mm/px.
    # Initialize scene with wrong scale (10.0 mm/px) and low-confidence prior.
    scene, _ = _rect_scene(10000 * (10.0 / 12.0), 6000 * (10.0 / 12.0), 300, scale=10.0)
    scene.constraints.append(ScalePrior(10.0, 10.0, weight=0.05, lock=False))
    scene.add_room_area_constraint((1000 + 4000, 1000 + 2500), 50.76, label="ALLRUM", weight=12.0)
    rep = solve(scene)
    assert rep.converged
    # Scale should move close to 12.0 mm/px and solved room area close to 50.76 m².
    assert abs(rep.new_scale[0] - 12.0) < 0.35
    assert abs(rep.new_scale[1] - 12.0) < 0.35
    plan = scene.to_plan()
    assert abs(Polygon(plan.rooms[0].polygon).area / 1e6 - 50.76) < 0.5


def test_solver_flags_contradictory_dimension():
    scene, ids = _rect_scene(10000, 6000, 300, scale=10.0)
    scene.constraints.append(ScalePrior(10.0, 10.0, weight=20.0, lock=True))
    # Add two conflicting outer-width constraints (10000 vs 13000) -> solver must flag a contradiction.
    scene.add_distance_constraint(ids["west"], "min", ids["east"], "max", 10000.0, axis="x", weight=20.0)
    scene.add_distance_constraint(ids["west"], "min", ids["east"], "max", 13000.0, axis="x", weight=5.0)
    rep = solve(scene)
    assert any(c.kind == "distance" for c in rep.contradictions)


def test_snap_segment_to_ink_aligns_offset_wall():
    ink = np.zeros((200, 300), np.uint8)
    # Draw an outlined horizontal wall at y = 96..104 (center y = 100).
    ink[96, 40:260] = 255
    ink[104, 40:260] = 255
    p0, p1, shift = snap_segment_to_ink((50.0, 107.0), (250.0, 107.0), ink, thickness_px=8.0, search_px=15)
    assert abs(p0[1] - 100.0) <= 1.5
    assert abs(shift - (-7.0)) <= 1.5


def test_agent_semantic_tools_and_residual_view(tmp_path):
    make_case(tmp_path / "case", seed=1003, level="clean")
    data = (tmp_path / "case" / "image.png").read_bytes()
    s = Session(prepare(data, "image.png", Options(use_ai=False)))
    res = s.run()
    assert res.scene is not None
    assert res.solve_report is not None

    # Explain-away residual view returns PNG + caption.
    blocks = run_tool(s, "view_drawing", {"mode": "residual"})
    assert "explain-away residual view" in blocks[0]["text"]
    assert blocks[1]["type"] == "image"

    # Place a sliding door using Swedish module notation.
    ext = max((w for w in res.plan.walls if w.exterior), key=lambda w: w.length)
    mx, my = res.to_px(*ext.point_at(ext.length / 2))
    msg = apply_edit(res, {"op": "add_opening", "kind": "sliding_door", "x": mx, "y": my, "module": "SKJUTGLASPARTI-30M"})
    assert "sliding_door" in msg and "3000 mm" in msg and "[30M]" in msg

    # Place a wardrobe row fixture and verify it appears in list_items and plan lines.
    lines_before = len(res.plan.lines)
    msg_fx = apply_edit(res, {"op": "place_fixture", "kind": "wardrobe_row", "x": mx, "y": my + 20, "count": 4, "label": "G"})
    assert "wardrobe_row" in msg_fx and "count=4" in msg_fx
    assert len(res.plan.lines) > lines_before
    fx_list = run_tool(s, "list_items", {"kind": "fixtures"})[0]["text"]
    assert "wardrobe_row" in fx_list

    # Residual report is clean and high on a well-reconstructed clean synthetic plan.
    rep = compute_residual(res.scene, res, include_masks=False)
    assert rep.explained_ratio > 0.70
    png, cap = render_residual_image(res.scene, res)
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and "green=explained" in cap
