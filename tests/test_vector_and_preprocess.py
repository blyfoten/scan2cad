"""Tests for direct vector-PDF extraction, photo auto-orientation/dewarping, scale bar reader, and web edit/undo."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest

from scan2cad.cad.convert import Options, analyze
from scan2cad.cad.preprocess import auto_orient, dewarp_sheet
from scan2cad.cad.raster import Word
from scan2cad.cad.scale import from_scale_bar


def _make_cad_vector_pdf(printed_width: int | None = None) -> bytes:
    """Create a realistic CAD-exported A3 vector PDF at 1:100 with:
    - double-line exterior walls (350 mm), including a 45-deg angled chamfer corner;
    - thin interior wall (95 mm) with a cubic Bezier door arc (910 mm);
    - an exterior window (1200 mm) with parallel glass strokes;
    - dashed furniture rectangles (must NOT become walls);
    - room names and 'SKALA 1:100';
    - with printed_width, a dimension line over the whole 10 000 mm width that says printed_width.
    """
    # A3 landscape: 420 x 297 mm = 1190.55 x 841.89 pt
    doc = pymupdf.open()
    page = doc.new_page(width=420 * 72 / 25.4, height=297 * 72 / 25.4)
    # 1:100 -> 100 mm real = 1 mm paper = 72/25.4 pt
    pt_per_mm = (72.0 / 25.4) / 100.0
    ox, oy = 100.0, 120.0  # origin offset in pt

    def P(x_mm: float, y_mm: float) -> pymupdf.Point:
        return pymupdf.Point(ox + x_mm * pt_per_mm, oy + y_mm * pt_per_mm)

    sh = page.new_shape()
    # Building outer perimeter: 10000 x 6000 mm, with a 45-deg chamfer at bottom-right (8500,6000)->(10000,4500)
    t_ext = 350.0
    outer = [(0, 0), (10000, 0), (10000, 4500), (8500, 6000), (0, 6000), (0, 0)]
    # Inset inner polygon by 350 mm
    d45 = t_ext * (math.sqrt(2) - 1)
    inner = [
        (t_ext, t_ext),
        (10000 - t_ext, t_ext),
        (10000 - t_ext, 4500 - d45),
        (8500 - d45, 6000 - t_ext),
        (t_ext, 6000 - t_ext),
        (t_ext, t_ext),
    ]
    for ring in (outer, inner):
        for a, b in zip(ring[:-1], ring[1:]):
            sh.draw_line(P(*a), P(*b))
    sh.finish(color=(0, 0, 0), width=0.7)

    # Interior vertical partition at x = 4500 (thickness 95 mm), with a 910 mm door gap at y = 2500..3410
    x_l, x_r = 4500 - 47.5, 4500 + 47.5
    for y0, y1 in ((t_ext, 2500.0), (3410.0, 6000 - t_ext)):
        sh.draw_line(P(x_l, y0), P(x_l, y1))
        sh.draw_line(P(x_r, y0), P(x_r, y1))
        sh.draw_line(P(x_l, y0), P(x_r, y0))
        sh.draw_line(P(x_l, y1), P(x_r, y1))
    sh.finish(color=(0, 0, 0), width=0.5)

    # Door symbol at x = x_r, hinge at (x_r, 2500), radius 910 mm, leaf going +x, arc to (x_r, 3410)
    r = 910.0
    k_bez = 0.55228475 * r  # exact cubic Bezier quarter-circle constant
    sh.draw_line(P(x_r, 2500), P(x_r + r, 2500))  # straight leaf
    sh.draw_bezier(
        P(x_r + r, 2500),
        P(x_r + r, 2500 + k_bez),
        P(x_r + k_bez, 2500 + r),
        P(x_r, 2500 + r),
    )
    sh.finish(color=(0, 0, 0), width=0.25)

    # Window along top exterior wall (y = 0..350), x = 1500..2700 (1200 mm), two thin glass lines
    sh.draw_line(P(1500, 140), P(2700, 140))
    sh.draw_line(P(1500, 210), P(2700, 210))
    sh.finish(color=(0, 0, 0), width=0.25)

    # Dashed furniture rectangle inside ALLRUM (must NOT become walls!)
    sh.draw_rect(pymupdf.Rect(P(6000, 1500), P(7800, 2400)))
    sh.finish(color=(0, 0, 0), width=0.3, dashes="[3 3] 0")
    sh.commit()

    if printed_width is not None:
        sh.draw_line(P(0, -900), P(10000, -900))
        for x in (0, 10000):
            sh.draw_line(P(x, -1100), P(x, -700))
        sh.finish(color=(0, 0, 0), width=0.25)
        sh.commit()
        page.insert_text(P(4700, -1000), str(printed_width), fontsize=8)

    # Room names and scale note
    page.insert_text(P(2000, 3000), "SOVRUM", fontsize=8)
    page.insert_text(P(6800, 3500), "ALLRUM", fontsize=8)
    page.insert_text(P(1000, 7500), "SKALA 1:100", fontsize=10)
    sh.commit()
    return doc.tobytes()


def test_direct_vector_pdf_extracts_angled_walls_bezier_door_and_window():
    pdf_bytes = _make_cad_vector_pdf()
    res = analyze(pdf_bytes, "plan.pdf", Options(use_ai=False))
    assert "direct vector PDF" in res.walls.style
    assert res.scene is not None
    # Exact scale from PDF page size + SKALA 1:100
    assert res.scale.confidence >= 0.85
    # Verify outer bounding box matches 10000 x 6000 mm with razor-sharp L-corners (no t/2 notches!).
    x0, y0, x1, y1 = res.plan.bounds()
    assert abs((x1 - x0) - 10000.0) < 25.0
    assert abs((y1 - y0) - 6000.0) < 25.0
    # Verify the outer L-corners themselves are solid wall (not notched out by t/2 x t/2!).
    solid = res.plan.wall_solid()
    from shapely.geometry import Point
    assert solid.contains(Point(x0 + 20.0, y1 - 20.0)), "top-left exterior corner has a notch!"
    assert solid.contains(Point(x1 - 20.0, y1 - 20.0)), "top-right exterior corner has a notch!"
    assert solid.contains(Point(x0 + 20.0, y0 + 20.0)), "bottom-left exterior corner has a notch!"
    # Verify exact wall thicknesses preserved (350 mm ext, 95 mm int) without coarse bucket drift.
    ext_ts = [w.thickness for w in res.plan.walls if w.exterior]
    int_ts = [w.thickness for w in res.plan.walls if not w.exterior]
    assert all(abs(t - 350.0) <= 5.0 for t in ext_ts)
    assert all(abs(t - 95.0) <= 5.0 for t in int_ts)
    # Verify the 45-degree chamfer exterior wall was preserved (non-axis-aligned wall exists!).
    angled = [
        w for w in res.plan.walls
        if abs(w.b[0] - w.a[0]) > 300 and abs(w.b[1] - w.a[1]) > 300
    ]
    assert len(angled) >= 1, "expected 45-deg angled exterior wall to be preserved directly from PDF vectors"
    # Verify Bezier door and window were detected directly from vectors!
    doors = [o for o in res.plan.openings if o.kind == "door"]
    wins = [o for o in res.plan.openings if o.kind == "window"]
    assert len(doors) >= 1
    assert len(wins) >= 1
    assert abs(doors[0].width - 910.0) <= 20.0
    assert abs(wins[0].width - 1200.0) <= 50.0
    # Verify both rooms were closed and named!
    names = {r.name for r in res.plan.rooms}
    assert "SOVRUM" in names and "ALLRUM" in names


def test_traced_plan_is_drawn_with_the_printed_dimension():
    """The label, the walls and the DXF say 10 003 as printed, not the 10 000 the lines measure."""
    opts = Options(use_ai=False)
    plain = analyze(_make_cad_vector_pdf(), "plan.pdf", opts)
    res = analyze(_make_cad_vector_pdf(printed_width=10003), "plan.pdf", opts)
    assert [c.values_mm for c in res.datum.constraints.values() if c.priority == "hard"] == [[10003.0]]
    widths = [abs(d.points[-1][0] - d.points[0][0]) for d in res.plan.dims]
    assert max(widths) == pytest.approx(10003.0, abs=0.2)
    assert sorted(r.name for r in res.plan.rooms) == sorted(r.name for r in plain.plan.rooms)
    assert len(res.plan.openings) == len(plain.plan.openings)


def test_printed_wall_thickness_overrides_coarse_standard():
    from scan2cad.cad.scene import Scene, apply_printed_wall_thicknesses

    scene = Scene(sx=10.0, sy=10.0, page_height_px=1000)
    # Wall initially snapped to 250 mm (ext) and 195 mm (int), but drawing prints 265 and 183!
    w_ext = scene.add_wall((1000, 5000), (8000, 5000), 250.0, exterior=True)
    w_ext2 = scene.add_wall((1000, 1000), (1000, 5000), 250.0, exterior=True)
    w_int = scene.add_wall((5000, 1000), (5000, 5000), 195.0, exterior=False)
    # Put vertical "265" right on w_ext and horizontal "183" right on w_int.
    px_e, py_e = scene.to_px(3000, 5000)
    px_i, py_i = scene.to_px(5000, 3000)
    words = [
        Word("265", (px_e - 8, py_e - 20, px_e + 8, py_e + 20), vertical=True),
        Word("183", (px_i - 20, py_i - 8, px_i + 20, py_i + 8), vertical=False),
    ]
    n = apply_printed_wall_thicknesses(scene, words)
    assert n >= 3
    assert all(w.thickness == 265.0 for w in scene.walls.values() if w.exterior)
    assert scene.walls[w_int.id].thickness == 183.0


def test_from_scale_bar_reads_meter_ruler():
    # Simulated scale bar at 12.7 mm/px: 0m at x=500, 1m at 579, 2m at 657, 5m at 894, 10m at 1287
    s = 12.7
    x0 = 500.0
    words = [
        Word("0", (x0 - 8, 900, x0 + 8, 922)),
        Word("1", (x0 + 1000 / s - 8, 900, x0 + 1000 / s + 8, 922)),
        Word("2", (x0 + 2000 / s - 8, 900, x0 + 2000 / s + 8, 922)),
        Word("5", (x0 + 5000 / s - 8, 900, x0 + 5000 / s + 8, 922)),
        Word("10", (x0 + 10000 / s - 12, 900, x0 + 10000 / s + 12, 922)),
        Word("METER", (x0 - 5, 935, x0 + 75, 958)),
    ]
    val, notes = from_scale_bar(words)
    assert val is not None
    assert abs(val - 12.7) < 0.15
    assert any("scale bar" in n for n in notes)


def test_auto_orient_fixes_90deg_rotated_sheet():
    # Render a clean synthetic sheet with readable text, then rotate 90 deg CW (portrait phone photo).
    img = np.full((700, 1000), 255, np.uint8)
    for y, txt in ((150, "BYGGHANDLING PLAN 1"), (300, "VARDAGSRUM ALLRUM"), (450, "SOVRUM KONTOR HALL"), (580, "SKALA 1:100")):
        cv2.putText(img, txt, (120, y), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 0, 3)
    # Already upright -> must stay at 0 deg.
    _, deg0 = auto_orient(img)
    assert deg0 == 0
    # Rotated 90 deg CW -> auto_orient must rotate 90 deg CCW back to upright!
    rot_cw = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    fixed, deg = auto_orient(rot_cw)
    assert deg == 90
    assert fixed.shape == img.shape


def test_dewarp_sheet_rectifies_perspective_trapezoid_and_ignores_flat_scan():
    # Flat clean rectangle -> must NOT trigger dewarp.
    flat = np.full((600, 800), 255, np.uint8)
    cv2.rectangle(flat, (40, 40), (760, 560), 0, 3)
    _, did_flat = dewarp_sheet(flat)
    assert did_flat is False

    # Camera photo of bright white sheet on dark desk with ~7 deg perspective trapezoid -> MUST dewarp!
    photo = np.full((700, 900), 40, np.uint8)
    quad = np.array([[90, 50], [820, 80], [860, 640], [45, 610]], dtype=np.int32)
    cv2.fillPoly(photo, [quad], 245)
    rectified, did_warp = dewarp_sheet(photo)
    assert did_warp is True
    assert rectified.shape[0] > 400 and rectified.shape[1] > 600


def test_web_edit_undo_and_residual_endpoints():
    import asyncio
    from scan2cad.cad.convert import prepare, analyze_prepared
    from scan2cad.cad.web import app as webapp

    pdf_bytes = _make_cad_vector_pdf()
    opts = Options(use_ai=False)
    prep = prepare(pdf_bytes, "plan.pdf", opts)
    res = analyze_prepared(prep, opts)
    jid = webapp._store(webapp.Job("plan.pdf", prep, opts, res))

    s0 = webapp.get_job(jid)
    assert s0["can_undo"] is False
    assert s0["residual"] is not None and s0["residual"]["explained_pct"] > 50.0
    n_walls0 = len(s0["walls_meta"])

    # Apply an edit via the web endpoint and verify undo stack grows.
    s1 = asyncio.run(webapp.edit_job(jid, webapp.EditRequest(actions=[
        {"op": "add_wall", "x0": 600, "y0": 600, "x1": 900, "y1": 600, "thickness_mm": 95, "snap_to_ink": False}
    ])))
    assert s1["can_undo"] is True
    assert len(s1["walls_meta"]) >= n_walls0 + 1

    # Undo restores original wall count cleanly.
    s2 = asyncio.run(webapp.undo_job(jid))
    assert s2["can_undo"] is False
    assert len(s2["walls_meta"]) == n_walls0

    # Residual PNG endpoint serves a valid PNG image.
    resp = webapp.residual_image(jid)
    assert resp.body[:8] == b"\x89PNG\r\n\x1a\n"


def test_door_frames_and_inner_leaf_radius():
    import math
    from scan2cad.cad.dxf import door_frames, door_symbol
    from scan2cad.cad.plan import Opening, Wall

    w = Wall("I1", (0.0, 0.0), (3000.0, 0.0), thickness=95.0, exterior=False)
    o = Opening("O1", "door", "I1", offset=1000.0, width=910.0, swing=1, hinge_at_start=True, frame_width=45.0)
    frames = door_frames(w, o)
    assert len(frames) == 2
    assert all(len(f) == 4 for f in frames)
    hinge, leaf, closed = door_symbol(w, o)
    # Rough opening runs 545..1455 mm; 45 mm frames inset hinge to 590 mm and leaf length to 820 mm.
    assert abs(hinge[0] - 590.0) < 1e-6
    assert abs(closed[0] - 1410.0) < 1e-6
    assert abs(math.dist(hinge, leaf) - 820.0) < 1e-6


def test_polygonal_door_arc_adjacent_doors_and_shx_pen_filter():
    import math
    from scan2cad.cad.raster import Page, VectorPath
    from scan2cad.cad.scale import Scale
    from scan2cad.cad.vector_pdf import _auto_wall_pens, _detect_door_arcs, extract_vector_pdf

    # Verify SHX text pen (1.08 pt with 90% tiny strokes) is excluded while 0.72 pt wall pen is kept.
    vpaths = []
    for i in range(10):
        vpaths.append(VectorPath(np.array([[100.0, 100.0 + i * 20], [260.0, 100.0 + i * 20]]), 0.72, True, False, False, False))
    for i in range(50):
        vpaths.append(VectorPath(np.array([[10.0 + i, 10.0], [15.0 + i, 14.0]]), 1.08, True, False, False, False))
    for i in range(5):
        vpaths.append(VectorPath(np.array([[10.0, 50.0 + i * 10], [40.0, 50.0 + i * 10]]), 1.08, True, False, False, False))
    chosen = _auto_wall_pens(vpaths, min_len_px=20.0)
    assert chosen == {0.72}

    # Build a synthetic vector page with a room and TWO adjacent perpendicular doors (polygonal 12-chord arcs).
    gray = np.full((600, 600), 255, dtype=np.uint8)
    vps: list[VectorPath] = []
    def rect_wall(x0, y0, x1, y1):
        pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], dtype=float)
        vps.append(VectorPath(pts, 0.72, stroked=True, filled=True, dashed=False, is_curve=False, closed=True, fill_gray=0.5))

    # Outer 400x400 room (walls 20 px thick = 200 mm at 10 mm/px)
    rect_wall(100, 100, 500, 120)
    rect_wall(100, 480, 500, 500)
    rect_wall(100, 100, 120, 500)
    rect_wall(480, 100, 500, 500)
    # Vertical partition at x=295..305 with a door gap at y=280..370
    rect_wall(295, 120, 305, 280)
    rect_wall(295, 370, 305, 480)
    # Horizontal partition at y=385..395 stopping at x=400 (leaving a wall-end door gap x=305..400!)
    rect_wall(400, 385, 480, 395)

    # Door 1 (vertical wall gap y=280..370, r=80 px polygonalized arc, hinge=(295,285))
    ang1 = np.linspace(math.pi, math.pi / 2, 13)
    arc1 = np.column_stack([295 + 80 * np.cos(ang1), 285 + 80 * np.sin(ang1)])
    vps.append(VectorPath(arc1, 0.36, True, False, False, False))
    vps.append(VectorPath(np.array([[295.0, 285.0], [215.0, 285.0]]), 0.36, True, False, False, False))

    # Door 2 (adjacent perpendicular horizontal wall end at x=400, r=80 px arc, hinge=(312,385))
    ang2 = np.linspace(-math.pi / 2, 0.0, 13)
    arc2 = np.column_stack([312 + 80 * np.cos(ang2), 385 + 80 * np.sin(ang2)])
    vps.append(VectorPath(arc2, 0.36, True, False, False, False))
    vps.append(VectorPath(np.array([[312.0, 385.0], [312.0, 305.0]]), 0.36, True, False, False, False))

    arcs = _detect_door_arcs(vps, min_r_px=50.0, max_r_px=130.0)
    assert len(arcs) == 2

    page = Page(gray=gray, ink=np.zeros_like(gray), dpi=150.0, paper_mm=(420.0, 297.0), source="pdf", vector_paths=vps)
    vr = extract_vector_pdf(page, Scale(10.0, 10.0, "user", 1.0), words=[])
    assert vr is not None
    doors = [o for w in vr.walls for o in w.openings if o.kind == "door"]
    assert len(doors) == 2


def test_exact_1mm_precision_and_swedish_room_abbreviations():
    from scan2cad.cad.convert import room_spelling
    from scan2cad.cad.scene import Scene

    assert room_spelling("KL V") == "KLV"
    assert room_spelling("KPR") == "KPR"

    sc = Scene(sx=5.0, sy=5.0, page_height_px=1000)
    w = sc.add_wall((1000.0, 1000.0), (3782.0, 1000.0), 183.0, exterior=False, add_anchor=False)
    w.thickness_locked = True
    plan = sc.to_plan()
    assert len(plan.walls) == 1
    assert plan.walls[0].thickness == 183.0
    assert plan.walls[0].b == (3782.0, 1000.0)


