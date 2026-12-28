"""Tests for DatumModel (.d2c.json), lexicographic linear solver, DOF/conflict engine, and witness dim chains."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import Polygon

from bench.synth import make_case
from scan2cad.cad.datum import (
    Axis,
    DatumConstraint,
    DatumModel,
    DatumOpening,
    FaceRef,
    FreeWall,
    PageTransform,
    Provenance,
    RoomRecord,
    WallEnd,
    WallSpan,
    ZoneDivider,
    lift_from_plan,
    migrate,
    parse_length_mm,
)
from scan2cad.cad.datum_solver import calibrate_scale_from_areas, solve_datum
from scan2cad.cad.dim_chains import extract_dim_chain_candidates, promote_candidates
from scan2cad.cad.plan import Plan
from scan2cad.cad.raster import Page, VectorPath, Word


def test_parse_length_mm_metric_and_imperial():
    assert parse_length_mm(4165) == 4165.0
    assert parse_length_mm("4 165 mm") == 4165.0
    assert parse_length_mm("4,165 m") == 4165.0
    assert parse_length_mm("265 cm") == 2650.0
    assert abs(parse_length_mm("12'-6\"") - (150.0 * 25.4)) < 0.01
    assert abs(parse_length_mm("10' 6 1/2\"") - (126.5 * 25.4)) < 0.01
    assert abs(parse_length_mm("36\"") - (36.0 * 25.4)) < 0.01
    assert parse_length_mm("KÖK") is None


def test_roundtrip_lift_save_load_compile_identical_plan(tmp_path):
    """Gate test: lift -> save .d2c.json -> load -> compile must preserve Plan geometry accurately."""
    make_case(tmp_path / "case", seed=1003, level="clean")
    gt = Plan.from_json(tmp_path / "case" / "gt.json")

    model = lift_from_plan(gt, PageTransform(sx=10.0, sy=10.0, page_height_px=1500), source_filename="gt.json")
    d2c_path = model.save(tmp_path / "plan.d2c.json")
    loaded = DatumModel.load(d2c_path)
    assert loaded.schema_version == 1
    assert len(loaded.axes) == len(model.axes)
    assert len(loaded.walls) == len(model.walls)
    assert len(loaded.openings) == len(model.openings)

    compiled = loaded.compile_to_plan(round_mm=1.0)
    assert len(compiled.walls) == len(gt.walls)
    assert len(compiled.openings) == len(gt.openings)
    # Every lifted wall matches its original endpoints & thickness within 1 mm!
    gt_by_id = {w.id: w for w in gt.walls}
    for cw in compiled.walls:
        gw = gt_by_id[cw.id]
        assert abs(cw.thickness - gw.thickness) <= 1.0
        # Endpoints may match directly (same direction).
        d_same = max(math.dist(cw.a, gw.a), math.dist(cw.b, gw.b))
        d_flip = max(math.dist(cw.a, gw.b), math.dist(cw.b, gw.a))
        assert min(d_same, d_flip) <= 1.5

    # Migration guard rejects future unknown schema versions.
    with pytest.raises(ValueError):
        migrate({"schema_version": 999})


def test_lexicographic_linear_solver_thickness_chain_flush_facade_and_exact_dof():
    """Verify Tier-1 hard chains solve axes + wall thickness classes exactly, immune to Tier-3 pixel jitter."""
    m = DatumModel(transform=PageTransform(sx=10.0, sy=10.0, page_height_px=1200))
    # 3 vertical axes (X0 pinned at 0, X1 slightly off at 4500, X2 slightly off at 7600)
    # 3 horizontal axes (Y0 pinned at 0, Y1 at 3800, Y2 image-anchored at 7200)
    m.axes["X0"] = Axis("X0", "v", 0.0, evidence_px=0.0, pinned=True)
    m.axes["X1"] = Axis("X1", "v", 4500.0, evidence_px=475.0)  # intentionally noisy +250 mm pixel jitter!
    m.axes["X2"] = Axis("X2", "v", 7600.0, evidence_px=790.0)  # intentionally noisy +300 mm pixel jitter!
    m.axes["Y0"] = Axis("Y0", "h", 0.0, evidence_px=1200.0, pinned=True)
    m.axes["Y1"] = Axis("Y1", "h", 3800.0, evidence_px=820.0)
    m.axes["Y2"] = Axis("Y2", "h", 7200.0, evidence_px=480.0)

    t_ext = m.add_thickness_class("exterior", 370.0, locked=True)
    t_gar = m.add_thickness_class("exterior", 300.0, locked=True)
    t_int = m.add_thickness_class("interior", 170.0, locked=False)  # measured 170, printed dim says 183!

    # Main west exterior wall on X0 (ref="neg" -> outer west face at X0=0, inner face at X0+370)
    m.walls["W_west"] = WallSpan("W_west", "X0", WallEnd("Y0"), WallEnd("Y2"), t_ext.id, ref="neg", exterior=True, outer_sign=-1)
    # Interior spine wall on X1 (ref="neg" -> neg face at X1, pos face at X1+t_int)
    m.walls["W_spine"] = WallSpan("W_spine", "X1", WallEnd("Y0"), WallEnd("Y2"), t_int.id, ref="neg", exterior=False)
    # East facade: 370 mm house wall + 300 mm garage wall BOTH aligned flush on X2 (`ref="pos"`)!
    m.walls["W_east_h"] = WallSpan("W_east_h", "X2", WallEnd("Y0"), WallEnd("Y1"), t_ext.id, ref="pos", exterior=True, outer_sign=1)
    m.walls["W_east_g"] = WallSpan("W_east_g", "X2", WallEnd("Y1"), WallEnd("Y2"), t_gar.id, ref="pos", exterior=True, outer_sign=1)

    # Hard dim chain: W_west.pos -> W_spine.neg = 4165, W_spine.neg -> W_spine.pos = 183, W_spine.pos -> W_east_h.neg = 2782!
    m.constraints["C_xchain"] = DatumConstraint(
        id="C_xchain", kind="dim_chain", orientation="v", priority="hard",
        stops=[
            FaceRef("wall_face", "W_west", "pos"),
            FaceRef("wall_face", "W_spine", "neg"),
            FaceRef("wall_face", "W_spine", "pos"),
            FaceRef("wall_face", "W_east_h", "neg"),
        ],
        values_mm=[4165.0, 183.0, 2782.0],
        provenance=Provenance("printed_dim", confidence=0.98),
    )

    sc = solve_datum(m)
    assert sc.converged is True
    assert not sc.conflicts
    assert not sc.thickness_violations
    assert sc.solve_ms < 50.0

    # Verify exact mm solution — ZERO pull from the noisy +250/+300 mm evidence_px!
    assert abs(m.thickness_classes[t_int.id].thickness_mm - 183.0) < 1e-6
    assert abs(m.axes["X1"].pos_mm - (370.0 + 4165.0)) < 1e-6
    assert abs(m.axes["X2"].pos_mm - (370.0 + 4165.0 + 183.0 + 2782.0 + 370.0)) < 1e-6
    # Flush outer facade across thickness step by construction!
    assert abs(m.wall_face_mm("W_east_h", "pos") - m.wall_face_mm("W_east_g", "pos")) < 1e-6

    # Verify exact rank-based DOF status!
    assert sc.axis_status["X0"] == "pinned"
    assert sc.axis_status["X1"] == "constrained"
    assert sc.axis_status["X2"] == "constrained"
    assert sc.axis_status["Y1"] == "image_anchored"
    assert sc.axis_status["Y2"] == "image_anchored"
    assert sc.class_status[t_int.id] == "constrained"


def test_minimal_conflict_explainer_and_reference_dimensions():
    """Verify over-constrained hard dims report minimal conflicting set + demoting to reference resolves it."""
    m = DatumModel()
    m.axes["X0"] = Axis("X0", "v", 0.0, pinned=True)
    m.axes["X1"] = Axis("X1", "v", 4430.0)
    m.axes["X2"] = Axis("X2", "v", 7130.0)
    m.constraints["C_chain"] = DatumConstraint(
        id="C_chain", kind="dim_chain", orientation="v", priority="hard",
        stops=[FaceRef("axis", "X0"), FaceRef("axis", "X1"), FaceRef("axis", "X2")],
        values_mm=[4430.0, 2700.0],
        provenance=Provenance("printed_dim", confidence=0.95),
    )
    # Add conflicting overall dim 7115 mm (15 mm off from 4430 + 2700 = 7130) with lower confidence.
    m.constraints["C_overall"] = DatumConstraint(
        id="C_overall", kind="distance", orientation="v", priority="hard",
        stops=[FaceRef("axis", "X0"), FaceRef("axis", "X2")],
        values_mm=[7115.0],
        provenance=Provenance("ocr_overall", confidence=0.72),
    )

    sc = solve_datum(m)
    assert sc.converged is False
    assert len(sc.conflicts) == 1
    cf = sc.conflicts[0]
    assert set(cf.constraint_ids) == {"C_chain", "C_overall"}
    assert cf.suggested_drop_id == "C_overall"
    assert sc.axis_status["X2"] == "conflict"

    # Demote C_overall to reference (driven): conflict clears and exact 15 mm reference residual is reported!
    m.constraints["C_overall"].priority = "reference"
    sc2 = solve_datum(m)
    assert sc2.converged is True
    assert not sc2.conflicts
    assert abs(sc2.reference_residuals_mm["C_overall"] - 15.0) < 0.01


def test_outer_log_k_area_calibration_recovers_scale_with_outlier():
    """Dimensionless plan: 3 accurate rooms + 1 outlier room -> robust log(k) recovers exact scale."""
    # True rooms (clear): 4x3 = 12.0 m2, 5x3 = 15.0 m2, 4x4 = 16.0 m2, 5x4 = 20.0 m2 (outlier claims 25.0 m2).
    # Initialize model stretched by 1.25x (so true k = 0.80).
    s = 1.25
    t = 200.0
    m = DatumModel(transform=PageTransform(sx=10.0 * s, sy=10.0 * s, page_height_px=2000))
    # Outer faces at X0=0, X1=4200 (center), X2=9400; Y0=0, Y1=3200 (center), Y2=7400 (all scaled by s)
    m.axes["X0"] = Axis("X0", "v", 0.0, pinned=True)
    m.axes["X1"] = Axis("X1", "v", (t + 4000.0 + t / 2) * s)
    m.axes["X2"] = Axis("X2", "v", (t + 4000.0 + t + 5000.0 + t) * s)
    m.axes["Y0"] = Axis("Y0", "h", 0.0, pinned=True)
    m.axes["Y1"] = Axis("Y1", "h", (t + 3000.0 + t / 2) * s)
    m.axes["Y2"] = Axis("Y2", "h", (t + 3000.0 + t + 4000.0 + t) * s)

    tc = m.add_thickness_class("exterior", t, locked=True)
    m.walls["W0"] = WallSpan("W0", "X0", WallEnd("Y0"), WallEnd("Y2"), tc.id, ref="neg", exterior=True)
    m.walls["W1"] = WallSpan("W1", "X1", WallEnd("Y0"), WallEnd("Y2"), tc.id, ref="center", exterior=False)
    m.walls["W2"] = WallSpan("W2", "X2", WallEnd("Y0"), WallEnd("Y2"), tc.id, ref="pos", exterior=True)
    m.walls["W3"] = WallSpan("W3", "Y0", WallEnd("X0"), WallEnd("X2"), tc.id, ref="neg", exterior=True)
    m.walls["W4"] = WallSpan("W4", "Y1", WallEnd("X0"), WallEnd("X2"), tc.id, ref="center", exterior=False)
    m.walls["W5"] = WallSpan("W5", "Y2", WallEnd("X0"), WallEnd("X2"), tc.id, ref="pos", exterior=True)

    m.rooms["R0"] = RoomRecord("R0", "SOV 1", label_mm=(2500 * s, 1800 * s), written_area_m2=12.0)
    m.rooms["R1"] = RoomRecord("R1", "SOV 2", label_mm=(7000 * s, 1800 * s), written_area_m2=15.0)
    m.rooms["R2"] = RoomRecord("R2", "ALLRUM", label_mm=(2500 * s, 5500 * s), written_area_m2=16.0)
    m.rooms["R3"] = RoomRecord("R3", "BAD_OCR", label_mm=(7000 * s, 5500 * s), written_area_m2=25.0)  # +25% outlier

    ok, k, msg = calibrate_scale_from_areas(m)
    assert ok is True, msg
    assert abs(k - 0.80) < 0.015
    assert m.transform.scale_source == "estimated(area_calibration)"
    assert abs(m.transform.sx - 10.0) < 0.2


def test_witness_dim_chain_extractor_and_promoter_synthetic_vector_pdf():
    """Verify witness/tick lines + OCR numbers on a vector PDF bind to wall faces and solve cleanly."""
    # Scale 10 mm/px, page 1000x1000.
    # Walls: W_west outer at x=100px (1000mm), inner at x=130px (1300mm),
    # W_mid neg at x=530px (5300mm), pos at x=550px (5500mm),
    # W_east inner at x=850px (8500mm), outer at x=880px (8800mm).
    m = DatumModel(transform=PageTransform(sx=10.0, sy=10.0, page_height_px=1000, page_width_px=1000))
    m.axes["X0"] = Axis("X0", "v", 1000.0, evidence_px=100.0, pinned=True)
    m.axes["X1"] = Axis("X1", "v", 5320.0, evidence_px=532.0)  # slightly off by +20 mm!
    m.axes["X2"] = Axis("X2", "v", 8815.0, evidence_px=881.5)  # slightly off by +15 mm!
    m.axes["Y0"] = Axis("Y0", "h", 2000.0, evidence_px=800.0, pinned=True)
    m.axes["Y1"] = Axis("Y1", "h", 7000.0, evidence_px=300.0)

    t_ext = m.add_thickness_class("exterior", 300.0, locked=True)
    t_int = m.add_thickness_class("interior", 190.0, locked=False)  # slightly off from printed 200 mm!
    m.walls["W_west"] = WallSpan("W_west", "X0", WallEnd("Y0"), WallEnd("Y1"), t_ext.id, ref="neg", exterior=True)
    m.walls["W_mid"] = WallSpan("W_mid", "X1", WallEnd("Y0"), WallEnd("Y1"), t_int.id, ref="neg", exterior=False)
    m.walls["W_east"] = WallSpan("W_east", "X2", WallEnd("Y0"), WallEnd("Y1"), t_ext.id, ref="pos", exterior=True)

    # Synthetic vector PDF horizontal dim line at y=200 px with ticks at x=130, 530, 550, 850
    # and an overall dim line at y=150 px with ticks at x=100, 880 (printed 7800).
    vps = [
        VectorPath(np.array([[130.0, 200.0], [850.0, 200.0]]), 0.35, True, False, False, False),
        VectorPath(np.array([[100.0, 150.0], [880.0, 150.0]]), 0.35, True, False, False, False),
    ]
    for tx in (130.0, 530.0, 550.0, 850.0):
        vps.append(VectorPath(np.array([[tx, 192.0], [tx, 210.0]]), 0.35, True, False, False, False))
    for tx in (100.0, 880.0):
        vps.append(VectorPath(np.array([[tx, 142.0], [tx, 160.0]]), 0.35, True, False, False, False))

    words = [
        Word("4000", (310.0, 182.0, 350.0, 196.0)),
        Word("200", (532.0, 182.0, 548.0, 196.0)),
        Word("3000", (680.0, 182.0, 720.0, 196.0)),
        Word("7800", (470.0, 132.0, 510.0, 146.0)),
    ]
    gray = np.full((1000, 1000), 255, dtype=np.uint8)
    page = Page(gray=gray, ink=np.zeros_like(gray), dpi=150.0, paper_mm=(420.0, 297.0), source="pdf", vector_paths=vps)

    cands = extract_dim_chain_candidates(page, words, m)
    assert len(cands) >= 2
    promoted = promote_candidates(m, cands)
    assert len(promoted) >= 2

    sc = solve_datum(m)
    assert sc.converged is True
    assert not sc.conflicts
    # Interior chain solved W_mid thickness to EXACT 200.0 mm and X1 to EXACT 5300.0 mm!
    assert abs(m.thickness_classes[t_int.id].thickness_mm - 200.0) < 0.5
    assert abs(m.axes["X1"].pos_mm - 5300.0) < 0.5
    assert abs(m.axes["X2"].pos_mm - 8800.0) < 0.5
    # Redundant overall 7800 was safely marked "reference"!
    assert any(c.priority == "reference" for c in m.constraints.values())


def _synthetic_result():
    import numpy as np
    from scan2cad.cad.convert import Params, Result, build_datum_model
    from scan2cad.cad.plan import Wall
    from scan2cad.cad.raster import Page
    from scan2cad.cad.scale import Scale
    from scan2cad.cad.scene import Scene
    from scan2cad.cad.walls import WallResult

    gray = np.full((600, 800), 255, dtype=np.uint8)
    page = Page(gray=gray, ink=np.zeros_like(gray), vectors=[], dpi=150.0, paper_mm=(210.0, 297.0), pages=1, skew_deg=0.0)
    scale = Scale(10.0, 10.0, "test", 0.95, ["test"])
    wr = WallResult(bands=[], mask=np.zeros_like(gray), footprint=np.zeros_like(gray), clean=gray, pen=2.0, style="test", t_max=30.0)
    plan = Plan(
        walls=[
            Wall("W_left", (1000.0, 1000.0), (1000.0, 5000.0), 300.0, True),
            Wall("W_mid", (4000.0, 1000.0), (4000.0, 5000.0), 100.0, False),
            Wall("W_right", (7000.0, 1000.0), (7000.0, 5000.0), 300.0, True),
            Wall("W_bot", (1000.0, 1000.0), (7000.0, 1000.0), 300.0, True),
            Wall("W_top", (1000.0, 5000.0), (7000.0, 5000.0), 300.0, True),
        ],
    )
    res = Result(plan, page, scale, [], wr, [], None, None, {}, [], set(), Params())
    res.scene = Scene.from_result(res)
    build_datum_model(res, filename="synthetic.pdf", extract_chains=False)
    return res


def test_agent_datum_tools_and_axes_view():
    from scan2cad.cad.agent import Session, list_items, render_axes_view, run_tool
    from scan2cad.cad.convert import Prepared

    res = _synthetic_result()
    prep = Prepared(page=res.page, words=[], ai=None, ai_error=None, timings={})
    session = Session(prep)
    session.result = res

    # 1. Axes view renders PNG + DOF summary caption
    png, cap = render_axes_view(res, res.page.gray)
    assert png.startswith(b"\x89PNG")
    assert "datum axes" in cap.lower() and "DOF" in cap

    # 2. list_items(kind="axes") lists all 5 clustered axes
    axes_txt = list_items(res, "axes")
    assert "5 axes" in axes_txt

    # 3. edit_plan with add_dim_chain moves the interior axis and is NOT clobbered by legacy solver
    v_axes = sorted([a for a in res.datum.axes.values() if a.orientation == "v"], key=lambda a: a.pos_mm)
    ax_left, ax_mid, ax_right = v_axes[0].id, v_axes[1].id, v_axes[2].id
    out = run_tool(session, "edit_plan", {
        "actions": [
            {"op": "add_dim_chain", "orientation": "h", "stops": [ax_left, ax_mid, ax_right], "values_mm": [2500, 3500], "priority": "hard"},
        ]
    })
    assert "added hard dim_chain" in out[0]["text"]
    assert abs(res.datum.axes[ax_mid].pos_mm - (res.datum.axes[ax_left].pos_mm + 2500.0)) < 1.0
    # Verify compiled plan wall also moved to exact solved coordinate
    # (W_left is exterior so ax_left sits on its outer face = centerline - thickness/2; W_mid is interior centerline)
    w_mid = res.plan.wall("W_mid")
    w_left = res.plan.wall("W_left")
    w_left_outer_x = w_left.a[0] - 0.5 * w_left.thickness
    assert abs((w_mid.a[0] - w_left_outer_x) - 2500.0) < 1.5

    # 4. Adding a conflicting hard dim triggers conflict explanation
    out2 = run_tool(session, "edit_plan", {
        "actions": [
            {"op": "add_dim_chain", "orientation": "h", "stops": [ax_left, ax_right], "values_mm": [7500], "priority": "hard"},
            {"op": "explain_conflict"},
        ]
    })
    assert "conflict" in out2[0]["text"].lower()


def test_web_datum_export_live_edit_and_undo():
    from fastapi.testclient import TestClient
    from scan2cad.cad.convert import Options, Prepared, sync_from_datum
    from scan2cad.cad.web.app import JOBS, Job, app

    res = _synthetic_result()
    dm = res.datum
    assert dm is not None
    v_axes = sorted([a for a in dm.axes.values() if a.orientation == "v"], key=lambda a: a.pos_mm)
    dm.constraints["C_room"] = DatumConstraint(
        id="C_room", kind="distance", orientation="h", priority="hard",
        stops=[FaceRef("axis", v_axes[0].id), FaceRef("axis", v_axes[1].id)],
        values_mm=[3000.0], provenance=Provenance("user"),
    )
    sync_from_datum(res)

    prep = Prepared(page=res.page, words=[], ai=None, ai_error=None, timings={})
    jid = "testdatum01"
    JOBS[jid] = Job("house.pdf", prep, Options(use_ai=False), res)
    try:
        client = TestClient(app)

        # 1. Job summary exposes datum stats & constraints
        r0 = client.get(f"/api/jobs/{jid}")
        assert r0.status_code == 200
        d0 = r0.json()["datum"]
        assert d0["axes_count"] == 5
        assert any(c["id"] == "C_room" for c in d0["constraints"])

        # 2. Download .d2c.json and verify schema round-trip
        r_dl = client.get(f"/api/jobs/{jid}/scene.d2c.json")
        assert r_dl.status_code == 200
        assert "house.d2c.json" in r_dl.headers["content-disposition"]
        loaded = DatumModel.from_json(r_dl.text)
        assert loaded.schema_version == 1
        assert "C_room" in loaded.constraints

        # 3. Live edit constraint value using meters ("4.5 m") -> wall moves!
        w_mid_before = res.plan.wall("W_mid").a[0]
        r_ed = client.post(f"/api/jobs/{jid}/datum/edit", json={
            "op": "set_constraint_value", "id": "C_room", "index": 0, "value": "4.5 m",
        })
        assert r_ed.status_code == 200
        j_ed = r_ed.json()
        assert j_ed["can_undo"] is True
        w_mid_after = res.plan.wall("W_mid").a[0]
        assert abs((w_mid_after - w_mid_before) - 1500.0) < 5.0

        # 4. Undo restores exact pre-edit geometry AND datum constraint value
        r_un = client.post(f"/api/jobs/{jid}/undo")
        assert r_un.status_code == 200
        assert abs(res.plan.wall("W_mid").a[0] - w_mid_before) < 2.0
        assert abs(res.datum.constraints["C_room"].values_mm[0] - 3000.0) < 0.1
    finally:
        JOBS.pop(jid, None)

