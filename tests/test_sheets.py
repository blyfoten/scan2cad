"""Generated drawings are only useful if their ground truth is exact, also in the damaged pictures."""

from __future__ import annotations

import json
import random

import cv2
import numpy as np
import pytest

from bench.sheets.damage import Sheet3D, photo, photocopy, scan
from bench.sheets.house import LOCALES, generate_house
from bench.sheets.make import VARIANTS, locate, make_case, reference
from realbench.score import load_reference, read_dxf, score
from scan2cad.cad.datum import DatumModel
from scan2cad.cad.dxf import plan_to_dxf
from scan2cad.cad.plan import Plan


@pytest.fixture(scope="module")
def cases(tmp_path_factory):
    out = tmp_path_factory.mktemp("sheets")
    return out, [make_case(out, i, 5) for i in range(5)]  # every kind of look, every locale


def test_true_files_score_perfectly(cases, tmp_path):
    out, made = cases
    for rows in made:
        name = rows[0]["reference"]
        ref = load_reference(out / "references" / f"{name}.json")
        plan_to_dxf(DatumModel.load(out / "truth" / f"{name}.d2c.json").compile_to_plan(), tmp_path / "saved.dxf")
        for dxf in (out / "truth" / f"{name}.dxf", tmp_path / "saved.dxf"):
            s = score(read_dxf(dxf), ref)
            assert s["f1"] > 0.995, (name, dxf.name, s)
            assert max(map(abs, s["size_error_mm"])) <= 1
            for kind in ("doors", "windows"):
                assert s[kind]["true"] == s[kind]["found"] == s[kind]["matched"], (name, dxf.name, kind, s)


def test_every_condition_is_written_and_listed(cases):
    out, made = cases
    assert [r["group"] for r in made[0]] == list(VARIANTS)
    for r in (r for rows in made for r in rows):
        assert (out / "drawings" / r["file"]).stat().st_size > 5000


@pytest.mark.parametrize("variant", ["web", "scan", "copy", "folded", "binder"])
def test_truth_lies_on_the_ink(cases, variant):
    """The outline of the walls must be darker than paper right beside it, wherever the picture put it."""
    out, made = cases
    for rows in made:
        name = rows[0]["reference"]
        record = json.loads((out / "truth" / f"{name}.json").read_text(encoding="utf-8"))
        if record["look"]["wobble"]:
            continue  # drawn by hand, so the ink itself wanders
        img = cv2.imread(str(out / "drawings" / record["pictures"][variant]["file"]), cv2.IMREAD_GRAYSCALE)
        plan = Plan.from_dict(record["plan"])
        faces = np.vstack([np.asarray(r.segmentize(200).coords)[:-1] for p in getattr(plan.wall_solid(), "geoms", [plan.wall_solid()])
                           for r in (p.exterior, *p.interiors)])
        sheet = cv2.GaussianBlur(img, (0, 0), 0.6)

        def contrast(shift):
            u, v = (locate(record, variant, faces + shift)).round().astype(int).T
            inside = (u >= 0) & (v >= 0) & (u < img.shape[1]) & (v < img.shape[0])
            return float(sheet[v[inside], u[inside]].astype(float).mean())

        off = 2.2 * record["sheet"]["scale"]  # 2.2 mm on paper
        around = np.mean([contrast(np.array(d) * off) for d in ((1, 1), (-1, 1), (1, -1), (-1, -1))])
        blueprint = sheet.mean() < 110 and variant == "scan"
        assert (contrast(np.zeros(2)) < around - 15) != blueprint, (name, contrast(np.zeros(2)), around)


@pytest.mark.parametrize("make", ["scan", "copy", "folded", "binder"])
def test_warp_says_where_the_ink_went(make):
    paper, k, rng = (420.0, 297.0), 9.0, random.Random(3)
    page = np.full((int(paper[1] * k), int(paper[0] * k), 3), 255, np.uint8)
    dots = np.array([(x, y) for x in range(60, 400, 40) for y in range(30, 290, 40)], float)
    for x, y in dots:
        cv2.circle(page, (round(x * k - 0.5), round(y * k - 0.5)), 12, (0, 0, 0), -1, cv2.LINE_AA)
    if make == "scan":
        img, warp = scan(page, paper, rng, True)
    elif make == "copy":
        img, warp = photocopy(page, paper, rng)
    else:
        sheet = Sheet3D(paper, bind=make == "binder", folds=(4, 2) if make == "folded" else (1, 1), fold_height=6, waves=4, crumple=1, seed=1)
        img, warp = photo(page, sheet, rng, (3200, 2400), 28)
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    errors = []
    for x, y in warp.forward(dots):
        u, v, r = round(x), round(y), 16
        patch = gray[v - r:v + r + 1, u - r:u + r + 1].astype(float)
        if patch.shape != (2 * r + 1, 2 * r + 1):
            continue
        ink = np.clip(np.percentile(patch, 80) * 0.55 - patch, 0, None)
        gy, gx = np.mgrid[-r:r + 1, -r:r + 1]
        errors.append(np.hypot(u + (ink * gx).sum() / ink.sum() - x, v + (ink * gy).sum() / ink.sum() - y))
    assert len(errors) > 50
    assert np.percentile(errors, 95) < 1.5, errors


def test_same_seed_same_drawing(tmp_path):
    a, b = (make_case(tmp_path / d, 2, 9, ["print", "web", "folded"]) for d in "ab")
    assert a == b
    assert a != make_case(tmp_path / "c", 2, 10, ["print", "web", "folded"])


@pytest.mark.parametrize("locale", list(LOCALES))
@pytest.mark.parametrize("layout", ["corridor", "endroom", "wing", "compact"])
def test_rooms_are_closed_and_can_be_reached(locale, layout, tmp_path):
    for seed in range(8):
        h = generate_house(random.Random(seed), locale, layout)
        ref = reference("x", h.plan)
        assert len(ref["voids"]) == len(h.spaces)
        assert sum(not s.doors for s in h.spaces) <= 1, (seed, [s.name for s in h.spaces if not s.doors])
        assert any(o.kind == "door" and h.plan.wall(o.wall).exterior for o in h.plan.openings)
