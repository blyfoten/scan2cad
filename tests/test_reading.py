"""The reading step on a drawn-to-order plan, with the model's answer made up from known geometry."""

import json
import math
import random
import re

import cv2
import numpy as np
import pytest

from realbench.score import Lines, load_reference, read_dxf, score
from scan2cad.reading import models, sheet as sheets
from scan2cad.reading.measure import measure
from scan2cad.reading.to_cad import to_datum, to_plan, write_cad
from scan2cad.reading.pipeline import read_plan, read_sheet
from scan2cad.reading.schema import map_points

MM_PER_PX = 5.0
ORIGIN = 200.0  # px
# A 10 x 8 m house with 300 mm outer walls and a 100 mm wall between two rooms.
OUTLINE = [(0, 0), (10000, 0), (10000, 8000), (0, 8000)]
LEFT = [(300, 300), (5950, 300), (5950, 7700), (300, 7700)]
RIGHT = [(6050, 300), (9700, 300), (9700, 7700), (6050, 7700)]
DOOR = ((6000, 3000), (6000, 3900))
WINDOW = ((2000, 150), (3200, 150))


def turn(p, degrees):
    a = math.radians(degrees)
    x, y = p[0] - 5000, p[1] - 4000
    return 5000 + x * math.cos(a) - y * math.sin(a), 4000 + x * math.sin(a) + y * math.cos(a)


def px(p, degrees=0):
    x, y = turn(p, degrees)
    return x / MM_PER_PX + ORIGIN + 200, y / MM_PER_PX + ORIGIN + 300


def draw(degrees=0):
    img = np.full((2600, 2800), 255, np.uint8)
    line = lambda a, b, w=3: cv2.line(img, *[tuple(int(round((v - 0.5) * 16)) for v in px(q, degrees)) for q in (a, b)],  # noqa: E731
                                      0, w, cv2.LINE_AA, 4)
    for ring in (OUTLINE, LEFT, RIGHT):
        for a, b in zip(ring, ring[1:] + ring[:1]):
            line(a, b)
    for (x, y), half in ((DOOR[0], 50), (DOOR[1], 50)):
        line((x - half, y), (x + half, y))
    for x, y in WINDOW:
        line((x, 0), (x, 300))
    line((-800, 2500), (10800, 5200), 2)  # a cable across everything
    return img


def reading(degrees=0, jitter=0.0, seed=1, areas=(41.81, 27.01), dims=()):
    rnd = random.Random(seed)

    def pt(p):
        x, y = px(p, degrees)
        return {"x": x + rnd.uniform(-jitter, jitter), "y": y + rnd.uniform(-jitter, jitter)}

    return {
        "outline": [pt(p) for p in OUTLINE],
        "rooms": [{"name": "LEFT", "printed_area_m2": areas[0], "polygon": [pt(p) for p in LEFT]},
                  {"name": "RIGHT", "printed_area_m2": areas[1], "polygon": [pt(p) for p in RIGHT]}],
        "free_walls": [],
        "openings": [{"kind": "door", "jamb_a": pt(DOOR[0]), "jamb_b": pt(DOOR[1])},
                     {"kind": "window", "jamb_a": pt(WINDOW[0]), "jamb_b": pt(WINDOW[1])}],
        "dimensions": [{"value_mm": v, "start": pt(a), "end": pt(b)} for v, a, b in dims],
    }


GOOD_DIMS = [(10000, (0, 0), (10000, 0)), (8000, (0, 0), (0, 8000))]


@pytest.mark.parametrize("degrees", [0, 30])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_edges_move_onto_the_drawn_lines(degrees, seed):
    # 7 px of error is 35 mm here; the faces must still land within a few millimetres.
    plan = measure(reading(degrees, jitter=7, seed=seed), draw(degrees), MM_PER_PX / 50, 50)
    assert plan.scale_source == "scale note"
    assert plan.problems == []
    assert plan.outline.area / 1e6 == pytest.approx(80, abs=0.15)
    assert [r.shape.area / 1e6 for r in plan.rooms] == pytest.approx([41.81, 27.01], abs=0.12)
    assert [o.width for o in plan.openings] == pytest.approx([900, 1200], abs=15)


def test_scale_comes_from_dimensions_when_there_is_no_paper_size():
    plan = measure(reading(dims=GOOD_DIMS), draw())
    assert plan.scale_source == "dimensions"
    assert plan.mm_per_px == pytest.approx(MM_PER_PX, rel=0.002)


def test_wrong_scale_note_is_reported_not_hidden():
    plan = measure(reading(dims=GOOD_DIMS), draw(), MM_PER_PX / 50, 100)
    assert any("scale from the scale note differs" in p for p in plan.problems)


def test_no_scale_is_reported():
    plan = measure(reading(areas=(None, None)), draw())
    assert plan.scale_source == ""
    assert any("No scale" in p for p in plan.problems)


def test_wrong_area_and_missing_room_are_reported():
    wrong = measure(reading(areas=(35.0, 27.01)), draw(), MM_PER_PX / 50, 50)
    assert any(p.startswith("Room LEFT") for p in wrong.problems)
    r = reading()
    r["rooms"].pop()
    assert any("large solid area" in p for p in measure(r, draw(), MM_PER_PX / 50, 50).problems)


def test_opening_away_from_walls_is_reported():
    r = reading()
    r["openings"][0] = {"kind": "door", "jamb_a": {"x": 900, "y": 900}, "jamb_b": {"x": 900, "y": 1050}}
    plan = measure(r, draw(), MM_PER_PX / 50, 50)
    assert len(plan.openings) == 1
    assert any("does not sit in a wall" in p for p in plan.problems)


@pytest.mark.parametrize("picture", [np.s_[:800], np.s_[:, :1000], np.s_[1500:], np.s_[:, 2000:]])
def test_a_door_outside_the_picture_is_reported(picture):
    img = draw()[picture]
    dy, dx = (s.start or 0 for s in (*np.atleast_1d(picture), slice(None))[:2])
    plan = measure(map_points(reading(), lambda x, y: (x - dx, y - dy)), img, MM_PER_PX / 50, 50)
    assert any("outside the image" in p for p in plan.problems)
    assert plan.openings[0].swing is None


def write_reference(path):
    path.write_text(json.dumps({
        "name": "test", "outline": OUTLINE, "voids": [{"outer": LEFT, "holes": []}, {"outer": RIGHT, "holes": []}],
        "openings": [{"kind": "door", "box": [5950, 3000, 6050, 3900]}, {"kind": "window", "box": [2000, 0, 3200, 300]}],
        "rooms": []}))
    return load_reference(path)


def test_dxf_scores_full_marks_against_its_own_geometry(tmp_path):
    ref = write_reference(tmp_path / "ref.json")
    write_cad(measure(reading(jitter=5), draw(), MM_PER_PX / 50, 50), tmp_path / "a")
    s = score(read_dxf(tmp_path / "a.dxf"), ref)
    assert s["f1"] > 0.99
    assert s["doors"] == {"true": 1, "found": 1, "matched": 1}
    assert s["windows"] == {"true": 1, "found": 1, "matched": 1}


def test_score_notices_wrong_size_and_missing_walls():
    from realbench.run import HERE

    ref = load_reference(HERE / "references" / "house-foundation.json")
    ring = lambda r: np.array(list(r) + [r[0]], float)  # noqa: E731
    walls = [ring(ref.data["outline"])] + [ring(v["outer"]) for v in ref.data["voids"]]
    assert score(Lines(walls=[w + 777 for w in walls]), ref)["f1"] > 0.95
    assert score(Lines(walls=[w * 1.05 for w in walls]), ref)["f1"] < 0.7
    partial = score(Lines(walls=walls[:1]), ref)
    assert partial["precision"] > 0.99 and partial["recall"] < 0.6
    assert score(Lines(), ref)["f1"] == 0


def test_checked_reference_areas_match_the_printed_ones():
    """References must keep agreeing with the drawings: solid walls between closed rooms, printed areas."""
    from shapely.geometry import Point, Polygon

    from realbench.run import HERE

    checked = 0
    for file in sorted((HERE / "references").glob("*.json")):
        d = json.loads(file.read_text(encoding="utf-8"))
        voids = [Polygon(v["outer"], v["holes"]) for v in d["voids"]]
        for room in d["rooms"]:
            hit = [v for v in voids if v.contains(Point(room["point"]))]
            assert len(hit) == 1, (file.stem, room["name"])
            alone = sum(hit[0].contains(Point(r["point"])) for r in d["rooms"]) == 1
            if room["checked"] and alone and room["name"] != "ENTRÉ":  # ENTRÉ is open to the hall
                assert hit[0].area / 1e6 == pytest.approx(room["area_m2"], abs=0.06 + 0.005 * room["area_m2"])
                checked += 1
    assert checked >= 24


class Scripted(models.Model):
    """Gives prepared answers and remembers what it was asked."""

    spec = "scripted"

    def __init__(self, answers):
        super().__init__("scripted")
        self.answers, self.prompts = list(answers), []

    def _call(self, image, prompt, schema):
        self.prompts.append(prompt)
        return self.answers.pop(0), {}


def test_second_look_gets_the_problems_and_wins(tmp_path):
    img = draw()
    cv2.imwrite(str(tmp_path / "plan.png"), img)
    whole = sheets.view(sheets.load(tmp_path / "plan.png"))
    corner = lambda x, y: dict(zip("xy", whole.from_sheet(x, y)))  # noqa: E731
    box = (340, 440, 2460, 2160)
    listing = {"drawings": [{"title": "PLAN", "kind": "floor_plan", "top_left": corner(*box[:2]),
                             "bottom_right": corner(*box[2:])}], "scale_denominator": 50}
    crop = sheets.view(sheets.load(tmp_path / "plan.png"), box)  # a level drawing is only cropped
    seen = lambda r: map_points(r, crop.from_sheet)  # noqa: E731
    first = reading(jitter=4, dims=GOOD_DIMS)
    first["rooms"].pop()
    upright = {"text_top_points": "up", "paper_corners": [], "paper_size": "unknown"}
    model = Scripted([upright, listing, seen(first), seen(reading(jitter=4, dims=GOOD_DIMS))])
    result = read_sheet(tmp_path / "plan.png", model, cache=tmp_path / "cache")
    assert result.failures == []
    assert result.plans[0].problems == []
    assert len(result.plans[0].rooms) == 2
    assert "large solid area" in model.prompts[3]

    # The same questions again are answered from disk.
    again = Scripted([])
    assert read_sheet(tmp_path / "plan.png", again, cache=tmp_path / "cache").plans[0].problems == []
    assert again.prompts == []


@pytest.mark.parametrize("kind", [models.Gemini, models.Antigravity])
def test_a_second_look_speaks_of_positions_as_the_model_gives_them(kind, monkeypatch):
    sheet = sheets.Sheet(draw(), MM_PER_PX / 50)
    v = sheets.view(sheet, (340, 440, 2460, 2160))
    model, prompts = kind("x"), []
    first = reading(jitter=4, dims=GOOD_DIMS)
    first["rooms"].pop()
    per_mille = lambda r: map_points(r, lambda x, y: model.from_pixels(*v.from_sheet(x, y), *v.size))  # noqa: E731
    answers = [per_mille(first), per_mille(reading(jitter=4, dims=GOOD_DIMS))]
    monkeypatch.setattr(model, "_call", lambda image, prompt, schema: (prompts.append(prompt), (answers[len(prompts) - 1], {}))[1])
    assert read_plan(sheet, (340, 440, 2460, 2160), model, scale_note=50, cache=None).problems == []
    previous = json.loads(prompts[1].split("Your earlier reading:\n")[1].split("\n")[0])
    for p, q in zip(previous["outline"], answers[0]["outline"], strict=True):
        assert (p["x"], p["y"]) == pytest.approx((q["x"], q["y"]), abs=0.06)
    x, y = map(int, re.search(r"solid area near \((\d+), (\d+)\)", prompts[1]).groups())
    right = [per_mille({"x": a, "y": b}) for a, b in map(px, RIGHT)]
    assert right[0]["x"] < x < right[2]["x"] and right[0]["y"] < y < right[2]["y"]


def test_a_sideways_photo_is_flattened_and_squared_up():
    flat = cv2.copyMakeBorder(draw(), 700, 700, 1100, 1100, cv2.BORDER_CONSTANT, value=255)
    h, w = flat.shape
    cv2.putText(flat, "X", (60, 200), 0, 6, 0, 12)
    sideways = np.rot90(flat, -1)  # the tops of the letters now point right
    H, W = sideways.shape
    seen = np.array([[90, 60], [W - 140, 110], [W - 60, H - 90], [40, H - 50]], np.float32)
    m = cv2.getPerspectiveTransform(np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32), seen)
    photo = sheets.Sheet(cv2.warpPerspective(np.ascontiguousarray(sideways), m, (W, H), borderValue=90), None)
    answer = {"text_top_points": "right", "paper_size": "unknown",
              "paper_corners": [{"x": float(x), "y": float(y)} for x, y in seen + 6]}
    upright = sheets.straighten(photo, answer)
    assert upright.gray[80:200, 60:180].min() < 90 and upright.paper_mm_per_px is None
    assert upright.size[0] / upright.size[1] == pytest.approx(w / h, abs=0.05)

    tilted = cv2.warpAffine(draw(), cv2.getRotationMatrix2D((1400, 1300), 1.0, 1), (2800, 2600), borderValue=255)
    level = sheets.square_up(sheets.Sheet(tilted, None), (0, 0, 2800, 2600)).gray
    ink = lambda g: np.sort((255 - g[400:2200]).sum(1, dtype=float))[-8:].sum()  # noqa: E731
    assert ink(level) > 0.8 * ink(draw()) > 1.3 * ink(tilted)


def test_benchmark_records_a_failing_converter_and_goes_on(tmp_path):
    import hashlib
    import sys

    from realbench import run

    (tmp_path / "a.png").write_bytes(b"x")
    sheet = {"file": "a.png", "page": 1, "note": "", "reference": "villa", "kinds": ["floor_plan"],
             "sha256": hashlib.sha256(b"x").hexdigest()}

    def convert(code):
        command = f"{sys.executable} -c \"import sys; open(sys.argv[1], 'w').write('not a dxf'); sys.exit({code})\" {{output}}"
        return lambda p, n, o, _: run.run_command(command, p, n, o, None)

    for code, message in ((0, "a-p1.dxf"), (3, "exit 3")):
        run.run_all("bad", convert(code), [sheet, sheet], tmp_path, tmp_path / "out")
        rows = json.loads((tmp_path / "out" / "results.json").read_text())["sheets"]
        assert len(rows) == 2 and all(message in r["error"] and r["score"]["f1"] == 0 for r in rows)


def test_gemini_positions_are_converted_to_pixels():
    m = models.Gemini("x")
    assert m.to_pixels({"p": {"x": 500, "y": 1000}, "n": [3]}, 2000, 800) == {"p": {"x": 1000, "y": 800}, "n": [3]}


def test_images_fit_what_the_model_reads_unshrunk():
    for w, h in [(7016, 4961), (4961, 7016), (3308, 2339), (1000, 943), (9000, 900)]:
        a, b = sheets.fit_size(w, h)
        assert math.ceil(a / 28) * math.ceil(b / 28) <= 4784 and max(a, b) <= 2576
        assert a / b == pytest.approx(w / h, rel=0.01)


def reading_with_swing():
    """The test house, with the door's quarter circle drawn: hinged at its lower end, opening to the right."""
    img = draw()
    t = np.radians(np.linspace(0, 90, 60))
    arc = np.array([px((6050 + 900 * math.sin(a), 3900 - 900 * math.cos(a))) for a in t])
    cv2.polylines(img, [np.round((arc - 0.5) * 16).astype(np.int32)], False, 170, 2, cv2.LINE_AA, 4)
    plan = measure(reading(jitter=4, dims=GOOD_DIMS), img, MM_PER_PX / 50, 50)
    plan.sheet = sheets.Sheet(img, MM_PER_PX / 50)
    return plan


def test_a_reading_becomes_a_parametric_plan():
    from scan2cad.cad.dxf import door_symbol

    model = to_datum(reading_with_swing())
    flat = model.compile_to_plan()
    assert len(flat.walls) == 5 and not model.free_walls
    assert sorted(r.name for r in flat.rooms) == ["LEFT", "RIGHT"]
    assert [c.priority for c in model.constraints.values() if not c.construction] == ["hard", "hard"]
    x0, y0, x1, y1 = flat.bounds()
    assert (x1 - x0, y1 - y0) == pytest.approx((10000, 8000), abs=0.15)  # the printed dimensions
    door = next(o for o in flat.openings if o.kind == "door")
    wall = flat.wall(door.wall)
    assert not wall.exterior and door.width == pytest.approx(900, abs=15)
    hinge, leaf, closed = door_symbol(wall, door)
    assert leaf[0] - hinge[0] > 700 and hinge[1] < closed[1]  # opens to the right, hung at the lower end


def test_a_real_angled_wall_keeps_its_angle():
    plan = measure(reading(30, jitter=2), draw(30), MM_PER_PX / 50, 50)
    flat = to_plan(plan)
    assert len(flat.walls) == 5
    for w in flat.walls:
        turned = math.degrees(math.atan2(w.b[1] - w.a[1], w.b[0] - w.a[0])) % 90
        assert min(abs(turned - 60), abs(turned - 30)) < 0.5


def test_bent_and_stretched_paper_is_straightened():
    """The picture curls, and is 6 % too wide. The walls must still end up straight and as long as the dimensions say."""
    from scan2cad.reading.flatten import settle

    def curl(p):
        x, y = p[..., 0], p[..., 1]
        return np.stack([1.06 * x + 14 * np.sin(y / 450), y + 16 * np.sin(x / 600) + 0.006 * x], -1)

    flat = draw()
    grid = np.stack(np.meshgrid(np.arange(3100), np.arange(2700)), -1).astype(float)
    source = grid.copy()
    for _ in range(12):
        source += grid - curl(source)
    bent = cv2.remap(flat, *(source[..., i].astype(np.float32) for i in (0, 1)), cv2.INTER_LINEAR, borderValue=255)
    dims = [*GOOD_DIMS, (10000, (0, 8000), (10000, 8000)), (8000, (10000, 0), (10000, 8000)),
            (5650, (300, 4000), (5950, 4000)), (3650, (6050, 4000), (9700, 4000))]
    answer = map_points(reading(jitter=4, dims=dims), lambda x, y: tuple(curl(np.array([x, y]))))
    plan = settle(answer, sheets.Sheet(bent, None))
    x0, y0, x1, y1 = plan.outline.bounds
    assert (x1 - x0, y1 - y0) == (pytest.approx(10000, abs=60), pytest.approx(8000, abs=60))
    for line in plan.traces:
        # 16 px of curl is 160 mm from crest to trough. A single point may sit on the wall's other face.
        assert min(np.ptp(np.percentile(line, (10, 90), axis=0), axis=0)) < 45
    # What was measured can still be found in the file it came from.
    corner = plan.sheet.to_file(np.array([plan.origin_px], float))[0]
    assert corner == pytest.approx(curl(np.array(px((0, 0)))), abs=8)


def test_a_plan_skewed_by_a_misplaced_paper_corner_is_squared_up():
    from scan2cad.reading.flatten import settle, upright

    img = draw()
    h, w = img.shape
    m = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]),
                                    np.float32([[600, 40], [w + 560, 0], [w + 500, h], [0, h - 60]]))
    skewed = sheets.Sheet(cv2.warpPerspective(img, m, (w + 600, h), borderValue=255), None)
    answer = map_points(reading(jitter=3, dims=GOOD_DIMS + [(10000, (0, 8000), (10000, 8000)), (8000, (10000, 0), (10000, 8000))]),
                        lambda x, y: tuple(map(float, cv2.perspectiveTransform(np.array([[[x, y]]]), m)[0, 0])))
    plan = settle(answer, skewed)
    x0, y0, x1, y1 = plan.outline.bounds
    assert (x1 - x0, y1 - y0) == (pytest.approx(10000, abs=60), pytest.approx(8000, abs=60))
    assert plan.outline.area / 1e6 == pytest.approx(80, abs=1)
    assert upright(reading(jitter=3), sheets.Sheet(img, None)) is None  # a square plan is left alone


def test_folds_are_taken_out_of_a_photo_and_paper_corners_are_found():
    """A sheet with two folds, seen at an angle from close by, so that one part of it is squeezed and another stretched."""
    from scan2cad.reading.corners import refine_corners
    from scan2cad.reading.relief import find_relief

    w, h = 1400.0, 1000.0  # the sheet, in its own units
    eye, focal = np.array([700.0, 1300.0, 1500.0]), 1900.0
    down = np.array([700.0, 500.0, 0.0]) - eye
    down /= np.linalg.norm(down)
    right = np.array([1.0, 0.0, 0.0])
    look = np.column_stack([right, np.cross(down, right), down])

    def seen(p):
        rise = 45 * np.exp(-np.abs(p[:, 0] - 470) / 120) - 35 * np.exp(-np.abs(p[:, 1] - 520) / 110)
        rise = rise * np.clip(np.minimum(np.minimum(p[:, 0], w - p[:, 0]), np.minimum(p[:, 1], h - p[:, 1])) / 60, 0, 1)
        v = (np.column_stack([p, rise]) - eye) @ look
        return v[:, :2] / v[:, 2:] * focal + [1050, 800]

    photo = np.full((1600, 2100), 90, np.uint8)
    rim = np.array([[0, 0], [w, 0], [w, h], [0, h]])
    corners = seen(rim)
    cv2.fillPoly(photo, [np.vstack([seen(a + np.linspace(0, 1, 60)[:, None] * (b - a))
                                    for a, b in zip(rim, np.roll(rim, -1, axis=0))]).round().astype(int)], 225)
    for i, size in ((0, (w, h)), (1, (h, w))):
        for at in np.linspace(60, size[0] - 60, 12):
            along = np.linspace(50, size[1] - 50, 200)
            line = np.column_stack([np.full(200, at), along] if i == 0 else [along, np.full(200, at)])
            for piece in range(0, 200, 25):  # drawn in dashes, like the many short lines of a plan
                cv2.polylines(photo, [(seen(line[piece:piece + 23]) * 16).round().astype(np.int32)], False, 20, 2, cv2.LINE_AA, 4)

    guess = corners + [[14, -9], [-12, 10], [9, 15], [-10, -12]]
    better = refine_corners(photo, guess)
    assert np.linalg.norm(better - corners, axis=1).max() < 5 < np.linalg.norm(guess - corners, axis=1).min()

    there = cv2.getPerspectiveTransform(np.float32(corners), np.float32(rim))
    unfold = find_relief(photo, there, (int(w), int(h)))
    pts = np.stack(np.meshgrid(np.linspace(150, w - 150, 12), np.linspace(150, h - 150, 9)), -1).reshape(-1, 2)
    folded = cv2.perspectiveTransform(seen(pts)[None].astype(np.float32), there)[0].astype(float)
    off = lambda q: np.sqrt((((q - q.mean(0)) - (pts - pts.mean(0))) ** 2).sum(1).mean())  # noqa: E731
    assert off(unfold(folded)) < 0.4 * off(folded)
    assert find_relief(np.full((1600, 2100), 200, np.uint8), there, (int(w), int(h))) is None  # nothing drawn


def test_a_bent_plan_without_dimensions_keeps_its_size():
    from scan2cad.reading.flatten import find_bend

    plan = measure(reading(jitter=3, dims=[]), draw(), 0.1, 100)
    rng, t = np.random.default_rng(4), np.linspace(0, 1, 20)
    plan.traces = []
    for at in np.linspace(0, 1, 9):  # every line leans its own way
        lean = rng.normal(0, 200, 2)
        plan.traces += [np.column_stack([at * 10000 + lean[0] * (t - 0.5), t * 8000]),
                        np.column_stack([t * 10000, at * 8000 + lean[1] * (t - 0.5)])]
    ends = np.array(plan.outline.exterior.coords)
    moved = find_bend(plan)(ends)
    for i in (0, 1):
        assert np.polyfit(ends[:, i], moved[:, i], 1)[0] == pytest.approx(1, abs=0.006)  # 0.96 and 0.98 when left to shrink


@pytest.mark.parametrize("shade", [0, 130])
def test_filled_walls_keep_both_faces(shade):
    img = draw()
    solid = np.zeros_like(img)
    cv2.fillPoly(solid, [np.int32([px(p) for p in ring]) for ring in (OUTLINE, LEFT, RIGHT)], 255)
    img[(solid > 0) & (img > shade)] = shade
    img = cv2.GaussianBlur(img, (0, 0), 1.5)
    plan = measure(reading(jitter=7), img, MM_PER_PX / 50, 50)
    # The pen stroke around the fill belongs to the wall, so its faces are about 10 mm further out than drawn.
    assert plan.outline.area / 1e6 == pytest.approx(80, abs=0.6)
    assert [r.shape.area / 1e6 for r in plan.rooms] == pytest.approx([41.81, 27.01], abs=0.45)


def test_many_dimensions_beat_the_note_of_a_resized_print():
    dims = [*GOOD_DIMS, (5650, (300, 4000), (5950, 4000)), (3650, (6050, 4000), (9700, 4000)), (7400, (300, 300), (300, 7700))]
    plan = measure(reading(areas=(None, None), dims=dims), draw(), MM_PER_PX / 50, 47)
    assert plan.scale_source == "dimensions" and plan.mm_per_px == pytest.approx(MM_PER_PX, rel=0.003)
    assert any("resized" in p for p in plan.problems)


def test_blueprints_are_read_as_dark_on_light(tmp_path):
    cv2.imwrite(str(tmp_path / "blue.png"), 255 - draw())
    assert np.array_equal(sheets.load(tmp_path / "blue.png").gray, draw())


def test_saved_plans_open_again_and_can_be_edited(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from scan2cad.cad import convert
    from scan2cad.cad.web import app as web

    write_cad(reading_with_swing(), tmp_path / "house")
    monkeypatch.setattr("sys.argv", ["convert", str(tmp_path / "house.d2c.json"), str(tmp_path / "again.dxf")])
    convert.main()
    assert (tmp_path / "again.dxf").stat().st_size == pytest.approx((tmp_path / "house.dxf").stat().st_size, rel=0.02)

    client = TestClient(web.app)
    saved = (tmp_path / "house.d2c.json").read_bytes()
    job = client.post("/api/convert", files={"file": ("house.d2c.json", saved)}).json()
    assert len(job["walls_meta"]) == 5 and not job["traced"] and sum(not c["construction"] for c in job["datum"]["constraints"]) == 2
    width = next(c for c in job["datum"]["constraints"] if c["values_mm"] == [10000])
    size = lambda j: [max(p[i] for w in j["walls_meta"] for p in (w["a"], w["b"])) - min(  # noqa: E731
        p[i] for w in j["walls_meta"] for p in (w["a"], w["b"])) for i in (0, 1)]
    before = size(job)
    url = f"/api/jobs/{job['id']}"
    wider = client.post(url + "/datum/edit", json={"op": "set_constraint_value", "id": width["id"], "value": "10.5 m"}).json()
    assert (size(wider)[0] - before[0]) * job["scale"]["sx"] == pytest.approx(500, abs=5)
    # A wall added by hand must not lose the dimensions or the room names.
    a, b = ([v / job["scale"]["sx"] for v in p] for p in ((0, 0), (0, 0)))
    x0, y0 = (min(p[i] for w in wider["walls_meta"] for p in (w["a"], w["b"])) for i in (0, 1))
    k = wider["scale"]["sx"]
    a, b = [x0, y0 + 5000 / k], [x0 + 5800 / k, y0 + 5000 / k]
    more = client.post(url + "/edit", json={"actions": [{"op": "add_wall", "x0": a[0], "y0": a[1], "x1": b[0], "y1": b[1],
                                                         "thickness_mm": 100}]}).json()
    assert len(more["walls_meta"]) > 5, more.get("edit_notes")
    assert sorted(c["values_mm"][0] for c in more["datum"]["constraints"] if not c["construction"]) == [8000, 10500]
    assert "RIGHT" in {r["name"] for r in more["rooms"]}
    assert len(client.post(url + "/undo").json()["walls_meta"]) == 5
    half = client.post(url + "/calibrate", json={"p1": [0, 0], "p2": [1000, 0], "mm": 500 * k}).json()
    assert half["scale"]["sx"] == pytest.approx(k / 2)
    assert client.get(url + "/drawing.dxf").status_code == 200
    everything = client.get(url + "/drawing.dwg").content
    walls = client.get(url + "/drawing.dwg?layers=wall_ext,wall_int").content
    assert everything[:6] == walls[:6] == b"AC1015" and len(walls) < len(everything)
    assert client.get(url + "/drawing.exe").status_code == 422
    assert client.post("/api/convert", files={"file": ("x.json", b'{"a": 1}')}).status_code == 422


def test_web_app_reads_a_sheet_with_the_chosen_model(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from scan2cad.cad.web import app as web

    monkeypatch.chdir(tmp_path)
    client = TestClient(web.app)
    ok, png = cv2.imencode(".png", draw())
    whole = sheets.view(sheets.Sheet(draw(), None))
    corner = lambda x, y: dict(zip("xy", whole.from_sheet(x, y)))  # noqa: E731
    box = (340, 440, 2460, 2160)
    crop = sheets.view(sheets.Sheet(draw(), None), box)
    drawing = {"title": "PLAN", "kind": "floor_plan", "top_left": corner(*box[:2]), "bottom_right": corner(*box[2:])}
    plan = map_points(reading(jitter=3, dims=GOOD_DIMS), crop.from_sheet)
    model = Scripted([{"text_top_points": "up", "paper_corners": [], "paper_size": "unknown"},
                      {"drawings": [drawing, {**drawing, "title": "COPY"}], "scale_denominator": None}] + [plan] * 4)
    monkeypatch.setattr(web.readers, "available", lambda: [{"spec": "test:one", "label": "Test"}])
    monkeypatch.setattr(web.readers, "open_model", lambda spec: model)
    send = lambda reader: client.post("/api/convert", files={"file": ("a.png", png.tobytes())}, data={"reader": reader})  # noqa: E731
    assert send("replay:/etc").status_code == 400
    answer = send("test:one")
    assert answer.status_code == 200, answer.text
    job = answer.json()
    assert [p["title"] for p in job["plans"]] == ["PLAN", "COPY"]
    assert len(job["walls_meta"]) == 5 and job["scale"]["source"] == "dimensions"
    assert client.get(f"/api/jobs/{job['id']}/residual.png").status_code == 200
    assert job["residual"]["explained_pct"] > 60
