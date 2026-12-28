"""The reading step on a drawn-to-order plan, with the model's answer made up from known geometry."""

import json
import math
import random

import cv2
import numpy as np
import pytest

from realbench.score import Lines, load_reference, read_dxf, score
from scan2cad.reading import models, sheet as sheets
from scan2cad.reading.measure import measure
from scan2cad.reading.output import write_dxf
from scan2cad.reading.pipeline import read_sheet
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


def write_reference(path):
    path.write_text(json.dumps({
        "name": "test", "outline": OUTLINE, "voids": [{"outer": LEFT, "holes": []}, {"outer": RIGHT, "holes": []}],
        "openings": [{"kind": "door", "box": [5950, 3000, 6050, 3900]}, {"kind": "window", "box": [2000, 0, 3200, 300]}],
        "rooms": []}))
    return load_reference(path)


def test_dxf_scores_full_marks_against_its_own_geometry(tmp_path):
    ref = write_reference(tmp_path / "ref.json")
    write_dxf(measure(reading(jitter=5), draw(), MM_PER_PX / 50, 50), tmp_path / "a.dxf")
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
