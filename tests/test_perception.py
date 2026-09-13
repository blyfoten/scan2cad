"""Tests for the perception backends that do not need a provider, a key or the network.

`ModelBackend` is exercised through its cache: writing a response file and then observing the
matching image drives the whole parse-and-convert path with no API call, which is also exactly
how a repeated corpus run behaves.
"""

from __future__ import annotations


import cv2
import numpy as np
import pytest

from scan2cad.models import Point2D
from scan2cad.observation import ObsClass, ObservedSegment, ObservedText
from scan2cad import standards
from scan2cad.perception import BACKENDS, CVBackend, ModelBackend, PdfVectorBackend


def blank_sheet(path, width=400, height=300):
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (40, 40), (width - 40, height - 40), (0, 0, 0), 6)
    cv2.imwrite(str(path), image)
    return str(path)


def test_every_backend_is_registered_under_its_own_name():
    assert BACKENDS["cv"] is CVBackend
    assert BACKENDS["pdf_vector"] is PdfVectorBackend
    assert BACKENDS["model"] is ModelBackend
    for name, cls in BACKENDS.items():
        assert cls.name == name


def test_pdf_backend_declines_a_non_pdf_without_raising():
    observation = PdfVectorBackend().observe("not-a-file.png")
    assert observation.segments == []
    assert "not a PDF" in observation.meta["error"]


def test_model_backend_without_a_key_reports_why(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    backend = ModelBackend(cache_dir=str(tmp_path / "cache"))
    observation = backend.observe(blank_sheet(tmp_path / "sheet.png"))

    assert not backend.is_available()
    assert "API_KEY" in observation.meta["error"]
    # A backend that cannot run still reports the frame it was asked about.
    assert observation.width == 400 and observation.height == 300


def test_model_backend_missing_file_is_a_result_not_an_exception(tmp_path):
    observation = ModelBackend(cache_dir=str(tmp_path)).observe(str(tmp_path / "absent.png"))
    assert "could not load" in observation.meta["error"]


# -- the parse-and-convert path, driven through the cache -----------------------------------


@pytest.fixture
def cached_model_backend(tmp_path, monkeypatch):
    """A ModelBackend whose next `observe` will hit a response we wrote ourselves."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    sheet = blank_sheet(tmp_path / "sheet.png")
    backend = ModelBackend(cache_dir=str(tmp_path / "cache"))

    from scan2cad.preprocess import ImagePreprocessor

    image = ImagePreprocessor(deskew=False).load_image(sheet)

    def store(payload):
        backend._store(backend._cache_key(image), payload)
        return backend.observe(sheet)

    return store


def test_model_response_becomes_observations(cached_model_backend):
    observation = cached_model_backend({
        "_model": "gpt-6-astra",
        "building_width_mm": 12000,
        "plot_scale": 100,
        "walls": [
            {"a": [0.0, 0.0], "b": [1.0, 0.0], "thickness_mm": 250},
            {"a": [1.0, 0.0], "b": [1.0, 1.0], "thickness_mm": 120},
        ],
        "dimension_lines": [{"a": [0.0, 0.9], "b": [1.0, 0.9], "value_mm": 12000, "text": "12000"}],
        "symbols": [{"type": "door", "box": [0.1, 0.1, 0.2, 0.2]}],
        "rooms": [{"name": "SOV", "at": [0.5, 0.5]}],
    })

    walls = observation.of_class(ObsClass.WALL)
    assert len(walls) == 2
    assert len(observation.of_class(ObsClass.DIMENSION_LINE)) == 1
    assert observation.symbols[0].kind == "door"
    assert observation.meta["model"] == "gpt-6-astra"
    assert observation.meta["cached"] is True

    # The model reports thickness in real millimetres, so it is only convertible to pixels once
    # a scale exists. 12000 mm across 400 px is 30 mm/px, making a 250 mm wall 8.3 px.
    assert observation.mm_per_pixel == pytest.approx(30.0, rel=0.01)
    assert walls[0].width_px == pytest.approx(250.0 / 30.0, rel=0.01)


def test_model_backend_reports_no_scale_when_it_cannot_derive_one(cached_model_backend):
    """Without a building width there is no scale, and inventing one hides the worst error."""
    observation = cached_model_backend({
        "building_width_mm": None,
        "walls": [{"a": [0.0, 0.0], "b": [1.0, 0.0], "thickness_mm": 250}],
    })
    assert observation.mm_per_pixel is None
    assert observation.meta["scale_known"] is False


def test_degenerate_and_malformed_entries_are_dropped(cached_model_backend):
    observation = cached_model_backend({
        "building_width_mm": 12000,
        "walls": [
            {"a": [0.0, 0.0], "b": [1.0, 0.0], "thickness_mm": 250},
            {"a": [0.5, 0.5], "b": [0.5, 0.5], "thickness_mm": 120},     # zero length
            {"a": "nonsense", "b": [1.0, 1.0]},
            {"b": [1.0, 1.0]},                                            # missing endpoint
            "not a dict",
        ],
        "symbols": [{"type": "door", "box": [0.1, 0.1]}],                 # malformed box
    })
    assert len(observation.of_class(ObsClass.WALL)) == 1
    assert observation.symbols == []


def test_coordinates_given_in_percent_are_rescaled(cached_model_backend):
    """Models answer in percent often enough that tolerating it is cheaper than re-prompting."""
    observation = cached_model_backend({
        "building_width_mm": 12000,
        "walls": [{"a": [0.0, 0.0], "b": [100.0, 0.0], "thickness_mm": 250}],
    })
    wall = observation.of_class(ObsClass.WALL)[0]
    assert wall.p1.x == pytest.approx(400.0)


def test_a_corrupt_cache_file_does_not_crash_the_run(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    sheet = blank_sheet(tmp_path / "sheet.png")
    backend = ModelBackend(cache_dir=str(tmp_path / "cache"))

    from scan2cad.preprocess import ImagePreprocessor

    key = backend._cache_key(ImagePreprocessor(deskew=False).load_image(sheet))
    (tmp_path / "cache").mkdir(parents=True, exist_ok=True)
    (tmp_path / "cache" / f"{key}.json").write_text("{ this is not json", encoding="utf-8")

    observation = backend.observe(sheet)
    assert "API_KEY" in observation.meta["error"]      # falls through to the live path, not a crash


def test_prompt_version_partitions_the_cache(tmp_path):
    backend = ModelBackend(cache_dir=str(tmp_path))
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    from scan2cad import perception

    key = backend._cache_key(image)
    assert key.startswith(perception.PROMPT_VERSION + "_")


# -- plot scale inference -------------------------------------------------------------------


def test_plot_scale_is_inferred_from_dimension_strings():
    """A 3000 mm dimension drawn across 60 mm of paper is a 1:50 sheet."""
    from scan2cad.pdf_vector import PT_TO_MM

    length_pt = 60.0 / PT_TO_MM
    segments, texts = [], []
    for index, (value, y) in enumerate([(3000.0, 100.0), (3000.0, 200.0)]):
        segments.append(ObservedSegment(p0=Point2D(0, y), p1=Point2D(length_pt, y),
                                        width_px=0.2, obs_class=ObsClass.DIMENSION_LINE))
        texts.append(ObservedText(text=str(int(value)),
                                  position=Point2D(length_pt / 2, y - 5), value_mm=value))

    assert PdfVectorBackend._infer_plot_scale(segments, texts) == 50


def test_plot_scale_inference_declines_rather_than_guessing():
    """Nothing within 10% of a standard ratio means the ratio stays unknown.

    A wrong ratio scales the whole drawing while leaving it looking entirely reasonable, so
    returning None here is the useful answer. The value below implies roughly 1:35, which sits
    in the reject band between 1:25 and 1:50.
    """
    from scan2cad.pdf_vector import PT_TO_MM

    length_pt = 100.0
    value_mm = 35.0 * length_pt * PT_TO_MM
    segments, texts = [], []
    for y in (100.0, 200.0):
        segments.append(ObservedSegment(p0=Point2D(0, y), p1=Point2D(length_pt, y),
                                        width_px=0.2, obs_class=ObsClass.DIMENSION_LINE))
        texts.append(ObservedText(text=str(int(value_mm)),
                                  position=Point2D(50, y - 5), value_mm=value_mm))

    assert PdfVectorBackend._infer_plot_scale(segments, texts) is None


def test_plot_scale_inference_needs_more_than_one_dimension():
    segment = ObservedSegment(p0=Point2D(0, 0), p1=Point2D(100, 0),
                              width_px=0.2, obs_class=ObsClass.DIMENSION_LINE)
    text = ObservedText(text="3000", position=Point2D(50, 5), value_mm=3000.0)
    assert PdfVectorBackend._infer_plot_scale([segment], [text]) is None


# -- wall face geometry ---------------------------------------------------------------------


def _face(x0, y0, x1, y1, width=0.7):
    return ObservedSegment(p0=Point2D(x0, y0), p1=Point2D(x1, y1),
                           width_px=width, obs_class=ObsClass.WALL)


def test_collinear_faces_are_rejoined_across_bucket_boundaries():
    """The path reader emits a segment per polyline vertex, so one face arrives in pieces.

    Bucketing the offset by rounding splits a line wherever it straddles a bucket edge -- the
    regression this pins -- so the pieces must be clustered, not rounded.
    """
    from scan2cad.perception import merge_collinear_faces

    pieces = [_face(0, 10.04, 50, 10.04), _face(50, 10.06, 100, 10.06),
              _face(100, 10.05, 150, 10.05)]
    merged = merge_collinear_faces(pieces)

    assert len(merged) == 1
    assert merged[0].length_px == pytest.approx(150.0)


def test_a_real_opening_is_not_bridged_when_rejoining_faces():
    from scan2cad.perception import merge_collinear_faces

    # A doorway is far wider than drafting fragmentation, so the gap has to survive.
    merged = merge_collinear_faces([_face(0, 10, 50, 10), _face(75, 10, 150, 10)])
    assert len(merged) == 2


def test_wall_faces_pair_into_a_centreline_with_measured_thickness():
    from scan2cad.perception import pair_wall_faces

    faces = [_face(0, 100, 200, 100), _face(0, 105, 200, 105)]
    pairs, unpaired = pair_wall_faces(faces)

    assert len(pairs) == 1 and not unpaired
    assert pairs[0].thickness == pytest.approx(5.0)
    assert pairs[0].p0.y == pytest.approx(102.5)      # centreline, not either face


def test_a_face_is_consumed_by_only_one_partner():
    """Without consumption a run of parallel walls chains into a cascade of false pairs."""
    from scan2cad.perception import pair_wall_faces

    faces = [_face(0, 100, 200, 100), _face(0, 105, 200, 105), _face(0, 110, 200, 110)]
    pairs, unpaired = pair_wall_faces(faces)

    assert len(pairs) == 1
    assert len(unpaired) == 1


def test_plot_scale_is_recovered_from_wall_thicknesses_alone():
    """No dimension string exists anywhere in the corpus text layer, so the walls are the
    reference: only one ratio turns the measured gaps into thicknesses a wall is built at."""
    from scan2cad.perception import vote_plot_scale
    from scan2cad.pdf_vector import PT_TO_MM

    # 120 and 250 mm walls as plotted at 1:100, in points.
    thicknesses = [120.0 / (PT_TO_MM * 100)] * 8 + [250.0 / (PT_TO_MM * 100)] * 4
    ranked = vote_plot_scale(thicknesses, standards.PLOT_SCALES)

    assert ranked[0][0] == 100
    assert ranked[0][1] == pytest.approx(1.0)
    # 1:50 puts every wall within tolerance too -- 60 mm sits 10 mm from the 70 mm partition --
    # so it ties on hit count and is separated only by landing less exactly.
    assert ranked[1][1] == pytest.approx(1.0)
    assert ranked[1][0] != 100
