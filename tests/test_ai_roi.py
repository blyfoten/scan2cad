"""Tests for AI region proposals.

None of these make a network call. They cover the parts that silently corrupt results when
wrong: coordinate conventions, the deskew frame mapping, caching (which is what keeps runs
reproducible), and degradation when no provider is configured.
"""

import json
import os

import numpy as np
import pytest

from scan2cad.ai_roi import (
    AIRegionProposer,
    RegionProposals,
    boxes_to_pixels,
    transform_boxes,
)
from scan2cad.preprocess import ImagePreprocessor


def test_parse_extracts_symbols_and_plan_region():
    text = """Here you go:
    {"plan_region": [0.1, 0.2, 0.8, 0.9],
     "excluded_regions": [{"kind": "title_block", "box": [0.85, 0.0, 1.0, 1.0]}],
     "symbols": [{"type": "door", "box": [0.3, 0.3, 0.4, 0.4]},
                 {"type": "window", "box": [0.5, 0.5, 0.52, 0.6]},
                 {"type": "sasquatch", "box": [0.0, 0.0, 0.1, 0.1]}]}"""
    r = AIRegionProposer._parse(text)

    assert r.plan_region == (0.1, 0.2, 0.8, 0.9)
    assert len(r.symbols_of("door")) == 1
    assert len(r.symbols_of("window")) == 1
    assert not r.symbols_of("sasquatch")  # unknown classes are dropped, not trusted
    assert r.excluded_regions[0]["kind"] == "title_block"


def test_parse_rescales_percentages():
    """A model that answers in percent must not produce boxes 100x too large."""
    r = AIRegionProposer._parse('{"symbols": [{"type": "door", "box": [10, 20, 30, 40]}]}')
    assert r.symbols_of("door")[0]["box"] == [0.1, 0.2, 0.3, 0.4]


def test_parse_survives_garbage():
    for junk in ["not json at all", "{broken", "", "{}"]:
        r = AIRegionProposer._parse(junk)
        assert isinstance(r, RegionProposals)
        assert r.symbols == []


def test_boxes_to_pixels_pads_and_clamps():
    boxes = [(0.5, 0.5, 0.6, 0.6)]
    (x0, y0, x1, y1), = boxes_to_pixels(boxes, (100, 200), pad_frac=0.5)
    # y: 0.5..0.6 of 100 = 50..60, padded by 50% of the 10px height -> 45..65
    assert (y0, y1) == (45, 65)
    # x: 0.5..0.6 of 200 = 100..120, padded by 10px -> 90..130
    assert (x0, x1) == (90, 130)

    # A box on the edge is clamped inside the image rather than going negative.
    (x0, y0, x1, y1), = boxes_to_pixels([(0.0, 0.0, 0.1, 0.1)], (100, 100), pad_frac=1.0)
    assert x0 >= 0 and y0 >= 0


def test_boxes_to_pixels_tolerates_inverted_corners():
    (x0, y0, x1, y1), = boxes_to_pixels([(0.8, 0.8, 0.2, 0.2)], (100, 100), pad_frac=0.0)
    assert x1 > x0 and y1 > y0


def test_transform_boxes_follows_the_deskew():
    """Regions are proposed pre-deskew; walls are vectorized post-deskew. They must agree."""
    matrix, new_w, new_h = ImagePreprocessor.rotation_matrix((100, 200), -10.0)
    before = [(90, 40, 110, 60)]
    after = transform_boxes(before, matrix, (new_h, new_w))

    assert len(after) == 1
    assert after[0] != before[0], "rotation had no effect on the region"
    x0, y0, x1, y1 = after[0]
    assert 0 <= x0 < x1 <= new_w and 0 <= y0 < y1 <= new_h


def test_transform_boxes_is_identity_without_deskew():
    boxes = [(10, 20, 30, 40)]
    assert transform_boxes(boxes, None, (100, 100)) == boxes


def test_cache_round_trip_keeps_runs_reproducible(tmp_path):
    proposer = AIRegionProposer(cache_dir=str(tmp_path))
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    key = proposer.image_key(image)

    assert proposer.load_cached(key) is None
    original = RegionProposals(
        plan_region=(0.1, 0.1, 0.9, 0.9),
        symbols=[{"type": "door", "box": [0.2, 0.2, 0.3, 0.3]}],
        source="model",
    )
    proposer.store(key, original)

    restored = proposer.load_cached(key)
    assert restored is not None
    assert restored.plan_region == (0.1, 0.1, 0.9, 0.9)
    assert restored.symbols_of("door") == original.symbols_of("door")


def test_image_key_is_content_addressed():
    a = np.zeros((16, 16, 3), dtype=np.uint8)
    b = a.copy()
    b[0, 0] = 255
    assert AIRegionProposer.image_key(a) == AIRegionProposer.image_key(a.copy())
    assert AIRegionProposer.image_key(a) != AIRegionProposer.image_key(b)


def test_propose_without_provider_degrades_quietly(tmp_path):
    """No key means the geometric path runs alone, not that a conversion fails."""
    proposer = AIRegionProposer(gemini_api_key="", openai_api_key="", cache_dir=str(tmp_path))
    assert not proposer.is_available()

    result = proposer.propose(np.zeros((16, 16, 3), dtype=np.uint8))
    assert result.is_empty()
    assert result.source == "unavailable"


def test_cached_result_is_used_without_a_provider(tmp_path):
    """A cached drawing replays identically even with no credentials present."""
    proposer = AIRegionProposer(gemini_api_key="", openai_api_key="", cache_dir=str(tmp_path))
    image = np.full((16, 16, 3), 7, dtype=np.uint8)
    proposer.store(
        proposer.image_key(image),
        RegionProposals(symbols=[{"type": "door", "box": [0.1, 0.1, 0.2, 0.2]}], source="model"),
    )

    result = proposer.propose(image)
    assert len(result.symbols_of("door")) == 1


def test_content_mask_keeps_plan_and_drops_excluded():
    from scan2cad.ai_roi import build_content_mask

    mask = build_content_mask((100, 100), plan_region_px=(10, 10, 90, 90),
                              excluded_px=[(60, 60, 80, 80)])
    assert mask[50, 50] == 255      # inside the plan
    assert mask[5, 5] == 0          # outside the plan
    assert mask[70, 70] == 0        # inside an excluded box


def test_content_mask_defaults_to_everything():
    from scan2cad.ai_roi import build_content_mask

    assert (build_content_mask((20, 20)) == 255).all()


def test_apply_content_mask_restricts_geometry():
    from scan2cad.ai_roi import apply_content_mask, build_content_mask

    geometry = np.zeros((100, 100), dtype=np.uint8)
    geometry[20:80, 20:80] = 255        # the plan
    geometry[85:95, 10:90] = 255        # a title block
    binary = geometry.copy()

    mask = build_content_mask((100, 100), plan_region_px=(10, 10, 82, 82))
    masked_geom, masked_bin, meta = apply_content_mask(geometry, binary, mask)

    assert meta["applied"] is True
    assert masked_geom[90, 50] == 0, "title block survived the crop"
    assert masked_geom[50, 50] == 255, "plan geometry was removed"
    assert meta["discarded_geometry_px"] > 0


def test_apply_content_mask_refuses_a_destructive_crop():
    """A confidently wrong region box must not delete the drawing before vectorization."""
    from scan2cad.ai_roi import apply_content_mask, build_content_mask

    geometry = np.zeros((100, 100), dtype=np.uint8)
    geometry[20:80, 20:80] = 255
    binary = geometry.copy()

    # A box covering a corner far from the actual plan.
    mask = build_content_mask((100, 100), plan_region_px=(0, 0, 12, 12))
    masked_geom, masked_bin, meta = apply_content_mask(geometry, binary, mask)

    assert meta["applied"] is False
    assert "discard" in meta["reason"]
    assert (masked_geom == geometry).all(), "geometry was modified despite refusing the crop"
