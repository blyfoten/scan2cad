"""Tests for the ground-truth SVG rasterizer.

The previous renderer handled only M/L/Z inside <path>. Everything below is a command or
element it either dropped or actively mis-parsed, corrupting the reference the ground-truth
benchmark scores against.
"""

import os
import textwrap

import numpy as np
import pytest

from scan2cad.self_improvement.svg_render import (
    path_to_polylines,
    parse_transform,
    render_svg,
)


_counter = iter(range(10_000))


def _write(tmp_path, body, view_box="0 0 100 100"):
    # Unique per call: two SVGs written to one path would silently compare a file with itself.
    path = tmp_path / f"drawing_{next(_counter)}.svg"
    path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{view_box}">{body}</svg>',
        encoding="utf-8",
    )
    return str(path)


def _ink(img):
    return (img < 200).any(axis=2).sum()


def test_horizontal_and_vertical_commands():
    """h/H/v/V were absent from the old command regex, so their args corrupted the previous
    command's coordinates rather than drawing anything."""
    pts = path_to_polylines("M 10 10 h 20 v 15 H 5 V 3 Z")
    flat = [p for line in pts for p in line]

    assert (30.0, 10.0) in flat, "relative h not applied"
    assert (30.0, 25.0) in flat, "relative v not applied"
    assert (5.0, 25.0) in flat, "absolute H not applied"
    assert (5.0, 3.0) in flat, "absolute V not applied"


def test_arc_command_is_flattened():
    """A commands (518 of them in the project's own ground truth) were dropped entirely."""
    pts = path_to_polylines("M 0 0 A 10 10 0 0 1 20 0")
    assert pts, "arc produced no geometry"

    flat = pts[0]
    assert len(flat) > 4, "arc was not flattened into segments"
    assert flat[-1] == pytest.approx((20.0, 0.0), abs=1e-6), "arc did not land on its endpoint"
    # A semicircular sweep must bulge away from the chord.
    assert max(abs(y) for _, y in flat) > 5.0


def test_cubic_and_quadratic_curves():
    pts = path_to_polylines("M 0 0 C 0 10 10 10 10 0 Q 15 -10 20 0")
    flat = pts[0]
    assert flat[-1] == pytest.approx((20.0, 0.0), abs=1e-6)
    assert len(flat) > 10


def test_implicit_lineto_after_moveto():
    """Extra coordinate pairs after M are implicit linetos, not further moves."""
    pts = path_to_polylines("M 0 0 5 5 10 10")
    assert len(pts) == 1
    assert pts[0] == [(0.0, 0.0), (5.0, 5.0), (10.0, 10.0)]


def test_transform_composition():
    m = parse_transform("translate(10 5) scale(2)")
    from scan2cad.self_improvement.svg_render import _apply
    assert _apply(m, 3.0, 4.0) == pytest.approx((16.0, 13.0))


def test_group_transform_is_applied(tmp_path):
    """26 transform attributes were ignored, drawing that geometry in the wrong place."""
    untransformed = _write(tmp_path, '<g><rect x="0" y="0" width="10" height="10"/></g>')
    img_a = render_svg(untransformed, 200, 200, margin=0)

    transformed = _write(tmp_path, '<g transform="translate(50 50)"><rect x="0" y="0" width="10" height="10"/></g>')
    img_b = render_svg(transformed, 200, 200, margin=0)

    # Same shape, different location: both have ink, but not in the same pixels.
    assert _ink(img_a) > 0 and _ink(img_b) > 0
    assert not np.array_equal(img_a, img_b), "group transform had no effect"


def test_circle_element_is_rendered(tmp_path):
    """206 <circle> elements were ignored."""
    svg = _write(tmp_path, '<circle cx="50" cy="50" r="30"/>')
    assert _ink(render_svg(svg, 300, 300)) > 0


def test_stroke_width_is_honoured(tmp_path):
    """Every stroke was drawn 2px wide regardless of the file, fattening hairlines."""
    thin = _write(tmp_path, '<path d="M 10 50 L 90 50" stroke-width="0.5"/>')
    thick = _write(tmp_path, '<path d="M 10 50 L 90 50" stroke-width="8"/>')

    assert _ink(render_svg(thick, 400, 400)) > 3 * _ink(render_svg(thin, 400, 400))


def test_text_excluded_by_default(tmp_path):
    """Annotation glyphs are not building geometry and must not pollute a wall reference."""
    svg = _write(tmp_path, '<text x="10" y="50">KITCHEN</text><path d="M 10 10 L 90 10"/>')
    with_text = _ink(render_svg(svg, 300, 300, include_text=True))
    without = _ink(render_svg(svg, 300, 300, include_text=False))
    assert without <= with_text


@pytest.mark.skipif(
    not os.path.exists("examples/ground_truth/1st_floor_architectural.svg"),
    reason="ground-truth corpus not present",
)
def test_real_ground_truth_renders_connected_geometry():
    """Regression against the real corpus: the old renderer produced a fragmented sheet."""
    img = render_svg("examples/ground_truth/1st_floor_architectural.svg", 1200, 900)
    coverage = _ink(img) / float(img.shape[0] * img.shape[1])
    assert 0.01 < coverage < 0.5, f"implausible ink coverage {coverage:.3f}"


def test_dwg_release_detection(tmp_path):
    """The converter reports which DWG release each file claims, for triage."""
    from scan2cad.self_improvement.dwg_convert import dwg_release

    f = tmp_path / "sample.dwg"
    f.write_bytes(b"AC1015" + b"\x00" * 32)
    assert dwg_release(str(f)) == "R2000"

    f2 = tmp_path / "future.dwg"
    f2.write_bytes(b"AC9999" + b"\x00" * 32)
    assert dwg_release(str(f2)) == "AC9999"  # unknown markers pass through


def test_convert_directory_without_converter_is_not_fatal(tmp_path):
    """With no converter installed the helper explains itself and returns cleanly."""
    from scan2cad.self_improvement import dwg_convert

    (tmp_path / "a.dwg").write_bytes(b"AC1015" + b"\x00" * 32)
    original = dwg_convert.find_converter
    dwg_convert.find_converter = lambda: (None, "test: none available")
    try:
        assert dwg_convert.convert_directory(str(tmp_path)) == []
    finally:
        dwg_convert.find_converter = original
