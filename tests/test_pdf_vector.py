"""Tests for direct vector-PDF to DXF conversion.

Most architectural PDFs are CAD plots rather than scans: the original geometry is still in the
file, so reconstructing it from pixels would discard exact coordinates and then guess them back.
These cover the decision of which path an input takes, and the coordinate conversion.
"""

import os

import ezdxf
import pytest

pymupdf = pytest.importorskip("pymupdf")

from scan2cad.pdf_vector import PT_TO_MM, classify_pdf, convert, detect_plot_scale


def _make_vector_pdf(path, width_pt=1684, height_pt=1191, lines=400, text=None):
    doc = pymupdf.open()
    page = doc.new_page(width=width_pt, height=height_pt)
    for i in range(lines):
        y = 20 + (i % 200) * 5
        page.draw_line(pymupdf.Point(20, y), pymupdf.Point(width_pt - 20, y))
    if text:
        page.insert_text(pymupdf.Point(60, height_pt - 60), text, fontsize=10)
    doc.save(path)
    doc.close()
    return path


def test_detect_plot_scale_reads_architectural_ratios():
    assert detect_plot_scale("SKALA 1:50   NUMMER E631:01") == 50
    assert detect_plot_scale("Scale 1/100") == 100
    assert detect_plot_scale("no ratio here") is None
    # 1:1 and 1:5000 are not plausible architectural plot scales.
    assert detect_plot_scale("1:1") is None
    assert detect_plot_scale("1:5000") is None


def test_classify_identifies_a_vector_plot(tmp_path):
    pdf = _make_vector_pdf(str(tmp_path / "vector.pdf"), text="SKALA 1:50")
    profile = classify_pdf(pdf)

    assert profile.is_vector
    assert profile.vector_paths >= 200
    assert profile.plot_scale == 50
    w, h = profile.page_size_mm
    assert w == pytest.approx(594, abs=1)      # A2 landscape
    assert h == pytest.approx(420, abs=1)


def test_classify_identifies_a_raster_scan(tmp_path):
    """A page whose content is one big image must go to the CV pipeline, not this one."""
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    pix = pymupdf.Pixmap(pymupdf.csGRAY, pymupdf.IRect(0, 0, 400, 560))
    pix.clear_with(200)
    page.insert_image(page.rect, pixmap=pix)
    scan = str(tmp_path / "scan.pdf")
    doc.save(scan)
    doc.close()

    profile = classify_pdf(scan)
    assert not profile.is_vector
    assert profile.raster_coverage > 0.5


def test_convert_applies_plot_scale_to_real_world_units(tmp_path):
    """A 1684pt page at 1:50 is 594mm of paper and 29.7m of building."""
    pdf = _make_vector_pdf(str(tmp_path / "plan.pdf"))
    out = str(tmp_path / "plan.dxf")

    res = convert(pdf, out, plot_scale=50, unit="m")

    assert res["polylines"] > 0
    assert res["units_per_point"] == pytest.approx(PT_TO_MM * 50 / 1000.0)

    doc = ezdxf.readfile(out)
    xs = [p[0] for e in doc.modelspace().query("LWPOLYLINE") for p in e.get_points("xy")]
    assert max(xs) == pytest.approx(1664 * PT_TO_MM * 50 / 1000.0, rel=0.01)
    assert doc.units == ezdxf.units.M


def test_convert_flips_y_into_cad_orientation(tmp_path):
    """PDF measures y downward from the top; CAD measures it upward from the bottom."""
    doc = pymupdf.open()
    page = doc.new_page(width=200, height=100)
    page.draw_line(pymupdf.Point(10, 10), pymupdf.Point(190, 10))   # near the PDF top
    for i in range(300):
        page.draw_line(pymupdf.Point(10, 90), pymupdf.Point(190, 90))
    pdf = str(tmp_path / "flip.pdf")
    doc.save(pdf)
    doc.close()

    out = str(tmp_path / "flip.dxf")
    convert(pdf, out, plot_scale=1, unit="mm")

    dxf = ezdxf.readfile(out)
    ys = [p[1] for e in dxf.modelspace().query("LWPOLYLINE") for p in e.get_points("xy")]
    # The line drawn near the PDF top must end up near the CAD top, not the bottom.
    assert max(ys) == pytest.approx((100 - 10) * PT_TO_MM, rel=0.02)
