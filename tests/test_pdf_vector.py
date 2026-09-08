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


def test_convert_defaults_to_millimetres(tmp_path):
    """Architectural CAD is drawn in mm; a drawing handed over in metres reads 1000x too small."""
    pdf = _make_vector_pdf(str(tmp_path / "mm.pdf"), width_pt=1684, height_pt=1191)
    out = str(tmp_path / "mm.dxf")

    res = convert(pdf, out, plot_scale=50)          # no unit given

    assert res["unit"] == "mm"
    assert res["units_per_point"] == pytest.approx(PT_TO_MM * 50)
    doc = ezdxf.readfile(out)
    assert doc.units == ezdxf.units.MM
    xs = [p[0] for e in doc.modelspace().query("LWPOLYLINE") for p in e.get_points("xy")]
    # A 594mm A2 sheet at 1:50 spans 29.7 m, i.e. ~29700 mm.
    assert max(xs) == pytest.approx(29_000, rel=0.05)


def test_implied_building_size_flags_a_wrong_plot_scale(tmp_path):
    """A sheet set for one house mixes 1:50 plans with 1:20 details; a blanket ratio is a trap."""
    from scan2cad.pdf_vector import implied_building_size

    # One 400pt run inside the drawing area: 141mm of paper.
    doc = pymupdf.open()
    page = doc.new_page(width=1684, height=1191)
    page.draw_line(pymupdf.Point(100, 200), pymupdf.Point(500, 200))
    pdf = str(tmp_path / "detail.pdf")
    doc.save(pdf)
    doc.close()

    assert implied_building_size(pdf, 50) == pytest.approx(0.4 * 17.64, rel=0.05)   # ~7 m at 1:50
    assert implied_building_size(pdf, 20) == pytest.approx(0.4 * 7.06, rel=0.05)    # ~2.8 m at 1:20


def test_calibration_corrects_a_plot_that_is_not_at_nominal_scale(tmp_path):
    """Sheets plotted 'to fit' land a fraction of a percent off, invisible on paper.

    The real corpus was plotted at 99.9241% of nominal, so a 5000 mm dimension converted at a
    nominal 1:100 measured 5003.80. One measured dimension corrects the whole sheet.
    """
    pdf = _make_vector_pdf(str(tmp_path / "off.pdf"), width_pt=1684, height_pt=1191)

    plain = convert(pdf, str(tmp_path / "plain.dxf"), plot_scale=100, unit="mm")
    calibrated = convert(
        pdf, str(tmp_path / "cal.dxf"), plot_scale=100, unit="mm",
        calibration=5000.0 / 5003.7988,
    )

    assert calibrated["effective_scale"] == pytest.approx(99.92406, abs=1e-4)
    ratio = calibrated["units_per_point"] / plain["units_per_point"]
    assert ratio == pytest.approx(5000.0 / 5003.7988, rel=1e-9)

    def span(path):
        doc = ezdxf.readfile(path)
        xs = [p[0] for e in doc.modelspace().query("LWPOLYLINE") for p in e.get_points("xy")]
        return max(xs) - min(xs)

    # Every coordinate scales by the same factor: calibration is a pure similarity transform.
    assert span(str(tmp_path / "cal.dxf")) == pytest.approx(
        span(str(tmp_path / "plain.dxf")) * 5000.0 / 5003.7988, rel=1e-9
    )
