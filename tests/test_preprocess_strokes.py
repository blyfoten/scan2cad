"""Regression tests for thin-stroke survival through binarization.

Architectural prints are frequently 3000+ px wide with 1-2 px linework. The binarizer
used to finish with a 2x2 MORPH_OPEN, which erases any stroke thinner than the kernel:
on Typritning_A-40-1-110.jpg that removed 68% of the ink and collapsed the geometry mask
to 0.038% of the sheet, so the drawing was gone before vectorization ran.
"""

import numpy as np
import cv2

from scan2cad.preprocess import ImagePreprocessor


def _hairline_sheet(width=1600, height=1200):
    """A white sheet with 1px-wide black linework, like a high-resolution CAD print."""
    img = np.ones((height, width), dtype=np.uint8) * 255
    cv2.rectangle(img, (100, 100), (width - 100, height - 100), 0, 1)
    # Interior partitions, at the density of a real floor plan rather than a bare box.
    for x in range(300, width - 100, 250):
        cv2.line(img, (x, 100), (x, height - 100), 0, 1)
    for y in range(300, height - 100, 220):
        cv2.line(img, (100, y), (width - 100, y), 0, 1)
    return img


def _drawn_ink(sheet):
    return (sheet < 128).sum()


def test_hairline_strokes_survive_binarization():
    """A one-pixel wall line must still be present after binarize()."""
    sheet = _hairline_sheet()
    binary = ImagePreprocessor(deskew=False).binarize(sheet)

    kept = (binary > 0).sum() / max(1, _drawn_ink(sheet))
    # The 2x2 opening kept ~32% of the ink on a real sheet. Most of it should survive.
    assert kept > 0.8, f"binarize() destroyed hairline strokes: only {100 * kept:.1f}% of ink survived"


def test_geometry_mask_survives_on_hairline_sheet():
    """The geometry/text split must still find structure in hairline linework."""
    pre = ImagePreprocessor(deskew=False)
    sheet = _hairline_sheet()
    binary = pre.binarize(sheet)
    geometry_mask, _ = pre.separate_text_and_geometry(binary)

    kept = (geometry_mask > 0).sum() / max(1, _drawn_ink(sheet))
    coverage = (geometry_mask > 0).mean()
    assert kept > 0.5, f"geometry mask kept only {100 * kept:.1f}% of the drawn linework"
    # MetricEvaluator treats anything under 0.4% of the sheet as a collapsed reference.
    assert coverage > 0.004, f"geometry mask collapsed to {100 * coverage:.4f}% of the sheet"


def test_despeckle_drops_isolated_noise():
    """Isolated specks go; connected strokes stay."""
    pre = ImagePreprocessor(deskew=False)
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.line(mask, (20, 100), (180, 100), 255, 1)  # a real 1px stroke
    rng = np.random.default_rng(0)
    for y, x in rng.integers(0, 199, size=(40, 2)):
        if abs(int(y) - 100) > 3:
            mask[int(y), int(x)] = 255  # single-pixel speck

    cleaned = pre.despeckle(mask)

    stroke_before = (mask[100, 20:180] > 0).sum()
    stroke_after = (cleaned[100, 20:180] > 0).sum()
    assert stroke_after == stroke_before, "despeckle eroded a continuous stroke"
    assert (cleaned > 0).sum() < (mask > 0).sum(), "despeckle removed no noise"
