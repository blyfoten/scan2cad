"""Scale and dimension recognition, OCR extraction, and real-world unit calibration."""

from __future__ import annotations
import re
import math
from typing import List, Tuple, Dict, Any, Optional
import numpy as np
import cv2

from scan2cad.models import (
    Point2D,
    LineSegment,
    DimensionAnnotation,
    ScaleInfo,
    UnitType,
)


_EASYOCR_READER = None

def _get_ocr_reader():
    global _EASYOCR_READER
    if _EASYOCR_READER is None:
        try:
            import easyocr
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _EASYOCR_READER = easyocr.Reader(["en"], gpu=False, verbose=False)
        except Exception:
            _EASYOCR_READER = False
    return _EASYOCR_READER if _EASYOCR_READER is not False else None


class ScaleAndDimensionAnalyzer:
    """Analyzes floor plan dimensions, extracts scale from OCR, and performs unit calibration."""

    # Regex patterns for architectural dimensions
    # Metric: e.g., 3.50, 4.25m, 3500, 3500mm, 280cm
    METRIC_PATTERN = re.compile(
        r"(?:^|\s)(?P<val>\d{1,4}(?:[.,]\d{1,3})?)\s*(?P<unit>m|mm|cm)?(?:\s|$)",
        re.IGNORECASE,
    )
    # Imperial: e.g., 12'-6", 14' 8", 10'
    IMPERIAL_PATTERN = re.compile(
        r"(?:^|\s)(?P<ft>\d{1,3})['’]\s*(?:(?P<inch>\d{1,2}(?:\.\d+)?|\d+/\d+)[\"”]?)?",
        re.IGNORECASE,
    )
    # A scale is only believable if it implies a building of a believable size, and readings
    # taken from the same sheet have to agree with one another.
    MIN_PLAN_SPAN_M = 3.0
    MAX_PLAN_SPAN_M = 80.0
    AGREEMENT_FRACTION = 0.25

    # Scale bar / scale ratio: e.g., 1:100, 1:50, 1/100
    SCALE_RATIO_PATTERN = re.compile(
        r"scale\s*[:=]?\s*1\s*[:/]\s*(?P<ratio>\d{2,4})",
        re.IGNORECASE,
    )

    def __init__(self, default_units: UnitType = UnitType.METERS):
        self.default_units = default_units

    # A dimension annotation is its own text run: the number, optionally a unit, nothing else.
    # Matching a number *inside* a longer string is what turned the component codes on the
    # corpus sheets into dimensions -- "VP 860" became 8.6 m, "ST 6" became 6 m, "GVF 13"
    # became 13 m -- and those false readings then drove the scale estimate.
    STRICT_METRIC = re.compile(
        r"^(?P<val>\d{1,5}(?:[.,]\d{1,3})?)\s*(?P<unit>mm|cm|m)?$",
        re.IGNORECASE,
    )
    # Swedish component codes, which look like dimensions and are not: door and window
    # modulmatt such as "10/21", "10/21-15", "11/15 F". They do carry real sizes, but they
    # describe a component rather than annotating a distance, so they are not dimensions.
    MODULMATT_CODE = re.compile(r"^\d{1,2}\s*/\s*\d{1,2}\b")

    def parse_dimension_string(self, text: str) -> Optional[Tuple[float, UnitType]]:
        """Parses a text string that is *entirely* a dimension, or returns None.

        Strict by design. A permissive parser is worse than no parser here: every false reading
        becomes a hard constraint on the geometry and an input to the scale estimate, and a
        wrong scale is invisible in the drawing while making every measurement taken from it
        wrong. Refusing an ambiguous string costs one dimension; accepting it corrupts the sheet.
        """
        text = text.strip()
        if not text:
            return None

        if self.MODULMATT_CODE.match(text):
            return None

        # Check imperial first
        imp_match = self.IMPERIAL_PATTERN.search(text)
        if imp_match:
            ft = float(imp_match.group("ft"))
            inch_str = imp_match.group("inch")
            inches = 0.0
            if inch_str:
                if "/" in inch_str:
                    num, den = inch_str.split("/")
                    inches = float(num) / float(den)
                else:
                    inches = float(inch_str)
            # Total in meters (1 ft = 0.3048m, 1 in = 0.0254m)
            total_m = (ft * 12.0 + inches) * 0.0254
            return total_m, UnitType.METERS

        # Check metric -- the whole string, not a number found somewhere inside it.
        metric_match = self.STRICT_METRIC.match(text)
        if metric_match:
            val_str = metric_match.group("val").replace(",", ".")
            val = float(val_str)
            unit_str = (metric_match.group("unit") or "").lower()

            if unit_str:
                factor = {"mm": 0.001, "cm": 0.01, "m": 1.0}[unit_str]
                return val * factor, UnitType.METERS

            # No unit, so the magnitude has to carry the meaning. A bare 3-5 digit integer is
            # millimetres, which is how Swedish plans are dimensioned. A bare one- or two-digit
            # integer is almost always a label, a count or a component code, so it is refused --
            # "9" is not a nine metre wall.
            if "." in val_str:
                return (val, UnitType.METERS) if 0.5 <= val < 100 else None
            if val >= 1000:
                return val / 1000.0, UnitType.METERS
            if 100 <= val < 1000:
                return val / 1000.0, UnitType.METERS      # 250, 900: millimetres, not centimetres

        return None

    def run_ocr(self, gray_img: np.ndarray) -> List[Dict[str, Any]]:
        """Runs OCR on image and returns list of detected text boxes with bounding coordinates."""
        ocr_results = []

        # Try easyocr first if initialized
        reader = _get_ocr_reader()
        if reader is not None:
            try:
                results = reader.readtext(gray_img)
                for bbox, text, conf in results:
                    pts = np.array(bbox)
                    x_min, y_min = np.min(pts, axis=0)
                    x_max, y_max = np.max(pts, axis=0)
                    ocr_results.append({
                        "text": text,
                        "box": (int(x_min), int(y_min), int(x_max - x_min), int(y_max - y_min)),
                        "center": (float((x_min + x_max) / 2), float((y_min + y_max) / 2)),
                        "confidence": float(conf),
                    })
                if ocr_results:
                    return ocr_results
            except Exception:
                pass

        # Try pytesseract fallback
        try:
            import pytesseract
            data = pytesseract.image_to_data(gray_img, output_type=pytesseract.Output.DICT)
            n_boxes = len(data["text"])
            for i in range(n_boxes):
                txt = data["text"][i].strip()
                conf = float(data["conf"][i])
                if txt and conf > 30:
                    x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
                    ocr_results.append({
                        "text": txt,
                        "box": (x, y, w, h),
                        "center": (x + w / 2.0, y + h / 2.0),
                        "confidence": conf / 100.0,
                    })
        except Exception:
            pass

        return ocr_results

    def associate_dimensions_with_lines(
        self,
        ocr_results: List[Dict[str, Any]],
        thin_lines: List[LineSegment],
        max_search_dist_px: float = 100.0,
    ) -> List[DimensionAnnotation]:
        """Pairs parsed dimension text with corresponding witness/extension lines."""
        annotations: List[DimensionAnnotation] = []
        dim_id = 1

        for item in ocr_results:
            text = item["text"]
            parsed = self.parse_dimension_string(text)
            if not parsed:
                continue

            val_m, unit = parsed
            cx, cy = item["center"]
            center_pt = Point2D(cx, cy)

            # Find closest parallel or collinear dimension line segment
            best_seg = None
            best_dist = float("inf")

            for seg in thin_lines:
                dist = seg.distance_to_point(center_pt)
                if dist < max_search_dist_px and dist < best_dist:
                    best_dist = dist
                    best_seg = seg

            if best_seg and best_seg.length > 20:
                ann = DimensionAnnotation(
                    id=f"DIM_{dim_id:03d}",
                    text=text,
                    value=val_m,
                    unit=unit,
                    start_point=best_seg.start,
                    end_point=best_seg.end,
                    text_position=center_pt,
                    confidence=item["confidence"],
                )
                annotations.append(ann)
                dim_id += 1

        return annotations

    def estimate_scale(
        self,
        dimensions: List[DimensionAnnotation],
        image_shape: Tuple[int, int],
    ) -> ScaleInfo:
        """Estimates real-world scale (metres per pixel) from detected dimension annotations.

        Readings have to agree with each other and imply a building of a believable size before
        any of them is trusted. Neither test is academic. On the villa sheet OCR read the room
        *area* labels -- "6,8m2" comes back as "6,8m" once the superscript is lost -- associated
        them with whatever short line lay nearest, and produced two readings 7x apart: 630 and
        90 mm per pixel. Taking the median of those gave a 90 metre villa, and every wall
        thickness, room area and coordinate downstream inherited the error while looking
        perfectly reasonable.
        """
        h, w = image_shape
        span_px = max(h, w)

        if dimensions:
            scales = []
            for dim in dimensions:
                px_len = dim.distance
                if px_len > 10 and dim.value > 0.1:
                    m_per_px = dim.value / px_len
                    # Sanity check: typical architectural floor plan is 10m to 50m wide across 1000-4000px
                    # so 1px is typically between 0.002m and 0.05m
                    if 0.001 <= m_per_px <= 0.1:
                        # And the sheet as a whole has to come out the size of a building.
                        implied_m = m_per_px * span_px
                        if self.MIN_PLAN_SPAN_M <= implied_m <= self.MAX_PLAN_SPAN_M:
                            scales.append((m_per_px, dim))

            if scales:
                scales.sort(key=lambda x: x[0])
                median_scale, best_dim = scales[len(scales) // 2]

                # Readings that disagree wildly are not measuring the same thing, and one of
                # them is not a dimension at all. Require most of them to sit near the median.
                agreeing = [s for s, _ in scales
                            if abs(s - median_scale) <= self.AGREEMENT_FRACTION * median_scale]
                if len(scales) == 1 or len(agreeing) >= max(2, len(scales) // 2):
                    return ScaleInfo(
                        units_per_pixel=median_scale,
                        unit=UnitType.METERS,
                        source="AUTO_OCR",
                        reference_dimension=best_dim,
                        # One unsupported reading is a guess, not a measurement.
                        confidence=0.9 if len(agreeing) >= 2 else 0.4,
                    )

        # Fallback estimation based on typical residential building size (e.g. 15 meters width across drawing)
        max_dim = span_px
        estimated_m_per_px = 15.0 / (max_dim * 0.75)  # Assume plan occupies 75% of image width

        return ScaleInfo(
            units_per_pixel=estimated_m_per_px,
            unit=UnitType.METERS,
            source="ESTIMATED_DEFAULT",
            confidence=0.4,
        )

    def calibrate_from_two_points(
        self,
        p1: Tuple[float, float],
        p2: Tuple[float, float],
        real_distance: float,
        unit: UnitType = UnitType.METERS,
    ) -> ScaleInfo:
        """Calibrates scale explicitly from two user-selected points and known real distance."""
        pt1 = Point2D(p1[0], p1[1])
        pt2 = Point2D(p2[0], p2[1])
        px_dist = pt1.distance_to(pt2)

        if px_dist < 1e-3 or real_distance <= 0:
            raise ValueError("Pixel distance or real distance cannot be zero.")

        # Convert real_distance to meters internally
        if unit == UnitType.MILLIMETERS:
            real_m = real_distance / 1000.0
        elif unit == UnitType.CENTIMETERS:
            real_m = real_distance / 100.0
        elif unit == UnitType.FEET:
            real_m = real_distance * 0.3048
        elif unit == UnitType.INCHES:
            real_m = real_distance * 0.0254
        else:
            real_m = real_distance

        m_per_px = real_m / px_dist

        dim = DimensionAnnotation(
            id="DIM_CALIB",
            text=f"{real_distance} {unit.value}",
            value=real_m,
            unit=UnitType.METERS,
            start_point=pt1,
            end_point=pt2,
            text_position=Point2D((pt1.x + pt2.x) / 2, (pt1.y + pt2.y) / 2),
            confidence=1.0,
        )

        return ScaleInfo(
            units_per_pixel=m_per_px,
            unit=unit,
            source="MANUAL_CALIBRATION",
            reference_dimension=dim,
            confidence=1.0,
        )

    def transform_to_cad_coords(
        self,
        pt: Point2D,
        image_height: int,
        scale: ScaleInfo,
        origin_offset: Tuple[float, float] = (0.0, 0.0),
    ) -> Point2D:
        """Transforms image pixel coordinates (X right, Y down) into standard CAD cartesian coordinates (X right, Y UP, in real units)."""
        m_per_px = scale.units_per_pixel
        # In CAD, (0,0) is bottom-left
        cad_x = (pt.x + origin_offset[0]) * m_per_px
        cad_y = (image_height - (pt.y + origin_offset[1])) * m_per_px
        return Point2D(cad_x, cad_y)
