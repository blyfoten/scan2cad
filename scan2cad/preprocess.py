"""Image preprocessing pipeline for scanned architectural CAD floor plans."""

from __future__ import annotations
import os
import io
import math
from typing import Tuple, Dict, Any, Optional
import numpy as np
import cv2
from PIL import Image


class ImagePreprocessor:
    """Preprocesses scanned blueprints and architectural floor plans."""

    def __init__(
        self,
        target_dpi: int = 300,
        deskew: bool = True,
        denoise_strength: int = 3,
        adaptive_kernel_size: int = 15,
    ):
        self.target_dpi = target_dpi
        self.deskew = deskew
        self.denoise_strength = denoise_strength
        self.adaptive_kernel_size = adaptive_kernel_size

    def load_image(self, file_source: Any) -> np.ndarray:
        """Loads an image from file path, bytes, or file-like object (supports images and PDFs)."""
        if isinstance(file_source, str):
            if file_source.lower().endswith(".pdf"):
                return self._load_pdf(file_source)
            img = cv2.imread(file_source)
            if img is None:
                # Try PIL fallback
                pil_img = Image.open(file_source)
                img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            return img
        elif isinstance(file_source, bytes):
            # Check if PDF header (%PDF-)
            if file_source.startswith(b"%PDF"):
                return self._load_pdf_bytes(file_source)
            nparr = np.frombuffer(file_source, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img is None:
                pil_img = Image.open(io.BytesIO(file_source))
                img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            return img
        elif hasattr(file_source, "read"):
            content = file_source.read()
            return self.load_image(content)
        elif isinstance(file_source, np.ndarray):
            return file_source
        else:
            raise ValueError(f"Unsupported image input type: {type(file_source)}")

    def _render_pdf_with_pymupdf(self, source: Any) -> Optional[np.ndarray]:
        """Renders page 1 via PyMuPDF, which ships its own renderer and needs no system binary.

        pdf2image shells out to poppler, which is not installed by default on Windows and is not
        pip-installable, so PDF input -- the format most scanned drawings arrive in -- failed
        outright on a stock machine.
        """
        try:
            import pymupdf
        except ImportError:
            return None

        try:
            if isinstance(source, bytes):
                doc = pymupdf.open(stream=source, filetype="pdf")
            else:
                doc = pymupdf.open(source)
            with doc:
                if doc.page_count == 0:
                    return None
                pix = doc[0].get_pixmap(dpi=self.target_dpi)
                buf = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
                if pix.n == 4:
                    return cv2.cvtColor(buf, cv2.COLOR_RGBA2BGR)
                if pix.n == 3:
                    return cv2.cvtColor(buf, cv2.COLOR_RGB2BGR)
                return cv2.cvtColor(buf, cv2.COLOR_GRAY2BGR)
        except Exception:
            return None

    def _load_pdf(self, pdf_path: str) -> np.ndarray:
        """Renders first page of a PDF to high-res BGR image (PyMuPDF, or poppler via pdf2image)."""
        rendered = self._render_pdf_with_pymupdf(pdf_path)
        if rendered is not None:
            return rendered

        try:
            from pdf2image import convert_from_path
            images = convert_from_path(pdf_path, dpi=self.target_dpi, first_page=1, last_page=1)
            if images:
                return cv2.cvtColor(np.array(images[0]), cv2.COLOR_RGB2BGR)
        except Exception:
            pass
        raise RuntimeError(
            "Could not render PDF. Install PyMuPDF (pip install pymupdf) or poppler for pdf2image."
        )

    def _load_pdf_bytes(self, pdf_bytes: bytes) -> np.ndarray:
        """Renders PDF bytes to high-res BGR image."""
        rendered = self._render_pdf_with_pymupdf(pdf_bytes)
        if rendered is not None:
            return rendered

        try:
            from pdf2image import convert_from_bytes
            images = convert_from_bytes(pdf_bytes, dpi=self.target_dpi, first_page=1, last_page=1)
            if images:
                return cv2.cvtColor(np.array(images[0]), cv2.COLOR_RGB2BGR)
        except Exception:
            pass
        raise RuntimeError(
            "Could not render PDF bytes. Install PyMuPDF (pip install pymupdf) or poppler for pdf2image."
        )

    def detect_skew_angle(self, gray: np.ndarray, max_angle_deg: float = 15.0) -> float:
        """Detects the skew angle of the drawing in degrees (-max_angle_deg to +max_angle_deg)."""
        # Edge detection
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=100,
            minLineLength=int(min(gray.shape) * 0.1),
            maxLineGap=10,
        )

        if lines is None or len(lines) == 0:
            return 0.0

        angles = []
        for line in lines:
            coords = line.flatten()
            if len(coords) < 4:
                continue
            x1, y1, x2, y2 = coords[:4]
            dx = x2 - x1
            dy = y2 - y1
            if dx == 0 and dy == 0:
                continue
            angle = math.degrees(math.atan2(dy, dx))
            # Normalize to [-45, 45] relative to nearest horizontal/vertical axis
            angle = (angle + 45) % 90 - 45
            if abs(angle) <= max_angle_deg:
                length = math.hypot(dx, dy)
                angles.extend([angle] * int(length))  # Weight by length

        if not angles:
            return 0.0

        # Calculate median angle to ignore outliers
        median_angle = float(np.median(angles))
        return median_angle

    @staticmethod
    def rotation_matrix(shape: Tuple[int, int], angle_deg: float) -> Tuple[np.ndarray, int, int]:
        """Returns (matrix, new_width, new_height) for a canvas-expanding rotation.

        Exposed so callers can map coordinates -- an AI-proposed region of interest, say --
        through the same deskew the pixels went through, instead of guessing the transform.
        """
        h, w = shape[:2]
        center = (w / 2.0, h / 2.0)
        M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
        cos = np.abs(M[0, 0])
        sin = np.abs(M[0, 1])
        new_w = int((h * sin) + (w * cos))
        new_h = int((h * cos) + (w * sin))
        M[0, 2] += (new_w / 2.0) - center[0]
        M[1, 2] += (new_h / 2.0) - center[1]
        return M, new_w, new_h

    def rotate_image(self, img: np.ndarray, angle_deg: float) -> np.ndarray:
        """Rotates image around center with white background padding."""
        if abs(angle_deg) < 0.1:
            return img

        M, new_w, new_h = self.rotation_matrix(img.shape[:2], angle_deg)

        border_val = (255, 255, 255) if len(img.shape) == 3 else 255
        rotated = cv2.warpAffine(
            img,
            M,
            (new_w, new_h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border_val,
        )
        return rotated

    def binarize(self, gray: np.ndarray) -> np.ndarray:
        """Binarizes drawing (returns binary mask: white drawing 255, black background 0)."""
        # Denoise
        blurred = cv2.bilateralFilter(gray, d=5, sigmaColor=50, sigmaSpace=50)

        # Otsu's thresholding combined with adaptive thresholding
        _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Adaptive thresholding to handle uneven scan lighting / shadows
        adaptive = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            self.adaptive_kernel_size | 1,
            5,
        )

        # Combine both for robust extraction
        binary = cv2.bitwise_or(otsu, adaptive)

        # Remove speckle without eroding strokes.
        #
        # This used to be a 2x2 MORPH_OPEN, which by definition deletes any stroke thinner than
        # the kernel. On a 3308px architectural print whose linework is 1-2px wide that destroyed
        # 68% of the ink, and the geometry mask downstream collapsed to 0.038% of the sheet -- so
        # the drawing was gone before vectorization ever ran. An area filter drops isolated specks
        # while leaving a one-pixel-wide wall line fully intact.
        binary = self.despeckle(binary)

        return binary

    def despeckle(self, binary: np.ndarray, min_component_area: int = 3) -> np.ndarray:
        """Drops isolated noise blobs while preserving thin continuous strokes."""
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        if num_labels <= 1:
            return binary

        keep = np.zeros(num_labels, dtype=bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_component_area
        return np.where(keep[labels], 255, 0).astype(np.uint8)

    def separate_text_and_geometry(
        self, binary: np.ndarray, max_text_height_ratio: float = 0.04
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Separates text/dimensions from structural lines using multi-scale morphological filtering
        and connected component analysis.
        Returns:
            (geometry_mask, text_mask)
        """
        h, w = binary.shape
        max_text_h = max(12, int(h * max_text_height_ratio))
        max_text_area = int(max_text_h * max_text_h * 2.5)

        # 1. Morphological linear geometry extraction
        line_len = max(15, int(min(h, w) * 0.02))
        kh = cv2.getStructuringElement(cv2.MORPH_RECT, (line_len, 1))
        kv = cv2.getStructuringElement(cv2.MORPH_RECT, (1, line_len))
        lines_h = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kh)
        lines_v = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kv)
        morph_geom = cv2.bitwise_or(lines_h, lines_v)

        # Bridge dashed/fragmented lines
        kernel_bridge = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        morph_geom = cv2.morphologyEx(morph_geom, cv2.MORPH_CLOSE, kernel_bridge)

        # 2. Connected Component Analysis
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)

        cc_geom = np.zeros_like(binary)
        text_mask = np.zeros_like(binary)

        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            cw = stats[i, cv2.CC_STAT_WIDTH]
            ch = stats[i, cv2.CC_STAT_HEIGHT]

            aspect_ratio = max(cw, ch) / (min(cw, ch) + 1e-5)
            is_long_line = (cw > max_text_h * 1.2 or ch > max_text_h * 1.2) and aspect_ratio > 3.0

            if area > max_text_area or is_long_line or cw > max_text_h * 1.5 or ch > max_text_h * 1.5:
                cc_geom[labels == i] = 255
            elif area > 8:
                text_mask[labels == i] = 255

        # Combine connected component geometry with morphological linear geometry
        geometry_mask = cv2.bitwise_or(cc_geom, morph_geom)

        # 3. Robust Fallback: If drawing geometry is very sparse or missing, use cleaned binary mask
        if (geometry_mask > 0).sum() < 0.005 * (binary > 0).sum():
            geometry_mask = binary.copy()

        return geometry_mask, text_mask

    def process(self, file_source: Any) -> Dict[str, Any]:
        """Executes full preprocessing pipeline and returns dictionary of intermediate arrays and metadata."""
        original_bgr = self.load_image(file_source)
        h, w = original_bgr.shape[:2]

        gray = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2GRAY)
        
        skew_angle = 0.0
        deskew_matrix = None
        if self.deskew:
            skew_angle = self.detect_skew_angle(gray)
            if abs(skew_angle) > 0.2:
                deskew_matrix, _, _ = self.rotation_matrix(original_bgr.shape[:2], -skew_angle)
                original_bgr = self.rotate_image(original_bgr, -skew_angle)
                gray = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2GRAY)

        binary = self.binarize(gray)
        geometry_mask, text_mask = self.separate_text_and_geometry(binary)

        return {
            "original_bgr": original_bgr,
            "gray": gray,
            "binary": binary,
            "geometry_mask": geometry_mask,
            "text_mask": text_mask,
            "skew_angle": skew_angle,
            # Affine actually applied by deskew, or None. Lets callers move coordinates from the
            # input frame into the frame the walls are vectorized in.
            "deskew_matrix": deskew_matrix,
            "height": original_bgr.shape[0],
            "width": original_bgr.shape[1],
        }
