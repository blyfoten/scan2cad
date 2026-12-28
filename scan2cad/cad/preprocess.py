"""Preprocessing for phone photos and scanned sheets: coarse 90-deg auto-orientation and homography dewarping.

Designed to be strictly safe on clean/upright drawings (fast no-op when already upright and rectangular),
while automatically rescuing rotated phone photos of paper blueprints (like IMG_6131.png).
"""

from __future__ import annotations

import math

import cv2
import numpy as np


def _horizontal_text_score(img: np.ndarray) -> float:
    """Weighted count of confident *upright* horizontal characters readable at this orientation.

    Passes `use_cls=False` to RapidOCR so upside-down (180-deg) text is NOT silently flipped
    and scored equally with upright text.
    """
    from scan2cad.cad.ocr import _engine

    res, _ = _engine()(img, use_cls=False)
    score = 0.0
    for box, text, conf in (res or []):
        conf = float(conf)
        if conf < 0.65:
            continue
        t = text.strip()
        if len(t) < 2:
            continue
        arr = np.asarray(box, dtype=float)
        x0, y0 = arr.min(0)
        x1, y1 = arr.max(0)
        w, h = float(x1 - x0), float(y1 - y0)
        if w >= 1.15 * h:
            alpha = sum(c.isalpha() for c in t)
            score += (len(t) + 0.5 * alpha) * conf
    return score


def auto_orient(gray: np.ndarray) -> tuple[np.ndarray, int]:
    """Detect and correct 90/180/270 deg sheet rotation using fast thumbnail OCR.

    Returns `(oriented_gray, ccw_degrees_applied)`. Fast no-op on upright drawings.
    """
    H, W = gray.shape
    scale = min(1.0, 1100.0 / max(H, W))
    thumb = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else gray

    s0 = _horizontal_text_score(thumb)
    # Fast path: landscape/square image with plenty of confident upright horizontal text -> already upright.
    if W >= H and s0 >= 40.0:
        return gray, 0

    # Check 90 deg CCW (fixes 90 deg CW portrait phone photos of landscape sheets) and 90 deg CW.
    t_ccw = cv2.rotate(thumb, cv2.ROTATE_90_COUNTERCLOCKWISE)
    t_cw = cv2.rotate(thumb, cv2.ROTATE_90_CLOCKWISE)
    s_ccw = _horizontal_text_score(t_ccw)
    s_cw = _horizontal_text_score(t_cw)

    best_deg, best_score = 0, s0
    if s_ccw > best_score:
        best_deg, best_score = 90, s_ccw
    if s_cw > best_score:
        best_deg, best_score = 270, s_cw

    # Only check 180 deg if all three orientations scored poorly.
    if best_score < 20.0:
        s_180 = _horizontal_text_score(cv2.rotate(thumb, cv2.ROTATE_180))
        if s_180 > best_score:
            best_deg, best_score = 180, s_180

    # Require a decisive margin over 0 deg so upright plans with vertical labels never get flipped.
    if best_deg == 0 or best_score < max(25.0, 1.75 * max(s0, 1.0)):
        return gray, 0

    if best_deg == 90:
        return cv2.rotate(gray, cv2.ROTATE_90_COUNTERCLOCKWISE), 90
    if best_deg == 270:
        return cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE), 270
    return cv2.rotate(gray, cv2.ROTATE_180), 180


def _order_quad(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner points as [top-left, top-right, bottom-right, bottom-left]."""
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([
        pts[int(np.argmin(s))],
        pts[int(np.argmin(d))],
        pts[int(np.argmax(s))],
        pts[int(np.argmax(d))],
    ], dtype=np.float32)


def _quad_max_angle_dev(quad: np.ndarray) -> float:
    """Maximum deviation (degrees) of the 4 interior corner angles from 90 degrees."""
    devs = []
    for i in range(4):
        p0 = quad[(i - 1) % 4] - quad[i]
        p1 = quad[(i + 1) % 4] - quad[i]
        cos_a = float(np.dot(p0, p1)) / max(float(np.linalg.norm(p0) * np.linalg.norm(p1)), 1e-6)
        ang = math.degrees(math.acos(max(-1.0, min(1.0, cos_a))))
        devs.append(abs(ang - 90.0))
    return max(devs)


def dewarp_sheet(gray: np.ndarray) -> tuple[np.ndarray, bool]:
    """Detect a perspective-warped drawing sheet border (phone photo) and rectify it via homography.

    Returns `(image, was_dewarped)`. Strict geometric guards ensure flat scans and clean images
    are never distorted.
    """
    H, W = gray.shape
    scale = min(1.0, 1200.0 / max(H, W))
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else gray
    sh, sw = small.shape
    img_area = float(sh * sw)

    # Candidate 1: dark outer drawing frame / sheet edge via edges + dilation.
    blur = cv2.GaussianBlur(small, (5, 5), 0)
    edges = cv2.Canny(blur, 40, 120)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
    # Candidate 2: bright paper sheet sitting on a darker table/background.
    _, paper_mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    paper_mask = cv2.morphologyEx(paper_mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))

    best_quad = None
    best_area = 0.0
    for mask in (paper_mask, edges):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
            area = cv2.contourArea(c)
            if not (0.45 * img_area <= area <= 0.985 * img_area):
                continue
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.02 * peri, True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue
            quad = _order_quad(approx)
            dev = _quad_max_angle_dev(quad)
            # Only rectify when genuine camera perspective distortion exists (1.5..18 deg off-square).
            if 1.5 <= dev <= 18.0 and area > best_area:
                best_quad, best_area = quad, area

    if best_quad is None:
        return gray, False

    src = best_quad / scale
    tl, tr, br, bl = src
    out_w = int(round(0.5 * (math.dist(tl, tr) + math.dist(bl, br))))
    out_h = int(round(0.5 * (math.dist(tl, bl) + math.dist(tr, br))))
    if out_w < 200 or out_h < 200:
        return gray, False

    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(gray, M, (out_w, out_h), flags=cv2.INTER_LINEAR, borderValue=255)
    return warped, True
