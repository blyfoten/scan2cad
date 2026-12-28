"""A picture of a reading over the sheet, for the second look."""

from __future__ import annotations

import cv2
import numpy as np


def draw_reading(image: np.ndarray, reading: dict) -> np.ndarray:
    """The reading drawn over the picture the model saw, for its second look and for people."""
    img = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    pt = lambda p: (int(round(p["x"])), int(round(p["y"])))  # noqa: E731

    def loop(points, colour):
        if len(points) > 1:
            cv2.polylines(img, [np.array([pt(p) for p in points], np.int32)], True, colour, 2, cv2.LINE_AA)

    for r in reading.get("rooms", []):
        loop(r["polygon"], (230, 120, 0))
    for w in reading.get("free_walls", []):
        loop(w["polygon"], (0, 140, 255))
    loop(reading.get("outline", []), (0, 0, 230))
    for o in reading.get("openings", []):
        cv2.line(img, pt(o["jamb_a"]), pt(o["jamb_b"]), (0, 170, 0), 4, cv2.LINE_AA)
    return img
