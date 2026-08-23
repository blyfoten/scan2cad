"""End-to-end tests for Scan2CAD floor plan reconstruction and DWG/DXF generation."""

import os
import math
import tempfile
from typing import Tuple, Dict, Any
import pytest
import numpy as np
import cv2
import ezdxf

from scan2cad.models import UnitType, Point2D
from scan2cad.pipeline import FloorPlanReconstructor


def create_synthetic_floorplan_image() -> Tuple[np.ndarray, Dict[str, Any]]:
    """Draws a clean synthetic architectural floor plan with walls, doors, windows, and dimensions."""
    # 800x600 canvas (white background)
    img = np.ones((600, 800, 3), dtype=np.uint8) * 255

    # Ground truth coordinates:
    # Outer rectangle: (100, 100) to (700, 500) -> 600px wide, 400px high
    # Real world: 6.00m wide, 4.00m high (Scale: 1px = 0.01m)
    # Wall thickness: Exterior = 20px (0.20m), Interior = 12px (0.12m)

    # 1. Draw Exterior Walls
    ext_thick = 20
    # Top wall
    cv2.line(img, (100, 100), (700, 100), (0, 0, 0), ext_thick)
    # Bottom wall
    cv2.line(img, (100, 500), (700, 500), (0, 0, 0), ext_thick)
    # Left wall
    cv2.line(img, (100, 100), (100, 500), (0, 0, 0), ext_thick)
    # Right wall
    cv2.line(img, (700, 100), (700, 500), (0, 0, 0), ext_thick)

    # 2. Draw Interior Dividing Walls
    int_thick = 12
    # Vertical divider at X=450 from Y=100 to Y=500
    cv2.line(img, (450, 100), (450, 500), (0, 0, 0), int_thick)
    # Horizontal divider in left side at Y=300 from X=100 to X=450
    cv2.line(img, (100, 300), (450, 300), (0, 0, 0), int_thick)

    # 3. Draw Door Opening & Swing Arc (in horizontal divider at X=250, Y=300)
    # Door gap (erase wall): 220 to 280
    cv2.line(img, (220, 300), (280, 300), (255, 255, 255), int_thick + 4)
    # Door swing arc (hinge at (220, 300), radius 50)
    cv2.ellipse(img, (220, 300), (50, 50), 0, 0, 90, (0, 0, 0), 2)
    # Door leaf line
    cv2.line(img, (220, 300), (220, 350), (0, 0, 0), 2)

    # 4. Draw Dimension Line & Text
    # Dimension below bottom wall: from (100, 550) to (700, 550)
    cv2.line(img, (100, 550), (700, 550), (50, 50, 50), 2)
    # Witness ticks
    cv2.line(img, (100, 540), (100, 560), (50, 50, 50), 2)
    cv2.line(img, (700, 540), (700, 560), (50, 50, 50), 2)
    # Dimension Text "6.00 m"
    cv2.putText(img, "6.00 m", (360, 540), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

    ground_truth = {
        "scale": 0.01,  # 1px = 0.01m
        "exterior_width_m": 6.00,
        "exterior_height_m": 4.00,
    }

    return img, ground_truth


def test_full_reconstruction_pipeline():
    """Tests the entire Scan2CAD pipeline from synthetic image to CAD DXF export."""
    img, gt = create_synthetic_floorplan_image()

    with tempfile.TemporaryDirectory() as tmp_dir:
        input_img_path = os.path.join(tmp_dir, "synthetic_plan.png")
        output_dxf_path = os.path.join(tmp_dir, "reconstructed.dxf")
        cv2.imwrite(input_img_path, img)

        reconstructor = FloorPlanReconstructor(
            deskew=False,
            target_unit=UnitType.METERS,
            use_ai=False,
        )

        # Run pipeline with manual 2-point calibration or auto
        calib = {
            "p1": (100.0, 550.0),
            "p2": (700.0, 550.0),
            "real_distance": 6.00,
            "unit": UnitType.METERS,
        }

        res = reconstructor.process_and_export(
            input_img_path,
            output_dxf_path,
            manual_calibration=calib,
        )

        fp = res["floor_plan"]

        # 1. Verify Scale
        assert abs(fp.scale.units_per_pixel - 0.01) < 0.001

        # 2. Verify Walls Detected
        assert len(fp.walls) >= 4, f"Expected >= 4 walls, got {len(fp.walls)}"

        # 3. Verify Doors Detected
        assert len(fp.openings) >= 1, "Expected at least 1 door opening"

        # 4. Verify Rooms Detected (Plan has 3 rooms)
        assert len(fp.rooms) >= 1, "Expected closed rooms to be identified"

        # 5. Verify Output DXF File
        assert os.path.exists(output_dxf_path), "DXF file should be created"
        assert os.path.getsize(output_dxf_path) > 1000, "DXF file should not be empty"

        # 6. Audit DXF using ezdxf
        doc = ezdxf.readfile(output_dxf_path)
        auditor = doc.audit()
        assert len(auditor.errors) == 0, f"DXF has audit errors: {auditor.errors}"

        # 7. Verify Layers
        layer_names = [layer.dxf.name for layer in doc.layers]
        assert "WALLS_EXTERIOR" in layer_names
        assert "WALLS_INTERIOR" in layer_names
        assert "DOORS" in layer_names
        assert "DIMENSIONS" in layer_names
        assert "ROOM_LABELS" in layer_names

        # 8. Verify SVG preview generated
        svg = reconstructor.generate_svg_preview(fp)
        assert "<svg" in svg and "</svg>" in svg
