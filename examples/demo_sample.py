import os
import sys
import cv2
import numpy as np

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from scan2cad.pipeline import FloorPlanReconstructor
from scan2cad.models import UnitType


def generate_sample_blueprint(output_path: str):
    """Draws an architectural blueprint image with exterior/interior walls, door swings, and dimension annotations."""
    w, h = 1000, 750
    # White blueprint paper
    canvas = np.ones((h, w, 3), dtype=np.uint8) * 255

    # 1. Exterior Walls (thick, 22px)
    # Master outline: X: 150 -> 850 (700px = 7.00m), Y: 120 -> 620 (500px = 5.00m)
    ext_thick = 22
    cv2.rectangle(canvas, (150, 120), (850, 620), (20, 20, 20), ext_thick)

    # 2. Interior Walls (medium, 12px)
    int_thick = 12
    # Vertical wall dividing Living/Kitchen (Left) from Bedrooms (Right) at X = 520
    cv2.line(canvas, (520, 120), (520, 620), (20, 20, 20), int_thick)
    # Horizontal wall dividing Bedroom 1 from Bedroom 2 at Y = 370 (from X=520 to 850)
    cv2.line(canvas, (520, 370), (850, 370), (20, 20, 20), int_thick)
    # Bathroom enclosure in top left: X: 150->350, Y: 120->280
    cv2.line(canvas, (350, 120), (350, 280), (20, 20, 20), int_thick)
    cv2.line(canvas, (150, 280), (350, 280), (20, 20, 20), int_thick)

    # 3. Door Openings & Swings
    # Door to Bedroom 1 (in wall at X=520, around Y=240)
    cv2.line(canvas, (520, 210), (520, 270), (255, 255, 255), int_thick + 6)
    cv2.ellipse(canvas, (520, 210), (50, 50), 0, 0, 90, (40, 40, 40), 2)
    cv2.line(canvas, (520, 210), (520, 260), (40, 40, 40), 2)

    # Door to Bedroom 2 (in wall at X=520, around Y=480)
    cv2.line(canvas, (520, 450), (520, 510), (255, 255, 255), int_thick + 6)
    cv2.ellipse(canvas, (520, 450), (50, 50), 0, 0, 90, (40, 40, 40), 2)
    cv2.line(canvas, (520, 450), (520, 500), (40, 40, 40), 2)

    # 4. Dimension Annotations
    # Bottom dimension line
    cv2.line(canvas, (150, 680), (850, 680), (60, 60, 60), 2)
    cv2.line(canvas, (150, 670), (150, 690), (60, 60, 60), 2)
    cv2.line(canvas, (850, 670), (850, 690), (60, 60, 60), 2)
    cv2.putText(canvas, "7.00 m", (460, 670), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 2)

    # Left dimension line
    cv2.line(canvas, (80, 120), (80, 620), (60, 60, 60), 2)
    cv2.line(canvas, (70, 120), (90, 120), (60, 60, 60), 2)
    cv2.line(canvas, (70, 620), (90, 620), (60, 60, 60), 2)
    cv2.putText(canvas, "5.00 m", (15, 380), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 2)

    # Room Labels
    cv2.putText(canvas, "LIVING ROOM", (200, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (100, 100, 100), 2)
    cv2.putText(canvas, "BEDROOM 1", (600, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (100, 100, 100), 2)
    cv2.putText(canvas, "BEDROOM 2", (600, 500), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (100, 100, 100), 2)
    cv2.putText(canvas, "BATH", (220, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (100, 100, 100), 2)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    cv2.imwrite(output_path, canvas)
    print(f"[+] Sample blueprint generated: {output_path}")


def main():
    sample_img = os.path.join("examples", "sample_house_plan.png")
    generate_sample_blueprint(sample_img)

    output_cad = os.path.join("examples", "reconstructed_house_plan.dwg")
    svg_preview = os.path.join("examples", "reconstructed_preview.svg")

    print("[*] Running Scan2CAD Reconstructor on sample blueprint...")
    reconstructor = FloorPlanReconstructor(deskew=True, target_unit=UnitType.METERS)
    
    calib = {
        "p1": (150.0, 680.0),
        "p2": (850.0, 680.0),
        "real_distance": 7.00,
        "unit": UnitType.METERS,
    }

    res = reconstructor.process_and_export(
        sample_img,
        output_cad,
        manual_calibration=calib,
    )

    fp = res["floor_plan"]
    svg_markup = reconstructor.generate_svg_preview(fp)
    with open(svg_preview, "w", encoding="utf-8") as f:
        f.write(svg_markup)

    print("\n[+] Reconstruction Completed!")
    print(f"    - Scale: 1px = {fp.scale.units_per_pixel:.5f} m")
    print(f"    - Detected Walls: {len(fp.walls)}")
    print(f"    - Detected Openings: {len(fp.openings)}")
    print(f"    - Detected Rooms: {len(fp.rooms)}")
    for r in fp.rooms:
        print(f"        * {r.name}: {r.area:.1f} m²")
    print(f"    - Exported DXF: {res['files']['dxf']}")
    print(f"    - Exported DWG: {res['files']['dwg']}")
    print(f"    - SVG Preview: {svg_preview}")


if __name__ == "__main__":
    main()
