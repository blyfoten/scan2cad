"""Command-line interface for Scan2CAD."""

from __future__ import annotations
import os
import sys
import argparse
from scan2cad.pipeline import FloorPlanReconstructor
from scan2cad.models import UnitType


def parse_args():
    parser = argparse.ArgumentParser(
        description="Scan2CAD: Convert scanned house drawings to layered AutoCAD DWG and DXF."
    )
    parser.add_argument("-i", "--input", required=True, help="Path to input scanned drawing image or PDF")
    parser.add_argument("-o", "--output", required=True, help="Path to output CAD file (.dwg or .dxf)")
    parser.add_argument(
        "-u", "--unit", default="m", choices=["m", "mm", "cm", "ft", "in"], help="Target CAD measurement units"
    )
    parser.add_argument("--no-deskew", action="store_true", help="Disable automatic de-skewing")
    parser.add_argument(
        "--calib",
        help="Manual 2-point scale calibration in format: x1,y1,x2,y2,distance (e.g. 100,200,450,200,5.0)",
    )
    parser.add_argument("--scale", type=float, help="Explicit scale in real-units per pixel (e.g. 0.01 for 1cm per pixel)")
    parser.add_argument("--svg-preview", help="Optional path to save an SVG vector visual preview")
    parser.add_argument("--png", help="Optional path to save a high-res PNG CAD rendering")
    parser.add_argument("--jpg", help="Optional path to save a high-res JPG CAD rendering")
    parser.add_argument("--comparison", help="Optional path to save a side-by-side original vs CAD comparison JPG")
    return parser.parse_args()


def main():
    args = parse_args()

    if not os.path.exists(args.input):
        print(f"Error: Input file '{args.input}' not found.", file=sys.stderr)
        sys.exit(1)

    unit = UnitType(args.unit)
    reconstructor = FloorPlanReconstructor(
        deskew=not args.no_deskew,
        target_unit=unit,
    )

    manual_calib = None
    if args.calib:
        parts = [float(p.strip()) for p in args.calib.split(",")]
        if len(parts) == 5:
            manual_calib = {
                "p1": (parts[0], parts[1]),
                "p2": (parts[2], parts[3]),
                "real_distance": parts[4],
                "unit": unit,
            }
        else:
            print("Error: --calib must be in format x1,y1,x2,y2,distance", file=sys.stderr)
            sys.exit(1)

    print(f"[*] Processing scanned CAD drawing: {args.input}")
    res = reconstructor.process_and_export(
        args.input,
        args.output,
        manual_calibration=manual_calib,
        custom_scale=args.scale,
    )

    fp = res["floor_plan"]
    print("\n[+] Reconstruction Completed Successfully:")
    print(f"    - Image Size: {fp.image_width} x {fp.image_height} px")
    print(f"    - Scale: 1 px = {fp.scale.units_per_pixel:.5f} {fp.scale.unit.value} ({fp.scale.source})")
    print(f"    - Detected Walls: {len(fp.walls)} (Exterior: {sum(1 for w in fp.walls if w.wall_type.value == 'EXTERIOR')}, Interior: {sum(1 for w in fp.walls if w.wall_type.value == 'INTERIOR')})")
    print(f"    - Detected Openings: {len(fp.openings)} (Doors: {sum(1 for o in fp.openings if o.opening_type.value == 'DOOR')}, Windows: {sum(1 for o in fp.openings if o.opening_type.value == 'WINDOW')})")
    print(f"    - Detected Closed Rooms: {len(fp.rooms)}")
    for r in fp.rooms:
        print(f"        * {r.name}: {r.area:.1f} m² (Perimeter: {r.perimeter:.1f} m)")
    print(f"    - OCR Dimensions: {len(fp.dimensions)}")

    print("\n[+] Exported CAD & Image Files:")
    for fmt, path in res["files"].items():
        print(f"    - {fmt.upper()}: {os.path.abspath(path)}")

    if args.svg_preview:
        svg_content = reconstructor.generate_svg_preview(fp)
        with open(args.svg_preview, "w", encoding="utf-8") as f:
            f.write(svg_content)
        print(f"    - SVG Preview: {os.path.abspath(args.svg_preview)}")

    if args.png and "png" in res["files"]:
        import shutil
        shutil.copyfile(res["files"]["png"], args.png)
        print(f"    - Custom PNG: {os.path.abspath(args.png)}")

    if args.jpg and "jpg" in res["files"]:
        import shutil
        shutil.copyfile(res["files"]["jpg"], args.jpg)
        print(f"    - Custom JPG: {os.path.abspath(args.jpg)}")

    if args.comparison and "comparison" in res["files"]:
        import shutil
        shutil.copyfile(res["files"]["comparison"], args.comparison)
        print(f"    - Comparison JPG: {os.path.abspath(args.comparison)}")


if __name__ == "__main__":
    main()
