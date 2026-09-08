"""Command-line interface for Scan2CAD."""

from __future__ import annotations
import os
import sys
import argparse
from scan2cad.pipeline import FloorPlanReconstructor
from scan2cad.models import UnitType
from scan2cad import pdf_vector


def parse_args():
    parser = argparse.ArgumentParser(
        description="Scan2CAD: Convert scanned house drawings to layered AutoCAD DWG and DXF."
    )
    parser.add_argument("-i", "--input", required=True, help="Path to input scanned drawing image or PDF")
    parser.add_argument("-o", "--output", required=True, help="Path to output CAD file (.dwg or .dxf)")
    parser.add_argument(
        "-u", "--unit", default=None, choices=["m", "mm", "cm", "ft", "in"],
        help="Target CAD units. Defaults to mm for vector-PDF conversion (the architectural CAD "
             "convention) and m for the image pipeline."
    )
    parser.add_argument("--no-deskew", action="store_true", help="Disable automatic de-skewing")
    parser.add_argument(
        "--calib",
        help="Manual 2-point scale calibration in format: x1,y1,x2,y2,distance (e.g. 100,200,450,200,5.0)",
    )
    parser.add_argument("--scale", type=float, help="Explicit scale in real-units per pixel (e.g. 0.01 for 1cm per pixel)")
    parser.add_argument(
        "--plot-scale",
        type=int,
        help="Plot ratio of a vector PDF, e.g. 50 for 1:50. Read from the page when the title "
             "block has a real text layer; required otherwise for real-world units.",
    )
    parser.add_argument(
        "--force-raster",
        action="store_true",
        help="Rasterize a vector PDF and run the CV pipeline instead of converting directly",
    )
    parser.add_argument(
        "--calibrate",
        metavar="MEASURED:ACTUAL",
        help="Correct the plot ratio from one known dimension, e.g. --calibrate 5003.7888:5000. "
             "Sheets plotted 'to fit' sit a fraction of a percent off nominal scale; one "
             "measurement fixes the whole sheet, and usually the whole drawing set.",
    )
    parser.add_argument("--page", type=int, default=1, help="PDF page to convert (1-based)")
    parser.add_argument("--svg-preview", help="Optional path to save an SVG vector visual preview")
    parser.add_argument("--png", help="Optional path to save a high-res PNG CAD rendering")
    parser.add_argument("--jpg", help="Optional path to save a high-res JPG CAD rendering")
    parser.add_argument("--comparison", help="Optional path to save a side-by-side original vs CAD comparison JPG")
    return parser.parse_args()


def convert_vector_pdf(args, unit: UnitType) -> bool:
    """Converts a vector PDF straight to DXF. Returns False if this input is not one.

    Most architectural PDFs are CAD plots, not scans: the original geometry is still in the
    file. Reconstructing it from pixels would throw away exact coordinates and then try to
    guess them back.
    """
    if not args.input.lower().endswith(".pdf") or args.force_raster:
        return False

    try:
        profile = pdf_vector.classify_pdf(args.input, page_index=max(0, args.page - 1))
    except RuntimeError as e:
        print(f"[!] {e}", file=sys.stderr)
        return False

    if not profile.is_vector:
        print(f"[*] {os.path.basename(args.input)} is a raster scan "
              f"({profile.vector_paths} vector paths) -- using the image pipeline.")
        return False

    print(f"[*] {os.path.basename(args.input)} is a vector CAD plot "
          f"({profile.vector_paths} paths, {profile.page_size_mm[0]:.0f}x{profile.page_size_mm[1]:.0f} mm).")
    print("    Converting geometry directly; no image reconstruction needed.")

    scale = args.plot_scale or profile.plot_scale
    scale_source = "--plot-scale" if args.plot_scale else ("text layer" if profile.plot_scale else None)

    if scale is None:
        # These title blocks plot their text as outlines, so the ratio is drawn geometry rather
        # than characters. Reading it off the rendered sheet is the only reliable route, and it
        # matters: this drawing set mixes 1:50 plans with 1:100 sheets and a 1:30 detail.
        scale = pdf_vector.read_plot_scale_via_vision(args.input, page_index=max(0, args.page - 1))
        if scale:
            scale_source = "title block (vision)"

    if scale is None:
        print("    [!] Plot scale unknown: the title block has no text layer and could not be read. "
              f"Output is in PAPER {unit.value}. Re-run with --plot-scale to get real-world size.",
              file=sys.stderr)
    else:
        print(f"    Plot scale 1:{scale} (from {scale_source}).")

    if scale:
        span = pdf_vector.implied_building_size(args.input, scale, page_index=max(0, args.page - 1))
        if span is not None and not (6.0 <= span <= 30.0):
            print(f"    [!] At 1:{scale} the longest run in the drawing measures {span:.1f} m, which is "
                  f"not a plausible building dimension. This sheet is probably at a different "
                  f"scale (details are often 1:20, site plans 1:100+). Check its title block.",
                  file=sys.stderr)

    calibration = 1.0
    if args.calibrate:
        try:
            measured_s, actual_s = args.calibrate.split(":")
            measured, actual = float(measured_s), float(actual_s)
            if measured <= 0:
                raise ValueError("measured value must be positive")
            calibration = actual / measured
        except ValueError as e:
            print(f"Error: --calibrate must be MEASURED:ACTUAL, e.g. 5003.7888:5000 ({e})", file=sys.stderr)
            sys.exit(1)
        print(f"    Calibration {calibration:.8f} from {measured} -> {actual} "
              f"({100 * (calibration - 1):+.4f}%)")

    out_dxf = os.path.splitext(args.output)[0] + ".dxf"
    res = pdf_vector.convert(
        args.input,
        out_dxf,
        page_index=max(0, args.page - 1),
        plot_scale=scale,
        unit=unit.value,
        calibration=calibration,
    )

    print("\n[+] Converted directly from vector PDF:")
    print(f"    - Polylines: {res['polylines']}  Vertices: {res['vertices']}  Text: {res['texts']}")
    if scale:
        eff = res["effective_scale"]
        note = f"1:{scale}" if calibration == 1.0 else f"1:{scale} calibrated to 1:{eff:.4f}"
        print(f"    - Plot scale {note}, output in {unit.value}")
    print(f"    - DXF: {os.path.abspath(out_dxf)}")
    return True


def main():
    args = parse_args()

    if not os.path.exists(args.input):
        print(f"Error: Input file '{args.input}' not found.", file=sys.stderr)
        sys.exit(1)

    is_pdf = args.input.lower().endswith(".pdf")
    unit = UnitType(args.unit) if args.unit else (UnitType.MILLIMETERS if is_pdf else UnitType.METERS)

    if convert_vector_pdf(args, unit):
        return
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
