"""CAD Export module: creates standards-compliant AutoCAD DXF and DWG drawings."""

from __future__ import annotations
import os
import math
import subprocess
from typing import List, Tuple, Dict, Any, Optional
import numpy as np
import cv2
import ezdxf
from ezdxf.enums import TextEntityAlignment

from scan2cad.models import (
    Point2D,
    LineSegment,
    Wall,
    WallType,
    Opening,
    OpeningType,
    Room,
    DimensionAnnotation,
    ScaleInfo,
    UnitType,
    FloorPlanData,
)


class CADExporter:
    """Exports floor plan data to clean, layered AutoCAD DXF and binary DWG files."""

    # Standard AutoCAD Color Index (ACI)
    COLOR_RED = 1
    COLOR_YELLOW = 2
    COLOR_GREEN = 3
    COLOR_CYAN = 4
    COLOR_BLUE = 5
    COLOR_MAGENTA = 6
    COLOR_WHITE = 7
    COLOR_GRAY = 8

    def __init__(self, target_unit: UnitType = UnitType.METERS):
        self.target_unit = target_unit

    def _transform_point(self, pt: Point2D, image_height: int, scale: ScaleInfo) -> Tuple[float, float]:
        """Converts image coordinates (px) to CAD real-world cartesian coordinates (m, Y-up)."""
        m_per_px = scale.units_per_pixel
        x = pt.x * m_per_px
        y = (image_height - pt.y) * m_per_px
        return (x, y)

    def _setup_layers(self, doc: ezdxf.document.Drawing) -> None:
        """Sets up industry-standard CAD layers with colors and lineweights."""
        layers = [
            {"name": "WALLS_EXTERIOR", "color": self.COLOR_CYAN, "lineweight": 50},  # 0.50mm
            {"name": "WALLS_INTERIOR", "color": self.COLOR_GREEN, "lineweight": 35}, # 0.35mm
            {"name": "WALL_CENTERLINES", "color": self.COLOR_GRAY, "lineweight": 15, "linetype": "DASHED"},
            {"name": "DOORS", "color": self.COLOR_YELLOW, "lineweight": 25},         # 0.25mm
            {"name": "WINDOWS", "color": self.COLOR_MAGENTA, "lineweight": 25},      # 0.25mm
            {"name": "DIMENSIONS", "color": self.COLOR_RED, "lineweight": 18},       # 0.18mm
            {"name": "ROOM_LABELS", "color": self.COLOR_BLUE, "lineweight": 25},      # 0.25mm
            {"name": "ROOM_BOUNDARIES", "color": self.COLOR_GRAY, "lineweight": 13},  # 0.13mm
            {"name": "TITLE_BLOCK", "color": self.COLOR_WHITE, "lineweight": 35},
        ]

        # Load linetypes
        if "DASHED" not in doc.linetypes:
            doc.linetypes.new("DASHED", dxfattribs={"description": "Dashed __ __ __", "pattern": [0.5, 0.25, -0.25]})

        for l in layers:
            attribs = {"color": l["color"], "lineweight": l.get("lineweight", 25)}
            if "linetype" in l:
                attribs["linetype"] = l["linetype"]
            doc.layers.new(name=l["name"], dxfattribs=attribs)

    def create_dxf(self, floor_plan: FloorPlanData) -> ezdxf.document.Drawing:
        """Constructs an AutoCAD DXF document from the reconstructed floor plan data."""
        doc = ezdxf.new("R2018", setup=True)
        msp = doc.modelspace()
        self._setup_layers(doc)

        h = floor_plan.image_height
        scale = floor_plan.scale

        # 1. Export Walls
        for wall in floor_plan.walls:
            layer_name = "WALLS_EXTERIOR" if wall.wall_type == WallType.EXTERIOR else "WALLS_INTERIOR"
            
            # Export double-line boundary polygon if available
            if wall.polygon and len(wall.polygon) == 4:
                cad_pts = [self._transform_point(p, h, scale) for p in wall.polygon]
                # Close polyline
                msp.add_lwpolyline(cad_pts, close=True, dxfattribs={"layer": layer_name})
            else:
                # Fallback to centerline with thickness
                p1 = self._transform_point(wall.centerline.start, h, scale)
                p2 = self._transform_point(wall.centerline.end, h, scale)
                msp.add_line(p1, p2, dxfattribs={"layer": layer_name})

            # Centerline in dashed layer
            cp1 = self._transform_point(wall.centerline.start, h, scale)
            cp2 = self._transform_point(wall.centerline.end, h, scale)
            msp.add_line(cp1, cp2, dxfattribs={"layer": "WALL_CENTERLINES"})

        # 2. Export Doors & Windows (Openings)
        for op in floor_plan.openings:
            if op.opening_type == OpeningType.DOOR and op.swing:
                hinge_cad = self._transform_point(op.swing.hinge, h, scale)
                r_cad = op.swing.radius * scale.units_per_pixel
                
                # In CAD with Y-up, angles rotate CCW
                # Start and end angles inverted for Y-axis flip
                sa = (-op.swing.end_angle) % 360.0
                ea = (-op.swing.start_angle) % 360.0

                # Ensure arc sweeps minor arc CCW (<= 95 degrees for 90-degree door swing)
                sweep = (ea - sa) % 360.0
                if sweep > 180.0:
                    sa, ea = ea, sa
                    sweep = (ea - sa) % 360.0

                if sweep > 95.0:
                    ea = (sa + 90.0) % 360.0
                
                # Door swing arc
                msp.add_arc(
                    center=hinge_cad,
                    radius=r_cad,
                    start_angle=sa,
                    end_angle=ea,
                    dxfattribs={"layer": "DOORS"},
                )
                
                # Door leaf line
                rad_sa = math.radians(sa)
                leaf_end = (hinge_cad[0] + r_cad * math.cos(rad_sa), hinge_cad[1] + r_cad * math.sin(rad_sa))
                msp.add_line(hinge_cad, leaf_end, dxfattribs={"layer": "DOORS"})

            elif op.opening_type == OpeningType.WINDOW:
                # Draw window frame and glass lines
                c_cad = self._transform_point(op.center, h, scale)
                w_cad = op.width * scale.units_per_pixel
                ang_rad = math.radians(op.angle)

                dx = (w_cad / 2.0) * math.cos(ang_rad)
                dy = (w_cad / 2.0) * math.sin(ang_rad)

                p1 = (c_cad[0] - dx, c_cad[1] - dy)
                p2 = (c_cad[0] + dx, c_cad[1] + dy)
                msp.add_line(p1, p2, dxfattribs={"layer": "WINDOWS"})

        # 3. Export Dimensions
        for dim in floor_plan.dimensions:
            p1 = self._transform_point(dim.start_point, h, scale)
            p2 = self._transform_point(dim.end_point, h, scale)
            txt_pt = self._transform_point(dim.text_position, h, scale)

            # Draw witness line
            msp.add_line(p1, p2, dxfattribs={"layer": "DIMENSIONS"})
            # Dimension text
            msp.add_text(
                dim.text,
                dxfattribs={
                    "layer": "DIMENSIONS",
                    "height": 0.20,  # 20cm text height
                },
            ).set_placement(txt_pt, align=TextEntityAlignment.MIDDLE_CENTER)

        # 4. Export Rooms & Area Labels
        for room in floor_plan.rooms:
            # Room boundary polyline
            if room.boundary:
                poly_cad = [self._transform_point(p, h, scale) for p in room.boundary]
                msp.add_lwpolyline(poly_cad, close=True, dxfattribs={"layer": "ROOM_BOUNDARIES"})

            # Room label & area MText
            c_cad = self._transform_point(room.centroid, h, scale)
            label_content = f"{room.name}\\P{room.area:.1f} m\\S2^;"
            msp.add_mtext(
                label_content,
                dxfattribs={
                    "layer": "ROOM_LABELS",
                    "char_height": 0.30,  # 30cm text height
                    "insert": c_cad,
                    "attachment_point": 5,  # Top Center
                },
            )

        # 5. Add Scale & Coordinate Info Block
        min_x = 0
        min_y = 0
        msp.add_text(
            f"SCAN2CAD RECONSTRUCTION - SCALE 1px = {scale.units_per_pixel:.5f}m ({scale.source})",
            dxfattribs={
                "layer": "TITLE_BLOCK",
                "height": 0.35,
            },
        ).set_placement((min_x, min_y - 1.0), align=TextEntityAlignment.LEFT)

        return doc

    def export_dxf(self, floor_plan: FloorPlanData, output_path: str) -> str:
        """Saves the floor plan to a DXF file."""
        doc = self.create_dxf(floor_plan)
        doc.saveas(output_path)
        return output_path

    def convert_dxf_to_dwg(self, dxf_path: str, dwg_path: Optional[str] = None) -> Optional[str]:
        """Converts a DXF file to DWG using system tools (ODA File Converter or LibreDWG if available)."""
        if dwg_path is None:
            dwg_path = os.path.splitext(dxf_path)[0] + ".dwg"

        # Check for LibreDWG dxf2dwg
        try:
            res = subprocess.run(
                ["dxf2dwg", "-o", dwg_path, dxf_path],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            if res.returncode == 0 and os.path.exists(dwg_path):
                return dwg_path
        except Exception:
            pass

        # Check for ODA File Converter
        oda_paths = [
            r"C:\Program Files\ODA\ODAFileConverter\ODAFileConverter.exe",
            r"C:\Program Files (x86)\ODA\ODAFileConverter\ODAFileConverter.exe",
        ]
        for oda in oda_paths:
            if os.path.exists(oda):
                try:
                    in_dir = os.path.dirname(os.path.abspath(dxf_path))
                    out_dir = os.path.dirname(os.path.abspath(dwg_path))
                    filename = os.path.basename(dxf_path)
                    res = subprocess.run(
                        [oda, in_dir, out_dir, "ACAD2018", "DWG", "0", "1", filename],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        check=False,
                    )
                    if os.path.exists(dwg_path):
                        return dwg_path
                except Exception:
                    pass

        return None

    def render_raster(
        self,
        doc: ezdxf.document.Drawing,
        output_path: str,
        dpi: int = 200,
        bg_color: str = "#1e1e2f",
    ) -> str:
        """Renders an AutoCAD DXF document directly to a high-resolution PNG or JPG raster image."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from ezdxf.addons.drawing import Frontend, RenderContext
        from ezdxf.addons.drawing.matplotlib import MatplotlibBackend

        fig = plt.figure(figsize=(12, 9), dpi=dpi)
        ax = fig.add_axes([0.05, 0.05, 0.9, 0.9])
        ax.set_facecolor(bg_color)
        ax.set_aspect("equal")

        ctx = RenderContext(doc)
        out = MatplotlibBackend(ax)
        Frontend(ctx, out).draw_layout(doc.modelspace(), finalize=True)

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        fig.savefig(output_path, dpi=dpi, facecolor=bg_color, bbox_inches="tight")
        plt.close(fig)
        return output_path

    def render_composite_overlay(
        self,
        original_bgr: Any,
        floor_plan: FloorPlanData,
        output_path: str,
    ) -> str:
        """Renders a side-by-side or high-contrast composite overlay of the original scan + reconstructed CAD vectors."""
        import cv2
        import numpy as np

        h, w = original_bgr.shape[:2]
        overlay = original_bgr.copy()

        # Draw detected walls on overlay
        for wall in floor_plan.walls:
            color = (0, 220, 255) if wall.wall_type == WallType.EXTERIOR else (0, 255, 120)  # BGR
            thick = max(2, int(wall.thickness_px))
            s = (int(wall.centerline.start.x), int(wall.centerline.start.y))
            e = (int(wall.centerline.end.x), int(wall.centerline.end.y))
            cv2.line(overlay, s, e, color, thick)

        # Blend with original
        alpha = 0.65
        blended = cv2.addWeighted(overlay, alpha, original_bgr, 1 - alpha, 0)

        # Draw doors and room names
        for op in floor_plan.openings:
            if op.opening_type == OpeningType.DOOR and op.swing:
                hx, hy = int(op.swing.hinge.x), int(op.swing.hinge.y)
                r = int(op.swing.radius)
                cv2.circle(blended, (hx, hy), 4, (0, 200, 255), -1)
                cv2.ellipse(blended, (hx, hy), (r, r), 0, int(op.swing.start_angle), int(op.swing.end_angle), (0, 255, 255), 2)

        for room in floor_plan.rooms:
            cx, cy = int(room.centroid.x), int(room.centroid.y)
            cv2.putText(blended, f"{room.name}", (cx - 50, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 100, 0), 2)
            cv2.putText(blended, f"{room.area:.1f} m2", (cx - 30, cy + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 100, 0), 1)

        # Create side-by-side comparison image
        side_by_side = np.hstack([original_bgr, blended])

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        cv2.imwrite(output_path, side_by_side)
        return output_path

    def export(
        self,
        floor_plan: FloorPlanData,
        output_path: str,
        render_png: bool = True,
        render_jpg: bool = True,
        original_bgr: Optional[Any] = None,
    ) -> Dict[str, str]:
        """Exports DXF, DWG, and high-resolution PNG and JPG images."""
        base, ext = os.path.splitext(output_path)
        dxf_path = base + ".dxf"
        dwg_path = base + ".dwg"
        png_path = base + ".png"
        jpg_path = base + ".jpg"
        cmp_path = base + "_comparison.jpg"

        doc = self.create_dxf(floor_plan)
        doc.saveas(dxf_path)

        actual_dwg = self.convert_dxf_to_dwg(dxf_path, dwg_path)

        result = {"dxf": dxf_path}
        if actual_dwg and os.path.exists(actual_dwg):
            result["dwg"] = actual_dwg
        else:
            result["dwg"] = dxf_path

        if render_png:
            self.render_raster(doc, png_path, dpi=200, bg_color="#1e1e2f")
            result["png"] = png_path

        if render_jpg:
            self.render_raster(doc, jpg_path, dpi=200, bg_color="#ffffff")
            result["jpg"] = jpg_path

        if original_bgr is not None:
            self.render_composite_overlay(original_bgr, floor_plan, cmp_path)
            result["comparison"] = cmp_path

        return result

    def render_to_image(
        self,
        floor_plan: FloorPlanData,
        width: Optional[int] = None,
        height: Optional[int] = None,
        bg_color: Tuple[int, int, int] = (255, 255, 255),
    ) -> np.ndarray:
        """Renders floor plan vectors directly to a BGR numpy image array."""
        w = width or floor_plan.image_width
        h = height or floor_plan.image_height
        canvas = np.ones((h, w, 3), dtype=np.uint8) * np.array(bg_color, dtype=np.uint8)

        # Scale factor if canvas size differs from floorplan image size
        sx = w / max(1, floor_plan.image_width)
        sy = h / max(1, floor_plan.image_height)

        # 1. Draw rooms with light fill
        for room in floor_plan.rooms:
            if len(room.boundary) >= 3:
                pts = np.array([[int(p.x * sx), int(p.y * sy)] for p in room.boundary], dtype=np.int32)
                cv2.fillPoly(canvas, [pts], (240, 245, 250))
                cv2.polylines(canvas, [pts], True, (180, 190, 200), 1)

        # 2. Draw walls
        for wall in floor_plan.walls:
            p1 = (int(wall.centerline.start.x * sx), int(wall.centerline.start.y * sy))
            p2 = (int(wall.centerline.end.x * sx), int(wall.centerline.end.y * sy))
            thick = max(2, int(wall.thickness_px * min(sx, sy)))
            color = (30, 30, 30) if wall.wall_type == WallType.EXTERIOR else (70, 70, 70)
            cv2.line(canvas, p1, p2, color, thick)

        # 3. Draw doors
        for op in floor_plan.openings:
            if op.opening_type == OpeningType.DOOR and op.swing:
                hx = int(op.swing.hinge.x * sx)
                hy = int(op.swing.hinge.y * sy)
                r = int(op.swing.radius * min(sx, sy))
                cv2.circle(canvas, (hx, hy), 3, (0, 140, 255), -1)
                cv2.ellipse(canvas, (hx, hy), (r, r), 0, int(op.swing.start_angle), int(op.swing.end_angle), (0, 180, 255), 2)

        return canvas
