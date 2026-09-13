"""Main reconstruction pipeline connecting preprocessing, detection, scale, vectorization, and CAD export."""

from __future__ import annotations
import os
import math
from typing import Tuple, Dict, Any, Optional, List
import numpy as np
import cv2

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
from scan2cad.preprocess import ImagePreprocessor
from scan2cad.detection import FeatureDetector
from scan2cad.scale_dimension import ScaleAndDimensionAnalyzer
from scan2cad.cad_exporter import CADExporter
from scan2cad.ai_analyzer import AIAnalyzer
from scan2cad.ai_roi import (
    AIRegionProposer,
    apply_content_mask,
    boxes_to_pixels,
    build_content_mask,
    transform_boxes,
)
from scan2cad.sdf_vectorizer import SDFVectorizer
from scan2cad.semantic_layerizer import SemanticLayerizer
from scan2cad import constraints

# Real-world millimetres per unit of whatever the scale was reported in.
_MM_PER_UNIT = {
    UnitType.METERS: 1000.0,
    UnitType.MILLIMETERS: 1.0,
    UnitType.CENTIMETERS: 10.0,
    UnitType.FEET: 304.8,
    UnitType.INCHES: 25.4,
}


class FloorPlanReconstructor:
    """End-to-end reconstructor from scanned drawing raster to CAD DWG/DXF with SDF Medial Axis and Manhattan Regularization."""

    def __init__(
        self,
        deskew: bool = True,
        target_unit: UnitType = UnitType.METERS,
        orthogonal_snap_deg: float = 10.0,
        endpoint_snap_dist_px: float = 20.0,
        min_wall_len_px: float = 18.0,
        collinear_gap_max_px: float = 35.0,
        use_ai: bool = True,
        use_ai_regions: bool = True,
        regularize: bool = True,
    ):
        # Connectivity pruning, the axis solve and coordinate snapping. On by default because
        # without them the output traces furniture and reports 204 m2 rooms in a 29 m2 house.
        self.regularize = regularize
        self.use_ai = use_ai
        # Region proposals are cached per image, so they stay reproducible and cost one call
        # per drawing. Independent of use_ai, which controls the crop/rotate step.
        self.use_ai_regions = use_ai_regions
        self.preprocessor = ImagePreprocessor(deskew=deskew)
        self.detector = FeatureDetector(orthogonal_tolerance_deg=orthogonal_snap_deg)
        self.scale_analyzer = ScaleAndDimensionAnalyzer(default_units=target_unit)
        # Walls and rooms come from SDFVectorizer. GeometricVectorizer (the legacy Hough-line
        # and double-wall-pairing path) and AIPrecisionReconstructor were constructed here but
        # never called, which misled both readers and the AI critic into patching dead code.
        # Both modules remain on disk; nothing in the pipeline reaches them.
        self.sdf_vectorizer = SDFVectorizer(
            orthogonal_tolerance_deg=orthogonal_snap_deg,
            snap_distance_px=endpoint_snap_dist_px,
            collinear_max_gap_px=collinear_gap_max_px,
            min_wall_len_px=min_wall_len_px,
        )
        self.semantic_layerizer = SemanticLayerizer()
        self.exporter = CADExporter(target_unit=target_unit)
        self.ai_analyzer = AIAnalyzer()
        self.region_proposer = AIRegionProposer()

    def reconstruct(
        self,
        file_source: Any,
        manual_calibration: Optional[Dict[str, Any]] = None,
        custom_scale: Optional[float] = None,
    ) -> Tuple[FloorPlanData, Dict[str, Any]]:
        """Runs the complete analysis and CAD reconstruction with optional AI vision assistance."""
        # 1. Load initial image
        loaded_bgr = self.preprocessor.load_image(file_source)
        h_orig, w_orig = loaded_bgr.shape[:2]

        ai_meta = {}
        processed_bgr = loaded_bgr.copy()

        # 2. AI Multimodal Preprocessing (Orientation, Auto-Crop, Room Tagging)
        if self.use_ai and self.ai_analyzer.is_available():
            try:
                ai_meta = self.ai_analyzer.analyze_drawing(loaded_bgr)
                rot = ai_meta.get("rotation_deg", 0)
                if rot == 90:
                    processed_bgr = cv2.rotate(processed_bgr, cv2.ROTATE_90_CLOCKWISE)
                elif rot == 180:
                    processed_bgr = cv2.rotate(processed_bgr, cv2.ROTATE_180)
                elif rot == 270:
                    processed_bgr = cv2.rotate(processed_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)

                # Auto-crop to floor plan region if valid
                crop_box = ai_meta.get("crop_box_normalized")
                if crop_box and len(crop_box) == 4:
                    ymin, xmin, ymax, xmax = crop_box
                    if 0 <= ymin < ymax <= 1 and 0 <= xmin < xmax <= 1:
                        cur_h, cur_w = processed_bgr.shape[:2]
                        # Add 2% padding
                        pad_y = int(cur_h * 0.02)
                        pad_x = int(cur_w * 0.02)
                        y1 = max(0, int(ymin * cur_h) - pad_y)
                        y2 = min(cur_h, int(ymax * cur_h) + pad_y)
                        x1 = max(0, int(xmin * cur_w) - pad_x)
                        x2 = min(cur_w, int(xmax * cur_w) + pad_x)
                        if (y2 - y1) > 100 and (x2 - x1) > 100:
                            processed_bgr = processed_bgr[y1:y2, x1:x2]
            except Exception as e:
                print(f"[FloorPlanReconstructor] AI preprocessing notice: {e}")

        # 3. Geometric Image Preprocessing
        prep = self.preprocessor.process(processed_bgr)
        h, w = prep["height"], prep["width"]

        # 3b. AI region proposals: where to look, not what the geometry is. Cached per image.
        #     Proposed on the pre-deskew frame, then mapped through the deskew so the boxes land
        #     in the same frame the walls are vectorized in.
        door_regions: List[Tuple[int, int, int, int]] = []
        region_meta: Dict[str, Any] = {}
        geometry_for_walls = prep["geometry_mask"]
        binary_for_walls = prep["binary"]

        if self.use_ai_regions and self.region_proposer.is_available():
            try:
                proposals = self.region_proposer.propose(processed_bgr)

                def to_frame(boxes, pad):
                    return transform_boxes(
                        boxes_to_pixels(boxes, processed_bgr.shape[:2], pad_frac=pad),
                        prep.get("deskew_matrix"),
                        (h, w),
                    )

                door_regions = to_frame([s["box"] for s in proposals.symbols_of("door")], 0.35)

                # Restrict wall extraction to the floor plan itself. Title blocks, schedules and
                # legends are dense orthogonal linework, which is precisely what a wall
                # vectorizer latches onto.
                plan_px = to_frame([proposals.plan_region], 0.02) if proposals.plan_region else []
                excluded_px = to_frame([e["box"] for e in proposals.excluded_regions], 0.0)

                mask_meta: Dict[str, Any] = {"applied": False, "reason": "no plan region"}
                if plan_px or excluded_px:
                    content_mask = build_content_mask(
                        (h, w),
                        plan_region_px=plan_px[0] if plan_px else None,
                        excluded_px=excluded_px,
                    )
                    geometry_for_walls, binary_for_walls, mask_meta = apply_content_mask(
                        prep["geometry_mask"], prep["binary"], content_mask
                    )
                    if not mask_meta["applied"]:
                        print(f"[FloorPlanReconstructor] content mask skipped: {mask_meta['reason']}")

                region_meta = {
                    "source": proposals.source,
                    "door_regions": len(door_regions),
                    "window_regions": len(proposals.symbols_of("window")),
                    "has_plan_region": proposals.plan_region is not None,
                    "excluded_regions": [e.get("kind") for e in proposals.excluded_regions],
                    "content_mask": mask_meta,
                }
            except Exception as e:
                print(f"[FloorPlanReconstructor] region proposal notice: {e}")

        # 4. Feature Detection (Walls, Openings)
        det = self.detector.detect_all(
            prep["original_bgr"],
            binary_for_walls,
            geometry_for_walls,
            gray=prep["gray"],
            door_regions=door_regions,
        )

        # 5. OCR & Scale Detection
        ocr_results = self.scale_analyzer.run_ocr(prep["gray"])
        thin_lines = self.detector.detect_line_segments(prep["text_mask"])
        dimensions = self.scale_analyzer.associate_dimensions_with_lines(ocr_results, thin_lines)

        # Scale determination
        if custom_scale is not None and custom_scale > 0:
            scale_info = ScaleInfo(
                units_per_pixel=custom_scale,
                unit=UnitType.METERS,
                source="MANUAL_CUSTOM",
            )
        elif manual_calibration:
            scale_info = self.scale_analyzer.calibrate_from_two_points(
                p1=manual_calibration["p1"],
                p2=manual_calibration["p2"],
                real_distance=manual_calibration["real_distance"],
                unit=manual_calibration.get("unit", UnitType.METERS),
            )
        elif ai_meta.get("scale") == "1:50":
            # Scale 1:50 on A2 paper: 1px is approx 0.015m - 0.025m depending on crop resolution
            scale_info = ScaleInfo(
                units_per_pixel=12.0 / w,  # Typical house width 12m
                unit=UnitType.METERS,
                source="AI_SCALE_1:50",
                confidence=0.95,
            )
        else:
            scale_info = self.scale_analyzer.estimate_scale(dimensions, (h, w))

        # 6. Medial Axis SDF & Manhattan Regularized Vectorization
        # Vectorize the solidified wall mask, not the raw strokes. Walls are drawn as double
        # lines, and the medial axis of a thin stroke is the stroke itself -- so feeding
        # geometry_mask traced the wall FACES, leaving centrelines lying alongside each wall
        # rather than down it, and reporting stroke width (3.8px) as wall thickness instead of
        # the real 10.1px. extract_wall_mask already bridges the double-line cavity into a solid
        # band; it was only being used for door and window detection.
        wall_solid = det.get("wall_mask")
        if wall_solid is None or not wall_solid.any():
            wall_solid = geometry_for_walls

        sdf_res = self.sdf_vectorizer.vectorize(
            binary_mask=wall_solid,
            geometry_mask=wall_solid,
            scale=scale_info,
            wall_thickness_px=det.get("interior_thickness_px"),
        )

        walls = sdf_res["walls"]
        rooms = sdf_res["rooms"]

        # Architectural cleanup. Up to here the vectorizer has been reading strokes; these three
        # steps apply what is known about buildings rather than about ink, and the CLI, the UI
        # and the library all reach them because they are on this path rather than beside it.
        constraint_meta: Dict[str, Any] = {"applied": False}
        if self.regularize and walls:
            mm_per_px = scale_info.units_per_pixel * _MM_PER_UNIT.get(scale_info.unit, 1000.0)
            if mm_per_px > 0:
                kept, dropped = constraints.prune_isolated(walls, mm_per_px)
                # Refuse a prune that would gut the drawing: a badly estimated scale makes the
                # join tolerance meaningless, and losing the plan is worse than keeping furniture.
                if len(kept) >= max(4, int(0.35 * len(walls))):
                    walls = kept
                else:
                    dropped = []

                walls, _axes, solve_report = constraints.solve(walls, mm_per_unit=mm_per_px)
                walls = constraints.snap_thicknesses(walls, mm_per_px)
                walls = constraints.snap_lengths(walls, mm_per_px)

                # Rooms follow from the cleaned walls; the ones the vectorizer found were
                # enclosed by furniture as often as by walls.
                rooms = self.sdf_vectorizer.graph_engine.extract_rooms(walls, scale_info, (h, w))

                constraint_meta = {
                    "applied": True,
                    "walls_discarded_as_isolated": len(dropped),
                    "solve": solve_report.to_dict(),
                }

        # Windows and Openings
        doors = det.get("doors", [])
        windows = self.detector.detect_windows(
            binary_for_walls, det.get("wall_mask", geometry_for_walls), walls, doors=doors
        )
        all_openings = doors + windows

        # Classify into CAD layers (Exterior vs Interior walls)
        layer_meta = self.semantic_layerizer.classify_and_layerize(
            walls=walls,
            openings=all_openings,
            rooms=rooms,
            scale=scale_info,
        )

        # Enrich rooms with AI detected names if available
        ai_rooms = ai_meta.get("rooms", [])
        if ai_rooms:
            for idx, r in enumerate(rooms):
                if idx < len(ai_rooms):
                    r.name = ai_rooms[idx].get("name", r.name)

        floor_plan = FloorPlanData(
            image_width=w,
            image_height=h,
            scale=scale_info,
            walls=walls,
            openings=all_openings,
            rooms=rooms,
            dimensions=dimensions,
            metadata={
                "skew_angle": prep["skew_angle"],
                "ocr_count": len(ocr_results),
                "wall_count": len(walls),
                "room_count": len(rooms),
                "door_count": len(det.get("doors", [])),
                "window_count": len(windows),
                "ai_assisted": bool(ai_meta),
                "ai_regions": region_meta,
                "layer_summary": {
                    "exterior_walls": len(layer_meta["exterior_walls"]),
                    "interior_walls": len(layer_meta["interior_walls"]),
                },
                "ai_meta": ai_meta,
                "constraints": constraint_meta,
            },
        )

        debug_data = {
            "preprocessed": prep,
            "detection": det,
            "ocr_results": ocr_results,
            "ai_meta": ai_meta,
        }

        return floor_plan, debug_data

    def process_and_export(
        self,
        file_source: Any,
        output_path: str,
        manual_calibration: Optional[Dict[str, Any]] = None,
        custom_scale: Optional[float] = None,
        render_png: bool = True,
        render_jpg: bool = True,
    ) -> Dict[str, Any]:
        """Runs reconstruction and saves to DWG, DXF, PNG, and JPG files."""
        floor_plan, debug_data = self.reconstruct(file_source, manual_calibration, custom_scale)
        orig_bgr = debug_data["preprocessed"]["original_bgr"]
        export_res = self.exporter.export(
            floor_plan,
            output_path,
            render_png=render_png,
            render_jpg=render_jpg,
            original_bgr=orig_bgr,
        )
        return {
            "files": export_res,
            "floor_plan": floor_plan,
            "debug": debug_data,
        }

    def generate_svg_preview(self, floor_plan: FloorPlanData) -> str:
        """Renders an SVG string of the reconstructed floor plan for instant browser preview."""
        w = floor_plan.image_width
        h = floor_plan.image_height

        svg_parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
            f'style="background-color: #1e1e2f; width: 100%; height: 100%;">'
        ]

        # Room fills
        for room in floor_plan.rooms:
            if room.boundary:
                pts_str = " ".join(f"{p.x:.1f},{p.y:.1f}" for p in room.boundary)
                svg_parts.append(
                    f'<polygon points="{pts_str}" fill="rgba(56, 189, 248, 0.12)" stroke="#38bdf8" stroke-width="1" stroke-dasharray="4" />'
                )
                svg_parts.append(
                    f'<text x="{room.centroid.x:.1f}" y="{room.centroid.y:.1f}" fill="#38bdf8" '
                    f'font-size="14" font-family="sans-serif" text-anchor="middle" font-weight="bold">'
                    f'{room.name}</text>'
                )
                svg_parts.append(
                    f'<text x="{room.centroid.x:.1f}" y="{room.centroid.y + 16:.1f}" fill="#94a3b8" '
                    f'font-size="11" font-family="sans-serif" text-anchor="middle">'
                    f'{room.area:.1f} m²</text>'
                )

        # Walls (Exterior = Cyan, Interior = Emerald)
        for wall in floor_plan.walls:
            stroke_color = "#06b6d4" if wall.wall_type == WallType.EXTERIOR else "#10b981"
            thick = max(2.0, wall.thickness_px)

            if wall.polygon and len(wall.polygon) == 4:
                pts_str = " ".join(f"{p.x:.1f},{p.y:.1f}" for p in wall.polygon)
                svg_parts.append(
                    f'<polygon points="{pts_str}" fill="{stroke_color}" fill-opacity="0.3" stroke="{stroke_color}" stroke-width="1.5" />'
                )
            else:
                s, e = wall.centerline.start, wall.centerline.end
                svg_parts.append(
                    f'<line x1="{s.x:.1f}" y1="{s.y:.1f}" x2="{e.x:.1f}" y2="{e.y:.1f}" stroke="{stroke_color}" stroke-width="{thick:.1f}" stroke-linecap="round" />'
                )

            # Centerline (dashed)
            s, e = wall.centerline.start, wall.centerline.end
            svg_parts.append(
                f'<line x1="{s.x:.1f}" y1="{s.y:.1f}" x2="{e.x:.1f}" y2="{e.y:.1f}" stroke="#64748b" stroke-width="1" stroke-dasharray="3,3" />'
            )

        # Doors & Windows
        for op in floor_plan.openings:
            if op.opening_type == OpeningType.DOOR and op.swing:
                hx, hy = op.swing.hinge.x, op.swing.hinge.y
                r = op.swing.radius
                sa_rad = math.radians(op.swing.start_angle)
                ea_rad = math.radians(op.swing.end_angle)

                x1 = hx + r * math.cos(sa_rad)
                y1 = hy + r * math.sin(sa_rad)
                x2 = hx + r * math.cos(ea_rad)
                y2 = hy + r * math.sin(ea_rad)

                # SVG Arc
                svg_parts.append(
                    f'<path d="M {hx:.1f},{hy:.1f} L {x1:.1f},{y1:.1f} A {r:.1f} {r:.1f} 0 0 1 {x2:.1f} {y2:.1f}" '
                    f'fill="none" stroke="#facc15" stroke-width="1.8" stroke-dasharray="2,2" />'
                )
            elif op.opening_type == OpeningType.WINDOW:
                cx, cy = op.center.x, op.center.y
                w_half = op.width / 2.0
                rad = math.radians(op.angle)
                dx = w_half * math.cos(rad)
                dy = w_half * math.sin(rad)
                svg_parts.append(
                    f'<line x1="{cx - dx:.1f}" y1="{cy - dy:.1f}" x2="{cx + dx:.1f}" y2="{cy + dy:.1f}" stroke="#e879f9" stroke-width="3.5" stroke-linecap="square" />'
                )

        # Dimensions
        for dim in floor_plan.dimensions:
            s, e = dim.start_point, dim.end_point
            tx, ty = dim.text_position.x, dim.text_position.y
            svg_parts.append(
                f'<line x1="{s.x:.1f}" y1="{s.y:.1f}" x2="{e.x:.1f}" y2="{e.y:.1f}" stroke="#f87171" stroke-width="1" />'
            )
            svg_parts.append(
                f'<circle cx="{s.x:.1f}" cy="{s.y:.1f}" r="2.5" fill="#f87171" />'
            )
            svg_parts.append(
                f'<circle cx="{e.x:.1f}" cy="{e.y:.1f}" r="2.5" fill="#f87171" />'
            )
            svg_parts.append(
                f'<text x="{tx:.1f}" y="{ty:.1f}" fill="#f87171" font-size="12" font-family="monospace" text-anchor="middle" font-weight="bold">{dim.text}</text>'
            )

        svg_parts.append("</svg>")
        return "\n".join(svg_parts)
