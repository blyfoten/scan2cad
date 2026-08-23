"""Ground Truth CAD Distortion Benchmarking and Validation Suite."""

from __future__ import annotations
import os
import time
from typing import Dict, Any, List, Optional
import numpy as np
import cv2
import ezdxf

from scan2cad.pipeline import FloorPlanReconstructor
from scan2cad.models import FloorPlanData, ScaleInfo, UnitType
from scan2cad.self_improvement.distortion_generator import SyntheticDistortionEngine, DistortionConfig
from scan2cad.self_improvement.metrics import MetricEvaluator, EvaluationResult
from scan2cad.self_improvement.reward_engine import RewardEngine


class GroundTruthBenchmarker:
    """Renders ground truth CAD files, applies optical/lens/skew distortions, and benchmarks reconstruction."""

    def __init__(
        self,
        gt_dir: str = "examples/ground_truth",
        output_dir: str = "examples/benchmark_results/gt_eval",
        distortion_config: Optional[DistortionConfig] = None,
    ):
        self.gt_dir = os.path.abspath(gt_dir)
        self.output_dir = os.path.abspath(output_dir)
        self.distortion_engine = SyntheticDistortionEngine(distortion_config)
        self.evaluator = MetricEvaluator()
        self.reward_engine = RewardEngine()

        os.makedirs(self.gt_dir, exist_ok=True)
        os.makedirs(self.output_dir, exist_ok=True)

    def generate_synthetic_ground_truth_cad(self, output_dxf_path: str) -> None:
        """Generates a reference ground truth architectural CAD DXF file if none exists."""
        doc = ezdxf.new(dxfversion="R2010")
        msp = doc.modelspace()

        # Add layers
        doc.layers.add("A-WALL-EXTR", color=7)
        doc.layers.add("A-WALL-INTR", color=1)
        doc.layers.add("A-DOOR", color=2)
        doc.layers.add("A-GLAZ", color=4)

        # Exterior envelope (12m x 8m house)
        envelope = [(0, 0), (12, 0), (12, 8), (0, 8), (0, 0)]
        msp.add_lwpolyline(envelope, dxfattribs={"layer": "A-WALL-EXTR"})

        # Interior partitions
        msp.add_line((4, 0), (4, 8), dxfattribs={"layer": "A-WALL-INTR"})
        msp.add_line((8, 0), (8, 5), dxfattribs={"layer": "A-WALL-INTR"})
        msp.add_line((8, 5), (12, 5), dxfattribs={"layer": "A-WALL-INTR"})

        doc.saveas(output_dxf_path)

    def render_cad_to_image(self, dxf_path: str, img_width: int = 1600, img_height: int = 1200) -> np.ndarray:
        """Renders DXF geometry to a clean high-resolution raster image."""
        doc = ezdxf.readfile(dxf_path)
        msp = doc.modelspace()

        canvas = np.ones((img_height, img_width, 3), dtype=np.uint8) * 255

        # Find bounding box of DXF entities
        min_x, min_y, max_x, max_y = 1e9, 1e9, -1e9, -1e9
        lines = []
        for e in msp:
            if e.dxftype() == "LINE":
                p1, p2 = e.dxf.start, e.dxf.end
                lines.append((p1.x, p1.y, p2.x, p2.y, e.dxf.layer))
                min_x = min(min_x, p1.x, p2.x)
                max_x = max(max_x, p1.x, p2.x)
                min_y = min(min_y, p1.y, p2.y)
                max_y = max(max_y, p1.y, p2.y)
            elif e.dxftype() == "LWPOLYLINE":
                pts = list(e.get_points(format="xy"))
                for i in range(len(pts) - 1):
                    p1, p2 = pts[i], pts[i + 1]
                    lines.append((p1[0], p1[1], p2[0], p2[1], e.dxf.layer))
                    min_x = min(min_x, p1[0], p2[0])
                    max_x = max(max_x, p1[0], p2[0])
                    min_y = min(min_y, p1[1], p2[1])
                    max_y = max(max_y, p1[1], p2[1])

        if max_x <= min_x or max_y <= min_y:
            return canvas

        # Transform to canvas coords with 10% margin
        margin = 80
        scale_x = (img_width - 2 * margin) / (max_x - min_x)
        scale_y = (img_height - 2 * margin) / (max_y - min_y)
        scale = min(scale_x, scale_y)

        for x1, y1, x2, y2, layer in lines:
            cx1 = int(margin + (x1 - min_x) * scale)
            cy1 = int(img_height - margin - (y1 - min_y) * scale)
            cx2 = int(margin + (x2 - min_x) * scale)
            cy2 = int(img_height - margin - (y2 - min_y) * scale)
            thick = 4 if "EXTR" in layer else 2
            cv2.line(canvas, (cx1, cy1), (cx2, cy2), (20, 20, 20), thick)

        return canvas

    def render_svg_to_image(self, svg_path: str, img_width: int = 1600, img_height: int = 1200) -> np.ndarray:
        """Renders vector SVG ground truth to a clean raster image."""
        import xml.etree.ElementTree as ET
        import re

        tree = ET.parse(svg_path)
        root = tree.getroot()

        vb = root.attrib.get("viewBox", "")
        if vb:
            parts = [float(p) for p in re.findall(r"[-+]?\d*\.\d+|\d+", vb)]
            min_x, min_y, vb_w, vb_h = parts[0], parts[1], parts[2], parts[3]
        else:
            min_x, min_y = 0.0, 0.0
            vb_w = float(root.attrib.get("width", "1600").replace("px", ""))
            vb_h = float(root.attrib.get("height", "1200").replace("px", ""))

        canvas = np.ones((img_height, img_width, 3), dtype=np.uint8) * 255
        margin = 40
        sx = (img_width - 2 * margin) / max(1.0, vb_w)
        sy = (img_height - 2 * margin) / max(1.0, vb_h)
        scale = min(sx, sy)

        for elem in root.iter():
            tag = elem.tag.split("}")[-1]
            if tag == "path":
                d = elem.attrib.get("d", "")
                cmds = re.findall(r"([MLCZmlcz])([^MLCZmlcz]*)", d)
                cur_x, cur_y = 0.0, 0.0
                start_x, start_y = 0.0, 0.0
                for cmd, args_str in cmds:
                    args = [float(x) for x in re.findall(r"[-+]?\d*\.\d+|\d+", args_str)]
                    if cmd in ("M", "m"):
                        if len(args) >= 2:
                            cur_x = args[0] if cmd == "M" else cur_x + args[0]
                            cur_y = args[1] if cmd == "M" else cur_y + args[1]
                            start_x, start_y = cur_x, cur_y
                    elif cmd in ("L", "l"):
                        for i in range(0, len(args) - 1, 2):
                            nx = args[i] if cmd == "L" else cur_x + args[i]
                            ny = args[i + 1] if cmd == "L" else cur_y + args[i + 1]
                            p1 = (int(margin + (cur_x - min_x) * scale), int(margin + (cur_y - min_y) * scale))
                            p2 = (int(margin + (nx - min_x) * scale), int(margin + (ny - min_y) * scale))
                            cv2.line(canvas, p1, p2, (30, 30, 30), 2)
                            cur_x, cur_y = nx, ny
                    elif cmd in ("Z", "z"):
                        p1 = (int(margin + (cur_x - min_x) * scale), int(margin + (cur_y - min_y) * scale))
                        p2 = (int(margin + (start_x - min_x) * scale), int(margin + (start_y - min_y) * scale))
                        cv2.line(canvas, p1, p2, (30, 30, 30), 2)
                        cur_x, cur_y = start_x, start_y
        return canvas

    def build_reference_mask(self, clean_render: np.ndarray) -> np.ndarray:
        """Binarizes a clean ground-truth CAD render into an authoritative wall mask."""
        gray = cv2.cvtColor(clean_render, cv2.COLOR_BGR2GRAY) if clean_render.ndim == 3 else clean_render
        _, mask = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
        return mask

    def _match_deskew(self, mask: np.ndarray, skew_angle: float) -> np.ndarray:
        """Applies the pipeline's own deskew rotation to a mask, including canvas expansion.

        Mirrors ImagePreprocessor.rotate_image, but fills the border with 0 instead of paper
        white -- outside the rotated sheet there is no wall to find.
        """
        if abs(skew_angle) < 0.1:
            return mask

        h, w = mask.shape[:2]
        center = (w / 2.0, h / 2.0)
        M = cv2.getRotationMatrix2D(center, -skew_angle, 1.0)
        cos, sin = np.abs(M[0, 0]), np.abs(M[0, 1])
        new_w = int((h * sin) + (w * cos))
        new_h = int((h * cos) + (w * sin))
        M[0, 2] += (new_w / 2.0) - center[0]
        M[1, 2] += (new_h / 2.0) - center[1]

        return cv2.warpAffine(
            mask, M, (new_w, new_h),
            flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )

    def run_ground_truth_evaluation(
        self,
        reconstructor: FloorPlanReconstructor,
    ) -> Dict[str, Any]:
        """Runs the distortion pipeline on ground truth CADs and evaluates reconstruction.

        Unlike the sample benchmark, this scores against the ground-truth geometry itself,
        warped into the reconstruction's coordinate frame. The reference therefore survives
        a preprocessing failure, so losing the drawing costs points instead of earning them.
        """
        # Ensure at least one ground truth exists
        sample_gt_dxf = os.path.join(self.gt_dir, "sample_villa_gt.dxf")
        if not os.path.exists(sample_gt_dxf) and not any(f.endswith((".dxf", ".svg")) for f in os.listdir(self.gt_dir)):
            self.generate_synthetic_ground_truth_cad(sample_gt_dxf)

        # Discover all DXF and SVG files in gt_dir. DWG is not readable by ezdxf.
        all_files = sorted(os.listdir(self.gt_dir))
        gt_files = [os.path.join(self.gt_dir, f) for f in all_files if f.endswith((".dxf", ".svg"))]
        skipped_dwg = [f for f in all_files if f.lower().endswith(".dwg")]
        if skipped_dwg:
            print(f"[GroundTruthBenchmarker] Skipping {len(skipped_dwg)} DWG file(s) -- ezdxf cannot read DWG. "
                  f"Convert to DXF to include them: {', '.join(skipped_dwg[:3])}"
                  + (" ..." if len(skipped_dwg) > 3 else ""))

        eval_results: List[Dict[str, Any]] = []

        for gt_path in gt_files:
            base = os.path.splitext(os.path.basename(gt_path))[0]
            try:
                if gt_path.endswith(".svg"):
                    clean_render = self.render_svg_to_image(gt_path)
                else:
                    clean_render = self.render_cad_to_image(gt_path)
            except Exception as e:
                print(f"[GroundTruthBenchmarker] Could not render {base}: {e}")
                continue

            # Authoritative wall geometry, before any degradation
            gt_mask = self.build_reference_mask(clean_render)

            # Apply realistic optical distortions
            distorted_img, dist_meta = self.distortion_engine.apply_all_distortions(clean_render, seed=42)
            dist_path = os.path.join(self.output_dir, f"{base}_distorted.jpg")
            cv2.imwrite(dist_path, distorted_img)

            # Replay the geometry-moving distortions onto the reference so it stays aligned
            reference_mask = self.distortion_engine.warp_mask_like(gt_mask, dist_meta.get("geometry", {}))

            # Reconstruct with Scan2CAD pipeline
            t0 = time.time()
            fp, debug = reconstructor.reconstruct(distorted_img)
            elapsed = time.time() - t0

            # The pipeline deskews before vectorizing; move the reference into that same frame
            reference_mask = self._match_deskew(reference_mask, debug["preprocessed"]["skew_angle"])
            prep_shape = debug["preprocessed"]["geometry_mask"].shape[:2]
            if reference_mask.shape[:2] != prep_shape:
                reference_mask = cv2.resize(
                    reference_mask, (prep_shape[1], prep_shape[0]), interpolation=cv2.INTER_NEAREST
                )
            ref_path = os.path.join(self.output_dir, f"{base}_reference.png")
            cv2.imwrite(ref_path, reference_mask)

            # Render reconstructed CAD
            render_bgr = reconstructor.exporter.render_to_image(fp, width=clean_render.shape[1], height=clean_render.shape[0])

            # Quantitative evaluation & Reward Computation -- against ground truth, not self
            eval_res = self.evaluator.evaluate(
                image_name=f"{base}_distorted",
                original_bgr=distorted_img,
                binary_mask=debug["preprocessed"]["binary"],
                geometry_mask=debug["preprocessed"]["geometry_mask"],
                floor_plan=fp,
                reference_mask=reference_mask,
            )

            reward_data = self.reward_engine.compute_composite_reward(
                floor_plan=fp,
                eval_result=eval_res,
                render_bgr=render_bgr,
                original_bgr=distorted_img,
            )

            eval_results.append({
                "ground_truth_name": base,
                "distorted_image": dist_path,
                "reference_mask_image": ref_path,
                "distortion_metadata": dist_meta,
                "elapsed_sec": round(elapsed, 2),
                "walls_detected": len(fp.walls),
                "rooms_detected": len(fp.rooms),
                "metrics": eval_res.to_dict(),
                "reward": reward_data,
            })

        mean_reward = float(np.mean([r["reward"]["total_reward"] for r in eval_results])) if eval_results else 0.0
        return {
            "mean_reward": round(mean_reward, 2),
            "results": eval_results,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
