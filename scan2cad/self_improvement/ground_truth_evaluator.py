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

    def run_ground_truth_evaluation(
        self,
        reconstructor: FloorPlanReconstructor,
    ) -> Dict[str, Any]:
        """Runs the distortion pipeline on ground truth CADs and evaluates reconstruction."""
        # Ensure at least one ground truth exists
        sample_gt_dxf = os.path.join(self.gt_dir, "sample_villa_gt.dxf")
        if not os.path.exists(sample_gt_dxf) and not any(f.endswith((".dxf", ".svg")) for f in os.listdir(self.gt_dir)):
            self.generate_synthetic_ground_truth_cad(sample_gt_dxf)

        # Discover all DXF and SVG files in gt_dir
        gt_files = [
            os.path.join(self.gt_dir, f)
            for f in os.listdir(self.gt_dir)
            if f.endswith((".dxf", ".svg"))
        ]
        eval_results: List[Dict[str, Any]] = []

        for gt_path in gt_files:
            base = os.path.splitext(os.path.basename(gt_path))[0]
            if gt_path.endswith(".svg"):
                clean_render = self.render_svg_to_image(gt_path)
            else:
                clean_render = self.render_cad_to_image(gt_path)

            # Apply realistic optical distortions
            distorted_img, dist_meta = self.distortion_engine.apply_all_distortions(clean_render, seed=42)
            dist_path = os.path.join(self.output_dir, f"{base}_distorted.jpg")
            cv2.imwrite(dist_path, distorted_img)

            # Reconstruct with Scan2CAD pipeline
            t0 = time.time()
            fp, debug = reconstructor.reconstruct(distorted_img)
            elapsed = time.time() - t0

            # Render reconstructed CAD
            render_bgr = reconstructor.exporter.render_to_image(fp, width=clean_render.shape[1], height=clean_render.shape[0])

            # Quantitative evaluation & Reward Computation
            eval_res = self.evaluator.evaluate(
                image_name=f"{base}_distorted",
                original_bgr=distorted_img,
                binary_mask=debug["preprocessed"]["binary"],
                geometry_mask=debug["preprocessed"]["geometry_mask"],
                floor_plan=fp,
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
