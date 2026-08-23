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
from scan2cad.self_improvement.svg_render import render_svg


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
        """Renders DXF geometry to a clean raster via ezdxf's own drawing frontend.

        The previous implementation walked the modelspace by hand and drew only LINE and
        LWPOLYLINE at a hardcoded 2-4 px width. Everything else in a real drawing -- ARC,
        CIRCLE, POLYLINE, SPLINE, HATCH and above all INSERT block references, which is where
        most architectural geometry lives -- was silently dropped, and true lineweights were
        replaced by fat uniform strokes. ezdxf's frontend resolves blocks and linetypes properly.
        """
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from ezdxf.addons.drawing import Frontend, RenderContext
        from ezdxf.addons.drawing.config import ColorPolicy, Configuration
        from ezdxf.addons.drawing.matplotlib import MatplotlibBackend

        doc = ezdxf.readfile(dxf_path)

        dpi = 100
        fig = plt.figure(figsize=(img_width / dpi, img_height / dpi), dpi=dpi)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_facecolor("#ffffff")
        ax.set_aspect("equal")
        ax.axis("off")

        ctx = RenderContext(doc)
        # ACI colour 7 means "black on light paper, white on a dark screen". The renderer
        # assumes a dark screen by default, so on a white canvas every colour-7 entity -- which
        # is most of an architectural drawing -- came out white and invisible. Force black ink.
        ctx.current_layout_properties.set_colors(bg="#FFFFFF")
        config = Configuration(color_policy=ColorPolicy.BLACK)

        try:
            Frontend(ctx, MatplotlibBackend(ax), config=config).draw_layout(doc.modelspace(), finalize=True)
            fig.canvas.draw()
            buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
            canvas = cv2.cvtColor(buf, cv2.COLOR_RGB2BGR).copy()
        finally:
            plt.close(fig)

        if canvas.shape[0] != img_height or canvas.shape[1] != img_width:
            canvas = cv2.resize(canvas, (img_width, img_height), interpolation=cv2.INTER_AREA)
        return canvas

    def render_svg_to_image(
        self,
        svg_path: str,
        img_width: int = 1600,
        img_height: int = 1200,
        include_text: bool = False,
    ) -> np.ndarray:
        """Renders an SVG ground-truth drawing. See svg_render for why this is not inline."""
        return render_svg(
            svg_path,
            img_width=img_width,
            img_height=img_height,
            include_text=include_text,
        )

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
        dxf_stems = {os.path.splitext(f)[0] for f in all_files if f.lower().endswith(".dxf")}

        gt_files = []
        for f in all_files:
            stem, ext = os.path.splitext(f)
            if ext.lower() == ".dxf":
                gt_files.append(os.path.join(self.gt_dir, f))
            elif ext.lower() == ".svg" and stem not in dxf_stems:
                # A DXF of the same drawing is the better reference: real CAD entities rather
                # than an export that has already been flattened to paths.
                gt_files.append(os.path.join(self.gt_dir, f))

        skipped_dwg = [f for f in all_files
                       if f.lower().endswith(".dwg") and os.path.splitext(f)[0] not in dxf_stems]
        if skipped_dwg:
            print(f"[GroundTruthBenchmarker] Skipping {len(skipped_dwg)} DWG file(s) -- ezdxf cannot read DWG. "
                  f"Convert with: python -m scan2cad.self_improvement.dwg_convert --dir {self.gt_dir}")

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
