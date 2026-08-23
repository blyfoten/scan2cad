"""End-to-end benchmark and self-improvement runner with HTML and Markdown reporting."""

from __future__ import annotations
import os
import sys
import argparse
import json
import time
from typing import Dict, Any, List, Optional
import numpy as np
import cv2

from scan2cad.pipeline import FloorPlanReconstructor
from scan2cad.models import UnitType
from scan2cad.self_improvement.metrics import MetricEvaluator, EvaluationResult
from scan2cad.self_improvement.visual_diff import VisualDiffEngine
from scan2cad.self_improvement.ai_critic import AICritic
from scan2cad.self_improvement.optimizer import (
    HyperparameterOptimizer,
    load_config,
    save_config,
    DEFAULT_PARAMETERS,
)
from scan2cad.self_improvement.code_improver import CodeImprover
from scan2cad.self_improvement.reward_engine import RewardEngine
from scan2cad.self_improvement.ground_truth_evaluator import GroundTruthBenchmarker
from scan2cad.self_improvement.agentic_evolver import AgenticEvolver


class BenchmarkRunner:
    """Runs batch evaluation, visual error diagnosis, SOTA AI critique, and auto-tuning."""

    def __init__(
        self,
        input_dir: str = "examples/input",
        output_dir: str = "examples/benchmark_results",
        gt_dir: str = "examples/ground_truth",
        use_ai_critic: bool = True,
        auto_tune: bool = False,
        eval_gt: bool = False,
        use_ai_preprocess: bool = False,
    ):
        self.input_dir = os.path.abspath(input_dir)
        self.output_dir = os.path.abspath(output_dir)
        self.gt_dir = os.path.abspath(gt_dir)
        self.use_ai_critic = use_ai_critic
        self.auto_tune = auto_tune
        self.eval_gt = eval_gt
        # AI preprocessing re-crops and re-rotates on every call, which moved sample scores by
        # up to 24 points between two runs of identical code. Off by default so that a score
        # difference means a code difference.
        self.use_ai_preprocess = use_ai_preprocess

        self.evaluator = MetricEvaluator()
        self.diff_engine = VisualDiffEngine()
        self.critic = AICritic()
        self.optimizer = HyperparameterOptimizer()
        self.code_improver = CodeImprover(history_dir=self.output_dir)
        self.reward_engine = RewardEngine()
        self.gt_benchmarker = GroundTruthBenchmarker(gt_dir=self.gt_dir, output_dir=os.path.join(self.output_dir, "gt_eval"))
        self.agentic_evolver = AgenticEvolver(gt_dir=self.gt_dir, output_dir=os.path.join(self.output_dir, "evolution"))

        os.makedirs(self.output_dir, exist_ok=True)

    def discover_images(self) -> List[str]:
        """Finds all blueprint images in the input directory."""
        if not os.path.exists(self.input_dir):
            return []
        valid_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".pdf"}
        files = []
        for f in sorted(os.listdir(self.input_dir)):
            ext = os.path.splitext(f)[1].lower()
            if ext in valid_exts:
                files.append(os.path.join(self.input_dir, f))
        return files

    def run_benchmark(
        self,
        parameters: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Runs evaluation over all discovered blueprint images with the given parameter set."""
        params = parameters or load_config()
        images = self.discover_images()

        if not images:
            print(f"[BenchmarkRunner] No images found in '{self.input_dir}'")
            return {"mean_score": 0.0, "results": []}

        print(f"\n=======================================================")
        print(f"  SCAN2CAD SOTA BENCHMARK & SELF-IMPROVEMENT RUNNER")
        print(f"  Evaluating {len(images)} blueprint samples with parameters:")
        for k, v in params.items():
            print(f"    * {k}: {v}")
        print(f"=======================================================\n")

        reconstructor = FloorPlanReconstructor(
            deskew=params.get("deskew", True),
            target_unit=UnitType.METERS,
            orthogonal_snap_deg=params.get("orthogonal_snap_deg", 8.0),
            endpoint_snap_dist_px=params.get("endpoint_snap_dist_px", 20.0),
            min_wall_len_px=params.get("min_wall_len_px", 25.0),
            collinear_gap_max_px=params.get("collinear_gap_max_px", 35.0),
            use_ai=self.use_ai_preprocess,
        )

        results: List[Dict[str, Any]] = []
        critic_suggestions: List[Dict[str, Any]] = []
        total_score = 0.0

        for img_path in images:
            img_name = os.path.basename(img_path)
            print(f"[*] Processing: {img_name}...")
            t0 = time.time()

            base_name = os.path.splitext(img_name)[0]
            out_dxf = os.path.join(self.output_dir, f"{base_name}_cad.dxf")

            try:
                res = reconstructor.process_and_export(
                    img_path,
                    out_dxf,
                    render_png=True,
                    render_jpg=True,
                )
                fp = res["floor_plan"]
                prep = res["debug"]["preprocessed"]
                det = res["debug"]["detection"]

                # 1. Compute Quantitative Metrics
                eval_res = self.evaluator.evaluate(
                    image_name=img_name,
                    original_bgr=prep["original_bgr"],
                    binary_mask=prep["binary"],
                    geometry_mask=prep["geometry_mask"],
                    floor_plan=fp,
                )

                # 2. Render 3-Panel Visual Comparison Sheet
                comp_path = os.path.join(self.output_dir, f"{base_name}_diff_3panel.jpg")
                three_panel = self.diff_engine.create_three_panel_comparison(
                    original_bgr=prep["original_bgr"],
                    floor_plan=fp,
                    geometry_mask=prep["geometry_mask"],
                    eval_result=eval_res,
                    output_path=comp_path,
                )

                # 3. Multimodal SOTA AI Critic Evaluation
                critique_data = {}
                if self.use_ai_critic and self.critic.is_available():
                    print(f"    -> Running SOTA AI Critic (Gemini 3.7 / GPT-5.6 Sol)...")
                    critique_data = self.critic.critique(three_panel, eval_res)
                    if "recommended_parameter_tuning" in critique_data:
                        critic_suggestions.append(critique_data["recommended_parameter_tuning"])

                elapsed = time.time() - t0
                print(f"    [+] Score: {eval_res.overall_score:.1f}/100 | IoU: {eval_res.wall_iou:.2f} | Walls: {len(fp.walls)} | Doors: {len(fp.openings)} ({elapsed:.1f}s)")
                if eval_res.degenerate_reference:
                    print(f"    [!] PREPROCESSING FAILURE: geometry mask covers only "
                          f"{100 * eval_res.reference_coverage:.3f}% of the sheet. The drawing was lost "
                          f"before vectorization, so this score is not evidence of quality.")

                results.append({
                    "image_name": img_name,
                    "metrics": eval_res.to_dict(),
                    "files": res["files"],
                    "three_panel_image": comp_path,
                    "critique": critique_data,
                    "elapsed_sec": round(elapsed, 2),
                })
                total_score += eval_res.overall_score

            except Exception as e:
                print(f"    [-] Error evaluating {img_name}: {e}")
                results.append({
                    "image_name": img_name,
                    "error": str(e),
                })

        mean_score = total_score / max(1, len(results))
        failed = [r for r in results if "error" in r]
        degenerate = [r for r in results if r.get("metrics", {}).get("degenerate_reference")]
        print(f"\n=======================================================")
        print(f"  BENCHMARK SUMMARY")
        print(f"  Mean Quality Score: {mean_score:.2f} / 100")
        if failed:
            print(f"  Errored samples: {len(failed)} ({', '.join(r['image_name'] for r in failed)})")
        if degenerate:
            print(f"  Preprocessing failures: {len(degenerate)} ({', '.join(r['image_name'] for r in degenerate)})")
        if not self.use_ai_preprocess:
            print(f"  Deterministic run (AI preprocessing off) -- scores comparable across runs.")
        print(f"=======================================================\n")

        report_data = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "mean_score": round(mean_score, 2),
            "parameters": params,
            "sample_count": len(results),
            "results": results,
            "critic_suggestions": critic_suggestions,
        }

        # Record Code-Level Self-Improvement & Patch Proposals
        critique_diagnoses = [r["critique"] for r in results if "critique" in r and r["critique"]]
        code_cycle = self.code_improver.record_improvement_cycle(
            benchmark_mean_score=mean_score,
            critique_diagnoses=critique_diagnoses,
            applied_parameters=params,
        )
        report_data["code_improvement_cycle"] = code_cycle

        # Generate HTML and Markdown Reports
        self.generate_html_report(report_data)
        self.generate_markdown_report(report_data)

        # 4. Ground-Truth Evaluation if requested
        if self.eval_gt:
            print("\n[+] Running Ground-Truth Distortion Evaluation...")
            gt_report = self.gt_benchmarker.run_ground_truth_evaluation(reconstructor)
            report_data["ground_truth"] = gt_report
            if gt_report["results"]:
                print(f"    Ground-truth samples: {len(gt_report['results'])} | "
                      f"Mean composite reward: {gt_report['mean_reward']:.2f}/100")
                for r in gt_report["results"]:
                    m = r["metrics"]
                    print(f"      - {r['ground_truth_name']}: score {m['overall_score']:.1f} | "
                          f"IoU {m['wall_iou']:.3f} | recall {m['wall_recall']:.3f} | "
                          f"walls {r['walls_detected']} | rooms {r['rooms_detected']}")
            else:
                print(f"    No renderable ground truth found in {self.gt_dir} (need .dxf or .svg).")

        # 5. Auto-Tuning Optimization Loop if requested
        if self.auto_tune:
            print("\n[+] Initiating Self-Improvement Parameter Auto-Tuning...")
            self.execute_auto_tune(report_data)

        return report_data

    def execute_auto_tune(self, baseline_report: Dict[str, Any]) -> None:
        """Evaluates parameter candidates and commits the highest scoring configuration."""
        baseline_score = baseline_report["mean_score"]
        candidates = self.optimizer.generate_tuning_candidates(baseline_report.get("critic_suggestions"))

        best_score = baseline_score
        best_params = baseline_report["parameters"]

        # A sweep is tens of minutes of compute. Record every candidate as it completes and
        # survive a failing one, so a single error cannot discard the whole run -- which is
        # exactly what a UnicodeEncodeError in this loop's success message used to do.
        sweep_path = os.path.join(self.output_dir, "auto_tune_sweep.json")
        sweep: Dict[str, Any] = {
            "baseline_score": round(baseline_score, 2),
            "baseline_parameters": baseline_report["parameters"],
            "candidates": [],
        }

        def record() -> None:
            sweep["best_score"] = round(best_score, 2)
            sweep["best_parameters"] = best_params
            try:
                with open(sweep_path, "w", encoding="utf-8") as fh:
                    json.dump(sweep, fh, indent=2)
            except OSError as e:
                print(f"    [-] Could not write sweep log: {e}")

        record()

        for idx, cand in enumerate(candidates):
            if cand == baseline_report["parameters"]:
                continue
            print(f"\n[*] Evaluating Candidate #{idx + 1}/{len(candidates)}: {cand}")
            try:
                temp_runner = BenchmarkRunner(
                    input_dir=self.input_dir,
                    output_dir=os.path.join(self.output_dir, f"tune_cand_{idx + 1}"),
                    use_ai_critic=False,
                    auto_tune=False,
                    use_ai_preprocess=self.use_ai_preprocess,
                )
                cand_report = temp_runner.run_benchmark(parameters=cand)
                cand_score = cand_report["mean_score"]
            except Exception as e:
                print(f"    [-] Candidate #{idx + 1} failed: {type(e).__name__}: {e}")
                sweep["candidates"].append({"index": idx + 1, "parameters": cand, "error": str(e)})
                record()
                continue

            sweep["candidates"].append({
                "index": idx + 1,
                "parameters": cand,
                "mean_score": round(cand_score, 2),
            })

            if cand_score > best_score:
                print(f"    [IMPROVEMENT FOUND] Score increased from {best_score:.2f} -> {cand_score:.2f}")
                best_score = cand_score
                best_params = cand
            record()

        print(f"\n[+] Sweep log: {sweep_path}")
        if best_score > baseline_score:
            save_config(best_params, best_score)
            print(f"[+] Saved upgraded configuration (Score: {best_score:.2f}) to config.json")
            for k in sorted(best_params):
                if baseline_report["parameters"].get(k) != best_params[k]:
                    print(f"      {k}: {baseline_report['parameters'].get(k)} -> {best_params[k]}")
        else:
            print(f"[+] Baseline parameters remain optimal (Score: {baseline_score:.2f}).")

    def generate_html_report(self, report_data: Dict[str, Any]) -> str:
        """Generates a rich, interactive HTML visual benchmark report."""
        html_path = os.path.join(self.output_dir, "benchmark_report.html")

        cards_html = []
        for r in report_data["results"]:
            if "error" in r:
                continue
            m = r["metrics"]
            crit = r.get("critique", {})
            img_rel = os.path.relpath(r["three_panel_image"], self.output_dir)

            disc_html = "".join(f"<li>{d}</li>" for d in crit.get("critical_discrepancies", []))
            adj_html = "".join(f"<li>{a}</li>" for a in crit.get("algorithmic_code_adjustments", []))

            card = f"""
            <div class="card">
              <div class="card-header">
                <h3>📄 {r['image_name']}</h3>
                <span class="badge {'badge-high' if m['overall_score'] >= 75 else 'badge-med'}">
                  Score: {m['overall_score']:.1f}/100
                </span>
              </div>
              <div class="metrics-grid">
                <div class="metric"><span class="lbl">Wall IoU</span><span class="val">{m['wall_iou']:.3f}</span></div>
                <div class="metric"><span class="lbl">Precision</span><span class="val">{m['wall_precision']:.3f}</span></div>
                <div class="metric"><span class="lbl">Recall</span><span class="val">{m['wall_recall']:.3f}</span></div>
                <div class="metric"><span class="lbl">Topology</span><span class="val">{m['topological_connectivity']:.3f}</span></div>
                <div class="metric"><span class="lbl">Noise Rejection</span><span class="val">{m['noise_rejection_score']:.3f}</span></div>
                <div class="metric"><span class="lbl">Walls Detected</span><span class="val">{m['metrics_breakdown'].get('cad_walls_count', 0)}</span></div>
              </div>
              
              <div class="image-preview">
                <img src="{img_rel}" alt="3-Panel Diagnostic">
              </div>

              {f'''
              <div class="ai-critique-box">
                <h4>🤖 SOTA AI Critic Assessment (Source Code Aware)</h4>
                <p class="summary">{crit.get("visual_assessment_summary", "")}</p>
                
                {f'<div class="code-files-badge"><strong>Source Code Inspected:</strong> ' + ", ".join(f'<code>{f}</code>' for f in crit.get("target_source_files_involved", [])) + '</div>' if crit.get("target_source_files_involved") else ''}

                <div class="critique-columns">
                  <div>
                    <strong>Identified Discrepancies:</strong>
                    <ul>{disc_html}</ul>
                  </div>
                  <div>
                    <strong>Suggested Algorithmic Fixes:</strong>
                    <ul>{adj_html}</ul>
                  </div>
                </div>

                {f'''
                <div class="code-patches-section">
                  <strong>💡 Proposed Code Refactoring:</strong>
                  {"".join(f'<div class="patch-item"><strong>{p.get("target_file", "")}</strong> ({p.get("function_or_class", "")}): <em>{p.get("description", "")}</em><pre><code>{p.get("code_diff", "")}</code></pre></div>' for p in crit.get("proposed_code_patches", []))}
                </div>
                ''' if crit.get("proposed_code_patches") else ''}
              </div>
              ''' if crit else ''}
            </div>
            """
            cards_html.append(card)

        html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Scan2CAD Self-Improvement & Benchmark Report</title>
  <style>
    :root {{
      --bg: #0f172a;
      --card-bg: #1e293b;
      --border: #334155;
      --text: #f8fafc;
      --text-muted: #94a3b8;
      --primary: #38bdf8;
      --success: #34d399;
      --warning: #fbbf24;
      --danger: #f87171;
    }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      margin: 0;
      padding: 30px;
    }}
    .header {{
      background: var(--card-bg);
      padding: 24px;
      border-radius: 12px;
      border: 1px solid var(--border);
      margin-bottom: 24px;
    }}
    .title {{ font-size: 26px; font-weight: 700; color: var(--primary); margin: 0 0 8px 0; }}
    .subtitle {{ color: var(--text-muted); font-size: 14px; margin: 0; }}
    .overview-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
      gap: 16px;
      margin-top: 16px;
    }}
    .overview-card {{
      background: rgba(255,255,255,0.03);
      padding: 16px;
      border-radius: 8px;
      border: 1px solid var(--border);
      text-align: center;
    }}
    .overview-val {{ font-size: 28px; font-weight: 700; color: var(--success); }}
    .overview-lbl {{ font-size: 12px; color: var(--text-muted); text-transform: uppercase; margin-top: 4px; }}
    .card {{
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px;
      margin-bottom: 24px;
    }}
    .card-header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 16px;
    }}
    .badge {{
      padding: 6px 12px;
      border-radius: 20px;
      font-weight: 600;
      font-size: 14px;
    }}
    .badge-high {{ background: rgba(52, 211, 153, 0.2); color: var(--success); }}
    .badge-med {{ background: rgba(251, 191, 36, 0.2); color: var(--warning); }}
    .metrics-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
      gap: 12px;
      margin-bottom: 16px;
    }}
    .metric {{
      background: rgba(0,0,0,0.2);
      padding: 10px;
      border-radius: 6px;
      text-align: center;
    }}
    .metric .lbl {{ display: block; font-size: 11px; color: var(--text-muted); }}
    .metric .val {{ display: block; font-size: 16px; font-weight: 600; color: var(--primary); margin-top: 2px; }}
    .image-preview img {{
      width: 100%;
      border-radius: 8px;
      border: 1px solid var(--border);
      margin-bottom: 16px;
    }}
    .ai-critique-box {{
      background: rgba(56, 189, 248, 0.05);
      border: 1px solid rgba(56, 189, 248, 0.2);
      border-radius: 8px;
      padding: 16px;
    }}
    .ai-critique-box h4 {{ margin: 0 0 8px 0; color: var(--primary); font-size: 15px; }}
    .ai-critique-box .summary {{ font-size: 13px; margin-bottom: 12px; line-height: 1.5; }}
    .critique-columns {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 16px;
      font-size: 12px;
    }}
    .code-files-badge {{
      background: rgba(255,255,255,0.06);
      padding: 6px 10px;
      border-radius: 6px;
      margin-bottom: 12px;
      font-size: 12px;
    }}
    .code-files-badge code {{
      color: var(--primary);
      background: rgba(56,189,248,0.1);
      padding: 2px 6px;
      border-radius: 4px;
      margin: 0 4px;
    }}
    .code-patches-section {{
      margin-top: 14px;
      padding-top: 12px;
      border-top: 1px solid rgba(255,255,255,0.1);
      font-size: 12px;
    }}
    .patch-item {{
      background: rgba(0,0,0,0.3);
      padding: 10px;
      border-radius: 6px;
      margin-top: 8px;
      border: 1px solid rgba(255,255,255,0.08);
    }}
    .patch-item pre {{
      margin: 8px 0 0 0;
      background: #090d16;
      padding: 8px;
      border-radius: 4px;
      overflow-x: auto;
      color: #38bdf8;
    }}
    ul {{ margin: 6px 0 0 16px; padding: 0; }}
    li {{ margin-bottom: 4px; color: var(--text-muted); }}
  </style>
</head>
<body>
  <div class="header">
    <div class="title">📐 Scan2CAD Benchmark & Self-Improvement Report</div>
    <div class="subtitle">Generated at {report_data['timestamp']} across {report_data['sample_count']} blueprint test samples</div>
    <div class="overview-grid">
      <div class="overview-card">
        <div class="overview-val">{report_data['mean_score']:.1f}/100</div>
        <div class="overview-lbl">Aggregate Benchmark Score</div>
      </div>
      <div class="overview-card">
        <div class="overview-val">{report_data['sample_count']}</div>
        <div class="overview-lbl">Blueprints Evaluated</div>
      </div>
      <div class="overview-card">
        <div class="overview-val">{report_data['parameters'].get('endpoint_snap_dist_px', 20.0)} px</div>
        <div class="overview-lbl">Snap Distance</div>
      </div>
      <div class="overview-card">
        <div class="overview-val">{report_data['parameters'].get('min_wall_len_px', 25.0)} px</div>
        <div class="overview-lbl">Min Wall Length</div>
      </div>
    </div>
  </div>

  {''.join(cards_html)}
</body>
</html>
"""
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(html_content)
        return html_path

    def generate_markdown_report(self, report_data: Dict[str, Any]) -> str:
        """Generates a summary Markdown report."""
        md_path = os.path.join(self.output_dir, "benchmark_report.md")
        lines = [
            f"# Scan2CAD Benchmark & Self-Improvement Report",
            f"**Timestamp**: {report_data['timestamp']}",
            f"**Mean Benchmark Score**: **{report_data['mean_score']:.2f} / 100**",
            f"**Samples Evaluated**: {report_data['sample_count']}\n",
            f"## 📊 Sample Metrics Breakdown\n",
            f"| Blueprint Sample | Overall Score | Wall IoU | Precision | Recall | Topology | Detected Walls |",
            f"| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]

        for r in report_data["results"]:
            if "error" in r:
                lines.append(f"| {r['image_name']} | ERROR | - | - | - | - | - |")
                continue
            m = r["metrics"]
            lines.append(
                f"| `{r['image_name']}` | **{m['overall_score']:.1f}** | {m['wall_iou']:.3f} | {m['wall_precision']:.3f} | {m['wall_recall']:.3f} | {m['topological_connectivity']:.3f} | {m['metrics_breakdown'].get('cad_walls_count', 0)} |"
            )

        with open(md_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        return md_path


def main():
    parser = argparse.ArgumentParser(description="Scan2CAD Self-Improvement & Benchmark Runner")
    parser.add_argument("--input-dir", default="examples/input", help="Directory containing sample blueprints")
    parser.add_argument("--output-dir", default="examples/benchmark_results", help="Directory to save benchmark reports")
    parser.add_argument("--gt-dir", default="examples/ground_truth", help="Directory of clean ground-truth CAD files (.dxf/.svg; DWG is not readable)")
    parser.add_argument("--eval-gt", action="store_true", help="Distort ground-truth CAD and score against it -- the only mode with a real reference")
    parser.add_argument("--no-ai", action="store_true", help="Disable the AI critic")
    parser.add_argument("--ai-preprocess", action="store_true", help="Enable AI crop/rotate preprocessing (nondeterministic: makes runs non-comparable)")
    parser.add_argument("--auto-tune", action="store_true", help="Automatically search and commit optimal hyperparameters")
    args = parser.parse_args()

    runner = BenchmarkRunner(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        gt_dir=args.gt_dir,
        use_ai_critic=not args.no_ai,
        auto_tune=args.auto_tune,
        eval_gt=args.eval_gt,
        use_ai_preprocess=args.ai_preprocess,
    )
    runner.run_benchmark()


if __name__ == "__main__":
    main()
