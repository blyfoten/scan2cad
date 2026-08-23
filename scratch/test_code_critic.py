import os, sys
sys.path.insert(0, ".")
import cv2
from scan2cad.self_improvement.metrics import MetricEvaluator
from scan2cad.self_improvement.visual_diff import VisualDiffEngine
from scan2cad.self_improvement.ai_critic import AICritic
from scan2cad.pipeline import FloorPlanReconstructor

img_path = "examples/input/villa-sandstrom-planritning.width-1000.jpg"
img = cv2.imread(img_path)
rec = FloorPlanReconstructor()
fp, debug = rec.reconstruct(img)

evaluator = MetricEvaluator()
eval_res = evaluator.evaluate(
    "villa-sandstrom",
    img,
    debug["preprocessed"]["binary"],
    debug["preprocessed"]["geometry_mask"],
    fp,
)

diff_engine = VisualDiffEngine()
three_panel = diff_engine.create_three_panel_comparison(
    img, fp, debug["preprocessed"]["geometry_mask"], eval_res
)

critic = AICritic()
critique = critic.critique(three_panel, eval_res)

print("\n================== SOTA CODE-AWARE CRITIC ==================")
print("Visual Summary:", critique.get("visual_assessment_summary"))
print("Source Files Involved:", critique.get("target_source_files_involved"))
print("Proposed Code Patches Count:", len(critique.get("proposed_code_patches", [])))
for idx, p in enumerate(critique.get("proposed_code_patches", []), 1):
    print(f"\n[Patch {idx}] File: {p.get('target_file')} | Method: {p.get('function_or_class')}")
    print(f"  Rationale: {p.get('description')}")
    print(f"  Diff:\n{p.get('code_diff')}")
print("============================================================\n")
