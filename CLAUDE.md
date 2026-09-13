# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

All commands assume the repo root as cwd.

```bash
pytest -q                                        # full suite (~56s, 86 tests, all passing)
pytest tests/test_pipeline.py -v                 # one file
pytest tests/test_pipeline.py::test_full_reconstruction_pipeline -v   # one test

python -m scan2cad.cli -i blueprint.png -o out.dwg --unit m          # CLI conversion
python -m scan2cad.cli -i in.png -o out.dwg --calib "150,680,850,680,7.00" --svg-preview p.svg
python -m scan2cad.ui.app                                            # web studio on 127.0.0.1:8000
python examples/demo_sample.py                                       # synthesize a plan + reconstruct it

python -m scan2cad.self_improvement.runner --no-ai       # deterministic benchmark of examples/input/
python -m scan2cad.self_improvement.runner               # + AI critic (billed API calls)
python -m scan2cad.self_improvement.runner --eval-gt     # + score against ground truth (the only real reference)
python -m scan2cad.self_improvement.runner --auto-tune   # + hyperparameter search, writes scan2cad/config.json
python -m scan2cad.self_improvement.runner --ai-preprocess   # opt into AI crop/rotate (makes runs non-comparable)

python -m scan2cad.self_improvement.backend_compare                      # cv vs pdf_vector, reference-free scoring
python -m scan2cad.self_improvement.backend_compare --backends model     # + one cached vision call per sheet (billed once)
```

Benchmark runs are deterministic by default: AI preprocessing is off, because it re-crops and
re-rotates per call and moved sample scores by up to 24 points between runs of identical code.

There is no linter or formatter configured.

## Architecture

The core is a single linear pipeline, `FloorPlanReconstructor` in `scan2cad/pipeline.py`. Reading
that one file end-to-end explains most of the system; every other module is a stage it calls.

Raster in → dataclasses in `scan2cad/models.py` (`FloorPlanData` holding `Wall` / `Opening` / `Room`
/ `DimensionAnnotation` plus a `ScaleInfo`) → DXF out. `FloorPlanData` is the single currency passed
between stages; anything new the pipeline learns belongs on it or in its `metadata` dict.

Stage order in `reconstruct()`:

1. **`preprocess.ImagePreprocessor`** — loads path/bytes/file-object/ndarray (PDF via pdf2image),
   deskews with a Hough/Radon estimate, binarizes, then splits `binary` into a `geometry_mask`
   (thick strokes = walls) and a `text_mask` (thin strokes = annotations, dimension witness lines).
   That geometry/text split is what makes the later stages tractable — most downstream code takes
   one mask or the other, not the raw image.
2. **`ai_analyzer.AIAnalyzer`** (optional) — one multimodal call returning rotation, a normalized
   crop box, sheet scale, and room names. Applied *before* geometric preprocessing, so rotation and
   crop change the pixel coordinate frame everything else uses.
3. **`detection.FeatureDetector`** — wall-thickness estimate via distance transform, door swing arcs,
   windows. It also produces `raw_centerlines`, but the pipeline no longer uses those for walls
   (see below).
4. **`scale_dimension.ScaleAndDimensionAnalyzer`** — OCR (easyocr first, pytesseract fallback, both
   silently degrading to empty results), parses strings like `3.50 m`, `3500`, `12'-6"`,
   `Scale 1:100`, and associates each with a nearby thin line to get a px↔real-unit ratio. Scale
   precedence in the pipeline: `custom_scale` → `manual_calibration` (2 points + real distance) →
   AI-reported `1:50` heuristic → OCR estimate → fallback.
5. **`sdf_vectorizer.SDFVectorizer`** — the actual vectorizer. Three sub-engines in one file:
   `SDFField` (Euclidean distance transform → medial-axis ridges carrying per-pixel thickness),
   `ManhattanContourRegularizer` (orthogonal snapping, collinear merging, endpoint/junction
   snapping), `PlanarGraphEngine` (networkx cycle basis over wall endpoints → closed room polygons).
   Wall thickness comes from the distance field, and `thickness >= 0.18 m` is what makes a wall
   EXTERIOR.
6. **`semantic_layerizer.SemanticLayerizer`** — re-applies the exterior/interior threshold and buckets
   entities; currently only feeds counts into `metadata["layer_summary"]`.
7. **`cad_exporter.CADExporter`** — builds the ezdxf R2018 document. This is where the image→CAD
   coordinate flip happens (`_transform_point`: Y is inverted because raster Y grows downward and CAD
   Y grows up, and px are multiplied by `units_per_pixel`). `export()` writes `.dxf`, tries DWG
   conversion, and renders `.png` / `.jpg` / `_comparison.jpg`.

### Things that will mislead you if you only skim

- `vectorizer.py` (`GeometricVectorizer`, the legacy Hough-line / double-wall-pairing path that
  `SDFVectorizer` replaced) and `ai_precision_reconstructor.py` are **not on the call path**. The
  pipeline used to construct both without ever calling them; those constructions are gone, and both
  modules are excluded from the AI critic's context. They remain on disk — a change there cannot
  affect output, so verify the call path before editing either.
- Layer names exist in two unrelated places: `CADExporter._setup_layers` defines the layers actually
  written to DXF (`WALLS_EXTERIOR`, `WALLS_INTERIOR`, `DOORS`, `WINDOWS`, `DIMENSIONS`,
  `ROOM_LABELS`, …), while `SemanticLayerizer.LAYER_MAPPING` holds AIA-style names (`A-WALL-EXTR`, …)
  that nothing consumes. Change the exporter, not the mapping.
- DWG output is best-effort: `convert_dxf_to_dwg` shells out to `dxf2dwg` (LibreDWG) or ODA File
  Converter at hardcoded Windows paths, and when neither exists `export()` silently sets
  `result["dwg"] = dxf_path`. A `dwg` key in the result does not prove a DWG was produced.
- `scan2cad/config.json` (tuned hyperparameters) is written by `--auto-tune` and read by the
  benchmark runner only — the CLI, UI, and library API do **not** read it; they take constructor
  kwargs.

### Optional dependencies degrade silently

Nearly every external capability is wrapped in a bare `except: pass`: OCR engines, PDF rendering, AI
providers, DWG conversion. A run that produces zero dimensions or no AI metadata usually means a
missing dependency or key, not a logic bug — check for the module before debugging the algorithm.
`requirements.txt` and `pyproject.toml` now list every import, with the optional groups
(`ocr`, `ai`, `pdf`) marking what degrades silently when absent.

## AI provider usage

`.env` at the repo root is loaded manually by `ai_analyzer._load_env()` (no python-dotenv), and only
`GEMINI_API_KEY` / `OPENAI_API_KEY` are actually read by the code.

Every AI call site iterates a list of model names newest-first and falls through to the next on
exception (`gemini-3.7-flash` → `gemini-3.1-pro-preview` → `gemini-2.5-pro`; `gpt-5.6-sol` →
`gpt-5.6-terra` → `o3-mini` → `gpt-4o`). These IDs are current and served by both providers —
verify against `client.models.list()` before assuming one is wrong, since they postdate most
training cutoffs. Call sites: `ai_analyzer.py`, `ai_precision_reconstructor.py`,
`self_improvement/ai_critic.py`, `self_improvement/reward_engine.py`.

Pass `use_ai=False` to `FloorPlanReconstructor` for deterministic, offline behavior — the tests all
do this, and so should any repro you write.

## Perception backends and reference-free quality

Two newer modules sit beside the pipeline rather than inside it, added to answer one question
empirically: is a frontier vision model now better at reading a sheet than the geometry code?

`scan2cad/observation.py` is the seam. An `ObservationSet` is what a backend *saw* -- classified
strokes with their drawn width, text with parsed millimetre values, symbol boxes -- and
deliberately not a floor plan: nothing is joined, snapped or regularised. `assemble()` turns one
into `FloorPlanData` and is shared by every backend, so a score difference is a perception
difference and nothing else. That function is also where an axis/constraint solver belongs; it
currently reuses `ManhattanContourRegularizer` + `PlanarGraphEngine`, which snap locally and
pairwise and do **not** make coordinates exact.

`scan2cad/perception.py` holds three backends behind that seam:

- `CVBackend` -- preprocessing, wall-mask solidification and the SDF medial axis, stopped before
  assembly. Shallower than `FloorPlanReconstructor` on purpose.
- `PdfVectorBackend` -- the original CAD paths still inside a plotted PDF, with real pen weights
  and real characters. Where it applies it should win outright. It knows `mm_per_pixel` exactly,
  and when the title block does not give the plot ratio it infers one from a dimension string and
  snaps it to `standards.PLOT_SCALES`, declining rather than guessing if nothing lands within 15%.
- `ModelBackend` -- one vision call returning wall centrelines, dimensions, symbols and room
  names. Tries `gpt-6-astra` first. Responses are cached on disk by image hash and prompt
  version, so a corpus run costs one call per sheet once and is free and reproducible after.

`python -m scan2cad.self_improvement.backend_compare --backends cv,pdf_vector` runs them over
`examples/input/` and writes `backend_comparison.{json,md}`. A backend must never raise: an
empty `ObservationSet` with a reason in `meta` is a result, and `PdfVectorBackend` declining a
raster scan is correct behaviour, which is why per-backend means are taken over handled sheets
with the coverage figure beside them.

`scan2cad/quality.py` scores a `FloorPlanData` with no reference at all, so it runs on all 17
corpus sheets rather than the 6 with ground truth: `junction_closure` (do walls actually meet),
`room_closure`, `dimension_agreement` (does geometry match the strings on the sheet),
`grid_conformance` (do axis *spacings* land on the 100 mm module -- spacings, because the sheet
origin is an arbitrary image corner), `thickness_conformance`. `MetricEvaluator` cannot see any
of these: pixel overlap is indifferent to whether two walls share a corner.

Two properties of that module are load-bearing and easy to undo by accident:

- **A metric with no evidence returns `available=False` and is excluded from the aggregate**,
  never scored 1.0. The weights renormalise over what was measurable, and `coverage` says how
  much that was.
- **Every tolerance is capped.** They all grow with millimetres per pixel, so on a sheet whose
  scale is wrong they would grow until they match anything -- the first corpus run returned 1.00
  for `grid_conformance` and `thickness_conformance` on a sheet scaled 10x out, its best scores
  on its worst drawing. Past `MAX_GRID_TOLERANCE_FRACTION`, `MAX_THICKNESS_TOLERANCE_MM` and
  `MAX_DIMENSION_TOLERANCE_MM` the metric declines instead. `observation.MIN/MAX_SHEET_SPAN_MM`
  guards the same failure upstream by rejecting a scale implying a 434 m building.

`scan2cad/standards.py` holds the Swedish conventions these lean on -- 100 mm module, wall
thicknesses, door modulmått, plot ratios, room vocabulary, BH90 layer names. They are priors, not
rules: `snap_to_set` reports a residual and a `matched` flag, and an unmatched measurement comes
back untouched. Snapping a measurement that was never close fabricates geometry.

## Self-improvement subsystem

`scan2cad/self_improvement/` is a benchmarking and auto-tuning harness around the pipeline, driven by
`runner.BenchmarkRunner`. It processes `examples/input/`, scores each result with
`metrics.MetricEvaluator` (wall IoU, topological connectivity, fragmentation, room closure →
`overall_score` 0-100), renders 3-panel diff sheets via `visual_diff`, optionally asks a vision model
to critique the render alongside the source code (`ai_critic` + `codebase_reader`), and writes
Markdown/HTML reports plus proposed code patches into `examples/benchmark_results/`.

A plain run exercises `MetricEvaluator` → `VisualDiffEngine` → `AICritic` → `CodeImprover` →
reports; `--eval-gt` adds `GroundTruthBenchmarker` + `SyntheticDistortionEngine` + `RewardEngine`,
and `--auto-tune` adds `optimizer`. Patch proposals are advisory text; nothing applies them.
`agentic_evolver` is still constructed and never called.

**Two scoring modes, and the difference matters.** Without `--eval-gt`, `MetricEvaluator` scores
walls against `geometry_mask` — the pipeline's own preprocessing output — so it cannot detect its
own preprocessing failures. `reference_coverage` and the `degenerate_reference` flag guard that
case (a collapsed mask scales the score down and prints a warning) but they are a guard, not a
reference. `--eval-gt` renders ground-truth CAD, distorts it, and scores against the ground-truth
geometry warped into the reconstruction's frame — that is the only mode with a real reference.

Ground-truth rendering lives in `svg_render.py` (full SVG path grammar, group transforms,
real stroke widths) and in `render_cad_to_image` (ezdxf's drawing frontend, `ColorPolicy.BLACK`
on a white ground so ACI colour 7 is not invisible). Both replaced hand-rolled renderers that
silently corrupted the reference — if you touch either, render a corpus file and look at it.

`examples/ground_truth_dxf/` holds DXF conversions of the DWG corpus and is the better
ground-truth directory: `--gt-dir examples/ground_truth_dxf`. ezdxf cannot read DWG at all;
`python -m scan2cad.self_improvement.dwg_convert` drives ODA File Converter or LibreDWG's
`dwg2dxf` if either is installed, and explains how to get one if not. When a directory holds both
`x.dxf` and `x.svg`, the DXF wins — real CAD entities beat an export already flattened to paths.

Known limits of the ground-truth mode, in the order they distort results:

- **Two sheets in the corpus are MEP, not architectural.** `1st_floor_electrical` and
  `1st_floor_lighting` contain circuits, fixtures and symbols, not walls. Scoring wall
  reconstruction against them penalizes the pipeline for *correctly* not vectorizing lighting
  symbols, and they drag the corpus mean down for the wrong reason (28.8 and 22.2 against 47–51
  for the architectural sheets). Treat them as noise-rejection cases, not wall references.
- `build_reference_mask` binarizes the whole render, so the reference includes dimension lines
  and hatching, and reconstructed walls are drawn at full thickness against thin reference
  strokes — recall is more meaningful than precision.
- The corpus is dense sheets (8–13% ink, long connected runs), so it still cannot reproduce the
  sparse high-resolution hairline sheets (~1% ink) that exposed the binarization bug.

One measured surprise now that a real reference exists: `optimizer.DEFAULT_PARAMETERS`
(`min_wall_len_px` 25, `orthogonal_snap_deg` 8) — what the benchmark runs with when no
`config.json` exists — scores **worse on every ground-truth sample** than
`FloorPlanReconstructor`'s own constructor defaults (18 and 10): mean 30.04 against 39.57.
Those harness defaults were never validated against anything. `--auto-tune` can now settle
this honestly; until it does, the constructor defaults are the better starting point.

## Conventions

- Pixel coordinates everywhere upstream of `CADExporter`; real-world units only after
  `_transform_point` or via `ScaleInfo.units_per_pixel`.
- `Wall` stores a centerline plus thickness; call `wall.generate_boundary()` after mutating either to
  refresh `polygon` / `left_line` / `right_line`.
- Every model dataclass has `to_dict()` — that is the shape the UI's JSON API and the reports consume.
- `scratch/` holds throwaway experiment scripts and `debug_out/` intermediate mask dumps; neither is
  part of the package.
