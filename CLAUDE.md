# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

All commands assume the repo root as cwd.

```bash
pytest -q                                        # full suite (~47s, 117 tests, all passing)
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
6. **`constraints`** (when `regularize=True`, the default) — the architectural cleanup, and the
   only stage that reasons about buildings rather than about ink. `prune_isolated` keeps the
   connected wall network and drops what merely looks like walls; `solve` clusters centrelines
   onto shared axes, snaps axis *spacings* to the 100 mm module and extends wall ends to
   crossing axes that actually carry a wall; `snap_thicknesses` rounds to a buildable thickness;
   `snap_lengths` rounds coordinates to 10 mm. Rooms are then re-extracted from the cleaned
   walls. Reported under `metadata["constraints"]`.
7. **`semantic_layerizer.SemanticLayerizer`** — re-applies the exterior/interior threshold and buckets
   entities; currently only feeds counts into `metadata["layer_summary"]`.
8. **`cad_exporter.CADExporter`** — builds the ezdxf R2018 document. This is where the image→CAD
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
- `constraints.solve` is reached from **two** places that are easy to confuse: `pipeline.py`
  (what the CLI, the UI and the library run) and `observation.assemble` (what
  `backend_compare` and the tests run). It was written into the second only, so for a while
  every drawing anyone actually produced was untouched by it. Changing one does not change the
  other — check which path your change is on.
- `ScaleAndDimensionAnalyzer.parse_dimension_string` is **deliberately strict**: it matches a
  string that is entirely a dimension and refuses everything else. Loosening it looks harmless
  and is not. It used to read "VP 860" as 8.6 m and a bare "9" as a nine metre wall, and every
  false reading became an input to the scale estimate.
- Wall face pairing in `PdfVectorBackend` is on for the scale vote and **off** for wall geometry
  (`emit_wall_pairs=False`). Paired centrelines score 20.3 against 41.9 for the faces, because
  the pairing matches too many short fragments. It is right in principle; the implementation has
  not earned its place yet.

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

## Scale, and why it is the hardest part

Nothing else matters if the scale is wrong: it is invisible in the drawing and makes every
measurement taken from it wrong. Two findings from the corpus, both counter-intuitive:

- **No sheet in the corpus carries a dimension string in its text layer.** Across eleven vector
  PDFs there is not one bare millimetre number; most have between zero and four text spans in
  total, because the dimension text is plotted as vector outlines. Plans to read dimensions and
  turn them into constraints have to reckon with that first.
- **OCR reads room *area* labels as lengths.** "6,8m²" comes back as "6,8m" once the superscript
  is lost, gets associated with whatever short line lies nearest, and becomes a 6.8 m dimension.
  On the villa sheet two such readings, seven times apart, made the building 90 m wide.

So `estimate_scale` requires readings to agree with one another *and* to imply a building
between 3 and 80 m, and reports a single unsupported reading at confidence 0.4 rather than 0.9.
`PdfVectorBackend` recovers the plot ratio a different way entirely — see
`perception.vote_plot_scale`: a PDF point is exactly 1/72 inch, so the paper width of a wall is
exact, and only one plot ratio turns the measured wall thicknesses into thicknesses a Swedish
wall is actually built at. Cross-checked against implied building size, it recovers 1:100 on
eight of ten sheets with no OCR and no model.

A scale that was assumed rather than measured must not be used as if it were measured.
`observation.assemble` switches to frame-relative pixel tolerances and skips the module solve
when `scale_source` starts with `FALLBACK`, and `quality` declines every millimetre metric.

## Conventions

- Pixel coordinates everywhere upstream of `CADExporter`; real-world units only after
  `_transform_point` or via `ScaleInfo.units_per_pixel`.
- `Wall` stores a centerline plus thickness; call `wall.generate_boundary()` after mutating either to
  refresh `polygon` / `left_line` / `right_line`.
- Every model dataclass has `to_dict()` — that is the shape the UI's JSON API and the reports consume.
- `scratch/` holds throwaway experiment scripts and `debug_out/` intermediate mask dumps; neither is
  part of the package.
