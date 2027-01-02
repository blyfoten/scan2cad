# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

All commands assume the repo root as cwd. There is no packaging config (no `pyproject.toml` /
`setup.py`), so the `scan2cad` package is importable only via the cwd — always use `python -m pytest`,
never bare `pytest`.

```bash
python -m pytest tests/ -q                       # full suite (~100s, 110 tests)
python -m pytest tests/test_pipeline.py -v       # one file
python -m pytest tests/test_pipeline.py::test_full_reconstruction_pipeline -v   # one test

python -m scan2cad.cli -i blueprint.png -o out.dwg --unit m          # CLI conversion
python -m scan2cad.cli -i in.png -o out.dwg --calib "150,680,850,680,7.00" --svg-preview p.svg
python -m scan2cad.ui.app                                            # web studio on 127.0.0.1:8000
python examples/demo_sample.py                                       # synthesize a plan + reconstruct it

python -m scan2cad.self_improvement.runner --no-ai       # benchmark examples/input/ (~15s/image)
python -m scan2cad.self_improvement.runner               # + AI critic (~50-90s/image, billed API calls)
python -m scan2cad.self_improvement.runner --auto-tune   # + hyperparameter search, writes scan2cad/config.json
```

`--eval-gt` is parsed and stored as `self.eval_gt` but never read — the flag does nothing.

The current converter (the commands above belong to the first pipeline, which it does not use):

```bash
python -m scan2cad.cad.web                                               # web app on 127.0.0.1:8765
python -m scan2cad.reading plan.pdf --model agy:gemini-4-neon-low --out out/   # .dxf + .dwg + .d2c.json per floor plan
python -m scan2cad.cad.convert plan.pdf|saved.d2c.json out.dxf|out.dwg --no-ai   # trace lines, or export a saved plan
python -m realbench.run --drawings DIR --model agy:gemini-4-neon-low           # score on real sheets
python -m bench.sheets.make --count 12 --seed 1                                # realistic generated sheets, see bench/sheets/README.md
python -m realbench.run --sheets bench/cases/sheets/sheets.json --model ...    # score on those
python -m bench.sheets.oracle --noise 1 --only folded                          # test our own measuring, no model needed
python -m bench.synth --count 12 --seed 1; python -m bench.run --converter scan2cad.cad.convert:convert
python -m pytest tests/test_reading.py -q                                 # offline
```

There is no linter or formatter configured.

## Architecture

The first pipeline is linear: `FloorPlanReconstructor` in `scan2cad/pipeline.py`. Reading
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

## The current converter: `scan2cad/reading/` and `scan2cad/cad/`

It does not use `FloorPlanReconstructor` or anything else in the pipeline above.

`reading/`: a vision model returns room, outline and opening positions (`schema.py`, `prompts.py`,
`models.py`); `measure.py` moves each edge onto the nearest drawn line, picks the scale from the note,
dimensions or room areas, and lists what does not add up; `pipeline.py` shows the model those problems once.
Walls are the space between the rooms, not something the model lists. `corners.py` moves the paper corners the
model gives onto the real edges of the paper, and `relief.py` works out how high folded paper stands off the table from
how the drawn lines bend, which also tells how much each part is stretched. `flatten.py` straightens photographed
paper: it follows the wall lines piece by piece, bends the picture until they are straight and as long as the printed
dimensions say, and measures again. `to_cad.py` cuts that space into walls and hands over a `DatumModel`. Changing a prompt or a schema
invalidates `.reading_cache/`, so the next benchmark run costs model quota.

`cad/` was the separate repository draw2cad:

- `datum.py` is the plan format (`.d2c.json`): axes, thickness classes, walls hung on axes, openings, rooms,
  constraints. Keep it pure data. `compile_to_plan()` gives the flat `plan.py` model that `dxf.py` writes.
- `plan.wall_polygons()` shapes walls together: corners with an angled wall are mitred on the bisector, and an angled wall is cut
  where it ends against another. `Wall.polygon()` is one wall on its own; don't union those for a plan with angled walls.
- `datum_solver.py` solves in three tiers: printed (`hard`), then `soft`, then image evidence. A lower tier can
  never move a higher one. Conflicts are reported, never averaged away or clamped.
- `dwg.py` translates the drawing `dxf.py` builds into a DWG with ezdwg. A new entity type in `plan_to_doc()` needs a
  branch in `dwg._add()`, or the DWG export raises.
- `convert.py` traces lines without AI; `result_from_datum()` wraps a finished plan (an AI reading or a saved
  file) for the web app. Such jobs have `Job.prep = None`, and `Result.direct` is set.
- `from_walls.py` makes such a plan from walls that another program knows exactly: centre lines, thickness and whether they are
  outer walls. Doors, windows and room names can come along. `POST /api/plan` takes them (the smart-whiteboard's server calls it) and answers with a job like any other;
  `/?job=<id>&view=3d` opens it. With `keep: false` the plan is not saved, for one that is only downloaded. Positions are kept to the half millimetre, unlike `lift_from_plan()`'s usual tolerances for drawings.
  `given_from_plan()` is the way back, for any plan: `GET /api/jobs/{id}/plan`, with which the whiteboard goes on drawing in it. The two must stay each other's inverse; a test holds them to it.
- `plan_edit.py` edits those plans straight on the `DatumModel`: one edit, one solve, and nothing else may move. An edit
  that can't be done raises `EditError` and changes nothing. Never send a direct plan through `Scene` to edit it: that
  lifts all walls again and splits them.
- `constrain.py` keeps those plans exactly constrained: one constraint per axis and thickness, no more, no fewer. Printed
  dimensions decide (`hard`) or follow (`derived`, always equal to the plan); what is missing is filled with `construction`
  dimensions named `K_…`. Every edit goes `release()`, edit, `constrain()`. When the user changes a dimension,
  `set_dimension()` makes it decide and lets another follow. When the agent corrects one, the others keep what the sheet
  says and those that disagree become checks.
- `constrain_parts.py` has the constraints of what hangs on those walls: a door's or window's distance to the nearest wall and
  its width, an angled wall's place, angle to level, length and thickness, and the length of a loose wall end. They are `hard`,
  `construction` and of the kinds in `KINDS`, which the linear solver ignores: `parts(dm).place(values)` puts them in place after
  the axes are solved, in an order where each depends only on what came before. Room names, fixtures and dividers have no
  constraint; `_hold()` keeps them at their distance to the nearest wall.
- `printed.py` finds the dimensions printed on the sheet by their numbers and end ticks, and `bind()` makes them constraints of the plan, wall
  thicknesses included, for AI readings and traced drawings alike. An end that is at no wall gets a bare axis. `dimensions.place()` then shows
  them where they are printed. Measures the vision model gives are only used where no printed one was found, and must agree with the plan.
- `dimensions.py` says which dimensions are drawn, where, and whether they go into the DXF and DWG: the outer measures `width` and `depth`
  do unless hidden, and so do the ones `printed.py` found; others that are printed or that a person adds are listed under their constraint's id. Choices are in `dm.dim_views`, the look in
  `dm.dim_style`. Its `OPS` go through `/edit` and are for a person only. `drawDim()` in `edit.js` draws on screen what `dxf.py` writes, so
  change both. Construction dimensions can't be shown under their own id, because `constrain()` replaces them; showing one makes it a dimension of its own.
- `model3d.py` turns a `Plan` into triangles per material for the web app's 3D view: walls with real openings, doors, windows,
  floors and fixtures, but no roof, since a floor plan shows none. Heights are not in the plan or in `.d2c.json`; the usual ones and the
  words that decide a room's floor are in `standards/model3d.yaml`.
- `step.py` gives the same walls and floor as solids, in a STEP file or a SolidCraft design (`GET /api/jobs/{id}/model.step`, `.sc`), made by SolidCraft's command line
  program (`SOLIDCRAFT_CLI`, one fixed version, checked by the separate `solidcraft-pin` repository), started per file. It works out the
  volume itself and hands out nothing that holds another one or that SolidCraft warns about. Tests make real files only when it is set.
- `web/static/view3d.js` path traces that model with WebGPU, in the browser, so the server needs no graphics card. Call the
  tracer's `renderSample()` every frame, also while it compiles, or it never gets ready. Its libraries are a committed bundle, see
  `web/vendor/README.md`. To see it in headless Chrome, start it with
  `--enable-unsafe-webgpu --enable-features=Vulkan --use-angle=vulkan`; the tests cover the model, not the picture.
- `web/static/edit.js` is editing by hand: select, drag, type a distance. It works in mm on `items` from `summary()` and sends the same actions
  as the agent to `/edit`. `constrain.move_wall()` is for a wall moved by a person: all other walls stay and printed dimensions follow,
  while the agent's `move_wall` is held by them. `constrain.move_end()` moves a wall's end: at a corner
  the crossing wall comes along, an end on a wall stays on it. Wall ids are the same before and after `_take_over()`.
- `web/static/tools.js` has the drawing tools of the toolbar. Each one in `TOOLS` says with `at()` what a click would do; the preview, the click and
  the hint all use that, and a length being typed is part of it, so Enter is a click. Its joining distances follow `_fit_end()` in `plan_edit.py`, and
  `openingWidth()` follows `parse_module_width()`. Change them together, or the preview shows something else than what comes out.
- `web/saved.py` keeps every drawing on disk (`SCAN2CAD_DATA`, or `data/user/drawings`), under the job's id. `_job()` opens it from there when it is not in
  memory, so ids and links survive a restart. An endpoint that changes a plan must call `_save()` when it is done. A traced drawing is saved as
  the direct plan `_take_over()` makes of it, so after a restart it can't be traced again. Undo steps are only in memory.
- The first hand edit of a traced drawing turns it into a direct plan (`_take_over()` in `web/app.py`): fully constrained, `Job.prep = None`, no
  tracing again. Undo and Redo restore a whole `Snapshot`, so they also bring the traced state back.
- `agent.py` lets a model correct either kind. `Session.for_plan(res)` gives it a copy of a direct plan, with its own
  prompt and tools (`PLAN_SYSTEM`, `PLAN_EDITS`, `PLAN_TOOLS`). A saved plan opened without its picture can't be corrected.
- `scene.py` and `solver.py` are the older scene graph. The agent's wall and opening edits on traced drawings still go through it and are then
  lifted into a new `DatumModel`; `carry_over()` moves constraints and dividers across. Datum edits
  (`DATUM_EDIT_OPS`) must not be followed by `recompute_rooms()`, which would overwrite solved positions.
- Tolerances are in mm or derived from scale, never tuned to one drawing. Swedish, metric and imperial
  conventions live in `PROFILES` and `cad/standards/*.yaml`.

Next steps: let the agent edit traced drawings directly on the `DatumModel` too and drop `scene.py`, remove the first pipeline (ask the owner first).

Never commit real drawings: this repository is public and they can show private people's names and addresses.

### Things that will mislead you if you only skim

- `pipeline.py` constructs `GeometricVectorizer` (`vectorizer.py`) and `AIPrecisionReconstructor`
  (`ai_precision_reconstructor.py`) in `__init__`, but **never calls them**. `vectorizer.py` is the
  legacy Hough-line / double-wall-pairing path that `SDFVectorizer` replaced; both files still carry
  live tests and are still fed to the AI critic as context. Don't assume a change there affects
  output — verify it's on the call path first.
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
`requirements.txt` is incomplete: `easyocr`, `matplotlib`, `networkx`, `google-genai`, `openai`, and
`anthropic` are all imported but unlisted.

## AI provider usage

`.env` at the repo root is loaded manually by `ai_analyzer._load_env()` (no python-dotenv), and only
`GEMINI_API_KEY` / `OPENAI_API_KEY` are actually read by the code.

Every AI call site iterates a list of model names and falls through to the next on exception, so the
lists mix real and speculative IDs (`gemini-3.7-flash`, `gpt-5.6-sol`, …); unavailable ones cost a
failed request each. Call sites: `ai_analyzer.py`, `ai_precision_reconstructor.py`,
`self_improvement/ai_critic.py`, `self_improvement/reward_engine.py`.

Pass `use_ai=False` to `FloorPlanReconstructor` for deterministic, offline behavior — the tests all
do this, and so should any repro you write.

## Self-improvement subsystem

`scan2cad/self_improvement/` is a benchmarking and auto-tuning harness around the pipeline, driven by
`runner.BenchmarkRunner`. It processes `examples/input/`, scores each result with
`metrics.MetricEvaluator` (wall IoU, topological connectivity, fragmentation, room closure →
`overall_score` 0-100), renders 3-panel diff sheets via `visual_diff`, optionally asks a vision model
to critique the render alongside the source code (`ai_critic` + `codebase_reader`), and writes
Markdown/HTML reports plus proposed code patches into `examples/benchmark_results/`.

**Most of this subsystem is wired up but never runs.** `BenchmarkRunner.__init__` constructs
`reward_engine`, `gt_benchmarker`, and `agentic_evolver`, and no other line of `runner.py` references
any of them. So the composite reward (fidelity .35 / topology .25 / rooms .20 / cleanliness .10 / AI
sanity .10), the ground-truth distortion loop in `ground_truth_evaluator` + `distortion_generator`,
and the `agentic_evolver` prompt are all dead on the `runner` path — reachable only by importing them
directly (which is what `tests/` does). What a benchmark run *actually* exercises is:
`MetricEvaluator` → `VisualDiffEngine` → `AICritic` → `CodeImprover` → reports, plus `optimizer`
under `--auto-tune`. Patch proposals are advisory text; nothing applies them.

Two structural limits worth knowing before trusting any output from this loop:

- **The score has no ground truth.** `MetricEvaluator` scores reconstructed walls against
  `geometry_mask` — the pipeline's *own* preprocessing output. When preprocessing drops the drawing,
  the reference drops with it and the score goes *up*. A sheet reconstructed as 2 walls currently
  outscores one reconstructed as 78.
- **The critic cannot see the vectorizer.** `CodebaseReader.CORE_MODULES` omits `sdf_vectorizer.py`
  (every wall and room comes from there) while including the dead `vectorizer.py`, so proposed
  patches land on modules that cannot affect wall output.

## Conventions

- Pixel coordinates everywhere upstream of `CADExporter`; real-world units only after
  `_transform_point` or via `ScaleInfo.units_per_pixel`.
- `Wall` stores a centerline plus thickness; call `wall.generate_boundary()` after mutating either to
  refresh `polygon` / `left_line` / `right_line`.
- Every model dataclass has `to_dict()` — that is the shape the UI's JSON API and the reports consume.
- `scratch/` holds throwaway experiment scripts and `debug_out/` intermediate mask dumps; neither is
  part of the package.
