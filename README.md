# Scan2CAD 📐

**Scan2CAD** converts scanned architectural blueprints, hand-drawn floor plans and CAD raster
images (PNG, JPG, TIFF, PDF) into layered **DWG / DXF** vector files, with a bias toward Swedish
residential drawing conventions.

> **Status: working, not finished.** The pipeline runs end to end and produces openable CAD, but
> reconstruction quality varies a lot by input. Measured on the 15-sheet corpus in
> `examples/input/`, the vector-PDF path scores a mean 41.9 and the raster path 35.7 on the
> reference-free metrics in `scan2cad/quality.py`. Known-wrong today: furniture that abuts a wall
> is still traced as wall, room labels can attach to the wrong room, and room polygons are not
> constrained to be orthogonal. Run `backend_compare` (below) on your own sheets before trusting
> it with anything.

---

## Key Features

- **Automated Preprocessing & De-skewing**: Corrects scan orientation and perspective tilt using Hough and Radon transforms; removes paper noise, wrinkles, and scan artifacts.
- **Architectural Semantic Detection**:
  - **Exterior & Interior Walls**: Automatic wall centerline extraction and wall thickness estimation using distance transforms.
  - **Openings (Doors & Windows)**: Identifies 90° door swing arcs, opening orientation, hinges, and window multi-line infill.
  - **Rooms & Spatial Segmentation**: Detects closed room cycles, calculating real-world square footage/meterage and centroids.
- **Scale Recovery** — the hardest part, and the one most worth understanding:
  - **From the walls themselves**: a PDF point is exactly 1/72 inch, so the paper width of a wall
    is exact, and only one plot ratio turns the measured wall thicknesses into thicknesses a
    Swedish wall is actually built at. Cross-checked against implied building size, this recovers
    1:100 on eight of ten corpus sheets with no OCR and no model.
  - **From dimension annotations** (`4.50 m`, `3500 mm`, `12'-6"`, `Scale 1:100`), but only when
    readings agree with each other and imply a building of a believable size. An unsupported
    reading is reported at low confidence rather than used as fact.
  - **Interactive 2-Point Calibrator**: click two points on a known wall in the UI to set the
    scale exactly. Still the most reliable option when you know a real dimension.
- **Architectural Constraint Solving** (`scan2cad/constraints.py`): walls cluster onto shared
  axes so collinearity is exact rather than approximate, axis *spacings* snap to the 100 mm
  Swedish building module where the evidence supports it, corners close onto crossing axes, wall
  thicknesses round to buildable values (70–330 mm) and coordinates round to 10 mm. Furniture is
  separated from walls by connectivity — a wall belongs to a network, a bed does not.
- **Reference-free Quality Metrics** (`scan2cad/quality.py`): junction closure, room closure,
  agreement with the dimension strings on the sheet, module conformance and thickness
  conformance — scored without any ground truth, so every sheet counts. A metric with no evidence
  reports `available=False` rather than passing.
- **Standard Layered AutoCAD Output**:
  - `WALLS_EXTERIOR` (Cyan, 0.50mm lineweight, closed polylines)
  - `WALLS_INTERIOR` (Green, 0.35mm lineweight)
  - `DOORS` (Yellow, 0.25mm lineweight, with swing arcs)
  - `WINDOWS` (Magenta, 0.25mm lineweight, frame and glass lines)
  - `DIMENSIONS` (Red, 0.18mm lineweight, associative CAD dimension lines & text)
  - `ROOM_LABELS` (Blue, 0.25mm lineweight, MText with area measurements)
- **Interactive Web Studio & Headless CLI**:
  - Web UI for interactive inspection, layer toggles, point-and-click calibration, and instant CAD downloads.
  - CLI for automated batch conversions.

---

## Installation

```bash
pip install -r requirements.txt
```

Optional extras, each of which degrades silently when absent rather than failing loudly:
`ocr` (easyocr / pytesseract), `pdf` (PyMuPDF), `ai` (provider SDKs). A run that produces zero
dimensions or no AI metadata usually means a missing dependency or key, not a bug.

DWG output is best-effort: it shells out to LibreDWG's `dxf2dwg` or the ODA File Converter, and
when neither is installed the `dwg` result key simply points at the `.dxf`.

---

## Quick Start

### 1. Interactive Web Studio

Launch the web interface:

```bash
python -m scan2cad.ui.app
```

The studio defaults to `use_ai=True`, so it will make billed API calls per upload if
`GEMINI_API_KEY` or `OPENAI_API_KEY` is set in `.env`. Processing is roughly 50 s per sheet, nearly
all of it OCR on CPU.

Then open your browser at `http://127.0.0.1:8000`:
1. Drag and drop your scanned house drawing or PDF blueprint.
2. View detected walls, doors, windows, and closed rooms.
3. Click **"2-Point Calibration"** if you want to calibrate to a specific wall length.
4. Click **"Export DWG"** or **"Export DXF"** to download the CAD file.

---

### 2. Command Line Interface (CLI)

Convert a blueprint via command line:

```bash
# Automated scale estimation
python -m scan2cad.cli -i blueprint.png -o output_plan.dwg --unit m

# With 2-point reference calibration (x1,y1, x2,y2, real_distance_in_units)
python -m scan2cad.cli -i blueprint.png -o output_plan.dwg --calib "150,680,850,680,7.00" --unit m --svg-preview preview.svg
```

---

### 3. Python API

```python
from scan2cad.pipeline import FloorPlanReconstructor
from scan2cad.models import UnitType

reconstructor = FloorPlanReconstructor(deskew=True, target_unit=UnitType.METERS)

# Reconstruct and export
results = reconstructor.process_and_export(
    file_source="blueprint.png",
    output_path="floor_plan.dwg",
    manual_calibration={
        "p1": (100, 500),
        "p2": (600, 500),
        "real_distance": 5.0,
        "unit": UnitType.METERS
    }
)

floor_plan = results["floor_plan"]
print(f"Detected {len(floor_plan.walls)} walls, {len(floor_plan.rooms)} rooms.")
print(f"Exported DXF: {results['files']['dxf']}")
```

---

## Running the Demo

To test the system on a generated architectural sample blueprint:

```bash
python examples/demo_sample.py
```

---

## Measuring quality on your own sheets

Drop sheets into `examples/input/` and compare the ways of reading them. Assembly, export and
scoring are identical across backends, so a difference in score is a difference in perception:

```bash
# cv = raster pipeline, pdf_vector = reads the CAD paths still inside a plotted PDF
python -m scan2cad.self_improvement.backend_compare --backends cv,pdf_vector

# add a vision model (one billed API call per sheet, then cached on disk and free)
python -m scan2cad.self_improvement.backend_compare --backends model
```

Reports land in `examples/benchmark_results/`. **Read every score next to its coverage figure**:
a backend measurable on one metric out of five can post a high mean by being good at that one.
Nothing here measures completeness either, so a reconstruction returning 13 walls where the sheet
holds 100 can score well by being tidy — read the mean-walls column too.

The older ground-truth harness still exists:

```bash
python -m scan2cad.self_improvement.runner --no-ai              # deterministic, no API calls
python -m scan2cad.self_improvement.runner --eval-gt --gt-dir examples/ground_truth_dxf
```

---

## Testing

```bash
python -m pytest tests/ -q        # 117 tests
```

Note that the suite exercises the code, not the output quality. Use `backend_compare` and the web
studio for that — several real defects here were invisible in every number and obvious the moment
the reconstruction was overlaid on the source sheet.

---

## Contributing notes

`CLAUDE.md` documents the architecture, the pipeline stage order and — importantly — which
modules are **not** on the call path. Read it before changing anything; this repository has
already shipped work that ran nowhere. `AGENTS.md` points coding agents at the same material.
