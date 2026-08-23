# Scan2CAD 📐

**Scan2CAD** is an intelligent computer vision and CAD vectorization application designed to convert scanned architectural blueprints, hand-drawn floor plans, and CAD drawing raster images (PNG, JPG, TIFF, PDF) into clean, layered, parametric **AutoCAD DWG and DXF** vector files.

---

## Key Features

- **Automated Preprocessing & De-skewing**: Corrects scan orientation and perspective tilt using Hough and Radon transforms; removes paper noise, wrinkles, and scan artifacts.
- **Architectural Semantic Detection**:
  - **Exterior & Interior Walls**: Automatic wall centerline extraction and wall thickness estimation using distance transforms.
  - **Openings (Doors & Windows)**: Identifies 90° door swing arcs, opening orientation, hinges, and window multi-line infill.
  - **Rooms & Spatial Segmentation**: Detects closed room cycles, calculating real-world square footage/meterage and centroids.
- **Scale & Dimension Recognition**:
  - **Automated Scale Parsing**: Reads dimension annotations (e.g., `4.50 m`, `3500 mm`, `12'-6"`, `Scale 1:100`) and correlates them with dimension witness lines.
  - **Interactive 2-Point Reference Calibrator**: Click any two points on a known wall or scale bar in the UI to calibrate the real-world scale down to millimeter accuracy.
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
# Clone repository
git clone https://github.com/your-username/scan2cad.git
cd scan2cad

# Install dependencies
pip install -r requirements.txt
```

---

## Quick Start

### 1. Interactive Web Studio

Launch the web interface:

```bash
python -m scan2cad.ui.app
```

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

## Testing

```bash
python -m pytest tests/ -v
```
