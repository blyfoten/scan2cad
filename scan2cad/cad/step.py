"""The plan as a solid model: its walls with real openings, and the floor they stand on. As a STEP file, or as a design to go on
with in SolidCraft, where the heights are parameters.

SolidCraft makes it: a command line program of a fixed version, whose path is in SOLIDCRAFT_CLI. It is started for every
file, in a folder of its own. Which volume the walls must have is worked out here, without SolidCraft, and a file that
holds anything else is not handed out.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from threading import BoundedSemaphore

from shapely.ops import unary_union

from scan2cad.cad.dxf import iter_polygons
from scan2cad.cad.model3d import PLINTH, Heights, footprint, wall_holes, wall_layers, wall_shape
from scan2cad.cad.plan import Plan

TIMEOUT_S = 120
SLIVER_MM2 = 1.0  # what is smaller is left over from cutting shapes
EXACT = 1e-6  # how much of the volume may be off
_TURNS = BoundedSemaphore(2)  # files made at the same time


class StepError(RuntimeError):
    """Why there is no STEP file, in words for the user."""


def available() -> bool:
    return bool(os.environ.get("SOLIDCRAFT_CLI"))


def _clean(shape) -> list:
    """The polygons of a shape without slivers and without corners that are none."""
    polygons = [p.simplify(0.01) for p in iter_polygons(shape) if p.area >= SLIVER_MM2]
    return [p for p in polygons if p.area >= SLIVER_MM2]


def _step(command: str, **params) -> dict:
    return {"command": command, "params": params}


def _block(name: str, polygons: list, start: str, height: str, operation: str) -> list[dict]:
    rings = [ring for p in polygons for ring in (p.exterior, *p.interiors)]
    return [_step("sketch.create", plane="XY", offset=start, name=name),
            *(_step("sketch.line", points=[list(c[:2]) for c in ring.coords[:-1]], closed=True) for ring in rings),
            _step("sketch.finish"),
            _step("solid.extrude", distance=height, operation=operation, name=name,
                  **({"body_name": name} if operation == "new" else {}))]


def commands(plan: Plan, heights: Heights) -> tuple[list[dict], float]:
    """What SolidCraft has to do, and the volume in mm3 that must come out."""
    if heights.problem():
        raise StepError(f"{heights.problem()}.")
    walls = _clean(wall_shape(plan)) if plan.walls else []
    if not walls:
        raise StepError("There are no walls in this plan.")
    solid = unary_union(walls)
    by_height = defaultdict(list)
    for lo, hi, cut in wall_holes(plan, heights):
        by_height[lo, hi].append(cut)
    holes = [(lo, hi, unary_union(_clean(unary_union(cuts)))) for (lo, hi), cuts in sorted(by_height.items())]
    holes = [h for h in holes if h[2].intersects(solid)]

    values = {"wall_height": heights.wall, "door_height": heights.door, "window_sill": heights.sill, "window_top": heights.window,
              "floor_thickness": PLINTH}
    script = [_step("parameters.add", name=name, expression=f"{value} mm") for name, value in values.items()]
    script += _block("Walls", walls, "0 mm", "wall_height", "new")
    for lo, hi, cut in holes:
        windows = (lo, hi) == (heights.sill, heights.window)
        script += _block("Windows" if windows else "Doors", list(iter_polygons(cut)),
                         *(("window_sill", "window_top - window_sill") if windows else ("0 mm", "door_height")), "cut")
    floor = _clean(footprint(plan))
    script += _block("Floor", floor, "-floor_thickness", "floor_thickness", "new")
    levels, layers = wall_layers(solid, holes, heights.wall)
    volume = sum(s.area * (z1 - z0) for s, z0, z1 in zip(layers, levels, levels[1:])) + sum(p.area for p in floor) * PLINTH
    return script, volume


def _run(folder: str, *args: str) -> str:
    try:
        done = subprocess.run([os.environ["SOLIDCRAFT_CLI"], *args], cwd=folder, capture_output=True, text=True, timeout=TIMEOUT_S,
                              env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "HOME": folder, "TMPDIR": folder})
    except subprocess.TimeoutExpired:
        raise StepError("The model took too long to make.") from None
    except OSError as e:
        raise StepError("SolidCraft could not be started on this server.") from e
    if done.returncode:
        said = re.search(r"^error: (?:step \d+ \([^)]*\): )?(.+)$", done.stderr, re.M)
        raise StepError(f"SolidCraft could not make this model: {said[1] if said else f'it ended with code {done.returncode}'}")
    return done.stdout


def write_solid(plan: Plan, heights: Heights, fmt: str) -> bytes:
    """The file, fmt "step" or "sc". Raises StepError when there is none, or when it might be wrong."""
    if not available():
        raise StepError("SolidCraft is not set up on this server.")
    script, volume = commands(plan, heights)
    with _TURNS, tempfile.TemporaryDirectory(prefix="step-") as folder:
        Path(folder, "plan.json").write_text(json.dumps({"commands": script}), encoding="utf-8")
        report = json.loads(_run(folder, "eval", "plan.json"))
        # Some of SolidCraft's warnings mean that the shape may be wrong although the run succeeded.
        doubts = [t.get("error") or t.get("warning") for t in report["timeline"] if t.get("error") or t.get("warning")]
        if doubts:
            raise StepError(f"SolidCraft is not sure about this model: {doubts[0]}")
        if not all(b["closed"] for b in report["bodies"]) or abs(report["total"]["volume_mm3"] - volume) > EXACT * volume:
            raise StepError("The model did not come out as it is in the plan.")
        _run(folder, "run", "plan.json", "--quiet", "--save" if fmt == "sc" else "--out", f"plan.{fmt}")
        return Path(folder, f"plan.{fmt}").read_bytes()
