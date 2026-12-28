"""Sheet in, measured plans out: list the drawings, read each plan, measure, and ask once more if checks fail."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from scan2cad.reading import prompts, sheet as sheets
from scan2cad.reading.measure import Plan, measure
from scan2cad.reading.models import DEFAULT_CACHE, Model
from scan2cad.reading.output import draw_reading
from scan2cad.reading.schema import PLAN_SCHEMA, SHEET_SCHEMA, map_points

MAX_PLANS = 6


@dataclass
class SheetReading:
    drawings: list[dict]
    scale_denominator: float | None
    plans: list[Plan] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)


def _box(d: dict) -> tuple[float, float, float, float]:
    xs, ys = (sorted((d["top_left"][c], d["bottom_right"][c])) for c in "xy")
    return xs[0], ys[0], xs[1], ys[1]


def list_drawings(sheet: sheets.Sheet, model: Model, cache: Path | None = DEFAULT_CACHE) -> dict:
    whole = sheets.view(sheet)
    return map_points(model.ask(whole.image, prompts.SHEET, SHEET_SCHEMA, cache), whole.to_sheet)


def read_plan(sheet: sheets.Sheet, box, model: Model, title: str = "", scale_note: float | None = None,
              looks: int = 2, cache: Path | None = DEFAULT_CACHE) -> Plan:
    """Read one plan. Each extra look shows the model its own reading and what the checks found."""
    v = sheets.view(sheet, box)
    instructions = prompts.PLAN.replace("{title}", f"It is titled: {title}" if title else "")
    image, prompt, best = v.image, instructions, None
    for look in range(max(1, looks)):
        reading = model.ask(image, prompt, PLAN_SCHEMA, cache)
        # Measured in full-resolution sheet pixels; problems are put into the model's own pixels below.
        plan = measure(map_points(reading, v.to_sheet), sheet.gray, sheet.paper_mm_per_px, scale_note, title,
                       describe=lambda x, y: v.from_sheet(x, y))
        if best is None or len(plan.problems) <= len(best.problems):
            best = plan
        if not plan.problems or look + 1 >= looks:
            break
        image = draw_reading(v.image, reading)
        prompt = (prompts.RETRY.replace("{problems}", "\n".join(f"- {p}" for p in plan.problems[:20]))
                  .replace("{previous}", json.dumps(reading, ensure_ascii=False, separators=(",", ":")))
                  .replace("{instructions}", instructions))
    return best


def read_sheet(path: Path, model: Model, page: int = 0, looks: int = 2,
               cache: Path | None = DEFAULT_CACHE) -> SheetReading:
    sheet = sheets.load(path, page)
    found = list_drawings(sheet, model, cache)
    result = SheetReading(found["drawings"], found.get("scale_denominator"))
    for d in [d for d in result.drawings if d["kind"] == "floor_plan"][:MAX_PLANS]:
        try:
            result.plans.append(read_plan(sheet, _box(d), model, d["title"], result.scale_denominator, looks, cache))
        except ValueError as e:
            result.failures.append(f"{d['title'] or 'plan'}: {e}")
    return result
