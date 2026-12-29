"""Sheet in, measured plans out: list the drawings, read each plan, measure, and ask once more if checks fail."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from scan2cad.reading import prompts, sheet as sheets
from scan2cad.reading.flatten import settle
from scan2cad.reading.measure import Plan, measure
from scan2cad.reading.models import DEFAULT_CACHE, Model
from scan2cad.reading.output import draw_reading
from scan2cad.reading.schema import PHOTO_SCHEMA, PLAN_SCHEMA, SHEET_SCHEMA, map_points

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


def load_upright(path: Path, page: int, model: Model, cache: Path | None = DEFAULT_CACHE) -> sheets.Sheet:
    """Load a sheet. Images can be sideways or photographed at an angle, so the model is asked about that first."""
    sheet = sheets.load(path, page)
    if sheet.paper_mm_per_px:
        return sheet
    whole = sheets.view(sheet)
    photo = map_points(model.ask(whole.image, prompts.PHOTO, PHOTO_SCHEMA, cache), whole.to_sheet)
    return sheets.straighten(sheet, photo)


def read_plan(sheet: sheets.Sheet, box, model: Model, title: str = "", scale_note: float | None = None,
              looks: int = 2, cache: Path | None = DEFAULT_CACHE) -> Plan:
    """Read one plan. Each extra look shows the model its own reading and what the checks found."""
    flat = bool(sheet.paper_mm_per_px and not sheet.rough_paper)
    if flat:
        v = sheets.view(sheet, box)
    else:
        sheet = sheets.square_up(sheet, box)
        v = sheets.view(sheet)
    instructions = prompts.PLAN.replace("{title}", f"It is titled: {title}" if title else "")
    image, prompt, best = v.image, instructions, None

    def said(x: float, y: float) -> tuple[float, float]:
        """A point of the view the way the model itself gives points."""
        return model.from_pixels(x, y, *v.size)

    def describe(x: float, y: float) -> tuple[float, float]:
        return said(*v.from_sheet(x, y))

    for look in range(max(1, looks)):
        reading = model.ask(image, prompt, PLAN_SCHEMA, cache)
        # Measured in full-resolution sheet pixels; problems name positions the way the model gives them.
        if flat:
            plan = measure(map_points(reading, v.to_sheet), sheet.gray, sheet.paper_mm_per_px, scale_note, title,
                           describe=describe)
            plan.sheet = sheet
        else:
            plan = settle(map_points(reading, v.to_sheet), sheet, scale_note, title, describe=describe)
        if best is None or len(plan.problems) <= len(best.problems):
            best = plan
        if not plan.problems or look + 1 >= looks:
            break
        image = draw_reading(v.image, reading)
        prompt = (prompts.RETRY.replace("{problems}", "\n".join(f"- {p}" for p in plan.problems[:20]))
                  .replace("{previous}", json.dumps(
                      map_points(reading, lambda x, y: tuple(round(c, 1) for c in said(x, y))),
                      ensure_ascii=False, separators=(",", ":")))
                  .replace("{instructions}", instructions))
    return best


def read_sheet(path: Path, model: Model, page: int = 0, looks: int = 2,
               cache: Path | None = DEFAULT_CACHE) -> SheetReading:
    sheet = load_upright(path, page, model, cache)
    found = list_drawings(sheet, model, cache)
    result = SheetReading(found["drawings"], found.get("scale_denominator"))
    for d in [d for d in result.drawings if d["kind"] == "floor_plan"][:MAX_PLANS]:
        try:
            result.plans.append(read_plan(sheet, _box(d), model, d["title"], result.scale_denominator, looks, cache))
        except ValueError as e:
            result.failures.append(f"{d['title'] or 'plan'}: {e}")
    return result
