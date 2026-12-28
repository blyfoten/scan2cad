"""python -m scan2cad.reading plan.pdf --model claude-code:opus --out out/"""

from __future__ import annotations

import argparse
from pathlib import Path

from scan2cad.reading.models import DEFAULT_CACHE, open_model
from scan2cad.reading.output import write_dxf, write_json
from scan2cad.reading.pipeline import read_sheet


def main() -> None:
    ap = argparse.ArgumentParser(description="Read the floor plans on a sheet with a vision model and write DXF and JSON.")
    ap.add_argument("file", type=Path)
    ap.add_argument("--model", required=True, help="claude:MODEL, claude-code:MODEL, gemini:MODEL, agy:MODEL or replay:FOLDER")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--page", type=int, default=1)
    ap.add_argument("--looks", type=int, default=2, help="1 turns off the second look after failed checks")
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--no-cache", action="store_true")
    a = ap.parse_args()

    model = open_model(a.model, a.effort)
    result = read_sheet(a.file, model, a.page - 1, a.looks, None if a.no_cache else DEFAULT_CACHE)
    a.out.mkdir(parents=True, exist_ok=True)
    print(f"{a.file.name}: " + (", ".join(f"{d['kind']} ({d['title']})" for d in result.drawings) or "nothing found"))
    for i, plan in enumerate(result.plans, 1):
        stem = a.out / f"{a.file.stem}-p{a.page}-{i}"
        write_dxf(plan, stem.with_suffix(".dxf"))
        write_json(plan, stem.with_suffix(".json"))
        w, h = (plan.outline.bounds[j + 2] - plan.outline.bounds[j] for j in (0, 1))
        print(f"  {stem}.dxf  {w:.0f} x {h:.0f} mm, scale from {plan.scale_source or 'nothing: sizes are in pixels'}")
        for p in plan.problems:
            print(f"    check: {p}")
    for f in result.failures:
        print(f"  failed: {f}")


if __name__ == "__main__":
    main()
