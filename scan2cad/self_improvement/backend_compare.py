"""Runs every perception backend over the corpus and scores them with the same metrics.

This is the experiment, not another benchmark. `runner.BenchmarkRunner` measures the pipeline
against a reference mask and answers "does the output resemble the input". This answers a
narrower and more useful question: given identical assembly, export and scoring, which way of
*seeing* the sheet produces the most usable drawing.

Because `observation.assemble` is shared, a difference in score here is a difference in
perception and nothing else. That is what makes it possible to settle "is a frontier model
better at this than the geometry code" by measuring instead of arguing.

    python -m scan2cad.self_improvement.backend_compare
    python -m scan2cad.self_improvement.backend_compare --backends cv,pdf_vector
    python -m scan2cad.self_improvement.backend_compare --backends model --input examples/input

`model` costs one API call per sheet the first time and is free and reproducible afterwards;
the other two are always free and offline.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass, field
from statistics import mean
from typing import Any, Dict, List, Optional

from scan2cad import quality
from scan2cad.observation import ObservationSet, assemble
from scan2cad.perception import BACKENDS

DEFAULT_INPUT_DIR = os.path.join("examples", "input")
DEFAULT_OUTPUT_DIR = os.path.join("examples", "benchmark_results")
SUPPORTED_SUFFIXES = (".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


@dataclass
class SheetResult:
    """One backend's attempt at one sheet."""

    sheet: str
    backend: str
    ok: bool
    score: Optional[float] = None
    coverage: float = 0.0
    walls: int = 0
    rooms: int = 0
    dimensions: int = 0
    seconds: float = 0.0
    reason: Optional[str] = None
    report: Optional[Dict[str, Any]] = None
    observation_meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sheet": self.sheet,
            "backend": self.backend,
            "ok": self.ok,
            "score": self.score,
            "coverage": round(self.coverage, 4),
            "walls": self.walls,
            "rooms": self.rooms,
            "dimensions": self.dimensions,
            "seconds": round(self.seconds, 2),
            "reason": self.reason,
            "observation_meta": self.observation_meta,
            "report": self.report,
        }


def discover_sheets(input_dir: str) -> List[str]:
    if not os.path.isdir(input_dir):
        return []
    return sorted(
        os.path.join(input_dir, name)
        for name in os.listdir(input_dir)
        if name.lower().endswith(SUPPORTED_SUFFIXES)
    )


def build_backend(name: str):
    if name not in BACKENDS:
        raise SystemExit(f"unknown backend {name!r}; choose from {', '.join(BACKENDS)}")
    return BACKENDS[name]()


def run_one(backend, path: str) -> SheetResult:
    """Observes, assembles and scores one sheet, turning every failure into a recorded reason.

    A backend that cannot read a sheet is a result worth keeping -- `PdfVectorBackend` declining
    a raster scan is correct behaviour, not an error -- so failures are recorded with their
    reason rather than raised or silently dropped.
    """
    sheet = os.path.basename(path)
    started = time.time()

    try:
        observation: ObservationSet = backend.observe(path)
    except Exception as exc:                       # a backend should not raise, but never trust it
        return SheetResult(sheet=sheet, backend=backend.name, ok=False,
                           reason=f"observe raised: {exc}", seconds=time.time() - started)

    if observation.meta.get("error"):
        return SheetResult(sheet=sheet, backend=backend.name, ok=False,
                           reason=str(observation.meta["error"]),
                           seconds=time.time() - started,
                           observation_meta=observation.meta)

    try:
        plan = assemble(observation)
    except Exception as exc:
        return SheetResult(sheet=sheet, backend=backend.name, ok=False,
                           reason=f"assemble raised: {exc}", seconds=time.time() - started,
                           observation_meta=observation.meta)

    if not plan.walls:
        return SheetResult(sheet=sheet, backend=backend.name, ok=False,
                           reason="no walls survived assembly", seconds=time.time() - started,
                           observation_meta=observation.meta)

    report = quality.evaluate(plan, name=f"{sheet} [{backend.name}]")
    return SheetResult(
        sheet=sheet,
        backend=backend.name,
        ok=True,
        score=report.score,
        coverage=report.coverage,
        walls=len(plan.walls),
        rooms=len(plan.rooms),
        dimensions=len(plan.dimensions),
        seconds=time.time() - started,
        report=report.to_dict(),
        observation_meta=observation.meta,
    )


def compare(
    backend_names: List[str],
    input_dir: str = DEFAULT_INPUT_DIR,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    sheets = discover_sheets(input_dir)
    if limit:
        sheets = sheets[:limit]
    if not sheets:
        raise SystemExit(f"no sheets found in {input_dir}")

    print(f"Comparing {len(backend_names)} backend(s) over {len(sheets)} sheet(s) from {input_dir}\n")

    results: List[SheetResult] = []
    for name in backend_names:
        backend = build_backend(name)
        available = backend.is_available()
        print(f"--- {name} {'' if available else '(unavailable, will report why per sheet)'}")
        for path in sheets:
            result = run_one(backend, path)
            results.append(result)
            if result.ok:
                print(f"    {result.sheet[:40]:40s} score={result.score:5.1f}  "
                      f"walls={result.walls:4d} rooms={result.rooms:3d} dims={result.dimensions:3d}  "
                      f"{result.seconds:5.1f}s")
            else:
                print(f"    {result.sheet[:40]:40s}   --   {result.reason}")
        print()

    summary = _summarise(results, backend_names)
    _print_summary(summary)

    os.makedirs(output_dir, exist_ok=True)
    payload = {
        "input_dir": input_dir,
        "sheets": len(sheets),
        "backends": backend_names,
        "summary": summary,
        "results": [r.to_dict() for r in results],
        "metric_weights": quality.WEIGHTS,
    }
    json_path = os.path.join(output_dir, "backend_comparison.json")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    markdown_path = os.path.join(output_dir, "backend_comparison.md")
    with open(markdown_path, "w", encoding="utf-8") as handle:
        handle.write(_markdown(payload, results))

    print(f"\nWrote {json_path}")
    print(f"Wrote {markdown_path}")
    return payload


def _summarise(results: List[SheetResult], backend_names: List[str]) -> Dict[str, Any]:
    """Per-backend means over the sheets that backend actually handled.

    The mean is over successes only, with the attempt count beside it. Averaging a declined
    sheet in as zero would punish `PdfVectorBackend` for correctly refusing a raster scan; the
    coverage figure is what says how much of the corpus a backend can serve.
    """
    summary: Dict[str, Any] = {}
    for name in backend_names:
        rows = [r for r in results if r.backend == name]
        ok = [r for r in rows if r.ok and r.score is not None]
        per_metric: Dict[str, Optional[float]] = {}
        for key in quality.WEIGHTS:
            values = [
                r.report["metrics"][key]["value"]
                for r in ok
                if r.report and r.report["metrics"][key]["available"]
                and r.report["metrics"][key]["value"] is not None
            ]
            per_metric[key] = round(mean(values), 4) if values else None

        summary[name] = {
            "attempted": len(rows),
            "succeeded": len(ok),
            "corpus_coverage": round(len(ok) / len(rows), 3) if rows else 0.0,
            "mean_score": round(mean(r.score for r in ok), 2) if ok else None,
            # Read the score only next to this. A backend measurable on one metric out of five
            # can post a high mean by being good at that one -- the model backend scored 92.3 on
            # a sheet where coverage was 0.30 and junction closure was all that could be judged.
            "mean_coverage": round(mean(r.coverage for r in ok), 3) if ok else None,
            "mean_seconds": round(mean(r.seconds for r in rows), 2) if rows else None,
            "mean_walls": round(mean(r.walls for r in ok), 1) if ok else None,
            "per_metric_mean": per_metric,
        }
    return summary


def _print_summary(summary: Dict[str, Any]) -> None:
    print("=" * 88)
    print(f"{'backend':14s} {'sheets':>10s} {'mean score':>11s} {'coverage':>10s} "
          f"{'mean walls':>11s} {'sec/sheet':>10s}")
    print("-" * 88)
    warn = []
    for name, row in summary.items():
        score = "   n/a" if row["mean_score"] is None else f"{row['mean_score']:6.1f}"
        walls = "   n/a" if row["mean_walls"] is None else f"{row['mean_walls']:6.1f}"
        seconds = "  n/a" if row["mean_seconds"] is None else f"{row['mean_seconds']:5.1f}"
        coverage = "  n/a" if row["mean_coverage"] is None else f"{row['mean_coverage']:5.2f}"
        print(f"{name:14s} {row['succeeded']:4d}/{row['attempted']:<5d} "
              f"{score:>11s} {coverage:>10s} {walls:>11s} {seconds:>10s}")
        if row["mean_coverage"] is not None and row["mean_coverage"] < 0.6:
            warn.append((name, row["mean_coverage"]))
    print("=" * 88)
    for name, coverage in warn:
        print(f"  note: {name} could only be scored on {coverage:.0%} of the metric weight. Its "
              f"score reflects the few metrics that were measurable, not overall quality.")
    print("  note: no metric here measures completeness. A reconstruction with far fewer walls")
    print("        than the sheet contains can score well by being tidy -- read mean walls")
    print("        alongside the score.")


def _markdown(payload: Dict[str, Any], results: List[SheetResult]) -> str:
    lines = [
        "# Perception backend comparison",
        "",
        f"Corpus: `{payload['input_dir']}` ({payload['sheets']} sheets)  ",
        "Scored with `scan2cad.quality` -- reference-free, so every sheet counts, not only the "
        "six with ground truth.",
        "",
        "Assembly, export and scoring are identical across backends, so a difference below is a "
        "difference in perception.",
        "",
        "## Summary",
        "",
        "| backend | sheets handled | mean score | coverage | mean walls | junction | room | dimension | grid | thickness |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, row in payload["summary"].items():
        metrics = row["per_metric_mean"]

        def cell(key: str) -> str:
            value = metrics.get(key)
            return "--" if value is None else f"{value:.2f}"

        score = "--" if row["mean_score"] is None else f"{row['mean_score']:.1f}"
        coverage = "--" if row["mean_coverage"] is None else f"{row['mean_coverage']:.2f}"
        walls = "--" if row["mean_walls"] is None else f"{row['mean_walls']:.0f}"
        lines.append(
            f"| `{name}` | {row['succeeded']}/{row['attempted']} | {score} | {coverage} | "
            f"{walls} | {cell('junction_closure')} | {cell('room_closure')} | "
            f"{cell('dimension_agreement')} | {cell('grid_conformance')} | "
            f"{cell('thickness_conformance')} |"
        )

    lines += ["", "## Per sheet", "",
              "| sheet | backend | score | walls | rooms | dims | note |", "|---|---|---|---|---|---|---|"]
    for result in results:
        score = "--" if result.score is None else f"{result.score:.1f}"
        note = result.reason or ""
        lines.append(
            f"| {result.sheet} | `{result.backend}` | {score} | {result.walls} | "
            f"{result.rooms} | {result.dimensions} | {note} |"
        )

    lines += ["", "## Metric weights", ""]
    for key, weight in payload["metric_weights"].items():
        lines.append(f"- `{key}`: {weight}")
    lines += [
        "",
        "A metric with no evidence on a sheet is excluded from that sheet's score rather than "
        "counted as a pass, so scores are comparable only alongside the coverage figure. A "
        "backend measurable on one metric out of five can post a high mean by being good at "
        "that one.",
        "",
        "Nothing here measures **completeness**. A reconstruction returning 13 walls where the "
        "sheet holds 100 can score well by being tidy, so the mean-walls column has to be read "
        "next to the score. That is the most important gap in this metric set.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare perception backends on the corpus.")
    parser.add_argument("--backends", default="cv,pdf_vector",
                        help="comma-separated: cv, pdf_vector, model (default: cv,pdf_vector)")
    parser.add_argument("--input", default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--limit", type=int, default=None, help="only the first N sheets")
    args = parser.parse_args()

    names = [n.strip() for n in args.backends.split(",") if n.strip()]
    compare(names, input_dir=args.input, output_dir=args.output, limit=args.limit)


if __name__ == "__main__":
    main()
