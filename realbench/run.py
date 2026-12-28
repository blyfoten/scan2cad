"""Score converters and models on real sheets.

    python -m realbench.run --drawings DIR --model claude-code:opus --model gemini:gemini-3.8-flash
    python -m realbench.run --drawings DIR --name draw2cad --command "python -m draw2cad.convert {input} {output} --no-ai"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from realbench.score import Lines, load_reference, read_dxf, score

HERE = Path(__file__).parent


def single_page(path: Path, page: int, folder: Path) -> Path:
    """Other programs read page one, so give them a file that holds only the page we mean."""
    if path.suffix.lower() != ".pdf":
        return path
    import pymupdf

    with pymupdf.open(path) as doc:
        if len(doc) == 1:
            return path
        out = folder / f"{path.stem}-p{page}.pdf"
        with pymupdf.open() as one:
            one.insert_pdf(doc, from_page=page - 1, to_page=page - 1)
            one.save(out)
        return out


def run_command(command: str, path: Path, page: int, out: Path, cwd: Path | None) -> tuple[list[Path], dict]:
    with tempfile.TemporaryDirectory() as tmp:
        src = single_page(path, page, Path(tmp))
        # Quoting is decided before the paths go in, so spaces in them are safe.
        args = [a.replace("{input}", str(src.resolve())).replace("{output}", str(out.resolve()))
                for a in shlex.split(command)]
        run = subprocess.run(args, cwd=cwd, capture_output=True, text=True, errors="replace", timeout=1800)
    if run.returncode or not out.exists():
        what = "failed" if run.returncode else "no output"
        raise RuntimeError(f"{what} (exit {run.returncode}): {run.stderr.strip()[-300:]}")
    return [out], {}


def run_model(spec: str, effort: str, path: Path, page: int, out: Path, looks: int,
              plans: bool = True) -> tuple[list[Path], dict]:
    """plans=False only asks what is on the sheet, which is all that can be scored without a reference."""
    from scan2cad.reading.models import open_model
    from scan2cad.reading.pipeline import SheetReading, list_drawings, load_upright, read_sheet
    from scan2cad.reading.to_cad import write_cad

    model = open_model(spec, effort)
    if plans:
        result = read_sheet(path, model, page - 1, looks)
    else:
        result = SheetReading(list_drawings(load_upright(path, page - 1, model), model)["drawings"], None)
    files = []
    for i, plan in enumerate(result.plans, 1):
        files.append(out.with_name(f"{out.stem}-{i}.dxf"))
        write_cad(plan, files[-1].with_suffix(""))
    calls = model.calls
    return files, {"kinds": sorted({d["kind"] for d in result.drawings}),
                   "open_problems": sum(len(p.problems) for p in result.plans), "failures": result.failures,
                   "calls": len(calls), "input_tokens": sum(c.get("input_tokens", 0) for c in calls),
                   "output_tokens": sum(c.get("output_tokens", 0) for c in calls)}


def run_all(name: str, convert, sheets: list[dict], drawings: Path, out: Path, jobs: int = 1,
            references: Path = HERE / "references") -> dict:
    out.mkdir(parents=True, exist_ok=True)

    def one(s: dict) -> dict | None:
        row = {"file": s["file"], "page": s["page"], "note": s["note"], "reference": s["reference"]}
        if "group" in s:
            row["group"] = s["group"]
        path = drawings / s["file"]
        if not path.exists():
            print(f"  {s['file']}: not in {drawings}, skipped")
            return None
        if hashlib.sha256(path.read_bytes()).hexdigest() != s["sha256"]:
            print(f"  {s['file']}: not the file the reference was made from (a Git LFS pointer, perhaps?), skipped")
            return None
        t0 = time.perf_counter()
        files = []
        target = out / f"{path.stem}-p{s['page']}.dxf"
        target.unlink(missing_ok=True)
        try:
            files, info = convert(path, s["page"], target, bool(s["reference"]))
            row.update(info)
        except Exception as e:  # noqa: BLE001 - a failing converter is a result, not a benchmark crash
            row["error"] = f"{type(e).__name__}: {e}"
        row["seconds"] = round(time.perf_counter() - t0, 1)
        if s["reference"]:
            ref = load_reference(references / f"{s['reference']}.json")
            results = []
            for f in files:
                try:
                    results.append(score(read_dxf(f), ref, s.get("other_plans", False)))
                except Exception as e:  # noqa: BLE001 - so is a file that cannot be read
                    row["error"] = f"{f.name}: {type(e).__name__}: {e}"
            row["score"] = max(results or [score(Lines(), ref)], key=lambda r: r["f1"])
        if "kinds" in row:
            row["kind_ok"] = bool(set(row["kinds"]) & set(s["kinds"]))
        print("  " + line(row), flush=True)
        return row

    with ThreadPoolExecutor(jobs) as pool:
        rows = [r for r in pool.map(one, sheets) if r]
    summary = {"name": name, **totals([r["score"] for r in rows if "score" in r])}
    groups = list(dict.fromkeys(r["group"] for r in rows if "group" in r))
    if groups:
        summary["groups"] = {g: totals([r["score"] for r in rows if r.get("group") == g and "score" in r]) for g in groups}
    known = [r["kind_ok"] for r in rows if "kind_ok" in r]
    if known:
        summary["sheet_kinds_right"] = f"{sum(known)}/{len(known)}"
    (out / "results.json").write_text(json.dumps({"summary": summary, "sheets": rows}, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    return summary


def totals(scored: list[dict]) -> dict:
    out = {"sheets": len(scored), "mean_f1": round(sum(s["f1"] for s in scored) / max(len(scored), 1), 3)}
    for k in ("doors", "windows"):
        true, found, hit = (sum(s[k][f] for s in scored) for f in ("true", "found", "matched"))
        out[k] = {"recall": round(hit / true, 3) if true else None, "precision": round(hit / found, 3) if found else None}
    return out


def line(r: dict) -> str:
    head = f"{r['file'][:28]:28} p{r['page']}"
    kind = "" if "kinds" not in r else f"  {'ok' if r['kind_ok'] else 'WRONG'}: {', '.join(r['kinds'])}"
    err = f"  ERROR {r['error'][:160]}" if "error" in r else ""
    if "score" not in r:
        return f"{head}  no reference{kind}{err}"
    s = r["score"]
    d, w = s["doors"], s["windows"]
    return (f"{head}  walls {s['f1']:.2f} (found {s['recall']:.2f}, right {s['precision']:.2f})  "
            f"doors {d['matched']}/{d['true']} of {d['found']}  windows {w['matched']}/{w['true']} of {w['found']}  "
            f"size {s['size_error_mm']}{kind}{err}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drawings", type=Path, help="folder with the drawing files")
    ap.add_argument("--sheets", type=Path, default=HERE / "sheets.json",
                    help="another list of sheets, with a references/ folder beside it (see bench.sheets)")
    ap.add_argument("--model", action="append", default=[], help="see scan2cad.reading.models; may be repeated")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--looks", type=int, default=2)
    ap.add_argument("--command", help="another converter, with {input} and {output} placeholders")
    ap.add_argument("--name", default="command")
    ap.add_argument("--cwd", type=Path, help="folder to run the command in")
    ap.add_argument("--only", action="append", default=[], help="part of a file name; may be repeated")
    ap.add_argument("--out", type=Path, default=Path("realbench/runs"))
    ap.add_argument("--jobs", type=int, default=1, help="sheets to work on at the same time")
    a = ap.parse_args()
    if not a.model and not a.command:
        ap.error("give at least one --model or a --command")

    if a.drawings is None:
        if a.sheets == HERE / "sheets.json":
            ap.error("--drawings is needed for the real sheets")
        a.drawings = a.sheets.parent / "drawings"
    sheets = json.loads(a.sheets.read_text(encoding="utf-8"))
    sheets = [s for s in sheets if not a.only or any(o in s["file"] for o in a.only)]
    jobs = []
    if a.command:
        jobs.append((a.name, lambda p, n, o, _: run_command(a.command, p, n, o, a.cwd)))
    for spec in a.model:
        jobs.append((spec, lambda p, n, o, r, m=spec: run_model(m, a.effort, p, n, o, a.looks, r)))
    summaries = []
    for name, convert in jobs:
        print(f"\n{name}")
        folder = "".join(c if c.isalnum() or c in "-." else "_" for c in name)
        summaries.append(run_all(name, convert, sheets, a.drawings, a.out / folder, a.jobs,
                                 a.sheets.parent / "references"))
    print()
    for s in summaries:
        print(f"{s['name']}: mean wall F1 {s['mean_f1']:.3f} on {s['sheets']} sheets, doors {s['doors']}, "
              f"windows {s['windows']}" + (f", sheet kinds {s['sheet_kinds_right']}" if "sheet_kinds_right" in s else ""))
        for g, t in s.get("groups", {}).items():
            print(f"  {g:14} walls {t['mean_f1']:.2f}  doors {t['doors']['recall'] or 0:.2f}  windows {t['windows']['recall'] or 0:.2f}  "
                  f"({t['sheets']} sheets)")


if __name__ == "__main__":
    main()
