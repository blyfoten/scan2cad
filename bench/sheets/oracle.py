"""A stand-in for the vision model that knows the truth about generated sheets.

It answers every question of scan2cad.reading correctly, give or take `noise` (standard deviation in thousandths
of the picture's size), so what is still wrong afterwards is the fault of our own code. Costs no model quota.

    python -m bench.sheets.oracle --cases bench/cases/sheets --only folded --only binder --noise 2
"""

from __future__ import annotations

import argparse
import json
import math
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from shapely.geometry import Polygon

from bench.sheets.make import VARIANTS, locate
from realbench.score import load_reference, read_dxf, score
from scan2cad.cad.plan import Plan
from scan2cad.reading import sheet as sheets
from scan2cad.reading.pipeline import load_upright, read_plan
from scan2cad.reading.schema import PHOTO_SCHEMA, PLAN_SCHEMA
from scan2cad.reading.to_cad import write_cad


MAX_DIMS = 12  # as many as prompts.PLAN asks for


class Oracle:
    spec = "oracle"

    def __init__(self, record: dict, variant: str, noise: float = 0.0):
        self.record, self.variant, self.noise = record, variant, noise
        self.rng = np.random.default_rng(zlib.crc32(f"{record['name']}{variant}".encode()))
        self.calls: list[dict] = []
        self.sheet: sheets.Sheet | None = None  # what is being looked at; set by watch()
        self.view: sheets.View | None = None

    def file_px(self, points_mm) -> np.ndarray:
        if self.variant == "print":
            r, p = self.record, np.asarray(points_mm, float).reshape(-1, 2)
            page = np.column_stack([r["sheet"]["origin_mm"][0] + p[:, 0] / r["sheet"]["scale"],
                                    r["sheet"]["paper_mm"][1] - r["sheet"]["origin_mm"][1] - p[:, 1] / r["sheet"]["scale"]])
            return (page * r["print"]["stretch"] + r["print"]["offset_mm"]) * sheets.PDF_DPI / sheets.MM_PER_INCH
        return locate(self.record, self.variant, points_mm)

    def sheet_px(self, points_mm) -> np.ndarray:
        """Building mm to pixels of the sheet as the reader has straightened it so far."""
        w, h = self.sheet.size
        g = np.stack(np.meshgrid(np.linspace(-0.1 * w, 1.1 * w, 90), np.linspace(-0.1 * h, 1.1 * h, 90)), -1).reshape(-1, 2)
        return LinearNDInterpolator(self.sheet.to_file(g), g)(self.file_px(points_mm))

    def page_corners(self) -> np.ndarray:
        s = self.record["sheet"]
        (w, h), (ox, oy), k = s["paper_mm"], s["origin_mm"], s["scale"]
        pr = self.record["print"]
        page = (np.array([[0, 0], [w, 0], [w, h], [0, h]], float) - pr["offset_mm"]) / pr["stretch"]
        return self.file_px(np.column_stack([(page[:, 0] - ox) * k, (h - oy - page[:, 1]) * k]))

    def ask(self, image, prompt, schema, cache=None) -> dict:
        self.calls.append({"cached": True})
        H, W = image.shape[:2]
        rough = lambda p: p + self.rng.normal(0, 1, np.shape(p)) * self.noise / 1000 * [W, H]  # noqa: E731
        P = lambda pts: [{"x": float(x), "y": float(y)} for x, y in pts]  # noqa: E731
        if schema is PHOTO_SCHEMA:
            w, h = self.sheet.size
            c = self.page_corners()
            up = self.file_px([[0, 0], [0, 1000]])
            d = up[1] - up[0]
            top = ["up", "right", "down", "left"][round((math.degrees(math.atan2(d[1], d[0])) + 90) / 90) % 4]
            photo = self.variant in ("folded", "binder", "scan", "copy")
            size = {297: "A4", 420: "A3", 594: "A2", 841: "A1"}[max(self.record["sheet"]["paper_mm"])]
            named = any(size in i["what"] for i in self.record["items"] if i.get("role") == "title")
            return {"text_top_points": top, "paper_corners": P(rough(c * [W / w, H / h])) if photo and self.variant in ("folded", "binder") else [],
                    "paper_size": size if named else "unknown"}
        assert schema is PLAN_SCHEMA
        v = self.view
        see = lambda pts: P(rough((self.sheet_px(pts) - [v.x0, v.y0]) * [v.kx, v.ky]))  # noqa: E731
        plan = Plan.from_dict(self.record["plan"])
        areas = self.record["look"]["room"] in ("area", "boxed")
        outline = max((Polygon(p.exterior) for p in getattr(plan_solid(plan), "geoms", [plan_solid(plan)])), key=lambda p: p.area)
        openings = []
        for o in plan.openings:
            wall = plan.wall(o.wall)
            openings.append({"kind": o.kind, "jamb_a": see([wall.point_at(o.offset - o.width / 2)])[0],
                             "jamb_b": see([wall.point_at(o.offset + o.width / 2)])[0]})
        dims = sorted((i for i in self.record["items"] if i["kind"] == "dimension"), key=lambda i: -i["value_mm"])[:MAX_DIMS]
        return {"outline": see(list(outline.simplify(1).exterior.coords)[:-1]),
                "rooms": [{"name": r.name, "printed_area_m2": round(Polygon(r.polygon).area / 1e6, 1) if areas else None,
                           "polygon": see(r.polygon)} for r in plan.rooms],
                "free_walls": [], "openings": openings,
                "dimensions": [{"value_mm": d["value_mm"], "start": see([d["from"]])[0], "end": see([d["to"]])[0]} for d in dims]}


def plan_solid(plan: Plan):
    from shapely.ops import unary_union

    return unary_union([w.polygon() for w in plan.walls])


def flatness(oracle: Oracle) -> tuple[float, float, float]:
    """How far the straightened sheet is from a true flat plan: rms error in mm of the building's walls after the best
    shift, turn and single scale; the same after the best scale for each direction; and how uneven those two scales are."""
    plan = Plan.from_dict(oracle.record["plan"])
    pts = np.array([w.point_at(w.length * t) for w in plan.walls for t in np.linspace(0, 1, 9)])
    px = oracle.sheet_px(pts) * [1, -1]
    a = np.column_stack([px, np.ones(len(px))])
    m = np.linalg.lstsq(a, pts, rcond=None)[0]
    affine = float(np.sqrt(((a @ m - pts) ** 2).sum(1).mean()))
    z, t = (px - px.mean(0)) @ [1, 1j], (pts - pts.mean(0)) @ [1, 1j]
    k = np.vdot(z, t) / np.vdot(z, z)
    return float(np.sqrt((np.abs(k * z - t) ** 2).mean())), affine, float(np.hypot(*m[0, :2]) / np.hypot(*m[1, :2]) - 1)


def run(out: Path, name: str, variant: str, noise: float) -> dict:
    record = json.loads((out / "truth" / f"{name}.json").read_text(encoding="utf-8"))
    oracle = Oracle(record, variant, noise)
    file = out / "drawings" / (record["pictures"][variant]["file"] if variant != "print" else f"{name}-print.pdf")
    raw = {f: getattr(sheets, f) for f in ("load", "square_up", "view")}

    def watch(f):
        def made(*a, **kw):
            result = raw[f](*a, **kw)
            setattr(oracle, "view" if f == "view" else "sheet", result)
            return result
        return made

    for f in raw:
        setattr(sheets, f, watch(f))
    row = {"name": name, "variant": variant}
    try:
        oracle.sheet = sheet = load_upright(file, 0, oracle, None)
        row["mm_straightened"], *_ = flatness(oracle)
        around = np.vstack([oracle.sheet_px([i["from"], i["to"]]) for i in record["items"] if i["kind"] == "dimension"])
        note = record["look"]["scale"]
        plan = read_plan(sheet, (*around.min(0), *around.max(0)), oracle, scale_note=note, looks=1, cache=None)
        oracle.sheet = plan.sheet
        row["mm_squared"], row["mm_per_axis"], row["uneven"] = flatness(oracle)
        target = out / "oracle" / f"{name}-{variant}"
        target.parent.mkdir(exist_ok=True)
        write_cad(plan, target)
        s = score(read_dxf(target.with_suffix(".dxf")), load_reference(out / "references" / f"{name}.json"))
        row.update(f1=s["f1"], doors=s["doors"]["matched"] / max(1, s["doors"]["true"]), windows=s["windows"]["matched"] / max(1, s["windows"]["true"]),
                   size=s["size_error_mm"], median=s["median_mm"], scale=plan.scale_source, scale_error=plan_scale_error(oracle, plan))
    except Exception as e:  # noqa: BLE001 - a failure is a result here
        row.update(f1=0.0, error=f"{type(e).__name__}: {e}")
    finally:
        for f in raw:
            setattr(sheets, f, raw[f])
    return row


def plan_scale_error(oracle: Oracle, plan) -> float:
    pts = np.array(Plan.from_dict(oracle.record["plan"]).bounds()).reshape(2, 2)
    px = oracle.sheet_px(pts)
    return float(math.dist(*px) * plan.mm_per_px / math.dist(*pts) - 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=Path, default=Path("bench/cases/sheets"))
    ap.add_argument("--only", action="append", choices=list(VARIANTS))
    ap.add_argument("--noise", type=float, default=2.0)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--brief", action="store_true")
    a = ap.parse_args()
    names = sorted(p.stem for p in (a.cases / "references").glob("*.json"))
    work = [(a.cases, n, v, a.noise) for v in a.only or VARIANTS for n in names]
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = list(pool.map(run, *zip(*work)))
    for v in a.only or VARIANTS:
        print(f"\n{v}")
        mine = [r for r in rows if r["variant"] == v]
        for r in mine:
            if a.brief:
                continue
            if "error" in r:
                print(f"  {r['name']}  {r['error'][:150]}")
            else:
                print(f"  {r['name']}  walls {r['f1']:.2f}  doors {r['doors']:.2f}  windows {r['windows']:.2f}  size {str(r['size']):14} "
                      f"bent {r['mm_squared']:5.0f} mm, per axis {r['mm_per_axis']:4.0f} mm, uneven {r['uneven']:+.1%}  scale {r['scale_error']:+.1%} from {r['scale']}")
        print(f"  mean  walls {np.mean([r['f1'] for r in mine]):.3f}  doors {np.mean([r.get('doors', 0) for r in mine]):.2f}")


if __name__ == "__main__":
    main()
