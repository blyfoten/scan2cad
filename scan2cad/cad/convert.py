"""The full conversion: drawing image/PDF -> reconstructed plan in mm -> layered DXF.

    python -m scan2cad.cad.convert drawing.pdf out.dxf [--no-ai] [--scale 100 --dpi 300]
    python -m scan2cad.cad.convert saved.d2c.json out.dxf

Name the output .dwg to get a DWG instead.
"""

from __future__ import annotations

import argparse
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
import yaml
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from scan2cad.cad import ai, dimensions, printed
from scan2cad.cad.constrain import _drop_conflicts, constrain
from scan2cad.cad.datum import DatumModel, FaceRef, PageTransform, lift_from_plan
from scan2cad.cad.datum_solver import solve_datum
from scan2cad.cad.dim_chains import (_eval_faceref, _snap_coord_to_model, extract_dim_chain_candidates,
                                      promote_candidates)
from scan2cad.cad.dwg import write_plan
from scan2cad.cad.dxf import iter_polygons, plan_to_dxf
from scan2cad.cad.ocr import parse_mm, read_text
from scan2cad.cad.openings import WallPx, find_openings
from scan2cad.cad.plan import DimChain, Opening, Plan, Room, Text, Wall, wall_polygons, wall_solids
from scan2cad.cad.plan_edit import as_scene
from scan2cad.cad.raster import Page, Word, binarize, load, pen_width, render_vectors
from scan2cad.cad.scale import PAPER_MM, Scale, initial_scale, prior_scale, refine_with_outline
from scan2cad.cad.scene import Scene
from scan2cad.cad.solver import SolveReport, solve
from scan2cad.cad.vector_pdf import extract_vector_pdf, vector_result_to_scene
from scan2cad.cad.walls import WallResult, extract_walls, remove_text

STANDARDS = yaml.safe_load((Path(__file__).parent / "standards/se.yaml").read_text(encoding="utf-8"))
MAX_WALL_MM = 520

ROOM_WORDS = [
    "SOVRUM", "SOV", "ALLRUM", "VARDAGSRUM", "KÖK", "MATRUM", "MATPLATS", "HALL", "ENTRÉ", "GROVENTRÉ",
    "WC", "WC/D", "WC/BAD", "BAD", "BADRUM", "DUSCH", "TVÄTT", "KLK", "KLV", "KPR", "KAPPRUM", "KLÄDVÅRD", "FÖRRÅD",
    "GARAGE", "KONTOR", "TEKNIK", "TEKNIKRUM", "PANNRUM", "VIND", "ARBETSRUM", "ARB", "BASTU", "UTERUM",
    "VERANDA", "GÄSTRUM", "KORRIDOR", "GROVKÖK", "PENTRY", "LEKRUM", "SKAFFERI", "STÄD", "CARPORT",
    "WALK", "IN", "CLOSET", "RUM", "TV-RUM", "FARSTU", "KLÄDKAMMARE", "TRAPPHALL", "BIBLIOTEK",
    "STUDIO", "ATELJÉ", "VINDSFÖRRÅD", "UTEPLATS",
]


def _plain(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s.upper()) if unicodedata.category(c) != "Mn")


_ROOM_LOOKUP = {_plain(w): w for w in ROOM_WORDS}


def room_spelling(text: str) -> str | None:
    """OCR often drops Å/Ä/Ö ("TVATT") or splits short abbreviations ("KL V"); restore Swedish spelling."""
    parts = [p for p in text.replace("/", " / ").split() if p]
    fixed, known = [], 0
    for p in parts:
        if p == "/":
            fixed.append("/")
            continue
        base = _plain(p).rstrip(".:")
        word = _ROOM_LOOKUP.get(base)
        if word is None and base.rstrip("0123456789") in _ROOM_LOOKUP and base[-1:].isdigit():
            word = _ROOM_LOOKUP[base.rstrip("0123456789")] + " " + base[len(base.rstrip("0123456789")):]
        known += word is not None
        fixed.append(word or p.upper())
    if not known and len(parts) >= 2 and "/" not in parts:
        joined = _plain("".join(parts)).rstrip(".:")
        if joined in _ROOM_LOOKUP:
            return _ROOM_LOOKUP[joined]
    if not known:
        return None
    return " ".join(fixed).replace(" / ", "/")


@dataclass
class Params:
    """Tunable knobs of the pipeline. Defaults are what the automatic conversion uses; the agent
    (scan2cad/cad/agent.py) changes them when a drawing needs it."""

    region: tuple[float, float, float, float] | None = None  # page px x0, y0, x1, y1: only this part has walls
    max_wall_mm: float = 520  # thickest wall to expect
    min_wall_mm: float = 0  # drop wall pieces thinner than this (e.g. 60 to ignore furniture lines)
    bridge_mm: float = 3800  # widest door/garage-door/window gap bridged when finding the building outline
    max_door_mm: float = 1300  # widest door at a wall end
    wall_source: str = "auto"  # "auto" | "raster" | "vector" (vector PDFs only)
    wall_pens: list[float] | None = None  # vector PDFs: pen widths (pt) that draw walls; None = detect
    cues: tuple[str, ...] = ("solid", "tone", "pairs", "narrow")  # which wall cues to use
    erase_dimension_lines: bool = True
    snap_to_standards: bool = True


@dataclass
class Options:
    use_ai: bool = True
    page: int = 0
    user_scale: dict | None = None  # {"mm_per_px": s} or {"scale": 100, "dpi": 300}
    params: Params = field(default_factory=Params)


@dataclass
class Result:
    plan: Plan
    page: Page
    scale: Scale
    words: list[Word]
    walls: WallResult
    walls_px: list[WallPx]
    ai: dict | None = None
    ai_error: str | None = None
    timings: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    wall_pens: set[float] = field(default_factory=set)  # vector PDFs: pen widths the walls use
    params: Params = field(default_factory=Params)
    scene: Scene | None = None
    solve_report: SolveReport | None = None
    datum: DatumModel | None = None
    direct: bool = False  # read by AI or opened from a file: `datum` is the source and is edited directly (plan_edit.py)

    def to_mm(self, x: float, y: float) -> tuple[float, float]:
        H = self.page.gray.shape[0]
        return x * self.scale.sx, (H - y) * self.scale.sy

    def to_px(self, x: float, y: float) -> tuple[float, float]:
        H = self.page.gray.shape[0]
        return x / self.scale.sx, H - y / self.scale.sy


# --- snapping to Swedish standards ---------------------------------------------------------------


def snap(value: float, choices: list[float], rel_tol: float) -> float:
    best = min(choices, key=lambda c: abs(c - value))
    return float(best) if abs(best - value) <= rel_tol * best else round(value / 5) * 5


def snap_thickness(t: float, exterior: bool) -> float:
    if exterior:
        return snap(t, STANDARDS["walls"]["exterior"], 0.2)
    return snap(t, STANDARDS["walls"]["interior_nonbearing"] + STANDARDS["walls"]["interior_bearing"], 0.3)


def snap_width(w: float, kind: str) -> float:
    if kind == "door":
        mods = STANDARDS["doors"]["interior_modules"] + STANDARDS["doors"]["exterior_modules"]
        choices = [m * 100 + 10 for m in sorted(set(mods))]
        best = min(choices, key=lambda c: abs(c - w))
        return float(best) if abs(best - w) <= 80 else round(w / 10) * 10
    if kind == "window":
        choices = [m * 100 for m in STANDARDS["windows"]["width_modules"]]
        best = min(choices, key=lambda c: abs(c - w))
        return float(best) if abs(best - w) <= 80 else round(w / 10) * 10
    return round(w / 10) * 10


def r5(v: float) -> float:
    return round(v / 5) * 5


# --- px -> mm plan ---------------------------------------------------------------------------------


@dataclass
class _W:
    horizontal: bool
    lo: float
    hi: float
    f0: float
    f1: float
    exterior: bool
    openings: list[tuple[str, float, float, int, bool]]  # kind, c0, c1, side (+1 = towards f1), hinge_lo

    @property
    def c(self) -> float:
        return (self.f0 + self.f1) / 2

    @property
    def t(self) -> float:
        return self.f1 - self.f0


def walls_to_mm(walls_px: list[WallPx], s: Scale, H: int, snap_standards: bool = True) -> list[_W]:
    out = []
    for wp in walls_px:
        b = wp.band
        if b.horizontal:  # y flips: f0/f1 swap, swing side flips, along axis (x) unchanged
            lo, hi = b.lo * s.sx, b.hi * s.sx
            f0, f1 = (H - b.f1) * s.sy, (H - b.f0) * s.sy
            outer = -b.outer
            ops = [(o.kind, o.c0 * s.sx, o.c1 * s.sx, -o.side, o.hinge_lo) for o in wp.openings]
        else:  # along axis (y) flips: lo/hi swap and the hinge end flips
            lo, hi = (H - b.hi) * s.sy, (H - b.lo) * s.sy
            f0, f1 = b.f0 * s.sx, b.f1 * s.sx
            outer = b.outer
            ops = [(o.kind, (H - o.c1) * s.sy, (H - o.c0) * s.sy, o.side, not o.hinge_lo) for o in wp.openings]
        t = snap_thickness(f1 - f0, b.exterior) if snap_standards else r5(f1 - f0)
        if b.exterior and outer == -1:
            f0 = r5(f0)
            f1 = f0 + t
        elif b.exterior and outer == 1:
            f1 = r5(f1)
            f0 = f1 - t
        else:
            mid = r5((f0 + f1) / 2)
            f0, f1 = mid - t / 2, mid + t / 2
        out.append(_W(b.horizontal, r5(lo), r5(hi), f0, f1, b.exterior, ops))
    return out


def _end_at(w: _W, end: float, others: list[_W]) -> float:
    """Where the centreline should end: on a crossing wall's centreline if this end meets one."""
    best, best_d = None, None
    for o in others:
        # At an L-corner each wall may stop at the other's inner face, so the crossing wall's
        # span only has to come within a wall thickness of this wall's centreline.
        reach = w.t + 60
        if o.horizontal == w.horizontal or not (o.lo - reach <= w.c <= o.hi + reach):
            continue
        d = abs(end - o.c)
        if d <= o.t / 2 + w.t / 2 + 60 and (best_d is None or d < best_d):
            best, best_d = o.c, d
    return best if best is not None else None


def build_plan(ws: list[_W]) -> Plan:
    plan = Plan()
    for i, w in enumerate(ws):
        a_end = _end_at(w, w.lo, ws)
        b_end = _end_at(w, w.hi, ws)
        a_al = a_end if a_end is not None else w.lo + w.t / 2
        b_al = b_end if b_end is not None else w.hi - w.t / 2
        if b_al - a_al < 1:
            continue
        a, b = ((a_al, w.c), (b_al, w.c)) if w.horizontal else ((w.c, a_al), (w.c, b_al))
        wid = f"{'E' if w.exterior else 'I'}{i}"
        plan.walls.append(Wall(wid, a, b, w.t, w.exterior))
        for kind, c0, c1, side, hinge_lo in w.openings:
            width = snap_width(c1 - c0, kind)
            center = r5((c0 + c1) / 2)
            # Left of a->b is +y for horizontal walls and -x for vertical ones.
            swing = side if w.horizontal else -side
            plan.openings.append(Opening(f"O{len(plan.openings)}", kind, wid, center - a_al, width,
                                         swing=swing or 1, hinge_at_start=hinge_lo))
    return plan


# --- rooms, text, other linework -----------------------------------------------------------------


def footprint_mm(res: Result):
    contours, _ = cv2.findContours(res.walls.footprint, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in contours:
        c = cv2.approxPolyDP(c, 2.0, True).reshape(-1, 2)
        if len(c) >= 3:
            polys.append(Polygon([res.to_mm(float(x), float(y)) for x, y in c]).buffer(0))
    return unary_union(polys) if polys else Polygon()


def add_rooms(plan: Plan, res: Result) -> None:
    if not plan.walls:
        return
    union = unary_union(wall_polygons(plan.walls))
    # Spaces enclosed by walls; where an exterior wall was not recognised the building outline
    # closes the room instead, so one missing wall does not make every room leak outside.
    filled = unary_union([Polygon(p.exterior) for p in iter_polygons(union)])  # walls plus what they enclose
    region = filled.union(footprint_mm(res))
    holes = []
    for piece in iter_polygons(region.difference(union)):
        piece = piece.buffer(-100, join_style="mitre").buffer(100, join_style="mitre")  # drop slivers
        for p in iter_polygons(piece):
            if p.area < 1.0e6:
                continue
            walled = p.exterior.difference(union.buffer(60)).length
            if walled <= 0.4 * p.exterior.length:  # mostly bounded by real walls: a room
                holes.append(Polygon(p.exterior))
    used: set[int] = set()
    ai_rooms = (res.ai or {}).get("rooms", []) if res.ai else []
    H, W = res.page.gray.shape
    for h in sorted(holes, key=lambda p: -p.area):
        names = []
        for i, w in enumerate(res.words):
            name = room_spelling(w.text)
            if name and h.contains(Point(*res.to_mm(*w.center))):
                names.append((w.center[1], w.center[0], name))
                used.add(i)
        name = " ".join(n for _, _, n in sorted(names)) if names else ""
        if not name:
            for r in ai_rooms:
                if h.contains(Point(*res.to_mm(r["x"] * W, r["y"] * H))):
                    name = r["name"].upper()
                    break
        coords = [(r5(x), r5(y)) for x, y in h.exterior.coords[:-1]]
        plan.rooms.append(Room(name or "RUM", coords))
    res.plan.meta["room_words"] = sorted(used)


def add_texts(plan: Plan, res: Result) -> None:
    used = set(plan.meta.get("room_words", []))
    for i, w in enumerate(res.words):
        if i in used or not w.text.strip():
            continue
        if parse_mm(w.text) is not None:
            continue  # dimensions are regenerated from the geometry
        x, y = res.to_mm(*w.center)
        plan.texts.append(Text(w.text, (r5(x), r5(y)), max(100.0, r5(0.7 * w.size * res.scale.mean)),
                               90.0 if w.vertical else 0.0))


def add_other_lines(plan: Plan, res: Result) -> None:
    """Furniture, fixtures and stairs inside the building, as plain line segments."""
    wr = res.walls
    if res.wall_pens:  # vector PDF: take the other pens' lines exactly instead of tracing pixels
        fp = wr.footprint
        H, W = fp.shape
        boxes = [w.box for w in res.words]
        for width, pts in res.page.vectors:
            if width in res.wall_pens or len(pts) < 2:
                continue
            mx, my = pts.mean(axis=0)
            if not (0 <= mx < W and 0 <= my < H) or fp[int(my), int(mx)] == 0:
                continue
            if any(b[0] <= mx <= b[2] and b[1] <= my <= b[3] for b in boxes):
                continue  # stroked lettering
            plan.lines.append([tuple(round(v) for v in res.to_mm(x, y)) for x, y in pts])
        return
    pen = wr.pen
    keep = wr.clean.copy()
    keep[cv2.dilate(wr.mask, np.ones((3, 3), np.uint8), iterations=int(2 * pen)) > 0] = 0
    keep[wr.footprint == 0] = 0
    for w in res.words:
        x0, y0, x1, y1 = (int(v) for v in w.box)
        keep[max(0, y0):y1 + 1, max(0, x0):x1 + 1] = 0
    for wp in res.walls_px:  # door and window symbols are drawn by the plan itself
        b = wp.band
        for o in wp.openings:
            w = o.c1 - o.c0
            if b.horizontal:
                keep[max(0, int(b.f0 - w - pen)):int(b.f1 + w + pen), max(0, int(o.c0 - pen)):int(o.c1 + pen)] = 0
            else:
                keep[max(0, int(o.c0 - pen)):int(o.c1 + pen), max(0, int(b.f0 - w - pen)):int(b.f1 + w + pen)] = 0
    segs = cv2.HoughLinesP(keep, 1, np.pi / 180, threshold=int(8 * pen), minLineLength=int(6 * pen),
                           maxLineGap=int(2 * pen))
    if segs is None:
        return
    for x0, y0, x1, y1 in segs.reshape(-1, 4)[:4000]:
        a, b = res.to_mm(x0, y0), res.to_mm(x1, y1)
        plan.lines.append([(round(a[0]), round(a[1])), (round(b[0]), round(b[1]))])


def add_dimensions(plan: Plan) -> None:
    ext = [w for w in plan.walls if w.exterior]
    if not ext:
        return
    for poly in sorted(iter_polygons(wall_solids(ext)[0]), key=lambda p: -p.area):
        x0, y0, x1, y1 = (r5(v) for v in poly.bounds)
        if (x1 - x0) < 2000 or (y1 - y0) < 2000:
            continue
        n = len(plan.dims) // 2 + 1 if plan.dims else ""
        plan.dims.append(DimChain([(x0, y1), (x1, y1)], (0.0, 1000.0), f"width{n}"))
        plan.dims.append(DimChain([(x0, y0), (x0, y1)], (-1000.0, 0.0), f"depth{n}"))


# --- pipeline --------------------------------------------------------------------------------------


def _ai_scale(ai_data: dict, page: Page, outlines: list) -> Scale | None:
    note = (ai_data.get("scale_note") or "").replace(" ", "")
    if note.startswith("1:") and note[2:].isdigit():
        H, W = page.gray.shape
        paper = (ai_data.get("paper_size") or "").upper()
        dpi = page.dpi
        if dpi is None and paper in PAPER_MM:
            dpi = max(H, W) / (PAPER_MM[paper][0] / 25.4)
        if dpi:
            s = 25.4 / dpi * int(note[2:])
            return Scale(s, s, "AI: scale note", 0.55, [f"Claude read scale {note} on {paper or 'known dpi'}"])
    plans = [p for p in ai_data.get("plans", []) if p.get("overall_width_mm", 0) > 1000]
    if plans and outlines:
        x0, y0, x1, y1 = max(outlines, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        p = max(plans, key=lambda p: p["overall_width_mm"])
        sx = p["overall_width_mm"] / (x1 - x0)
        sy = p["overall_depth_mm"] / (y1 - y0) if p.get("overall_depth_mm", 0) > 1000 else sx
        return Scale(sx, sy, "AI: overall dimensions", 0.6, [f"Claude read overall {p['overall_width_mm']:.0f} mm"])
    return None


def _erase_dim_lines(img: np.ndarray, scale: Scale | None, pen: float) -> np.ndarray:
    """Dimension lines are not walls; erase them (their thin extension lines drop out by themselves)."""
    out = img.copy()
    r = int(2 * pen + 2)
    for horizontal, pos, a, b in (scale.dim_lines if scale else []):
        if horizontal:
            out[max(0, int(pos) - r):int(pos) + r + 1, max(0, int(a) - r):int(b) + r] = 0
        else:
            out[max(0, int(a) - r):int(b) + r, max(0, int(pos) - r):int(pos) + r + 1] = 0
    return out


def wall_pens(vectors, bands, shape) -> set[float]:
    """Pen widths whose lines lie on the wall faces found in the raster pass.

    The raster pass is noisy but mostly right about where walls are; CAD drawings put walls on
    their own pen, so the pens that cover those faces best are the wall pens.
    """
    faces = np.zeros(shape, np.uint8)
    for b in bands:
        x0, y0, x1, y1 = (int(v) for v in b.rect())
        cv2.rectangle(faces, (x0, y0), (x1, y1), 255, 5)
    n_faces = np.count_nonzero(faces)
    if not n_faces:
        return set()
    stats = []
    for w in sorted({w for w, _ in vectors}):
        img = render_vectors(vectors, {w}, shape)
        on = np.count_nonzero(img & faces)
        stats.append((on / n_faces, on / max(1, np.count_nonzero(img)), w))
    chosen: set[float] = set()
    covered = np.zeros(shape, np.uint8)
    for cov, prec, w in sorted(stats, reverse=True):
        if prec < 0.15:
            continue
        img = render_vectors(vectors, {w}, shape) & faces
        gain = np.count_nonzero(img & ~covered) / n_faces
        if gain >= (0.25 if not chosen else 0.15):
            chosen.add(w)
            covered |= img
    return chosen


def outlines_px(fp: np.ndarray) -> list[tuple[float, float, float, float]]:
    contours, _ = cv2.findContours(fp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [cv2.boundingRect(c) for c in contours]
    if not boxes:
        return []
    biggest = max(w * h for _, _, w, h in boxes)
    return [(x, y, x + w, y + h) for x, y, w, h in boxes if w * h >= 0.05 * biggest]


def merge_words(pdf_words: list[Word], ocr_words: list[Word]) -> list[Word]:
    """PDF text is exact, but CAD exports usually draw most lettering as strokes (SHX fonts), which
    only OCR can read. Keep all PDF words and every OCR word that does not repeat one of them."""
    out = list(pdf_words)
    for w in ocr_words:
        cx, cy = w.center
        if not any(p.box[0] - 2 <= cx <= p.box[2] + 2 and p.box[1] - 2 <= cy <= p.box[3] + 2 for p in pdf_words):
            out.append(w)
    return out


@dataclass
class Prepared:
    """Everything that does not depend on the scale; computed once per upload."""

    page: Page
    words: list[Word]
    ai: dict | None
    ai_error: str | None
    timings: dict[str, float]


def prepare(data: bytes, filename: str, opts: Options) -> Prepared:
    t = {}
    t0 = time.perf_counter()
    page = load(data, filename, opts.page)
    t["load"] = time.perf_counter() - t0
    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(ai.analyze_drawing, page.gray) if opts.use_ai and ai.available() else None
        t0 = time.perf_counter()
        words = merge_words(page.words, read_text(page.gray))
        t["ocr"] = time.perf_counter() - t0
        ai_data, ai_error = None, None
        if fut is not None:
            t0 = time.perf_counter()
            try:
                ai_data = fut.result()
            except Exception as e:  # the conversion must work without the AI step
                body = getattr(e, "body", None)
                err = body.get("error") if isinstance(body, dict) else None
                ai_error = err.get("message") if isinstance(err, dict) else str(e)
            t["ai"] = time.perf_counter() - t0
    if opts.use_ai and not ai.available():
        ai_error = "no ANTHROPIC_API_KEY configured"
    return Prepared(page, words, ai_data, ai_error, t)


def analyze(data: bytes, filename: str, opts: Options | None = None) -> Result:
    opts = opts or Options()
    return analyze_prepared(prepare(data, filename, opts), opts)


def _in_region(region, x: float, y: float) -> bool:
    return region is None or (region[0] <= x <= region[2] and region[1] <= y <= region[3])


def _region_only(img: np.ndarray, region, fill: int = 0) -> np.ndarray:
    if region is None:
        return img
    x0, y0, x1, y1 = (int(round(v)) for v in region)
    out = np.full_like(img, fill)
    out[max(0, y0):y1, max(0, x0):x1] = img[max(0, y0):y1, max(0, x0):x1]
    return out


_ROOM_AREA_RE = re.compile(r"^(\d{1,3}[.,]\d{1,2})\s*(?:m2|m²)?$", re.I)


def _scale_from_room_areas(res: Result) -> Scale | None:
    """When no dimensions or scale note were found, infer mm/px from written room areas (e.g. '13,0m²')."""
    areas: list[tuple[Point, float]] = []
    for w in res.words:
        m = _ROOM_AREA_RE.match(w.text.strip())
        if m:
            v = float(m.group(1).replace(",", "."))
            if 1.0 <= v <= 250.0:
                areas.append((Point(*res.to_mm(*w.center)), v))
    if not areas or not res.plan.rooms:
        return None
    s0 = res.scale.mean
    cands: list[float] = []
    for r in res.plan.rooms:
        poly = Polygon(r.polygon)
        if poly.area <= 0:
            continue
        inside = [a for pt, a in areas if poly.contains(pt)]
        if len(inside) != 1:
            continue  # skip merged rooms with multiple area labels
        area_px2 = poly.area / (s0 * s0)
        cand = float((inside[0] * 1e6 / area_px2) ** 0.5)
        if 0.35 * s0 <= cand <= 3.0 * s0:
            cands.append(cand)
    if not cands:
        return None
    # Take the tightest consensus cluster (within 8%) so one leaky room cannot bias the scale.
    best_cl: list[float] = []
    for c in cands:
        cl = [x for x in cands if abs(x / c - 1) <= 0.08]
        if len(cl) > len(best_cl):
            best_cl = cl
    if len(best_cl) >= 2 or (len(cands) == 1 and res.scale.confidence < 0.4):
        s = float(np.median(best_cl or cands))
        return Scale(s, s, "room areas", 0.72 if len(best_cl) >= 2 else 0.55,
                     list(res.scale.notes) + [f"calibrated from {len(best_cl or cands)} written room area(s): {s:.3f} mm/px"],
                     res.scale.dim_lines)
    return None


def sync_from_scene(res: Result, run_solver: bool = True) -> SolveReport | None:
    """Solve `res.scene` (if requested) and recompile `res.plan` + `res.scale` from the scene graph."""
    if res.scene is None:
        return None
    fp = None if res.scene.edited else footprint_mm(res)
    rep = solve(res.scene, fallback_footprint=fp) if run_solver else res.solve_report
    res.solve_report = rep
    if rep is not None:
        res.scale = Scale(
            res.scene.sx, res.scene.sy,
            res.scale.source, res.scale.confidence,
            list(res.scale.notes), res.scale.dim_lines,
        )
    ai_rooms = None
    if res.ai and res.ai.get("rooms"):
        H, W = res.page.gray.shape
        ai_rooms = [{"name": r["name"], "pt_mm": res.scene.to_mm(r["x"] * W, r["y"] * H)} for r in res.ai["rooms"]]
    res.plan = res.scene.to_plan(fallback_footprint=fp, words=res.words, ai_rooms=ai_rooms)
    # Keep `res.walls.footprint` synchronized with the edited SceneGraph exterior envelope so
    # residual-diff and overview cropping reflect wall edits instead of stale raster contours.
    if res.scene.edited and res.plan.walls:
        H, W = res.page.gray.shape
        union = unary_union(wall_polygons(res.plan.walls)).buffer(5.0, join_style="mitre")
        filled = unary_union([Polygon(p.exterior) for p in iter_polygons(union)])
        if not filled.is_empty:
            new_fp = np.zeros((H, W), np.uint8)
            for poly in iter_polygons(filled):
                pts = np.round([res.to_px(x, y) for x, y in poly.exterior.coords]).astype(np.int32)
                cv2.fillPoly(new_fp, [pts], 255)
            res.walls.footprint = new_fp
    res.plan.meta.update({
        "scale": {"sx": res.scale.sx, "sy": res.scale.sy, "source": res.scale.source,
                  "confidence": res.scale.confidence, "notes": res.scale.notes},
        "style": res.walls.style, "skew_deg": res.page.skew_deg,
    })
    return rep


def _printed(res: Result) -> list[printed.Printed]:
    """The dimensions printed on and around the traced plan. Reading them takes seconds, so they are kept with the page."""
    k, xs = res.scale.mean, [res.to_px(*p) for w in res.plan.walls for p in (w.a, w.b)]
    if not xs or res.scale.confidence < 0.5:
        return []
    (x0, y0), (x1, y1) = np.min(xs, axis=0), np.max(xs, axis=0)
    room = 0.3 * max(x1 - x0, y1 - y0)
    key = (round(k, 2), *(round(v / 50) for v in (x0, y0, x1, y1)))
    if key not in res.page.printed:
        res.page.printed[key] = printed.find(res.page.gray, k, (x0 - room, y0 - room, x1 + room, y1 + room))
    return res.page.printed[key]


def build_datum_model(res: Result, filename: str = "", extract_chains: bool = True) -> DatumModel:
    """Lift `res.plan` into a face-clustered `DatumModel`, bind witness dimension chains, and solve."""
    H, W = res.page.gray.shape
    tr = PageTransform(
        sx=res.scale.sx, sy=res.scale.sy, page_height_px=H, page_width_px=W,
        rotation_deg=res.page.rotation_deg, scale_source=res.scale.source,
        scale_locked=(res.scale.source == "user" or "known sheet size" in res.scale.source),
    )
    areas: list[tuple[tuple[float, float], float]] = []
    for wd in res.words:
        cleaned = re.sub(r"(?:m2|m²|[^\d.,])+$", "", wd.text.strip(), flags=re.I)
        m = _ROOM_AREA_RE.match(cleaned)
        if m:
            v = float(m.group(1).replace(",", "."))
            if 1.0 <= v <= 250.0:
                areas.append((res.to_mm(*wd.center), v))
    dm = lift_from_plan(res.plan, tr, source_filename=filename, written_areas=areas)
    if extract_chains:
        places = printed.bind(dm, _printed(res))
        _drop_conflicts(dm, None)
        cands = extract_dim_chain_candidates(res.page, res.words, dm, dim_lines=res.scale.dim_lines)
        if places:  # what was found there by its place and length is surer than these
            parts = [replace(c, stops=[a, b], values_mm=[v], raw_texts=[t], is_overall=False) for c in cands
                     for a, b, v, t in zip(c.stops, c.stops[1:], c.values_mm, c.raw_texts)]
            cands = [c for c in parts if not printed.repeats(dm, c.orientation, [s.coord_mm for s in c.stops], c.values_mm[0], 90.0)]
        promote_candidates(dm, cands)
        solve_datum(dm)
        dimensions.place(dm, places)
    elif res.datum is not None:
        lost = carry_over(res.datum, dm)
        if lost:
            res.warnings.append(f"Dimensions {', '.join(lost)} were removed because a wall they measured to is gone.")
    solve_datum(dm)
    res.datum = dm
    return dm


def result_from_datum(dm: DatumModel, gray: np.ndarray | None = None) -> Result:
    """A Result around a finished parametric plan: one read by AI, or one saved earlier.

    gray is the picture the plan was read from; without it the plan is shown on white paper.
    """
    tr = dm.transform
    if gray is None:
        gray = np.full((max(1, round(tr.page_height_px)), max(1, round(tr.page_width_px))), 255, np.uint8)
    H, W = gray.shape
    ink = binarize(gray) if gray.min() < 250 else np.zeros_like(gray)
    pen = pen_width(ink) if ink.any() else 2.0
    thickest = max((t.thickness_mm for t in dm.thickness_classes.values()), default=300.0) / max(tr.mean_scale, 1e-6)
    names = []  # room names survive wall edits through the same path as names found by the AI step
    for r in dm.rooms.values():
        if r.label_mm is not None:
            x, y = tr.to_px(*r.label_mm)
            names.append({"name": r.name, "x": x / W, "y": y / H})
    notes = [str(p) for p in dm.meta.get("problems", [])]
    res = Result(Plan(), Page(gray=gray, ink=ink, dpi=None, paper_mm=None, source="plan"),
                 Scale(tr.sx, tr.sy, tr.scale_source, 0.3 if tr.scale_source.startswith(("typical", "room areas that"))
                       or not tr.scale_source else 0.9),
                 [], WallResult([], ink, np.zeros_like(gray), pen, thickest, "parametric plan", np.zeros_like(gray)), [],
                 ai={"rooms": names}, warnings=notes, datum=dm, direct=True)
    if not any(c.construction for c in dm.constraints.values()):  # saved before plans were fully constrained
        constrain(dm)
    sync_from_datum(res)
    return res


def carry_over(old: DatumModel, new: DatumModel) -> list[str]:
    """Move constraints, zone dividers and printed areas from a plan to its re-lifted copy after a wall edit.

    Wall and axis ids change when a plan is lifted again, so each dimension is tied to the faces now at the
    same places. Returns the ids of the constraints whose faces are gone.
    """
    lost, bare = [], {}
    walled = {w.axis_id for w in old.walls.values()}
    for cid, c in old.constraints.items():
        stops = []
        for st in c.stops:
            if st.kind == "axis" and st.target_id not in old.axes or st.kind == "wall_face" and st.target_id not in old.walls:
                break
            at = _eval_faceref(old, st)
            if st.kind == "axis" and st.target_id not in walled:  # it only carries the end of a printed dimension
                x = old.axes[st.target_id]
                if x.id not in bare:
                    bare[x.id] = new.next_id("X" if x.orientation == "v" else "Y")
                    new.axes[bare[x.id]] = replace(x, id=bare[x.id], pinned=False)
                stops.append(FaceRef("axis", bare[x.id]))
                continue
            ref, _ = _snap_coord_to_model(new, c.orientation, at, 30.0)
            if ref is None:
                break
            stops.append(ref)
        if c.orientation in ("v", "h") and len(stops) == len(c.stops) and stops:
            nid = cid if cid not in new.constraints else new.next_id("C")
            new.constraints[nid] = replace(c, id=nid, stops=stops)
            if cid in old.dim_views:
                new.dim_views[nid] = old.dim_views[cid]
        else:
            lost.append(cid)
    new.dividers.update({k: v for k, v in old.dividers.items() if k not in new.dividers})
    for r in new.rooms.values():
        shape = Polygon(r.polygon_mm) if len(r.polygon_mm) > 2 else None
        inside = [o for o in old.rooms.values() if shape is not None and o.label_mm is not None
                  and shape.contains(Point(o.label_mm))]
        if len(inside) == 1 and r.written_area_m2 is None:
            r.written_area_m2 = inside[0].written_area_m2
    new.dim_views.update({k: v for k, v in old.dim_views.items() if k not in old.constraints})
    new.dim_style = old.dim_style
    new.meta.setdefault("problems", old.meta.get("problems", []))
    new._seq = max(new._seq, old._seq)
    return lost


def _follow_dimensions(res: Result) -> None:
    """Draw and export a traced plan where its printed dimensions put it, not a few mm off as traced.

    Without printed dimensions that hold there is nothing to follow, and the traced plan stays as it is.
    """
    if any(c.priority == "hard" for c in res.datum.constraints.values()):
        sync_from_datum(res)


def sync_from_datum(res: Result) -> None:
    """Re-solve `res.datum` via the lexicographic linear solver and recompile `res.plan` + `res.scene`."""
    if res.datum is None:
        return
    solve_datum(res.datum)
    # Until walls are edited, the traced outline closes rooms whose walls have gaps.
    fp = footprint_mm(res) if res.scene is not None and not res.scene.edited else None
    res.plan = res.datum.compile_to_plan(fallback_footprint=fp)
    res.scale = Scale(
        res.datum.transform.sx, res.datum.transform.sy,
        res.scale.source, res.scale.confidence,
        list(res.scale.notes), res.scale.dim_lines,
    )
    res.plan.meta.update({
        "scale": {"sx": res.scale.sx, "sy": res.scale.sy, "source": res.scale.source,
                  "confidence": res.scale.confidence, "notes": res.scale.notes},
        "style": res.walls.style, "skew_deg": res.page.skew_deg,
    })
    res.scene = as_scene(res.datum) if res.direct else Scene.from_result(res)
    if not res.direct:
        res.scene.take_ids(res.plan)
    res.scene.edited = True
    if res.plan.walls:
        H, W = res.page.gray.shape
        union = unary_union(wall_polygons(res.plan.walls)).buffer(5.0, join_style="mitre")
        filled = unary_union([Polygon(p.exterior) for p in iter_polygons(union)])
        if not filled.is_empty:
            new_fp = np.zeros((H, W), np.uint8)
            for poly in iter_polygons(filled):
                pts = np.round([res.to_px(x, y) for x, y in poly.exterior.coords]).astype(np.int32)
                cv2.fillPoly(new_fp, [pts], 255)
            res.walls.footprint = new_fp


_EXT_MODULE_RE = re.compile(r"^(\d{1,2})\s*/\s*(\d{1,2})(?:[A-Z]|-\d)?$", re.I)
_NON_WINDOW_TAGS = {"FM", "ELC", "EL.C", "EL.C.", "VM", "VP"}


def _refine_openings_with_ocr(walls_px: list[WallPx], words: list[Word], scale: Scale) -> None:
    """Cross-check detected exterior openings against nearby Swedish module labels (e.g. 30/21, 10/21, FM)."""
    if not words:
        return
    s = max(scale.mean, 1e-6)
    max_dist_px = max(30.0, 900.0 / s)
    for wp in walls_px:
        b = wp.band
        if not b.exterior or not wp.openings:
            continue
        kept = []
        for o in wp.openings:
            cmid = 0.5 * (o.c0 + o.c1)
            ox, oy = (cmid, b.mid) if b.horizontal else (b.mid, cmid)
            best_tag = None
            best_d = max_dist_px + 0.5 * b.t
            for wd in words:
                txt = wd.text.strip().upper()
                d = float(np.hypot(wd.center[0] - ox, wd.center[1] - oy))
                if d > best_d:
                    continue
                if txt in _NON_WINDOW_TAGS:
                    best_d, best_tag = d, ("ignore", 0, 0)
                    continue
                m = _EXT_MODULE_RE.match(txt)
                if m:
                    w_m, h_m = int(m.group(1)), int(m.group(2))
                    if 20 <= h_m <= 25:
                        if 22 <= w_m <= 50:
                            best_d, best_tag = d, ("garage_door", w_m, h_m)
                        elif 8 <= w_m <= 18:
                            best_d, best_tag = d, ("door", w_m, h_m)
            if best_tag is not None:
                kind_hint = best_tag[0]
                if kind_hint == "ignore" and o.kind == "window":
                    continue  # drop false window over FM / ELC utility cabinet
                if kind_hint == "garage_door" and o.kind in ("window", "opening"):
                    o.kind = "garage_door"
                elif kind_hint == "door" and o.kind == "window":
                    o.kind = "door"
                    o.side = b.outer or 1
            kept.append(o)
        wp.openings = kept


def analyze_prepared(prep: Prepared, opts: Options) -> Result:
    page, words, ai_data, ai_error = prep.page, prep.words, prep.ai, prep.ai_error
    p = opts.params
    t = dict(prep.timings)
    t0 = time.perf_counter()
    pen = pen_width(page.ink)
    clean = remove_text(page.ink, words, pen)
    scale0 = initial_scale(page, words, clean, opts.user_scale)  # scale notes may sit outside the region
    max_wall_px = p.max_wall_mm / scale0.mean if scale0 else None
    door_px = p.bridge_mm / scale0.mean if scale0 else None
    max_door_px = p.max_door_mm / scale0.mean if scale0 else None
    H, W = page.gray.shape
    room_points = [w.center for w in words if room_spelling(w.text)]
    room_points += [(r["x"] * W, r["y"] * H) for r in (ai_data or {}).get("rooms", [])]
    room_points = [q for q in room_points if _in_region(p.region, *q)]

    def erase(img, pw):
        return _erase_dim_lines(img, scale0, pw) if p.erase_dimension_lines else img

    def keep_walls(wr):
        if scale0:
            if p.min_wall_mm:
                wr.bands = [b for b in wr.bands if b.t * scale0.mean >= p.min_wall_mm]
            if p.max_wall_mm:
                wr.bands = [b for b in wr.bands if b.t * scale0.mean <= p.max_wall_mm * 1.05]
        return wr

    rink, rgray, rclean = _region_only(page.ink, p.region), _region_only(page.gray, p.region, 255), _region_only(clean, p.region)

    # Fast, exact direct vector-PDF path: extract floating-point walls (any angle!), Bezier door
    # arcs, and window glass lines directly into a parametric Scene without rasterizing.
    if page.vector_paths and scale0 is not None and p.wall_source != "raster":
        explicit_pens = set(p.wall_pens) if p.wall_pens else None
        vres = extract_vector_pdf(
            page, scale0, words, room_points=room_points, wall_pens=explicit_pens,
            region=p.region, min_wall_mm=max(55.0, p.min_wall_mm),
            max_wall_mm=p.max_wall_mm, bridge_mm=p.bridge_mm, max_door_mm=p.max_door_mm,
        )
        if vres is not None and vres.walls:
            t["walls"] = time.perf_counter() - t0
            outlines = outlines_px(vres.footprint_mask)
            # Never perturb an exact user scale or exact vector-PDF sheet scale with raster outline boxes.
            exact_scale = scale0.source == "user" or "known sheet size" in scale0.source
            scale = scale0 if exact_scale else refine_with_outline(scale0, words, outlines)
            scene = vector_result_to_scene(vres, scale, page, p.snap_to_standards, words=words)
            wr_vec = WallResult(
                bands=[], clean=rclean, mask=vres.footprint_mask, pen=2.0,
                t_max=max(w.thickness_px for w in vres.walls),
                style=vres.note, footprint=vres.footprint_mask,
            )
            res = Result(Plan(), page, scale, words, wr_vec, [], ai_data, ai_error, t, [],
                         vres.wall_pens, p, scene=scene)
            # Attach OCR texts (excluding room words handled by scene.to_plan).
            add_texts(res.plan, res)
            scene.texts = list(res.plan.texts)
            sync_from_scene(res, run_solver=True)
            build_datum_model(res, extract_chains=True)
            _follow_dimensions(res)
            return res

    wr = keep_walls(extract_walls(rink, rgray, words, pen, max_wall_px, erase(rclean, pen), door_px, room_points, p.cues))
    walls_px = find_openings(wr.bands, rclean, wr.mask, pen, wr.t_max, max_door_px=max_door_px, gray=rgray)

    vector_note = None
    vectors = [(w, pts) for w, pts in page.vectors if _in_region(p.region, *pts.mean(axis=0))]
    pens: set[float] = set()
    if vectors and p.wall_source != "raster":
        pens = set(p.wall_pens) if p.wall_pens else (wall_pens(vectors, wr.bands, page.gray.shape) if wr.bands else set())
    if pens:
        # Vector PDF: redo walls and openings on only the pen(s) the walls are drawn with, which
        # leaves out symbols, cabling, furniture and hatching exactly.
        vink = render_vectors(vectors, pens, page.gray.shape)
        vclean = remove_text(vink, words, 2.0)
        wr2 = keep_walls(extract_walls(vink, 255 - vclean, words, 2.0, max_wall_px, erase(vclean, 2.0), door_px,
                                       room_points, p.cues))
        if wr2.bands or p.wall_source == "vector":
            wr = wr2
            vall = remove_text(render_vectors(vectors, {w for w, _ in vectors}, page.gray.shape), words, 2.0)
            walls_px = find_openings(wr.bands, vclean, wr.mask, 2.0, wr.t_max, window_img=vall, max_door_px=max_door_px)
            vector_note = f"vector PDF: walls read from the {', '.join(f'{q:g} pt' for q in sorted(pens))} pen lines"
    t["walls"] = time.perf_counter() - t0

    outlines = outlines_px(wr.footprint)
    warnings = []
    if scale0 is not None:
        scale = scale0 if scale0.source == "user" else refine_with_outline(scale0, words, outlines)
    else:
        scale = (_ai_scale(ai_data, page, outlines) if ai_data else None)
        if scale is None:
            ext_t = [b.t for b in wr.bands if b.exterior]
            door_px = [o.c1 - o.c0 for wp in walls_px for o in wp.openings if o.kind == "door"]
            scale = prior_scale(float(np.median(ext_t)) if ext_t else None, door_px, [])
        if scale is None:
            scale = Scale(10.0, 10.0, "unknown", 0.0, ["no scale clue found; assumed 10 mm/px"])
        warnings.append("No written dimensions or scale note were found: the scale is an estimate. "
                        "Use calibration (two points + a known distance) for an exact result.")

    res = Result(Plan(), page, scale, words, wr, walls_px, ai_data, ai_error, t, warnings,
                 pens if vector_note else set(), p)
    # Strictly enforce max_wall_mm / min_wall_mm once scale is known (even on dimensionless plans),
    # and cross-check exterior openings against nearby OCR module labels (30/21, 10/21, FM).
    def _filter_walls_px(wlist: list[WallPx], sc: Scale) -> list[WallPx]:
        out = wlist
        if p.max_wall_mm:
            out = [wp for wp in out if wp.band.t * sc.mean <= p.max_wall_mm * 1.08]
        if p.min_wall_mm:
            out = [wp for wp in out if wp.band.t * sc.mean >= p.min_wall_mm]
        return out

    walls_px = _filter_walls_px(walls_px, scale)
    _refine_openings_with_ocr(walls_px, words, scale)
    res.walls_px = walls_px
    ws = walls_to_mm(walls_px, scale, page.gray.shape[0], p.snap_to_standards)
    plan = build_plan(ws)
    res.plan = plan
    add_rooms(plan, res)
    if scale.confidence < 0.5 and opts.user_scale is None:
        area_scale = _scale_from_room_areas(res)
        if area_scale is not None:
            scale = area_scale
            res.scale = scale
            walls_px = _filter_walls_px(walls_px, scale)
            _refine_openings_with_ocr(walls_px, words, scale)
            res.walls_px = walls_px
            ws = walls_to_mm(walls_px, scale, page.gray.shape[0], p.snap_to_standards)
            plan = build_plan(ws)
            res.plan = plan
            add_rooms(plan, res)
            warnings[:] = [w for w in warnings if "No written dimensions" not in w]
    add_texts(plan, res)
    add_other_lines(plan, res)
    add_dimensions(plan)
    if vector_note:
        wr.style = vector_note
    plan.meta.update({"scale": {"sx": scale.sx, "sy": scale.sy, "source": scale.source,
                                "confidence": scale.confidence, "notes": scale.notes},
                      "style": wr.style, "skew_deg": page.skew_deg})
    # Lift into the parametric SceneGraph and run the 2D constraint solver (keeps topology
    # watertight, enforces exact overall dimensions & room areas, and flags contradictions).
    if plan.walls:
        res.scene = Scene.from_result(res)
        sync_from_scene(res, run_solver=True)
        build_datum_model(res, extract_chains=True)
        _follow_dimensions(res)
    if not res.plan.walls:
        warnings.append("No walls were recognised.")
    return res


def convert(image: Path, out_dxf: Path, use_ai: bool = False) -> None:
    """Benchmark entry point (offline by default so runs are reproducible and free)."""
    res = analyze(Path(image).read_bytes(), Path(image).name, Options(use_ai=use_ai))
    plan_to_dxf(res.plan, out_dxf)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--no-ai", action="store_true")
    ap.add_argument("--scale", type=float)
    ap.add_argument("--dpi", type=float)
    args = ap.parse_args()
    if args.input.suffix.lower() == ".json":
        dm = DatumModel.load(args.input)
        report = solve_datum(dm)
        plan = dm.compile_to_plan()
        write_plan(plan, args.output)
        print(f"{len(plan.walls)} walls, {len(plan.openings)} openings, {len(plan.rooms)} rooms")
        for c in report.conflicts:
            print(" - conflict:", c.message)
        return
    user = {"scale": args.scale, "dpi": args.dpi} if args.scale and args.dpi else None
    res = analyze(args.input.read_bytes(), args.input.name, Options(use_ai=not args.no_ai, user_scale=user))
    write_plan(res.plan, args.output)
    print(f"{len(res.plan.walls)} walls, {len(res.plan.openings)} openings, {len(res.plan.rooms)} rooms; "
          f"scale {res.scale.sx:.3f}/{res.scale.sy:.3f} mm/px from {res.scale.source}")
    for n in res.scale.notes + res.warnings:
        print(" -", n)
    if res.ai_error:
        print(" - AI step failed:", res.ai_error)


if __name__ == "__main__":
    main()
