"""An Opus agent that runs the conversion pipeline as tools, looks at the result over the drawing,
and tunes or corrects it until it is good enough.

    python -m scan2cad.cad.agent drawing.pdf out.dxf [--max-turns 25]

The agent never sees anything but what the tools return: views of the drawing (with a pixel grid
so it can point at things), the reconstruction drawn over it, the recognised text, the vector
pens of a PDF, and automatic checks (room areas against the areas written in the rooms, merged
rooms, rooms without doors, outline against written dimensions).
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import re
import time
from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from scan2cad.cad import ai, constrain, dimensions, plan_edit
from scan2cad.cad.convert import (Options, Params, Prepared, Result, add_dimensions, add_rooms, analyze_prepared,
                              build_datum_model, merge_words, prepare, r5, sync_from_datum, sync_from_scene)
from scan2cad.cad.datum import DatumConstraint, DatumModel, FaceRef, Provenance, ZoneDivider, parse_length_mm
from scan2cad.cad.datum_solver import solve_datum
from scan2cad.cad.dim_chains import _snap_coord_to_model
from scan2cad.cad.dxf import (door_frames, door_symbol, garage_door_symbol, iter_polygons, plan_to_dxf,
                          sliding_door_symbol, window_symbol)
from scan2cad.cad.feedback import FeedbackLog, action_region, build_report, pad, write_run_report
from scan2cad.cad.ocr import parse_mm, read_text
from scan2cad.cad.plan import Opening, Wall, wall_solids
from scan2cad.cad.raster import Page, render_region, render_vectors
from scan2cad.cad.residual import compute_residual, render_residual_image
from scan2cad.cad.scene import FIXTURE_KINDS, CollinearConstraint, ScalePrior, Scene
from scan2cad.cad.solver import snap_segment_to_ink
from scan2cad.cad.walls import remove_text

MODEL = ai.MODEL  # claude-opus-5-5
VIEW_MAX = 1400  # px, long side of images sent to the model
MAX_TURNS = 25

# --- rendering views ------------------------------------------------------------------------------

COLORS = {"wall_ext": (200, 110, 0), "wall_int": (40, 150, 40), "door": (0, 110, 240), "window": (200, 0, 200),
          "room": (190, 60, 20), "fixture": (140, 80, 170)}


def _grid(img: np.ndarray, x0: float, y0: float, k: float) -> None:
    """Pixel-coordinate grid with labels, so the model can name positions in page pixels."""
    h, w = img.shape[:2]
    span = max(w, h) / k
    step = next(s for s in (25, 50, 100, 200, 250, 500, 1000, 2000) if span / s <= 12)
    for v in range(int(math.ceil(x0 / step) * step), int(x0 + w / k) + 1, step):
        x = int((v - x0) * k)
        cv2.line(img, (x, 0), (x, h), (210, 210, 210), 1)
        cv2.putText(img, str(v), (x + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 120, 120), 1)
    for v in range(int(math.ceil(y0 / step) * step), int(y0 + h / k) + 1, step):
        y = int((v - y0) * k)
        cv2.line(img, (0, y), (w, y), (210, 210, 210), 1)
        cv2.putText(img, str(v), (2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 120, 120), 1)


def _crop_box(shape, region) -> tuple[int, int, int, int]:
    H, W = shape
    if not region:
        return 0, 0, W, H
    x0, y0, x1, y1 = (int(round(v)) for v in region)
    x0, x1 = sorted((max(0, min(W, x0)), max(0, min(W, x1))))
    y0, y1 = sorted((max(0, min(H, y0)), max(0, min(H, y1))))
    if x1 - x0 < 10 or y1 - y0 < 10:
        return 0, 0, W, H
    return x0, y0, x1, y1


MAX_ZOOM = 8.0  # output px per page px when zoomed into a small region


def render_view(res: Result | None, gray: np.ndarray, region=None, overlay: bool = True,
                layers: set[str] | None = None, base: np.ndarray | None = None,
                page: Page | None = None) -> tuple[bytes, str]:
    """A view of the page (or a region of it) with a page-px grid, optionally with the plan drawn on.
    Small regions are enlarged to fill the view: vector PDFs are re-rendered from the PDF at that
    resolution (real detail); scans are enlarged (no detail beyond the scan)."""
    x0, y0, x1, y1 = _crop_box(gray.shape, region)
    k = min(MAX_ZOOM, VIEW_MAX / max(x1 - x0, y1 - y0))
    detail = ""
    img = None
    if k > 1.05 and base is None and page is not None:
        img = render_region(page, (x0, y0, x1, y1), k)
        if img is not None:
            detail = f"; re-rendered from the PDF vectors at {k:.1f}x (real detail)"
    if img is None:
        crop = (gray if base is None else base)[y0:y1, x0:x1]
        interp = cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC
        img = cv2.resize(crop, (int(round(crop.shape[1] * k)), int(round(crop.shape[0] * k))), interpolation=interp)
        if k > 1.05:
            detail = f"; enlarged {k:.1f}x from the scan (no detail beyond the scan's resolution)"
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if overlay and res is not None:
        img = (img.astype(np.float32) * 0.55 + 115).astype(np.uint8)  # fade the drawing under the overlay
        draw_plan(img, res, x0, y0, k, layers)
    _grid(img, x0, y0, k)
    ok, png = cv2.imencode(".png", img)
    caption = f"view of page px x {x0}..{x1}, y {y0}..{y1} (scale {k:.3f} image px per page px{detail})"
    return png.tobytes(), caption


def render_axes_view(res: Result, gray: np.ndarray, region=None, page: Page | None = None) -> tuple[bytes, str]:
    """Render named datum axes (X0..Xn, Y0..Ym) color-coded by DOF status over the drawing."""
    if res.datum is None:
        build_datum_model(res, extract_chains=False)
    dm = res.datum
    assert dm is not None
    sc = dm.solve_cache or solve_datum(dm)
    x0, y0, x1, y1 = _crop_box(gray.shape, region)
    k = min(MAX_ZOOM, VIEW_MAX / max(x1 - x0, y1 - y0))
    crop = gray[y0:y1, x0:x1]
    interp = cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC
    img = cv2.resize(crop, (int(round(crop.shape[1] * k)), int(round(crop.shape[0] * k))), interpolation=interp)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    img = (img.astype(np.float32) * 0.55 + 115).astype(np.uint8)
    draw_plan(img, res, x0, y0, k, {"wall_ext", "wall_int"})
    h_img, w_img = img.shape[:2]
    col_map = {"pinned": (40, 155, 40), "constrained": (40, 155, 40), "image_anchored": (20, 145, 225), "conflict": (35, 35, 230)}
    for aid, ax in dm.axes.items():
        st = sc.axis_status.get(aid, "image_anchored")
        col = col_map.get(st, (20, 145, 225))
        if ax.orientation == "v":
            px_x = dm.transform.to_px(ax.pos_mm, 0.0)[0]
            ix = int(round((px_x - x0) * k))
            if 0 <= ix < w_img:
                cv2.line(img, (ix, 0), (ix, h_img), col, 1, cv2.LINE_AA)
                cv2.putText(img, aid, (ix + 2, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 3)
                cv2.putText(img, aid, (ix + 2, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
        elif ax.orientation == "h":
            px_y = dm.transform.to_px(0.0, ax.pos_mm)[1]
            iy = int(round((px_y - y0) * k))
            if 0 <= iy < h_img:
                cv2.line(img, (0, iy), (w_img, iy), col, 1, cv2.LINE_AA)
                cv2.putText(img, aid, (14, max(16, iy - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 3)
                cv2.putText(img, aid, (14, max(16, iy - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    _grid(img, x0, y0, k)
    ok, png = cv2.imencode(".png", img)
    caption = (f"datum axes view (green=pinned/constrained, amber=image-anchored, red=conflict; "
               f"rank {sc.rank_hard}/{sc.total_vars}, remaining DOF={sc.remaining_dof}, {sc.solve_ms:.2f} ms)")
    return png.tobytes(), caption


def draw_plan(img: np.ndarray, res: Result, x0: float, y0: float, k: float, layers: set[str] | None = None) -> None:
    plan = res.plan
    on = layers or {"wall_ext", "wall_int", "door", "window", "room", "fixture"}

    def P(p):
        x, y = res.to_px(*p)
        return int(round((x - x0) * k)), int(round((y - y0) * k))

    cuts = unary_union([o.cut(plan.wall(o.wall)) for o in plan.openings]) if plan.openings else None
    ext_solid, inner_solid = wall_solids(plan.walls)
    for solid, key in ((ext_solid, "wall_ext"), (inner_solid, "wall_int")):
        if key not in on:
            continue
        if cuts is not None:
            solid = solid.difference(cuts)
        layer = img.copy()
        for poly in iter_polygons(solid):
            cv2.fillPoly(layer, [np.array([P(c) for c in poly.exterior.coords])], COLORS[key])
            for h in poly.interiors:
                cv2.fillPoly(layer, [np.array([P(c) for c in h.coords])], (255, 255, 255))
        cv2.addWeighted(layer, 0.6, img, 0.4, 0, img)
    for o in plan.openings:
        w = plan.wall(o.wall)
        if o.kind == "door" and "door" in on:
            for frame in door_frames(w, o):
                cv2.polylines(img, [np.array([P(pt) for pt in frame], dtype=np.int32)], True, COLORS["door"], 1)
            h, l, c = door_symbol(w, o)
            leaf_r_px = max(1, int(round(math.dist(h, l) / res.scale.mean * k)))
            cv2.line(img, P(h), P(l), COLORS["door"], 2)
            a0 = math.degrees(math.atan2(P(l)[1] - P(h)[1], P(l)[0] - P(h)[0]))
            a1 = math.degrees(math.atan2(P(c)[1] - P(h)[1], P(c)[0] - P(h)[0]))
            if (a1 - a0) % 360 > 180:  # always the quarter arc, never the long way round
                a0, a1 = a1, a0
            cv2.ellipse(img, P(h), (leaf_r_px, leaf_r_px), 0, a0, a0 + (a1 - a0) % 360, COLORS["door"], 1)
        elif o.kind == "window" and "window" in on:
            for p, q in window_symbol(w, o):
                cv2.line(img, P(p), P(q), COLORS["window"], 2)
        elif o.kind == "sliding_door" and "door" in on:
            for p, q in sliding_door_symbol(w, o):
                cv2.line(img, P(p), P(q), COLORS["door"], 2)
        elif o.kind == "garage_door" and "door" in on:
            for p, q in garage_door_symbol(w, o):
                cv2.line(img, P(p), P(q), COLORS["door"], 2)
    if "ids" in on:
        for w in plan.walls:
            cx, cy = P(((w.a[0] + w.b[0]) / 2, (w.a[1] + w.b[1]) / 2))
            cv2.putText(img, w.id, (cx + 3, cy - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 3)
            cv2.putText(img, w.id, (cx + 3, cy - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        for o in plan.openings:
            cx, cy = P(o.center(plan.wall(o.wall)))
            cv2.putText(img, o.id, (cx + 3, cy + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 3)
            cv2.putText(img, o.id, (cx + 3, cy + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLORS["door"], 1)
    if "fixture" in on and res.scene is not None and res.scene.fixtures:
        flayer = img.copy()
        for fx in res.scene.fixtures.values():
            poly = fx.outline_polygon()
            pts = np.array([P(c) for c in poly.exterior.coords], dtype=np.int32)
            cv2.fillPoly(flayer, [pts], COLORS["fixture"])
        cv2.addWeighted(flayer, 0.25, img, 0.75, 0, img)
        for fx in res.scene.fixtures.values():
            for pl in fx.polylines():
                pts = np.array([P(c) for c in pl], dtype=np.int32)
                cv2.polylines(img, [pts], False, COLORS["fixture"], 1)
            c = fx.outline_polygon().representative_point()
            cx, cy = P((c.x, c.y))
            tag = fx.id if "ids" in on else (fx.label or fx.id)
            if "ids" in on and fx.label:
                tag = f"{fx.id} {fx.label}"
            tag = _ascii(tag)
            cv2.putText(img, tag, (cx - 3 * len(tag), cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 2)
            cv2.putText(img, tag, (cx - 3 * len(tag), cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, COLORS["fixture"], 1)
    if "room" in on:
        for i, r in enumerate(plan.rooms):
            pts = np.array([P(c) for c in r.polygon])
            cv2.polylines(img, [pts], True, COLORS["room"], 1)
            c = Polygon(r.polygon).representative_point()
            cx, cy = P((c.x, c.y))
            label = f"R{i} {_ascii(r.name)} {Polygon(r.polygon).area / 1e6:.1f}"
            cv2.putText(img, label, (cx - 4 * len(label), cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 3)
            cv2.putText(img, label, (cx - 4 * len(label), cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS["room"], 1)


def _ascii(s: str) -> str:
    return s.translate(str.maketrans("ÅÄÖåäöÉé", "AAOaaoEe"))


# --- checks ---------------------------------------------------------------------------------------

_AREA = re.compile(r"^\d{1,3}[.,]\d{1,2}$")


def checks(res: Result) -> dict:
    """Automatic sanity checks the agent uses to judge a result (no ground truth needed)."""
    plan = res.plan
    out: dict = {"scale": {"mm_per_px": [round(res.scale.sx, 4), round(res.scale.sy, 4)],
                           "source": res.scale.source, "confidence": res.scale.confidence},
                 "walls": {"exterior": sum(w.exterior for w in plan.walls),
                           "interior": sum(not w.exterior for w in plan.walls)},
                 "openings": {k: sum(o.kind == k for o in plan.openings) for k in ("door", "window", "opening")},
                 "rooms": [], "problems": []}
    areas = []
    records = [r for r in res.datum.rooms.values() if r.label_mm is not None] if res.direct else []
    areas += [(Point(r.label_mm), r.written_area_m2) for r in records if r.written_area_m2]  # as the AI read them
    for w in [] if res.direct else res.words:  # areas written in the rooms, e.g. "16.0" (OCR may glue a symbol on: "16.0@")
        t = re.sub(r"(m2|m²|[^\d.,])+$", "", w.text.strip())
        if _AREA.match(t):
            areas.append((Point(*res.to_mm(*w.center)), float(t.replace(",", "."))))
    door_pts = []
    for o in plan.openings:
        if o.kind in ("door", "opening"):
            c = o.center(plan.wall(o.wall))
            door_pts.append(Point(c))
    dividers = [LineString([d.a_mm, d.b_mm]) for d in res.datum.dividers.values()] if res.direct else []
    for i, r in enumerate(plan.rooms):
        poly = Polygon(r.polygon)
        written = [a for p, a in areas if poly.contains(p)]
        names = ([c.name for c in records if poly.contains(Point(c.label_mm))] if res.direct
                 else [n for n in r.name.split(" ") if n.isalpha() and len(n) > 2])
        has_door = (any(poly.exterior.distance(p) < 400 for p in door_pts)
                    or any(poly.exterior.distance(d.centroid) < 400 for d in dividers))  # open to the next room
        room = {"id": f"R{i}", "name": r.name, "area_m2": round(poly.area / 1e6, 1),
                "written_area_m2": written or None, "has_door": has_door}
        out["rooms"].append(room)
        open_plan_match = len(written) > 1 and abs(poly.area / 1e6 - sum(written)) <= max(0.8, 0.06 * sum(written))
        if (len(written) > 1 or len(names if res.direct else set(names)) > 1) and (res.direct or not open_plan_match):
            out["problems"].append(f"{room['id']} '{r.name}' looks like several rooms merged "
                                   f"(names {names}, written areas {written}): a wall between them is missing"
                                   + (", or a divider if they are open to each other" if res.direct else ""))
        elif len(written) == 1 and abs(poly.area / 1e6 - written[0]) > max(0.6, 0.08 * written[0]):
            out["problems"].append(f"{room['id']} '{r.name}' is {poly.area / 1e6:.1f} m² but the drawing says "
                                   f"{written[0]} m²")
        if not has_door:
            out["problems"].append(f"{room['id']} '{r.name}' has no door or opening")
        if r.name == "RUM":
            explicit_rum = any(
                w.text.strip().upper().rstrip(".:") == "RUM" and poly.contains(Point(*res.to_mm(*w.center)))
                for w in res.words
            ) or any(
                nm == "RUM" and poly.contains(Point(pt))
                for pt, nm in res.plan.meta.get("room_names", [])
            )
            if res.direct or not explicit_rum:
                out["problems"].append(f"{room['id']} has no name (no room label found inside it)")
    used = {i for i, w in enumerate(res.words) for r in plan.rooms
            if Polygon(r.polygon).contains(Point(*res.to_mm(*w.center)))}
    stray = [w.text for i, w in enumerate(res.words) if not res.direct and i not in used and _is_room_word(w.text)
             and (res.params.region is None or _inside(res.params.region, w.center))]
    stray += [c.name for c in records if not any(Polygon(r.polygon).contains(Point(c.label_mm)) for r in plan.rooms)]
    if stray:
        out["problems"].append(f"room labels outside every recognised room (rooms not closed?): {stray[:10]}")
    ext = [w for w in plan.walls if w.exterior]
    if ext:
        x0, y0, x1, y1 = unary_union([w.polygon() for w in ext]).bounds
        out["outline_mm"] = [round(x1 - x0), round(y1 - y0)]
    nums = sorted({v for w in res.words if (v := parse_mm(w.text)) and v >= 1000}
                  | {v for c in (res.datum.constraints.values() if res.direct else ()) for v in c.values_mm if v >= 1000 and not c.construction})
    if nums:
        out["written_dimensions_mm"] = nums[-12:]
    if res.solve_report is not None:
        sr = res.solve_report.to_dict()
        out["solver"] = {"converged": sr["converged"], "max_node_shift_mm": sr["max_node_shift_mm"],
                         "contradictions": sr["contradictions"]}
        for c in res.solve_report.contradictions:
            if c.message not in out["problems"]:
                out["problems"].append(f"[solver:{c.kind}] {c.message}")
    if res.scene is not None and res.plan.walls:
        rep = compute_residual(res.scene, res, include_masks=False)
        out["residual"] = rep.to_dict()
        if rep.phantom_walls:
            ids = [pw.wall_id for pw in rep.phantom_walls[:6]]
            out["problems"].append(f"phantom walls over blank paper (low ink support): {ids}")
        if rep.unexplained_segments:
            out["problems"].append(
                f"{len(rep.unexplained_segments)} prominent unexplained linear strokes inside the plan "
                f"(use view_drawing mode='residual' to inspect red unexplained ink)"
            )
    if res.direct:
        sc = res.datum.solve_cache or solve_datum(res.datum)
        out["problems"] += [f"dimensions contradict each other: {c.message}" for c in sc.conflicts]
        out["problems"] += sc.thickness_violations
        off = sorted(((abs(v), cid, v) for cid, v in sc.reference_residuals_mm.items() if cid in res.datum.constraints
                      and abs(v) > 25 + 0.01 * max(res.datum.constraints[cid].values_mm, default=0)), reverse=True)
        out["problems"] += [f"dimension {cid} (only a check) is printed as {res.datum.constraints[cid].values_mm} mm but the plan "
                            f"is {v:+.0f} mm off: a wall is misplaced or the dimension was misread" for _, cid, v in off[:8]]
        out["dimensions"] = {p: sum(c.priority == p and not c.construction for c in res.datum.constraints.values()) for p in ("hard", "soft", "reference")}
    if not plan.walls:
        out["problems"].append("no walls recognised")
    return out


def _inside(region, pt) -> bool:
    return region[0] <= pt[0] <= region[2] and region[1] <= pt[1] <= region[3]


def _is_room_word(text: str) -> bool:
    from scan2cad.cad.convert import room_spelling

    return room_spelling(text) is not None and len(text) >= 3


# --- session and tools ----------------------------------------------------------------------------


@dataclass
class Session:
    prep: Prepared
    params: Params = field(default_factory=Params)
    user_scale: dict | None = None
    result: Result | None = None
    runs: int = 0
    edits: list[dict] = field(default_factory=list)
    issues: list[dict] = field(default_factory=list)
    done: dict | None = None
    feedback: FeedbackLog | None = None  # where issue reports and manual fixes are saved

    @classmethod
    def for_plan(cls, res: Result) -> Session:
        """A session that corrects a finished plan, instead of tracing the drawing. It works on its own copy."""
        res = deepcopy(res)
        if not res.words:  # the AI reader leaves no text positions behind
            res.words = merge_words(res.page.words, read_text(res.page.gray))
            res.walls.clean = remove_text(res.page.ink, res.words, res.walls.pen)
        return cls(Prepared(res.page, res.words, None, None, {}), deepcopy(res.params), result=res)

    @property
    def corrects(self) -> bool:
        return self.result is not None and self.result.direct

    @property
    def tools(self) -> list[dict]:
        return PLAN_TOOLS if self.corrects else TOOLS

    @property
    def system(self) -> str:
        return PLAN_SYSTEM if self.corrects else SYSTEM

    def task(self) -> str:
        """What to tell the model about this drawing, whichever program runs it."""
        page, res = self.prep.page, self.result
        about = (f"Page {page.gray.shape[1]} x {page.gray.shape[0]} px{', vector PDF' if page.vectors else ''}"
                 f"{f', sheet {page.paper_mm[0]:.0f} x {page.paper_mm[1]:.0f} mm' if page.paper_mm else ''}"
                 f"{f', {page.dpi:.0f} dpi' if page.dpi else ''}. {len(self.prep.words)} text items were recognised.")
        if not self.corrects:
            first = f" A first quick reading of the sheet: {json.dumps(self.prep.ai, ensure_ascii=False)}" if self.prep.ai else ""
            return f"Convert this drawing to CAD. {about}{first}"
        region = _plan_region(res)
        where = f" The plan is in region {[round(max(0, v)) for v in region]}; leave other drawings on the sheet alone." if region else ""
        title = res.plan.meta.get("title")
        doubts = "".join(f"\n- {w}" for w in res.warnings)
        return (f"Correct this floor plan{f' ({title})' if title else ''}. {about}{where}\nChecks of the plan as it is now:\n{_summary(res)}"
                + (f"\nDoubts noted when it was read:{doubts}" if doubts else ""))

    def run(self) -> Result:
        opts = Options(use_ai=False, user_scale=self.user_scale, params=self.params)
        self.result = analyze_prepared(self.prep, opts)
        self.runs += 1
        self.edits = []
        return self.result


def _image_block(png: bytes) -> dict:
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                        "data": base64.standard_b64encode(png).decode("ascii")}}


def _summary(res: Result) -> str:
    c = checks(res)
    return json.dumps(c, ensure_ascii=False, separators=(",", ":"))


REGION = {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4,
          "description": "[x0, y0, x1, y1] in page pixels (read them off the grid)"}

TOOLS = [
    {
        "name": "view_drawing",
        "description": "Look at the input drawing (or part of it), optionally with the current reconstruction "
                       "drawn over it, OR in explain-away residual mode (`mode='residual'`) which shows "
                       "green = ink explained by walls/openings/fixtures, red = unexplained drawing ink "
                       "(missed walls/openings/fixtures), blue = phantom walls over blank paper. "
                       "In overlay mode: exterior walls blue, interior green, doors orange, windows magenta, rooms "
                       "outlined with id, name and area in m². Zoom in (small region) to check details.",
        "input_schema": {"type": "object", "properties": {
            "region": REGION,
            "overlay": {"type": "boolean", "description": "Draw the current reconstruction over the drawing"},
            "mode": {"type": "string", "enum": ["drawing", "overlay", "residual", "axes"],
                     "description": "View mode: 'drawing' (raw), 'overlay' (plan on drawing), 'residual' (green/red/blue explain-away diff), or 'axes' (named datum axes X0..Xn, Y0..Ym color-coded by DOF status)"},
            "layers": {"type": "array", "items": {"type": "string", "enum": ["wall_ext", "wall_int", "door", "window", "room", "fixture", "ids"]},
                       "description": "Which layers to draw; 'fixture' draws placed fixtures + labels; 'ids' labels walls, openings and fixtures with their ids"},
        }, "additionalProperties": False},
    },
    {
        "name": "run_conversion",
        "description": "Run the automatic conversion with the given parameters (omitted ones keep their current "
                       "value) and get the automatic checks plus an overview with the result drawn over the "
                       "drawing. Running again discards earlier manual edits, so tune parameters first and "
                       "edit last. Parameters: region = only look for walls in this part of the sheet (use it "
                       "when the sheet has a legend, title block, several plans or detail drawings); "
                       "max_wall_mm = thickest wall to expect (lower it if furniture or counters become walls, "
                       "raise it for thick old walls); min_wall_mm = drop thinner wall pieces; bridge_mm = "
                       "widest gap closed when finding the building outline; max_door_mm = widest door at a "
                       "wall end; wall_source = auto/raster/vector (vector PDFs); wall_pens = the PDF pen widths "
                       "that draw walls (see list_pens); cues = which wall cues to use: solid (thick black "
                       "strokes), tone (grey fill), pairs (two parallel face lines), narrow (narrow enclosed "
                       "spaces between lines); scale_mm_per_px = force a scale (only if the automatic one is "
                       "wrong and you have a measured reason, e.g. a written dimension between two points).",
        "input_schema": {"type": "object", "properties": {
            "region": {"anyOf": [REGION, {"type": "null"}]},
            "max_wall_mm": {"type": "number"}, "min_wall_mm": {"type": "number"},
            "bridge_mm": {"type": "number"}, "max_door_mm": {"type": "number"},
            "wall_source": {"type": "string", "enum": ["auto", "raster", "vector"]},
            "wall_pens": {"anyOf": [{"type": "array", "items": {"type": "number"}}, {"type": "null"}]},
            "cues": {"type": "array", "items": {"type": "string", "enum": ["solid", "tone", "pairs", "narrow"]}},
            "erase_dimension_lines": {"type": "boolean"},
            "snap_to_standards": {"type": "boolean"},
            "scale_mm_per_px": {"anyOf": [{"type": "number"}, {"type": "null"}]},
        }, "additionalProperties": False},
    },
    {
        "name": "read_text",
        "description": "Text recognised on the drawing (OCR and PDF text) with page-pixel positions, optionally "
                       "only inside a region. Use it to find room names, written areas, dimensions and the "
                       "scale note.",
        "input_schema": {"type": "object", "properties": {"region": REGION}, "additionalProperties": False},
    },
    {
        "name": "list_pens",
        "description": "Vector PDFs only: the pen widths used on the sheet with their total line length, and how "
                       "much of each lies on the walls found so far. CAD prints draw walls with their own pen.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "view_pens",
        "description": "Vector PDFs only: draw only the lines of the given pen widths, to see what each pen holds.",
        "input_schema": {"type": "object", "properties": {
            "pens": {"type": "array", "items": {"type": "number"}}, "region": REGION},
            "required": ["pens"], "additionalProperties": False},
    },
    {
        "name": "edit_plan",
        "description": "Edit the parametric scene graph (shared L/T/X wall junctions + 2D constraint solver). "
                       "All pixel coordinates (x, y, x0, y0, target_px, delta_px) are PAGE PIXELS (x right, y DOWN). "
                       "Sizes (thickness_mm, width_mm, length_mm, depth_mm, mm) are millimetres. "
                       "Exterior footprint recomputes automatically from the SceneGraph after edits. Actions: "
                       "add_wall {x0,y0,x1,y1, thickness_mm, exterior, snap_to_ink=true, snap_radius_px=4, orthogonal} "
                       "(preserves orthogonality for H/V inputs; reports both page px and CAD mm); "
                       "modify_wall {id, exterior, thickness_mm, x0,y0,x1,y1} (updates properties/endpoints in place without dropping openings); "
                       "merge_walls {ids} (merges connected collinear wall segments into one wall, preserving openings); "
                       "move_wall {id, target_px OR delta_px (page px: +right/+down) OR delta_mm (CAD Y-up: +right/+UP)} "
                       "(slides T-junctions cleanly along host walls without kinking); "
                       "remove_walls {ids} or {region} (cuts only inside region, auto-merges leftover degree-2 collinear walls, reports deleted openings); "
                       "add_opening {kind door|sliding_door|window|garage_door|opening, x, y, wall_id, width_mm OR module "
                       "(e.g. 'ID-9M', 'YD-10M', '10/15', '30/21', 'SKJUTGLASPARTI-30M'), "
                       "hinge_x, hinge_y (page px on the hinge jamb of a door!), swing_x, swing_y (page px on swing side), "
                       "hinge_at_start, frame_width_mm}; "
                       "modify_opening {id, kind, width_mm OR module, x, y, hinge_x, hinge_y, swing_x, swing_y, hinge_at_start, frame_width_mm} (updates in place); "
                       "remove_openings {ids} or {region}; "
                       "place_fixture {kind wardrobe_row|counter|appliance_row|stair|chimney|sanitary, "
                       "wall_id (pass ONLY to snap flush to a wall; omit for freestanding centered at x,y), "
                       "x, y (center in page px for freestanding, or anchor near wall), side_x, side_y (optional; defaults to side of x,y), "
                       "length_mm, depth_mm, count, label, angle_deg (screen CW degrees: 0=horizontal, 90=vertical)} "
                       "(visible on overlay 'fixture' layer, returns page-px bbox [x0,y0,x1,y1]); "
                       "remove_fixtures {ids} or {region}; "
                       "add_constraint {kind distance|room_area|collinear|flush|scale, wall_a, face_a, wall_b, face_b, face, "
                       "mm, x, y, area_m2, scale_mm_per_px, lock} (face = center|min|max|outer|inner; 'flush' aligns wall_b.<face> flush with wall_a.<face> across thickness steps; runs solver); "
                       "move_axis {id, target_px OR delta_px OR delta_mm} (moves a datum axis & all connected walls/rooms in <1 ms); "
                       "merge_axes {keep_id, drop_id} (collapses duplicate/quantized datum axes); "
                       "split_axis {id, wall_ids} (detaches walls onto a fresh parallel axis); "
                       "add_dim_chain {orientation ('v' for X dims, 'h' for Y dims), stops (list of axis IDs, [wall_id, face], or page-px coords), "
                       "values_mm (numbers or metric/imperial strings), priority ('hard'|'soft'|'reference')}; "
                       "add_divider {x0, y0, x1, y1} (virtual open-plan zone divider, no wall drawn); "
                       "explain_conflict {} (returns minimal conflicting hard constraints and suggested drop); "
                       "modify_constraint {id, values_mm, priority} (correct a misread dimension, or make it only a check with "
                       "priority 'reference'); remove_constraints {ids}; remove_dividers {ids}; "
                       "rename_room {x, y, name}. Rooms and constraints re-solve automatically.",
        "input_schema": {"type": "object", "properties": {"actions": {"type": "array", "items": {
            "type": "object", "properties": {
                "op": {"type": "string", "enum": [
                    "add_wall", "modify_wall", "merge_walls", "move_wall", "remove_walls",
                    "add_opening", "modify_opening", "remove_openings",
                    "place_fixture", "remove_fixtures",
                    "add_constraint", "rename_room",
                    "move_axis", "merge_axes", "split_axis", "add_dim_chain", "add_divider", "explain_conflict",
                    "modify_constraint", "remove_constraints", "remove_dividers",
                ]},
                "id": {"type": "string"},
                "keep_id": {"type": "string"}, "drop_id": {"type": "string"},
                "wall_ids": {"type": "array", "items": {"type": "string"}},
                "orientation": {"type": "string", "enum": ["v", "h"]},
                "stops": {"type": "array", "items": {}},
                "values_mm": {"type": "array", "items": {}},
                "priority": {"type": "string", "enum": ["hard", "soft", "reference"]},
                "x0": {"type": "number"}, "y0": {"type": "number"}, "x1": {"type": "number"}, "y1": {"type": "number"},
                "x": {"type": "number"}, "y": {"type": "number"}, "thickness_mm": {"type": "number"},
                "exterior": {"type": "boolean"}, "snap_to_ink": {"type": "boolean"},
                "snap_radius_px": {"type": "number"}, "orthogonal": {"type": "boolean"},
                "delta_mm": {"type": "number"}, "delta_px": {"type": "number"}, "target_px": {"type": "number"},
                "region": REGION,
                "ids": {"type": "array", "items": {"type": "string"}},
                "kind": {"type": "string"}, "width_mm": {"type": "number"}, "module": {"type": "string"},
                "hinge_x": {"type": "number"}, "hinge_y": {"type": "number"},
                "swing_x": {"type": "number"}, "swing_y": {"type": "number"},
                "hinge_at_start": {"type": "boolean"}, "frame_width_mm": {"type": "number"},
                "name": {"type": "string"},
                "wall_id": {"type": "string"}, "attach_to_wall": {"type": "boolean"},
                "side_x": {"type": "number"}, "side_y": {"type": "number"},
                "length_mm": {"type": "number"}, "depth_mm": {"type": "number"}, "count": {"type": "integer"},
                "label": {"type": "string"}, "angle_deg": {"type": "number"},
                "wall_a": {"type": "string"}, "face_a": {"type": "string"},
                "wall_b": {"type": "string"}, "face_b": {"type": "string"}, "face": {"type": "string"},
                "mm": {"type": "number"}, "area_m2": {"type": "number"},
                "scale_mm_per_px": {"type": "number"}, "lock": {"type": "boolean"},
            }, "required": ["op"], "additionalProperties": False}}},
            "required": ["actions"], "additionalProperties": False},
    },
    {
        "name": "list_items",
        "description": "List the current walls, openings, rooms, fixtures or constraints with their ids and coordinates "
                       "(optionally only those inside a region), to target edits and constraints precisely.",
        "input_schema": {"type": "object", "properties": {
            "kind": {"type": "string", "enum": ["walls", "openings", "rooms", "fixtures", "constraints", "axes", "dividers"]}, "region": REGION},
            "required": ["kind"], "additionalProperties": False},
    },
    {
        "name": "report_issue",
        "description": "Report a shortcoming of the conversion pipeline OR of the MCP API and agent tools "
                       "directly to the development team who builds them. Use category='tools' whenever a "
                       "tool, parameter, edit action, constraint, view mode, coordinate convention, or error "
                       "message is missing, awkward, imprecise, or forces a workaround — and suggest how the "
                       "API/tool should be redesigned or extended. For pipeline bugs (walls/doors/scale/OCR), "
                       "include a tight `region` so before/after crops are saved with the report.",
        "input_schema": {"type": "object", "properties": {
            "category": {"type": "string", "enum": ["tools", "scale", "walls", "exterior", "openings", "rooms", "text",
                                                     "vector_pdf", "other"],
                         "description": "'tools' = shortcomings or feature gaps in these MCP tools/API/views; other values = pipeline areas"},
            "region": REGION,
            "problem": {"type": "string", "description": "What went wrong or what tool/API shortcoming you hit"},
            "expected": {"type": "string", "description": "What the drawing shows, or the ideal tool/API behavior"},
            "suggestion": {"type": "string", "description": "Concrete suggestion for the dev team on how to improve the tool, API, or pipeline"},
            "severity": {"type": "string", "enum": ["minor", "major"]},
        }, "required": ["category", "problem", "expected", "suggestion", "severity"], "additionalProperties": False},
    },
    {
        "name": "finish",
        "description": "Stop: the reconstruction is as good as you can get it. Give an honest quality rating, "
                       "a short summary for the user of what was done and what is still wrong, and a detailed "
                       "report back to the development team behind the scan2cad API and tools.",
        "input_schema": {"type": "object", "properties": {
            "quality": {"type": "string", "enum": ["good", "acceptable", "poor"]},
            "summary": {"type": "string"},
            "tool_feedback": {"type": "string", "description": "Structured report back to the API & tools development team covering: "
                              "(1) Tool & API shortcomings you encountered (missing edit ops, awkward parameters/coordinates, "
                              "imprecise snapping, missing inspection views or metadata, unhelpful error messages); "
                              "(2) Concrete suggestions for new or improved tools/parameters that would have made this run "
                              "faster and more accurate; "
                              "(3) Pipeline shortcomings (what automatic conversion missed or got wrong and why). "
                              "Prioritise the highest-impact improvements."}},
            "required": ["quality", "summary", "tool_feedback"], "additionalProperties": False},
    },
]

REPORT = """Report back to the API & tools development team:
You are also an advisor to the developers building the scan2cad API and the MCP tools you are using.
- Whenever a tool, parameter, edit action, constraint, view mode, or error message has a shortcoming
  (missing capability, awkward coordinate/ID workflow, imprecise snapping, slow/missing feedback, or forced
  workaround), call `report_issue(category='tools', ...)` with the concrete problem and your suggested API
  or tool improvement. Also call `report_issue` (with a tight `region`) for distinct pipeline bugs.
- Keep all suggestions **general and reusable** across diverse architectural drawings (different drafting
  styles, scales, layouts, and CAD exporters) — propose principled geometric/API improvements, never
  hard-coded workarounds tailored to one specific drawing.
- When calling `finish`, always write a candid, prioritized `tool_feedback` report for the dev team
  covering: (1) shortcomings of the tools/API at hand, (2) concrete tool/API enhancements you suggest, and
  (3) automatic pipeline failures you had to work around."""

SYSTEM = f"""You turn scanned or printed architectural drawings (mostly Swedish house plans) into accurate CAD.
A conversion pipeline builds a connected parametric SceneGraph (shared L/T/X wall junctions + 2D constraint
solver); you are the architect who audits its work and refines it.

Work like this:
1. Look at the whole drawing first (view_drawing mode='drawing'). Note what kind of drawing it is, which
   part of the sheet is the plan you should convert (ignore legends, title blocks, sections, detail
   drawings; if there are several floor plans, convert the main/first one unless the sheet clearly has one),
   how walls are drawn (filled, outlined, hatched, grey), the scale note, written dimensions, door/window
   module codes (ID-9M, YD-10M, 10/15, SKJUTGLASPARTI-30M), room names and written room areas.
2. Run the conversion. Inspect both the overlay AND the explain-away diff (view_drawing mode='residual'):
   - Green = ink explained by walls, openings and fixtures;
   - Red = unexplained drawing ink (missed interior walls, missed doors/windows, unplaced fixtures);
   - Blue = phantom walls over blank paper.
   Also check the solver contradictions (written dimension or room-area mismatches, merged rooms, rooms
   without doors, phantom walls).
3. Fix systematic errors with run_conversion parameters first (region, wall_pens for vector PDFs, cues,
   min_wall_mm).
4. Fix remaining local issues semantically with edit_plan on the parametric scene graph:
   - Use add_wall (auto-snaps to junctions and local ink) for red unexplained partition lines;
   - Use add_opening / modify_opening with Swedish module codes (e.g. module='ID-9M', '10/15', '30/21',
     'SKJUTGLASPARTI-30M'); for EVERY door, always verify BOTH the hinge jamb (pass hinge_x, hinge_y on
     the hinge side) AND the swing side (swing_x, swing_y) against the original drawing;
   - Use place_fixture (wardrobe_row, counter, appliance_row, stair, chimney, sanitary) to explain away
     non-wall ink (such as G wardrobes, K/F/U/M banks, 600 mm kitchen counters);
   - Use add_constraint (distance, room_area, collinear, flush, scale) to lock printed dimensions, align
     stepped exterior wall thickness transitions flush on their outer face, and pull connected walls into
     exact millimeter alignment automatically.
5. Finish when walls, doors, windows, rooms and residuals match the drawing, or when further work would only
   be guessing. Never invent geometry that is not drawn; never change the scale without a measured reason.

{REPORT}

Be efficient: a handful of conversion runs and targeted zooms is normally enough. Keep your messages short;
the user sees them as a progress log."""


PLAN_SYSTEM = f"""You correct floor plans. An AI has read a drawing, mostly Swedish house plans, and code has turned that reading into
an exact plan: walls on shared axes, openings hung on the walls, and printed dimensions as constraints that a solver makes
exact. Most of it is right. Your job is to find what does not match the drawing, and to fix only that.

Work like this:
1. Look at the drawing (view_drawing mode='drawing') and at the plan on top of it (mode='overlay' with layers wall_ext, wall_int,
   door, window, room, ids). Then zoom into the plan quarter by quarter, and compare: is every drawn wall there, with the right
   thickness and ends? Every door and window, on the right wall, with the right width? Does each door hang on the right side and
   open the right way? Are the rooms and their names right?
2. mode='residual' shows what is drawn but not explained (red) and walls over blank paper (blue). Furniture, stairs, text and
   dimension lines are red too: that is normal, and no reason to add walls. The listed problems are hints, not orders.
3. Fix what is wrong with edit_plan. Everything you do not name stays as it is, ids included, so make small edits. A wall that is
   there but wrong is changed (modify_wall, move_wall), not removed and added: removing it takes its doors and dimensions along.
4. Read the note of every edit. "NOT done" means that nothing changed. A wall that is held by dimensions does not go where you
   ask: if a printed dimension was misread, correct it with modify_constraint, or make it only a check with priority 'reference'.
   When a note says that dimensions became only checks, they contradict the one you gave: find the misread one and correct it.
5. Look again at what you changed, then finish. Never invent what is not drawn. When the picture does not settle it, leave
   the plan as it is and say so in the summary. If the plan is right, finish without edits.

{REPORT}

Be efficient: look at the whole plan once, at each part once, and at what you changed. Keep your messages short; the user sees
them as a progress log."""

PLAN_EDITS = (
    "Correct the plan. Edits are made in order, and each is solved at once. Positions (x, y, x0, y0, target_px, delta_px) are PAGE "
    "PIXELS (x right, y DOWN); sizes are millimetres. Actions: "
    "add_wall {x0,y0,x1,y1, thickness_mm, exterior} (centre line between the ends you see; it is put exactly on the drawn wall "
    "within snap_radius_px=4, and its ends are joined to the walls they meet; snap_to_ink=false to place it as given); "
    "modify_wall {id, thickness_mm, exterior, x0,y0 (new start), x1,y1 (new end)} (doors stay where they are in the building); "
    "move_wall {id, target_px OR delta_px OR delta_mm (up/right is +)} (sideways; walls that end at it follow, doors in those stay in place); "
    "move_axis {id, target_px OR delta_px OR delta_mm} (all walls in line together); "
    "merge_walls {ids} (pieces of one wall in line, also with a gap between them); "
    "remove_walls {ids} or {region} (region cuts away only what is inside it); "
    "add_opening {kind door|sliding_door|window|garage_door|opening, x, y (its centre, on the wall), wall_id, width_mm OR module "
    "('9M', '10/15', '30/21'), and for a door hinge_x, hinge_y (the jamb it hangs on) and swing_x, swing_y (a point on the side it "
    "opens to)}; modify_opening {id, any of the same fields} (use it for wrong swings and hinges); "
    "remove_openings {ids} or {region}; "
    "rename_room {x, y, name}; add_divider {x0,y0,x1,y1} (two rooms open to each other, no wall drawn); remove_dividers {ids}; "
    "add_constraint {kind distance, wall_a, face_a, wall_b, face_b, mm} (a printed dimension; face = min (left/lower) | max "
    "(right/upper) | center | outer | inner); {kind flush, wall_a, wall_b, face}; {kind collinear, wall_a, wall_b}; {kind room_area, "
    "x, y, area_m2} (the printed area, used as a check); {kind scale, scale_mm_per_px} (only with a measured reason; makes all dimensions checks); "
    "add_dim_chain {orientation 'v' for dimensions along x, 'h' along y, stops: axis ids, [wall_id, face] or page-px positions, values_mm, "
    "priority hard|soft|reference}; modify_constraint {id, values_mm, priority}; remove_constraints {ids}; explain_conflict {}; "
    "merge_axes {keep_id, drop_id}; split_axis {id, wall_ids}; "
    "place_fixture {kind wardrobe_row|counter|appliance_row|stair|chimney|sanitary, x, y (centre), wall_id (only to put it against that "
    "wall), side_x, side_y, length_mm, depth_mm, count, label, angle_deg}; remove_fixtures {ids} or {region}. Fixtures are optional."
)

PLAN_TOOLS = [{**t, "description": PLAN_EDITS} if t["name"] == "edit_plan" else t for t in TOOLS
              if t["name"] not in ("run_conversion", "list_pens", "view_pens")]


def run_tool(session: Session, name: str, args: dict) -> list[dict]:
    """Execute one tool call; returns tool_result content blocks."""
    page = session.prep.page
    res = session.result
    if name == "view_drawing":
        mode = args.get("mode") or ("overlay" if args.get("overlay", False) else "drawing")
        if mode in ("overlay", "residual", "axes") and res is None:
            return [{"type": "text", "text": "No conversion yet: call run_conversion first."}]
        if mode == "residual":
            if res.scene is None:
                res.scene = Scene.from_result(res)
            png, cap = render_residual_image(res.scene, res, args.get("region"))
            return [{"type": "text", "text": cap}, _image_block(png)]
        if mode == "axes":
            png, cap = render_axes_view(res, page.gray, args.get("region"), page=page)
            return [{"type": "text", "text": cap}, _image_block(png)]
        layers = set(args["layers"]) if args.get("layers") else None
        png, cap = render_view(res, page.gray, args.get("region"), mode == "overlay", layers, page=page)
        return [{"type": "text", "text": cap}, _image_block(png)]

    if session.corrects and name not in {t["name"] for t in PLAN_TOOLS}:
        return [{"type": "text", "text": f"{name} is not available: this plan is already read. Correct it with edit_plan."}]

    if name == "run_conversion":
        p = session.params
        changes = {}
        for f in fields(Params):
            if f.name in args:
                v = args[f.name]
                if f.name == "cues" and v is not None:
                    v = tuple(v)
                if f.name == "region" and v is not None:
                    v = tuple(float(x) for x in v)
                setattr(p, f.name, v)
                changes[f.name] = v
        if "scale_mm_per_px" in args:
            s = args["scale_mm_per_px"]
            session.user_scale = {"mm_per_px": float(s)} if s else None
        t0 = time.perf_counter()
        res = session.run()
        if session.feedback:
            c = checks(res)
            session.feedback.write({"event": "run", "n": session.runs, "params": asdict(p),
                                    "scale": c["scale"], "walls": c["walls"], "openings": c["openings"],
                                    "problems": c["problems"]})
        png, cap = render_view(res, page.gray, p.region or _plan_region(res), True, page=page)
        text = (f"Conversion #{session.runs} in {time.perf_counter() - t0:.1f}s with params "
                f"{json.dumps(asdict(p), default=str)}.\nWall style: {res.walls.style}. Scale notes: "
                f"{res.scale.notes}.\nChecks:\n{_summary(res)}")
        return [{"type": "text", "text": text}, {"type": "text", "text": cap}, _image_block(png)]

    if name == "read_text":
        region = args.get("region")
        rows = []
        for w in session.prep.words:
            if region and not _inside(region, w.center):
                continue
            rows.append(f"{w.text!r} at ({w.center[0]:.0f}, {w.center[1]:.0f}) box "
                        f"[{w.box[0]:.0f},{w.box[1]:.0f},{w.box[2]:.0f},{w.box[3]:.0f}]"
                        + (" vertical" if w.vertical else ""))
        return [{"type": "text", "text": f"{len(rows)} text items:\n" + "\n".join(rows[:250])}]

    if name == "list_pens":
        if not page.vectors:
            return [{"type": "text", "text": "Not a vector PDF (no vector linework): raster methods only."}]
        stats: dict[float, list] = {}
        for w, pts in page.vectors:
            L = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
            st = stats.setdefault(w, [0, 0.0])
            st[0] += 1
            st[1] += L
        faces = np.zeros(page.gray.shape, np.uint8)
        if res is not None:
            for wp in res.walls_px:
                x0, y0, x1, y1 = (int(v) for v in wp.band.rect())
                cv2.rectangle(faces, (x0, y0), (x1, y1), 255, 5)
        lines = []
        for w in sorted(stats):
            on = ""
            if res is not None and faces.any():
                img = render_vectors(page.vectors, {w}, page.gray.shape)
                on = f", {np.count_nonzero(img & faces) / max(1, np.count_nonzero(img)):.0%} of it on current walls"
            label = "fill outlines" if w < 0 else f"{w:g} pt"
            lines.append(f"pen {w:g} ({label}): {stats[w][0]} pieces, {stats[w][1]:.0f} px total{on}")
        chosen = sorted(res.wall_pens) if res is not None else []
        return [{"type": "text", "text": "\n".join(lines) + f"\nPens used for walls in the current run: {chosen}"}]

    if name == "view_pens":
        if not page.vectors:
            return [{"type": "text", "text": "Not a vector PDF."}]
        img = render_vectors(page.vectors, set(args["pens"]), page.gray.shape)
        png, cap = render_view(None, page.gray, args.get("region"), False, base=255 - img)
        return [{"type": "text", "text": f"pens {args['pens']} only; " + cap}, _image_block(png)]

    if name == "edit_plan":
        if res is None:
            return [{"type": "text", "text": "No conversion yet: call run_conversion first."}]
        fb = session.feedback
        regions = [action_region(a) for a in args["actions"]]
        before = [render_view(res, page.gray, r, True, page=page)[0] if fb and r else None for r in regions]
        notes = apply_edits(res, args["actions"])
        session.edits += args["actions"]
        if fb:  # every manual fix is evidence of something the pipeline got wrong
            for a, r, b, note in zip(args["actions"], regions, before, notes):
                rec = {"event": "edit", "action": a, "note": note, "region": r}
                if r:
                    rec["before_png"] = fb.image(b, "edit_before")
                    rec["after_png"] = fb.image(render_view(res, page.gray, r, True, page=page)[0], "edit_after")
                fb.write(rec)
        png, cap = render_view(res, page.gray, session.params.region or _plan_region(res), True, page=page)
        return [{"type": "text", "text": "\n".join(notes) + "\nChecks after edits:\n" + _summary(res)},
                {"type": "text", "text": cap}, _image_block(png)]

    if name == "list_items":
        if res is None:
            return [{"type": "text", "text": "No conversion yet: call run_conversion first."}]
        return [{"type": "text", "text": list_items(res, args["kind"], args.get("region"))}]

    if name == "report_issue":
        session.issues.append(dict(args))
        fb = session.feedback
        rec = {"event": "issue", **args}
        if fb is None:
            return [{"type": "text", "text": "Noted for the dev team (feedback file logging is disabled in this session)."}]
        if args.get("region"):
            r = pad(args["region"], 40)
            rec["input_png"] = fb.image(render_view(None, page.gray, r, False, page=page)[0], "issue_drawing")
            if res is not None:
                rec["result_png"] = fb.image(render_view(res, page.gray, r, True, page=page)[0], "issue_result")
        fb.write(rec)
        return [{"type": "text", "text": "Reported to the dev team (saved with crops when a region is provided). Continue."}]

    if name == "finish":
        session.done = args
        if session.feedback:
            c = checks(res) if res is not None else {}
            session.feedback.write({"event": "finish", **args, "runs": session.runs, "edits": len(session.edits),
                                    "final_problems": c.get("problems"), "rooms": c.get("rooms")})
            if res is not None:
                region = session.params.region or _plan_region(res)
                session.feedback.image(render_view(res, page.gray, region, True, page=page)[0], "final_result")
            write_run_report(session.feedback.dir)
            build_report(session.feedback.dir.parent)
        return [{"type": "text", "text": "Finished."}]
    return [{"type": "text", "text": f"Unknown tool {name}"}]


def _plan_region(res: Result):
    ys, xs = np.nonzero(res.walls.footprint)
    if len(xs) == 0:
        return None
    m = 0.08 * max(np.ptp(xs), np.ptp(ys))
    return (xs.min() - m, ys.min() - m, xs.max() + m, ys.max() + m)


# --- manual edits ----------------------------------------------------------------------------------


def _new_id(prefix: str, taken) -> str:
    """A fresh id: ids are never reused, even after removals (openings refer to walls by id)."""
    ids = set(taken)
    i = len(ids)
    while f"{prefix}{i}" in ids:
        i += 1
    return f"{prefix}{i}"


def _mm_box(res: Result, region) -> Polygon:
    (ax, ay), (bx, by) = res.to_mm(region[0], region[1]), res.to_mm(region[2], region[3])
    return Polygon([(ax, ay), (bx, ay), (bx, by), (ax, by)])


def _cut_wall(plan, wall: Wall, box: Polygon) -> int:
    """Remove the part of `wall` inside `box`, keeping the rest as new walls; returns pieces kept."""
    line = LineString([wall.a, wall.b])
    rest = line.difference(box)
    pieces = [g for g in getattr(rest, "geoms", [rest]) if not g.is_empty and g.length > wall.thickness]
    ops = [o for o in plan.openings if o.wall == wall.id]
    plan.walls.remove(wall)
    plan.openings = [o for o in plan.openings if o.wall != wall.id]
    for g in pieces:
        p, q = g.coords[0], g.coords[-1]
        if line.project(Point(p)) > line.project(Point(q)):  # keep the original direction
            p, q = q, p
        nw = Wall(_new_id("A", (w.id for w in plan.walls)), (r5(p[0]), r5(p[1])), (r5(q[0]), r5(q[1])),
                  wall.thickness, wall.exterior)
        plan.walls.append(nw)
        start = line.project(Point(p))
        for o in ops:
            c = Point(o.center(wall))
            if not box.contains(c) and g.distance(c) < 1:
                o.wall, o.offset = nw.id, o.offset - start
                plan.openings.append(o)
    return len(pieces)


DATUM_EDIT_OPS = frozenset({
    "move_axis", "merge_axes", "split_axis", "add_dim_chain", "add_divider", "explain_conflict",
    "modify_constraint", "remove_constraints", "remove_dividers",
})


EDIT_FIELDS = frozenset(next(t for t in TOOLS if t["name"] == "edit_plan")
                        ["input_schema"]["properties"]["actions"]["items"]["properties"])


def apply_edits(res: Result, actions: list[dict], by: str = "agent", filename: str = "") -> list[str]:
    """Apply edits in order and bring everything derived from the plan up to date. Returns a note for each."""
    notes = [apply_edit(res, a, by) for a in actions]
    if not res.direct and actions and actions[-1].get("op") not in DATUM_EDIT_OPS:
        recompute_rooms(res)
        if res.datum is not None:
            build_datum_model(res, filename=filename, extract_chains=False)
    return notes


def _ensure_scene(res: Result) -> Scene:
    if res.scene is None:
        res.scene = Scene.from_result(res)
    return res.scene


def _fixture_bbox_px(scene: Scene, fx) -> list[int]:
    poly = fx.outline_polygon()
    pts = [scene.to_px(x, y) for x, y in poly.exterior.coords]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return [int(round(min(xs))), int(round(min(ys))), int(round(max(xs))), int(round(max(ys)))]


def _edit_direct(res: Result, a: dict, by: str) -> str:
    """One edit on a plan that is edited directly. It ends fully constrained again.

    A dimension the user changes decides, and others follow. One the agent corrects was misread: the others stay what the
    sheet says, and those that contradict it become checks, so that the agent sees them."""
    dm, op, cid = res.datum, a.get("op"), a.get("id")
    before = {k: x.pos_mm for k, x in dm.axes.items()}
    decides = by == "user" and (op == "modify_constraint" and a.get("values_mm") or op == "add_constraint" and a.get("kind") == "distance")
    if by == "user" and (op == "move_wall" and a.get("delta_mm") is not None or op == "move_end"):  # a person decides over the dimensions
        try:
            if op == "move_end":
                note = constrain.move_end(dm, a.get("id"), int(a["end"]), float(a.get("along_mm") or 0), float(a.get("across_mm") or 0),
                                          bool(a.get("alone")), by)
            else:
                note = constrain.move_wall(dm, a.get("id"), float(a["delta_mm"]), bool(a.get("alone")), by)
        except plan_edit.EditError as e:
            return f"{op} NOT done: {e}"
        sync_from_datum(res)
        return note
    if by == "user" and op in dimensions.OPS:
        try:
            note = dimensions.edit(dm, a, by)
        except plan_edit.EditError as e:
            return f"{op} NOT done: {e}"
        sync_from_datum(res)
        return note
    known, saved = set(dm.constraints), deepcopy(dm.__dict__)
    if decides and op == "modify_constraint":
        value = parse_length_mm(a["values_mm"][0])
        if cid not in dm.constraints or value is None:
            return f"{op} NOT done: no such dimension or length"
    else:
        constrain.release(dm)
        note = _apply_edit(res, {**a, "priority": "reference"} if decides else a, by)
        if "NOT done" in note:
            dm.__dict__.clear()
            dm.__dict__.update(saved)
            return note
        new = [k for k in dm.constraints if k not in known]
        if op == "add_constraint" and new:
            cid = new[0]
        dropped = constrain.constrain(dm, keep=cid)
        if not decides:
            sync_from_datum(res)
            return note + (f"; now only checks, because they do not fit the other dimensions: {dropped}" if dropped else "")
        value = float(a["mm"])
    try:
        note = constrain.set_dimension(dm, cid, value, a.get("fixed") or "start", by)
    except plan_edit.EditError as e:
        dm.__dict__.clear()
        dm.__dict__.update(saved)
        sync_from_datum(res)
        return f"{op} NOT done: {e}"
    if op == "add_constraint":  # a person who adds a dimension wants to see it
        shown = dimensions.edit(dm, {"op": "show_dimension", "id": cid, "shown": True}, by)
        if a.get("at_mm") is not None:
            dimensions.edit(dm, {"op": "place_dimension", "id": cid, "at_mm": a["at_mm"]}, by)
        note = f"{shown}; {note}"
    sync_from_datum(res)
    return note + plan_edit.axis_shifts(dm, before)


def apply_edit(res: Result, a: dict, by: str = "agent") -> str:
    """Apply one semantic/parametric edit to `res.scene`, or to `res.datum` for plans edited directly, and
    synchronize `res.plan`."""
    op = a.get("op")
    if by == "agent" and (unknown := sorted(set(a) - EDIT_FIELDS)):  # ignored, a misspelt field looks like a done edit
        return f"{op} NOT done: there is no field {', '.join(unknown)}"
    if res.direct and op != "explain_conflict":
        return _edit_direct(res, a, by)
    return _apply_edit(res, a, by)


def _apply_edit(res: Result, a: dict, by: str) -> str:
    op = a.get("op")
    if res.direct and op not in DATUM_EDIT_OPS:
        try:
            note = plan_edit.apply(res.datum, a, res.page.ink, by)
        except plan_edit.EditError as e:
            return f"{op} NOT done: {e}"
        if op == "add_constraint" and a.get("kind") == "scale":
            res.scale.source, res.scale.confidence = by, 0.9
        sync_from_datum(res)
        return note
    scene = _ensure_scene(res)
    try:
        if op == "add_wall":
            p0_px = (float(a["x0"]), float(a["y0"]))
            p1_px = (float(a["x1"]), float(a["y1"]))
            thick_mm = float(a.get("thickness_mm", 95))
            is_hv = abs(p1_px[0] - p0_px[0]) <= 2.0 or abs(p1_px[1] - p0_px[1]) <= 2.0
            ortho = bool(a.get("orthogonal", is_hv))
            if ortho:
                if abs(p1_px[0] - p0_px[0]) <= abs(p1_px[1] - p0_px[1]):
                    mx = 0.5 * (p0_px[0] + p1_px[0])
                    p0_px, p1_px = (mx, p0_px[1]), (mx, p1_px[1])
                else:
                    my = 0.5 * (p0_px[1] + p1_px[1])
                    p0_px, p1_px = (p0_px[0], my), (p1_px[0], my)
            shift_note = ""
            if a.get("snap_to_ink", True):
                t_px = thick_mm / max(res.scale.mean, 1e-6)
                snap_r = max(1, int(round(float(a.get("snap_radius_px", 4.0)))))
                p0_px, p1_px, shift = snap_segment_to_ink(p0_px, p1_px, res.page.ink, t_px, search_px=snap_r)
                if abs(shift) >= 0.5:
                    shift_note = f" (snapped {shift:+.1f} px to ink)"
            p0 = scene.to_mm(*p0_px)
            p1 = scene.to_mm(*p1_px)
            we = scene.add_wall(
                p0, p1, thick_mm, bool(a.get("exterior", False)),
                snap_tol=max(120.0, 0.8 * thick_mm), ortho_snap=ortho,
                obs_px=(p0_px[0], p0_px[1], p1_px[0], p1_px[1]),
            )
            scene.edited = True
            sync_from_scene(res, run_solver=False)
            wa, wb = scene.wall_pts(we.id)
            pa_px, pb_px = scene.to_px(*wa), scene.to_px(*wb)
            return (f"added wall {we.id} page px ({pa_px[0]:.0f},{pa_px[1]:.0f})->({pb_px[0]:.0f},{pb_px[1]:.0f}) "
                    f"| CAD ({wa[0]:.0f},{wa[1]:.0f})->({wb[0]:.0f},{wb[1]:.0f}) mm{shift_note}")

        if op == "modify_wall":
            wid = a["id"]
            p0_mm = scene.to_mm(float(a["x0"]), float(a["y0"])) if ("x0" in a and "y0" in a) else None
            p1_mm = scene.to_mm(float(a["x1"]), float(a["y1"])) if ("x1" in a and "y1" in a) else None
            msg = scene.modify_wall(
                wid,
                exterior=a.get("exterior"),
                thickness_mm=a.get("thickness_mm"),
                p0_mm=p0_mm,
                p1_mm=p1_mm,
            )
            scene.edited = True
            sync_from_scene(res, run_solver=False)
            return msg

        if op == "merge_walls":
            ids = list(a.get("ids") or [])
            mw = scene.merge_walls(ids)
            scene.edited = True
            sync_from_scene(res, run_solver=False)
            wa, wb = scene.wall_pts(mw.id)
            pa_px, pb_px = scene.to_px(*wa), scene.to_px(*wb)
            return (f"merged {ids} into wall {mw.id} ({scene.wall_length(mw.id):.0f} mm, "
                    f"page px ({pa_px[0]:.0f},{pa_px[1]:.0f})->({pb_px[0]:.0f},{pb_px[1]:.0f}))")

        if op == "move_wall":
            wid = a["id"]
            ax = scene.wall_axis(wid) if wid in scene.walls else None
            if "target_px" in a and a["target_px"] is not None:
                t_px = float(a["target_px"])
                target_mm = scene.to_mm(0.0, t_px)[1] if ax == "h" else scene.to_mm(t_px, 0.0)[0]
                msg = scene.move_wall(wid, target_mm=target_mm)
            elif "delta_px" in a and a["delta_px"] is not None:
                d_px = float(a["delta_px"])
                # Page px is Y-down, CAD is Y-up: +delta_px moves horizontal wall DOWN (-CAD y), vertical wall RIGHT (+CAD x).
                delta_mm = -d_px * scene.sy if ax == "h" else d_px * scene.sx
                msg = scene.move_wall(wid, delta_mm=delta_mm)
            else:
                msg = scene.move_wall(wid, delta_mm=float(a["delta_mm"]))
            scene.edited = True
            sync_from_scene(res, run_solver=True)
            return msg

        if op == "remove_walls":
            scene.edited = True
            if a.get("ids"):
                req_ids = set(a["ids"])
                dropped_ops = sorted(oid for oid, o in scene.openings.items() if o.wall_id in req_ids)
                gone = [wid for wid in a["ids"] if scene.remove_wall(wid)]
                sync_from_scene(res, run_solver=False)
                op_note = f" (also removed hosted openings {dropped_ops})" if dropped_ops else ""
                return f"removed walls {sorted(gone)}{op_note}"
            box = _mm_box(res, a["region"])
            ops_before = set(scene.openings)
            n_hit, n_kept = scene.cut_walls_in_box(box)
            dropped_ops = sorted(ops_before - set(scene.openings))
            sync_from_scene(res, run_solver=False)
            op_note = f"; removed openings {dropped_ops}" if dropped_ops else ""
            return f"cut {n_hit} walls inside the region ({n_kept} remaining pieces kept outside it){op_note}"

        if op == "add_opening":
            if not scene.walls:
                return "add_opening: no wall available"
            pt = Point(scene.to_mm(float(a["x"]), float(a["y"])))
            wid = a.get("wall_id")
            if wid and wid in scene.walls:
                wall_id = wid
            else:
                wall_id = min(scene.walls, key=lambda k: LineString(scene.wall_pts(k)).distance(pt))
            w = scene.walls[wall_id]
            line = LineString(scene.wall_pts(wall_id))
            if line.distance(pt) > w.thickness / 2 + 150:
                return "add_opening: no wall at that point (put x, y on a wall's centreline)"
            kind = a.get("kind", "door")
            width_spec = a["module"] if "module" in a and a["module"] else float(a.get("width_mm", 910))
            swing_pt = scene.to_mm(float(a["swing_x"]), float(a["swing_y"])) if ("swing_x" in a and "swing_y" in a) else None
            hinge_pt = scene.to_mm(float(a["hinge_x"]), float(a["hinge_y"])) if ("hinge_x" in a and "hinge_y" in a) else None
            hinge_start = bool(a["hinge_at_start"]) if "hinge_at_start" in a and a["hinge_at_start"] is not None else True
            fw_mm = float(a["frame_width_mm"]) if "frame_width_mm" in a and a["frame_width_mm"] is not None else 45.0
            o = scene.add_opening(
                wall_id, kind, pt_mm=(pt.x, pt.y), width_spec=width_spec,
                swing_pt_mm=swing_pt, hinge_pt_mm=hinge_pt, hinge_at_start=hinge_start, frame_width_mm=fw_mm,
            )
            scene.edited = True
            sync_from_scene(res, run_solver=False)
            pw = scene.wall_as_plan_wall(scene.walls[o.wall_id])
            cx, cy = scene.to_px(*pw.point_at(o.offset_mm))
            mod = f" [{o.module_code}]" if o.module_code else ""
            hinge_note = ""
            if o.kind == "door":
                h_mm, _, _ = door_symbol(pw, Opening(o.id, o.kind, o.wall_id, o.offset_mm, o.width_mm, o.swing, o.hinge_at_start, o.frame_width_mm))
                hx, hy = scene.to_px(*h_mm)
                hinge_note = f", hinge at page px ({hx:.0f}, {hy:.0f})"
            return f"added {o.kind} {o.id} ({o.width_mm:.0f} mm{mod}) on wall {o.wall_id}, centre at page px ({cx:.0f}, {cy:.0f}){hinge_note}"

        if op == "modify_opening":
            oid = a["id"]
            width_spec = a["module"] if ("module" in a and a["module"]) else a.get("width_mm")
            pt_mm = scene.to_mm(float(a["x"]), float(a["y"])) if ("x" in a and "y" in a) else None
            swing_pt = scene.to_mm(float(a["swing_x"]), float(a["swing_y"])) if ("swing_x" in a and "swing_y" in a) else None
            hinge_pt = scene.to_mm(float(a["hinge_x"]), float(a["hinge_y"])) if ("hinge_x" in a and "hinge_y" in a) else None
            msg = scene.modify_opening(
                oid,
                kind=a.get("kind"),
                width_spec=width_spec,
                pt_mm=pt_mm,
                swing_pt_mm=swing_pt,
                hinge_pt_mm=hinge_pt,
                hinge_at_start=a.get("hinge_at_start"),
                frame_width_mm=a.get("frame_width_mm"),
            )
            scene.edited = True
            sync_from_scene(res, run_solver=False)
            return msg

        if op == "remove_openings":
            before = len(scene.openings)
            if a.get("ids"):
                drop = set(a["ids"])
                scene.openings = {oid: o for oid, o in scene.openings.items() if oid not in drop}
            else:
                region = a["region"]
                keep = {}
                for oid, o in scene.openings.items():
                    if o.wall_id in scene.walls:
                        pw = scene.wall_as_plan_wall(scene.walls[o.wall_id])
                        if not _inside(region, scene.to_px(*pw.point_at(o.offset_mm))):
                            keep[oid] = o
                scene.openings = keep
            scene.edited = True
            sync_from_scene(res, run_solver=False)
            return f"removed {before - len(scene.openings)} openings"

        if op == "place_fixture":
            kind = a["kind"]
            near_mm = scene.to_mm(float(a["x"]), float(a["y"])) if ("x" in a and "y" in a) else None
            side_mm = scene.to_mm(float(a["side_x"]), float(a["side_y"])) if ("side_x" in a and "side_y" in a) else None
            # Only snap to a host wall when `wall_id` is explicitly provided (or `attach_to_wall=True`),
            # preventing freestanding counters/appliances from silently flipping onto a nearby wall.
            host = a.get("wall_id")
            if host is None and a.get("attach_to_wall") and near_mm is not None and scene.walls:
                pt = Point(near_mm)
                cand = min(scene.walls, key=lambda k: LineString(scene.wall_pts(k)).distance(pt))
                if LineString(scene.wall_pts(cand)).distance(pt) <= 800.0:
                    host = cand
            count = int(a.get("count", 1))
            length_mm = float(a.get("length_mm", max(600.0, 600.0 * count)))
            depth_mm = float(a.get("depth_mm", 600.0))
            # Convert screen clockwise degrees (0=right, 90=down) to CAD counter-clockwise degrees.
            screen_ang = float(a.get("angle_deg", 0.0))
            cad_ang = -screen_ang
            fx = scene.place_fixture(
                kind, host_wall_id=host, side_pt_mm=side_mm, near_mm=near_mm,
                length_mm=length_mm, depth_mm=depth_mm, count=count,
                label=str(a.get("label", "")), angle_deg=cad_ang,
            )
            scene.edited = True
            sync_from_scene(res, run_solver=False)
            bbox = _fixture_bbox_px(scene, fx)
            wall_note = f" on {fx.host_wall_id}" if fx.host_wall_id else " (freestanding)"
            return f"placed {fx.kind} {fx.id} ({fx.length_mm:.0f}x{fx.depth_mm:.0f} mm, count={fx.count}){wall_note}, page px bbox={bbox}"

        if op == "remove_fixtures":
            before = len(scene.fixtures)
            if a.get("ids"):
                drop = set(a["ids"])
                scene.fixtures = {fid: fx for fid, fx in scene.fixtures.items() if fid not in drop}
            else:
                region = a["region"]
                scene.fixtures = {
                    fid: fx for fid, fx in scene.fixtures.items()
                    if not _inside(region, scene.to_px(*fx.outline_polygon().representative_point().coords[0]))
                }
            sync_from_scene(res, run_solver=False)
            return f"removed {before - len(scene.fixtures)} fixtures"

        if op == "add_constraint":
            ckind = a["kind"]
            if ckind == "distance":
                c = scene.add_distance_constraint(
                    a["wall_a"], a.get("face_a", "center"),
                    a["wall_b"], a.get("face_b", "center"),
                    float(a["mm"]), weight=18.0, source="agent",
                )
                rep = sync_from_scene(res, run_solver=True)
                err = rep.distance_errors_mm.get(c.id, 0.0) if rep else 0.0
                return f"added distance constraint {c.id} = {c.target_mm:.0f} mm (solved residual {err:+.0f} mm)"
            if ckind == "room_area":
                pt = scene.to_mm(float(a["x"]), float(a["y"]))
                c = scene.add_room_area_constraint(pt, float(a["area_m2"]), label=str(a.get("label", "")),
                                                   weight=8.0, source="agent")
                rep = sync_from_scene(res, run_solver=True)
                return f"added room_area constraint {c.id} = {c.target_m2:.1f} m² (contradictions: {len(rep.contradictions) if rep else 0})"
            if ckind == "collinear":
                wa, wb = a["wall_a"], a["wall_b"]
                ax = scene.wall_axis(wa) or scene.wall_axis(wb) or "h"
                scene.constraints.append(CollinearConstraint(wa, wb, ax, weight=20.0))
                scene.edited = True
                sync_from_scene(res, run_solver=True)
                return f"constrained walls {wa} and {wb} collinear ({ax})"
            if ckind == "flush":
                msg = scene.align_wall_faces(a["wall_a"], a["wall_b"], face=a.get("face", "outer"))
                scene.edited = True
                sync_from_scene(res, run_solver=True)
                return msg
            if ckind == "scale":
                s = float(a["scale_mm_per_px"])
                scene.constraints = [c for c in scene.constraints if not isinstance(c, ScalePrior)]
                scene.constraints.append(ScalePrior(s, s, weight=40.0, source="agent", lock=bool(a.get("lock", True))))
                scene.sx = scene.sy = s
                sync_from_scene(res, run_solver=True)
                return f"set scale constraint to {s:.4f} mm/px"
            return f"add_constraint: unknown constraint kind {ckind!r}"

        if op == "rename_room":
            pt = scene.to_mm(float(a["x"]), float(a["y"]))
            nm = a["name"].upper()
            scene.room_names.append((pt, nm))
            res.plan.meta.setdefault("room_names", []).append((pt, nm))
            for r in res.plan.rooms:
                if Polygon(r.polygon).contains(Point(pt)):
                    r.name = nm
                    return f"renamed room to {r.name}"
            return "rename_room: no room at that point yet (the name will apply once one encloses it)"

        # --- Datum-axis & witness dimension-chain parametric operations ---
        if op in DATUM_EDIT_OPS:
            dm = res.datum if res.datum is not None else build_datum_model(res, extract_chains=False)
            if op == "explain_conflict":
                sc = solve_datum(dm)
                if not sc.conflicts:
                    return f"no hard constraint conflicts (rank {sc.rank_hard}/{sc.total_vars}, remaining DOF={sc.remaining_dof})"
                return " | ".join(cf.message for cf in sc.conflicts)
            if op == "move_axis":
                aid = a["id"]
                if aid not in dm.axes:
                    return f"move_axis: unknown axis {aid}"
                ax = dm.axes[aid]
                old_mm = ax.pos_mm
                before, put_back = {k: x.pos_mm for k, x in dm.axes.items()}, plan_edit.hold_openings(dm)
                if a.get("target_px") is not None:
                    t_px = float(a["target_px"])
                    ax.pos_mm = dm.transform.to_mm(t_px, 0.0)[0] if ax.orientation == "v" else dm.transform.to_mm(0.0, t_px)[1]
                elif a.get("delta_px") is not None:
                    d_px = float(a["delta_px"])
                    ax.pos_mm += (d_px * dm.transform.sx) if ax.orientation == "v" else (-d_px * dm.transform.sy)
                else:
                    ax.pos_mm += float(a["delta_mm"])
                if ax.orientation in ("v", "h"):
                    ax.evidence_px = dm.transform.to_px(ax.pos_mm, 0.0)[0] if ax.orientation == "v" else dm.transform.to_px(0.0, ax.pos_mm)[1]
                solve_datum(dm)
                gone = put_back()  # doors in the walls that cross it stay where they are
                sync_from_datum(res)
                sc = dm.solve_cache
                new_px = dm.transform.to_px(ax.pos_mm, 0.0)[0] if ax.orientation == "v" else dm.transform.to_px(0.0, ax.pos_mm)[1]
                return (f"moved axis {aid} by {ax.pos_mm - old_mm:+.1f} mm -> CAD {ax.pos_mm:.0f} mm "
                        f"(page px {new_px:.1f}; rank {sc.rank_hard}/{sc.total_vars}, DOF={sc.remaining_dof}, {sc.solve_ms:.2f} ms)"
                        + plan_edit.axis_shifts(dm, before, aid) + (f"; removed openings {gone}, whose wall no longer reaches them" if gone else ""))
            if op in ("modify_constraint", "remove_constraints"):
                ids = [a["id"]] if op == "modify_constraint" else list(a["ids"])
                unknown = [i for i in ids if i not in dm.constraints]
                if unknown:
                    return f"{op} NOT done: there are no constraints {unknown}; list_items kind='constraints' shows them"
                before = {k: x.pos_mm for k, x in dm.axes.items()}
                if op == "remove_constraints":
                    for i in ids:
                        del dm.constraints[i]
                    note = f"removed constraints {ids}"
                else:
                    c = dm.constraints[ids[0]]
                    if not a.get("values_mm") and not a.get("priority"):
                        return f"{op} NOT done: give values_mm or priority"
                    vals = [parse_length_mm(v) for v in a.get("values_mm") or c.values_mm]
                    if len(vals) != len(c.values_mm) or any(v is None or v < 0 for v in vals):
                        return f"{op} NOT done: values_mm must be {len(c.values_mm)} valid lengths"
                    if a.get("priority") not in (None, "hard", "soft", "reference"):
                        return f"{op} NOT done: priority must be hard, soft or reference"
                    c.values_mm, c.priority, c.provenance = vals, a.get("priority") or c.priority, Provenance(by)
                    note = f"constraint {c.id} is now {c.priority} {c.values_mm} mm"
                sync_from_datum(res)
                conflicts = "".join(f"; CONFLICT: {c.message}" for c in dm.solve_cache.conflicts)
                return note + plan_edit.axis_shifts(dm, before) + conflicts
            if op == "remove_dividers":
                unknown = [i for i in a["ids"] if i not in dm.dividers]
                if unknown:
                    return f"{op} NOT done: there are no dividers {unknown}; list_items kind='dividers' shows them"
                for i in a["ids"]:
                    del dm.dividers[i]
                sync_from_datum(res)
                return f"removed dividers {list(a['ids'])} ({len(res.plan.rooms)} rooms now)"
            if op == "merge_axes":
                msg = dm.merge_axes(a["keep_id"], a["drop_id"])
                sync_from_datum(res)
                sc = dm.solve_cache
                return f"{msg} (now {len(dm.axes)} axes, DOF={sc.remaining_dof})"
            if op == "split_axis":
                new_ax = dm.split_axis(a["id"], list(a.get("wall_ids") or []))
                sync_from_datum(res)
                return f"split {a['id']} -> created {new_ax.id} at {new_ax.pos_mm:.0f} mm"
            if op == "add_divider":
                p0 = dm.transform.to_mm(float(a["x0"]), float(a["y0"]))
                p1 = dm.transform.to_mm(float(a["x1"]), float(a["y1"]))
                did = dm.next_id("Z")
                dm.dividers[did] = ZoneDivider(did, p0, p1, provenance=Provenance("agent"))
                sync_from_datum(res)
                return f"added open-plan zone divider {did} ({len(res.plan.rooms)} derived rooms)"
            if op == "add_dim_chain":
                orient = a["orientation"]
                raw_stops = list(a.get("stops") or [])
                raw_vals = list(a.get("values_mm") or [])
                vals = [parse_length_mm(v) for v in raw_vals]
                if len(raw_stops) < 2 or len(vals) != len(raw_stops) - 1 or any(v is None for v in vals):
                    return "add_dim_chain: stops must have N>=2 entries and values_mm must have N-1 valid lengths"
                stops: list[FaceRef] = []
                max_snap = max(45.0, 5.0 * dm.transform.mean_scale)
                for st in raw_stops:
                    if isinstance(st, str) and st in dm.axes:
                        stops.append(FaceRef("axis", st, "center"))
                    elif isinstance(st, (list, tuple)) and len(st) == 2 and isinstance(st[0], str):
                        stops.append(FaceRef("wall_face", st[0], str(st[1])))
                    elif isinstance(st, (int, float)):
                        c_mm = dm.transform.to_mm(float(st), 0.0)[0] if orient == "v" else dm.transform.to_mm(0.0, float(st))[1]
                        ref, _ = _snap_coord_to_model(dm, orient, c_mm, max_snap)
                        if ref is None:
                            return f"add_dim_chain: could not snap page-px witness {st} to any wall face or axis"
                        stops.append(ref)
                    else:
                        return f"add_dim_chain: unsupported stop format {st!r}"
                prio = str(a.get("priority", "hard"))
                cid = dm.next_id("C")
                dm.constraints[cid] = DatumConstraint(
                    id=cid, kind="dim_chain" if len(vals) > 1 else "distance",
                    orientation=orient, priority=prio, stops=stops,
                    values_mm=[float(v) for v in vals if v is not None],
                    provenance=Provenance("agent"),
                )
                sync_from_datum(res)
                sc = dm.solve_cache
                cf_note = f"; CONFLICTS: {[c.message for c in sc.conflicts]}" if sc.conflicts else ""
                res_mm = sc.constraint_residuals_mm.get(cid, sc.reference_residuals_mm.get(cid, 0.0))
                return (f"added {prio} dim_chain {cid} = {vals} mm (residual {res_mm:+.2f} mm, "
                        f"rank {sc.rank_hard}/{sc.total_vars}, DOF={sc.remaining_dof}, {sc.solve_ms:.2f} ms){cf_note}")
    except (KeyError, ValueError) as e:
        return f"{op}: missing or bad argument {e}"
    return f"unknown edit {op}"


def recompute_rooms(res: Result) -> None:
    if res.scene is not None:
        sync_from_scene(res, run_solver=True)
        return
    plan = res.plan
    plan.rooms, plan.dims = [], []
    add_rooms(plan, res)
    add_dimensions(plan)
    for pt, name in plan.meta.get("room_names", []):  # names the agent set, at the points it gave
        for r in plan.rooms:
            if Polygon(r.polygon).contains(Point(pt)):
                r.name = name


def list_items(res: Result, kind: str, region=None) -> str:
    plan = res.plan
    px = lambda p: f"({res.to_px(*p)[0]:.0f}, {res.to_px(*p)[1]:.0f})"
    rows = []
    if kind == "walls":
        for w in plan.walls:
            mid = res.to_px((w.a[0] + w.b[0]) / 2, (w.a[1] + w.b[1]) / 2)
            if region and not _inside(region, mid):
                continue
            a, b = plan_edit.visible_ends(res.datum, w.id) if res.direct else (w.a, w.b)
            rows.append(f"{w.id}: {px(a)} -> {px(b)}, {w.thickness:.0f} mm, "
                        f"{'exterior' if w.exterior else 'interior'}, {w.length / 1000:.2f} m")
    elif kind == "openings":
        for o in plan.openings:
            w = plan.wall(o.wall)
            c = o.center(w)
            if region and not _inside(region, res.to_px(*c)):
                continue
            extra = ""
            if o.kind == "door":
                h_mm, _, _ = door_symbol(w, o)
                extra = f", hinge {px(h_mm)}, swings {'left' if o.swing > 0 else 'right'} of wall direction"
            rows.append(f"{o.id}: {o.kind} {o.width:.0f} mm on wall {o.wall}, centre {px(c)}{extra}")
    elif kind == "fixtures":
        scene = res.scene
        if scene is not None:
            for fx in scene.fixtures.values():
                c = fx.outline_polygon().representative_point()
                if region and not _inside(region, scene.to_px(c.x, c.y)):
                    continue
                bbox = _fixture_bbox_px(scene, fx)
                lbl = f" '{fx.label}'" if fx.label else ""
                rows.append(
                    f"{fx.id}: {fx.kind}{lbl} {fx.length_mm:.0f}x{fx.depth_mm:.0f} mm (count={fx.count}, "
                    f"angle={-fx.angle_deg:.0f} deg) bbox={bbox}"
                    + (f" on {fx.host_wall_id}" if fx.host_wall_id else " freestanding")
                )
    elif kind == "axes":
        dm = res.datum if res.datum is not None else build_datum_model(res, extract_chains=False)
        sc = dm.solve_cache or solve_datum(dm)
        for aid, ax in sorted(dm.axes.items(), key=lambda kv: (kv[1].orientation, kv[1].pos_mm)):
            px_val = dm.transform.to_px(ax.pos_mm, 0.0)[0] if ax.orientation == "v" else dm.transform.to_px(0.0, ax.pos_mm)[1]
            hosted = [w.id for w in dm.walls.values() if w.axis_id == aid]
            st = sc.axis_status.get(aid, "image_anchored")
            merges = f", merged {len(ax.merge_shifts_mm)}x" if ax.merge_shifts_mm else ""
            rows.append(f"{aid} ({ax.orientation}): CAD {ax.pos_mm:.1f} mm, page px {px_val:.1f}, status={st}, walls={hosted}{merges}")
    elif kind == "dividers":
        for d in (res.datum.dividers.values() if res.datum is not None else ()):
            rows.append(f"{d.id}: {px(d.a_mm)} -> {px(d.b_mm)}, rooms are separated here without a wall")
    elif kind == "constraints":
        if res.datum is not None and res.datum.constraints:
            sc = res.datum.solve_cache or solve_datum(res.datum)
            for cid, dc in res.datum.constraints.items():
                if dc.construction:  # nothing on the sheet to compare it with
                    continue
                res_v = sc.constraint_residuals_mm.get(cid, sc.reference_residuals_mm.get(cid, 0.0))
                stops_txt = " -> ".join(f"{s.target_id}.{s.face}" if s.kind == "wall_face" else s.target_id for s in dc.stops)
                rows.append(f"{cid} [{'follows from the others' if dc.derived else dc.priority} {dc.kind}]: {stops_txt} = {dc.values_mm} mm (err {res_v:+.1f} mm)")
        scene = res.scene
        if scene is not None:
            from scan2cad.cad.scene import DistanceConstraint, RoomAreaConstraint
            for c in scene.constraints:
                if isinstance(c, DistanceConstraint):
                    rows.append(f"{c.id}: distance {c.ref_a[0]}.{c.ref_a[1]} <-> {c.ref_b[0]}.{c.ref_b[1]} "
                                f"= {c.target_mm:.0f} mm ({c.source})")
                elif isinstance(c, RoomAreaConstraint):
                    rows.append(f"{c.id}: room_area {c.target_m2:.1f} m² at {px(c.hint_mm)} ({c.source})")
                elif isinstance(c, ScalePrior):
                    rows.append(f"scale_prior: ({c.sx:.4f}, {c.sy:.4f}) mm/px lock={c.lock} ({c.source})")
    else:
        for i, r in enumerate(plan.rooms):
            c = Polygon(r.polygon).representative_point()
            rows.append(f"R{i}: {r.name}, {Polygon(r.polygon).area / 1e6:.1f} m², label point {px((c.x, c.y))}")
    return f"{len(rows)} {kind}" + (" in region" if region else "") + ":\n" + "\n".join(rows)


# --- the loop --------------------------------------------------------------------------------------


Event = Callable[[dict], None]


def run_agent(prep: Prepared, on_event: Event | None = None, max_turns: int = MAX_TURNS,
              session: Session | None = None) -> Session:
    """Let Opus drive the pipeline until it calls finish (or the turn limit is hit)."""
    import anthropic

    ai.available()  # loads the key from .env if needed
    client = anthropic.Anthropic()
    session = session or Session(prep)
    emit = on_event or (lambda e: None)
    messages: list[dict] = [{"role": "user", "content": session.task()}]
    usage = {"input": 0, "output": 0, "cache_read": 0}
    for turn in range(max_turns):
        emit({"type": "turn", "turn": turn + 1})
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            system=session.system,
            tools=session.tools,
            cache_control={"type": "ephemeral"},
            output_config={"effort": "high"},
            messages=messages,
        )
        u = response.usage
        usage["input"] += u.input_tokens + (u.cache_creation_input_tokens or 0)
        usage["output"] += u.output_tokens
        usage["cache_read"] += u.cache_read_input_tokens or 0
        messages.append({"role": "assistant", "content": response.content})
        for b in response.content:
            if b.type == "text" and b.text.strip():
                emit({"type": "say", "text": b.text.strip()})
        if response.stop_reason == "refusal":
            emit({"type": "error", "text": "The model declined to continue."})
            break
        calls = [b for b in response.content if b.type == "tool_use"]
        if not calls:
            if response.stop_reason == "end_turn" and session.done is None:
                messages.append({"role": "user", "content": "Continue, and call finish when you are done."})
                continue
            break
        results = []
        for call in calls:
            emit({"type": "tool", "name": call.name, "input": call.input})
            try:
                content = run_tool(session, call.name, dict(call.input))
                is_error = False
            except Exception as e:  # report to the model, let it adapt
                content = [{"type": "text", "text": f"Tool failed: {type(e).__name__}: {e}"}]
                is_error = True
            results.append({"type": "tool_result", "tool_use_id": call.id, "content": content, "is_error": is_error})
            if call.name == "run_conversion" and not is_error:
                emit({"type": "result", "runs": session.runs})
        messages.append({"role": "user", "content": results})
        if session.done is not None:
            break
    if session.result is None:  # the agent never ran a conversion; fall back to the default one
        session.run()
    session.usage = usage  # type: ignore[attr-defined]
    # Opus 5.5: $4 / $20 per MTok, cache reads $0.20 (cache writes counted as plain input: a slight underestimate)
    cost = usage["input"] * 4e-6 + usage["output"] * 20e-6 + usage["cache_read"] * 0.2e-6
    if session.feedback:
        session.feedback.write({"event": "usage", "backend": "api", "usage": usage, "cost_usd": round(cost, 2)})
        write_run_report(session.feedback.dir)
        build_report(session.feedback.dir.parent)
    emit({"type": "done", "summary": (session.done or {}).get("summary", "Stopped at the turn limit."),
          "quality": (session.done or {}).get("quality", "unknown"),
          "tool_feedback": (session.done or {}).get("tool_feedback"),
          "issues": list(session.issues),
          "usage": usage, "cost_usd": round(cost, 2)})
    return session


def main() -> None:
    from scan2cad.cad import agent_agy, agent_cc

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--backend", choices=["auto", "agy-neon", "agy-neon-xhigh", "claude-code", "api"],
                    default="auto", help="agent backend (default: auto -> Gemini 4 Neon via agy if available)")
    ap.add_argument("--max-turns", type=int, default=MAX_TURNS)
    args = ap.parse_args()
    backend = args.backend
    if backend == "auto":
        backend = "agy-neon" if agent_agy.status()["available"] else ("claude-code" if agent_cc.status()["available"] else "api")
    prep = prepare(args.input.read_bytes(), args.input.name, Options(use_ai=ai.available()))

    def show(e):
        if e["type"] == "say":
            print("  agent:", e["text"])
        elif e["type"] == "tool":
            print("  tool:", e["name"], json.dumps(e["input"], ensure_ascii=False)[:200])
        elif e["type"] == "done":
            cost_txt = f", ~${e['cost_usd']}" if e.get("cost_usd") is not None else ""
            print(f"done ({e['quality']}{cost_txt}): {e['summary']}")
            if e.get("tool_feedback"):
                print("\n--- Dev-team tool & API feedback ---\n" + e["tool_feedback"])

    if backend in ("agy-neon", "agy-neon-xhigh"):
        model = "gemini-4-neon-xhigh" if backend == "agy-neon-xhigh" else agent_agy.DEFAULT_MODEL
        s = agent_agy.run_agent_agy(prep, show, model=model, drawing=args.input.name)
        print("feedback saved in", getattr(s, "feedback_dir", None))
    elif backend == "claude-code":
        s = agent_cc.run_agent_claude_code(prep, show, drawing=args.input.name)
        print("feedback saved in", getattr(s, "feedback_dir", None))
    else:
        fb = FeedbackLog(args.input.name, "api")
        s = run_agent(prep, show, args.max_turns, session=Session(prep, feedback=fb))
        print("feedback saved in", fb.dir)
    plan_to_dxf(s.result.plan, args.output)
    png, _ = render_view(s.result, prep.page.gray, s.params.region or _plan_region(s.result), True)
    args.output.with_suffix(".png").write_bytes(png)
    print("wrote", args.output, "and", args.output.with_suffix(".png"))


if __name__ == "__main__":
    main()
