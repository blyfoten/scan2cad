"""Local web app: upload a drawing, inspect the reconstruction layer by layer, download DXF.

    python -m scan2cad.cad.web            # http://127.0.0.1:8765
"""

from __future__ import annotations

import hashlib
import io
import math
import os
import re
import tempfile
import threading
import time
import uuid
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Literal
from urllib.parse import quote

import cv2
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, FiniteFloat
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from scan2cad.cad import agent_agy, agent_cc, ai
from scan2cad.cad.agent import DATUM_EDIT_OPS, Session, apply_edits, run_agent
from scan2cad.cad.constrain import constrain, joints, marks, release, set_dimension
from scan2cad.cad.dimensions import dimensions
from scan2cad.cad.convert import (Options, Prepared, Result, analyze_prepared, build_datum_model, prepare,
                              result_from_datum,
                              sync_from_datum)
from scan2cad.cad.datum import DatumFixture, DatumModel, Provenance, parse_length_mm
from scan2cad.cad.datum_solver import solve_datum
from scan2cad.cad.dwg import write_plan
from scan2cad.cad.dxf import (door_frames, door_symbol, garage_door_symbol, iter_polygons,
                          sliding_door_symbol, window_symbol)
from scan2cad.cad.feedback import FeedbackLog, latest_feedback
from scan2cad.cad.from_walls import given_from_plan, plan_from_walls
from scan2cad.cad.layers import DEFAULT_LAYERS, Category
from scan2cad.cad.model3d import Heights, build_model, default_heights
from scan2cad.cad.plan_edit import EditError, as_scene
from scan2cad.cad.residual import compute_residual
from scan2cad.cad.plan import Opening, Wall, wall_solids
from scan2cad.cad.scene import Fixture, Scene
from scan2cad.cad.step import StepError, write_solid
from scan2cad.cad.web import saved
from scan2cad.reading import models as readers
from scan2cad.reading.pipeline import read_sheet
from scan2cad.reading.sheet import page_count
from scan2cad.reading.to_cad import to_result

STATIC = Path(__file__).parent / "static"
MAX_JOBS = 20  # open at the same time; the others are only on disk

app = FastAPI(title="scan2cad")


class Fresh(StaticFiles):
    """Without this a browser may go on with an old script after an update, together with the new page."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"  # ask every time; the answer is short when nothing has changed
        return response


app.mount("/static", Fresh(directory=STATIC), name="static")


@dataclass
class Snapshot:
    """What an edit can change, as it was before."""

    prep: Prepared | None
    original: DatumModel | None
    opts: Options
    result: Result

    @classmethod
    def of(cls, job: Job) -> Snapshot:
        res = job.result  # pictures are never drawn on, so they are not copied
        return cls(job.prep, job.original, job.opts,
                   replace(res, plan=deepcopy(res.plan), scene=deepcopy(res.scene), scale=deepcopy(res.scale), datum=deepcopy(res.datum),
                           walls=replace(res.walls), page=replace(res.page), warnings=list(res.warnings)))

    def back(self, job: Job) -> None:
        job.prep, job.original, job.opts = self.prep, self.original, self.opts
        vars(job.result).update(vars(self.result))


@dataclass
class Job:
    filename: str
    prep: Prepared | None  # None for plans read by AI or opened from a file: there is nothing to trace again
    opts: Options
    result: Result
    original: DatumModel | None = None  # with prep None: the plan as it was first read or opened
    title: str = ""
    siblings: list[str] = field(default_factory=list)  # job ids of the plans on the same sheet, this one included
    agent: dict | None = None  # {"running", "events", "summary", "quality", "cost_usd"}
    history: list[Snapshot] = field(default_factory=list)  # for Undo
    future: list[Snapshot] = field(default_factory=list)  # for Redo
    name: str = ""  # what the user calls it; downloads are named after it
    changed: float = 0.0  # when, in seconds since 1970
    save_error: str | None = None  # why the last change is not on disk

    def __post_init__(self) -> None:
        self.name = self.name or _plain_name(self.filename)


def _plain_name(filename: str) -> str:
    """The name of a file without its folder and ending."""
    name = Path(filename).name
    return re.sub(r"(\.d2c)?\.(pdf|png|jpe?g|tiff?|bmp|webp|gif|heic|json)$", "", name, flags=re.I) or name or "Drawing"


JOBS: dict[str, Job] = {}
LOCK = threading.Lock()


def _store(job: Job, keep: bool = True) -> str:
    """Open a job. keep=False: only in memory, for a plan that is downloaded at once."""
    jid = uuid.uuid4().hex[:12]
    with LOCK:
        _keep_open(jid, job)
    if keep:
        _save(jid, job, new=True)
    return jid


def _keep_open(jid: str, job: Job) -> None:
    """Put a job last in line to be closed, and close the first ones when there are too many. Call it with LOCK held."""
    JOBS.pop(jid, None)
    JOBS[jid] = job
    for old in list(JOBS)[:-1]:
        if len(JOBS) <= MAX_JOBS:
            break
        if not (JOBS[old].agent and JOBS[old].agent["running"]):
            del JOBS[old]


def _facts(job: Job) -> dict:
    return {"name": job.name, "filename": job.filename, "title": job.title, "siblings": job.siblings, "page": job.opts.page,
            "changed": job.changed, "opened": time.time()}


def _save(jid: str, job: Job, new: bool = False) -> None:
    """Write the plan to disk, after every change. The work goes on if that fails; the page then says so."""
    job.changed = time.time()
    try:
        if job.prep is None:
            res, first = job.result, job.original or job.result.datum
        else:  # a traced drawing is saved as the plan it becomes with the first edit by hand
            copy = Snapshot.of(job)
            as_plan = Job(job.filename, copy.prep, copy.opts, copy.result)
            _take_over(as_plan)
            res, first = as_plan.result, as_plan.original
        saved.write(jid, _facts(job), res, first, new)
        job.save_error = None
    except Exception as e:
        job.save_error = f"{type(e).__name__}: {e}"


def _job(jid: str) -> Job:
    """An open drawing, or one opened again from disk."""
    with LOCK:
        job = JOBS.get(jid)
        if job is None:
            if not saved.exists(jid):
                raise HTTPException(404, "This drawing is not here any more. Upload it again.")
            try:
                facts, res, first = saved.read(jid)
            except Exception as e:
                raise HTTPException(422, f"This saved drawing could not be opened: {type(e).__name__}: {e}")
            job = Job(facts["filename"], None, Options(use_ai=False, page=facts.get("page", 0)), res, original=first, title=facts.get("title", ""),
                      siblings=facts.get("siblings", []), name=facts["name"], changed=facts["changed"])
        _keep_open(jid, job)
    return job


def _plans(job: Job) -> list[dict]:
    """The plans on the same sheet that still exist."""
    found = []
    for i, s in enumerate(job.siblings, 1):
        open_one = JOBS.get(s)
        try:
            title = open_one.title if open_one else saved.meta(s).get("title")
        except (OSError, ValueError):
            continue
        found.append({"id": s, "title": title or f"Plan {i}"})
    return found


def _attachment(name: str) -> dict:
    """The header that names a download, whatever letters the name has."""
    name = re.sub(r'[\x00-\x1f/\\:*?"<>|]+', "_", name)
    plain = name.encode("ascii", "replace").decode().replace("?", "_")
    return {"Content-Disposition": f"attachment; filename=\"{plain}\"; filename*=UTF-8''{quote(name)}"}


def _r(v: float) -> float:
    return round(float(v), 1)


def overlay(res: Result) -> dict:
    """The reconstructed plan in page pixels, per layer, for drawing over the scan."""
    plan = res.plan
    px = lambda p: [_r(c) for c in res.to_px(*p)]
    layers: dict[str, list] = {c.value: [] for c in Category}

    cuts = unary_union([o.cut(plan.wall(o.wall)) for o in plan.openings]) if plan.openings else None
    ext, inner = wall_solids(plan.walls)
    for solid, cat in ((ext, Category.WALL_EXT), (inner, Category.WALL_INT)):
        if cuts is not None:
            solid = solid.difference(cuts)
        for poly in iter_polygons(solid):
            rings = [[px(c) for c in poly.exterior.coords]] + [[px(c) for c in h.coords] for h in poly.interiors]
            layers[cat.value].append({"type": "poly", "rings": rings})

    for o in plan.openings:
        wall = plan.wall(o.wall)
        if o.kind == "door":
            hinge, leaf, closed = door_symbol(wall, o)
            r = math.dist(hinge, leaf) / res.scale.mean
            frames = [[px(pt) for pt in rect] for rect in door_frames(wall, o)]
            layers[Category.DOOR.value].append({"type": "door", "hinge": px(hinge), "leaf": px(leaf),
                                                "closed": px(closed), "r": _r(r), "width": o.width, "frames": frames})
        elif o.kind == "window":
            layers[Category.WINDOW.value].append({"type": "lines", "segs": [[px(p), px(q)] for p, q in window_symbol(wall, o)],
                                                  "width": o.width})
        elif o.kind == "sliding_door":
            layers[Category.DOOR.value].append({"type": "lines", "segs": [[px(p), px(q)] for p, q in sliding_door_symbol(wall, o)],
                                                "width": o.width})
        elif o.kind == "garage_door":
            layers[Category.DOOR.value].append({"type": "lines", "segs": [[px(p), px(q)] for p, q in garage_door_symbol(wall, o)],
                                                "width": o.width})

    for room in plan.rooms:
        poly = Polygon(room.polygon)
        c = poly.representative_point()
        layers[Category.ROOM.value].append({"type": "room", "ring": [px(p) for p in room.polygon], "name": room.name,
                                            "area": round(poly.area / 1e6, 1), "at": px((c.x, c.y))})
    for t in plan.texts:
        layers[Category.TEXT.value].append({"type": "text", "text": t.text, "at": px(t.pos),
                                            "size": _r(t.height / res.scale.mean), "angle": t.angle})
    layers[Category.OTHER.value] = [{"type": "lines", "segs": [[px(p) for p in pl] for pl in plan.lines]}] if plan.lines else []
    if res.direct:  # those that are not in the DXF too, so that they can be switched on
        drawn = [(d.chain(), d) for d in dimensions(res.datum, plan)]
    else:
        drawn = [(chain, None) for chain in plan.dims]
    for chain, d in drawn:
        p, q = chain.points[0], chain.points[-1]
        off = chain.offset
        across = 1 if abs(p[1] - q[1]) < 1e-6 else 0
        layers[Category.DIMENSION.value].append({
            "type": "dim", "id": chain.id, "shown": d.shown if d else True, "constraint": d and d.constraint, "role": d and d.role,
            "mm": math.dist(p, q), "ends": sorted((p[1 - across], q[1 - across])), "across": across, "text": chain.text, "line": p[across] + off[across],
            "span": list(d.span) if d else [p[across]] * 2, "p": px((p[0] + off[0], p[1] + off[1])), "q": px((q[0] + off[0], q[1] + off[1])),
            "e1": [px(p), px((p[0] + off[0], p[1] + off[1]))], "e2": [px(q), px((q[0] + off[0], q[1] + off[1]))],
            "label": f"{round(math.dist(p, q)):,}".replace(",", " ")})
    return layers


def _datum_summary(res: Result) -> dict | None:
    dm = res.datum
    if dm is None:
        return None
    sc = dm.solve_cache or solve_datum(dm)
    return {
        "schema_version": dm.schema_version,
        "profile": dm.profile,
        "axes_count": len(dm.axes),
        "walls_count": len(dm.walls),
        "free_walls_count": len(dm.free_walls),
        "solve_ms": round(sc.solve_ms, 2),
        "rank_hard": sc.rank_hard,
        "total_vars": sc.total_vars,
        "remaining_dof": sc.remaining_dof,
        "max_hard_residual_mm": round(max((abs(v) for v in sc.constraint_residuals_mm.values()), default=0.0), 2),
        "direct": res.direct,
        "marks": [{**m, "at": [_r(v) for v in dm.transform.to_px(*m["at"])],
                   **({"to": [_r(v) for v in dm.transform.to_px(*m["to"])]} if "to" in m else {})}
                  for m in marks(dm)] if res.direct else [],
        "conflicts": [
            {"constraint_ids": list(c.constraint_ids), "max_residual_mm": round(c.max_residual_mm, 2), "message": c.message}
            for c in sc.conflicts
        ],
        "thickness_violations": list(sc.thickness_violations),
        "thickness_classes": [
            {
                "id": tc.id,
                "role": tc.role,
                "value_mm": round(tc.thickness_mm, 1),
                "status": sc.class_status.get(tc.id, "image_anchored"),
            }
            for tc in dm.thickness_classes.values()
        ],
        "merge_report": [
            {"axis": aid, "shifts_mm": [round(s, 1) for s in ax.merge_shifts_mm]}
            for aid, ax in dm.axes.items()
            if ax.merge_shifts_mm
        ],
        "axes": [
            {
                "id": aid,
                "orientation": ax.orientation,
                "pos_mm": round(ax.pos_mm, 1),
                "px": _r(
                    dm.transform.to_px(ax.pos_mm, 0.0)[0]
                    if ax.orientation == "v"
                    else dm.transform.to_px(0.0, ax.pos_mm)[1]
                ),
                "status": sc.axis_status.get(aid, "image_anchored"),
                "walls": [w.id for w in dm.walls.values() if w.axis_id == aid],
            }
            for aid, ax in sorted(dm.axes.items(), key=lambda kv: (kv[1].orientation, kv[1].pos_mm))
        ],
        "constraints": [
            {
                "id": cid,
                "kind": dc.kind,
                "orientation": dc.orientation,
                "priority": dc.priority,
                "construction": dc.construction,
                "derived": dc.derived,
                "values_mm": [round(v, 1) for v in dc.values_mm],
                "stops_label": " → ".join(
                    f"{s.target_id}.{s.face}" if s.kind in ("wall_face", "wall_end") else s.target_id for s in dc.stops
                ),
                "residual_mm": round(sc.constraint_residuals_mm.get(cid, sc.reference_residuals_mm.get(cid, 0.0)), 2),
                "source": dc.provenance.source,
                "confidence": round(dc.provenance.confidence, 2),
            }
            for cid, dc in dm.constraints.items()
        ],
    }


def _items(res: Result) -> dict:
    """What can be selected and changed by hand, in mm (y up). Wall ends are where the wall is seen to end."""
    dm, walls = res.datum, []
    met = joints(dm) if dm is not None else {}
    for w in res.plan.walls:
        (ax, ay), (bx, by), (ux, uy) = w.a, w.b, w.direction
        angled = w.id in dm.free_walls if dm is not None else not w.ortho
        past = 0.0 if angled else w.thickness / 2
        span = dm.walls.get(w.id) if dm is not None else None
        walls.append({"id": w.id, "a": [ax - ux * past, ay - uy * past], "b": [bx + ux * past, by + uy * past], "thickness": w.thickness,
                      "exterior": w.exterior, "way": "a" if angled else "h" if abs(ux) > abs(uy) else "v",
                      "axis": span.axis_id if span else None,
                      "joints": [j and {"wall": j[0], "corner": j[1]} for j in met.get(w.id, [None, None])]})
    openings = []
    for o in res.plan.openings:
        wall = res.plan.wall(o.wall)
        openings.append({"id": o.id, "wall": o.wall, "kind": o.kind, "width": o.width, "at": wall.point_at(o.offset),
                         "along": wall.direction, "thickness": wall.thickness})
    fixtures = dm.fixtures.values() if res.direct else res.scene.fixtures.values() if res.scene is not None else ()
    shapes = as_scene(dm).fixtures if res.direct else res.scene.fixtures if res.scene is not None else {}
    return {"height": res.page.gray.shape[0], "walls": walls, "openings": openings,
            "fixtures": [{"id": f.id, "kind": f.kind, "length": f.length_mm, "depth": f.depth_mm,
                          "ring": [list(p) for p in shapes[f.id].outline_polygon().exterior.coords[:-1]]} for f in fixtures]}


def _agent_blocked(job: Job) -> str | None:
    """Why the AI agent can not work on this plan, if it can not."""
    if job.prep is None and not job.result.page.ink.any():
        return "A saved plan holds no picture of the drawing, so there is nothing to compare it with. Read the drawing again to use the agent."
    return None


def _not_while_agent_works(job: Job) -> None:
    if job.agent and job.agent["running"]:
        raise HTTPException(409, "The AI agent is working on this plan. Wait until it is done; its result would replace your change.")


def summary(jid: str, job: Job) -> dict:
    res = job.result
    plan = res.plan
    H, W = res.page.gray.shape
    counts = {
        Category.WALL_EXT.value: sum(w.exterior for w in plan.walls),
        Category.WALL_INT.value: sum(not w.exterior for w in plan.walls),
        Category.DOOR.value: sum(o.kind in ("door", "sliding_door", "garage_door") for o in plan.openings),
        Category.WINDOW.value: sum(o.kind == "window" for o in plan.openings),
        Category.ROOM.value: len(plan.rooms),
        Category.TEXT.value: len(plan.texts),
        Category.DIMENSION.value: len(plan.dims),
        Category.OTHER.value: len(plan.lines),
    }
    residual_info = None
    if res.scene is not None and plan.walls:
        residual_info = compute_residual(res.scene, res, include_masks=False).to_dict()
    return {
        "id": jid,
        "filename": job.filename,
        "name": job.name,
        "save_error": job.save_error,
        "traced": job.prep is not None,
        "agent_blocked": _agent_blocked(job),
        "plans": _plans(job),
        "width": W,
        "height": H,
        "pages": res.page.pages,
        "page": job.opts.page,
        "layers": [{"key": c.value, "name": DEFAULT_LAYERS[c], "count": counts.get(c.value, 0)}
                   for c in (Category.WALL_EXT, Category.WALL_INT, Category.DOOR, Category.WINDOW, Category.ROOM,
                             Category.DIMENSION, Category.TEXT, Category.OTHER)],
        "scale": {"sx": res.scale.sx, "sy": res.scale.sy, "source": res.scale.source,
                  "confidence": res.scale.confidence, "notes": res.scale.notes},
        "style": res.walls.style,
        "skew": round(res.page.skew_deg, 2),
        "rotation_deg": res.page.rotation_deg,
        "dewarped": res.page.dewarped,
        "can_undo": len(job.history) > 0,
        "can_redo": len(job.future) > 0,
        "changed": job.prep is None and job.original is not None and job.original.to_dict(False) != res.datum.to_dict(False),
        "walls_meta": [
            {"id": w.id, "a": [_r(c) for c in res.to_px(*w.a)], "b": [_r(c) for c in res.to_px(*w.b)],
             "thickness": w.thickness, "exterior": w.exterior}
            for w in plan.walls
        ],
        "items": _items(res),
        "dim_style": asdict(plan.dim_style),
        "ai": {"enabled": job.opts.use_ai, "ok": res.ai is not None, "error": res.ai_error,
               "drawing_type": (res.ai or {}).get("drawing_type"), "notes": (res.ai or {}).get("notes")},
        "rooms": [{"name": r.name, "area": round(Polygon(r.polygon).area / 1e6, 1),
                   "at": [_r(c) for c in res.to_px(*Polygon(r.polygon).representative_point().coords[0])]} for r in plan.rooms],
        "solver": res.solve_report.to_dict() if res.solve_report is not None else None,
        "datum": _datum_summary(res),
        "residual": residual_info,
        "warnings": res.warnings,
        "timings": {k: round(v, 1) for k, v in res.timings.items()},
        "overlay": overlay(res),
    }


@app.get("/")
def index():
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    # A new address for a new script also gets round copies that browsers kept from before they had to ask.
    for name in ("edit.js", "tools.js"):
        version = hashlib.sha256((STATIC / name).read_bytes()).hexdigest()[:12]
        page = page.replace(f"/static/{name}", f"/static/{name}?v={version}")
    return HTMLResponse(page, headers={"Cache-Control": "no-cache"})


@app.get("/plan")
def redesign_plan():
    p = Path(__file__).resolve().parents[3] / "docs" / "parametric-redesign-plan.html"
    if not p.exists():
        raise HTTPException(404, "Redesign plan HTML not found.")
    return FileResponse(p)


@app.get("/api/status")
def status():
    agy_st = agent_agy.status()
    cc_st = agent_cc.status()
    default_backend = "agy-neon" if agy_st["available"] else ("claude-code" if cc_st["available"] else "api")
    return {"readers": readers.available(), "ai_available": ai.available(), "claude_code": cc_st, "agy": agy_st, "default_backend": default_backend}


@app.get("/api/feedback")
def feedback_reports(limit: int = 10):
    """Recent agent developer-feedback reports (tool/API shortcomings, suggestions, pipeline issues)."""
    return {"runs": latest_feedback(limit=max(1, min(50, limit)))}


@app.post("/api/convert")
async def convert(file: UploadFile = File(...), use_ai: bool = Form(True), page: int = Form(0), reader: str = Form("")):
    """reader: a model from /api/status to read the sheet with; empty traces the lines on this computer."""
    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty file.")
    if (file.filename or "").lower().endswith(".json"):
        return await run_in_threadpool(_open_saved, data, file.filename)
    if reader:
        if reader not in {r["spec"] for r in readers.available()}:
            raise HTTPException(400, f"The reader {reader!r} is not available on this computer.")
        return await run_in_threadpool(_read_with_ai, data, file.filename or "drawing.png", page, reader)
    opts = Options(use_ai=use_ai, page=page)
    try:
        prep = await run_in_threadpool(prepare, data, file.filename or "upload", opts)
        res = await run_in_threadpool(analyze_prepared, prep, opts)
    except Exception as e:
        raise HTTPException(422, f"Could not read this file as a drawing: {e}")
    job = Job(file.filename or "drawing", prep, opts, res)
    return summary(_store(job), job)


def _open_saved(data: bytes, filename: str) -> dict:
    try:
        dm = DatumModel.from_json(data.decode("utf-8-sig"))
        if not dm.walls and not dm.free_walls:
            raise ValueError("it holds no walls")
        res = result_from_datum(dm)
    except Exception as e:
        raise HTTPException(422, f"This is not a saved plan (.d2c.json) that can be opened: {type(e).__name__}: {e}")
    name = _plain_name(filename)
    job = Job(name, None, Options(use_ai=False), res, original=deepcopy(res.datum))
    return summary(_store(job), job)


def _read_with_ai(data: bytes, filename: str, page: int, reader: str) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"sheet{Path(filename).suffix.lower() or '.png'}"
        path.write_bytes(data)
        try:
            pages = page_count(path)
            reading = read_sheet(path, readers.open_model(reader), min(page, pages - 1))
        except Exception as e:
            raise HTTPException(422, f"The AI reader could not read this sheet: {e}")
    if not reading.plans:
        kinds = ", ".join(sorted({d["kind"].replace("_", " ") for d in reading.drawings})) or "nothing"
        raise HTTPException(422, "; ".join(reading.failures) or f"No floor plan on this sheet. It shows: {kinds}.")
    jobs = []
    for i, plan in enumerate(reading.plans, 1):
        res = to_result(plan, filename)
        res.page.pages = pages
        res.warnings += reading.failures
        jobs.append(Job(filename, None, Options(page=page), res, original=deepcopy(res.datum), title=plan.title))
        if len(reading.plans) > 1:
            jobs[-1].name += f" - {plan.title or f'Plan {i}'}"
    ids = [_store(j) for j in jobs]
    if len(ids) > 1:
        for jid, j in zip(ids, jobs):
            j.siblings = ids
            _save(jid, j)
    return summary(ids[0], jobs[0])


class GivenWall(BaseModel):
    a: tuple[FiniteFloat, FiniteFloat]
    b: tuple[FiniteFloat, FiniteFloat]
    thickness: float = Field(ge=10, le=2000)
    exterior: bool = False


class GivenOpening(BaseModel):
    """A door or window in one of the given walls. at: from the wall's a to the middle of the opening."""

    wall: int = Field(ge=0)
    kind: Literal["door", "window", "sliding_door", "garage_door", "opening"]
    at: FiniteFloat
    width: float = Field(ge=100, le=10000)
    swing: Literal[1, -1] = 1  # doors: 1 opens to the left of a -> b, -1 to the right
    hinge_at_start: bool = True  # doors: hung on the side nearer a


class GivenRoom(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    at: tuple[FiniteFloat, FiniteFloat]  # any point in the room


class GivenPlan(BaseModel):
    """In mm, y up. Walls as from_walls.py describes them; lines are other linework, such as curves."""

    name: str = Field("plan", max_length=200)
    walls: list[GivenWall] = Field(min_length=1, max_length=500)
    lines: list[list[tuple[FiniteFloat, FiniteFloat]]] = Field([], max_length=2000)
    openings: list[GivenOpening] = Field([], max_length=500)
    rooms: list[GivenRoom] = Field([], max_length=200)
    keep: bool = True  # among the saved drawings; False when it is only made to be downloaded


@app.post("/api/plan")
def given_plan(given: GivenPlan):
    """Open a plan another program has the walls of. The answer's id works with every /api/jobs address, and /?job=<id>
    shows the plan here."""
    walls = [Wall(f"W{i}", w.a, w.b, w.thickness, w.exterior) for i, w in enumerate(given.walls)]
    if any(math.dist(w.a, w.b) < 10 for w in walls):
        raise HTTPException(422, "A wall is shorter than 10 mm.")
    if any(o.wall >= len(walls) or not o.width / 2 - 1 <= o.at <= walls[o.wall].length - o.width / 2 + 1 for o in given.openings):
        raise HTTPException(422, "A door or window is not inside its wall.")
    openings = [Opening(f"O{i}", o.kind, f"W{o.wall}", o.at, o.width, o.swing, o.hinge_at_start) for i, o in enumerate(given.openings)]
    rooms = [(" ".join(r.name.split()), r.at) for r in given.rooms]
    lines = [line for line in given.lines if len(line) > 1]
    if max(abs(v) for pts in [(w.a, w.b) for w in walls] + lines for p in pts for v in p) > 1e6:
        raise HTTPException(422, "The plan is larger than a kilometre.")
    name = " ".join(given.name.split())[:120] or "Plan"
    try:
        res = result_from_datum(plan_from_walls(walls, lines, name, openings, rooms))
    except Exception as e:
        raise HTTPException(422, f"These walls could not be turned into a plan: {type(e).__name__}: {e}")
    job = Job(name, None, Options(use_ai=False), res, original=deepcopy(res.datum), name=name)
    return {"id": _store(job, given.keep), "walls": len(res.plan.walls), "rooms": len(res.plan.rooms),
            "openings": len(res.plan.openings), "warnings": res.warnings}


class Calibration(BaseModel):
    p1: tuple[float, float]
    p2: tuple[float, float]
    mm: float


@app.post("/api/jobs/{jid}/calibrate")
async def calibrate(jid: str, cal: Calibration):
    job = _job(jid)
    _not_while_agent_works(job)
    d = math.dist(cal.p1, cal.p2)
    if d < 5 or cal.mm <= 0:
        raise HTTPException(400, "Pick two points further apart and enter a positive distance.")
    if job.prep is None:
        def rescale() -> None:
            _push_history(job)
            tr = job.result.datum.transform
            release(job.result.datum)
            job.result.datum.rescale(cal.mm / d / tr.mean_scale)
            constrain(job.result.datum)
            tr.scale_source = "user"
            job.result.scale.source, job.result.scale.confidence = "user", 1.0
            sync_from_datum(job.result)
            _save(jid, job)

        await run_in_threadpool(rescale)
        return summary(jid, job)
    opts = Options(use_ai=job.opts.use_ai, page=job.opts.page, user_scale={"mm_per_px": cal.mm / d},
                   params=job.opts.params)
    _push_history(job)
    job.result = await run_in_threadpool(analyze_prepared, job.prep, opts)
    job.opts = opts
    await run_in_threadpool(_save, jid, job)
    return summary(jid, job)


@app.post("/api/jobs/{jid}/reset-scale")
async def reset_scale(jid: str):
    job = _job(jid)
    _not_while_agent_works(job)
    if job.prep is None:
        _push_history(job)
        pages = job.result.page.pages
        job.result = await run_in_threadpool(result_from_datum, deepcopy(job.original), job.result.page.gray)
        job.result.page.pages = pages
        await run_in_threadpool(_save, jid, job)
        return summary(jid, job)
    opts = Options(use_ai=job.opts.use_ai, page=job.opts.page, params=job.opts.params)
    _push_history(job)
    job.result = await run_in_threadpool(analyze_prepared, job.prep, opts)
    job.opts = opts
    await run_in_threadpool(_save, jid, job)
    return summary(jid, job)


@app.get("/api/jobs/{jid}")
def get_job(jid: str):
    return summary(jid, _job(jid))


@app.get("/api/drawings")
def drawings():
    """The saved drawings, the last used first."""
    return {"drawings": saved.recent()}


@app.get("/api/drawings/{jid}/thumb.png")
def drawing_thumb(jid: str):
    if not saved.exists(jid):
        raise HTTPException(404, "No such drawing.")
    return FileResponse(saved.folder(jid) / "thumb.png", headers={"Cache-Control": "no-cache"})


@app.post("/api/drawings/{jid}/open")
def open_drawing(jid: str):
    """Open a saved drawing and put it first in the list."""
    job = _job(jid)
    try:
        saved.write_meta(jid, {**saved.meta(jid), "opened": time.time()})
    except (OSError, ValueError):
        pass  # only its place in the list
    return summary(jid, job)


class Name(BaseModel):
    name: str


@app.post("/api/drawings/{jid}/rename")
def rename_drawing(jid: str, req: Name):
    name = " ".join(req.name.split())[:120]
    if not name:
        raise HTTPException(400, "Give the drawing a name.")
    job = _job(jid)
    try:
        saved.write_meta(jid, {**saved.meta(jid), "name": name})
    except (OSError, ValueError) as e:
        raise HTTPException(500, f"The name could not be saved: {e}")
    job.name = name
    return {"id": jid, "name": name}


@app.post("/api/drawings/{jid}/copy")
def copy_drawing(jid: str, req: Name):
    """Save the plan as it is now under another name, and go on with the copy."""
    name = " ".join(req.name.split())[:120]
    if not name:
        raise HTTPException(400, "Give the copy a name.")
    job = _job(jid)
    _not_while_agent_works(job)
    was = Snapshot.of(job)
    copy = Job(job.filename, was.prep, was.opts, was.result, original=deepcopy(was.original), name=name)
    return summary(_store(copy), copy)


@app.delete("/api/drawings/{jid}")
def delete_drawing(jid: str):
    with LOCK:
        job = JOBS.get(jid)
        if job:
            _not_while_agent_works(job)
        elif not saved.exists(jid):
            raise HTTPException(404, "No such drawing.")
        JOBS.pop(jid, None)
        if saved.exists(jid):
            saved.delete(jid)
    return {"deleted": jid}


def _agent_thread(jid: str, job: Job, backend: str) -> None:
    state = job.agent
    session = None

    def on_event(e: dict) -> None:
        if e["type"] == "tool":  # keep the log readable: tool name plus its key arguments
            if e["name"] == "report_issue" and isinstance(e.get("input"), dict):
                state.setdefault("issues", []).append(dict(e["input"]))
            e = {"type": "tool", "name": e["name"], "input": {k: v for k, v in e["input"].items() if k != "actions"},
                 "actions": len(e["input"].get("actions", []))}
        state["events"].append(e)
        if session.result is not None and e["type"] in ("result", "turn"):
            # Edits change a plan in place, so the page gets a copy that stays whole while it is drawn.
            job.result = deepcopy(session.result) if session.corrects else session.result  # the page shows each new reconstruction as it arrives
            state["version"] += 1
        if e["type"] == "done":
            state.update(
                summary=e["summary"],
                quality=e["quality"],
                cost_usd=e["cost_usd"],
                tool_feedback=e.get("tool_feedback"),
            )
            if e.get("issues"):
                state["issues"] = list(e["issues"])

    before = Snapshot(job.prep, job.original, job.opts, job.result)  # the agent works on a copy
    try:
        session = (Session.for_plan(job.result) if job.prep is None
                   else Session(job.prep, params=deepcopy(job.opts.params), user_scale=job.opts.user_scale))
        if backend == "api":  # the MCP server of the other backends keeps its own feedback log
            session.feedback = FeedbackLog(job.filename, "api")
        prep = session.prep
        if backend == "claude-code":
            agent_cc.run_agent_claude_code(prep, on_event, session=session, drawing=job.filename)
        elif backend == "agy-neon":
            agent_agy.run_agent_agy(prep, on_event, session=session, model="gemini-4-neon-high", drawing=job.filename)
        elif backend == "agy-neon-xhigh":
            agent_agy.run_agent_agy(prep, on_event, session=session, model="gemini-4-neon-xhigh", drawing=job.filename)
        else:
            run_agent(prep, on_event, session=session)
        job.result = session.result
        job.opts = Options(use_ai=job.opts.use_ai, page=job.opts.page, user_scale=session.user_scale,
                           params=session.params)
    except Exception as e:
        state["events"].append({"type": "error", "text": f"{type(e).__name__}: {e}"})
    finally:
        was = before.result
        if job.result is not was and (job.prep is not None or job.result.datum.to_dict(False) != was.datum.to_dict(False)):
            _push_history(job, before)  # one Undo takes back the whole run
            _save(jid, job)
        fb = session and (session.feedback.dir if session.feedback else getattr(session, "feedback_dir", None))
        state["feedback_dir"] = str(fb) if fb else None
        state["running"] = False
        state["version"] += 1


@app.post("/api/jobs/{jid}/agent")
def start_agent(jid: str, backend: str = "agy-neon"):
    """backend: "agy-neon" (default) | "agy-neon-xhigh" | "claude-code" | "api"."""
    job = _job(jid)
    if _agent_blocked(job):
        raise HTTPException(400, _agent_blocked(job))
    if backend == "claude-code":
        st = agent_cc.status()
        if not st["available"]:
            raise HTTPException(400, f"Claude Code cannot be used: {st['reason']}.")
    elif backend in ("agy-neon", "agy-neon-xhigh"):
        st = agent_agy.status()
        if not st["available"]:
            raise HTTPException(400, f"Antigravity CLI cannot be used: {st['reason']}.")
    elif not ai.available():
        raise HTTPException(400, "No ANTHROPIC_API_KEY configured.")
    if job.agent and job.agent["running"]:
        raise HTTPException(409, "The agent is already working on this drawing.")
    job.agent = {"running": True, "events": [], "version": 0, "summary": None, "quality": None,
                 "cost_usd": None, "tool_feedback": None, "issues": [], "backend": backend}
    threading.Thread(target=_agent_thread, args=(jid, job, backend), daemon=True).start()
    return {"started": True, "backend": backend}


@app.get("/api/jobs/{jid}/agent")
def agent_status(jid: str, since: int = 0):
    job = _job(jid)
    st = job.agent or {"running": False, "events": [], "version": 0}
    return {"running": st["running"], "events": st["events"][since:], "next": len(st["events"]),
            "version": st["version"], "summary": st.get("summary"), "quality": st.get("quality"),
            "cost_usd": st.get("cost_usd"), "tool_feedback": st.get("tool_feedback"),
            "issues": st.get("issues", []), "backend": st.get("backend"),
            "feedback_dir": st.get("feedback_dir")}


class EditRequest(BaseModel):
    actions: list[dict]


class DatumEditRequest(BaseModel):
    op: str
    id: str | None = None
    index: int = 0
    value: str | float | None = None
    priority: str | None = None
    delta_mm: float | None = None
    target_mm: float | None = None
    fixed: str = "start"  # the side of the building that stays in place: "start" (left, bottom) or "end" (right, top)


def _push_history(job: Job, was: Snapshot | None = None) -> None:
    job.history.append(was or Snapshot.of(job))
    del job.history[:-25]
    job.future.clear()


def _take_over(job: Job) -> None:
    """Make a traced drawing a plan that is edited directly and fully constrained, like one read by AI. Ids stay the same.
    Tracing it again would throw the edits away, so that is no longer offered; Undo brings it back."""
    res = job.result
    if res.datum is None:
        build_datum_model(res, filename=job.filename, extract_chains=True)
    dm = res.datum
    if res.scene is not None and not dm.fixtures:  # the tracing agent's fixtures are only lines and texts in a traced plan
        rounded = lambda line: tuple((round(x), round(y)) for x, y in line)  # noqa: E731
        for f in res.scene.fixtures.values():
            drawn = {rounded(line) for line in f.polylines()}
            dm.lines = [line for line in dm.lines if rounded(line) not in drawn]
            dm.texts = [t for t in dm.texts if not f.label or t.text != f.label or not f.outline_polygon().buffer(1).contains(Point(t.pos))]
            dm.fixtures[f.id] = DatumFixture(f.id, f.kind, f.pos_mm, f.angle_deg, f.length_mm, f.depth_mm, "left" if f.side > 0 else "right",
                                             f.count, f.label, f.host_wall_id, layer=dm.layer_name("fixture"))
    # A traced plan follows its printed dimensions only when some of them are certain; it must not jump because of this edit.
    follows = any(c.priority == "hard" for c in dm.constraints.values())
    for c in dm.constraints.values():
        if c.priority == "soft":
            c.priority = "hard" if follows else "reference"
    constrain(dm)
    res.direct = True
    sync_from_datum(res)
    job.prep, job.original = None, deepcopy(dm)


@app.post("/api/jobs/{jid}/edit")
async def edit_job(jid: str, req: EditRequest):
    """Change walls, openings, fixtures, rooms or constraints. The first such edit takes a traced drawing over, see _take_over()."""
    job = _job(jid)
    _not_while_agent_works(job)

    def _run():
        was = Snapshot.of(job)
        try:
            if not job.result.direct and any(a.get("op") not in DATUM_EDIT_OPS for a in req.actions):
                _take_over(job)
            notes = apply_edits(job.result, req.actions, by="user", filename=job.filename)
        except BaseException:
            was.back(job)
            raise
        if notes and all("NOT done" in n for n in notes):
            was.back(job)
        else:
            _push_history(job, was)
            _save(jid, job)
        return notes

    notes = await run_in_threadpool(_run)
    out = summary(jid, job)
    out["edit_notes"] = notes
    return out


def _parse_degrees(text: str) -> float | None:
    try:
        return float(str(text).strip().removesuffix("°").replace(",", "."))
    except ValueError:
        return None


def _edit_constraints(res: Result, req: DatumEditRequest) -> str:
    """A changed dimension or thickness on a plan that is edited directly. It stays fully constrained."""
    dm = res.datum
    cid = f"K_{req.id}" if req.op == "set_thickness_class" else req.id
    if cid not in dm.constraints:
        raise HTTPException(404, f"Unknown constraint '{req.id}'.")
    c = dm.constraints[cid]
    if req.op in ("set_constraint_value", "set_thickness_class"):
        value = (_parse_degrees if c.kind == "angle" else parse_length_mm)(req.value) if req.value is not None else None
        if value is None:
            raise HTTPException(400, f"Could not parse {'angle' if c.kind == 'angle' else 'length'} '{req.value}'.")
        note = set_dimension(dm, cid, value, req.fixed)
    elif req.op == "delete_constraint" and not c.construction:
        release(dm)
        del dm.constraints[cid]
        constrain(dm)
        note = f"Deleted dimension {cid}"
    else:
        raise HTTPException(400, "This can't be changed on a fully constrained plan.")
    sync_from_datum(res)
    return note


@app.post("/api/jobs/{jid}/datum/edit")
async def datum_edit(jid: str, req: DatumEditRequest):
    """Live parametric editing of datum constraints, axis positions, and thickness classes."""
    job = _job(jid)
    _not_while_agent_works(job)

    def _run() -> str:
        res = job.result
        if res.datum is None:
            build_datum_model(res, filename=job.filename, extract_chains=True)
        dm = res.datum
        assert dm is not None
        op = req.op
        if res.direct:
            was = Snapshot.of(job)
            try:
                note = _edit_constraints(res, req)
            except EditError as e:
                raise HTTPException(400, f"Not done: {e}.")
            _push_history(job, was)
            return note
        _push_history(job)
        if op == "set_constraint_value":
            if not req.id or req.id not in dm.constraints:
                raise HTTPException(404, f"Unknown constraint '{req.id}'.")
            dc = dm.constraints[req.id]
            if req.value is None:
                raise HTTPException(400, "Missing value.")
            val_mm = parse_length_mm(req.value)
            if val_mm is None or val_mm <= 0:
                raise HTTPException(400, f"Could not parse length '{req.value}'.")
            idx = int(req.index)
            if not (0 <= idx < len(dc.values_mm)):
                raise HTTPException(400, f"Segment index {idx} out of range for {req.id}.")
            old = dc.values_mm[idx]
            dc.values_mm[idx] = float(val_mm)
            if dc.priority == "reference":
                dc.priority = "hard"
            dc.provenance = Provenance("user", confidence=1.0)
            sync_from_datum(res)
            return f"Updated {req.id}[{idx}]: {old:.0f} → {val_mm:.0f} mm"
        if op == "set_constraint_priority":
            if not req.id or req.id not in dm.constraints:
                raise HTTPException(404, f"Unknown constraint '{req.id}'.")
            if req.priority not in ("hard", "soft", "reference"):
                raise HTTPException(400, f"Invalid priority '{req.priority}'.")
            dm.constraints[req.id].priority = req.priority
            sync_from_datum(res)
            return f"Set {req.id} priority to {req.priority}"
        if op == "delete_constraint":
            if not req.id or req.id not in dm.constraints:
                raise HTTPException(404, f"Unknown constraint '{req.id}'.")
            del dm.constraints[req.id]
            sync_from_datum(res)
            return f"Deleted constraint {req.id}"
        if op == "move_axis":
            if not req.id or req.id not in dm.axes:
                raise HTTPException(404, f"Unknown axis '{req.id}'.")
            ax = dm.axes[req.id]
            old = ax.pos_mm
            if req.target_mm is not None:
                ax.pos_mm = float(req.target_mm)
            elif req.delta_mm is not None:
                ax.pos_mm += float(req.delta_mm)
            else:
                raise HTTPException(400, "Provide target_mm or delta_mm.")
            ax.evidence_px = (
                dm.transform.to_px(ax.pos_mm, 0.0)[0]
                if ax.orientation == "v"
                else dm.transform.to_px(0.0, ax.pos_mm)[1]
            )
            ax.provenance = Provenance("user", confidence=1.0)
            sync_from_datum(res)
            return f"Moved axis {req.id}: {old:.0f} → {ax.pos_mm:.0f} mm"
        if op == "set_thickness_class":
            if not req.id or req.id not in dm.thickness_classes:
                raise HTTPException(404, f"Unknown thickness class '{req.id}'.")
            if req.value is None:
                raise HTTPException(400, "Missing thickness value.")
            val_mm = parse_length_mm(req.value)
            if val_mm is None or val_mm <= 0:
                raise HTTPException(400, f"Invalid thickness '{req.value}'.")
            tc = dm.thickness_classes[req.id]
            old = tc.thickness_mm
            tc.thickness_mm = float(val_mm)
            tc.locked = True
            tc.provenance = Provenance("user", confidence=1.0)
            sync_from_datum(res)
            return f"Updated thickness {req.id}: {old:.0f} → {val_mm:.0f} mm"
        raise HTTPException(400, f"Unknown datum edit op '{op}'.")

    note = await run_in_threadpool(_run)
    await run_in_threadpool(_save, jid, job)
    out = summary(jid, job)
    out["datum_note"] = note
    return out


async def _step(jid: str, name: Literal["undo", "redo"]) -> dict:
    job = _job(jid)
    _not_while_agent_works(job)
    take, give = (job.history, job.future) if name == "undo" else (job.future, job.history)
    if not take:
        raise HTTPException(400, f"Nothing to {name}.")

    def _run():
        give.append(Snapshot.of(job))
        take.pop().back(job)
        _save(jid, job)

    await run_in_threadpool(_run)
    return summary(jid, job)


@app.post("/api/jobs/{jid}/undo")
async def undo_job(jid: str):
    """Take back the last edit."""
    return await _step(jid, "undo")


@app.post("/api/jobs/{jid}/redo")
async def redo_job(jid: str):
    """Do the edit again that Undo took back."""
    return await _step(jid, "redo")


@app.get("/api/jobs/{jid}/image.png")
def image(jid: str):
    ok, png = cv2.imencode(".png", _job(jid).result.page.gray)
    return Response(png.tobytes(), media_type="image/png", headers={"Cache-Control": "max-age=3600"})


@app.get("/api/jobs/{jid}/residual.png")
def residual_image(jid: str):
    """Full-resolution explain-away diff (green=explained, red=unexplained ink, blue=phantom model)."""
    import numpy as np

    res = _job(jid).result
    if res.scene is None:
        res.scene = Scene.from_result(res)
    rep = compute_residual(res.scene, res, include_masks=True)
    base = (res.page.gray.astype(np.float32) * 0.25 + 190.0).astype(np.uint8)
    vis = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    vis[rep.explained_mask > 0] = (60, 175, 75)
    vis[rep.phantom_mask > 0] = (230, 110, 20)
    vis[rep.unexplained_mask > 0] = (35, 35, 235)
    ok, png = cv2.imencode(".png", vis)
    return Response(png.tobytes(), media_type="image/png", headers={"Cache-Control": "no-store"})


@app.get("/api/jobs/{jid}/drawing.{fmt}")
def drawing(jid: str, fmt: Literal["dxf", "dwg"], layers: str | None = None):
    job = _job(jid)
    fd, tmp_name = tempfile.mkstemp(suffix=f".{fmt}")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        plan = job.result.plan
        if layers is not None:  # export only the layers that are switched on
            on = set(layers.split(","))
            plan = deepcopy(plan)
            if "wall_ext" not in on and "wall_int" not in on:
                plan.walls, plan.openings = [], []
            else:
                plan.walls = [w for w in plan.walls if ("wall_ext" if w.exterior else "wall_int") in on]
                ids = {w.id for w in plan.walls}
                plan.openings = [o for o in plan.openings if o.wall in ids and (o.kind == "opening" or o.kind in on)]
            plan.rooms = plan.rooms if "room" in on else []
            plan.texts = plan.texts if "text" in on else []
            plan.lines = plan.lines if "other" in on else []
            plan.dims = plan.dims if "dimension" in on else []
        write_plan(plan, tmp)
        data = tmp.read_bytes()
    finally:
        tmp.unlink(missing_ok=True)
    return StreamingResponse(io.BytesIO(data), media_type="application/dxf" if fmt == "dxf" else "image/vnd.dwg",
                             headers=_attachment(f"{job.name}.{fmt}"))


@app.get("/api/jobs/{jid}/scene.d2c.json")
def datum_json(jid: str):
    """Download the portable parametric datum CAD scene (.d2c.json v1)."""
    job = _job(jid)
    res = job.result
    dm = res.datum if res.datum is not None else build_datum_model(res, filename=job.filename, extract_chains=True)
    data = dm.to_json(indent=2).encode("utf-8")
    return StreamingResponse(io.BytesIO(data), media_type="application/json",
                             headers=_attachment(f"{job.name}.d2c.json"))


@app.get("/api/jobs/{jid}/plan")
def plan_to_go_on_with(jid: str):
    """The plan in the form POST /api/plan takes it, for the whiteboard. page: how large the picture (image.png) is in mm; its
    lower left corner is at (0, 0). picture: whether there is anything on it."""
    job = _job(jid)
    res = job.result
    h, w = res.page.gray.shape
    return {"id": jid, "name": job.name, "title": job.title, "plans": _plans(job), **given_from_plan(res.plan),
            "page": [w * res.scale.sx, h * res.scale.sy], "picture": bool(res.page.gray.min() < 250),
            "scale": {"source": res.scale.source, "confidence": res.scale.confidence}, "warnings": res.warnings}


def _heights(res: Result, wall: str, door: str, sill: str, window: str) -> tuple[Heights, Heights]:
    """The heights asked for, and the usual ones of the plan's profile, which those left out get."""
    usual = default_heights(res.datum.profile if res.datum is not None else "generic")
    given = {}
    for name, text in {"wall": wall, "door": door, "sill": sill, "window": window}.items():
        if text.strip():
            given[name] = 0.0 if text.strip() == "0" else parse_length_mm(text)
            if given[name] is None:
                raise HTTPException(400, f"Could not read the height '{text}'.")
    heights = replace(usual, **given)
    if heights.problem():
        raise HTTPException(400, f"{heights.problem()}.")
    return heights, usual


@app.get("/api/jobs/{jid}/model.{fmt}")
def solid_model(jid: str, fmt: Literal["step", "sc"], wall: str = "", door: str = "", sill: str = "", window: str = ""):
    """Walls with their openings, and the floor, as a solid model: STEP for any CAD program, or a SolidCraft design. Heights as
    for the 3D view."""
    job = _job(jid)
    heights, _ = _heights(job.result, wall, door, sill, window)
    try:
        data = write_solid(job.result.plan, heights, fmt)
    except StepError as e:
        raise HTTPException(422, str(e)) from e
    return Response(data, media_type="model/step" if fmt == "step" else "application/octet-stream", headers=_attachment(f"{job.name}.{fmt}"))


@app.get("/api/jobs/{jid}/model3d")
def model3d(jid: str, wall: str = "", door: str = "", sill: str = "", window: str = ""):
    """The plan as triangles for the 3D view. A height that is left out gets the usual value of the plan's profile."""
    res = _job(jid).result
    dm = res.datum
    heights, usual = _heights(res, wall, door, sill, window)
    fixtures = [Fixture(f.id, f.kind, f.pos_mm, f.angle_deg, f.length_mm, f.depth_mm, 1 if f.side == "left" else -1, f.count)
                for f in dm.fixtures.values()] if dm is not None else []
    return {**build_model(res.plan, heights, fixtures), "usual": asdict(usual)}


def main() -> None:
    uvicorn.run(app, host="127.0.0.1", port=8765)


if __name__ == "__main__":
    main()
