"""Drawings kept on disk, so that they can be opened again after a restart of the web app.

One folder per drawing, named after its id:

    meta.json          name, when it was opened and changed, and what the plan itself does not hold
    plan.d2c.json      the plan as it is now
    first.d2c.json     the plan as it was first read, for "Use automatic scale"
    picture.png        the drawing the plan was read from; missing for plans opened from a .d2c.json
    thumb.png          a small picture for the list

The folder is $SCAN2CAD_DATA, or data/user/drawings in the repository, which git ignores.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import uuid
from pathlib import Path

import cv2
import numpy as np

from scan2cad.cad.convert import Result, result_from_datum
from scan2cad.cad.datum import DatumModel
from scan2cad.cad.plan import wall_solids
from scan2cad.cad.dxf import iter_polygons

_ID = re.compile(r"[0-9a-f]{12}")
THUMB = (360, 240)  # px, the most a thumbnail is wide and high


def root() -> Path:
    return Path(os.environ.get("SCAN2CAD_DATA") or Path(__file__).resolve().parents[3] / "data" / "user" / "drawings")


def folder(jid: str) -> Path:
    if not _ID.fullmatch(jid):
        raise FileNotFoundError(jid)
    return root() / jid


def exists(jid: str) -> bool:
    return bool(_ID.fullmatch(jid)) and (folder(jid) / "meta.json").is_file()


def _put(path: Path, data: bytes) -> None:
    """All or nothing: a crash or a full disk leaves the old file as it was."""
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _png(picture: np.ndarray) -> bytes:
    ok, data = cv2.imencode(".png", picture)
    if not ok:
        raise ValueError("the picture could not be written")
    return data.tobytes()


def thumbnail(res: Result) -> np.ndarray:
    """The part of the drawing that holds the plan, with its walls drawn in."""
    gray = res.page.gray
    H, W = gray.shape
    x0, y0, x1, y1 = 0, 0, W, H
    corners = np.array([res.to_px(*p) for w in res.plan.walls for p in (w.a, w.b)])
    if len(corners):
        (x0, y0), (x1, y1) = corners.min(0), corners.max(0)
        edge = 0.06 * max(x1 - x0, y1 - y0) + 10
        x0, y0 = (int(max(0, v - edge)) for v in (x0, y0))
        x1, y1 = int(min(W, x1 + edge)), int(min(H, y1 + edge))
        if x1 - x0 < 2 or y1 - y0 < 2:
            x0, y0, x1, y1 = 0, 0, W, H
    k = min(THUMB[0] / (x1 - x0), THUMB[1] / (y1 - y0), 1.0)
    size = (max(1, round((x1 - x0) * k)), max(1, round((y1 - y0) * k)))
    small = cv2.resize(gray[y0:y1, x0:x1], size, interpolation=cv2.INTER_AREA)
    out = cv2.cvtColor((small * 0.5 + 127).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    place = lambda ring: np.array([[(x - x0) * k, (y - y0) * k] for x, y in (res.to_px(*p) for p in ring)]).round().astype(np.int32)  # noqa: E731
    for solid in wall_solids(res.plan.walls):
        for poly in () if solid.is_empty else iter_polygons(solid):
            cv2.fillPoly(out, [place(poly.exterior.coords), *(place(h.coords) for h in poly.interiors)], (110, 118, 15), cv2.LINE_AA)
    return out


def write(jid: str, meta: dict, res: Result, first: DatumModel, new: bool = False) -> None:
    """Save a plan. Only a new one makes a folder, so a late save can't bring a deleted drawing back."""
    to = folder(jid)
    if new:
        to.mkdir(parents=True, exist_ok=True)
        if res.page.gray.min() < 250:
            _put(to / "picture.png", _png(res.page.gray))
    _put(to / "plan.d2c.json", res.datum.to_json(include_solve_cache=False).encode())
    _put(to / "first.d2c.json", first.to_json(include_solve_cache=False).encode())
    try:
        small = thumbnail(res)
    except Exception:  # only the picture in the list; the plan is what matters
        small = np.full((THUMB[1], THUMB[0]), 255, np.uint8)
    _put(to / "thumb.png", _png(small))
    write_meta(jid, {**meta, "warnings": res.warnings, "pages": res.page.pages, "scale_notes": res.scale.notes,
                     "scale_confidence": res.scale.confidence, "walls": len(res.plan.walls), "rooms": len(res.plan.rooms)})


def write_meta(jid: str, meta: dict) -> None:
    _put(folder(jid) / "meta.json", json.dumps(meta, ensure_ascii=False, indent=1).encode())


def meta(jid: str) -> dict:
    return json.loads((folder(jid) / "meta.json").read_text(encoding="utf-8"))


def read(jid: str) -> tuple[dict, Result, DatumModel]:
    """The saved facts, the plan as it was saved, and the plan as it was first read."""
    at, facts = folder(jid), meta(jid)
    gray = None
    if (at / "picture.png").exists():
        gray = cv2.imdecode(np.frombuffer((at / "picture.png").read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError("its picture is damaged")
    res = result_from_datum(DatumModel.load(at / "plan.d2c.json"), gray)
    res.warnings, res.page.pages = list(facts.get("warnings", res.warnings)), facts.get("pages", 1)
    res.scale.notes = facts.get("scale_notes", res.scale.notes)
    res.scale.confidence = facts.get("scale_confidence", res.scale.confidence)
    return facts, res, DatumModel.load(at / "first.d2c.json")


def recent() -> list[dict]:
    """All saved drawings, the last used first. A folder that can't be read is left out."""
    found = []
    for path in root().glob("*/meta.json"):
        if _ID.fullmatch(path.parent.name):
            try:
                facts = json.loads(path.read_text(encoding="utf-8"))
                found.append({"id": path.parent.name, **{k: facts.get(k) for k in ("name", "walls", "rooms")},
                              "changed": float(facts["changed"]), "used": max(float(facts["changed"]), float(facts.get("opened", 0)))})
            except (OSError, ValueError, KeyError, TypeError):
                continue
    return sorted(found, key=lambda d: -d["used"])


def delete(jid: str) -> None:
    at = folder(jid)
    (at / "meta.json").unlink(missing_ok=True)  # first, so that a half deleted drawing is not listed
    shutil.rmtree(at, ignore_errors=True)
