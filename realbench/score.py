"""Compare a plan with a reference, in millimetres.

Only wall faces and openings are compared, so it does not matter how a program stores walls. The
position of the drawing is free; its size and rotation are not.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import shapely
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

STEP = 20.0  # sampling along lines
TOLERANCE = 50.0
CELL = 50.0  # grid for the first rough alignment
OPENING_REACH = 300.0
DOOR = re.compile(r"DOOR|DORR|DÖRR", re.I)
WINDOW = re.compile(r"WIND|GLAZ|FONSTER|FÖNSTER", re.I)
WALL = re.compile(r"WALL|VAGG|VÄGG", re.I)
UNITS = {0: 1.0, 1: 25.4, 2: 304.8, 4: 1.0, 5: 10.0, 6: 1000.0}


@dataclass
class Lines:
    """Polylines in mm with y pointing down."""

    walls: list[np.ndarray] = field(default_factory=list)
    doors: list[np.ndarray] = field(default_factory=list)
    windows: list[np.ndarray] = field(default_factory=list)
    joints: object = None  # where walls on different layers touch: a line in the file, but no wall face


def _joints(layers: dict[str, list[np.ndarray]]):
    solids = []
    for loops in layers.values():
        solid = Polygon()
        for pts in loops:
            if len(pts) > 3 and np.hypot(*(pts[0] - pts[-1])) < 1:
                solid = solid.symmetric_difference(Polygon(pts).buffer(0))  # loops inside loops are holes
        solids.append(solid)
    shared = [a.boundary.intersection(b.boundary.buffer(1)) for i, a in enumerate(solids) for b in solids[i + 1:]
              if a.intersection(b).area < 0.01 * min(a.area, b.area)]
    return unary_union(shared).buffer(2) if shared else None


def sample(lines: list[np.ndarray], step: float = STEP) -> np.ndarray:
    out = []
    for pl in lines:
        for p, q in zip(pl[:-1], pl[1:]):
            n = max(1, math.ceil(float(np.hypot(*(q - p))) / step))
            out.append(p + (q - p) * np.linspace(0, 1, n, endpoint=False)[:, None])
    return np.vstack(out) if out else np.zeros((0, 2))


def read_dxf(path: Path) -> Lines:
    import ezdxf
    from ezdxf import path as ezpath

    doc = ezdxf.readfile(path)
    k = UNITS.get(doc.header.get("$INSUNITS", 0), 1.0)
    out = Lines()
    wall_layers: dict[str, list[np.ndarray]] = {}

    def visit(e, inherited=None, depth=0):
        layer = inherited if e.dxf.layer == "0" and inherited else e.dxf.layer
        if e.dxftype() == "INSERT":
            if depth < 8:
                for v in e.virtual_entities():
                    visit(v, layer, depth + 1)
            return
        target = (out.doors if DOOR.search(layer) else out.windows if WINDOW.search(layer)
                  else out.walls if WALL.search(layer) else None)
        if target is None or e.dxftype() in ("TEXT", "MTEXT", "DIMENSION", "POINT"):
            return
        try:
            paths = list(ezpath.from_hatch(e)) if e.dxftype() == "HATCH" else [ezpath.make_path(e)]
        except (TypeError, ValueError, ezdxf.DXFError):
            return
        for p in paths:
            for sub in p.sub_paths():
                pts = np.array([(v.x, -v.y) for v in sub.flattening(1.0)]) * k
                if len(pts) > 1:
                    target.append(pts)
                    if target is out.walls:
                        wall_layers.setdefault(layer, []).append(pts)

    for e in doc.modelspace():
        visit(e)
    out.joints = _joints(wall_layers)
    return out


@dataclass
class Reference:
    name: str
    faces: np.ndarray
    doors: np.ndarray
    windows: np.ndarray
    size: tuple[float, float]
    data: dict


def load_reference(path: Path) -> Reference:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    voids = unary_union([Polygon(v["outer"], v["holes"]) for v in d["voids"]])
    cuts = unary_union([box(*o["box"]).buffer(1, join_style="mitre") for o in d["openings"]])
    solid = Polygon(d["outline"]).difference(voids).difference(cuts)
    rings = [np.array(r.coords) for p in getattr(solid, "geoms", [solid]) for r in (p.exterior, *p.interiors)]
    centre = lambda kind: np.array([[(o["box"][0] + o["box"][2]) / 2, (o["box"][1] + o["box"][3]) / 2]  # noqa: E731
                                    for o in d["openings"] if o["kind"] == kind]).reshape(-1, 2)
    b = Polygon(d["outline"]).bounds
    return Reference(d["name"], sample(rings), centre("door"), centre("window"), (b[2] - b[0], b[3] - b[1]), d)


def _grid(pts: np.ndarray, lo: np.ndarray, shape) -> np.ndarray:
    g = np.zeros(shape, np.float32)
    i = ((pts - lo) / CELL).astype(int)
    g[i[:, 1], i[:, 0]] = 1
    return g


def align(pred: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Shift that lays pred onto ref: best overlap on a coarse grid, then nearest-line refinement.

    Trying every shift matters for partial results, where matching bounding boxes would be unfair.
    """
    plo, rlo = pred.min(0), ref.min(0)
    a = _grid(pred, plo, tuple((((pred.max(0) - plo) / CELL).astype(int) + 1)[::-1]))
    b = _grid(ref, rlo, tuple((((ref.max(0) - rlo) / CELL).astype(int) + 1)[::-1]))
    b = cv2.GaussianBlur(b, (0, 0), 1.0)
    c = fftconvolve(b, a[::-1, ::-1], mode="full")
    j, i = np.unravel_index(int(c.argmax()), c.shape)
    t = rlo - plo + np.array([i - (a.shape[1] - 1), j - (a.shape[0] - 1)]) * CELL
    tree = cKDTree(ref)
    for reach in (200, 100, 60, 40):
        for _ in range(4):
            d, k = tree.query(pred + t)
            m = d < reach
            if m.sum() < 20:
                break
            t = t + np.median(ref[k[m]] - (pred[m] + t), axis=0)
    return t


def symbols(lines: list[np.ndarray], link: float = 20.0) -> list[np.ndarray]:
    """Boxes around connected symbols: a line joins another when one of its ends touches it."""
    pts = [sample([pl, pl[-1:].repeat(2, 0)], 10.0) for pl in lines]
    parent = list(range(len(lines)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    trees = [cKDTree(p) for p in pts]
    for i, pl in enumerate(lines):
        for j in range(len(lines)):
            if i != j and root(i) != root(j) and trees[j].query(pl[[0, -1]])[0].min() < link:
                parent[root(i)] = root(j)
    groups: dict[int, list[np.ndarray]] = {}
    for i, pl in enumerate(lines):
        groups.setdefault(root(i), []).append(pl)
    boxes = [np.array([np.vstack(g).min(0), np.vstack(g).max(0)]) for g in groups.values()]
    # The two leaves of a sliding door do not touch: they overlap within the same stretch of wall.
    i = 0
    while i < len(boxes):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            same = np.abs(a - b).max(0) < 5
            if same.any() and (np.maximum(a[0], b[0]) < np.minimum(a[1], b[1])).all():
                boxes[i] = np.array([np.minimum(a[0], b[0]), np.maximum(a[1], b[1])])
                del boxes[j]
                break
        else:
            i += 1
    return boxes


def match(centres: np.ndarray, boxes: list[np.ndarray], t: np.ndarray, area: np.ndarray | None) -> dict:
    boxes = [b + t for b in boxes]
    if area is not None:
        boxes = [b for b in boxes if (b.mean(0) > area[0]).all() and (b.mean(0) < area[1]).all()]
    pairs = []
    for i, c in enumerate(centres):
        for j, b in enumerate(boxes):
            gap = np.maximum(0, np.maximum(b[0] - c, c - b[1]))
            pairs.append((float(np.hypot(*gap)), i, j))
    used_i, used_j = set(), set()
    for d, i, j in sorted(pairs):
        if d < OPENING_REACH and i not in used_i and j not in used_j:
            used_i.add(i)
            used_j.add(j)
    return {"true": len(centres), "found": len(boxes), "matched": len(used_i)}


def score(pred: Lines, ref: Reference, other_plans: bool = False) -> dict:
    """other_plans: the sheet holds more plans than the reference, so only its surroundings count."""
    none = {"f1": 0.0, "recall": 0.0, "precision": 0.0, "median_mm": None, "size_error_mm": None,
            "doors": match(ref.doors, [], np.zeros(2), None), "windows": match(ref.windows, [], np.zeros(2), None)}
    pts = sample(pred.walls)
    if pred.joints is not None and not pred.joints.is_empty and len(pts):
        pts = pts[~shapely.contains_xy(pred.joints, pts)]
    if len(pts) < 20 or max(np.ptp(pts, axis=0)) > 1e6:
        return none
    t = align(pts, ref.faces)
    pts = pts + t
    area = np.array([ref.faces.min(0) - 500, ref.faces.max(0) + 500]) if other_plans else None
    if area is not None:
        pts = pts[(pts > area[0]).all(1) & (pts < area[1]).all(1)]
        if len(pts) < 20:
            return none
    dp, _ = cKDTree(ref.faces).query(pts)
    dr, _ = cKDTree(pts).query(ref.faces)
    p, r = float((dp < TOLERANCE).mean()), float((dr < TOLERANCE).mean())
    lo, hi = np.percentile(pts, 0.5, axis=0), np.percentile(pts, 99.5, axis=0)
    glo, ghi = np.percentile(ref.faces, 0.5, axis=0), np.percentile(ref.faces, 99.5, axis=0)
    return {"f1": 2 * p * r / (p + r) if p + r else 0.0, "recall": r, "precision": p,
            "median_mm": round(float(np.median(dr[dr < 200])), 1) if (dr < 200).any() else None,
            "size_error_mm": [round(float(v)) for v in (hi - lo) - (ghi - glo)],
            "doors": match(ref.doors, symbols(pred.doors), t, area),
            "windows": match(ref.windows, symbols(pred.windows), t, area)}
