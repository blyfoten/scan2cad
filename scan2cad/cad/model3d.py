"""A plain 3D model of a Plan: walls with real openings, doors, windows, floors and fixtures. No roof and no ceiling,
because a floor plan does not show them.

The model is a list of triangles per material, in mm with Z up. The web app renders it (web/static/view3d.js).
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml
from ezdxf.math.triangulation import mapbox_earcut_2d
from shapely.geometry import Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from scan2cad.cad.dxf import door_frame_width, door_symbol, iter_polygons
from scan2cad.cad.plan import Opening, Plan, Wall, wall_solids
from scan2cad.cad.scene import Fixture

TABLES = yaml.safe_load((Path(__file__).parent / "standards/model3d.yaml").read_text(encoding="utf-8"))

PLINTH = 150.0  # the floor lies this high above the ground
LEAF = 40.0  # thickness of a door leaf
SASH_WIDTH = 1000.0  # a window is divided into sashes of about this width
GAP_MM = 2500.0  # an outer wall with gaps up to this wide still encloses the house


@dataclass(frozen=True)
class Heights:
    """All in mm above the floor. `sill` and `window` are the lower and upper edge of the windows."""

    wall: float
    door: float
    sill: float
    window: float

    def problem(self) -> str | None:
        """Why no model can be built with these heights, if so."""
        if not all(math.isfinite(v) for v in asdict(self).values()):
            return "Heights must be numbers"
        if not 300 <= self.wall <= 20000:
            return "The wall height must be between 0.3 and 20 m"
        if not 0 <= self.sill < self.window - 100:
            return "The top of the windows must be at least 100 mm above the sill"
        if self.door < 300:
            return "Doors must be at least 300 mm high"
        if max(self.door, self.window) > self.wall:
            return "Doors and windows can't be higher than the walls"
        return None


def default_heights(profile: str) -> Heights:
    return Heights(**TABLES["heights"].get(profile, TABLES["heights"]["generic"]))


def floor_material(room_name: str) -> str:
    words = re.findall(r"[^\W\d_]+", room_name.lower())
    for material, keys in TABLES["floors"].items():
        if any(w.startswith(k) or w.endswith(k) for w in words for k in keys):
            return material
    return "wood"


class Mesh:
    """Triangles per material. Seen from the front, their corners run counterclockwise."""

    def __init__(self) -> None:
        self.parts: dict[str, list[float]] = defaultdict(list)

    def quad(self, material: str, a, b, c, d) -> None:
        for p in (a, b, c, a, c, d):
            self.parts[material].extend(p)

    def cap(self, material: str, shape, z: float, up: bool = True) -> None:
        for poly in iter_polygons(shape):
            if poly.area < 1:  # mm2: slivers from cutting shapes
                continue
            for tri in mapbox_earcut_2d(list(poly.exterior.coords)[:-1], [list(h.coords)[:-1] for h in poly.interiors]):
                (ax, ay), (bx, by), (cx, cy) = [(p.x, p.y) for p in tri]
                turn = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
                pts = [(ax, ay, z), (bx, by, z), (cx, cy, z)]
                for p in pts if (turn > 0) == up else reversed(pts):
                    self.parts[material].extend(p)

    def sides(self, shape, z0: float, z1: float, material) -> None:
        """Upright faces around a shape. material: a name, or a function of the middle of a face and its outward direction."""
        for poly in iter_polygons(shape):
            poly = orient(poly)
            for ring in (poly.exterior, *poly.interiors):  # the shape lies to the left of every ring
                pts = list(ring.coords)
                for (ax, ay), (bx, by) in zip(pts, pts[1:]):
                    n = math.hypot(bx - ax, by - ay)
                    if n < 0.01:
                        continue
                    name = material if isinstance(material, str) else material(
                        ((ax + bx) / 2, (ay + by) / 2), ((by - ay) / n, (ax - bx) / n))
                    self.quad(name, (ax, ay, z0), (bx, by, z0), (bx, by, z1), (ax, ay, z1))

    def prism(self, material: str, shape, z0: float, z1: float) -> None:
        self.sides(shape, z0, z1, material)
        self.cap(material, shape, z1)
        self.cap(material, shape, z0, up=False)


@dataclass
class _Frame:
    """Coordinates of an opening: u along the wall from its centre, v across the wall from the centre line."""

    origin: tuple[float, float]
    along: tuple[float, float]

    def at(self, u: float, v: float) -> tuple[float, float]:
        (x, y), (ux, uy) = self.origin, self.along
        return x + ux * u - uy * v, y + uy * u + ux * v

    def box(self, mesh: Mesh, material: str, u0, u1, v0, v1, z0, z1) -> None:
        u0, u1, v0, v1 = min(u0, u1), max(u0, u1), min(v0, v1), max(v0, v1)
        if u1 - u0 > 0.1 and v1 - v0 > 0.1 and z1 - z0 > 0.1:
            mesh.prism(material, Polygon([self.at(u0, v0), self.at(u1, v0), self.at(u1, v1), self.at(u0, v1)]), z0, z1)


def footprint(plan: Plan):
    """The ground the building stands on: its walls and all they enclose."""
    def filled(g):
        return unary_union([Polygon(p.exterior) for p in iter_polygons(g)])

    walls = unary_union([*wall_solids(plan.walls), *(Polygon(r.polygon).buffer(0) for r in plan.rooms if len(r.polygon) >= 3)])
    shape = filled(walls.buffer(1, join_style="mitre")).buffer(-1, join_style="mitre")
    # A drawing that was read with holes in its outer wall would leave the house without a floor.
    closed = filled(walls.buffer(GAP_MM / 2, join_style="mitre")).buffer(-GAP_MM / 2, join_style="mitre")
    return unary_union([closed, shape]) if shape.area < 0.7 * closed.area else shape


def _reach(o: Opening, h: Heights) -> tuple[float, float]:
    """From and to which height an opening goes through its wall."""
    return (h.sill, h.window) if o.kind == "window" else (0.0, h.door)


def wall_shape(plan: Plan):
    """All walls seen from above, without their openings."""
    return unary_union(wall_solids(plan.walls)).buffer(0.5, join_style="mitre").buffer(-0.5, join_style="mitre")


def wall_holes(plan: Plan, h: Heights) -> list[tuple]:
    """From which height, to which, and where seen from above each opening goes through its wall."""
    return [(*_reach(o, h), o.cut(plan.wall(o.wall))) for o in plan.openings]


def wall_layers(solid, holes: list[tuple], top: float) -> tuple[list[float], list]:
    """Levels from 0 to `top`, and the shape of the walls between each two of them, which is the same all the way up."""
    levels = sorted({0.0, top, *(z for lo, hi, _ in holes for z in (lo, hi))})
    return levels, [solid.difference(unary_union([c for lo, hi, c in holes if lo <= z0 and hi >= z1]))
                    for z0, z1 in zip(levels, levels[1:])]


def _add_walls(mesh: Mesh, plan: Plan, h: Heights, ground) -> None:
    levels, layers = wall_layers(wall_shape(plan), wall_holes(plan, h), h.wall)

    def facing(mid, out) -> str:
        return "plaster" if ground.contains(Point(mid[0] + 5 * out[0], mid[1] + 5 * out[1])) else "facade"

    # Level faces are needed only where the shape changes.
    for i, layer in enumerate(layers):
        mesh.sides(layer, levels[i], levels[i + 1], facing)
        if i + 1 < len(layers):
            mesh.cap("plaster", layer.difference(layers[i + 1]), levels[i + 1])
            mesh.cap("plaster", layers[i + 1].difference(layer), levels[i + 1], up=False)
    mesh.cap("cut", layers[-1], h.wall)


def _glazing(mesh: Mesh, f: _Frame, u0, u1, v0, v1, z0, z1, sashes: int, bar: float = 55.0) -> None:
    """A frame with panes of glass."""
    f.box(mesh, "frame", u0, u1, v0, v1, z0, z0 + bar)
    f.box(mesh, "frame", u0, u1, v0, v1, z1 - bar, z1)
    step = (u1 - u0 - bar) / sashes
    for i in range(sashes + 1):
        f.box(mesh, "frame", u0 + i * step, u0 + i * step + bar, v0, v1, z0 + bar, z1 - bar)
    v = (v0 + v1) / 2
    for i in range(sashes):
        (ax, ay), (bx, by) = f.at(u0 + i * step + bar, v), f.at(u0 + (i + 1) * step, v)
        mesh.quad("glass", (ax, ay, z0 + bar), (bx, by, z0 + bar), (bx, by, z1 - bar), (ax, ay, z1 - bar))


def _add_door(mesh: Mesh, f: _Frame, wall: Wall, o: Opening, top: float, outside: bool) -> None:
    w, t, fw = o.width / 2, wall.thickness / 2, door_frame_width(o)
    if fw:
        for s in (-1, 1):
            f.box(mesh, "frame", s * w, s * (w - fw), -t - 8, t + 8, 0, top - fw)
        f.box(mesh, "frame", -w, w, -t - 8, t + 8, top - fw, top)
    hinge, leaf, closed = door_symbol(wall, o)
    # Doors between rooms stand open as they are drawn, so light passes; doors to the outside are shut.
    end = closed if outside else leaf
    length = math.dist(hinge, end)
    along = ((end[0] - hinge[0]) / length, (end[1] - hinge[1]) / length)
    away = closed if not outside else leaf  # the leaf's thickness lies on the other side than this point
    side = -1 if along[0] * (away[1] - hinge[1]) - along[1] * (away[0] - hinge[0]) > 0 else 1
    d, start = _Frame(hinge, along), 3 if outside else 12  # clear of the frame
    material = "front_door" if outside else "door"
    d.box(mesh, material, start, length - 3, 0, side * LEAF, 8, top - fw - 3)
    if top > 1200 and length > 300:
        for face, out in ((0, -side), (side * LEAF, side)):
            d.box(mesh, "metal", length - 70, length - 52, face, face + out * 45, 1000, 1018)
            d.box(mesh, "metal", length - 185, length - 52, face + out * 45, face + out * 60, 1000, 1018)


def _add_opening(mesh: Mesh, plan: Plan, o: Opening, h: Heights, ground) -> None:
    wall = plan.wall(o.wall)
    f, w, t = _Frame(o.center(wall), wall.direction), o.width / 2, wall.thickness / 2
    # +1 or -1: which side of the wall is outdoors, 0 when neither or both are
    out = int(ground.contains(Point(f.at(0, -t - 50)))) - int(ground.contains(Point(f.at(0, t + 50))))
    z0, z1 = _reach(o, h)
    if o.kind == "door":
        _add_door(mesh, f, wall, o, z1, outside=out != 0)
    elif o.kind == "window":
        deep = min(90.0, 1.2 * t)
        mid = out * 0.6 * (t - deep / 2)  # nearer the outside, as windows sit
        _glazing(mesh, f, -w, w, mid - deep / 2, mid + deep / 2, z0, z1, max(1, round(o.width / SASH_WIDTH)))
        if out:
            f.box(mesh, "metal", -w, w, mid + out * deep / 2, out * (t + 30), z0, z0 + 8)
            f.box(mesh, "frame", -w, w, mid - out * deep / 2, -out * (t + 25), z0, z0 + 22)
    elif o.kind == "sliding_door":
        deep = min(50.0, 0.6 * t)
        _glazing(mesh, f, -w, 0.03 * w, 0, deep, 0, z1, 1, bar=70)
        _glazing(mesh, f, -0.03 * w, w, -deep, 0, 0, z1, 1, bar=70)
    elif o.kind == "garage_door":
        rows = max(1, round(z1 / 500))
        for i in range(rows):
            f.box(mesh, "frame", -w, w, -25, 25, i * z1 / rows, (i + 1) * z1 / rows - 10)
        f.box(mesh, "metal", -w, w, -15, 15, 0, z1)


def _add_fixture(mesh: Mesh, fx: Fixture, h: Heights) -> None:
    outline = orient(fx.outline_polygon())
    if outline.area < 1:
        return
    (ux, uy), (nx, ny) = fx._frame()

    def slice_(a: float, b: float) -> Polygon:
        x, y = fx.pos_mm
        return Polygon([(x + ux * u + nx * v, y + uy * u + ny * v)
                        for u, v in ((a, 0), (b, 0), (b, fx.depth_mm), (a, fx.depth_mm))])

    if fx.kind == "chimney":
        mesh.prism("facade", outline, 0, h.wall)
    elif fx.kind == "stair":
        steps = max(4, fx.count if fx.count > 1 else round(fx.length_mm / 260))
        for i in range(steps):
            mesh.prism("wood", slice_(i * fx.length_mm / steps, (i + 1) * fx.length_mm / steps), 0, (i + 1) * h.wall / steps)
    else:
        top = min(TABLES["fixtures"].get(fx.kind, 900), h.wall)
        n = max(1, fx.count) if fx.kind in ("wardrobe_row", "appliance_row") else max(1, round(fx.length_mm / 600))
        board = 30 if fx.kind == "counter" else 0
        if fx.kind == "sanitary":
            mesh.prism("ceramic", outline, 0, top)
            return
        for i in range(n):  # a thin gap shows where one door ends and the next begins
            mesh.prism("cabinet", slice_(i * fx.length_mm / n + 2, (i + 1) * fx.length_mm / n - 2), 0, top - board)
        if board:
            mesh.prism("counter", outline, top - board, top)


def build_model(plan: Plan, heights: Heights, fixtures: list[Fixture] = ()) -> dict:
    """Triangles per material as flat lists x, y, z, x, y, z, … in mm, Z up."""
    if heights.problem():
        raise ValueError(heights.problem())
    mesh = Mesh()
    if not plan.walls:
        return {"heights": asdict(heights), "bounds": [0, 0, 0, 0], "parts": []}
    ground = footprint(plan)
    _add_walls(mesh, plan, heights, ground)
    for o in plan.openings:
        _add_opening(mesh, plan, o, heights, ground)
    for fx in fixtures:
        _add_fixture(mesh, fx, heights)

    left = ground
    for material in TABLES["floors"]:
        rooms = [Polygon(r.polygon).buffer(0) for r in plan.rooms if len(r.polygon) >= 3 and floor_material(r.name) == material]
        area = left.intersection(unary_union(rooms)) if rooms else Polygon()
        mesh.cap(material, area, 0)
        left = left.difference(area)
    mesh.cap("wood", left, 0)
    mesh.sides(ground, -PLINTH, 0, "concrete")
    return {"heights": asdict(heights), "bounds": [round(v, 1) for v in ground.bounds], "ground": -PLINTH,
            "parts": [{"material": m, "positions": [round(v, 1) for v in p]} for m, p in mesh.parts.items()]}
