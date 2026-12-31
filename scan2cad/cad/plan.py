"""Ground-truth floor plan model. All coordinates are millimetres, Y pointing up (CAD convention)."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

Pt = tuple[float, float]

JOIN_MM = 1.0  # walls closer than twice this are drawn as touching


@dataclass
class Wall:
    id: str
    a: Pt  # centerline start
    b: Pt  # centerline end
    thickness: float
    exterior: bool

    @property
    def length(self) -> float:
        return math.dist(self.a, self.b)

    @property
    def direction(self) -> Pt:
        dx, dy = self.b[0] - self.a[0], self.b[1] - self.a[1]
        n = math.hypot(dx, dy)
        return dx / n, dy / n

    def point_at(self, offset: float) -> Pt:
        ux, uy = self.direction
        return self.a[0] + ux * offset, self.a[1] + uy * offset

    @property
    def ortho(self) -> bool:
        dx, dy = abs(self.b[0] - self.a[0]), abs(self.b[1] - self.a[1])
        return min(dx, dy) <= 0.02 * max(dx, dy, 1.0)

    def polygon(self) -> Polygon:
        """The wall on its own. wall_polygons() also shapes the ends to the walls they meet."""
        # Axis-aligned walls extend by t/2 with square caps so 90-deg corners and T-junctions fill
        # sharp and solid; angled walls use round caps so 45-deg corners seal without poking out.
        cap = "square" if self.ortho else "round"
        return LineString([self.a, self.b]).buffer(self.thickness / 2, cap_style=cap, join_style="mitre")


@dataclass
class Opening:
    id: str
    kind: str  # "door" | "window" | "sliding_door" | "garage_door" | "opening"
    wall: str
    offset: float  # along the wall from `a` to the opening centre
    width: float  # clear rough opening in the wall (håltagningsmått)
    swing: int = 1  # doors: +1 swings to the left of a->b, -1 to the right
    hinge_at_start: bool = True  # doors: hinge on the side nearer `a`
    frame_width: float = 45.0  # doors: jamb frame (karm) width on each side (mm)

    def center(self, wall: Wall) -> Pt:
        return wall.point_at(self.offset)

    def cut(self, wall: Wall) -> Polygon:
        ux, uy = wall.direction
        c = self.center(wall)
        h = self.width / 2
        p, q = (c[0] - ux * h, c[1] - uy * h), (c[0] + ux * h, c[1] + uy * h)
        return LineString([p, q]).buffer(wall.thickness / 2 + 1, cap_style="flat")


@dataclass
class Room:
    name: str
    polygon: list[Pt]


@dataclass
class DimChain:
    """A dimension chain: points along a line, drawn offset from the building, with values in mm."""

    points: list[Pt]
    offset: Pt  # displacement vector of the dimension line from the measured points
    id: str = ""  # which dimension of the plan it is, see dimensions.py
    text: float = 0.0  # how far the number is from the middle, along the line


DIM_MARKS = ("tick", "arrow")


@dataclass
class DimStyle:
    marks: str = "tick"  # what is at the ends of a dimension line: "tick", a diagonal line, or "arrow"
    text_mm: float = 250.0  # height of the numbers; 250 is 2.5 mm on paper at 1:100


@dataclass
class Text:
    text: str
    pos: Pt
    height: float
    angle: float = 0.0


@dataclass
class Plan:
    walls: list[Wall] = field(default_factory=list)
    openings: list[Opening] = field(default_factory=list)
    rooms: list[Room] = field(default_factory=list)
    dims: list[DimChain] = field(default_factory=list)
    dim_style: DimStyle = field(default_factory=DimStyle)
    texts: list[Text] = field(default_factory=list)  # annotations that are not room names
    lines: list[list[Pt]] = field(default_factory=list)  # other linework: furniture, fixtures, stairs
    meta: dict = field(default_factory=dict)

    def wall(self, wall_id: str) -> Wall:
        return next(w for w in self.walls if w.id == wall_id)

    def wall_solid(self):
        """Union of all walls minus door and window openings: what a correct DXF draws as wall."""
        solid = unary_union(wall_polygons(self.walls))
        cuts = [o.cut(self.wall(o.wall)) for o in self.openings]
        return solid.difference(unary_union(cuts)) if cuts else solid

    def bounds(self) -> tuple[float, float, float, float]:
        return unary_union(wall_polygons(self.walls)).bounds

    def to_json(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=1), encoding="utf-8")

    @classmethod
    def from_json(cls, path: Path) -> Plan:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    @classmethod
    def from_dict(cls, d: dict) -> Plan:
        return cls(
            walls=[Wall(**{**w, "a": tuple(w["a"]), "b": tuple(w["b"])}) for w in d["walls"]],
            openings=[Opening(**o) for o in d["openings"]],
            rooms=[Room(r["name"], [tuple(p) for p in r["polygon"]]) for r in d["rooms"]],
            dims=[DimChain([tuple(p) for p in c["points"]], tuple(c["offset"]), c.get("id", ""), c.get("text", 0.0)) for c in d["dims"]],
            dim_style=DimStyle(**d.get("dim_style", {})),
            texts=[Text(t["text"], tuple(t["pos"]), t["height"], t.get("angle", 0.0)) for t in d.get("texts", [])],
            lines=[[tuple(p) for p in pl] for pl in d.get("lines", [])],
            meta=d.get("meta", {}),
        )


def wall_polygons(walls: list[Wall]) -> list[Polygon]:
    """Each wall as a shape. Where a wall at an angle takes part, two walls that meet at a corner are both cut along the
    line from the inner to the outer corner, which halves the angle when they are equally thick, and a wall that ends
    against another is cut along its centre line. Level and plumb walls among themselves keep their square ends."""
    if all(w.ortho for w in walls):
        return [w.polygon() for w in walls]
    return [_shaped(w, walls) for w in walls]


MITRE_LIMIT = 4.0  # how far a corner may reach, in wall thicknesses, before it is left blunt
_Vec = np.ndarray


def _ends(w: Wall) -> list[tuple[_Vec, _Vec]]:
    """Both ends of a wall, each with the direction from there into the wall."""
    u = np.array(w.direction)
    return [(np.array(w.a), u), (np.array(w.b), -u)]


def _meet(p: _Vec, u: _Vec, q: _Vec, v: _Vec) -> _Vec | None:
    """Where the line through p along u crosses the line through q along v."""
    cross = u[0] * v[1] - u[1] * v[0]
    return None if abs(cross) < 0.02 else p + u * ((q - p)[0] * v[1] - (q - p)[1] * v[0]) / cross


def _shaped(w: Wall, walls: list[Wall]) -> Polygon:
    if w.length < 1:
        return w.polygon()
    others = [v for v in walls if v is not w and v.length >= 1]
    if w.ortho:
        others = [v for v in others if not v.ortho]
    corners, cuts = [], []
    for p, u in _ends(w):
        left = np.array([-u[1], u[0]]) * w.thickness / 2
        mates = _mates(w, p, u, walls)
        corner = _corner(w, p, u, *mates[0]) if len(mates) == 1 and len(_mates(*mates[0], walls)) == 1 else None
        if corner is not None:
            corners.append(corner)
            continue
        hosts = [v for v in others if LineString([v.a, v.b]).distance(Point(p)) <= (v.thickness + w.thickness) / 2 + JOIN_MM]
        x = _meet(p, u, np.array(hosts[0].a), np.array(hosts[0].direction)) if len(hosts) == 1 else None
        if x is not None and np.linalg.norm(x - p) <= MITRE_LIMIT * (hosts[0].thickness + w.thickness) / 2:
            along = np.array(hosts[0].direction)
            across = np.array([-along[1], along[0]]) * (1 if u @ (-along[1], along[0]) > 0 else -1)
            slant = w.thickness / 2 * abs(u @ along) / abs(u @ across)
            p = x - u * slant
            far = 10 * (w.length + w.thickness)
            cuts.append(Polygon([x - along * far, x + along * far, x + along * far + across * far, x - along * far + across * far]))
        elif w.ortho:
            p = p - u * w.thickness / 2
        elif hosts or mates:  # several walls in one place: a round end fills the gaps between them
            return w.polygon()
        corners.append((p + left, p - left))
    (a, b), (c, d) = corners
    shape = Polygon([a, b, c, d])
    if not shape.is_valid or shape.is_empty:
        return w.polygon()
    for cut in cuts:
        shape = shape.intersection(cut)
    return shape if shape.geom_type == "Polygon" and not shape.is_empty else w.polygon()


def _mates(w: Wall, p: _Vec, u: _Vec, walls: list[Wall]) -> list[tuple[Wall, _Vec, _Vec]]:
    """Ends of other walls that form a corner with the end of `w` at p."""
    out = []
    for v in walls:
        if v is w or v.length < 1:
            continue
        reach = (w.thickness + v.thickness) / 2 + JOIN_MM
        for q, d in _ends(v):
            x = _meet(p, u, q, d)
            if x is not None and max(np.linalg.norm(x - p), np.linalg.norm(x - q)) <= reach:
                out.append((v, q, d))
    return out


def _corner(w: Wall, p: _Vec, u: _Vec, v: Wall, q: _Vec, d: _Vec) -> tuple[_Vec, _Vec] | None:
    """Where the left and the right face of `w` meet the faces of `v`, seen from the end at p into `w`."""
    if w.ortho and v.ortho:
        return None
    x, out = _meet(p, u, q, d), []
    for side in (1, -1):
        mine = x + side * np.array([-u[1], u[0]]) * w.thickness / 2
        # Walking round the corner, the left face of one wall goes on as the right face of the other.
        other = x - side * np.array([-d[1], d[0]]) * v.thickness / 2
        at = _meet(mine, u, other, d)
        if at is None or np.linalg.norm(at - x) > MITRE_LIMIT * max(w.thickness, v.thickness):
            return None
        out.append(at)
    return out[0], out[1]


def wall_solids(walls: list[Wall]) -> tuple:
    """Exterior walls, and the interior walls outside them, each as one shape without hairline seams."""
    def tidy(g):
        for d in (JOIN_MM, -2 * JOIN_MM, JOIN_MM):
            g = g.buffer(d, join_style="mitre")
        return g

    shapes = wall_polygons(walls)
    ext = tidy(unary_union([p for w, p in zip(walls, shapes) if w.exterior]))
    inner = tidy(unary_union([p for w, p in zip(walls, shapes) if not w.exterior]).difference(ext))
    return ext, inner


def rect(x0: float, y0: float, x1: float, y1: float) -> Polygon:
    return box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
