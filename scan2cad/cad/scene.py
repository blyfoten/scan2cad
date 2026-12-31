"""Parametric, constraint-based floor plan scene graph.

Shared intermediate representation between automated perception, the 2D constraint solver,
the AI agent, the web UI, and the DXF exporter.

All geometric coordinates are in millimetres (Y pointing up, CAD convention).
Walls connect at shared Nodes (L/T/X junctions), openings anchor to host walls (with
Swedish module notation support), fixtures anchor to host walls or coordinates, and
rooms are derived automatically from enclosed spaces in the wall graph.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from scan2cad.cad.dxf import iter_polygons
from scan2cad.cad.plan import DimChain, Opening, Plan, Pt, Room, Text, Wall, wall_solids

if TYPE_CHECKING:
    from scan2cad.cad.convert import Result


def _r5(v: float) -> float:
    return round(v / 5.0) * 5.0


# --- Swedish module notation parser ---------------------------------------------------------------

_MOD_WIN = re.compile(r"(\d{1,2})\s*/\s*(\d{1,2})")  # e.g. "10/15", "10/13 F", "30/21", "5/20F"
_MOD_M = re.compile(r"(\d{1,2})\s*M\b", re.I)  # e.g. "9M", "ID-9M", "YD-10M", "SKJUTGLASPARTI-30M"
_MOD_PLAIN = re.compile(r"^\s*(\d{1,2})\s*$")  # e.g. "9", "10", "20" next to a door/opening


def parse_module_width(spec: str | float | int, kind: str = "door") -> tuple[float, str | None]:
    """Parse a width in mm or Swedish building module notation into (width_mm, module_code).

    Examples:
        "9M" / "ID-9M" / "9" (door)   -> (910.0, "9M")
        "YD-10M"                      -> (1010.0, "10M")
        "SKJUTGLASPARTI-30M"          -> (3000.0, "30M")
        "10/15" / "10/13 F" (window)  -> (1000.0, "10/15")
        "30/21" (garage_door)         -> (3000.0, "30/21")
        910 / "910"                   -> (910.0, None)
    """
    if isinstance(spec, (int, float)):
        return float(spec), None
    s = str(spec).strip()
    if not s:
        raise ValueError("empty width/module specification")
    # Plain mm number (>= 100)
    if re.fullmatch(r"\d+(?:\.\d+)?", s) and float(s) >= 100:
        return float(s), None
    m = _MOD_WIN.search(s)
    if m:
        w_mod, h_mod = int(m.group(1)), int(m.group(2))
        code = f"{w_mod}/{h_mod}"
        if kind == "door" and w_mod <= 12:
            return float(w_mod * 100 + 10), code
        return float(w_mod * 100), code
    m = _MOD_M.search(s)
    if m:
        mod = int(m.group(1))
        code = f"{mod}M"
        if kind == "door" and "SKJUT" not in s.upper() and mod <= 14:
            return float(mod * 100 + 10), code
        return float(mod * 100), code
    m = _MOD_PLAIN.match(s)
    if m:
        mod = int(m.group(1))
        if 4 <= mod <= 40:
            if kind == "door" and mod <= 14:
                return float(mod * 100 + 10), f"{mod}M"
            return float(mod * 100), f"{mod}M"
    raise ValueError(f"cannot parse opening width or module code: {spec!r}")


# --- Scene graph entities -------------------------------------------------------------------------


@dataclass
class Node:
    id: str
    x: float
    y: float
    fixed: bool = False

    @property
    def pt(self) -> Pt:
        return (self.x, self.y)


@dataclass
class WallEdge:
    id: str
    n0: str
    n1: str
    thickness: float
    exterior: bool = False
    outer_sign: int = 0  # +1 = left of n0->n1 is outside, -1 = right is outside, 0 = interior/unknown
    thickness_locked: bool = False
    # Optional observed centerline in page pixels: (x0, y0, x1, y1)
    obs_px: tuple[float, float, float, float] | None = None


@dataclass
class OpeningAnchor:
    id: str
    wall_id: str
    kind: str  # "door" | "sliding_door" | "window" | "garage_door" | "opening"
    offset_mm: float  # along wall from n0 towards n1 to opening centre
    width_mm: float
    swing: int = 1  # doors: +1 swings to the left of n0->n1, -1 to the right
    hinge_at_start: bool = True
    module_code: str | None = None
    frame_width_mm: float = 45.0  # doors: jamb frame (karm) width per side (mm)


FIXTURE_KINDS = ("wardrobe_row", "counter", "appliance_row", "stair", "chimney", "sanitary")


@dataclass
class Fixture:
    """A standard architectural fixture placed in the scene (explains away non-wall ink and exports to CAD)."""

    id: str
    kind: str  # one of FIXTURE_KINDS
    pos_mm: Pt  # start corner (flush on wall face if hosted) or centre (chimney)
    angle_deg: float  # direction of length axis in CAD degrees (0 = +x, 90 = +y)
    length_mm: float
    depth_mm: float = 600.0
    side: int = 1  # +1 extends to left of length axis, -1 extends to right
    count: int = 1  # e.g. 4 wardrobes in a row, or number of stair treads
    label: str = ""
    host_wall_id: str | None = None

    def _frame(self) -> tuple[Pt, Pt]:
        rad = math.radians(self.angle_deg)
        ux, uy = math.cos(rad), math.sin(rad)
        nx, ny = -uy * self.side, ux * self.side
        return (ux, uy), (nx, ny)

    def outline_polygon(self) -> Polygon:
        (ux, uy), (nx, ny) = self._frame()
        x0, y0 = self.pos_mm
        L, D = self.length_mm, self.depth_mm
        if self.kind == "chimney":
            hw, hd = L / 2, D / 2
            pts = [
                (x0 - ux * hw - nx * hd, y0 - uy * hw - ny * hd),
                (x0 + ux * hw - nx * hd, y0 + uy * hw - ny * hd),
                (x0 + ux * hw + nx * hd, y0 + uy * hw + ny * hd),
                (x0 - ux * hw + nx * hd, y0 - uy * hw + ny * hd),
            ]
            return Polygon(pts)
        pts = [
            (x0, y0),
            (x0 + ux * L, y0 + uy * L),
            (x0 + ux * L + nx * D, y0 + uy * L + ny * D),
            (x0 + nx * D, y0 + ny * D),
        ]
        return Polygon(pts)

    def polylines(self) -> list[list[Pt]]:
        """Linework representing this fixture in CAD mm (for DXF export and explain-away rendering)."""
        (ux, uy), (nx, ny) = self._frame()
        x0, y0 = self.pos_mm
        L, D = self.length_mm, self.depth_mm
        poly = self.outline_polygon()
        ring = list(poly.exterior.coords)
        lines: list[list[Pt]] = [ring]
        if self.kind in ("wardrobe_row", "appliance_row") and self.count > 1:
            step = L / self.count
            for i in range(1, self.count):
                px, py = x0 + ux * i * step, y0 + uy * i * step
                lines.append([(px, py), (px + nx * D, py + ny * D)])
        elif self.kind == "stair":
            n_treads = max(4, self.count if self.count > 1 else int(round(L / 260.0)))
            step = L / n_treads
            for i in range(1, n_treads):
                px, py = x0 + ux * i * step, y0 + uy * i * step
                lines.append([(px, py), (px + nx * D, py + ny * D)])
            # Walking line along the middle
            lines.append([
                (x0 + nx * D * 0.5, y0 + ny * D * 0.5),
                (x0 + ux * L + nx * D * 0.5, y0 + uy * L + ny * D * 0.5),
            ])
        elif self.kind == "chimney":
            r = min(L, D) * 0.35
            circle = [(x0 + r * math.cos(a), y0 + r * math.sin(a))
                      for a in [i * 2 * math.pi / 24 for i in range(25)]]
            lines.append(circle)
        return lines


# --- Constraints ----------------------------------------------------------------------------------


@dataclass
class EdgeAnchor:
    """Soft anchor tying a wall edge back to its observed image position (px)."""

    wall_id: str
    axis: str  # "x" (vertical wall) or "y" (horizontal wall)
    obs_px: float  # image pixel coordinate along `axis`
    weight: float = 1.0


@dataclass
class DistanceConstraint:
    """Exact or weighted distance (mm) between two wall references along an axis.

    `ref_a` and `ref_b` are `(wall_id, face)` where `face` is one of:
    - "center": wall centerline
    - "min": face with smaller coordinate along `axis`
    - "max": face with larger coordinate along `axis`
    - "outer": exterior face (uses wall.outer_sign)
    - "inner": interior face (opposite of wall.outer_sign)
    """

    id: str
    ref_a: tuple[str, str]
    ref_b: tuple[str, str]
    target_mm: float
    axis: str  # "x" or "y"
    weight: float = 10.0
    source: str = "dimension"


@dataclass
class RoomAreaConstraint:
    """Written room area (m²) constraining the enclosed clear polygon containing `hint_mm`."""

    id: str
    hint_mm: Pt
    target_m2: float
    label: str = ""
    weight: float = 4.0
    source: str = "written_area"


@dataclass
class OrthoConstraint:
    wall_id: str
    axis: str  # "h" (constant y) or "v" (constant x)
    weight: float = 20.0


@dataclass
class CollinearConstraint:
    wall_a: str
    wall_b: str
    axis: str  # "h" (same y) or "v" (same x)
    weight: float = 15.0


@dataclass
class ScalePrior:
    sx: float
    sy: float
    weight: float = 20.0
    source: str = "prior"
    lock: bool = False


Constraint = EdgeAnchor | DistanceConstraint | RoomAreaConstraint | OrthoConstraint | CollinearConstraint | ScalePrior


# --- Scene graph ----------------------------------------------------------------------------------


@dataclass
class Scene:
    sx: float
    sy: float
    page_height_px: int
    nodes: dict[str, Node] = field(default_factory=dict)
    walls: dict[str, WallEdge] = field(default_factory=dict)
    openings: dict[str, OpeningAnchor] = field(default_factory=dict)
    fixtures: dict[str, Fixture] = field(default_factory=dict)
    constraints: list[Constraint] = field(default_factory=list)
    room_names: list[tuple[Pt, str]] = field(default_factory=list)
    texts: list[Text] = field(default_factory=list)
    lines: list[list[Pt]] = field(default_factory=list)
    meta: dict = field(default_factory=dict)
    edited: bool = False  # True once modified via edit_plan: derive footprint strictly from SceneGraph walls
    _seq: int = 0

    def next_id(self, prefix: str) -> str:
        taken = set(self.nodes) | set(self.walls) | set(self.openings) | set(self.fixtures) | {
            getattr(c, "id", "") for c in self.constraints
        }
        while f"{prefix}{self._seq}" in taken:
            self._seq += 1
        out = f"{prefix}{self._seq}"
        self._seq += 1
        return out

    # --- coordinate helpers ---

    def to_mm(self, x_px: float, y_px: float) -> Pt:
        return x_px * self.sx, (self.page_height_px - y_px) * self.sy

    def to_px(self, x_mm: float, y_mm: float) -> Pt:
        return x_mm / self.sx, self.page_height_px - y_mm / self.sy

    def wall_pts(self, wall_id: str) -> tuple[Pt, Pt]:
        w = self.walls[wall_id]
        return self.nodes[w.n0].pt, self.nodes[w.n1].pt

    def wall_length(self, wall_id: str) -> float:
        a, b = self.wall_pts(wall_id)
        return math.dist(a, b)

    def wall_as_plan_wall(self, w: WallEdge) -> Wall:
        return Wall(w.id, self.nodes[w.n0].pt, self.nodes[w.n1].pt, w.thickness, w.exterior)

    def wall_axis(self, wall_id: str) -> str | None:
        """'h' if horizontal, 'v' if vertical, None if angled."""
        a, b = self.wall_pts(wall_id)
        dx, dy = abs(b[0] - a[0]), abs(b[1] - a[1])
        if max(dx, dy) < 1e-6:
            return None
        if dy <= 0.05 * dx:
            return "h"
        if dx <= 0.05 * dy:
            return "v"
        return None

    def wall_face_coord(self, wall_id: str, face: str, axis: str) -> float:
        """Coordinate (mm) of a wall reference along `axis` ('x' for vertical walls, 'y' for horizontal)."""
        w = self.walls[wall_id]
        a, b = self.wall_pts(wall_id)
        mid = 0.5 * (a[0] + b[0]) if axis == "x" else 0.5 * (a[1] + b[1])
        if face == "center":
            return mid
        half = w.thickness / 2.0
        if face == "min":
            return mid - half
        if face == "max":
            return mid + half
        # Compute unit left-normal of n0->n1 to resolve outer/inner.
        dx, dy = b[0] - a[0], b[1] - a[1]
        L = math.hypot(dx, dy)
        if L < 1e-6 or w.outer_sign == 0:
            return mid
        nx, ny = (-dy / L) * w.outer_sign, (dx / L) * w.outer_sign
        comp = nx if axis == "x" else ny
        sign = 1.0 if comp >= 0 else -1.0
        return mid + (sign * half if face == "outer" else -sign * half)

    # --- topology mutations ---

    def split_wall_at(self, wall_id: str, pt: Pt, node_id: str | None = None) -> tuple[str, str, str]:
        """Split `wall_id` at `pt`, returning `(junction_node_id, new_wall_a_id, new_wall_b_id)`.

        Openings and wall-level constraints are migrated onto the appropriate sub-edges.
        """
        w = self.walls[wall_id]
        a, b = self.wall_pts(wall_id)
        line = LineString([a, b])
        proj = line.project(Point(pt))
        L = line.length
        if proj <= 1.0:
            return w.n0, wall_id, wall_id
        if proj >= L - 1.0:
            return w.n1, wall_id, wall_id
        p_on = line.interpolate(proj)
        nid = node_id or self.next_id("N")
        if nid not in self.nodes:
            self.nodes[nid] = Node(nid, float(p_on.x), float(p_on.y))
        wa_id = self.next_id("E" if w.exterior else "I")
        wb_id = self.next_id("E" if w.exterior else "I")
        t_frac = proj / max(L, 1e-6)
        obs_a = obs_b = None
        if w.obs_px is not None:
            ox0, oy0, ox1, oy1 = w.obs_px
            omx = ox0 + (ox1 - ox0) * t_frac
            omy = oy0 + (oy1 - oy0) * t_frac
            obs_a = (ox0, oy0, omx, omy)
            obs_b = (omx, omy, ox1, oy1)
        wa = WallEdge(wa_id, w.n0, nid, w.thickness, w.exterior, w.outer_sign, w.thickness_locked, obs_a)
        wb = WallEdge(wb_id, nid, w.n1, w.thickness, w.exterior, w.outer_sign, w.thickness_locked, obs_b)
        del self.walls[wall_id]
        self.walls[wa_id] = wa
        self.walls[wb_id] = wb

        # Re-anchor openings from the split wall onto the matching sub-edge.
        for o in self.openings.values():
            if o.wall_id != wall_id:
                continue
            if o.offset_mm <= proj:
                o.wall_id = wa_id
            else:
                o.wall_id = wb_id
                o.offset_mm -= proj

        # Update wall-referencing constraints and add collinearity between the split halves.
        new_cons: list[Constraint] = []
        axis = self.wall_axis(wa_id)
        for c in self.constraints:
            if isinstance(c, EdgeAnchor) and c.wall_id == wall_id:
                new_cons.append(EdgeAnchor(wa_id, c.axis, c.obs_px, c.weight))
                new_cons.append(EdgeAnchor(wb_id, c.axis, c.obs_px, c.weight))
            elif isinstance(c, OrthoConstraint) and c.wall_id == wall_id:
                new_cons.append(OrthoConstraint(wa_id, c.axis, c.weight))
                new_cons.append(OrthoConstraint(wb_id, c.axis, c.weight))
            elif isinstance(c, DistanceConstraint):
                ra = (wa_id, c.ref_a[1]) if c.ref_a[0] == wall_id else c.ref_a
                rb = (wa_id, c.ref_b[1]) if c.ref_b[0] == wall_id else c.ref_b
                new_cons.append(DistanceConstraint(c.id, ra, rb, c.target_mm, c.axis, c.weight, c.source))
            elif isinstance(c, CollinearConstraint):
                a_id = wa_id if c.wall_a == wall_id else c.wall_a
                b_id = wb_id if c.wall_b == wall_id else c.wall_b
                new_cons.append(CollinearConstraint(a_id, b_id, c.axis, c.weight))
            else:
                new_cons.append(c)
        if axis:
            new_cons.append(CollinearConstraint(wa_id, wb_id, axis))
        self.constraints = new_cons
        for fx in self.fixtures.values():
            if fx.host_wall_id == wall_id:
                fx.host_wall_id = wa_id
        return nid, wa_id, wb_id

    def find_or_create_node(self, pt: Pt, snap_tol: float = 120.0, split_walls: bool = True) -> str:
        """Snap `pt` to an existing Node within `snap_tol`, or split an intersecting WallEdge at a T-junction."""
        best_n, best_d = None, snap_tol
        for nid, n in self.nodes.items():
            d = math.dist(pt, n.pt)
            if d <= best_d:
                best_n, best_d = nid, d
        if best_n is not None:
            return best_n
        if split_walls:
            best_w, best_wd = None, snap_tol
            for wid in list(self.walls):
                a, b = self.wall_pts(wid)
                if math.dist(a, b) < 1e-3:
                    continue
                d = LineString([a, b]).distance(Point(pt))
                if d <= best_wd:
                    best_w, best_wd = wid, d
            if best_w is not None:
                nid, _, _ = self.split_wall_at(best_w, pt)
                return nid
        nid = self.next_id("N")
        self.nodes[nid] = Node(nid, pt[0], pt[1])
        return nid

    def _snap_end_to_crossing(self, p_end: Pt, p_other: Pt, thickness: float) -> Pt:
        """If extending `p_other -> p_end` by up to `1.15 * max_t` hits a crossing wall's centerline,
        return the exact centerline intersection so L-corners and T-junctions never have square notches."""
        dx, dy = p_end[0] - p_other[0], p_end[1] - p_other[1]
        L = math.hypot(dx, dy)
        if L < 1.0:
            return p_end
        ux, uy = dx / L, dy / L
        best = None
        for wid, ow in self.walls.items():
            a, b = self.wall_pts(wid)
            odx, ody = b[0] - a[0], b[1] - a[1]
            Lo = math.hypot(odx, ody)
            if Lo < 1.0:
                continue
            vx, vy = odx / Lo, ody / Lo
            det = ux * vy - uy * vx
            if abs(det) < 0.25:
                continue
            rx, ry = a[0] - p_end[0], a[1] - p_end[1]
            # Solve p_end + t * u = a + s * v
            t = (rx * vy - ry * vx) / det
            s = (rx * uy - ry * ux) / det
            reach = max(120.0, 1.15 * max(thickness, ow.thickness))
            if 0.0 < t <= reach and -reach <= s <= Lo + reach:
                if best is None or t < best[0]:
                    best = (t, (p_end[0] + t * ux, p_end[1] + t * uy))
        return best[1] if best is not None else p_end

    def add_wall(
        self,
        p0: Pt,
        p1: Pt,
        thickness: float,
        exterior: bool = False,
        snap_tol: float = 120.0,
        ortho_snap: bool = True,
        outer_sign: int = 0,
        obs_px: tuple[float, float, float, float] | None = None,
        add_anchor: bool = True,
        anchor_weight: float = 1.0,
    ) -> WallEdge:
        """Add a wall between `p0` and `p1` (mm), snapping endpoints to shared junctions and splitting T-junctions."""
        if ortho_snap:
            dx, dy = abs(p1[0] - p0[0]), abs(p1[1] - p0[1])
            if dx < 0.05 * dy:
                mx = 0.5 * (p0[0] + p1[0])
                p0, p1 = (mx, p0[1]), (mx, p1[1])
            elif dy < 0.05 * dx:
                my = 0.5 * (p0[1] + p1[1])
                p0, p1 = (p0[0], my), (p1[0], my)
        was_horiz = ortho_snap and abs(p1[1] - p0[1]) <= 1e-3 and abs(p1[0] - p0[0]) > 1.0
        was_vert = ortho_snap and abs(p1[0] - p0[0]) <= 1e-3 and abs(p1[1] - p0[1]) > 1.0
        p0 = self._snap_end_to_crossing(p0, p1, thickness)
        p1 = self._snap_end_to_crossing(p1, p0, thickness)
        nodes_before = set(self.nodes)
        n0 = self.find_or_create_node(p0, snap_tol=snap_tol, split_walls=True)
        n1 = self.find_or_create_node(p1, snap_tol=snap_tol, split_walls=True)
        if n0 == n1:
            raise ValueError("wall start and end snapped to the same junction node")
        # Keep strictly orthogonal input walls orthogonal when one end snapped to an existing junction
        # and the other end created a fresh node (prevents 1-3 deg slants).
        n0_new, n1_new = n0 not in nodes_before, n1 not in nodes_before
        if was_horiz:
            if not n0_new and n1_new:
                self.nodes[n1].y = self.nodes[n0].y
            elif n0_new and not n1_new:
                self.nodes[n0].y = self.nodes[n1].y
        elif was_vert:
            if not n0_new and n1_new:
                self.nodes[n1].x = self.nodes[n0].x
            elif n0_new and not n1_new:
                self.nodes[n0].x = self.nodes[n1].x
        for ow in self.walls.values():
            if {ow.n0, ow.n1} == {n0, n1}:
                return ow
        wid = self.next_id("E" if exterior else "I")
        w = WallEdge(wid, n0, n1, float(thickness), exterior, outer_sign, obs_px=obs_px)
        self.walls[wid] = w
        axis = self.wall_axis(wid)
        if axis:
            self.constraints.append(OrthoConstraint(wid, axis))
            if add_anchor:
                if obs_px is not None:
                    coord_px = 0.5 * (obs_px[1] + obs_px[3]) if axis == "h" else 0.5 * (obs_px[0] + obs_px[2])
                else:
                    pa, pb = self.wall_pts(wid)
                    px0, py0 = self.to_px(*pa)
                    px1, py1 = self.to_px(*pb)
                    coord_px = 0.5 * (py0 + py1) if axis == "h" else 0.5 * (px0 + px1)
                self.constraints.append(EdgeAnchor(wid, "y" if axis == "h" else "x", coord_px, weight=anchor_weight))
        return w

    def _replace_wall_ref(self, old_id: str, new_id: str) -> None:
        """Retarget constraints and fixture host references from `old_id` to `new_id`."""
        new_c: list[Constraint] = []
        seen_ortho: set[str] = set()
        for c in self.constraints:
            if isinstance(c, EdgeAnchor) and c.wall_id == old_id:
                c.wall_id = new_id
            elif isinstance(c, OrthoConstraint) and c.wall_id == old_id:
                c.wall_id = new_id
            elif isinstance(c, DistanceConstraint):
                if c.ref_a[0] == old_id:
                    c.ref_a = (new_id, c.ref_a[1])
                if c.ref_b[0] == old_id:
                    c.ref_b = (new_id, c.ref_b[1])
                if c.ref_a[0] == c.ref_b[0]:
                    continue
            elif isinstance(c, CollinearConstraint):
                if c.wall_a == old_id:
                    c.wall_a = new_id
                if c.wall_b == old_id:
                    c.wall_b = new_id
                if c.wall_a == c.wall_b:
                    continue
            if isinstance(c, OrthoConstraint):
                if c.wall_id in seen_ortho:
                    continue
                seen_ortho.add(c.wall_id)
            new_c.append(c)
        self.constraints = new_c
        for fx in self.fixtures.values():
            if fx.host_wall_id == old_id:
                fx.host_wall_id = new_id

    def _merge_two_walls(self, wid_a: str, wid_b: str, shared_nid: str) -> WallEdge:
        """Merge two collinear walls sharing `shared_nid`, preserving all openings and constraints."""
        wa, wb = self.walls[wid_a], self.walls[wid_b]
        La, Lb = self.wall_length(wid_a), self.wall_length(wid_b)
        end_a = wa.n0 if wa.n1 == shared_nid else wa.n1
        end_b = wb.n1 if wb.n0 == shared_nid else wb.n0
        rev_a = wa.n0 == shared_nid
        rev_b = wb.n1 == shared_nid
        keep_id, drop_id = (wid_a, wid_b) if La >= Lb else (wid_b, wid_a)
        kept = self.walls[keep_id]
        # Keep the longer wall's properties (thickness, exterior, outer_sign adjusted if reversed).
        if keep_id == wid_a:
            new_outer = -wa.outer_sign if rev_a else wa.outer_sign
        else:
            new_outer = -wb.outer_sign if rev_b else wb.outer_sign
        merged = WallEdge(
            keep_id, end_a, end_b, kept.thickness, kept.exterior, new_outer,
            obs_px=kept.obs_px, thickness_locked=wa.thickness_locked or wb.thickness_locked,
        )
        # Migrate openings from both segments onto the merged wall (`end_a -> shared_nid -> end_b`).
        for o in self.openings.values():
            if o.wall_id == wid_a:
                if rev_a:
                    o.offset_mm = float(round(La - o.offset_mm))
                    o.swing = -o.swing
                    o.hinge_at_start = not o.hinge_at_start
                o.wall_id = keep_id
            elif o.wall_id == wid_b:
                if rev_b:
                    o.offset_mm = float(round(La + (Lb - o.offset_mm)))
                    o.swing = -o.swing
                    o.hinge_at_start = not o.hinge_at_start
                else:
                    o.offset_mm = float(round(La + o.offset_mm))
                o.wall_id = keep_id
        del self.walls[drop_id]
        self.walls[keep_id] = merged
        self._replace_wall_ref(drop_id, keep_id)
        self._prune_unused_nodes()
        return merged

    def coalesce_collinear_walls(self, thickness_tol: float = 15.0) -> int:
        """Auto-merge collinear wall pairs meeting at unused degree-2 junctions."""
        merged_count = 0
        changed = True
        while changed:
            changed = False
            inc: dict[str, list[str]] = {}
            for wid, w in self.walls.items():
                inc.setdefault(w.n0, []).append(wid)
                inc.setdefault(w.n1, []).append(wid)
            for nid, wids in list(inc.items()):
                if len(wids) != 2:
                    continue
                wa_id, wb_id = wids
                if wa_id not in self.walls or wb_id not in self.walls:
                    continue
                wa, wb = self.walls[wa_id], self.walls[wb_id]
                if wa.exterior != wb.exterior or abs(wa.thickness - wb.thickness) > thickness_tol:
                    continue
                if {wa.n0, wa.n1} == {wb.n0, wb.n1}:
                    continue
                p_mid = self.nodes[nid].pt
                p_a = self.nodes[wa.n0 if wa.n1 == nid else wa.n1].pt
                p_b = self.nodes[wb.n0 if wb.n1 == nid else wb.n1].pt
                va = (p_mid[0] - p_a[0], p_mid[1] - p_a[1])
                vb = (p_b[0] - p_mid[0], p_b[1] - p_mid[1])
                la, lb = math.hypot(*va), math.hypot(*vb)
                if la < 1.0 or lb < 1.0:
                    continue
                dot = (va[0] * vb[0] + va[1] * vb[1]) / (la * lb)
                if dot >= 0.998:  # within ~3.6 degrees and continuing straight through `nid`
                    self._merge_two_walls(wa_id, wb_id, nid)
                    merged_count += 1
                    changed = True
                    break
        return merged_count

    def merge_walls(self, wall_ids: list[str]) -> WallEdge:
        """Explicitly merge a connected chain of collinear walls into a single wall."""
        ids = [wid for wid in wall_ids if wid in self.walls]
        if len(ids) < 2:
            raise ValueError("merge_walls requires at least 2 existing wall ids")
        remaining = list(ids)
        while len(remaining) > 1:
            merged_pair = False
            for i in range(len(remaining)):
                for j in range(i + 1, len(remaining)):
                    wa_id, wb_id = remaining[i], remaining[j]
                    wa, wb = self.walls[wa_id], self.walls[wb_id]
                    shared = {wa.n0, wa.n1} & {wb.n0, wb.n1}
                    if len(shared) != 1:
                        continue
                    nid = next(iter(shared))
                    p_mid = self.nodes[nid].pt
                    p_a = self.nodes[wa.n0 if wa.n1 == nid else wa.n1].pt
                    p_b = self.nodes[wb.n0 if wb.n1 == nid else wb.n1].pt
                    va = (p_mid[0] - p_a[0], p_mid[1] - p_a[1])
                    vb = (p_b[0] - p_mid[0], p_b[1] - p_mid[1])
                    la, lb = math.hypot(*va), math.hypot(*vb)
                    if la >= 1.0 and lb >= 1.0 and (va[0] * vb[0] + va[1] * vb[1]) / (la * lb) >= 0.99:
                        mw = self._merge_two_walls(wa_id, wb_id, nid)
                        remaining = [x for x in remaining if x not in (wa_id, wb_id)]
                        remaining.append(mw.id)
                        merged_pair = True
                        break
                if merged_pair:
                    break
            if not merged_pair:
                raise ValueError(f"walls {remaining} are not connected and collinear")
        return self.walls[remaining[0]]

    def modify_wall(
        self,
        wall_id: str,
        exterior: bool | None = None,
        thickness_mm: float | None = None,
        p0_mm: Pt | None = None,
        p1_mm: Pt | None = None,
        snap_tol: float = 60.0,
    ) -> str:
        """Modify an existing wall's properties or endpoints in place without dropping hosted openings."""
        if wall_id not in self.walls:
            raise KeyError(f"unknown wall {wall_id}")
        w = self.walls[wall_id]
        changes: list[str] = []
        if exterior is not None and bool(exterior) != w.exterior:
            w.exterior = bool(exterior)
            changes.append(f"exterior={w.exterior}")
        if thickness_mm is not None and float(thickness_mm) > 0:
            w.thickness = float(thickness_mm)
            w.thickness_locked = True
            changes.append(f"thickness={w.thickness:.0f} mm")
        if p0_mm is not None or p1_mm is not None:
            old_a, old_b = self.wall_pts(wall_id)
            old_line = LineString([old_a, old_b])
            # Record world centers of hosted openings before changing endpoints.
            op_centers = {oid: old_line.interpolate(o.offset_mm) for oid, o in self.openings.items() if o.wall_id == wall_id}
            deg = {nid: sum(1 for ow in self.walls.values() if ow.n0 == nid or ow.n1 == nid) for nid in (w.n0, w.n1)}
            if p0_mm is not None:
                if deg[w.n0] == 1:
                    self.nodes[w.n0].x, self.nodes[w.n0].y = p0_mm
                else:
                    w.n0 = self.find_or_create_node(p0_mm, snap_tol=snap_tol, split_walls=True)
                changes.append("moved start")
            if p1_mm is not None:
                if deg[w.n1] == 1:
                    self.nodes[w.n1].x, self.nodes[w.n1].y = p1_mm
                else:
                    w.n1 = self.find_or_create_node(p1_mm, snap_tol=snap_tol, split_walls=True)
                changes.append("moved end")
            if w.n0 == w.n1:
                raise ValueError("modify_wall collapsed wall endpoints to the same node")
            new_a, new_b = self.wall_pts(wall_id)
            new_line = LineString([new_a, new_b])
            for oid, c_pt in op_centers.items():
                self.openings[oid].offset_mm = float(round(new_line.project(c_pt)))
            # Refresh soft EdgeAnchor if the wall stayed orthogonal.
            ax = self.wall_axis(wall_id)
            if ax:
                pa_px, pb_px = self.to_px(*new_a), self.to_px(*new_b)
                obs = 0.5 * (pa_px[1] + pb_px[1]) if ax == "h" else 0.5 * (pa_px[0] + pb_px[0])
                c_ax = "y" if ax == "h" else "x"
                for c in self.constraints:
                    if isinstance(c, EdgeAnchor) and c.wall_id == wall_id and c.axis == c_ax:
                        c.obs_px = obs
            self._prune_unused_nodes()
        return f"modified wall {wall_id} ({', '.join(changes) if changes else 'no change'})"

    def modify_opening(
        self,
        opening_id: str,
        kind: str | None = None,
        width_spec: str | float | None = None,
        pt_mm: Pt | None = None,
        swing_pt_mm: Pt | None = None,
        swing: int | None = None,
        hinge_pt_mm: Pt | None = None,
        hinge_at_start: bool | None = None,
        frame_width_mm: float | None = None,
    ) -> str:
        """Modify an existing opening's kind, width/module, position, hinge jamb, or swing in place."""
        if opening_id not in self.openings:
            raise KeyError(f"unknown opening {opening_id}")
        o = self.openings[opening_id]
        a, b = self.wall_pts(o.wall_id)
        line = LineString([a, b])
        changes: list[str] = []
        if kind is not None:
            o.kind = kind
            changes.append(f"kind={kind}")
        if width_spec is not None:
            w_mm, mod = parse_module_width(width_spec, o.kind)
            o.width_mm = w_mm
            if mod is not None:
                o.module_code = mod
            changes.append(f"width={w_mm:.0f} mm")
        if pt_mm is not None:
            o.offset_mm = float(round(line.project(Point(pt_mm))))
            changes.append(f"offset={o.offset_mm:.0f} mm")
        if swing_pt_mm is not None:
            dx, dy = b[0] - a[0], b[1] - a[1]
            L = max(math.hypot(dx, dy), 1e-6)
            ux, uy = dx / L, dy / L
            o.swing = 1 if (-uy * (swing_pt_mm[0] - a[0]) + ux * (swing_pt_mm[1] - a[1])) >= 0 else -1
            changes.append(f"swing={o.swing}")
        elif swing is not None:
            o.swing = 1 if int(swing) >= 0 else -1
            changes.append(f"swing={o.swing}")
        if hinge_pt_mm is not None:
            o.hinge_at_start = bool(line.project(Point(hinge_pt_mm)) <= o.offset_mm)
            changes.append(f"hinge_at_start={o.hinge_at_start}")
        elif hinge_at_start is not None:
            o.hinge_at_start = bool(hinge_at_start)
            changes.append(f"hinge_at_start={o.hinge_at_start}")
        if frame_width_mm is not None:
            o.frame_width_mm = max(0.0, float(frame_width_mm))
            changes.append(f"frame_width={o.frame_width_mm:.0f} mm")
        return f"modified opening {opening_id} on {o.wall_id} ({', '.join(changes) if changes else 'no change'})"

    def align_wall_faces(self, wall_a: str, wall_b: str, face: str = "outer") -> str:
        """Align `wall_b`'s specified face ('outer'|'inner'|'min'|'max') flush with `wall_a`'s same face.

        When two in-line walls of different thicknesses (e.g. a 370 mm main exterior wall meeting a
        300 mm garage exterior wall) share a junction node, decouple the shared node on `wall_b` so
        the thinner wall shifts perpendicularly into flush outer-face alignment without kinking `wall_a`.
        """
        if wall_a not in self.walls or wall_b not in self.walls:
            raise KeyError(f"unknown wall in align_wall_faces ({wall_a}, {wall_b})")
        ax_a, ax_b = self.wall_axis(wall_a), self.wall_axis(wall_b)
        if ax_a is None or ax_a != ax_b:
            raise ValueError(f"walls {wall_a} and {wall_b} must be parallel orthogonal walls")
        axis = "y" if ax_a == "h" else "x"
        wa, wb = self.walls[wall_a], self.walls[wall_b]
        # Resolve 'outer'/'inner' to concrete 'min'/'max' if outer_sign is missing on wb.
        face_a = face
        face_b = face
        if face in ("outer", "inner") and (wa.outer_sign == 0 or wb.outer_sign == 0):
            # Fall back to whichever face ('min' or 'max') is already closer between the two walls.
            d_min = abs(self.wall_face_coord(wall_a, "min", axis) - self.wall_face_coord(wall_b, "min", axis))
            d_max = abs(self.wall_face_coord(wall_a, "max", axis) - self.wall_face_coord(wall_b, "max", axis))
            face_a = face_b = "min" if d_min <= d_max else "max"
        coord_a = self.wall_face_coord(wall_a, face_a, axis)
        coord_b = self.wall_face_coord(wall_b, face_b, axis)
        shift = coord_a - coord_b
        # If wall_a and wall_b share a node and need a perpendicular thickness step, detach wb's node.
        shared = {wa.n0, wa.n1} & {wb.n0, wb.n1}
        if shared and abs(shift) > 1.0:
            for sid in shared:
                sn = self.nodes[sid]
                new_nid = self.next_id("N")
                self.nodes[new_nid] = Node(new_nid, sn.x, sn.y)
                if wb.n0 == sid:
                    wb.n0 = new_nid
                if wb.n1 == sid:
                    wb.n1 = new_nid
        if abs(shift) > 0.5:
            self.move_wall(wall_b, delta_mm=shift)
        c = self.add_distance_constraint(wall_a, face_a, wall_b, face_b, 0.0, axis=axis, weight=20.0, source="flush")
        return f"aligned {wall_b}.{face_b} flush with {wall_a}.{face_a} (shifted {shift:+.0f} mm, constraint {c.id})"

    def remove_wall(self, wall_id: str) -> bool:
        if wall_id not in self.walls:
            return False
        del self.walls[wall_id]
        self.openings = {oid: o for oid, o in self.openings.items() if o.wall_id != wall_id}
        self.constraints = [c for c in self.constraints if not _constraint_uses_wall(c, wall_id)]
        for fx in self.fixtures.values():
            if fx.host_wall_id == wall_id:
                fx.host_wall_id = None
        self._prune_unused_nodes()
        self.coalesce_collinear_walls()
        return True

    def cut_walls_in_box(self, box_mm: Polygon) -> tuple[int, int]:
        """Remove only the portions of walls inside `box_mm`, keeping remaining segments outside it."""
        hit = [wid for wid in list(self.walls) if LineString(self.wall_pts(wid)).intersects(box_mm)]
        kept_pieces = 0
        for wid in hit:
            if wid not in self.walls:
                continue
            w = self.walls[wid]
            a, b = self.wall_pts(wid)
            line = LineString([a, b])
            rest = line.difference(box_mm)
            pieces = [g for g in getattr(rest, "geoms", [rest]) if not g.is_empty and g.length > w.thickness]
            ops = [o for o in self.openings.values() if o.wall_id == wid]
            self.remove_wall(wid)
            for g in pieces:
                p, q = g.coords[0], g.coords[-1]
                if line.project(Point(p)) > line.project(Point(q)):
                    p, q = q, p
                nw = self.add_wall((_r5(p[0]), _r5(p[1])), (_r5(q[0]), _r5(q[1])), w.thickness,
                                   w.exterior, snap_tol=40.0, outer_sign=w.outer_sign)
                start = line.project(Point(p))
                for o in ops:
                    c_pt = Point(line.interpolate(o.offset_mm))
                    if not box_mm.contains(c_pt) and g.distance(c_pt) < 5.0:
                        oid = self.next_id("O")
                        self.openings[oid] = OpeningAnchor(
                            oid, nw.id, o.kind, o.offset_mm - start, o.width_mm,
                            o.swing, o.hinge_at_start, o.module_code, o.frame_width_mm
                        )
                kept_pieces += 1
        self.coalesce_collinear_walls()
        return len(hit), kept_pieces

    def move_wall(self, wall_id: str, delta_mm: float | None = None, target_mm: float | None = None) -> str:
        """Shift an orthogonal wall perpendicular to its axis, sliding T-junction endpoints cleanly
        along perpendicular host walls without kinking them."""
        if wall_id not in self.walls:
            raise KeyError(f"unknown wall {wall_id}")
        w = self.walls[wall_id]
        axis = self.wall_axis(wall_id)
        if axis is None:
            raise ValueError(f"wall {wall_id} is not orthogonal")
        n0, n1 = self.nodes[w.n0], self.nodes[w.n1]
        cur = 0.5 * (n0.y + n1.y) if axis == "h" else 0.5 * (n0.x + n1.x)
        if target_mm is not None:
            delta_mm = float(target_mm) - cur
        if delta_mm is None:
            raise ValueError("move_wall requires delta_mm, delta_px, or target_px")
        # Collect all collinear same-axis walls connected to `wall_id` so the chain shifts together.
        chain_nodes = {w.n0, w.n1}
        chain_walls = {wall_id}
        grew = True
        while grew:
            grew = False
            for ow_id, ow in self.walls.items():
                if ow_id in chain_walls or self.wall_axis(ow_id) != axis:
                    continue
                if ow.n0 in chain_nodes or ow.n1 in chain_nodes:
                    chain_walls.add(ow_id)
                    chain_nodes.add(ow.n0)
                    chain_nodes.add(ow.n1)
                    grew = True
        new_coord = cur + float(delta_mm)
        for nid in chain_nodes:
            node = self.nodes[nid]
            # If this node sits on a perpendicular wall, keep its along-wall coordinate aligned to that host wall.
            perp_axis = "v" if axis == "h" else "h"
            perp_coords = []
            for ow_id, ow in self.walls.items():
                if ow_id not in chain_walls and (ow.n0 == nid or ow.n1 == nid) and self.wall_axis(ow_id) == perp_axis:
                    other = self.nodes[ow.n1 if ow.n0 == nid else ow.n0]
                    perp_coords.append(other.x if perp_axis == "v" else other.y)
            if axis == "h":
                node.y = new_coord
                if perp_coords:
                    perp_coords.sort()
                    node.x = float(perp_coords[len(perp_coords) // 2])
            else:
                node.x = new_coord
                if perp_coords:
                    perp_coords.sort()
                    node.y = float(perp_coords[len(perp_coords) // 2])
        c_axis = "y" if axis == "h" else "x"
        new_px = self.to_px(0.0, new_coord)[1] if axis == "h" else self.to_px(new_coord, 0.0)[0]
        for c in self.constraints:
            if isinstance(c, EdgeAnchor) and c.wall_id in chain_walls and c.axis == c_axis:
                c.obs_px = new_px
        px_label = f"page {c_axis}={new_px:.1f} px"
        return f"moved wall {wall_id} by {delta_mm:+.0f} mm ({px_label}, CAD {c_axis}={new_coord:.0f} mm)"

    def add_opening(
        self,
        wall_id: str,
        kind: str,
        pt_mm: Pt | None = None,
        offset_mm: float | None = None,
        width_spec: str | float = 910.0,
        swing_pt_mm: Pt | None = None,
        swing: int = 1,
        hinge_pt_mm: Pt | None = None,
        hinge_at_start: bool = True,
        frame_width_mm: float = 45.0,
    ) -> OpeningAnchor:
        if wall_id not in self.walls:
            raise KeyError(f"unknown wall {wall_id}")
        width_mm, mod_code = parse_module_width(width_spec, kind)
        w = self.walls[wall_id]
        a, b = self.wall_pts(wall_id)
        line = LineString([a, b])
        if offset_mm is None:
            offset_mm = line.length / 2.0 if pt_mm is None else float(line.project(Point(pt_mm)))
        # If the opening doesn't fit because `wall_id` is fragmented at an unused degree-2 vertex,
        # auto-coalesce collinear degree-2 segments first and re-target onto the merged wall.
        fits = not (offset_mm - width_mm / 2 < -w.thickness / 2 - 50 or offset_mm + width_mm / 2 > line.length + w.thickness / 2 + 50)
        if not fits:
            center_pt = Point(pt_mm) if pt_mm is not None else line.interpolate(offset_mm)
            if self.coalesce_collinear_walls() > 0:
                if wall_id not in self.walls:
                    wall_id = min(self.walls, key=lambda k: LineString(self.wall_pts(k)).distance(center_pt))
                w = self.walls[wall_id]
                a, b = self.wall_pts(wall_id)
                line = LineString([a, b])
                offset_mm = float(line.project(center_pt))
                fits = not (offset_mm - width_mm / 2 < -w.thickness / 2 - 50 or offset_mm + width_mm / 2 > line.length + w.thickness / 2 + 50)
        if not fits:
            pa_px, pb_px = self.to_px(*a), self.to_px(*b)
            raise ValueError(
                f"a {width_mm:.0f} mm {kind} does not fit on wall {wall_id} (length {line.length:.0f} mm, "
                f"page px ({pa_px[0]:.0f},{pa_px[1]:.0f})->({pb_px[0]:.0f},{pb_px[1]:.0f})) at offset {offset_mm:.0f} mm; "
                f"if fragmented, call merge_walls first"
            )
        if swing_pt_mm is not None:
            dx, dy = b[0] - a[0], b[1] - a[1]
            L = max(math.hypot(dx, dy), 1e-6)
            ux, uy = dx / L, dy / L
            swing = 1 if (-uy * (swing_pt_mm[0] - a[0]) + ux * (swing_pt_mm[1] - a[1])) >= 0 else -1
        if hinge_pt_mm is not None:
            hinge_at_start = bool(line.project(Point(hinge_pt_mm)) <= offset_mm)
        oid = self.next_id("O")
        op = OpeningAnchor(oid, wall_id, kind, float(round(offset_mm)), width_mm, swing, bool(hinge_at_start),
                           mod_code, frame_width_mm)
        self.openings[oid] = op
        return op

    def place_fixture(
        self,
        kind: str,
        host_wall_id: str | None = None,
        side_pt_mm: Pt | None = None,
        near_mm: Pt | None = None,
        length_mm: float = 1200.0,
        depth_mm: float = 600.0,
        count: int = 1,
        label: str = "",
        angle_deg: float = 0.0,
    ) -> Fixture:
        if kind not in FIXTURE_KINDS:
            raise ValueError(f"unknown fixture kind {kind!r}; expected one of {FIXTURE_KINDS}")
        fid = self.next_id("F")
        if host_wall_id is not None and host_wall_id in self.walls:
            w = self.walls[host_wall_id]
            a, b = self.wall_pts(host_wall_id)
            dx, dy = b[0] - a[0], b[1] - a[1]
            L = max(math.hypot(dx, dy), 1e-6)
            ux, uy = dx / L, dy / L
            ang = math.degrees(math.atan2(uy, ux))
            side = 1
            ref_pt = side_pt_mm if side_pt_mm is not None else near_mm
            if ref_pt is not None:
                signed = -uy * (ref_pt[0] - a[0]) + ux * (ref_pt[1] - a[1])
                if abs(signed) >= 5.0:
                    side = 1 if signed >= 0 else -1
            proj = LineString([a, b]).project(Point(near_mm)) if near_mm is not None else L / 2.0
            start = max(0.0, min(L - length_mm, proj - length_mm / 2.0)) if L >= length_mm else proj - length_mm / 2.0
            nx, ny = -uy * side, ux * side
            px = a[0] + ux * start + nx * (w.thickness / 2.0)
            py = a[1] + uy * start + ny * (w.thickness / 2.0)
            fx = Fixture(fid, kind, (_r5(px), _r5(py)), ang, length_mm, depth_mm, side, count, label, host_wall_id)
        else:
            # Freestanding fixture: `near_mm` is the CENTER of the fixture rectangle (intuitive in both px and mm).
            cx, cy = near_mm or (0.0, 0.0)
            if kind == "chimney":
                pos = (cx, cy)
            else:
                rad = math.radians(angle_deg)
                ux, uy = math.cos(rad), math.sin(rad)
                nx, ny = -uy, ux
                pos = (cx - ux * (length_mm / 2.0) - nx * (depth_mm / 2.0),
                       cy - uy * (length_mm / 2.0) - ny * (depth_mm / 2.0))
            fx = Fixture(fid, kind, (_r5(pos[0]), _r5(pos[1])), angle_deg, length_mm, depth_mm, 1, count, label, None)
        self.fixtures[fid] = fx
        return fx

    def add_distance_constraint(
        self,
        wall_a: str,
        face_a: str,
        wall_b: str,
        face_b: str,
        target_mm: float,
        axis: str | None = None,
        weight: float = 12.0,
        source: str = "dimension",
    ) -> DistanceConstraint:
        if wall_a not in self.walls or wall_b not in self.walls:
            raise KeyError(f"unknown wall in distance constraint ({wall_a}, {wall_b})")
        if axis is None:
            ax = self.wall_axis(wall_a) or self.wall_axis(wall_b)
            axis = "y" if ax == "h" else "x"
        cid = self.next_id("D")
        c = DistanceConstraint(cid, (wall_a, face_a), (wall_b, face_b), float(target_mm), axis, weight, source)
        self.constraints.append(c)
        return c

    def add_room_area_constraint(
        self,
        hint_mm: Pt,
        target_m2: float,
        label: str = "",
        weight: float = 4.0,
        source: str = "written_area",
    ) -> RoomAreaConstraint:
        cid = self.next_id("A")
        c = RoomAreaConstraint(cid, hint_mm, float(target_m2), label, weight, source)
        self.constraints.append(c)
        return c

    def _prune_unused_nodes(self) -> None:
        used = {w.n0 for w in self.walls.values()} | {w.n1 for w in self.walls.values()}
        self.nodes = {nid: n for nid, n in self.nodes.items() if nid in used}

    # --- Room derivation and Plan compilation ---

    def derive_room_polygons(self, fallback_footprint: Polygon | None = None) -> list[Polygon]:
        """Enclosed interior room polygons derived directly from the wall graph.

        Once the SceneGraph has been edited (`self.edited`), or whenever the wall loop already
        encloses the building's interior, derive rooms strictly from the wall graph so a stale
        raster-bridged outer contour never creates phantom rooms in open outdoor courtyards.
        """
        if not self.walls:
            return []
        wall_polys = [self.wall_as_plan_wall(w).polygon() for w in self.walls.values() if self.wall_length(w.id) >= 1.0]
        if not wall_polys:
            return []
        union = unary_union(wall_polys)
        # Close sub-5mm floating-point junction slits without ever bridging an open courtyard.
        closed_union = union.buffer(5.0, join_style="mitre")
        filled = unary_union([Polygon(p.exterior) for p in iter_polygons(closed_union)])
        use_fallback = (
            not self.edited
            and fallback_footprint is not None
            and not fallback_footprint.is_empty
            and filled.difference(union).area < 0.70 * max(fallback_footprint.area, 1.0)
        )
        region = filled.union(fallback_footprint) if use_fallback else filled
        holes: list[Polygon] = []
        for piece in iter_polygons(region.difference(union)):
            piece = piece.buffer(-100, join_style="mitre").buffer(100, join_style="mitre")
            for p in iter_polygons(piece):
                if p.area < 1.0e6:
                    continue
                unwalled = p.exterior.difference(union.buffer(60)).length
                if unwalled <= 0.4 * p.exterior.length:
                    holes.append(Polygon(p.exterior))
        holes.sort(key=lambda p: -p.area)
        return holes

    def to_plan(self, fallback_footprint: Polygon | None = None, words=None, ai_rooms=None) -> Plan:
        """Compile the solved SceneGraph into a flat `Plan` for DXF export, scoring, and overlays."""
        # Preserve exact 1-mm coordinates whenever walls come from exact vector PDFs or printed
        # thicknesses (so dimensions like 265, 183, 133, 2782 are never distorted by 5-mm rounding).
        exact_mm = any(w.thickness_locked for w in self.walls.values())
        rnd = (lambda v: float(round(v))) if exact_mm else _r5
        plan = Plan()
        for w in self.walls.values():
            if self.wall_length(w.id) < 1.0:
                continue
            a, b = self.wall_pts(w.id)
            plan.walls.append(Wall(w.id, (rnd(a[0]), rnd(a[1])), (rnd(b[0]), rnd(b[1])), w.thickness, w.exterior))
        valid_walls = {w.id for w in plan.walls}
        for o in self.openings.values():
            if o.wall_id not in valid_walls:
                continue
            plan.openings.append(Opening(
                o.id, o.kind, o.wall_id, rnd(o.offset_mm), o.width_mm, o.swing, o.hinge_at_start, o.frame_width_mm
            ))
        # Derive rooms & restore labels (explicit room_names take priority over OCR / AI).
        from scan2cad.cad.convert import room_spelling

        holes = self.derive_room_polygons(fallback_footprint)
        used_words: set[int] = set()
        for h in holes:
            name = ""
            # Check explicit user/agent names first (last matching wins).
            for pt, nm in reversed(self.room_names):
                if h.contains(Point(pt)):
                    name = nm
                    break
            if not name and words:
                found = []
                for i, wd in enumerate(words):
                    sp = room_spelling(wd.text)
                    if sp and h.contains(Point(*self.to_mm(*wd.center))):
                        found.append((wd.center[1], wd.center[0], sp))
                        used_words.add(i)
                if found:
                    name = " ".join(sp for _, _, sp in sorted(found))
            if not name and ai_rooms:
                for r in ai_rooms:
                    if h.contains(Point(*r["pt_mm"])):
                        name = r["name"].upper()
                        break
            coords = [(rnd(x), rnd(y)) for x, y in h.exterior.coords[:-1]]
            plan.rooms.append(Room(name or "RUM", coords))

        plan.texts = list(self.texts)
        plan.lines = list(self.lines)
        for fx in self.fixtures.values():
            plan.lines.extend(fx.polylines())
            if fx.label:
                c = fx.outline_polygon().representative_point()
                plan.texts.append(Text(fx.label, (rnd(c.x), rnd(c.y)), 180.0))

        # Regenerate overall exterior dimensions from solved exterior geometry.
        ext = [w for w in plan.walls if w.exterior]
        if ext:
            for poly in sorted(iter_polygons(wall_solids(ext)[0]), key=lambda p: -p.area):
                x0, y0, x1, y1 = (rnd(v) for v in poly.bounds)
                if (x1 - x0) >= 2000 and (y1 - y0) >= 2000:
                    n = len(plan.dims) // 2 + 1 if plan.dims else ""
                    plan.dims.append(DimChain([(x0, y1), (x1, y1)], (0.0, 1000.0), f"width{n}"))
                    plan.dims.append(DimChain([(x0, y0), (x0, y1)], (-1000.0, 0.0), f"depth{n}"))

        plan.meta = dict(self.meta)
        plan.meta["room_words"] = sorted(used_words)
        plan.meta["room_names"] = list(self.room_names)
        return plan

    @classmethod
    def from_result(cls, res: Result) -> Scene:
        """Lift a `convert.Result` (flat walls, openings, scale, OCR words) into a connected `Scene`."""
        from scan2cad.cad.ocr import parse_mm

        H = res.page.gray.shape[0]
        scene = cls(
            sx=res.scale.sx,
            sy=res.scale.sy,
            page_height_px=H,
            texts=list(res.plan.texts),
            lines=list(res.plan.lines),
            meta=dict(res.plan.meta),
        )
        # Exterior walls first so interior walls cleanly T-junction into them.
        # Determine outer_sign from res.walls_px when available, or building centroid otherwise.
        ext_polys = [w.polygon() for w in res.plan.walls if w.exterior]
        centroid = unary_union(ext_polys).centroid if ext_polys else Point(0.0, 0.0)
        ordered = sorted(res.plan.walls, key=lambda w: (not w.exterior, -w.length))
        wall_map: dict[str, str] = {}
        for w in ordered:
            outer_sign = 0
            if w.exterior:
                ux, uy = w.direction
                mx, my = 0.5 * (w.a[0] + w.b[0]), 0.5 * (w.a[1] + w.b[1])
                # Left normal (-uy, ux): if pointing away from centroid, outer_sign = +1 else -1.
                dot = (-uy) * (mx - centroid.x) + ux * (my - centroid.y)
                outer_sign = 1 if dot >= 0 else -1
            px0, py0 = res.to_px(*w.a)
            px1, py1 = res.to_px(*w.b)
            snap_tol = max(80.0, 0.6 * w.thickness)
            try:
                we = scene.add_wall(
                    w.a, w.b, w.thickness, w.exterior,
                    snap_tol=snap_tol, ortho_snap=True, outer_sign=outer_sign,
                    obs_px=(px0, py0, px1, py1), add_anchor=True,
                )
                wall_map[w.id] = we.id
            except ValueError:
                continue

        # Re-anchor openings onto the matching (possibly split) scene wall edges.
        for o in res.plan.openings:
            orig_w = next((w for w in res.plan.walls if w.id == o.wall), None)
            if orig_w is None:
                continue
            center = orig_w.point_at(o.offset)
            # Pick the scene edge closest to the opening center (handles walls split by T-junctions).
            best_wid, best_d = None, float("inf")
            for wid, we in scene.walls.items():
                if we.exterior != orig_w.exterior:
                    continue
                d = LineString(scene.wall_pts(wid)).distance(Point(center))
                if d < best_d:
                    best_wid, best_d = wid, d
            if best_wid is not None and best_d <= orig_w.thickness + 100.0:
                try:
                    # Preserve direction-relative swing & hinge when edge direction matches.
                    a, b = scene.wall_pts(best_wid)
                    ux0, uy0 = orig_w.direction
                    L = max(math.dist(a, b), 1e-6)
                    dot = ux0 * (b[0] - a[0]) / L + uy0 * (b[1] - a[1]) / L
                    swing = o.swing if dot >= 0 else -o.swing
                    hinge = o.hinge_at_start if dot >= 0 else not o.hinge_at_start
                    scene.add_opening(best_wid, o.kind, pt_mm=center, width_spec=o.width,
                                      swing=swing, hinge_at_start=hinge)
                except ValueError:
                    pass

        # Scale prior weighted by scale confidence (in solver mm units over ~5 m span).
        lock_scale = res.scale.source == "user" or "known sheet size" in res.scale.source
        s_weight = 5.0 if lock_scale else (2.5 if res.scale.confidence >= 0.85 else 0.05)
        scene.constraints.append(ScalePrior(res.scale.sx, res.scale.sy, weight=s_weight,
                                            source=res.scale.source, lock=lock_scale))

        # Auto-attach printed wall thickness dimensions (e.g. 265, 183, 120, 95) and written
        # overall / interior dimension chains + room areas!
        apply_printed_wall_thicknesses(scene, res.words)
        attach_written_constraints(scene, res.words)
        return scene

    def take_ids(self, plan: Plan) -> None:
        """Give walls and openings the ids they have in `plan`, so that an edit that names one changes that one."""
        ids: dict[str, str] = {}
        for k in self.walls:
            a, b = self.wall_pts(k)
            near = [(min(max(math.dist(a, w.a), math.dist(b, w.b)), max(math.dist(a, w.b), math.dist(b, w.a))), w.id)
                    for w in plan.walls if w.exterior == self.walls[k].exterior and w.id not in ids.values()]
            if near and min(near)[0] <= 100.0:
                ids[k] = min(near)[1]
        for k, o in self.openings.items():
            at = self.wall_as_plan_wall(self.walls[o.wall_id]).point_at(o.offset_mm)
            near = [(math.dist(at, q.center(plan.wall(q.wall))), q.id)
                    for q in plan.openings if q.kind == o.kind and q.id not in ids.values()]
            if near and min(near)[0] <= 100.0:
                ids[k] = min(near)[1]
        self._seq = max([self._seq] + [int(n) + 1 for x in (*plan.walls, *plan.openings) if (n := x.id.lstrip("EIOWD")).isdigit()])
        for k in (*self.walls, *self.openings):  # an id that stands for something else in the plan can't stay either
            if k not in ids:
                ids[k] = self.next_id(k.rstrip("0123456789"))
        for kept in (self.walls, self.openings):
            items = [(ids[k], x) for k, x in kept.items()]
            kept.clear()
            for k, x in items:
                x.id = k
                kept[k] = x
        for x in (*self.openings.values(), *self.fixtures.values(), *self.constraints):
            for f in ("wall_id", "host_wall_id", "wall_a", "wall_b"):
                if getattr(x, f, None) in ids:
                    setattr(x, f, ids[getattr(x, f)])
            for f in ("ref_a", "ref_b"):
                if hasattr(x, f):
                    k, face = getattr(x, f)
                    setattr(x, f, (ids.get(k, k), face))


def apply_printed_wall_thicknesses(scene: Scene, words) -> int:
    """Read wall thickness dimensions printed on the drawing (e.g. '265', '183', '120', '95') and
    lock matching walls to their exact printed mm thickness.

    Returns the number of walls updated.
    """
    from scan2cad.cad.ocr import parse_mm

    if not scene.walls or not words:
        return 0
    wall_lines = {wid: LineString(scene.wall_pts(wid)) for wid in scene.walls}
    updated: set[str] = set()
    ext_printed: list[tuple[float, float]] = []  # (measured_t, printed_t)

    for wd in words:
        v = parse_mm(wd.text)
        if v is None or not (60 <= v <= 520):
            continue
        pt = Point(*scene.to_mm(*wd.center))
        # Find the closest wall within ~450 mm whose current thickness is reasonably close to `v`.
        best = None
        for wid, w in scene.walls.items():
            d = wall_lines[wid].distance(pt)
            if d > max(450.0, 2.2 * w.thickness):
                continue
            rel = abs(v - w.thickness) / max(float(v), 1.0)
            if rel > 0.25:
                continue
            # Prefer orientation match (vertical '265' across horizontal wall, horizontal '183' across vertical wall).
            ax = scene.wall_axis(wid)
            orient_bonus = 0.7 if ((ax == "h" and wd.vertical) or (ax == "v" and not wd.vertical)) else 1.0
            score = (d + 150.0 * rel) * orient_bonus
            if best is None or score < best[0]:
                best = (score, wid, w)
        if best is not None:
            _, wid, w = best
            old_t = w.thickness
            w.thickness = float(v)
            w.thickness_locked = True
            updated.add(wid)
            if w.exterior:
                ext_printed.append((old_t, float(v)))

    # Propagate printed exterior thickness (e.g. '265') to other exterior walls of matching measured thickness.
    if ext_printed:
        # Use the most frequently printed exterior wall thickness.
        vals = [p for _, p in ext_printed]
        dom_ext = max(set(vals), key=vals.count)
        for wid, w in scene.walls.items():
            if w.exterior and wid not in updated and abs(w.thickness - dom_ext) <= 25.0:
                w.thickness = dom_ext
                w.thickness_locked = True
                updated.add(wid)
    return len(updated)


def attach_written_constraints(scene: Scene, words, vector_exact: bool = False) -> None:
    """Attach written room-area constraints, overall outer-face dimensions, and interior wall-to-wall dimensions."""
    from scan2cad.cad.ocr import parse_mm

    if not scene.walls or not words:
        return

    # 1. Written room-area constraints (e.g. '13,0 m²', '24,3m²', '8.9', '43.8').
    area_re = re.compile(r"^(\d{1,3}[.,]\d{1,2})$")
    for wd in words:
        cleaned = re.sub(r"(?:m2|m²|[^\d.,])+$", "", wd.text.strip(), flags=re.I)
        m = area_re.match(cleaned)
        if m:
            val = float(m.group(1).replace(",", "."))
            if 1.0 <= val <= 250.0:
                scene.add_room_area_constraint(scene.to_mm(*wd.center), val, source="ocr_area")

    # 2. Overall outer-face distance constraints.
    ext_edges = [w for w in scene.walls.values() if w.exterior]
    if ext_edges:
        v_ext = [w for w in ext_edges if scene.wall_axis(w.id) == "v" and scene.wall_length(w.id) >= 500.0]
        h_ext = [w for w in ext_edges if scene.wall_axis(w.id) == "h" and scene.wall_length(w.id) >= 500.0]
        if not v_ext:
            v_ext = [w for w in ext_edges if scene.wall_axis(w.id) == "v"]
        if not h_ext:
            h_ext = [w for w in ext_edges if scene.wall_axis(w.id) == "h"]
        if v_ext and h_ext:
            w_left = min(v_ext, key=lambda w: scene.wall_face_coord(w.id, "min", "x"))
            w_right = max(v_ext, key=lambda w: scene.wall_face_coord(w.id, "max", "x"))
            w_bot = min(h_ext, key=lambda w: scene.wall_face_coord(w.id, "min", "y"))
            w_top = max(h_ext, key=lambda w: scene.wall_face_coord(w.id, "max", "y"))
            x0 = scene.wall_face_coord(w_left.id, "min", "x")
            x1 = scene.wall_face_coord(w_right.id, "max", "x")
            y0 = scene.wall_face_coord(w_bot.id, "min", "y")
            y1 = scene.wall_face_coord(w_top.id, "max", "y")
            span_x, span_y = x1 - x0, y1 - y0
            if span_x >= 3000 and span_y >= 3000:
                best_dx, best_dy = None, None
                for wd in words:
                    v = parse_mm(wd.text)
                    if v is None or v < 3000:
                        continue
                    wx, wy = scene.to_mm(*wd.center)
                    if (not wd.vertical and x0 - 0.1 * span_x <= wx <= x1 + 0.1 * span_x
                            and (y1 < wy < y1 + 0.5 * span_y or y0 - 0.5 * span_y < wy < y0)):
                        err = abs(v - span_x) / span_x
                        if err < 0.06 and (best_dx is None or err < best_dx[0]):
                            best_dx = (err, v)
                    if (wd.vertical and y0 - 0.1 * span_y <= wy <= y1 + 0.1 * span_y
                            and (x0 - 0.5 * span_x < wx < x0 or x1 < wx < x1 + 0.5 * span_x)):
                        err = abs(v - span_y) / span_y
                        if err < 0.06 and (best_dy is None or err < best_dy[0]):
                            best_dy = (err, v)
                if best_dx is not None and w_left.id != w_right.id:
                    scene.add_distance_constraint(
                        w_left.id, "min", w_right.id, "max", float(best_dx[1]),
                        axis="x", weight=6.0, source="overall_dim"
                    )
                if best_dy is not None and w_bot.id != w_top.id:
                    scene.add_distance_constraint(
                        w_bot.id, "min", w_top.id, "max", float(best_dy[1]),
                        axis="y", weight=6.0, source="overall_dim"
                    )

    # 3. Interior wall-to-wall dimensions (e.g. '4165', '2782', '3805', '4400', '2315', '1730', '2832').
    # For each written dimension sitting inside the building between two consecutive parallel walls,
    # bind the exact matching face pair (inner-to-inner, outer-to-inner, or center-to-center) within 2.5%.
    for axis, wall_ax, is_vert_text in (("x", "v", False), ("y", "h", True)):
        ws = [w for w in scene.walls.values() if scene.wall_axis(w.id) == wall_ax]
        if len(ws) < 2:
            continue
        for wd in words:
            if wd.vertical != is_vert_text:
                continue
            v = parse_mm(wd.text)
            if v is None or not (550 <= v <= 15000):
                continue
            wx, wy = scene.to_mm(*wd.center)
            along, cross = (wx, wy) if axis == "x" else (wy, wx)
            # Walls spanning the dimension's cross-coordinate.
            spanning = []
            for w in ws:
                a, b = scene.wall_pts(w.id)
                c_lo, c_hi = (min(a[1], b[1]), max(a[1], b[1])) if axis == "x" else (min(a[0], b[0]), max(a[0], b[0]))
                if c_lo - 300 <= cross <= c_hi + 300:
                    mid = scene.wall_face_coord(w.id, "center", axis)
                    spanning.append((mid, w))
            lefts = [(mid, w) for mid, w in spanning if mid < along - 100]
            rights = [(mid, w) for mid, w in spanning if mid > along + 100]
            if not lefts or not rights:
                continue
            _, wa = max(lefts, key=lambda it: it[0])
            _, wb = min(rights, key=lambda it: it[0])
            if wa.id == wb.id:
                continue
            # Check standard architectural face pairs: clear inner (max->min), outer->inner (min->min / max->max), center->center.
            # On exact vector PDFs, only bind interior dimensions that already agree tightly (<= 1.0% and <= 20 mm)
            # so a mis-bound OCR label can never drag an exact vector wall off its drawn CAD position.
            max_rel = 0.010 if vector_exact else 0.025
            max_abs = 20.0 if vector_exact else 80.0
            best_pair = None
            for fa, fb in (("max", "min"), ("min", "min"), ("max", "max"), ("center", "center"), ("min", "max")):
                da = scene.wall_face_coord(wa.id, fa, axis)
                db = scene.wall_face_coord(wb.id, fb, axis)
                diff = abs((db - da) - v)
                err = diff / float(v)
                if err <= max_rel and diff <= max_abs and (best_pair is None or err < best_pair[0]):
                    best_pair = (err, fa, fb)
            if best_pair is not None:
                _, fa, fb = best_pair
                scene.add_distance_constraint(
                    wa.id, fa, wb.id, fb, float(v), axis=axis,
                    weight=2.0 if vector_exact else 5.0, source="interior_dim"
                )


def _constraint_uses_wall(c: Constraint, wall_id: str) -> bool:
    if isinstance(c, (EdgeAnchor, OrthoConstraint)):
        return c.wall_id == wall_id
    if isinstance(c, DistanceConstraint):
        return c.ref_a[0] == wall_id or c.ref_b[0] == wall_id
    if isinstance(c, CollinearConstraint):
        return c.wall_a == wall_id or c.wall_b == wall_id
    return False
