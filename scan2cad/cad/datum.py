"""Datum-axis parametric CAD intermediate representation (`.d2c.json` v1).

Pure data model + serialization + lifting/compilation (zero solver imports).

Design principles:
- **Datum axes (`Axis`)**: Structural walls reference shared named axes (`X0..Xn`, `Y0..Ym`, or angled
  `A0..Ak`) via `ref: "neg" | "center" | "pos"` relative to the axis normal. Orthogonal walls cannot
  slant, T-junctions never fragment host walls, and thickness transitions stay flush by construction.
- **Thickness classes (`ThicknessClass`)**: Walls share class thickness scalars (`t_c`) clustered by
  role + measured thickness so thicknesses are linearly solvable alongside axis positions.
- **Flexible wall ends (`WallEnd`) & `FreeWall` fallback**: Walls terminate at axis intersections,
  `{axis, offset_mm}` stubs/wings, or free lengths; irregular/curved walls use `FreeWall` cleanly.
- **Stable IDs, provenance & locale profiles**: Every entity and constraint carries provenance and
  references stable IDs (never list indices). Metric + imperial lengths and layer/module profiles
  are kept cleanly separated from the core geometry.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from scan2cad.cad.dxf import iter_polygons
from scan2cad.cad.plan import DIM_MARKS, DimStyle, Opening as PlanOpening, Plan, Room as PlanRoom, Text, Wall as PlanWall, wall_polygons
from scan2cad.cad.scene import FIXTURE_KINDS, Fixture, parse_module_width

SCHEMA_VERSION = 1

Pt = tuple[float, float]


# --- Locale profiles & generic length parsing (metric + imperial) ---------------------------------

PROFILES: dict[str, dict[str, Any]] = {
    "se": {
        "name": "Swedish (BYGG / SIS)",
        "units": "mm",
        "layers": {
            "wall_ext": "A-VAGG-YTTER",
            "wall_int": "A-VAGG-INRE",
            "door": "A-DORR",
            "window": "A-FONSTER",
            "room": "A-RUM",
            "fixture": "A-INREDNING",
            "dimension": "A-MATT",
            "text": "A-TEXT",
            "other": "A-OVRIGT",
        },
        "default_door_frame_mm": 45.0,
    },
    "generic": {
        "name": "Generic Metric",
        "units": "mm",
        "layers": {
            "wall_ext": "WALL-EXT",
            "wall_int": "WALL-INT",
            "door": "DOOR",
            "window": "WINDOW",
            "room": "ROOM",
            "fixture": "FIXTURE",
            "dimension": "DIM",
            "text": "TEXT",
            "other": "OTHER",
        },
        "default_door_frame_mm": 45.0,
    },
    "imperial": {
        "name": "US / Imperial (AIA)",
        "units": "in",
        "layers": {
            "wall_ext": "A-WALL-EXTR",
            "wall_int": "A-WALL-INTR",
            "door": "A-DOOR",
            "window": "A-GLAZ",
            "room": "A-AREA-IDEN",
            "fixture": "A-FURN-FIXT",
            "dimension": "A-ANNO-DIMS",
            "text": "A-ANNO-TEXT",
            "other": "A-DETL",
        },
        "default_door_frame_mm": 38.1,  # 1.5" jamb
    },
}

_IMP_FT_IN_RE = re.compile(
    r"""^\s*(\d+)\s*['′]\s*(?:[-]?\s*(\d+(?:\.\d+)?)(?:\s+(\d+)\s*/\s*(\d+))?\s*["″]?)?\s*$"""
)
_IMP_IN_RE = re.compile(r"""^\s*(\d+(?:\.\d+)?)(?:\s+(\d+)\s*/\s*(\d+))?\s*["″]\s*$""")
_METRIC_M_RE = re.compile(r"^\s*(\d+(?:[.,]\d+)?)\s*m\s*$", re.I)
_METRIC_CM_RE = re.compile(r"^\s*(\d+(?:[.,]\d+)?)\s*cm\s*$", re.I)
_METRIC_MM_RE = re.compile(r"^\s*(\d+(?:\s+\d{3})*(?:[.,]\d+)?)\s*(?:mm)?\s*$", re.I)


def parse_length_mm(spec: str | float | int) -> float | None:
    """Parse a generic architectural length into millimetres.

    Supports:
    - Millimetres: `4165`, `"4 165"`, `"4165 mm"`
    - Metres / cm: `"4.165 m"`, `"4,2 m"`, `"265 cm"`
    - Imperial feet & inches: `"12'-6\""`, `"12' 6 1/2\""`, `"10'"`, `"36\""`
    """
    if isinstance(spec, (int, float)):
        return float(spec) if math.isfinite(spec) else None
    s = str(spec).strip()
    if not s:
        return None
    m = _IMP_FT_IN_RE.match(s)
    if m:
        feet = float(m.group(1))
        inches = float(m.group(2)) if m.group(2) else 0.0
        if m.group(3) and m.group(4) and float(m.group(4)) != 0:
            inches += float(m.group(3)) / float(m.group(4))
        return round((feet * 12.0 + inches) * 25.4, 3)
    m = _IMP_IN_RE.match(s)
    if m:
        inches = float(m.group(1))
        if m.group(2) and m.group(3) and float(m.group(3)) != 0:
            inches += float(m.group(2)) / float(m.group(3))
        return round(inches * 25.4, 3)
    m = _METRIC_M_RE.match(s)
    if m:
        return round(float(m.group(1).replace(",", ".")) * 1000.0, 3)
    m = _METRIC_CM_RE.match(s)
    if m:
        return round(float(m.group(1).replace(",", ".")) * 10.0, 3)
    m = _METRIC_MM_RE.match(s)
    if m:
        raw = m.group(1).replace(" ", "").replace(",", ".")
        try:
            return float(raw)
        except ValueError:
            return None
    return None


# --- Provenance & document metadata ---------------------------------------------------------------


@dataclass
class Provenance:
    source: str = "auto"  # "vector_pdf" | "raster_cv" | "ocr" | "agent" | "user" | "estimated(area_calibration)"
    evidence_ids: list[str] = field(default_factory=list)
    confidence: float = 1.0


@dataclass
class PageTransform:
    sx: float = 10.0  # mm per page px along X
    sy: float = 10.0  # mm per page px along Y
    page_height_px: int = 1000
    page_width_px: int = 1000
    rotation_deg: float = 0.0
    scale_source: str = "prior"
    scale_locked: bool = False

    def to_mm(self, x_px: float, y_px: float) -> Pt:
        return x_px * self.sx, (self.page_height_px - y_px) * self.sy

    def to_px(self, x_mm: float, y_mm: float) -> Pt:
        return x_mm / max(self.sx, 1e-9), self.page_height_px - y_mm / max(self.sy, 1e-9)

    @property
    def mean_scale(self) -> float:
        return 0.5 * (self.sx + self.sy)


# --- Core parametric entities ---------------------------------------------------------------------


@dataclass
class ThicknessClass:
    """Shared linear wall-thickness variable `t_c` (clustered by role + measured thickness)."""

    id: str  # e.g. "T_ext_0", "T_int_0"
    role: str  # "exterior" | "interior"
    thickness_mm: float
    measured_mm: float
    locked: bool = False
    provenance: Provenance = field(default_factory=Provenance)


@dataclass
class Axis:
    """A datum line `nx * x + ny * y = pos_mm` in CAD mm.

    - Vertical (`orientation="v"`): `normal = (1.0, 0.0)`, `pos_mm = x`.
    - Horizontal (`orientation="h"`): `normal = (0.0, 1.0)`, `pos_mm = y`.
    - Angled (`orientation="a"`): unit `normal = (nx, ny)` (with `ny > 0` or `nx > 0`).
    """

    id: str  # e.g. "X0", "Y0", "A0"
    orientation: str  # "v" | "h" | "a"
    pos_mm: float
    evidence_px: float | None = None  # observed image coordinate along axis normal (for v/h: x_px or y_px)
    normal: tuple[float, float] = (1.0, 0.0)
    family_id: str | None = None  # angled wings sharing one theta
    pinned: bool = False
    merge_shifts_mm: list[float] = field(default_factory=list)  # explicit audit log of auto-merge shifts
    provenance: Provenance = field(default_factory=Provenance)

    def __post_init__(self) -> None:
        if self.orientation == "v":
            self.normal = (1.0, 0.0)
        elif self.orientation == "h":
            self.normal = (0.0, 1.0)
        else:
            nx, ny = self.normal
            L = math.hypot(nx, ny)
            if L > 1e-9:
                self.normal = (nx / L, ny / L)

    @property
    def tangent(self) -> tuple[float, float]:
        """Unit direction vector along the axis (`(-ny, nx)` for consistent left/right orientation)."""
        nx, ny = self.normal
        # For vertical (nx=1,ny=0): tangent=(0,1) (+Y up); for horizontal (nx=0,ny=1): tangent=(1,0) (+X right).
        if self.orientation == "h":
            return (1.0, 0.0)
        if self.orientation == "v":
            return (0.0, 1.0)
        return (-ny, nx)


@dataclass
class WallEnd:
    """Termination of a `WallSpan` along its host axis.

    - Axis intersection: `axis_id="Y1", offset_mm=0.0` (snaps cleanly to `Y1`).
    - Stub / wing wall offset from an axis: `axis_id="Y1", offset_mm=1200.0`.
    - Free end (no crossing axis): `axis_id=None, free_mm=4200.0`.
    """

    axis_id: str | None = None
    offset_mm: float = 0.0
    free_mm: float | None = None  # coordinate along host axis tangent when `axis_id is None`
    join_rule: str = "axis"  # "axis" | "center" | "neg_face" | "pos_face"


@dataclass
class WallSpan:
    """A structural wall hosted on a datum `Axis` with face-reference alignment.

    `ref` defines which line of the wall lies on `axis`:
    - `"neg"`: negative-normal face lies on `axis` (centerline = `pos_mm + 0.5 * t`)
    - `"center"`: centerline lies on `axis` (centerline = `pos_mm`)
    - `"pos"`: positive-normal face lies on `axis` (centerline = `pos_mm - 0.5 * t`)
    """

    id: str
    axis_id: str
    start: WallEnd
    end: WallEnd
    thickness_class_id: str
    ref: str = "center"  # "neg" | "center" | "pos"
    exterior: bool = False
    outer_sign: int = 0  # +1 = +normal side is outside, -1 = -normal side is outside
    layer: str = ""
    provenance: Provenance = field(default_factory=Provenance)

    def face_coeff(self, face: str) -> float:
        """Linear coefficient `c` such that `face_coord = axis.pos_mm + c * thickness_mm`.

        `face` in `{"neg", "center", "pos", "outer", "inner"}`.
        """
        # First compute centerline offset relative to axis.pos_mm.
        if self.ref == "neg":
            c_mid = 0.5
        elif self.ref == "pos":
            c_mid = -0.5
        else:
            c_mid = 0.0
        if face == "center":
            return c_mid
        if face == "neg":
            return c_mid - 0.5
        if face == "pos":
            return c_mid + 0.5
        if face == "outer":
            if self.outer_sign > 0:
                return c_mid + 0.5
            if self.outer_sign < 0:
                return c_mid - 0.5
            return c_mid
        if face == "inner":
            if self.outer_sign > 0:
                return c_mid - 0.5
            if self.outer_sign < 0:
                return c_mid + 0.5
            return c_mid
        raise ValueError(f"unknown wall face reference {face!r}")


@dataclass
class FreeWall:
    """Fallback wall defined by explicit `(a_mm, b_mm)` endpoints for curved/irregular geometry."""

    id: str
    a_mm: Pt
    b_mm: Pt
    thickness_mm: float
    exterior: bool = False
    layer: str = ""
    provenance: Provenance = field(default_factory=Provenance)


@dataclass
class DatumOpening:
    """Door, window, sliding door, garage door, or cased opening hosted on a `WallSpan` or `FreeWall`.

    Uses wall-relative `side: "left" | "right"` and `hinge: "start" | "end"` so it works identically
    on orthogonal and angled walls.
    """

    id: str
    wall_id: str
    kind: str  # "door" | "sliding_door" | "window" | "garage_door" | "opening"
    width_mm: float
    offset_mm: float  # distance along wall from start -> end to opening center
    module_code: str | None = None
    frame_width_mm: float = 45.0
    anchor_mode: str = "offset"  # "offset" | "axis_offset" | "centered"
    anchor_axis_id: str | None = None
    anchor_offset_mm: float = 0.0
    side: str = "left"  # "left" (+1) | "right" (-1) relative to wall start->end
    hinge: str = "start"  # "start" | "end"
    layer: str = ""
    provenance: Provenance = field(default_factory=Provenance)


@dataclass
class ZoneDivider:
    """Non-wall boundary splitting open-plan zones (e.g. KÖK | ENTRÉ) so room areas validate cleanly."""

    id: str
    a_mm: Pt
    b_mm: Pt
    kind: str = "open_plan_zone"
    provenance: Provenance = field(default_factory=Provenance)


@dataclass
class DatumFixture:
    """Standard architectural fixture (anchored to a wall face or freestanding)."""

    id: str
    kind: str  # one of FIXTURE_KINDS
    pos_mm: Pt
    angle_deg: float = 0.0
    length_mm: float = 1200.0
    depth_mm: float = 600.0
    side: str = "left"  # "left" | "right"
    count: int = 1
    label: str = ""
    host_wall_id: str | None = None
    host_face: str = "pos"
    layer: str = ""
    provenance: Provenance = field(default_factory=Provenance)


@dataclass
class RoomRecord:
    """First-class room entity so written area checks bind to a stable room ID."""

    id: str
    name: str
    polygon_mm: list[Pt] = field(default_factory=list)
    label_mm: Pt | None = None
    written_area_m2: float | None = None
    computed_area_m2: float | None = None
    provenance: Provenance = field(default_factory=Provenance)


# --- Typed constraints (stable IDs, explicit priority: hard | soft | reference) -------------------


@dataclass
class FaceRef:
    """Structured reference to either an axis (`kind="axis"`) or a wall face (`kind="wall_face"`)."""

    kind: str  # "axis" | "wall_face" | "thickness"
    target_id: str  # axis_id, wall_id or thickness class id
    face: str = "center"  # for wall_face: "neg" | "center" | "pos" | "outer" | "inner"


@dataclass
class DatumConstraint:
    """Linear parametric constraint on axes and/or wall thickness classes.

    `kind`:
    - `"distance"`: `coord(ref_b) - coord(ref_a) == target_mm` (signed, or positive along orientation).
    - `"dim_chain"`: sequence of `stops: list[FaceRef]` with `values_mm: list[float]` (len = len(stops)-1).
    - `"thickness"`: `thickness_class[target_id] == target_mm`.
    - `"equal_spacing"`: `(axis_b - axis_a) == (axis_c - axis_b)` using 3 `stops`.

    `priority`:
    - `"hard"`: Tier 1 exact constraint (participates in rank-based DOF & minimal conflict detection).
    - `"soft"`: Tier 2 weighted constraint solved strictly inside Tier-1 nullspace.
    - `"reference"`: Driven/checked only (never enforced; checked within `rounding_tol_mm`).
    """

    id: str
    kind: str  # "distance" | "dim_chain" | "thickness" | "equal_spacing"
    orientation: str  # "v" (X coords) | "h" (Y coords) | "a" | "t" (thickness)
    priority: str = "hard"  # "hard" | "soft" | "reference"
    stops: list[FaceRef] = field(default_factory=list)
    values_mm: list[float] = field(default_factory=list)
    weight: float = 10.0
    rounding_tol_mm: float = 5.0
    hold: str = "auto"  # "auto" | "start" | "end" | "both"
    construction: bool = False  # not on the drawing: added by constrain() so that the plan is fully constrained
    derived: bool = False  # a "reference" that follows from the others and always agrees with them
    provenance: Provenance = field(default_factory=Provenance)


@dataclass
class DimView:
    """How a person wants one dimension drawn, see dimensions.py. What is None or empty is as usual."""

    shown: bool | None = None  # in the DXF and DWG
    side: str = ""  # what offset_mm counts from: the "low" or "high" side of the building, or "inside", the middle of what it measures
    offset_mm: float = 0.0
    text_mm: float = 0.0  # how far the number is from the middle, along the line


# --- Derived solve cache (never source of truth!) -------------------------------------------------


@dataclass
class ConflictSet:
    constraint_ids: list[str]
    max_residual_mm: float
    suggested_drop_id: str | None = None
    message: str = ""


@dataclass
class SolveCache:
    converged: bool = True
    solve_ms: float = 0.0
    total_vars: int = 0
    rank_hard: int = 0
    remaining_dof: int = 0
    axis_status: dict[str, str] = field(default_factory=dict)  # axis_id -> "pinned"|"constrained"|"image_anchored"|"conflict"
    class_status: dict[str, str] = field(default_factory=dict)
    constraint_residuals_mm: dict[str, float] = field(default_factory=dict)
    reference_residuals_mm: dict[str, float] = field(default_factory=dict)
    conflicts: list[ConflictSet] = field(default_factory=list)
    thickness_violations: list[str] = field(default_factory=list)
    merge_report: list[str] = field(default_factory=list)


# --- Top-level DatumModel (.d2c.json root) --------------------------------------------------------


@dataclass
class DatumModel:
    schema_version: int = SCHEMA_VERSION
    profile: str = "se"
    source_filename: str = ""
    source_sha256: str = ""
    transform: PageTransform = field(default_factory=PageTransform)
    thickness_classes: dict[str, ThicknessClass] = field(default_factory=dict)
    axes: dict[str, Axis] = field(default_factory=dict)
    walls: dict[str, WallSpan] = field(default_factory=dict)
    free_walls: dict[str, FreeWall] = field(default_factory=dict)
    openings: dict[str, DatumOpening] = field(default_factory=dict)
    dividers: dict[str, ZoneDivider] = field(default_factory=dict)
    fixtures: dict[str, DatumFixture] = field(default_factory=dict)
    rooms: dict[str, RoomRecord] = field(default_factory=dict)
    constraints: dict[str, DatumConstraint] = field(default_factory=dict)
    dim_views: dict[str, DimView] = field(default_factory=dict)
    dim_style: DimStyle = field(default_factory=DimStyle)
    texts: list[Text] = field(default_factory=list)
    lines: list[list[Pt]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
    solve_cache: SolveCache | None = None  # derived cache, recomputed by datum_solver
    _seq: int = 0

    def next_id(self, prefix: str) -> str:
        taken = (
            set(self.thickness_classes) | set(self.axes) | set(self.walls) | set(self.free_walls)
            | set(self.openings) | set(self.dividers) | set(self.fixtures)
            | set(self.rooms) | set(self.constraints)
        )
        while f"{prefix}{self._seq}" in taken:
            self._seq += 1
        out = f"{prefix}{self._seq}"
        self._seq += 1
        return out

    def layer_name(self, role: str) -> str:
        prof = PROFILES.get(self.profile, PROFILES["se"])
        return str(prof["layers"].get(role, role.upper()))

    # --- Geometry evaluation (pure math from current axes & thickness classes) ---

    def wall_thickness(self, wall_id: str) -> float:
        if wall_id in self.walls:
            w = self.walls[wall_id]
            return self.thickness_classes[w.thickness_class_id].thickness_mm
        return self.free_walls[wall_id].thickness_mm

    def wall_face_mm(self, wall_id: str, face: str = "center") -> float:
        """Signed normal coordinate (mm) of `wall_id`'s specified face along its host axis normal."""
        w = self.walls[wall_id]
        ax = self.axes[w.axis_id]
        t = self.thickness_classes[w.thickness_class_id].thickness_mm
        return ax.pos_mm + w.face_coeff(face) * t

    def set_thickness(self, class_id: str, thickness_mm: float) -> None:
        """Change a thickness class. Wall ends that lie half a thickness in from a crossing wall's face stay flush with it."""
        c = self.thickness_classes[class_id]
        half, change = c.thickness_mm / 2, (thickness_mm - c.thickness_mm) / 2
        for w in self.walls.values():
            if w.thickness_class_id == class_id:
                for end in (w.start, w.end):
                    if end.axis_id and abs(abs(end.offset_mm) - half) < 0.1 * half:
                        end.offset_mm += math.copysign(change, end.offset_mm)
        c.thickness_mm = thickness_mm

    def _end_coord_along(self, host: Axis, end: WallEnd, wall_t: float) -> float:
        """Resolve a `WallEnd` into a scalar coordinate along `host.tangent`."""
        if end.axis_id is not None and end.axis_id in self.axes:
            other = self.axes[end.axis_id]
            nx1, ny1 = host.normal
            nx2, ny2 = other.normal
            det = nx1 * ny2 - ny1 * nx2
            if abs(det) > 1e-4:
                # Solve n1 . p = d1, n2 . p = d2
                d1, d2 = host.pos_mm, other.pos_mm
                px = (d1 * ny2 - ny1 * d2) / det
                py = (nx1 * d2 - d1 * nx2) / det
                tx, ty = host.tangent
                return px * tx + py * ty + end.offset_mm
        if end.free_mm is not None:
            return end.free_mm + end.offset_mm
        return end.offset_mm

    def wall_endpoints_mm(self, wall_id: str) -> tuple[Pt, Pt]:
        """Compute exact centerline endpoints `(a_mm, b_mm)` for either a `WallSpan` or `FreeWall`."""
        if wall_id in self.free_walls:
            fw = self.free_walls[wall_id]
            return fw.a_mm, fw.b_mm
        w = self.walls[wall_id]
        ax = self.axes[w.axis_id]
        t = self.thickness_classes[w.thickness_class_id].thickness_mm
        c_pos = ax.pos_mm + w.face_coeff("center") * t
        s0 = self._end_coord_along(ax, w.start, t)
        s1 = self._end_coord_along(ax, w.end, t)
        nx, ny = ax.normal
        tx, ty = ax.tangent
        a = (nx * c_pos + tx * s0, ny * c_pos + ty * s0)
        b = (nx * c_pos + tx * s1, ny * c_pos + ty * s1)
        return a, b

    def wall_length_mm(self, wall_id: str) -> float:
        a, b = self.wall_endpoints_mm(wall_id)
        return math.dist(a, b)

    def wall_as_plan_wall(self, wall_id: str) -> PlanWall:
        a, b = self.wall_endpoints_mm(wall_id)
        if wall_id in self.walls:
            w = self.walls[wall_id]
            return PlanWall(w.id, a, b, self.wall_thickness(wall_id), w.exterior)
        fw = self.free_walls[wall_id]
        return PlanWall(fw.id, a, b, fw.thickness_mm, fw.exterior)

    # --- Mutations ---

    def add_thickness_class(
        self,
        role: str,
        thickness_mm: float,
        tol_mm: float = 12.0,
        locked: bool = False,
        provenance: Provenance | None = None,
    ) -> ThicknessClass:
        """Find a matching thickness class within `tol_mm` for `role`, or create a new class."""
        for tc in self.thickness_classes.values():
            if tc.role == role and abs(tc.thickness_mm - thickness_mm) <= tol_mm:
                return tc
        prefix = "T_ext_" if role == "exterior" else "T_int_"
        tid = self.next_id(prefix)
        tc = ThicknessClass(
            id=tid, role=role, thickness_mm=float(thickness_mm),
            measured_mm=float(thickness_mm), locked=locked,
            provenance=provenance or Provenance(),
        )
        self.thickness_classes[tid] = tc
        return tc

    def find_or_create_axis(
        self,
        orientation: str,
        pos_mm: float,
        merge_tol_mm: float = 25.0,
        evidence_px: float | None = None,
        normal: tuple[float, float] | None = None,
        provenance: Provenance | None = None,
    ) -> tuple[Axis, float]:
        """Snap to an existing matching axis within `merge_tol_mm`, or create a new axis.

        Returns `(axis, merge_shift_mm)` so every auto-merge distance is explicitly recorded.
        """
        best_ax: Axis | None = None
        best_diff = merge_tol_mm + 1e-6
        for ax in self.axes.values():
            if ax.orientation != orientation:
                continue
            if orientation == "a" and normal is not None:
                if abs(ax.normal[0] * normal[0] + ax.normal[1] * normal[1]) < 0.999:
                    continue
            diff = abs(ax.pos_mm - pos_mm)
            if diff <= best_diff:
                best_diff = diff
                best_ax = ax
        if best_ax is not None:
            shift = best_ax.pos_mm - pos_mm
            if abs(shift) >= 0.1:
                best_ax.merge_shifts_mm.append(round(shift, 2))
            return best_ax, shift
        prefix = "X" if orientation == "v" else ("Y" if orientation == "h" else "A")
        aid = self.next_id(prefix)
        norm = (1.0, 0.0) if orientation == "v" else ((0.0, 1.0) if orientation == "h" else (normal or (1.0, 0.0)))
        ax = Axis(
            id=aid, orientation=orientation, pos_mm=float(pos_mm),
            evidence_px=evidence_px, normal=norm,
            provenance=provenance or Provenance(),
        )
        self.axes[aid] = ax
        return ax, 0.0

    def merge_axes(self, keep_id: str, drop_id: str) -> str:
        """Merge `drop_id` into `keep_id`, retargeting all walls, wall ends, openings, and constraints."""
        if keep_id not in self.axes or drop_id not in self.axes or keep_id == drop_id:
            raise ValueError(f"invalid axes to merge: {keep_id}, {drop_id}")
        ak, ad = self.axes[keep_id], self.axes[drop_id]
        if ak.orientation != ad.orientation:
            raise ValueError(f"cannot merge axes of different orientations ({ak.orientation} vs {ad.orientation})")
        shift = ak.pos_mm - ad.pos_mm
        ak.merge_shifts_mm.append(round(shift, 2))
        for w in self.walls.values():
            if w.axis_id == drop_id:
                w.axis_id = keep_id
            if w.start.axis_id == drop_id:
                w.start.axis_id = keep_id
            if w.end.axis_id == drop_id:
                w.end.axis_id = keep_id
        for o in self.openings.values():
            if o.anchor_axis_id == drop_id:
                o.anchor_axis_id = keep_id
        for c in self.constraints.values():
            for st in c.stops:
                if st.kind == "axis" and st.target_id == drop_id:
                    st.target_id = keep_id
        del self.axes[drop_id]
        return f"merged {drop_id} into {keep_id} (shift {shift:+.1f} mm)"

    def split_axis(self, axis_id: str, wall_ids: list[str]) -> Axis:
        """Detach `wall_ids` from `axis_id` onto a newly created parallel axis at the same position."""
        if axis_id not in self.axes:
            raise KeyError(f"unknown axis {axis_id}")
        src = self.axes[axis_id]
        prefix = "X" if src.orientation == "v" else ("Y" if src.orientation == "h" else "A")
        new_id = self.next_id(prefix)
        new_ax = Axis(
            id=new_id, orientation=src.orientation, pos_mm=src.pos_mm,
            evidence_px=src.evidence_px, normal=src.normal, family_id=src.family_id,
            provenance=Provenance(source="agent", evidence_ids=[axis_id]),
        )
        self.axes[new_id] = new_ax
        for wid in wall_ids:
            if wid in self.walls and self.walls[wid].axis_id == axis_id:
                self.walls[wid].axis_id = new_id
        return new_ax

    def rescale(self, factor: float) -> None:
        """Make everything `factor` times larger, for when the user sets the scale from a known length.

        Dimensions become checks only: at the old scale they may have been bound to the wrong lengths.
        """
        def pt(p: Pt) -> Pt:
            return p[0] * factor, p[1] * factor

        self.transform.sx *= factor
        self.transform.sy *= factor
        for ax in self.axes.values():
            ax.pos_mm *= factor
            ax.merge_shifts_mm = [round(v * factor, 2) for v in ax.merge_shifts_mm]
        for tc in self.thickness_classes.values():
            tc.thickness_mm *= factor
            tc.measured_mm *= factor
        for w in self.walls.values():
            for end in (w.start, w.end):
                end.offset_mm *= factor
                if end.free_mm is not None:
                    end.free_mm *= factor
        for fw in self.free_walls.values():
            fw.a_mm, fw.b_mm, fw.thickness_mm = pt(fw.a_mm), pt(fw.b_mm), fw.thickness_mm * factor
        for o in self.openings.values():
            o.width_mm *= factor
            o.offset_mm *= factor
            o.anchor_offset_mm *= factor
        for d in self.dividers.values():
            d.a_mm, d.b_mm = pt(d.a_mm), pt(d.b_mm)
        for f in self.fixtures.values():
            f.pos_mm, f.length_mm, f.depth_mm = pt(f.pos_mm), f.length_mm * factor, f.depth_mm * factor
        for r in self.rooms.values():
            r.polygon_mm = [pt(p) for p in r.polygon_mm]
            r.label_mm = pt(r.label_mm) if r.label_mm is not None else None
        for t in self.texts:
            t.pos, t.height = pt(t.pos), t.height * factor
        self.lines = [[pt(p) for p in line] for line in self.lines]
        for v in self.dim_views.values():
            v.offset_mm *= factor
            v.text_mm *= factor
        for c in self.constraints.values():
            c.priority = "reference"

    # --- Room derivation & Plan compilation ---

    def derive_rooms(self, fallback_footprint: Polygon | None = None) -> list[Polygon]:
        """Derive enclosed room polygons from wall spans, free walls, and optional open-plan zone dividers."""
        solid_walls = []
        for wid in list(self.walls) + list(self.free_walls):
            pw = self.wall_as_plan_wall(wid)
            if pw.length >= 1.0:
                solid_walls.append(pw)
        if not solid_walls:
            return []
        union = unary_union(wall_polygons(solid_walls))
        closed_union = union.buffer(5.0, join_style="mitre")
        filled = unary_union([Polygon(p.exterior) for p in iter_polygons(closed_union)])
        use_fb = (
            fallback_footprint is not None
            and not fallback_footprint.is_empty
            and filled.difference(union).area < 0.70 * max(fallback_footprint.area, 1.0)
        )
        region = filled.union(fallback_footprint) if use_fb else filled
        # Virtual open-plan dividers split interior space into sub-zones without creating real walls.
        cut_geom = union
        if self.dividers:
            div_polys = [
                LineString([d.a_mm, d.b_mm]).buffer(2.0, cap_style="flat")
                for d in self.dividers.values()
                if math.dist(d.a_mm, d.b_mm) >= 50.0
            ]
            if div_polys:
                cut_geom = unary_union([union, *div_polys])
        holes: list[Polygon] = []
        for piece in iter_polygons(region.difference(cut_geom)):
            piece = piece.buffer(-80, join_style="mitre").buffer(80, join_style="mitre")
            for p in iter_polygons(piece):
                if p.area < 1.0e6:
                    continue
                unwalled = p.exterior.difference(cut_geom.buffer(60)).length
                if unwalled <= 0.45 * p.exterior.length:
                    holes.append(Polygon(p.exterior))
        holes.sort(key=lambda p: -p.area)
        return holes

    def compile_to_plan(self, fallback_footprint: Polygon | None = None, round_mm: float = 0.1) -> Plan:
        """Compile this `DatumModel` into a flat `Plan` for DXF export, scoring, and overlays."""
        rnd = (lambda v: round(round(v / round_mm) * round_mm, 6)) if round_mm > 0 else float
        plan = Plan()
        all_wall_ids = list(self.walls) + list(self.free_walls)
        for wid in all_wall_ids:
            pw = self.wall_as_plan_wall(wid)
            if pw.length < 1.0:
                continue
            plan.walls.append(PlanWall(
                pw.id,
                (rnd(pw.a[0]), rnd(pw.a[1])),
                (rnd(pw.b[0]), rnd(pw.b[1])),
                rnd(pw.thickness),
                pw.exterior,
            ))
        valid_walls = {w.id: w for w in plan.walls}
        for o in self.openings.values():
            if o.wall_id not in valid_walls:
                continue
            pw = valid_walls[o.wall_id]
            off = o.offset_mm
            if o.anchor_mode == "centered":
                off = pw.length / 2.0
            elif o.anchor_mode == "axis_offset" and o.anchor_axis_id and o.wall_id in self.walls:
                w = self.walls[o.wall_id]
                host = self.axes[w.axis_id]
                t = self.wall_thickness(o.wall_id)
                s0 = self._end_coord_along(host, w.start, t)
                s_anc = self._end_coord_along(host, WallEnd(axis_id=o.anchor_axis_id), t)
                off = (s_anc - s0) + o.anchor_offset_mm
            plan.openings.append(PlanOpening(
                o.id, o.kind, o.wall_id, rnd(off), rnd(o.width_mm),
                1 if o.side == "left" else -1,
                o.hinge == "start",
                rnd(o.frame_width_mm),
            ))

        # Rooms: match derived polygons against first-class RoomRecords by label_mm (or polygon overlap).
        holes = self.derive_rooms(fallback_footprint)
        matched_recs: set[str] = set()
        for h in holes:
            name = "RUM"
            for rid, rec in self.rooms.items():
                if rid in matched_recs:
                    continue
                if rec.label_mm is not None and h.contains(Point(rec.label_mm)):
                    name = rec.name
                    rec.polygon_mm = [(rnd(x), rnd(y)) for x, y in h.exterior.coords[:-1]]
                    rec.computed_area_m2 = round(h.area / 1e6, 2)
                    matched_recs.add(rid)
                    break
            coords = [(rnd(x), rnd(y)) for x, y in h.exterior.coords[:-1]]
            plan.rooms.append(PlanRoom(name, coords))

        plan.texts = list(self.texts)
        plan.lines = list(self.lines)
        for fx in self.fixtures.values():
            shape = Fixture(fx.id, fx.kind, fx.pos_mm, fx.angle_deg, fx.length_mm, fx.depth_mm, 1 if fx.side == "left" else -1, fx.count)
            plan.lines.extend([(rnd(x), rnd(y)) for x, y in line] for line in shape.polylines())
            if fx.label:
                c = shape.outline_polygon().representative_point()
                plan.texts.append(Text(fx.label, (rnd(c.x), rnd(c.y)), 180.0))

        from scan2cad.cad.dimensions import dimensions  # it needs this module

        plan.dims = [d.chain(rnd) for d in dimensions(self, plan) if d.shown]
        plan.dim_style = replace(self.dim_style)

        plan.meta = dict(self.meta)
        plan.meta["datum_schema_version"] = self.schema_version
        plan.meta["profile"] = self.profile
        return plan

    # --- Serialization (.d2c.json v1) & schema migration ---

    def to_dict(self, include_solve_cache: bool = True) -> dict[str, Any]:
        d: dict[str, Any] = {
            "schema_version": self.schema_version,
            "profile": self.profile,
            "source_filename": self.source_filename,
            "source_sha256": self.source_sha256,
            "transform": asdict(self.transform),
            "thickness_classes": {k: asdict(v) for k, v in self.thickness_classes.items()},
            "axes": {k: asdict(v) for k, v in self.axes.items()},
            "walls": {k: asdict(v) for k, v in self.walls.items()},
            "free_walls": {k: asdict(v) for k, v in self.free_walls.items()},
            "openings": {k: asdict(v) for k, v in self.openings.items()},
            "dividers": {k: asdict(v) for k, v in self.dividers.items()},
            "fixtures": {k: asdict(v) for k, v in self.fixtures.items()},
            "rooms": {k: asdict(v) for k, v in self.rooms.items()},
            "constraints": {k: asdict(v) for k, v in self.constraints.items()},
            "dim_views": {k: asdict(v) for k, v in self.dim_views.items()},
            "dim_style": asdict(self.dim_style),
            "texts": [asdict(t) for t in self.texts],
            "lines": [[list(p) for p in pl] for pl in self.lines],
            "meta": dict(self.meta),
            "_seq": self._seq,
        }
        if include_solve_cache and self.solve_cache is not None:
            d["solve_cache"] = asdict(self.solve_cache)
        return d

    def to_json(self, indent: int = 2, include_solve_cache: bool = True) -> str:
        return json.dumps(self.to_dict(include_solve_cache=include_solve_cache), indent=indent, ensure_ascii=False)

    def save(self, path: str | Path, include_solve_cache: bool = True) -> Path:
        p = Path(path)
        p.write_text(self.to_json(include_solve_cache=include_solve_cache), encoding="utf-8")
        return p

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> DatumModel:
        data = migrate(dict(raw))

        def _prov(d: dict | None) -> Provenance:
            if not d:
                return Provenance()
            return Provenance(
                source=str(d.get("source", "auto")),
                evidence_ids=list(d.get("evidence_ids", [])),
                confidence=float(d.get("confidence", 1.0)),
            )

        tr_d = data.get("transform", {})
        transform = PageTransform(**{k: tr_d[k] for k in PageTransform.__dataclass_fields__ if k in tr_d})
        m = cls(
            schema_version=int(data.get("schema_version", SCHEMA_VERSION)),
            profile=str(data.get("profile", "se")),
            source_filename=str(data.get("source_filename", "")),
            source_sha256=str(data.get("source_sha256", "")),
            transform=transform,
            meta=dict(data.get("meta", {})),
            _seq=int(data.get("_seq", 0)),
        )
        for k, v in data.get("thickness_classes", {}).items():
            m.thickness_classes[k] = ThicknessClass(
                id=v["id"], role=v["role"], thickness_mm=float(v["thickness_mm"]),
                measured_mm=float(v.get("measured_mm", v["thickness_mm"])),
                locked=bool(v.get("locked", False)), provenance=_prov(v.get("provenance")),
            )
        for k, v in data.get("axes", {}).items():
            m.axes[k] = Axis(
                id=v["id"], orientation=v["orientation"], pos_mm=float(v["pos_mm"]),
                evidence_px=v.get("evidence_px"),
                normal=tuple(v.get("normal", (1.0, 0.0))),
                family_id=v.get("family_id"),
                pinned=bool(v.get("pinned", False)),
                merge_shifts_mm=list(v.get("merge_shifts_mm", [])),
                provenance=_prov(v.get("provenance")),
            )
        for k, v in data.get("walls", {}).items():
            st, en = v["start"], v["end"]
            m.walls[k] = WallSpan(
                id=v["id"], axis_id=v["axis_id"],
                start=WallEnd(st.get("axis_id"), float(st.get("offset_mm", 0.0)), st.get("free_mm"), st.get("join_rule", "axis")),
                end=WallEnd(en.get("axis_id"), float(en.get("offset_mm", 0.0)), en.get("free_mm"), en.get("join_rule", "axis")),
                thickness_class_id=v["thickness_class_id"], ref=v.get("ref", "center"),
                exterior=bool(v.get("exterior", False)), outer_sign=int(v.get("outer_sign", 0)),
                layer=str(v.get("layer", "")), provenance=_prov(v.get("provenance")),
            )
        for k, v in data.get("free_walls", {}).items():
            m.free_walls[k] = FreeWall(
                id=v["id"], a_mm=tuple(v["a_mm"]), b_mm=tuple(v["b_mm"]),
                thickness_mm=float(v["thickness_mm"]), exterior=bool(v.get("exterior", False)),
                layer=str(v.get("layer", "")), provenance=_prov(v.get("provenance")),
            )
        for k, v in data.get("openings", {}).items():
            m.openings[k] = DatumOpening(
                id=v["id"], wall_id=v["wall_id"], kind=v["kind"],
                width_mm=float(v["width_mm"]), offset_mm=float(v["offset_mm"]),
                module_code=v.get("module_code"), frame_width_mm=float(v.get("frame_width_mm", 45.0)),
                anchor_mode=v.get("anchor_mode", "offset"), anchor_axis_id=v.get("anchor_axis_id"),
                anchor_offset_mm=float(v.get("anchor_offset_mm", 0.0)),
                side=v.get("side", "left"), hinge=v.get("hinge", "start"),
                layer=str(v.get("layer", "")), provenance=_prov(v.get("provenance")),
            )
        for k, v in data.get("dividers", {}).items():
            m.dividers[k] = ZoneDivider(
                id=v["id"], a_mm=tuple(v["a_mm"]), b_mm=tuple(v["b_mm"]),
                kind=v.get("kind", "open_plan_zone"), provenance=_prov(v.get("provenance")),
            )
        for k, v in data.get("fixtures", {}).items():
            m.fixtures[k] = DatumFixture(
                id=v["id"], kind=v["kind"], pos_mm=tuple(v["pos_mm"]),
                angle_deg=float(v.get("angle_deg", 0.0)), length_mm=float(v.get("length_mm", 1200.0)),
                depth_mm=float(v.get("depth_mm", 600.0)), side=v.get("side", "left"),
                count=int(v.get("count", 1)), label=str(v.get("label", "")),
                host_wall_id=v.get("host_wall_id"), host_face=v.get("host_face", "pos"),
                layer=str(v.get("layer", "")), provenance=_prov(v.get("provenance")),
            )
        for k, v in data.get("rooms", {}).items():
            m.rooms[k] = RoomRecord(
                id=v["id"], name=v["name"],
                polygon_mm=[tuple(p) for p in v.get("polygon_mm", [])],
                label_mm=tuple(v["label_mm"]) if v.get("label_mm") else None,
                written_area_m2=v.get("written_area_m2"),
                computed_area_m2=v.get("computed_area_m2"),
                provenance=_prov(v.get("provenance")),
            )
        for k, v in data.get("constraints", {}).items():
            stops = [FaceRef(s["kind"], s["target_id"], s.get("face", "center")) for s in v.get("stops", [])]
            m.constraints[k] = DatumConstraint(
                id=v["id"], kind=v["kind"], orientation=v["orientation"],
                priority=v.get("priority", "hard"), stops=stops,
                values_mm=[float(x) for x in v.get("values_mm", [])],
                weight=float(v.get("weight", 10.0)),
                rounding_tol_mm=float(v.get("rounding_tol_mm", 5.0)),
                hold=v.get("hold", "auto"), construction=bool(v.get("construction")), derived=bool(v.get("derived")), provenance=_prov(v.get("provenance")),
            )
        for k, v in data.get("dim_views", {}).items():
            shown, side = v.get("shown"), str(v.get("side", ""))
            m.dim_views[k] = DimView(None if shown is None else bool(shown), side if side in ("low", "high", "inside") else "",
                                     float(v.get("offset_mm", 0.0)), float(v.get("text_mm", 0.0)))
        style = data.get("dim_style", {})
        m.dim_style = DimStyle(style["marks"] if style.get("marks") in DIM_MARKS else "tick", float(style.get("text_mm", 250.0)))
        m.texts = [Text(t["text"], tuple(t["pos"]), float(t.get("height", 200.0)), float(t.get("angle", 0.0)))
                   for t in data.get("texts", [])]
        m.lines = [[tuple(p) for p in pl] for pl in data.get("lines", [])]
        sc_d = data.get("solve_cache")
        if sc_d:
            conflicts = [ConflictSet(**c) for c in sc_d.get("conflicts", [])]
            m.solve_cache = SolveCache(
                converged=bool(sc_d.get("converged", True)),
                solve_ms=float(sc_d.get("solve_ms", 0.0)),
                total_vars=int(sc_d.get("total_vars", 0)),
                rank_hard=int(sc_d.get("rank_hard", 0)),
                remaining_dof=int(sc_d.get("remaining_dof", 0)),
                axis_status=dict(sc_d.get("axis_status", {})),
                class_status=dict(sc_d.get("class_status", {})),
                constraint_residuals_mm=dict(sc_d.get("constraint_residuals_mm", {})),
                reference_residuals_mm=dict(sc_d.get("reference_residuals_mm", {})),
                conflicts=conflicts,
                thickness_violations=list(sc_d.get("thickness_violations", [])),
                merge_report=list(sc_d.get("merge_report", [])),
            )
        return m

    @classmethod
    def from_json(cls, text: str) -> DatumModel:
        return cls.from_dict(json.loads(text))

    @classmethod
    def load(cls, path: str | Path) -> DatumModel:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


def migrate(data: dict[str, Any]) -> dict[str, Any]:
    """Schema migration hook for forward/backward compatibility of `.d2c.json` files."""
    ver = int(data.get("schema_version", 1))
    if ver > SCHEMA_VERSION:
        raise ValueError(f"unsupported .d2c.json schema_version {ver} (max supported: {SCHEMA_VERSION})")
    # Future migrations (e.g. 1 -> 2) plug in cleanly here.
    data["schema_version"] = SCHEMA_VERSION
    return data


# --- Lifting from existing Plan / Scene into a face-clustered DatumModel --------------------------


def lift_from_plan(
    plan: Plan,
    transform: PageTransform | None = None,
    source_filename: str = "",
    source_bytes: bytes | None = None,
    profile: str = "se",
    merge_tol_mm: float | None = None,
    written_areas: list[tuple[Pt, float]] | None = None,
    thickness_tol_mm: float = 12.0,
) -> DatumModel:
    """Lift a flat `Plan` into a face-clustered `DatumModel`.

    Key properties (per design review):
    - Clusters orthogonal wall **faces** (preferring outer faces for exterior walls so thickness steps
      automatically align flush on the outer facade, and centerlines for interior partitions).
    - Scale-aware `merge_tol_mm` derived from pixel quantization noise (defaults to `max(12.0, 1.5 * sx)`,
      capped at `25.0 mm` so intentional 30–70 mm architectural offsets are NEVER silently merged!).
    - Preserves non-orthogonal / curved walls cleanly as `FreeWall` (zero geometry loss!).
    - Records every auto-merge shift on `Axis.merge_shifts_mm`.
    """
    tr = transform or PageTransform()
    sha = hashlib.sha256(source_bytes).hexdigest()[:16] if source_bytes else ""
    tol = merge_tol_mm if merge_tol_mm is not None else min(25.0, max(12.0, 1.5 * tr.mean_scale))

    m = DatumModel(
        profile=profile,
        source_filename=source_filename,
        source_sha256=sha,
        transform=tr,
        texts=list(plan.texts),
        lines=list(plan.lines),
        meta=dict(plan.meta),
    )

    # Determine building centroid for exterior wall outer_sign inference.
    ext_walls = [w for w in plan.walls if w.exterior]
    if ext_walls:
        xs = [p[0] for w in ext_walls for p in (w.a, w.b)]
        ys = [p[1] for w in ext_walls for p in (w.a, w.b)]
        cx_b, cy_b = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
    else:
        cx_b = cy_b = 0.0

    # Pass 1: Cluster exterior walls first (so outer facade axes exist before interior walls snap!).
    ordered_walls = sorted(plan.walls, key=lambda w: (not w.exterior, -w.length))
    ortho_info: dict[str, tuple[str, float, float, float, PlanWall, int, str]] = {}
    wall_id_map: dict[str, str] = {}

    for w in ordered_walls:
        dx, dy = w.b[0] - w.a[0], w.b[1] - w.a[1]
        L = math.hypot(dx, dy)
        if L < 1.0:
            continue
        is_h = abs(dy) <= 0.03 * abs(dx)
        is_v = abs(dx) <= 0.03 * abs(dy)
        if not (is_h or is_v):
            # Angled wall -> FreeWall fallback (exact geometry preserved!).
            fw = FreeWall(
                id=w.id, a_mm=w.a, b_mm=w.b, thickness_mm=w.thickness,
                exterior=w.exterior,
                layer=m.layer_name("wall_ext" if w.exterior else "wall_int"),
                provenance=Provenance(source="lifted_plan"),
            )
            m.free_walls[fw.id] = fw
            wall_id_map[w.id] = fw.id
            continue

        orient = "h" if is_h else "v"
        mid = 0.5 * (w.a[1] + w.b[1]) if is_h else 0.5 * (w.a[0] + w.b[0])
        s0 = w.a[0] if is_h else w.a[1]
        s1 = w.b[0] if is_h else w.b[1]
        outer_sign = 0
        ref = "center"
        axis_coord = mid
        if w.exterior:
            # Infer outer face sign relative to building center; align exterior walls by their outer face
            # so thickness transitions (e.g. 370 -> 300 mm) share one flush facade axis!
            if is_h:
                outer_sign = 1 if mid >= cy_b else -1
            else:
                outer_sign = 1 if mid >= cx_b else -1
            ref = "pos" if outer_sign > 0 else "neg"
            axis_coord = mid + (0.5 * w.thickness if outer_sign > 0 else -0.5 * w.thickness)
        else:
            # For interior walls, check if either face already aligns within `tol` to an existing axis!
            best_existing = None
            for cand_ref, cand_pos in (("neg", mid - 0.5 * w.thickness), ("center", mid), ("pos", mid + 0.5 * w.thickness)):
                for ax in m.axes.values():
                    if ax.orientation == orient and abs(ax.pos_mm - cand_pos) <= tol:
                        diff = abs(ax.pos_mm - cand_pos)
                        if best_existing is None or diff < best_existing[0]:
                            best_existing = (diff, cand_ref, cand_pos)
            if best_existing is not None:
                _, ref, axis_coord = best_existing

        ev_px = tr.to_px(0.0, axis_coord)[1] if is_h else tr.to_px(axis_coord, 0.0)[0]
        ax, _ = m.find_or_create_axis(
            orient, axis_coord, merge_tol_mm=tol, evidence_px=ev_px,
            provenance=Provenance(source="lifted_plan", evidence_ids=[w.id]),
        )
        tc = m.add_thickness_class(
            "exterior" if w.exterior else "interior",
            w.thickness, tol_mm=thickness_tol_mm,
            provenance=Provenance(source="lifted_plan", evidence_ids=[w.id]),
        )
        ortho_info[w.id] = (orient, s0, s1, w.thickness, w, outer_sign, ref)
        # Create WallSpan placeholder; Pass 2 resolves exact WallEnd axis references once all axes exist.
        ws = WallSpan(
            id=w.id, axis_id=ax.id,
            start=WallEnd(free_mm=s0), end=WallEnd(free_mm=s1),
            thickness_class_id=tc.id, ref=ref, exterior=w.exterior, outer_sign=outer_sign,
            layer=m.layer_name("wall_ext" if w.exterior else "wall_int"),
            provenance=Provenance(source="lifted_plan", evidence_ids=[w.id]),
        )
        m.walls[ws.id] = ws
        wall_id_map[w.id] = ws.id

    # Pass 2: Bind WallEnds to crossing axes (with exact offset_mm when an exterior axis sits on its outer face!).
    for wid, (orient, s0, s1, thick, orig_w, _, _) in ortho_info.items():
        ws = m.walls[wid]
        cross_orient = "v" if orient == "h" else "h"
        cross_axes = [ax for ax in m.axes.values() if ax.orientation == cross_orient]

        def _make_end(coord_mm: float) -> WallEnd:
            if not cross_axes:
                return WallEnd(free_mm=coord_mm)
            nearest = min(cross_axes, key=lambda ax: abs(ax.pos_mm - coord_mm))
            diff = coord_mm - nearest.pos_mm
            # Bind to the crossing axis if within a wall thickness (preserving exact offset_mm
            # so round-trip compilation reproduces the exact wall endpoint!).
            if abs(diff) <= max(tol, 0.75 * thick + 100.0):
                off = 0.0 if abs(diff) <= 0.5 else round(diff, 2)
                return WallEnd(axis_id=nearest.id, offset_mm=off)
            return WallEnd(free_mm=coord_mm)

        ws.start = _make_end(s0)
        ws.end = _make_end(s1)

    # Pin the minimum X and Y axes as origin reference so rigid-body translation is fixed.
    v_axes = [ax for ax in m.axes.values() if ax.orientation == "v"]
    h_axes = [ax for ax in m.axes.values() if ax.orientation == "h"]
    if v_axes:
        min(v_axes, key=lambda a: a.pos_mm).pinned = True
    if h_axes:
        min(h_axes, key=lambda a: a.pos_mm).pinned = True

    # Lift openings (preserving wall-relative side & hinge).
    for o in plan.openings:
        if o.wall not in wall_id_map:
            continue
        m.openings[o.id] = DatumOpening(
            id=o.id, wall_id=wall_id_map[o.wall], kind=o.kind,
            width_mm=o.width, offset_mm=o.offset,
            frame_width_mm=o.frame_width,
            side="left" if o.swing >= 0 else "right",
            hinge="start" if o.hinge_at_start else "end",
            layer=m.layer_name("window" if o.kind == "window" else "door"),
            provenance=Provenance(source="lifted_plan", evidence_ids=[o.id]),
        )

    # Lift rooms as first-class RoomRecords.
    for i, r in enumerate(plan.rooms):
        poly = Polygon(r.polygon)
        c = poly.representative_point() if not poly.is_empty else Point(0, 0)
        w_area = None
        if written_areas and not poly.is_empty:
            hits = [a for pt, a in written_areas if poly.contains(Point(pt))]
            if len(hits) == 1:
                w_area = hits[0]
        rid = m.next_id("R")
        m.rooms[rid] = RoomRecord(
            id=rid, name=r.name, polygon_mm=list(r.polygon),
            label_mm=(float(c.x), float(c.y)),
            written_area_m2=w_area,
            computed_area_m2=round(poly.area / 1e6, 2) if not poly.is_empty else None,
            provenance=Provenance(source="lifted_plan"),
        )

    return m
