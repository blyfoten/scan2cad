"""The perception seam: what was seen on the sheet, before anything decides what it means.

Three very different things can look at an architectural sheet and say what is on it -- an
OpenCV stroke analysis, a vector PDF parser reading the original CAD paths, or a vision model.
They disagree about almost everything except the shape of the answer. This module fixes that
shape, so the three become interchangeable and therefore comparable.

An `ObservationSet` is deliberately *not* a floor plan. It is a bag of classified observations:
this stroke is a wall and it is 11 px thick, this one is a dimension line, this text says "3000"
and sits here, there is a door symbol in this box. No wall is joined to any other wall, nothing
is snapped, nothing is regularised. Everything downstream of that -- junctions, rooms, the
module grid -- is `assemble()`, and it is identical for every backend.

That split is what makes an A/B honest. Swapping `CVBackend` for `ModelBackend` changes only
perception; the assembly, the export and the metrics are the same code, so a difference in
score is a difference in seeing.

It is also the seam a constraint solver drops into later: `assemble()` is currently a thin
regularise-and-graph step, and replacing its interior with an axis/constraint solve changes no
backend and no caller.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

from scan2cad.models import (
    DimensionAnnotation,
    FloorPlanData,
    LineSegment,
    Point2D,
    Room,
    ScaleInfo,
    UnitType,
    Wall,
    WallType,
)
from scan2cad import standards


class ObsClass(str, Enum):
    """What a backend believes an observation is.

    `UNKNOWN` is a real answer and must stay usable: a backend that cannot classify a stroke
    should say so rather than guess WALL, because a wrongly promoted annotation line becomes a
    wall that nothing can later remove.
    """

    WALL = "wall"
    DIMENSION_LINE = "dimension_line"
    TEXT = "text"
    SYMBOL = "symbol"
    FIXTURE = "fixture"
    HATCH = "hatch"
    FRAME = "frame"                 # sheet border, title block, legend, schedule
    UNKNOWN = "unknown"


@dataclass
class ObservedSegment:
    """One stroke, in the observation frame.

    `width_px` and `thickness_px` are different quantities and conflating them is a real bug,
    not a naming preference. `width_px` is how heavy the stroke was drawn -- a pen weight. A
    wall's built thickness is the distance between its two faces, which on a plotted sheet is
    the gap between a *pair* of strokes and has nothing to do with how heavy either one is.

    They coincide only for a backend that measures the medial axis of a solidified wall band,
    which is why `CVBackend` sets both. `PdfVectorBackend` knows the pen weight exactly and the
    wall thickness not at all, so it leaves `thickness_px` as None -- reporting a 0.4 pt pen as
    a 34 mm wall put 68 impossible walls on one corpus sheet.
    """

    p0: Point2D
    p1: Point2D
    width_px: float
    obs_class: ObsClass = ObsClass.UNKNOWN
    confidence: float = 1.0
    thickness_px: Optional[float] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def length_px(self) -> float:
        return self.p0.distance_to(self.p1)

    def as_line(self) -> LineSegment:
        return LineSegment(self.p0, self.p1)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "p0": self.p0.to_dict(),
            "p1": self.p1.to_dict(),
            "width_px": round(self.width_px, 3),
            "thickness_px": None if self.thickness_px is None else round(self.thickness_px, 3),
            "class": self.obs_class.value,
            "confidence": round(self.confidence, 3),
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ObservedSegment":
        thickness = data.get("thickness_px")
        return cls(
            p0=Point2D.from_dict(data["p0"]),
            p1=Point2D.from_dict(data["p1"]),
            width_px=float(data.get("width_px", 1.0)),
            obs_class=ObsClass(data.get("class", "unknown")),
            confidence=float(data.get("confidence", 1.0)),
            thickness_px=None if thickness is None else float(thickness),
            meta=data.get("meta", {}) or {},
        )


@dataclass
class ObservedText:
    """One piece of lettering, with its parsed numeric value when it is a dimension string.

    `value_mm` is the whole point. A dimension string is only useful once it is a number in
    millimetres, and the parse is the backend's job because the backends have wildly different
    evidence for it: a vector PDF has the exact characters, OCR has a guess, a model has context.
    """

    text: str
    position: Point2D
    height_px: float = 0.0
    value_mm: Optional[float] = None
    obs_class: ObsClass = ObsClass.TEXT
    confidence: float = 1.0
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "position": self.position.to_dict(),
            "height_px": round(self.height_px, 3),
            "value_mm": self.value_mm,
            "class": self.obs_class.value,
            "confidence": round(self.confidence, 3),
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ObservedText":
        return cls(
            text=data.get("text", ""),
            position=Point2D.from_dict(data["position"]),
            height_px=float(data.get("height_px", 0.0)),
            value_mm=data.get("value_mm"),
            obs_class=ObsClass(data.get("class", "text")),
            confidence=float(data.get("confidence", 1.0)),
            meta=data.get("meta", {}) or {},
        )


@dataclass
class ObservedSymbol:
    """A door, window, stair or fixture, as a box rather than as geometry.

    A box, never a hinge point or a radius: a box is what every backend can honestly supply,
    and the precise arc is fitted inside it afterwards by `detection.py`.
    """

    kind: str
    box: Tuple[float, float, float, float]      # x0, y0, x1, y1 in the observation frame
    confidence: float = 1.0
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "box": [round(v, 2) for v in self.box],
            "confidence": round(self.confidence, 3),
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ObservedSymbol":
        box = data.get("box") or [0, 0, 0, 0]
        return cls(
            kind=str(data.get("kind", "unknown")),
            box=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
            confidence=float(data.get("confidence", 1.0)),
            meta=data.get("meta", {}) or {},
        )


@dataclass
class ObservationSet:
    """Everything one backend saw on one sheet.

    `mm_per_pixel` is `None` when the backend cannot know the scale. That is the common case for
    an image backend and never the case for a vector PDF, where the page is in points and the
    plot ratio is printed in the title block. A backend that guesses here would hide the single
    largest source of error in the whole pipeline, so it must return None instead.
    """

    width: int
    height: int
    segments: List[ObservedSegment] = field(default_factory=list)
    texts: List[ObservedText] = field(default_factory=list)
    symbols: List[ObservedSymbol] = field(default_factory=list)
    plan_region: Optional[Tuple[float, float, float, float]] = None
    excluded_regions: List[Tuple[float, float, float, float]] = field(default_factory=list)
    mm_per_pixel: Optional[float] = None
    # True when coordinates are exact rather than quantised to a sampling grid. A vector PDF
    # carries the numbers the CAD program wrote; a raster render carries pixel centres. It
    # decides whether a measurement tolerance needs a quantisation term at all -- and at 1:100
    # one PDF point is 35 mm of building, so charging exact geometry two units of "noise" made
    # every millimetre metric decline as unmeasurable.
    exact_coordinates: bool = False
    source: str = "unknown"
    meta: Dict[str, Any] = field(default_factory=dict)

    def of_class(self, obs_class: ObsClass) -> List[ObservedSegment]:
        return [s for s in self.segments if s.obs_class == obs_class]

    def class_histogram(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for segment in self.segments:
            counts[segment.obs_class.value] = counts.get(segment.obs_class.value, 0) + 1
        return counts

    def to_dict(self) -> Dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "segments": [s.to_dict() for s in self.segments],
            "texts": [t.to_dict() for t in self.texts],
            "symbols": [s.to_dict() for s in self.symbols],
            "plan_region": list(self.plan_region) if self.plan_region else None,
            "excluded_regions": [list(b) for b in self.excluded_regions],
            "mm_per_pixel": self.mm_per_pixel,
            "exact_coordinates": self.exact_coordinates,
            "source": self.source,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ObservationSet":
        region = data.get("plan_region")
        return cls(
            width=int(data.get("width", 0)),
            height=int(data.get("height", 0)),
            segments=[ObservedSegment.from_dict(d) for d in data.get("segments", []) or []],
            texts=[ObservedText.from_dict(d) for d in data.get("texts", []) or []],
            symbols=[ObservedSymbol.from_dict(d) for d in data.get("symbols", []) or []],
            plan_region=tuple(region) if region and len(region) == 4 else None,
            excluded_regions=[tuple(b) for b in data.get("excluded_regions", []) or [] if len(b) == 4],
            mm_per_pixel=data.get("mm_per_pixel"),
            exact_coordinates=bool(data.get("exact_coordinates", False)),
            source=data.get("source", "cache"),
            meta=data.get("meta", {}) or {},
        )


class PerceptionBackend:
    """What every backend must provide: a name, and observations for one sheet.

    `observe` must never raise on a sheet it cannot handle. An empty `ObservationSet` carrying a
    reason in `meta` is a result -- it scores zero and says why -- whereas an exception aborts a
    corpus run partway and leaves the comparison unfinished.
    """

    name: str = "base"

    def is_available(self) -> bool:
        return True

    def accepts(self, path: str) -> bool:
        return True

    def observe(self, path: str) -> ObservationSet:      # pragma: no cover - interface
        raise NotImplementedError


# -- assembly ------------------------------------------------------------------------------


# A dimension line spans the distance it annotates, so it is long. Tick marks, arrowheads and
# witness-line stubs sit closer to the text than the dimension line does, and pairing a "3000"
# with a 17 px tick reads as 176 mm per pixel -- which is exactly what the first corpus run did,
# putting one building at 296 m wide.
MIN_DIMENSION_LINE_PX = 20.0
MAX_TEXT_TO_LINE_PX = 60.0

# A scale is only believable if it implies a building of a believable size. `pdf_vector` already
# carries this idea for the plot ratio -- "if the longest wall on a 1:50 sheet comes out at 4 m,
# the ratio is wrong" -- and it is needed here too: one corpus sheet paired its dimension strings
# badly enough to imply 258 mm per pixel, making the sheet 434 m across, and every metric
# downstream then ran with tolerances wide enough to pass anything.
MIN_SHEET_SPAN_MM = 3_000.0
MAX_SHEET_SPAN_MM = 200_000.0

# Stand-in thickness for a backend that cannot measure one. The median Swedish interior
# partition, chosen only so that rooms can be rasterised and junction tolerances have a scale.
NOMINAL_WALL_MM = 120.0

# Assembly tolerances as real building dimensions. Converted into the observation frame with
# whatever that frame's millimetres-per-unit turns out to be, so the same numbers behave the
# same way on a 3500 px raster render and a 1683 pt PDF page.
MIN_WALL_LEN_MM = 300.0        # shorter than this is a jamb or a stub, not a wall run
ENDPOINT_SNAP_MM = 150.0       # roughly one wall thickness: the width of a real junction
COLLINEAR_GAP_MAX_MM = 300.0   # a doorway gap in an otherwise continuous wall

# Used instead whenever the scale was assumed rather than measured. Millimetres cannot be
# converted into a frame whose millimetres-per-unit is itself invented: under the 12 m fallback
# a 3500 px render turns a 300 mm minimum wall into an 87 px filter -- five times the legacy
# 18 px, and worse the higher the resolution. That silently cut the raster backend from a
# hundred walls a sheet to eleven, with six sheets reduced to nothing.
FALLBACK_MIN_WALL_LEN_PX = 18.0
FALLBACK_ENDPOINT_SNAP_PX = 20.0
FALLBACK_COLLINEAR_GAP_PX = 35.0


def _fallback_scale(obs: ObservationSet) -> Tuple[float, str]:
    """Millimetres per pixel, preferring what the backend knows over what can be inferred.

    Order: the backend's own figure (exact for a vector PDF), then the dimension strings, then
    a last-resort assumption that the plan is 12 m across. The source string travels with the
    result because a wrong scale is invisible in the drawing and obvious in the label.
    """
    if obs.mm_per_pixel and obs.mm_per_pixel > 0:
        return float(obs.mm_per_pixel), "BACKEND"

    # A dimension string plus the run it annotates gives millimetres per pixel directly.
    ratios: List[float] = []
    dimension_lines = obs.of_class(ObsClass.DIMENSION_LINE)
    for text in obs.texts:
        if not text.value_mm or text.value_mm <= 0:
            continue
        host = _host_segment(text.position, dimension_lines)
        if host is None:
            continue
        ratios.append(text.value_mm / host.length_px)

    span_px = max(obs.width, obs.height) or 1
    if ratios:
        ratios.sort()
        estimate = ratios[len(ratios) // 2]
        if MIN_SHEET_SPAN_MM <= estimate * span_px <= MAX_SHEET_SPAN_MM:
            return estimate, "OCR_DIMENSIONS"

    return (12000.0 / span_px), "FALLBACK_12M"


def _host_segment(
    point: Point2D,
    segments: Sequence[ObservedSegment],
    max_distance_px: float = MAX_TEXT_TO_LINE_PX,
    min_length_px: float = MIN_DIMENSION_LINE_PX,
) -> Optional[ObservedSegment]:
    """The line a dimension string belongs to: the LONGEST one near it, not the nearest.

    Nearest is the wrong rule. The text of a dimension sits on top of its own line, but it also
    sits on top of that line's tick marks and often touches a witness line, and those are both
    shorter and marginally closer. Taking the longest candidate within reach picks the run that
    actually spans the measured distance.
    """
    best: Optional[ObservedSegment] = None
    for segment in segments:
        if segment.length_px < min_length_px:
            continue
        if segment.as_line().distance_to_point(point) > max_distance_px:
            continue
        if best is None or segment.length_px > best.length_px:
            best = segment
    return best


def assemble(
    obs: ObservationSet,
    orthogonal_snap_deg: float = 10.0,
    endpoint_snap_mm: float = ENDPOINT_SNAP_MM,
    collinear_gap_max_mm: float = COLLINEAR_GAP_MAX_MM,
    min_wall_len_mm: float = MIN_WALL_LEN_MM,
) -> FloorPlanData:
    """Turns observations into a floor plan, identically for every backend.

    Tolerances are in millimetres of building, not units of whatever frame the backend happened
    to use. That distinction is not pedantic: a raster render is in pixels at roughly 10 mm each,
    while a vector PDF is in points at roughly 35 mm each at 1:100, so one set of numeric
    constants means two very different things. Carrying the old pixel constants into the PDF
    frame made the endpoint snap 2000 mm wide and merged 1831 walls down to 24.

    This is where a constraint solver belongs. Today it reuses the pipeline's existing Manhattan
    regularisation and planar-graph room extraction, which snap endpoints pairwise and locally --
    good enough to make backends comparable, and explicitly not the axis-and-constraint solve
    that would make coordinates exact. Nothing here is a backend's business, which is the point.
    """
    # Imported here rather than at module scope: these pull in OpenCV and scipy, and the
    # observation types above are useful without either.
    from scan2cad.sdf_vectorizer import ManhattanContourRegularizer, PlanarGraphEngine

    mm_px, scale_source = _fallback_scale(obs)
    scale = ScaleInfo(
        units_per_pixel=mm_px / 1000.0,      # ScaleInfo carries metres here
        unit=UnitType.METERS,
        source=scale_source,
        confidence=0.95 if scale_source == "BACKEND" else 0.5,
    )

    # Real millimetres only when the scale is real. Otherwise the conversion multiplies a
    # tolerance by a number nobody measured.
    scale_is_real = mm_px > 0 and not scale_source.startswith("FALLBACK")
    if scale_is_real:
        min_wall_len_px = min_wall_len_mm / mm_px
        endpoint_snap_dist_px = endpoint_snap_mm / mm_px
        collinear_gap_max_px = collinear_gap_max_mm / mm_px
    else:
        min_wall_len_px = FALLBACK_MIN_WALL_LEN_PX
        endpoint_snap_dist_px = FALLBACK_ENDPOINT_SNAP_PX
        collinear_gap_max_px = FALLBACK_COLLINEAR_GAP_PX

    wall_observations = [s for s in obs.of_class(ObsClass.WALL) if s.length_px >= min_wall_len_px]

    # A backend that cannot measure wall thickness gets a nominal one, so that rooms can still
    # be extracted and junction tolerances still have a length scale. It is recorded as nominal
    # because scoring an assumed thickness against the standard thicknesses is circular -- it
    # would pass by construction, which is worse than not measuring it.
    measured = [s.thickness_px for s in wall_observations if s.thickness_px and s.thickness_px > 0]
    thickness_known = len(measured) >= max(1, len(wall_observations) // 2)
    nominal_px = NOMINAL_WALL_MM / mm_px if mm_px > 0 else 8.0

    regularizer = ManhattanContourRegularizer(
        orthogonal_tolerance_deg=orthogonal_snap_deg,
        snap_distance_px=endpoint_snap_dist_px,
        collinear_max_gap_px=collinear_gap_max_px,
        # Without this the regulariser keeps its own 15-unit default, which is 530 mm in a PDF
        # point frame and silently discards most of the drawing.
        min_wall_len_px=min_wall_len_px,
    )
    raw_segments = [s.as_line() for s in wall_observations]
    thickness_map = {
        i: (s.thickness_px if (s.thickness_px and s.thickness_px > 0) else nominal_px)
        for i, s in enumerate(wall_observations)
    }
    snapped, snapped_thickness = regularizer.regularize_segments(raw_segments, thickness_map)

    walls: List[Wall] = []
    for index, segment in enumerate(snapped):
        if segment.length < min_wall_len_px:
            continue
        width_px = snapped_thickness.get(index, nominal_px) or nominal_px
        thickness_mm = width_px * mm_px
        wall_type = (
            WallType.EXTERIOR
            if thickness_known and thickness_mm >= standards.EXTERIOR_THRESHOLD_MM
            else WallType.INTERIOR
        )
        wall = Wall(
            id=f"wall_{len(walls) + 1}",
            centerline=segment,
            thickness=thickness_mm / 1000.0,
            thickness_px=width_px,
            wall_type=wall_type,
        )
        wall.generate_boundary()
        walls.append(wall)

    # Solve the coordinates onto a consistent axis grid. Until this point every wall carries its
    # own measured floats, so collinearity and junctions are only ever approximate; afterwards
    # walls on one line share one coordinate exactly and corners meet exactly.
    solve_report = None
    if walls and scale_is_real:
        # The solver snaps spacings to the 100 mm module, which means nothing under an assumed
        # scale: it would move walls onto a grid that bears no relation to the building.
        from scan2cad import constraints

        walls, _axes, report = constraints.solve(walls, mm_per_unit=mm_px)
        solve_report = report.to_dict()

    rooms: List[Room] = []
    if walls and obs.height > 0 and obs.width > 0:
        rooms = PlanarGraphEngine().extract_rooms(walls, scale, (obs.height, obs.width))

    dimensions = _assemble_dimensions(obs)

    return FloorPlanData(
        image_width=obs.width,
        image_height=obs.height,
        scale=scale,
        walls=walls,
        openings=[],
        rooms=rooms,
        dimensions=dimensions,
        metadata={
            "backend": obs.source,
            "observation_classes": obs.class_histogram(),
            "observed_texts": len(obs.texts),
            "observed_symbols": len(obs.symbols),
            "scale_source": scale_source,
            # Read by `quality.thickness_conformance`, which declines to score a nominal value.
            "wall_thickness_measured": thickness_known,
            "exact_coordinates": obs.exact_coordinates,
            "constraint_solve": solve_report,
            "scale_is_real": scale_is_real,
            "assembly_tolerances_px": {
                "min_wall_len": round(min_wall_len_px, 2),
                "endpoint_snap": round(endpoint_snap_dist_px, 2),
                "collinear_gap": round(collinear_gap_max_px, 2),
            },
            "backend_meta": obs.meta,
        },
    )


def _assemble_dimensions(obs: ObservationSet) -> List[DimensionAnnotation]:
    """Pairs each numeric text with the dimension line it annotates.

    A dimension string with no line to attach it to is dropped rather than given invented
    endpoints. `quality.dimension_agreement` compares the modelled distance against the stated
    value, so a fabricated endpoint would score itself and report a clean drawing.
    """
    dimension_lines = obs.of_class(ObsClass.DIMENSION_LINE)
    annotations: List[DimensionAnnotation] = []

    for index, text in enumerate(obs.texts):
        if not text.value_mm or text.value_mm <= 0:
            continue
        host = _host_segment(text.position, dimension_lines)
        if host is None:
            continue
        annotations.append(
            DimensionAnnotation(
                id=f"dim_{index + 1}",
                text=text.text,
                value=float(text.value_mm) / 1000.0,      # DimensionAnnotation is in metres here
                unit=UnitType.METERS,
                start_point=host.p0,
                end_point=host.p1,
                text_position=text.position,
                confidence=text.confidence,
            )
        )
    return annotations
