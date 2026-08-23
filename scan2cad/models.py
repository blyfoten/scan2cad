"""Data models for Scan2CAD floor plan representation and geometry."""

from __future__ import annotations
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple, Dict, Any


class WallType(str, Enum):
    EXTERIOR = "EXTERIOR"
    INTERIOR = "INTERIOR"


class OpeningType(str, Enum):
    DOOR = "DOOR"
    WINDOW = "WINDOW"
    OPENING = "OPENING"


class UnitType(str, Enum):
    METERS = "m"
    MILLIMETERS = "mm"
    CENTIMETERS = "cm"
    FEET = "ft"
    INCHES = "in"


@dataclass
class Point2D:
    x: float
    y: float

    def distance_to(self, other: Point2D) -> float:
        return math.hypot(self.x - other.x, self.y - other.y)

    def angle_to(self, other: Point2D) -> float:
        """Angle in degrees from self to other (-180 to 180)."""
        return math.degrees(math.atan2(other.y - self.y, other.x - self.x))

    def as_tuple(self) -> Tuple[float, float]:
        return (self.x, self.y)

    def to_dict(self) -> Dict[str, float]:
        return {"x": round(self.x, 3), "y": round(self.y, 3)}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Point2D:
        return cls(x=float(data["x"]), y=float(data["y"]))

    def __add__(self, other: Point2D) -> Point2D:
        return Point2D(self.x + other.x, self.y + other.y)

    def __sub__(self, other: Point2D) -> Point2D:
        return Point2D(self.x - other.x, self.y - other.y)

    def __mul__(self, scalar: float) -> Point2D:
        return Point2D(self.x * scalar, self.y * scalar)


@dataclass
class LineSegment:
    start: Point2D
    end: Point2D

    @property
    def length(self) -> float:
        return self.start.distance_to(self.end)

    @property
    def angle(self) -> float:
        """Angle in degrees [0, 180)."""
        deg = math.degrees(math.atan2(self.end.y - self.start.y, self.end.x - self.start.x)) % 180
        return deg

    @property
    def midpoint(self) -> Point2D:
        return Point2D((self.start.x + self.end.x) / 2.0, (self.start.y + self.end.y) / 2.0)

    @property
    def unit_vector(self) -> Point2D:
        length = self.length
        if length < 1e-6:
            return Point2D(1.0, 0.0)
        return Point2D((self.end.x - self.start.x) / length, (self.end.y - self.start.y) / length)

    @property
    def normal_vector(self) -> Point2D:
        """Perpendicular normal vector (rotated 90 degrees CCW)."""
        u = self.unit_vector
        return Point2D(-u.y, u.x)

    def is_horizontal(self, tolerance_deg: float = 5.0) -> bool:
        deg = self.angle
        return (deg <= tolerance_deg) or (deg >= 180.0 - tolerance_deg)

    def is_vertical(self, tolerance_deg: float = 5.0) -> bool:
        deg = self.angle
        return abs(deg - 90.0) <= tolerance_deg

    def is_orthogonal(self, tolerance_deg: float = 5.0) -> bool:
        return self.is_horizontal(tolerance_deg) or self.is_vertical(tolerance_deg)

    def distance_to_point(self, pt: Point2D) -> float:
        """Shortest distance from point pt to this segment."""
        l2 = self.start.distance_to(self.end) ** 2
        if l2 < 1e-6:
            return self.start.distance_to(pt)
        t = ((pt.x - self.start.x) * (self.end.x - self.start.x) + (pt.y - self.start.y) * (self.end.y - self.start.y)) / l2
        t = max(0.0, min(1.0, t))
        proj = Point2D(self.start.x + t * (self.end.x - self.start.x), self.start.y + t * (self.end.y - self.start.y))
        return proj.distance_to(pt)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "start": self.start.to_dict(),
            "end": self.end.to_dict(),
            "length": round(self.length, 3),
            "angle": round(self.angle, 2),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> LineSegment:
        return cls(
            start=Point2D.from_dict(data["start"]),
            end=Point2D.from_dict(data["end"]),
        )


@dataclass
class Wall:
    id: str
    centerline: LineSegment
    thickness: float = 0.20  # in real units (e.g. meters)
    thickness_px: float = 15.0  # in pixels
    wall_type: WallType = WallType.INTERIOR
    left_line: Optional[LineSegment] = None
    right_line: Optional[LineSegment] = None
    polygon: List[Point2D] = field(default_factory=list)

    def generate_boundary(self) -> None:
        """Generates left and right boundary lines and 4-point polygon based on centerline and thickness."""
        n = self.centerline.normal_vector
        half_thick = self.thickness / 2.0
        offset = Point2D(n.x * half_thick, n.y * half_thick)

        p1 = Point2D(self.centerline.start.x + offset.x, self.centerline.start.y + offset.y)
        p2 = Point2D(self.centerline.end.x + offset.x, self.centerline.end.y + offset.y)
        p3 = Point2D(self.centerline.end.x - offset.x, self.centerline.end.y - offset.y)
        p4 = Point2D(self.centerline.start.x - offset.x, self.centerline.start.y - offset.y)

        self.left_line = LineSegment(p1, p2)
        self.right_line = LineSegment(p4, p3)
        self.polygon = [p1, p2, p3, p4]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "centerline": self.centerline.to_dict(),
            "thickness": round(self.thickness, 4),
            "wall_type": self.wall_type.value,
            "polygon": [p.to_dict() for p in self.polygon],
        }


@dataclass
class DoorSwing:
    hinge: Point2D
    radius: float
    start_angle: float  # degrees
    end_angle: float    # degrees
    clockwise: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hinge": self.hinge.to_dict(),
            "radius": round(self.radius, 3),
            "start_angle": round(self.start_angle, 2),
            "end_angle": round(self.end_angle, 2),
            "clockwise": self.clockwise,
        }


@dataclass
class Opening:
    id: str
    opening_type: OpeningType
    center: Point2D
    width: float  # real units
    thickness: float = 0.20
    angle: float = 0.0  # degrees
    swing: Optional[DoorSwing] = None
    glass_lines: List[LineSegment] = field(default_factory=list)
    host_wall_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        res = {
            "id": self.id,
            "type": self.opening_type.value,
            "center": self.center.to_dict(),
            "width": round(self.width, 3),
            "thickness": round(self.thickness, 3),
            "angle": round(self.angle, 2),
            "host_wall_id": self.host_wall_id,
        }
        if self.swing:
            res["swing"] = self.swing.to_dict()
        return res


@dataclass
class DimensionAnnotation:
    id: str
    text: str
    value: float  # numeric value in real units
    unit: UnitType
    start_point: Point2D
    end_point: Point2D
    text_position: Point2D
    confidence: float = 0.9

    @property
    def distance(self) -> float:
        return self.start_point.distance_to(self.end_point)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "value": round(self.value, 3),
            "unit": self.unit.value,
            "start_point": self.start_point.to_dict(),
            "end_point": self.end_point.to_dict(),
            "text_position": self.text_position.to_dict(),
            "confidence": round(self.confidence, 2),
        }


@dataclass
class Room:
    id: str
    name: str
    boundary: List[Point2D]
    centroid: Point2D
    area: float  # in real units^2 (e.g., m^2)
    perimeter: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "centroid": self.centroid.to_dict(),
            "area": round(self.area, 2),
            "perimeter": round(self.perimeter, 2),
            "boundary": [p.to_dict() for p in self.boundary],
        }


@dataclass
class ScaleInfo:
    units_per_pixel: float  # real units per pixel (e.g. 0.01 m / px)
    unit: UnitType = UnitType.METERS
    source: str = "AUTO"  # "AUTO_OCR", "MANUAL_CALIBRATION", "ESTIMATED"
    reference_dimension: Optional[DimensionAnnotation] = None
    confidence: float = 1.0

    @property
    def pixels_per_unit(self) -> float:
        if self.units_per_pixel <= 0:
            return 100.0
        return 1.0 / self.units_per_pixel

    def to_dict(self) -> Dict[str, Any]:
        return {
            "units_per_pixel": round(self.units_per_pixel, 6),
            "pixels_per_unit": round(self.pixels_per_unit, 4),
            "unit": self.unit.value,
            "source": self.source,
            "confidence": round(self.confidence, 2),
        }


@dataclass
class FloorPlanData:
    image_width: int
    image_height: int
    scale: ScaleInfo
    walls: List[Wall] = field(default_factory=list)
    openings: List[Opening] = field(default_factory=list)
    rooms: List[Room] = field(default_factory=list)
    dimensions: List[DimensionAnnotation] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "image_width": self.image_width,
            "image_height": self.image_height,
            "scale": self.scale.to_dict(),
            "walls": [w.to_dict() for w in self.walls],
            "openings": [o.to_dict() for o in self.openings],
            "rooms": [r.to_dict() for r in self.rooms],
            "dimensions": [d.to_dict() for d in self.dimensions],
            "metadata": self.metadata,
        }
