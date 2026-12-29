"""Turn an approximate reading into exact geometry: snap to ink, find the scale, check the result."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from shapely.affinity import scale as scale_geom, translate
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import unary_union

from scan2cad.reading.sheet import Sheet

# Fractions of the plan's larger side, so they hold for any scale or resolution.
SNAP_REACH = 0.010  # how far an edge may move: about 140 mm in a 14 m house
MERGE_GAP = 0.0025  # gaps between rooms narrower than this are reading noise, not walls
INK_COVER = 0.30  # share of an edge that must have ink under it to count as a line
CLEAR_COVER = 0.55  # ... and to be worth a long move; a faint match far away is often the wall's other face
THICK_WALL = 0.03  # how far away a wall's other face is looked for
TRACE_PIECE = 0.04  # long lines are followed in pieces of this length
MAX_BEND = 0.04  # slope that paper in a photo easily gives a level line
BROADEST_PEN = 0.0035  # darkness wider than this (50 mm in a 14 m house) is a filled wall, not a pen stroke
AREA_TOLERANCE = 0.03
SWING_COVER = 0.8  # share of a door's quarter circle that must be drawn
SCALE_TOLERANCE = 0.02
MANY_DIMENSIONS = 5  # this many that agree with each other are believed over the scale note
MAX_STRETCH = 0.25  # how much more a sheet may be enlarged one way than the other
TYPICAL_DOOR = 850.0  # mm between the jambs of an ordinary room door; only used when a sheet gives no scale


@dataclass
class Opening:
    kind: str
    shape: Polygon
    swing: tuple | None = None  # doors whose swing is drawn: the hinge, and the tip of the open leaf

    @property
    def width(self) -> float:
        r = self.shape.minimum_rotated_rectangle
        c = list(r.exterior.coords)
        return max(math.dist(c[0], c[1]), math.dist(c[1], c[2]))


@dataclass
class Room:
    name: str
    printed_area_m2: float | None
    shape: Polygon | MultiPolygon


@dataclass
class Plan:
    """A measured plan in millimetres, y pointing down like the sheet."""

    walls: Polygon | MultiPolygon
    outline: Polygon
    rooms: list[Room]
    openings: list[Opening]
    title: str = ""
    mm_per_px: float = 1.0
    scale_source: str = ""
    problems: list[str] = field(default_factory=list)
    unsnapped: int = 0
    edges: int = 0
    dimensions: list[tuple] = field(default_factory=list)  # printed value in mm, start point, end point
    sheet: Sheet | None = None  # the picture that was measured
    origin_px: tuple[float, float] = (0.0, 0.0)  # where (0, 0) of this plan is in that picture
    traces: list[np.ndarray] = field(default_factory=list)  # points along each long level or plumb line as it is drawn


def _darkness(gray: np.ndarray, blot: float) -> np.ndarray:
    """How much darker each pixel is than the paper around it, 0 to 1. blot: size of the largest filled shape."""
    shrink = min(1.0, 600 / max(gray.shape))
    small = cv2.resize(gray, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    size = max(3, int(blot * shrink)) | 1
    paper = cv2.morphologyEx(cv2.medianBlur(small, 3), cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
    paper = cv2.GaussianBlur(paper.astype(np.float32), (0, 0), size / 3)
    paper = cv2.resize(paper, gray.shape[::-1], interpolation=cv2.INTER_LINEAR)
    return np.clip(1.0 - gray / np.maximum(paper, 1.0), 0.0, 1.0).astype(np.float32)


class Ink:
    """Finds the drawn line nearest to an edge by adding up darkness along parallel copies of it."""

    def __init__(self, gray: np.ndarray, span: float):
        self.dark = _darkness(gray, 0.08 * span)
        self.reach = max(3, int(round(SNAP_REACH * span)))
        self.pen = max(4.0, BROADEST_PEN * span)
        self.wall = max(4, int(round(THICK_WALL * span)))
        self.edges = self.missed = 0
        self.piece = TRACE_PIECE * span
        self.traces: list[np.ndarray] = []

    def _profile(self, a: np.ndarray, u: np.ndarray, length: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = np.array([-u[1], u[0]])
        inset = min(0.1 * length, 1.5 * self.reach)  # corners belong to the crossing line
        t = np.linspace(inset, length - inset, max(8, int(length - 2 * inset)))
        off = np.arange(-self.reach - self.wall, self.reach + self.wall + 1)  # far enough to see a wall's other face
        pts = a[None, None] + t[:, None, None] * u + off[None, :, None] * n
        x, y = np.floor(pts[..., 0]).astype(int), np.floor(pts[..., 1]).astype(int)
        H, W = self.dark.shape
        inside = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        d = np.where(inside, self.dark[np.clip(y, 0, H - 1), np.clip(x, 0, W - 1)], 0.0)
        # Text and symbols darken some rows a little; the mean of "is there ink" is steadier.
        return off, (d > 0.25).mean(axis=0), d.mean(axis=0)

    def _filled(self, cover: np.ndarray, solid: int) -> tuple[np.ndarray, dict[int, int]]:
        """Which offsets lie in a filled wall, and where each begins, coming from its open side, with its width."""
        dark = np.r_[False, cover >= max(INK_COVER, 0.5 * cover.max()), False].astype(int)
        inside, faces = np.zeros(len(cover), bool), {}
        runs = [(int(lo), int(hi)) for lo, hi in zip(np.flatnonzero(np.diff(dark) == 1), np.flatnonzero(np.diff(dark) == -1) - 1)]
        for lo, hi in runs:
            width = hi - lo + 1
            # Copiers fatten pen strokes. Two of about the same width close together are a wall's two outlines.
            pair = width < 3 * self.pen and any(
                0 < max(lo - b, a - hi) <= self.wall and 0.5 < (b - a + 1) / width < 2 for a, b in runs)
            if width > self.pen and not pair:
                inside[lo:hi + 1] = True
                face = lo if solid > 0 else hi
                if self.wall <= face <= len(cover) - 1 - self.wall:
                    faces[face] = width
        return inside, faces

    def _blur(self, shade: np.ndarray, face: int, width: int, solid: int) -> float:
        """How far into a filled wall its true face is.

        A wall drawn as a line with hatching or a tint behind it has its face in the middle of that line. A plain
        dark wall has it where the blurred edge is half as dark as the wall.
        """
        inward = (shade[face:] if solid > 0 else shade[face::-1])[:width]
        reach = max(3, int(self.pen))
        line = int(np.argmax(inward[:reach]))
        behind = inward[line:min(line + reach + 1, width - reach // 2)]  # not the blur at the wall's other face
        if len(behind) and behind.min() < 0.75 * inward[line]:
            return math.copysign(line, solid) if line else 0.0
        inward = inward[:reach]
        half = (inward.max() + (shade[face - 1] if solid > 0 else shade[face + 1])) / 2
        i = int(np.argmax(inward >= half))
        part = (half - inward[i - 1]) / max(inward[i] - inward[i - 1], 1e-6) if i else 1.0
        return math.copysign(i - 1 + part, solid)

    def trace(self, a: np.ndarray, b: np.ndarray, solid: int) -> None:
        """Note where the line under the level or plumb edge a-b runs, piece by piece: on bent paper it is a curve.

        A wall has two faces and more lines beside it, so the pieces are chosen together: each should carry on
        where the one before it ended.
        """
        length = float(np.hypot(*(b - a)))
        u, count = (b - a) / max(length, 1e-9), int(length / self.piece)
        if count < 2 or min(abs(u)) > 0:
            return
        size = length / count
        free, limit = MAX_BEND * size, self.reach
        paths = [(0.0, [])]  # the best way to end at each line of the last piece: score, and (piece, offset) so far
        for i in range(count):
            options = self._options(a + u * size * i, u, size, solid)
            grown = []
            for score, shift in options:
                def carried_on(path) -> float:
                    if not path[1]:
                        return path[0]
                    j, before = path[1][-1]
                    return path[0] - max(0.0, abs(shift - before) - free * (i - j)) / limit * 2
                best = max(paths, key=carried_on)
                grown.append((carried_on(best) + max(score, 0.0) + 0.3, best[1] + [(i, shift)]))
            paths = sorted(grown + paths, key=lambda p: -p[0])[:12]  # a piece may also show no line at all
        points = max(paths, key=lambda p: p[0])[1]
        if len(points) >= 2:
            n = np.array([-u[1], u[0]])
            self.traces.append(np.array([a + u * size * (i + 0.5) + n * shift for i, shift in points]))

    def _options(self, a: np.ndarray, u: np.ndarray, length: float, solid: int) -> list[tuple[float, float]]:
        """The lines that an edge from a along u may be meant to lie on: how likely each is, and how far aside."""
        off, cover, shade = self._profile(a, u, length)
        filled, faces = self._filled(cover, solid) if solid else (np.zeros(len(off), bool), {})
        lines = [i for i in range(1, len(off) - 1) if cover[i] >= cover[i - 1] and cover[i] > cover[i + 1]]

        out = []
        for i in [*faces] + [i for i in lines if not filled[i] and abs(off[i]) <= self.reach]:
            if i not in faces and cover[i] < (INK_COVER if abs(off[i]) <= 0.4 * self.reach else CLEAR_COVER):
                continue
            score = min(cover[i], 0.8) - 0.6 * abs(off[i]) / self.reach
            if i in faces:
                shift = off[i] + self._blur(shade, i, faces[i], solid)
            else:
                lo = hi = i  # the whole width of the pen stroke, so its middle is what counts
                while lo > 0 and cover[lo - 1] >= 0.5 * cover[i]:
                    lo -= 1
                while hi < len(off) - 1 and cover[hi + 1] >= 0.5 * cover[i]:
                    hi += 1
                shift = (off[lo:hi + 1] * cover[lo:hi + 1]).sum() / cover[lo:hi + 1].sum()
            out.append((float(score), float(shift)))
        return out

    def snap(self, a, b, solid: int = 0) -> tuple[np.ndarray, np.ndarray, bool]:
        """The edge a-b shifted sideways onto the best line, and whether a line was found.

        solid: the side the wall is on, 1 for the left of a-b (with y down: its right), -1 for the other, 0 if unknown.
        """
        a, b = np.asarray(a, float), np.asarray(b, float)
        length = float(np.hypot(*(b - a)))
        self.edges += 1
        if length < 4:
            return a, b, False
        u = (b - a) / length
        if abs(u[0]) < 0.035:  # within 2 degrees of vertical or horizontal: treat as exactly so
            u, x = np.array([0.0, math.copysign(1, u[1])]), (a[0] + b[0]) / 2
            a, b = np.array([x, a[1]]), np.array([x, b[1]])
        elif abs(u[1]) < 0.035:
            u, y = np.array([math.copysign(1, u[0]), 0.0]), (a[1] + b[1]) / 2
            a, b = np.array([a[0], y]), np.array([b[0], y])
        options = self._options(a, u, length, solid)
        if not options:
            self.missed += 1
            return a, b, False
        n = np.array([-u[1], u[0]])
        shift = max(options)[1]
        return a + n * shift, b + n * shift, True


def _cross(p, r, q, s):
    d = r[0] * s[1] - r[1] * s[0]
    if abs(d) < 0.17 * math.hypot(*r) * math.hypot(*s):  # under 10 degrees apart
        return None
    t = ((q[0] - p[0]) * s[1] - (q[1] - p[1]) * s[0]) / d
    return p + t * r


def _points(items: list[dict]) -> list[tuple[float, float]]:
    pts = [(float(p["x"]), float(p["y"])) for p in items]
    out = [p for i, p in enumerate(pts) if math.dist(p, pts[i - 1]) > 1.0] if len(pts) > 1 else pts
    return out


def snap_polygon(points: list[tuple[float, float]], ink: Ink, solid: bool = False) -> Polygon | MultiPolygon | None:
    """Snap every edge on its own, then put the corners back where neighbouring edges meet.

    solid: the wall is inside the polygon (an outline), not around it (a room).
    """
    if len(points) < 3:
        return None
    turns = sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(points, points[1:] + points[:1]))
    side = 1 if (turns > 0) == solid else -1
    edges = [ink.snap(points[i], points[(i + 1) % len(points)], side) for i in range(len(points))]
    for a, b, found in edges:
        if found:
            ink.trace(a, b, side)
    corners = []
    for i in range(len(edges)):
        (a0, a1, _), (b0, b1, _) = edges[i - 1], edges[i]
        c = _cross(a0, a1 - a0, b0, b1 - b0)
        if c is None or math.dist(c, points[i]) > 4 * ink.reach:
            corners += [tuple(a1), tuple(b0)]
        else:
            corners.append(tuple(c))
    poly = Polygon(corners)
    if not poly.is_valid:
        poly = poly.buffer(0)
    return poly if poly.area > 0 else None


def _areas_only(g) -> Polygon | MultiPolygon:
    parts = [p for p in getattr(g, "geoms", [g]) if p.geom_type in ("Polygon", "MultiPolygon")]
    return unary_union(parts) if parts else Polygon()


def _close(g, d: float):
    return g.buffer(d, join_style="mitre").buffer(-d, join_style="mitre")


def cut_opening(walls, a: np.ndarray, b: np.ndarray, reach: float) -> Polygon | None:
    """The piece of wall between two jambs, across the full thickness of the wall it sits in."""
    length = float(np.hypot(*(b - a)))
    if length < 2:
        return None
    u = (b - a) / length
    n = np.array([-u[1], u[0]])
    centre = LineString([a, b])
    # Thickness from probes across the wall, so a crossing wall at one end does not count.
    depths = []
    for f in (0.2, 0.35, 0.5, 0.65, 0.8):
        p = a + u * length * f
        probe = LineString([p - n * reach, p + n * reach]).intersection(walls)
        for part in getattr(probe, "geoms", [probe]):
            if part.length > 0 and part.distance(Point(p)) < reach / 4:
                s = [float(np.dot(np.asarray(q) - p, n)) for q in part.coords]
                depths.append((min(s), max(s)))
                break
    if len(depths) < 3:
        return None
    lo, hi = np.median([d[0] for d in depths]), np.median([d[1] for d in depths])
    if hi - lo < 1:
        return None
    ring = [a + n * lo, b + n * lo, b + n * hi, a + n * hi]
    shape = Polygon([tuple(p) for p in ring])
    return shape if shape.distance(centre) < reach else None


def _snap_jambs(a, b, ink: Ink, half: float) -> tuple[np.ndarray, np.ndarray]:
    """Move each jamb along the wall onto the short line that closes the opening."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    length = float(np.hypot(*(b - a)))
    if length < 4:
        return a, b
    u = (b - a) / length
    if abs(u[0]) < 0.06:
        u = np.array([0.0, math.copysign(1, u[1])])
    elif abs(u[1]) < 0.06:
        u = np.array([math.copysign(1, u[0]), 0.0])
    mid = (a + b) / 2
    n = np.array([-u[1], u[0]])
    out = []
    for p, solid in ((a, 1), (b, -1)):  # the wall goes on beyond each jamb
        c = mid + u * np.dot(p - mid, u)
        s, e, _ = ink.snap(c - n * half, c + n * half, solid)
        out.append(c + u * np.dot((s + e) / 2 - c, u))
    return out[0], out[1]


def _find_swing(ink: Ink, a: np.ndarray, b: np.ndarray, depth: float) -> tuple | None:
    """Hinge and open leaf tip of the door between jambs a and b, from the arc drawn on the sheet."""
    width = float(np.hypot(*(b - a)))
    if width < 12:
        return None
    H, W = ink.dark.shape
    x0, y0 = np.maximum(0, np.floor(np.minimum(a, b) - 1.5 * width)).astype(int)
    x1, y1 = np.minimum((W, H), np.ceil(np.maximum(a, b) + 1.5 * width)).astype(int)
    if x1 <= x0 or y1 <= y0:  # the door is outside the picture
        return None
    # Door arcs are often drawn in a thin grey line, so look for anything darker than the paper around it.
    part = ink.dark[y0:y1, x0:x1]
    paper = cv2.morphologyEx(part, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    lines = (part - paper > 0.08).astype(np.uint8)
    # One search step must not jump over a line, so work at about 60 px to the door, keeping every line.
    pool = max(1, round(width / 60))
    lines = cv2.dilate(lines, np.ones((pool, pool), np.uint8), anchor=(0, 0))[::pool, ::pool]
    near = cv2.dilate(lines, np.ones((3, 3), np.uint8))
    turn = np.radians(np.linspace(8, 82, 50))
    swing = np.column_stack([np.cos(turn), np.sin(turn)])
    size = np.arange(0.8 * width, 1.04 * width, pool)
    best = (SWING_COVER, None)
    for hinge, other in ((a, b), (b, a)):
        u = (other - hinge) / width
        for n in (np.array([-u[1], u[0]]), np.array([u[1], -u[0]])):
            for lift in (0.5, 0.25, 0.0, -0.25, -0.5):  # hung on the near face, inside the wall, on the far face
                for inset in np.arange(0, 0.1 * width, pool):  # leaves often hang inside a frame
                    c = hinge + u * inset + n * depth * lift
                    arc = c + size[:, None, None] * (swing @ np.array([u, n]))
                    x, y = np.moveaxis(((arc - [x0, y0]) / pool).astype(int), -1, 0)
                    ok = (x >= 0) & (y >= 0) & (x < near.shape[1]) & (y < near.shape[0])
                    hit = np.where(ok, near[np.clip(y, 0, near.shape[0] - 1), np.clip(x, 0, near.shape[1] - 1)], 0)
                    cover = hit.mean(axis=1)
                    if cover.max() > best[0]:
                        best = (cover.max(), (tuple(c), tuple(c + size[cover.argmax()] * n)))
    return best[1]


def _scale(reading: dict, rooms: list[Room], doors: list[float], paper: float | None, note: float | None,
           rough_paper: bool = False):
    """mm per pixel, where it came from, and any disagreement between the sources."""
    found: dict[str, float] = {}
    problems: list[str] = []
    if paper and note:
        found["scale note"] = paper * note
    dims, many = [], False
    for d in reading.get("dimensions", []):
        px = math.dist((d["start"]["x"], d["start"]["y"]), (d["end"]["x"], d["end"]["y"]))
        if px > 20 and d["value_mm"] > 0:
            dims.append((d["value_mm"] / px, abs(d["end"]["x"] - d["start"]["x"]) > abs(d["end"]["y"] - d["start"]["y"])))
    if len(dims) >= 2:
        def agree_on(values: list[float], least: int) -> float | None:
            k = float(np.median(values)) if values else 0.0
            return k if sum(abs(v / k - 1) < SCALE_TOLERANCE for v in values) >= max(least, len(values) / 2) else None

        k = agree_on([v for v, _ in dims], 2)
        # A photo of paper of unknown size can be stretched one way. settle() takes that out; the areas stay right.
        both = [agree_on([v for v, level in dims if level == way], 2) for way in (True, False)]
        if all(both) and abs(both[0] / both[1] - 1) < MAX_STRETCH:
            k = math.sqrt(both[0] * both[1])
        if k:
            found["dimensions"] = k
            many = sum(abs(v / k - 1) < SCALE_TOLERANCE for v, _ in dims) >= MANY_DIMENSIONS
        else:
            problems.append("The printed dimensions do not agree with each other on one scale; "
                            "check their values and end points.")
    areas = sorted(math.sqrt(r.printed_area_m2 * 1e6 / r.shape.area)
                   for r in rooms if r.printed_area_m2 and r.shape.area > 0)
    if len(areas) >= 3:
        # Rooms read with a wrong corner are off by any amount; the ones read right agree with each other.
        agree = max(([v for v in areas if k <= v <= k * (1 + 2 * SCALE_TOLERANCE)] for k in areas), key=len)
        if len(agree) >= max(3, len(areas) / 3):
            found["room areas"] = float(np.median(agree))
    if not found:
        rough = float(np.median(areas)) if len(areas) >= 3 else None
        source = "room areas that disagree" if rough else "typical door width"
        if not rough and len(doors) >= 3:
            rough = TYPICAL_DOOR / float(np.median(doors))
        if not rough:
            return None, "", problems + ["No scale could be worked out: no scale note, dimensions or room areas agree."]
        return rough, source, problems + [f"The scale is a guess from the {source}: no scale note, dimensions or "
                                          "room areas agree. Set it from one known length."]
    measured = [found[k] for k in ("dimensions", "room areas") if k in found]
    order = ("dimensions", "room areas", "scale note") if rough_paper else ("scale note", "dimensions", "room areas")
    source = next(k for k in order if k in found)
    if source == "scale note" and len(measured) == 2 and abs(measured[0] / measured[1] - 1) < SCALE_TOLERANCE \
            and abs(found[source] / measured[0] - 1) > SCALE_TOLERANCE:
        problems.append(f"The 1:{note:g} note disagrees with the dimensions and room areas; the sheet was probably "
                        "resized, so the dimensions were used.")
        source = "dimensions"
    elif source == "scale note" and many and abs(found[source] / found["dimensions"] - 1) > SCALE_TOLERANCE:
        problems.append(f"The 1:{note:g} note disagrees with most of the printed dimensions; the sheet was probably "
                        "resized, so the dimensions were used.")
        source = "dimensions"
    elif measured and abs(found[source] / measured[0] - 1) > SCALE_TOLERANCE:
        problems.append(f"The scale from the {source} differs by {abs(found[source] / measured[0] - 1):.0%} from the "
                        "printed sizes on the plan.")
    return found[source], source, problems


def measure(reading: dict, gray: np.ndarray, paper_mm_per_px: float | None = None,
            scale_note: float | None = None, title: str = "", describe=None,
            rough_paper: bool = False) -> Plan:
    """reading is in pixels of `gray`. describe(x, y) turns those into the pixels used when wording problems."""
    describe = describe or (lambda x, y: (x, y))

    def at(x, y=None) -> str:
        if y is None:
            p = x.representative_point()
            x, y = p.x, p.y
        x, y = describe(x, y)
        return f"near ({x:.0f}, {y:.0f})"

    outline_pts = _points(reading.get("outline", []))
    if len(outline_pts) < 3:
        raise ValueError("the reading has no usable outline")
    span = max(np.ptp(np.array(outline_pts), axis=0))
    ink = Ink(gray, span)
    gap = MERGE_GAP * span
    problems: list[str] = []
    outside = [p for p in outline_pts
               if not all(-ink.reach <= v <= size + ink.reach for v, size in zip(p, gray.shape[::-1]))]
    if outside:
        problems.append(f"{len(outside)} of the {len(outline_pts)} corners of the outline are outside the image, "
                        f"the first one {at(*outside[0])}.")

    outline = snap_polygon(outline_pts, ink, solid=True)
    if outline is None:
        raise ValueError("the outline encloses no area")
    if outline.geom_type == "MultiPolygon":
        problems.append("The outline crosses itself.")
        outline = max(outline.geoms, key=lambda g: g.area)

    rooms = []
    for r in reading.get("rooms", []):
        shape = snap_polygon(_points(r["polygon"]), ink)
        if shape is None:
            problems.append(f"Room {r['name'] or '(unnamed)'} has no area.")
            continue
        rooms.append(Room(r["name"], r.get("printed_area_m2"), shape))
    free = [s for s in (snap_polygon(_points(w["polygon"]), ink, solid=True) for w in reading.get("free_walls", [])) if s]

    for i, a in enumerate(rooms):
        if a.shape.difference(outline).area > 0.03 * a.shape.area:
            problems.append(f"Room {a.name or '(unnamed)'} {at(a.shape)} reaches outside the outline.")
        for b in rooms[i + 1:]:
            if a.shape.intersection(b.shape).area > 0.05 * min(a.shape.area, b.shape.area):
                problems.append(f"Rooms {a.name or '(unnamed)'} and {b.name or '(unnamed)'} overlap "
                                f"{at(a.shape.intersection(b.shape))}.")

    voids = _close(unary_union([r.shape for r in rooms]), gap / 2) if rooms else Polygon()
    solid = _areas_only(outline.difference(voids).union(unary_union(free).intersection(outline)) if free
                        else outline.difference(voids))
    solid = _areas_only(solid.buffer(-gap / 4, join_style="mitre").buffer(gap / 4, join_style="mitre"))
    for part in getattr(solid, "geoms", [solid]):
        # Real walls are thin. A thick blob is a space nobody listed.
        core = part.buffer(-0.035 * span)
        if not core.is_empty:
            problems.append(f"There is a large solid area {at(core)} that is probably a room or shaft "
                            "missing from the list.")

    openings, doors = [], []
    thickest = 0.06 * span
    for o in reading.get("openings", []):
        a, b = _points([o["jamb_a"]])[0], _points([o["jamb_b"]])[0]
        rough = cut_opening(solid, np.array(a), np.array(b), thickest)
        if rough is None:
            problems.append(f"The {o['kind']} {at((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)} does not sit in a wall.")
            continue
        depth = rough.area / max(math.dist(a, b), 1)
        a2, b2 = _snap_jambs(a, b, ink, max(3.0, depth * 0.4))
        swing = _find_swing(ink, a2, b2, depth) if o["kind"] == "door" else None
        openings.append(Opening(o["kind"], cut_opening(solid, a2, b2, thickest) or rough, swing))
        if o["kind"] == "door":
            doors.append(math.dist(a2, b2))
    walls = _areas_only(solid.difference(unary_union([_grow(o.shape) for o in openings]))) if openings else solid

    k, source, scale_problems = _scale(reading, rooms, doors, paper_mm_per_px, scale_note, rough_paper)
    problems += scale_problems
    if k:
        for r in rooms:
            got = r.shape.area * k * k / 1e6
            if r.printed_area_m2 and abs(got - r.printed_area_m2) > max(0.1, AREA_TOLERANCE * r.printed_area_m2):
                problems.append(f"Room {r.name} {at(r.shape)} measures {got:.1f} m2 but {r.printed_area_m2:g} is printed. "
                                "One of its edges is on the wrong line, a corner is missing, the number was misread, or the printed area "
                                "leaves out a stairwell or another open part (then list that part as its own room).")
    k = k or 1.0
    ox, oy = outline.bounds[:2]

    def out(g):
        return translate(scale_geom(g, k, k, origin=(ox, oy)), -ox, -oy)

    def point(p) -> tuple[float, float]:
        return (p[0] - ox) * k, (p[1] - oy) * k

    return Plan(walls=out(walls), outline=out(outline),
                rooms=[Room(r.name, r.printed_area_m2, out(r.shape)) for r in rooms],
                openings=[Opening(o.kind, out(o.shape), o.swing and tuple(map(point, o.swing))) for o in openings],
                title=title, mm_per_px=k, scale_source=source, problems=problems,
                unsnapped=ink.missed, edges=ink.edges, origin_px=(ox, oy),
                traces=[(t - (ox, oy)) * k for t in ink.traces],
                dimensions=[(d["value_mm"], point((d["start"]["x"], d["start"]["y"])),
                             point((d["end"]["x"], d["end"]["y"]))) for d in reading.get("dimensions", [])])


def _grow(shape: Polygon) -> Polygon:
    return shape.buffer(0.5, join_style="mitre")
