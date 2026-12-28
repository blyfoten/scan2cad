"""Draw a house the way different offices would: walls, symbols, furniture, installations, dimensions, frame."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from bench.sheets.drawing import RGB, Drawing
from bench.sheets.house import INCH, House, Space
from bench.sheets.symbols import FURNITURE, Pen
from scan2cad.cad.dxf import (door_frames, door_symbol, garage_door_symbol, iter_polygons, sliding_door_symbol,
                              window_symbol)
from scan2cad.cad.layers import DEFAULT_LAYERS, Category
from scan2cad.cad.plan import Pt, wall_solids

L = {c: DEFAULT_LAYERS[c] for c in Category}
FURNITURE_LAYER, HATCH, FRAME = "A-MOBLER", "A-RASTER", "A-RAM"  # HATCH must not look like a wall layer
POWER, LIGHT, HEAT, WATER, AIR = "E-KRAFT", "E-BELYSNING", "V-VARME", "V-AVLOPP", "V-LUFT"
PAPERS = [(297, 210), (420, 297), (594, 420), (841, 594)]
RED, BLUE, GREEN, GREY = (0.8, 0.1, 0.1), (0.1, 0.2, 0.75), (0.05, 0.5, 0.2), (0.55, 0.55, 0.55)


@dataclass
class Look:
    """How the sheet looks. None of this changes what is true about the building."""

    font: str = "Lato-Regular"
    walls: str = "filled"  # filled | grey | outlined | hatched | insulated
    pen: float = 0.35  # outline of walls; other pens follow from it
    door: str = "arc"  # arc | half (leaf half open) | leaf (no arc)
    dims: str = "tick"  # tick | arrow | dot | open
    unit: str = "mm"  # mm | mm_spaced | m | cm | ft
    text: float = 2.0
    room: str = "area"  # name | area | boxed | number
    color: bool = False
    wobble: float = 0.0
    furniture: bool = True
    inside_dims: bool = True
    grid_lines: bool = False
    opening_tags: bool = False
    systems: list[str] = field(default_factory=list)  # power | light | heat | water | air
    scale: int = 100


def random_look(rng: random.Random, locale: str, kind: str = "", systems: list[str] | None = None) -> Look:
    """kind: cad | old | sketch"""
    kind = kind or rng.choices(["cad", "old", "sketch"], [6, 3, 1])[0]
    look = Look(
        font={"cad": rng.choice(["Lato-Regular", "ShareTechMono-Regular"]), "old": "CutiveMono-Regular",
              "sketch": "ArchitectsDaughter-Regular"}[kind],
        walls=rng.choice({"cad": ["filled", "grey", "outlined", "hatched", "insulated"], "old": ["filled", "hatched", "outlined"],
                          "sketch": ["outlined", "hatched"]}[kind]),
        pen=rng.choice([0.25, 0.35, 0.5]), door=rng.choice(["arc", "arc", "half", "leaf" if kind == "old" else "arc"]),
        dims=rng.choice(["tick", "arrow", "dot", "open"]),
        unit="ft" if locale == "us" else rng.choice(["mm", "mm_spaced", "m", "cm"] if locale == "se" else ["mm", "mm", "m"]),
        text=rng.choice([1.8, 2.0, 2.5]), room=rng.choice(["name", "area", "boxed", "number"]),
        color=kind == "cad" and rng.random() < 0.5, wobble=0.22 if kind == "sketch" else 0.0,
        furniture=rng.random() < 0.85, inside_dims=rng.random() < 0.7, grid_lines=kind == "cad" and rng.random() < 0.3,
        opening_tags=rng.random() < 0.5, scale=rng.choice([48, 96] if locale == "us" else [50, 100, 100]))
    wanted = rng.choice([[], ["power", "light"], ["power"], ["light"], ["heat"], ["water"], ["air"], ["water", "heat"]])
    look.systems = systems if systems is not None else [] if kind == "sketch" else wanted
    return look


# --- numbers ---------------------------------------------------------------------------------------


def format_length(mm: float, unit: str) -> str:
    if unit == "ft":
        half_inches = round(mm / INCH * 2)
        feet, rest = divmod(half_inches, 24)
        inches = f"{rest // 2}" + (" 1/2" if rest % 2 else "")
        return f"{feet}'-{inches}\"" if feet else f'{inches}"'
    if unit == "m":
        return f"{mm / 1000:.2f}".replace(".", ",")
    if unit == "cm":
        return f"{mm / 10:.1f}".rstrip("0").rstrip(".").replace(".", ",")
    n = f"{round(mm):,}"
    return n.replace(",", " " if unit == "mm_spaced" else "")


def format_area(m2: float, locale: str) -> str:
    if locale == "us":
        return f"{m2 * 10.7639:.0f} SQ FT"
    return f"{m2:.1f} m²".replace(".", "," if locale == "se" else ".")


# --- the sheet -------------------------------------------------------------------------------------


class SheetArtist:
    def __init__(self, house: House, look: Look, rng: random.Random):
        self.h, self.look, self.rng = house, look, rng
        self.plan = house.plan
        x0, y0, x1, y1 = self.plan.bounds()
        k = look.scale
        need = ((x1 - x0) / k + 2 * 46, (y1 - y0) / k + 2 * 46 + 28)
        papers = [p for w, h in PAPERS for p in ((w, h), (h, w))]
        paper = next((p for p in papers if p[0] >= need[0] and p[1] >= need[1]), None)
        if paper is None:
            raise ValueError(f"no paper is big enough for 1:{k}")
        spare = paper[0] - (x1 - x0) / k, paper[1] - 28 - (y1 - y0) / k
        origin = (spare[0] * rng.uniform(0.46, 0.54), 28 + spare[1] * rng.uniform(0.46, 0.54))
        self.d = Drawing(k, paper, origin, look.font)
        self.thin = look.pen * 0.45
        self.items: list[dict] = []  # everything drawn that is not a wall or an opening, for later scoring
        self.solid = unary_union([w.polygon() for w in self.plan.walls])
        self.footprint = unary_union([Polygon(p.exterior) for p in iter_polygons(self.solid)]).simplify(1)
        self.busy: dict[int, list] = {i: [] for i in range(len(house.spaces))}

    def c(self, color: RGB) -> RGB:
        return color if self.look.color else (0, 0, 0)

    def note(self, kind: str, what: str, at: Pt, **extra) -> None:
        self.items.append({"kind": kind, "what": what, "at": [round(at[0], 1), round(at[1], 1)], **extra})

    def label(self, layer: str, text: str, at: Pt, height: float | None = None, kind: str = "note", **kw) -> None:
        self.d.text(layer, text, at, height or self.look.text, **kw)
        self.note("text", text, at, role=kind)

    def draw(self) -> Drawing:
        self.walls()
        self.openings()
        if self.look.furniture:
            self.furniture()
        for system in self.look.systems:
            getattr(self, system)()
        self.room_labels()
        self.dimensions()
        self.frame()
        return self.d

    # walls and openings

    def walls(self) -> None:
        cuts = unary_union([o.cut(self.plan.wall(o.wall)) for o in self.plan.openings])
        ext, inner = wall_solids(self.plan.walls)
        style, pen = self.look.walls, self.look.pen
        for solid, cat in ((ext, Category.WALL_EXT), (inner, Category.WALL_INT)):
            for poly in iter_polygons(solid.difference(cuts)):
                rings = [list(r.coords)[:-1] for r in (poly.exterior, *poly.interiors)]
                if style in ("filled", "grey"):
                    self.d.fill(HATCH, *rings, color=(0, 0, 0) if style == "filled" else (0.72, 0.72, 0.72))
                for r in rings:
                    self.d.line(L[cat], *r, pen=pen, closed=True)
                if style == "hatched" or (style == "insulated" and cat == Category.WALL_INT):
                    self.hatch(poly, 1.3 * self.look.scale)
        if style == "insulated":
            for w in self.plan.walls:
                if w.exterior:
                    self.insulation(w, cuts)

    def hatch(self, poly: Polygon, gap: float) -> None:
        x0, y0, x1, y1 = poly.bounds
        n0, n1 = math.floor((x0 - y1) / gap / 1.414), math.ceil((x1 - y0) / gap / 1.414)
        for i in range(n0, n1 + 1):
            c = i * gap * 1.414
            for g in _lines(LineString([(y0 + c, y0), (y1 + c, y1)]).intersection(poly)):
                self.d.line(HATCH, *g.coords, pen=self.thin * 0.7)

    def insulation(self, w, cuts) -> None:
        """The zigzag that stands for mineral wool, between two studs lines."""
        ux, uy = w.direction
        r, n = w.thickness * 0.32, max(2, int(w.length / (w.thickness * 0.35)))
        pts = [(w.a[0] + ux * w.length * i / n - uy * r * (-1) ** i, w.a[1] + uy * w.length * i / n + ux * r * (-1) ** i)
               for i in range(n + 1)]
        for g in _lines(LineString(pts).difference(cuts.buffer(30))):
            self.d.line(HATCH, *g.coords, pen=self.thin * 0.7)

    def openings(self) -> None:
        door, window = L[Category.DOOR], L[Category.WINDOW]
        for o in self.plan.openings:
            wall = self.plan.wall(o.wall)
            pen = self.thin
            if o.kind == "door":
                for f in door_frames(wall, o):
                    self.d.line(door, *f, closed=True, pen=pen)
                hinge, leaf, closed = door_symbol(wall, o)
                r = math.dist(hinge, leaf)
                a0, a1 = (math.degrees(math.atan2(p[1] - hinge[1], p[0] - hinge[0])) for p in (closed, leaf))
                turn = (a1 - a0 + 180) % 360 - 180
                if self.look.door == "half":
                    a = math.radians(a0 + turn / 2)
                    leaf, turn = (hinge[0] + r * math.cos(a), hinge[1] + r * math.sin(a)), turn / 2
                self.d.line(door, hinge, leaf, pen=pen * 1.5)
                if self.look.door != "leaf":
                    self.d.arc(door, hinge, r, a0, a0 + turn, pen=pen)
            elif o.kind == "window":
                for p, q in window_symbol(wall, o):
                    self.d.line(window, p, q, pen=pen)
            elif o.kind in ("sliding_door", "garage_door"):
                for p, q in (sliding_door_symbol if o.kind == "sliding_door" else garage_door_symbol)(wall, o):
                    self.d.line(door, p, q, pen=pen, dash=(2.0, 1.0) if o.kind == "garage_door" and p != q else ())
            if self.look.opening_tags and o.kind in ("door", "window"):
                self.opening_tag(o, wall)

    def opening_tag(self, o, wall) -> None:
        if self.h.locale.name == "us":
            tag = f"{'D' if o.kind == 'door' else 'W'}{self.plan.openings.index(o) + 1}"
        else:
            m = round(o.width / 100)
            tag = f"{m}/{21 if o.kind == 'door' else self.rng.choice([9, 12, 13])}"
        ux, uy = wall.direction
        side = -o.swing if o.kind == "door" else 1 if self._inside(wall, o, 1) else -1
        r = wall.thickness / 2 + 1.7 * self.look.scale
        cx, cy = o.center(wall)
        self.label(L[Category.TEXT], tag, (cx - uy * side * r, cy + ux * side * r), 1.5, "opening",
                   angle=0 if abs(ux) > abs(uy) else 90)

    def _inside(self, wall, o, side: int) -> bool:
        ux, uy = wall.direction
        cx, cy = o.center(wall)
        r = wall.thickness / 2 + 200
        return self.footprint.contains(Point(cx - uy * side * r, cy + ux * side * r))

    # what is in the rooms

    def _door_zones(self) -> list[Polygon]:
        """Floor that must stay free: both sides of every door."""
        zones = []
        for o in self.plan.openings:
            if o.kind == "window":
                continue
            w = self.plan.wall(o.wall)
            ux, uy = w.direction
            c = o.center(w)
            reach = o.width + w.thickness / 2 if o.kind == "door" else 600 + w.thickness / 2
            h = o.width / 2
            line = LineString([(c[0] - ux * h, c[1] - uy * h), (c[0] + ux * h, c[1] + uy * h)])
            zones.append(line.buffer(reach, cap_style="flat"))
        return zones

    def furniture(self) -> None:
        zones = self._door_zones()
        color = self.c(self.rng.choice([GREY, (0, 0, 0), GREEN]))
        for i, s in enumerate(self.h.spaces):
            for symbol, name, widths, depth, front in FURNITURE.get(s.kind, []):
                if self.rng.random() < 0.12:
                    continue
                w = round(self.rng.uniform(*widths) / 50) * 50
                spot = self._spot(s, w, depth, front, zones, self.busy[i])
                if spot is None:
                    continue
                at, turn, area = spot
                self.busy[i].append(area)
                symbol(Pen(self.d, FURNITURE_LAYER, at, turn, {"pen": self.thin * 0.8, "color": color}), w, depth)
                centre = area.centroid
                self.note("furniture", name, (centre.x, centre.y), angle=turn, size=[w, depth])

    def _spot(self, s: Space, w: float, d: float, front: float, zones, busy):
        """A place against a wall where a w by d box fits, clear of doors and other furniture."""
        room = box(*s.clear).buffer(1)
        x0, y0, x1, y1 = s.clear
        tries = []
        for turn, corner, along, span in ((0, (x0, y0), (1, 0), x1 - x0), (90, (x1, y0), (0, 1), y1 - y0),
                                          (180, (x1, y1), (-1, 0), x1 - x0), (270, (x0, y1), (0, -1), y1 - y0)):
            free = span - w
            if free < 0:
                continue
            for t in (0, free, *(self.rng.uniform(0, free) for _ in range(5))):
                tries.append(((corner[0] + along[0] * t, corner[1] + along[1] * t), turn))
        self.rng.shuffle(tries)
        for at, turn in tries:
            area = affinity.translate(affinity.rotate(box(0, 0, w, d), turn, origin=(0, 0)), *at)
            need = affinity.translate(affinity.rotate(box(0, 0, w, d + front), turn, origin=(0, 0)), *at)
            if room.contains(need) and not any(need.intersects(z) for z in zones) and not any(need.intersects(b) for b in busy):
                return at, turn, area
        return None

    def room_labels(self) -> None:
        zones, h = self._door_zones(), self.look.text * 1.15
        for i, s in enumerate(self.h.spaces):
            lines = [s.name]
            if self.look.room in ("area", "boxed"):
                lines.append(format_area(s.area, self.h.locale.name))
            elif self.look.room == "number":
                lines.append(str(101 + i))
            w = max(self.d.text_width(t, h) for t in lines) + 200
            tall = len(lines) * h * 1.7 * self.look.scale
            turn = 90 if w > s.clear[2] - s.clear[0] and s.clear[3] - s.clear[1] > s.clear[2] - s.clear[0] else 0
            if turn:
                w, tall = tall, w
            x0, y0, x1, y1 = s.clear
            best, where = None, None
            obstacles = unary_union([*self.busy[i], *zones])
            for _ in range(60):
                fx, fy = (0.5, 0.5) if best is None else (self.rng.random(), self.rng.random())
                x = x0 + w / 2 + max(0, x1 - x0 - w) * fx
                y = y0 + tall / 2 + max(0, y1 - y0 - tall) * fy
                cost = box(x - w / 2, y - tall / 2, x + w / 2, y + tall / 2).intersection(obstacles).area
                if best is None or cost < best:
                    best, where = cost, (x, y)
                if best == 0:
                    break
            step = h * 1.7 * self.look.scale
            for j, t in enumerate(lines):
                off = ((len(lines) - 1) / 2 - j) * step
                at = (where[0] - off, where[1]) if turn else (where[0], where[1] + off)
                self.label(L[Category.ROOM], t, at, h, "room" if j == 0 else "area" if self.look.room != "number" else "number",
                           angle=turn)
            if self.look.room == "boxed":
                b = box(where[0] - w / 2, where[1] - tall / 2, where[0] + w / 2, where[1] + tall / 2)
                self.d.line(L[Category.TEXT], *list(b.exterior.coords)[:-1], closed=True, pen=self.thin)
            self.busy[i].append(box(where[0] - w / 2, where[1] - tall / 2, where[0] + w / 2, where[1] + tall / 2))

    # installations

    def _beside_doors(self):
        """For every room: a point on the wall just past the lock side of its door, and the way into the room."""
        for s in self.h.spaces:
            for o in self.plan.openings:
                if o.id not in s.doors or o.kind != "door":
                    continue
                w = self.plan.wall(o.wall)
                ux, uy = w.direction
                k = 1 if o.hinge_at_start else -1
                c = o.center(w)
                x, y = c[0] + ux * k * (o.width / 2 + 160), c[1] + uy * k * (o.width / 2 + 160)
                mid = ((s.clear[0] + s.clear[2]) / 2, (s.clear[1] + s.clear[3]) / 2)
                side = 1 if -(mid[0] - x) * uy + (mid[1] - y) * ux > 0 else -1
                n = (-uy * side, ux * side)
                yield s, (x + n[0] * w.thickness / 2, y + n[1] * w.thickness / 2), n
                break

    def light(self) -> None:
        color, k = self.c(RED), self.look.scale / 100
        for s, at, n in self._beside_doors():
            x0, y0, x1, y1 = s.clear
            lamp = ((x0 + x1) / 2, (y0 + y1) / 2)
            lamps = [lamp] if s.area < 22 else [(x0 + (x1 - x0) * f, lamp[1]) for f in (0.28, 0.72)]
            r = 130 * k
            for a in lamps:
                self.d.circle(LIGHT, a, r, pen=self.thin * 1.4, color=color)
                for t in (45, 135):
                    dx, dy = r * math.cos(math.radians(t)), r * math.sin(math.radians(t))
                    self.d.line(LIGHT, (a[0] - dx, a[1] - dy), (a[0] + dx, a[1] + dy), pen=self.thin * 1.4, color=color)
                self.note("symbol", "ceiling_light", a)
            sw = (at[0] + n[0] * 90 * k, at[1] + n[1] * 90 * k)
            self.d.circle(LIGHT, sw, 60 * k, pen=self.thin * 1.4, color=color)
            tip = (sw[0] + n[0] * 260 * k, sw[1] + n[1] * 260 * k)
            self.d.line(LIGHT, sw, tip, (tip[0] - n[1] * 90 * k, tip[1] + n[0] * 90 * k), pen=self.thin * 1.4, color=color)
            self.note("symbol", "switch", sw)
            for a, b in zip([sw, *lamps], lamps):
                self._cable(LIGHT, a, b, color, s)

    def power(self) -> None:
        color, k = self.c(RED), self.look.scale / 100
        circuit = 1
        for s in self.h.spaces:
            count = {"storage": 0, "bath": 1, "hall": 1}.get(s.kind, 2 + int(s.area // 9))
            last = None
            for _ in range(count):
                spot = self._spot(s, 300, 60, 0, self._door_zones(), [])
                if spot is None:
                    continue
                at, turn, _ = spot
                p = Pen(self.d, POWER, at, turn, {"pen": self.thin * 1.6, "color": color})
                p.line((150, 0), (150, 90 * k))
                p.ellipse(150, 210 * k, 120 * k, a0=180, a1=360)
                p.line((150 - 120 * k, 90 * k), (150 + 120 * k, 90 * k))
                here = p.P(150, 210 * k)
                self.note("symbol", "socket", here)
                if last:
                    self._cable(POWER, last, here, color, s)
                elif self.rng.random() < 0.7:
                    self.label(POWER, f"{circuit}", p.P(150, 210 * k + 1.9 * self.look.scale), 1.5, "circuit", color=color)
                    circuit += 1
                last = here
        for s, at, n in self._beside_doors():
            if s.kind in ("hall", "laundry"):
                a = (at[0] + n[0] * 60, at[1] + n[1] * 60)
                u = (-n[1], n[0])
                pts = [(a[0] + u[0] * i + n[0] * j, a[1] + u[1] * i + n[1] * j) for i, j in ((0, -60), (500, -60), (500, 90), (0, 90))]
                self.d.line(POWER, *pts, closed=True, pen=self.thin * 2, color=color)
                at2 = (a[0] + u[0] * 250 + n[0] * (90 + 1.6 * self.look.scale), a[1] + u[1] * 250 + n[1] * (90 + 1.6 * self.look.scale))
                self.label(POWER, "ELC", at2, 1.6, "panel", color=color)
                self.note("symbol", "electrical_panel", a)
                break

    def _cable(self, layer: str, a: Pt, b: Pt, color: RGB, s: Space) -> None:
        dx, dy = b[0] - a[0], b[1] - a[1]
        # Bend towards the middle of the room, so that cables along a wall stay indoors.
        mx, my = (s.clear[0] + s.clear[2]) / 2 - a[0], (s.clear[1] + s.clear[3]) / 2 - a[1]
        bow = 0.18 if dx * my - dy * mx > 0 else -0.18
        pts = [(a[0] + dx * t - dy * bow * 4 * t * (1 - t), a[1] + dy * t + dx * bow * 4 * t * (1 - t)) for t in (i / 14 for i in range(15))]
        self.d.line(layer, *pts, pen=self.thin * 1.4, color=color, dash=(1.6, 1.0))

    def heat(self) -> None:
        """Underfloor heating: a loop that covers the whole floor, which is what makes these sheets hard."""
        color = self.c(RED)
        for n, s in enumerate(s for s in self.h.spaces if s.kind not in ("storage", "garage")):
            x0, y0, x1, y1 = (v + e for v, e in zip(s.clear, (150, 150, -150, -150)))
            step, flip = self.rng.choice([250, 300]), x1 - x0 < y1 - y0
            if flip:
                x0, y0, x1, y1 = y0, x0, y1, x1
            pts, y, left = [], y0, True
            while y <= y1:
                pts += [(x0, y), (x1, y)] if left else [(x1, y), (x0, y)]
                y, left = y + step, not left
            self.d.line(HEAT, *[(b, a) if flip else (a, b) for a, b in pts], pen=self.thin * 1.3, color=color)
            at = (s.clear[0] + 3.2 * self.look.scale + 200, s.clear[3] - 1.6 * self.look.scale - 150)
            self.label(HEAT, f"S{n + 1} {round((x1 - x0) * len(pts) / 2 / 1000)}m", at, 1.5, "heating", color=color)
            self.note("symbol", "heating_loop", at)

    def water(self) -> None:
        """Drains: heavy dashed pipes that run straight through the plan and out of the building."""
        color, k = self.c(GREEN), self.look.scale
        x0, y0, x1, y1 = self.plan.bounds()
        wells = [f["at"] for f in self.items if f["what"] in ("wc", "shower", "kitchen", "washing_machine", "basin")]
        wells = wells or [[(s.clear[0] + s.clear[2]) / 2, s.clear[3] - 500] for s in self.h.spaces if s.kind in ("bath", "kitchen")]
        out = (x0 - 10 * k, y0 + (y1 - y0) * self.rng.uniform(0.2, 0.8))
        trunk = (sum(w[0] for w in wells) / len(wells), sum(w[1] for w in wells) / len(wells))
        self.d.line(WATER, trunk, out, pen=self.look.pen * 1.7, dash=(3.5, 1.2), color=color)
        for x, y in wells:
            self.d.circle(WATER, (x, y), 55, pen=self.look.pen, color=color)
            t = min(1.0, max(0.0, self.rng.uniform(0, 0.4)))
            join = (trunk[0] + (out[0] - trunk[0]) * t, trunk[1] + (out[1] - trunk[1]) * t)
            self.d.line(WATER, (x, y), join, pen=self.look.pen * 1.3, dash=(3.5, 1.2), color=color)
            self.note("symbol", "drain", (x, y))
        o = 900
        ring = [(x0 - o, y0 - o), (x1 + o, y0 - o), (x1 + o, y1 + o), (x0 - o, y1 + o)]
        if self.rng.random() < 0.4 and self.look.scale >= 96:
            self.d.line(WATER, *ring, closed=True, pen=self.look.pen * 1.3, dash=(2.5, 1.0), color=color)
        for x, y in self.rng.sample(wells, min(3, len(wells))):
            at = (x + self.rng.choice((-1, 1)) * 11 * k, y + self.rng.choice((-1, 1)) * 7 * k)
            size = self.rng.choice(["S4-110", "S4-75", "KV21-15, VV21-15", "BL2 S4-50"])
            self.d.line(WATER, (x, y), at, pen=self.thin, color=color)
            self.label(WATER, size, (at[0], at[1] + 1.4 * k), 1.6, "pipe", color=color)

    def air(self) -> None:
        color, k = self.c(BLUE), self.look.scale / 100
        halls = [s for s in self.h.spaces if s.kind in ("hall", "living")]
        main = max(halls, key=lambda s: s.clear[2] - s.clear[0]).clear
        y, r = (main[1] + main[3]) / 2, 80
        for off in (-r, r):
            self.d.line(AIR, (main[0] + 300, y + off), (main[2] - 300, y + off), pen=self.thin * 1.5, color=color)
        self.label(AIR, "Ø160", (main[0] + 900 * k + 400, y + 2.6 * self.look.scale), 1.6, "duct", color=color)
        for s in self.h.spaces:
            if s.clear == main:
                continue
            cx, cy = (s.clear[0] + s.clear[2]) / 2, (s.clear[1] + s.clear[3]) / 2
            x = min(max(cx, main[0] + 400), main[2] - 400)
            for off in (-50, 50):
                self.d.line(AIR, (x + off, y), (x + off, cy), (cx, cy + off), pen=self.thin * 1.2, color=color)
            extract = s.kind in ("bath", "kitchen", "laundry")
            self.d.circle(AIR, (cx, cy), 130 * k, pen=self.thin * 1.5, color=color)
            self.note("symbol", "extract_vent" if extract else "supply_vent", (cx, cy))
            self.label(AIR, f"{'F' if extract else 'T'} {self.rng.choice([10, 15, 20, 30])} l/s",
                       (cx, cy - 260 * k - 1.2 * self.look.scale), 1.5, "airflow", color=color)

    # dimensions and paper

    def dimensions(self) -> None:
        x0, y0, x1, y1 = self.plan.bounds()
        k = self.look.scale
        first, step = 9.0 * k, 7.5 * k
        for side in range(4):  # 0 west, 1 south, 2 east, 3 north
            axis = side % 2  # the direction the wall faces
            edge = (x0, y0, x1, y1)[side]
            lo, hi = ((y0, y1), (x0, x1))[axis]
            out = -1 if side < 2 else 1
            facade = [w for w in self.plan.walls if w.exterior and abs(w.a[axis] - edge) < w.thickness and
                      abs(w.a[axis] - w.b[axis]) < 1]
            ends = {round(v, 3) for w in facade for v in (w.a[1 - axis] - w.thickness / 2, w.b[1 - axis] + w.thickness / 2)}
            stops = set(ends) | {lo, hi}
            for w in facade:
                for o in self.plan.openings:
                    if o.wall == w.id:
                        stops |= {round(w.a[1 - axis] + o.offset + s * o.width / 2, 3) for s in (-1, 1)}
            rows = [sorted(stops)] if len(stops) > 2 and self.rng.random() < 0.85 else []
            corners = sorted({round(p.exterior.coords[i][1 - axis], 3) for p in iter_polygons(self.footprint)
                              for i in range(len(p.exterior.coords))})
            if len(corners) > 2 and self.rng.random() < 0.8:
                rows.append(corners)
            rows.append([lo, hi])
            if side >= 2 and self.rng.random() < 0.4:
                rows = rows[-1:]
            for i, row in enumerate(rows):
                self.chain(row, axis, edge, edge + out * (first + i * step))
        if self.look.inside_dims:
            for s in self.h.spaces:
                a0, b0, a1, b1 = s.clear
                if self.rng.random() < 0.55 and a1 - a0 > 1800:
                    self.chain([a0, a1], 1, None, b0 + (b1 - b0) * self.rng.uniform(0.12, 0.3))
                if self.rng.random() < 0.35 and b1 - b0 > 1800:
                    self.chain([b0, b1], 0, None, a0 + (a1 - a0) * self.rng.uniform(0.12, 0.3))
        if self.look.grid_lines:
            self.grid_lines(first + 3 * step)

    def chain(self, stops: list[float], axis: int, edge: float | None, at: float) -> None:
        """Dimension line along the other axis: measures x when axis is 1, y when it is 0."""
        stops = [v for i, v in enumerate(stops) if i == 0 or v - stops[i - 1] > 5]
        layer, k, pen, color = L[Category.DIMENSION], self.look.scale, self.thin * 0.8, self.c(BLUE)
        P = (lambda along, across: (along, across)) if axis else (lambda along, across: (across, along))
        self.d.line(layer, P(stops[0], at), P(stops[-1], at), pen=pen, color=color)
        for v in stops:
            if edge is not None:
                sign = 1 if at > edge else -1
                self.d.line(layer, P(v, edge + sign * 1.5 * k), P(v, at + sign * 1.5 * k), pen=pen, color=color)
            r = 1.1 * k
            if self.look.dims == "tick":
                self.d.line(layer, P(v - r, at - r), P(v + r, at + r), pen=pen * 2, color=color)
            elif self.look.dims == "dot":
                ring = [P(v + 0.45 * k * math.cos(a / 8 * math.pi), at + 0.45 * k * math.sin(a / 8 * math.pi)) for a in range(16)]
                self.d.fill(layer, ring, color=color)
        height, low = self.look.text, 0
        for a, b in zip(stops, stops[1:]):
            text = format_length(b - a, self.look.unit)
            if self.look.dims in ("arrow", "open"):
                for v, s in ((a, 1), (b, -1)):
                    s = -s if b - a < 5 * k else s
                    head = [P(v + s * 2.2 * k, at + 0.5 * k), P(v, at), P(v + s * 2.2 * k, at - 0.5 * k)]
                    if self.look.dims == "arrow":
                        self.d.fill(layer, head, color=color)
                    else:
                        self.d.line(layer, *head, pen=pen, color=color)
            # Numbers that do not fit between their marks step up and down so they can still be read.
            low = (low + 1) % 2 if self.d.text_width(text, height) > (b - a) * 0.95 else 0
            up = (height * 0.5 + 0.8) * k * (-1.15 if low else 1)
            self.label(layer, text, P((a + b) / 2, at + (up if axis else -up)), height, "dimension", angle=0 if axis else 90, color=color)
            p, q = P(a, at), P(b, at)
            self.items.append({"kind": "dimension", "what": text, "value_mm": round(b - a, 1), "at": [*map(float, P((a + b) / 2, at))],
                               "from": [*map(float, p)], "to": [*map(float, q)]})

    def grid_lines(self, reach: float) -> None:
        """Module lines with lettered bubbles. They cross the whole plan and are not walls."""
        x0, y0, x1, y1 = self.plan.bounds()
        k = self.look.scale
        for axis, names in ((0, "123456789"), (1, "ABCDEFGHJ")):
            at = sorted({w.a[axis] for w in self.plan.walls if w.a[axis] == w.b[axis] and w.length > 3000})
            for name, v in zip(names, [v for i, v in enumerate(at) if i == 0 or v - at[i - 1] > 1500]):
                P = (lambda c: (v, c)) if axis == 0 else (lambda c: (c, v))
                lo, hi = ((y0, y1), (x0, x1))[axis]
                self.d.line(FRAME, P(lo - reach), P(hi + 4 * k), pen=self.thin * 0.8, dash=(6, 1.2, 0.6, 1.2))
                self.d.circle(FRAME, P(lo - reach - 3.2 * k), 3.2 * k, pen=self.thin)
                self.label(FRAME, name, P(lo - reach - 3.2 * k), 2.5, "grid")

    def frame(self) -> None:
        d, rng = self.d, self.rng
        w, h = d.paper
        F, pen = d.from_page, self.look.pen
        d.line(FRAME, F(18, 8), F(w - 8, 8), F(w - 8, h - 8), F(18, h - 8), closed=True, pen=pen * 1.5)
        se, us = self.h.locale.name == "se", self.h.locale.name == "us"
        scale = {48: "1/4\" = 1'-0\"", 96: "1/8\" = 1'-0\""}.get(self.look.scale, f"1:{self.look.scale}")
        subject = {"power": ("KRAFT", "POWER"), "light": ("BELYSNING", "LIGHTING"), "heat": ("GOLVVÄRME", "HEATING"),
                   "water": ("AVLOPP", "DRAINAGE"), "air": ("VENTILATION", "VENTILATION")}
        what = " + ".join(subject[s][0 if se else 1] for s in self.look.systems) or ("PLANRITNING" if se else "FLOOR PLAN")
        rows = [("PROJEKT" if se else "PROJECT", "TESTRITNING, " + rng.choice(["KV. BLÅBÄRET 3", "KV. TRANAN 12", "KV. LINGONET 7"]) if se
                 else "TEST DRAWING, " + rng.choice(["LOT 14", "PLOT 7", "UNIT 3B"])),
                ("INNEHÅLL" if se else "CONTENT", what),
                ("SKALA" if se else "SCALE", scale + ("" if us else {210: " (A4)", 297: " (A3)", 420: " (A2)"}.get(min(w, h), " (A1)"))),
                ("DATUM" if se else "DATE", f"{rng.randrange(1962, 2025)}-{rng.randrange(1, 13):02d}-{rng.randrange(1, 29):02d}"),
                ("RITN.NR" if se else "SHEET", f"{rng.choice('AEVK')}-{rng.randrange(10, 60)}.{rng.randrange(1, 9)}-{rng.randrange(100, 999)}")]
        bw, rh = 100.0, 5.0
        x, top = w - 8 - bw, 8 + rh * len(rows)
        for i, (key, value) in enumerate(rows):
            y = top - rh * i
            d.line(FRAME, F(x, y), F(w - 8, y), pen=pen)
            self.label(FRAME, key, F(x + 1.5, y - rh / 2), 1.4, "title_key", align="left")
            self.label(FRAME, value, F(x + 24, y - rh / 2), 2.0, "title", align="left")
        d.line(FRAME, F(x, 8), F(x, top), pen=pen)
        d.line(FRAME, F(x + 22, 8), F(x + 22, top), pen=self.thin)
        # North arrow and a scale bar.
        c, a = (30, 20), rng.uniform(0, 6.28)
        tip = (c[0] + 7 * math.cos(a), c[1] + 7 * math.sin(a))
        d.line(FRAME, F(c[0] * 2 - tip[0], c[1] * 2 - tip[1]), F(*tip), pen=pen)
        d.fill(FRAME, [F(*tip), *(F(c[0] + 2 * math.cos(a + s * 1.57), c[1] + 2 * math.sin(a + s * 1.57)) for s in (1, -1))])
        d.circle(FRAME, F(*c), 5 * self.look.scale, pen=self.thin)
        if rng.random() < 0.6:
            unit, name = (10 * 304.8, "10 FT") if us else (5000, "5 m")
            step = unit / 5
            ax, ay = F(48, 16)
            for i in range(5):
                ring = [(ax + step * i, ay), (ax + step * (i + 1), ay), (ax + step * (i + 1), ay + 1.5 * d.scale), (ax + step * i, ay + 1.5 * d.scale)]
                d.fill(FRAME, ring) if i % 2 == 0 else d.line(FRAME, *ring, closed=True, pen=self.thin)
            self.label(FRAME, "0", (ax, ay + 3.4 * d.scale), 1.8, "scale_bar")
            self.label(FRAME, name, (ax + unit, ay + 3.4 * d.scale), 1.8, "scale_bar")
            self.note("symbol", "scale_bar", (ax, ay), length_mm=unit)


def _lines(g) -> list[LineString]:
    if g.is_empty:
        return []
    return [p for p in getattr(g, "geoms", [g]) if isinstance(p, LineString)]


def draw_sheet(house: House, look: Look, rng: random.Random) -> tuple[Drawing, list[dict]]:
    """The drawing, and a list of everything on it that is not a wall or an opening."""
    try:
        artist = SheetArtist(house, look, rng)
    except ValueError:
        look.scale *= 2
        artist = SheetArtist(house, look, rng)
    return artist.draw(), artist.items
