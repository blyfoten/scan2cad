"""Write a Plan (mm) to a layered DXF."""

from __future__ import annotations

import math
from pathlib import Path

import ezdxf
from ezdxf.enums import TextEntityAlignment
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union

from scan2cad.cad.layers import DEFAULT_LAYERS, Category
from scan2cad.cad.plan import DimStyle, Opening, Plan, Pt, Wall, wall_solids


def dim_override(style: DimStyle) -> dict:
    """Dimension style for a drawing in whole mm. Everything goes with the size of the text."""
    size = style.text_mm / 250
    ends = ({"dimtsz": 120 * size} if style.marks == "tick"
            else {"dimtsz": 0, "dimasz": 200 * size, "dimblk": "", "dimblk1": "", "dimblk2": "", "dimldrblk": ""})
    return ends | {"dimtxt": style.text_mm, "dimexe": 120 * size, "dimexo": 60, "dimgap": 60 * size,
                   "dimdec": 0, "dimtad": 1, "dimlfac": 1.0, "dimpost": "<>"}


def door_frame_width(o: Opening) -> float:
    """Effective jamb frame (karm) width on each side of a door opening (mm)."""
    if o.kind != "door" or o.frame_width <= 0:
        return 0.0
    return min(float(o.frame_width), 0.15 * o.width)


def door_frames(wall: Wall, o: Opening) -> list[list[Pt]]:
    """Two closed door-frame (karm) jamb rectangles sitting inside the rough wall opening."""
    fw = door_frame_width(o)
    if fw <= 0:
        return []
    ux, uy = wall.direction
    nx, ny = -uy, ux
    cx, cy = o.center(wall)
    h, t = o.width / 2.0, wall.thickness / 2.0
    rects: list[list[Pt]] = []
    for s in (-1, 1):
        # Jamb runs from outer edge (s * h) inward by fw (towards opening center).
        o0 = s * h
        o1 = s * (h - fw)
        a0, a1 = min(o0, o1), max(o0, o1)
        rects.append([
            (cx + ux * a0 - nx * t, cy + uy * a0 - ny * t),
            (cx + ux * a1 - nx * t, cy + uy * a1 - ny * t),
            (cx + ux * a1 + nx * t, cy + uy * a1 + ny * t),
            (cx + ux * a0 + nx * t, cy + uy * a0 + ny * t),
        ])
    return rects


def door_symbol(wall: Wall, o: Opening) -> tuple[Pt, Pt, Pt]:
    """Hinge point, open leaf end and closed leaf end for a door drawn open at 90 degrees.

    The hinge sits on the inner edge of the door frame (`karm`), so the leaf length and swing
    arc radius equal `o.width - 2 * frame_width` (matching standard Swedish CAD door symbols).
    """
    ux, uy = wall.direction
    nx, ny = -uy * o.swing, ux * o.swing
    cx, cy = o.center(wall)
    fw = door_frame_width(o)
    leaf_w = max(o.width - 2.0 * fw, 0.5 * o.width)
    s = -1 if o.hinge_at_start else 1
    jx = cx + s * ux * (o.width / 2.0 - fw)
    jy = cy + s * uy * (o.width / 2.0 - fw)
    hinge = (jx + nx * wall.thickness / 2.0, jy + ny * wall.thickness / 2.0)
    leaf = (hinge[0] + nx * leaf_w, hinge[1] + ny * leaf_w)
    closed = (hinge[0] - s * ux * leaf_w, hinge[1] - s * uy * leaf_w)
    return hinge, leaf, closed


def window_symbol(wall: Wall, o: Opening) -> list[tuple[Pt, Pt]]:
    """Jamb lines plus frame and glass lines along the wall."""
    ux, uy = wall.direction
    nx, ny = -uy, ux
    cx, cy = o.center(wall)
    h, t = o.width / 2, wall.thickness / 2
    segs = []
    for k in (-1, 1):  # jambs
        px, py = cx + k * ux * h, cy + k * uy * h
        segs.append(((px - nx * t, py - ny * t), (px + nx * t, py + ny * t)))
    for f in (-1.0, -0.15, 0.15, 1.0):  # outer face, glass pair, inner face
        px, py = cx + nx * t * f, cy + ny * t * f
        segs.append(((px - ux * h, py - uy * h), (px + ux * h, py + uy * h)))
    return segs


def sliding_door_symbol(wall: Wall, o: Opening) -> list[tuple[Pt, Pt]]:
    """Jambs and sill lines plus two panels that overlap in the middle, each on its own track."""
    ux, uy = wall.direction
    nx, ny = -uy, ux
    cx, cy = o.center(wall)
    h, t = o.width / 2, wall.thickness / 2

    def box(a0: float, a1: float, b0: float, b1: float) -> list[tuple[Pt, Pt]]:
        """Outline from a0 to a1 along the wall and b0 to b1 across it."""
        p = [(cx + ux * a + nx * b, cy + uy * a + ny * b) for a, b in ((a0, b0), (a1, b0), (a1, b1), (a0, b1))]
        return list(zip(p, p[1:] + p[:1]))

    return box(-h, h, -t, t) + box(-h, 0.1 * h, 0, 0.3 * t) + box(-0.1 * h, h, -0.3 * t, 0)


def garage_door_symbol(wall: Wall, o: Opening) -> list[tuple[Pt, Pt]]:
    """Jambs plus a centered panel line across the wide garage opening."""
    ux, uy = wall.direction
    nx, ny = -uy, ux
    cx, cy = o.center(wall)
    h, t = o.width / 2, wall.thickness / 2
    segs = []
    for k in (-1, 1):
        px, py = cx + k * ux * h, cy + k * uy * h
        segs.append(((px - nx * t, py - ny * t), (px + nx * t, py + ny * t)))
    for f in (-0.35, 0.35):
        px, py = cx + nx * t * f, cy + ny * t * f
        segs.append(((px - ux * h, py - uy * h), (px + ux * h, py + uy * h)))
    return segs


def iter_polygons(geom):
    if geom.is_empty:  # an empty Polygon is still a Polygon, and a DWG can't hold a shape without points
        return
    if isinstance(geom, Polygon):
        yield geom
    elif isinstance(geom, MultiPolygon):
        yield from geom.geoms
    else:
        for g in getattr(geom, "geoms", []):
            yield from iter_polygons(g)


def new_doc() -> ezdxf.document.Drawing:
    doc = ezdxf.new("R2018", setup=True)
    doc.header["$INSUNITS"] = 4  # mm
    doc.header["$MEASUREMENT"] = 1  # metric
    colors = {Category.WALL_EXT: 4, Category.WALL_INT: 3, Category.WALL: 3, Category.DOOR: 2,
              Category.WINDOW: 6, Category.DIMENSION: 1, Category.TEXT: 7, Category.ROOM: 5, Category.OTHER: 8}
    for cat, name in DEFAULT_LAYERS.items():
        doc.layers.add(name, color=colors.get(cat, 7))
    return doc


def plan_to_doc(plan: Plan) -> ezdxf.document.Drawing:
    doc = new_doc()
    msp = doc.modelspace()
    L = {cat: {"layer": name} for cat, name in DEFAULT_LAYERS.items()}

    cuts = unary_union([o.cut(plan.wall(o.wall)) for o in plan.openings]) if plan.openings else None
    ext, inner = wall_solids(plan.walls)
    for solid, cat in ((ext, Category.WALL_EXT), (inner, Category.WALL_INT)):
        if cuts is not None:
            solid = solid.difference(cuts)
        for poly in iter_polygons(solid):
            for ring in (poly.exterior, *poly.interiors):
                msp.add_lwpolyline(list(ring.coords)[:-1], close=True, dxfattribs=L[cat])

    for o in plan.openings:
        wall = plan.wall(o.wall)
        if o.kind == "door":
            for frame in door_frames(wall, o):
                msp.add_lwpolyline(frame, close=True, dxfattribs=L[Category.DOOR])
            hinge, leaf, closed = door_symbol(wall, o)
            leaf_r = math.dist(hinge, leaf)
            msp.add_line(hinge, leaf, dxfattribs=L[Category.DOOR])
            a0 = math.degrees(math.atan2(leaf[1] - hinge[1], leaf[0] - hinge[0]))
            a1 = math.degrees(math.atan2(closed[1] - hinge[1], closed[0] - hinge[0]))
            if (a1 - a0) % 360 > 180:
                a0, a1 = a1, a0
            msp.add_arc(hinge, leaf_r, a0, a1, dxfattribs=L[Category.DOOR])
        elif o.kind == "window":
            for p, q in window_symbol(wall, o):
                msp.add_line(p, q, dxfattribs=L[Category.WINDOW])
        elif o.kind == "sliding_door":
            for p, q in sliding_door_symbol(wall, o):
                msp.add_line(p, q, dxfattribs=L[Category.DOOR])
        elif o.kind == "garage_door":
            for p, q in garage_door_symbol(wall, o):
                msp.add_line(p, q, dxfattribs=L[Category.DOOR])

    for room in plan.rooms:
        poly = Polygon(room.polygon)
        msp.add_lwpolyline(room.polygon, close=True, dxfattribs=L[Category.ROOM])
        c = poly.representative_point()
        msp.add_text(room.name, height=250, dxfattribs=L[Category.ROOM]).set_placement(
            (c.x, c.y + 150), align=TextEntityAlignment.MIDDLE_CENTER)
        area = f"{poly.area / 1e6:.1f} m²".replace(".", ",")
        msp.add_text(area, height=180, dxfattribs=L[Category.ROOM]).set_placement(
            (c.x, c.y - 200), align=TextEntityAlignment.MIDDLE_CENTER)

    for t in plan.texts:
        msp.add_text(t.text, height=t.height, rotation=t.angle, dxfattribs=L[Category.TEXT]).set_placement(
            t.pos, align=TextEntityAlignment.MIDDLE_CENTER)

    for pl in plan.lines:
        if len(pl) >= 2:
            msp.add_lwpolyline(pl, dxfattribs=L[Category.OTHER])

    look = dim_override(plan.dim_style)
    for chain in plan.dims:
        bare = {"dimse1": 1, "dimse2": 1} if math.hypot(*chain.offset) < 1 else {}  # drawn between the walls: no extension lines
        for p, q in zip(chain.points, chain.points[1:]):
            base = (p[0] + chain.offset[0], p[1] + chain.offset[1])
            angle = 0 if abs(q[1] - p[1]) < 1e-6 else 90
            place = None
            if chain.text:  # the number is not in the middle: beside a short one, as on the sheet
                up = look["dimgap"] + look["dimtxt"] / 2
                x, y = ((p[0] + q[0]) / 2 + chain.text, base[1] + up) if angle == 0 else (base[0] - up, (p[1] + q[1]) / 2 + chain.text)
                place = (x, y)
            msp.add_linear_dim(base=base, p1=p, p2=q, location=place, angle=angle, dimstyle="EZDXF", override=look | bare,
                               dxfattribs=L[Category.DIMENSION]).render()
    return doc


def plan_to_dxf(plan: Plan, out: Path) -> None:
    plan_to_doc(plan).saveas(out)
