"""The dimensions of a plan as they are drawn: where each one is, and whether it is in the DXF and DWG.

There are two kinds, each with an id. "width" and "depth" ("width2", ... for a second building) are the outer measures. All
others are the distances in dm.constraints that are printed on the sheet or added by a person; their id is that of the
constraint. The outer measures are in the DXF unless they are hidden, and so are those found on the sheet, which place()
puts where they are printed. The others are only when they are switched on.

A person's choices are in dm.dim_views, by that id, and the look of all of them in dm.dim_style. A line keeps its distance to the
outside of the building, or to the middle of what it measures when it is drawn inside.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from copy import deepcopy
from dataclasses import dataclass, field

from scan2cad.cad import constrain
from scan2cad.cad.datum import DIM_MARKS, DatumConstraint, DatumModel, DimView, FaceRef, Provenance, parse_length_mm
from scan2cad.cad.dxf import iter_polygons
from scan2cad.cad.plan import DimChain, Plan, wall_solids
from scan2cad.cad.plan_edit import EditError, _spans, apply

OUT = 1000.0  # how far outside the building the outer measures are drawn
SAME = 1.0
OUTER = re.compile(r"(width|depth)\d*$")


@dataclass
class Dimension:
    id: str
    orientation: str  # "v" measures along x, "h" along y, like constraints
    ends: tuple[float, float]  # what it measures, the lower one first
    span: tuple[float, float]  # where that is, across: a line within it needs no extension lines
    line: float  # where the dimension line is, across
    shown: bool
    constraint: str | None = None
    also: list[str] = field(default_factory=list)  # other constraints that measure the same
    role: str | None = None  # "decides" | "derived" | "check"; None when no constraint measures the same yet
    building: tuple[float, float] = field(default=(0.0, 0.0), repr=False)
    text: float = 0.0  # how far the number is from the middle, along the line

    @property
    def mm(self) -> float:
        return self.ends[1] - self.ends[0]

    def chain(self, rnd=lambda v: v) -> DimChain:
        at = min(max(self.line, self.span[0]), self.span[1])
        points, off = [(rnd(v), rnd(at)) for v in self.ends], (0.0, rnd(self.line - at))
        if self.orientation == "h":
            points, off = [(y, x) for x, y in points], (off[1], off[0])
        return DimChain(points, off, self.id, rnd(self.text))


def _place(dm: DatumModel, did: str, span: tuple[float, float], building: tuple[float, float], usual: DimView) -> tuple[float, bool]:
    view = dm.dim_views.get(did) or DimView()
    where = view if view.side else usual
    base = {"low": building[0], "high": building[1]}.get(where.side, (span[0] + span[1]) / 2)
    return base + where.offset_mm, usual.shown if view.shown is None else view.shown


def _text(dm: DatumModel, did: str) -> float:
    return dm.dim_views[did].text_mm if did in dm.dim_views else 0.0


def dimensions(dm: DatumModel, plan: Plan) -> list[Dimension]:
    """All dimensions of a plan, `plan` being what `dm` compiles to. Those that measure the same are one."""
    out: list[Dimension] = []
    ext = [w for w in plan.walls if w.exterior]
    boxes = [p.bounds for p in sorted(iter_polygons(wall_solids(ext)[0]), key=lambda p: -p.area)] if ext else []
    boxes = [(x0, y0, x1, y1) for x0, y0, x1, y1 in boxes if x1 - x0 >= 2000 and y1 - y0 >= 2000]
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        n = str(i + 1) if i else ""
        for did, orientation, ends, span, usual in ((f"width{n}", "v", (x0, x1), (y0, y1), DimView(True, "high", OUT)),
                                                    (f"depth{n}", "h", (y0, y1), (x0, x1), DimView(True, "low", -OUT))):
            line, shown = _place(dm, did, span, span, usual)
            out.append(Dimension(did, orientation, ends, span, line, shown, building=span, text=_text(dm, did)))
    whole = {"v": 1, "h": 0}
    building = {o: (min(b[i] for b in boxes), max(b[i + 2] for b in boxes)) if boxes else None for o, i in whole.items()}
    reach = {w.id: (lo, hi) for o in "vh" for w, _, _, lo, hi in _spans(dm, o)}
    everything = {}
    for o in whole:
        for w, _, _, lo, hi in _spans(dm, o):
            for known, key in ((reach, w.axis_id), (everything, o)):  # an axis reaches as far as its walls
                a, b = known.get(key, (lo, hi))
                known[key] = min(a, lo), max(b, hi)
    for c in sorted(dm.constraints.values(), key=lambda c: (not (v := dm.dim_views.get(c.id)) or not v.shown, c.derived)):
        if c.kind != "distance" or c.construction or len(c.stops) != 2 or c.orientation not in whole or any(
                s.target_id not in (dm.axes if s.kind == "axis" else dm.walls) for s in c.stops):
            continue
        ends = tuple(sorted(constrain._at(dm, s) for s in c.stops))
        if ends[1] - ends[0] < SAME:
            continue
        role = "derived" if c.derived else "check" if c.priority == "reference" else "decides"
        own = (view := dm.dim_views.get(c.id)) is not None and bool(view.side)  # drawn at a place of its own, like a repeat on the sheet
        same = next((d for d in out if d.orientation == c.orientation and all(abs(a - b) < SAME for a, b in zip(d.ends, ends))), None)
        if same and not own:
            if same.constraint is None:
                same.constraint, same.role = c.id, role
            same.also.append(c.id)
            continue
        around = building[c.orientation] or everything.get(c.orientation, (0.0, 0.0))
        near = [reach.get(s.target_id, around) for s in c.stops]
        span = tuple(sorted((max(lo for lo, _ in near), min(hi for _, hi in near))))
        number = int(re.sub(r"\D", "", c.id) or 0)
        spread = (0.2 + 0.6 * (number * 0.382 % 1) - 0.5) * (span[1] - span[0])  # so that they can be told apart
        line, shown = _place(dm, c.id, span, around, DimView(False, "inside", spread))
        out.append(Dimension(c.id, c.orientation, ends, span, line, shown, c.id, role=role, building=around, text=_text(dm, c.id)))
    return out


def _find(dm: DatumModel, did: str) -> Dimension:
    found = next((d for d in dimensions(dm, dm.compile_to_plan()) if did in (d.id, *d.also)), None)
    if found is None:
        raise EditError(f"there is no dimension {did}")
    return found


def _view(dm: DatumModel, did: str) -> DimView:
    dm.dim_views = {k: v for k, v in dm.dim_views.items() if k in dm.constraints or OUTER.match(k)}
    return dm.dim_views.setdefault(did, DimView())


def _outer_faces(dm: DatumModel, d: Dimension) -> list[FaceRef]:
    """The two walls between which an outer measure is taken."""
    def faces() -> Iterator[tuple[float, FaceRef]]:
        for w, *_, lo, hi in _spans(dm, d.orientation):
            if w.exterior and lo < d.span[1] and hi > d.span[0]:
                yield from ((dm.wall_face_mm(w.id, f), FaceRef("wall_face", w.id, f)) for f in ("neg", "pos"))

    out = []
    for end in d.ends:
        off, ref = min(((abs(at - end), ref) for at, ref in faces()), key=lambda f: f[0], default=(SAME, None))
        if off >= SAME:
            raise EditError("this measure does not go from outer wall to outer wall, so no wall can be moved for it")
        out.append(ref)
    return out


def _set(dm: DatumModel, did: str, value: float, fixed: str, by: str) -> str:
    c = dm.constraints.get(did)
    if c is not None and c.kind == "distance" and len({s.target_id for s in c.stops}) == 1:  # both faces of one wall: its thickness
        constrain.release(dm)
        note = apply(dm, {"op": "modify_wall", "id": c.stops[0].target_id, "thickness_mm": value}, None, by)
        constrain.constrain(dm, keep=did)
        return note
    if c is not None:
        return constrain.set_dimension(dm, did, value, fixed, by)
    d = _find(dm, did)
    cid = d.constraint
    if cid is None:
        stops, cid = _outer_faces(dm, d), dm.next_id("C")
        constrain.release(dm)
        dm.constraints[cid] = DatumConstraint(cid, "distance", d.orientation, "reference", stops, [d.mm], provenance=Provenance(by))
        constrain.constrain(dm, keep=cid)
    return constrain.set_dimension(dm, cid, value, fixed, by)


def _show(dm: DatumModel, did: str, shown: bool, by: str) -> str:
    c = dm.constraints.get(did)
    if c is not None and c.construction:
        # Construction dimensions come and go with every edit, so one that is to be drawn becomes a dimension of its own.
        if c.kind != "distance":
            raise EditError("only distances between walls can be drawn")
        did = dm.next_id("C")
        constrain.release(dm)
        dm.constraints[did] = DatumConstraint(did, "distance", c.orientation, "hard", c.stops, c.values_mm, provenance=Provenance(by))
        constrain.constrain(dm)
    did = _find(dm, did).id
    _view(dm, did).shown = shown
    return f"dimension {did} is {'shown' if shown else 'hidden'}"


def _side(d: Dimension, at: float) -> tuple[str, float]:
    low, high = d.building
    side, base = ("low", low) if at < low else ("high", high) if at > high else ("inside", (d.span[0] + d.span[1]) / 2)
    return side, at - base


def _move(dm: DatumModel, did: str, at: float) -> str:
    d = _find(dm, did)
    view = _view(dm, d.id)
    view.side, view.offset_mm = _side(d, at)
    return f"moved dimension {d.id}"


def place(dm: DatumModel, places: dict[str, tuple[float, float]]) -> None:
    """Draw dimensions where they are on the sheet. For each constraint: where its line is, and how far the number is from the middle."""
    plan, places = dm.compile_to_plan(), dict(places)
    for d in dimensions(dm, plan):
        printed = next((c for c in d.also if c in places), None)
        if OUTER.match(d.id) and printed:  # an outer measure that is printed is drawn there
            line, text = places.pop(printed)
            dm.dim_views[d.id] = DimView(True, *_side(d, line), text)
    for cid in places:
        dm.dim_views[cid] = DimView(True, "inside")  # each on its own, also those that measure the same
    for d in dimensions(dm, plan):
        if d.id in places:
            line, text = places[d.id]
            dm.dim_views[d.id] = DimView(True, *_side(d, line), text)


def _style(dm: DatumModel, marks: str | None, text_mm: float | None) -> str:
    if marks is not None:
        if marks not in DIM_MARKS:
            raise EditError(f"the ends of dimensions can be {' or '.join(DIM_MARKS)}")
        dm.dim_style.marks = marks
    if text_mm is not None:
        if not 20 <= text_mm <= 2000:
            raise EditError("the text of dimensions can be from 20 to 2000 mm high")
        dm.dim_style.text_mm = float(text_mm)
    return "changed how dimensions look"


OPS = frozenset({"set_dimension", "show_dimension", "place_dimension", "style_dimensions"})


def edit(dm: DatumModel, a: dict, by: str = "user") -> str:
    """One of OPS. Raises EditError, and then nothing has changed."""
    saved, op, did = deepcopy(dm.__dict__), a["op"], str(a.get("id"))

    def length(key: str) -> float:
        mm = parse_length_mm(a[key]) if a.get(key) is not None else None
        if mm is None:
            raise EditError(f"'{a.get(key)}' is not a length")
        return mm

    try:
        if op == "set_dimension":
            return _set(dm, did, length("value"), a.get("fixed") or "start", by)
        if op == "show_dimension":
            return _show(dm, did, bool(a.get("shown")), by)
        if op == "place_dimension":
            return _move(dm, did, float(a["at_mm"]))
        return _style(dm, a.get("marks"), length("text_mm") if a.get("text_mm") is not None else None)
    except BaseException:
        dm.__dict__.clear()
        dm.__dict__.update(saved)
        raise
