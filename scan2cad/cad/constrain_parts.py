"""Constraints on what does not lie on an axis: doors and windows, walls at an angle, and wall ends that meet nothing.

Each of them hangs on walls placed before it, so no solver is needed: the axes are solved first, then angled walls are
put in place, then loose wall ends, then openings. parts() reads the constraints from the plan as it is now, together
with a function that rebuilds these parts after walls or values have changed."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from scan2cad.cad.datum import DatumConstraint, DatumModel, FaceRef, FreeWall, Provenance, WallEnd, WallSpan
from scan2cad.cad.plan_edit import _line, _spans, visible_ends

KINDS = frozenset({"opening_at", "opening_width", "angle", "wall_at", "wall_length", "wall_thickness"})
LEVEL = 0.1  # sine of the angle below which two lines count as parallel
Values = dict[str, float]


@dataclass
class Parts:
    constraints: list[DatumConstraint] = field(default_factory=list)
    steps: list[Callable[[Values], None]] = field(default_factory=list)
    marks: list[dict] = field(default_factory=list)
    checks: list[Callable[[], None]] = field(default_factory=list)

    def values(self) -> Values:
        return {c.id: c.values_mm[0] for c in self.constraints}

    def place(self, values: Values) -> None:
        for step in self.steps:
            step(values)
        for check in self.checks:
            check()

    def add(self, cid: str, kind: str, stops: list[FaceRef], value: float, at, to=None) -> str:
        self.constraints.append(DatumConstraint(cid, kind, "a", "hard", stops, [float(value)],
                                                provenance=Provenance("construction"), construction=True))
        mark = {"kind": "angle" if kind == "angle" else "distance", "at": _pt(at), "id": cid, "role": "construction", "small": True}
        self.marks.append(mark | ({"deg": round(value, 1)} if kind == "angle" else {"to": _pt(to), "mm": round(value, 1)}))
        return cid


def _pt(p) -> tuple[float, float]:
    return float(p[0]), float(p[1])


@dataclass
class _Ref:
    """A place along a wall that others are measured from: the face of a crossing wall, or the wall's own end."""

    ref: FaceRef
    now: Callable[[], float]
    was: float


def _i(dm: DatumModel, w: WallSpan) -> int:
    return 0 if dm.axes[w.axis_id].orientation == "h" else 1


def _touching(dm: DatumModel, p, t: float, orientations: str = "vh", only: str | None = None) -> WallSpan | None:
    """The level or plumb wall that a wall end at p lies in or against; with `only`, just whether it is that wall."""
    found = [(abs(p[1 - i] - at), w.id) for o, i in (("v", 1), ("h", 0)) if o in orientations for w, at, wt, lo, hi in _spans(dm, o)
             if only in (None, w.id) and abs(p[1 - i] - at) <= (wt + t) / 2 + 1 and lo - t / 2 - 1 <= p[i] <= hi + t / 2 + 1]
    return dm.walls[min(found)[1]] if found else None


def _against(dm: DatumModel, p, t: float, only: str | None = None) -> FreeWall | None:
    """The wall at an angle that a wall end at p lies in or against."""
    for f in dm.free_walls.values():
        if only not in (None, f.id):
            continue
        a, u, length = _line(dm, f.id)
        s = min(max(float(np.dot(p - a, u)), 0.0), length)
        if np.linalg.norm(a + u * s - p) <= (f.thickness_mm + t) / 2 + 1:
            return f
    return None


def _refs(dm: DatumModel, w: WallSpan) -> tuple[list[_Ref], list[_Ref]]:
    """What to measure from along a wall: faces that look up along it, and faces that look down along it."""
    i = _i(dm, w)
    centre = dm.wall_face_mm(w.id)
    lo, hi = sorted(p[i] for p in visible_ends(dm, w.id))
    up, down = [], []
    for v, at, t, vlo, vhi in _spans(dm, "v" if i == 0 else "h"):
        if vlo - 1 <= centre <= vhi + 1 and at - t / 2 <= hi + 1 and at + t / 2 >= lo - 1:
            for side, face in ((up, "pos"), (down, "neg")):
                side.append(_Ref(FaceRef("wall_face", v.id, face), lambda v=v.id, f=face: dm.wall_face_mm(v, f), dm.wall_face_mm(v.id, face)))
    for side, pick, at in ((up, min, lo), (down, max, hi)):  # its own ends, where no wall crosses there
        name = "start" if abs(dm.wall_endpoints_mm(w.id)[0][i] - at) < abs(dm.wall_endpoints_mm(w.id)[1][i] - at) else "end"
        side.append(_Ref(FaceRef("wall_end", w.id, name), lambda pick=pick: pick(p[i] for p in visible_ends(dm, w.id)), at))
    return up, down


def _nearest(up: list[_Ref], down: list[_Ref], lo: float, hi: float, before: DatumConstraint | None = None) -> tuple[_Ref, int, float]:
    """The place nearest to something that lies from lo to hi, on which side of it that is, and how far away.
    A constraint that is there already keeps the place it is measured from."""
    options = [(max(r.was - lo, 0) * 10 + abs(lo - r.was), r.ref.kind != "wall_face", n, r, 1, lo - r.was) for n, r in enumerate(up)]
    options += [(max(hi - r.was, 0) * 10 + abs(r.was - hi), r.ref.kind != "wall_face", len(up) + n, r, -1, r.was - hi) for n, r in enumerate(down)]
    if before is not None:
        options = [x for x in options if x[3].ref == before.stops[0]] or options
    _, _, _, ref, sign, gap = min(options, key=lambda x: x[:3])
    return ref, sign, gap


def _cross(p, u, q, v) -> np.ndarray | None:
    """Where the line through p along u meets the line through q along v."""
    det = u[0] * v[1] - u[1] * v[0]
    if abs(det) < LEVEL:
        return None
    d = np.asarray(q, float) - p
    return np.asarray(p, float) + np.asarray(u) * (d[0] * v[1] - d[1] * v[0]) / det


def _unit(degrees: float) -> np.ndarray:
    return np.array([math.cos(math.radians(degrees)), math.sin(math.radians(degrees))])


# --- walls at an angle ----------------------------------------------------------------------------


def _angled(dm: DatumModel, out: Parts) -> None:
    placed: list[str] = []
    # Level and plumb walls that end on an angled wall follow it, so it can't be measured from their ends.
    follows = {w.id for w in dm.walls.values() for p in dm.wall_endpoints_mm(w.id)
               if dm.axes[w.axis_id].orientation in "vh" and _touching(dm, p, dm.wall_thickness(w.id), "vh"[_i(dm, w)]) is None
               and _against(dm, np.array(p), dm.wall_thickness(w.id)) is not None}

    def first_choice(f: FreeWall) -> tuple:
        """Walls that start on a level or plumb wall go first, then those that go on from one already placed."""
        ends = [np.array(p, float) for p in (f.a_mm, f.b_mm)]
        hosts = [h for h in (_touching(dm, p, f.thickness_mm) for p in ends) if h is not None]
        return (all(h.id in follows for h in hosts), not hosts, not any(_joint(dm, f, p, placed) for p in ends), f.id)

    left = list(dm.free_walls.values())
    while left:
        f = min(left, key=first_choice)
        left.remove(f)
        _one_angled(dm, out, f, placed, follows)
        placed.append(f.id)


def _joint(dm: DatumModel, f: FreeWall, p, placed: list[str]) -> tuple[FreeWall, str] | None:
    """The end of an angled wall already placed that meets this one at p."""
    for g in (dm.free_walls[k] for k in placed):
        for name in ("a_mm", "b_mm"):
            if math.dist(getattr(g, name), p) <= (f.thickness_mm + g.thickness_mm) / 2 + 1:
                return g, name
    return None


def _one_angled(dm: DatumModel, out: Parts, f: FreeWall, placed: list[str], follows: set[str]) -> None:
    t = f.thickness_mm
    names = ["a_mm", "b_mm"]

    def solid(name: str) -> int:
        """How good this end is to place the wall from."""
        host = _touching(dm, getattr(f, name), t)
        return 0 if host is not None and host.id not in follows else 1 if _joint(dm, f, getattr(f, name), placed) else 2 if host is not None else 3
    names.sort(key=solid)
    one, two = names
    p, q = (np.array(getattr(f, n), float) for n in names)
    label = {"a_mm": "start", "b_mm": "end"}
    here = FaceRef("wall_end", f.id, label[one])
    thick = out.add(f"K_{f.id}_t", "wall_thickness", [FaceRef("wall_face", f.id)], t, (p + q) / 2, (p + q) / 2)
    out.marks.pop()  # a thickness has no place in the drawing

    def set_thickness(v: Values) -> None:
        f.thickness_mm = v[thick]
    out.steps.append(set_thickness)

    # where it starts
    host, joint = _touching(dm, p, t), _joint(dm, f, p, placed)
    if host is not None and host.id not in follows:
        i, off = _i(dm, host), p[1 - _i(dm, host)] - dm.wall_face_mm(host.id)
        ref, sign, gap = _nearest(*_refs(dm, host), p[i], p[i], dm.constraints.get(f"K_{f.id}_at"))
        foot = p.copy()
        foot[i] = ref.was
        cid = out.add(f"K_{f.id}_at", "wall_at", [ref.ref, here], gap, foot, p)

        def start(v: Values) -> np.ndarray:
            at = np.empty(2)
            at[i], at[1 - i] = ref.now() + sign * v[cid], dm.wall_face_mm(host.id) + off
            return at
    elif joint is not None:
        g, end = joint
        delta = p - getattr(g, end)

        def start(v: Values) -> np.ndarray:
            return np.array(getattr(g, end)) + delta
    else:
        ties = []  # in the air, or on a wall that follows this one: measured from the nearest walls
        for i, o in ((0, "v"), (1, "h")):
            faces = [_Ref(FaceRef("wall_face", w.id, s), lambda w=w.id, s=s: dm.wall_face_mm(w, s), dm.wall_face_mm(w.id, s))
                     for w, *_ in _spans(dm, o) for s in ("neg", "pos")]
            if faces:
                before = dm.constraints.get(f"K_{f.id}_{'xy'[i]}")
                ref = min(faces, key=lambda r: (before is None or r.ref != before.stops[0], abs(r.was - p[i])))
                sign = 1 if p[i] >= ref.was else -1
                foot = p.copy()
                foot[i] = ref.was
                ties.append((i, ref, sign, out.add(f"K_{f.id}_{'xy'[i]}", "wall_at", [ref.ref, here], abs(p[i] - ref.was), foot, p)))

        def start(v: Values) -> np.ndarray:
            at = p.copy()
            for i, ref, sign, cid in ties:
                at[i] = ref.now() + sign * v[cid]
            return at

    for name, joined in ((one, joint), (two, _joint(dm, f, q, placed))):
        if joined is not None:
            _must_meet(out, f.id, joined[0].id, lambda name=name, g=joined[0].id: _joint(dm, f, getattr(f, name), [g]))

    # and where it goes
    host2, joint2 = _touching(dm, q, t), _joint(dm, f, q, placed)
    way = math.degrees(math.atan2(*(q - p)[::-1]))
    unit = _unit(way)
    if joint2 is not None and host2 is None:  # both ends are given, and so is the angle
        g2, end2 = joint2
        delta2 = q - getattr(g2, end2)

        def put(v: Values) -> None:
            setattr(f, one, _pt(start(v))), setattr(f, two, _pt(np.array(getattr(g2, end2)) + delta2))
        out.steps.append(put)
        return
    # Shown as the smaller angle to level, which is how it is drawn; the wall keeps leaning the same way.
    leans = 1 if unit[0] * unit[1] >= 0 else -1
    turned = math.degrees(math.atan2(abs(unit[1]), abs(unit[0])))
    angle = out.add(f"K_{f.id}_angle", "angle", [FaceRef("wall_face", f.id)], turned, (p + q) / 2)
    if host2 is not None and host2 is not host and abs(unit[1 - _i(dm, host2)]) >= LEVEL:
        j = _i(dm, host2)
        off2 = q[1 - j] - dm.wall_face_mm(host2.id)

        def finish(at: np.ndarray, u: np.ndarray, v: Values) -> np.ndarray:
            if abs(u[1 - j]) < LEVEL:
                raise ValueError(f"at that angle wall {f.id} would not reach wall {host2.id}")
            s = (dm.wall_face_mm(host2.id) + off2 - at[1 - j]) / u[1 - j]
            if s <= 0:
                raise ValueError(f"at that angle wall {f.id} would lead away from wall {host2.id}")
            return at + u * s
    else:
        length = out.add(f"K_{f.id}_length", "wall_length", [here, FaceRef("wall_end", f.id, label[two])], math.dist(p, q), p, q)

        def finish(at: np.ndarray, u: np.ndarray, v: Values) -> np.ndarray:
            return at + u * v[length]

    def put_angled(v: Values) -> None:
        at = start(v)
        setattr(f, one, _pt(at)), setattr(f, two, _pt(finish(at, _unit(way + leans * (v[angle] - turned)), v)))
    out.steps.append(put_angled)
    for name, wall in ((one, host), (two, host2)):
        if wall is not None:
            _must_meet(out, f.id, wall.id, lambda name=name, h=wall.id: _touching(dm, getattr(f, name), f.thickness_mm, only=h))


def _must_meet(out: Parts, wid: str, other: str, met: Callable[[], object]) -> None:
    def check() -> None:
        if met() is None:
            raise ValueError(f"wall {wid} would no longer reach wall {other}")
    out.checks.append(check)


# --- ends of level and plumb walls ----------------------------------------------------------------


def _set_end(dm: DatumModel, end: WallEnd, at: float) -> None:
    if end.axis_id is not None:
        end.offset_mm = float(at - dm.axes[end.axis_id].pos_mm)
    else:
        end.free_mm, end.offset_mm = float(at), 0.0


def _ends(dm: DatumModel, out: Parts) -> None:
    done: list[WallSpan] = []
    for w in dm.walls.values():
        if dm.axes[w.axis_id].orientation not in ("v", "h"):
            continue
        i, t = _i(dm, w), dm.wall_thickness(w.id)
        points = [np.array(p, float) for p in dm.wall_endpoints_mm(w.id)]
        held = [_touching(dm, p, t, "vh"[i]) for p in points]
        met = [None if h is not None else _against(dm, p, t) for h, p in zip(held, points)]
        for n, name in enumerate(("start", "end")):
            if met[n] is not None:
                _end_on_angled(dm, out, w, getattr(w, name), met[n], points[n], i)
        loose = [n for n in (0, 1) if held[n] is None and met[n] is None]
        for n in list(loose):
            if _end_on_end(dm, out, w, ("start", "end")[n], points[n], done, i, t):
                loose.remove(n)
        done.append(w)
        if len(loose) == 2:  # hangs in the air: the first end is measured from the nearest wall across
            _loose_from_wall(dm, out, w, 0, points, i, t)
            loose = [1]
        for n in loose:
            _loose_length(dm, out, w, n, points, held[1 - n], i, t)


def _end_on_angled(dm: DatumModel, out: Parts, w: WallSpan, end: WallEnd, f: FreeWall, p, i: int) -> None:
    along = np.eye(2)[i]

    def meet() -> float | None:
        a, u, _ = _line(dm, f.id)
        base = np.zeros(2)
        base[1 - i] = dm.wall_face_mm(w.id)
        at = _cross(base, along, a, u)
        return None if at is None else float(at[i])
    was = meet()
    if was is not None:
        def put(v: Values) -> None:
            now = meet()
            if now is not None:
                _set_end(dm, end, now + p[i] - was)
        out.steps.append(put)
        n = 0 if end is w.start else 1
        _must_meet(out, w.id, f.id, lambda: _against(dm, np.array(dm.wall_endpoints_mm(w.id)[n]), dm.wall_thickness(w.id), only=f.id))


def _end_on_end(dm: DatumModel, out: Parts, w: WallSpan, name: str, p, done: list[WallSpan], i: int, t: float) -> bool:
    """Where two walls continue each other, the end of the second follows the end of the first."""
    for v in done:
        reach = (dm.wall_thickness(v.id) + t) / 2 + 1
        for n, q in enumerate(dm.wall_endpoints_mm(v.id)):
            if _i(dm, v) == i and abs(q[i] - p[i]) <= reach and abs(q[1 - i] - p[1 - i]) <= reach:
                off = p[i] - q[i]
                out.steps.append(lambda _: _set_end(dm, getattr(w, name), dm.wall_endpoints_mm(v.id)[n][i] + off))
                return True
    return False


def _loose_from_wall(dm: DatumModel, out: Parts, w: WallSpan, n: int, points: list, i: int, t: float) -> None:
    faces = [(abs(dm.wall_face_mm(v.id, s) - points[n][i]), v.id, s) for v, *_ in _spans(dm, "v" if i == 0 else "h") for s in ("neg", "pos")]
    if not faces:
        return
    before = dm.constraints.get(f"K_{w.id}_at")
    _, vid, face = min(faces, key=lambda f: (before is None or before.stops[0] != FaceRef("wall_face", f[1], f[2]), f))
    was = dm.wall_face_mm(vid, face)
    out_way = 1 if points[n][i] >= points[1 - n][i] else -1
    seen = points[n][i] + out_way * t / 2
    sign = 1 if seen >= was else -1
    foot, tip = points[n].copy(), points[n].copy()
    foot[i], tip[i] = was, seen
    name = ("start", "end")[n]
    cid = out.add(f"K_{w.id}_at", "wall_at", [FaceRef("wall_face", vid, face), FaceRef("wall_end", w.id, name)], abs(seen - was), foot, tip)
    out.steps.append(lambda v: _set_end(dm, getattr(w, name), dm.wall_face_mm(vid, face) + sign * v[cid] - out_way * dm.wall_thickness(w.id) / 2))


def _loose_length(dm: DatumModel, out: Parts, w: WallSpan, n: int, points: list, held: WallSpan | None, i: int, t: float) -> None:
    way = 1 if points[n][i] >= points[1 - n][i] else -1
    name = ("start", "end")[n]
    if held is not None:
        face = "pos" if way > 0 else "neg"
        ref = FaceRef("wall_face", held.id, face)

        def base() -> float:
            return dm.wall_face_mm(held.id, face)
    else:
        ref = FaceRef("wall_end", w.id, ("start", "end")[1 - n])

        def base() -> float:
            return dm.wall_endpoints_mm(w.id)[1 - n][i] - way * dm.wall_thickness(w.id) / 2
    seen = points[n][i] + way * t / 2
    foot, tip = points[n].copy(), points[n].copy()
    foot[i], tip[i] = base(), seen
    cid = out.add(f"K_{w.id}_length", "wall_length", [ref, FaceRef("wall_end", w.id, name)], (seen - base()) * way, foot, tip)

    def put(v: Values) -> None:
        at = base() + way * (v[cid] - dm.wall_thickness(w.id) / 2)
        if (at - dm.wall_endpoints_mm(w.id)[1 - n][i]) * way < 1:
            raise ValueError(f"wall {w.id} would disappear")
        _set_end(dm, getattr(w, name), at)
    out.steps.append(put)


# --- doors and windows ----------------------------------------------------------------------------


def _openings(dm: DatumModel, out: Parts) -> None:
    for o in dm.openings.values():
        wid = o.wall_id
        a, u, length = _line(dm, wid)
        centre, half = a + u * o.offset_mm, o.width_mm / 2
        if wid in dm.walls and dm.axes[dm.walls[wid].axis_id].orientation in ("v", "h"):
            i = _i(dm, dm.walls[wid])
            way = 1 if u[i] >= 0 else -1
            ref, sign, gap = _nearest(*_refs(dm, dm.walls[wid]), centre[i] - half, centre[i] + half,
                                      dm.constraints.get(f"K_{o.id}_at"))

            def along(at: float, wid=wid, i=i, way=way) -> float:
                return (at - dm.wall_endpoints_mm(wid)[0][i]) * way
            foot, edge = centre.copy(), centre.copy()
            foot[i], edge[i] = ref.was, ref.was + sign * gap
        else:
            ends = [_Ref(FaceRef("wall_end", wid, "start"), lambda: 0.0, 0.0)], [_Ref(FaceRef("wall_end", wid, "end"), lambda wid=wid: _line(dm, wid)[2], length)]
            ref, sign, gap = _nearest(*ends, o.offset_mm - half, o.offset_mm + half, dm.constraints.get(f"K_{o.id}_at"))

            def along(at: float) -> float:
                return at
            foot, edge = a + u * ref.was, a + u * (ref.was + sign * gap)
        at = out.add(f"K_{o.id}_at", "opening_at", [ref.ref, FaceRef("opening", o.id)], gap, foot, edge)
        width = out.add(f"K_{o.id}_width", "opening_width", [FaceRef("opening", o.id)], o.width_mm, centre - u * half, centre + u * half)

        def put(v: Values, o=o, ref=ref, sign=sign, along=along, at=at, width=width) -> None:
            o.width_mm = v[width]
            o.offset_mm, o.anchor_mode = float(along(ref.now() + sign * (v[at] + v[width] / 2))), "offset"
        out.steps.append(put)


def parts(dm: DatumModel) -> Parts:
    out = Parts()
    _angled(dm, out)
    _ends(dm, out)
    _openings(dm, out)
    return out
