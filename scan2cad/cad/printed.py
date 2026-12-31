"""Finds the dimensions printed on a drawing: the number, the two points it measures between, and where its line is.

A number only counts when a dimension line runs beside it and two ends on that line are as far apart as it says, so
misread digits and other numbers are left out. Ends are a slanted tick, or a line across: an extension line or a wall face.
After the numbers that are read on the whole drawing, the ends that are left without one are looked at up close, which
finds the small ones that touch their ticks.

Everything is done for level dimensions; for the plumb ones the picture is turned.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, replace

import cv2
import numpy as np

from scan2cad.cad import ocr
from scan2cad.cad.datum import Axis, DatumConstraint, DatumModel, FaceRef, Provenance, parse_length_mm
from scan2cad.cad.plan_edit import _spans

NUMBER = re.compile(r"\d+(?:[ .]\d{3})+|\d+[.,]\d+|\d+")
FEET = re.compile(r"['\"′″]")
FAR = 1500.0  # mm; how far past the outside of the building a dimension line can be from an inner wall it measures
SMALLEST, LARGEST = 40.0, 100_000.0  # mm


@dataclass
class Printed:
    mm: float
    text: str
    orientation: str  # "v" measures along x, "h" along y, like constraints
    ends: tuple[float, float]  # px along the line, the lower one first
    line: float  # px, across
    text_at: float  # px, the middle of the number along the line
    size: float  # px, the height of the digits


@dataclass
class _Word:
    text: str
    x0: float
    x1: float
    y: float
    size: float  # of the box around the text


@dataclass
class _Line:
    y: float
    x0: float
    x1: float
    thick: float
    ticks: list[tuple[float, bool]]  # where, and whether it is slanted


def values(text: str) -> list[float]:
    """What a piece of text can say in mm. The ends of the line are sometimes read as letters around the number."""
    if FEET.search(text):
        whole = parse_length_mm(text)
        return [whole] if whole else []
    out = []
    if len(re.findall(r"\w", NUMBER.sub("", text))) > 3 or len(NUMBER.findall(text)) > 1:
        return []  # a sentence, or several numbers read as one
    for m in NUMBER.findall(text):
        v = float(re.sub(r"[ .](?=\d{3}(?:\D|$))", "", m).replace(",", "."))
        out += [v, v * 1000] if re.search(r"[.,]", m) else [v]  # 3,50 is in metres
    return [v for v in out if SMALLEST <= v <= LARGEST]


def _whole(text: str) -> list[float]:
    """The numbers in a text that are written as whole mm."""
    return [float(re.sub(r"[ .]", "", m)) for m in NUMBER.findall(text) if re.fullmatch(r"\d+(?:[ .]\d{3})*", m)]


def _read(gray: np.ndarray, least: float = 0.5) -> list[_Word]:
    out = []
    for box, text, conf in ocr._run(gray):
        (x0, y0), (x1, y1) = box.min(0), box.max(0)
        if conf >= least and x1 - x0 > 0.8 * (y1 - y0):
            out.append(_Word(text, x0, x1, (y0 + y1) / 2, y1 - y0))
    return out


def _ticks(ink: np.ndarray, y: float, x0: float, x1: float, thick: float, reach: float) -> list[tuple[float, bool]]:
    """Where something crosses the line from one side to the other: straight across, or slanted by 45 degrees."""
    near = int(np.ceil(thick / 2)) + 2
    d = np.arange(near, max(near + 3, round(reach)) + 1)
    H, W = ink.shape
    xs = np.arange(max(0, int(x0 - reach)), min(W, int(x1 + reach) + 1))
    if not len(xs) or y - d[-1] < 1 or y + d[-1] >= H - 1:
        return []
    wide = cv2.dilate(ink[int(y) - d[-1] - 1:int(y) + d[-1] + 2], np.ones((3, 3), np.uint8)) > 0
    mid = d[-1] + 1
    found: list[tuple[float, bool]] = []
    hits = {}
    for slope in (0, 1, -1):
        ok = np.ones(len(xs), bool)
        for side in (1, -1):
            at = np.clip(xs[None, :] + side * slope * d[:, None], 0, W - 1)
            ok &= wide[mid - side * d[:, None], at].mean(axis=0) >= 0.9
        hits[slope] = ok
    # The ticks of one line lean the same way. Two close together also look like one that leans the other way.
    count = {slope: np.count_nonzero(np.diff(ok.astype(int)) > 0) for slope, ok in hits.items()}
    for slanted, ok in ((True, hits[1] if count[1] >= count[-1] else hits[-1]), (False, hits[0])):
        edges = np.flatnonzero(np.diff(np.r_[False, ok, False].astype(int)))
        for a, b in zip(edges[::2], edges[1::2]):
            if b - a <= max(6.0, 3 * thick + 4):  # wider is a filled or hatched area
                at = float(xs[a] + xs[b - 1]) / 2
                if not any(abs(at - f) <= max(3.0, thick + 1) for f, _ in found):
                    found.append((at, slanted))
    return sorted(found)


def _lines(ink: np.ndarray, size: float) -> list[_Line]:
    """Straight level lines long enough to be a dimension line, with what crosses them."""
    least = max(12, round(1.2 * size))
    joined = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8))
    long = cv2.morphologyEx(joined, cv2.MORPH_OPEN, np.ones((1, least), np.uint8))
    n, _, stats, centre = cv2.connectedComponentsWithStats(long, connectivity=8)
    parts = [(centre[i][1], float(x), float(x + w), area / w) for i, (x, _, w, h, area) in enumerate(stats) if i and h <= max(6, 0.5 * size)]
    rows: list[list] = []
    for y, x0, x1, thick in sorted(parts, key=lambda p: p[1]):
        row = next((r for r in rows if abs(r[0] - y) <= 2 and x0 - r[2] <= 6 * size), None)  # a number can stand in the line
        if row:
            row[2] = max(row[2], x1)
        else:
            rows.append([y, x0, x1, thick])
    return [_Line(y, x0, x1, thick, _ticks(ink, y, x0, x1, thick, 0.2 * size)) for y, x0, x1, thick in rows]


def _matches(word: _Word, lines: list[_Line], mm_per_px: float, slack: float):
    """The places on the dimension lines beside a number that are as far apart as it says, the best first."""
    out = []
    middle, half, height = (word.x0 + word.x1) / 2, (word.x1 - word.x0) / 2, word.size
    for line in lines:
        if abs(line.y - word.y) > 1.7 * height or not line.x0 - half - height <= middle <= line.x1 + half + height:
            continue
        ticks = line.ticks
        for v in values(word.text):
            tol = max(2.5 * mm_per_px, slack * v)
            for i, (a, _) in enumerate(ticks):
                for j in range(i + 1, len(ticks)):
                    b = ticks[j][0]
                    off = abs((b - a) * mm_per_px - v)
                    if off > tol:
                        continue
                    # A number too wide for its place stands beside it, or on the other side of a neighbour.
                    beside = max(0.0, a - middle, middle - b)
                    if beside > (half + 1.5 * height if (b - a) < 2 * half + height else 0):
                        continue
                    if b - a < 8 or b - a < 1.5 * height and not (ticks[i][1] and ticks[j][1]):
                        continue  # any two lines can be this close together
                    between = sum(s for _, s in ticks[i + 1:j])
                    plain = 2 - ticks[i][1] - ticks[j][1]
                    out.append((off / tol + 0.5 * beside / height + between + 0.6 * plain + 0.3 * abs(line.y - word.y) / height,
                                v, line, i, j))
    return sorted(out, key=lambda m: m[0])


def _level(gray: np.ndarray, mm_per_px: float, slack: float) -> list[tuple[float, str, float, float, float, float, float]]:
    words = [w for w in _read(gray) if values(w.text)]
    if not words:
        return []
    size = float(np.median([w.size for w in words]))
    paper = float(np.median(gray))
    ink = (gray < paper - 0.25 * (paper - np.percentile(gray, 0.5))).astype(np.uint8) * 255  # thin lines are grey on a small picture
    lines = _lines(ink, size)
    taken: dict[tuple[int, int, int], tuple] = {}

    def take(word: _Word) -> None:
        for score, v, line, i, j in _matches(word, lines, mm_per_px, slack):
            key = id(line), i, j
            if key not in taken or taken[key][0] > score:
                taken[key] = (score, v, word, line, i, j)
            return

    for w in words:
        take(w)
    sizes = [t[2].size for t in taken.values()]
    size = float(np.median(sizes)) if sizes else size
    # Pairs of neighbouring ticks without a number.
    for line in lines:
        slanted = [(i, x) for i, (x, s) in enumerate(line.ticks) if s]
        # Without a number so far it can be anything, unless it has two ticks and stops right after them.
        if not any(k[0] == id(line) for k in taken) and (
                len(slanted) != 2 or max(slanted[0][1] - line.x0, line.x1 - slanted[1][1]) > 1.5 * size):
            continue
        for (i, a), (j, b) in zip(slanted, slanted[1:]):
            if any(k[0] == id(line) and k[1] <= i and k[2] >= j for k in taken) or not SMALLEST <= (b - a) * mm_per_px <= LARGEST:
                continue
            for word in _look(gray, line.y, a, b, size, mm_per_px, slack):
                known = (t[2] for t in taken.values() if set(values(t[2].text)) & set(values(word.text)))
                if not any(abs(w.y - word.y) < 1.5 * size and abs(w.x0 + w.x1 - word.x0 - word.x1) < 2.5 * size for w in known):
                    take(word)  # and not the number of the line next to this one
                    break
    return [(v, w.text, line.ticks[i][0], line.ticks[j][0], line.y, (w.x0 + w.x1) / 2, w.size) for _, v, w, line, i, j in taken.values()]


def _look(gray: np.ndarray, y: float, a: float, b: float, size: float, mm_per_px: float, slack: float) -> Iterator[_Word]:
    """Reads what stands between two ticks, just beside them, and in the line itself."""
    room = 3.2 * size
    places = [(max(a, (a + b) / 2 - room), min(b, (a + b) / 2 + room))]
    if b - a < room:
        places += [(a - room, a), (b, b + room), (a - room / 2, b + room / 2)]
    for x0, x1 in places:
        for y0, y1 in ((y - 1.45 * size, y - 0.1 * size), (y - 0.7 * size, y + 0.7 * size)):
            c = gray[max(0, int(y0)):int(y1) + 1, max(0, int(x0)):int(x1) + 1]
            if min(c.shape) < 8 or (c < 150).mean() < 0.01:
                continue
            k = 48 / c.shape[0]
            text, conf = ocr.read_line(cv2.resize(c, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC))
            if conf >= 0.6 and any(abs(v - (b - a) * mm_per_px) <= max(2.5 * mm_per_px, slack * v) for v in values(text)):
                half = 0.25 * size * len(re.sub(r"\D", "", text))
                at = a - 0.3 * size - half if x1 == a else b + 0.3 * size + half if x0 == b else (a + b) / 2
                yield _Word(text, at - half, at + half, (y0 + y1) / 2, size)


def find(gray: np.ndarray, mm_per_px: float, box: tuple[float, float, float, float] | None = None, slack: float = 0.006) -> list[Printed]:
    """The printed dimensions in `box` (x0, y0, x1, y1), in pixels of `gray`. `slack` is how far lengths on the drawing can be off, as a share."""
    H, W = gray.shape
    x0, y0, x1, y1 = (0, 0, W, H) if box is None else (max(0, int(box[0])), max(0, int(box[1])), min(W, int(box[2])), min(H, int(box[3])))
    part = gray[y0:y1, x0:x1]
    if min(part.shape) < 20:
        return []
    out = [Printed(v, text, "v", (a + x0, b + x0), y + y0, at + x0, 0.7 * size) for v, text, a, b, y, at, size in _level(part, mm_per_px, slack)]
    turned = cv2.rotate(part, cv2.ROTATE_90_CLOCKWISE)  # numbers that read upwards become level: (x, y) here is (y, h - 1 - x) there
    last = y0 + part.shape[0] - 1
    out += [Printed(v, text, "h", (last - b, last - a), y + x0, last - at, 0.7 * size) for v, text, a, b, y, at, size in _level(turned, mm_per_px, slack)]
    # A sheet gives its dimensions in one way. Room numbers and areas are written in another.
    kinds = ["feet" if FEET.search(p.text) else "metres" if p.mm not in _whole(p.text) else "mm" for p in out]
    return [p for p, kind in zip(out, kinds) if kind == max(set(kinds), key=kinds.count)]


# --- in the plan ----------------------------------------------------------------------------------


def _mm(dm: DatumModel, p: Printed) -> tuple[list[float], float, float]:
    """The ends, the line and the middle of the number in mm of the plan."""
    if p.orientation == "v":
        return [dm.transform.to_mm(e, 0)[0] for e in p.ends], dm.transform.to_mm(0, p.line)[1], dm.transform.to_mm(p.text_at, 0)[0]
    return [dm.transform.to_mm(0, e)[1] for e in p.ends][::-1], dm.transform.to_mm(p.line, 0)[0], dm.transform.to_mm(0, p.text_at)[1]


def _faces(spans: list, ends: list[float], line: float, mm: float, reach: float, outside: float) -> list[FaceRef | None]:
    """The wall faces a dimension measures between; None for an end that is at no wall."""
    near: list[list[tuple[float, float, FaceRef]]] = []
    for end in ends:
        found = []
        for w, centre, t, lo, hi in spans:
            aside = max(0.0, lo - line, line - hi)  # a wall that the line crosses, or else one close to it
            if not w.exterior and aside > outside + FAR:
                continue  # in line with it by chance
            far = 0.3 + min(aside / 10_000, 0.5) if aside > t else 0.0
            for face, at in (("neg", centre - t / 2), ("pos", centre + t / 2), ("center", centre)):
                if face == "center" and mm < 1000.0:
                    continue  # room sizes may be given from the middle of a wall, but not what is as small as a wall
                if abs(at - end) <= 1.5 * reach:
                    found.append((abs(at - end) / reach + 0.35 * (face == "center") + far, at, FaceRef("wall_face", w.id, face)))
        near.append(sorted(found, key=lambda f: f[0]))
    slack = min(reach + 0.01 * mm, 0.4 * mm)  # a thin wall must not be taken for the space beside it
    pairs = [(ca + cb + abs(b - a - mm) / slack - 0.2 * (ra.target_id == rb.target_id), i, j) for i, (ca, a, ra) in enumerate(near[0])
             for j, (cb, b, rb) in enumerate(near[1]) if abs(b - a - mm) <= slack
             and not (ra.target_id == rb.target_id and "center" in (ra.face, rb.face))]
    if pairs:
        _, i, j = min(pairs)
        return [near[0][i][2], near[1][j][2]]
    # At most one end is at a wall: the one that fits best.
    best = [f[0][0] if f else np.inf for f in near]
    return [near[i][0][2] if best[i] <= min(1.5, best[1 - i]) and abs(near[i][0][1] - ends[i]) <= reach else None for i in (0, 1)]


def _set_thicknesses(dm: DatumModel, printed: dict[str, float]) -> None:
    """Give walls the thickness that is printed for them, and other walls of about that thickness the same."""
    before, exact = {w: dm.wall_thickness(w) for w in dm.walls}, {}
    for wid, w in dm.walls.items():
        role = "exterior" if w.exterior else "interior"
        mm = printed.get(wid)
        if mm is None:
            near = min(set(printed[k] for k in printed if dm.walls[k].exterior == w.exterior), key=lambda v: abs(v - before[wid]), default=None)
            if near is None or abs(near - before[wid]) > max(12.0, 2 * dm.transform.mean_scale):
                continue
            mm = near
        exact.setdefault((role, mm, w.thickness_class_id), []).append(wid)
    done: dict[tuple[str, float], str] = {}
    for (role, mm, old), walls in exact.items():
        new = dm.next_id("T_ext_" if role == "exterior" else "T_int_")
        dm.thickness_classes[new] = replace(dm.thickness_classes[old], id=new)
        for wid in walls:
            dm.walls[wid].thickness_class_id = new
        dm.set_thickness(new, mm)  # the ends of these walls go with it
        dm.thickness_classes[new].measured_mm = mm
        if (role, mm) in done:
            for wid in walls:
                dm.walls[wid].thickness_class_id = done[role, mm]
            del dm.thickness_classes[new]
        else:
            done[role, mm] = new
    used = {w.thickness_class_id for w in dm.walls.values()}
    dm.thickness_classes = {k: t for k, t in dm.thickness_classes.items() if k in used}


def bind(dm: DatumModel, found: list[Printed], reach: float = 0.0) -> dict[str, tuple[float, float]]:
    """Make printed dimensions constraints of the plan, so that it gets exactly those measures. An end that is at no wall,
    such as the middle of a bolt, gets an axis of its own. `reach`: how far in mm an end may at least be from its wall face.
    Returns where each is printed, for place(): its line, and how far the number is from the middle."""
    if not found:
        return {}
    reach = max(reach, min(90.0, max(35.0, 4.5 * dm.transform.mean_scale)))
    spans = {o: list(_spans(dm, o)) for o in "vh"}
    if not spans["v"] or not spans["h"]:
        return {}
    box = {o: (min(s[1] - s[2] / 2 for s in spans[o]), max(s[1] + s[2] / 2 for s in spans[o])) for o in "vh"}
    size = max(hi - lo for lo, hi in box.values())
    todo, thick = [], {}
    for p in found:
        ends, line, text = _mm(dm, p)
        lo, hi = box["h" if p.orientation == "v" else "v"]
        outside, (a, b) = max(0.0, lo - line, line - hi), box[p.orientation]
        if outside > 0.4 * size or ends[0] < a - reach or ends[1] > b + reach:
            continue  # it belongs to another drawing on the sheet
        todo.append((p, ends, line, text, _faces(spans[p.orientation], ends, line, p.mm, reach, outside), outside))
    # Outside the building only what measures it counts, or stands in one line with that.
    chains = {(p.orientation, round(p.line / 5) + i) for p, *_, faces, _ in todo if any(faces) for i in (-1, 0, 1)}
    todo = [t for t in todo if not t[5] or (t[0].orientation, round(t[0].line / 5)) in chains]
    for p, *_, faces, _ in todo:
        if all(faces) and faces[0].target_id == faces[1].target_id:
            thick.setdefault(faces[0].target_id, []).append(p.mm)
    _set_thicknesses(dm, {wid: max(set(v), key=v.count) for wid, v in thick.items()})
    own: list[Axis] = []
    places, waiting = {}, list(todo)

    def known(p: Printed, at: float) -> Axis | None:
        near = min((x for x in own if x.orientation == p.orientation), key=lambda x: abs(x.pos_mm - at), default=None)
        return near if near and abs(near.pos_mm - at) <= min(reach, 0.4 * p.mm) else None

    while waiting:  # from the walls outwards, so that the parts of a chain share their ends
        k = next((k for k, (p, ends, _, _, faces, _) in enumerate(waiting) if any(faces) or any(known(p, e) for e in ends)), 0)
        p, ends, line, text, faces, _ = waiting.pop(k)
        for i in (0, 1) if faces[0] or not faces[1] and known(p, ends[0]) else (1, 0):
            face = faces[i]
            if face is None:
                other = faces[1 - i]
                at = _at(dm, other) + (p.mm if i else -p.mm) if other else ends[i]
                axis = known(p, at)
                if axis is None:
                    px = dm.transform.to_px(at, at)[0 if p.orientation == "v" else 1]
                    axis = Axis(dm.next_id("X" if p.orientation == "v" else "Y"), p.orientation, at, px, provenance=Provenance("printed"))
                    dm.axes[axis.id] = axis
                    own.append(axis)
                faces[i] = FaceRef("axis", axis.id)
        cid = dm.next_id("C")
        dm.constraints[cid] = DatumConstraint(cid, "distance", p.orientation, "hard", faces, [p.mm],
                                              provenance=Provenance("printed", [p.text], 0.97))
        places[cid] = line, text - sum(ends) / 2
    dm.dim_style.text_mm = float(min(2000, max(20, round(np.median([p.size for p, *_ in todo]) * dm.transform.mean_scale, -1)))) if todo else dm.dim_style.text_mm
    return places


def _at(dm: DatumModel, ref: FaceRef) -> float:
    return dm.axes[ref.target_id].pos_mm if ref.kind == "axis" else dm.wall_face_mm(ref.target_id, ref.face)


def repeats(dm: DatumModel, orientation: str, ends: list[float], mm: float, reach: float) -> bool:
    """Whether a dimension found in another way is one that is printed and known already."""
    return any(c.orientation == orientation and abs(c.values_mm[0] - mm) <= max(7.0, 0.002 * mm) and all(abs(_at(dm, s) - e) <= reach for s, e in zip(c.stops, sorted(ends)))
               for c in dm.constraints.values() if c.provenance.source == "printed")
