"""Three ways of seeing an architectural sheet, behind one interface.

Each backend answers the same question -- what is drawn here, and what is each stroke -- from
completely different evidence:

  - `CVBackend`      stroke widths and medial axes out of the raster, the existing pipeline
  - `PdfVectorBackend`  the original CAD paths, still inside the PDF, with exact stroke weights
  - `ModelBackend`   one vision call that classifies and traces the plan in a single pass

They are interchangeable by construction, so `self_improvement.backend_compare` can run all
three over the same corpus and score them with the same reference-free metrics. That is the
point of the module: the question "is a frontier model now better at this than the geometry
code" becomes a measurement rather than an argument.

None of them raises on a sheet it cannot read. An empty `ObservationSet` with a reason in
`meta` scores zero and says why; an exception would abandon the corpus run halfway.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from scan2cad.observation import (
    ObsClass,
    ObservationSet,
    ObservedSegment,
    ObservedSymbol,
    ObservedText,
    PerceptionBackend,
)
from scan2cad.models import Point2D
from scan2cad import standards



def _polyline_to_segments(points: Sequence[Tuple[float, float]]) -> List[Tuple[Point2D, Point2D]]:
    out = []
    for a, b in zip(points, points[1:]):
        out.append((Point2D(float(a[0]), float(a[1])), Point2D(float(b[0]), float(b[1]))))
    return out


# -- wall face pairing ----------------------------------------------------------------------

# The perpendicular gap between two wall faces, in the observation frame's own units. On a
# plotted PDF these are points, and a 120 mm wall spans 3.4 pt at 1:100 and 1.4 pt at 1:250 --
# so the window has to stay wide, and the scale vote below is what narrows it afterwards.
MIN_FACE_GAP = 0.8
MAX_FACE_GAP = 50.0
FACE_ORTHOGONAL_TOL_DEG = 2.0
MIN_FACE_OVERLAP_FRAC = 0.5


@dataclass
class WallPair:
    """Two faces of one wall, reduced to the centreline between them."""

    p0: Point2D
    p1: Point2D
    thickness: float
    faces: Tuple[int, int]


def _orientation_groups(
    segments: Sequence[ObservedSegment],
    orthogonal_tol_deg: float,
) -> Tuple[List[int], List[int]]:
    """Splits segment indices into near-horizontal and near-vertical."""
    horizontal: List[int] = []
    vertical: List[int] = []
    for index, segment in enumerate(segments):
        dx = abs(segment.p1.x - segment.p0.x)
        dy = abs(segment.p1.y - segment.p0.y)
        if dx < 1e-9 and dy < 1e-9:
            continue
        angle = math.degrees(math.atan2(dy, dx))
        if angle <= orthogonal_tol_deg:
            horizontal.append(index)
        elif angle >= 90.0 - orthogonal_tol_deg:
            vertical.append(index)
    return horizontal, vertical


def merge_collinear_faces(
    segments: Sequence[ObservedSegment],
    offset_tol: float = 0.3,
    gap_tol: float = 2.0,
    orthogonal_tol_deg: float = FACE_ORTHOGONAL_TOL_DEG,
) -> List[ObservedSegment]:
    """Rejoins wall faces that the path reader chopped into per-vertex pieces.

    A wall face is one polyline in the PDF, but `_polylines_from_path` emits a segment per
    vertex pair, so a six metre face arrives as dozens of fragments. Pairing those against each
    other matches fragment to fragment and yields centrelines with a median length of 83 mm --
    which then fail every length filter downstream, taking 1831 candidate walls down to 45.

    `gap_tol` stays small on purpose. Drafting fragmentation leaves gaps of a fraction of a
    point; a doorway is an order of magnitude wider and must survive as a gap, because the
    opening is real.
    """
    merged: List[ObservedSegment] = []
    horizontal, vertical = _orientation_groups(segments, orthogonal_tol_deg)

    for group, is_horizontal in ((horizontal, True), (vertical, False)):
        if is_horizontal:
            def offset(i): return (segments[i].p0.y + segments[i].p1.y) / 2.0
            def lo(i): return min(segments[i].p0.x, segments[i].p1.x)
            def hi(i): return max(segments[i].p0.x, segments[i].p1.x)
        else:
            def offset(i): return (segments[i].p0.x + segments[i].p1.x) / 2.0
            def lo(i): return min(segments[i].p0.y, segments[i].p1.y)
            def hi(i): return max(segments[i].p0.y, segments[i].p1.y)

        # Cluster into lines first, then merge along each line. Rounding the offset into buckets
        # instead splits a line whenever it straddles a bucket edge -- two pieces at 10.04 and
        # 10.06 land either side of it and never join, which left most faces fragmented and most
        # pairs 83 mm long.
        lines: List[List[int]] = []
        for index in sorted(group, key=offset):
            if lines and offset(index) - offset(lines[-1][-1]) <= offset_tol:
                lines[-1].append(index)
            else:
                lines.append([index])

        for line in lines:
            centre = sum(offset(i) for i in line) / len(line)
            run_start = run_end = None
            width = 0.0

            def flush():
                if run_start is None:
                    return
                p0, p1 = ((Point2D(run_start, centre), Point2D(run_end, centre)) if is_horizontal
                          else (Point2D(centre, run_start), Point2D(centre, run_end)))
                merged.append(ObservedSegment(p0=p0, p1=p1, width_px=width,
                                              obs_class=ObsClass.WALL, confidence=0.9))

            for index in sorted(line, key=lo):
                start, end = lo(index), hi(index)
                if run_start is None:
                    run_start, run_end, width = start, end, segments[index].width_px
                    continue
                # A negative gap means the pieces overlap, which is still one face.
                if start - run_end <= gap_tol:
                    run_end = max(run_end, end)
                    width = max(width, segments[index].width_px)
                else:
                    flush()
                    run_start, run_end, width = start, end, segments[index].width_px
            flush()

    return merged


def pair_wall_faces(
    segments: Sequence[ObservedSegment],
    min_gap: float = MIN_FACE_GAP,
    max_gap: float = MAX_FACE_GAP,
    orthogonal_tol_deg: float = FACE_ORTHOGONAL_TOL_DEG,
    min_overlap_frac: float = MIN_FACE_OVERLAP_FRAC,
) -> Tuple[List[WallPair], List[int]]:
    """Matches opposite faces of each wall and returns centrelines with measured thickness.

    A wall on an architectural drawing is two parallel lines. Treating each of them as a wall
    puts a centreline down each *face* rather than down the wall, doubles the wall count, and
    leaves thickness unknown -- which is why `thickness_conformance` could not be measured on a
    single vector sheet. This is the same correction commit 6b33a50 made for the raster path,
    applied where the geometry is exact.

    Only the nearest partner is taken. A wall has two faces, so once a face is matched it is
    consumed; without that, a run of parallel walls chains into a cascade of false pairs.

    Returns (pairs, unpaired_indices).
    """
    horizontal, vertical = _orientation_groups(segments, orthogonal_tol_deg)

    pairs: List[WallPair] = []
    consumed: set = set()

    for group, horizontal_axis in ((horizontal, True), (vertical, False)):
        if horizontal_axis:
            def offset(i): return (segments[i].p0.y + segments[i].p1.y) / 2.0
            def lo(i): return min(segments[i].p0.x, segments[i].p1.x)
            def hi(i): return max(segments[i].p0.x, segments[i].p1.x)
        else:
            def offset(i): return (segments[i].p0.x + segments[i].p1.x) / 2.0
            def lo(i): return min(segments[i].p0.y, segments[i].p1.y)
            def hi(i): return max(segments[i].p0.y, segments[i].p1.y)

        # Sorting by the cross-axis turns an O(n^2) search into a short forward scan: once the
        # gap exceeds max_gap every later segment is further still.
        ordered = sorted(group, key=offset)
        rank = {index: position for position, index in enumerate(ordered)}

        # Long faces choose first. A wall face is consumed once matched, so letting a stray
        # fragment claim a six metre face leaves the real partner unmatched and yields a
        # centreline as long as the fragment -- which is how the median came out at 83 mm.
        for i in sorted(group, key=lambda idx: -(hi(idx) - lo(idx))):
            if i in consumed:
                continue
            position = rank[i]
            base = offset(i)
            for j in ordered[position + 1:]:
                gap = offset(j) - base
                if gap < min_gap:
                    continue
                if gap > max_gap:
                    break
                if j in consumed:
                    continue
                overlap = min(hi(i), hi(j)) - max(lo(i), lo(j))
                shorter = min(hi(i) - lo(i), hi(j) - lo(j))
                if shorter <= 0 or overlap / shorter < min_overlap_frac:
                    continue

                # The centreline spans only the stretch where both faces are present.
                start, end = max(lo(i), lo(j)), min(hi(i), hi(j))
                centre = base + gap / 2.0
                if horizontal_axis:
                    p0, p1 = Point2D(start, centre), Point2D(end, centre)
                else:
                    p0, p1 = Point2D(centre, start), Point2D(centre, end)

                pairs.append(WallPair(p0=p0, p1=p1, thickness=gap, faces=(i, j)))
                consumed.update((i, j))
                break

    unpaired = [i for i in (horizontal + vertical) if i not in consumed]
    return pairs, unpaired


def vote_plot_scale(
    thicknesses_pt: Sequence[float],
    candidates: Sequence[int],
    tolerance_mm: float = 15.0,
) -> List[Tuple[int, float]]:
    """Scores each candidate plot ratio by how many wall thicknesses it makes standard.

    The drawing does not say what it is plotted at, but it does say how thick its walls are --
    in paper millimetres, exactly, because a PDF point is 1/72 inch. Only one ratio turns that
    distribution into thicknesses a Swedish wall is actually built at. This recovers the scale
    with no dimension string, no OCR and no model, which matters because not one sheet in the
    corpus carries a dimension string in its text layer.

    Ties are broken on how *closely* the thicknesses land, not just how many land. The standard
    set is dense enough that neighbouring ratios can both put every wall within tolerance --
    120 mm at 1:100 is a standard thickness, and so is the 60 mm it becomes at 1:50, which sits
    10 mm from the 70 mm partition. Counting hits alone leaves that decided by sort order.

    Returns (ratio, score) sorted best first.
    """
    from scan2cad import pdf_vector

    scored: List[Tuple[int, float, float]] = []
    for ratio in candidates:
        millimetres = [g * pdf_vector.PT_TO_MM * ratio for g in thicknesses_pt]
        if not millimetres:
            continue
        snaps = [standards.snap_to_set(v, standards.WALL_THICKNESS_MM, tolerance_mm)
                 for v in millimetres]
        hits = [s for s in snaps if s.matched]
        fit = sum(s.residual for s in hits) / len(hits) if hits else float("inf")
        scored.append((ratio, len(hits) / len(millimetres), fit))

    scored.sort(key=lambda item: (-item[1], item[2]))
    return [(ratio, score) for ratio, score, _ in scored]


# -- 1. computer vision --------------------------------------------------------------------


class CVBackend(PerceptionBackend):
    """The existing pipeline's perception, stopped before it assembles anything.

    Deliberately shallower than `FloorPlanReconstructor`: it runs preprocessing, the wall-mask
    solidification and the SDF medial axis, and then hands over raw centreline segments with
    their measured thickness. Manhattan regularisation, junction snapping and room extraction
    are *not* here -- they are assembly, shared with every other backend, and leaving them in
    would make this backend look better than its seeing warrants.
    """

    name = "cv"

    def __init__(self, deskew: bool = True, use_ai_regions: bool = False):
        self.deskew = deskew
        self.use_ai_regions = use_ai_regions

    def observe(self, path: str) -> ObservationSet:
        from scan2cad.detection import FeatureDetector
        from scan2cad.preprocess import ImagePreprocessor
        from scan2cad.scale_dimension import ScaleAndDimensionAnalyzer
        from scan2cad.sdf_vectorizer import SDFField, SDFVectorizer

        try:
            preprocessor = ImagePreprocessor(deskew=self.deskew)
            prep = preprocessor.process(preprocessor.load_image(path))
        except Exception as exc:
            return ObservationSet(width=0, height=0, source=self.name,
                                  meta={"error": f"preprocessing failed: {exc}"})

        height, width = prep["height"], prep["width"]
        detector = FeatureDetector()

        interior_px, _ = detector.estimate_wall_thickness(prep["geometry_mask"])
        wall_solid = detector.extract_wall_mask(prep["geometry_mask"], interior_px)
        if wall_solid is None or not wall_solid.any():
            wall_solid = prep["geometry_mask"]

        field = SDFField()
        _, raw_segments, thickness_map = field.extract_medial_axis_ridges(
            field.compute_distance_transform(wall_solid), wall_solid
        )

        # Split the two pen weights the drawing itself uses. Falling back to the measured wall
        # thickness matters: on sheets that are mostly annotation the Otsu split declines, and
        # without a threshold every furniture outline becomes a wall.
        widths = [thickness_map.get(i, 0.0) for i in range(len(raw_segments))]
        lengths = [s.length for s in raw_segments]
        threshold = SDFVectorizer._line_weight_threshold(widths, lengths)
        threshold_source = "otsu"
        if threshold is None:
            threshold = 0.6 * interior_px if interior_px > 1.0 else 0.0
            threshold_source = "wall_thickness_estimate"

        segments: List[ObservedSegment] = []
        for index, segment in enumerate(raw_segments):
            width_px = float(thickness_map.get(index, 0.0))
            segments.append(
                ObservedSegment(
                    p0=segment.start,
                    p1=segment.end,
                    width_px=width_px,
                    obs_class=ObsClass.WALL if width_px >= threshold else ObsClass.UNKNOWN,
                    confidence=0.7,
                    # The medial axis of a solidified wall band measures face to face, so here
                    # the stroke width really is the wall thickness. That is not true of a
                    # backend reading pen weights -- see `ObservedSegment`.
                    thickness_px=width_px,
                )
            )

        # Thin strokes carry the dimension lines and witness lines; `text_mask` is exactly the
        # half of the binarisation that preprocessing already separated out for this purpose.
        for line in detector.detect_line_segments(prep["text_mask"]):
            segments.append(
                ObservedSegment(p0=line.start, p1=line.end, width_px=1.0,
                                obs_class=ObsClass.DIMENSION_LINE, confidence=0.4)
            )

        texts = self._read_text(prep["gray"], ScaleAndDimensionAnalyzer())

        observation = ObservationSet(
            width=width,
            height=height,
            segments=segments,
            texts=texts,
            source=self.name,
            meta={
                "interior_thickness_px": round(float(interior_px), 2),
                "line_weight_threshold_px": round(float(threshold), 2),
                "line_weight_threshold_source": threshold_source,
                "skew_angle": prep.get("skew_angle"),
            },
        )
        if self.use_ai_regions:
            self._add_regions(observation, prep["original_bgr"])
        return observation

    @staticmethod
    def _read_text(gray, analyzer) -> List[ObservedText]:
        """OCR, with each string parsed to millimetres where it is a dimension."""
        texts: List[ObservedText] = []
        try:
            results = analyzer.run_ocr(gray)
        except Exception:
            return texts

        for item in results:
            content = str(item.get("text", "")).strip()
            if not content:
                continue
            centre = item.get("center") or (0.0, 0.0)
            box = item.get("box") or (0, 0, 0, 0)
            parsed = analyzer.parse_dimension_string(content)
            value_mm = None
            if parsed:
                value, unit = parsed
                value_mm = float(value) * {"m": 1000.0, "mm": 1.0, "cm": 10.0,
                                           "ft": 304.8, "in": 25.4}.get(unit.value, 1000.0)
            texts.append(
                ObservedText(
                    text=content,
                    position=Point2D(float(centre[0]), float(centre[1])),
                    height_px=float(box[3]) if len(box) >= 4 else 0.0,
                    value_mm=value_mm,
                    confidence=float(item.get("confidence", 0.5) or 0.5),
                )
            )
        return texts

    @staticmethod
    def _add_regions(observation: ObservationSet, image_bgr) -> None:
        """Attaches cached AI region proposals, when a provider is configured."""
        try:
            from scan2cad.ai_roi import AIRegionProposer

            proposals = AIRegionProposer().propose(image_bgr)
        except Exception:
            return
        if proposals.plan_region:
            observation.plan_region = proposals.plan_region
        observation.excluded_regions = [tuple(e["box"]) for e in proposals.excluded_regions
                                        if len(e.get("box", [])) == 4]
        observation.symbols.extend(
            ObservedSymbol(kind=s["type"], box=tuple(s["box"]), confidence=0.6)
            for s in proposals.symbols if len(s.get("box", [])) == 4
        )
        observation.meta["region_source"] = proposals.source


# -- 2. vector PDF -------------------------------------------------------------------------


class PdfVectorBackend(PerceptionBackend):
    """Reads the CAD geometry still present inside a plotted PDF.

    Nothing is reconstructed here, because nothing was lost: the paths are the ones the CAD
    program wrote, the stroke weights are the pen weights the draughtsman assigned, and the
    text is characters rather than a picture of characters. Where this backend applies it
    should win outright, and the comparison exists to confirm that rather than assume it.

    The observation frame is PDF points with a top-left origin, which is what PyMuPDF reports.
    That makes `mm_per_pixel` exact: a point is 1/72 inch, so paper millimetres are known, and
    the plot ratio from the title block turns them into real millimetres.
    """

    name = "pdf_vector"

    def __init__(
        self,
        plot_scale: Optional[int] = None,
        use_vision_for_scale: bool = False,
        emit_wall_pairs: bool = False,
    ):
        self.plot_scale = plot_scale
        self.use_vision_for_scale = use_vision_for_scale
        # Face pairing is always run, because the thickness distribution is what recovers the
        # plot scale. This only decides whether the *walls* handed downstream are the paired
        # centrelines or the faces themselves, and the corpus settles it: faces score 41.9 with
        # junction closure 0.57, paired centrelines 20.3 with 0.12. Pairing is right in
        # principle -- a centreline down the wall, with its real thickness -- but this
        # implementation matches too many short fragments, so each centreline spans only the
        # overlap between two faces and the corners never meet. Off until it earns its place.
        self.emit_wall_pairs = emit_wall_pairs

    def accepts(self, path: str) -> bool:
        return path.lower().endswith(".pdf")

    def observe(self, path: str) -> ObservationSet:
        from scan2cad import pdf_vector

        if not self.accepts(path):
            return ObservationSet(width=0, height=0, source=self.name,
                                  meta={"error": "not a PDF"})
        try:
            pymupdf = pdf_vector._require_pymupdf()
            profile = pdf_vector.classify_pdf(path)
        except Exception as exc:
            return ObservationSet(width=0, height=0, source=self.name,
                                  meta={"error": f"could not open: {exc}"})

        if not profile.is_vector:
            return ObservationSet(
                width=int(profile.width_pt), height=int(profile.height_pt), source=self.name,
                meta={"error": "raster scan, not vector geometry", "profile": profile.describe()},
            )

        plot_scale = self.plot_scale or profile.plot_scale
        scale_source = "title_block" if plot_scale else None
        if plot_scale is None and self.use_vision_for_scale:
            plot_scale = pdf_vector.read_plot_scale_via_vision(path)
            scale_source = "vision" if plot_scale else None

        segments: List[ObservedSegment] = []
        texts: List[ObservedText] = []

        with pymupdf.open(path) as document:
            page = document[0]
            width, height = float(page.rect.width), float(page.rect.height)

            raw: List[Tuple[Point2D, Point2D, float]] = []
            for drawing in page.get_drawings():
                stroke_width = float(drawing.get("width") or 0.0)
                for polyline in pdf_vector._polylines_from_path(drawing):
                    for p0, p1 in _polyline_to_segments(polyline):
                        raw.append((p0, p1, stroke_width))

            threshold, source = self._weight_threshold(raw)
            faces: List[ObservedSegment] = []
            for p0, p1, stroke_width in raw:
                entry = ObservedSegment(p0=p0, p1=p1, width_px=max(stroke_width, 0.1),
                                        obs_class=ObsClass.WALL, confidence=0.9)
                if stroke_width >= threshold:
                    faces.append(entry)
                else:
                    entry.obs_class = ObsClass.DIMENSION_LINE
                    segments.append(entry)

            texts = self._read_text(page, None)

        # Rejoin each face before pairing: the path reader emits a segment per polyline vertex,
        # so a six metre wall face arrives as dozens of pieces.
        faces = merge_collinear_faces(faces)

        # Collapse each pair of wall faces into the centreline between them. Emitting the faces
        # themselves would put a wall down each side of every wall and leave thickness unknown.
        pairs, unpaired = pair_wall_faces(faces)

        if self.emit_wall_pairs:
            for pair in pairs:
                segments.append(
                    ObservedSegment(p0=pair.p0, p1=pair.p1,
                                    width_px=faces[pair.faces[0]].width_px,
                                    obs_class=ObsClass.WALL, confidence=0.9,
                                    thickness_px=pair.thickness)
                )
            for index in unpaired:
                # A heavy stroke with no opposite face is more often a detail line, a section
                # cut or a symbol outline than a wall. Left UNKNOWN rather than promoted: a
                # wrongly promoted stroke becomes a wall nothing downstream can remove.
                leftover = faces[index]
                leftover.obs_class = ObsClass.UNKNOWN
                segments.append(leftover)
        else:
            # Faces as walls: thickness stays unknown, so the thickness metric declines and
            # exterior/interior cannot be told apart -- but the geometry is the long runs the
            # draughtsman drew rather than the short overlaps between them.
            segments.extend(faces)

        if plot_scale is None:
            plot_scale, vote_detail = self._vote_plot_scale(pairs)
            scale_source = "wall thickness vote" if plot_scale else None
        else:
            vote_detail = {}

        mm_px = pdf_vector.PT_TO_MM * plot_scale if plot_scale else None

        return ObservationSet(
            width=int(round(width)),
            height=int(round(height)),
            segments=segments,
            texts=texts,
            mm_per_pixel=mm_px,
            # PDF path coordinates are the numbers the CAD program wrote, not pixel centres.
            exact_coordinates=True,
            source=self.name,
            meta={
                "profile": profile.describe(),
                "plot_scale": plot_scale,
                "plot_scale_source": scale_source,
                "scale_known": mm_px is not None,
                "pen_weight_threshold_pt": round(float(threshold), 4),
                "pen_weight_threshold_source": source,
                "wall_faces": len(faces),
                "wall_pairs": len(pairs),
                "unpaired_heavy_strokes": len(unpaired),
                "wall_thickness_measured": bool(pairs) and self.emit_wall_pairs,
                "emit_wall_pairs": self.emit_wall_pairs,
                **vote_detail,
            },
        )

    # A building's longest wall run. Below this the ratio is too fine and the "building" is a
    # detail; above it, too coarse. Both bounds are generous -- the point is to reject a ratio
    # that is out by a factor of two or more, not to second-guess a plausible one.
    MIN_PLAN_SPAN_M = 3.0
    MAX_PLAN_SPAN_M = 120.0
    MIN_VOTE_SCORE = 0.45
    MIN_VOTE_PAIRS = 20

    @classmethod
    def _vote_plot_scale(cls, pairs: Sequence["WallPair"]) -> Tuple[Optional[int], Dict[str, Any]]:
        """Recovers the plot ratio from the wall thickness distribution, sanity-checked by size.

        Two independent signals, and they have to agree. The vote asks which ratio makes the
        measured wall thicknesses land on thicknesses a Swedish wall is built at. The span check
        asks whether the resulting building is a plausible size. A ratio that wins the vote but
        implies a four metre house is rejected in favour of the next candidate that passes both.

        This exists because the text-layer route does not: no sheet in the corpus carries a
        single dimension string, so there is nothing to read a scale from. The walls themselves
        turn out to be the reference.
        """
        from scan2cad import pdf_vector

        if len(pairs) < cls.MIN_VOTE_PAIRS:
            return None, {"plot_scale_vote": f"only {len(pairs)} wall pairs"}

        thicknesses = [p.thickness for p in pairs]
        ranked = vote_plot_scale(thicknesses, standards.PLOT_SCALES)

        xs = [v for p in pairs for v in (p.p0.x, p.p1.x)]
        ys = [v for p in pairs for v in (p.p0.y, p.p1.y)]
        span_pt = max(max(xs) - min(xs), max(ys) - min(ys))

        rejected: List[str] = []
        for ratio, score in ranked:
            if score < cls.MIN_VOTE_SCORE:
                rejected.append(f"1:{ratio} score {score:.2f} below floor")
                continue
            span_m = span_pt * pdf_vector.PT_TO_MM * ratio / 1000.0
            if not (cls.MIN_PLAN_SPAN_M <= span_m <= cls.MAX_PLAN_SPAN_M):
                rejected.append(f"1:{ratio} implies a {span_m:.1f} m plan")
                continue
            return ratio, {
                "plot_scale_vote": f"1:{ratio} at {score:.2f}",
                "plot_scale_runner_up": (f"1:{ranked[1][0]} at {ranked[1][1]:.2f}"
                                         if len(ranked) > 1 else None),
                "plot_scale_rejected": rejected or None,
                "plan_span_m": round(span_m, 1),
            }

        return None, {"plot_scale_vote": "no candidate passed", "plot_scale_rejected": rejected}

    @staticmethod
    def _infer_plot_scale(
        segments: Sequence[ObservedSegment],
        texts: Sequence[ObservedText],
    ) -> Optional[int]:
        """Recovers the plot ratio from a dimension string when the title block cannot supply it.

        A PDF page is in points, so paper millimetres are exact and the ratio is the only
        unknown. A dimension reading 3000 mm drawn across 60 mm of paper is a 1:50 sheet -- and
        because a sheet is only ever issued at one of a handful of ratios, the estimate can be
        snapped to that set instead of trusted to three decimal places.

        Guessing is worse than declining here: a wrong ratio scales the whole drawing while
        leaving it looking entirely reasonable. So the estimate must land within 10% of a
        standard ratio, or this returns None and the scale stays unknown.

        Ten percent rather than fifteen because the ratios are not far apart: 20 and 25 differ by
        only 25%, so a 15% band around each nearly closes the gap between them and an estimate
        landing anywhere in between gets claimed by one of them. The median of several dimension
        pairings lands within a few percent when the pairings are right, so 10% costs nothing
        real and leaves a genuine reject band.
        """
        from scan2cad.observation import _host_segment
        from scan2cad import pdf_vector, standards

        thin = [s for s in segments if s.obs_class == ObsClass.DIMENSION_LINE]
        ratios: List[float] = []
        for text in texts:
            if not text.value_mm or text.value_mm <= 0:
                continue
            host = _host_segment(text.position, thin)
            if host is None:
                continue
            paper_mm = host.length_px * pdf_vector.PT_TO_MM
            if paper_mm > 1.0:
                ratios.append(float(text.value_mm) / paper_mm)

        if len(ratios) < 2:
            return None

        ratios.sort()
        estimate = ratios[len(ratios) // 2]
        nearest = min(standards.PLOT_SCALES, key=lambda r: abs(r - estimate))
        if abs(nearest - estimate) / nearest > 0.10:
            return None
        return int(nearest)

    @staticmethod
    def _weight_threshold(raw: Sequence[Tuple[Point2D, Point2D, float]]) -> Tuple[float, str]:
        """Where wall weight starts, measured from the sheet's own pen weights.

        A plotted CAD sheet uses a small set of discrete pen weights, so this is a far cleaner
        split than the raster equivalent -- no binarisation, no stroke bleed, just the numbers
        the draughtsman assigned.
        """
        from scan2cad.sdf_vectorizer import SDFVectorizer

        widths = [w for _, _, w in raw if w > 0]
        lengths = [p0.distance_to(p1) for p0, p1, w in raw if w > 0]
        if not widths:
            return 0.0, "no stroke widths recorded"

        threshold = SDFVectorizer._line_weight_threshold(widths, lengths)
        if threshold is not None:
            return threshold, "otsu"

        # One pen weight across the sheet: no split exists, so treat everything as wall
        # candidates rather than silently discarding the drawing.
        return 0.0, "single pen weight"

    @staticmethod
    def _read_text(page, mm_px: Optional[float]) -> List[ObservedText]:
        from scan2cad.scale_dimension import ScaleAndDimensionAnalyzer

        analyzer = ScaleAndDimensionAnalyzer()
        texts: List[ObservedText] = []
        for block in page.get_text("dict").get("blocks", []):
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    content = str(span.get("text", "")).strip()
                    if not content:
                        continue
                    bbox = span.get("bbox", (0, 0, 0, 0))
                    parsed = analyzer.parse_dimension_string(content)
                    value_mm = None
                    if parsed:
                        value, unit = parsed
                        value_mm = float(value) * {"m": 1000.0, "mm": 1.0, "cm": 10.0,
                                                   "ft": 304.8, "in": 25.4}.get(unit.value, 1000.0)
                    texts.append(
                        ObservedText(
                            text=content,
                            position=Point2D((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0),
                            height_px=float(span.get("size", 0.0) or 0.0),
                            value_mm=value_mm,
                            # Characters from the file, not a guess at characters.
                            confidence=1.0,
                        )
                    )
        return texts


# -- 3. vision model -----------------------------------------------------------------------

# Newest first, falling through on exception, matching the convention at every other AI call
# site in this repository.
OPENAI_MODELS = ("gpt-6-astra", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-4o")
GEMINI_MODELS = ("gemini-3.7-flash", "gemini-3.1-pro-preview", "gemini-2.5-pro")

# Bumping this invalidates every cached response, which is the only way to compare a new prompt
# against an old one without silently mixing the two in one corpus run.
PROMPT_VERSION = "v1"

MODEL_PROMPT = """You are reading a Swedish architectural floor plan sheet.

Return STRICT JSON only, no prose. All coordinates are normalized to [0,1] as [x, y] with the
ORIGIN AT THE TOP-LEFT of the image.

{
  "building_width_mm": <integer or null>,
  "plot_scale": <integer denominator such as 50 or 100, or null>,
  "walls": [{"a": [x, y], "b": [x, y], "thickness_mm": <integer>}],
  "dimension_lines": [{"a": [x, y], "b": [x, y], "value_mm": <integer or null>,
                       "text": "<the string as printed>"}],
  "symbols": [{"type": "door"|"window"|"stair"|"fixture", "box": [x0, y0, x1, y1]}],
  "rooms": [{"name": "<as lettered, e.g. SOV, KOK, WC, VARDAGSRUM>", "at": [x, y]}]
}

Rules:
- "walls" are CENTRELINES of building walls, one straight segment each. Walls are drawn as a
  pair of heavy parallel lines; give the line running down the MIDDLE of that pair, not either
  face. Split every wall at each junction so segments meet end to end.
- Do NOT return furniture, fixtures, hatching, dimension lines, leader lines, text, the title
  block, the sheet border, or anything in a legend or schedule as a wall.
- thickness_mm is the real built thickness: roughly 70-170 for interior partitions and 200-330
  for exterior walls.
- "building_width_mm" is the overall external width of the building in millimetres, from the
  dimension strings if they are legible.
- Report a dimension line only where a measurement is actually printed on the sheet, and give
  its two endpoints, not the text's position.
- Prefer omitting an item you are unsure of over inventing one."""


class ModelBackend(PerceptionBackend):
    """One vision call that classifies and traces the sheet in a single pass.

    This is the hypothesis under test. The rest of this repository is built on the finding that
    models are poor at pixel-accurate coordinates and good at saying what things are -- which is
    why `ai_roi` returns attention and the dead `ai_precision_reconstructor` returned geometry.
    A model good enough to invalidate that finding would show up here as a higher score than
    `CVBackend` on the same sheets, and nowhere else.

    Responses are cached on disk by image hash and prompt version, so a corpus run costs one
    call per sheet once, and repeated runs stay both reproducible and free.
    """

    name = "model"

    def __init__(
        self,
        cache_dir: Optional[str] = None,
        render_dpi: int = 150,
        max_dim: int = 2000,
        models_openai: Sequence[str] = OPENAI_MODELS,
        models_gemini: Sequence[str] = GEMINI_MODELS,
    ):
        self.cache_dir = cache_dir or os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", ".perception_cache")
        )
        self.render_dpi = render_dpi
        self.max_dim = max_dim
        self.models_openai = tuple(models_openai)
        self.models_gemini = tuple(models_gemini)
        self.gemini_api_key = os.environ.get("GEMINI_API_KEY")
        self.openai_api_key = os.environ.get("OPENAI_API_KEY")
        self.last_model: Optional[str] = None

    def is_available(self) -> bool:
        return bool(self.gemini_api_key or self.openai_api_key)

    def observe(self, path: str) -> ObservationSet:
        import cv2

        from scan2cad.preprocess import ImagePreprocessor

        try:
            image = ImagePreprocessor(deskew=False).load_image(path)
        except Exception as exc:
            return ObservationSet(width=0, height=0, source=self.name,
                                  meta={"error": f"could not load: {exc}"})

        height, width = image.shape[:2]
        if max(height, width) > self.max_dim:
            factor = self.max_dim / max(height, width)
            image = cv2.resize(image, (int(width * factor), int(height * factor)),
                               interpolation=cv2.INTER_AREA)
            height, width = image.shape[:2]

        key = self._cache_key(image)
        payload = self._load_cached(key)
        cached = payload is not None

        if payload is None:
            if not self.is_available():
                return ObservationSet(width=width, height=height, source=self.name,
                                      meta={"error": "no GEMINI_API_KEY or OPENAI_API_KEY"})
            raw = self._call(image)
            if not raw:
                return ObservationSet(width=width, height=height, source=self.name,
                                      meta={"error": "no usable response from any provider"})
            payload = self._parse(raw)
            if payload is None:
                return ObservationSet(width=width, height=height, source=self.name,
                                      meta={"error": "response was not JSON"})
            payload["_model"] = self.last_model
            self._store(key, payload)

        return self._to_observations(payload, width, height, cached)

    # -- caching ---------------------------------------------------------------

    def _cache_key(self, image) -> str:
        digest = hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()[:32]
        return f"{PROMPT_VERSION}_{digest}"

    def _cache_path(self, key: str) -> str:
        return os.path.join(self.cache_dir, f"{key}.json")

    def _load_cached(self, key: str) -> Optional[Dict[str, Any]]:
        path = self._cache_path(key)
        if not os.path.exists(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as handle:
                return json.load(handle)
        except Exception:
            return None

    def _store(self, key: str, payload: Dict[str, Any]) -> None:
        try:
            os.makedirs(self.cache_dir, exist_ok=True)
            with open(self._cache_path(key), "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
        except OSError:
            pass    # an unwritable cache is not a reason to fail a conversion

    # -- providers -------------------------------------------------------------

    def _encode(self, image) -> bytes:
        import cv2

        ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            raise RuntimeError("could not encode image")
        return buffer.tobytes()

    def _call(self, image) -> Optional[str]:
        image_bytes = self._encode(image)
        for attempt in (self._call_openai, self._call_gemini):
            try:
                text = attempt(image_bytes)
                if text:
                    return text
            except Exception as exc:
                print(f"[ModelBackend] {attempt.__name__} notice: {exc}")
        return None

    def _call_openai(self, image_bytes: bytes) -> Optional[str]:
        if not self.openai_api_key:
            return None
        from openai import OpenAI

        client = OpenAI(api_key=self.openai_api_key)
        encoded = base64.b64encode(image_bytes).decode()
        for model_name in self.models_openai:
            try:
                response = client.chat.completions.create(
                    model=model_name,
                    messages=[{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": MODEL_PROMPT},
                            {"type": "image_url",
                             "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}},
                        ],
                    }],
                )
                text = response.choices[0].message.content
                if text:
                    self.last_model = model_name
                    return text
            except Exception:
                continue
        return None

    def _call_gemini(self, image_bytes: bytes) -> Optional[str]:
        if not self.gemini_api_key:
            return None
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.gemini_api_key)
        for model_name in self.models_gemini:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[
                        types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                        MODEL_PROMPT,
                    ],
                )
                if response and response.text:
                    self.last_model = model_name
                    return response.text
            except Exception:
                continue
        return None

    # -- parsing ---------------------------------------------------------------

    @staticmethod
    def _parse(text: str) -> Optional[Dict[str, Any]]:
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None

    @staticmethod
    def _point(raw: Any, width: int, height: int) -> Optional[Point2D]:
        """Normalized [x, y] to observation pixels, tolerating percent or pixel answers."""
        if not isinstance(raw, (list, tuple)) or len(raw) != 2:
            return None
        try:
            x, y = float(raw[0]), float(raw[1])
        except (TypeError, ValueError):
            return None
        if not (np.isfinite(x) and np.isfinite(y)):
            return None
        if max(abs(x), abs(y)) > 1.5:
            divisor = 100.0 if max(abs(x), abs(y)) <= 100.0 else max(width, height)
            x, y = x / divisor, y / divisor
        return Point2D(min(1.0, max(0.0, x)) * width, min(1.0, max(0.0, y)) * height)

    def _to_observations(
        self,
        payload: Dict[str, Any],
        width: int,
        height: int,
        cached: bool,
    ) -> ObservationSet:
        segments: List[ObservedSegment] = []
        texts: List[ObservedText] = []
        symbols: List[ObservedSymbol] = []

        building_width_mm = payload.get("building_width_mm")
        mm_px: Optional[float] = None

        walls = payload.get("walls") or []
        for item in walls:
            if not isinstance(item, dict):
                continue
            p0 = self._point(item.get("a"), width, height)
            p1 = self._point(item.get("b"), width, height)
            if p0 is None or p1 is None or p0.distance_to(p1) < 1.0:
                continue
            segments.append(
                ObservedSegment(
                    p0=p0, p1=p1,
                    # Width is filled in after the scale is known; the model reports it in real
                    # millimetres, which is the only figure it can honestly give.
                    width_px=0.0,
                    obs_class=ObsClass.WALL,
                    confidence=0.6,
                    meta={"thickness_mm": item.get("thickness_mm")},
                )
            )

        # Scale from the model's own reading of the building width, measured across the walls it
        # actually returned. Reported separately from the geometry so a wrong scale is visible.
        if building_width_mm and segments:
            xs = [p.x for s in segments for p in (s.p0, s.p1)]
            span_px = max(xs) - min(xs)
            if span_px > 1.0:
                try:
                    mm_px = float(building_width_mm) / span_px
                except (TypeError, ValueError):
                    mm_px = None

        for segment in segments:
            thickness_mm = segment.meta.get("thickness_mm")
            if mm_px and thickness_mm:
                try:
                    segment.width_px = float(thickness_mm) / mm_px
                    # The model reports a built thickness, not a pen weight, so this one is a
                    # genuine thickness measurement -- as good as the model's reading of it.
                    segment.thickness_px = segment.width_px
                except (TypeError, ValueError, ZeroDivisionError):
                    segment.width_px = 0.0

        for item in payload.get("dimension_lines") or []:
            if not isinstance(item, dict):
                continue
            p0 = self._point(item.get("a"), width, height)
            p1 = self._point(item.get("b"), width, height)
            if p0 is None or p1 is None:
                continue
            segments.append(
                ObservedSegment(p0=p0, p1=p1, width_px=1.0,
                                obs_class=ObsClass.DIMENSION_LINE, confidence=0.6)
            )
            value_mm = item.get("value_mm")
            if value_mm:
                midpoint = Point2D((p0.x + p1.x) / 2.0, (p0.y + p1.y) / 2.0)
                texts.append(
                    ObservedText(
                        text=str(item.get("text") or value_mm),
                        position=midpoint,
                        value_mm=float(value_mm),
                        confidence=0.6,
                    )
                )

        for item in payload.get("symbols") or []:
            if not isinstance(item, dict):
                continue
            box = item.get("box")
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                continue
            corner0 = self._point([box[0], box[1]], width, height)
            corner1 = self._point([box[2], box[3]], width, height)
            if corner0 is None or corner1 is None:
                continue
            symbols.append(
                ObservedSymbol(
                    kind=str(item.get("type", "unknown")),
                    box=(corner0.x, corner0.y, corner1.x, corner1.y),
                    confidence=0.6,
                )
            )

        for item in payload.get("rooms") or []:
            if not isinstance(item, dict):
                continue
            position = self._point(item.get("at"), width, height)
            if position is None:
                continue
            texts.append(
                ObservedText(text=str(item.get("name", "")), position=position,
                             obs_class=ObsClass.TEXT, confidence=0.6,
                             meta={"kind": "room_name"})
            )

        return ObservationSet(
            width=width,
            height=height,
            segments=segments,
            texts=texts,
            symbols=symbols,
            mm_per_pixel=mm_px,
            source=self.name,
            meta={
                "model": payload.get("_model"),
                "cached": cached,
                "building_width_mm": building_width_mm,
                "plot_scale": payload.get("plot_scale"),
                "walls_returned": len(walls),
                "scale_known": mm_px is not None,
            },
        )


BACKENDS = {
    CVBackend.name: CVBackend,
    PdfVectorBackend.name: PdfVectorBackend,
    ModelBackend.name: ModelBackend,
}
