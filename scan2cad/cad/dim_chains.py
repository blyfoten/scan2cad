"""Witness-line / tick-mark dimension-chain extractor and candidate promoter.

Architecture:
1. **Extractors** (`_extract_vector_chains` for vector PDFs, `_extract_raster_chains` for scans/images)
   share one unified interface `extract_dim_chain_candidates(page, words, model, dim_lines=None)`.
2. Extractors emit **candidate bindings with confidence** (`DimChainCandidate`), NEVER raw Tier-1
   constraints directly—keeping OCR ambiguity cleanly isolated from the hard linear solver.
3. A separate **promoter** (`promote_candidates(model, candidates)`) promotes verified, consistent
   chains to `"hard"` / `"soft"` and marks redundant overall spans as `"reference"` (driven).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from scan2cad.cad.datum import (
    DatumConstraint,
    DatumModel,
    FaceRef,
    Provenance,
    parse_length_mm,
)
from scan2cad.cad.datum_solver import solve_datum
from scan2cad.cad.raster import Page, Word


@dataclass
class DimStopCandidate:
    coord_px: float
    coord_mm: float
    ref: FaceRef | None
    snap_err_mm: float


@dataclass
class DimChainCandidate:
    orientation: str  # "v" (measures X between vertical walls/axes) | "h" (measures Y between horizontal walls/axes)
    line_pos_px: float  # perpendicular position of the dimension line (y_px for "v", x_px for "h")
    stops: list[DimStopCandidate] = field(default_factory=list)
    values_mm: list[float] = field(default_factory=list)
    raw_texts: list[str] = field(default_factory=list)
    confidence: float = 0.0
    source: str = "vector_pdf"  # "vector_pdf" | "raster_dim"
    is_overall: bool = False


# --- Face snapping helper -------------------------------------------------------------------------


def _snap_coord_to_model(model: DatumModel, orientation: str, coord_mm: float, max_err_mm: float) -> tuple[FaceRef | None, float]:
    """Bind a witness-line coordinate (mm) to the closest wall face or axis of `orientation`."""
    best_ref: FaceRef | None = None
    best_err = max_err_mm + 1e-6

    # Prefer wall faces first (so witness ticks on outer/inner wall faces bind exact thickness chains!).
    for wid, w in model.walls.items():
        ax = model.axes.get(w.axis_id)
        if ax is None or ax.orientation != orientation:
            continue
        for face in ("neg", "pos", "center"):
            f_mm = model.wall_face_mm(wid, face)
            err = abs(f_mm - coord_mm)
            # Small tie-break preference for faces ("neg"/"pos") over "center" since architectural
            # dimensions normally measure to wall faces.
            score = err + (1.5 if face == "center" else 0.0)
            if err <= max_err_mm and score < best_err:
                best_err = score
                best_ref = FaceRef("wall_face", wid, face)

    # Fallback to bare datum axis if no wall face was closer.
    for aid, ax in model.axes.items():
        if ax.orientation != orientation:
            continue
        err = abs(ax.pos_mm - coord_mm)
        if err <= max_err_mm and err + 3.0 < best_err:
            best_err = err + 3.0
            best_ref = FaceRef("axis", aid, "center")

    if best_ref is None:
        return None, float("inf")
    actual_err = abs(_eval_faceref(model, best_ref) - coord_mm)
    return best_ref, actual_err


def _eval_faceref(model: DatumModel, ref: FaceRef) -> float:
    if ref.kind == "axis":
        return model.axes[ref.target_id].pos_mm
    return model.wall_face_mm(ref.target_id, ref.face)


# --- Vector-PDF witness/tick extractor (fast & exact) ---------------------------------------------


def _merge_1d_stops(vals: list[float], tol_px: float = 4.0) -> list[float]:
    if not vals:
        return []
    vals = sorted(vals)
    clusters: list[list[float]] = [[vals[0]]]
    for v in vals[1:]:
        if v - clusters[-1][-1] <= tol_px:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    return [float(np.median(c)) for c in clusters]


def _extract_vector_dim_lines(page: Page) -> tuple[list[tuple[bool, float, float, float]], list[tuple[np.ndarray, np.ndarray]]]:
    """Collect candidate horizontal/vertical dimension lines and all short crossing witness/tick segments."""
    h_segs: list[tuple[float, float, float]] = []  # (y, x0, x1)
    v_segs: list[tuple[float, float, float]] = []  # (x, y0, y1)
    all_segs: list[tuple[np.ndarray, np.ndarray]] = []

    for vp in page.vector_paths:
        if not vp.stroked or vp.dashed or vp.is_curve:
            continue
        pts = vp.pts
        if len(pts) < 2:
            continue
        for p, q in zip(pts[:-1], pts[1:]):
            dx, dy = float(q[0] - p[0]), float(q[1] - p[1])
            L = math.hypot(dx, dy)
            if L < 3.0:
                continue
            all_segs.append((p, q))
            if abs(dy) <= 1.0 and L >= 40.0:
                h_segs.append((0.5 * (float(p[1]) + float(q[1])), min(float(p[0]), float(q[0])), max(float(p[0]), float(q[0]))))
            elif abs(dx) <= 1.0 and L >= 40.0:
                v_segs.append((0.5 * (float(p[0]) + float(q[0])), min(float(p[1]), float(q[1])), max(float(p[1]), float(q[1]))))

    def _merge_axis_lines(segs: list[tuple[float, float, float]], horiz: bool) -> list[tuple[bool, float, float, float]]:
        segs.sort(key=lambda s: (round(s[0] / 2.0), s[1]))
        merged: list[list[float]] = []
        for pos, a, b in segs:
            if merged and abs(merged[-1][0] - pos) <= 2.5 and a <= merged[-1][2] + 18.0:
                merged[-1][2] = max(merged[-1][2], b)
            else:
                merged.append([pos, a, b])
        return [(horiz, pos, a, b) for pos, a, b in merged if (b - a) >= 120.0]

    lines = _merge_axis_lines(h_segs, True) + _merge_axis_lines(v_segs, False)
    return lines, all_segs


def _find_vector_ticks_on_line(
    horiz: bool,
    pos: float,
    lo: float,
    hi: float,
    all_segs: list[tuple[np.ndarray, np.ndarray]],
) -> list[float]:
    """Find witness lines (perpendicular) or 45-degree architectural slash ticks crossing a dimension line."""
    hits: list[float] = []
    for p, q in all_segs:
        x0, y0 = float(p[0]), float(p[1])
        x1, y1 = float(q[0]), float(q[1])
        dx, dy = x1 - x0, y1 - y0
        L = math.hypot(dx, dy)
        if L < 4.0:
            continue
        if horiz:
            if abs(dy) < 3.0:
                continue  # parallel to horizontal dim line
            ymn, ymx = min(y0, y1), max(y0, y1)
            if ymn - 2.0 <= pos <= ymx + 2.0:
                t = (pos - y0) / dy
                if -0.1 <= t <= 1.1:
                    xc = x0 + t * dx
                    if lo - 4.0 <= xc <= hi + 4.0:
                        hits.append(xc)
        else:
            if abs(dx) < 3.0:
                continue  # parallel to vertical dim line
            xmn, xmx = min(x0, x1), max(x0, x1)
            if xmn - 2.0 <= pos <= xmx + 2.0:
                t = (pos - x0) / dx
                if -0.1 <= t <= 1.1:
                    yc = y0 + t * dy
                    if lo - 4.0 <= yc <= hi + 4.0:
                        hits.append(yc)
    return _merge_1d_stops(hits, tol_px=4.5)


def _find_raster_ticks_on_line(horiz: bool, pos: float, lo: float, hi: float, ink: np.ndarray) -> list[float]:
    """Find perpendicular witness/tick intersections along a dimension line in a binary ink image."""
    H, W = ink.shape
    hits: list[float] = []
    if horiz:
        y = int(round(pos))
        if not (6 <= y < H - 6):
            return []
        x0, x1 = max(0, int(round(lo))), min(W - 1, int(round(hi)))
        if x1 <= x0:
            return []
        # A witness or slash tick puts ink both slightly above and below the dimension line.
        above = (ink[y - 6:y - 2, x0:x1 + 1] > 0).any(axis=0)
        below = (ink[y + 3:y + 7, x0:x1 + 1] > 0).any(axis=0)
        tick_cols = np.flatnonzero(above & below)
        hits = [float(x0 + c) for c in tick_cols]
    else:
        x = int(round(pos))
        if not (6 <= x < W - 6):
            return []
        y0, y1 = max(0, int(round(lo))), min(H - 1, int(round(hi)))
        if y1 <= y0:
            return []
        left = (ink[y0:y1 + 1, x - 6:x - 2] > 0).any(axis=1)
        right = (ink[y0:y1 + 1, x + 3:x + 7] > 0).any(axis=1)
        tick_rows = np.flatnonzero(left & right)
        hits = [float(y0 + r) for r in tick_rows]
    return _merge_1d_stops(hits, tol_px=5.0)


# --- Unified candidate extractor ------------------------------------------------------------------


def extract_dim_chain_candidates(
    page: Page,
    words: list[Word],
    model: DatumModel,
    dim_lines: list[tuple[bool, float, float, float]] | None = None,
) -> list[DimChainCandidate]:
    """Extract witness-bound dimension-chain candidates from either a vector PDF or a raster image.

    Emits `DimChainCandidate` objects with per-chain confidence (does NOT mutate `model`).
    """
    if not words or not model.axes:
        return []
    tr = model.transform
    s_mean = max(tr.mean_scale, 1e-6)
    max_snap_mm = max(35.0, min(90.0, 4.5 * s_mean))
    word_band_px = max(22.0, min(65.0, 260.0 / s_mean))

    # Parse numeric length words once (supports metric mm/m AND imperial feet-inches).
    num_words: list[tuple[Word, float]] = []
    for wd in words:
        v = parse_length_mm(wd.text)
        if v is not None and 60.0 <= v <= 40000.0:
            num_words.append((wd, v))
    if not num_words:
        return []

    use_vector = bool(page.vector_paths)
    all_segs: list[tuple[np.ndarray, np.ndarray]] = []
    if use_vector:
        vec_lines, all_segs = _extract_vector_dim_lines(page)
        lines = list(vec_lines)
        if dim_lines:
            lines.extend(dim_lines)
    else:
        lines = list(dim_lines or [])

    if not lines:
        return []

    # Building outer bounds (mm) to tag overall spans.
    v_pos = [ax.pos_mm for ax in model.axes.values() if ax.orientation == "v"]
    h_pos = [ax.pos_mm for ax in model.axes.values() if ax.orientation == "h"]
    span_x = (max(v_pos) - min(v_pos)) if len(v_pos) >= 2 else 0.0
    span_y = (max(h_pos) - min(h_pos)) if len(h_pos) >= 2 else 0.0

    candidates: list[DimChainCandidate] = []
    seen_keys: set[tuple[str, int]] = set()

    for horiz, pos, lo, hi in lines:
        orient = "v" if horiz else "h"  # horizontal dim line measures X (between vertical axes)
        key = (orient, int(round(pos / 4.0)))
        if key in seen_keys:
            continue
        seen_keys.add(key)

        # Find OCR numbers sitting right beside this dimension line with matching orientation.
        near_nums: list[tuple[float, float, str]] = []  # (along_px, val_mm, text)
        for wd, val in num_words:
            if wd.vertical == horiz:
                continue
            cx, cy = wd.center
            perp = abs((cy if horiz else cx) - pos)
            along = cx if horiz else cy
            if perp <= word_band_px and lo - 20.0 <= along <= hi + 20.0:
                near_nums.append((along, val, wd.text.strip()))
        if not near_nums:
            continue

        ticks = (
            _find_vector_ticks_on_line(horiz, pos, lo, hi, all_segs)
            if use_vector
            else _find_raster_ticks_on_line(horiz, pos, lo, hi, page.ink)
        )
        if len(ticks) < 2:
            continue

        # Pair consecutive ticks (or tick pairs bracketing each OCR number) with their written value.
        chain_stops: list[DimStopCandidate] = []
        chain_vals: list[float] = []
        chain_txts: list[str] = []
        rel_errs: list[float] = []
        snap_errs: list[float] = []

        for along, val, txt in sorted(near_nums, key=lambda x: x[0]):
            # Search tick pairs bracketing `along` (handles stray lines crossing a dim line inside a room!).
            best_pair = None
            for i in range(len(ticks)):
                t0 = ticks[i]
                if t0 > along + 25.0:
                    break
                for j in range(i + 1, len(ticks)):
                    t1 = ticks[j]
                    span_px = t1 - t0
                    if span_px < 6.0:
                        continue
                    if t1 < along - 25.0:
                        continue
                    meas_mm = span_px * (tr.sx if horiz else tr.sy)
                    rel = abs(val - meas_mm) / max(val, 1.0)
                    if rel > 0.08:
                        continue
                    mid_px = 0.5 * (t0 + t1)
                    # Allow small numbers (like wall thickness '183') to sit slightly beside the narrow span.
                    margin = max(0.40 * span_px, 28.0)
                    if not (t0 - margin <= along <= t1 + margin):
                        continue
                    dist_norm = abs(along - mid_px) / max(span_px, 20.0)
                    score = rel + 0.12 * dist_norm
                    if best_pair is None or score < best_pair[0]:
                        best_pair = (score, rel, t0, t1)
            if best_pair is None:
                continue
            _, rel, t0, t1 = best_pair

            c0_mm = tr.to_mm(t0, 0.0)[0] if horiz else tr.to_mm(0.0, t0)[1]
            c1_mm = tr.to_mm(t1, 0.0)[0] if horiz else tr.to_mm(0.0, t1)[1]
            ref0, err0 = _snap_coord_to_model(model, orient, c0_mm, max_snap_mm)
            ref1, err1 = _snap_coord_to_model(model, orient, c1_mm, max_snap_mm)
            if ref0 is None or ref1 is None:
                continue
            # Also check consistency between printed value and snapped model face distance.
            snapped_dist = abs(_eval_faceref(model, ref1) - _eval_faceref(model, ref0))
            snap_rel = abs(val - snapped_dist) / max(val, 1.0)
            if snap_rel > 0.08:
                continue

            st0 = DimStopCandidate(t0, c0_mm, ref0, round(err0, 2))
            st1 = DimStopCandidate(t1, c1_mm, ref1, round(err1, 2))
            if not chain_stops:
                chain_stops.extend([st0, st1])
            elif abs(chain_stops[-1].coord_px - st0.coord_px) <= 6.0:
                chain_stops.append(st1)
            else:
                if chain_vals:
                    candidates.append(_finalize_candidate(
                        orient, pos, chain_stops, chain_vals, chain_txts, rel_errs, snap_errs,
                        use_vector, span_x if horiz else span_y,
                    ))
                chain_stops = [st0, st1]
                chain_vals, chain_txts, rel_errs, snap_errs = [], [], [], []
            chain_vals.append(val)
            chain_txts.append(txt)
            rel_errs.append(snap_rel)
            snap_errs.append(max(err0, err1))

        if chain_vals:
            candidates.append(_finalize_candidate(
                orient, pos, chain_stops, chain_vals, chain_txts, rel_errs, snap_errs,
                use_vector, span_x if horiz else span_y,
            ))

    candidates.sort(key=lambda c: (-c.confidence, -len(c.values_mm)))
    return candidates


def _finalize_candidate(
    orient: str,
    pos_px: float,
    stops: list[DimStopCandidate],
    vals: list[float],
    txts: list[str],
    rel_errs: list[float],
    snap_errs: list[float],
    use_vector: bool,
    building_span_mm: float,
) -> DimChainCandidate:
    mean_rel = float(np.mean(rel_errs)) if rel_errs else 1.0
    mean_snap = float(np.mean(snap_errs)) if snap_errs else 100.0
    base = 0.96 if use_vector else 0.85
    conf = max(0.0, min(0.99, base - 4.0 * mean_rel - 0.004 * mean_snap + 0.02 * min(3, len(vals) - 1)))
    tot = sum(vals)
    is_overall = len(vals) == 1 and building_span_mm > 2000.0 and abs(tot - building_span_mm) <= 0.06 * building_span_mm
    return DimChainCandidate(
        orientation=orient,
        line_pos_px=round(pos_px, 1),
        stops=stops,
        values_mm=vals,
        raw_texts=txts,
        confidence=round(conf, 3),
        source="vector_pdf" if use_vector else "raster_dim",
        is_overall=is_overall,
    )


# --- Candidate promoter (separate from extraction!) -----------------------------------------------


def promote_candidates(
    model: DatumModel,
    candidates: list[DimChainCandidate],
    hard_min_conf: float = 0.84,
    soft_min_conf: float = 0.65,
    hard_tol_mm: float = 1.0,
) -> list[str]:
    """Promote high-confidence, consistent `DimChainCandidate`s into `DatumModel.constraints`.

    Guards:
    - Keeps OCR ambiguity out of Tier 1: only candidates >= `hard_min_conf` that preserve exact Tier-1
      feasibility are promoted to `"hard"`; conflicting or redundant overall spans are safely demoted
      to `"reference"` (driven/checked) rather than creating false conflicts.
    """
    added: list[str] = []
    has_hard_chain: dict[str, bool] = {"v": False, "h": False}

    # Process multi-stop interior chains first, then overall spans (so redundant overall spans become "reference").
    ordered = sorted(candidates, key=lambda c: (c.is_overall, -c.confidence, -len(c.values_mm)))
    for cand in ordered:
        if cand.confidence < soft_min_conf or len(cand.stops) < 2 or not cand.values_mm:
            continue
        refs = [st.ref for st in cand.stops]
        if any(r is None for r in refs):
            continue

        if cand.is_overall and has_hard_chain.get(cand.orientation):
            prio = "reference"
        elif cand.confidence >= hard_min_conf:
            prio = "hard"
        else:
            prio = "soft"

        cid = model.next_id("C")
        kind = "dim_chain" if len(cand.values_mm) > 1 else "distance"
        con = DatumConstraint(
            id=cid,
            kind=kind,
            orientation=cand.orientation,
            priority=prio,
            stops=[r for r in refs if r is not None],
            values_mm=list(cand.values_mm),
            weight=12.0 if prio == "hard" else 5.0,
            rounding_tol_mm=5.0,
            provenance=Provenance(
                source=f"dim_chain:{cand.source}",
                evidence_ids=list(cand.raw_texts),
                confidence=cand.confidence,
            ),
        )
        model.constraints[cid] = con

        # Safety gate for Tier-1 hard promotion: dry-solve and verify zero conflict!
        if prio == "hard":
            sc = solve_datum(model, hard_tol_mm=hard_tol_mm)
            if sc.conflicts or sc.thickness_violations:
                # Demote conflicting OCR candidate to "reference" so Tier 1 stays clean!
                con.priority = "reference"
                solve_datum(model, hard_tol_mm=hard_tol_mm)
            else:
                has_hard_chain[cand.orientation] = True

        added.append(f"{cid} ({con.priority}, {cand.orientation}, {cand.raw_texts}, conf={cand.confidence:.2f})")

    return added
