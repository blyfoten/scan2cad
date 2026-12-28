"""Working out mm per pixel, from as many independent clues as the drawing offers.

Order of trust:
1. the user's own calibration;
2. written dimensions: first measured against their dimension lines (needs no walls), then
   refined against the reconstructed building outline (outer faces, per axis);
3. a scale note ("SKALA 1:100") combined with the paper size or resolution;
4. typical Swedish wall thickness / door widths (rough, last resort).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from scan2cad.cad.ocr import find_paper_notes, find_scale_notes, parse_mm
from scan2cad.cad.raster import Page, Word

PAPER_MM = {"A0": (1189, 841), "A1": (841, 594), "A2": (594, 420), "A3": (420, 297), "A4": (297, 210)}


@dataclass
class Scale:
    sx: float  # mm per px along x
    sy: float  # mm per px along y
    source: str
    confidence: float
    notes: list[str] = field(default_factory=list)
    # Lines that carry written dimensions: (horizontal, position across, start, end) in px.
    dim_lines: list[tuple[bool, float, float, float]] = field(default_factory=list)

    @property
    def mean(self) -> float:
        return (self.sx + self.sy) / 2


def _long_lines(clean: np.ndarray, horizontal: bool, min_len: int) -> list[tuple[float, float, float]]:
    """Long straight lines as (position across, start, end) in px."""
    bridge = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 1) if horizontal else (1, 7))
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (min_len, 1) if horizontal else (1, min_len))
    m = cv2.morphologyEx(cv2.morphologyEx(clean, cv2.MORPH_CLOSE, bridge), cv2.MORPH_OPEN, k)
    n, _, stats, cent = cv2.connectedComponentsWithStats(m, connectivity=8)
    pieces = []
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        if horizontal:
            pieces.append((float(cent[i][1]), float(x), float(x + w)))
        else:
            pieces.append((float(cent[i][0]), float(y), float(y + h)))
    # Faint lines on scans break into pieces (noise, text boxes cut out); join collinear pieces.
    # Two separate dimension lines at exactly the same height are rare on a plan.
    max_gap = 0.25 * max(clean.shape)
    out: list[tuple[float, float, float]] = []
    for pos, a, b in sorted(pieces, key=lambda p: (round(p[0] / 3), p[1])):
        if out and abs(out[-1][0] - pos) <= 3 and a - out[-1][2] <= max_gap:
            p0, a0, b0 = out[-1]
            out[-1] = (p0, a0, max(b0, b))
        else:
            out.append((pos, a, b))
    return out


def from_dimension_chains(words: list[Word]) -> tuple[float | None, float | None, list[str], list[int]]:
    """mm/px per axis from the spacing of consecutive numbers in a dimension chain.

    Adjacent labels v_i, v_{i+1} sit at the midpoints of adjacent chain segments, so their centre
    spacing equals (v_i + v_{i+1}) / 2 mm. Unlike `from_dimension_lines`, this does not depend on
    the dimension line surviving scan degradation unbroken.
    """
    notes: list[str] = []
    result: list[float | None] = []
    counts: list[int] = []
    for horizontal in (True, False):
        items = []
        for w in words:
            v = parse_mm(w.text)
            if v is None or v < 400 or w.vertical == horizontal:
                continue
            cx, cy = w.center
            along, across = (cx, cy) if horizontal else (cy, cx)
            items.append((across, along, v, w.size))
        if len(items) < 2:
            result.append(None)
            counts.append(0)
            continue
        items.sort(key=lambda it: it[0])
        # Group into collinear rows/columns (same across-coordinate within ~0.8 * text height).
        rows: list[list[tuple[float, float, int, float]]] = []
        for it in items:
            tol = max(10.0, 0.9 * it[3])
            if rows and abs(it[0] - rows[-1][-1][0]) <= tol:
                rows[-1].append(it)
            else:
                rows.append([it])
        cands: list[float] = []
        for row in rows:
            if len(row) < 2:
                continue
            row.sort(key=lambda it: it[1])
            for a, b in zip(row, row[1:]):
                dp = b[1] - a[1]
                if dp < max(20.0, 1.5 * max(a[3], b[3])):
                    continue
                r = 0.5 * (a[2] + b[2]) / dp
                if plausible(r, words):
                    cands.append(r)
        if not cands:
            result.append(None)
            counts.append(0)
            continue
        # Consensus cluster within 3.5% (handles occasional stray numbers on the same line).
        best_cluster: list[float] = []
        for c in cands:
            cl = [x for x in cands if abs(x / c - 1) <= 0.035]
            if len(cl) > len(best_cluster):
                best_cluster = cl
        if len(best_cluster) >= 2:
            r = float(np.median(best_cluster))
            notes.append(f"{'horizontal' if horizontal else 'vertical'} dimension chain spacing: "
                         f"{len(best_cluster)} pairs agree on {r:.3f} mm/px")
            result.append(r)
            counts.append(len(best_cluster))
        else:
            result.append(None)
            counts.append(0)
    return result[0], result[1], notes, counts


def from_dimension_lines(words: list[Word], clean: np.ndarray, found: list | None = None,
                         support: list | None = None) -> tuple[float | None, float | None, list[str]]:
    """mm/px per axis from written dimensions and the dimension lines they sit on.

    A dimension line either carries one overall value, or is a chain (3 300 + 5 200 + 4 900 on one
    continuous line) whose total is the line length. Both readings are tried; the reading that
    most lines agree on wins.
    """
    H, W = clean.shape
    notes = []
    result = []
    for horizontal in (True, False):
        lines = _long_lines(clean, horizontal, int(0.015 * max(H, W)))
        per_line: dict[int, list[int]] = {}
        for w in words:
            v = parse_mm(w.text)
            if v is None or v < 1000 or w.vertical == horizontal:
                continue
            cx, cy = w.center
            along, across = (cx, cy) if horizontal else (cy, cx)
            size = w.size
            best, best_d = None, None
            for i, (pos, a, b) in enumerate(lines):
                d = abs(pos - across)
                if a - size <= along <= b + size and d <= 1.6 * size and (best_d is None or d < best_d):
                    best, best_d = i, d
            if best is not None:
                per_line.setdefault(best, []).append(v)
        if found is not None:
            found += [(horizontal, *lines[i]) for i in per_line]
        cands: list[tuple[float, int, int]] = []  # (mm/px, line, value)
        for i, vals in per_line.items():
            _, a, b = lines[i]
            for v in {max(vals), sum(vals)}:
                cands.append((v / (b - a), i, v))
        if cands:
            # Each line votes for every candidate within 3%; the best-supported value wins,
            # ties going to the larger dimension (relatively more precise).
            def votes(c):
                return len({i for r, i, _ in cands if abs(r / c[0] - 1) < 0.03}), c[2]
            best = max(cands, key=votes)
            n_lines = votes(best)[0]
            agree = [r for r, _, _ in cands if abs(r / best[0] - 1) < 0.03]
            r = float(np.median(agree))
            notes.append(f"{'horizontal' if horizontal else 'vertical'} dimension lines: "
                         f"{n_lines} of {len(per_line)} agree on {r:.3f} mm/px")
            result.append(r)
            if support is not None:
                support.append(n_lines)
        else:
            result.append(None)
            if support is not None:
                support.append(0)
    return result[0], result[1], notes


def from_scale_bar(words: list[Word]) -> tuple[float | None, list[str]]:
    """Read a printed graphic scale bar (e.g. '0  1  2   5     10' above 'METER') -> exact mm/px.

    Works even when DPI metadata is stripped from JPG/PNG exports.
    """
    # Locate a 'METER' / 'METRE' label or fall back to scanning horizontal tick rows with 0..5..10.
    meter_pts = [w.center for w in words if w.text.strip().upper() in ("METER", "METRE", "METERS", "M")]
    tick_vals = {0, 1, 2, 3, 4, 5, 10, 15, 20, 25, 50}
    cands: list[tuple[float, float, int, float]] = []  # (y, x, meters, size)
    for w in words:
        if w.vertical:
            continue
        t = w.text.strip()
        if t.isdigit():
            v = int(t)
            if v in tick_vals:
                cands.append((w.center[1], w.center[0], v, w.size))
    if len(cands) < 3:
        return None, []
    cands.sort(key=lambda it: it[0])
    rows: list[list[tuple[float, float, int, float]]] = []
    for it in cands:
        tol = max(12.0, 0.9 * it[3])
        if rows and abs(it[0] - rows[-1][-1][0]) <= tol:
            rows[-1].append(it)
        else:
            rows.append([it])

    best: tuple[int, float, list[int]] | None = None
    for row in rows:
        row.sort(key=lambda it: it[1])
        # Keep strictly increasing values starting at 0 (or containing 0 and >= 2 other ticks).
        if not any(v == 0 for _, _, v, _ in row):
            continue
        # If METER label exists, prefer rows within 4 text heights of it.
        ry = float(np.median([it[0] for it in row]))
        rh = float(np.median([it[3] for it in row]))
        near_meter = any(abs(my - ry) <= max(60.0, 4.5 * rh) for _, my in meter_pts)
        # Filter to a clean strictly increasing subset starting at 0.
        z_idx = next(i for i, it in enumerate(row) if it[2] == 0)
        seq = [row[z_idx]]
        for it in row[z_idx + 1:]:
            if it[2] > seq[-1][2] and it[1] > seq[-1][1] + 5.0:
                seq.append(it)
        if len(seq) < 3:
            continue
        # Check pairwise linear consistency: mm_per_px = (m_j - m_i) * 1000 / (x_j - x_i).
        x0 = seq[0][1]
        rates = [(v * 1000.0) / (x - x0) for _, x, v, _ in seq[1:] if x > x0 + 5.0]
        if len(rates) < 2:
            continue
        med = float(np.median(rates))
        inliers = [r for r in rates if abs(r / med - 1.0) <= 0.04]
        if len(inliers) >= 2 and plausible(med, words) and (near_meter or len(inliers) >= 3):
            score = len(inliers) + (2 if near_meter else 0)
            if best is None or score > best[0]:
                best = (score, float(np.median(inliers)), [v for _, _, v, _ in seq])
    if best is None:
        return None, []
    return best[1], [f"graphic scale bar ({best[2]} m): {best[1]:.3f} mm/px"]


def from_scale_note(page: Page, words: list[Word], exact: list | None = None) -> tuple[float | None, list[str]]:
    """`exact` gets True appended when the pixel density is known (PDF page size, real DPI)."""
    scales = find_scale_notes(words)
    if exact is not None:
        exact.append(page.dpi is not None)
    if not scales:
        return None, []
    scale = max(set(scales), key=scales.count)
    H, W = page.gray.shape
    dpi = page.dpi
    how = "known resolution"
    if dpi is None:
        papers = find_paper_notes(words)
        names = [papers[0]] if papers else []
        # Otherwise: an A-series sheet scanned whole has aspect ratio sqrt(2).
        if not names and abs(max(H, W) / min(H, W) - 2 ** 0.5) < 0.03:
            names = ["A3"]  # most common for house plans; checked against priors by the caller
        if not names:
            return None, [f"scale note 1:{scale} found, but paper size unknown"]
        long_mm = PAPER_MM[names[0]][0]
        dpi = max(H, W) / (long_mm / 25.4)
        how = f"paper {names[0]}" + ("" if papers else " (assumed from sheet shape)")
    s = 25.4 / dpi * scale
    return s, [f"scale note 1:{scale}, {how}: {s:.3f} mm/px"]


def refine_with_outline(scale: Scale, words: list[Word], outline_px: list[tuple[float, float, float, float]]) -> Scale:
    """Use overall dimensions against outer wall faces of each building (more exact than dim lines)."""
    if not outline_px:
        return scale
    # An exact scale note on a known-DPI sheet should only be nudged slightly (scanner/print drift),
    # never pulled far off by a partial outline.
    max_rel = 0.035 if "known sheet size" in scale.source else (0.12 if scale.confidence >= 0.85 else 0.45)
    sx_list, sy_list = [], []
    for x0, y0, x1, y1 in outline_px:
        Wp, Dp = x1 - x0, y1 - y0
        if Wp < 50 or Dp < 50:
            continue
        for w in words:
            v = parse_mm(w.text)
            if v is None or v < 1000:
                continue
            cx, cy = w.center
            if not w.vertical and x0 - 0.1 * Wp <= cx <= x1 + 0.1 * Wp and (y0 - 0.5 * Dp < cy < y0 or y1 < cy < y1 + 0.5 * Dp):
                cand = v / Wp
                if abs(cand / scale.sx - 1) < max_rel and plausible(cand, words):
                    sx_list.append(cand)
            if w.vertical and y0 - 0.1 * Dp <= cy <= y1 + 0.1 * Dp and (x0 - 0.5 * Wp < cx < x0 or x1 < cx < x1 + 0.5 * Wp):
                cand = v / Dp
                if abs(cand / scale.sy - 1) < max_rel and plausible(cand, words):
                    sy_list.append(cand)
    notes = list(scale.notes)
    sx, sy = scale.sx, scale.sy
    cand_x = min(sx_list, key=lambda c: abs(c / scale.sx - 1)) if sx_list else None
    cand_y = min(sy_list, key=lambda c: abs(c / scale.sy - 1)) if sy_list else None
    # Aspect ratio sanity: print/scan feed error is <= 2-3%, never 8-13%.
    if cand_x and cand_y:
        if abs(cand_x / cand_y - 1) <= 0.03:
            sx, sy = cand_x, cand_y
            notes.append(f"width refined from overall dimension to outer faces: {sx:.4f} mm/px")
            notes.append(f"depth refined from overall dimension to outer faces: {sy:.4f} mm/px")
        else:
            # Keep whichever axis stays closer to the initial scale (a protruding stub on one axis
            # often biases only that axis).
            if abs(cand_x / scale.sx - 1) <= abs(cand_y / scale.sy - 1):
                sx = cand_x
                sy = sx * scale.sy / scale.sx
                notes.append(f"width refined from overall dimension ({sx:.4f} mm/px); "
                             f"depth candidate {cand_y:.4f} rejected (aspect mismatch)")
            else:
                sy = cand_y
                sx = sy * scale.sx / scale.sy
                notes.append(f"depth refined from overall dimension ({sy:.4f} mm/px); "
                             f"width candidate {cand_x:.4f} rejected (aspect mismatch)")
    elif cand_x and abs(cand_x / scale.sy - 1) <= 0.03:
        sx = cand_x
        notes.append(f"width refined from overall dimension to outer faces: {sx:.4f} mm/px")
        if abs(sx / scale.sy - 1) < 0.02:
            sy = sx * scale.sy / scale.sx
    elif cand_y and abs(cand_y / scale.sx - 1) <= 0.03:
        sy = cand_y
        notes.append(f"depth refined from overall dimension to outer faces: {sy:.4f} mm/px")
        if abs(sy / scale.sx - 1) < 0.02:
            sx = sy * scale.sx / scale.sy
    changed = (sx != scale.sx) or (sy != scale.sy)
    src = scale.source + (" + outline" if changed else "")
    return Scale(sx, sy, src, min(0.98, scale.confidence + (0.1 if changed else 0)), notes,
                 scale.dim_lines)


def plausible(s: float | None, words: list[Word]) -> bool:
    """Lettering on plans is ~2.5-3.5 mm at 1:50-1:100, i.e. ~100-600 mm in real-world size."""
    if not s:
        return False
    heights = [w.size for w in words if len(w.text) >= 2]
    if len(heights) < 3:
        return True
    return 80 <= float(np.median(heights)) * s <= 700


def initial_scale(page: Page, words: list[Word], clean: np.ndarray, user: dict | None = None) -> Scale | None:
    dim_lines: list = []  # found either way: wall detection needs them erased
    support: list[int] = []
    sx, sy, notes = from_dimension_lines(words, clean, dim_lines, support)
    cx, cy, cnotes, csup = from_dimension_chains(words)
    notes += cnotes
    if user:
        if "mm_per_px" in user:
            s = float(user["mm_per_px"])
            return Scale(s, s, "user", 1.0, [f"set by user: {s:.4f} mm/px"], dim_lines)
        if "scale" in user and "dpi" in user:
            s = 25.4 / float(user["dpi"]) * float(user["scale"])
            return Scale(s, s, "user", 1.0, [f"user: 1:{user['scale']} at {user['dpi']} dpi"], dim_lines)
    for name, v in (("horizontal", sx), ("vertical", sy)):
        if v and not plausible(v, words):
            notes.append(f"{name} dimension reading {v:.3f} mm/px rejected (text would be implausibly sized)")
    sx = sx if plausible(sx, words) else None
    sy = sy if plausible(sy, words) else None
    # Dimension chain midpoint spacing (2+ agreeing pairs) is immune to broken dimension lines;
    # prefer it when line reading is missing, has low support, or disagrees strongly.
    if cx and (not sx or (support and support[0] < 2 and abs(cx / sx - 1) > 0.04)):
        sx = cx
        if support:
            support[0] = max(support[0], csup[0])
    if cy and (not sy or (len(support) > 1 and support[1] < 2 and abs(cy / sy - 1) > 0.04)):
        sy = cy
        if len(support) > 1:
            support[1] = max(support[1], csup[1])
    if sx and sy and abs(sx / sy - 1) > 0.05:  # axes disagree: keep the better-supported one
        sx_sup = support[0] if support else 1
        sy_sup = support[1] if len(support) > 1 else 1
        if sy_sup > sx_sup:
            notes.append("horizontal and vertical readings disagree; using vertical (better supported)")
            sx = sy
        else:
            notes.append("horizontal and vertical readings disagree; using horizontal")
            sy = sx
    exact: list[bool] = []
    note_s, note_notes = from_scale_note(page, words, exact)
    if note_s and not plausible(note_s, words):
        note_notes.append("scale note rejected (paper size assumption does not fit)")
        note_s = None
    notes += note_notes
    bar_s, bar_notes = from_scale_bar(words)
    notes += bar_notes
    note_exact = bool(note_s and exact and exact[0])
    # For vector PDFs with an explicit scale note (e.g. SKALA 1:50 on an A2 vector page),
    # 25.4 / dpi * scale is mathematically exact (zero scanner distortion). Always prefer it
    # over noisy raster dimension-line measurements when dimensions are absent or agree within 4%.
    if note_exact and page.source == "pdf" and page.vector_paths:
        if not (sx or sy) or abs(((sx or sy) + (sy or sx)) / 2 / note_s - 1) <= 0.04:
            if sx or sy:
                notes.append("vector PDF exact sheet scale agrees with dimensions; using exact PDF scale")
            return Scale(note_s, note_s, "scale note + known sheet size", 0.99, notes, dim_lines)
    if note_exact and (sx or sy):
        dims = (sx or sy, sy or sx)
        if abs((dims[0] + dims[1]) / 2 / note_s - 1) > 0.025:
            # Known DPI + printed scale note (e.g. 200 dpi at 1:100 = 12.700 mm/px) is exact;
            # keep dim_lines for erasing, but trust the exact sheet scale unless dim lines agree tightly.
            notes.append("dimension reading differs from exact scale note; using the scale note")
            return Scale(note_s, note_s, "scale note + known sheet size", 0.92, notes, dim_lines)
    if note_exact and not (sx or sy):
        return Scale(note_s, note_s, "scale note + known sheet size", 0.9, notes, dim_lines)
    if sx or sy:
        sx, sy = sx or sy, sy or sx
        max_sup = max(support or [1])
        conf = 0.88 if max_sup >= 2 else 0.72
        if bar_s and abs((sx + sy) / 2 / bar_s - 1) < 0.04:
            conf = 0.94
            notes.append("graphic scale bar agrees with dimensions")
        elif note_s and abs((sx + sy) / 2 / note_s - 1) < 0.05:
            conf = 0.92
            notes.append("scale note agrees with dimensions")
        return Scale(sx, sy, "dimensions", conf, notes, dim_lines)
    if bar_s:
        return Scale(bar_s, bar_s, "graphic scale bar", 0.88, notes, dim_lines)
    if note_s:
        return Scale(note_s, note_s, "scale note", 0.6, notes, dim_lines)
    return None


def prior_scale(t_ext_px: float | None, door_px: list[float], notes: list[str]) -> Scale | None:
    """Last resort: typical Swedish exterior wall (~350 mm) and door openings (~910 mm)."""
    if door_px and len(door_px) >= 2:
        s = 910 / float(np.median(door_px))
        return Scale(s, s, "typical door width", 0.35, notes + [f"assumed doors ~910 mm: {s:.3f} mm/px"])
    if t_ext_px:
        s = 350 / t_ext_px
        return Scale(s, s, "typical wall thickness", 0.25, notes + [f"assumed exterior walls ~350 mm: {s:.3f} mm/px"])
    return None
