"""Doors, windows and plain openings, found along the wall bands (pixels)."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from scan2cad.cad.walls import Band


@dataclass
class OpenPx:
    kind: str  # "door" | "window" | "opening"
    c0: float  # along-wall start (px)
    c1: float
    side: int = 0  # doors: which side the leaf swings to, -1 = towards f0, +1 = towards f1
    hinge_lo: bool = True  # doors: hinge at the c0 end


@dataclass
class WallPx:
    band: Band
    openings: list[OpenPx] = field(default_factory=list)


def _crop(img: np.ndarray, b: Band, a0: float, a1: float, f0: float, f1: float) -> np.ndarray:
    """Sub-image with rows = across the wall (f), columns = along the wall (a)."""
    H, W = img.shape
    if b.horizontal:
        sub = img[max(0, int(f0)):max(0, int(f1)), max(0, int(a0)):max(0, int(a1))]
        return sub
    sub = img[max(0, int(a0)):max(0, int(a1)), max(0, int(f0)):max(0, int(f1))]
    return sub.T


def _runs_per_column(sub: np.ndarray) -> np.ndarray:
    b = (sub > 0).astype(np.int8)
    if b.size == 0:
        return np.zeros(0, int)
    d = np.diff(np.pad(b, ((1, 0), (0, 0))), axis=0)
    return (d == 1).sum(axis=0)


def _parallel_lines(img: np.ndarray, b: Band, a0: float, a1: float, pen: float) -> np.ndarray:
    """Ink across the wall at a0..a1, keeping only strokes that run along the wall.

    The filter length follows the wall thickness: long enough to remove hatching and cross lines,
    short enough to keep the glass lines of a narrow window."""
    sub = _crop(img, b, a0, a1, b.f0 - 2 * pen, b.f1 + 2 * pen)
    if sub.size == 0:
        return sub
    k = max(3, int(min(0.3 * (a1 - a0), 1.2 * b.t)))
    return cv2.morphologyEx(sub, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))


def _door_match(sq: np.ndarray, gap_w: float, pad: int, pen: float) -> tuple[float, bool]:
    """Score how well a padded crop beside a gap matches a 90-degree door leaf + swing arc.

    Returns (score, hinge_lo). Row 0 is closest to the wall face (where the hinge sits);
    columns `pad .. pad + gap_w` span the actual gap `[g0, g1]`.
    """
    h, w = sq.shape
    if h < 6 or w < 6 or gap_w < 6:
        return 0.0, True
    # Reject filled boxes or heavy clutter (a thin door symbol occupies < ~35% of its w x w square).
    if np.count_nonzero(sq) / sq.size > 0.42:
        return 0.0, True
    tol = max(2, int(round(1.8 * pen)))
    hit = cv2.dilate(sq, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))) > 0
    best_score, best_lo = 0.0, True
    # Allow the hinge x-coordinate to sit within +/- (pad + pen) of the nominal jamb edge,
    # and test both frameless (r = gap_w) and framed Swedish doors (r ~ gap_w - 2*karm).
    shift = max(2, int(round(pad + pen)))
    r_full = float(min(h - 1, max(6.0, gap_w)))
    candidates = [(r_full, 0.0)]
    if gap_w >= 14.0:
        candidates.append((max(6.0, 0.89 * r_full), 0.055 * gap_w))
    for r, inset in candidates:
        n = max(16, int(round(r)))
        t_leaf = np.linspace(0.15, 0.92, n)
        ang = np.linspace(0.12, np.pi / 2 - 0.12, n)
        ly = np.clip(np.round(t_leaf * r).astype(int), 0, h - 1)
        ay = np.clip(np.round(r * np.sin(ang)).astype(int), 0, h - 1)
        for hinge_lo in (True, False):
            cx0 = int(round((pad + inset) if hinge_lo else (w - 1 - pad - inset)))
            xs_try = range(max(0, cx0 - shift), min(w, cx0 + shift + 1), max(1, tol // 2))
            for hx in xs_try:
                lx = np.full(n, hx, dtype=int)
                leaf_frac = float(hit[ly, lx].mean())
                if leaf_frac < 0.35:
                    continue
                if hinge_lo:
                    ax = np.clip(np.round(hx + r * np.cos(ang)).astype(int), 0, w - 1)
                else:
                    ax = np.clip(np.round(hx - r * np.cos(ang)).astype(int), 0, w - 1)
                arc_frac = float(hit[ay, ax].mean())
                if (leaf_frac >= 0.40 and arc_frac >= 0.30) or (leaf_frac >= 0.35 and arc_frac >= 0.40):
                    score = 0.5 * (leaf_frac + arc_frac)
                    if score > best_score:
                        best_score, best_lo = score, hinge_lo
    return best_score, best_lo


def classify_gap(b: Band, g0: float, g1: float, clean: np.ndarray, thin: np.ndarray, pen: float,
                 max_door_px: float | None = None) -> OpenPx:
    w = g1 - g0
    # Window (exterior walls only): two or more lines run along the wall through the gap.
    par = _parallel_lines(clean, b, g0 + 2 * pen, g1 - 2 * pen, pen)
    if b.exterior and par.size and (_runs_per_column(par) >= 2).mean() >= 0.6:
        return OpenPx("window", g0, g1)
    # Door: a straight leaf + 90-degree swing arc on one side of the gap, within plausible door width.
    if max_door_px is None or w <= 1.25 * max_door_px:
        best = None
        pad = max(3, int(round(2 * pen)))
        for side, (f0, f1) in ((-1, (b.f0 - w - pen, b.f0)), (1, (b.f1, b.f1 + w + pen))):
            sq = _crop(thin, b, g0 - pad, g1 + pad, f0, f1)
            if sq.size == 0:
                continue
            oriented = sq[::-1] if side == -1 else sq
            score, hinge_lo = _door_match(oriented, w, pad, pen)
            if score > 0 and (best is None or score > best[0]):
                best = (score, side, hinge_lo)
        if best:
            return OpenPx("door", g0, g1, side=best[1], hinge_lo=best[2])
    return OpenPx("opening", g0, g1)


def join_walls(bands: list[Band], clean: np.ndarray, thin: np.ndarray, pen: float, t_max: float,
               max_door_px: float | None = None) -> list[WallPx]:
    """Merge collinear bands separated by a door/window-sized gap into one wall with an opening."""
    tol = max(1.5, 0.75 * pen)
    max_gap = max(8 * t_max, 40 * pen)
    walls: list[WallPx] = []
    for b in sorted(bands, key=lambda b: (b.horizontal, round(b.mid / tol), b.lo)):
        prev = walls[-1] if walls else None
        if prev and prev.band.horizontal == b.horizontal and abs(prev.band.f0 - b.f0) <= tol \
                and abs(prev.band.f1 - b.f1) <= tol and prev.band.exterior == b.exterior:
            gap = b.lo - prev.band.hi
            if gap <= max(2.0, 0.6 * b.t):
                prev.band.hi = max(prev.band.hi, b.hi)
                continue
            if gap <= max_gap:
                prev.openings.append(classify_gap(prev.band, prev.band.hi, b.lo, clean, thin, pen, max_door_px))
                prev.band.hi = b.hi
                continue
        walls.append(WallPx(Band(b.horizontal, b.lo, b.hi, b.f0, b.f1, b.exterior, b.outer)))
    return walls


def doors_at_ends(walls: list[WallPx], clean: np.ndarray, thin: np.ndarray, pen: float, max_gap: float) -> None:
    """A door often sits between a wall's end and a perpendicular wall (the stub on the far side
    is too short to be a wall piece). If a door swing is there, extend the wall to meet it."""
    for wp in walls:
        b = wp.band
        if b.length < 3 * b.t:
            continue  # door jambs and short stubs are not walls to extend
        for end in ("lo", "hi"):
            if any((o.c1 >= b.hi - 1) if end == "hi" else (o.c0 <= b.lo + 1) for o in wp.openings):
                continue
            best = None
            for other in walls:
                o = other.band
                if o.horizontal == b.horizontal or not (o.lo - b.t <= b.mid <= o.hi + b.t):
                    continue
                d = (o.f0 - b.hi) if end == "hi" else (b.lo - o.f1)
                if 4 * pen < d <= max_gap and (best is None or d < best[0]):
                    best = (d, o)
            if best is None:
                continue
            d, o = best
            g0, g1 = (b.hi, o.f0) if end == "hi" else (o.f1, b.lo)
            op = classify_gap(b, g0, g1, clean, thin, pen, max_gap)
            if op.kind == "door":
                wp.openings.append(op)
                if end == "hi":
                    b.hi = o.mid
                else:
                    b.lo = o.mid
        wp.openings.sort(key=lambda o: o.c0)


def windows_inside(walls: list[WallPx], clean: np.ndarray, pen: float) -> None:
    """Windows drawn inside outlined/hatched exterior walls (no gap): glass lines along the middle."""
    for wp in walls:
        b = wp.band
        a0, a1 = b.lo + b.t, b.hi - b.t
        if not b.exterior or a1 - a0 < 2 * b.t or b.t < 4 * pen:
            continue
        par = _parallel_lines(clean, b, a0, a1, pen)
        if par.size == 0:
            continue
        # Measure wall fill STRICTLY inside the wall band [off : off + b.t], not including the
        # 2*pen exterior padding above/below (including padding made solid black walls score ~0.62
        # and falsely turn entire solid walls into giant windows).
        off = int(2 * pen)
        bh = int(round(b.t))
        interior = par[off + 1:off + max(2, bh - 1)]
        # Exclude wall face stroke thickness from `mid` so outlined wall faces do not trigger
        # false windows on thin exterior walls.
        margin = max(int(round(pen + 1.5)), int(round(0.28 * b.t)))
        if bh <= 2 * margin:
            continue
        mid = par[off + margin:off + bh - margin]
        if interior.size == 0 or mid.size == 0:
            continue
        solid = (interior > 0).mean(axis=0) > 0.72
        # An empty outlined wall has 2 runs (outer + inner face); a window inside a wall has >= 3
        # runs STRICTLY inside the wall band (excluding the 2*pen padding outside where bed
        # headboards or cabinets sit flush against the interior wall face).
        band_slice = par[max(0, off - 1):off + bh + 1]
        runs = _runs_per_column(band_slice)
        is_win = (mid > 0).any(axis=0) & ~solid & (runs >= 3)
        # Close small breaks, then take stretches at least ~a wall thickness long.
        k = max(1, int(2 * pen))
        is_win = cv2.morphologyEx(is_win.astype(np.uint8)[None], cv2.MORPH_CLOSE,
                                  np.ones((1, 2 * k + 1), np.uint8))[0] > 0
        idx = np.flatnonzero(np.diff(np.concatenate([[0], is_win.astype(np.int8), [0]])))
        for s, e in zip(idx[::2], idx[1::2]):
            if e - s >= max(0.9 * b.t, 6 * pen):
                c0, c1 = a0 + s, a0 + e
                if not any(o.c0 - pen < c1 and c0 < o.c1 + pen for o in wp.openings):
                    wp.openings.append(OpenPx("window", c0, c1))
        wp.openings.sort(key=lambda o: o.c0)


def find_openings(bands: list[Band], clean: np.ndarray, wall_mask: np.ndarray, pen: float, t_max: float,
                  window_img: np.ndarray | None = None, max_door_px: float | None = None,
                  gray: np.ndarray | None = None) -> list[WallPx]:
    """`window_img`: where to look for window glass lines, if not in `clean` (vector PDFs draw
    windows with a different pen than the walls). `max_door_px`: widest door, when the scale is known."""
    walls_img = np.zeros_like(clean)
    for b in bands:
        x0, y0, x1, y1 = b.rect()
        cv2.rectangle(walls_img, (int(x0), int(y0)), (int(x1), int(y1)), 255, -1)
    # Use a more sensitive thin-stroke mask when grayscale is available so faint door swing arcs
    # on scans/rough drawings are still detected.
    src_thin = clean
    if gray is not None:
        paper = float(np.median(gray))
        noise = 1.4826 * float(np.median(np.abs(gray[gray > paper - 25] - paper)))
        faint = np.where(gray < paper - max(16.0, 3.2 * noise), 255, 0).astype(np.uint8)
        src_thin = cv2.bitwise_or(clean, faint)
    thin = cv2.bitwise_and(src_thin, cv2.bitwise_not(cv2.dilate(walls_img, np.ones((3, 3), np.uint8), iterations=1)))
    walls = join_walls(bands, clean if window_img is None else window_img, thin, pen, t_max, max_door_px)
    doors_at_ends(walls, clean, thin, pen, max_door_px or max(3 * t_max, 20 * pen))
    windows_inside(walls, clean if window_img is None else window_img, pen)
    return walls
