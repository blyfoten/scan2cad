"""Swedish architectural drawing conventions, as priors rather than rules.

Everything here is a *prior*: a set of values a Swedish house drawing is likely to use, with
a tolerance for deciding whether a measurement is close enough to one of them to be that one.
Nothing in this module decides anything on its own -- `snap_to_set` reports the residual and
lets the caller apply a confidence threshold.

The distinction that matters: snapping a measurement to a standard value is only honest when
the measurement was already close. A 878 mm opening is an M9 door leaf plotted slightly thick.
A 640 mm opening is not an M6 door with a large error -- it is something else, and forcing it
to 600 fabricates geometry. Hence `matched` in the result, and hence callers must check it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

# The Swedish building module (byggmodul) M = 100 mm, per SS 032201 / ISO 2848. Plan dimensions
# on a house drawing are overwhelmingly multiples of it, which is what makes "3002.75 -> 3000"
# a defensible correction rather than a cosmetic one.
MODULE_MM = 100.0

# Wall thicknesses commonly plotted on Swedish residential drawings, in millimetres.
# Interior partitions are stud walls at 70/95/120/145; exterior walls carry insulation and land
# in the 200-330 band. This is a prior taken from the plotted corpus, not a normative list --
# tune it against your own sheets rather than trusting it.
INTERIOR_WALL_MM = (70.0, 95.0, 120.0, 145.0, 170.0)
EXTERIOR_WALL_MM = (200.0, 220.0, 250.0, 270.0, 300.0, 330.0)
WALL_THICKNESS_MM = tuple(sorted(INTERIOR_WALL_MM + EXTERIOR_WALL_MM))

# `thickness >= 0.18 m` is what the pipeline already uses to call a wall EXTERIOR; keeping the
# boundary here as well means the two can be reconciled in one place when they disagree.
EXTERIOR_THRESHOLD_MM = 180.0

# Door modulmått: the nominal opening in the wall, in millimetres. A Swedish door is specified
# as e.g. "9x21", meaning 900 mm modulmått by 2100 mm. The karm (frame) outer measure is
# modulmått - 10 mm, and the free passage is smaller again, so a plotted opening measured off a
# drawing lands nearer the modulmått than the leaf width.
DOOR_MODULMATT_MM = (600.0, 700.0, 800.0, 900.0, 1000.0, 1100.0, 1200.0)
KARM_OFFSET_MM = 10.0

# Windows are specified on the same module, in 100 mm steps over a wider range.
WINDOW_WIDTH_MM = tuple(float(v) for v in range(400, 2501, 100))

# Plot ratios an architectural sheet is actually issued at. A ratio is never a free parameter --
# it is one of these -- which makes it recoverable even when the title block cannot be read: infer
# it from a dimension string and snap to this set.
PLOT_SCALES = (20, 25, 50, 100, 200, 250, 500)


# Room names as they are lettered on Swedish plans. Doubles as an OCR prior (these are the
# strings to expect) and as a plausibility check on room labels a vision model proposes.
ROOM_NAMES = (
    "ALLRUM", "BAD", "BADRUM", "BALKONG", "ENTRÉ", "FÖRRÅD", "GARAGE", "GROVENTRÉ",
    "HALL", "KLK", "KÖK", "KONTOR", "MATPLATS", "PASSAGE", "SOV", "SOVRUM",
    "TEKNIK", "TERRASS", "TRAPP", "TVÄTT", "TVÄTTSTUGA", "UTERUM", "VARDAGSRUM",
    "VINDFÅNG", "WC", "KAPPRUM", "KLÄDKAMMARE", "DUSCH", "ALTAN",
)

# Layer names in the Bygghandlingar 90 style. Unlike `SemanticLayerizer.LAYER_MAPPING` -- which
# holds AIA names that nothing consumes -- these are intended to reach the exporter.
BH90_LAYERS: Dict[str, str] = {
    "wall_exterior": "31-YTTERVÄGG",
    "wall_interior": "31-INNERVÄGG",
    "door": "32-DÖRR",
    "window": "32-FÖNSTER",
    "dimension": "91-MÅTT",
    "room_label": "91-RUMSTEXT",
    "furniture": "72-INREDNING",
}


@dataclass
class SnapResult:
    """One measurement compared against a set of standard values.

    `matched` is the only field a caller should act on. `value` is always populated -- with the
    nearest candidate whether or not it was close -- so that logging a near miss is possible.
    """

    original: float
    value: float
    residual: float
    matched: bool

    @property
    def corrected(self) -> float:
        """The snapped value when the match is credible, otherwise the measurement untouched."""
        return self.value if self.matched else self.original


def snap_to_set(
    measurement: float,
    candidates: Sequence[float],
    tolerance_mm: float,
) -> SnapResult:
    """Finds the nearest standard value, and reports whether it is near enough to believe."""
    if not candidates:
        return SnapResult(measurement, measurement, 0.0, False)
    nearest = min(candidates, key=lambda c: abs(c - measurement))
    residual = abs(nearest - measurement)
    return SnapResult(measurement, nearest, residual, residual <= tolerance_mm)


def snap_to_grid(
    measurement: float,
    tolerance_mm: float,
    grid_mm: float = MODULE_MM,
) -> SnapResult:
    """Snaps a *distance* to the building module.

    Distances, not positions: the origin of a scanned drawing is an arbitrary image corner, so
    an absolute coordinate has no relationship to the module grid. The spacing between two
    walls does.
    """
    if grid_mm <= 0:
        return SnapResult(measurement, measurement, 0.0, False)
    nearest = round(measurement / grid_mm) * grid_mm
    residual = abs(nearest - measurement)
    return SnapResult(measurement, nearest, residual, residual <= tolerance_mm)


def classify_wall_thickness(thickness_mm: float, tolerance_mm: float = 20.0) -> Tuple[SnapResult, Optional[str]]:
    """Snaps a wall thickness to the standard set and names the band it falls in."""
    snap = snap_to_set(thickness_mm, WALL_THICKNESS_MM, tolerance_mm)
    reference = snap.corrected
    kind = "exterior" if reference >= EXTERIOR_THRESHOLD_MM else "interior"
    return snap, kind
