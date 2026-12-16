"""Optional level-view taper calibration for the digital twin at V7 ETD settings.

Use only with corrected stigmation, 5.5 kV, spot 3, contrast 28, brightness −6,
5 µs dwell and approximately 5.6 µm field width at 1024 × 768. The optical
transfer correction is empirical. Its three V6 calibration sites cease to be
independent tests. No V7 measurement contributes to the calibration.
"""

import math

from . import edge_taper


# Fix the four-site V7 radial scale. Estimate only the mean excess radial
# span, 3.54*w - H*tan(theta), from three separate low-voltage V6 fields.
# The calibration regression test reproduces the fit from original pixels.
SPAN_BIAS_UM = 0.006151411746605047


def measure(gray, pixel_um):
    """Return the V7 measurement schema, preserving every abstention."""
    result = edge_taper.measure(gray, pixel_um)
    if not result["accepted"]:
        return result
    span = result["span_per_width"] * result["width_um"] - SPAN_BIAS_UM
    if span <= 0:
        return dict(
            accepted=False,
            x=result["x"],
            y=result["y"],
            reason="Radial span is below the 5.5 kV calibration offset",
        )
    return dict(
        result,
        value=math.atan(span / edge_taper.HEIGHT_UM),
        reason="Twin ETD radial 80–20% width with a 5.5 kV span correction",
    )
