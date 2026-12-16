"""Reduce row noise without altering stored detector images or the geometric tests."""

import numpy as np
from ..v7 import arrays
from ..v7.arrays import windows as windows


def flatten(gray):
    """Subtract the row baseline on fields whose background spans most columns."""
    a = np.asarray(gray)
    if a.ndim != 2 or a.dtype != np.uint8 or min(a.shape) < 48:
        raise ValueError("Expected an 8-bit SEM detector field")
    return np.clip(
        120.0 + a.astype(np.float32) - np.median(a, axis=1)[:, None], 0, 255
    ).astype(np.uint8)


def detect(gray, pixel_um, task):
    result = arrays.detect(gray, pixel_um, task)
    if result.get("accepted") or task not in (arrays.FILM, arrays.MISSING):
        return result
    test = arrays.detect(flatten(gray), pixel_um, task)
    if not test.get("accepted"):
        flat = flatten(gray).astype(np.float32)
        boosted = 120.0 + 2.0 * (flat - 120.0)
        if np.mean((boosted < 0) | (boosted > 255)) > 0.005:
            return result
        test = arrays.detect(np.clip(boosted, 0, 255).astype(np.uint8), pixel_um, task)
        if not test.get("accepted"):
            return result
        test["reason"] = (
            "Twofold digital gain on low-contrast residuals. " + test["reason"]
        )
    test["reason"] = "Row median corrected. " + test["reason"]
    return test
