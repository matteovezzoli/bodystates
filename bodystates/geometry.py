"""Angles on the pitch. Degrees throughout, 0 = +x, counter-clockwise positive."""

from __future__ import annotations

import numpy as np


def angdiff(a, b):
    """Signed difference a - b wrapped to [-180, 180). Works on arrays and NaN."""
    return (np.asarray(a, dtype=float) - np.asarray(b, dtype=float) + 180.0) % 360.0 - 180.0


def heading_to(origin, target):
    """Heading (deg) of the direction from `origin` to `target`, both (..., 2)."""
    d = np.asarray(target, dtype=float) - np.asarray(origin, dtype=float)
    return np.degrees(np.arctan2(d[..., 1], d[..., 0]))


def bearing(heading_deg, origin, target):
    """Unsigned angle (0-180) between where a player faces and a target.

    0 = the target is straight ahead, 180 = directly behind.
    """
    return np.abs(angdiff(heading_to(origin, target), heading_deg))


def circular_mean(angles_deg) -> float:
    """Mean direction of the non-NaN angles, NaN if there are none."""
    a = np.radians(np.asarray(angles_deg, dtype=float))
    a = a[~np.isnan(a)]
    if a.size == 0:
        return float("nan")
    return float(np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())))
