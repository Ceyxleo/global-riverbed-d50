"""D50 interpolation shared by USGS and USACE processing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


class D50Error(ValueError):
    """Raised when a grain-size distribution cannot support a valid D50."""


@dataclass(frozen=True)
class D50Result:
    """A D50 estimate and the two points used to calculate it."""

    d50_mm: float
    n_sieve_points: int
    lower_diameter_mm: float
    upper_diameter_mm: float
    lower_percent: float
    upper_percent: float
    method: str


def calculate_d50(
    diameters_mm: Iterable[float],
    percent_finer: Iterable[float],
    *,
    target_percent: float = 50.0,
    allow_legacy_extrapolation: bool = False,
    require_monotonic: bool = True,
    tolerance: float = 1e-9,
) -> D50Result:
    """Interpolate D50 linearly in log2(diameter) space.

    Diameters are sorted internally, so results never depend on input column
    order. For percent plateaus below the target, the largest diameter is the
    lower point; for plateaus above the target, the smallest diameter is the
    upper point. This reproduces the intended USGS notebook behavior.

    The optional extrapolation anchors reproduce the legacy notebook exactly:
    0.032 percent at 2**-8 mm and 100 percent at 2**8 mm.
    """

    diameter = np.asarray(list(diameters_mm), dtype=float)
    percent = np.asarray(list(percent_finer), dtype=float)

    if diameter.ndim != 1 or percent.ndim != 1:
        raise D50Error("Diameter and percent inputs must be one-dimensional.")
    if diameter.shape != percent.shape:
        raise D50Error("Diameter and percent arrays must have the same length.")
    if not np.isfinite(target_percent) or not 0 <= target_percent <= 100:
        raise D50Error("target_percent must be finite and within [0, 100].")
    if allow_legacy_extrapolation and not np.isclose(target_percent, 50.0):
        raise D50Error("Legacy extrapolation anchors are defined only for D50.")

    valid = np.isfinite(diameter) & np.isfinite(percent)
    diameter = diameter[valid]
    percent = percent[valid]
    if diameter.size == 0:
        raise D50Error("No finite sieve measurements are available.")
    if np.any(diameter <= 0):
        raise D50Error("All sieve diameters must be positive.")
    if len(np.unique(diameter)) != len(diameter):
        raise D50Error("Sieve diameters must be unique.")
    if np.any((percent < -tolerance) | (percent > 100.0 + tolerance)):
        raise D50Error("Percent-finer values must be within [0, 100].")

    order = np.argsort(diameter, kind="stable")
    diameter = diameter[order]
    percent = percent[order]
    if require_monotonic and np.any(np.diff(percent) < -tolerance):
        raise D50Error("Percent-finer values must be nondecreasing with diameter.")

    lower_mask = percent <= target_percent + tolerance
    upper_mask = percent >= target_percent - tolerance

    if lower_mask.any():
        lower_percent = float(np.max(percent[lower_mask]))
        tied = lower_mask & np.isclose(percent, lower_percent, atol=tolerance, rtol=0)
        lower_diameter = float(np.max(diameter[tied]))
    elif allow_legacy_extrapolation:
        lower_percent = 0.032
        lower_diameter = float(2**-8)
    else:
        raise D50Error(
            "The distribution does not include a value at or below "
            f"{target_percent:g} percent."
        )

    if upper_mask.any():
        upper_percent = float(np.min(percent[upper_mask]))
        tied = upper_mask & np.isclose(percent, upper_percent, atol=tolerance, rtol=0)
        upper_diameter = float(np.min(diameter[tied]))
    elif allow_legacy_extrapolation:
        upper_percent = 100.0
        upper_diameter = float(2**8)
    else:
        raise D50Error(
            "The distribution does not include a value at or above "
            f"{target_percent:g} percent."
        )

    extrapolated_lower = not lower_mask.any()
    extrapolated_upper = not upper_mask.any()
    exact = np.isclose(lower_percent, target_percent, atol=tolerance, rtol=0)
    same_percent = np.isclose(lower_percent, upper_percent, atol=tolerance, rtol=0)

    if exact and same_percent:
        d50 = lower_diameter
        method = "exact_plateau" if lower_diameter > upper_diameter + tolerance else "exact"
    else:
        if lower_percent >= upper_percent - tolerance:
            raise D50Error(
                "The bracketing percentages do not increase across "
                f"{target_percent:g} percent."
            )
        if lower_diameter >= upper_diameter - tolerance:
            raise D50Error(
                "The bracketing diameters do not increase across "
                f"{target_percent:g} percent."
            )
        log_lower = np.log2(lower_diameter)
        log_upper = np.log2(upper_diameter)
        fraction = (target_percent - lower_percent) / (upper_percent - lower_percent)
        d50 = float(2 ** (log_lower + fraction * (log_upper - log_lower)))
        if extrapolated_lower:
            method = "extrapolated_lower"
        elif extrapolated_upper:
            method = "extrapolated_upper"
        else:
            method = "interpolated"

    return D50Result(
        d50_mm=float(d50),
        n_sieve_points=int(diameter.size),
        lower_diameter_mm=lower_diameter,
        upper_diameter_mm=upper_diameter,
        lower_percent=lower_percent,
        upper_percent=upper_percent,
        method=method,
    )
