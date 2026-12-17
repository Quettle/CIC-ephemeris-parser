"""Interpolation helpers for CIC time series (OEM/AEM/MEM)."""

import numpy as np
import astropy.time as time
import quaternion
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp

CONTINUOUS_METHODS = ("linear", "cubic", "pchip")
ALL_METHODS = CONTINUOUS_METHODS + ("previous",)


def to_query_mjd(times, scale: str) -> np.ndarray:
    if not isinstance(times, time.Time):
        times = time.Time(list(np.atleast_1d(times)), format="isot", scale="utc")
    return np.atleast_1d(getattr(times, scale).mjd)


def query_time(xq: np.ndarray, scale: str) -> time.Time:
    return time.Time(xq, format="mjd", scale=scale)


def _check_range(x, xq, extrapolate, hold_after_last=False):
    if extrapolate:
        return
    eps = 1e-9  # ~86 us in days, absorbs float round-off in scale conversions
    if np.any(xq < x[0] - eps) or (not hold_after_last and np.any(xq > x[-1] + eps)):
        raise ValueError(
            "Query times outside the ephemeris range; pass extrapolate=True to allow it"
        )


def interp_array(x, y, xq, method, extrapolate):
    """Interpolate y (N,) or (N, k) at xq. 'previous' holds the last tabulated value."""
    if method not in ALL_METHODS:
        raise ValueError(f"Unknown method {method!r}; use one of {ALL_METHODS}")
    x = np.asarray(x, dtype=float)
    y = np.asarray(y)
    if method in CONTINUOUS_METHODS:
        y = y.astype(float)
    xq = np.asarray(xq, dtype=float)
    if method == "previous":
        if not extrapolate and np.any(xq < x[0] - 1e-9):
            raise ValueError("Query before first epoch; pass extrapolate=True to allow it")
        idx = np.searchsorted(x, xq, side="right") - 1
        idx = np.clip(idx, 0, None) if extrapolate else idx
        return y[idx] if y.ndim == 1 else y[idx, :]
    _check_range(x, xq, extrapolate)
    if method == "linear":
        def one(col):
            base = np.interp(xq, x, col)
            if extrapolate:
                lo = xq < x[0]
                hi = xq > x[-1]
                if np.any(lo):
                    base[lo] = col[0] + (xq[lo] - x[0]) * (col[1] - col[0]) / (x[1] - x[0])
                if np.any(hi):
                    base[hi] = col[-1] + (xq[hi] - x[-1]) * (col[-1] - col[-2]) / (x[-1] - x[-2])
            return base

        if y.ndim == 1:
            return one(y)
        return np.column_stack([one(y[:, j]) for j in range(y.shape[1])])
    if method == "cubic":
        return CubicSpline(x, y, axis=0, extrapolate=extrapolate)(xq)
    return PchipInterpolator(x, y, axis=0, extrapolate=extrapolate)(xq)


def interp_quaternion(x, qs, xq, method, extrapolate):
    """Interpolate a quaternion array (w-first). 'slerp' is the default-quality method."""
    arr = quaternion.as_float_array(np.asarray(qs))  # (N, 4) w, x, y, z
    if method == "slerp":
        _check_range(x, xq, extrapolate)
        rot = Rotation.from_quat(arr[:, [1, 2, 3, 0]])
        out = Slerp(np.asarray(x, float), rot)(np.asarray(xq, float)).as_quat()
        return quaternion.from_float_array(out[:, [3, 0, 1, 2]])
    out = interp_array(x, arr, xq, method, extrapolate)
    norms = np.linalg.norm(out, axis=1)
    if np.any(norms == 0):
        raise ValueError("Interpolation produced a zero-norm quaternion")
    return quaternion.from_float_array(out / norms[:, None])
