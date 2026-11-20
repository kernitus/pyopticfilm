# SPDX-License-Identifier: GPL-3.0-or-later
"""Per-column reference filtering for the original OpticFilm 7200."""

from __future__ import annotations

import numpy as np

from pyopticfilm.exceptions import CalibrationError

# The A11 PixelDarkFilter and PixelGainFilter presets start with 64,4,4.
A11_SHADING_ROWS = 64
_REJECT_LOW = 4
_REJECT_HIGH = 4
_DARK_SMOOTH_COLUMNS = 100
_DARK_SMOOTH_THRESHOLD = 64


def reduce_shading_rows(rows: np.ndarray) -> np.ndarray:
    """Reduce the first 64 raw RGB16 reference rows to one per-column profile.

    ScndrvU.drv 0x100289ee–0x10028c9a and 0x1002ab55–0x1002ae01
    accumulate each sample column, subtract its four highest and four
    lowest observations and take the unsigned integer quotient.
    """
    if rows.ndim != 3 or rows.shape[1] == 0 or rows.shape[2] != 3 or rows.dtype != np.uint16:
        raise CalibrationError("OpticFilm 7200 shading requires raw RGB16 reference rows")
    if rows.shape[0] < A11_SHADING_ROWS:
        raise CalibrationError(f"OpticFilm 7200 shading requires {A11_SHADING_ROWS} reference rows")

    stop = A11_SHADING_ROWS - _REJECT_HIGH
    samples = np.partition(rows[:A11_SHADING_ROWS], (_REJECT_LOW, stop), axis=0)
    summed = samples[_REJECT_LOW:stop].sum(axis=0, dtype=np.uint32)
    return (summed // (stop - _REJECT_LOW)).astype(np.uint16)


def smooth_dark_reference(profile: np.ndarray, *, alternate_columns: bool) -> np.ndarray:
    """Smooth dark coefficients in the A11 RGB16 CCD branch.

    ScndrvU.drv 0x1002be78 selects the column stride. At MotorDpi
    it treats the two parities independently. The loop at 0x1002c132
    uses a mean starting at the current sample and ending at most 99
    samples later in the same channel and parity. It replaces only
    differences strictly smaller than PixelDarkFilter's 64-count threshold.
    """
    if profile.ndim != 2 or profile.shape[0] == 0 or profile.shape[1] != 3 or profile.dtype != np.uint16:
        raise CalibrationError("OpticFilm 7200 shading requires an RGB16 dark reference profile")

    def smooth(columns: np.ndarray) -> np.ndarray:
        values = columns.astype(np.int32)
        first = np.arange(len(values))
        stop = np.minimum(first + _DARK_SMOOTH_COLUMNS, len(values))
        cumulative = np.empty((len(values) + 1, 3), dtype=np.int32)
        cumulative[0] = 0
        np.cumsum(values, axis=0, out=cumulative[1:])
        mean = (cumulative[stop] - cumulative[first]) // (stop - first)[:, None]
        return np.where(np.abs(values - mean) < _DARK_SMOOTH_THRESHOLD, mean, values)

    if not alternate_columns:
        return smooth(profile).astype(np.uint16)
    smoothed = np.empty_like(profile)
    smoothed[::2] = smooth(profile[::2])
    smoothed[1::2] = smooth(profile[1::2])
    return smoothed
