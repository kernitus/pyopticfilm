# SPDX-License-Identifier: GPL-3.0-or-later
"""Analogue calibration for the original Plustek OpticFilm 7200 (A11, GL842)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from threading import Event
from typing import TYPE_CHECKING, Literal

import numpy as np

from pyopticfilm.asic.gl842 import Gl842
from pyopticfilm.exceptions import CalibrationError
from pyopticfilm.scan.calib_gl128 import (
    AFE_MIN_COUNTS_PER_OFFSET,
    AFE_OFFSET_MAX,
    AFE_OFFSET_PROBE_HIGH,
    AFE_OFFSET_PROBE_LOW,
    AfeFrontend,
    coarse_gains_from_wide_means,
    encode_afe_offset,
)
from pyopticfilm.scan.probe_gl842 import parked_reference

if TYPE_CHECKING:
    from pyopticfilm.asic.gl842 import ParkedWhite

_RGB = tuple[int, int, int]
_RgbMeans = tuple[float, float, float]
_FULL_SCALE = 0xFFFF
_UNITY_GAIN = (0, 0, 0)
_WHITE_GROUP_SIZE = 4
_WHITE_REUSE_TOLERANCE = 0.005
# A11 LineDark and LineGain presets. The positive gain target uses a 17-bit integer.
A11_TARGETS: dict[str, tuple[_RGB, int]] = {
    "negative": ((608, 320, 256), 63488),
    "positive": ((544, 325, 261), 65536),
}


def calibrate_parked(asic: Gl842, *, film: Literal["negative", "positive"]) -> AfeFrontend:
    """Measure the parked A11 reference and apply the resulting frontend settings."""
    asic.parked_white = None
    if film not in A11_TARGETS:
        raise ValueError(f"Unsupported film medium {film!r}")
    dark, white = A11_TARGETS[film]
    previous = asic.frontend_for_scan(method="transparency", resolution=3600)
    attempted = False
    reference: ParkedWhite | None = None
    try:
        with parked_reference(asic) as sample:

            def capture(frontend: AfeFrontend, white: bool) -> np.ndarray:
                nonlocal attempted, reference
                attempted = True
                asic.apply_afe_frontend(frontend, method="transparency", resolution=3600)
                line = sample(white)
                if white:
                    reference = (frontend, _white_channel_means(line))
                return line

            result = calibrate_afe(capture, dark_targets=dark, white_target=white)
            asic.apply_afe_frontend(result, method="transparency", resolution=3600)
    except BaseException:
        if attempted:
            asic.apply_afe_frontend(previous, method="transparency", resolution=3600)
        raise
    asic.parked_white = reference
    return result


@dataclass(frozen=True)
class WhiteCheck:
    """Two white readings and their agreement with each other and the calibration."""

    first: _RgbMeans | None
    second: _RgbMeans | None
    stable: bool
    matches: bool


def check_parked_white(asic: Gl842, reference: ParkedWhite, cancel: Event | None = None) -> WhiteCheck:
    """Check lamp stability and whether the original calibration still matches."""
    frontend, expected = reference
    previous = asic.frontend_for_scan(method="transparency", resolution=3600)
    with parked_reference(asic, cancel=cancel, check_stability=False) as sample:
        try:
            asic.apply_afe_frontend(frontend, method="transparency", resolution=3600)
            first = _white_channel_means(sample(True))
            second = _white_channel_means(sample(True))
        except BaseException as exc:
            try:
                asic.apply_afe_frontend(previous, method="transparency", resolution=3600)
            except Exception as restore_error:  # noqa: BLE001
                exc.add_note(f"Could not restore the OpticFilm 7200 analogue frontend: {restore_error}")
            raise
        else:
            asic.apply_afe_frontend(previous, method="transparency", resolution=3600)
    if first is None or second is None:
        return WhiteCheck(first, second, stable=False, matches=False)
    stable = _white_means_match(first, second)
    matches = (
        stable and expected is not None and _white_means_match(first, expected) and _white_means_match(second, expected)
    )
    return WhiteCheck(first, second, stable=stable, matches=matches)


def _white_means_match(observed: _RgbMeans, baseline: _RgbMeans) -> bool:
    # An unchanged combined brightness can conceal a change in colour balance.
    return all(
        abs(left - right) <= right * _WHITE_REUSE_TOLERANCE for left, right in zip(observed, baseline, strict=True)
    )


def _white_channel_means(line: np.ndarray) -> _RgbMeans | None:
    if np.any(_reference_line(line) == _FULL_SCALE):
        return None
    red, green, blue = line.mean(axis=0)
    if min(red, green, blue) <= 0:
        return None
    return float(red), float(green), float(blue)


def calibrate_afe(
    capture: Callable[[AfeFrontend, bool], np.ndarray],
    *,
    dark_targets: _RGB,
    white_target: int,
) -> AfeFrontend:
    """Probe the AD9826 and return its final gain and offset codes.

    The capture callback applies the frontend codes and returns one RGB16 line.
    A True selector returns the white reference and False selects the
    optical-black pixels. Both readings use the lamp.

    A11 measures offsets before and after the unity-gain white reference
    (ScndrvU.drv 0x10025b70 and 0x10026373). It applies the final dark
    target separately (0x100275ff). The arithmetic here combines the two
    final offset corrections and truncates each delta separately as A11 does.
    """
    if len(dark_targets) != 3 or any(not 0 <= target <= _FULL_SCALE for target in dark_targets):
        raise ValueError("Expected three 16-bit black targets")
    if not 0 < white_target <= _FULL_SCALE + 1:
        raise ValueError("Expected a positive 16-bit gain target (65536 is full scale in the A11 preset)")

    base_offsets = _measure_offsets(capture, _UNITY_GAIN, (0, 0, 0))
    white = capture(AfeFrontend(offsets=base_offsets, gains=_UNITY_GAIN), True)
    peaks = white_reference_peaks(white)
    if any(peak <= target for peak, target in zip(peaks, dark_targets, strict=True)):
        raise CalibrationError(f"GL842 unity-gain white reference has too little signal (RGB {peaks})")
    if _FULL_SCALE in peaks:
        raise CalibrationError(f"GL842 unity-gain white reference is saturated (RGB {peaks})")
    gains = coarse_gains_from_wide_means(peaks, targets=(white_target,) * 3)
    offsets = _measure_offsets(capture, gains, dark_targets)
    return AfeFrontend(offsets=offsets, gains=gains)


def _measure_offsets(
    capture: Callable[[AfeFrontend, bool], np.ndarray],
    gains: _RGB,
    targets: _RGB,
) -> _RGB:
    low = _reference_line(capture(AfeFrontend(offsets=(AFE_OFFSET_PROBE_LOW,) * 3, gains=gains), False))
    high = _reference_line(capture(AfeFrontend(offsets=(AFE_OFFSET_PROBE_HIGH,) * 3, gains=gains), False))
    if low.shape != high.shape:
        raise CalibrationError("GL842 optical-black references have different widths")
    if np.any(high == _FULL_SCALE) or np.any(low == _FULL_SCALE):
        raise CalibrationError("GL842 optical-black offset probe is saturated")
    low_mean = low.sum(axis=0, dtype=np.int64) // len(low)
    high_mean = high.sum(axis=0, dtype=np.int64) // len(high)
    span = high_mean - low_mean
    steps = AFE_OFFSET_PROBE_HIGH - AFE_OFFSET_PROBE_LOW
    if np.any(span < steps * AFE_MIN_COUNTS_PER_OFFSET):
        raise CalibrationError(f"GL842 optical-black offset probe did not respond (RGB {tuple(map(int, span))})")

    # The measured slope lets us extrapolate below the 0x80 probe without
    # reading a black reference that the ADC has already clipped to zero.
    zero_offsets = AFE_OFFSET_PROBE_HIGH - high_mean * steps // span
    zero_offsets = np.clip(zero_offsets, -AFE_OFFSET_MAX, AFE_OFFSET_MAX)
    target_steps = np.asarray(targets, dtype=np.int64) * steps // span
    codes = [encode_afe_offset(int(offset)) for offset in zero_offsets + target_steps]
    return codes[0], codes[1], codes[2]


def _reference_line(line: np.ndarray) -> np.ndarray:
    if line.ndim != 2 or line.shape[1] != 3 or len(line) == 0 or line.dtype.kind != "u" or line.dtype.itemsize != 2:
        raise CalibrationError("Expected a non-empty GL842 RGB16 reference line")
    return line


def white_reference_peaks(line: np.ndarray) -> _RGB:
    """Return the largest integer group mean per channel, including the short tail.

    A11 averages consecutive groups of four in unsigned arithmetic
    (ScndrvU.drv 0x10027497). A single hot pixel therefore only contributes
    one quarter of a complete group's mean.
    """
    line = _reference_line(line)
    starts = np.arange(0, len(line), _WHITE_GROUP_SIZE)
    sizes = np.minimum(_WHITE_GROUP_SIZE, len(line) - starts)
    sums = np.add.reduceat(line, starts, axis=0, dtype=np.uint32)
    r, g, b = (sums // sizes[:, None]).max(axis=0)
    return int(r), int(g), int(b)
