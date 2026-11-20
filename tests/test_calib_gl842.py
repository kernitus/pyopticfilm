"""Tests for the original OpticFilm 7200's analogue calibration."""

from dataclasses import replace

import numpy as np
import pytest

from pyopticfilm.exceptions import CalibrationError
from pyopticfilm.scan.calib_gl128 import AfeFrontend, decode_afe_offset
from pyopticfilm.scan.calib_gl842 import calibrate_afe, white_reference_peaks

_DARK_TARGETS = (608, 320, 256)
_WHITE_TARGET = 63488


def _reference(frontend: AfeFrontend, lamp_on: bool) -> np.ndarray:
    offsets = np.array([decode_afe_offset(code) for code in frontend.offsets])
    gain = 6.0 / (6.0 - 5.0 * np.array(frontend.gains) / 63.0)
    dark = (400, 700, -100)
    counts_per_offset = (20, 25, 20)
    light = (34000, 27000, 22000) if lamp_on else (0, 0, 0)
    levels = (dark + offsets * counts_per_offset + light) * gain
    return np.broadcast_to(np.clip(levels, 0, 65535).astype(np.uint16), (8, 3))


def test_7200_afe_targets_the_adc_before_shading():
    def capture(frontend: AfeFrontend, lamp_on: bool) -> np.ndarray:
        if lamp_on:
            assert frontend.gains == (0, 0, 0)
            assert np.all(_reference(frontend, False) == 0)
        return _reference(frontend, lamp_on)

    frontend = calibrate_afe(capture, dark_targets=_DARK_TARGETS, white_target=_WHITE_TARGET)

    assert frontend.gains == (35, 43, 49)
    assert frontend.offsets[1] > 0x100
    np.testing.assert_allclose(_reference(frontend, False)[0], _DARK_TARGETS, rtol=0, atol=72)
    white = _reference(frontend, True)[0]
    assert np.all(white <= _WHITE_TARGET + max(_DARK_TARGETS))
    assert np.all(white > 60000)


def test_white_reference_uses_group_mean_and_partial_group():
    line = np.array(
        [
            [65535, 0, 20],
            [0, 0, 50],
            [0, 0, 50],
            [0, 0, 43],
            [0, 150, 10],
            [0, 100, 20],
        ],
        dtype=np.uint16,
    )

    assert white_reference_peaks(line) == (16383, 125, 40)


@pytest.mark.parametrize(("level", "failure"), [(0, "too little signal"), (65535, "saturated")])
def test_7200_afe_rejects_unusable_white_reference(level, failure):
    def capture(frontend: AfeFrontend, lamp_on: bool) -> np.ndarray:
        if lamp_on:
            return np.full((8, 3), level, dtype=np.uint16)
        return _reference(frontend, lamp_on)

    with pytest.raises(CalibrationError, match=failure):
        calibrate_afe(capture, dark_targets=_DARK_TARGETS, white_target=_WHITE_TARGET)


def test_7200_afe_rejects_offset_dac_with_no_response():
    def capture(frontend: AfeFrontend, lamp_on: bool) -> np.ndarray:
        return _reference(replace(frontend, offsets=(128,) * 3), lamp_on)

    with pytest.raises(CalibrationError, match="did not respond"):
        calibrate_afe(capture, dark_targets=_DARK_TARGETS, white_target=_WHITE_TARGET)
