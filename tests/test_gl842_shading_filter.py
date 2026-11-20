"""Exercise the A11 trimmed reference estimator independently of USB."""

import numpy as np
import pytest

from pyopticfilm.exceptions import CalibrationError
from pyopticfilm.scan.shading_gl842 import A11_SHADING_ROWS, reduce_shading_rows, smooth_dark_reference


def test_shading_filters_outliers_in_each_colour_and_column():
    expected = np.array([[18, 400, 9000], [2000, 25000, 65000]], dtype=np.uint16)
    reference = np.broadcast_to(expected, (A11_SHADING_ROWS + 2, *expected.shape)).copy()
    # Apply outliers to different rows for every sample column. More rows may
    # follow the A11 reference in a longer physical acquisition.
    for pixel in range(reference.shape[1]):
        for channel in range(reference.shape[2]):
            row = 8 * (pixel * 3 + channel)
            reference[row : row + 4, pixel, channel] = 0
            reference[row + 4 : row + 8, pixel, channel] = 65535
    reference[A11_SHADING_ROWS:] = 0

    np.testing.assert_array_equal(reduce_shading_rows(reference), expected)


def test_shading_truncates_the_unsigned_integer_mean():
    rows = np.broadcast_to(
        np.arange(A11_SHADING_ROWS, dtype=np.uint16)[:, None, None],
        (A11_SHADING_ROWS, 1, 3),
    )
    np.testing.assert_array_equal(reduce_shading_rows(rows), [[31, 31, 31]])


def test_shading_requires_complete_rgb16_rows():
    with pytest.raises(CalibrationError, match="64 reference rows"):
        reduce_shading_rows(np.zeros((63, 17, 3), dtype=np.uint16))
    with pytest.raises(CalibrationError, match="raw RGB16"):
        reduce_shading_rows(np.zeros((64, 17, 3), dtype=np.uint8))


def test_dark_smoothing_shrinks_at_the_end_and_keeps_large_deviations():
    profile = np.array([[0, 0, 600], [128, 126, 602]], dtype=np.uint16)

    smoothed = smooth_dark_reference(profile, alternate_columns=False)

    np.testing.assert_array_equal(smoothed, [[0, 63, 601], [128, 126, 602]])


def test_dark_smoothing_can_follow_alternating_sensor_columns():
    profile = np.repeat(np.array([100, 120, 110, 120], dtype=np.uint16)[:, None], 3, axis=1)

    smoothed = smooth_dark_reference(profile, alternate_columns=True)

    np.testing.assert_array_equal(smoothed[:, 0], [105, 120, 110, 120])
