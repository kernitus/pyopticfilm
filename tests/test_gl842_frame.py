# SPDX-License-Identifier: GPL-3.0-or-later
"""The original 7200's preview, crop and USB row boundaries."""

from __future__ import annotations

import numpy as np
import pytest

from pyopticfilm.device.model_7200 import MODEL_7200
from pyopticfilm.scan.geometry import compute_geometry
from pyopticfilm.scan.pipeline import ImagePipeline


@pytest.mark.parametrize(
    ("dpi", "samples", "first_clock", "end_clock"),
    [(900, 1275, 208, 10408), (1800, 2551, 236, 10440), (3600, 5102, 218, 10422), (7200, 10204, 218, 10422)],
)
def test_full_window_matches_recorded_ccd_rows(dpi, samples, first_clock, end_clock):
    geometry = compute_geometry(dpi, model=MODEL_7200)
    assert (geometry.pixel_startx, geometry.pixel_endx) == (first_clock, end_clock)
    assert geometry.pixels == samples
    assert geometry.line_bytes == samples * 6


def test_preview_and_scan_locate_same_rectangle_on_the_holder():
    preview = compute_geometry(900, model=MODEL_7200)
    area = (371 / preview.pixels, 241 / preview.lines, 584 / preview.pixels, 304 / preview.lines)
    preview_crop = compute_geometry(900, model=MODEL_7200, area=area)
    full = compute_geometry(3600, model=MODEL_7200)
    crop = compute_geometry(3600, model=MODEL_7200, area=area, preview_resolution=900)
    assert (full.starty, full.lines, full.optical_line_count) == (3826, 3684, 3708)
    assert preview_crop.pixels == 213
    assert (crop.pixel_startx, crop.pixel_endx) == (preview_crop.pixel_startx, preview_crop.pixel_endx)
    assert crop.starty == preview_crop.starty
    assert crop.lines == 4 * preview_crop.lines


def test_preview_selection_extending_past_target_is_clipped_to_the_sensor_overlap():
    preview = compute_geometry(900, model=MODEL_7200)
    target = compute_geometry(3600, model=MODEL_7200)
    crop = compute_geometry(3600, model=MODEL_7200, area=(0, 0, 1, 1), preview_resolution=900)
    assert (crop.pixel_startx, crop.pixel_endx) == (target.pixel_startx, preview.pixel_endx)
    assert crop.lines == 4 * preview.lines


@pytest.mark.parametrize(("x", "y", "width"), [(0, 0, 19), (1, 1, 20), (3, 5, 19)])
def test_aligned_sensor_rectangles_deliver_exact_requested_pixels(x, y, width):
    full = compute_geometry(7200, model=MODEL_7200)

    def box(left, top, right, bottom):
        return left / full.pixels, top / full.lines, right / full.pixels, bottom / full.lines

    context = compute_geometry(7200, model=MODEL_7200, area=box(0, 0, 40, 30))
    crop = compute_geometry(7200, model=MODEL_7200, area=box(x, y, x + width, y + 10))
    raw = np.arange(context.total_bytes // 2, dtype="<u2").reshape(context.optical_line_count, 40, 3)
    first_row = (crop.starty - context.starty) * 2
    first_col = crop.pixel_startx - context.pixel_startx
    wire_cols = crop.pixel_endx - crop.pixel_startx
    assert first_col % 2 == 0 and wire_cols % 2 == 0
    captured = raw[first_row : first_row + crop.optical_line_count, first_col : first_col + wire_cols]
    pipeline = ImagePipeline(MODEL_7200)
    result = pipeline.assemble(captured.tobytes(), crop, expose_base=False)
    reference = pipeline.assemble(raw.tobytes(), context, expose_base=False)
    np.testing.assert_array_equal(result, reference[y : y + 10, x : x + width])
