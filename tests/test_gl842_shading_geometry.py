# SPDX-License-Identifier: GPL-3.0-or-later
"""Exercise cropping and full-width GL842 shading through scanner calibration."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from pyopticfilm.asic.gl842 import Gl842
from pyopticfilm.device.model_7200 import MODEL_7200
from pyopticfilm.exceptions import CalibrationError
from pyopticfilm.scan import calib_gl842, calibrate
from pyopticfilm.scan.calib_gl128 import AfeFrontend
from pyopticfilm.scan.calibrate import CalibEntry, Calibrator
from pyopticfilm.scan.geometry import ScanGeometry, compute_geometry
from pyopticfilm.scan.session_gl842 import Gl842ScanSession
from pyopticfilm.scanner import Scanner
from pyopticfilm.usb.fake import MockScannerTransport

_FRONTEND = AfeFrontend(offsets=(265, 1, 260), gains=(32, 8, 18))


@pytest.mark.parametrize(("a11_filter", "level"), [(False, 141), (True, 31)])
def test_gl842_first_crop_uses_full_strip_and_reuses_matching_columns(monkeypatch, tmp_path, a11_filter, level):
    monkeypatch.setattr(calibrate, "time", SimpleNamespace(sleep=lambda _delay: None, time=lambda: 42))
    monkeypatch.setattr(Gl842, "home", lambda _asic: None)

    def calibrate_parked(asic: Gl842, *, film: str) -> AfeFrontend:
        assert film == "negative"
        asic.apply_afe_frontend(_FRONTEND)
        return _FRONTEND

    monkeypatch.setattr(calib_gl842, "calibrate_parked", calibrate_parked)
    captures: list[bool] = []
    dark = np.broadcast_to(np.arange(5201, dtype=np.uint16)[:, None] // 8 + 128, (5201, 3))
    white = dark + np.array([30000, 29000, 28000], dtype=np.uint16)

    def acquire_strip(
        session: Gl842ScanSession,
        geometry: ScanGeometry,
        *,
        method: str,
        lamp_on: bool,
        start_motor: bool,
    ) -> bytes:
        assert method == "transparency"
        assert session.asic.frontend_for_scan() == _FRONTEND
        assert lamp_on == start_motor
        assert (geometry.pixel_startx, geometry.pixel_endx, geometry.starty) == (20, 10422, 0)
        assert geometry.optical_line_count == 307
        captures.append(lamp_on)
        base = white if lamp_on else dark
        strip = base[None, :, :] + np.arange(307, dtype=np.uint16)[:, None, None]
        if lamp_on:
            # The raw reference contains shielded columns to the left of the film.
            strip[:, :99, :] = 0
        return strip.astype("<u2", copy=False).tobytes()

    monkeypatch.setattr(Gl842ScanSession, "acquire_raw", acquire_strip)
    cache_path = tmp_path / "calib.json"
    transport = MockScannerTransport(registers=MODEL_7200.boot_register_map())
    area = (0.25, 0.04, 1.0, 0.25)
    geometry = compute_geometry(3600, model=MODEL_7200, area=area)
    full_geometry = compute_geometry(3600, model=MODEL_7200)
    first = (geometry.pixel_startx - 20) // 2
    expected_dark = dark + level
    if a11_filter:
        # This smooth gradient stays inside the 64-count cutoff at every column.
        expected_dark = np.array([
            expected_dark[column : column + 200 : 2].mean(axis=0) for column in range(len(dark))
        ], dtype=np.uint16)
    with Scanner.open_fake(MODEL_7200, transport, calib_cache=cache_path) as scanner:
        scanner.asic._initialized = True
        scanner.calibrator.set_a11_shading_filter(a11_filter)
        crop = scanner.calibrate(resolution=3600, area=area)
        np.testing.assert_array_equal(crop.dark, expected_dark[first : first + geometry.pixels])
        np.testing.assert_array_equal(crop.white, white[first : first + geometry.pixels] + level)

        full = scanner.calibrate(resolution=3600)
        np.testing.assert_array_equal(full.dark, expected_dark[99:])
        np.testing.assert_array_equal(full.white, white[99:] + level)
        assert captures == [False, True]
        assert crop.startx == geometry.startx
        assert full.startx == full_geometry.startx

    reloaded = Calibrator(None, model=MODEL_7200, cache_path=cache_path, reuse_saved=True)
    reloaded.set_a11_shading_filter(not a11_filter)
    assert reloaded.find_for_scan(method="transparency", geometry=geometry) is None
    reloaded.set_a11_shading_filter(a11_filter)
    selected = reloaded.find_for_scan(method="transparency", geometry=geometry)
    assert selected is not None
    np.testing.assert_array_equal(selected.white, crop.white)


@pytest.mark.parametrize("dpi", [900, 1800, 3600, 7200])
def test_gl842_crop_cache_slices_sensor_columns_and_validates_timing(dpi, tmp_path):
    calibrator = Calibrator(None, model=MODEL_7200, cache_path=tmp_path / "calib.json")
    full = compute_geometry(dpi, model=MODEL_7200)
    area = (0.0101, 0.15, 0.8, 0.2)
    crop = compute_geometry(dpi, model=MODEL_7200, area=area)
    first = crop.startx - full.startx
    dark = np.broadcast_to(np.arange(full.pixels, dtype=np.uint16)[:, None], (full.pixels, 3)).copy()
    white = dark + 32000
    entry = CalibEntry(
        method="transparency",
        resolution=dpi,
        startx=full.startx,
        pixels=full.pixels,
        dark=dark,
        white=white,
        afe_offsets=_FRONTEND.offsets,
        afe_gains=_FRONTEND.gains,
    )
    calibrator.cache.upsert(entry)

    selected = calibrator.find_for_scan(method="transparency", geometry=crop)
    assert selected is not None
    np.testing.assert_array_equal(selected.dark, dark[first : first + crop.pixels])
    np.testing.assert_array_equal(selected.white, white[first : first + crop.pixels])
    assert not np.shares_memory(selected.dark, entry.dark)
    wrong_period = replace(crop, exposure_lperiod=crop.exposure_lperiod + 1)
    with pytest.raises(CalibrationError, match="matching shading reference window"):
        calibrator.find_for_scan(method="transparency", geometry=wrong_period)
    # A damaged reference spanning the full frame cannot stand in for a crop.
    entry.white[-1, 2] = 65535
    assert calibrator.find_for_scan(method="transparency", geometry=crop) is None
