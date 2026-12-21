# SPDX-License-Identifier: GPL-3.0-or-later
"""Exercise the original 7200's single-channel image capture on simulated USB."""

from __future__ import annotations

import struct
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from pyopticfilm.device.model_7200 import MODEL_7200
from pyopticfilm.exceptions import ScanCancelled, ScanError
from pyopticfilm.scan import calib_gl842, lamp_gl842, session_gl842
from pyopticfilm.scan.calib_gl128 import AfeFrontend
from pyopticfilm.scan.geometry import compute_geometry
from pyopticfilm.scanner import Scanner
from pyopticfilm.usb.fake import FakeDeviceHandle, MockScannerTransport
from pyopticfilm.usb.protocol import VALUE_BUFFER, GenesysUsbProtocol

_AREA = (0.111, 0.17, 0.18, 0.23)


class ScanWire(MockScannerTransport):
    def __init__(self) -> None:
        super().__init__(registers=MODEL_7200.boot_register_map())
        self.captures: list[tuple[int, int, int]] = []
        self.streams: list[int] = []
        self.cancel: Event | None = None
        self.pending = 0
        self.raw = b""
        self.offset = 0

    def _value(self, register: int, length: int) -> int:
        return int.from_bytes(bytes(self.registers[register + i] for i in range(length)), "big")

    def _after_register_write(self, address: int, value: int) -> None:
        super()._after_register_write(address, value)
        if address != 0x0F or value != 1 or not self.registers[0x01] & 1:
            return
        sensor_mode = self.registers[0x04]
        width = (self._value(0x32, 2) - self._value(0x30, 2)) // 2
        rows = self._value(0x25, 3)
        line_bytes = self._value(0x35, 3)
        self.captures.append((sensor_mode, rows, line_bytes))
        ramp = 1000 + np.arange(rows, dtype=np.uint16)[:, None] + np.arange(width, dtype=np.uint16)
        planes = ramp if sensor_mode == 0x5A else np.stack((ramp * 2, ramp, ramp * 3), axis=2)
        self.raw = planes.astype("<u2", copy=False).tobytes()
        self.offset = 0
        self.pending = 0
        for i in range(3):
            self.registers[0x48 + i] = self.registers[0x3D + i]
        self.feed_finished = True
        self.motor_enabled = False
        self._sync_status()

    def _handle_control(self, transaction):
        if transaction.value == VALUE_BUFFER and self._selected_register == 0x45:
            address, self.pending = struct.unpack("<II", transaction.data)
            assert address == 0x00820000
            assert self.offset + self.pending <= len(self.raw)
            self.streams.append(self.pending)
        return super()._handle_control(transaction)

    def _bulk_in_bytes(self, size: int) -> bytes:
        assert 0 < size <= self.pending
        if self.cancel is not None:
            self.cancel.set()
            size = min(size, 2)
        data = self.raw[self.offset : self.offset + size]
        self.offset += size
        self.pending -= size
        return data


@pytest.fixture
def capture(tmp_path, monkeypatch):
    transport = ScanWire()
    positions = []
    monkeypatch.setattr(lamp_gl842, "wait_for_warmup", lambda *_args: None)
    monkeypatch.setattr(session_gl842, "prepare_image_origin", lambda _asic, **_kw: positions.append("origin"))

    def park(_asic, *, max_half_steps):
        positions.append(max_half_steps)
        transport.at_home = True

    monkeypatch.setattr(session_gl842, "return_home", park)
    with Scanner.open_fake(MODEL_7200, transport, calib_cache=tmp_path / "calib.json") as scanner:
        scanner._handle.info = replace(scanner._handle.info, bcd_device=0x0306)
        yield scanner, transport, positions


@pytest.mark.parametrize("apply_calib", [False, True])
def test_native_greyscale_reads_green_only_and_aligns_with_the_colour_scan(capture, monkeypatch, apply_calib):
    scanner, transport, positions = capture
    scanner.asic._initialized = True
    geometry = compute_geometry(3600, model=MODEL_7200, area=_AREA, preview_resolution=900)
    requested_calibrations = []

    def host_calib(window, **kwargs):
        requested_calibrations.append((window, kwargs))
        dark = np.zeros((geometry.pixels, 3), dtype=np.uint16)
        white = np.tile(np.array([32000, 64000, 16000], dtype=np.uint16), (geometry.pixels, 1))
        return SimpleNamespace(dark=dark, white=white)

    monkeypatch.setattr(scanner.calibrator, "ensure_host_calib", host_calib)
    assert scanner.supports_native_gray(3600)
    assert not scanner.supports_native_gray(1800)
    gray = scanner.scan(mode="gray", geometry=geometry, apply_calib=apply_calib)
    gray_bytes = sum(transport.streams)
    transport.streams.clear()
    colour = scanner.scan(geometry=geometry, apply_calib=apply_calib)

    gray_rows = geometry.lines + geometry.leading_lines + geometry.shift_g
    gray_line_bytes = geometry.line_bytes // 3
    assert transport.captures == [
        (0x5A, gray_rows, gray_line_bytes),
        (0x62, geometry.optical_line_count, geometry.line_bytes),
    ]
    assert gray_bytes == gray_rows * gray_line_bytes
    assert sum(transport.streams) == geometry.total_bytes
    assert gray.gray.shape == (geometry.lines, geometry.pixels)
    np.testing.assert_array_equal(gray.gray, colour.rgb[:, :, 1])
    assert positions == [
        "origin",
        geometry.starty * 2 + gray_rows * 2 + 256,
        "origin",
        geometry.starty * 2 + geometry.optical_line_count * 2 + 256,
    ]
    assert requested_calibrations == (
        [(geometry, {"method": "transparency", "mode": "color"})] * 2 if apply_calib else []
    )


@pytest.mark.parametrize(
    ("revision", "scan_options", "error"),
    [
        (0, {"resolution": 3600, "mode": "gray"}, ValueError),
        (0x0306, {"resolution": 1800, "mode": "gray"}, ValueError),
        (0x0306, {"resolution": 3600, "mode": "gray", "negative_colour_enhancement": True}, ValueError),
        (0x0306, {"resolution": 3600, "mode": "gray", "multi_exposure": True}, NotImplementedError),
        (0x0306, {"resolution": 3600, "mode": "gray", "infrared": True}, ValueError),
        (0x0306, {"resolution": 3600, "mode": "gray", "single_pass_exposure": 16000}, NotImplementedError),
    ],
)
def test_unsupported_greyscale_requests_do_not_touch_usb(capture, revision, scan_options, error):
    scanner, transport, _ = capture
    scanner._handle.info = replace(scanner._handle.info, bcd_device=revision)
    with pytest.raises(error):
        scanner.scan(**scan_options, apply_calib=False)
    assert not transport.transactions


@pytest.mark.parametrize("enabled", [False, True])
def test_native_greyscale_obeys_the_experimental_scan_gate(monkeypatch, tmp_path, enabled):
    if enabled:
        monkeypatch.setenv("PYOPTICFILM_EXPERIMENTAL_7200", "1")
    else:
        monkeypatch.delenv("PYOPTICFILM_EXPERIMENTAL_7200", raising=False)
    handle = FakeDeviceHandle.for_model(MODEL_7200)
    handle.info = replace(handle.info, bcd_device=0x0306)
    transport = ScanWire()
    monkeypatch.setattr(lamp_gl842, "wait_for_warmup", lambda *_args: None)
    monkeypatch.setattr(session_gl842, "prepare_image_origin", lambda _asic, **_kw: None)
    monkeypatch.setattr(session_gl842, "return_home", lambda _asic, **_kw: None)

    with Scanner(handle, GenesysUsbProtocol(transport), calib_cache=tmp_path / "calib.json") as scanner:
        assert scanner.supports_native_gray(3600) is enabled
        if enabled:
            scanner.asic._initialized = True
            image = scanner.scan(resolution=3600, area=_AREA, mode="gray", apply_calib=False)
            assert image.gray is not None
            assert len(transport.captures) == 1
        else:
            with pytest.raises(ValueError, match="experimental scanning enabled"):
                scanner.scan(resolution=3600, area=_AREA, mode="gray", apply_calib=False)
            with pytest.raises(ValueError, match="experimental scanning enabled"):
                scanner.calibrate(resolution=3600, mode="gray", force=True)
            assert not transport.transactions


def test_explicit_greyscale_calibration_returns_a_shared_rgb_calibration(capture, monkeypatch):
    scanner, _, _ = capture
    geometry = compute_geometry(3600, model=MODEL_7200, area=_AREA)
    dark = (300, 400, 500)
    white = (25000, 30000, 35000)
    captured_references = []

    def analogue(asic, *, film):
        frontend = AfeFrontend(offsets=(250, 1, 255), gains=(20, 10, 30))
        asic.apply_afe_frontend(frontend)
        return frontend

    def reference(_session, window, *, method, lamp_on, start_motor):
        assert method == "transparency"
        assert window.channels == 3
        captured_references.append((lamp_on, start_motor))
        columns = window.line_bytes // 6
        samples = np.asarray(white if lamp_on else dark, dtype="<u2")
        return np.tile(samples, (window.optical_line_count, columns, 1)).tobytes()

    monkeypatch.setattr(calib_gl842, "calibrate_parked", analogue)
    monkeypatch.setattr(session_gl842.Gl842ScanSession, "acquire_raw", reference)
    gray_entry = scanner.calibrate(mode="gray", geometry=geometry, force=True)
    colour_entry = scanner.calibrate(mode="color", geometry=geometry)

    assert gray_entry.resolution == 3600
    assert captured_references == [(False, False), (True, True)]
    np.testing.assert_array_equal(gray_entry.dark, np.tile(dark, (geometry.pixels, 1)))
    np.testing.assert_array_equal(gray_entry.white, np.tile(white, (geometry.pixels, 1)))
    np.testing.assert_array_equal(colour_entry.dark, gray_entry.dark)
    np.testing.assert_array_equal(colour_entry.white, gray_entry.white)


@pytest.mark.parametrize(
    ("revision", "dpi", "geometry_dpi"),
    [(0, 3600, None), (0x0306, 1800, None), (0x0306, 3600, 1800)],
)
def test_explicit_greyscale_calibration_checks_effective_dpi_and_revision_before_usb(
    capture, revision, dpi, geometry_dpi
):
    scanner, transport, _ = capture
    scanner._handle.info = replace(scanner._handle.info, bcd_device=revision)
    geometry = compute_geometry(geometry_dpi, model=MODEL_7200) if geometry_dpi is not None else None
    with pytest.raises(ValueError, match="Native greyscale requires"):
        scanner.calibrate(mode="gray", resolution=dpi, geometry=geometry, force=True)
    assert not transport.transactions


@pytest.mark.parametrize("mode", ["color", "gray"])
def test_explicit_one_channel_geometry_does_not_bypass_the_normal_window_checks(capture, mode):
    scanner, transport, _ = capture
    window = compute_geometry(3600, model=MODEL_7200, area=_AREA)
    with pytest.raises(ScanError, match="window"):
        scanner.scan(
            mode=mode,
            geometry=replace(window, channels=1, line_bytes=window.line_bytes // 3),
            apply_calib=False,
        )
    assert not transport.transactions


def test_cancelling_a_greyscale_scan_clears_the_fifo_and_parks(capture):
    scanner, transport, positions = capture
    scanner.asic._initialized = True
    transport.cancel = Event()
    with pytest.raises(ScanCancelled):
        scanner.scan(resolution=3600, area=_AREA, mode="gray", cancel=transport.cancel, apply_calib=False)
    assert transport.aborted == 1
    assert len(positions) == 2
    assert transport.registers[0x01] & 1 == 0
    assert transport.registers[0x02] == 0
    assert transport.at_home
