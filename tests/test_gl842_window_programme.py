# SPDX-License-Identifier: GPL-3.0-or-later
"""Exercise emitted 7200 windows and the native FIFO with a simulated scanner."""

from __future__ import annotations

import struct
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from pyopticfilm.asic import origin_gl842
from pyopticfilm.asic.gl842 import Gl842
from pyopticfilm.device.model_7200 import MODEL_7200
from pyopticfilm.exceptions import AsicError, MotorTimeoutError, ScanCancelled, ScanError, UsbError
from pyopticfilm.scan import lamp_gl842, session_gl842
from pyopticfilm.scan.calibrate import Calibrator
from pyopticfilm.scan.geometry import compute_geometry
from pyopticfilm.scan.session_gl842 import Gl842ScanSession
from pyopticfilm.scanner import Scanner
from pyopticfilm.usb.fake import MockScannerTransport
from pyopticfilm.usb.protocol import VALUE_BUFFER, GenesysUsbProtocol


class CaptureTransport(MockScannerTransport):
    """Serve RGB16 from the width and row count programmed by the session."""

    def __init__(self) -> None:
        super().__init__(registers=MODEL_7200.boot_register_map())
        self.pending = 0
        self.image_blocks: list[int] = []
        self.scans: list[dict[int, int]] = []
        self.motor_starts: list[int] = []
        self.cancel_on_data: Event | None = None

    def value(self, address: int, size: int) -> int:
        return int.from_bytes(bytes(self.registers[address + i] for i in range(size)), "big")

    def _after_register_write(self, addr, value):
        super()._after_register_write(addr, value)
        if addr == 0x0F and value == 1:
            self.motor_starts.append(self.value(0x02, 1))
        if addr == 0x0F and self.registers[0x01] & 1:
            self.scans.append(dict(self.registers))
            assert bool(self.value(0x02, 1) & 0x10) == bool(value)
            for address, byte in zip((0x48, 0x49, 0x4A), self.value(0x3D, 3).to_bytes(3, "big"), strict=True):
                self.registers[address] = byte
            self.feed_finished = True
            self.motor_enabled = False
            self._sync_status()

    def _handle_control(self, txn):
        if txn.value == VALUE_BUFFER and self._selected_register == 0x45:
            addr, size = struct.unpack("<II", txn.data)
            assert addr == 0x00820000
            assert self.pending == 0
            self.pending = size
            self.image_blocks.append(size)
        return super()._handle_control(txn)

    def _bulk_in_bytes(self, size):
        assert 0 < size <= self.pending
        self.pending -= size
        if self.cancel_on_data is not None:
            self.cancel_on_data.set()
        return (12000).to_bytes(2, "little") * (size // 2)


@pytest.fixture(autouse=True)
def _skip_real_lamp_wait(monkeypatch):
    monkeypatch.setattr(lamp_gl842, "wait_for_warmup", lambda _ignited_at, _cancel: None)


@pytest.mark.parametrize("at_home", [False, True])
def test_7200_home_checks_position_without_starting_motion(monkeypatch, at_home):
    transport = MockScannerTransport(at_home=at_home)
    asic = Gl842(GenesysUsbProtocol(transport), MODEL_7200)
    asic._initialized = True
    monkeypatch.setattr(asic, "read_status_reliable", asic.read_status)

    def unexpected_write(address, value):
        pytest.fail(f"Home check tried to write register {address:#04x} to {value:#04x}")

    monkeypatch.setattr(transport, "_after_register_write", unexpected_write)
    if at_home:
        asic.home()
    else:
        with pytest.raises(AsicError, match="Park the OpticFilm 7200 carriage"):
            asic.home()
    assert transport.at_home is at_home


def test_3600_integrated_window_programmes_feed_and_acceleration():
    transport = CaptureTransport()
    asic = Gl842(GenesysUsbProtocol(transport), MODEL_7200)
    geometry = compute_geometry(3600, model=MODEL_7200)
    session = Gl842ScanSession(asic)

    session._configure(geometry)
    assert transport.value(0x02, 1) == 0
    session._begin_scan()

    assert transport.value(0x3D, 3) == 7448
    assert transport.value(0x25, 3) == 3708
    assert transport.value(0x30, 2) == 218
    assert transport.value(0x32, 2) == 10422
    assert transport.value(0x35, 3) == 5102 * 6
    assert transport.value(0x21, 1) == 2
    assert transport.value(0x5F, 1) == 101
    assert transport.value(0x02, 1) == 0x58
    session._end_scan()


@pytest.mark.parametrize("enhanced", [False, True])
def test_7200_scan_reads_gl842_fifo_and_keeps_raw_levels(monkeypatch, enhanced):
    transport = CaptureTransport()
    positions = []
    monkeypatch.setattr(session_gl842, "prepare_image_origin", lambda _asic, **_: positions.append("origin"))
    monkeypatch.setattr(session_gl842, "return_home", lambda _asic, **_: positions.append("home"))

    area = (0.111, 0.17, 0.18, 0.23)
    geometry = compute_geometry(3600, model=MODEL_7200, area=area, preview_resolution=900)
    with Scanner.open_fake(MODEL_7200, transport) as scanner:
        scanner._handle.info = replace(scanner._handle.info, bcd_device=0x0306)
        scanner.asic._initialized = True
        image = scanner.scan(
            resolution=3600, area=area, preview_resolution=900, apply_calib=False,
            negative_colour_enhancement=enhanced,
        )

    registers = transport.scans[-1]
    period = registers[0x38] << 8 | registers[0x39]
    words = [registers[addr] << 8 | registers[addr + 1] for addr in (0x10, 0x12, 0x14)]
    exposure = [(period - word) << (registers[0x1C] & 7) for word in words]
    assert exposure == ([14850, 29700, 59400] if enhanced else [15950] * 3)
    assert image.rgb.shape == (geometry.lines, geometry.pixels, 3)
    np.testing.assert_array_equal(image.rgb, np.uint16(12000))
    assert positions == ["origin", "home"]
    assert len(transport.image_blocks) > 1
    assert sum(transport.image_blocks) == geometry.total_bytes
    assert transport.pending == 0


@pytest.mark.parametrize(
    ("dpi", "calib", "reason"),
    [(1800, False, "3600 dpi"), (3600, True, "shading"), (3600, False, "USB revision")],
)
def test_7200_enhancement_rejects_unsupported_jobs_before_capture(dpi, calib, reason):
    transport = CaptureTransport()
    with Scanner.open_fake(MODEL_7200, transport) as scanner:
        with pytest.raises(ValueError, match=reason):
            scanner.scan(resolution=dpi, negative_colour_enhancement=True, apply_calib=calib)
        assert not scanner.asic._initialized
    assert not transport.scans


def test_7200_returns_to_standard_exposure_after_an_enhanced_scan(monkeypatch):
    transport = CaptureTransport()
    monkeypatch.setattr(session_gl842, "prepare_image_origin", lambda _asic, **_: None)
    monkeypatch.setattr(session_gl842, "return_home", lambda _asic, **_: None)
    area = (0.1, 0.1, 0.2, 0.2)
    with Scanner.open_fake(MODEL_7200, transport) as scanner:
        scanner._handle.info = replace(scanner._handle.info, bcd_device=0x0306)
        scanner.asic._initialized = True
        scanner.scan(resolution=3600, area=area, apply_calib=False, negative_colour_enhancement=True)
        scanner.scan(resolution=3600, area=area, apply_calib=False)

    enhanced, standard = transport.scans
    assert enhanced[0x1C] & 7 == 1
    assert standard[0x1C] & 7 == 0
    assert standard[0x38] << 8 | standard[0x39] == 26958
    for address in (0x10, 0x12, 0x14):
        assert standard[address] << 8 | standard[address + 1] == 11008


@pytest.mark.parametrize("bad_field", ["line_bytes", "starty", "pixel_endx", "optical_line_count"])
def test_7200_invalid_geometry_never_starts_calibration_or_motion(monkeypatch, bad_field):
    transport = CaptureTransport()
    geometry = compute_geometry(3600, model=MODEL_7200)
    invalid = {
        "line_bytes": geometry.line_bytes + 6,
        "starty": -1,
        "pixel_endx": geometry.pixel_endx + 2,
        "optical_line_count": geometry.optical_line_count * 2,
    }

    def unexpected_step(*_a, **_kw):
        pytest.fail("Invalid geometry reached calibration or motor preparation")

    monkeypatch.setattr(session_gl842, "prepare_image_origin", unexpected_step)
    monkeypatch.setattr(Calibrator, "ensure_host_calib", unexpected_step)
    with Scanner.open_fake(MODEL_7200, transport) as scanner:
        scanner.asic._initialized = True
        with pytest.raises(ScanError, match="window"):
            scanner.scan(geometry=replace(geometry, **{bad_field: invalid[bad_field]}))
    assert not transport.scans


@pytest.fixture
def calibration_capture(tmp_path, monkeypatch):
    elapsed = 0.0

    def sleep(seconds):
        nonlocal elapsed
        elapsed += seconds

    clock = SimpleNamespace(monotonic=lambda: elapsed, sleep=sleep)
    monkeypatch.setattr(origin_gl842, "time", clock)
    monkeypatch.setattr(session_gl842, "time", clock)
    monkeypatch.setattr(lamp_gl842, "time", clock)
    transport = CaptureTransport()
    asic = Gl842(GenesysUsbProtocol(transport), MODEL_7200)
    session = Gl842ScanSession(asic)
    calibrator = Calibrator(asic, model=MODEL_7200, cache_path=tmp_path / "calib.json")
    window = compute_geometry(3600, model=MODEL_7200)
    reference = calibrator._calib_geometry_for(window, method="transparency")
    return session, transport, reference


def test_3600_white_reference_uses_full_strip_and_one_shallow_feed(calibration_capture, monkeypatch):
    session, transport, reference = calibration_capture
    moves = []

    def simulated_reference(_asic, *, repeats, **_kw):
        moves.append(repeats)
        return 232 * repeats

    monkeypatch.setattr(session_gl842, "move_to_reference", simulated_reference)
    monkeypatch.setattr(session_gl842, "return_home", lambda _asic, *, max_half_steps: moves.append(max_half_steps))

    data = session.acquire_raw(reference, method="transparency", lamp_on=True, start_motor=True)

    assert moves == [1, 1304]
    assert transport.value(0x3D, 3) == 1
    assert transport.value(0x30, 2) == 20
    assert transport.value(0x32, 2) == 10422
    assert transport.image_blocks == [len(data)]
    assert len(data) == 307 * 5201 * 6
    assert transport.scans[0][0x02] & 0x10
    assert transport.scans[0][0x03] & 0x10


def test_3600_dark_reference_reads_full_strip_while_parked(calibration_capture):
    session, transport, reference = calibration_capture
    session.asic.lamp_on()
    initial_lamp_control = transport.value(0x03, 1)

    data = session.acquire_raw(reference, method="transparency", lamp_on=False, start_motor=False)

    assert len(data) == 307 * 5201 * 6
    assert transport.image_blocks == [len(data)]
    assert transport.value(0x30, 2) == 20
    assert transport.value(0x32, 2) == 10422
    assert transport.scans[0][0x03] & 0x10 == 0
    assert transport.scans[0][0x02] == 0
    assert transport.motor_starts == []
    assert transport.at_home
    assert transport.value(0x03, 1) == initial_lamp_control
    assert session.asic.lamp_warmup_started


def test_3600_dark_reference_refuses_to_start_away_from_home(calibration_capture):
    session, transport, reference = calibration_capture
    transport.at_home = False

    with pytest.raises(MotorTimeoutError, match="home switch"):
        session.acquire_raw(reference, method="transparency", lamp_on=False, start_motor=False)

    assert transport.scans == []
    assert transport.motor_starts == []


def test_3600_dark_reference_refuses_data_if_the_home_switch_clears(calibration_capture):
    session, transport, reference = calibration_capture
    session.asic.lamp_on()
    initial_lamp_control = transport.value(0x03, 1)

    def clear_home_after_transfer(_fraction):
        transport.at_home = False

    with pytest.raises(MotorTimeoutError, match="home switch"):
        session.acquire_raw(
            reference, method="transparency", lamp_on=False, start_motor=False, progress=clear_home_after_transfer
        )

    assert transport.image_blocks == [307 * 5201 * 6]
    assert transport.motor_starts == []
    assert transport.value(0x01, 1) & 1 == 0
    assert transport.value(0x02, 1) == 0
    assert transport.value(0x03, 1) == initial_lamp_control


@pytest.mark.parametrize("error", [ScanCancelled, UsbError])
def test_3600_dark_reference_stops_and_restores_lamp_on_failure(calibration_capture, monkeypatch, error):
    session, transport, reference = calibration_capture
    session.asic.lamp_on()
    initial_lamp_control = transport.value(0x03, 1)
    cancel = Event()
    read = transport._bulk_in_bytes

    def interrupt_transfer(size):
        transport.at_home = False
        if error is UsbError:
            raise UsbError("Interrupted dark reference transfer")
        cancel.set()
        return read(size)

    monkeypatch.setattr(transport, "_bulk_in_bytes", interrupt_transfer)
    with pytest.raises(error):
        session.acquire_raw(reference, method="transparency", lamp_on=False, start_motor=False, cancel=cancel)

    assert transport.aborted == 1
    assert transport.motor_starts == []
    assert transport.value(0x01, 1) & 1 == 0
    assert transport.value(0x02, 1) == 0
    assert transport.value(0x03, 1) == initial_lamp_control


def test_7200_cancel_stops_fifo_and_parks(monkeypatch):
    transport = CaptureTransport()
    cancel = Event()
    transport.cancel_on_data = cancel
    poses = []
    monkeypatch.setattr(session_gl842, "prepare_image_origin", lambda _asic, **_: poses.append("origin"))
    monkeypatch.setattr(session_gl842, "return_home", lambda _asic, **_: poses.append("home"))

    with Scanner.open_fake(MODEL_7200, transport) as scanner:
        scanner.asic._initialized = True
        with pytest.raises(ScanCancelled):
            scanner.scan(resolution=3600, area=(0.111, 0.17, 0.5, 0.23), apply_calib=False, cancel=cancel)

    assert poses == ["origin", "home"]
    assert transport.aborted == 1
    assert transport.value(0x01, 1) & 1 == 0
    assert transport.value(0x02, 1) & 0x10 == 0
