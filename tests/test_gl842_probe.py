# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import struct
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from pyopticfilm.asic.gl842 import Gl842
from pyopticfilm.device.model_7200 import MODEL_7200
from pyopticfilm.exceptions import CalibrationError, ScanCancelled, UsbError
from pyopticfilm.scan import calib_gl842, lamp_gl842, probe_gl842
from pyopticfilm.scan.calib_gl128 import AfeFrontend
from pyopticfilm.usb.fake import FakeUsbTransport
from pyopticfilm.usb.protocol import VALUE_BUFFER, GenesysUsbProtocol


class ParkedTransport(FakeUsbTransport):
    def __init__(self):
        super().__init__(registers=MODEL_7200.boot_register_map() | {0x02: 0x10, 0x03: 0xAF, 0x04: 0x22})
        self.frontend = {}
        self.capture_frontends: list[dict[int, int]] = []
        self.capture_lamp_power: list[bool] = []
        self.lamp_transitions: list[bool] = []
        self.white_levels: list[tuple[int, int, int]] = []
        self.black_responds_to_offset = False
        self.announced = 0
        self.empty_read = False
        self.stall_fifo = False
        self.unstable_lamp = False

    def _after_register_write(self, addr, value):
        if addr == 0x3B:
            self.frontend[self.registers[0x51]] = self.registers[0x3A] << 8 | value
        if addr == 0x03:
            lamp_on = bool(value & 0x10)
            if lamp_on != bool(self.registers[0x41] & 0x04):
                self.lamp_transitions.append(lamp_on)
            self.registers[0x41] = (self.registers[0x41] & ~0x04) | (0x04 if value & 0x10 else 0)
        if addr == 0x02:
            assert value == 0
        if addr == 0x0F:
            assert value == 0 and self.registers[0x02] == 0
            assert self.registers[0x01] & 1
            if self.stall_fifo:
                return
            width = self.registers[0x36] * 256 + self.registers[0x37]
            self.registers[0x41] &= ~0x40
            self.registers[0x44] = 1
            lamp_on = bool(self.registers[0x03] & 0x10)
            if lamp_on:
                level = 33000
                if self.unstable_lamp and len(self.capture_frontends) % 2 == 0:
                    level = 1200
                rgb = self.white_levels.pop(0) if self.white_levels else (level, level + 1, level + 2)
                levels = np.tile(rgb, (5201, 1)).astype("<u2")
                levels[:99] = 230
            else:
                levels = np.full((5201, 3), 230, dtype="<u2")
            # The shielded sites measure sensor black even under illumination.
            if self.black_responds_to_offset:
                levels[:16] = [200 + 16 * self.frontend[index] for index in range(5, 8)]
            else:
                levels[:16] = np.arange(48).reshape(16, 3) + 200
            self.capture_lamp_power.append(lamp_on)
            self.capture_frontends.append(self.frontend.copy())
            line = levels.tobytes()
            assert len(line) == width
            self.bulk_in_queue[:] = [line[:702], line[702:]]
            self.announced = 0
        if addr == 0x01 and not value & 1:
            self.registers[0x41] |= 0x40
            self.registers[0x44] = 0
            self.bulk_in_queue.clear()

    def _handle_control(self, txn):
        if txn.value == VALUE_BUFFER:
            assert self._selected_register == 0x45
            address, self.announced = struct.unpack("<II", txn.data)
            assert address == 0x00820000
            assert self.announced == sum(map(len, self.bulk_in_queue))
        return super()._handle_control(txn)

    def bulk_read(self, size, *, timeout_ms=None):
        assert 0 < size <= self.announced
        if self.empty_read:
            self.empty_read = False
            return b""
        line = super().bulk_read(size, timeout_ms=timeout_ms)
        self.announced -= len(line)
        return line


@pytest.fixture
def clock(monkeypatch):
    elapsed = 0.0

    def advance(seconds):
        nonlocal elapsed
        elapsed += seconds

    clock = SimpleNamespace(monotonic=lambda: elapsed, sleep=advance)
    monkeypatch.setattr(probe_gl842, "time", clock)
    monkeypatch.setattr(lamp_gl842, "time", clock)
    return clock


@pytest.fixture
def parked(clock):
    transport = ParkedTransport()
    return Gl842(GenesysUsbProtocol(transport), MODEL_7200), transport


def test_stationary_probe_reads_shielded_black_and_stable_white_with_the_lamp_on(parked):
    asic, transport = parked
    original = transport.registers.copy()
    transport.white_levels[:] = [(33000, 33001, 33002), (1200, 1201, 1202)]

    with probe_gl842.parked_reference(asic) as sample:
        black = sample(False)
        white = sample(True)
        black_after_white = sample(False)
        next_white = sample(True)

    np.testing.assert_array_equal(black, np.arange(48, dtype=np.uint16).reshape(16, 3) + 200)
    np.testing.assert_array_equal(white, np.tile((33000, 33001, 33002), (5102, 1)))
    np.testing.assert_array_equal(next_white, white)
    np.testing.assert_array_equal(black_after_white, black)
    assert transport.capture_lamp_power == [True] * 6
    assert transport.lamp_transitions == [True, False]
    assert transport.registers == original | {0x02: 0, 0x0F: 0, 0x44: 0}


def test_stationary_probe_rejects_a_reference_that_never_stabilises(parked):
    asic, transport = parked
    transport.unstable_lamp = True
    with pytest.raises(CalibrationError, match="did not stabilise"), probe_gl842.parked_reference(asic) as sample:
        sample(True)
    assert transport.registers[0x03] == 0xAF


def test_stationary_probe_recovers_from_empty_usb_read(parked):
    asic, transport = parked
    transport.empty_read = True
    with pytest.raises(UsbError, match="empty"), probe_gl842.parked_reference(asic) as sample:
        sample(True)

    assert transport.registers[0x01] == MODEL_7200.boot_register_map()[0x01]
    assert transport.registers[0x02] == 0
    assert transport.registers[0x03] == 0xAF
    with probe_gl842.parked_reference(asic) as sample:
        assert sample(False).shape == (16, 3)


def test_stationary_probe_clears_scan_when_fifo_stalls(parked):
    asic, transport = parked
    transport.stall_fifo = True
    original_scan = transport.registers[0x01]

    with pytest.raises(CalibrationError, match="did not produce"), probe_gl842.parked_reference(asic) as sample:
        sample(True)

    assert transport.registers[0x01] == original_scan
    assert transport.registers[0x03] == 0xAF
    assert transport.announced == 0
    with pytest.raises(CalibrationError, match="reference is closed"):
        sample(True)


def test_stationary_probe_checks_home_before_programming_registers(parked):
    asic, transport = parked
    transport.registers[0x41] &= ~0x08
    original = transport.registers.copy()

    with pytest.raises(CalibrationError, match="idle at home"), probe_gl842.parked_reference(asic):
        pytest.fail("Unparked probe accepted")

    assert transport.registers == original


@pytest.mark.parametrize("film", ["negative", "positive"])
def test_fresh_calibration_records_the_illuminated_line_at_its_capture_settings(parked, clock, film):
    asic, transport = parked
    transport.black_responds_to_offset = True
    asic.lamp_on()
    calibrated = calib_gl842.calibrate_parked(asic, film=film)
    reference = asic.parked_white
    assert reference is not None
    frontend, means = reference

    # Each offset pair brackets the white readings used to choose the gains.
    initial_low, initial_high, *white_reads, final_low, final_high = transport.capture_frontends
    for low, high in ((initial_low, initial_high), (final_low, final_high)):
        assert tuple(low[i] for i in range(5, 8)) == (128, 128, 128)
        assert tuple(high[i] for i in range(5, 8)) == (255, 255, 255)
    assert white_reads
    assert all(tuple(registers[i] for i in range(2, 5)) == frontend.gains == (0, 0, 0) for registers in white_reads)
    assert all(tuple(registers[i] for i in range(5, 8)) == frontend.offsets for registers in white_reads)
    assert means == (33000.0, 33001.0, 33002.0)
    assert all(transport.capture_lamp_power)
    assert transport.lamp_transitions == [True]

    before_check = clock.monotonic()
    before_check_reads = len(transport.capture_frontends)
    check = calib_gl842.check_parked_white(asic, reference)
    assert check == calib_gl842.WhiteCheck(means, means, stable=True, matches=True)
    assert clock.monotonic() - before_check < lamp_gl842.A11_WARMUP_SECONDS
    assert transport.capture_frontends[before_check_reads:] == [white_reads[-1]] * 2
    assert transport.lamp_transitions == [True]
    assert tuple(transport.frontend[i] for i in range(2, 5)) == calibrated.gains
    assert tuple(transport.frontend[i] for i in range(5, 8)) == calibrated.offsets


def test_white_check_can_confirm_stability_without_a_valid_baseline(parked, monkeypatch):
    asic, transport = parked
    transport.black_responds_to_offset = True
    read_line = probe_gl842._read_line

    def read_with_one_saturated_sample(protocol, cancel):
        line = read_line(protocol, cancel)
        line[99, 2] = 65535
        return line

    asic.lamp_on()
    with monkeypatch.context() as patch:
        patch.setattr(probe_gl842, "_read_line", read_with_one_saturated_sample)
        calib_gl842.calibrate_parked(asic, film="negative")
    reference = asic.parked_white
    assert reference is not None
    frontend, means = reference

    # A single saturated sample does not saturate the A11 group mean used to set gain.
    assert means is None
    assert frontend.gains == (0, 0, 0)
    check = calib_gl842.check_parked_white(asic, reference)
    expected = (33000.0, 33001.0, 33002.0)
    assert check == calib_gl842.WhiteCheck(expected, expected, stable=True, matches=False)
    assert all(
        tuple(registers[i] for i in range(5, 8)) == frontend.offsets for registers in transport.capture_frontends[-2:]
    )


@pytest.mark.parametrize(
    ("white_levels", "first", "second", "stable"),
    [
        # Equal RGB total despite colour drift.
        ([(30200, 29800, 30000)] * 2, (30200.0, 29800.0, 30000.0), (30200.0, 29800.0, 30000.0), True),
        # Both readings are close to the baseline but unstable.
        (
            [(29900, 30000, 30000), (30100, 30000, 30000)],
            (29900.0, 30000.0, 30000.0),
            (30100.0, 30000.0, 30000.0),
            False,
        ),
        ([(0, 30000, 30000), (30000, 30000, 30000)], None, (30000.0, 30000.0, 30000.0), False),
        ([(30000, 30000, 30000), (30000, 30000, 65535)], (30000.0, 30000.0, 30000.0), None, False),
    ],
    ids=["stable-colour-drift", "unstable-near-baseline", "missing-red", "saturated-blue"],
)
def test_white_check_distinguishes_stability_and_calibration_match(parked, white_levels, first, second, stable):
    asic, transport = parked
    transport.white_levels[:] = white_levels
    original = asic.frontend_for_scan(resolution=3600)
    unity = AfeFrontend(offsets=(250, 1, 255), gains=(0, 0, 0))

    check = calib_gl842.check_parked_white(asic, (unity, (30000.0, 30000.0, 30000.0)))
    assert check == calib_gl842.WhiteCheck(first, second, stable=stable, matches=False)
    assert len(transport.capture_frontends) == 2
    assert all(tuple(registers[i] for i in range(5, 8)) == unity.offsets for registers in transport.capture_frontends)
    assert tuple(transport.frontend[i] for i in range(5, 8)) == original.offsets
    assert transport.registers[0x03] == 0xAF


def test_white_check_preserves_usb_error_and_restores_frontend(parked):
    asic, transport = parked
    transport.empty_read = True
    original = asic.frontend_for_scan(resolution=3600)
    unity = AfeFrontend(offsets=(250, 1, 255), gains=(0, 0, 0))

    with pytest.raises(UsbError, match="empty"):
        calib_gl842.check_parked_white(asic, (unity, (30000.0, 30000.0, 30000.0)))

    assert tuple(transport.frontend[i] for i in range(5, 8)) == original.offsets
    assert transport.registers[0x03] == 0xAF


def test_white_check_preserves_the_original_disconnect_when_cleanup_fails(parked, monkeypatch):
    asic, transport = parked
    disconnected = False
    primary = UsbError("Device disconnected while reading the stationary line")
    control_msg = transport.control_msg
    unity = AfeFrontend(offsets=(250, 1, 255), gains=(0, 0, 0))

    def disconnect_on_read(size, *, timeout_ms=None):
        nonlocal disconnected
        disconnected = True
        raise primary

    def fail_after_disconnect(*args, **kwargs):
        if disconnected:
            raise UsbError("Device is disconnected")
        return control_msg(*args, **kwargs)

    monkeypatch.setattr(transport, "bulk_read", disconnect_on_read)
    monkeypatch.setattr(transport, "control_msg", fail_after_disconnect)
    with pytest.raises(UsbError) as failure:
        calib_gl842.check_parked_white(asic, (unity, (30000.0, 30000.0, 30000.0)))

    assert failure.value is primary
    assert any("clear the OpticFilm 7200 stationary scan" in note for note in primary.__notes__)
    assert any("restore the OpticFilm 7200 stationary probe registers" in note for note in primary.__notes__)


@pytest.mark.parametrize(
    ("fail_during", "error_type"),
    [("clear_scan", UsbError), ("restore_registers", UsbError), ("restore_registers", CalibrationError)],
)
def test_stationary_probe_surfaces_standalone_cleanup_failures(parked, monkeypatch, fail_during, error_type):
    asic, transport = parked
    original = transport.registers.copy()
    failure = error_type("Stationary probe cleanup write failed")
    next_failure = UsbError("Subsequent register write failed")
    write_register = asic.protocol.write_register
    failed = False

    def write(address, value, **kwargs):
        nonlocal failed
        clear_scan = value == 0x02 and transport.registers[0x01] & 1
        restore_registers = value == original[0x01]
        if address == 0x01 and not failed and (clear_scan if fail_during == "clear_scan" else restore_registers):
            failed = True
            raise failure
        if address == 0x36 and failed and fail_during == "restore_registers" and value == original[address]:
            raise next_failure
        write_register(address, value, **kwargs)

    monkeypatch.setattr(asic.protocol, "write_register", write)
    expected_error = UsbError if error_type is UsbError else ExceptionGroup
    with pytest.raises(expected_error) as raised, probe_gl842.parked_reference(asic) as sample:
        sample(True)

    if isinstance(raised.value, ExceptionGroup):
        assert raised.value.exceptions == (failure, next_failure)
    else:
        assert raised.value is failure
        if fail_during == "restore_registers":
            assert any("0x36" in note and str(next_failure) in note for note in failure.__notes__)
    assert transport.capture_frontends
    assert transport.registers[0x04] == original[0x04]
    assert transport.registers[0x03] == original[0x03]


def test_white_check_drains_the_announced_line_when_cancelled(parked, monkeypatch):
    asic, transport = parked
    original = asic.frontend_for_scan(resolution=3600)
    unity = AfeFrontend(offsets=(250, 1, 255), gains=(0, 0, 0))

    class VirtualCancel(Event):
        def wait(self, timeout=None):
            return self.is_set()

    cancel = VirtualCancel()
    bulk_read = transport.bulk_read

    def cancel_during_read(size, *, timeout_ms=None):
        data = bulk_read(size, timeout_ms=timeout_ms)
        cancel.set()
        return data

    monkeypatch.setattr(transport, "bulk_read", cancel_during_read)
    with pytest.raises(ScanCancelled):
        calib_gl842.check_parked_white(asic, (unity, (30000.0, 30000.0, 30000.0)), cancel)

    assert len(transport.capture_frontends) == 1
    assert transport.announced == 0
    assert tuple(transport.frontend[i] for i in range(5, 8)) == original.offsets
    assert transport.registers[0x03] == 0xAF
