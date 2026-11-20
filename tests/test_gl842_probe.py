# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import struct
from types import SimpleNamespace

import numpy as np
import pytest

from pyopticfilm.asic.gl842 import Gl842
from pyopticfilm.device.model_7200 import MODEL_7200
from pyopticfilm.exceptions import CalibrationError, UsbError
from pyopticfilm.scan import lamp_gl842, probe_gl842
from pyopticfilm.usb.fake import FakeUsbTransport
from pyopticfilm.usb.protocol import VALUE_BUFFER, GenesysUsbProtocol


class ParkedTransport(FakeUsbTransport):
    def __init__(self):
        super().__init__(registers=MODEL_7200.boot_register_map() | {0x02: 0x10, 0x03: 0xAF, 0x04: 0x22})
        self.white = []
        self.dark = []
        self.announced = 0
        self.empty_read = False
        self.stall_fifo = False
        self.unstable_lamp = False

    def _after_register_write(self, addr, value):
        if addr == 0x03:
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
            if self.registers[0x03] & 0x10:
                level = 1200 if not self.white else 33000
                if self.unstable_lamp and len(self.white) % 2 == 0:
                    level = 1200
                self.white.append(level)
                levels = np.tile((level, level + 1, level + 2), (5201, 1)).astype("<u2")
                levels[:99] = 230
                line = levels.tobytes()
            else:
                self.dark.append(width)
                levels = np.full((5201, 3), 230, dtype="<u2")
                levels[:16] = np.arange(48).reshape(16, 3) + 200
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
def parked(monkeypatch):
    elapsed = 0.0

    def advance(seconds):
        nonlocal elapsed
        elapsed += seconds

    clock = SimpleNamespace(monotonic=lambda: elapsed, sleep=advance)
    monkeypatch.setattr(probe_gl842, "time", clock)
    monkeypatch.setattr(lamp_gl842, "time", clock)
    transport = ParkedTransport()
    return Gl842(GenesysUsbProtocol(transport), MODEL_7200), transport


def test_stationary_probe_reads_shielded_dark_and_stable_white_and_restores_settings(parked):
    asic, transport = parked
    original = transport.registers.copy()

    with probe_gl842.parked_reference(asic) as sample:
        dark = sample(False)
        white = sample(True)
        next_white = sample(True)
        dark_after_white = sample(False)

    np.testing.assert_array_equal(dark, np.arange(48, dtype=np.uint16).reshape(16, 3) + 200)
    np.testing.assert_array_equal(white, np.tile((33000, 33001, 33002), (5102, 1)))
    np.testing.assert_array_equal(next_white, white)
    np.testing.assert_array_equal(dark_after_white, dark)
    assert len(transport.white) == 4
    assert len(transport.dark) == 2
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
