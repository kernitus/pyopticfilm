# SPDX-License-Identifier: GPL-3.0-or-later
"""Exercise the original OpticFilm 7200 lamp lifecycle without waiting in real time."""

import pytest

from pyopticfilm.device.model_7200 import MODEL_7200
from pyopticfilm.exceptions import AsicError, ScanCancelled
from pyopticfilm.scan import lamp_gl842
from pyopticfilm.scanner import Scanner
from pyopticfilm.usb.fake import MockScannerTransport


class Clock:
    now = 100.0

    def __init__(self):
        self.delays = []

    def monotonic(self):
        return self.now

    def sleep(self, delay):
        self.delays.append(delay)
        self.now += delay


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(lamp_gl842, "time", clock)
    return clock


def test_warmup_waits_only_for_remaining_on_time_and_retains_power(clock):
    transport = MockScannerTransport(registers={0x03: 0xAF})
    with Scanner.open_fake(MODEL_7200, transport) as scanner:
        scanner.lamp_on()
        clock.now += 12
        scanner.warmup(home=False)
        scanner.warmup(home=False)

    assert clock.delays == [48]
    assert transport.registers[0x03] == 0x3F
    assert not transport.motor_enabled


def test_inherited_lamp_has_unknown_age_and_off_invalidates_elapsed_time(clock):
    transport = MockScannerTransport(registers={0x03: 0xBF})
    scanner = Scanner.open_fake(MODEL_7200, transport)

    scanner.warmup(home=False)
    scanner.lamp_off()
    scanner.warmup(home=False)
    scanner.close(keep_lamp=False)

    assert clock.delays == [60, 60]
    assert transport.registers[0x03] == 0x2F


def test_temporary_dark_reference_preserves_warmed_lamp(clock):
    transport = MockScannerTransport(registers={0x03: 0xAF})
    with Scanner.open_fake(MODEL_7200, transport) as scanner:
        scanner.warmup(home=False)
        with scanner.asic.preserve_lamp():
            scanner.asic.lamp_off()
            assert transport.registers[0x03] & 0x10 == 0
        scanner.warmup(home=False)

    assert clock.delays == [60]
    assert transport.registers[0x03] & 0x10


def test_context_failure_before_lamp_use_preserves_inherited_lamp(clock):
    transport = MockScannerTransport(registers={0x03: 0xBF})

    with pytest.raises(RuntimeError, match="broken setup"), Scanner.open_fake(MODEL_7200, transport):
        raise RuntimeError("broken setup")

    assert transport.registers[0x03] == 0xBF
    assert not clock.delays


def test_context_failure_after_lamp_use_switches_off(clock):
    transport = MockScannerTransport(registers={0x03: 0xAF})

    with pytest.raises(RuntimeError, match="failed capture"), Scanner.open_fake(MODEL_7200, transport) as scanner:
        scanner.lamp_on()
        raise RuntimeError("failed capture")

    assert transport.registers[0x03] == 0x2F
    assert not clock.delays


def test_failed_light_confirmation_restores_the_prior_control_register(clock):
    class DarkLamp(MockScannerTransport):
        def _status_byte(self):
            return super()._status_byte() & ~0x04

    transport = DarkLamp(registers={0x03: 0xAF})
    with Scanner.open_fake(MODEL_7200, transport) as scanner, pytest.raises(AsicError, match="lamp off"):
        scanner.warmup(home=False)

    assert clock.delays == [60]
    assert transport.registers[0x03] == 0xAF


def test_warmup_cancel_releases_wait(clock):
    class CancelDuringWait:
        def wait(self, delay):
            assert delay == 50
            clock.now += 3
            return True

    with pytest.raises(ScanCancelled, match="warming"):
        lamp_gl842.wait_for_warmup(clock.now - 10, CancelDuringWait())

    assert clock.now == 103
    assert not clock.delays
