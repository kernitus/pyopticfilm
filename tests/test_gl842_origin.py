# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import struct
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import pytest

from pyopticfilm.asic import origin_gl842
from pyopticfilm.asic.gl842 import Gl842
from pyopticfilm.device.model_7200 import MODEL_7200
from pyopticfilm.exceptions import AsicError, MotorTimeoutError, ScanCancelled, UsbError
from pyopticfilm.usb.fake import FakeUsbTransport
from pyopticfilm.usb.protocol import REQUEST_BUFFER, VALUE_BUFFER, GenesysUsbProtocol


class MotionTransport(FakeUsbTransport):
    def __init__(self, *, motion_lamp=0x9F):
        super().__init__(registers=MODEL_7200.boot_register_map() | {0x01: 0x22, 0x02: 0, 0x03: 0xBF, 0x41: 0xCC})
        self.motion_lamp = motion_lamp
        self.moves = []
        self.tables = {}
        self.announced_table = None
        self.pending_move = 0
        self.short_write = False
        self.switch_obstructed = False
        self.ignore_feed_register = False
        self.cancel_in_motion = None
        self.feed_read_error = None
        self.reject_second_feed = False

    def _handle_control(self, txn):
        if txn.request == REQUEST_BUFFER and txn.value == VALUE_BUFFER:
            assert self._selected_register == 0x3C and txn.index == 0
            assert self.registers[0x02] == 0
            command, size = struct.unpack("<II", txn.data)
            assert command == 1
            address = self.registers[0x2A] << 12 | self.registers[0x2B] << 4
            self.announced_table = address, size
        return super()._handle_control(txn)

    def bulk_write(self, data, *, timeout_ms=None):
        address, size = self.announced_table
        assert len(data) == size
        self.tables[address] = bytes(data)
        written = super().bulk_write(data, timeout_ms=timeout_ms)
        return written - 1 if self.short_write else written

    def _after_register_write(self, addr, value):
        if self.ignore_feed_register and addr == 0x3F:
            self.registers[addr] = 0
        if addr == 0x01 and self.pending_move:
            self.pending_move = 0
            self.registers[0x41] &= ~0x01
            self.registers[0x40] = 0
        if addr != 0x0F or value != 1:
            return
        assert self.registers[0x01] == 0x02
        assert self.registers[0x03] == self.motion_lamp
        assert len(self.tables) == 5
        feed = int.from_bytes(bytes(self.registers[index] for index in (0x3D, 0x3E, 0x3F)), "big")
        motor = self.registers[0x02]
        if self.reject_second_feed and self.moves == [(0x18, 1)] and motor == 0x18:
            raise UsbError("Second feed start failed")
        self.moves.append((motor, feed))
        self.pending_move = motor
        self.registers[0x41] = (self.registers[0x41] & ~0x20) | 0x01
        self.registers[0x40] = 0x02
        if self.cancel_in_motion is not None:
            self.cancel_in_motion.set()

    def _before_register_read(self, addr):
        if addr == 0x4A and self.feed_read_error is not None:
            failure, self.feed_read_error = self.feed_read_error, None
            raise failure
        if addr != 0x41 or not self.pending_move:
            return
        if self.pending_move == 0x1C and self.switch_obstructed:
            return
        if self.pending_move == 0x18:
            self.registers[0x41] &= ~0x08
            self.registers[0x4A] = 1
        else:
            self.registers[0x41] |= 0x08
        self.registers[0x41] = (self.registers[0x41] | 0x20) & ~0x01
        self.registers[0x40] = 0
        self.pending_move = 0


@pytest.fixture
def clock(monkeypatch):
    elapsed = 0.0

    def advance(seconds):
        nonlocal elapsed
        elapsed += seconds

    clock = SimpleNamespace(monotonic=lambda: elapsed, sleep=advance)
    monkeypatch.setattr(origin_gl842, "time", clock)
    return clock


@pytest.fixture
def scanner(clock):
    transport = MotionTransport()
    return Gl842(GenesysUsbProtocol(transport), MODEL_7200), transport


@pytest.fixture
def off_home_scanner(clock):
    transport = MotionTransport(motion_lamp=0x1F)
    transport.registers.update({0x01: 0, 0x02: 0x78, 0x03: 0x3F, 0x41: 0xF4})
    asic = Gl842(GenesysUsbProtocol(transport), replace(MODEL_7200, scan_ready=True))
    asic._initialized = True
    return asic, transport


def test_home_recovers_with_one_short_reverse_move(off_home_scanner):
    asic, transport = off_home_scanner

    asic.home()
    asic.home()

    assert transport.moves == [(0x1C, 1073)]
    assert asic.read_status().is_at_home and asic.is_motor_stopped()
    assert transport.registers[0x02] == 0
    assert transport.registers[0x03] == 0x3F


def test_home_skips_motion_if_switch_engages_during_setup(off_home_scanner, monkeypatch):
    asic, transport = off_home_scanner
    bulk_write = transport.bulk_write

    def engage_switch(data, *, timeout_ms=None):
        written = bulk_write(data, timeout_ms=timeout_ms)
        transport.registers[0x41] |= 0x08
        return written

    monkeypatch.setattr(transport, "bulk_write", engage_switch)
    asic.home()

    assert transport.moves == []
    assert asic.read_status().is_at_home and asic.is_motor_stopped()
    assert transport.registers[0x02] == 0
    assert transport.registers[0x03] == 0x3F


@pytest.mark.parametrize("address, value", [(0x06, 0), (0x40, 0x02)])
def test_home_refuses_inactive_or_busy_scanner(off_home_scanner, address, value):
    asic, transport = off_home_scanner
    transport.registers[address] = value

    with pytest.raises(AsicError):
        asic.home()

    assert transport.moves == []
    assert transport.tables == {}
    assert transport.registers[address] == value
    assert transport.registers[0x02] == 0x78


def test_home_refuses_if_switch_cannot_be_read(off_home_scanner, monkeypatch):
    asic, transport = off_home_scanner
    read = transport._before_register_read

    def disconnected_switch(address):
        if address == 0x41:
            raise UsbError("Home status read failed")
        read(address)

    monkeypatch.setattr(transport, "_before_register_read", disconnected_switch)
    with pytest.raises(UsbError, match="Home status read failed"):
        asic.home()

    assert transport.moves == []
    assert transport.tables == {}
    assert transport.registers[0x02] == 0x78


def test_home_refuses_asynchronous_recovery(off_home_scanner):
    asic, transport = off_home_scanner

    with pytest.raises(AsicError):
        asic.home(wait=False)

    assert transport.moves == []
    assert transport.tables == {}
    assert transport.registers[0x02] == 0x78


@pytest.mark.parametrize("timeout_s", [0.0, -1.0, float("inf"), float("nan")])
def test_home_rejects_invalid_timeout(off_home_scanner, timeout_s):
    asic, transport = off_home_scanner

    with pytest.raises(ValueError):
        asic.home(timeout_s=timeout_s)

    assert transport.moves == []
    assert transport.tables == {}
    assert transport.registers[0x02] == 0x78


def test_home_uses_shorter_timeout_and_disarms(off_home_scanner, clock, monkeypatch):
    asic, transport = off_home_scanner
    transport.switch_obstructed = True
    write = transport._after_register_write
    read = transport._before_register_read
    switch_engages_at = None

    def start_move(address, value):
        nonlocal switch_engages_at
        write(address, value)
        if address == 0x0F and value == 1:
            switch_engages_at = clock.monotonic() + 1.0

    def read_switch(address):
        if switch_engages_at is not None and clock.monotonic() >= switch_engages_at:
            transport.switch_obstructed = False
        read(address)

    monkeypatch.setattr(transport, "_after_register_write", start_move)
    monkeypatch.setattr(transport, "_before_register_read", read_switch)
    with pytest.raises(MotorTimeoutError, match=r"[Pp]ark.*SANE") as timeout:
        asic.home(timeout_s=0.25)

    assert transport.moves == [(0x1C, 1073)]
    assert "GL842 reverse feed counter 0, programmed feed 1073" in timeout.value.__notes__
    assert transport.registers[0x02] == 0 and asic.is_motor_stopped()
    assert transport.registers[0x03] == 0x3F
    assert not asic.read_status().is_at_home


def test_home_disarms_without_retry_when_start_acknowledgement_is_lost(off_home_scanner, monkeypatch):
    asic, transport = off_home_scanner
    write = transport._after_register_write
    failure = UsbError("Reverse start acknowledgement lost")

    def lose_acknowledgement(address, value):
        write(address, value)
        if address == 0x0F and value == 1:
            raise failure

    monkeypatch.setattr(transport, "_after_register_write", lose_acknowledgement)
    with pytest.raises(AsicError, match=r"[Pp]ark.*SANE") as raised:
        asic.home()

    assert raised.value.__cause__ is failure
    assert transport.moves == [(0x1C, 1073)]
    assert transport.registers[0x02] == 0 and asic.is_motor_stopped()
    assert transport.registers[0x03] == 0x3F


def test_home_detects_switch_loss_when_normal_registers_are_restored(off_home_scanner, monkeypatch):
    asic, transport = off_home_scanner
    write = transport._after_register_write
    original_lamp = transport.registers[0x03]

    def restore_lamp(address, value):
        write(address, value)
        if address == 0x03 and value == original_lamp:
            transport.registers[0x41] &= ~0x08

    monkeypatch.setattr(transport, "_after_register_write", restore_lamp)
    with pytest.raises(MotorTimeoutError):
        asic.home()

    assert transport.moves == [(0x1C, 1073)]
    assert transport.registers[0x02] == 0 and asic.is_motor_stopped()
    assert not asic.read_status().is_at_home


def test_image_origin_reapproaches_switch_and_restores_registers(scanner):
    asic, transport = scanner
    saved = {addr: transport.registers[addr] for addr in (0x01, 0x02, 0x03, 0x04, 0x10, 0x2D, 0x3E, 0x3F)}

    origin_gl842.prepare_image_origin(asic)
    origin_gl842.prepare_image_origin(asic)

    assert transport.moves == [(0x18, 1), (0x1C, 1073)] * 2
    assert transport.registers[0x41] & 0x08 and asic.is_motor_stopped()
    assert {addr: transport.registers[addr] for addr in saved} == saved


def test_reference_approach_and_return_are_bounded(scanner):
    asic, transport = scanner
    assert origin_gl842.move_to_reference(asic, repeats=2) == 464
    assert transport.moves == [(0x18, 1), (0x18, 1)]
    assert not asic.read_status().is_at_home
    with pytest.raises(ValueError, match="Invalid.*travel bound"):
        origin_gl842.return_home(asic, max_half_steps=16001)
    assert len(transport.moves) == 2
    origin_gl842.return_home(asic, max_half_steps=1304)
    assert transport.moves[-1] == (0x1C, 1073)
    assert asic.read_status().is_at_home and asic.is_motor_stopped()


def test_blocked_home_switch_leaves_motor_disarmed(scanner):
    asic, transport = scanner
    transport.switch_obstructed = True

    with pytest.raises(MotorTimeoutError, match="reach the home switch") as timeout:
        origin_gl842.prepare_image_origin(asic)

    assert transport.moves == [(0x18, 1), (0x1C, 1073)]
    assert "GL842 reverse feed counter 1, programmed feed 1073" in timeout.value.__notes__
    assert transport.registers[0x02] == 0 and asic.is_motor_stopped()
    assert not asic.read_status().is_at_home
    assert transport.registers[0x03] == 0xBF


def test_cancellation_during_the_outward_feed_finishes_at_home(scanner):
    asic, transport = scanner
    cancel = Event()
    transport.cancel_in_motion = cancel

    with pytest.raises(ScanCancelled):
        origin_gl842.prepare_image_origin(asic, cancel)

    assert transport.moves == [(0x18, 1), (0x1C, 1073)]
    assert asic.read_status().is_at_home and asic.is_motor_stopped()


def test_uninitialised_or_busy_scanner_cannot_start_motion(scanner):
    asic, transport = scanner
    transport.registers[0x06] = 0
    with pytest.raises(AsicError, match="requires a warm idle scanner"):
        origin_gl842.prepare_image_origin(asic)
    transport.registers[0x06] = 0xB8
    transport.registers[0x40] = 1
    with pytest.raises(AsicError, match="requires a warm idle scanner"):
        origin_gl842.prepare_image_origin(asic)
    assert transport.moves == []
    assert transport.tables == {}


def test_ram_upload_failure_prevents_motor_start(scanner):
    asic, transport = scanner
    transport.short_write = True
    with pytest.raises(UsbError, match="Short legacy RAM write"):
        origin_gl842.prepare_image_origin(asic)
    assert transport.moves == []
    assert transport.registers[0x02] == 0 and asic.read_status().is_at_home


def test_rejects_unapplied_feed_limit_before_arming_the_motor(scanner):
    asic, transport = scanner
    transport.ignore_feed_register = True
    with pytest.raises(AsicError, match="did not accept the bounded feed length"):
        origin_gl842.prepare_image_origin(asic)
    assert transport.moves == []
    assert transport.registers[0x02] == 0 and asic.read_status().is_at_home


@pytest.mark.parametrize("blocked", [False, True])
def test_feed_read_error_recovers_when_possible_and_retains_primary_failure(scanner, blocked):
    asic, transport = scanner
    failure = UsbError("Feed counter read failed")
    transport.feed_read_error = failure
    transport.switch_obstructed = blocked

    with pytest.raises(UsbError) as raised:
        origin_gl842.prepare_image_origin(asic)

    assert raised.value is failure
    assert transport.moves == [(0x18, 1), (0x1C, 1073)]
    assert asic.is_motor_stopped()
    assert asic.read_status().is_at_home is not blocked
    if blocked:
        assert "could not return to the home switch" in failure.__notes__[0]


def test_second_reference_feed_failure_returns_from_first_feed(scanner):
    asic, transport = scanner
    transport.reject_second_feed = True

    with pytest.raises(UsbError, match="Second feed start failed"):
        origin_gl842.move_to_reference(asic, repeats=2)

    assert transport.moves == [(0x18, 1), (0x1C, 1073)]
    assert asic.read_status().is_at_home and asic.is_motor_stopped()
