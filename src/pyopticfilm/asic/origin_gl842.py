# SPDX-License-Identifier: GPL-3.0-or-later
"""Bounded position changes for image origin and shading on the original 7200."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from math import isfinite
from threading import Event

from pyopticfilm.asic.motor import create_fast_slope_table, create_scan_slope_table, slope_table_to_bytes
from pyopticfilm.asic.registers import Gl845Registers
from pyopticfilm.device.model_7200 import MODEL_7200, Model7200
from pyopticfilm.device.protocol import AsicDriver
from pyopticfilm.exceptions import (
    AsicError,
    MotorTimeoutError,
    PlustekError,
    ScanCancelled,
    ScannerStuckError,
    UsbError,
)
from pyopticfilm.usb.protocol import GenesysUsbProtocol

_REG = Gl845Registers()
_CONTROL_TIMEOUT_MS = 400
_POLL_S = 0.01
_SETTLE_S = 0.1
_STOP_TIMEOUT_S = 2.0
_SHORT_MOVE_TIMEOUT_S = 4.0
_RETURN_TIMEOUT_S = 15.0
_FEED_LENGTH = 0x3D
_FEED_COUNTER = (0x4A, 0x49, 0x48)
_CLEAR_SCAN_COUNTER = 0x0D
_MOTOR_FORWARD = _REG.MTRPWR | _REG.FASTFED
_MOTOR_REVERSE = _MOTOR_FORWARD | _REG.MTRREV

# The standard generators reproduce the timing words in the captured 900 dpi
# feeds and seeks, including the paired half-step entries.
_SCAN_SLOPE = slope_table_to_bytes(
    create_scan_slope_table(
        ydpi=900,
        exposure=MODEL_7200.exposure_lperiod,
        base_ydpi=MODEL_7200.motor_base_ydpi,
        step_multiplier=2,
        profile=MODEL_7200,
    ).table
)
_FAST_SLOPE = slope_table_to_bytes(create_fast_slope_table(step_multiplier=2, profile=MODEL_7200).table)
# The travel bound includes one programmed feed step, acceleration and the
# three 900 dpi optical rows, all expressed in motor half steps.
_MOTION_LINES = 3
_LINE_RESERVE = _MOTION_LINES * (7200 // 900)
_RAMP_STEPS = len(_SCAN_SLOPE) // 4 + 2 * (len(_FAST_SLOPE) // 4)
_TRAVEL_OVERHEAD = _RAMP_STEPS + _LINE_RESERVE
_REFERENCE_MOVE_BUDGET = 1 + _TRAVEL_OVERHEAD
# FEEDL 1073 reached the home switch even after the second reference feed.
# The shorter estimate based on the feed count ran out before reaching it.
_REFERENCE_RETURN_BUDGET = 1073 + _TRAVEL_OVERHEAD
# About 56.4 mm of return travel covers the guarded window through 53 mm and
# leaves a reserve for the optical rows and acceleration.
MAX_HOME_HALF_STEPS = 16000


@contextmanager
def _cleanup_after(cleanup: Callable[[], None], message: str) -> Iterator[None]:
    try:
        yield
    except BaseException as failure:
        try:
            cleanup()
        except PlustekError as cleanup_error:
            failure.add_note(f"{message}: {cleanup_error}")
        raise
    else:
        cleanup()


class _Motion:
    def __init__(self, protocol: GenesysUsbProtocol) -> None:
        self.protocol = protocol

    def _read(self, address: int) -> int:
        return self.protocol.read_register(address, timeout_ms=_CONTROL_TIMEOUT_MS)

    def _write(self, address: int, value: int) -> None:
        self.protocol.write_register(address, value, timeout_ms=_CONTROL_TIMEOUT_MS)

    def _status(self) -> int:
        return self._read(_REG.REG_0x41)

    def _idle(self, status: int) -> bool:
        return not status & _REG.STATUS_MOTORENB and not self._read(_REG.REG_0x40) & (_REG.MOTMFLG | _REG.DATAENB)

    def require_quiescent(self) -> int:
        status = self._status()
        if (
            not status & _REG.STATUS_PWRBIT
            or not status & _REG.STATUS_BUFEMPTY
            or not self._idle(status)
            or self._read(_REG.REG_0x01) & _REG.SCAN
            or self._read(_REG.REG_0x06) != 0xB8
        ):
            raise AsicError("OpticFilm 7200 motion requires a warm idle scanner with an empty buffer")
        return status

    def require_home(self) -> None:
        if not self.require_quiescent() & _REG.STATUS_HOMESNR:
            raise MotorTimeoutError("OpticFilm 7200 carriage is outside its home switch")
        time.sleep(_SETTLE_S)
        if not self.require_quiescent() & _REG.STATUS_HOMESNR:
            raise MotorTimeoutError("OpticFilm 7200 carriage moved away from its home switch")

    def _wait(self, predicate: Callable[[int], bool], operation: str, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        while not predicate(status := self._status()):
            if time.monotonic() >= deadline:
                raise MotorTimeoutError(f"OpticFilm 7200 timed out waiting for {operation} (status {status:#04x})")
            time.sleep(_POLL_S)

    @contextmanager
    def programme(self, model: Model7200) -> Iterator[None]:
        registers = model.boot_register_map()
        registers.update(
            {
                0x01: _REG.SHDAREA,
                0x04: 0x1A,
                0x05: 0x40,
                0x11: 1,
                0x13: 1,
                0x15: 1,
                0x21: len(_SCAN_SLOPE) // 4,
                0x24: len(_SCAN_SLOPE) // 4,
                0x27: _MOTION_LINES,
                0x2C: 0,
                0x2D: 150,
                0x2E: 0x7F,
                0x2F: 0x7F,
                0x31: 0x10,
                0x32: 1,
                0x33: 0xA0,
                0x36: 0,
                0x37: 50,
                0x38: 0x69,
                0x39: 0x4E,
                0x5F: len(_FAST_SLOPE) // 4,
                0x69: len(_SCAN_SLOPE) // 4,
                0x6A: len(_FAST_SLOPE) // 4,
            }
        )
        # Arm the motor and clear the counter separately, immediately before
        # starting a move. Match the captured lamp selection during the move.
        del registers[_REG.REG_0x02]
        del registers[_CLEAR_SCAN_COUNTER]
        original = {address: self._read(address) for address in registers}
        registers[_REG.REG_0x03] = original[_REG.REG_0x03] & ~_REG.XPASEL

        def restore() -> None:
            self._require_disarmed()
            for address, value in original.items():
                if self._read(address) != value:
                    self._write(address, value)

        with _cleanup_after(restore, "7200 motion registers could not be restored"):
            self._write(_REG.REG_0x02, 0)
            for slot, slope in enumerate((_SCAN_SLOPE,) * 3 + (_FAST_SLOPE,) * 2):
                self.protocol.write_legacy_ram(0x10000 + slot * 0x200, slope, timeout_ms=_CONTROL_TIMEOUT_MS)
            for address, value in registers.items():
                if value != original[address]:
                    self._write(address, value)
            critical = (0x01, 0x03, 0x21, 0x24, 0x25, 0x26, 0x27, 0x35, 0x36, 0x37, 0x5F, 0x67, 0x68, 0x69, 0x6A)
            for address in critical:
                if self._read(address) != registers[address]:
                    raise AsicError(f"OpticFilm 7200 did not accept motion register {address:#04x}")
            yield

    def _require_disarmed(self) -> None:
        if self._read(_REG.REG_0x02) or not self._idle(self._status()):
            raise ScannerStuckError("OpticFilm 7200 motor stayed active after a position change")

    def _stop(self) -> None:
        try:
            self._write(_REG.REG_0x01, _REG.SHDAREA)
            time.sleep(_SETTLE_S)
            self._wait(self._idle, "the motor to stop", _STOP_TIMEOUT_S)
        finally:
            self._write(_REG.REG_0x02, 0)

    def _move(
        self,
        motor: int,
        feed: int,
        done: Callable[[int], bool],
        operation: str,
        timeout: float,
        *,
        recheck_home: bool = False,
    ) -> None:
        self._write(_CLEAR_SCAN_COUNTER, 1)
        feed_bytes = tuple(enumerate(feed.to_bytes(3, "big"), _FEED_LENGTH))
        for address, value in feed_bytes:
            self._write(address, value)
        if any(self._read(address) != value for address, value in feed_bytes):
            raise AsicError("OpticFilm 7200 did not accept the bounded feed length")
        if not self._idle(self._status()) or self._read(_REG.REG_0x02) or self._read(_REG.REG_0x01) != _REG.SHDAREA:
            raise AsicError("OpticFilm 7200 motion cannot start with the scan or motor already armed")
        if recheck_home and self.require_quiescent() & _REG.STATUS_HOMESNR:
            return
        with _cleanup_after(self._stop, "7200 motor could not stop"):
            self._write(_REG.REG_0x02, motor)
            if self._read(_REG.REG_0x02) != motor:
                raise AsicError("OpticFilm 7200 did not accept the motion control flags")
            self._write(_REG.REG_0x0F, 1)
            self._wait(done, operation, timeout)

    def outward(self) -> None:
        try:
            self._move(
                _MOTOR_FORWARD,
                1,
                lambda status: bool(status & _REG.STATUS_FEEDFSH and not status & _REG.STATUS_HOMESNR),
                "the carriage to clear the home switch",
                _SHORT_MOVE_TIMEOUT_S,
            )
            low, mid, high = (self._read(address) for address in _FEED_COUNTER)
            if low != 1 or mid or high & 0x1F or self._status() & _REG.STATUS_HOMESNR:
                raise MotorTimeoutError("OpticFilm 7200 did not complete the commanded one-step feed")
        except BaseException as failure:
            try:
                # The carriage started at the switch and has attempted at
                # most two shallow feeds. Park only with confirmed idle
                # status and the motor disarmed.
                self._require_disarmed()
                if not self.require_quiescent() & _REG.STATUS_HOMESNR:
                    self.seek_home(_REFERENCE_RETURN_BUDGET)
            except PlustekError as recovery_error:
                failure.add_note(f"7200 could not return to the home switch after a failed feed: {recovery_error}")
            raise

    def seek_home(self, max_half_steps: int, *, timeout_s: float | None = None, recheck_home: bool = False) -> None:
        for high in (0x10, 0x12, 0x14):
            self._write(high, 0x2B)
            self._write(high + 1, 0)
        feed = max_half_steps - _TRAVEL_OVERHEAD
        timeout = _SHORT_MOVE_TIMEOUT_S if max_half_steps <= _REFERENCE_RETURN_BUDGET else _RETURN_TIMEOUT_S
        if timeout_s is not None:
            timeout = min(timeout, timeout_s)
        try:
            self._move(
                _MOTOR_REVERSE,
                feed,
                lambda status: bool(status & _REG.STATUS_HOMESNR),
                "the carriage to reach the home switch",
                timeout,
                recheck_home=recheck_home,
            )
        except MotorTimeoutError as exc:
            # Read the counter after motor cleanup and before the previous programme is restored.
            try:
                low, mid, high = (self._read(address) for address in _FEED_COUNTER)
                count = ((high & 0x1F) << 16) | (mid << 8) | low
                exc.add_note(f"GL842 reverse feed counter {count}, programmed feed {feed}")
            except PlustekError as read_error:
                exc.add_note(f"GL842 reverse feed {feed}: could not read the counter: {read_error}")
            raise
        self.require_home()


def _model(asic: AsicDriver) -> Model7200:
    if not isinstance(asic.model, Model7200):
        raise AsicError("Original OpticFilm 7200 motion requires the GL842 model")
    return asic.model


def _check_cancel(cancel: Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise ScanCancelled("Scan cancelled during OpticFilm 7200 positioning")


def require_parked(asic: AsicDriver) -> None:
    """Confirm a stable, quiescent home position without commanding movement."""
    _model(asic)
    _Motion(asic.protocol).require_home()


def prepare_image_origin(asic: AsicDriver, cancel: Event | None = None) -> None:
    """Release and reacquire the home switch before each image feed."""
    _check_cancel(cancel)
    model = _model(asic)
    motion = _Motion(asic.protocol)
    motion.require_home()
    with motion.programme(model):
        _check_cancel(cancel)
        motion.outward()
        # Finish the bounded return even if cancellation came during the
        # outward move. Report cancellation with the carriage back at home.
        motion.seek_home(_REFERENCE_RETURN_BUDGET)
    _check_cancel(cancel)


def move_to_reference(asic: AsicDriver, *, cancel: Event | None = None, repeats: int = 1) -> int:
    """Make the captured shallow shading approach and return its travel bound."""
    if repeats not in {1, 2}:
        raise ValueError("Reference positioning requires one or two bounded feeds")
    _check_cancel(cancel)
    model = _model(asic)
    motion = _Motion(asic.protocol)
    motion.require_home()
    with motion.programme(model):
        _check_cancel(cancel)
        for _ in range(repeats):
            motion.outward()
            if cancel is not None and cancel.is_set():
                motion.seek_home(_REFERENCE_RETURN_BUDGET)
                _check_cancel(cancel)
    return repeats * _REFERENCE_MOVE_BUDGET


def return_home(asic: AsicDriver, *, max_half_steps: int) -> None:
    """Park from a known position, limiting reverse travel if the switch fails."""
    if not _TRAVEL_OVERHEAD < max_half_steps <= MAX_HOME_HALF_STEPS:
        raise ValueError(f"Invalid OpticFilm 7200 return travel bound {max_half_steps} half steps")
    model = _model(asic)
    motion = _Motion(asic.protocol)
    if motion.require_quiescent() & _REG.STATUS_HOMESNR:
        motion.require_home()
        return
    with motion.programme(model):
        motion.seek_home(max_half_steps)


def recover_home(asic: AsicDriver, *, timeout_s: float) -> None:
    """Reacquire a lost home switch with at most one short reverse seek."""
    model = _model(asic)
    motion = _Motion(asic.protocol)
    if motion.require_quiescent() & _REG.STATUS_HOMESNR:
        motion.require_home()
        return
    if not isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("OpticFilm 7200 homing timeout must be finite and positive")
    # A11 rechecks home and motor status before attempting reverse movement.
    # The verified shallow return sets the travel limit for an unknown start.
    try:
        with motion.programme(model):
            motion.seek_home(_REFERENCE_RETURN_BUDGET, timeout_s=timeout_s, recheck_home=True)
        motion.require_home()
    except MotorTimeoutError as exc:
        # NegPy displays the exception message without its diagnostic notes.
        exc.args = (f"{exc}. Stop retrying and park the scanner with SANE or Plustek's driver.",)
        raise
    except UsbError as exc:
        # A USB error in this block can leave the carriage position uncertain.
        # NegPy retries USB errors, so stop the scan job with an ASIC error instead.
        raise AsicError(
            "USB communication failed during OpticFilm 7200 homing. The carriage may be outside its home switch. "
            "Stop retrying and park the scanner with SANE or Plustek's driver."
        ) from exc
