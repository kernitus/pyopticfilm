# SPDX-License-Identifier: GPL-3.0-or-later
"""Stationary analogue reference captures for the original OpticFilm 7200."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from math import ceil

import numpy as np
from numpy.typing import NDArray

from pyopticfilm.asic.gl842 import Gl842
from pyopticfilm.asic.registers import Gl845Registers
from pyopticfilm.exceptions import CalibrationError
from pyopticfilm.usb.protocol import GenesysUsbProtocol

_REG = Gl845Registers()
_CONTROL_TIMEOUT_MS = 400
_FIFO_TIMEOUT_S = 2
_WARMUP_ATTEMPTS = 65
_STOP_SETTLE_S = 0.1
_LAMP_OFF_SETTLE_S = 0.2
_LAMP_ON_SETTLE_S = 0.5
_LINE_PIXELS = 5201
_FIRST_ACTIVE_PIXEL = 99
_SHIELDED_PIXELS = 16


def _probe_registers(asic: Gl842) -> dict[int, int]:
    # Use one row of the captured 3600 dpi dark strip in both lamp states
    # so gain and offset measurements use the same sampling density.
    registers = asic.model.boot_register_map()
    registers.update(
        {
            0x01: _REG.SHDAREA,
            0x04: 0x62,  # RGB16 with the AD9826 frontend.
            0x05: 0x40,  # 1200 hardware DPI, gamma disabled.
            0x10: 0x2B,
            0x12: 0x2B,
            0x14: 0x2B,
            0x21: 0x02,
            0x24: 0x02,
            0x27: 1,
            0x2E: 0x7F,
            0x2F: 0x7F,
            0x30: 0,
            0x31: 0x14,
            0x32: 0x28,
            0x33: 0xB6,
            0x36: 0x79,
            0x37: 0xE6,
            0x38: 0x69,
            0x39: 0x4E,
            0x5F: 0x65,
            0x69: 0x02,
            0x6A: 0x65,
        }
    )
    # Configure motor power, scan counter and lamp separately from the CCD.
    for address in (_REG.REG_0x02, _REG.REG_0x03, 0x0D):
        del registers[address]
    return registers


def _require_parked(protocol: GenesysUsbProtocol) -> None:
    status = protocol.read_register(_REG.REG_0x41, timeout_ms=_CONTROL_TIMEOUT_MS)
    flags = protocol.read_register(_REG.REG_0x40, timeout_ms=_CONTROL_TIMEOUT_MS)
    idle = not status & _REG.STATUS_MOTORENB and not flags & (_REG.MOTMFLG | _REG.DATAENB)
    if not (idle and status & _REG.STATUS_HOMESNR and status & _REG.STATUS_BUFEMPTY):
        raise CalibrationError(f"OpticFilm 7200 must be idle at home with an empty buffer (status 0x{status:02x})")


def _fifo_has_data(protocol: GenesysUsbProtocol) -> bool:
    if protocol.read_register(_REG.REG_0x41, timeout_ms=_CONTROL_TIMEOUT_MS) & _REG.STATUS_BUFEMPTY:
        return False
    low = protocol.read_register(0x44, timeout_ms=_CONTROL_TIMEOUT_MS)
    mid = protocol.read_register(0x43, timeout_ms=_CONTROL_TIMEOUT_MS)
    high = protocol.read_register(0x42, timeout_ms=_CONTROL_TIMEOUT_MS) & 0x0F
    return bool(high or mid or low)


def _read_line(protocol: GenesysUsbProtocol) -> NDArray[np.uint16]:
    """Trigger a single line with the carriage disabled and read its exact byte count."""
    if protocol.read_register(_REG.REG_0x02, timeout_ms=_CONTROL_TIMEOUT_MS):
        raise CalibrationError("OpticFilm 7200 motor is armed during stationary calibration")
    protocol.write_register(0x0D, 1, timeout_ms=_CONTROL_TIMEOUT_MS)
    line_bytes = _LINE_PIXELS * 3 * 2
    capture = bytearray()
    try:
        protocol.write_register(_REG.REG_0x01, _REG.SHDAREA | _REG.SCAN, timeout_ms=_CONTROL_TIMEOUT_MS)
        protocol.write_register(_REG.REG_0x0F, 0, timeout_ms=_CONTROL_TIMEOUT_MS)
        deadline = time.monotonic() + _FIFO_TIMEOUT_S
        while not _fifo_has_data(protocol):
            if time.monotonic() >= deadline:
                raise CalibrationError("OpticFilm 7200 did not produce a stationary calibration line")
            time.sleep(0.01)
        # GL842 permits the bulk read as soon as data becomes available, while
        # the sensor is still producing the final samples of the requested line.
        protocol.bulk_read_begin(line_bytes, addr=0x00820000, register=0x45, timeout_ms=_CONTROL_TIMEOUT_MS)
        while len(capture) < line_bytes:
            timeout_ms = ceil(1000 * (deadline - time.monotonic()))
            if timeout_ms <= 0:
                raise CalibrationError("OpticFilm 7200 did not finish the stationary calibration line")
            chunk = protocol.bulk_read_chunk(line_bytes - len(capture), timeout_ms=timeout_ms)
            if len(chunk) > line_bytes - len(capture):
                raise CalibrationError("OpticFilm 7200 delivered an invalid stationary calibration line")
            capture.extend(chunk)
    finally:
        # Clearing SCAN also clears the FIFO on this controller.
        protocol.write_register(_REG.REG_0x01, _REG.SHDAREA, timeout_ms=_CONTROL_TIMEOUT_MS)
        time.sleep(_STOP_SETTLE_S)
    _require_parked(protocol)
    return np.frombuffer(capture, dtype="<u2").reshape(_LINE_PIXELS, 3).astype(np.uint16, copy=False)


@contextmanager
def parked_reference(asic: Gl842) -> Iterator[Callable[[bool], NDArray[np.uint16]]]:
    """Sample raw white or shielded dark RGB16 from a parked, initialised 7200.

    The caller sets the AD9826 codes before sampling. The context restores
    optical and lamp controls on exit and keeps motor power switched off.
    """
    protocol = asic.protocol

    def read(address: int) -> int:
        return protocol.read_register(address, timeout_ms=_CONTROL_TIMEOUT_MS)

    def write(address: int, value: int) -> None:
        protocol.write_register(address, value, timeout_ms=_CONTROL_TIMEOUT_MS)

    _require_parked(protocol)
    if read(_REG.REG_0x01) & _REG.SCAN:
        raise CalibrationError("OpticFilm 7200 already has an active scan")
    if read(_REG.REG_0x06) != 0xB8 or read(_REG.REG_0x04) & _REG.FESET != _REG.FESET_ADI:
        raise CalibrationError("OpticFilm 7200 requires its GL842 and AD9826 to be initialised before calibration")

    setup = _probe_registers(asic)
    original = {address: read(address) for address in setup}
    lamp_register = read(_REG.REG_0x03)
    # Match the transparency lamp control recorded in the strip capture.
    lamp_on_register = asic.model.boot_register_map()[_REG.REG_0x03]
    changed: list[int] = []
    last_lamp: bool | None = None
    active = False

    def sample(lamp_on: bool) -> NDArray[np.uint16]:
        nonlocal last_lamp
        if not active:
            raise CalibrationError("OpticFilm 7200 calibration reference is closed")
        _require_parked(protocol)
        if lamp_on != last_lamp:
            value = lamp_on_register if lamp_on else lamp_on_register & ~_REG.LAMPPWR
            write(_REG.REG_0x03, value)
        if not lamp_on:
            if last_lamp is not False:
                time.sleep(_LAMP_OFF_SETTLE_S)
            # Sensor coordinates 20 through 51 are 32 native shielded sites.
            shielded = _read_line(protocol)[:_SHIELDED_PIXELS]
            last_lamp = False
            return shielded
        if last_lamp is True:
            return _read_line(protocol)[_FIRST_ACTIVE_PIXEL:]
        # Use the AFE settings for this measurement on each warm-up line.
        # Match the 0.5 percent adjacent-line stability check used by SANE.
        time.sleep(_LAMP_ON_SETTLE_S)
        previous = 0
        for _ in range(_WARMUP_ATTEMPTS):
            line = _read_line(protocol)[_FIRST_ACTIVE_PIXEL:]
            total = int(line.sum(dtype=np.uint64))
            if total and abs(total - previous) < total * 0.005:
                last_lamp = True
                return line
            previous = total
            time.sleep(1)
        raise CalibrationError("OpticFilm 7200 lamp readings did not stabilise")

    try:
        write(_REG.REG_0x02, 0)
        if asic._reg_cache:
            asic._reg_cache[_REG.REG_0x02] = 0
        for address, value in setup.items():
            if original[address] != value:
                changed.append(address)
                write(address, value)
        active = True
        yield sample
    finally:
        active = False
        # Even if a register write fails, still restore the lamp and optical
        # banks and clear SCAN. The motor stays disabled.
        errors = []
        restore = {
            _REG.REG_0x01: original[_REG.REG_0x01],
            _REG.REG_0x03: lamp_register,
        }
        restore.update((address, original[address]) for address in reversed(changed))
        for address, value in restore.items():
            try:
                write(address, value)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)
        if errors:
            raise ExceptionGroup("OpticFilm 7200 calibration could not restore scanner registers", errors)
