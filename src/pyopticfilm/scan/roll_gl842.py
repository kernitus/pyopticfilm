# SPDX-License-Identifier: GPL-3.0-or-later
"""Use a verified OpticFilm 7200 calibration across connections for one roll."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite
from threading import Event
from typing import TYPE_CHECKING

from pyopticfilm.asic.gl842 import Gl842
from pyopticfilm.device.model_7200 import Model7200
from pyopticfilm.exceptions import ScanCancelled
from pyopticfilm.logging import get_logger
from pyopticfilm.scan import lamp_gl842
from pyopticfilm.scan.calib_gl842 import check_parked_white
from pyopticfilm.scan.calibrate import CalibEntry
from pyopticfilm.scan.geometry import compute_geometry

if TYPE_CHECKING:
    from logging import Logger

    from pyopticfilm.asic.gl842 import ParkedWhite
    from pyopticfilm.scanner import Scanner
    from pyopticfilm.usb.device import UsbDeviceInfo


@dataclass(frozen=True)
class _RollReference:
    device_id: str
    revision: int
    serial: str | None
    entry: CalibEntry
    white: ParkedWhite
    lamp_on_since: float


def _lamp_status_issue(asic: Gl842) -> str | None:
    registers = asic.registers
    required = registers.LAMPPWR | registers.XPASEL
    control = asic.protocol.read_register(registers.REG_0x03, timeout_ms=400)
    if control & required != required:
        return "transparency lamp is not selected and powered"
    status = asic.read_status()
    if status.is_replugged:
        return "scanner status indicates a power reset"
    if not status.is_lamp_on:
        return "scanner status reports the lamp off"
    return None


def _valid_warmup(ignited_at: float | None) -> bool:
    return (
        ignited_at is not None
        and isfinite(ignited_at)
        and lamp_gl842.warmup_remaining(ignited_at, lamp_gl842.time.monotonic()) == 0
    )


def _warm_lamp_issue(asic: Gl842, info: UsbDeviceInfo, previous: _RollReference | None) -> str | None:
    if previous is None:
        return "no lamp history from an earlier frame"
    if (previous.device_id, previous.revision, previous.serial) != (
        info.device_id,
        info.bcd_device,
        info.serial_number,
    ):
        return "scanner identity changed"
    if asic.booted_cold:
        return "scanner reported a cold boot"
    if not _valid_warmup(previous.lamp_on_since):
        return "earlier warm-up time is invalid"
    return _lamp_status_issue(asic)


class Gl842Roll:
    """Keep verified lamp timing and the last successful frame's calibration.

    Enter once per frame with a freshly opened scanner after initialisation
    and homing. Pass ``same_roll=False`` when switching rolls or capture settings
    to calibrate again. The caller owns the USB handle and discards this object
    when opening or closing the scanner fails.
    """

    def __init__(self, *, logger: Logger | None = None) -> None:
        self._logger = get_logger(__name__) if logger is None else logger
        self._reference: _RollReference | None = None

    @contextmanager
    def frame(self, scanner: Scanner, *, resolution: int, cancel: Event, same_roll: bool = True) -> Iterator[None]:
        previous, self._reference = self._reference, None
        model = scanner.model
        asic = scanner.asic
        info = scanner._handle.info
        calibrator = scanner.calibrator
        if not isinstance(model, Model7200):
            yield
            return
        if not model.scan_ready or not isinstance(asic, Gl842) or info.bcd_device != 0x0306:
            ineligible = "scanner revision or driver is unsupported"
        elif not info.serial_number and (info.bus is None or info.address is None):
            ineligible = "USB device identity is unavailable"
        elif calibrator.cache.reuse_saved:
            ineligible = "saved calibration reuse is enabled"
        else:
            ineligible = None
        if ineligible is not None:
            self._logger.info("OpticFilm 7200 roll calibration unavailable because %s", ineligible)
            yield
            return
        assert isinstance(asic, Gl842)
        if cancel.is_set():
            raise ScanCancelled("Scan cancelled before OpticFilm 7200 calibration")

        geometry = compute_geometry(resolution, model=model)
        issue = _warm_lamp_issue(asic, info, previous)
        if issue is not None:
            self._logger.info("OpticFilm 7200 will warm the lamp and calibrate because %s", issue)
        else:
            assert previous is not None
            asic._lamp_on_since = previous.lamp_on_since
            white_check = check_parked_white(asic, previous.white, cancel=cancel)
            baseline = previous.white[1]
            if not white_check.stable:
                asic._lamp_on_since = None
                decision = "warm the lamp and calibrate because the new readings are invalid or unstable"
            elif baseline is None:
                decision = "calibrate with the warm lamp because the previous reading was invalid"
            elif not white_check.matches:
                decision = "calibrate with the warm lamp because brightness changed"
            elif (
                same_roll
                and previous.entry.resolution == geometry.resolution
                and previous.entry.fingerprint == calibrator.cache.fingerprint
            ):
                calibrator.cache.upsert(previous.entry)
                decision = "reuse calibration"
            else:
                decision = "calibrate with the warm lamp because the roll or scan settings changed"
            self._logger.info(
                "OpticFilm 7200 will %s (RGB reference %s, new readings %s and %s)",
                decision,
                baseline,
                white_check.first,
                white_check.second,
            )

        yield

        if cancel.is_set():
            return
        entry = calibrator.find_for_scan(method="transparency", geometry=geometry)
        if entry is None:
            self._logger.info("OpticFilm 7200 will discard lamp history because the frame has no calibration")
            return
        white = previous.white if previous is not None and entry is previous.entry else asic.parked_white
        ignited_at = asic._lamp_on_since
        if white is None:
            self._logger.info("OpticFilm 7200 will discard lamp history because the frame has no white reading")
            return
        if ignited_at is None or not _valid_warmup(ignited_at):
            self._logger.info("OpticFilm 7200 will discard lamp history because the frame has no verified warm-up time")
            return
        self._reference = _RollReference(info.device_id, info.bcd_device, info.serial_number, entry, white, ignited_at)
