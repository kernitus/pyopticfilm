# SPDX-License-Identifier: GPL-3.0-or-later
"""Verify that roll calibration survives only compatible scanner connections."""

from __future__ import annotations

from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from pyopticfilm.device.model_7200 import MODEL_7200
from pyopticfilm.exceptions import UsbError
from pyopticfilm.scan import lamp_gl842, roll_gl842
from pyopticfilm.scan.calib_gl128 import AfeFrontend
from pyopticfilm.scan.calib_gl842 import WhiteCheck
from pyopticfilm.scan.calibrate import CalibEntry
from pyopticfilm.scan.geometry import compute_geometry
from pyopticfilm.scan.roll_gl842 import Gl842Roll
from pyopticfilm.scanner import Scanner
from pyopticfilm.usb.device import UsbDeviceInfo
from pyopticfilm.usb.fake import FakeDeviceHandle, MockScannerTransport
from pyopticfilm.usb.protocol import GenesysUsbProtocol

_MODEL = replace(MODEL_7200, scan_ready=True)
_FRONTEND = AfeFrontend(offsets=(265, 1, 260), gains=(32, 8, 18))
_WHITE = (AfeFrontend(offsets=(265, 1, 260), gains=(0, 0, 0)), (30000.0, 29000.0, 28000.0))
_FULL = compute_geometry(3600, model=_MODEL)
_MATCH = WhiteCheck(first=_WHITE[1], second=_WHITE[1], stable=True, matches=True)


@pytest.fixture
def clock(monkeypatch):
    clock = SimpleNamespace(now=120.0)

    def advance(seconds):
        clock.now += seconds

    clock.monotonic = lambda: clock.now
    clock.sleep = advance
    monkeypatch.setattr(lamp_gl842, "time", clock)
    return clock


@pytest.fixture
def scanner_at(tmp_path, clock):
    def open_scanner(*, address=7, revision=0x0306, serial=None, cold=False, lamp=0x3F):
        transport = MockScannerTransport(registers=_MODEL.boot_register_map() | {0x03: lamp})
        info = UsbDeviceInfo(
            vendor_id=_MODEL.usb_vendor_id,
            product_id=_MODEL.usb_product_id,
            bcd_device=revision,
            bus=1,
            address=address,
            serial_number=serial,
        )
        scanner = Scanner(
            FakeDeviceHandle(info), GenesysUsbProtocol(transport), model=_MODEL, calib_cache=tmp_path / "calib.json"
        )
        scanner.asic._initialized = True
        scanner.asic.booted_cold = cold
        return scanner

    return open_scanner


def _calibrate(scanner, *, reference=_WHITE, resolution=3600):
    scanner.asic.lamp_on()
    scanner.asic.wait_for_lamp()
    scanner.asic.parked_white = reference
    geometry = compute_geometry(resolution, model=_MODEL)
    entry = CalibEntry(
        method="transparency",
        resolution=resolution,
        startx=geometry.startx,
        pixels=geometry.pixels,
        dark=np.full((geometry.pixels, 3), 320, dtype=np.uint16),
        white=np.full((geometry.pixels, 3), 50000, dtype=np.uint16),
        afe_offsets=_FRONTEND.offsets,
        afe_gains=_FRONTEND.gains,
    )
    scanner.calibrator.cache.upsert(entry)
    scanner.calibrator.cache.save()
    return entry


def _saved_frame(roll, scanner, cancel, *, reference=_WHITE):
    with roll.frame(scanner, resolution=3600, cancel=cancel):
        return _calibrate(scanner, reference=reference)


def test_roll_keeps_one_warmup_and_reference_over_three_connections(scanner_at, clock, monkeypatch):
    checker_calls = []

    def check_parked_white(asic, reference, cancel):
        checker_calls.append(reference)
        asic.lamp_on()
        asic.wait_for_lamp()
        return _MATCH

    monkeypatch.setattr(roll_gl842, "check_parked_white", check_parked_white)
    roll, cancel = Gl842Roll(), Event()
    entry = _saved_frame(roll, scanner_at(), cancel)
    warmed_at = clock.now

    for _ in range(2):
        scanner = scanner_at()
        assert scanner.calibrator.find_for_scan(method="transparency", geometry=_FULL) is None
        with roll.frame(scanner, resolution=3600, cancel=cancel):
            reused = scanner.calibrator.ensure_host_calib(_FULL)
            assert reused is entry
            assert scanner.asic.frontend_for_scan() == _FRONTEND
            scanner.asic.wait_for_lamp()

    assert clock.now == warmed_at
    assert checker_calls == [_WHITE, _WHITE]


@pytest.mark.parametrize(
    "next_scanner",
    [
        {"cold": True},
        {"lamp": 0x2F},
        {"lamp": 0x1F},
        {"address": 8},
        {"address": None},
        {"revision": 0x0305},
        {"serial": "another-unit"},
    ],
)
def test_roll_does_not_use_reference_after_power_or_identity_change(scanner_at, monkeypatch, next_scanner):
    monkeypatch.setattr(roll_gl842, "check_parked_white", lambda *_args, **_kw: pytest.fail("Unexpected reuse"))
    roll, cancel = Gl842Roll(), Event()
    _saved_frame(roll, scanner_at(), cancel)

    scanner = scanner_at(**next_scanner)
    with roll.frame(scanner, resolution=3600, cancel=cancel):
        assert not scanner.asic.lamp_warmup_started
        assert scanner.calibrator.find_for_scan(method="transparency", geometry=_FULL) is None


def test_roll_rejects_lamp_timestamp_from_the_future(scanner_at, clock, monkeypatch):
    monkeypatch.setattr(roll_gl842, "check_parked_white", lambda *_args, **_kw: pytest.fail("Unexpected reuse"))
    roll, cancel = Gl842Roll(), Event()
    _saved_frame(roll, scanner_at(), cancel)
    scanner = scanner_at()
    clock.now = 0
    with roll.frame(scanner, resolution=3600, cancel=cancel):
        assert not scanner.asic.lamp_warmup_started
        assert scanner.calibrator.find_for_scan(method="transparency", geometry=_FULL) is None


@pytest.mark.parametrize("change", ["fingerprint", "resolution", "roll"])
def test_roll_change_keeps_warm_lamp_but_takes_fresh_calibration(scanner_at, clock, monkeypatch, change):
    checker_calls = []

    def check_parked_white(asic, reference, cancel):
        checker_calls.append(reference)
        asic.lamp_on()
        asic.wait_for_lamp()
        return WhiteCheck(first=reference[1], second=reference[1], stable=True, matches=True)

    monkeypatch.setattr(roll_gl842, "check_parked_white", check_parked_white)
    roll, cancel = Gl842Roll(), Event()
    old_entry = _saved_frame(roll, scanner_at(), cancel)
    warmed_at = clock.now
    scanner = scanner_at()
    if change == "fingerprint":
        scanner.calibrator.set_a11_shading_filter(True)

    dpi = 1800 if change == "resolution" else 3600
    geometry = compute_geometry(dpi, model=_MODEL)
    fresh_white = (_WHITE[0], (29900.0, 29100.0, 28000.0))
    with roll.frame(scanner, resolution=dpi, cancel=cancel, same_roll=change != "roll"):
        assert scanner.asic.lamp_warmup_started
        assert scanner.calibrator.find_for_scan(method="transparency", geometry=geometry) is None
        fresh_entry = _calibrate(scanner, reference=fresh_white, resolution=dpi)

    assert fresh_entry is not old_entry
    scanner = scanner_at()
    if change == "fingerprint":
        scanner.calibrator.set_a11_shading_filter(True)
    with roll.frame(scanner, resolution=dpi, cancel=cancel):
        assert scanner.calibrator.ensure_host_calib(geometry) is fresh_entry

    assert clock.now == warmed_at
    assert checker_calls == [_WHITE, fresh_white]


@pytest.mark.parametrize(
    ("baseline", "first_check", "expected_wait"),
    [
        (_WHITE, WhiteCheck((29000.0, 29000.0, 28000.0), (29000.0, 29000.0, 28000.0), True, False), 0),
        (_WHITE, WhiteCheck((29000.0, 29000.0, 28000.0), _WHITE[1], False, False), lamp_gl842.A11_WARMUP_SECONDS),
        (_WHITE, WhiteCheck(None, _WHITE[1], False, False), lamp_gl842.A11_WARMUP_SECONDS),
        ((_WHITE[0], None), WhiteCheck(_WHITE[1], _WHITE[1], True, False), 0),
    ],
)
def test_roll_recalibrates_and_requires_warmup_only_if_new_white_is_unstable(
    scanner_at, clock, monkeypatch, baseline, first_check, expected_wait
):
    checked = []

    def check_parked_white(_asic, reference, cancel):
        checked.append(reference)
        if len(checked) == 1:
            return first_check
        return WhiteCheck(first=reference[1], second=reference[1], stable=True, matches=True)

    monkeypatch.setattr(roll_gl842, "check_parked_white", check_parked_white)
    roll, cancel = Gl842Roll(), Event()
    old_entry = _saved_frame(roll, scanner_at(), cancel, reference=baseline)
    fresh_white = (_WHITE[0], (29000.0, 29000.0, 28000.0))
    warmed_at = clock.now
    scanner = scanner_at()

    with roll.frame(scanner, resolution=3600, cancel=cancel):
        assert scanner.asic.lamp_warmup_started == (expected_wait == 0)
        assert scanner.calibrator.find_for_scan(method="transparency", geometry=_FULL) is None
        fresh_entry = _calibrate(scanner, reference=fresh_white)

    assert fresh_entry is not old_entry
    assert clock.now - warmed_at == expected_wait
    scanner = scanner_at()
    with roll.frame(scanner, resolution=3600, cancel=cancel):
        assert scanner.calibrator.find_for_scan(method="transparency", geometry=_FULL) is fresh_entry

    assert checked == [baseline, fresh_white]


@pytest.mark.parametrize("cancel_after_acquisition", [False, True])
def test_roll_drops_calibration_when_a_frame_fails(scanner_at, monkeypatch, cancel_after_acquisition):
    check_calls = []

    def check_parked_white(_asic, reference, cancel):
        check_calls.append(reference)
        return _MATCH

    monkeypatch.setattr(roll_gl842, "check_parked_white", check_parked_white)
    roll, cancel = Gl842Roll(), Event()
    entry = _saved_frame(roll, scanner_at(), cancel)
    scanner = scanner_at()

    def attempt():
        with roll.frame(scanner, resolution=3600, cancel=cancel):
            assert scanner.calibrator.find_for_scan(method="transparency", geometry=_FULL) is entry
            if cancel_after_acquisition:
                cancel.set()
            else:
                raise UsbError("USB disconnected during image data read")

    if cancel_after_acquisition:
        attempt()
    else:
        with pytest.raises(UsbError, match="disconnected"):
            attempt()

    scanner = scanner_at()
    with roll.frame(scanner, resolution=3600, cancel=Event()):
        assert scanner.calibrator.find_for_scan(method="transparency", geometry=_FULL) is None
    assert check_calls == [_WHITE]


def test_roll_drops_calibration_when_the_optical_check_is_interrupted(scanner_at, monkeypatch):
    def fail_probe(_asic, _reference, cancel):
        raise UsbError("USB disconnected during reference read")

    monkeypatch.setattr(roll_gl842, "check_parked_white", fail_probe)
    roll, cancel = Gl842Roll(), Event()
    _saved_frame(roll, scanner_at(), cancel)

    with pytest.raises(UsbError, match="disconnected"), roll.frame(scanner_at(), resolution=3600, cancel=cancel):
        pytest.fail("Started image acquisition after a failed reference read")

    scanner = scanner_at()
    with roll.frame(scanner, resolution=3600, cancel=cancel):
        assert not scanner.asic.lamp_warmup_started
        assert scanner.calibrator.find_for_scan(method="transparency", geometry=_FULL) is None
