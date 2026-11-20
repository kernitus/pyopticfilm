# SPDX-License-Identifier: GPL-3.0-or-later
"""Exercise the original 7200's public analogue calibration over simulated USB."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import numpy as np
import pytest

from pyopticfilm.asic.gl842 import Gl842
from pyopticfilm.asic.registers import Gl845Registers
from pyopticfilm.device.model_7200 import MODEL_7200
from pyopticfilm.exceptions import AsicError, CalibrationError, UsbError
from pyopticfilm.scan import calibrate, lamp_gl842, probe_gl842
from pyopticfilm.scan.calib_gl128 import AfeFrontend
from pyopticfilm.scan.calibrate import CalibEntry
from pyopticfilm.scan.geometry import ScanGeometry, compute_geometry
from pyopticfilm.scan.session_gl842 import Gl842ScanSession
from pyopticfilm.scanner import Scanner
from pyopticfilm.usb.fake import FakeDeviceHandle, MockScannerTransport
from pyopticfilm.usb.protocol import GenesysUsbProtocol

_R = Gl845Registers()


class _OpticFilm7200Transport(MockScannerTransport):
    def __init__(self) -> None:
        super().__init__(registers=MODEL_7200.boot_register_map() | {0x03: 0xAF})
        self.frontend = dict(MODEL_7200.frontend_regs)
        self.fail_next_capture = False
        self.received_lines = 0

    def _after_register_write(self, addr: int, value: int) -> None:
        if addr == 0x3B:
            self.frontend[self.registers[0x51]] = self.registers[0x3A] << 8 | value
        super()._after_register_write(addr, value)

    @property
    def afe(self) -> AfeFrontend:
        return AfeFrontend(
            gains=(self.frontend[2], self.frontend[3], self.frontend[4]),
            offsets=(self.frontend[5], self.frontend[6], self.frontend[7]),
        )

    def _bulk_in_bytes(self, size: int) -> bytes:
        if self.fail_next_capture:
            self.fail_next_capture = False
            raise UsbError("interrupted reference")
        assert self.at_home and not self.motor_enabled
        assert self.registers[0x02] == 0
        assert self.registers[0x01] & _R.SCAN
        self.received_lines += 1

        # AD9826 amplifier against a sensor with three independent base levels.
        gains = 378 / (378 - 5 * np.asarray(self.afe.gains))
        offset_codes = np.asarray(self.afe.offsets)
        offsets = np.where(offset_codes & 0x100, -(offset_codes & 0xFF), offset_codes)
        black = (offsets + (20, -30, 10)) * (36, 44, 48)
        line = np.tile(black, (size // 6, 1))
        if self.registers[0x03] & _R.LAMPPWR:
            line[99:] += (28400, 33000, 40000)
        return np.clip(line * gains, 0, 65535).astype("<u2").tobytes()


@pytest.fixture(autouse=True)
def _virtual_calibration_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    elapsed = 0.0

    def sleep(seconds: float) -> None:
        nonlocal elapsed
        elapsed += seconds

    clock = SimpleNamespace(monotonic=lambda: elapsed, sleep=sleep, time=lambda: 1000.0 + elapsed)
    monkeypatch.setattr(probe_gl842, "time", clock)
    monkeypatch.setattr(calibrate, "time", clock)
    monkeypatch.setattr(lamp_gl842, "time", clock)


def _scanner(tmp_path: Path, transport: _OpticFilm7200Transport) -> Scanner:
    handle = FakeDeviceHandle.for_model(MODEL_7200)
    return Scanner(handle, GenesysUsbProtocol(transport), calib_cache=tmp_path / "calibration.json")


@pytest.mark.parametrize(
    ("film", "expected"),
    [
        ("negative", AfeFrontend(offsets=(268, 33, 263), gains=(41, 36, 27))),
        ("positive", AfeFrontend(offsets=(270, 33, 263), gains=(42, 37, 29))),
    ],
)
def test_calibrate_analogue_applies_media_calibration_with_scan_gate(
    tmp_path: Path, film: Literal["negative", "positive"], expected: AfeFrontend
) -> None:
    transport = _OpticFilm7200Transport()
    original_lamp = transport.registers[0x03]
    with _scanner(tmp_path, transport) as scanner:
        assert scanner.calibrate_analogue(film=film) == expected
        assert transport.afe == expected
        assert transport.at_home and not transport.motor_enabled
        assert transport.registers[0x03] == original_lamp

        with pytest.raises(AsicError, match="locked out"):
            scanner.scan(resolution=3600)


def test_calibrate_analogue_restores_previous_codes_after_usb_failure(tmp_path: Path) -> None:
    transport = _OpticFilm7200Transport()
    with _scanner(tmp_path, transport) as scanner:
        previous = scanner.calibrate_analogue(film="negative")
        original_lamp = transport.registers[0x03]
        transport.fail_next_capture = True

        with pytest.raises(UsbError, match="interrupted reference"):
            scanner.calibrate_analogue(film="positive")

        assert transport.afe == previous
        assert transport.at_home and transport.buffer_empty
        assert transport.registers[0x03] == original_lamp
        assert scanner.calibrate_analogue(film="positive") != previous


def test_host_calibration_requires_matching_afe_and_reapplies_cached_codes(tmp_path: Path) -> None:
    transport = _OpticFilm7200Transport()
    with Scanner.open_fake(MODEL_7200, transport, calib_cache=tmp_path / "calibration.json") as scanner:
        # The mock starts with the register bank of an already initialised unit.
        scanner.asic._initialized = True
        settled = scanner.calibrate_analogue(film="negative")
        geometry = compute_geometry(3600, model=MODEL_7200)
        shape = (geometry.pixels, 3)
        entry = CalibEntry(
            method="transparency",
            resolution=3600,
            startx=geometry.startx,
            pixels=geometry.pixels,
            dark=np.full(shape, 300, dtype=np.uint16),
            white=np.full(shape, 63000, dtype=np.uint16),
            afe_offsets=settled.offsets,
            afe_gains=settled.gains,
        )

        cache = scanner.calibrator.cache
        cache.upsert(replace(entry, afe_gains=(0, 0, 0)))
        assert scanner.calibrator.find_for_scan(method="transparency", geometry=geometry) is None

        cache.upsert(entry)
        cache.save()
        cache.reuse_saved = True
        assert scanner.calibrator.load()
        transport.frontend.update(MODEL_7200.frontend_regs)
        previous_reads = transport.received_lines
        restored = scanner.calibrate(resolution=3600)

        assert restored.afe_offsets == settled.offsets
        assert restored.afe_gains == settled.gains
        assert transport.afe == settled
        assert transport.received_lines == previous_reads

        scanner.calibrate_analogue(film="positive")
        assert scanner.calibrator.find_for_scan(method="transparency", geometry=geometry) is None


@pytest.mark.parametrize("edge_white", [63000, 65535, 300], ids=["valid", "clipped", "unresponsive"])
def test_host_calibration_commits_only_usable_references(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    edge_white: int,
) -> None:
    transport = _OpticFilm7200Transport()
    expected = AfeFrontend(offsets=(268, 33, 263), gains=(41, 36, 27))
    captured: list[bool] = []

    def acquire_strip(
        _session: Gl842ScanSession,
        geometry: ScanGeometry,
        *,
        method: str,
        lamp_on: bool,
        start_motor: bool,
    ) -> bytes:
        assert method == "transparency"
        assert lamp_on == start_motor
        assert transport.afe == expected
        captured.append(lamp_on)
        shape = (geometry.optical_line_count, geometry.pixels, 3)
        strip = np.full(shape, 63000 if lamp_on else 300, dtype="<u2")
        if lamp_on:
            strip[:, -1, 2] = edge_white
        return strip.tobytes()

    monkeypatch.setattr(Gl842ScanSession, "acquire_raw", acquire_strip)
    monkeypatch.setattr(Gl842, "home", lambda _asic: None)

    path = tmp_path / "calibration.json"
    with Scanner.open_fake(MODEL_7200, transport, calib_cache=path) as scanner:
        scanner.asic._initialized = True
        if edge_white != 63000:
            with pytest.raises(CalibrationError, match="saturated or unresponsive"):
                scanner.calibrate(resolution=900)
            assert not path.exists()
            geometry = compute_geometry(900, model=MODEL_7200)
            assert scanner.calibrator.find_for_scan(method="transparency", geometry=geometry) is None
        else:
            entry = scanner.calibrate(resolution=900)
            assert entry.dark.shape == (entry.pixels, 3)
            assert np.all(entry.white > entry.dark)
            assert path.is_file()
            assert scanner.calibrator.load()
            scanner.calibrator.cache.reuse_saved = True
            restored = scanner.calibrate(resolution=900)
            assert restored.afe_offsets == expected.offsets
            assert restored.afe_gains == expected.gains

        assert captured == [False, True]
        assert transport.received_lines > 0
