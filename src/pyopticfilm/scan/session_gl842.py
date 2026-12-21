# SPDX-License-Identifier: GPL-3.0-or-later
"""Native scan session for the original GL842 OpticFilm 7200."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import replace
from math import ceil
from threading import Event

from pyopticfilm.asic.gl842 import Gl842
from pyopticfilm.asic.motor import create_fast_slope_table, create_scan_slope_table, slope_table_to_bytes
from pyopticfilm.asic.origin_gl842 import (
    MAX_HOME_HALF_STEPS,
    move_to_reference,
    prepare_image_origin,
    require_parked,
    return_home,
)
from pyopticfilm.device.model_7200 import MODEL_7200
from pyopticfilm.device.protocol import AsicDriver, FilmModel
from pyopticfilm.device.sensor_lookup import sensor_regs_for
from pyopticfilm.exceptions import MotorTimeoutError, ScanError, UsbError
from pyopticfilm.logging import get_logger
from pyopticfilm.scan.calibrate import Calibrator
from pyopticfilm.scan.exposure_gl842 import A11_ENHANCED_DPI, A11_ENHANCED_LPERIOD, timing_registers_7200
from pyopticfilm.scan.geometry import ScanGeometry, compute_calib_geometry, compute_geometry
from pyopticfilm.scan.lamp_gl842 import disable_lamp_timer
from pyopticfilm.scan.session import ScanSession

logger = get_logger(__name__)

_SLOPE_RAM_START = 0x10000
_SLOPE_RAM_STRIDE = 0x200
_STEPS_PER_TABLE_ENTRY = 2
_FIFO_DATA_REGISTER = 0x45
_FIFO_ADDRESS = 0x00820000
_IMAGE_BLOCK_LINES = 64
_CONTROL_TIMEOUT_MS = 400
_BULK_TIMEOUT_MS = 2000
_STOP_TIMEOUT_S = 2.0
_FEED_FINISH_TIMEOUT_S = 3.0
# The lab captured a successful reference return with FEEDL 1073.
_REFERENCE_HOME_HALF_STEPS = 1304
_RETURN_RESERVE_HALF_STEPS = 256
_REFERENCE_START_3600 = 20
_REFERENCE_MOVES_MAX_HALF_STEPS = 464


class Gl842ScanSession(ScanSession):
    """Configure 16-bit images and RGB references and read the GL842 FIFO."""

    _expose_film_base = False

    def __init__(
        self,
        asic: AsicDriver,
        model: FilmModel = MODEL_7200,
        calibrator: Calibrator | None = None,
    ) -> None:
        super().__init__(asic, model, calibrator)
        self._motor_control = 0

    def acquire_raw(
        self,
        geometry: ScanGeometry,
        *,
        method: str,
        lamp_on: bool,
        start_motor: bool,
        progress: Callable[[float], None] | None = None,
        cancel: Event | None = None,
    ) -> bytes:
        if not isinstance(self.asic, Gl842):
            raise ScanError("OpticFilm 7200 capture requires a GL842")
        self._check_cancel(cancel)
        self._validate_geometry(geometry, allow_gray=lamp_on and start_motor)

        with self.asic.preserve_lamp(on_success=not lamp_on):
            self.asic.set_scan_method(method)
            if lamp_on:
                self.asic.lamp_on()
                self.asic.wait_for_lamp(cancel)
            else:
                self.asic.lamp_off()
                time.sleep(0.2)  # Existing dark reference settle interval.

            half_steps_per_line = self.model.motor_base_ydpi * 2 // geometry.resolution
            scanned_half_steps = geometry.optical_line_count * half_steps_per_line
            return_bound: int | None
            if geometry.disable_buffer_full_move and geometry.resolution == 3600 and not lamp_on and not start_motor:
                # The measured parked 3600 dpi dark strip matches the
                # reference levels at SANE's shading position.
                require_parked(self.asic)
                return_bound = None
            elif geometry.disable_buffer_full_move:
                reference_position = move_to_reference(self.asic, cancel=cancel, repeats=1 if lamp_on else 2)
                return_bound = max(
                    _REFERENCE_HOME_HALF_STEPS,
                    reference_position + (scanned_half_steps if start_motor else 0) + _RETURN_RESERVE_HALF_STEPS,
                )
            else:
                return_bound = geometry.starty * 2 + scanned_half_steps + _RETURN_RESERVE_HALF_STEPS
                prepare_image_origin(self.asic, cancel=cancel)

            def finish_positioning() -> None:
                if return_bound is None:
                    require_parked(self.asic)
                else:
                    return_home(self.asic, max_half_steps=return_bound)

            try:
                self._check_cancel(cancel)
                raw = super().acquire_raw(
                    geometry,
                    method=method,
                    lamp_on=lamp_on,
                    start_motor=start_motor,
                    progress=progress,
                    cancel=cancel,
                )
            except BaseException:
                # Preserve the capture error if communications have also failed.
                try:
                    finish_positioning()
                except Exception:
                    logger.exception("OpticFilm 7200 could not confirm the home position after interrupted capture")
                raise
            finish_positioning()
            return raw

    def _gray_geometry(self, geometry: ScanGeometry) -> ScanGeometry:
        if (
            geometry.resolution != 3600
            or geometry.disable_buffer_full_move
            or geometry.exposure_lperiod != self.model.exposure_lperiod
            or geometry.host_downsample != 1
            or geometry.y_oversample != 1
            or geometry.lincnt_per_line != 1
            or geometry.num_staggered_lines
            or geometry.shift_g != self.model.ld_shift_g
        ):
            raise ValueError("Native greyscale requires a standard 3600 dpi OpticFilm 7200 image window")
        # Match the green plane of an RGB scan by discarding its alignment
        # rows, but omit the trailing rows that only the blue plane needs.
        leading_lines = geometry.leading_lines + geometry.shift_g
        rows = leading_lines + geometry.lines
        gray = replace(
            geometry,
            channels=1,
            line_bytes=geometry.line_bytes // 3,
            leading_lines=leading_lines,
            shift_r=0,
            shift_g=0,
            shift_b=0,
            optical_line_count=rows,
            register_lincnt=rows,
        )
        self._validate_geometry(gray, allow_gray=True)
        return gray

    def _validate_geometry(self, geometry: ScanGeometry, *, allow_gray: bool = False) -> None:
        if geometry.resolution not in self.model.resolutions_dpi:
            raise ScanError(f"Unsupported OpticFilm 7200 acquisition resolution {geometry.resolution}")
        clocks_per_pixel = self.model.optical_resolution // geometry.resolution
        width = geometry.pixel_endx - geometry.pixel_startx
        wire_pixels = width // clocks_per_pixel
        required_rows = (
            geometry.leading_lines + geometry.lines + geometry.max_color_shift + geometry.num_staggered_lines
        )

        full = compute_geometry(geometry.resolution, model=self.model)
        enhanced = geometry.exposure_lperiod == A11_ENHANCED_LPERIOD
        if enhanced and (geometry.resolution != A11_ENHANCED_DPI or geometry.disable_buffer_full_move):
            raise ScanError("OpticFilm 7200 Colour Enhancement requires a 3600 dpi image capture")
        min_sensor_x = full.pixel_startx
        scanned_half_steps = geometry.optical_line_count * (self.model.motor_base_ydpi * 2 // geometry.resolution)
        position_half_steps = 2 * geometry.starty
        far_half_steps = position_half_steps + scanned_half_steps
        if geometry.disable_buffer_full_move:
            strip = compute_calib_geometry(geometry.resolution, model=self.model)
            if geometry.starty != 0 or geometry.optical_line_count > strip.optical_line_count:
                raise ScanError("OpticFilm 7200 shading must stay in its reference area")
            if geometry.resolution == 3600:
                min_sensor_x = _REFERENCE_START_3600
            far_half_steps += _REFERENCE_MOVES_MAX_HALF_STEPS
        else:
            full_half_steps = 2 * full.starty + full.optical_line_count * (
                self.model.motor_base_ydpi * 2 // geometry.resolution
            )
            if geometry.starty < full.starty or far_half_steps > full_half_steps:
                raise ScanError("OpticFilm 7200 scan window exceeds the supported frame height")

        valid_channels = geometry.channels == 3 or (
            allow_gray
            and geometry.channels == 1
            and geometry.resolution == 3600
            and not geometry.disable_buffer_full_move
            and not enhanced
            and not geometry.max_color_shift
            and not geometry.num_staggered_lines
            and geometry.optical_line_count == required_rows
        )
        if (
            not valid_channels
            or geometry.depth != 16
            or not min_sensor_x <= geometry.pixel_startx < geometry.pixel_endx <= full.pixel_endx
            or geometry.pixel_startx % 2
            or geometry.pixel_endx % 2
            or width % clocks_per_pixel
            or geometry.optical_pixels != width
            or geometry.line_bytes != wire_pixels * geometry.channels * 2
            or not 0 <= geometry.leading_pixels < wire_pixels
            or not 16 <= geometry.pixels <= wire_pixels - geometry.leading_pixels
            or geometry.leading_lines < 0
            or geometry.lines < 1
            or geometry.lincnt_register != geometry.optical_line_count
            or geometry.optical_line_count < required_rows
            or geometry.register_dpiset != full.register_dpiset
            or (not enhanced and geometry.exposure_lperiod != full.exposure_lperiod)
        ):
            raise ScanError("Invalid OpticFilm 7200 scan window")
        if far_half_steps + _RETURN_RESERVE_HALF_STEPS > MAX_HOME_HALF_STEPS:
            raise ScanError("OpticFilm 7200 capture exceeds the carriage travel bound")

    def _configure(self, geometry: ScanGeometry, *, home_seek: bool = False) -> None:
        if home_seek:
            raise ScanError("OpticFilm 7200 movement uses its own home programme")

        protocol = self.asic.protocol
        regs = self.regs
        cache = self.model.boot_register_map()
        cache.update(sensor_regs_for(self.model, geometry.resolution))
        apply_frontend = getattr(self.asic, "apply_frontend_for_scan", None)
        if not callable(apply_frontend):
            raise ScanError("OpticFilm 7200 requires a programmable analogue frontend")
        apply_frontend(resolution=geometry.resolution, method="transparency")

        cache[0x01] = regs.SHDAREA
        cache[0x02] = 0
        cache[0x03] = disable_lamp_timer((cache[0x03] | regs.XPASEL) & ~(0x40 | regs.LAMPPWR))
        if self._lamp_requested:
            cache[0x03] |= regs.LAMPPWR
        # SANE GL842 selects the AD9826 green input for single-channel scans.
        cache[0x04] = 0x5A if geometry.channels == 1 else 0x62
        cache[0x05] = 0x40  # 1200 hardware DPI, gamma off
        cache.update(timing_registers_7200(geometry.exposure_lperiod))
        cache[0x2E] = cache[0x2F] = 0x7F

        self._set24(cache, 0x25, geometry.lincnt_register)
        self._set16(cache, 0x2C, geometry.register_dpiset)
        self._set16(cache, 0x30, geometry.pixel_startx)
        self._set16(cache, 0x32, geometry.pixel_endx)
        cache[0x34] = geometry.dummy_pixel
        self._set24(cache, 0x35, geometry.line_bytes)
        self._lperiod = geometry.exposure_lperiod

        profile = self.model.motor_profile
        scan = create_scan_slope_table(
            ydpi=geometry.resolution,
            # A11 motor prep (0x10016038) uses the register word. TGTime
            # already lengthens the hardware clock for both CCD and motor.
            exposure=(cache[0x38] << 8) | cache[0x39],
            base_ydpi=self.model.motor_base_ydpi,
            step_multiplier=_STEPS_PER_TABLE_ENTRY,
            profile=profile,
        )
        fast = create_fast_slope_table(step_multiplier=_STEPS_PER_TABLE_ENTRY, profile=profile)
        scan_steps = len(scan.table) // _STEPS_PER_TABLE_ENTRY
        fast_steps = len(fast.table) // _STEPS_PER_TABLE_ENTRY
        fast_feed = geometry.starty > 900
        approach_steps = scan_steps + (2 * fast_steps if fast_feed else 0)
        feedl = max(1, (geometry.starty << profile.step_type) - approach_steps)
        self._set24(cache, 0x3D, feedl)
        self._feedl = feedl

        cache[0x21] = cache[0x24] = cache[0x69] = scan_steps
        cache[0x5F] = cache[0x6A] = fast_steps
        cache[0x1E] &= 0xF0
        for address in (0x67, 0x68):
            cache[address] = (cache[address] & 0x3F) | (profile.step_type << 6)
        # SANE clears Z1MOD and Z2MOD above 600 dpi. All 7200 modes qualify.
        self._set24(cache, 0x60, 0)
        self._set24(cache, 0x63, 0)

        self._motor_control = regs.MTRPWR
        if fast_feed:
            self._motor_control |= regs.FASTFED
        if geometry.disable_buffer_full_move or geometry.resolution >= 2400:
            self._motor_control |= regs.ACDCDIS

        protocol.write_register(0x02, 0)
        scan_bytes = slope_table_to_bytes(scan.table)
        fast_bytes = slope_table_to_bytes(fast.table)
        for slot, data in enumerate((scan_bytes, scan_bytes, scan_bytes, fast_bytes, fast_bytes)):
            protocol.write_legacy_ram(_SLOPE_RAM_START + slot * _SLOPE_RAM_STRIDE, data)
        for address, value in sorted(cache.items()):
            # The RAM pointer registers belong to the just-completed upload.
            if address not in {0x02, 0x0B, 0x0D, 0x2A, 0x2B}:
                protocol.write_register(address, value)
        self.asic._reg_cache.update(cache)

    def _begin_scan(self, *, start_motor: bool = True) -> None:
        protocol = self.asic.protocol
        if protocol.read_register(0x02, timeout_ms=_CONTROL_TIMEOUT_MS) != 0:
            raise ScanError("OpticFilm 7200 motor was armed before the scan")
        protocol.write_register(0x0D, 1)
        scan = self.regs.SHDAREA | self.regs.SCAN
        protocol.write_register(0x01, scan)
        self.asic._reg_cache[0x01] = scan
        if start_motor:
            protocol.write_register(0x02, self._motor_control)
            self.asic._reg_cache[0x02] = self._motor_control
            if protocol.read_register(0x02, timeout_ms=_CONTROL_TIMEOUT_MS) != self._motor_control:
                raise ScanError("OpticFilm 7200 did not accept the scan motor settings")
        protocol.write_register(0x0F, int(start_motor))

    def _end_scan(self) -> None:
        protocol = self.asic.protocol
        regs = self.regs
        try:
            protocol.write_register(0x01, regs.SHDAREA, timeout_ms=_CONTROL_TIMEOUT_MS)
            self.asic._reg_cache[0x01] = regs.SHDAREA
            deadline = time.monotonic() + _STOP_TIMEOUT_S
            while True:
                status = protocol.read_register(0x41, timeout_ms=_CONTROL_TIMEOUT_MS)
                activity = protocol.read_register(0x40, timeout_ms=_CONTROL_TIMEOUT_MS)
                if not (status & regs.STATUS_MOTORENB or activity & (regs.MOTMFLG | regs.DATAENB)):
                    break
                if time.monotonic() >= deadline:
                    raise MotorTimeoutError("OpticFilm 7200 motor did not stop after scan")
                time.sleep(0.02)
        finally:
            protocol.write_register(0x02, 0, timeout_ms=_CONTROL_TIMEOUT_MS)
            self.asic._reg_cache[0x02] = 0

    def _read_valid_words(self) -> int:
        protocol = self.asic.protocol
        low = protocol.read_register(0x44, timeout_ms=_CONTROL_TIMEOUT_MS)
        mid = protocol.read_register(0x43, timeout_ms=_CONTROL_TIMEOUT_MS)
        high = protocol.read_register(0x42, timeout_ms=_CONTROL_TIMEOUT_MS) & 0x0F
        return (high << 16) | (mid << 8) | low

    def _wait_feed(self, cancel: Event | None) -> None:
        super()._wait_feed(cancel)
        deadline = time.monotonic() + _FEED_FINISH_TIMEOUT_S
        while not self.asic.read_status().is_feeding_finished:
            self._check_cancel(cancel)
            if time.monotonic() >= deadline:
                raise MotorTimeoutError("OpticFilm 7200 feed completion flag did not arrive")
            time.sleep(0.02)

    def _acquire(
        self,
        geometry: ScanGeometry,
        *,
        progress: Callable[[float], None] | None,
        cancel: Event | None,
        wait_feed: bool = True,
    ) -> bytes:
        if wait_feed:
            self._wait_feed(cancel)

        total = geometry.total_bytes
        block_bytes = total if geometry.disable_buffer_full_move else _IMAGE_BLOCK_LINES * geometry.line_bytes
        base_period = self.model.exposure_lperiod
        # A bulk request may wait on the CCD. Preserve the existing allowance
        # per optical line when the effective A11 period is longer.
        bulk_timeout_ms = ceil(_BULK_TIMEOUT_MS * max(1.0, geometry.exposure_lperiod / base_period))
        protocol = self.asic.protocol
        raw = bytearray()
        while len(raw) < total:
            self._wait_data(cancel)
            pending = min(total - len(raw), block_bytes)
            protocol.bulk_read_begin(
                pending, addr=_FIFO_ADDRESS, register=_FIFO_DATA_REGISTER, timeout_ms=_CONTROL_TIMEOUT_MS
            )
            try:
                while pending:
                    self._check_cancel(cancel)
                    data = protocol.bulk_read_chunk(pending, timeout_ms=bulk_timeout_ms)
                    if len(data) > pending:
                        raise UsbError("OpticFilm 7200 returned more bytes than its FIFO request")
                    pending -= len(data)
                    raw.extend(data)
            except BaseException:
                try:
                    self._end_scan()
                    protocol.abort_bulk_stream(pending_bytes=pending)
                except Exception:
                    logger.exception("OpticFilm 7200 could not clear the interrupted FIFO transfer")
                raise
            if progress is not None:
                progress(len(raw) / total)
        return bytes(raw)
