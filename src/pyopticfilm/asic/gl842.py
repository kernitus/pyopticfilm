# SPDX-License-Identifier: GPL-3.0-or-later
"""GL842 chip operations for OpticFilm 7200.

Boot sequences ported from SANE genesys ``gl842.cpp`` (7200 path).
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from threading import Event

from pyopticfilm.asic.gl845 import DEFAULT_HOME_TIMEOUT_S, Gl845
from pyopticfilm.asic.origin_gl842 import recover_home
from pyopticfilm.device.model_7200 import MODEL_7200
from pyopticfilm.device.protocol import FilmModel, ScanMethod
from pyopticfilm.device.sensor_lookup import frontend_regs_for
from pyopticfilm.exceptions import AsicError
from pyopticfilm.logging import get_logger
from pyopticfilm.scan import lamp_gl842
from pyopticfilm.scan.calib_gl128 import AFE_GAIN_MAX, AFE_OFFSET_MAX, AFE_OFFSET_SIGN, AfeFrontend
from pyopticfilm.usb.protocol import GenesysUsbProtocol

logger = get_logger(__name__)

ParkedWhite = tuple[AfeFrontend, tuple[float, float, float] | None]


class Gl842(Gl845):
    """GL842 ASIC with legacy register commands and an AD9826 frontend."""

    REVERSE_SCAN_HOME = False

    def __init__(self, protocol: GenesysUsbProtocol, model: FilmModel = MODEL_7200) -> None:
        super().__init__(protocol, model)
        protocol.use_legacy_registers()
        self._lamp_on_since: float | None = None
        self.booted_cold = True
        self.parked_white: ParkedWhite | None = None

    @property
    def lamp_warmup_started(self) -> bool:
        return self._lamp_on_since is not None

    def _write_lamp(self, value: int, previous: int) -> None:
        address = self.registers.REG_0x03
        if previous != value:
            self.protocol.write_register(address, value, timeout_ms=400)
        self._reg_cache[address] = value

    def lamp_on(self) -> None:
        """Start or continue warming the transparency lamp with A11's timer setting."""
        if self._scan_method == "infrared":
            raise AsicError(f"{self.model.model} does not support infrared")
        control = self.registers.REG_0x03
        power = self.registers.LAMPPWR
        source = self.registers.XPASEL
        previous = self.protocol.read_register(control, timeout_ms=400)
        # The current lamp must be lit before an existing on-time is reusable.
        known_on = previous & power and previous & source and self.read_status().is_lamp_on
        self._write_lamp(lamp_gl842.disable_lamp_timer(previous | power | source), previous)
        if self._lamp_on_since is None or not known_on:
            self._lamp_on_since = lamp_gl842.time.monotonic()

    def lamp_off(self) -> None:
        """Switch off the lamp and forget its warm-up time."""
        previous = self.protocol.read_register(self.registers.REG_0x03, timeout_ms=400)
        self._write_lamp(previous & ~self.registers.LAMPPWR, previous)
        self._lamp_on_since = None

    def wait_for_lamp(self, cancel: Event | None = None) -> None:
        """Wait for the remainder of A11's warm-up interval and confirm light."""
        lamp_gl842.wait_for_warmup(self._lamp_on_since, cancel)
        if not self.read_status().is_lamp_on:
            self._lamp_on_since = None
            raise AsicError("OpticFilm 7200 reported the lamp off after warm-up")

    @contextmanager
    def preserve_lamp(self, *, on_success: bool = True) -> Iterator[None]:
        """Save lamp selection, power and on-time for a temporary capture or failure."""
        address = self.registers.REG_0x03
        original = self.protocol.read_register(address, timeout_ms=400)
        original_since = self._lamp_on_since if original & self.registers.LAMPPWR else None

        def restore() -> None:
            self._lamp_on_since = None
            self._write_lamp(original, self.protocol.read_register(address, timeout_ms=400))
            self._lamp_on_since = original_since

        try:
            yield
        except BaseException as exc:
            try:
                restore()
            except Exception as cleanup:  # noqa: BLE001
                exc.add_note(f"Could not restore OpticFilm 7200 lamp state: {cleanup}")
            raise
        else:
            if on_success:
                restore()

    def update_home_sensor_gpio(self) -> None:
        """The original 7200 reports its home switch directly in status register 0x41."""

    def home(self, *, timeout_s: float = DEFAULT_HOME_TIMEOUT_S, wait: bool = True) -> None:
        """Confirm the carriage is parked, with a short seek on the opted-in model."""
        if not self._initialized:
            raise AsicError("Call init() before checking the OpticFilm 7200 home position")
        if self.model.scan_ready and wait:
            recover_home(self, timeout_s=timeout_s)
            return
        if not self.is_at_home():
            if self.model.scan_ready:
                raise AsicError("OpticFilm 7200 homing requires waiting for the motor to stop")
            raise AsicError("Park the OpticFilm 7200 carriage with SANE or the vendor driver before trying again.")

    def asic_boot(self, *, cold: bool | None = None) -> None:
        if cold is None:
            cold = self.is_cold_boot()
        self.booted_cold = cold
        logger.info("gl842 asic_boot cold=%s model=%s", cold, self.model.name)

        if cold:
            self.soft_reset()
            self._lamp_on_since = None
            self.parked_white = None

        regs = self.model.boot_register_map()
        # Power policy is managed separately, so boot keeps the lamp's actual state.
        regs[0x03] = self.protocol.read_register(self.registers.REG_0x03, timeout_ms=400)
        pairs = sorted(regs.items())
        self.protocol.write_registers(pairs)
        self._reg_cache = dict(regs)

        self.protocol.write_0x8c(0x10, 0x94)

        for addr in (0x2A, 0x2B):
            self.protocol.write_register(addr, 0x00)
            self._reg_cache[addr] = 0x00

        self._init_gpio()
        time.sleep(0.1)
        logger.info("gl842 asic_boot complete")

    def _frontend_registers(self, method: ScanMethod | str | None, resolution: int | None) -> Mapping[int, int]:
        if resolution is None:
            return self.model.frontend_regs
        return frontend_regs_for(self.model, resolution, method=method or self._scan_method)

    def frontend_for_scan(
        self,
        *,
        method: ScanMethod | str | None = None,
        resolution: int | None = None,
    ) -> AfeFrontend:
        """Return the last commanded frontend or the complete model defaults."""
        registers = self._frontend_registers(method, resolution)
        return AfeFrontend(
            gains=self.last_afe_gains or (registers[0x02], registers[0x03], registers[0x04]),
            offsets=self.last_afe_offsets or (registers[0x05], registers[0x06], registers[0x07]),
        )

    def apply_frontend_for_scan(
        self,
        *,
        resolution: int | None = None,
        method: ScanMethod | str | None = None,
    ) -> None:
        """Reapply the frontend state for calibration strips and images."""
        frontend = self.frontend_for_scan(method=method, resolution=resolution)
        self.apply_afe_frontend(frontend, method=method, resolution=resolution)

    def apply_afe_frontend(
        self,
        frontend: AfeFrontend,
        *,
        method: ScanMethod | str | None = None,
        resolution: int | None = None,
    ) -> None:
        """Program the AD9826 and retain its complete gain and offset codes."""
        if any(not 0 <= gain <= AFE_GAIN_MAX for gain in frontend.gains):
            raise ValueError("AD9826 gain codes must fit in six bits")
        if any(not 0 <= offset <= (AFE_OFFSET_SIGN | AFE_OFFSET_MAX) for offset in frontend.offsets):
            raise ValueError("AD9826 offset codes must fit in nine bits")
        settings = frontend.as_fe_writes()
        feset = self._frontend_feset()
        if feset != self.registers.FESET_ADI:
            raise AsicError(f"Unsupported frontend type FESET={feset:#x} (need ADI=0x2)")

        registers = self._frontend_registers(method, resolution)
        self._wait_frontend_ready()
        self.protocol.write_fe_register(0x00, registers[0x00])
        self.protocol.write_fe_register(0x01, registers[0x01])
        for address, value in settings:
            self.protocol.write_fe_register(address, value)
        self.last_afe_gains = frontend.gains
        self.last_afe_offsets = frontend.offsets
        logger.debug("GL842 AFE applied gains=%s offsets=%s", frontend.gains, frontend.offsets)
