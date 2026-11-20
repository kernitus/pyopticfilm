# SPDX-License-Identifier: GPL-3.0-or-later
"""GL842 chip operations for OpticFilm 7200.

Boot sequences ported from SANE genesys ``gl842.cpp`` (7200 path).
"""

from __future__ import annotations

import time
from collections.abc import Mapping

from pyopticfilm.asic.gl845 import Gl845
from pyopticfilm.device.model_7200 import MODEL_7200
from pyopticfilm.device.protocol import FilmModel, ScanMethod
from pyopticfilm.device.sensor_lookup import frontend_regs_for
from pyopticfilm.exceptions import AsicError
from pyopticfilm.logging import get_logger
from pyopticfilm.scan.calib_gl128 import AFE_GAIN_MAX, AFE_OFFSET_MAX, AFE_OFFSET_SIGN, AfeFrontend
from pyopticfilm.usb.protocol import GenesysUsbProtocol

logger = get_logger(__name__)


class Gl842(Gl845):
    """GL842 ASIC with legacy register commands and an AD9826 frontend."""

    REVERSE_SCAN_HOME = False

    def __init__(self, protocol: GenesysUsbProtocol, model: FilmModel = MODEL_7200) -> None:
        super().__init__(protocol, model)
        protocol.use_legacy_registers()

    def update_home_sensor_gpio(self) -> None:
        """The original 7200 reports its home switch directly in status register 0x41."""

    def asic_boot(self, *, cold: bool | None = None) -> None:
        if cold is None:
            cold = self.is_cold_boot()
        logger.info("gl842 asic_boot cold=%s model=%s", cold, self.model.name)

        if cold:
            self.soft_reset()

        regs = self.model.boot_register_map()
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
