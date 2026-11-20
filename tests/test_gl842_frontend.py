# SPDX-License-Identifier: GPL-3.0-or-later
"""Exercise the OpticFilm 7200 analogue frontend on a simulated GL842."""

import pytest

from pyopticfilm.asic.gl842 import Gl842
from pyopticfilm.exceptions import UsbError
from pyopticfilm.scan.calib_gl128 import AfeFrontend
from pyopticfilm.usb.fake import FakeUsbTransport
from pyopticfilm.usb.protocol import REQUEST_BUFFER, VALUE_GET_REGISTER, VALUE_SET_REGISTER, GenesysUsbProtocol
from pyopticfilm.usb.trace import UsbTransaction


class _Ad9826Transport(FakeUsbTransport):
    def __init__(self) -> None:
        super().__init__(registers={0x04: 0x22})
        self.frontend: dict[int, int] = {}
        self.fail_frontend_index: int | None = None

    def _handle_control(self, txn: UsbTransaction) -> bytes:
        if txn.request == REQUEST_BUFFER and txn.value in (VALUE_GET_REGISTER, VALUE_SET_REGISTER):
            raise UsbError("GL842 requires separate register selection and access")
        return super()._handle_control(txn)

    def _after_register_write(self, addr: int, value: int) -> None:
        if addr == 0x3B:
            frontend_index = self.registers[0x51]
            if frontend_index == self.fail_frontend_index:
                self.fail_frontend_index = None
                raise UsbError("interrupted write")
            self.frontend[frontend_index] = self.registers[0x3A] << 8 | value


def test_gl842_applies_full_width_offsets_at_init_and_after_calibration():
    usb = _Ad9826Transport()
    asic = Gl842(GenesysUsbProtocol(usb))
    asic.set_frontend_init()

    assert asic.frontend_for_scan() == AfeFrontend(offsets=(265, 1, 260), gains=(46, 23, 32))
    assert tuple(usb.frontend[i] for i in range(5, 8)) == (265, 1, 260)

    calibrated = AfeFrontend(offsets=(37, 511, 259), gains=(0, 63, 19))
    asic.apply_afe_frontend(calibrated, resolution=3600)
    usb.frontend.clear()
    asic.apply_frontend_for_scan(resolution=3600)

    assert asic.frontend_for_scan() == calibrated
    assert tuple(usb.frontend[i] for i in range(2, 5)) == calibrated.gains
    assert tuple(usb.frontend[i] for i in range(5, 8)) == calibrated.offsets


def test_gl842_failed_frontend_write_can_be_restored():
    usb = _Ad9826Transport()
    asic = Gl842(GenesysUsbProtocol(usb))
    asic.set_frontend_init()
    saved_frontend = asic.frontend_for_scan()
    saved_registers = dict(usb.frontend)

    usb.fail_frontend_index = 0x06
    with pytest.raises(UsbError, match="interrupted write"):
        asic.apply_afe_frontend(AfeFrontend(offsets=(265, 257, 2), gains=(32, 8, 18)))

    assert asic.frontend_for_scan() == saved_frontend
    assert usb.frontend[0x02] == 32
    asic.apply_frontend_for_scan()
    assert usb.frontend == saved_registers
