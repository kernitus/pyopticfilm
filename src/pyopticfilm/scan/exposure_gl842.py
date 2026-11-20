# SPDX-License-Identifier: GPL-3.0-or-later
"""Exposure register words for the original OpticFilm 7200."""

from __future__ import annotations

# ScndrvU.drv 3.3.0.4, 0x10021674 through the timing setters at 0x10017282.
# The 3600 dpi Negative preset with QuickScan Colour Enhancement selected
# sets LPERIOD to 35204 and TGTime to 1. Each timing word spans two clocks.
A11_ENHANCED_LPERIOD = 70408
A11_ENHANCED_DPI = 3600
A11_ENHANCED_DEVICE_REVISION = 0x0306


def timing_registers_7200(exposure_lperiod: int) -> dict[int, int]:
    """Translate an effective line period into GL842 exposure register bytes."""
    if exposure_lperiod == A11_ENHANCED_LPERIOD:
        shift = 1
        rgb_words = (27779, 20354, 5504)
    else:
        shift = 0
        rgb_words = (11008, 11008, 11008)

    period = exposure_lperiod >> shift
    if not 0 < period <= 0xFFFF:
        raise ValueError("OpticFilm 7200 line period must fit a GL842 timing word")

    rgb = b"".join(word.to_bytes(2, "big") for word in rgb_words)
    return dict(enumerate(rgb, 0x10)) | {0x1C: 0x40 | shift, 0x38: period >> 8, 0x39: period & 0xFF}
