# SPDX-License-Identifier: GPL-3.0-or-later
"""Lamp policy recovered from Plustek's original 7200 Windows driver."""

from __future__ import annotations

import time
from threading import Event

from pyopticfilm.exceptions import ScanCancelled

A11_WARMUP_SECONDS = 60
A11_LAMP_ON_AT_EXIT = True
_LAMPDOG = 0x80
_LAMPTIM = 0x0F


def disable_lamp_timer(register: int) -> int:
    """Apply the A11 LampOffTime=0 branch for the GL842 revision."""
    # A11 0x1000bb2a calls the setters at 0x100067b0 and 0x10006950.
    return (register & ~_LAMPDOG) | _LAMPTIM


def warmup_remaining(ignited_at: float | None, now: float, duration: float = A11_WARMUP_SECONDS) -> float:
    """Return the unelapsed part of the configured warm-up interval."""
    # A11 0x100037c8 uses GetTickCount and multiplies the setting by 1000.
    if ignited_at is None or now < ignited_at:
        return duration
    return max(0.0, duration - (now - ignited_at))


def wait_for_warmup(ignited_at: float | None, cancel: Event | None = None) -> None:
    remaining = warmup_remaining(ignited_at, time.monotonic())
    if cancel is not None and cancel.wait(remaining):
        raise ScanCancelled("Scan cancelled while the OpticFilm 7200 lamp was warming up")
    if cancel is None and remaining > 0:
        time.sleep(remaining)
