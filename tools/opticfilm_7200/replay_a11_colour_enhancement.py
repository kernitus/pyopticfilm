"""Replay the A11 exposure setters and motor target with a memory register bank."""

import argparse
import json
import struct
from pathlib import Path

from replay_a11 import (
    A11,
    DRIVER_SHA256,
    PARAMETERS,
    REGISTERS,
    STACK,
    STATE,
    VTABLE,
    new_cpu,
    preset_registers,
    read_pinned,
    run,
    timing,
)
from unicorn.x86_const import UC_X86_REG_EBP, UC_X86_REG_ECX

from pyopticfilm.asic.motor import create_scan_slope_table
from pyopticfilm.device.model_7200 import MODEL_7200
from pyopticfilm.scan.exposure_gl842 import (
    A11_ENHANCED_DEVICE_REVISION,
    A11_ENHANCED_DPI,
    A11_ENHANCED_LPERIOD,
    timing_registers_7200,
)


def motor_target(driver, settings, medium, after_setters):
    """Run the image-motor calculation up to ramp-table selection."""
    cpu = new_cpu(driver, 0x50000)

    def word(address, value):
        cpu.mem_write(address, struct.pack("<I", value))

    word(STATE, VTABLE)
    word(VTABLE + 4, REGISTERS - STATE - 4)
    word(STATE + 4, REGISTERS)
    word(STATE + 8, REGISTERS)
    word(STATE + 0x24, A11_ENHANCED_DEVICE_REVISION)
    word(STATE + 0x1C0, PARAMETERS)
    word(0x100426FC, 8)
    motor_dpi = int(settings[A11]["MotorDpi"]["value"])
    word(PARAMETERS + 32, motor_dpi)

    bank = bytearray(preset_registers(settings, medium))
    bank[0x38:0x3A] = struct.pack(">H", after_setters["period"])
    bank[0x10:0x16] = struct.pack(">3H", *after_setters["rgb_words"])
    bank[0x1C] = bank[0x1C] & 0xF8 | after_setters["shift"]
    # Half step and zero extra lines from the original 7200 native trace.
    bank[0x67] = bank[0x67] & 0x3F | 0x40
    bank[0x1E] &= 0xF0
    cpu.mem_write(REGISTERS, bytes(bank))
    cpu.reg_write(UC_X86_REG_ECX, STATE)
    cpu.mem_write(STACK, struct.pack("<3I", 0, A11_ENHANCED_DPI, 0))
    run(cpu, 0x10016038, 0x10016222)
    (target,) = struct.unpack("<i", cpu.mem_read(cpu.reg_read(UC_X86_REG_EBP) - 8, 4))
    return target, bank, motor_dpi


def line_padding(driver, settings, medium, enabled, bank, *, high_speed):
    """Replay the later transfer-rate calculation for a measured-width RGB16 line."""
    cpu = new_cpu(driver, 0x50000)

    def word(address, value):
        cpu.mem_write(address, struct.pack("<I", value))

    # Link a minimal USB state subobject to the driver register bank.
    usb_state = STATE + 0x6000
    word(STATE, VTABLE)
    word(VTABLE + 4, REGISTERS - STATE - 4)
    word(VTABLE + 0x0C, usb_state - STATE)
    word(usb_state + 0x24, A11_ENHANCED_DEVICE_REVISION)
    word(usb_state + 0x28, int(high_speed))
    word(usb_state + 0x2C, int(settings[A11 + r"\speed1"]["SystemClock"]["value"]))
    word(STATE + 4, REGISTERS)
    word(STATE + 8, REGISTERS)
    word(STATE + 0xC0, enabled)
    word(STATE + 0x1C0, PARAMETERS)
    word(0x10042810, 8)  # TransferRate registry slot
    word(0x1004287C, 24)  # LineSel registry slot
    rate = settings[A11 + f"\\{medium}\\Color\\3600"].get("TransferRate", settings[A11]["TransferRate"])
    transfer_rates = [int(rate_token) for rate_token in rate["value"].split(",")]
    cpu.mem_write(PARAMETERS + 32, struct.pack("<4I", *transfer_rates))

    bank = bytearray(bank)
    bank[0x04] = 0x62
    for address, value in ((0x2C, 600), (0x30, 218), (0x32, 10422)):
        bank[address : address + 2] = value.to_bytes(2, "big")
    cpu.mem_write(REGISTERS, bytes(bank))
    frame = STACK - 0x100
    cpu.reg_write(UC_X86_REG_EBP, frame)
    word(frame - 0x48, STATE)
    run(cpu, 0x10021CF7, 0x10021F7E)
    configured = cpu.mem_read(REGISTERS, 0x40)
    return {
        "transfer_rate": transfer_rates[int(high_speed)],
        "period": int.from_bytes(configured[0x38:0x3A], "big"),
        "extra_lines": int(configured[0x1E]) & 0x0F,
    }


def colour_enhancement(driver, settings):
    result = {}
    for label, medium, enabled in (
        ("positive_control", "Positive", 0),
        ("negative_preset_without_runtime_overrides", "Negative", 0),
        ("negative_colour_enhancement", "Negative", 1),
    ):
        timing_run = timing(driver, settings, medium, enabled)
        after_setters = timing_run["after_setters"]
        if after_setters["effective_rgb"] is None:
            result[label] = {**timing_run, "image_recipe_verified": False}
            continue
        target, bank, motor_dpi = motor_target(driver, settings, medium, after_setters)
        period = after_setters["period"]
        effective_period = period << after_setters["shift"]
        port = timing_registers_7200(A11_ENHANCED_LPERIOD if enabled else MODEL_7200.exposure_lperiod)
        if effective_period != (A11_ENHANCED_LPERIOD if enabled else MODEL_7200.exposure_lperiod) or any(
            value != bank[address] for address, value in port.items()
        ):
            raise ValueError("OpticFilm 7200 register programming disagrees with the A11 exposure setters")
        slope = create_scan_slope_table(
            ydpi=A11_ENHANCED_DPI, exposure=period, base_ydpi=motor_dpi, step_multiplier=2, profile=MODEL_7200
        )
        if target != slope.table[-1]:
            raise ValueError("OpticFilm 7200 terminal motor step disagrees with A11")
        padding = {
            "full_speed": line_padding(driver, settings, medium, enabled, bank, high_speed=False),
            "high_speed": line_padding(driver, settings, medium, enabled, bank, high_speed=True),
        }
        if enabled and any(state["extra_lines"] or state["period"] != period for state in padding.values()):
            raise ValueError("Colour Enhancement timing changed during A11 transfer-rate preparation")
        result[label] = {
            **timing_run,
            "effective_period": effective_period,
            "effective_motor_step_table_word": target,
            "pyopticfilm_slope": slope.table,
            "line_padding_at_5102_rgb16_pixels": padding,
            "register_bytes": {hex(address): hex(value) for address, value in port.items()},
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", type=Path)
    parser.add_argument("settings", type=Path)
    args = parser.parse_args()
    image = read_pinned(args.driver, DRIVER_SHA256)
    config = json.loads(args.settings.read_text())
    print(json.dumps(colour_enhancement(image, config), indent=2))
