"""Replay the A11 timing and white-reference instructions in memory with Unicorn 2.1.4."""

import argparse
import json
import struct
from pathlib import Path

import numpy as np
from check_silverfast_request import STACK, STATE, new_cpu, read_pinned
from unicorn.x86_const import UC_X86_REG_EAX, UC_X86_REG_EBP, UC_X86_REG_ECX, UC_X86_REG_EIP, UC_X86_REG_ESP

DRIVER_SHA256 = "a13416adb0fb9ead40b85700c6f991ccd17880b7764314ba1b4f6b4de895a899"
A11 = r"SOFTWARE\Film Scanner\A11\VxD\VID_07b3&PID_0807"
PARAMETERS = STATE + 0x1000
REGISTERS = STATE + 0x2004
VTABLE = STATE + 0x3000


def run(cpu, start, stop, count=10000):
    cpu.emu_start(start, stop, count=count)
    if cpu.reg_read(UC_X86_REG_EIP) != stop:
        raise ValueError(f"Execution stopped early at {cpu.reg_read(UC_X86_REG_EIP):#x}")


def preset_registers(settings, medium):
    bank = bytearray(256)
    for key in (A11, A11 + r"\speed1"):
        pairs = bytes.fromhex(settings[key]["0"]["value"])
        for offset, value in zip(pairs[::2], pairs[1::2], strict=True):
            bank[offset] = value
    for name, entry in settings[A11 + f"\\{medium}\\Color\\3600"].items():
        if entry["type"] != 3 or name.startswith("-"):
            continue
        data = bytes.fromhex(entry["value"])
        address, separator, mask_text = name.partition(".")
        address = int(address, 16)
        if separator:
            mask = int(mask_text, 16)
            bank[address] = (bank[address] & ~mask) | (data[0] & mask)
        else:
            bank[address : address + len(data)] = data
    return bytes(bank)


def timing(driver, settings, medium, phase):
    cpu = new_cpu(driver, 0x50000)

    def word(address, value):
        cpu.mem_write(address, struct.pack("<I", value))

    def registers():
        bank = bytes(cpu.mem_read(REGISTERS, 0x40))
        period = int.from_bytes(bank[0x38:0x3A], "big")
        rgb = struct.unpack_from(">3H", bank, 0x10)
        shift = bank[0x1C] & 7
        return {
            "period": period,
            "rgb_words": list(rgb),
            "shift": shift,
            "reg17": hex(bank[0x17]),
            "effective_rgb": [(period - value) << shift for value in rgb] if period >= max(rgb) else None,
        }

    # The object exposes separate register-bank and configuration interfaces.
    # Place unused subobjects at offset zero and point the register accessors at one bank.
    word(STATE, VTABLE)
    word(VTABLE + 4, REGISTERS - STATE - 4)
    word(STATE + 4, REGISTERS)
    word(STATE + 8, REGISTERS)
    word(STATE + 0x24, 0x0306)
    word(STATE + 0xC0, phase)
    word(STATE + 0x1C0, PARAMETERS)
    cpu.mem_write(REGISTERS, preset_registers(settings, medium))
    options = settings[A11 + "\\" + medium]
    for index, (slot, entries) in enumerate(
        (
            (0x10042900, [int(options["MultiTG"]["value"])]),
            (0x100427EC, [int(v) for v in options["PostTG"]["value"].split(",")]),
            (0x1004275C, [int(settings[A11 + r"\speed1"]["SensorSpeed"]["value"])]),
        ),
        1,
    ):
        word(slot, 8 * index)
        cpu.mem_write(PARAMETERS + 32 * index, struct.pack(f"<{len(entries)}I", *entries))

    # Only a formatting import is needed before the chosen stop at the completed setters.
    # The return value of this sprintf-style call is unused by the timing calculation.
    formatter = STATE + 0x4000
    cpu.mem_write(formatter, b"\xc3")
    word(0x1003E180, formatter)
    cpu.reg_write(UC_X86_REG_ECX, STATE)
    before = registers()
    run(cpu, 0x10021674, 0x10021987)
    before_scaling = registers()
    run(cpu, 0x10021987, 0x10021A4F)
    frame = cpu.reg_read(UC_X86_REG_EBP)
    percentages = struct.unpack("<3I", cpu.mem_read(frame - 0x28, 12))
    run(cpu, 0x10021A4F, 0x10017282)
    return {
        "medium": medium,
        "caller_field_0xc0": phase,
        "preset": before,
        "before_posttg": before_scaling,
        "posttg_per_cent": list(percentages),
        "after_setters": registers(),
    }


def white_statistics(driver, shading_file):
    cpu = new_cpu(driver, 0x50000)
    with np.load(shading_file, allow_pickle=False) as shading:
        profile = np.ascontiguousarray(shading["white"], dtype="<u2")
    if profile.ndim != 2 or profile.shape[1] != 3 or profile.nbytes > 0x10000:
        raise ValueError("Expected a single interleaved RGB16 reference line")
    cpu.mem_write(STATE, profile.tobytes())
    peaks = []
    for channel in range(3):
        cpu.reg_write(UC_X86_REG_ESP, STACK)
        cpu.mem_write(STACK, struct.pack("<5I", STACK + 0x100, STATE + channel * 2, len(profile), 3, 4))
        run(cpu, 0x10027497, STACK + 0x100, count=250000)
        peaks.append(cpu.reg_read(UC_X86_REG_EAX) & 0xFFFF)
    # Independent check of the instructions, including the short group at the right edge.
    expected = np.max(
        [block.mean(axis=0).astype(int) for block in np.array_split(profile, np.arange(4, len(profile), 4))], axis=0
    )
    if peaks != expected.tolist():
        raise ValueError("Reconstructed statistic disagrees with the driver")
    return {
        "capture": shading_file.parent.name,
        "columns": len(profile),
        "vendor_statistic_rgb": peaks,
        "percentile99_rgb": np.percentile(profile, 99, axis=0).round(2).tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", type=Path)
    parser.add_argument("settings", type=Path)
    parser.add_argument("shading", nargs="+", type=Path)
    args = parser.parse_args()
    image = read_pinned(args.driver, DRIVER_SHA256)
    config = json.loads(args.settings.read_text())
    print(
        json.dumps(
            {
                "timing": [
                    timing(image, config, medium, phase) for medium, phase in (("Positive", 0), ("Negative", 1))
                ],
                "white_statistics": [white_statistics(image, p) for p in args.shading],
            },
            indent=2,
        )
    )
