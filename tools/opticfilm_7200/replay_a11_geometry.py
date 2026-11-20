"""Replay selected A11 geometry instructions using extracted installer settings.

The code executes the original 32-bit x86 instructions in Unicorn, with a
synthetic job object and registry data. It does not operate the scanner.
It does not reproduce alignment, movement, or the full scanner job.
"""

import argparse
import json
import struct
from pathlib import Path

from replay_a11 import A11, DRIVER_SHA256, PARAMETERS, STACK, STATE, VTABLE, new_cpu, read_pinned, run
from unicorn.x86_const import UC_X86_REG_EBP, UC_X86_REG_ESI, UC_X86_REG_ESP

HW_INDEX = 8
PAGE_INDEX = 16
SIZE_INDEX = 32
FRAME = STACK - 0x100


def word(cpu, address, value):
    cpu.mem_write(address, struct.pack("<I", value))


def words(cpu, address, values):
    cpu.mem_write(address, struct.pack(f"<{len(values)}I", *values))


def get_word(cpu, address):
    return struct.unpack("<I", cpu.mem_read(address, 4))[0]


def entries(settings, medium):
    base = settings[A11]
    selected = settings[A11 + "\\" + medium]

    def values(name, source):
        return [int(x, 0) for x in source[name]["value"].split(",")]

    return {
        "hw_dpi": int(base["HwDpi"]["value"]),
        "origin": values("AreaOrigin", base),
        "page": values("AreaPage", selected),
        "shading": values("AreaShading", selected),
        "page_size": values("Pagesize", base),
    }


def machine(binary, settings, medium, dpi, x, y, width):
    data = entries(settings, medium)
    cpu = new_cpu(binary, 0x50000)
    # This synthetic model object places both subobjects at offset zero.
    word(cpu, STATE, VTABLE)
    word(cpu, VTABLE + 8, 0)
    word(cpu, VTABLE + 0x1C, 0)
    word(cpu, STATE + 0x1C0, PARAMETERS)
    word(cpu, 0x10042720, HW_INDEX)
    word(cpu, 0x10042744, PAGE_INDEX)
    word(cpu, 0x10042840, SIZE_INDEX)
    word(cpu, PARAMETERS + HW_INDEX * 4, data["hw_dpi"])
    words(cpu, PARAMETERS + PAGE_INDEX * 4, data["page"])
    words(cpu, PARAMETERS + SIZE_INDEX * 4, data["page_size"])
    words(cpu, STATE + 4, data["origin"])
    words(cpu, STATE + 0x20, data["page"])
    word(cpu, STATE + 4, 1 if medium == "Positive" else 2)
    word(cpu, STATE + 0x18, dpi)
    word(cpu, STATE + 0x20, x)
    word(cpu, STATE + 0x2C, width)
    word(cpu, STATE + 0x48, dpi)
    word(cpu, STATE + 0x50, y)
    cpu.reg_write(UC_X86_REG_ESP, STACK)
    cpu.reg_write(UC_X86_REG_EBP, FRAME)
    word(cpu, FRAME - 0x48, STATE)
    word(cpu, FRAME - 0x14, STATE)
    word(cpu, FRAME - 4, STATE)
    return cpu, data


def mirror(binary, settings, medium, dpi, start, width):
    cpu, data = machine(binary, settings, medium, dpi, start, 0, width)
    # Start after the conditional option check and stop after the clamped write.
    run(cpu, 0x1002CE07, 0x1002CF1B)
    page_width = data["page_size"][2 if medium == "Positive" else 4]
    return {
        "medium": medium.lower(),
        "dpi": dpi,
        "input_start": start,
        "input_width": width,
        "page_width_units": page_width,
        "mirrored_start": get_word(cpu, STATE + 0x20),
    }


def page_y(binary, settings, medium, dpi, requested_y):
    cpu, data = machine(binary, settings, medium, dpi, 0, requested_y, 0)
    # Page geometry is held in an outer object, while scan request and registry
    # data belong to the configuration subobject. Give them distinct offsets.
    config = STATE + 0x6000
    word(cpu, VTABLE + 8, 0x6000)
    word(cpu, config + 0x1C0, PARAMETERS)
    word(cpu, config + 0x48, dpi)
    word(cpu, config + 0x50, requested_y)
    word(cpu, STATE + 8, data["origin"][1])
    words(cpu, STATE + 0x20, data["page"])
    # Stop before subtracting the scanner's current position and other terms.
    run(cpu, 0x10020F6B, 0x10020FB8)
    return {
        "medium": medium.lower(),
        "dpi": dpi,
        "requested_y": requested_y,
        "intermediate_y_units": cpu.reg_read(UC_X86_REG_ESI),
    }


def buffer_boundary(binary, settings, medium, dpi):
    cpu, data = machine(binary, settings, medium, dpi, 0, 0, 0)
    config = STATE + 0x6000
    word(cpu, VTABLE + 8, 0x6000)
    word(cpu, config + 0x1C0, PARAMETERS)
    word(cpu, config + 0x18, dpi)
    word(cpu, STATE + 4, data["origin"][0])
    words(cpu, STATE + 0x20, data["page"])
    # The x86 stores three times the derived boundary in field 0xf0.
    run(cpu, 0x1002D924, 0x1002D972)
    rgb_values = get_word(cpu, STATE + 0xF0)
    return {
        "medium": medium.lower(),
        "dpi": dpi,
        "rgb_values": rgb_values,
        "boundary": rgb_values // 3,
    }


def shading_move(binary, settings, medium, position):
    cpu, data = machine(binary, settings, medium, 3600, 0, 0, 0)
    # Use the no-override branch and stop at the call to the motion routine.
    word(cpu, FRAME - 0xAC, STATE)
    word(cpu, VTABLE + 0x1C, 0x6000)
    word(cpu, STATE + 0x6004, position)
    word(cpu, STATE + 8, data["origin"][1])
    words(cpu, STATE + 0x0C, data["shading"])
    run(cpu, 0x10029D7D, 0x10029DC9)
    (delta,) = struct.unpack("<i", cpu.mem_read(cpu.reg_read(UC_X86_REG_ESP), 4))
    return {"medium": medium.lower(), "current_position": position, "relative_move": delta}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", type=Path)
    parser.add_argument("settings", type=Path, help="JSON produced by read_plustek_settings.py")
    args = parser.parse_args()
    binary = read_pinned(args.driver, DRIVER_SHA256)
    settings = json.loads(args.settings.read_text())
    media = ("Positive", "Negative")
    output = {
        "source": "ScndrvU.drv A11 x86, synthetic scanner job",
        "warning": "These intermediate values do not establish the delivered frame or physical travel.",
        "settings": {medium.lower(): entries(settings, medium) for medium in media},
        "mirrored_rectangles": [
            mirror(binary, settings, medium, dpi, start, width)
            for medium in media
            for dpi, start, width in (
                (900, 0, 1000),
                (1800, 100, 800),
                (3600, 0, 5102),
                (3600, 100, 800),
                (3600, 5000, 800),
                (7200, 1000, 2000),
            )
        ],
        "page_y_intermediates": [
            page_y(binary, settings, medium, dpi, start)
            for medium in media
            for dpi, start in ((900, 0), (1800, 0), (3600, 0), (3600, 180), (7200, 0))
        ],
        "buffer_boundaries": [
            buffer_boundary(binary, settings, medium, dpi) for medium in media for dpi in (900, 1800, 3600, 7200)
        ],
        "shading_moves": [
            shading_move(binary, settings, medium, position) for medium in media for position in (0, 70, 8070)
        ],
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
