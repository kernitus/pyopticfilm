"""Evaluate SilverFast 6.6.2r5's 7200 scan-request arithmetic with synthetic inputs.

Run with the extracted TWAIN .ds and A11 Scandrv.dll paths. The emulated CPU
has byte-array memory only. Neither Windows APIs nor USB calls are emulated.
"""

import argparse
import hashlib
import json
import struct
from pathlib import Path

from unicorn import UC_ARCH_X86, UC_MODE_32, Uc
from unicorn.x86_const import UC_X86_REG_EBX, UC_X86_REG_EDI, UC_X86_REG_EIP, UC_X86_REG_ESI, UC_X86_REG_ESP

BASE = 0x10000000
STACK = 0x20008000
STATE = 0x20010000


def new_cpu(binary, size):
    cpu = Uc(UC_ARCH_X86, UC_MODE_32)
    cpu.mem_map(BASE, size)
    # In these pinned binaries file offsets equal RVAs for code and initial data.
    cpu.mem_write(BASE + 0x1000, binary[0x1000 : min(len(binary), 0x36F000, size)])
    cpu.mem_map(0x20000000, 0x20000)
    cpu.reg_write(UC_X86_REG_ESP, STACK)
    return cpu


def checked_run(cpu, start, end):
    cpu.emu_start(start, end, count=1000)
    if cpu.reg_read(UC_X86_REG_EIP) != end:
        raise ValueError("The selected routine did not reach the expected boundary")


def request(plugin, wrapper, dpi, detail, transmission):
    cpu = new_cpu(plugin, 0x900000)
    cpu.reg_write(UC_X86_REG_ESI, STATE)
    cpu.reg_write(UC_X86_REG_EDI, 2)  # Colour branch.
    cpu.reg_write(UC_X86_REG_EBX, 16)  # Requested bits per channel.
    cpu.mem_write(0x1036EC90, struct.pack("<I", 7200))  # Model discriminator.
    cpu.mem_write(0x10865CD0, bytes([transmission]))
    cpu.mem_write(STATE + 0x35E, struct.pack("<HH", dpi, dpi))
    cpu.mem_write(STATE + 0x363, bytes([detail]))
    cpu.mem_write(STATE + 0x3B5, b"\x01")  # Leave unrelated flag 0x400 clear.
    # Stop before the indirect call to ScannerCommander.
    checked_run(cpu, 0x1003A970, 0x10037CF6)
    esp = cpu.reg_read(UC_X86_REG_ESP)
    (envelope,) = struct.unpack("<I", cpu.mem_read(esp, 4))
    (command,) = struct.unpack("<H", cpu.mem_read(envelope, 2))
    (address,) = struct.unpack("<I", cpu.mem_read(envelope + 4, 4))
    (flags,) = struct.unpack("<I", cpu.mem_read(address + 8, 4))
    x, y, pixel_format = struct.unpack("<3H", cpu.mem_read(address + 20, 6))
    # Run the corresponding medium-choice arithmetic from the vendor wrapper.
    vendor = new_cpu(wrapper, 0x10000)
    vendor.mem_write(STACK + 4, struct.pack("<I", STATE))
    vendor.mem_write(STATE, struct.pack("<I", flags))
    checked_run(vendor, 0x10003520, 0x10003567)
    (medium,) = struct.unpack("<H", vendor.mem_read(0x1000D32E, 2))
    return {
        "input_dpi": dpi,
        "input_field_0x363": detail,
        "transmission": bool(transmission),
        "command": hex(command),
        "x_dpi": x,
        "y_dpi": y,
        "pixel_format": pixel_format,
        "vendor_flags": hex(flags),
        "vendor_medium": medium,
    }


def read_pinned(path, digest):
    binary = path.read_bytes()
    if hashlib.sha256(binary).hexdigest() != digest:
        raise ValueError(f"Unexpected binary at {path}")
    return binary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("twain", type=Path)
    parser.add_argument("scandrv", type=Path)
    args = parser.parse_args()
    plugin = read_pinned(args.twain, "69d27f126ac3c9e12ec59fd126b38e31e97cb5f7b7329df773f6947d6c9f4c3b")
    wrapper = read_pinned(args.scandrv, "3c4c2f7aaa0f2a110193827992df5795c544b5d1dd07333ad281a6fbebfce318")
    runs = [request(plugin, wrapper, dpi, 100, 1) for dpi in (300, 600, 900, 1440, 1800, 2400, 3600, 4800, 7200)]
    runs += [request(plugin, wrapper, 3600, 101, 1), request(plugin, wrapper, 3600, 100, 0)]
    print(json.dumps(runs, indent=2))
