"""Compare the A11 x86 gain and offset routines with the original 7200 port."""

import argparse
from pathlib import Path
from struct import pack, unpack

import numpy as np
from replay_a11 import DRIVER_SHA256, STACK, STATE, new_cpu, read_pinned, run
from unicorn.x86_const import UC_X86_REG_EAX, UC_X86_REG_ECX, UC_X86_REG_ESP

from pyopticfilm.scan.calib_gl128 import coarse_gains_from_wide_means
from pyopticfilm.scan.calib_gl842 import _measure_offsets

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("driver", type=Path, help="extracted A11 ScndrvU.drv")
binary = read_pinned(parser.parse_args().driver, DRIVER_SHA256)
cpu = new_cpu(binary, 0x50000)
# Return AD9826 frontend variant 1, verified by the model's register 4.
cpu.mem_write(0x100122E0, b"\xb8\x01\x00\x00\x00\xc3")
# Probe gain is unused by the integer, no-ADInputRange branch.
cpu.mem_write(0x10012A74, b"\xd9\xe8\xc2\x08\x00")
# Read the current DAC code from the test state.
cpu.mem_write(0x1001255E, b"\xa1" + pack("<I", STATE + 0x200) + b"\xc2\x08\x00")
# Return zeroed ADInputRange, absent from the model registry hierarchy.
cpu.mem_write(0x100149A0, b"\xb8" + pack("<I", STATE + 0x204) + b"\xc3")
cpu.mem_write(STATE + 0x4000, bytes(16))
cpu.mem_write(STATE, pack("<I", STATE + 0x4000))


def setup(*args):
    cpu.reg_write(UC_X86_REG_ESP, STACK)
    cpu.reg_write(UC_X86_REG_ECX, STATE)
    cpu.mem_write(STACK, pack("<I", STACK + 0x100) + pack(f"<{len(args)}I", *args))


def binary_mean(line, channel):
    cpu.mem_write(STATE + 0x500, line.tobytes())
    setup(STATE + 0x500 + channel * 2, len(line), 3)
    run(cpu, 0x100272F3, STACK + 0x100, count=2000)
    return cpu.reg_read(UC_X86_REG_EAX) & 0xFFFF


def binary_offset(current, delta, channel):
    cpu.mem_write(STATE + 0x200, pack("<I", current))
    setup(delta & 0xFFFFFFFF, channel, 0)
    run(cpu, 0x10012F8A, 0x10013158)
    return unpack("<I", bytes(cpu.mem_read(cpu.reg_read(UC_X86_REG_ESP), 4)))[0]


def binary_gain(target, peak, channel):
    cpu.mem_write(STATE + 0x210, pack("<d", target / peak))
    setup(STATE + 0x210, channel, 0)
    run(cpu, 0x100128CA, 0x100129F9)
    return unpack("<I", bytes(cpu.mem_read(cpu.reg_read(UC_X86_REG_ESP), 4)))[0]


rng = np.random.default_rng(7290)
n_offsets = 0
for targets in ((544, 325, 261), (608, 320, 256), (0, 0, 0)):
    for pixels in (16, 32):
        for lo_baseline, hi_baseline in [
            ((3600, 4000, 3300), (8800, 7500, 5900)),
            ((4500, 9000, 6100), (6400, 10000, 7000)),
            ((300, 4400, 5800), (9000, 5500, 20000)),
        ]:
            for _ in range(15):
                lo = np.ascontiguousarray(np.array(lo_baseline) + rng.integers(-20, 21, (pixels, 3)), dtype="<u2")
                hi = np.ascontiguousarray(np.array(hi_baseline) + rng.integers(-20, 21, (pixels, 3)), dtype="<u2")
                def read_probe(frontend, lamp_on, low=lo, high=hi):
                    assert not lamp_on
                    return low if frontend.offsets[0] == 128 else high

                port = _measure_offsets(read_probe, (0, 0, 0), targets)
                result = []
                for c in range(3):
                    low, high = (binary_mean(level, c) for level in (lo, hi))
                    cpu.mem_write(STATE + 0x8 + c * 4, pack("<I", high - low))
                    cpu.mem_write(STATE + 0x14, pack("<I", 127))
                    black_zero = binary_offset(255, -high, c)
                    result.append(binary_offset(black_zero, targets[c], c))
                assert port == tuple(result), (targets, lo_baseline, hi_baseline, port, result)
                n_offsets += 3
print(f"{n_offsets} offsets matched A11 x86 arithmetic")

for target in (63488, 65536):
    mismatches = []
    for peak in range(1, 65536):
        actual = binary_gain(target, peak, 0)
        port = coarse_gains_from_wide_means((peak, peak, peak), targets=(target,) * 3)[0]
        if actual != port:
            mismatches.append((peak, actual, port))
    print(target, len(mismatches), mismatches[:50])
    assert not mismatches
