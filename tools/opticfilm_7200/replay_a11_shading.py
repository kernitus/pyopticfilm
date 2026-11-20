"""Execute the pinned A11 dark and white strip reducers against RGB16 data.

The emulated CPU reads consecutive rows from host memory at the driver's USB
read boundary. Only the I/O calls are replaced. The driver runs the sums,
extreme-value selection, subtraction and integer division.
"""

import argparse
import json
from pathlib import Path
from struct import pack, unpack

import numpy as np
from replay_a11 import DRIVER_SHA256, PARAMETERS, REGISTERS, STACK, STATE, VTABLE, new_cpu, read_pinned, run
from unicorn import UC_HOOK_CODE
from unicorn.x86_const import UC_X86_REG_EAX, UC_X86_REG_EBP, UC_X86_REG_ECX, UC_X86_REG_ESP

from pyopticfilm.scan.shading_gl842 import A11_SHADING_ROWS, reduce_shading_rows, smooth_dark_reference

FRAME = STACK + 0x200
SUMS = 0x21000000
EXTREMES = SUMS + 0x20000
EXTRA_ROW = SUMS + 0x80000
READ_LINE = 0x10034543


def binary_reduce(binary, rows, *, dark):
    rows = np.asarray(rows[:A11_SHADING_ROWS], dtype="<u2")
    byte_count = rows[0].nbytes
    sample_count = byte_count // 2
    cpu = new_cpu(binary, 0x50000)
    cpu.mem_map(SUMS, 0x100000)
    cpu.mem_write(STATE, pack("<I", STATE + 0x100))
    cpu.reg_write(UC_X86_REG_EBP, FRAME)
    cpu.reg_write(UC_X86_REG_ESP, STACK)
    # The dark and white routines have the same algorithm with different
    # stack slots. Seed the row count, trims and zeroed work buffers as A11 does
    # before the first read. The reducer fills the bins in-place.
    if dark:
        start, end = 0x100289EE, 0x10028C9A
        frame_values = {
            0x74: byte_count,
            0x70: sample_count,
            0x5C: A11_SHADING_ROWS,
            0x78: 4,
            0x58: 4,
            0x44: SUMS,
            0x50: EXTREMES,
            0x3C: EXTREMES + 4 * byte_count,
            0x40: EXTRA_ROW,
        }
    else:
        start, end = 0x1002AB55, 0x1002AE01
        frame_values = {
            0x68: byte_count,
            0x64: sample_count,
            0x50: A11_SHADING_ROWS,
            0x6C: 4,
            0x4C: 4,
            0x38: SUMS,
            0x44: EXTREMES,
            0x30: EXTREMES + 4 * byte_count,
            0x34: EXTRA_ROW,
        }
    for offset, value in (frame_values | {0xAC: STATE, 0x8: 1}).items():
        cpu.mem_write(FRAME - offset, pack("<I", value))

    # Supply raw USB rows in order. Return success to the original caller and
    # bypass the hardware-only end-of-strip commands.
    next_row = iter(rows)

    def read_line(emulator, _address, _size, _user_data):
        esp = emulator.reg_read(UC_X86_REG_ESP)
        _, destination, length_ptr = unpack("<III", emulator.mem_read(esp, 12))
        (requested,) = unpack("<I", emulator.mem_read(length_ptr, 4))
        if requested != byte_count:
            raise ValueError(f"A11 requested {requested} bytes for a {byte_count}-byte row")
        emulator.mem_write(destination, next(next_row).tobytes())

    cpu.mem_write(READ_LINE, b"\xb8\x01\x00\x00\x00\xc2\x08\x00")
    cpu.mem_write(0x10034B36, b"\xc2\x04\x00")
    cpu.mem_write(0x10011660, b"\xc2\x08\x00")
    cpu.hook_add(UC_HOOK_CODE, read_line, begin=READ_LINE, end=READ_LINE)
    run(cpu, start, end, count=10000 + A11_SHADING_ROWS * sample_count * 200)
    if next(next_row, None) is not None:
        raise ValueError("A11 returned without consuming the full reference")
    return np.frombuffer(cpu.mem_read(SUMS, sample_count * 4), dtype="<u4").reshape(rows.shape[1:])


def verify(binary, rows, *, dark):
    expected = binary_reduce(binary, rows, dark=dark)
    profile = reduce_shading_rows(rows)
    np.testing.assert_array_equal(profile, expected)
    return profile


def binary_postgain(binary, base_codes, percentages):
    """Run AD9826 PostGain arithmetic with memory-backed AFE reads and writes."""
    cpu = new_cpu(binary, 0x50000)
    registers = STATE + 0x80
    parameters = STATE + 0x100
    cpu.mem_write(registers, pack("<3I", *base_codes))
    cpu.mem_write(parameters, pack("<3I", *percentages))
    cpu.mem_write(STACK, pack("<3I", 0, parameters, 0))
    cpu.reg_write(UC_X86_REG_ECX, STATE)
    # AD9826 variant and mocked channel register I/O. Keep the real register
    # code conversions, clipping and write-back of digital residuals.
    cpu.mem_write(0x100122E0, b"\xb8\x01\x00\x00\x00\xc3")
    cpu.mem_write(0x10012A04, b"\x8b\x44\x24\x04\x8b\x04\x85" + pack("<I", registers) + b"\xc2\x08\x00")
    cpu.mem_write(
        0x1001235A,
        b"\x8b\x44\x24\x08\x8b\x54\x24\x04\x89\x14\x85" + pack("<I", registers) + b"\xb8\x01\x00\x00\x00\xc2\x0c\x00",
    )
    # Stop before diagnostic formatters. The channel loop has completed.
    run(cpu, 0x10012B92, 0x10012C41)
    return {
        "base_afe_gain_codes": list(base_codes),
        "requested_postgain_pct": list(percentages),
        "image_afe_gain_codes": list(unpack("<3I", cpu.mem_read(registers, 12))),
        "residual_shading_pct": list(unpack("<3I", cpu.mem_read(parameters, 12))),
    }


def binary_dark_table(binary, profile, resolution):
    """Run A11's RGB16 CCD dark-table construction from filtered columns."""
    cpu = new_cpu(binary, 0x50000)
    cpu.mem_map(SUMS, 0x100000)
    cpu.mem_write(SUMS, profile.astype("<u4").tobytes())

    for address, value in {
        STATE: VTABLE,
        STATE + 8: REGISTERS,
        STATE + 0x24: 0x0306,
        STATE + 0x44: resolution,
        STATE + 0x1C0: PARAMETERS,
        0x100426F0: 8,
        0x100427E0: 16,
        0x10042930: 24,
        PARAMETERS + 8 * 4: 3600,  # MotorDpi
    }.items():
        cpu.mem_write(address, pack("<I", value))
    cpu.mem_write(PARAMETERS + 16 * 4, pack("<6I", 64, 4, 4, 64, 14400, 0))
    # CCD, 16-bit colour, fourfold ASIC gain format.
    cpu.mem_write(REGISTERS, bytes([0, 0x22, 0, 0xBF, 0x62, 0x48, 0xB8]))
    cpu.reg_write(UC_X86_REG_ECX, STATE)
    width = len(profile)
    for channel in range(3):
        end = STACK + 0x400
        args = (end, EXTREMES + 4 * channel, SUMS + 4 * channel, width, 3)
        cpu.mem_write(STACK, pack("<5I", *args))
        cpu.reg_write(UC_X86_REG_ESP, STACK)
        run(cpu, 0x1002BE78, end, count=10000 + width * 150)
        if cpu.reg_read(UC_X86_REG_EAX) != 0:
            raise ValueError("A11 selected the alternative dark-reference path")
    table = np.frombuffer(cpu.mem_read(EXTREMES, width * 12), dtype="<u2").reshape(width, 3, 2)
    np.testing.assert_array_equal(table[:, :, 1], np.full(profile.shape, 16384))
    return table[:, :, 0]


def verify_dark_smoothing(binary, profile, resolution):
    windowed = smooth_dark_reference(profile, alternate_columns=resolution == 3600)
    np.testing.assert_array_equal(windowed, binary_dark_table(binary, profile, resolution))
    return windowed


def held_out_white(dark, white, rows):
    # Inspect alternating columns independently of RGB and optical row shifts.
    # Absolute error is relative to each row's channel level.
    corrected = (rows.astype(np.float64) - dark) / (white.astype(np.float64) - dark)
    normalised = corrected / np.median(corrected, axis=1, keepdims=True) - 1
    residual = np.abs(normalised)
    column_residual = np.abs(np.median(normalised, axis=0))
    return {
        "absolute_residual_p95_pct": (100 * np.percentile(residual, 95, axis=(0, 1))).round(4).tolist(),
        "absolute_right_101_p95_pct": (100 * np.percentile(residual[:, -101:], 95, axis=(0, 1))).round(4).tolist(),
        "median_column_absolute_residual_p95_pct": (100 * np.percentile(column_residual, 95, axis=0)).round(4).tolist(),
        "median_column_absolute_right_101_p95_pct": (100 * np.percentile(column_residual[-101:], 95, axis=0))
        .round(4)
        .tolist(),
    }


def verify_capture(binary, directory):
    dark = np.fromfile(directory / "dark-raw-rgb16-le.bin", dtype="<u2").reshape(-1, 5201, 3)
    white = np.fromfile(directory / "white-raw-rgb16-le.bin", dtype="<u2").reshape(-1, 5201, 3)
    # Compare only sensor columns delivered in the 3600 dpi full-frame pass.
    trimmed_dark = verify(binary, dark, dark=True)
    py_dark = verify_dark_smoothing(binary, trimmed_dark, 3600)[99:]
    py_white = verify(binary, white, dark=False)[99:]
    with np.load(directory / "shading.npz") as saved:
        saved_dark, saved_white = saved["dark"], saved["white"]
    return {
        "capture": directory.name,
        "matched_samples": 2 * dark.shape[1] * dark.shape[2],
        "median_a11_dark_rgb": np.median(py_dark, axis=0).tolist(),
        "median_a11_white_rgb": np.median(py_white, axis=0).tolist(),
        "median_reference_rows": 283,
        "held_out_white_rows": len(white) - 283,
        "a11_filter": held_out_white(py_dark, py_white, white[283:, 99:]),
        "a11_trimmed_mean_only": held_out_white(trimmed_dark[99:], py_white, white[283:, 99:]),
        "previous_median": held_out_white(saved_dark, saved_white, white[283:, 99:]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", type=Path, help="extracted A11 ScndrvU.drv")
    parser.add_argument("--capture", type=Path, action="append", default=[])
    args = parser.parse_args()
    binary = read_pinned(args.driver, DRIVER_SHA256)
    rng = np.random.default_rng(7200)
    synthetic = rng.integers(0, 65536, (64, 47, 3), dtype=np.uint16)
    synthetic[:6, 0] = 0
    synthetic[6:12, 0] = 65535
    verify(binary, synthetic, dark=True)
    verify(binary, synthetic, dark=False)
    dark_profile = rng.integers(100, 180, (413, 3), dtype=np.uint16)
    dark_profile[::2] += 127
    dark_profile[50] += 200
    for dpi in (900, 1800, 3600, 7200):
        verify_dark_smoothing(binary, dark_profile, dpi)
    result = {
        "synthetic_samples": 2 * synthetic.shape[1] * synthetic.shape[2],
        "synthetic_dark_smoothing_samples": 4 * dark_profile.size,
        "enhanced_postgain": [
            binary_postgain(binary, base, (160, 120, 110))
            for base in ((0, 0, 0), (32, 8, 18), (46, 23, 32), (63, 63, 63))
        ],
        "captures": [verify_capture(binary, capture) for capture in args.capture],
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
