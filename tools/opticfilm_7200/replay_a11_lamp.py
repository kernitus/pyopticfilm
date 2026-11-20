"""Replay the original 7200 lamp policy against synthetic Windows clock and register state."""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

from replay_a11 import A11, DRIVER_SHA256, REGISTERS, STACK, STATE, VTABLE, new_cpu, read_pinned, run
from unicorn import UC_HOOK_CODE
from unicorn.x86_const import UC_X86_REG_EAX, UC_X86_REG_EBP, UC_X86_REG_ECX, UC_X86_REG_ESP

from pyopticfilm.scan.lamp_gl842 import A11_LAMP_ON_AT_EXIT, A11_WARMUP_SECONDS, disable_lamp_timer, warmup_remaining

_RETURN = STACK + 0x100
_SHARED_TICK = 0x10045008
_NOW = STATE + 0x5000


def machine(driver, initial_register=0xBF, lamp_lit=True, configured=None):
    cpu = new_cpu(driver, 0x50000)
    cpu.mem_write(STATE, struct.pack("<3I", VTABLE, REGISTERS, REGISTERS))
    cpu.mem_write(STATE + 0x24, struct.pack("<H", 0x0306))
    cpu.mem_write(REGISTERS + 3, bytes((initial_register,)))
    cpu.mem_write(REGISTERS + 0x41, b"\x04" if lamp_lit else b"\0")

    # Substitute the registry's scalar getter, the clock import, and the
    # hardware entry points. The branch and timing arithmetic execute in A11.
    if configured is None:
        cpu.mem_write(0x10020448, b"\x31\xc0\xc2\x0c\x00")
    else:
        cpu.mem_write(
            0x10020448, b"\x8b\x54\x24\x08\xc7\x02" + struct.pack("<I", configured) + b"\xb8\x01\0\0\0\xc2\x0c\0"
        )
    write_word(cpu, 0x1003E0A4, _NOW + 4)
    cpu.mem_write(_NOW + 4, b"\xa1" + struct.pack("<I", _NOW) + b"\xc3")
    # Report success for register reads and writes. The synthetic register
    # bank already holds the read value and A11 updates it on write.
    for address, stack_bytes in ((0x10033AB5, 12), (0x10033DDF, 16), (0x10016CB3, 4), (0x10033B67, 8)):
        cpu.mem_write(address, b"\xb8\x01\0\0\0\xc2" + struct.pack("<H", stack_bytes))
    return cpu


def write_word(cpu, address, value):
    cpu.mem_write(address, struct.pack("<I", value))


def stack(cpu, *args):
    cpu.reg_write(UC_X86_REG_ECX, STATE)
    cpu.reg_write(UC_X86_REG_ESP, STACK)
    cpu.mem_write(STACK, struct.pack(f"<{1 + len(args)}I", _RETURN, *args))


def wait_remaining(driver, configured, ignited_at, now):
    cpu = machine(driver, configured=configured)
    stack(cpu)
    write_word(cpu, _NOW, now)
    write_word(cpu, _SHARED_TICK, ignited_at)
    run(cpu, 0x100037C8, _RETURN)
    remaining_ms = cpu.reg_read(UC_X86_REG_EAX)
    assert remaining_ms == round(
        1000
        * warmup_remaining(
            ignited_at / 1000 if ignited_at else None, now / 1000, 30 if configured is None else configured
        )
    )
    return {"setting_seconds": configured, "ignition_tick_ms": ignited_at, "now_ms": now, "remaining_ms": remaining_ms}


def ignition_timestamp(driver, old_tick, now, current_source, target_source, lamp_lit, power):
    cpu = machine(driver, lamp_lit=lamp_lit)
    stack(cpu, int(power), target_source)
    write_word(cpu, _NOW, now)
    write_word(cpu, _SHARED_TICK, old_tick)
    write_word(cpu, STATE + 0x2016, current_source)
    run(cpu, 0x10016A22, _RETURN)
    tick = struct.unpack("<I", cpu.mem_read(_SHARED_TICK, 4))[0]
    if power:
        expected = now if not lamp_lit or current_source != target_source or not old_tick else old_tick
        assert tick == expected
    else:
        assert tick == 0
    return {
        "previous_tick_ms": old_tick,
        "now_ms": now,
        "source": current_source,
        "requested_source": target_source,
        "lamp_lit": lamp_lit,
        "power_requested": power,
        "new_tick_ms": tick,
    }


def timer_register(driver, configured, before):
    cpu = machine(driver, initial_register=before, configured=configured)
    stack(cpu)
    run(cpu, 0x1000BB2A, _RETURN)
    after = cpu.mem_read(REGISTERS + 3, 1)[0]
    if configured == 0:
        assert after == disable_lamp_timer(before)
    return {"config_minutes": configured, "reg03_before": hex(before), "reg03_after": hex(after)}


def close(driver, retain):
    cpu = machine(driver, configured=int(retain))
    stack(cpu)
    write_word(cpu, STACK - 0x1C4, STATE)  # this pointer in the modern Windows close dispatcher
    write_word(cpu, STACK - 0x120, 0)
    write_word(cpu, _SHARED_TICK, 1234)
    cpu.reg_write(UC_X86_REG_ESP, STACK - 0x200)
    cpu.reg_write(UC_X86_REG_EBP, STACK)
    writes = []

    def collect(cpu, *_):
        address, value = struct.unpack("<2I", cpu.mem_read(cpu.reg_read(UC_X86_REG_ESP) + 4, 8))
        writes.append((address, value))

    cpu.hook_add(UC_HOOK_CODE, collect, begin=0x10033B67, end=0x10033B67)
    run(cpu, 0x1000C380, 0x1000C3F9)
    assert writes == ([] if retain else [(3, 0x10), (3, 0)])
    tick = struct.unpack("<I", cpu.mem_read(_SHARED_TICK, 4))[0]
    assert tick == 0
    return {"lamp_on_at_exit": retain, "register_writes": writes, "shared_ignition_tick_after_close": tick}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", type=Path)
    parser.add_argument("settings", type=Path, help="JSON produced by read_plustek_settings.py")
    args = parser.parse_args()
    driver = read_pinned(args.driver, DRIVER_SHA256)
    settings = json.loads(args.settings.read_text())[A11 + r"\Add-On"]
    warmup = int(settings["WarmUpTime"]["value"])
    off_minutes = int(settings["LampOffTime"]["value"])
    retain = bool(int(settings["LampOnAtExit"]["value"]))
    assert (warmup, off_minutes, retain) == (A11_WARMUP_SECONDS, 0, A11_LAMP_ON_AT_EXIT)
    print(
        json.dumps(
            {
                "source": "ScndrvU.drv A11 x86 with synthetic clock, configuration and USB register state",
                "remaining_warmup": [
                    wait_remaining(driver, config, start, now)
                    for config, start, now in (
                        (warmup, 0, 100_000),
                        (warmup, 100_000, 112_000),
                        (warmup, 100_000, 160_000),
                        (warmup, 100_000, 165_000),
                        (warmup, 100_000, 90_000),
                        (None, 0, 100_000),
                    )
                ],
                "ignition": [
                    ignition_timestamp(driver, start, 112_000, before, after, lit, power)
                    for start, before, after, lit, power in (
                        (0, 1, 1, False, True),
                        (100_000, 1, 1, True, True),
                        (100_000, 0, 1, True, True),
                        (100_000, 1, 1, True, False),
                    )
                ],
                "timer": [
                    timer_register(driver, config, before)
                    for config, before in ((off_minutes, 0xBF), (0, 0xAF), (5, 0xBF))
                ],
                "close": [close(driver, value) for value in (retain, False)],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
