"""Extract A11 Windows acquisition defaults from the original 3.3.0.4 installer header."""

import argparse
import hashlib
import json
import re
import struct
from pathlib import Path


def decode(header):
    if hashlib.sha256(header).hexdigest() != "52ca642fb5ed6edfd8f3fc8baacdae0e703813c1fa402e5529a4665345e71feb":
        raise ValueError("Expected the original A11 data1.hdr")
    base = 0x200

    def string(offset):
        start = base + offset
        if start >= len(header):
            raise ValueError("String outside header")
        return header[start : header.index(b"\x00", start)].decode("ascii")

    prefix = rb"SOFTWARE\x5cFilm Scanner\x5cA11\x5cVxD\x5cVID_07b3&PID_0807"
    sections = {}
    for match in re.finditer(rb"(?<=\x00)(" + prefix + rb"(?:\x5c[\x20-\x7e]+)?)\x00", header):
        key = match.group(1).decode("ascii")
        path_pointer = struct.pack("<I", match.start(1) - base)
        if header.count(path_pointer) != 1:
            raise ValueError(f"Ambiguous section pointer for {key}")
        offset = header.index(path_pointer)
        (count,) = struct.unpack_from("<H", header, offset + 8)
        values = {}
        for index in range(count):
            (pointer,) = struct.unpack_from("<I", header, offset + 14 + index * 4)
            address = base + pointer
            name, kind, value = struct.unpack_from("<IHI", header, address)
            values[string(name)] = {"type": kind, "value": string(value), "file_offset": hex(address)}
        sections[key] = values
    if not any(key.endswith("Negative\\Color\\3600") for key in sections):
        raise ValueError("The A11 negative-colour 3600 dpi section is missing")
    return sections


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("header", type=Path)
    print(json.dumps(decode(cli.parse_args().header.read_bytes()), indent=2))
