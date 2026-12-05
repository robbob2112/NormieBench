#!/usr/bin/env python3
"""Fail if a Windows binary imports a redistributable runtime.

The llama.cpp engines link against vcruntime140.dll, which ships with the
Visual C++ Redistributable rather than with Windows, so on a clean install the
process dies before main() with STATUS_DLL_NOT_FOUND. Our own runner must not
have that dependency.

This reads the PE import directory rather than searching the file for the DLL
name. A string search looks equivalent and is not: the runner embeds the text
"vcruntime140.dll" in the message that tells users how to install the
Redistributable, so grep reports a dependency on every correct binary. That is
a check which fails exactly when it should pass.

The api-ms-win-crt-* imports are the Universal CRT and ship with Windows 10 and
11, so they are not flagged.
"""

import struct
import sys

REDISTRIBUTABLE = ("vcruntime", "msvcp", "concrt", "libgcc", "libstdc", "libunwind")


def imported_dlls(path):
    data = open(path, "rb").read()
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe:pe + 4] != b"PE\0\0":
        raise ValueError(f"{path} is not a PE image")
    coff = pe + 4
    section_count, = struct.unpack_from("<H", data, coff + 2)
    optional_size, = struct.unpack_from("<H", data, coff + 16)
    optional = coff + 20
    magic, = struct.unpack_from("<H", data, optional)
    # PE32+ carries eight extra 8-byte fields before the data directories.
    directories = optional + (112 if magic == 0x20B else 96)
    import_rva, _ = struct.unpack_from("<II", data, directories + 8)
    if not import_rva:
        return []

    sections = []
    table = optional + optional_size
    for index in range(section_count):
        header = table + index * 40
        virtual_size, virtual_address = struct.unpack_from("<II", data, header + 8)
        raw_size, raw_pointer = struct.unpack_from("<II", data, header + 16)
        sections.append((virtual_address, max(virtual_size, raw_size), raw_pointer))

    def file_offset(rva):
        for virtual_address, span, raw_pointer in sections:
            if virtual_address <= rva < virtual_address + span:
                return raw_pointer + (rva - virtual_address)
        return None

    names = []
    entry = file_offset(import_rva)
    while entry is not None:
        fields = struct.unpack_from("<IIIII", data, entry)
        if not any(fields):
            break
        name_at = file_offset(fields[3])
        if name_at is None:
            break
        names.append(data[name_at:data.index(b"\0", name_at)].decode("ascii", "replace"))
        entry += 20
    return names


def main(paths):
    failed = False
    for path in paths:
        imports = sorted({name.lower() for name in imported_dlls(path)})
        offenders = [name for name in imports if name.startswith(REDISTRIBUTABLE)]
        print(f"{path}: {len(imports)} imports")
        for name in imports:
            print(f"    {'!! ' if name in offenders else '   '}{name}")
        if offenders:
            print(f"FAIL {path} needs {', '.join(offenders)}, which do not ship with Windows",
                  file=sys.stderr)
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__, file=sys.stderr)
        raise SystemExit(2)
    raise SystemExit(main(sys.argv[1:]))
