"""Repack SlimeFinder_V1.2.1_Windows_x64.exe into SlimeFinder_V1.3_Windows_x64.exe."""
import argparse
import marshal
from pathlib import Path, PureWindowsPath
import struct
import sys
from types import CodeType
import zlib

from PyInstaller.archive.readers import CArchiveReader
from PyInstaller.archive.writers import CArchiveWriter

EXPECTED_CUBINS = {
    "sm_61": 31,
    "sm_75": 31,
    "sm_86": 37,
    "sm_89": 37,
    "sm_120": 37,
}


def bump_version(payload, old="V1.2.1", new="V1.3"):
    if sys.version_info[:2] != (3, 13):
        raise ValueError("Python 3.13 is required to repack the frozen entry point")
    replaced = [0]

    def walk(obj):
        if isinstance(obj, CodeType):
            return obj.replace(co_consts=tuple(walk(item) for item in obj.co_consts))
        if obj == old:
            replaced[0] += 1
            return new
        return obj

    updated = walk(marshal.loads(payload))
    if replaced[0] != 1:
        raise ValueError(f"Expected exactly 1 occurrence of {old}, found {replaced[0]}")
    return marshal.dumps(updated)


def collect_cuda_files(cuda_dir):
    entries = {}
    for py_file in sorted(cuda_dir.glob("*.py")):
        entries[str(PureWindowsPath("cuda_x2_z15", py_file.name))] = py_file.read_bytes()
    cubin_root = cuda_dir / "cubin"
    for arch, expected_count in EXPECTED_CUBINS.items():
        arch_dir = cubin_root / arch
        cubins = sorted(arch_dir.glob("*.cubin"))
        if len(cubins) != expected_count:
            raise ValueError(f"Expected {expected_count} cubins in {arch_dir}, found {len(cubins)}")
        for cubin in cubins:
            win_name = str(PureWindowsPath("cuda_x2_z15", "cubin", arch, cubin.name))
            entries[win_name] = cubin.read_bytes()
    return entries


def repack(original, output, slimecore_dll, cuda_dir):
    if original.resolve() == output.resolve():
        raise ValueError("Output path must differ from input path")
    archive = CArchiveReader(str(original))
    if "SlimeFinder" not in archive.toc or "slimecore.dll" not in archive.toc:
        raise ValueError("Input executable is missing expected SlimeFinder members")

    new_entry = bump_version(archive.extract("SlimeFinder"))
    new_cpu_dll = slimecore_dll.read_bytes()
    cuda_entries = collect_cuda_files(cuda_dir)

    with original.open("rb") as source, output.open("wb") as target:
        target.write(source.read(archive._start_offset))
        source.seek(archive._end_offset - archive._COOKIE_LENGTH)
        magic, _, _, _, pyversion, pylib = struct.unpack(
            archive._COOKIE_FORMAT, source.read(archive._COOKIE_LENGTH)
        )
        if pyversion != 313 or source.read(1):
            raise ValueError("Unexpected Python version or trailing data in archive")

        start = target.tell()
        toc = [(0, 0, 0, 0, "o", option) for option in archive.options]

        for name, (offset, size, length, compressed, kind) in archive.toc.items():
            norm = name.replace("/", "\\")
            if norm.startswith("cuda_x2_z15\\"):
                continue
            if name == "SlimeFinder":
                raw = new_entry
                length = len(raw)
                data = zlib.compress(raw, 9) if compressed else raw
            elif name.lower() == "slimecore.dll":
                raw = new_cpu_dll
                length = len(raw)
                data = zlib.compress(raw, 9) if compressed else raw
            else:
                source.seek(archive._start_offset + offset)
                data = source.read(size)
                if len(data) != size:
                    raise ValueError(f"Truncated archive member {name}")
            toc.append((target.tell() - start, len(data), length, compressed, kind, name))
            target.write(data)

        for win_name, raw in sorted(cuda_entries.items()):
            data = zlib.compress(raw, 9)
            toc.append((target.tell() - start, len(data), len(raw), 1, "x", win_name))
            target.write(data)

        toc_offset = target.tell() - start
        toc_data = CArchiveWriter._serialize_toc(toc)
        target.write(toc_data)
        target.write(struct.pack(
            archive._COOKIE_FORMAT,
            magic,
            toc_offset + len(toc_data) + archive._COOKIE_LENGTH,
            toc_offset,
            len(toc_data),
            pyversion,
            pylib,
        ))

    check = CArchiveReader(str(output))
    assert check.extract("SlimeFinder") == new_entry
    assert check.extract("slimecore.dll") == new_cpu_dll
    for win_name, raw in cuda_entries.items():
        if check.extract(win_name) != raw:
            raise ValueError(f"Validation failed for {win_name}")
    cubin_total = sum(1 for k in check.toc if k.endswith(".cubin"))
    assert cubin_total == sum(EXPECTED_CUBINS.values()), cubin_total
    print(f"Repacked {output.name}: {len(cuda_entries)} cuda_x2_z15 members ({cubin_total} cubins)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--slimecore-dll", type=Path, required=True)
    parser.add_argument("--cuda-dir", type=Path, default=Path("cuda_x2_z15"))
    args = parser.parse_args()
    repack(args.original, args.output, args.slimecore_dll, args.cuda_dir)
