"""Prepare the SlimeFinder V1.3 Linux x86-64 staging directory and native sources."""
from importlib.util import MAGIC_NUMBER
from pathlib import Path, PureWindowsPath
import marshal
import re
import shutil
import struct
import sys

from PyInstaller.archive.readers import CArchiveReader

EXPECTED_CUBINS = {"61": 31, "75": 31, "86": 37, "89": 37, "120": 37}

app = Path("SlimeFinder_V1.3_Linux_x86_64")
exe = Path("dist/SlimeFinder_V1.3_Windows_x64.exe")
archive = CArchiveReader(str(exe))
script = archive.extract("SlimeFinder")
marshal.loads(script)
app.mkdir()
(app / "SlimeFinder.pyc").write_bytes(MAGIC_NUMBER + struct.pack("<III", 0, 0, 0) + script)
(app / "color_card").write_bytes(archive.extract("color_card"))
shutil.copytree("cuda_x2_z15", app / "cuda_x2_z15", ignore=shutil.ignore_patterns("__pycache__", "cubin"))
shutil.copyfile("gpu_noise/LICENSE.cubiomes", app / "LICENSE.cubiomes")

counts = {arch: 0 for arch in EXPECTED_CUBINS}
for name in archive.toc:
    path = PureWindowsPath(name)
    match = re.fullmatch(r"cuda_x2_z15/cubin/sm_(61|75|86|89|120)/[0-9a-f]{64}\.cubin", path.as_posix())
    if match:
        target = app.joinpath(*path.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(archive.extract(name))
        counts[match.group(1)] += 1
if counts != EXPECTED_CUBINS:
    sys.exit(f"Unexpected CUDA module counts: {counts} != {EXPECTED_CUBINS}")

native = Path("linux-native-source")
native.mkdir()
for name in ("SlimeCore.cpp", "SlimeCpuBitmap.h", "SlimeCoreGPU.cu"):
    source = Path(name).read_text(encoding="utf-8-sig")
    (native / name).write_text(source.replace("__declspec(dllexport)", ""), encoding="utf-8")
shutil.copytree("gpu_noise", native / "gpu_noise")
noise = native / "gpu_noise/MinecraftGPUNoise.cu"
noise.write_text(noise.read_text(encoding="utf-8-sig").replace("__declspec(dllexport)", ""), encoding="utf-8")

for header in (native / "gpu_noise").rglob("*"):
    if header.suffix not in (".h", ".cuh"):
        continue
    text = header.read_text(encoding="utf-8-sig").rstrip()
    while text.endswith(r"\n"):
        text = text[:-2].rstrip()
    header.write_text(text + "\n", encoding="utf-8")

print(f"Prepared {app} with {sum(counts.values())} cubins", flush=True)
