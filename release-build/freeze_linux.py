"""Build a self-contained Linux ELF distribution from the existing V1.3 stage."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

parser = argparse.ArgumentParser()
parser.add_argument("stage", type=Path)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
stage = args.stage.resolve()
output = args.output.resolve()
if output.exists():
    raise SystemExit(f"Output already exists: {output}")
if sys.version_info[:2] != (3, 13):
    raise SystemExit("Build requires Python 3.13 to match the frontend bytecode")
entry = Path(__file__).resolve().with_name("linux_entry.py")
with tempfile.TemporaryDirectory(prefix="slime-freeze-") as tmp:
    work = Path(tmp)
    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean",
           "--onedir", "--contents-directory", ".", "--name", "SlimeFinder",
           "--distpath", str(work / "dist"), "--workpath", str(work / "build"),
           "--specpath", str(work)]
    for module in ("PyQt6.QtCore", "PyQt6.QtGui", "PyQt6.QtWidgets", "numpy",
                   "litemapy", "concurrent.futures", "ctypes", "datetime",
                   "glob", "heapq", "json", "re", "threading", "traceback", "gc"):
        cmd += ["--hidden-import", module]
    cmd += [str(entry)]
    subprocess.run(cmd, check=True)
    shutil.copytree(work / "dist" / "SlimeFinder", output)
for name in ("SlimeFinder.pyc", "color_card", "LICENSE.cubiomes", "cuda_x2_z15", "release"):
    src = stage / name
    dest = output / name
    if src.is_dir():
        shutil.copytree(src, dest, ignore=shutil.ignore_patterns("__pycache__"))
    else:
        shutil.copy2(src, dest)
for name, dest in (("run_portable.sh", "run_linux.sh"), ("linux-portable-readme.md", "README.md")):
    shutil.copy2(entry.parent / name, output / dest)
(output / "run_linux.sh").chmod(0o755)
assert len(list((output / "cuda_x2_z15" / "cubin").rglob("*.cubin"))) == 173
print(f"Self-contained Linux distribution: {output}", flush=True)
