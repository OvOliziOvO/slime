#!/usr/bin/env bash
set -euo pipefail

app=SlimeFinder_V1.3_Linux_x86_64
libs="$app/release/universal"
mkdir -p "$libs"

# Build V1.3 AVX2 + OpenMP CPU bitmap engine
g++-13 -std=c++17 -O3 -mavx2 -mpopcnt -fPIC -fopenmp -shared \
  -o "$libs/libslimecore.so" linux-native-source/SlimeCore.cpp

# Reuse verified universal GPU fallback & biome noise .so from V1.2.1 (source unchanged)
install -m 755 linux-gpu-libs/libslimecore_gpu.so "$libs/libslimecore_gpu.so"
install -m 755 linux-gpu-libs/libminecraft_gpu_modern.so "$libs/libminecraft_gpu_modern.so"
install -m 755 release-build/run_linux.sh "$app/run_linux.sh"
install -m 644 release-build/linux-readme.md "$app/README.md"
printf '%s\n' numpy PyQt6 > "$app/requirements-linux.txt"

QT_QPA_PLATFORM=offscreen PYTHONDONTWRITEBYTECODE=1 python3 - "$app" <<'PY'
import ctypes
import importlib.util
from pathlib import Path
import sys

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
for filename in ("libslimecore.so", "libslimecore_gpu.so", "libminecraft_gpu_modern.so"):
    ctypes.CDLL(str(root / "release" / "universal" / filename))
spec = importlib.util.spec_from_file_location("SlimeFinder", root / "SlimeFinder.pyc")
finder = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = finder
spec.loader.exec_module(finder)
assert finder.APP_VERSION == "V1.3", finder.APP_VERSION
from cuda_x2_z15.app_scan import is_eligible
assert is_eligible(393216, 55, 221, 0, True, 0, 0)
assert is_eligible(1875000, 60, 221, 0, True, 0, 0)
qt = finder.QApplication([])
window = finder.SlimeApp()
window.show()
qt.processEvents()
assert window.isVisible() and "V1.3" in window.windowTitle(), window.windowTitle()

rows, count = finder.run_cpu_scan(123456789, 32, 17, 221, 0, 128, 2, True)[:2]
assert count >= 0 and len(rows) == min(count, 128)
bm_rows, bm_count = finder.run_cpu_scan(123456789, 2048, 55, 221, 0, 128, 2, False, 797391, 1503073)[:2]
assert bm_count >= 4 and any(r[0] == 61 for r in bm_rows), (bm_count, bm_rows[:5])
print("Linux GUI and AVX2 CPU bitmap smoke test passed", flush=True)
PY

mkdir -p linux-dist
tar -czf "linux-dist/$app.tar.gz" "$app"
tar -tzf "linux-dist/$app.tar.gz" | awk '/[.]cubin$/{count++} END {print "Packaged CUDA modules", count; exit count!=173}'
(cd linux-dist && sha256sum "$app.tar.gz" > linux-sha256.txt)
