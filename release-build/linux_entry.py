"""Frozen Linux bootstrap for the existing CPython 3.13 frontend."""
import ctypes
import importlib.util
import os
from pathlib import Path
import runpy
import sys

root = Path(sys.executable).resolve().parent
sys.path.insert(0, str(root))
if sys.argv[1:] == ["--packaging-smoke-test"]:
    for name in ("libslimecore.so", "libslimecore_gpu.so", "libminecraft_gpu_modern.so"):
        ctypes.CDLL(str(root / "release" / "universal" / name))
    spec = importlib.util.spec_from_file_location("SlimeFinder", root / "SlimeFinder.pyc")
    finder = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = finder
    spec.loader.exec_module(finder)
    assert finder.APP_VERSION == "V1.3"
    from cuda_x2_z15.app_scan import is_eligible
    assert is_eligible(1875000, 60, 221, 0, True, 0, 0)
    qt = finder.QApplication([])
    window = finder.SlimeApp()
    window.show()
    qt.processEvents()
    assert window.isVisible() and "V1.3" in window.windowTitle()
    rows, count = finder.run_cpu_scan(123456789, 2048, 55, 221, 0, 128, 2, False, 797391, 1503073)[:2]
    assert count >= 4 and any(r[0] == 61 for r in rows), (count, rows[:5])
    import litemapy
    print("Frozen Linux GUI, CPU bitmap, CUDA dispatch and export imports verified", flush=True)
    # The production closeEvent opens a modal confirmation dialog.
    # A headless smoke-test must never invoke that interactive handler.
    window.hide()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
else:
    runpy.run_path(str(root / "SlimeFinder.pyc"), run_name="__main__")
