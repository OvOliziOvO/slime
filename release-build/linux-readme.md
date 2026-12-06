# SlimeFinder V1.3 · Linux x86-64

需要 Python 3.13。原生库在 Ubuntu 24.04 构建，内置 GTX 10 至 RTX 50 预编译 CUDA 模块与 AVX2 CPU 位图引擎。使用 NVIDIA GPU 时需要支持当前显卡的驱动。

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-linux.txt
PYTHON=.venv/bin/python ./run_linux.sh
```

Ubuntu 上需要 `libgomp1`。如果 Qt 找不到 X11 的 xcb 插件依赖，请安装 `libxcb-cursor0`。导出 `.litematic` 地板投影需另装 `litemapy`。CPU 群系筛选需在启动脚本所在目录放置兼容的 `libcubiomes.so`。
