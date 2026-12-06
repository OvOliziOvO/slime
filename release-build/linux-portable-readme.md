# SlimeFinder V1.3 · Linux x86-64

解压后直接运行 `./SlimeFinder` 或 `./run_linux.sh`。已内置 Python 3.13、NumPy、PyQt6 和 litemapy，无需安装系统 Python 或 pip 依赖。请保留整个目录，勿单独移动可执行文件。

原生库在 Ubuntu 24.04 构建，内置 GTX 10 至 RTX 50 预编译 CUDA 模块与 AVX2 CPU 位图引擎。需要兼容的 x86-64 Linux 系统库与桌面环境；使用 NVIDIA GPU 时仍需要兼容的宿主机驱动。若缺少 Qt xcb 插件依赖，请安装发行版的 libxcb-cursor0 等系统库。CPU 群系筛选需另行放置兼容的 libcubiomes.so。
