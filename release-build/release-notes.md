## SlimeFinder V1.3

### 本次核心升级

- **GPU 竖排交错新架构（1.953 T/s）**：面向 SM 80+（RTX 30 / 40 / 50）全面启用竖排 `4Z×2X` 字节位图、`f16x2` 半精度并行阈值过滤、`j13` 生产/消费交错流水、`sched2` 双路排程与 `g4` 四组合并检测。在 RTX 3060 Laptop（140W）上，标准全图（14.06 万亿中心，阈值 60）纯 GPU 中位耗时压至 **7.200 秒（1.953 T/s）**，单次最快 **7.170 秒（1.961 T/s）**，Auto 端到端 **7.405 秒**，9/9 命中与 Java 逐项一致。
- **全新 AVX2 CPU 位图引擎（104 B/s）**：将 `2¹⁷` 相位奇偶复用、128 位行位图滑窗、硬件 `popcnt64` 去角精算与 Java 重抽反推补算引入 Windows 与 Linux 原生 CPU 核心（`SlimeCore.cpp` + `SlimeCpuBitmap.h`）。标准全图 16–18 线程可达 **102–104 B/s（约 135–138 秒）**，较旧版 CPU 扫描提速约 57 倍。
- **NVIDIA 10 系至 50 系全架构预编译适配**：同时覆盖 GTX 10（`sm_61`）、GTX 16 / RTX 20（`sm_75`）、RTX 30（`sm_86`）、RTX 40（`sm_89`）与 RTX 50（`sm_120`），共内置 173 个预编译 `.cubin` 模块（含虚拟 PTX 回退）；通用 CUDA 引擎与 GPU 群系噪声库同样全架构预编译。

### 下载说明

- **Windows x64**（`SlimeFinder_V1.3_Windows_x64.exe`）：便携单文件 EXE，双击直接启动。
- **Linux x86-64**（`SlimeFinder_V1.3_Linux_x86_64.tar.gz`）：轻量字节码版，解压后按包内 README 配置 CPython 3.13（可与其他版本共存），执行 `./run_linux.sh`。[Python 官方下载](https://www.python.org/downloads/source/)。
- **Linux x86-64 Portable**（`SlimeFinder_V1.3_Linux_x86_64_Portable.tar.gz`）：可选独立运行版，内置 CPython 3.13、NumPy、PyQt6 与 litemapy。解压后运行 `./SlimeFinder` 或 `./run_linux.sh`；保留整个目录，仍需兼容的 Linux 系统库和 NVIDIA 驱动。
- **后端源码包**（`SlimeFinder_V1.3_CUDA_Source.zip`）：包含 `cuda_x2_z15` 多架构 CUDA 内核生成器、`SlimeCore.cpp` / `SlimeCpuBitmap.h` CPU 位图引擎、`SlimeCoreGPU.cu` 及 `gpu_noise`。
- **可选 CPU 群系组件**（`cubiomes_latest_26.2.zip`）：Windows CPU 群系筛选用 `cubiomes.dll`，解压到 EXE 同目录即可。

请使用 `SHA256SUMS.txt` 校验所有下载文件的完整性。
