# SlimeFinder V1.3 · Linux x86-64

本版采用轻量字节码发布方式，不附带 Python 解释器。需要标准 CPython 3.13.x（64 位，非 free-threaded 版本）。主程序 SlimeFinder.pyc 由 CPython 3.13 编译，Python 3.10、3.11、3.12、3.14 等其他小版本无法直接加载，可能报 bad magic number。不能通过修改文件名或扩展名解决。

## 已安装 Python 3.13

在解压后的目录中执行：

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-linux.txt
./run_linux.sh
```

## 系统是其他 Python 版本，或者没有 Python

无需卸载或替换系统 Python，可以单独安装 CPython 3.13，多个版本共存。

- Python 官方下载（Linux 源码）：https://www.python.org/downloads/source/ （选择最新的 3.13.x）
- Python 官方 3.13.18 下载页：https://www.python.org/downloads/release/python-31318/
- 如果不想编译 Python，可使用 uv 安装预构建的 CPython：https://docs.astral.sh/uv/getting-started/installation/

按 uv 官方安装说明安装 uv 后，在 SlimeFinder 解压目录执行：

```bash
uv python install 3.13
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements-linux.txt
./run_linux.sh
```

若 Python 3.13 安装在其他位置，可以显式指定解释器：

```bash
PYTHON=/path/to/python3.13 ./run_linux.sh
```

注意：请先用该解释器（或其虚拟环境）安装 requirements-linux.txt 中的依赖。启动脚本默认优先使用解压目录内的 .venv/bin/python，其次使用 PATH 中的 python3.13，并检查版本。

## 系统依赖与 GPU

原生库在 Ubuntu 24.04 构建。需要 x86-64 Linux、兼容的系统库和图形桌面（X11/Wayland 或虚拟桌面）。Debian/Ubuntu 如缺少系统依赖，可安装：

```bash
sudo apt install libgomp1 libegl1 libgl1 libxcb-cursor0
```

使用 NVIDIA GPU 需安装兼容显卡的宿主机驱动。已内置 GTX 10 至 RTX 50 的 173 个预编译 CUDA 模块与 AVX2 CPU 位图引擎。CPU 群系筛选需另行放置兼容的 libcubiomes.so。导出 .litematic 可选安装 litemapy（使用相同的 Python 环境）。
