# CUDA 多架构高吞吐搜索内核 (`cuda_x2_z15`)

这是 SlimeFinder V1.3 面向 **NVIDIA GTX 10 至 RTX 50 系列显卡** 的高阈值精确搜索后端。Python 在构建阶段展开 PTX 模板，通过 CUDA 12.9 `ptxas` 预编译为对应架构的 `.cubin` 模块，运行时由 CUDA Driver API 直接加载执行；小范围或低阈值搜索则由根目录的通用 CUDA C++ 引擎 `SlimeCoreGPU.cu` 处理。

## 模块结构

| 文件 | 职责说明 |
| --- | --- |
| `app_scan.py` | 界面接入适配、条件判定、暂停/取消检查点与实时进度/吞吐遥测 (`ScanTelemetry`)。 |
| `xp_scan.py` | 将地图按 X 相位与 Z 带切分，调度竖排交错内核或双 X/15 带内核、候选精算与稀有重抽补算。 |
| `vertical_scan.py` | V1.3 核心生成器：竖排 `4Z×2X` 字节位图、`f16x2` 半精度并行过滤、`j13` 生产/消费交错流水、`sched2` 双路排程与 `g4` 四组合并检测（SM 80+）。 |
| `java_phase.py`、`folded_tuning.py` | 低 18 位四相折叠、`cp.async` 512 字节共享内存双缓冲与全图分段调度。 |
| `x_phase.py`、`bitmap_layout.py` | 坐标项生成、首抽奇偶互补分组、四行交错位图与向量加载布局。 |
| `quad_history.py`、`tensor_cold.py` | 四合一无进位滚动上界与冷路径 Tensor Core 批量去角。 |
| `scalar_mma.py` | 面向 GTX 10 (`sm_61`)、GTX 16 / RTX 20 (`sm_75`)，将二值矩阵指令等价展开为 Warp Shuffle + `and.b32` + `popc.b32`。 |
| `xp_support.py`、`generate_slime_rare_tables.py` | 坐标项预计算、Java 拒绝采样重抽表生成与 221 格圆形精算。 |
| `cuda_compile.py`、`build_cubin.py` | 多架构 PTX 目标转换与离线 `.cubin` 批量构建工具。 |

## 10 系至 50 系多架构构建

在仓库根目录执行。导出 PTX 仅需 Python 与 NumPy；构建 10 系（Pascal）至 50 系（Blackwell）全部预编译模块请使用 **CUDA Toolkit 12.9** 的 `ptxas`：

```bash
python -m pip install numpy
python -m cuda_x2_z15.build_cubin --emit-ptx generated-ptx
python -m cuda_x2_z15.build_cubin --ptxas /path/to/ptxas
python -m cuda_x2_z15.build_cubin --ptxas /path/to/ptxas --arch 61 75 86 89 120
```

所有 `.cubin` 按目标架构与 PTX SHA-256 索引存放在 `cuda_x2_z15/cubin/sm_<架构>/`（共 173 个模块）。若在未预编译的新架构或源码检出环境中运行，驱动会自动使用兼容虚拟 PTX 即时编译。

| GeForce 系列 | 预编译目标 | 模块数 | 计算路径 |
| --- | --- | ---: | --- |
| **GTX 10** | `sm_61` | 31 | 双 X / 15 Z 带 + CUDA Shuffle & `popc` |
| **GTX 16 / RTX 20** | `sm_75` | 31 | 双 X / 15 Z 带 + CUDA Shuffle & `popc` |
| **RTX 30** | `sm_86` | 37 | 双 X / 15 Z 带 + 竖排交错 `f16x2` + Tensor Core `mma.b1.and.popc` |
| **RTX 40** | `sm_89` | 37 | 双 X / 15 Z 带 + 竖排交错 `f16x2` + Tensor Core `mma.b1.and.popc` |
| **RTX 50** | `sm_120` | 37 | 双 X / 15 Z 带 + 竖排交错 `f16x2` + Tensor Core `mma.b1.and.popc` |

## 独立基准与核验

在装有兼容 NVIDIA 驱动与显卡的环境中可直接运行全图基准测试：

```bash
python -m cuda_x2_z15.xp_scan --radius 1875000 --x 0 --z 0 --lo 60 --repeat 3
```

对于 RTX 30 / 40 / 50（SM 80+）上的大范围高阈值全图搜索（阈值 60），引擎自动启用竖排交错流水内核；阈值 55–59 或中等大范围搜索自动使用 6 轮去角双 X / 15 Z 带内核；其余参数由通用 CUDA / AVX2 CPU 引擎接管。

## 署名与引用

转载、移植本项目代码，或基于本项目的算法及优化方案进行二次开发时，须注明原作者 **li_zi_O_o**，并附上 [SlimeFinder 原始仓库](https://github.com/OvOliziOvO/slime) 的链接。

感谢对原创开发与研究成果的尊重。
