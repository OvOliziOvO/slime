# SlimeFinder V1.3

**简体中文** · [English](README.md)

Minecraft Java 版高精度史莱姆农场选址工具。输入世界种子，即可在指定区域或整个世界范围内检索史莱姆区块聚集地，结合精确挂机范围与可刷怪格数评估候选位置，辅助筛选群系并导出建造投影。

**[下载 V1.3 Windows x64 便携版](https://github.com/OvOliziOvO/slime/releases/download/V1.3/SlimeFinder_V1.3_Windows_x64.exe)** · **[下载 V1.3 Linux x86-64 版](https://github.com/OvOliziOvO/slime/releases/download/V1.3/SlimeFinder_V1.3_Linux_x86_64.tar.gz)** · [V1.3 发布页](https://github.com/OvOliziOvO/slime/releases/tag/V1.3)

[快速开始](#快速开始) · [架构与兼容性](#架构与兼容性) · [算法优化详解](benchmarks/algorithm-optimizations.zh-CN.md)

## 标准全图实测速度

全图共包含 **14.06 万亿（14,062,507,500,001）个候选中心**（半径 `1,875,000` 区块，种子 `123456789`，阈值 `60`，全部 `9/9` 命中与 Java 原版规则逐项一致）。

| 后端与运行模式（标准全图 · 阈值 60） | 用时 | 等效吞吐 |
| --- | ---: | ---: |
| GPU 纯扫描，单次最快（RTX 3060 Laptop 140W） | **7.170 秒** | **1.961 T/s** |
| GPU 纯扫描，三轮中位数（RTX 3060 Laptop 140W） | **7.200 秒** | **1.953 T/s** |
| V1.3 Auto 端到端全流程（含排序与出图） | **7.405 秒** | **1.899 T/s** |
| CPU 位图引擎全图扫描（AVX2 · 18 线程 / 16 线程） | **134.9 秒** / 137.5 秒 | **104.2 B/s** / 102.3 B/s |

> 单位说明：`1 B/s = 10⁹` 候选中心/秒，`1 T/s = 1,000 B/s = 10¹²` 候选中心/秒。以上数据均为 Linux 环境下同机实测结果。

## 核心功能

| 模块 | 功能说明 |
| --- | --- |
| 史莱姆聚集地检索 | 支持自定义中心坐标与搜索半径，也支持直接扫描全图；支持多世界种子批量检索。 |
| 挂机点精确评估 | 统计 128 格球形刷怪范围内的史莱姆区块数量，开启「精准挂机点」后可按实际可刷怪方块数排序，并支持自动扫描最优挂机 Y 高度。 |
| 群系条件筛选 | 内置群系过滤，可按需排除深暗之域或蘑菇岛等不适合建造的群系区域。 |
| 可视化与投影导出 | 提供候选排名列表与交互式区块地图，支持一键复制主世界/地狱坐标、导出 CSV 数据以及直接生成 `.litematic` 方形地板投影。 |
| 任务过程控制 | 支持搜索中暂停、继续、取消，或在暂停状态下修改参数后直接结束并重新搜索。 |

## 架构与兼容性

V1.3 同时升级了 **GPU 搜索内核** 与 **CPU 位图引擎**，并针对 NVIDIA 10 系至 50 系显卡提供完整预编译适配：

| 平台 / 硬件系列 | 预编译目标 | 加速路径说明 |
| --- | --- | --- |
| **RTX 30 / 40 / 50 系** | `sm_86` / `sm_89` / `sm_120` | 竖排 `4Z×2X` 字节位图 + `f16x2` 半精度并行过滤 + 生产/消费交错流水 + 二值 Tensor Core (`mma.b1.and.popc`) |
| **GTX 10 / GTX 16 / RTX 20 系** | `sm_61` / `sm_75` | 双 X Phase / 15 Z Band 滚动上界 + CUDA Warp Shuffle & `popc` 位计数路径（与 Tensor Core 路径逐项一致） |
| **其他 SM 80+ / 90+ 显卡** | 虚拟 PTX 回退 | 运行时由 NVIDIA 驱动自动即时编译，兼容数据中心与工作站架构 |
| **无独显 / CPU 模式** | x86-64 AVX2 + OpenMP | 全新 128 位位图滑窗 + 奇偶复用 + Java 拒绝采样重抽分离算法，全图吞吐较旧版提升约 57 倍（支持无 AVX2 时自动回退标量路径） |

## 快速开始

### Windows x64
1. 下载 [SlimeFinder_V1.3_Windows_x64.exe](https://github.com/OvOliziOvO/slime/releases/download/V1.3/SlimeFinder_V1.3_Windows_x64.exe) 并置于可写目录，双击即可启动。
2. 填入世界种子、搜索中心、半径（单位：区块）与最小规模（挂机范围内至少需要的史莱姆区块数）。
3. 模式选择 **Auto** 并开始搜索。完成后可在排名列表中查看区块分布图、复制坐标或导出投影。
4. 如需在 CPU 模式下进行群系筛选，请下载 [cubiomes_latest_26.2.zip](https://github.com/OvOliziOvO/slime/releases/download/V1.3/cubiomes_latest_26.2.zip) 并将 `cubiomes.dll` 解压至 EXE 同目录。

### Linux x86-64
1. 下载并解压 [SlimeFinder_V1.3_Linux_x86_64.tar.gz](https://github.com/OvOliziOvO/slime/releases/download/V1.3/SlimeFinder_V1.3_Linux_x86_64.tar.gz)。
2. 按包内 `README.md` 配置 Python 3.13 环境并安装依赖（`numpy`、`PyQt6`），随后运行 `./run_linux.sh`。

> **Auto 模式调度策略**：优先检测并使用可用的 NVIDIA CUDA 后端；若无兼容独显或驱动，则自动切换至多线程 AVX2 CPU 位图引擎。

## 算法演进历程

[![从约 108 B/s 到 1.953 T/s 的 SlimeFinder 算法演进曲线](benchmarks/optimization-history.zh-CN.svg)](benchmarks/algorithm-optimizations.zh-CN.md)

各节点记录同一块 RTX 3060 Laptop（140W）在各开发阶段的实测吞吐。完整十代 GPU 架构演进与新版 CPU 位图算法原理请参阅：

- [算法优化技术文档（简体中文）](benchmarks/algorithm-optimizations.zh-CN.md)
- [CUDA 多架构内核源码与构建说明](cuda_x2_z15/README.md)

## 署名与引用

转载、移植本项目代码，或基于本项目的算法及优化方案进行二次开发时，须注明原作者 **li_zi_O_o**，并附上 [SlimeFinder 原始仓库](https://github.com/OvOliziOvO/slime) 的链接。

感谢对原创开发与研究成果的尊重。
