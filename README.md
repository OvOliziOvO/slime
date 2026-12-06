# SlimeFinder V1.3

**English** · [简体中文](README.zh-CN.md)

High-throughput slime farm site finder for Minecraft Java Edition. Enter a world seed to scan a target region or the entire world for dense slime chunk clusters, rank candidate AFK spots by exact spawnable spaces, filter biomes, and export Litematica floor schematics.

**[Download V1.3 Windows x64 Portable EXE](https://github.com/OvOliziOvO/slime/releases/download/V1.3/SlimeFinder_V1.3_Windows_x64.exe)** · **[Download V1.3 Linux x86-64 Package](https://github.com/OvOliziOvO/slime/releases/download/V1.3/SlimeFinder_V1.3_Linux_x86_64.tar.gz)** · [V1.3 Release Notes](https://github.com/OvOliziOvO/slime/releases/tag/V1.3)

[Quick Start](#quick-start) · [Hardware & Compatibility](#hardware--compatibility) · [Algorithm Optimizations](benchmarks/algorithm-optimizations.en.md)

## Full-World Benchmark

The standard full-world search evaluates **14.06 trillion (`14,062,507,500,001`) candidate centers** (radius `1,875,000` chunks, seed `123456789`, threshold `60`, with all `9/9` hits verified bit-exact against Java's `Random.nextInt(10)`).

| Backend & Mode (Full World · Threshold 60) | Time | Effective Throughput |
| --- | ---: | ---: |
| Pure GPU scan, fastest single run (RTX 3060 Laptop 140W) | **7.170 s** | **1.961 T/s** |
| Pure GPU scan, median of 3 runs (RTX 3060 Laptop 140W) | **7.200 s** | **1.953 T/s** |
| V1.3 Auto end-to-end (including ranking and rendering) | **7.405 s** | **1.899 T/s** |
| CPU bitmap engine full-world scan (AVX2 · 18 / 16 threads) | **134.9 s** / 137.5 s | **104.2 B/s** / 102.3 B/s |

> Units: `1 B/s = 10⁹` candidate centers per second; `1 T/s = 1,000 B/s = 10¹²` candidate centers per second. All measurements were captured on Linux on the same laptop hardware.

## Features

| Area | Capabilities |
| --- | --- |
| Cluster search | Search around any center and radius or scan the full world; supports batch multi-seed searches. |
| Precise AFK scoring | Count slime chunks within the 128-block spawning sphere, rank sites by exact spawnable block count, and scan for the optimal AFK Y level. |
| Biome filtering | Exclude unsuitable biomes such as Deep Dark or Mushroom Fields during candidate evaluation. |
| Maps & exports | Inspect ranked sites on an interactive chunk map, copy Overworld or Nether coordinates, export CSV tables, and generate `.litematic` floor schematics. |
| Search control | Pause, resume, or cancel at any time, or edit parameters while paused to restart cleanly. |

## Hardware & Compatibility

V1.3 upgrades both the **CUDA GPU backend** and the **x86-64 CPU engine**, with precompiled multi-architecture GPU binaries covering NVIDIA GTX 10 through RTX 50 series:

| Platform / GPU Family | Precompiled Targets | Execution Path |
| --- | --- | --- |
| **RTX 30 / 40 / 50 Series** | `sm_86` / `sm_89` / `sm_120` | Vertical `4Z×2X` byte-packed bitmaps, `f16x2` parallel prefiltering, producer/consumer interleaved pipeline, and binary Tensor Core `mma.b1.and.popc` |
| **GTX 10 / GTX 16 / RTX 20 Series** | `sm_61` / `sm_75` | Dual-X Phase / 15 Z-Band rolling bounds with CUDA warp-shuffle & `popc` bit counting (bit-exact with Tensor Core path) |
| **Other SM 80+ / 90+ GPUs** | Virtual PTX fallback | JIT-compiled automatically by the NVIDIA driver for workstation and datacenter architectures |
| **CPU-Only / No NVIDIA GPU** | x86-64 AVX2 + OpenMP | New 128-bit bitmap rolling engine with phase parity reuse and separated Java redraws (~57× faster than legacy CPU scan; scalar fallback supported) |

## Quick Start

### Windows x64
1. Place [SlimeFinder_V1.3_Windows_x64.exe](https://github.com/OvOliziOvO/slime/releases/download/V1.3/SlimeFinder_V1.3_Windows_x64.exe) in a writable folder and launch it.
2. Enter the world seed, search center, radius (in chunks), and minimum cluster size (required slime chunks within AFK range).
3. Select **Auto** and start searching. Open any ranked result to view its chunk map, copy coordinates, or export a floor schematic.
4. For CPU biome filtering on Windows, download [cubiomes_latest_26.2.zip](https://github.com/OvOliziOvO/slime/releases/download/V1.3/cubiomes_latest_26.2.zip) and extract `cubiomes.dll` alongside the EXE.

### Linux x86-64
1. Download and extract [SlimeFinder_V1.3_Linux_x86_64.tar.gz](https://github.com/OvOliziOvO/slime/releases/download/V1.3/SlimeFinder_V1.3_Linux_x86_64.tar.gz).
2. Follow the included `README.md` to set up Python 3.13 (`numpy`, `PyQt6`) and run `./run_linux.sh`.

> **Auto dispatch**: Uses NVIDIA CUDA whenever a compatible GPU and driver are available, and automatically falls back to the multi-threaded AVX2 CPU bitmap engine otherwise.

## Optimization History

[![SlimeFinder throughput progression from approximately 108 B/s to 1.953 T/s](benchmarks/optimization-history.en.svg)](benchmarks/algorithm-optimizations.en.md)

Each milestone records measured throughput on the same RTX 3060 Laptop (140W). For the complete architectural breakdown across all GPU generations and the new CPU bitmap engine, see:

- [Algorithm Optimizations (English)](benchmarks/algorithm-optimizations.en.md)
- [CUDA Multi-Architecture Source & Build Guide](cuda_x2_z15/README.md)

## Attribution & Citation

When republishing or porting this project's code, or developing work based on its algorithms and optimization techniques, you must credit the original author **li_zi_O_o** and include a link to the [original SlimeFinder repository](https://github.com/OvOliziOvO/slime).

Thank you for respecting original development and research.
