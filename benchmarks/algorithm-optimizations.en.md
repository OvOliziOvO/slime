# SlimeFinder Algorithm Optimizations

[English README](../README.md) · [简体中文](algorithm-optimizations.zh-CN.md)

Every candidate AFK position requires an exact count over **221 chunks** ($\Delta x^2 + \Delta z^2 \le 68$). Across a full world of **14.06 trillion candidate centers**, runtime is dominated by three bottlenecks: `92.3%` footprint overlap between adjacent centers, Java RNG division overhead, and instruction/memory stalls on the GPU or CPU.

On the same RTX 3060 Laptop (140W), SlimeFinder V1.3 advances pure GPU full-world throughput from roughly `108 B/s` to **`1.953 T/s` (`7.200 s` median)**, and upgrades the multi-threaded CPU engine from `1.8 B/s` to **`104.2 B/s` (`134.9 s` full world)** while staying bit-exact with Java's `Random.nextInt(10)`.

## 1. Division-Free First Draw & Separated Rare Redraws

Slime chunk classification follows Minecraft Java Edition's exact coordinate polynomial and `java.util.Random.nextInt(10)`. X and Z coordinate terms are precomputed independently, preserving Java's signed 32-bit overflow and 48-bit LCG semantics.

- **Fast first-draw filter**: Outside Java's rejection range, only even draws can be divisible by 10; a fixed-point multiply and threshold comparison replaces division by 10 completely.
- **Separated redraw pass (`rare_groups`)**: The tiny fraction of states that enter Java's rejection range (`bits >= 2,147,483,640`) and eventually yield a slime chunk are pre-enumerated and bucketed by high bits. The main scan stays completely branch-free; a final pass recovers affected X coordinates via a mod-256 inverse table and Newton lifting, then re-evaluates only impacted centers for exact Java parity.

## 2. Rolling Bounding Boxes & Octagonal Corner Clipping

Adjacent candidate centers share **204 of 221 chunks** (`92.3%` overlap).

- Groups of **4×4 = 16 neighboring centers** share a single **20×20 bounding box**, updated every 4 rows as a rolling window. Over `99.9%` of groups are eliminated before detailed checks.
- Surviving groups first subtract the **40 cells** on the four outer rows (and up to 60 total corner cells, tightening `400 → 340`) that no candidate circle in the 4×4 group can touch. Only groups still clearing the threshold undergo exact 221-chunk scoring.

## 3. Dual-Axis Phase Reuse & Low-18-Bit 4-Phase Folding

Java's chunk coordinate formula exhibits exact low-bit periodicity and parity alternation:

- **Z-axis `131,072 (2¹⁷)` parity complementarity**: Stepping Z by `2¹⁷` preserves the low 17 bits while flipping bit 17, giving paired positions opposite first-draw parity. Only the even side requires the remaining divisibility test, cutting bitmap generation and mod-10 work in half.
- **Dual-axis `2X × 15Z` checkerboard reuse**: Stepping X by `2¹⁷` flips parity as well, and stepping both X and Z cancels the flip. Sharing one low-bit LCG stage across 2 X phases and up to 15 Z bands pushed throughput past `1 T/s`.
- **Low-18-bit 4-phase X folding & `cp.async` double buffering**: Stepping X by `2 × 131,072 = 262,144 (2¹⁸)` preserves the low 18 bits, carry, and first-draw parity identically, allowing one low-bit pass to serve 4 X phases simultaneously. A 512-byte shared-memory `z_pipe` double buffer driven by hardware `cp.async` prefetches the next 4 Z rows while computing the current 4 rows, hiding global memory latency.

## 4. 4-in-1 Carry-Free Scoreboard & Hot/Cold Split

- Four rolling bounds (2 X phases × 2 Z bands) are packed into the four bytes of a single 32-bit register with a preloaded bias `quad_bias = 128 - threshold` (`68` at threshold 60).
- Whenever any byte's true count reaches the threshold, its biased value reaches `≥ 128` and sets `Bit 7`. A single 32-bit integer add updates all four bands and a single `& 0x80808080` tests all four bounds simultaneously, reducing local memory spill to **`0 B`**.
- The `< 0.1%` corner-clipping and queueing logic is moved out of the hot loop into a cold tail that reuses binary Tensor Core instructions to subtract outer corner rows in parallel.

## 5. V1.3 Breakthrough: Vertical Bitmaps, `f16x2` Filtering & Interleaved Pipeline

Building on the `1.555 T/s` folded kernel, V1.3 introduces three architectural upgrades that bring RTX 3060 Laptop pure GPU throughput to **`1.953 T/s` (`7.200 s`)**:

1. **Vertical `4Z × 2X` byte-packed bitmaps (`vertical_scan.py`)**:
   - Instead of packing row bitmaps across a warp with `vote.ballot`, each thread independently packs a vertical `4Z × 2X` block into 1 byte and writes it with `st.shared.u16`.
   - Consumers load paired words with vector shared loads and `prmt.b32` directly into `mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc`, eliminating cross-lane ballot packing overhead.
2. **Half-precision `f16x2` parallel threshold filtering**:
   - The upper 16 bits of two fixed-point remainders are packed with `prmt.b32` and tested together in a single `set.ge.u32.f16x2` instruction, offloading comparison pressure from the integer ALU pipeline onto the FP16 unit.
3. **Producer/consumer interleaving (`j13`), dual-band instruction scheduling (`sched2`) & 4-group batch testing (`g4`)**:
   - Tensor Core consumption of the previous bitmap quartet is interleaved between the row-generation steps of the current quartet, keeping integer/FP16 and Tensor Core pipelines busy concurrently.
   - Four 4-in-1 scoreboards are OR-reduced before a single warp-wide `vote.any` branch (covering 16 bands per check), paired with `TILE_Z = 16,384`, compiling with **zero register spill** across `sm_86`, `sm_89`, and `sm_120`.

> **GTX 10 to RTX 50 adaptation**: RTX 30 (`sm_86`), RTX 40 (`sm_89`), and RTX 50 (`sm_120`) ship with 37 precompiled modules each (including the vertical interleaved Tensor Core kernels). GTX 10 (`sm_61`) and GTX 16 / RTX 20 (`sm_75`) lower binary MMA instructions via `scalar_mma.py` into warp shuffles and `popc.b32`, preserving identical exact results across every supported GPU generation.

## 6. V1.3 AVX2 CPU Bitmap Engine (`SlimeCpuBitmap.h`)

V1.3 brings the same phase-reuse and bitmap principles to x86-64 CPUs (`SlimeCore.cpp` + `SlimeCpuBitmap.h`), replacing the legacy per-cell prefix-sum scan for large high-threshold searches:

- **AVX2 8-wide generation with phase parity reuse**: Evaluates 8 columns per vector using the `2¹⁷` parity complementarity along X and Z, writing 128-bit row bitmaps directly.
- **`pshufb` rolling bounds & hardware `popcnt64` refinement**: Counts 4-row bit blocks via `_mm256_shuffle_epi8`, checks 28 `4×4` groups simultaneously with saturating byte arithmetic, and refines surviving groups with 6-pair corner clipping and exact 221-chunk `popcnt64` scoring.
- **Separated Java redraw correction**: Uses the same 48-bit bucketed rejection table and mod-256 Newton lifting as the GPU backend, reaching **`102–104 B/s`** on 16–18 CPU threads (full world in `135–138 s`, **~57× faster** than the previous `~1.8 B/s` CPU scan) with exact `9/9` parity against CUDA.

## Development Milestones

![SlimeFinder optimization history from approximately 108 B/s to 1.953 T/s](optimization-history.en.svg)

All points reflect measured throughput on the same RTX 3060 Laptop (140W). `B/s` denotes billion candidate centers per second (`1,000 B/s = 1 T/s`).
