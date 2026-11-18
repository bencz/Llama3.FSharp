# CPU backend

> Block on `Llama3.Backend.CPU`: instruction-set dispatch, integer kernels with quantized
> activations, kernel selection by measurement, the worker pool and the topology that sizes it.
> Code: `src/Backends/Llama3.Backend.CPU`.

## 1. Layout

| Folder | Content |
|---|---|
| `Platform/` | `CpuTopology` (physical cores), `CpuWorkerPool` (fork-join pool) |
| `Isa/Contracts/` | `CpuIsa`, `ICpuKernels`, `CpuFeatures`, `QuantizedActivations`, `Q4KScales`, `KernelGuards` |
| `Isa/Portable/`, `Isa/X86/`, `Isa/Arm/` | one `ICpuKernels` per instruction set |
| `Kernels/` | `CpuKernels` (dispatch, row dot, element-wise ops), `Autotune` |
| `CpuOperations.fs` | `CpuBackend` (`IComputeBackend`), `CpuBuffer`, `CpuIndexBuffer`, `CpuWeight`, `CpuKvPool`, `CpuOptions` |

## 2. Instruction sets

`CpuIsa` names the implementations: `Portable` (`Vector<T>` float path, scalar integer path, runs
anywhere), `X86Avx2` (AVX2 and FMA; AVX-512F widens the float path when present), `X86Avx512Vnni`
(AVX-512 F/BW with VNNI `vpdpbusd`) and `ArmNeon` (AdvSimd; `SDOT` when the CPU has DotProd).
`CpuFeatures.isSupported` checks each at run time; `CpuFeatures.describe` lists the detected
features (AVX2, FMA, AVX-512 F/BW, VNNI variants, AVX10, NEON, DotProd).

`ICpuKernels` holds only the hot loops: `DotF32`, `Axpy`, `DotQ8_0`, `DotQ4_K`, `DotQ6_K`, and
the multi-row integer dots `DotQ8_0Rows`, `DotQ4_KRows`, `DotQ6_KRows`. The quantized dots take
one weight row as a span of raw ggml blocks (managed or memory-mapped) and validate the row and
activation lengths before any unchecked vector load (`KernelGuards.check`, `KernelGuards.rows`).
Everything else in the backend is written once on top of this interface.

A multi-row dot takes one weight row against up to `KernelGuards.RowsPerDot` (4) quantized
activation rows: the weights are loaded and unpacked (nibbles, 6-bit planes, scales, mins) once,
and each row keeps its own accumulators. Each format of each ISA has one `inline` core
parameterized by the row count; the single-row dot is that core with the constant 1 and the
multi-row dot dispatches to the instances with 2, 3 and 4, so a row computes the same bits alone
or in a group, by construction. The autotuned kernels route a format's single-row and multi-row
dots to the same implementation.

## 3. Quantized activations

For Q8_0, Q4_K and Q6_K weights, activations are quantized once per input row to symmetric
int8 in blocks of 32 (`QuantizedActivations`: quants, per-block scales, the sum of quants of every
16-element group, and those sums pre-scaled). Dot products then run in integer arithmetic:

- AVX2: `vpmaddubsw` (unsigned x signed bytes to int16 pairs), `vpmaddwd`, convert, FMA;
- AVX-512 VNNI: `vpdpbusd` (64 unsigned x signed byte products per instruction); Q8_0's signed
  weights are biased by XOR 0x80 and the bias removed with the precomputed sums;
- NEON: `SDOT` with DotProd, otherwise `SMULL/SMULL2` and `SADALP`.

Q4_K minimums and Q6_K's -32 offset are corrected per group with one FMA on the precomputed sums.
`MatMulBatch` quantizes each distinct input once even when several weights share it (Q, K, V). A few
huge activations (the attention sink of Qwen3 drives some dimensions to thousands) would set a block
scale that rounds the rest of their block to zero. Under the `OutlierPolicy` (`CpuOptions.Outliers`,
default ratio 4 and dominance 4) the quantizer takes out of its block every element whose magnitude
exceeds the ratio times the row's root mean square (four fused multiply-add lanes combined in a
fixed order, so the threshold has the same bits on every machine) and is at least the dominance
times the largest element of the block at or below that threshold, however many such elements the
block holds. The block is quantized on what remains, the integer dot counts the outliers as zero,
and `CpuKernels.outlierCorrection` adds each outlier times its single weight in float, decoded alone
by `Dequantize.element` (one specialized decoder per format). The single-row and multi-row dots add
the correction in the same order, so a row gives the same bits alone or batched. The outlier arrays
start small and grow only when a row needs more. The integer path then stays within a few percent of
exact float; `OutlierPolicy.Off` disables it. `QuantizedActivations = false` (`--exact-cpu`) selects
the exact path, which decodes 256 elements at a time and uses `DotF32`. BF16 rows are widened with a
16-bit shift and use a vector float dot.

## 4. Kernel selection (`Kernels/Autotune.fs`)

With `CpuOptions.Isa = None` (the default) each format gets the fastest implementation measured on
this machine: every candidate sweeps a synthetic weight set larger than typical last-level caches
(32 MiB per format, rows of 4096 columns) with the real number of threads on the worker pool; the
cost is the best of three runs after a warm-up. Candidates within 10% of the fastest are resolved
by a fixed preference (AVX-512 VNNI, AVX2, NEON, portable), so the choice does not flip on noise.
Results are cached per thread count for the process. The portable path competes only when no
vector instruction set exists. `TunedKernels` routes each operation to its winner.

## 5. Worker pool (`Platform/CpuWorkerPool.fs`)

A persistent fork-join pool replaces `Parallel.For`: `threads - 1` dedicated threads plus the
calling thread pull chunk indices from one atomic counter (dynamic load balancing), spin briefly
between jobs (jobs of one token arrive microseconds apart) and then sleep on a monitor. Jobs are
`IChunkJob` objects created once, so running a job allocates nothing.

The protocol is safe on weakly ordered CPUs: the generation counter is odd while a job is open and
even once closed; a worker joins by incrementing an `active` counter and re-checking the
generation; the caller closes the job and waits for `active` to reach zero. Either the worker sees
the job closed or the caller sees the worker, so a late worker can never claim chunks of the next
job with the previous job's code. The first exception of a chunk is rethrown as an
`AggregateException`; concurrent `Run` calls are rejected.

## 6. Topology (`Platform/CpuTopology.fs`)

The default thread count is the number of physical cores the process may use: SIMD-bound kernels
gain nothing from SMT siblings, which share vector units. Linux counts distinct
`core_cpus_list` entries among the CPUs in `Cpus_allowed_list` (affinity, container cpusets);
Windows counts `RelationProcessorCore` records; macOS reads `hw.physicalcpu`. The result never
exceeds `Environment.ProcessorCount`.

`CpuTopology.dataCaches` gives the per-core level 1 data and level 2 cache sizes that size the
matrix tiles: Linux reads `/sys/devices/system/cpu/cpu0/cache` (data or unified caches), Windows
the `RelationCache` records, macOS `hw.l1dcachesize` and `hw.l2cachesize`. When the OS reports
none, 32 KiB and 256 KiB are assumed (no larger than typical current cores).

## 7. The backend (`CpuOperations.fs`)

- `CpuOptions`: `Threads` (0 = physical cores), `QuantizedActivations` (default true), `Isa`
  (None = autotuned), `Outliers` (default `OutlierPolicy.Default`, see section 3).
- Weights stay in the host tensor (zero copy, possibly memory-mapped); `CpuWeight` covers a row
  range, which is how MoE experts are sliced.
- Activations are `CpuBuffer`s (rows x columns, row-major); index buffers are int arrays.
- Matrix products over T rows: a chunk of weight rows is applied to its activation rows in cache
  tiles (activation rows filling half the L1 data cache, weight rows filling half the L2, both
  from `CpuTopology.dataCaches`), and within a tile the integer path runs groups of up to four
  activation rows per weight row through the multi-row dots. A weight row is therefore read from
  memory once per step and unpacked once per group, and every output is the same dot product a
  single row computes. Each distinct input (by reference and row count) is quantized once per
  row. Jobs below a size threshold
  proportional to the thread count run on the calling thread; larger ones are split into about four
  chunks per thread, balanced across all products of a batch: over weight rows (never under 8 per
  chunk) and, for narrow weights that give fewer chunks than their share, over activation rows
  too.
- The KV pool (`CpuKvPool`) keeps one array per block, so it is not limited by the largest array
  and copying a block is one array copy; key summaries are one array per block.
- Attention runs one job per (row, head), on the worker pool above a size threshold and on the
  calling thread below it: scores over the row's positions through its block table (in a per-thread
  buffer grown in powers of two to the longest context), softmax, then the value mix, in the same
  order as for a single token. RoPE inverse frequencies are computed once per (theta, head size,
  factors weight).
- `MemoryInfo` reports `MemAvailable` and `MemTotal` from `/proc/meminfo` on Linux.
- The backend is not reentrant: concurrent steps on one instance are detected and rejected. The
  guard is a claim/release pair around the shared job state, so it allocates nothing.
