# CPU backend

> Block on the CPU's instruction-set layer and the CPU backend. `Llama3.Simd` holds everything
> written per instruction set (detection, span kernels, the integer kernels of the ggml weight
> formats, quantized activations); `Llama3.Backend.CPU` holds what does not depend on it (kernel
> selection by tensor format and by measurement, the worker pool and the topology that sizes it,
> the backend's operations, the encoder kernels).
> Code: `src/Engine/Llama3.Simd`, `src/Backends/Llama3.Backend.CPU`.

## 1. Layout

`Llama3.Simd` (depends on nothing; Core, the CPU backend and the mind use it):

| Folder | Content |
|---|---|
| `Isa/` | `CpuIsa` (the families), `CpuFeatures` (`isSupported`, `detect`, `describe`, `all`) |
| `Lanes/` | `HalfLanes` (IEEE half to single at every width), `Erfc` (the erfc polynomial over any width, GELU of one double) |
| `Contracts/` | `VectorKernels` (span kernels), `IWeightKernels` (weight formats), `QuantizedActivations`, `OutlierPolicy`, `KernelGuards`, `Q4KScales` |
| `Formats/` | `IqGridData` (the IQ lattice tables and IQ4 values), `GroupFormats` (`GroupFormat`, unit geometry, `unpack`), `GroupDots` (the group formats' dots on any family) |
| `Portable/` | `PortableVectorKernels`, `PortableWeightKernels`: the reference implementations |
| `X86/` | `Avx2VectorKernels`, `Avx2WeightKernels`, `Avx512VectorKernels`, `Avx512VnniWeightKernels` |
| `Arm/` | `NeonVectorKernels`, `NeonWeightKernels` |
| `Dispatch/` | `SimdKernels`: `forIsa`, `available`, `Best()` (span kernels), `weightsForIsa`, `availableWeights` (weight kernels); one instance per family |

`Llama3.Backend.CPU`:

| Folder | Content |
|---|---|
| `Platform/` | `CpuTopology` (physical cores, caches, NUMA nodes), `CpuAffinity` (pinning), `CpuPriority` (`CpuPriority`, `PriorityCell`, `CpuPriorityScope`, the admission queue and blocker interfaces), `ChunkClaims` (chunks by node), `CpuWorkerPool` (`IChunkJob`, the host's fork-join pool, admission by priority), `PriorityLock`, `HostMemory` (`/proc/meminfo`) |
| `Kernels/` | `CpuKernels` (a row's dot by tensor format, exact or integer, the multi-row K-quant and group dots, the outlier correction, row decoding), `Scratch` (per-thread buffers), `Autotune` (`TunedKernels`), `MatMul` (the backend's matrix products), `EncoderKernels` (LayerNorm, GELU, dense attention) |
| `CpuOptions.fs` | `CpuOptions` |
| `Buffers.fs` | `CpuBuffer`, `CpuIndexBuffer`, `CpuWeight`, `CpuKvPool`, and `CpuArgs` (the CPU types taken from the interfaces, shared by the backend and the Inkling 2 operations) |
| `CpuOperations.fs` | `CpuBackend` (`IComputeBackend`): job claims, paged attention, RoPE, the element-wise operations and KV operations, delegating products to `MatMul` and the encoder kernels to `EncoderKernels` |
| `InklingOperations.fs` | `InklingOperations` (`IInklingOperations` on a `CpuBackend`), `CpuConvolutionStates` |

## 2. Instruction sets

`CpuIsa` names the families: `Portable` (`Vector<T>` float path, scalar integer path, runs
anywhere), `X86Avx2` (AVX2 and FMA; AVX-512F widens the float dot when present), `X86Avx512Vnni`
(AVX-512 F/BW with VNNI `vpdpbusd`) and `ArmNeon` (AdvSimd; `SDOT` when the CPU has DotProd).
`CpuFeatures.isSupported` checks each at run time, `CpuFeatures.detect` gives the widest the CPU
runs and `CpuFeatures.describe` lists the detected features (AVX2, FMA, AVX-512 F/BW, VNNI
variants, AVX10, NEON, DotProd). Each family has two implementations, built once by
`SimdKernels` and shared:

- `VectorKernels`, the span kernels: `DotF32`, `Axpy`, `Add`, `Softmax`, `SoftmaxVector`,
  `SwiGlu`, `RmsNorm`, `Rope`, `DotBF16`, `Gelu`, `LayerNorm`, `Gemm`, `DecodeHalves`,
  `DecodeInt8`, `DotHalves`, `DotInt8`, `PositiveBits`, `HammingBlocks`. `HammingBlocks` gives the
  Hamming distances from a query of W words to signatures laid out in blocks of eight rows with
  their words transposed (word w of row 8b + j at (b W + w) 8 + j), so one vector holds a word of
  several rows. `Gemm` is C = A B with row strides, in
  blocks of four rows by one vector of columns (each B vector loaded once for the four rows, an
  A value broadcast), every output the same chain of FMAs over its depth; `SoftmaxVector` uses
  the vector exponential and multiplies by the reciprocal of the sum (for attention over many
  positions; the decoder keeps `Softmax`). Every member checks its lengths before it reads or writes anything. The portable
  implementation computes all of them; each family inherits it and overrides what its
  instructions do better, so what a family specializes is its list of overrides:

  | Family | Overrides |
  |---|---|
  | `X86Avx2` | `DotF32` (four FMA chains, AVX-512F when present), `PositiveBits` (eight lanes per `vmovmskps`) |
  | `X86Avx512Vnni` | those of AVX2, and at 512 bits (the .NET default keeps `Vector<T>` at 256): `Gelu` (eight doubles per operation), `LayerNorm`, `Gemm` (sixteen columns per vector), `DecodeHalves` and `DotHalves` (sixteen halves per conversion), `DecodeInt8` and `DotInt8` (sixty-four values per load), `PositiveBits` (sixteen per mask), `HammingBlocks` (a block's eight rows per vector: byte counts by `vpshufb` nibble tables summed over up to 31 words, then `vpsadbw` per row; .NET exposes no `vpopcntq`) |
  | `ArmNeon` | `DotF32` (four FMLA chains), `PositiveBits` (masks ANDed with the weights 1, 2, 4, 8 shifted by 0, 4, 8, 12 bits and reduced by one `ADDV`, since `ExtractMostSignificantBits` is emulated on ARM), `HammingBlocks` (`CNT` per byte summed over up to 31 words, then pairwise widening additions per row) |

  The portable `HammingBlocks` uses the scalar `POPCNT`, which AVX2's nibble tables do not beat,
  so AVX2 keeps it.

  Contracts across families: `DecodeHalves`, `DecodeInt8`, `PositiveBits` and `HammingBlocks` give
  the same bits;
  `Gemm` gives the same bits; `SoftmaxVector` is the portable code everywhere, differing only
  by the vector width and the vector exponential's ulps; `DotHalves` and `DotInt8` sum exact
  double terms (the product of two singles is exact in
  double), so families differ only in the order of the additions; `DotF32`, `Axpy` and
  `LayerNorm` (mean and variance in double) differ by rounding order; `Gelu` is within 2e-7
  relative of the exact GELU everywhere (the erfc fit, the rounding, the vector exponential);
  `Add`, `Softmax`, `SwiGlu`, `RmsNorm`'s scaling (its sum of squares is the family's `DotF32`),
  `Rope` and `DotBF16` are the portable code on every family (the decoder's golden output depends
  on their evaluation order). Halves are converted by bits (`HalfLanes`), with no subnormal
  operand (an Intel core without DAZ pays a microcode assist for one): the exponent and mantissa
  shifted into place and the exponent rebiased by an integer add; infinities and NaN get the rest
  of the all-ones exponent (payload kept); zeros and subnormals get the hidden bit and 2^-14
  subtracted as a float (both operands normal, the difference exact); masks select, the sign is
  ORed back. Core's `Numerics.halfBitsToSingle` is the same scalar conversion. GELU is x * erfc(-x / sqrt 2) / 2
  in double, erfc by the Numerical Recipes Chebyshev fit (relative error below 1.2e-7, so the
  negative tail keeps single precision) with the vector `Exp` on the lanes; values below -60
  give -0 and NaN stays NaN. .NET exposes no native half conversion (no F16C, no FP16), so every
  family converts by bits at its own width.
- `IWeightKernels`, the integer dots of the ggml weight formats: `DotQ8_0`, `DotQ4_K`, `DotQ6_K`,
  the Q8_0 panel `DotQ8_0Panel`, the multi-row `DotQ4_KRows`, `DotQ6_KRows` and `SumGroups16`
  (the exact int8 sums of every group of 16, the core of the group formats), plus `Vector`, the
  family's `VectorKernels`. The quantized dots take weight rows as spans of raw ggml blocks
  (managed or memory-mapped) and validate the row and activation lengths before any unchecked
  vector load (`KernelGuards.check`, `KernelGuards.rows`, `KernelGuards.panel`), in 64-bit
  arithmetic, so a block count whose byte count wraps in 32 bits is refused too. The CPU backend is
  written once on top of this interface.

A Q8_0 value has one definition on every family: from 0, for every block in order,
acc = fma(float(the exact integer sum of the block's 32 products), d_w * d_x, acc). The panel
(`DotQ8_0Panel`) takes up to `KernelGuards.PanelRows` (16) weight rows `rowBytes` apart against
any number of activation rows and writes the value of activation row i and weight row j at
results[i * 16 + j]. With two activation rows or more each family packs the panel's weight rows, in
chunks of 16 blocks, so that each int32 lane holds one weight row:

- AVX-512 VNNI (`Avx512Q8Panel`): 16 rows transposed by unpacks and `vpermt2q`, biased by XOR 0x80;
  eight `vpdpbusd` per block with the activation dword broadcast, and 128 x sum(x) removed with the
  block's `Sums32`;
- AVX2 (`Avx2Q8`): 8 rows transposed (two passes for 16); |w| times x with w's sign by
  `vpmaddubsw` and `vpmaddwd` (at most 2 x 128 x 127 per int16, never saturated);
- NEON (`NeonQ8`): 4 rows transposed by zips (four passes); `SDOT` by selected quadruplet, or
  without DotProd the int16 products (`SMULL`/`SMULL2`) summed in pairs (`SADDLP`) and pairs of
  pairs (`ADDP`), so each lane holds its own four products as with `SDOT`.

The chunk's block scales are decoded once, the activation rows go in groups of four, and each
lane's accumulator continues across chunks. With one activation row (decoding, bound by memory
bandwidth) 16 interleaved rows would read 16 streams per thread, so the panel runs per-row chains:
AVX2 and NEON one weight row at a time, each block summed exactly and then the FMA; AVX-512 four
rows interleaved (`chain4`), 16 blocks at a time (eight `vpdpbusd`, the 16 sums reduced to one
vector, the scales converted at once) and the blocks after the last 16 one at a time with the
AVX2 block term (`Avx2Q8.blockTerm`). `DotQ8_0` is the chain of one row. The sums are exact and the
FMAs run in block order on every route, so every family, panel height and row count gives the
same bits.

A multi-row K-quant dot takes one Q4_K or Q6_K weight row against up to `KernelGuards.RowsPerDot`
(4) quantized activation rows: the weights are loaded and unpacked (nibbles, 6-bit planes, scales,
mins) once, and each row keeps its own accumulators. Each format of each ISA has one `inline` core
parameterized by the row count; the single-row dot is that core with the constant 1 and the
multi-row dot dispatches to the instances with 2, 3 and 4, so a row computes the same bits alone or
in a group. The autotuned kernels route a format's single-row, multi-row and panel dots to the same
implementation.

The group formats (`GroupFormat`: Q2_K, Q3_K, Q5_K, IQ4_NL, IQ4_XS, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS,
IQ3_S, IQ1_S, IQ1_M, Q4_1, Q5_1) share one engine instead of a kernel per format and family.
`GroupFormats.unpack` decodes a unit (256 elements, a 32-element block for IQ4_NL, Q4_1 and Q5_1)
into int8 values q with a float scale s and, for the formats with mins (Q2_K, Q5_K, Q4_1, Q5_1), an
offset o per group of 16, every element being s * q + o with the bits of its reference decoder
(`GroupDequantize`): the IQ1 shift of 1/8 is folded into the integers (q = 8g +- 1, s = dl / 8,
exact), the IQ2 and IQ3 signs are applied branchlessly. `GroupDots.dot` unpacks a row 256 elements
at a time (eight blocks of the 32-element formats) into per-thread buffers, the family sums each
group's products (`SumGroups16`) and the terms are added in one order shared by every family: for
each group G of the row, acc = fma(s_G * dx_b, float(sum_G), acc), then with offsets acc = fma(o_G,
ScaledSums16_G, acc), b being the group's activation block. Every family therefore gives the same
bits, and `dotRows` (one weight row, up to `RowsPerDot` activation rows, unpacked once) gives each
row its single-row bits. The families' `SumGroups16`: AVX2 moves the signs of q onto x (`vpsignb`),
multiplies by |q| in pairs (`vpmaddubsw`, never saturated), widens (`vpmaddwd`) and reduces four
groups with two `vphaddd` and one `vpermd`; AVX-512 VNNI makes four partial sums per group with one
`vpdpbusd` per 64 bytes (|q| against x signed by a mask), reduces a unit's 16 groups by a 4 x 4
transpose within each 128-bit lane (32-bit unpacks and adds, then 64-bit unpacks that move pairs and
32-bit adds) and one `vpermd`, and leaves fewer than 16 groups to AVX2; NEON takes one `SDOT` (or
its widening fallback) per group and two rounds of `ADDP` per four groups; the portable family is
scalar.

## 3. Quantized activations

For Q8_0, Q4_K, Q6_K and the group formats, activations are quantized once per input row to
symmetric int8 in blocks of 32 (`QuantizedActivations`: quants, per-block scales, the sums of quants
of every 16-element group and of every block, and those sums pre-scaled). Each element is x * (127 /
max|block|) rounded half away from zero; the quantizer is vectorized with `Vector128` (the
maximum taken over the magnitudes' bit patterns, the rounding from the exact fraction left by
truncation) and gives the scalar code's bits. A block whose maximum is too small for a finite
inverse scale (below about 127 * 2^-128) quantizes to zero. Dot products then run in integer
arithmetic:

- AVX2: `vpmaddubsw` (unsigned x signed bytes to int16 pairs), `vpmaddwd`, convert, FMA;
- AVX-512 VNNI: `vpdpbusd` (64 unsigned x signed byte products per instruction); Q8_0's signed
  weights are biased by XOR 0x80 and the bias removed with the precomputed block sums;
- NEON: `SDOT` with DotProd, otherwise `SMULL/SMULL2`, `SADDLP` and `ADDP` (four products per
  lane, as `SDOT`).

Q4_K minimums and Q6_K's -32 offset are corrected per group with one FMA on the precomputed sums.
`MatMulBatch` quantizes each distinct input once even when several weights share it (Q, K, V); the
rows of a job are quantized each on its own, over contiguous ranges of rows on the worker pool when
the job holds at least as many elements as the parallel threshold of a product. A few
huge activations (the attention sink of Qwen3 drives some dimensions to thousands) would set a block
scale that rounds the rest of their block to zero. Under the `OutlierPolicy` (`CpuOptions.Outliers`,
default ratio 4 and dominance 4) the quantizer takes out of its block every element whose magnitude
exceeds the ratio times the row's root mean square (sixteen fused multiply-add lanes, element i in
lane i % 16, combined in a fixed order, so the threshold has the same bits on every machine) and is
at least the dominance
times the largest element of the block at or below that threshold, however many such elements the
block holds. The block is quantized on what remains, the integer dot counts the outliers as zero,
and `CpuKernels.outlierCorrection` adds each outlier times its single weight in float, decoded alone
by `Dequantize.element` (one specialized decoder per format; a group format decodes the
element's 32-element sub-block). Every path adds the correction to
the integer dot in the same order, so a row gives the same bits alone or batched. The outlier arrays
start small and grow only when a row needs more. The integer path then stays within a few percent of
exact float; `OutlierPolicy.Off` disables it. `QuantizedActivations = false` (`--exact-cpu`) selects
the exact path, which decodes 256 elements at a time and uses `Vector.DotF32`. A chunk of several
activation rows decodes each weight row once per tile of activation rows (`CpuKernels.decodeRow`)
and runs the same chunked dots on it for every row of the tile (`CpuKernels.dotPredecoded`), so
every output is the single-row value; a chunk of one activation row takes the single-row dot.
BF16 rows are widened with a 16-bit shift and use a vector float dot.

## 4. Kernel selection (`Kernels/Autotune.fs`)

With `CpuOptions.Isa = None` (the default) a measurement chooses only between families that give the
same bits: Q8_0 and the group sums. Every candidate sweeps a synthetic weight set larger than
typical last-level caches (32 MiB per format, rows of 4096 columns) with the real number of threads
on the worker pool; the cost is the best of three runs after a warm-up. Candidates within 10% of the
fastest are resolved by a fixed preference (AVX-512 VNNI, AVX2, NEON, portable), so the choice does
not flip on noise. Q8_0 is swept through the panel with one activation row (16 weight rows per
call), the path of decoding, and the group sums of every group format are timed on Q5_K rows. The
float kernels (the span kernels of `Vector`), Q4_K and Q6_K sum in another order on each family, so
they take the preferred family whatever the timing: a measurement that a loaded machine or another
thread count could flip would otherwise change the values of the same run. Results are cached per
thread count for the process. The portable path competes only when no vector instruction set exists.
`TunedKernels` routes each format to its choice.

## 5. Worker pool (`Platform/CpuWorkerPool.fs`, `Platform/CpuPriority.fs`, `Platform/ChunkClaims.fs`, `Platform/PriorityLock.fs`)

A persistent fork-join pool replaces `Parallel.For`: dedicated threads plus the calling thread claim
chunk indices from atomic counters (one range per NUMA node with stealing, section 6: dynamic load
balancing), spin briefly between jobs (jobs of one token arrive microseconds apart) and then sleep
on a counting semaphore. Jobs are `IChunkJob` objects created once, so running a job allocates
nothing; the pool's critical sections are spin gates (`SpinGate`) and its sleeps operating-system
events, so nothing allocates on the first contention either (`Monitor`, `Lock` and
`ManualResetEventSlim` allocate the first time an object is contended or waited on).

The protocol is safe on weakly ordered CPUs: the generation counter is odd while a job is open and
even once closed; a worker joins by incrementing an `active` counter and re-checking the
generation; the caller closes the job and waits for `active` to reach zero. Either the worker sees
the job closed or the caller sees the worker, so a late worker can never claim chunks of the next
job with the previous job's code. The first exception of a chunk is rethrown as an
`AggregateException`.

A job states how many threads take part (`Run(work, count, participants)`: the caller and at most
participants - 1 workers, by a slot count each joining worker takes), so one pool serves callers of
any thread count. Only the workers that took part in the last job spin for the next one; a job wakes
as many sleeping workers as the slots the spinning ones leave (a racy count: a job with fewer
workers than slots still completes, the caller runs chunks too). Every backend of the process runs
on `CpuWorkerPool.Host`, the process's pool (grown by `Reserve` to the largest thread count asked
for, never disposed: its workers are background threads), with its own thread count as participants;
autotuning runs there too, each run timed from its first chunk so that waiting for admission does
not count. The models of the host (the conversation's model, an encoder) therefore never start pools
of their own that would oversubscribe the cores.

Admission (several callers on one pool): one job runs at a time. A caller is admitted at once when
nothing runs and nobody of its priority or a higher one waits; otherwise it joins the FIFO queue of
its `CpuPriority` (`Interactive`, `Normal`, `Background`) and sleeps on its own event
(`AdmissionSignal`: a volatile flag tested during a short spin, then an operating-system event made
and first waited on by its thread; one per thread, reused for the thread's life). A finishing job
hands the pool directly to the head of the highest non-empty queue, so only that thread wakes and
nobody overtakes a waiter of its own priority. After a job of priority p, lower priorities are held
back for a short reservation (50 us by default, a constructor argument), so a turn's next kernel,
which follows within microseconds, is not delayed by a background kernel. A held-back head sleeps on
a timer past the reservation (at least a millisecond, so a turn's kernels run without it waking or
spinning; a finishing job that still holds it back does not wake it) and then admits itself. A
waiting thread decides in one critical section whether it was handed the pool, may take it, must
wait out the reservation or must sleep, so no wake-up is lost. Between two Runs of a turn that pause
longer than the reservation (sampling, host work), a background kernel may run, so a turn waits for
at most one lower kernel per such pause. Admission allocates nothing in steady state; jobs of one
chunk or one participant run on the calling thread without it. A chunk that runs a job on a pool
whose job it is part of is refused (`InvalidOperationException`); a chunk must not run a job on
another pool whose chunks may run a job on this one (not detected; the process has one pool). A
waiter that leaves by an exception (an interrupted thread) gives back what was handed to it and lets
the next waiter go. `Waiting priority` reports the callers queued at a priority.

Each thread's priority is a `PriorityCell`, set for a scope by `CpuPriorityScope.Enter` (a struct
whose disposal restores the previous cell: entering a cell allocates nothing; a cell is entered by
one thread at a time, and a scope must not span an await); a thread without a scope has
its own `Normal` cell. Others can lend a cell a higher priority (`Lend`, returned by the lender with
`Return`): loans are counted per level, so returning one never takes back another's, and the
effective priority is the highest of the base and the outstanding loans. A loan that raises a cell
moves its waiting thread up the queues (a thread queued at a raised level stays there until
admitted, one admission at most). `PriorityLock` builds priority inheritance on it: a thread that
has to wait lends its priority once per hold (a tenure counter, so a holder that leaves and comes
back while the thread still waits gets the loan again; it looks again every millisecond), every loan
is recorded for that hold and returned when the holder leaves, and a loan that raises a thread
waiting for the lock passes on to the lock's holder (transitive along a chain of locks). It refuses
reentry. A live turn waiting for a lock that background work holds (an embedder's) is therefore not
stuck behind every other caller of the pool. The priorities order CPU kernels only; GPU work is not
admitted through them.

## 6. Topology (`Platform/CpuTopology.fs`, `Platform/CpuAffinity.fs`)

The default thread count is the number of physical cores the process may use: SIMD-bound kernels
gain nothing from SMT siblings, which share vector units. Linux counts distinct
`core_cpus_list` entries among the CPUs in `Cpus_allowed_list` (affinity, container cpusets);
Windows counts `RelationProcessorCore` records; macOS reads `hw.physicalcpu`. The result never
exceeds `Environment.ProcessorCount`.

`CpuTopology.dataCaches` gives the per-core level 1 data and level 2 cache sizes that size the
matrix tiles: Linux reads `/sys/devices/system/cpu/cpu0/cache` (data or unified caches), Windows
the `RelationCache` records, macOS `hw.l1dcachesize` and `hw.l2cachesize`. When the OS reports
none, 32 KiB and 256 KiB are assumed (no larger than typical current cores).

`CpuTopology.nodes` gives the NUMA nodes: on Linux, each `/sys/devices/system/node/node*` with its
`cpulist` restricted to the CPUs the process may use (`Cpus`) and reduced to one of them per
physical core (`Cores`: the lowest allowed SMT sibling), nodes without such a CPU left out (`readNodes` reads any sysfs root, so the tests read a built one);
elsewhere, or when the OS reports no node, one node without CPU lists. `CpuAffinity.pin cpus`
restricts the calling thread to a set of CPUs on Linux (`sched_setaffinity`, the mask passed as
bytes: bit cpu & 7 of byte cpu >> 3); it returns false where that is unavailable.

On a machine of several nodes the host pool spreads its workers over the nodes in proportion to
their cores (`NodeSpread`: each worker goes to the node with the fewest workers per core so far,
ties to the lowest node) and restricts each to its node's CPUs: the kernel balances it within the
node, and several processes are not stacked on the same cores. A job's chunks are split by
`ChunkClaims` into one contiguous range per node, in proportion to the node's workers (the same
bounds from job to job while the pool does not grow); a thread claims from its node's range first
(the caller from the node of the processor it runs on), then steals from the other nodes in order,
and each chunk runs once. When every worker takes part, a weight's rows are split the same way
every token, so each node reads the same rows from its own caches; a job with fewer participants
than workers is balanced by stealing instead. On one node nothing is restricted (the process shares
the machine) and the split is a single range. Weight pages land on the node that first reads them
(the loader's prefetch); nothing moves them. None of this changes a result.

## 7. The backend (`CpuOptions.fs`, `Buffers.fs`, `CpuOperations.fs`, `Kernels/MatMul.fs`, `Kernels/EncoderKernels.fs`, `Platform/HostMemory.fs`)

- `CpuOptions`: `Threads` (0 = physical cores; the backend's jobs use that many threads of the
  host's pool), `QuantizedActivations` (default true), `Isa`
  (None = autotuned), `Outliers` (default `OutlierPolicy.Default`, see section 3).
- Weights stay in the host tensor (zero copy, possibly memory-mapped); `CpuWeight` covers a row
  range, which is how MoE experts are sliced.
- Activations are `CpuBuffer`s (rows x columns, row-major); index buffers are int arrays.
- Matrix products over T rows: a chunk of weight rows is applied to its activation rows in cache
  tiles (activation rows filling half the L1 data cache, weight rows filling half the L2, both from
  `CpuTopology.dataCaches`). Within a tile, Q8_0 runs in panels of `PanelRows` weight rows against
  the tile's activation rows (its weight tiles are rounded up to whole panels), Q4_K, Q6_K and the
  group formats run groups of up to four activation rows per weight row through the multi-row dots,
  and the exact path of a decoded format takes tiles of float activation rows filling half the L2
  and decodes each weight row once per tile. A weight row is therefore read from memory once per
  step and unpacked once per panel or group, and every output is the value a single row computes.
  Each distinct input (by reference, row count and the columns its weight consumes, found in a
  dictionary) is quantized once per row, from those columns only: what a wider buffer holds past
  them (stale data of an earlier, wider use) never moves the outlier threshold. Jobs below a size
  threshold proportional to the thread count run on the calling thread; larger ones are split into
  about four chunks per thread, balanced across all products of a batch: over weight rows (never
  under 8 per chunk, whole panels for Q8_0) and, for narrow weights that give fewer chunks than
  their share, over activation rows too.
- The KV pool (`CpuKvPool`) keeps one array per block, so it is not limited by the largest array
  and copying a block is one array copy; key summaries are one array per block.
- Attention runs one job per (row, head), on the worker pool above a size threshold and on the
  calling thread below it: scores over the row's positions through its block table (in a per-thread
  buffer grown in powers of two to the longest context), softmax, then the value mix, in the same
  order as for a single token. RoPE turns each pair by position * `RopeSpec.Frequencies[j]` and
  takes cos and sin in float64 (times `RopeSpec.Magnitude`) before rotating in float32.
- Encoder kernels (members of `CpuBackend`, used by `EncoderEmbedder`): `LayerNorm(output, x, rows,
  weight, bias, eps)` and `Gelu(x, rows)` run the family's `Vector.LayerNorm` and `Vector.Gelu`
  row by row, in chunks of rows on the worker pool (up to four per thread, sized so that a chunk
  holds at least the per-thread share of the parallel threshold, counting a value as 16
  multiply-adds); `DenseAttention(output, q, k, v, rows, heads, headDim)` transposes each head's
  keys once (one job per head, into a buffer grown to the largest step), then runs one job per
  (head, block of four query rows): the scores by one `Gemm` with the keys, divided by
  sqrt(headDim), a `SoftmaxVector` per row, the output by one `Gemm` with the values; on the
  calling thread below the parallel threshold (rows^2 * heads * headDim multiply-adds). Each reads only the first `rows` rows (dense attention
  also only the first `heads * headDim` columns of buffers that may be wider), and every output is
  computed alone, so the results do not depend on the thread count.
- `MemoryInfo` reports `MemAvailable` and `MemTotal` from `/proc/meminfo` on Linux.
- The backend is not reentrant (its paged attention, RoPE and the operations that run jobs on the
  pool), and neither is `InklingOperations` (`MixDepth`, `RelativeAttention`), each with its own
  guard: concurrent steps on one instance are detected and rejected (`InvalidOperationException`).
  The guard is a claim/release pair around the shared job state, taken before any of it is written
  and released however the operation ends, so it allocates nothing.
