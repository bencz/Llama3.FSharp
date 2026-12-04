# CUDA backend

> Block on `Llama3.Backend.CUDA`: kernels written in F# and compiled to PTX by ILGPU at run time,
> device storage layouts, weight uploads from mapped files, and double-buffered weight streaming.
> Only the NVIDIA driver is required (no CUDA toolkit, nvcc or cuBLAS).
> Code: `src/Backends/Llama3.Backend.CUDA`.

## 1. Layout

| Path | Content |
|---|---|
| `Kernels/KernelArgs.fs` | scalar argument structs passed by value (`RopeArgs`, `PoolArgs`, `AttentionArgs`) |
| `Kernels/DeviceMath.fs` | hardware binary16 conversion, warp and group reductions (rounds written out: ILGPU keeps a loop over the shuffle distances as a loop), byte extraction |
| `Kernels/DeviceIntrinsics.fs` | PTX instructions ILGPU does not expose, as inline assembly: `dp4a` (sm_61), `ballot` (`vote.sync.ballot.b32`), `loadReadOnly` (`ld.global.nc`) |
| `Kernels/QuantLayouts.fs` | `Quad` (a 16-byte load) and `QuantLayouts`: where the parts of a Q8_0, Q4_K or Q6_K row sit on the device, Q4_K's 6-bit scale decoding |
| `Kernels/MatVecKernels.fs` | matrix products of F32, F16 and BF16, one activation row per grid row |
| `Kernels/QuantizedKernels.fs` | Q8_0, Q4_K and Q6_K products over passes of up to four activation rows: int8 activations (the row quantizer with the CPU's outlier rule, dp4a) and float activations (the exact path) against the same chunks of 64 weights |
| `Kernels/GroupKernels.fs` | matrix products of the group formats: per-format decoding of 8-element pieces, the IQ table offsets |
| `Kernels/AttentionKernels.fs` | RMSNorm, per-head RMSNorm, paged grouped-query attention |
| `Kernels/ElementwiseKernels.fs` | RoPE, SwiGLU, add, bias, KV writes, key summaries, gather, scatter, weighted rows |
| `Kernels/InklingKernels.fs` | Inkling 2's kernels (`InklingKernels`, `RelativeAttentionArgs`, `ConvolutionArgs`) |
| `Memory/GpuLayout.fs` | device storage layouts and the row converter |
| `Memory/CudaMemory.fs` | `CudaBuffer` (rows x columns), `CudaIndexBuffer`, `CudaWeight` (owning or a view), `CudaKvPool` (one allocation, blocks contiguous; summaries in a second one) |
| `Memory/WeightStreaming.fs` | `CudaStreamedLayerSource` |
| `CudaOperations.fs` | `KernelSet`, `UploadRing` (the step's small uploads), `StagedUploader` (weights), `CudaBackend` |
| `AssemblyInfo.fs` | the backend's internals visible to `Llama3.CudaTests` (the upload ring's size) |
| `CudaInklingOperations.fs` | `CudaConvolutionStates`, `CudaInklingOperations` (Inkling 2's `IInklingOperations`) |
| `CudaPlatform.fs` | `CudaPlatform`: the ILGPU context and device discovery (each device's allocation granularity and dp4a) |
| `Driver/CudaDriver.fs` | `CudaDriver`: the engine's own layer over the CUDA driver API for what ILGPU does not wrap (the driver library loaded once per platform, each entry point bound from it as a delegate with no process-wide import resolver, calls returning Result with the reason): `allocationGranularity` (a power of two); stream capture into graphs (`beginCapture` in the thread-local mode, `endCapture`, `instantiate`, `launch`, `destroyGraph`, `destroyExec`); `copyToHost` (an asynchronous copy from a device address to a host address) |

## 2. Platform and contexts

`CudaPlatform.TryCreate` creates the ILGPU context (CUDA, algorithms library, optimization level O2)
and enumerates devices; it returns `Error reason` instead of throwing when there is no driver or no
device, and the runtime reports that reason. Each device's description (`CudaDeviceInfo`) holds the
driver's ordinal and its allocation granularity: the driver's (`CudaDriver.allocationGranularity`),
or, when the driver cannot report it (a query it lacks, a device without virtual memory management),
measured on the device: three allocations just over a megabyte, the smallest drop of free memory
each causes, up to a power of two, a probe that cannot run counting as no drop
(`GranularityMeasured`; the plan notes it, `MemoryManager.granularityNotes`). `CreateBackend index`
opens one accelerator; the `CudaBackend` owns it and releases it if its own construction fails. Each
backend runs on a non-blocking stream of its own (`CU_STREAM_NON_BLOCKING`, disposed before the
accelerator): nothing else in the context orders it implicitly, as the legacy default stream would.

CUDA contexts are per thread, so every backend operation first binds its accelerator when another
one is current. Any number of accelerators (several GPUs, or several contexts on one GPU) can be
driven from one thread this way.

The backend's `Recorder` captures its stream into CUDA graphs (block 04, recorded regions):
`BeginRecording` starts a capture of the stream (thread-local mode: only the capturing thread is
kept from calls a capture cannot hold, so no other thread is blocked; a recorded span touches one
backend's stream alone), `EndRecording` ends it, instantiates the graph and returns a
`CudaRecording` whose `Replay` launches the instance on the stream and whose `Dispose` destroys it
(nothing once the backend is disposed). While capturing, every operation that needs the host (a wait
for the stream, uploads and downloads, block reads and writes, allocations, weight loads, KV pool
creation, a streamed source, the memory query, the release of the upload staging, the first upload
of the IQ tables or of a RoPE table, the growth of the int8 rows, which waits) raises
`RecordingInterruptedException` before acting (`interruptIfRecording`); `AbortRecording` ends the
capture and drops its graph, and `EndRecording` stops refusing host work only once the capture has
ended. Ending or aborting a recording forgets which rows the int8 products quantized (that note
describes kernels not yet run). The generation rises whenever the int8 rows' buffer is replaced,
which recorded products read. The instantiated graphs hold device memory the plan does not count: it
comes out of the memory each GPU keeps free (`GpuReserveMB`). A download copies through the driver
(`CudaDriver.copyToHost`) from the buffer's device address, taken once when the buffer is made
(`CudaBuffer.Address`), into the array held in place until the stream is synchronized: nothing is
allocated (ILGPU's copies to the host wrap the array in an object per call), so decoding steps
allocate nothing on the host, replayed or not.

## 3. Kernels

Kernels are curried F# module functions bound with F# 11 direct delegates (`Action<...>(f)`), so the
compiler checks every signature and the delegate targets the static method ILGPU compiles. They are
loaded lazily (compiled on first use) by `KernelSet` with `LoadKernel` and `LoadAutoGroupedKernel`
(the products' kernels as `KernelLaunch`: the loaded kernel and a launcher created from it), so
every launch names the backend's stream (each launcher's type is written out: F# cannot infer it
through the loaders' overloads); the execution engine warms up with one token and sampled steps of
several rows (the multi-row kernels, the classifier's included; block 07), so compilation never
happens during generation.

### Matrix products

The second grid dimension is the activation row of the step (or the pass of rows, below): each
launch computes W x row t for every row t, with x and output rows a stride apart. Groups of 256
threads (8 warps). Word and group kernels take one warp per output row, lanes striding over the row
so each load instruction of a warp is coalesced; they walk rows with a grid-stride loop and stage
the input row in dynamic shared memory when it fits (`MaxSharedMemoryPerGroup` of the device);
longer rows read it from global memory. The first dimension of every
grid-stride product's grid is one resident wave: the multiprocessors times the groups of that kernel
the driver keeps resident at once with its registers and dynamic shared memory
(`EstimateMaxActiveGroupsPerMultiprocessor`, cached per kernel and shared size; `KernelLaunch` keeps
the loaded kernel beside its launcher), fewer when the rows do not fill it. A grid beyond the wave
leaves a partial second wave and repeats each group's staging. No wave exceeds `StrideGroups` (the
multiprocessors times the groups their thread count allows), which sizes the quantizer's spread.

| Format | Kernel |
|---|---|
| F32 | plain per-warp kernel |
| F16, BF16 | word kernel, two values per 32-bit word (BF16 widened by a shift or mask) |
| Q8_0, Q4_K, Q6_K | chunk products (`QuantizedKernels`, below): int8 activations with dp4a, or float activations (the exact path) |
| group formats | group kernels (`GroupKernels`): the word kernels' launch and x staging; each lane decodes 8-element pieces (pieces lane, lane + 32, ...: one per lane of a 256-element unit, eight blocks of the 32-element formats IQ4_NL, Q4_1 and Q5_1 per 32 lanes) and adds scale x sum(q x) plus, for Q2_K, Q5_K, Q4_1 and Q5_1, offset x sum(x) |

Chunk products. A Q8_0, Q4_K or Q6_K weight row splits into chunks of 64 weights, two activation
blocks each (`Chunk`): Q8_0 two blocks with their two scales (the second missing in the last chunk
of a row of an odd block count); Q4_K sub-blocks 2p and 2p + 1 of a super-block (its quants' low and
high nibbles, d * scale and dmin * min of each, decoded from the packed scales:
`QuantLayouts.q4Scales`); Q6_K two quarters of a half of a super-block (low or high nibbles of 16 ql
words, bits from 8 qh words, the four 16-element scales in one word). A lane loads a chunk's quants
as 16-byte vectors (`Quad`) and its scales as words, once for every activation row of the pass. The
lanes of a warp form groups of `lanesPerRow` lanes (32, 16 or 8: the size whose turns over a row's
chunks leave the fewest lanes idle, a function of the row width alone), one weight row per group;
lane li of a group takes chunks li, li + lanes, ..., and a row's sum is the tree over its group's
lanes (`groupSum`), so the grid sizes its groups by weight rows over 32 / lanesPerRow per warp. A
pass takes up to four activation rows (`RowsPerPass`), as many as the device's shared memory per
group stages (passRows, the kernel's argument; the grid's second dimension counts the passes): each
row has an accumulator of its own that goes through the same operations in the same order whatever
the other rows are, so a row gives the same bits alone or batched, in a single-row kernel
(`matVecQ8_0Shared1` and so on: the same code with one row constant, which a product of one
activation row launches) or a pass of any width; which rows share a pass changes no row's bits. Each
format, activation kind, staging and pass width has its own kernel (`matVecQ4_KShared`,
`matVecQ4_KGlobal1`, `matVecQ6_KFloatShared` and so on), so each compiles only its product and takes
its registers alone.

With int8 activations (`CudaBackend.Int8Activations`: an `OutlierPolicy` fixed when the backend is
created, `CudaPlatform.CreateBackend(index, policy)`, on devices with `dp4a`, compute capability 6.1
and later (`HasDp4a`, and `CudaDeviceInfo.Dp4a` per device); ValueNone, the exact float path,
otherwise; the runtime asks for it from `QuantizedGpuActivations` and `ActivationOutliers`), a
product of a Q8_0, Q4_K or Q6_K weight (`UsesInt8`) first quantizes the activation rows by the CPU's
rule (block 05), the threshold summed in the GPU's own order (an element at the threshold itself may
fall on the other side): the row's root mean square gives the outlier threshold, then one warp per
32-element block takes the block's largest magnitude as bit patterns, moves the dominant elements
above the threshold out (their bits in a per-block mask from `ballot`; their values stay in the
float row), scales the rest by max / 127 and rounds half away from zero (the conversion to int
truncates in one instruction where `XMath.Truncate` is emulated bit by bit), packs four lanes' bytes
per word and sums the block's int8 values into the quantized row (`QuantizedKernels.rowWords`: the
packed int8, then the scales, the masks and the sums). A few rows (decoding) spread their blocks
over several groups per row, up to the grid-stride count; every group computes the row's threshold
by the same sum in the same order. The product stages the pass's quantized rows in dynamic shared
memory with one pad word after every 16 int8 words (`stagedWords`), so the lanes' runs of 16 words
fall in distinct banks; rows of which not even one fits are read from global memory through the
read-only path (`loadReadOnly`, from the buffer's device address). A chunk's term per activation row
is one integer dot per block (`dp4a` over eight words, exact) and the float update (`chunkTerm`):
Q8_0 d_x * d * dot per block; Q4_K d_x * (d * scale * dot - dmin * min * sum(x)) per block, the sum
written by the quantizer; Q6_K, its quants less 32 as signed bytes (`centered`: flipping bit 5 and
adding the sign bits from it), d * (d_x,low * float(low) + d_x,high * float(high)) per chunk, each
block's integer the scale_a * dot_a + scale_b * dot_b of its two 16-element halves (below 2^24:
exact); a Q8_0 chunk without its high block reads neither its weights nor its activations. Outliers
stay off that loop: the group first lists, per row of the pass, the blocks whose mask is set (in
block order, compacted by a `ballot` and a population count, in shared memory: `listWords`, after
the staged rows, or alone when the rows are read from global memory; a row width whose lists exceed
the shared memory per group is refused), and after its loop the lanes of a row's group share the
lists (`outlierEntry`): lane li takes entries li, li + lanes, ... of every row of the pass, the
rows' first elements loaded side by side (unconditional loads whose terms are added only for an
entry within its row's count), and in each entry every element of the block's mask, lowest first,
adding the outlier times its single weight (decoded from the format's layout: `elementQ8_0`,
`elementQ4_K`, `elementQ6_K`), in rounds uniform over the warp. Real activations hold a few outliers
spread over many blocks (an attention sink), so a correction inside the loop would run in most
steps. The quantized rows live in a buffer of the backend grown to the largest product's words,
extended to what the allocation's rounding holds anyway, never more (the stream is synchronized
before it is replaced); the products of one `MatMulBatch` over the same input, rows and columns
quantize it once.

With float activations (the exact path: no int8, or a device without dp4a) the same chunks meet the
float rows (`floatProduct`): staged with one pad word after every 64 values (`floatStagedWords`), or
read from global memory through the read-only path when not even one row fits, each block's float
dot taken in element order (`floatChunkTerm`; Q4_K's block sums in the same pass), then Q8_0 d *
dot and Q4_K d * scale * dot - dmin * min * sum(x) per block, Q6_K d * (the four 16-element halves'
scale * dot, summed in order) per chunk.

The group kernels read the IQ lattices and the IQ4 values from one table of 8452 words
(`GpuLayout.gridWords`: the 16 IQ4 values, then the IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S and IQ1
points at the `GroupKernels.Grid*` word offsets), uploaded by a backend's first group-format product
(its weight loaded or streamed into a slot) and freed with the backend. The IQ2 and IQ3 sign bytes
are computed from their 7-bit codes (the eighth bit is their parity).

Device code converts unsigned integers to float through `int` (a direct conversion goes through
float64 at a fraction of the throughput) and binary16 through the hardware converter.

### Attention

Paged attention runs one group of 256 threads per (KV head, up to 4 of its query heads, row), over
the row's positions through its block table, with an online softmax over tiles of 32 positions:
every key and value row is loaded once for all the query heads of the group (grid: KV heads times
ceil(KvMul / 4), rows), so grouped-query models read the KV pool once per group instead of once
per query head. Each lane keeps its dimensions of every head's q in registers (d = lane + 32 j); a
variant per head size holds 2, 4 or 8 slots j (heads up to 64, 128 or 256 dimensions,
`AttentionKernels.variant`), so a narrow head keeps no registers for slots it does not have. Each
warp scores positions of the tile for every head (lanes over the head, then a warp reduction);
warp h turns head h's scores into weights against its running maximum (one exponential per
position), their sum and the rescaling factor; every warp rescales its partial value mixes and adds
its positions (lanes over dimensions, so each value row is one coalesced read). The warps' partials
are summed in warp order at the end. No score buffer, so the context length is bounded only by the
block table. A head's values depend only on its row, the row's length and table, never on the other
heads of its group: a row computes the same bits alone or in any batch.

### The rest

RMSNorm runs one group per row with group-wide reductions; the per-head RMSNorm one warp per (head,
row). RoPE (one thread per rotation pair and row, position per row) handles both pairing modes; each
pair turns by position * its frequency, from the model's float64 table (`RopeSpec.Frequencies`,
uploaded once per table and kept by its identity) multiplied in float64 and reduced to [-pi, pi) in
float64 before the float32 cos and sin, so positions past 10^5 keep their fractional turns; cos and
sin carry `RopeSpec.Magnitude`. `WriteKv` writes each row's keys and values at its slot;
`SummarizeKeys` computes each listed block's key minimum and maximum; `CopyBlocks` is one device
copy per block (and per summary block); `ReadBlocks` and `WriteBlocks` copy each listed block (and
its summaries) between the pool and host memory on the stream, then wait for it. Gather, scatter and
rank-ordered weighted adds move rows for the MoE path and the classifier.

### Inkling 2 (`CudaInklingOperations.fs`, `Kernels/InklingKernels.fs`)

`CudaInklingOperations` implements Inkling 2's operations (block 04) with the CPU's definitions and
argument checks, made before any launch. The elementwise ones (row scales, the sigmoid gate, SiTU,
tanh, concatenation, steering) take one thread per value; `PlainNorm` is the RMSNorm kernel with a
cached vector of ones per width; `ClipHeads` one warp per (head, row); `CopyRows` and `ClearRows`
are device copies and fills on the stream. The short convolution is three launches: the output per
(row, channel), the checkpoints per (checkpoint, channel), reading the live histories before they
change, and the new histories per (channel, last row of each sequence), oldest slot first, so a
history is read before it is rewritten. `MixDepth` is one group per row and query: the stream's norm
and the scores over the stacked states (group reductions, the scores in shared memory), the softmax
by one thread, then the weighted sum. `RelativeAttention` is the paged attention kernel (its groups
of query heads and head-size variants) with the online softmax starting from the sink (maximum 0,
sum 1, no value), each position's logit adding the relative bias of its distance below the extent (a
warp reduction of the bias row against the head's relative query, each bias value loaded once for
the group's heads) and subtracting the head's sink, over the positions of the window.
`CudaConvolutionStates` holds every slot in one zeroed buffer, allocated up front; a copy or a clear
is one device copy or fill.

## 4. Device layouts (`Memory/GpuLayout.fs`)

Q8_0, Q4_K and Q6_K rows keep their quants in regions of 16-byte units (`QuantLayouts`), so every
row starts aligned and the chunk products load quants as 16-byte vectors; the group formats are
padded to whole words:

| Format | Device row |
|---|---|
| Q8_0 (n blocks) | the n f16 scales, zero-padded to 16 bytes, then the n blocks' 32 int8 each |
| Q4_K (S super-blocks) | per super-block `[qs:128][d:f16][dmin:f16][scales and mins:12]` (ggml's bytes, the quants first), 144 bytes |
| Q6_K (S super-blocks) | the S super-blocks' ql (128 bytes each), then their qh (64), their scales (16) and their d (f16), zero-padded to 16 bytes |
| Q5_K | `[d:f16][dmin:f16][scales:8 x u8][mins:8 x u8][qh:32][qs:128]`, 180 bytes per unit |
| Q2_K, IQ4_XS, IQ1_M, Q4_1, Q5_1 | unchanged (84, 136, 56, 20, 24 bytes; Q4_1 and Q5_1 hold d and m in word 0, Q5_1 its fifth bits in word 1) |
| Q3_K | unchanged, padded to 112 bytes |
| IQ4_NL, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S | the leading f16 scale moved after the rest, padded to whole words (20, 68, 76, 84, 100, 112, 52 bytes), so every 32-bit field is aligned |
| F32, F16, BF16 | unchanged |

A row is a whole number of blocks (and of 16-byte units for Q8_0, Q4_K and Q6_K), so a row range
of a weight (an MoE expert) is a contiguous, aligned byte range: `CudaWeight.Slice` is a view.

## 5. Uploads

`LoadWeight` accepts the native compute formats only (others are converted at load time) and streams
the tensor through `StagedUploader`; `LoadWeights` uploads several into one allocation (the driver
gives an allocation of a megabyte or more whole pages of the device's granularity, typically 2 MiB,
and sub-allocates smaller ones in its own steps, so one allocation per tensor would waste up to a
page each; the backend counts what it allocates, rounded, after each allocation succeeds:
`AllocatedBytes`, what it handed out until it is disposed and its own buffers while they live, which
the tests hold to the plan; the operations built on it allocate through it, `AllocateFloats`), every
weight a view and the allocation released by the owner it returns; `AllocateMany` does the same for
a group of activation and index buffers (`CudaBuffer` and `CudaIndexBuffer` own their allocation or
view a group's). Uploads go through the staged uploader: rows are converted into one of two
page-locked staging buffers of 32 MiB (or one row, if larger) while the previous chunk is in flight,
so reading a memory-mapped file (and faulting its pages) overlaps the DMA. Staging is released once
every resident weight is uploaded (`ReleaseStaging`). A failed upload releases the device buffer.

## 6. Weight streaming (`Memory/WeightStreaming.fs`)

For layers placed as `Streamed`, each layer's tensors are packed (256-byte aligned) into one host
buffer of unmanaged memory (`NativeStorage`, filled a chunk of rows of at most 1 GiB at a time,
`Packing.stage`) that is then page-locked for DMA (`CreatePageLockFromPinned`), so a layer and a
tensor may exceed 2 GiB (ILGPU's own page-locked arrays stop there); the device holds two slots (one
when a single layer streams), each an allocation the planner counts rounded up to the device's
granularity (`StagingBytes`). Before a layer runs, its slot is loaded on a dedicated copy stream;
while layer `i` computes, layer `i + 1` is copied into the other slot (double buffering), so PCIe
transfers overlap kernels. Construction releases everything already allocated if pinned or device
memory runs out; disposal waits for both streams before freeing.

## 7. Checks

Every operation validates shapes on the host before launching (row counts against buffer rows and
against the device's grid rows per launch, row widths of matrix products and element-wise operands,
F32 vectors for norms, RoPE frequency tables and magnitude, pool layers, head sizes, index counts;
block copies are all validated before the first one); `Upload` and `Download` copy the first rows
and require the host array to hold them, and uploads (also of index buffers) copy the host data into
a page-locked ring (`UploadRing`) and queue the device copy on the stream without waiting for the
work ahead of it, so the caller may reuse its array at once; within a step only downloads, block
reads and writes, and `Synchronize` make the host wait (besides loading weights, streaming layers,
the first upload of a RoPE or IQ table and the growth of the quantized activation buffer). A region
of the ring is used again only after the stream was synchronized (a step that samples ends with the
logits download); a full ring is waited for and then grows (up to 256 MiB), so a step's uploads soon
fit without waiting, and an upload larger than that is a synchronous copy of its own. Slots,
block-table entries and row indices are not re-checked on the device: the transformer validates them
for every step. Dispose is idempotent and frees the uploader, the upload ring, the IQ tables, the
RoPE frequency tables, the quantized activation buffer, the stream and the accelerator even if
synchronization fails.
