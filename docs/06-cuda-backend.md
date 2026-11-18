# CUDA backend

> Block on `Llama3.Backend.CUDA`: kernels written in F# and compiled to PTX by ILGPU at run time,
> device storage layouts, weight uploads from mapped files, and double-buffered weight streaming.
> Only the NVIDIA driver is required (no CUDA toolkit, nvcc or cuBLAS).
> Code: `src/Backends/Llama3.Backend.CUDA`.

## 1. Layout

| Path | Content |
|---|---|
| `Kernels/KernelArgs.fs` | scalar argument structs passed by value (`RopeArgs`, `AttentionArgs`) |
| `Kernels/DeviceMath.fs` | hardware binary16 conversion, warp and group reductions, byte extraction |
| `Kernels/MatVecKernels.fs` | matrix-vector kernels per storage format |
| `Kernels/AttentionKernels.fs` | RMSNorm, per-head RMSNorm, grouped-query attention |
| `Kernels/ElementwiseKernels.fs` | RoPE, SwiGLU, add, scaled add |
| `Memory/GpuLayout.fs` | device storage layouts and the row converter |
| `Memory/CudaMemory.fs` | `CudaBuffer`, `CudaWeight` (owning or a view), `CudaKvCache` |
| `Memory/WeightStreaming.fs` | `CudaStreamedLayerSource` |
| `CudaOperations.fs` | `KernelSet`, `StagedUploader`, `CudaBackend` |
| `CudaPlatform.fs` | `CudaPlatform`: the ILGPU context and device discovery |

## 2. Platform and contexts

`CudaPlatform.TryCreate` creates the ILGPU context (CUDA, algorithms library, optimization level
O2) and enumerates devices; it returns `Error reason` instead of throwing when there is no driver or
no device, and the runtime reports that reason. `CreateBackend index` opens one accelerator; the
`CudaBackend` owns it and releases it if its own construction fails.

CUDA contexts are per thread, so every backend operation first binds its accelerator when another
one is current. Any number of accelerators (several GPUs, or several contexts on one GPU) can be
driven from one thread this way.

## 3. Kernels

Kernels are curried F# module functions bound with F# 11 direct delegates (`Action<...>(f)`), so the
compiler checks every signature and the delegate targets the static method ILGPU compiles. They are
loaded lazily (compiled on first use) by `KernelSet`; the execution engine runs one warm-up token so
compilation never happens during generation.

### Matrix-vector

One warp per output row; lanes stride over the row so each load instruction of a warp is
coalesced. Groups of 256 threads (8 rows). Word kernels walk rows with a grid-stride loop over
`8 x multiprocessors` groups and stage the input vector in dynamic shared memory when the row fits
(`MaxSharedMemoryPerGroup` of the device); longer rows read it from global memory.

| Format | Kernel |
|---|---|
| F32 | plain per-warp kernel |
| F16, BF16 | word kernel, two values per 32-bit word (BF16 widened by a shift or mask) |
| Q8_0 | word kernel: 9 words per block, lanes `8i..8i+7` cover one block, 4 blocks per warp step |
| Q4_K, Q6_K | row-pair kernels when the row fits in shared memory (each warp computes two rows from one activation fragment), word kernels otherwise |

Device code converts unsigned integers to float through `int` (a direct conversion goes through
float64 at a fraction of the throughput) and binary16 through the hardware converter.

### Attention and the rest

RMSNorm and attention use groups of 256 threads with group-wide reductions; attention runs one
group per query head over the cached positions (scores in a scratch buffer, softmax, value mix),
with grouped-query KV head sharing. RoPE handles both pairing modes and optional frequency factors.

## 4. Device layouts (`Memory/GpuLayout.fs`)

Q8_0 (34-byte blocks) and Q6_K (210) are padded to multiples of 4 bytes so kernels read whole
32-bit words; Q4_K's packed 6-bit scales are unpacked at upload:

| Format | Device block |
|---|---|
| Q8_0 | `[d:f16][pad:2][qs:32]`, 36 bytes |
| Q4_K | `[d:f16][dmin:f16][scales:8 x u8][mins:8 x u8][qs:128]`, 148 bytes |
| Q6_K | `[ql:128][qh:64][scales:16][d:f16][pad:2]`, 212 bytes |
| F32, F16, BF16 | unchanged |

Rows are whole blocks, so a row range of a weight (an MoE expert) is a contiguous, word-aligned
byte range: `CudaWeight.Slice` is a view.

## 5. Uploads

`LoadWeight` accepts the native compute formats only (others are converted at load time) and
streams the tensor through `StagedUploader`: rows are converted into one of two page-locked staging
buffers of 32 MiB (or one row, if larger) while the previous chunk is in flight, so reading a
memory-mapped file (and faulting its pages) overlaps the DMA. Staging is released once every
resident weight is uploaded (`ReleaseStaging`). A failed upload releases the device buffer.

## 6. Weight streaming (`Memory/WeightStreaming.fs`)

For layers placed as `Streamed`, each layer's tensors are packed (256-byte aligned) into one
page-locked host buffer, and the device holds two slots (one when a single layer streams). Before a
layer runs, its slot is loaded on a dedicated copy stream; while layer `i` computes, layer `i + 1`
is copied into the other slot (double buffering), so PCIe transfers overlap kernels. Construction
releases everything already allocated if pinned or device memory runs out; disposal waits for both
streams before freeing.

## 7. Checks

Every operation validates buffer lengths and positions on the host before launching (matvec input
and output sizes, KV positions against capacity, score buffer size, RoPE and SwiGLU operand sizes);
`Upload` and `Download` require exact lengths. Dispose is idempotent and frees the uploader, the
placeholder buffer and the accelerator even if synchronization fails.
