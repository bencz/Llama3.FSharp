namespace Llama3.Backend.Cuda

open System
open System.Runtime.InteropServices
open ILGPU
open ILGPU.Runtime
open ILGPU.Runtime.Cuda
open Llama3.Core
open Llama3.Simd

/// Static description of a CUDA device.
type CudaDeviceInfo =
    { Index: int
      /// The driver's ordinal of the device.
      Ordinal: int
      Name: string
      TotalMemory: int64
      Architecture: string
      Multiprocessors: int
      /// What the driver rounds a device allocation up to (CudaDriver.allocationGranularity, or
      /// measured on the device when the driver cannot say: GranularityMeasured).
      AllocationGranularity: int64
      GranularityMeasured: bool
      /// Whether the device has dp4a (compute capability 6.1 and later): the integer products
      /// with int8 activations run only there.
      Dp4a: bool }

/// A kernel loaded on the accelerator and its typed launcher: the kernel itself answers what the
/// driver computes from its registers and shared memory (CudaBackend's waveGroups).
[<Sealed>]
type internal KernelLaunch<'Launcher when 'Launcher :> Delegate>(kernel: Kernel) =
    /// Loads the kernel function behind <paramref name="source"/> (a delegate built straight from it).
    new(accelerator: Accelerator, source: Delegate) = KernelLaunch<'Launcher>(accelerator.LoadKernel(source.Method))
    member _.Kernel = kernel
    member val Invoke: 'Launcher = kernel.CreateLauncherDelegate<'Launcher>()

/// Kernel launchers, compiled on first use. Delegates are built straight from the kernel
/// functions (F# 11 direct delegate construction): the compiler checks every signature and the
/// delegate targets the static method itself, which is what ILGPU compiles.
type internal KernelSet(accelerator: Accelerator) =
    member val MatVecF32: Lazy<Action<AcceleratorStream, KernelConfig, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, int, int, int, int>> =
        lazy (accelerator.LoadKernel(
            Action<ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, int, int, int, int>(MatVecKernels.matVecF32)))
    member val MatVecWordsShared: Lazy<KernelLaunch<Action<AcceleratorStream, KernelConfig, ArrayView<float32>, ArrayView<float32>, ArrayView<uint32>, int, int, int, int, int>>> =
        lazy (KernelLaunch(accelerator,
            Action<ArrayView<float32>, ArrayView<float32>, ArrayView<uint32>, int, int, int, int, int>(MatVecKernels.matVecWordsShared)))
    member val MatVecGroupsShared: Lazy<KernelLaunch<Action<AcceleratorStream, KernelConfig, ArrayView<float32>, ArrayView<float32>, ArrayView<uint32>, ArrayView<uint32>, int, int, int, int, int>>> =
        lazy (KernelLaunch(accelerator,
            Action<ArrayView<float32>, ArrayView<float32>, ArrayView<uint32>, ArrayView<uint32>, int, int, int, int, int>(GroupKernels.matVecShared)))
    member val MatVecGroupsGlobal: Lazy<KernelLaunch<Action<AcceleratorStream, KernelConfig, ArrayView<float32>, ArrayView<float32>, ArrayView<uint32>, ArrayView<uint32>, int, int, int, int, int>>> =
        lazy (KernelLaunch(accelerator,
            Action<ArrayView<float32>, ArrayView<float32>, ArrayView<uint32>, ArrayView<uint32>, int, int, int, int, int>(GroupKernels.matVecGlobal)))
    member val MatVecWordsGlobal: Lazy<KernelLaunch<Action<AcceleratorStream, KernelConfig, ArrayView<float32>, ArrayView<float32>, ArrayView<uint32>, int, int, int, int, int>>> =
        lazy (KernelLaunch(accelerator,
            Action<ArrayView<float32>, ArrayView<float32>, ArrayView<uint32>, int, int, int, int, int>(MatVecKernels.matVecWordsGlobal)))
    member val QuantizeRows: Lazy<Action<AcceleratorStream, KernelConfig, ArrayView<int>, ArrayView<float32>, int, int, float32, float32>> =
        lazy (accelerator.LoadKernel(
            Action<ArrayView<int>, ArrayView<float32>, int, int, float32, float32>(QuantizedKernels.quantizeRows)))
    member val MatVecQ8_0Shared: Lazy<KernelLaunch<Action<AcceleratorStream, KernelConfig, ArrayView<float32>, ArrayView<int>, int64, ArrayView<float32>, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>>> =
        lazy (KernelLaunch(accelerator,
            Action<ArrayView<float32>, ArrayView<int>, int64, ArrayView<float32>, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>(QuantizedKernels.matVecQ8_0Shared)))
    member val MatVecQ8_0Global: Lazy<KernelLaunch<Action<AcceleratorStream, KernelConfig, ArrayView<float32>, ArrayView<int>, int64, ArrayView<float32>, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>>> =
        lazy (KernelLaunch(accelerator,
            Action<ArrayView<float32>, ArrayView<int>, int64, ArrayView<float32>, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>(QuantizedKernels.matVecQ8_0Global)))
    member val MatVecQ4_KShared: Lazy<KernelLaunch<Action<AcceleratorStream, KernelConfig, ArrayView<float32>, ArrayView<int>, int64, ArrayView<float32>, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>>> =
        lazy (KernelLaunch(accelerator,
            Action<ArrayView<float32>, ArrayView<int>, int64, ArrayView<float32>, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>(QuantizedKernels.matVecQ4_KShared)))
    member val MatVecQ4_KGlobal: Lazy<KernelLaunch<Action<AcceleratorStream, KernelConfig, ArrayView<float32>, ArrayView<int>, int64, ArrayView<float32>, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>>> =
        lazy (KernelLaunch(accelerator,
            Action<ArrayView<float32>, ArrayView<int>, int64, ArrayView<float32>, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>(QuantizedKernels.matVecQ4_KGlobal)))
    member val MatVecQ8_0Shared1: Lazy<KernelLaunch<Action<AcceleratorStream, KernelConfig, ArrayView<float32>, ArrayView<int>, int64, ArrayView<float32>, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>>> =
        lazy (KernelLaunch(accelerator,
            Action<ArrayView<float32>, ArrayView<int>, int64, ArrayView<float32>, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>(QuantizedKernels.matVecQ8_0Shared1)))
    member val MatVecQ8_0Global1: Lazy<KernelLaunch<Action<AcceleratorStream, KernelConfig, ArrayView<float32>, ArrayView<int>, int64, ArrayView<float32>, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>>> =
        lazy (KernelLaunch(accelerator,
            Action<ArrayView<float32>, ArrayView<int>, int64, ArrayView<float32>, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>(QuantizedKernels.matVecQ8_0Global1)))
    member val MatVecQ4_KShared1: Lazy<KernelLaunch<Action<AcceleratorStream, KernelConfig, ArrayView<float32>, ArrayView<int>, int64, ArrayView<float32>, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>>> =
        lazy (KernelLaunch(accelerator,
            Action<ArrayView<float32>, ArrayView<int>, int64, ArrayView<float32>, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>(QuantizedKernels.matVecQ4_KShared1)))
    member val MatVecQ4_KGlobal1: Lazy<KernelLaunch<Action<AcceleratorStream, KernelConfig, ArrayView<float32>, ArrayView<int>, int64, ArrayView<float32>, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>>> =
        lazy (KernelLaunch(accelerator,
            Action<ArrayView<float32>, ArrayView<int>, int64, ArrayView<float32>, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>(QuantizedKernels.matVecQ4_KGlobal1)))
    member val MatVecQ6_KShared: Lazy<KernelLaunch<Action<AcceleratorStream, KernelConfig, ArrayView<float32>, ArrayView<int>, int64, ArrayView<float32>, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>>> =
        lazy (KernelLaunch(accelerator,
            Action<ArrayView<float32>, ArrayView<int>, int64, ArrayView<float32>, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>(QuantizedKernels.matVecQ6_KShared)))
    member val MatVecQ6_KGlobal: Lazy<KernelLaunch<Action<AcceleratorStream, KernelConfig, ArrayView<float32>, ArrayView<int>, int64, ArrayView<float32>, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>>> =
        lazy (KernelLaunch(accelerator,
            Action<ArrayView<float32>, ArrayView<int>, int64, ArrayView<float32>, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>(QuantizedKernels.matVecQ6_KGlobal)))
    member val MatVecQ6_KShared1: Lazy<KernelLaunch<Action<AcceleratorStream, KernelConfig, ArrayView<float32>, ArrayView<int>, int64, ArrayView<float32>, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>>> =
        lazy (KernelLaunch(accelerator,
            Action<ArrayView<float32>, ArrayView<int>, int64, ArrayView<float32>, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>(QuantizedKernels.matVecQ6_KShared1)))
    member val MatVecQ6_KGlobal1: Lazy<KernelLaunch<Action<AcceleratorStream, KernelConfig, ArrayView<float32>, ArrayView<int>, int64, ArrayView<float32>, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>>> =
        lazy (KernelLaunch(accelerator,
            Action<ArrayView<float32>, ArrayView<int>, int64, ArrayView<float32>, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>(QuantizedKernels.matVecQ6_KGlobal1)))
    member val MatVecQ8_0FloatShared: Lazy<KernelLaunch<Action<AcceleratorStream, KernelConfig, ArrayView<float32>, ArrayView<float32>, int64, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>>> =
        lazy (KernelLaunch(accelerator,
            Action<ArrayView<float32>, ArrayView<float32>, int64, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>(QuantizedKernels.matVecQ8_0FloatShared)))
    member val MatVecQ8_0FloatGlobal: Lazy<KernelLaunch<Action<AcceleratorStream, KernelConfig, ArrayView<float32>, ArrayView<float32>, int64, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>>> =
        lazy (KernelLaunch(accelerator,
            Action<ArrayView<float32>, ArrayView<float32>, int64, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>(QuantizedKernels.matVecQ8_0FloatGlobal)))
    member val MatVecQ4_KFloatShared: Lazy<KernelLaunch<Action<AcceleratorStream, KernelConfig, ArrayView<float32>, ArrayView<float32>, int64, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>>> =
        lazy (KernelLaunch(accelerator,
            Action<ArrayView<float32>, ArrayView<float32>, int64, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>(QuantizedKernels.matVecQ4_KFloatShared)))
    member val MatVecQ4_KFloatGlobal: Lazy<KernelLaunch<Action<AcceleratorStream, KernelConfig, ArrayView<float32>, ArrayView<float32>, int64, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>>> =
        lazy (KernelLaunch(accelerator,
            Action<ArrayView<float32>, ArrayView<float32>, int64, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>(QuantizedKernels.matVecQ4_KFloatGlobal)))
    member val MatVecQ6_KFloatShared: Lazy<KernelLaunch<Action<AcceleratorStream, KernelConfig, ArrayView<float32>, ArrayView<float32>, int64, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>>> =
        lazy (KernelLaunch(accelerator,
            Action<ArrayView<float32>, ArrayView<float32>, int64, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>(QuantizedKernels.matVecQ6_KFloatShared)))
    member val MatVecQ6_KFloatGlobal: Lazy<KernelLaunch<Action<AcceleratorStream, KernelConfig, ArrayView<float32>, ArrayView<float32>, int64, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>>> =
        lazy (KernelLaunch(accelerator,
            Action<ArrayView<float32>, ArrayView<float32>, int64, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>(QuantizedKernels.matVecQ6_KFloatGlobal)))
    member val MatVecQ8_0FloatShared1: Lazy<KernelLaunch<Action<AcceleratorStream, KernelConfig, ArrayView<float32>, ArrayView<float32>, int64, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>>> =
        lazy (KernelLaunch(accelerator,
            Action<ArrayView<float32>, ArrayView<float32>, int64, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>(QuantizedKernels.matVecQ8_0FloatShared1)))
    member val MatVecQ8_0FloatGlobal1: Lazy<KernelLaunch<Action<AcceleratorStream, KernelConfig, ArrayView<float32>, ArrayView<float32>, int64, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>>> =
        lazy (KernelLaunch(accelerator,
            Action<ArrayView<float32>, ArrayView<float32>, int64, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>(QuantizedKernels.matVecQ8_0FloatGlobal1)))
    member val MatVecQ4_KFloatShared1: Lazy<KernelLaunch<Action<AcceleratorStream, KernelConfig, ArrayView<float32>, ArrayView<float32>, int64, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>>> =
        lazy (KernelLaunch(accelerator,
            Action<ArrayView<float32>, ArrayView<float32>, int64, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>(QuantizedKernels.matVecQ4_KFloatShared1)))
    member val MatVecQ4_KFloatGlobal1: Lazy<KernelLaunch<Action<AcceleratorStream, KernelConfig, ArrayView<float32>, ArrayView<float32>, int64, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>>> =
        lazy (KernelLaunch(accelerator,
            Action<ArrayView<float32>, ArrayView<float32>, int64, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>(QuantizedKernels.matVecQ4_KFloatGlobal1)))
    member val MatVecQ6_KFloatShared1: Lazy<KernelLaunch<Action<AcceleratorStream, KernelConfig, ArrayView<float32>, ArrayView<float32>, int64, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>>> =
        lazy (KernelLaunch(accelerator,
            Action<ArrayView<float32>, ArrayView<float32>, int64, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>(QuantizedKernels.matVecQ6_KFloatShared1)))
    member val MatVecQ6_KFloatGlobal1: Lazy<KernelLaunch<Action<AcceleratorStream, KernelConfig, ArrayView<float32>, ArrayView<float32>, int64, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>>> =
        lazy (KernelLaunch(accelerator,
            Action<ArrayView<float32>, ArrayView<float32>, int64, int, ArrayView<int>, ArrayView<Quad>, int, int, int, int, int>(QuantizedKernels.matVecQ6_KFloatGlobal1)))
    member val RmsNorm: Lazy<Action<AcceleratorStream, KernelConfig, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, int, float32, int, int>> =
        lazy (accelerator.LoadKernel(
            Action<ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, int, float32, int, int>(AttentionKernels.rmsNorm)))
    member val HeadRmsNorm: Lazy<Action<AcceleratorStream, KernelConfig, ArrayView<float32>, ArrayView<float32>, int, float32, int>> =
        lazy (accelerator.LoadKernel(
            Action<ArrayView<float32>, ArrayView<float32>, int, float32, int>(AttentionKernels.headRmsNorm)))
    /// The attention kernels by AttentionKernels.variant.
    member val Attention: Lazy<Action<AcceleratorStream, KernelConfig, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, ArrayView<int>, ArrayView<int>, ArrayView<int>, AttentionArgs>>[] =
        [| lazy (accelerator.LoadKernel(Action<ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, ArrayView<int>, ArrayView<int>, ArrayView<int>, AttentionArgs>(AttentionKernels.attention64)))
           lazy (accelerator.LoadKernel(Action<ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, ArrayView<int>, ArrayView<int>, ArrayView<int>, AttentionArgs>(AttentionKernels.attention128)))
           lazy (accelerator.LoadKernel(Action<ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, ArrayView<int>, ArrayView<int>, ArrayView<int>, AttentionArgs>(AttentionKernels.attention256))) |]
    member val Rope: Lazy<Action<AcceleratorStream, Index2D, ArrayView<float32>, ArrayView<float32>, ArrayView<int>, ArrayView<float>, RopeArgs>> =
        lazy (accelerator.LoadAutoGroupedKernel(
            Action<Index2D, ArrayView<float32>, ArrayView<float32>, ArrayView<int>, ArrayView<float>, RopeArgs>(ElementwiseKernels.rope)))
    member val SwiGlu: Lazy<Action<AcceleratorStream, Index1D, ArrayView<float32>, ArrayView<float32>>> =
        lazy (accelerator.LoadAutoGroupedKernel(
            Action<Index1D, ArrayView<float32>, ArrayView<float32>>(ElementwiseKernels.swiGlu)))
    member val Add: Lazy<Action<AcceleratorStream, Index1D, ArrayView<float32>, ArrayView<float32>>> =
        lazy (accelerator.LoadAutoGroupedKernel(
            Action<Index1D, ArrayView<float32>, ArrayView<float32>>(ElementwiseKernels.add)))
    member val AddBias: Lazy<Action<AcceleratorStream, Index1D, ArrayView<float32>, ArrayView<float32>, int>> =
        lazy (accelerator.LoadAutoGroupedKernel(
            Action<Index1D, ArrayView<float32>, ArrayView<float32>, int>(ElementwiseKernels.addBias)))
    member val GatherRows: Lazy<Action<AcceleratorStream, Index2D, ArrayView<float32>, ArrayView<float32>, ArrayView<int>, int, int>> =
        lazy (accelerator.LoadAutoGroupedKernel(
            Action<Index2D, ArrayView<float32>, ArrayView<float32>, ArrayView<int>, int, int>(ElementwiseKernels.gatherRows)))
    member val ScatterRows: Lazy<Action<AcceleratorStream, Index2D, ArrayView<float32>, ArrayView<float32>, ArrayView<int>, int, int>> =
        lazy (accelerator.LoadAutoGroupedKernel(
            Action<Index2D, ArrayView<float32>, ArrayView<float32>, ArrayView<int>, int, int>(ElementwiseKernels.scatterRows)))
    member val AddWeightedRows: Lazy<Action<AcceleratorStream, Index2D, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, int, int, int, int>> =
        lazy (accelerator.LoadAutoGroupedKernel(
            Action<Index2D, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, int, int, int, int>(ElementwiseKernels.addWeightedRows)))
    member val WriteKv: Lazy<Action<AcceleratorStream, Index2D, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, ArrayView<int>, int, int, PoolArgs>> =
        lazy (accelerator.LoadAutoGroupedKernel(
            Action<Index2D, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, ArrayView<int>, int, int, PoolArgs>(ElementwiseKernels.writeKv)))
    member val SummarizeKeys: Lazy<Action<AcceleratorStream, Index2D, ArrayView<float32>, ArrayView<float32>, ArrayView<int>, ArrayView<int>, PoolArgs>> =
        lazy (accelerator.LoadAutoGroupedKernel(
            Action<Index2D, ArrayView<float32>, ArrayView<float32>, ArrayView<int>, ArrayView<int>, PoolArgs>(ElementwiseKernels.summarizeKeys)))

/// The small host -> device copies of a step (token rows, indices, routing weights) through a
/// page-locked ring: the host data is copied into the ring at once, so the caller may reuse its
/// array as soon as the call returns, and the device copy is queued on the stream without waiting
/// for the work ahead of it. A region of the ring is used again only after the stream was
/// synchronized (a step that samples ends with one: the logits download), so a queued copy never
/// reads bytes overwritten by a later one. When the ring is full the stream is synchronized first
/// and the ring grows (up to MaxBytes), so the uploads of a step soon fit without waiting; a copy
/// larger than MaxBytes is a synchronous copy of its own.
[<Sealed>]
type internal UploadRing(accelerator: Accelerator, stream: AcceleratorStream, initialBytes: int64) =
    /// Copies start on 16-byte boundaries (the DMA engine's alignment).
    [<Literal>]
    let Alignment = 16L
    let mutable ring = accelerator.AllocatePageLocked1D<byte>(initialBytes)
    let mutable used = 0L

    /// The most the ring grows to (default 256 MiB: far above the uploads of a step, token rows and
    /// indices); a larger upload is a synchronous copy of its own.
    member val MaxBytes = 256L * 1024L * 1024L with get, set

    /// The stream was synchronized: every queued copy has read its bytes.
    member _.Drained() = used <- 0L

    /// Queues the copy of <paramref name="source"/> into <paramref name="target"/> (as many
    /// elements).
    member this.Copy<'T when 'T: unmanaged and 'T: struct and 'T: (new: unit -> 'T) and 'T :> ValueType>(source: ReadOnlySpan<'T>, target: ArrayView<'T>) =
        let bytes = int64 source.Length * int64 (Runtime.CompilerServices.Unsafe.SizeOf<'T>())
        if bytes > this.MaxBytes then
            // Too large for the ring (a weight-sized upload): copied and waited for directly.
            let direct = source
            target.SubView(0L, int64 source.Length).CopyFromCPU(stream, &direct)
            used <- 0L
        elif bytes > 0L then
            if used + bytes > ring.Length then
                stream.Synchronize()
                used <- 0L
                // Filled between two synchronizations: the step's uploads outgrow it.
                if ring.Length < this.MaxBytes then
                    let size: int64 = min this.MaxBytes (max bytes (2L * ring.Length))
                    let grown = accelerator.AllocatePageLocked1D<byte>(size)
                    ring.Dispose()
                    ring <- grown
            Runtime.InteropServices.MemoryMarshal.AsBytes(source).CopyTo(ring.Span.Slice(int used, int bytes))
            let staged = ring.ArrayView.SubView(used, bytes).Cast<'T>()
            target.SubView(0L, int64 source.Length).CopyFrom(stream, &staged)
            used <- (used + bytes + Alignment - 1L) &&& ~~~(Alignment - 1L)

    interface IDisposable with
        member _.Dispose() = ring.Dispose()

/// Host -> device weight upload through two page-locked staging buffers. The host side may be a
/// memory-mapped file of any size: rows are converted to the device layout chunk by chunk, and
/// converting chunk i+1 (which also faults its pages in from disk) overlaps the DMA of chunk i.
[<Sealed>]
type internal StagedUploader(accelerator: Accelerator, stream: AcceleratorStream) =
    /// Transfer granularity. Large enough to amortise a DMA launch, small enough to keep the
    /// pinned footprint modest; a single row larger than this gets a staging buffer of its own size.
    [<Literal>]
    let ChunkBytes = 32L * 1024L * 1024L
    let mutable staging = Array.empty<PageLockedArray1D<byte>>

    let ensure (bytes: int64) =
        if staging.Length = 0 || staging.[0].Length < bytes then
            for b in staging do b.Dispose()
            staging <- Array.empty
            let first = accelerator.AllocatePageLocked1D<byte>(bytes)
            try staging <- [| first; accelerator.AllocatePageLocked1D<byte>(bytes) |]
            with _ ->
                first.Dispose()
                reraise ()

    member _.Upload(t: HostTensor, target: ArrayView<byte>) =
        let rowBytes = GpuLayout.deviceRowBytes t
        if target.Length < rowBytes * int64 t.Rows then
            invalidArg (nameof target) $"Device buffer too small for '%s{t.Name}'"
        let rowsPerChunk = int (max 1L (min (int64 t.Rows) (ChunkBytes / rowBytes)))
        ensure (rowBytes * int64 rowsPerChunk)
        let mutable row = 0
        let mutable slot = 0
        while row < t.Rows do
            let count = min rowsPerChunk (t.Rows - row)
            let bytes = rowBytes * int64 count
            let buffer = staging.[slot]
            // The copy that last used this slot was awaited before the previous chunk was queued.
            GpuLayout.writeRows t row count (buffer.Span.Slice(0, int bytes))
            stream.Synchronize() // at most one DMA in flight: the other slot is free again
            let source = buffer.ArrayView.SubView(0L, bytes)
            target.SubView(rowBytes * int64 row, bytes).CopyFrom(stream, &source)
            row <- row + count
            slot <- 1 - slot
        stream.Synchronize()

    /// Staging memory is only needed while loading; release it once the model is resident.
    member _.Release() =
        for b in staging do b.Dispose()
        staging <- Array.empty

    interface IDisposable with
        member this.Dispose() = this.Release()

/// A span of a CUDA backend's stream captured into a graph (IRecording): replays launch the
/// graph's executable instance on the stream it was captured from (launch), and Dispose destroys
/// it once (destroy).
[<Sealed>]
type internal CudaRecording(exec: nativeint, generation: int, launch: nativeint -> unit, destroy: nativeint -> unit) =
    let mutable alive = true
    interface IRecording with
        member _.Generation = generation
        member _.Replay() =
            if not alive then raise (ObjectDisposedException(nameof CudaRecording))
            launch exec
        member _.Dispose() =
            if alive then
                alive <- false
                destroy exec

/// IComputeBackend over one CUDA device. Every operation is enqueued on the backend's own
/// non-blocking stream; downloads, block reads and writes, weight uploads, Synchronize and the
/// growth of the quantized activation buffer are the only points where the host waits.
/// Kernels compile on first use, and the shared-memory limit and grid size come from the device.
/// The backend owns the accelerator: it is released if construction fails, and on Dispose.
[<Sealed>]
type CudaBackend(accelerator: CudaAccelerator, info: CudaDeviceInfo, int8Requested: OutlierPolicy voption) =
    let kernels = KernelSet(accelerator)

    /// CUDA contexts are per thread: with several accelerators (multi-GPU, or several contexts on
    /// one GPU) the right one must be current before any driver call. Cheap when already bound.
    let bind () =
        if not (obj.ReferenceEquals(Accelerator.Current, accelerator)) then accelerator.Bind()
    /// The backend's own stream, non-blocking: nothing else in the context orders it implicitly, as
    /// the legacy default stream would.
    let stream =
        try
            bind ()
            accelerator.CreateStream(StreamFlags.CU_STREAM_NON_BLOCKING)
        with _ ->
            accelerator.Dispose()
            reraise ()
    /// RoPE frequency tables on the device, keyed by the host array's identity (one per model,
    /// never mutated: RopeSpec.Frequencies), uploaded by the first rotation that uses them.
    let ropeTables = Collections.Generic.Dictionary<float[], MemoryBuffer1D<float, Stride1D.Dense>>(HashIdentity.Reference)
    let uploader = new StagedUploader(accelerator, stream)
    let ring =
        try new UploadRing(accelerator, stream, 1L <<< 20)
        with _ ->
            stream.Dispose()
            accelerator.Dispose()
            reraise ()
    /// Device bytes this backend has allocated, each allocation rounded up to the device's
    /// granularity (what the planner counts): what it handed out (buffers, weights, pools, slots)
    /// counts until the backend is disposed, its own buffers (the int8 rows) while they live.
    let mutable allocated = 0L
    /// Whether the stream is being captured (IRecorder): operations are recorded, not executed.
    let mutable recording = false
    /// Raised whenever memory a recorded kernel may read is replaced (IRecorder.Generation).
    let mutable generation = 0
    /// Refuses, while recording, an operation that needs the host, before it does anything.
    let interruptIfRecording (what: string) =
        if recording then raise (RecordingInterruptedException $"%s{what} needs the host while the stream is recorded")
    /// Adds an allocation that succeeded (the backend's calls run on one thread at a time).
    let counted (bytes: int64) =
        allocated <- allocated + Numerics.alignUp (max 1L bytes) info.AllocationGranularity
    /// Waits for everything queued on the stream; the upload ring's regions are free again.
    let synchronize () =
        interruptIfRecording "A wait for the stream"
        stream.Synchronize()
        ring.Drained()
    /// The IQ tables (GpuLayout.gridWords), uploaded by the first group-format product, whether
    /// its weight was loaded or streamed into a slot.
    let mutable grids: MemoryBuffer1D<uint32, Stride1D.Dense> option = None

    let gridTable () =
        match grids with
        | Some table -> table.View
        | None ->
            interruptIfRecording "The IQ tables' upload"
            let table = accelerator.Allocate1D<uint32>(int64 GroupKernels.GridWords)
            counted (4L * int64 GroupKernels.GridWords)
            try
                table.View.CopyFromCPU(stream, GpuLayout.gridWords ())
                // The source array is a temporary: the copy completes before it can be collected.
                synchronize ()
            with _ ->
                table.Dispose()
                reraise ()
            grids <- Some table
            table.View
    let mutable disposed = false
    /// Longest row (floats) whose activations fit in a group's shared memory.
    let sharedColumns = max 0 (accelerator.MaxSharedMemoryPerGroup / sizeof<float32>)

    /// Validation failure (checks are written inline, so a passing check allocates nothing).
    static let fail (message: string) : unit = raise (ArgumentException message)

    static let buffer (b: IBuffer) =
        match b with
        | :? CudaBuffer as c -> c
        | other -> invalidArg (nameof b) $"Expected a CUDA buffer, got %s{other.GetType().Name}"

    static let view (b: IBuffer) : ArrayView<float32> = (buffer b).View

    static let indices (b: IIndexBuffer) : ArrayView<int> =
        match b with
        | :? CudaIndexBuffer as c -> c.View
        | other -> invalidArg (nameof b) $"Expected a CUDA index buffer, got %s{other.GetType().Name}"

    static let weight (w: IWeight) =
        match w with
        | :? CudaWeight as c -> c
        | other -> invalidArg (nameof w) $"Expected a CUDA weight, got %s{other.GetType().Name}"

    static let kvPool (p: IKvPool) =
        match p with
        | :? CudaKvPool as k -> k
        | other -> invalidArg (nameof p) $"Expected a CUDA KV pool, got %s{other.GetType().Name}"

    /// rows x columns as a launch size (buffers never exceed int elements, see Allocate).
    static let elements (rows: int) (columns: int) = int (int64 rows * int64 columns)

    /// An F32 weight covering at least <paramref name="length"/> values.
    static let requireVector (w: IWeight) (length: int) (what: string) =
        if w.Type <> GgmlType.F32 || int64 w.Rows * int64 w.Columns < int64 length then
            fail $"%s{what}: '%s{w.Name}' must be F32 with at least %d{length} values"

    /// The most groups of MatVecGroupSize threads the device can keep resident at once: its
    /// multiprocessors times the groups each holds by thread count alone (what no kernel exceeds).
    let strideGroups =
        max 1 (info.Multiprocessors * max 1 (accelerator.MaxNumThreadsPerMultiprocessor / MatVecKernels.MatVecGroupSize))

    /// Groups resident at once over the device running a kernel with this dynamic shared memory
    /// (bytes): the driver's occupancy from the kernel's registers and shared memory, times the
    /// multiprocessors; cached by kernel and size (a product's launch asks again for every call).
    let resident = Collections.Generic.Dictionary<struct (Kernel * int), int>()
    let waveGroups (kernel: Kernel) (sharedBytes: int) =
        let key = struct (kernel, sharedBytes)
        match resident.TryGetValue key with
        | true, groups -> groups
        | _ ->
            let perUnit = accelerator.EstimateMaxActiveGroupsPerMultiprocessor(kernel, MatVecKernels.MatVecGroupSize, sharedBytes)
            let groups = max 1 info.Multiprocessors * max 1 perUnit
            resident.[key] <- groups
            groups

    /// Groups of a grid-stride product over units of work (weight rows or pairs, MatVecRowsPerGroup
    /// per group): the device's resident wave of the kernel, fewer when the units do not fill it.
    let productGroups (kernel: Kernel) (sharedBytes: int) (units: int) =
        min (Numerics.divUp units MatVecKernels.MatVecRowsPerGroup) (waveGroups kernel sharedBytes)

    /// The rows of a step go to grid Y, which the device bounds.
    let maxGridRows = accelerator.MaxGridSize.Y

    let gridRows (rows: int) (what: string) =
        if rows > maxGridRows then fail $"%s{what}: %d{rows} rows exceed this device's %d{maxGridRows} grid rows per launch"

    /// Word-format product (F16, BF16, Q8_0, K-quants with rows beyond shared memory).
    let matMulWords (o: ArrayView<float32>) (xv: ArrayView<float32>) (cw: CudaWeight) (outRows: int) (cols: int) (rows: int) (xs: int) (os: int) (format: int) =
        if cols <= sharedColumns then
            let k = kernels.MatVecWordsShared.Value
            let config = KernelConfig(Index2D(productGroups k.Kernel (4 * cols) outRows, rows), Index2D(MatVecKernels.MatVecGroupSize, 1), SharedMemoryConfig.RequestDynamic<float32>(cols))
            k.Invoke.Invoke(stream, config, o, xv, cw.Words, outRows, cols, format, xs, os)
        else
            let k = kernels.MatVecWordsGlobal.Value
            let config = KernelConfig(Index2D(productGroups k.Kernel 0 outRows, rows), Index2D(MatVecKernels.MatVecGroupSize, 1))
            k.Invoke.Invoke(stream, config, o, xv, cw.Words, outRows, cols, format, xs, os)

    /// Group-format product (GroupKernels): format is the GroupFormat's code.
    let matMulGroups (o: ArrayView<float32>) (xv: ArrayView<float32>) (cw: CudaWeight) (outRows: int) (cols: int) (rows: int) (xs: int) (os: int) (format: GroupFormat) =
        let table = gridTable ()
        if cols <= sharedColumns then
            let k = kernels.MatVecGroupsShared.Value
            let config = KernelConfig(Index2D(productGroups k.Kernel (4 * cols) outRows, rows), Index2D(MatVecKernels.MatVecGroupSize, 1), SharedMemoryConfig.RequestDynamic<float32>(cols))
            k.Invoke.Invoke(stream, config, o, xv, cw.Words, table, outRows, cols, int format, xs, os)
        else
            let k = kernels.MatVecGroupsGlobal.Value
            let config = KernelConfig(Index2D(productGroups k.Kernel 0 outRows, rows), Index2D(MatVecKernels.MatVecGroupSize, 1))
            k.Invoke.Invoke(stream, config, o, xv, cw.Words, table, outRows, cols, int format, xs, os)

    /// Int8 activations for the integer products, with this outlier policy (ValueNone: the exact
    /// float path): the requested policy on a device with dp4a, fixed for the backend's life.
    let int8Activations =
        let a = accelerator.Architecture
        if CudaBackend.HasDp4a(a.Major, a.Minor) then int8Requested else ValueNone
    /// Quantized activation rows (QuantizedKernels' packed layout) in quantizedCapacity words, grown
    /// to the largest product (the stream is synchronized first: queued products may read the old
    /// buffer).
    let mutable quantized: MemoryBuffer1D<int, Stride1D.Dense> voption = ValueNone
    let mutable quantizedCapacity = 0L
    /// What the quantized rows hold within a MatMulBatch (input, rows, columns): products of one
    /// batch that read the same rows quantize them once. Compared field by field (generic
    /// equality on a tuple would box it on every product).
    let mutable quantizedInput: obj = null
    let mutable quantizedRows = 0
    let mutable quantizedCols = 0
    let forgetQuantized () = quantizedInput <- null

    let releaseQuantized () =
        match quantized with
        | ValueSome q ->
            // Recorded products read the buffer this replaces.
            generation <- generation + 1
            allocated <- allocated - Numerics.alignUp (max 1L q.LengthInBytes) info.AllocationGranularity
            q.Dispose()
            quantized <- ValueNone
            quantizedCapacity <- 0L
        | ValueNone -> ()

    /// The quantized rows' buffer, grown to hold rows x cols activations.
    let quantizedFor (rows: int) (cols: int) =
        let needed = int64 rows * int64 (QuantizedKernels.rowWords cols)
        if needed > quantizedCapacity then
            synchronize ()
            releaseQuantized ()
            // What the request needs, extended to every word the allocation's rounding holds
            // anyway: never beyond the rounded size of the largest request, which is what the
            // planner counts.
            let words = Numerics.alignUp (4L * needed) info.AllocationGranularity / 4L
            quantized <- ValueSome(accelerator.Allocate1D<int>(words))
            counted (4L * words)
            quantizedCapacity <- words
        quantized.Value

    /// Records that rows [0, rows) of x, cols wide, are quantized.
    let quantizedAs (x: IBuffer) (rows: int) (cols: int) =
        quantizedInput <- x
        quantizedRows <- rows
        quantizedCols <- cols

    /// Quantizes the first <paramref name="cols"/> columns of rows [0, rows) of x.
    let quantize (x: IBuffer) (rows: int) (cols: int) (policy: OutlierPolicy) =
        if not (obj.ReferenceEquals(quantizedInput, x) && quantizedRows = rows && quantizedCols = cols) then
            let q = quantizedFor rows cols
            // Blocks spread over the device: a few rows (decoding) take groups per row up to the
            // grid-stride count, a step of many rows one group each.
            let perGroup = QuantizedKernels.QuantizeGroupSize / 32
            let spread = max 1 (min (Numerics.divUp (cols / 32) perGroup) (strideGroups / rows))
            let config = KernelConfig(Index2D(spread, rows), Index2D(QuantizedKernels.QuantizeGroupSize, 1))
            kernels.QuantizeRows.Value.Invoke(stream, config, q.View.AsContiguous(), view x, cols, x.Columns, policy.Ratio, policy.Dominance)
            quantizedAs x rows cols

    /// Refuses a tensor this backend cannot hold.
    let checkLoadable (t: HostTensor) =
        match t.Type with
        | GgmlType.F32 | GgmlType.F16 | GgmlType.BF16 | GgmlType.Q8_0 | GgmlType.Q4_K | GgmlType.Q6_K -> ()
        | other when (GgmlTypes.groupFormat other).IsSome -> ()
        | other -> raise (NotSupportedException $"CUDA cannot hold '%s{t.Name}' in %A{other}; convert it on load")
        if (t.Type = GgmlType.F16 || t.Type = GgmlType.BF16) && t.Columns % 2 <> 0 then
            raise (NotSupportedException $"'%s{t.Name}': half-precision rows need an even column count")

    /// output[t] = W x[t] for t below rows: Y of the grid is the activation row.
    let matMul (output: IBuffer) (x: IBuffer) (rows: int) (w: IWeight) =
        let cw = weight w
        let outRows = w.Rows
        let cols = w.Columns
        if x.Columns < cols then fail $"'%s{w.Name}' needs %d{cols} inputs, rows have %d{x.Columns}"
        if output.Columns < outRows then fail $"'%s{w.Name}' writes %d{outRows} outputs, rows have %d{output.Columns}"
        OperationChecks.bufferRows x rows "MatMul"
        OperationChecks.bufferRows output rows "MatMul"
        gridRows rows "MatMul"
        if rows > 0 && outRows > 0 then
            let o = view output
            let xv = view x
            let xs = x.Columns
            let os = output.Columns
            match w.Type with
            | GgmlType.F32 ->
                let config = KernelConfig(Index2D(Numerics.divUp outRows MatVecKernels.MatVecRowsPerGroup, rows), Index2D(MatVecKernels.MatVecGroupSize, 1))
                kernels.MatVecF32.Value.Invoke(stream, config, o, xv, cw.Singles, outRows, cols, xs, os)
            | GgmlType.F16 -> matMulWords o xv cw outRows cols rows xs os MatVecKernels.FormatF16
            | GgmlType.BF16 -> matMulWords o xv cw outRows cols rows xs os MatVecKernels.FormatBF16
            | GgmlType.Q8_0 | GgmlType.Q4_K | GgmlType.Q6_K when int8Activations.IsSome ->
                let policy = int8Activations.Value
                let group = Index2D(MatVecKernels.MatVecGroupSize, 1)
                quantize x rows cols policy
                let q = quantized.Value.View.AsContiguous()
                let qAddress = quantized.Value.NativePtr.ToInt64()
                let lists = QuantizedKernels.listWords cols
                // As many rows per pass as the device's shared memory per group stages (with the
                // pass's outlier lists), up to RowsPerPass; none: the rows are read from global
                // memory, RowsPerPass at a time, only the lists in shared memory.
                let staged = QuantizedKernels.stagedWords cols
                // A warp takes 32 / lanesPerRow weight rows.
                let rowUnits = Numerics.divUp outRows (32 / QuantizedKernels.lanesPerRow cols)
                let fit = if staged > 0 then (sharedColumns - lists) / staged else 0
                let passRows = min (min rows QuantizedKernels.RowsPerPass) fit
                if passRows >= 1 then
                    let kernel =
                        match w.Type, rows with
                        | GgmlType.Q4_K, 1 -> kernels.MatVecQ4_KShared1.Value
                        | GgmlType.Q4_K, _ -> kernels.MatVecQ4_KShared.Value
                        | GgmlType.Q6_K, 1 -> kernels.MatVecQ6_KShared1.Value
                        | GgmlType.Q6_K, _ -> kernels.MatVecQ6_KShared.Value
                        | _, 1 -> kernels.MatVecQ8_0Shared1.Value
                        | _ -> kernels.MatVecQ8_0Shared.Value
                    let shared = passRows * staged + lists
                    let groups = productGroups kernel.Kernel (4 * shared) rowUnits
                    let config = KernelConfig(Index2D(groups, Numerics.divUp rows passRows), group, SharedMemoryConfig.RequestDynamic<int>(shared))
                    kernel.Invoke.Invoke(stream, config, o, q, qAddress, xv, xs, cw.Words.Cast<int>(), cw.Bytes.Cast<Quad>(), outRows, cols, rows, passRows, os)
                else
                    if lists > sharedColumns then
                        fail $"'%s{w.Name}': the outlier lists of rows of %d{cols} columns exceed this device's shared memory per group"
                    let kernel =
                        match w.Type, rows with
                        | GgmlType.Q4_K, 1 -> kernels.MatVecQ4_KGlobal1.Value
                        | GgmlType.Q4_K, _ -> kernels.MatVecQ4_KGlobal.Value
                        | GgmlType.Q6_K, 1 -> kernels.MatVecQ6_KGlobal1.Value
                        | GgmlType.Q6_K, _ -> kernels.MatVecQ6_KGlobal.Value
                        | _, 1 -> kernels.MatVecQ8_0Global1.Value
                        | _ -> kernels.MatVecQ8_0Global.Value
                    let passRows = min rows QuantizedKernels.RowsPerPass
                    let groups = productGroups kernel.Kernel (4 * lists) rowUnits
                    let config = KernelConfig(Index2D(groups, Numerics.divUp rows passRows), group, SharedMemoryConfig.RequestDynamic<int>(lists))
                    kernel.Invoke.Invoke(stream, config, o, q, qAddress, xv, xs, cw.Words.Cast<int>(), cw.Bytes.Cast<Quad>(), outRows, cols, rows, passRows, os)
            | GgmlType.Q8_0 | GgmlType.Q4_K | GgmlType.Q6_K ->
                // Float activations against the same chunks (the exact path): as many rows per
                // pass as shared memory stages, read from global memory when not even one fits.
                let staged = QuantizedKernels.floatStagedWords cols
                let rowUnits = Numerics.divUp outRows (32 / QuantizedKernels.lanesPerRow cols)
                let xAddress = (buffer x).Address.ToInt64()
                let group = Index2D(MatVecKernels.MatVecGroupSize, 1)
                let passRows = min (min rows QuantizedKernels.RowsPerPass) (sharedColumns / staged)
                if passRows >= 1 then
                    let kernel =
                        match w.Type, rows with
                        | GgmlType.Q4_K, 1 -> kernels.MatVecQ4_KFloatShared1.Value
                        | GgmlType.Q4_K, _ -> kernels.MatVecQ4_KFloatShared.Value
                        | GgmlType.Q6_K, 1 -> kernels.MatVecQ6_KFloatShared1.Value
                        | GgmlType.Q6_K, _ -> kernels.MatVecQ6_KFloatShared.Value
                        | _, 1 -> kernels.MatVecQ8_0FloatShared1.Value
                        | _ -> kernels.MatVecQ8_0FloatShared.Value
                    let shared = passRows * staged
                    let groups = productGroups kernel.Kernel (4 * shared) rowUnits
                    let config = KernelConfig(Index2D(groups, Numerics.divUp rows passRows), group, SharedMemoryConfig.RequestDynamic<float32>(shared))
                    kernel.Invoke.Invoke(stream, config, o, xv, xAddress, xs, cw.Words.Cast<int>(), cw.Bytes.Cast<Quad>(), outRows, cols, rows, passRows, os)
                else
                    let kernel =
                        match w.Type, rows with
                        | GgmlType.Q4_K, 1 -> kernels.MatVecQ4_KFloatGlobal1.Value
                        | GgmlType.Q4_K, _ -> kernels.MatVecQ4_KFloatGlobal.Value
                        | GgmlType.Q6_K, 1 -> kernels.MatVecQ6_KFloatGlobal1.Value
                        | GgmlType.Q6_K, _ -> kernels.MatVecQ6_KFloatGlobal.Value
                        | _, 1 -> kernels.MatVecQ8_0FloatGlobal1.Value
                        | _ -> kernels.MatVecQ8_0FloatGlobal.Value
                    let passRows = min rows QuantizedKernels.RowsPerPass
                    let groups = productGroups kernel.Kernel 0 rowUnits
                    let config = KernelConfig(Index2D(groups, Numerics.divUp rows passRows), group)
                    kernel.Invoke.Invoke(stream, config, o, xv, xAddress, xs, cw.Words.Cast<int>(), cw.Bytes.Cast<Quad>(), outRows, cols, rows, passRows, os)
            | other ->
                match GgmlTypes.groupFormat other with
                | ValueSome f -> matMulGroups o xv cw outRows cols rows xs os f
                | ValueNone -> raise (NotSupportedException $"CUDA matmul does not support %A{other} ('%s{w.Name}')")

    /// Captures the stream into CUDA graphs (CudaDriver): while recording, operations that need
    /// the host raise RecordingInterruptedException before acting (interruptIfRecording).
    let recorder =
        { new IRecorder with
            member _.BeginRecording() =
                bind ()
                if recording then invalidOp "A recording is already open on this backend"
                match CudaDriver.beginCapture stream.StreamPtr with
                | Ok() -> recording <- true
                | Error e -> invalidOp e
            member _.EndRecording() =
                bind ()
                if not recording then invalidOp "No recording is open on this backend"
                // What the host remembers about quantized rows describes kernels not yet run.
                forgetQuantized ()
                // The capture ends (or fails to) before the backend stops refusing host work.
                let ended = try CudaDriver.endCapture stream.StreamPtr finally recording <- false
                match ended with
                | Error e -> invalidOp e
                | Ok graph ->
                    let exec = CudaDriver.instantiate graph
                    CudaDriver.destroyGraph graph |> ignore
                    match exec with
                    | Error e -> invalidOp e
                    | Ok exec ->
                        let launch (e: nativeint) =
                            bind ()
                            interruptIfRecording "A replay"
                            match CudaDriver.launch e stream.StreamPtr with
                            | Ok() -> ()
                            | Error message -> invalidOp message
                        let destroy (e: nativeint) =
                            if not disposed then
                                bind ()
                                CudaDriver.destroyExec e |> ignore
                        new CudaRecording(exec, generation, launch, destroy) :> IRecording
            member _.AbortRecording() =
                bind ()
                if recording then
                    recording <- false
                    match CudaDriver.endCapture stream.StreamPtr with
                    | Ok graph -> CudaDriver.destroyGraph graph |> ignore
                    | Error _ -> ()
                forgetQuantized ()
            member _.Generation = generation }

    member _.Info = info
    /// The accelerator, its stream and the binding of its context to the calling thread, for the
    /// operations of models beyond IComputeBackend's (CudaInklingOperations).
    member internal _.Accelerator = accelerator
    member internal _.Stream = stream
    /// The page-locked ring of the step's uploads.
    member internal _.UploadRing = ring
    /// The device this backend runs on.
    member _.Device = info
    /// A float32 buffer of <paramref name="length"/> values allocated and counted (AllocatedBytes)
    /// as every allocation of this backend, for the operations built on it.
    member internal _.AllocateFloats(length: int64) =
        bind ()
        interruptIfRecording "AllocateFloats"
        let buffer = accelerator.Allocate1D<float32>(length)
        counted (4L * length)
        buffer
    /// The most groups of MatVecGroupSize threads the device holds at once by thread count (its
    /// multiprocessors times the groups each allows): the quantizer's spread; no product's resident
    /// wave exceeds it.
    member internal _.StrideGroups = strideGroups
    /// Words the int8 rows' buffer holds now (it grows past this for a larger product).
    member internal _.QuantizedCapacity = quantizedCapacity
    /// Device bytes allocated (see allocated), each allocation rounded up to the granularity.
    member internal _.AllocatedBytes = allocated
    /// 32-bit words of shared memory a group may take on this device.
    member internal _.SharedColumns = sharedColumns
    /// Whether a device of compute capability major.minor has dp4a (sm_61 and later), which the
    /// integer products need.
    static member HasDp4a(major: int, minor: int) = major > 6 || (major = 6 && minor >= 1)

    /// Int8 activations (with this outlier policy) for the products of weights that have an integer
    /// kernel (Q8_0, Q4_K, Q6_K): the policy requested at construction on a device with dp4a,
    /// ValueNone (the exact float path) otherwise. Fixed for the backend's life, so an engine's
    /// numerics key stays true.
    member _.Int8Activations = int8Activations

    /// Whether products of a weight of <paramref name="t"/> take int8 activations on this backend.
    member _.UsesInt8(t: GgmlType) =
        int8Activations.IsSome && (t = GgmlType.Q8_0 || t = GgmlType.Q4_K || t = GgmlType.Q6_K)
    member internal _.Bind() = bind ()
    /// Built once: the profiler reads it at every phase boundary.
    member val private DisplayName = $"CUDA:%d{info.Index} %s{info.Name} (%s{info.Architecture})"

    /// Frees the staging buffers used by LoadWeight (call once every resident weight is loaded).
    member _.ReleaseStaging() =
        bind ()
        interruptIfRecording "ReleaseStaging"
        uploader.Release()

    interface IWeightStreaming with
        member _.StagingBytes(layers) = CudaStreamedLayerSource.RequiredDeviceBytes(layers, info.AllocationGranularity)
        member _.CreateStreamedSource(layers) =
            bind ()
            interruptIfRecording "CreateStreamedSource"
            let source = new CudaStreamedLayerSource(accelerator, stream, layers) :> ILayerSource
            allocated <- allocated + CudaStreamedLayerSource.RequiredDeviceBytes(layers |> Array.map snd, info.AllocationGranularity)
            source

    interface IComputeBackend with
        member this.Name = this.DisplayName
        member _.Kind = Cuda
        member _.DeviceIndex = info.Index
        member _.MemoryInfo =
            bind ()
            interruptIfRecording "MemoryInfo"
            Some { Free = accelerator.GetFreeMemory(); Total = info.TotalMemory; AllocationGranularity = info.AllocationGranularity }

        member _.Allocate(rows, columns) =
            bind ()
            interruptIfRecording "Allocate"
            if rows <= 0 || columns <= 0 then invalidArg (nameof rows) $"A buffer needs positive sizes, got %d{rows} x %d{columns}"
            if int64 rows * int64 columns > int64 Int32.MaxValue then invalidArg (nameof rows) $"%d{rows} x %d{columns} values exceed one buffer"
            let buffer = accelerator.Allocate1D<float32>(int64 rows * int64 columns)
            counted (4L * int64 rows * int64 columns)
            new CudaBuffer(rows, columns, buffer) :> IBuffer

        member _.AllocateIndices(length) =
            bind ()
            interruptIfRecording "AllocateIndices"
            if length <= 0 then invalidArg (nameof length) "An index buffer needs a positive length"
            let buffer = accelerator.Allocate1D<int>(int64 length)
            counted (4L * int64 length)
            new CudaIndexBuffer(buffer) :> IIndexBuffer

        member _.Upload(source, destination, rows) =
            bind ()
            interruptIfRecording "Upload"
            OperationChecks.bufferRows destination rows "Upload"
            let n = elements rows destination.Columns
            if not (source.Length >= n) then fail ($"Upload of %d{rows} rows needs %d{n} values, got %d{source.Length}")
            if n > 0 then ring.Copy(ReadOnlySpan<float32>(source, 0, n), view destination)

        member _.Download(source, destination, rows) =
            bind ()
            interruptIfRecording "Download"
            OperationChecks.bufferRows source rows "Download"
            let n = elements rows source.Columns
            if not (destination.Length >= n) then fail ($"Download of %d{rows} rows needs %d{n} values, got %d{destination.Length}")
            if n > 0 then
                // Through the driver from the buffer's address into the array, held in place until
                // the copy is done: nothing allocated (ILGPU's copies to the host wrap the array).
                let pinned = GCHandle.Alloc(destination, GCHandleType.Pinned)
                try
                    match CudaDriver.copyToHost (pinned.AddrOfPinnedObject()) (buffer source).Address (4L * int64 n) stream.StreamPtr with
                    | Ok() -> ()
                    | Error e -> invalidOp e
                    synchronize ()
                finally
                    pinned.Free()
            else synchronize ()

        member _.UploadIndices(source, destination, count) =
            bind ()
            interruptIfRecording "UploadIndices"
            if not (count >= 0 && count <= destination.Length && count <= source.Length) then fail ($"Index upload of %d{count} into %d{destination.Length}")
            if count > 0 then ring.Copy(ReadOnlySpan<int>(source, 0, count), indices destination)

        member _.LoadWeight(t) =
            bind ()
            interruptIfRecording "LoadWeight"
            checkLoadable t
            let buffer = accelerator.Allocate1D<byte>(GpuLayout.deviceBytes t)
            counted (GpuLayout.deviceBytes t)
            try
                uploader.Upload(t, buffer.View.AsContiguous())
                new CudaWeight(t.Name, t.Type, t.Rows, t.Columns, buffer.View.AsContiguous(), Some(buffer :> IDisposable)) :> IWeight
            with _ ->
                buffer.Dispose()
                reraise ()

        member _.AllocateMany(shapes, indexLengths) =
            bind ()
            interruptIfRecording "AllocateMany"
            OperationChecks.group shapes indexLengths
            let sizes = WeightPacking.groupSizes shapes indexLengths
            let struct (offsets, total) = WeightPacking.layout sizes
            let buffer = accelerator.Allocate1D<byte>(max 1L total)
            counted total
            let view (i: int) = buffer.View.SubView(offsets.[i], sizes.[i]).AsContiguous()
            let buffers =
                shapes |> Array.mapi (fun i (struct (rows, columns)) -> new CudaBuffer(rows, columns, (view i).Cast<float32>(), None) :> IBuffer)
            let indices =
                indexLengths |> Array.mapi (fun j _ -> new CudaIndexBuffer((view (shapes.Length + j)).Cast<int>(), None) :> IIndexBuffer)
            struct (buffers, indices, buffer :> IDisposable)

        member _.LoadWeights(tensors) =
            bind ()
            interruptIfRecording "LoadWeights"
            for t in tensors do checkLoadable t
            let struct (offsets, total) = WeightPacking.layout (tensors |> Array.map GpuLayout.deviceBytes)
            let buffer = accelerator.Allocate1D<byte>(max 1L total)
            counted total
            try
                let weights =
                    tensors
                    |> Array.mapi (fun i t ->
                        let view = buffer.View.SubView(offsets.[i], GpuLayout.deviceBytes t).AsContiguous()
                        uploader.Upload(t, view)
                        new CudaWeight(t.Name, t.Type, t.Rows, t.Columns, view, None) :> IWeight)
                struct (weights, buffer :> IDisposable)
            with _ ->
                buffer.Dispose()
                reraise ()

        member _.SliceRows(w, firstRow, rowCount) =
            bind ()
            (weight w).Slice(firstRow, rowCount) :> IWeight

        member _.CreateKvPool(blocks, blockSize, layers, kvHeads, headDim, keySummaries) =
            bind ()
            interruptIfRecording "CreateKvPool"
            let pool = new CudaKvPool(accelerator, blocks, blockSize, layers, kvHeads, headDim, keySummaries)
            // Its keys and values, then its summaries: two allocations.
            counted pool.DataBytes
            counted pool.SummaryBytes
            pool :> IKvPool

        member _.RmsNorm(output, x, rows, w, eps) =
            bind ()
            OperationChecks.bufferRows x rows "RmsNorm"
            OperationChecks.bufferRows output rows "RmsNorm"
            if not (output.Columns >= x.Columns) then fail ("RmsNorm: output rows shorter than input rows")
            requireVector w x.Columns "RmsNorm"
            if rows > 0 then
                kernels.RmsNorm.Value.Invoke(stream,
                    KernelConfig(Index1D(rows), Index1D(AttentionKernels.ReductionGroupSize)),
                    view output, view x, (weight w).Singles, x.Columns, eps, x.Columns, output.Columns)

        member _.HeadRmsNorm(x, rows, w, numHeads, headDim, eps) =
            bind ()
            gridRows rows "HeadRmsNorm"
            OperationChecks.bufferRows x rows "HeadRmsNorm"
            if not (numHeads * headDim <= x.Columns) then fail ("HeadRmsNorm: heads exceed the row")
            requireVector w headDim "HeadRmsNorm"
            if rows > 0 then
                kernels.HeadRmsNorm.Value.Invoke(stream, KernelConfig(Index2D(numHeads, rows), Index2D(32, 1)), view x, (weight w).Singles, headDim, eps, x.Columns)

        member _.MatMul(output, x, rows, w) =
            bind ()
            forgetQuantized ()
            matMul output x rows w

        member _.MatMulBatch(inputs, outputs, rows, weights) =
            bind ()
            if inputs.Length <> weights.Length || outputs.Length <> weights.Length || rows.Length < weights.Length then
                invalidArg (nameof weights) "inputs, outputs, rows and weights must describe the same products"
            // Products of the batch may share quantized rows; nothing carries over from an earlier
            // call (the input may have been written in between).
            forgetQuantized ()
            for i in 0 .. weights.Length - 1 do
                if rows.[i] > 0 then matMul outputs.[i] inputs.[i] rows.[i] weights.[i]

        member _.Add(target, other, rows) =
            bind ()
            OperationChecks.bufferRows target rows "Add"
            OperationChecks.bufferRows other rows "Add"
            if not (other.Columns = target.Columns) then fail ("Add: operand rows differ in width")
            let n = elements rows target.Columns
            if n > 0 then kernels.Add.Value.Invoke(stream, Index1D(n), view target, view other)

        member _.AddBias(target, rows, bias) =
            bind ()
            OperationChecks.bufferRows target rows "AddBias"
            if not (bias.Type = GgmlType.F32 && int64 bias.Rows * int64 bias.Columns >= int64 target.Columns) then fail ($"Bias '%s{bias.Name}' must be F32 and cover the rows")
            let n = elements rows target.Columns
            if n > 0 then kernels.AddBias.Value.Invoke(stream, Index1D(n), view target, (weight bias).Singles, target.Columns)

        member _.SwiGlu(gate, up, rows) =
            bind ()
            OperationChecks.bufferRows gate rows "SwiGlu"
            OperationChecks.bufferRows up rows "SwiGlu"
            if not (up.Columns = gate.Columns) then fail ("SwiGlu: gate and up rows differ in width")
            let n = elements rows gate.Columns
            if n > 0 then kernels.SwiGlu.Value.Invoke(stream, Index1D(n), view gate, view up)

        member _.Rope(q, k, rows, positions, spec) =
            bind ()
            gridRows rows "Rope"
            OperationChecks.rope q k rows positions spec
            let table =
                match ropeTables.TryGetValue spec.Frequencies with
                | true, t -> t
                | _ ->
                    interruptIfRecording "The RoPE table's upload"
                    let t = accelerator.Allocate1D<float>(int64 spec.Frequencies.Length)
                    counted (8L * int64 spec.Frequencies.Length)
                    try t.CopyFromCPU(stream, spec.Frequencies)
                    with _ ->
                        t.Dispose()
                        reraise ()
                    ropeTables.[spec.Frequencies] <- t
                    t
            let args =
                RopeArgs(spec.NumHeads, spec.NumKvHeads, spec.HeadDim, spec.Magnitude, (if spec.Mode = NeoX then 1 else 0), q.Columns, k.Columns)
            let pairs = (spec.NumHeads + spec.NumKvHeads) * (spec.HeadDim / 2)
            if rows > 0 then kernels.Rope.Value.Invoke(stream, Index2D(pairs, rows), view q, view k, indices positions, table.View, args)

        member _.WriteKv(pool, layer, k, v, rows, slots) =
            bind ()
            gridRows rows "WriteKv"
            let p = kvPool pool
            OperationChecks.writeKv pool layer k v rows slots
            let kvDim = pool.KvHeads * pool.HeadDim
            if rows > 0 then
                kernels.WriteKv.Value.Invoke(stream, Index2D(kvDim, rows), p.Data, view k, view v, indices slots, k.Columns, v.Columns, p.Args layer)

        member _.SummarizeKeys(pool, layer, slots, summaryRows, count) =
            bind ()
            gridRows count "SummarizeKeys"
            let p = kvPool pool
            OperationChecks.summarizeKeys pool layer summaryRows count
            if count > 0 then
                kernels.SummarizeKeys.Value.Invoke(stream,
                    Index2D(pool.KvHeads * pool.HeadDim, count), p.Data, p.Summaries, indices slots, indices summaryRows, p.Args layer)

        member _.Attention(output, q, rows, pool, layer, attention, spec) =
            bind ()
            gridRows rows "Attention"
            let p = kvPool pool
            OperationChecks.attention output q rows pool layer attention spec
            if spec.HeadDim > AttentionKernels.MaxHeadDim then fail $"Attention: head size %d{spec.HeadDim} above %d{AttentionKernels.MaxHeadDim}"
            if rows > 0 then
                let args = AttentionArgs(p.Args layer, spec.KvMul, MathF.Sqrt(float32 spec.HeadDim), q.Columns, output.Columns)
                // A group per KV head and up to HeadsPerGroup of its query heads, each key and value
                // row loaded once for them.
                let groups = AttentionKernels.groups spec.NumKvHeads spec.KvMul
                kernels.Attention.[AttentionKernels.variant spec.HeadDim].Value.Invoke(stream,
                    KernelConfig(Index2D(groups, rows), Index2D(AttentionKernels.ReductionGroupSize, 1),
                                 SharedMemoryConfig.RequestDynamic<float32>(AttentionKernels.partialFloats spec.HeadDim spec.KvMul)),
                    view output, view q, p.Data, indices attention.TableOffsets, indices attention.Lengths, indices attention.Tables, args)

        member _.CopyBlocks(pool, sources, destinations, count) =
            bind ()
            let p = kvPool pool
            OperationChecks.blockCopies pool sources destinations count
            let floats = p.BlockFloats
            let summary = int64 p.SummaryFloats
            for i in 0 .. count - 1 do
                let target = p.Data.SubView(int64 destinations.[i] * floats, floats)
                p.Data.SubView(int64 sources.[i] * floats, floats).CopyTo(stream, &target)
                if pool.HasKeySummaries then
                    let summaryTarget = p.Summaries.SubView(int64 destinations.[i] * summary, summary)
                    p.Summaries.SubView(int64 sources.[i] * summary, summary).CopyTo(stream, &summaryTarget)

        member _.ReadBlocks(pool, blocks, count, destination) =
            bind ()
            interruptIfRecording "ReadBlocks"
            let p = kvPool pool
            let floats = p.BlockFloats
            let summary = if pool.HasKeySummaries then int64 p.SummaryFloats else 0L
            OperationChecks.blockTransfer "ReadBlocks" pool blocks count "destination" destination.Length
            for i in 0 .. count - 1 do
                let span = Span<float32>(destination, int (int64 i * floats), int floats)
                p.Data.SubView(int64 blocks.[i] * floats, floats).CopyToCPU(stream, &span)
                if summary > 0L then
                    let summarySpan = Span<float32>(destination, int (int64 count * floats + int64 i * summary), int summary)
                    p.Summaries.SubView(int64 blocks.[i] * summary, summary).CopyToCPU(stream, &summarySpan)
            synchronize ()

        member _.WriteBlocks(pool, blocks, count, source) =
            bind ()
            interruptIfRecording "WriteBlocks"
            let p = kvPool pool
            let floats = p.BlockFloats
            let summary = if pool.HasKeySummaries then int64 p.SummaryFloats else 0L
            OperationChecks.blockTransfer "WriteBlocks" pool blocks count "source" source.Length
            for i in 0 .. count - 1 do
                let span = ReadOnlySpan<float32>(source, int (int64 i * floats), int floats)
                p.Data.SubView(int64 blocks.[i] * floats, floats).CopyFromCPU(stream, &span)
                if summary > 0L then
                    let summarySpan = ReadOnlySpan<float32>(source, int (int64 count * floats + int64 i * summary), int summary)
                    p.Summaries.SubView(int64 blocks.[i] * summary, summary).CopyFromCPU(stream, &summarySpan)
            synchronize ()

        member _.GatherRows(output, x, rowIndices, count) =
            bind ()
            gridRows count "GatherRows"
            OperationChecks.gatherRows output x rowIndices count
            if count > 0 then
                kernels.GatherRows.Value.Invoke(stream, Index2D(x.Columns, count), view output, view x, indices rowIndices, output.Columns, x.Columns)

        member _.ScatterRows(output, x, rowIndices, count) =
            bind ()
            gridRows count "ScatterRows"
            OperationChecks.scatterRows output x rowIndices count
            if count > 0 then
                kernels.ScatterRows.Value.Invoke(stream, Index2D(x.Columns, count), view output, view x, indices rowIndices, output.Columns, x.Columns)

        member _.AddWeightedRows(target, x, weights, ranks, rows) =
            bind ()
            gridRows rows "AddWeightedRows"
            OperationChecks.addWeightedRows target x weights ranks rows
            if rows > 0 then
                kernels.AddWeightedRows.Value.Invoke(stream,
                    Index2D(target.Columns, rows), view target, view x, view weights, ranks, target.Columns, x.Columns, weights.Columns)

        member _.Synchronize() =
            bind ()
            synchronize ()

        member _.Recorder = ValueSome recorder

        member _.Dispose() =
            if not disposed then
                disposed <- true
                try
                    bind ()
                    synchronize ()
                finally
                    try
                        (uploader :> IDisposable).Dispose()
                        (ring :> IDisposable).Dispose()
                        grids |> Option.iter (fun g -> g.Dispose())
                        releaseQuantized ()
                        for t in ropeTables.Values do t.Dispose()
                    finally
                        try stream.Dispose()
                        finally accelerator.Dispose()
