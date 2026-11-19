namespace Llama3.Backend.Cuda

open System
open ILGPU
open ILGPU.Runtime
open ILGPU.Runtime.Cuda
open Llama3.Core

/// Static description of a CUDA device.
type CudaDeviceInfo =
    { Index: int
      Name: string
      TotalMemory: int64
      Architecture: string
      Multiprocessors: int }

/// Kernel launchers, compiled on first use. Delegates are built straight from the kernel
/// functions (F# 11 direct delegate construction): the compiler checks every signature and the
/// delegate targets the static method itself, which is what ILGPU compiles.
type internal KernelSet(accelerator: Accelerator) =
    member val MatVecF32 =
        lazy (accelerator.LoadStreamKernel(Action<ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, int, int, int, int>(MatVecKernels.matVecF32)))
    member val MatVecWordsShared =
        lazy (accelerator.LoadStreamKernel(Action<ArrayView<float32>, ArrayView<float32>, ArrayView<uint32>, int, int, int, int, int>(MatVecKernels.matVecWordsShared)))
    member val MatVecQ4KPairs =
        lazy (accelerator.LoadStreamKernel(Action<ArrayView<float32>, ArrayView<float32>, ArrayView<uint32>, int, int, int, int>(MatVecKernels.matVecQ4KPairs)))
    member val MatVecQ6KPairs =
        lazy (accelerator.LoadStreamKernel(Action<ArrayView<float32>, ArrayView<float32>, ArrayView<uint32>, int, int, int, int>(MatVecKernels.matVecQ6KPairs)))
    member val MatVecWordsGlobal =
        lazy (accelerator.LoadStreamKernel(Action<ArrayView<float32>, ArrayView<float32>, ArrayView<uint32>, int, int, int, int, int>(MatVecKernels.matVecWordsGlobal)))
    member val RmsNorm =
        lazy (accelerator.LoadStreamKernel(Action<ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, int, float32, int, int>(AttentionKernels.rmsNorm)))
    member val HeadRmsNorm =
        lazy (accelerator.LoadStreamKernel(Action<ArrayView<float32>, ArrayView<float32>, int, float32, int>(AttentionKernels.headRmsNorm)))
    member val Attention =
        lazy (accelerator.LoadStreamKernel(Action<ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, ArrayView<int>, ArrayView<int>, ArrayView<int>, AttentionArgs>(AttentionKernels.attention)))
    member val Rope =
        lazy (accelerator.LoadAutoGroupedStreamKernel(Action<Index2D, ArrayView<float32>, ArrayView<float32>, ArrayView<int>, ArrayView<float32>, RopeArgs>(ElementwiseKernels.rope)))
    member val SwiGlu =
        lazy (accelerator.LoadAutoGroupedStreamKernel(Action<Index1D, ArrayView<float32>, ArrayView<float32>>(ElementwiseKernels.swiGlu)))
    member val Add =
        lazy (accelerator.LoadAutoGroupedStreamKernel(Action<Index1D, ArrayView<float32>, ArrayView<float32>>(ElementwiseKernels.add)))
    member val AddBias =
        lazy (accelerator.LoadAutoGroupedStreamKernel(Action<Index1D, ArrayView<float32>, ArrayView<float32>, int>(ElementwiseKernels.addBias)))
    member val GatherRows =
        lazy (accelerator.LoadAutoGroupedStreamKernel(Action<Index2D, ArrayView<float32>, ArrayView<float32>, ArrayView<int>, int, int>(ElementwiseKernels.gatherRows)))
    member val ScatterRows =
        lazy (accelerator.LoadAutoGroupedStreamKernel(Action<Index2D, ArrayView<float32>, ArrayView<float32>, ArrayView<int>, int, int>(ElementwiseKernels.scatterRows)))
    member val AddWeightedRows =
        lazy (accelerator.LoadAutoGroupedStreamKernel(Action<Index2D, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, int, int, int, int>(ElementwiseKernels.addWeightedRows)))
    member val WriteKv =
        lazy (accelerator.LoadAutoGroupedStreamKernel(Action<Index2D, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, ArrayView<int>, int, int, PoolArgs>(ElementwiseKernels.writeKv)))
    member val SummarizeKeys =
        lazy (accelerator.LoadAutoGroupedStreamKernel(Action<Index2D, ArrayView<float32>, ArrayView<float32>, ArrayView<int>, ArrayView<int>, PoolArgs>(ElementwiseKernels.summarizeKeys)))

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

/// IComputeBackend over one CUDA device. Every operation is enqueued on the accelerator's default
/// stream; downloads, weight uploads and Synchronize are the only points where the host waits.
/// Kernels compile on first use, and the shared-memory limit and grid size come from the device.
/// The backend owns the accelerator: it is released if construction fails, and on Dispose.
[<Sealed>]
type CudaBackend(accelerator: CudaAccelerator, info: CudaDeviceInfo) =
    let kernels = KernelSet(accelerator)

    /// CUDA contexts are per thread: with several accelerators (multi-GPU, or several contexts on
    /// one GPU) the right one must be current before any driver call. Cheap when already bound.
    let bind () =
        if not (obj.ReferenceEquals(Accelerator.Current, accelerator)) then accelerator.Bind()
    let stream = accelerator.DefaultStream
    /// Placeholder for kernels with optional inputs (RoPE factors).
    let dummy =
        try
            bind ()
            accelerator.Allocate1D<float32>(1L)
        with _ ->
            accelerator.Dispose()
            reraise ()
    let uploader = new StagedUploader(accelerator, stream)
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

    static let rowsOf (b: IBuffer) (rows: int) (what: string) =
        if rows < 0 || rows > b.Rows then raise (ArgumentOutOfRangeException(what, rows, $"%s{what}: %d{rows} rows of a buffer of %d{b.Rows}"))

    /// rows x columns as a launch size (buffers never exceed int elements, see Allocate).
    static let elements (rows: int) (columns: int) = int (int64 rows * int64 columns)

    /// An F32 weight covering at least <paramref name="length"/> values.
    static let requireVector (w: IWeight) (length: int) (what: string) =
        if w.Type <> GgmlType.F32 || int64 w.Rows * int64 w.Columns < int64 length then
            fail $"%s{what}: '%s{w.Name}' must be F32 with at least %d{length} values"

    /// Groups for grid-stride matvec: enough to fill every SM a few times over.
    let strideGroups = max 1 (info.Multiprocessors * 8)

    /// The rows of a step go to grid Y, which the device bounds.
    let maxGridRows = accelerator.MaxGridSize.Y

    let gridRows (rows: int) (what: string) =
        if rows > maxGridRows then fail $"%s{what}: %d{rows} rows exceed this device's %d{maxGridRows} grid rows per launch"

    /// Word-format product (F16, BF16, Q8_0, K-quants with rows beyond shared memory).
    let matMulWords (o: ArrayView<float32>) (xv: ArrayView<float32>) (cw: CudaWeight) (outRows: int) (cols: int) (rows: int) (xs: int) (os: int) (format: int) =
        let groups = min (Numerics.divUp outRows MatVecKernels.MatVecRowsPerGroup) strideGroups
        if cols <= sharedColumns then
            let config = KernelConfig(Index2D(groups, rows), Index2D(MatVecKernels.MatVecGroupSize, 1), SharedMemoryConfig.RequestDynamic<float32>(cols))
            kernels.MatVecWordsShared.Value.Invoke(config, o, xv, cw.Words, outRows, cols, format, xs, os)
        else
            let config = KernelConfig(Index2D(groups, rows), Index2D(MatVecKernels.MatVecGroupSize, 1))
            kernels.MatVecWordsGlobal.Value.Invoke(config, o, xv, cw.Words, outRows, cols, format, xs, os)

    /// K-quant product with two weight rows per warp (rows that fit in shared memory).
    let matMulPairs
        (kernel: Action<KernelConfig, ArrayView<float32>, ArrayView<float32>, ArrayView<uint32>, int, int, int, int>)
        (o: ArrayView<float32>) (xv: ArrayView<float32>) (cw: CudaWeight) (outRows: int) (cols: int) (rows: int) (xs: int) (os: int) =
        let pairGroups = Numerics.divUp (Numerics.divUp outRows 2) MatVecKernels.MatVecRowsPerGroup
        let config = KernelConfig(Index2D(min pairGroups strideGroups, rows), Index2D(MatVecKernels.MatVecGroupSize, 1), SharedMemoryConfig.RequestDynamic<float32>(cols))
        kernel.Invoke(config, o, xv, cw.Words, outRows, cols, xs, os)

    /// output[t] = W x[t] for t below rows: Y of the grid is the activation row.
    let matMul (output: IBuffer) (x: IBuffer) (rows: int) (w: IWeight) =
        let cw = weight w
        let outRows = w.Rows
        let cols = w.Columns
        if x.Columns < cols then fail $"'%s{w.Name}' needs %d{cols} inputs, rows have %d{x.Columns}"
        if output.Columns < outRows then fail $"'%s{w.Name}' writes %d{outRows} outputs, rows have %d{output.Columns}"
        rowsOf x rows "MatMul"
        rowsOf output rows "MatMul"
        gridRows rows "MatMul"
        if rows > 0 && outRows > 0 then
            let o = view output
            let xv = view x
            let xs = x.Columns
            let os = output.Columns
            match w.Type with
            | GgmlType.F32 ->
                let config = KernelConfig(Index2D(Numerics.divUp outRows MatVecKernels.MatVecRowsPerGroup, rows), Index2D(MatVecKernels.MatVecGroupSize, 1))
                kernels.MatVecF32.Value.Invoke(config, o, xv, cw.Singles, outRows, cols, xs, os)
            | GgmlType.F16 -> matMulWords o xv cw outRows cols rows xs os MatVecKernels.FormatF16
            | GgmlType.BF16 -> matMulWords o xv cw outRows cols rows xs os MatVecKernels.FormatBF16
            | GgmlType.Q8_0 -> matMulWords o xv cw outRows cols rows xs os MatVecKernels.FormatQ8_0
            | GgmlType.Q4_K when cols <= sharedColumns -> matMulPairs kernels.MatVecQ4KPairs.Value o xv cw outRows cols rows xs os
            | GgmlType.Q6_K when cols <= sharedColumns -> matMulPairs kernels.MatVecQ6KPairs.Value o xv cw outRows cols rows xs os
            | GgmlType.Q4_K -> matMulWords o xv cw outRows cols rows xs os MatVecKernels.FormatQ4_K
            | GgmlType.Q6_K -> matMulWords o xv cw outRows cols rows xs os MatVecKernels.FormatQ6_K
            | other -> raise (NotSupportedException $"CUDA matmul does not support %A{other} ('%s{w.Name}')")

    member _.Info = info
    /// Built once: the profiler reads it at every phase boundary.
    member val private DisplayName = $"CUDA:%d{info.Index} %s{info.Name} (%s{info.Architecture})"

    /// Frees the staging buffers used by LoadWeight (call once every resident weight is loaded).
    member _.ReleaseStaging() =
        bind ()
        uploader.Release()

    interface IWeightStreaming with
        member _.StagingBytes(layers) = CudaStreamedLayerSource.RequiredDeviceBytes layers
        member _.CreateStreamedSource(layers) = new CudaStreamedLayerSource(accelerator, stream, layers) :> ILayerSource

    interface IComputeBackend with
        member this.Name = this.DisplayName
        member _.Kind = Cuda
        member _.DeviceIndex = info.Index
        member _.MemoryInfo =
            bind ()
            Some { Free = accelerator.GetFreeMemory(); Total = info.TotalMemory }

        member _.Allocate(rows, columns) =
            bind ()
            if rows <= 0 || columns <= 0 then invalidArg (nameof rows) $"A buffer needs positive sizes, got %d{rows} x %d{columns}"
            if int64 rows * int64 columns > int64 Int32.MaxValue then invalidArg (nameof rows) $"%d{rows} x %d{columns} values exceed one buffer"
            new CudaBuffer(rows, columns, accelerator.Allocate1D<float32>(int64 rows * int64 columns)) :> IBuffer

        member _.AllocateIndices(length) =
            bind ()
            if length <= 0 then invalidArg (nameof length) "An index buffer needs a positive length"
            new CudaIndexBuffer(accelerator.Allocate1D<int>(int64 length)) :> IIndexBuffer

        member _.Upload(source, destination, rows) =
            bind ()
            rowsOf destination rows "Upload"
            let n = elements rows destination.Columns
            if not (source.Length >= n) then fail ($"Upload of %d{rows} rows needs %d{n} values, got %d{source.Length}")
            if n > 0 then
                let span = ReadOnlySpan<float32>(source, 0, n)
                (view destination).SubView(0L, int64 n).CopyFromCPU(stream, &span)

        member _.Download(source, destination, rows) =
            bind ()
            rowsOf source rows "Download"
            let n = elements rows source.Columns
            if not (destination.Length >= n) then fail ($"Download of %d{rows} rows needs %d{n} values, got %d{destination.Length}")
            if n > 0 then
                let span = Span<float32>(destination, 0, n)
                (view source).SubView(0L, int64 n).CopyToCPU(stream, &span)
            stream.Synchronize()

        member _.UploadIndices(source, destination, count) =
            bind ()
            if not (count >= 0 && count <= destination.Length && count <= source.Length) then fail ($"Index upload of %d{count} into %d{destination.Length}")
            if count > 0 then
                let span = ReadOnlySpan<int>(source, 0, count)
                (indices destination).SubView(0L, int64 count).CopyFromCPU(stream, &span)

        member _.LoadWeight(t) =
            bind ()
            match t.Type with
            | GgmlType.F32 | GgmlType.F16 | GgmlType.BF16 | GgmlType.Q8_0 | GgmlType.Q4_K | GgmlType.Q6_K -> ()
            | other -> raise (NotSupportedException $"CUDA cannot hold '%s{t.Name}' in %A{other}; convert it on load")
            if (t.Type = GgmlType.F16 || t.Type = GgmlType.BF16) && t.Columns % 2 <> 0 then
                raise (NotSupportedException $"'%s{t.Name}': half-precision rows need an even column count")
            let buffer = accelerator.Allocate1D<byte>(GpuLayout.deviceBytes t)
            try
                uploader.Upload(t, buffer.View.AsContiguous())
                new CudaWeight(t.Name, t.Type, t.Rows, t.Columns, buffer.View.AsContiguous(), Some(buffer :> IDisposable)) :> IWeight
            with _ ->
                buffer.Dispose()
                reraise ()

        member _.SliceRows(w, firstRow, rowCount) =
            bind ()
            (weight w).Slice(firstRow, rowCount) :> IWeight

        member _.CreateKvPool(blocks, blockSize, layers, kvHeads, headDim, keySummaries) =
            bind ()
            new CudaKvPool(accelerator, blocks, blockSize, layers, kvHeads, headDim, keySummaries) :> IKvPool

        member _.RmsNorm(output, x, rows, w, eps) =
            bind ()
            rowsOf x rows "RmsNorm"
            rowsOf output rows "RmsNorm"
            if not (output.Columns >= x.Columns) then fail ("RmsNorm: output rows shorter than input rows")
            requireVector w x.Columns "RmsNorm"
            if rows > 0 then
                kernels.RmsNorm.Value.Invoke(
                    KernelConfig(Index1D(rows), Index1D(AttentionKernels.ReductionGroupSize)),
                    view output, view x, (weight w).Singles, x.Columns, eps, x.Columns, output.Columns)

        member _.HeadRmsNorm(x, rows, w, numHeads, headDim, eps) =
            bind ()
            gridRows rows "HeadRmsNorm"
            rowsOf x rows "HeadRmsNorm"
            if not (numHeads * headDim <= x.Columns) then fail ("HeadRmsNorm: heads exceed the row")
            requireVector w headDim "HeadRmsNorm"
            if rows > 0 then
                kernels.HeadRmsNorm.Value.Invoke(KernelConfig(Index2D(numHeads, rows), Index2D(32, 1)), view x, (weight w).Singles, headDim, eps, x.Columns)

        member _.MatMul(output, x, rows, w) =
            bind ()
            matMul output x rows w

        member _.MatMulBatch(inputs, outputs, rows, weights) =
            bind ()
            if inputs.Length <> weights.Length || outputs.Length <> weights.Length || rows.Length < weights.Length then
                invalidArg (nameof weights) "inputs, outputs, rows and weights must describe the same products"
            for i in 0 .. weights.Length - 1 do
                if rows.[i] > 0 then matMul outputs.[i] inputs.[i] rows.[i] weights.[i]

        member _.Add(target, other, rows) =
            bind ()
            rowsOf target rows "Add"
            rowsOf other rows "Add"
            if not (other.Columns = target.Columns) then fail ("Add: operand rows differ in width")
            let n = elements rows target.Columns
            if n > 0 then kernels.Add.Value.Invoke(Index1D(n), view target, view other)

        member _.AddBias(target, rows, bias) =
            bind ()
            rowsOf target rows "AddBias"
            if not (bias.Type = GgmlType.F32 && int64 bias.Rows * int64 bias.Columns >= int64 target.Columns) then fail ($"Bias '%s{bias.Name}' must be F32 and cover the rows")
            let n = elements rows target.Columns
            if n > 0 then kernels.AddBias.Value.Invoke(Index1D(n), view target, (weight bias).Singles, target.Columns)

        member _.SwiGlu(gate, up, rows) =
            bind ()
            rowsOf gate rows "SwiGlu"
            rowsOf up rows "SwiGlu"
            if not (up.Columns = gate.Columns) then fail ("SwiGlu: gate and up rows differ in width")
            let n = elements rows gate.Columns
            if n > 0 then kernels.SwiGlu.Value.Invoke(Index1D(n), view gate, view up)

        member _.Rope(q, k, rows, positions, spec) =
            bind ()
            gridRows rows "Rope"
            rowsOf q rows "Rope"
            rowsOf k rows "Rope"
            if not (q.Columns >= spec.NumHeads * spec.HeadDim && k.Columns >= spec.NumKvHeads * spec.HeadDim) then fail ("Rope: q/k rows too short")
            if not (positions.Length >= rows) then fail ("Rope: fewer positions than rows")
            let factors, has =
                match spec.FreqFactors with
                | Some f ->
                    requireVector f (spec.HeadDim / 2) "Rope"
                    (weight f).Singles, 1
                | None -> dummy.View.AsContiguous(), 0
            let args =
                RopeArgs(spec.NumHeads, spec.NumKvHeads, spec.HeadDim, spec.Theta, (if spec.Mode = NeoX then 1 else 0), has, q.Columns, k.Columns)
            let pairs = (spec.NumHeads + spec.NumKvHeads) * (spec.HeadDim / 2)
            if rows > 0 then kernels.Rope.Value.Invoke(Index2D(pairs, rows), view q, view k, indices positions, factors, args)

        member _.WriteKv(pool, layer, k, v, rows, slots) =
            bind ()
            gridRows rows "WriteKv"
            let p = kvPool pool
            rowsOf k rows "WriteKv"
            rowsOf v rows "WriteKv"
            let kvDim = pool.KvHeads * pool.HeadDim
            if not (k.Columns >= kvDim && v.Columns >= kvDim) then fail ("WriteKv: k/v rows shorter than the pool's KV width")
            if not (uint layer < uint pool.Layers) then fail ($"WriteKv: layer %d{layer} outside the pool")
            if not (slots.Length >= rows) then fail ("WriteKv: fewer slots than rows")
            if rows > 0 then
                kernels.WriteKv.Value.Invoke(Index2D(kvDim, rows), p.Data, view k, view v, indices slots, k.Columns, v.Columns, p.Args layer)

        member _.SummarizeKeys(pool, layer, slots, summaryRows, count) =
            bind ()
            gridRows count "SummarizeKeys"
            let p = kvPool pool
            if not pool.HasKeySummaries then fail "This KV pool keeps no key summaries"
            if count < 0 then fail "SummarizeKeys: negative row count"
            if not (uint layer < uint pool.Layers) then fail ($"SummarizeKeys: layer %d{layer} outside the pool")
            if not (count <= summaryRows.Length) then fail ("SummarizeKeys: more rows than listed")
            if count > 0 then
                kernels.SummarizeKeys.Value.Invoke(
                    Index2D(pool.KvHeads * pool.HeadDim, count), p.Data, p.Summaries, indices slots, indices summaryRows, p.Args layer)

        member _.Attention(output, q, rows, pool, layer, attention, spec) =
            bind ()
            gridRows rows "Attention"
            let p = kvPool pool
            rowsOf q rows "Attention"
            rowsOf output rows "Attention"
            if not (q.Columns >= spec.NumHeads * spec.HeadDim && output.Columns >= spec.NumHeads * spec.HeadDim) then fail ("Attention: q/output rows too short")
            if not (spec.NumKvHeads = pool.KvHeads && spec.HeadDim = pool.HeadDim) then fail ("Attention: spec does not match the pool")
            if spec.HeadDim > AttentionKernels.MaxHeadDim then fail $"Attention: head size %d{spec.HeadDim} above %d{AttentionKernels.MaxHeadDim}"
            if spec.NumKvHeads <= 0 || spec.NumHeads % spec.NumKvHeads <> 0 then fail "Attention: query heads must be a multiple of KV heads"
            if not (uint layer < uint pool.Layers) then fail ($"Attention: layer %d{layer} outside the pool")
            if attention.TableOffsets.Length < rows || attention.Lengths.Length < rows then fail "Attention: fewer table offsets or lengths than rows"
            if rows > 0 then
                let args = AttentionArgs(p.Args layer, spec.KvMul, MathF.Sqrt(float32 spec.HeadDim), q.Columns, output.Columns)
                let partials = (AttentionKernels.ReductionGroupSize / 32) * spec.HeadDim
                kernels.Attention.Value.Invoke(
                    KernelConfig(Index2D(spec.NumHeads, rows), Index2D(AttentionKernels.ReductionGroupSize, 1), SharedMemoryConfig.RequestDynamic<float32>(partials)),
                    view output, view q, p.Data, indices attention.TableOffsets, indices attention.Lengths, indices attention.Tables, args)

        member _.CopyBlocks(pool, sources, destinations, count) =
            bind ()
            let p = kvPool pool
            if count < 0 || count > sources.Length || count > destinations.Length then fail "CopyBlocks: fewer sources or destinations than copies"
            for i in 0 .. count - 1 do
                if uint sources.[i] >= uint pool.Blocks || uint destinations.[i] >= uint pool.Blocks then
                    fail $"Block copy %d{sources.[i]} -> %d{destinations.[i]} outside the pool"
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
            let p = kvPool pool
            let floats = p.BlockFloats
            let summary = if pool.HasKeySummaries then int64 p.SummaryFloats else 0L
            if count < 0 || count > blocks.Length then fail "ReadBlocks: more blocks than listed"
            if int64 destination.Length < int64 count * (floats + summary) then fail "ReadBlocks: the destination is shorter than the blocks"
            for i in 0 .. count - 1 do
                if uint blocks.[i] >= uint pool.Blocks then fail $"ReadBlocks: block %d{blocks.[i]} outside the pool"
            for i in 0 .. count - 1 do
                let span = Span<float32>(destination, int (int64 i * floats), int floats)
                p.Data.SubView(int64 blocks.[i] * floats, floats).CopyToCPU(stream, &span)
                if summary > 0L then
                    let summarySpan = Span<float32>(destination, int (int64 count * floats + int64 i * summary), int summary)
                    p.Summaries.SubView(int64 blocks.[i] * summary, summary).CopyToCPU(stream, &summarySpan)
            stream.Synchronize()

        member _.WriteBlocks(pool, blocks, count, source) =
            bind ()
            let p = kvPool pool
            let floats = p.BlockFloats
            let summary = if pool.HasKeySummaries then int64 p.SummaryFloats else 0L
            if count < 0 || count > blocks.Length then fail "WriteBlocks: more blocks than listed"
            if int64 source.Length < int64 count * (floats + summary) then fail "WriteBlocks: the source is shorter than the blocks"
            for i in 0 .. count - 1 do
                if uint blocks.[i] >= uint pool.Blocks then fail $"WriteBlocks: block %d{blocks.[i]} outside the pool"
            for i in 0 .. count - 1 do
                let span = ReadOnlySpan<float32>(source, int (int64 i * floats), int floats)
                p.Data.SubView(int64 blocks.[i] * floats, floats).CopyFromCPU(stream, &span)
                if summary > 0L then
                    let summarySpan = ReadOnlySpan<float32>(source, int (int64 count * floats + int64 i * summary), int summary)
                    p.Summaries.SubView(int64 blocks.[i] * summary, summary).CopyFromCPU(stream, &summarySpan)
            stream.Synchronize()

        member _.GatherRows(output, x, rowIndices, count) =
            bind ()
            gridRows count "GatherRows"
            rowsOf output count "GatherRows"
            if not (output.Columns >= x.Columns) then fail ("GatherRows: output rows shorter than input rows")
            if not (count <= rowIndices.Length) then fail ("GatherRows: more rows than indices")
            if count > 0 then
                kernels.GatherRows.Value.Invoke(Index2D(x.Columns, count), view output, view x, indices rowIndices, output.Columns, x.Columns)

        member _.ScatterRows(output, x, rowIndices, count) =
            bind ()
            gridRows count "ScatterRows"
            rowsOf x count "ScatterRows"
            if not (output.Columns >= x.Columns) then fail ("ScatterRows: output rows shorter than input rows")
            if not (count <= rowIndices.Length) then fail ("ScatterRows: more rows than indices")
            if count > 0 then
                kernels.ScatterRows.Value.Invoke(Index2D(x.Columns, count), view output, view x, indices rowIndices, output.Columns, x.Columns)

        member _.AddWeightedRows(target, x, weights, ranks, rows) =
            bind ()
            gridRows rows "AddWeightedRows"
            rowsOf target rows "AddWeightedRows"
            rowsOf weights rows "AddWeightedRows"
            if not (ranks > 0 && weights.Columns >= ranks && x.Rows >= rows * ranks && x.Columns >= target.Columns) then fail ("AddWeightedRows: shapes do not match")
            if rows > 0 then
                kernels.AddWeightedRows.Value.Invoke(
                    Index2D(target.Columns, rows), view target, view x, view weights, ranks, target.Columns, x.Columns, weights.Columns)

        member _.Synchronize() =
            bind ()
            stream.Synchronize()

        member _.Dispose() =
            if not disposed then
                disposed <- true
                try
                    bind ()
                    stream.Synchronize()
                finally
                    try
                        (uploader :> IDisposable).Dispose()
                        dummy.Dispose()
                    finally
                        accelerator.Dispose()
