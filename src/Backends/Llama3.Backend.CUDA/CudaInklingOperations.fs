namespace Llama3.Backend.Cuda

open System
open System.Collections.Generic
open ILGPU
open ILGPU.Runtime
open Llama3.Core

/// The convolution histories on a CUDA device: one buffer of slots x floats per slot, zero until
/// written (every slot is allocated up front: the planner charges it).
[<Sealed>]
type CudaConvolutionStates(backend: CudaBackend, slots: int, floatsPerSlot: int) =
    do
        if slots <= 0 then invalidArg (nameof slots) "Convolution states need slots"
        if floatsPerSlot < 0 then invalidArg (nameof floatsPerSlot) "A slot holds no negative count of floats"
    let buffer =
        backend.Bind()
        let b = backend.AllocateFloats(max 1L (int64 slots * int64 floatsPerSlot))
        b.View.MemSetToZero(backend.Stream)
        b
    let check (slot: int) =
        if uint slot >= uint slots then raise (ArgumentOutOfRangeException(nameof slot, slot, "State slot outside the slots"))
    let slotView (slot: int) = buffer.View.SubView(int64 slot * int64 floatsPerSlot, int64 floatsPerSlot)

    member _.View: ArrayView<float32> = buffer.View.AsContiguous()

    interface IConvolutionStates with
        member _.Slots = slots
        member _.FloatsPerSlot = floatsPerSlot
        member _.Copy(source, destination) =
            check destination
            if source <> -1 then check source
            backend.Bind()
            if floatsPerSlot > 0 then
                if source = -1 then (slotView destination).MemSetToZero(backend.Stream)
                elif source <> destination then
                    let target = slotView destination
                    (slotView source).CopyTo(backend.Stream, &target)
        member _.Dispose() = buffer.Dispose()

/// The Inkling kernels' launchers, compiled on first use.
[<Sealed>]
type internal InklingKernelSet(accelerator: Accelerator) =
    member val RmsNorm: Lazy<Action<AcceleratorStream, KernelConfig, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, int, float32, int, int>> =
        lazy (accelerator.LoadKernel(
            Action<ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, int, float32, int, int>(AttentionKernels.rmsNorm)))
    member val ScaleRows: Lazy<Action<AcceleratorStream, Index2D, ArrayView<float32>, ArrayView<float32>, int, int>> =
        lazy (accelerator.LoadAutoGroupedKernel(
            Action<Index2D, ArrayView<float32>, ArrayView<float32>, int, int>(InklingKernels.scaleRows)))
    member val SigmoidGate: Lazy<Action<AcceleratorStream, Index2D, ArrayView<float32>, ArrayView<float32>, int, int>> =
        lazy (accelerator.LoadAutoGroupedKernel(
            Action<Index2D, ArrayView<float32>, ArrayView<float32>, int, int>(InklingKernels.sigmoidGate)))
    member val Tanh: Lazy<Action<AcceleratorStream, Index2D, ArrayView<float32>, int>> =
        lazy (accelerator.LoadAutoGroupedKernel(
            Action<Index2D, ArrayView<float32>, int>(InklingKernels.tanh)))
    member val Situ: Lazy<Action<AcceleratorStream, Index2D, ArrayView<float32>, ArrayView<float32>, int, float32, float32, int, int>> =
        lazy (accelerator.LoadAutoGroupedKernel(
            Action<Index2D, ArrayView<float32>, ArrayView<float32>, int, float32, float32, int, int>(InklingKernels.situ)))
    member val Concatenate: Lazy<Action<AcceleratorStream, Index2D, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, int, int, int, int>> =
        lazy (accelerator.LoadAutoGroupedKernel(
            Action<Index2D, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, int, int, int, int>(InklingKernels.concatenate)))
    member val Steer: Lazy<Action<AcceleratorStream, Index2D, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, int>> =
        lazy (accelerator.LoadAutoGroupedKernel(
            Action<Index2D, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, int>(InklingKernels.steer)))
    member val ClipHeads: Lazy<Action<AcceleratorStream, KernelConfig, ArrayView<float32>, ArrayView<float32>, int, int, float32, int>> =
        lazy (accelerator.LoadKernel(
            Action<ArrayView<float32>, ArrayView<float32>, int, int, float32, int>(InklingKernels.clipHeads)))
    member val Convolve: Lazy<Action<AcceleratorStream, Index2D, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ConvolutionArgs>> =
        lazy (accelerator.LoadAutoGroupedKernel(
            Action<Index2D, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ConvolutionArgs>(InklingKernels.convolve)))
    member val Checkpoint: Lazy<Action<AcceleratorStream, Index2D, ArrayView<float32>, ArrayView<float32>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ConvolutionArgs>> =
        lazy (accelerator.LoadAutoGroupedKernel(
            Action<Index2D, ArrayView<float32>, ArrayView<float32>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ConvolutionArgs>(InklingKernels.checkpoint)))
    member val Remember: Lazy<Action<AcceleratorStream, Index2D, ArrayView<float32>, ArrayView<float32>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ConvolutionArgs>> =
        lazy (accelerator.LoadAutoGroupedKernel(
            Action<Index2D, ArrayView<float32>, ArrayView<float32>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ConvolutionArgs>(InklingKernels.remember)))
    member val MixDepth: Lazy<Action<AcceleratorStream, KernelConfig, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, int, int, int, int, int>> =
        lazy (accelerator.LoadKernel(
            Action<ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, int, int, int, int, int>(InklingKernels.mixDepth)))
    /// The relative attention kernels by AttentionKernels.variant.
    member val RelativeAttention: Lazy<Action<AcceleratorStream, KernelConfig, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, ArrayView<int>, ArrayView<int>, ArrayView<int>, RelativeAttentionArgs>>[] =
        [| lazy (accelerator.LoadKernel(Action<ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, ArrayView<int>, ArrayView<int>, ArrayView<int>, RelativeAttentionArgs>(InklingKernels.relativeAttention64)))
           lazy (accelerator.LoadKernel(Action<ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, ArrayView<int>, ArrayView<int>, ArrayView<int>, RelativeAttentionArgs>(InklingKernels.relativeAttention128)))
           lazy (accelerator.LoadKernel(Action<ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, ArrayView<float32>, ArrayView<int>, ArrayView<int>, ArrayView<int>, RelativeAttentionArgs>(InklingKernels.relativeAttention256))) |]

/// Inkling 2's operations on a CUDA device (IInklingOperations): the definitions of the CPU's
/// InklingOperations as kernels (InklingKernels), every value of a row depending only on that row
/// and its sequence. Argument checks are the CPU's, made before any launch. Disposing frees the
/// cached vectors of ones (PlainNorm).
[<Sealed>]
type CudaInklingOperations(backend: CudaBackend) =
    let accelerator = backend.Accelerator
    let stream: AcceleratorStream = backend.Stream
    let kernels = InklingKernelSet(accelerator)
    let ones = Dictionary<int, MemoryBuffer1D<float32, Stride1D.Dense>>()
    let mutable disposed = false

    static let buffer (b: IBuffer) =
        match b with
        | :? CudaBuffer as c -> c.View
        | other -> invalidArg (nameof b) $"Expected a CUDA buffer, got %s{other.GetType().Name}"

    static let indices (b: IIndexBuffer) =
        match b with
        | :? CudaIndexBuffer as c -> c.View
        | other -> invalidArg (nameof b) $"Expected a CUDA index buffer, got %s{other.GetType().Name}"

    static let singles (w: IWeight) (length: int) (what: string) =
        match w with
        | :? CudaWeight as c when w.Type = GgmlType.F32 && int64 w.Rows * int64 w.Columns >= int64 length -> c.Singles
        | _ -> invalidArg (nameof w) $"%s{what}: '%s{w.Name}' must be an F32 CUDA weight of at least %d{length} values"

    /// A step's rows go to grid Y, which the device bounds.
    let gridRows (rows: int) (what: string) =
        if rows > accelerator.MaxGridSize.Y then
            invalidArg (nameof rows) $"%s{what}: %d{rows} rows exceed this device's %d{accelerator.MaxGridSize.Y} grid rows per launch"

    /// n ones, cached per width (under a lock: the cache is the operations' only shared state).
    let onesOf (n: int) =
        lock ones (fun () ->
            match ones.TryGetValue n with
            | true, b -> b.View.AsContiguous()
            | _ ->
                let b = backend.AllocateFloats(int64 n)
                b.View.CopyFromCPU(stream, Array.create n 1.0f)
                stream.Synchronize()
                ones.[n] <- b
                b.View.AsContiguous())

    member _.PlainNorm(output: IBuffer, x: IBuffer, rows: int, eps: float32) =
        let n = x.Columns
        OperationChecks.bufferRowsColumns x rows n "PlainNorm"
        OperationChecks.bufferRowsColumns output rows n "PlainNorm"
        backend.Bind()
        if rows > 0 then
            kernels.RmsNorm.Value.Invoke(stream,
                KernelConfig(Index1D(rows), Index1D(AttentionKernels.ReductionGroupSize)), buffer output, buffer x, onesOf n, n, eps, n, output.Columns)

    member _.ScaleRows(x: IBuffer, rows: int, columns: int, factors: IBuffer) =
        OperationChecks.bufferRowsColumns x rows columns "ScaleRows"
        OperationChecks.bufferRows factors rows "ScaleRows"
        gridRows rows "ScaleRows"
        backend.Bind()
        if rows > 0 && columns > 0 then kernels.ScaleRows.Value.Invoke(stream, Index2D(columns, rows), buffer x, buffer factors, x.Columns, factors.Columns)

    member _.ClipHeads(x: IBuffer, rows: int, heads: int, width: int, scale: IWeight voption, threshold: float32) =
        OperationChecks.bufferRowsColumns x rows (heads * width) "ClipHeads"
        gridRows rows "ClipHeads"
        let s, has =
            match scale with
            | ValueSome w -> singles w (heads * width) "ClipHeads", 1
            | ValueNone -> buffer x, 0
        backend.Bind()
        if rows > 0 && heads > 0 then
            kernels.ClipHeads.Value.Invoke(stream, KernelConfig(Index2D(heads, rows), Index2D(32, 1)), buffer x, s, has, width, threshold, x.Columns)

    member _.SigmoidGate(x: IBuffer, gate: IBuffer, rows: int, columns: int) =
        OperationChecks.bufferRowsColumns x rows columns "SigmoidGate"
        OperationChecks.bufferRowsColumns gate rows columns "SigmoidGate"
        gridRows rows "SigmoidGate"
        backend.Bind()
        if rows > 0 && columns > 0 then kernels.SigmoidGate.Value.Invoke(stream, Index2D(columns, rows), buffer x, buffer gate, x.Columns, gate.Columns)

    member _.Situ(output: IBuffer, gateUp: IBuffer, rows: int, hidden: int, beta: float32, linearBeta: float32) =
        OperationChecks.bufferRowsColumns gateUp rows (2 * hidden) "Situ"
        OperationChecks.bufferRowsColumns output rows hidden "Situ"
        gridRows rows "Situ"
        backend.Bind()
        if rows > 0 && hidden > 0 then
            kernels.Situ.Value.Invoke(stream, Index2D(hidden, rows), buffer output, buffer gateUp, hidden, beta, linearBeta, output.Columns, gateUp.Columns)

    member _.Tanh(x: IBuffer, rows: int, columns: int) =
        OperationChecks.bufferRowsColumns x rows columns "Tanh"
        gridRows rows "Tanh"
        backend.Bind()
        if rows > 0 && columns > 0 then kernels.Tanh.Value.Invoke(stream, Index2D(columns, rows), buffer x, x.Columns)

    member _.Concatenate(output: IBuffer, a: IBuffer, b: IBuffer, rows: int) =
        OperationChecks.bufferRowsColumns output rows (a.Columns + b.Columns) "Concatenate"
        OperationChecks.bufferRowsColumns a rows a.Columns "Concatenate"
        OperationChecks.bufferRowsColumns b rows b.Columns "Concatenate"
        gridRows rows "Concatenate"
        backend.Bind()
        if rows > 0 then
            kernels.Concatenate.Value.Invoke(stream,
                Index2D(a.Columns + b.Columns, rows), buffer output, buffer a, buffer b, a.Columns, output.Columns, a.Columns, b.Columns)

    member _.Steer(current: IBuffer, message: IBuffer, forget: IBuffer, gain: IBuffer, rows: int) =
        let n = current.Columns
        for b in [ message; forget; gain ] do
            OperationChecks.bufferRowsColumns b rows n "Steer"
            if b.Columns <> n then invalidArg (nameof message) "Steer: buffers of one width"
        OperationChecks.bufferRowsColumns current rows n "Steer"
        gridRows rows "Steer"
        backend.Bind()
        if rows > 0 then kernels.Steer.Value.Invoke(stream, Index2D(n, rows), buffer current, buffer message, buffer forget, buffer gain, n)

    member _.CopyRows(source: IBuffer, sourceRow: int, destination: IBuffer, destinationRow: int, rows: int) =
        OperationChecks.copyRows source sourceRow destination destinationRow rows
        backend.Bind()
        if rows > 0 then
            let n = int64 source.Columns
            let target = (buffer destination).SubView(int64 destinationRow * n, int64 rows * n)
            (buffer source).SubView(int64 sourceRow * n, int64 rows * n).CopyTo(stream, &target)

    member _.ClearRows(x: IBuffer, rows: int) =
        OperationChecks.bufferRows x rows "ClearRows"
        backend.Bind()
        if rows > 0 then (buffer x).SubView(0L, int64 rows * int64 x.Columns).MemSetToZero(stream)

    member _.ShortConvolution(output: IBuffer, input: IBuffer, rows: int, channels: int, weight: IWeight, taps: IBuffer voption, heads: int,
                              states: IConvolutionStates, slots: IIndexBuffer, history: int, stride: int, positions: IIndexBuffer, first: IIndexBuffer,
                              checkpointRows: IIndexBuffer, checkpointSlots: IIndexBuffer, checkpointCount: int) =
        OperationChecks.bufferRowsColumns input rows channels "ShortConvolution"
        OperationChecks.bufferRowsColumns output rows channels "ShortConvolution"
        let length = int (int64 weight.Rows * int64 weight.Columns / int64 (max 1 channels))
        let w = singles weight (channels * length) "ShortConvolution"
        if int64 weight.Rows * int64 weight.Columns <> int64 channels * int64 length || length < 2 then
            invalidArg (nameof weight) $"ShortConvolution: weight of %d{int64 weight.Rows * int64 weight.Columns} values for %d{channels} channels"
        match taps with
        | ValueSome d -> OperationChecks.bufferRowsColumns d rows (heads * length) "ShortConvolution"
        | ValueNone -> ()
        if heads <= 0 || channels % heads <> 0 then invalidArg (nameof heads) $"ShortConvolution: %d{channels} channels in %d{heads} heads"
        let bank =
            match states with
            | :? CudaConvolutionStates as c -> c
            | other -> invalidArg (nameof states) $"Expected CUDA convolution states, got %s{other.GetType().Name}"
        OperationChecks.convolutionHistory states.FloatsPerSlot history stride channels (length - 1)
        if slots.Length < rows || positions.Length < rows || first.Length < rows then
            invalidArg (nameof slots) "ShortConvolution: fewer slots, positions or first rows than rows"
        if checkpointCount < 0 || checkpointRows.Length < checkpointCount || checkpointSlots.Length < checkpointCount then
            invalidArg (nameof checkpointCount) "ShortConvolution: fewer checkpoint rows or slots than checkpoints"
        gridRows rows "ShortConvolution"
        gridRows checkpointCount "ShortConvolution"
        backend.Bind()
        if rows > 0 then
            let tapView, tapStride = match taps with ValueSome d -> buffer d, d.Columns | ValueNone -> buffer input, 0
            let norm = 1.0f / MathF.Sqrt(float32 ((if taps.IsSome then 2 else 1) * length + 1))
            let args = ConvolutionArgs(length, channels / heads, tapStride, input.Columns, output.Columns, history, stride, states.FloatsPerSlot, norm, rows)
            let slotView, positionView, firstView = indices slots, indices positions, indices first
            kernels.Convolve.Value.Invoke(stream, Index2D(channels, rows), buffer output, buffer input, w, tapView, bank.View, slotView, positionView, firstView, args)
            // Checkpoints read the live histories before the sequences' are rewritten (stream order).
            if checkpointCount > 0 then
                kernels.Checkpoint.Value.Invoke(stream,
                    Index2D(channels, checkpointCount), buffer input, bank.View, slotView, positionView, firstView, indices checkpointRows, indices checkpointSlots, args)
            kernels.Remember.Value.Invoke(stream, Index2D(channels, rows), buffer input, bank.View, slotView, positionView, firstView, args)

    member _.MixDepth(outputs: IBuffer[], states: IBuffer, stride: int, count: int, current: IBuffer, queries: IWeight, rows: int) =
        let dim = current.Columns
        if queries.Columns <> dim || queries.Rows > outputs.Length then
            invalidArg (nameof queries) $"MixDepth: %d{queries.Rows} queries of %d{queries.Columns} for %d{outputs.Length} outputs of %d{dim}"
        let q = singles queries (queries.Rows * dim) "MixDepth"
        OperationChecks.depthStates states stride count rows dim
        OperationChecks.bufferRowsColumns current rows dim "MixDepth"
        for j in 0 .. queries.Rows - 1 do OperationChecks.bufferRowsColumns outputs.[j] rows dim "MixDepth"
        let outputViews = Array.init queries.Rows (fun j -> buffer outputs.[j])
        let stateView = buffer states
        let currentView = buffer current
        backend.Bind()
        if rows > 0 then
            for j in 0 .. queries.Rows - 1 do
                kernels.MixDepth.Value.Invoke(stream,
                    KernelConfig(Index1D(rows), Index1D(AttentionKernels.ReductionGroupSize), SharedMemoryConfig.RequestDynamic<float32>(count + 1)),
                    outputViews.[j], stateView, currentView, q.SubView(int64 (j * dim), int64 dim), count, stride, dim, outputs.[j].Columns, current.Columns)

    member _.RelativeAttention(output: IBuffer, q: IBuffer, r: IBuffer, sink: IBuffer, rows: int, pool: IKvPool, layer: int, attention: AttentionRows,
                               positions: IIndexBuffer, heads: int, relativeBias: IWeight, window: int) =
        let p =
            match pool with
            | :? CudaKvPool as c -> c
            | other -> invalidArg (nameof pool) $"Expected a CUDA KV pool, got %s{other.GetType().Name}"
        let headDim = pool.HeadDim
        let relative = relativeBias.Columns
        let bias = singles relativeBias (relativeBias.Rows * relative) "RelativeAttention"
        OperationChecks.bufferRowsColumns q rows (heads * headDim) "RelativeAttention"
        OperationChecks.bufferRowsColumns output rows (heads * headDim) "RelativeAttention"
        OperationChecks.bufferRowsColumns r rows (heads * relative) "RelativeAttention"
        OperationChecks.bufferRowsColumns sink rows heads "RelativeAttention"
        if heads % pool.KvHeads <> 0 then invalidArg (nameof heads) "RelativeAttention: query heads must be a multiple of KV heads"
        if headDim > AttentionKernels.MaxHeadDim then invalidArg (nameof pool) $"RelativeAttention: heads of %d{headDim} pass this device's %d{AttentionKernels.MaxHeadDim}"
        OperationChecks.kvLayer pool layer "RelativeAttention"
        if positions.Length < rows then invalidArg (nameof positions) "RelativeAttention: fewer positions than rows"
        if attention.TableOffsets.Length < rows then invalidArg (nameof attention) "RelativeAttention: fewer table offsets than rows"
        gridRows rows "RelativeAttention"
        backend.Bind()
        if rows > 0 then
            let args =
                RelativeAttentionArgs(p.Args layer, heads / pool.KvHeads, MathF.Sqrt(float32 headDim), q.Columns, output.Columns, r.Columns, sink.Columns,
                                      relative, relativeBias.Rows, window)
            kernels.RelativeAttention.[AttentionKernels.variant headDim].Value.Invoke(stream,
                KernelConfig(Index2D(AttentionKernels.groups pool.KvHeads (heads / pool.KvHeads), rows), Index2D(AttentionKernels.ReductionGroupSize, 1),
                             SharedMemoryConfig.RequestDynamic<float32>(AttentionKernels.partialFloats headDim (heads / pool.KvHeads))),
                buffer output, buffer q, buffer r, buffer sink, bias, p.Data, indices positions, indices attention.TableOffsets, indices attention.Tables, args)

    /// Compiles every kernel now (at load), so a step never waits for one and a kernel the device
    /// cannot run fails before the model is in use.
    member _.Warm() =
        backend.Bind()
        kernels.RmsNorm.Force() |> ignore
        kernels.ScaleRows.Force() |> ignore
        kernels.SigmoidGate.Force() |> ignore
        kernels.Tanh.Force() |> ignore
        kernels.Situ.Force() |> ignore
        kernels.Concatenate.Force() |> ignore
        kernels.Steer.Force() |> ignore
        kernels.ClipHeads.Force() |> ignore
        kernels.Convolve.Force() |> ignore
        kernels.Checkpoint.Force() |> ignore
        kernels.Remember.Force() |> ignore
        kernels.MixDepth.Force() |> ignore
        for kernel in kernels.RelativeAttention do kernel.Force() |> ignore

    interface IInklingOperations with
        member this.PlainNorm(output, x, rows, eps) = this.PlainNorm(output, x, rows, eps)
        member this.ScaleRows(x, rows, columns, factors) = this.ScaleRows(x, rows, columns, factors)
        member this.ClipHeads(x, rows, heads, width, scale, threshold) = this.ClipHeads(x, rows, heads, width, scale, threshold)
        member this.SigmoidGate(x, gate, rows, columns) = this.SigmoidGate(x, gate, rows, columns)
        member this.Situ(output, gateUp, rows, hidden, beta, linearBeta) = this.Situ(output, gateUp, rows, hidden, beta, linearBeta)
        member this.Tanh(x, rows, columns) = this.Tanh(x, rows, columns)
        member this.Concatenate(output, a, b, rows) = this.Concatenate(output, a, b, rows)
        member this.Steer(current, message, forget, gain, rows) = this.Steer(current, message, forget, gain, rows)
        member this.CopyRows(source, sourceRow, destination, destinationRow, rows) = this.CopyRows(source, sourceRow, destination, destinationRow, rows)
        member this.ClearRows(x, rows) = this.ClearRows(x, rows)
        member _.CreateStates(slots, floatsPerSlot) = new CudaConvolutionStates(backend, slots, floatsPerSlot) :> IConvolutionStates
        member this.ShortConvolution(output, input, rows, channels, weight, taps, heads, states, slots, history, stride, positions, first,
                                     checkpointRows, checkpointSlots, checkpointCount) =
            this.ShortConvolution(output, input, rows, channels, weight, taps, heads, states, slots, history, stride, positions, first,
                                  checkpointRows, checkpointSlots, checkpointCount)
        member this.MixDepth(outputs, states, stride, count, current, queries, rows) = this.MixDepth(outputs, states, stride, count, current, queries, rows)
        member this.RelativeAttention(output, q, r, sink, rows, pool, layer, attention, positions, heads, relativeBias, window) =
            this.RelativeAttention(output, q, r, sink, rows, pool, layer, attention, positions, heads, relativeBias, window)
        member _.Dispose() =
            if not disposed then
                disposed <- true
                backend.Bind()
                for b in ones.Values do b.Dispose()
                ones.Clear()
