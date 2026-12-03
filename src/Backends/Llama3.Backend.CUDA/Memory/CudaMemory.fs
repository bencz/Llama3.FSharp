namespace Llama3.Backend.Cuda

open System
open ILGPU
open ILGPU.Runtime
open Llama3.Core

/// Row-major rows x columns activations in device memory: its own allocation (owner) or a view of a
/// group's (IComputeBackend.AllocateMany: no owner, the group releases it).
[<Sealed>]
type CudaBuffer(rows: int, columns: int, view: ArrayView<float32>, owner: IDisposable option) =
    new(rows, columns, buffer: MemoryBuffer1D<float32, Stride1D.Dense>) = new CudaBuffer(rows, columns, buffer.View.AsContiguous(), Some(buffer :> IDisposable))
    member _.View: ArrayView<float32> = view
    /// The device address of the view's first value, taken once (ILGPU's lookup allocates): what
    /// copies through the driver read (CudaDriver.copyToHost) and the float products read rows too
    /// long to stage from (DeviceIntrinsics.loadReadOnly).
    member val Address: nativeint = view.LoadEffectiveAddressAsPtr()
    interface IBuffer with
        member _.Rows = rows
        member _.Columns = columns
        member _.Dispose() = owner |> Option.iter (fun o -> o.Dispose())

/// Int32 indices in device memory, owning its allocation or a view of a group's (see CudaBuffer).
[<Sealed>]
type CudaIndexBuffer(view: ArrayView<int>, owner: IDisposable option) =
    new(buffer: MemoryBuffer1D<int, Stride1D.Dense>) = new CudaIndexBuffer(buffer.View.AsContiguous(), Some(buffer :> IDisposable))
    member _.View: ArrayView<int> = view
    interface IIndexBuffer with
        member _.Length = int view.Length
        member _.Dispose() = owner |> Option.iter (fun o -> o.Dispose())

/// A weight in device memory. Either owns its allocation (resident) or is a view into a
/// streaming slot (owner = None).
[<Sealed>]
type CudaWeight(name: string, dtype: GgmlType, rows: int, cols: int, bytes: ArrayView<byte>, owner: IDisposable option) =
    member _.Bytes = bytes
    member _.Singles: ArrayView<float32> = bytes.Cast<float32>()
    /// Word view consumed by the F16 / quantized kernels (all device layouts are 4-byte aligned).
    member _.Words: ArrayView<uint32> = bytes.Cast<uint32>()

    /// Non-owning view of rows [firstRow, firstRow + rowCount). Device rows are whole blocks, and
    /// whole 16-byte units for Q8_0, Q4_K and Q6_K (GpuLayout), so a row range is a contiguous,
    /// aligned byte range.
    member _.Slice(firstRow: int, rowCount: int) : CudaWeight =
        if firstRow < 0 || rowCount < 0 || firstRow + rowCount > rows then
            invalidArg (nameof rowCount) $"Rows [%d{firstRow}, %d{firstRow + rowCount}) outside '%s{name}' (%d{rows} rows)"
        let rowBytes = bytes.Length / int64 rows
        new CudaWeight(name, dtype, rowCount, cols, bytes.SubView(int64 firstRow * rowBytes, int64 rowCount * rowBytes), None)

    interface IWeight with
        member _.Name = name
        member _.Type = dtype
        member _.Rows = rows
        member _.Columns = cols
        member _.SizeInBytes = bytes.LengthInBytes
        member _.Dispose() =
            match owner with
            | Some o -> o.Dispose() // MemoryBuffer.Dispose is idempotent
            | None -> ()

/// Paged keys and values in device memory, one allocation: block b starts at b * BlockFloats and
/// holds [layer][K|V][kv head][token][head dim]; key summaries, when kept, are a second allocation
/// of [block][layer][kv head][min|max][head dim].
[<Sealed>]
type CudaKvPool(accelerator: Accelerator, blocks: int, blockSize: int, layers: int, kvHeads: int, headDim: int, keySummaries: bool) =
    do if blocks <= 0 then invalidArg (nameof blocks) "A KV pool needs positive sizes"
    let layout = KvBlockLayout.Create(blockSize, layers, kvHeads, headDim)
    // Offsets inside a block (and inside a block's summaries) are 32-bit in the kernels.
    do if layout.BlockFloats > int64 Int32.MaxValue then invalidArg (nameof blockSize) "One block exceeds 32-bit offsets"
    let blockFloats = layout.BlockFloats
    let summaryFloats = int layout.SummaryFloats
    let data = accelerator.Allocate1D<float32>(int64 blocks * blockFloats)
    let summaries =
        try accelerator.Allocate1D<float32>(if keySummaries then int64 blocks * int64 summaryFloats else 1L)
        with _ ->
            data.Dispose()
            reraise ()
    let mutable disposed = false
    /// Bytes of the keys-and-values allocation and of the summaries' (one float when none kept).
    member _.DataBytes = data.LengthInBytes
    member _.SummaryBytes = summaries.LengthInBytes
    member _.Data: ArrayView<float32> = data.View.AsContiguous()
    member _.Summaries: ArrayView<float32> = summaries.View.AsContiguous()
    member _.BlockFloats = blockFloats
    member _.SummaryFloats = summaryFloats

    /// Kernel geometry of pool layer <paramref name="layer"/>.
    member _.Args(layer: int) =
        PoolArgs(
            blockFloats,
            int (layout.Tile(layer, 0, 0)),
            kvHeads,
            headDim,
            System.Numerics.BitOperations.Log2(uint blockSize),
            blockSize - 1,
            summaryFloats,
            int (layout.Summary(layer, 0)))

    interface IKvPool with
        member _.Blocks = blocks
        member _.BlockSize = blockSize
        member _.Layers = layers
        member _.KvHeads = kvHeads
        member _.HeadDim = headDim
        member _.HasKeySummaries = keySummaries
        member _.SizeInBytes = data.LengthInBytes + (if keySummaries then summaries.LengthInBytes else 0L)
        member _.Dispose() =
            if not disposed then
                disposed <- true
                data.Dispose()
                summaries.Dispose()
