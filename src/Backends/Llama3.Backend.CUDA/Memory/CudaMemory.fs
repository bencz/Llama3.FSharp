namespace Llama3.Backend.Cuda

open System
open ILGPU
open ILGPU.Runtime
open Llama3.Core

/// Row-major rows x columns activations in device memory.
[<Sealed>]
type CudaBuffer(rows: int, columns: int, buffer: MemoryBuffer1D<float32, Stride1D.Dense>) =
    member _.View: ArrayView<float32> = buffer.View.AsContiguous()
    interface IBuffer with
        member _.Rows = rows
        member _.Columns = columns
        member _.Dispose() = buffer.Dispose()

[<Sealed>]
type CudaIndexBuffer(buffer: MemoryBuffer1D<int, Stride1D.Dense>) =
    member _.View: ArrayView<int> = buffer.View.AsContiguous()
    interface IIndexBuffer with
        member _.Length = int buffer.Length
        member _.Dispose() = buffer.Dispose()

/// A weight in device memory. Either owns its allocation (resident) or is a view into a
/// streaming slot (owner = None).
[<Sealed>]
type CudaWeight(name: string, dtype: GgmlType, rows: int, cols: int, bytes: ArrayView<byte>, owner: IDisposable option) =
    member _.Bytes = bytes
    member _.Singles: ArrayView<float32> = bytes.Cast<float32>()
    /// Word view consumed by the F16 / quantized kernels (all device layouts are 4-byte aligned).
    member _.Words: ArrayView<uint32> = bytes.Cast<uint32>()

    /// Non-owning view of rows [firstRow, firstRow + rowCount). Device rows are whole blocks
    /// (padded layouts pad per block), so a row range is a contiguous, word-aligned byte range.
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
    do
        if blocks <= 0 || layers <= 0 || kvHeads <= 0 || headDim <= 0 then invalidArg (nameof blocks) "A KV pool needs positive sizes"
        if blockSize <= 0 || blockSize &&& (blockSize - 1) <> 0 then invalidArg (nameof blockSize) "Block size must be a positive power of two"
        // Offsets inside a block (and inside a block's summaries) are 32-bit in the kernels.
        if int64 layers * 2L * int64 kvHeads * int64 blockSize * int64 headDim > int64 Int32.MaxValue then
            invalidArg (nameof blockSize) "One block exceeds 32-bit offsets"
    let blockFloats = int64 layers * 2L * int64 kvHeads * int64 blockSize * int64 headDim
    let summaryFloats = layers * kvHeads * 2 * headDim
    let data = accelerator.Allocate1D<float32>(int64 blocks * blockFloats)
    let summaries =
        try accelerator.Allocate1D<float32>(if keySummaries then int64 blocks * int64 summaryFloats else 1L)
        with _ ->
            data.Dispose()
            reraise ()
    let mutable disposed = false
    member _.Data: ArrayView<float32> = data.View.AsContiguous()
    member _.Summaries: ArrayView<float32> = summaries.View.AsContiguous()
    member _.BlockFloats = blockFloats
    member _.SummaryFloats = summaryFloats

    /// Kernel geometry of pool layer <paramref name="layer"/>.
    member _.Args(layer: int) =
        PoolArgs(
            blockFloats,
            layer * 2 * kvHeads * blockSize * headDim,
            kvHeads,
            headDim,
            System.Numerics.BitOperations.Log2(uint blockSize),
            blockSize - 1,
            summaryFloats,
            layer * kvHeads * 2 * headDim)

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
