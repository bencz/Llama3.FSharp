namespace Llama3.Backend.Cpu

open System
open Llama3.Core

/// Row-major rows x columns activations on the host.
[<Sealed>]
type CpuBuffer(rows: int, columns: int) =
    let data = Array.zeroCreate<float32> (rows * columns)
    member _.Data = data
    member _.Row(t: int) = Span<float32>(data, t * columns, columns)
    interface IBuffer with
        member _.Rows = rows
        member _.Columns = columns
        member _.Dispose() = ()

[<Sealed>]
type CpuIndexBuffer(length: int) =
    member val Data = Array.zeroCreate<int> length
    interface IIndexBuffer with
        member _.Length = length
        member _.Dispose() = ()

/// Weights stay in the host tensor (zero copy). A weight may cover only a row range of its tensor
/// (an expert of a stacked MoE tensor).
[<Sealed>]
type CpuWeight(tensor: HostTensor, firstRow: int, rowCount: int) =
    do
        if firstRow < 0 || rowCount < 0 || firstRow + rowCount > tensor.Rows then
            invalidArg (nameof rowCount) $"Rows [%d{firstRow}, %d{firstRow + rowCount}) outside '%s{tensor.Name}' (%d{tensor.Rows} rows)"

    new(tensor: HostTensor) = new CpuWeight(tensor, 0, tensor.Rows)

    member _.Tensor = tensor
    member _.FirstRow = firstRow
    member _.RowCount = rowCount

    interface IWeight with
        member _.Name = tensor.Name
        member _.Type = tensor.Type
        member _.Rows = rowCount
        member _.Columns = tensor.Columns
        member _.SizeInBytes = int64 rowCount * int64 tensor.RowBytes
        member _.Dispose() = ()

/// Paged keys and values on the host: one array per block, [layer][K|V][kv head][token][head dim],
/// so a pool is not limited by the largest array and copying a block is one array copy. Key
/// summaries are one array per block, [layer][kv head][min|max][head dim].
[<Sealed>]
type CpuKvPool(blocks: int, blockSize: int, layers: int, kvHeads: int, headDim: int, keySummaries: bool) =
    do
        if blocks <= 0 || layers <= 0 || kvHeads <= 0 || headDim <= 0 then invalidArg (nameof blocks) "A KV pool needs positive sizes"
        if blockSize <= 0 || blockSize &&& (blockSize - 1) <> 0 then invalidArg (nameof blockSize) "Block size must be a positive power of two"
        if int64 layers * 2L * int64 kvHeads * int64 blockSize * int64 headDim > int64 Array.MaxLength then
            invalidArg (nameof blockSize) "One block exceeds the largest array"
    let tile = blockSize * headDim
    let blockFloats = layers * 2 * kvHeads * tile
    let summaryFloats = layers * kvHeads * 2 * headDim
    let data = Array.init blocks (fun _ -> Array.zeroCreate<float32> blockFloats)
    let summaries = if keySummaries then Array.init blocks (fun _ -> Array.zeroCreate<float32> summaryFloats) else Array.empty
    member _.Data = data
    member _.Summaries = summaries
    /// Offset in a block's array of the [token][head dim] tile of (layer, K or V, kv head).
    member _.Tile(layer: int, kind: int, head: int) = ((layer * 2 + kind) * kvHeads + head) * tile
    /// Offset in a block's summary array of the [min|max][head dim] pair of (layer, kv head).
    member _.Summary(layer: int, head: int) = (layer * kvHeads + head) * 2 * headDim
    interface IKvPool with
        member _.Blocks = blocks
        member _.BlockSize = blockSize
        member _.Layers = layers
        member _.KvHeads = kvHeads
        member _.HeadDim = headDim
        member _.HasKeySummaries = keySummaries
        member _.SizeInBytes = int64 blocks * int64 (blockFloats + (if keySummaries then summaryFloats else 0)) * 4L
        member _.Dispose() = ()

/// The CPU types behind the backend interfaces, taken from the arguments every CPU operation
/// receives (CpuBackend and InklingOperations): a value of another backend is refused
/// (ArgumentException) instead of misread.
module internal CpuArgs =
    let buffer (b: IBuffer) =
        match b with
        | :? CpuBuffer as c -> c
        | other -> invalidArg (nameof b) $"Expected a CPU buffer, got %s{other.GetType().Name}"

    let indices (b: IIndexBuffer) =
        match b with
        | :? CpuIndexBuffer as c -> c.Data
        | other -> invalidArg (nameof b) $"Expected a CPU index buffer, got %s{other.GetType().Name}"

    let weight (w: IWeight) =
        match w with
        | :? CpuWeight as c -> c
        | other -> invalidArg (nameof w) $"Expected a CPU weight, got %s{other.GetType().Name}"

    let kvPool (p: IKvPool) =
        match p with
        | :? CpuKvPool as k -> k
        | other -> invalidArg (nameof p) $"Expected a CPU KV pool, got %s{other.GetType().Name}"

    /// The values of an F32 weight (its row range).
    let singles (w: IWeight) : ReadOnlySpan<float32> =
        let c = weight w
        if c.Tensor.Type <> GgmlType.F32 then invalidArg (nameof w) $"'%s{c.Tensor.Name}' must be F32, it is %A{c.Tensor.Type}"
        c.Tensor.AsSingles().Slice(c.FirstRow * c.Tensor.Columns, c.RowCount * c.Tensor.Columns)

    /// A whole F32 weight's tensor (every row).
    let wholeF32 (w: IWeight) =
        match w with
        | :? CpuWeight as c when c.Tensor.Type = GgmlType.F32 && c.FirstRow = 0 && c.RowCount = c.Tensor.Rows -> c.Tensor
        | _ -> invalidArg (nameof w) "Expected a whole F32 CPU weight"

    /// The first <paramref name="rows"/> rows of <paramref name="b"/> exist.
    let checkRows (b: IBuffer) (rows: int) (what: string) =
        if rows < 0 || rows > b.Rows then raise (ArgumentOutOfRangeException(what, rows, $"%s{what}: %d{rows} rows of a buffer of %d{b.Rows}"))

    /// The first <paramref name="rows"/> rows of <paramref name="b"/> exist and hold
    /// <paramref name="columns"/> columns.
    let checkRowsColumns (b: IBuffer) (rows: int) (columns: int) (what: string) =
        if rows < 0 || rows > b.Rows then raise (ArgumentOutOfRangeException(what, rows, $"%s{what}: %d{rows} rows of a buffer of %d{b.Rows}"))
        if columns > b.Columns then raise (ArgumentOutOfRangeException(what, columns, $"%s{what}: %d{columns} columns of rows of %d{b.Columns}"))
