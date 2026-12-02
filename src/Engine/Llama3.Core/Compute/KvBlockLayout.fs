namespace Llama3.Core

open System

/// The layout of a block of a paged KV pool (IKvPool), the same on every backend and in the host
/// copies of ReadBlocks and WriteBlocks: a block holds, for each pool layer, K then V, and for each
/// KV head a [token][head dim] tile; its key summaries hold, for each pool layer and KV head, the
/// minimum then the maximum of each dimension. Offsets and sizes are in floats. Create validates the
/// sizes; Of trusts a pool, which was made from validated sizes.
[<Struct; NoComparison>]
type KvBlockLayout =
    { BlockSize: int
      Layers: int
      KvHeads: int
      HeadDim: int }

    /// The layout of <paramref name="blockSize"/>-token blocks of <paramref name="layers"/> layers
    /// of <paramref name="kvHeads"/> heads of <paramref name="headDim"/> dimensions.
    /// ArgumentException unless the sizes are positive, the block size a power of two and a block's
    /// floats an int64.
    static member Create(blockSize: int, layers: int, kvHeads: int, headDim: int) =
        if layers <= 0 then invalidArg (nameof layers) "A KV pool needs a positive layer count"
        if kvHeads <= 0 then invalidArg (nameof kvHeads) "A KV pool needs a positive KV head count"
        if headDim <= 0 then invalidArg (nameof headDim) "A KV pool needs a positive head size"
        if blockSize <= 0 || blockSize &&& (blockSize - 1) <> 0 then invalidArg (nameof blockSize) "Block size must be a positive power of two"
        let floats = Int128.op_Implicit layers * Int128.op_Implicit 2 * Int128.op_Implicit kvHeads * Int128.op_Implicit blockSize * Int128.op_Implicit headDim
        if floats > Int128.op_Implicit Int64.MaxValue then invalidArg (nameof blockSize) "One block holds more floats than an int64 counts"
        { BlockSize = blockSize; Layers = layers; KvHeads = kvHeads; HeadDim = headDim }

    /// The layout of <paramref name="pool"/>'s blocks.
    static member Of(pool: IKvPool) =
        { BlockSize = pool.BlockSize; Layers = pool.Layers; KvHeads = pool.KvHeads; HeadDim = pool.HeadDim }

    /// Floats of a [token][head dim] tile.
    member l.TileFloats = int64 l.BlockSize * int64 l.HeadDim

    /// Floats of a block.
    member l.BlockFloats = int64 l.Layers * 2L * int64 l.KvHeads * l.TileFloats

    /// Floats of a block's key summaries.
    member l.SummaryFloats = int64 l.Layers * int64 l.KvHeads * 2L * int64 l.HeadDim

    /// Offset in a block of the tile of (<paramref name="layer"/>, K = 0 or V = 1,
    /// <paramref name="head"/>).
    member l.Tile(layer: int, kind: int, head: int) = ((int64 layer * 2L + int64 kind) * int64 l.KvHeads + int64 head) * l.TileFloats

    /// Offset in a block's summaries of the [min|max][head dim] pair of (<paramref name="layer"/>,
    /// <paramref name="head"/>).
    member l.Summary(layer: int, head: int) = (int64 layer * int64 l.KvHeads + int64 head) * 2L * int64 l.HeadDim

    /// Floats of one block in a host copy: the block, then (after all the blocks copied) its
    /// summaries when the pool keeps them.
    member l.HostFloats(summaries: bool) = l.BlockFloats + (if summaries then l.SummaryFloats else 0L)
