namespace Llama3.Backend.Cuda

open System.Runtime.InteropServices

/// Scalar arguments of the RoPE kernel (packed: ILGPU passes structs by value).
[<Struct; StructLayout(LayoutKind.Sequential)>]
type RopeArgs =
    val NumHeads: int
    val NumKvHeads: int
    val HeadDim: int
    val Theta: float32
    /// 1 = NeoX (split halves), 0 = interleaved pairs.
    val NeoX: int
    val HasFactors: int
    /// Floats between consecutive rows of q and of k.
    val QStride: int
    val KStride: int

    new(numHeads, numKvHeads, headDim, theta, neox, hasFactors, qStride, kStride) =
        { NumHeads = numHeads
          NumKvHeads = numKvHeads
          HeadDim = headDim
          Theta = theta
          NeoX = neox
          HasFactors = hasFactors
          QStride = qStride
          KStride = kStride }

/// Geometry of one layer of a paged KV pool: a block is [layer][K|V][kv head][token][head dim].
[<Struct; StructLayout(LayoutKind.Sequential)>]
type PoolArgs =
    /// Floats per block (every layer, keys and values).
    val BlockFloats: int64
    /// Offset in a block of the key tile of KV head 0 of the layer (value tiles follow the keys).
    val LayerOffset: int
    val KvHeads: int
    val HeadDim: int
    val BlockShift: int
    val BlockMask: int
    /// Floats per block of the key summaries, and the offset of the layer's [kv head][min|max][dim].
    val SummaryFloats: int
    val SummaryOffset: int

    new(blockFloats, layerOffset, kvHeads, headDim, blockShift, blockMask, summaryFloats, summaryOffset) =
        { BlockFloats = blockFloats
          LayerOffset = layerOffset
          KvHeads = kvHeads
          HeadDim = headDim
          BlockShift = blockShift
          BlockMask = blockMask
          SummaryFloats = summaryFloats
          SummaryOffset = summaryOffset }

    /// Floats of one [token][head dim] tile.
    member a.Tile = (a.BlockMask + 1) * a.HeadDim

/// Scalar arguments of the paged attention kernel.
[<Struct; StructLayout(LayoutKind.Sequential)>]
type AttentionArgs =
    val Pool: PoolArgs
    val KvMul: int
    val SqrtHeadDim: float32
    val QStride: int
    val OutStride: int

    new(pool, kvMul, sqrtHeadDim, qStride, outStride) =
        { Pool = pool
          KvMul = kvMul
          SqrtHeadDim = sqrtHeadDim
          QStride = qStride
          OutStride = outStride }
