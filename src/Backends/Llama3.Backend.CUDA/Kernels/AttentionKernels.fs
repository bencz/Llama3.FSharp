namespace Llama3.Backend.Cuda

open ILGPU
open ILGPU.Algorithms

/// Normalisation and attention (explicitly grouped kernels with group-wide reductions).
/// Every kernel is a curried module function: it compiles to a plain static method, which F# 11
/// binds directly to a delegate (no closure): the form ILGPU compiles to PTX. The project disables
/// F# tail calls, whose IL prefix ILGPU rejects.
[<RequireQualifiedAccess>]
module AttentionKernels =

    /// Group size of the reduction kernels (RMSNorm, attention); also the largest head size the
    /// attention kernel serves (one thread per dimension of the value mix).
    [<Literal>]
    let ReductionGroupSize = 256

    /// One group per row (grid = rows): output[t] = weight * (x[t] * rsqrt(mean(x[t]^2) + eps)).
    let rmsNorm (output: ArrayView<float32>) (x: ArrayView<float32>) (weight: ArrayView<float32>) (size: int) (eps: float32) (xStride: int) (outStride: int) =
        let shared = SharedMemory.Allocate<float32>(32)
        let tid = Group.IdxX
        let xRow = int64 Grid.IdxX * int64 xStride
        let oRow = int64 Grid.IdxX * int64 outStride
        let mutable ss = 0.0f
        let mutable i = tid
        while i < size do
            let v = x.[xRow + int64 i]
            ss <- ss + v * v
            i <- i + Group.DimX
        let total = DeviceMath.groupSum ss shared
        let scale = 1.0f / XMath.Sqrt(total / float32 size + eps)
        i <- tid
        while i < size do
            output.[oRow + int64 i] <- weight.[i] * (scale * x.[xRow + int64 i])
            i <- i + Group.DimX

    /// One warp per (head, row) (grid = heads x rows, group = 32), in place.
    let headRmsNorm (x: ArrayView<float32>) (weight: ArrayView<float32>) (headDim: int) (eps: float32) (stride: int) =
        let offset = int64 Grid.IdxY * int64 stride + int64 (Grid.IdxX * headDim)
        let lane = Warp.LaneIdx
        let mutable ss = 0.0f
        let mutable i = lane
        while i < headDim do
            let v = x.[offset + int64 i]
            ss <- ss + v * v
            i <- i + 32
        let total = DeviceMath.warpAllSum ss
        let scale = 1.0f / XMath.Sqrt(total / float32 headDim + eps)
        i <- lane
        while i < headDim do
            x.[offset + int64 i] <- weight.[i] * (scale * x.[offset + int64 i])
            i <- i + 32

    /// Head sizes the attention kernel serves: at most 8 dimensions per lane.
    [<Literal>]
    let MaxHeadDim = 256

    /// Positions scored per tile of the attention kernel (4 per warp of a 256-thread group).
    [<Literal>]
    let AttentionTile = 32

    /// Dimension d = lane + 32 j of the head is owned by lane <paramref name="lane"/>; it exists
    /// when below <paramref name="headDim"/>.
    let private owns (lane: int) (j: int) (headDim: int) = lane + 32 * j < headDim

    /// The lane's dimensions of row <paramref name="at"/> (0 for dimensions past the head).
    let private load (pool: ArrayView<float32>) (at: int64) (lane: int) (j: int) (headDim: int) =
        if owns lane j headDim then pool.[at + int64 (lane + 32 * j)] else 0.0f

    /// One group per (query head, row) over the row's positions in the paged pool, with an online
    /// softmax in tiles of <c>AttentionTile</c> positions. Each lane holds its dimensions of q in
    /// registers (d = lane + 32 j); the warps score the tile (a warp reduction per position), warp 0
    /// turns the scores into weights against the running maximum (one exponential per position),
    /// the tile's sum and the rescaling factor; then each warp rescales its partial value mix and
    /// adds its positions of the tile (lanes over dimensions, one coalesced read per value row).
    /// The partials are summed in warp order at the end. Every value of a row depends only on that
    /// row, its length and its block table: a row computes the same bits alone or in any batch. No
    /// score buffer, so the context length is bounded only by the block table. Dynamic shared
    /// memory: one partial per warp. GQA: head h reads KV head h / KvMul.
    let attention
        (output: ArrayView<float32>) (q: ArrayView<float32>) (pool: ArrayView<float32>)
        (offsets: ArrayView<int>) (lengths: ArrayView<int>) (tables: ArrayView<int>) (args: AttentionArgs) =
        // [0, 32): scores then weights of the tile; 32: rescaling factor; 33: sum of the weights.
        let shared = SharedMemory.Allocate<float32>(AttentionTile + 2)
        let partials = SharedMemory.GetDynamic<float32>()
        let h = Grid.IdxX
        let t = Grid.IdxY
        let tid = Group.IdxX
        let lane = Warp.LaneIdx
        let warp = Warp.WarpIdx
        let warps = Group.DimX / 32
        let p = args.Pool
        let headDim = p.HeadDim
        let tile = p.Tile
        let kvHead = h / args.KvMul
        let keyTile = int64 p.LayerOffset + int64 (kvHead * tile)
        let valueTile = keyTile + int64 p.KvHeads * int64 tile
        let qOff = int64 t * int64 args.QStride + int64 (h * headDim)
        let q0 = load q qOff lane 0 headDim
        let q1 = load q qOff lane 1 headDim
        let q2 = load q qOff lane 2 headDim
        let q3 = load q qOff lane 3 headDim
        let q4 = load q qOff lane 4 headDim
        let q5 = load q qOff lane 5 headDim
        let q6 = load q qOff lane 6 headDim
        let q7 = load q qOff lane 7 headDim
        let length = lengths.[t]
        let table = offsets.[t]
        let mutable maxScore = -3.402823466e38f
        let mutable sum = 0.0f
        let mutable a0 = 0.0f
        let mutable a1 = 0.0f
        let mutable a2 = 0.0f
        let mutable a3 = 0.0f
        let mutable a4 = 0.0f
        let mutable a5 = 0.0f
        let mutable a6 = 0.0f
        let mutable a7 = 0.0f
        let mutable start = 0
        while start < length do
            let count = if length - start < AttentionTile then length - start else AttentionTile
            // Scores: warp w takes positions w, w + warps, ... of the tile.
            let mutable i = warp
            while i < count do
                let pos = start + i
                let at = int64 tables.[table + (pos >>> p.BlockShift)] * p.BlockFloats + keyTile + int64 ((pos &&& p.BlockMask) * headDim)
                let s =
                    q0 * load pool at lane 0 headDim + q1 * load pool at lane 1 headDim
                    + q2 * load pool at lane 2 headDim + q3 * load pool at lane 3 headDim
                    + q4 * load pool at lane 4 headDim + q5 * load pool at lane 5 headDim
                    + q6 * load pool at lane 6 headDim + q7 * load pool at lane 7 headDim
                let score = DeviceMath.warpAllSum s
                if lane = 0 then shared.[i] <- score / args.SqrtHeadDim
                i <- i + warps
            Group.Barrier()
            // Weights, their sum and the rescaling factor: warp 0, one lane per position.
            if warp = 0 then
                let score = if lane < count then shared.[lane] else -3.402823466e38f
                let tileMax = DeviceMath.warpAllMax score
                let newMax = if tileMax > maxScore then tileMax else maxScore
                let e = if lane < count then XMath.Exp(score - newMax) else 0.0f
                let tileSum = DeviceMath.warpAllSum e
                if lane < count then shared.[lane] <- e
                if lane = 0 then
                    shared.[AttentionTile] <- XMath.Exp(maxScore - newMax)
                    shared.[AttentionTile + 1] <- tileSum
                // Only warp 0 needs the running maximum.
                maxScore <- newMax
            Group.Barrier()
            let correction = shared.[AttentionTile]
            sum <- sum * correction + shared.[AttentionTile + 1]
            a0 <- a0 * correction
            a1 <- a1 * correction
            a2 <- a2 * correction
            a3 <- a3 * correction
            a4 <- a4 * correction
            a5 <- a5 * correction
            a6 <- a6 * correction
            a7 <- a7 * correction
            i <- warp
            while i < count do
                let pos = start + i
                let at = int64 tables.[table + (pos >>> p.BlockShift)] * p.BlockFloats + valueTile + int64 ((pos &&& p.BlockMask) * headDim)
                let weight = shared.[i]
                a0 <- a0 + weight * load pool at lane 0 headDim
                a1 <- a1 + weight * load pool at lane 1 headDim
                a2 <- a2 + weight * load pool at lane 2 headDim
                a3 <- a3 + weight * load pool at lane 3 headDim
                a4 <- a4 + weight * load pool at lane 4 headDim
                a5 <- a5 + weight * load pool at lane 5 headDim
                a6 <- a6 + weight * load pool at lane 6 headDim
                a7 <- a7 + weight * load pool at lane 7 headDim
                i <- i + warps
            Group.Barrier()
            start <- start + AttentionTile
        let o = warp * headDim + lane
        if owns lane 0 headDim then partials.[o] <- a0
        if owns lane 1 headDim then partials.[o + 32] <- a1
        if owns lane 2 headDim then partials.[o + 64] <- a2
        if owns lane 3 headDim then partials.[o + 96] <- a3
        if owns lane 4 headDim then partials.[o + 128] <- a4
        if owns lane 5 headDim then partials.[o + 160] <- a5
        if owns lane 6 headDim then partials.[o + 192] <- a6
        if owns lane 7 headDim then partials.[o + 224] <- a7
        Group.Barrier()
        if tid < headDim then
            let mutable acc = 0.0f
            for w in 0 .. warps - 1 do
                acc <- acc + partials.[w * headDim + tid]
            output.[int64 t * int64 args.OutStride + int64 (h * headDim + tid)] <- acc / sum
