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

    /// Query heads one group of the attention kernels serves: up to this many of one KV head's
    /// KvMul query heads share every key and value row the group loads. The kernels are unrolled
    /// over exactly this many heads (registers per head), and warp h runs head h's softmax, so it
    /// is no tuning knob: it stays at most ReductionGroupSize / 32 and changes with the kernels.
    [<Literal>]
    let HeadsPerGroup = 4

    /// Groups of the attention kernels per row: KV heads times ceil(KvMul / HeadsPerGroup).
    let groups (kvHeads: int) (kvMul: int) = kvHeads * ((kvMul + HeadsPerGroup - 1) / HeadsPerGroup)

    /// The attention kernel variant (0, 1, 2: up to 64, 128, MaxHeadDim dimensions) serving heads
    /// of <paramref name="headDim"/>: the one holding the fewest 32-lane slots.
    let variant (headDim: int) = if headDim <= 64 then 0 elif headDim <= 128 then 1 else 2

    /// Dynamic shared memory (floats) of an attention kernel group: one partial per warp and
    /// dimension of each head a group serves (min(HeadsPerGroup, KvMul): the kernels index the
    /// partials of present heads only).
    let partialFloats (headDim: int) (kvMul: int) = min HeadsPerGroup kvMul * (ReductionGroupSize / 32) * headDim

    /// Whether this lane owns dimension slot j (dimension lane + 32 j) of a head: j below the
    /// kernel's slots (a literal of its variant) and the dimension below headDim.
    let inline internal holds (lane: int) (j: int) (slots: int) (headDim: int) = j < slots && lane + 32 * j < headDim

    /// Slot j of a key or value row for this lane (0 where the lane does not hold it).
    let inline internal loadSlot (pool: ArrayView<float32>) (at: int64) (lane: int) (j: int) (slots: int) (headDim: int) =
        if holds lane j slots headDim then pool.[at + int64 (lane + 32 * j)] else 0.0f

    /// Slot j of a query head for this lane (0 where the lane does not hold it, or past the group's
    /// heads).
    let inline internal loadQuery (q: ArrayView<float32>) (at: int64) (lane: int) (j: int) (slots: int) (headDim: int) (present: bool) =
        if present && holds lane j slots headDim then q.[at + int64 (lane + 32 * j)] else 0.0f

    /// One group per (KV head, up to HeadsPerGroup of its query heads, row) over the row's
    /// positions in the paged pool, with an online softmax in tiles of <c>AttentionTile</c>
    /// positions; every key and value row is loaded once for all the group's heads (grid: groups
    /// kvHeads KvMul x rows). Each lane holds its dimensions of every head's q in registers
    /// (d = lane + 32 j, j below slots); the warps score the tile (per head, a warp reduction per
    /// position), warp h turns head h's scores into weights against its running maximum (one
    /// exponential per position), the tile's sum and the rescaling factor; then each warp rescales
    /// its partial value mixes and adds its positions of the tile (lanes over dimensions, one
    /// coalesced read per value row). The partials are summed in warp order at the end. A head's
    /// value depends only on its row, the row's length and block table, never on the other heads of
    /// its group: a row computes the same bits alone or in any batch. No score buffer, so the
    /// context length is bounded only by the block table. slots: the 32-lane slots of a head the
    /// variant holds; it serves heads with headDim <= 32 * slots (variant picks it). Dynamic shared
    /// memory: partialFloats.
    let inline private attentionHeads (slots: int)
        (output: ArrayView<float32>) (q: ArrayView<float32>) (pool: ArrayView<float32>)
        (offsets: ArrayView<int>) (lengths: ArrayView<int>) (tables: ArrayView<int>) (args: AttentionArgs) =
        // Head h's scores, then weights, of the tile at [h * AttentionTile, + AttentionTile); then the
        // heads' rescaling factors and the tiles' sums of weights.
        let shared = SharedMemory.Allocate<float32>(HeadsPerGroup * (AttentionTile + 2))
        let factors = HeadsPerGroup * AttentionTile
        let sums = factors + HeadsPerGroup
        let partials = SharedMemory.GetDynamic<float32>()
        let groupsPerHead = (args.KvMul + HeadsPerGroup - 1) / HeadsPerGroup
        let kvHead = Grid.IdxX / groupsPerHead
        let firstHead = kvHead * args.KvMul + (Grid.IdxX - kvHead * groupsPerHead) * HeadsPerGroup
        let heads = min HeadsPerGroup (kvHead * args.KvMul + args.KvMul - firstHead)
        let t = Grid.IdxY
        let tid = Group.IdxX
        let lane = Warp.LaneIdx
        let warp = Warp.WarpIdx
        let warps = Group.DimX / 32
        let p = args.Pool
        let headDim = p.HeadDim
        let tile = p.Tile
        let keyTile = int64 p.LayerOffset + int64 (kvHead * tile)
        let valueTile = keyTile + int64 p.KvHeads * int64 tile
        let qRow = int64 t * int64 args.QStride
        let present0 = heads > 0
        let qOff0 = qRow + int64 ((firstHead + 0) * headDim)
        let q0_0 = loadQuery q qOff0 lane 0 slots headDim present0
        let q0_1 = loadQuery q qOff0 lane 1 slots headDim present0
        let q0_2 = loadQuery q qOff0 lane 2 slots headDim present0
        let q0_3 = loadQuery q qOff0 lane 3 slots headDim present0
        let q0_4 = loadQuery q qOff0 lane 4 slots headDim present0
        let q0_5 = loadQuery q qOff0 lane 5 slots headDim present0
        let q0_6 = loadQuery q qOff0 lane 6 slots headDim present0
        let q0_7 = loadQuery q qOff0 lane 7 slots headDim present0
        let present1 = heads > 1
        let qOff1 = qRow + int64 ((firstHead + 1) * headDim)
        let q1_0 = loadQuery q qOff1 lane 0 slots headDim present1
        let q1_1 = loadQuery q qOff1 lane 1 slots headDim present1
        let q1_2 = loadQuery q qOff1 lane 2 slots headDim present1
        let q1_3 = loadQuery q qOff1 lane 3 slots headDim present1
        let q1_4 = loadQuery q qOff1 lane 4 slots headDim present1
        let q1_5 = loadQuery q qOff1 lane 5 slots headDim present1
        let q1_6 = loadQuery q qOff1 lane 6 slots headDim present1
        let q1_7 = loadQuery q qOff1 lane 7 slots headDim present1
        let present2 = heads > 2
        let qOff2 = qRow + int64 ((firstHead + 2) * headDim)
        let q2_0 = loadQuery q qOff2 lane 0 slots headDim present2
        let q2_1 = loadQuery q qOff2 lane 1 slots headDim present2
        let q2_2 = loadQuery q qOff2 lane 2 slots headDim present2
        let q2_3 = loadQuery q qOff2 lane 3 slots headDim present2
        let q2_4 = loadQuery q qOff2 lane 4 slots headDim present2
        let q2_5 = loadQuery q qOff2 lane 5 slots headDim present2
        let q2_6 = loadQuery q qOff2 lane 6 slots headDim present2
        let q2_7 = loadQuery q qOff2 lane 7 slots headDim present2
        let present3 = heads > 3
        let qOff3 = qRow + int64 ((firstHead + 3) * headDim)
        let q3_0 = loadQuery q qOff3 lane 0 slots headDim present3
        let q3_1 = loadQuery q qOff3 lane 1 slots headDim present3
        let q3_2 = loadQuery q qOff3 lane 2 slots headDim present3
        let q3_3 = loadQuery q qOff3 lane 3 slots headDim present3
        let q3_4 = loadQuery q qOff3 lane 4 slots headDim present3
        let q3_5 = loadQuery q qOff3 lane 5 slots headDim present3
        let q3_6 = loadQuery q qOff3 lane 6 slots headDim present3
        let q3_7 = loadQuery q qOff3 lane 7 slots headDim present3
        let length = lengths.[t]
        let table = offsets.[t]
        let mutable maxScore0 = -3.402823466e38f
        let mutable sum0 = 0.0f
        let mutable a0_0 = 0.0f
        let mutable a0_1 = 0.0f
        let mutable a0_2 = 0.0f
        let mutable a0_3 = 0.0f
        let mutable a0_4 = 0.0f
        let mutable a0_5 = 0.0f
        let mutable a0_6 = 0.0f
        let mutable a0_7 = 0.0f
        let mutable maxScore1 = -3.402823466e38f
        let mutable sum1 = 0.0f
        let mutable a1_0 = 0.0f
        let mutable a1_1 = 0.0f
        let mutable a1_2 = 0.0f
        let mutable a1_3 = 0.0f
        let mutable a1_4 = 0.0f
        let mutable a1_5 = 0.0f
        let mutable a1_6 = 0.0f
        let mutable a1_7 = 0.0f
        let mutable maxScore2 = -3.402823466e38f
        let mutable sum2 = 0.0f
        let mutable a2_0 = 0.0f
        let mutable a2_1 = 0.0f
        let mutable a2_2 = 0.0f
        let mutable a2_3 = 0.0f
        let mutable a2_4 = 0.0f
        let mutable a2_5 = 0.0f
        let mutable a2_6 = 0.0f
        let mutable a2_7 = 0.0f
        let mutable maxScore3 = -3.402823466e38f
        let mutable sum3 = 0.0f
        let mutable a3_0 = 0.0f
        let mutable a3_1 = 0.0f
        let mutable a3_2 = 0.0f
        let mutable a3_3 = 0.0f
        let mutable a3_4 = 0.0f
        let mutable a3_5 = 0.0f
        let mutable a3_6 = 0.0f
        let mutable a3_7 = 0.0f
        let mutable start = 0
        while start < length do
            let count = if length - start < AttentionTile then length - start else AttentionTile
            // Scores: warp w takes positions w, w + warps, ... of the tile, each key row loaded once
            // for every head of the group.
            let mutable i = warp
            while i < count do
                let pos = start + i
                let at = int64 tables.[table + (pos >>> p.BlockShift)] * p.BlockFloats + keyTile + int64 ((pos &&& p.BlockMask) * headDim)
                let k0 = loadSlot pool at lane 0 slots headDim
                let k1 = loadSlot pool at lane 1 slots headDim
                let k2 = loadSlot pool at lane 2 slots headDim
                let k3 = loadSlot pool at lane 3 slots headDim
                let k4 = loadSlot pool at lane 4 slots headDim
                let k5 = loadSlot pool at lane 5 slots headDim
                let k6 = loadSlot pool at lane 6 slots headDim
                let k7 = loadSlot pool at lane 7 slots headDim
                if present0 then
                    let s = q0_0 * k0 + q0_1 * k1 + q0_2 * k2 + q0_3 * k3 + q0_4 * k4 + q0_5 * k5 + q0_6 * k6 + q0_7 * k7
                    let score = DeviceMath.warpAllSum s
                    if lane = 0 then shared.[0 * AttentionTile + i] <- score / args.SqrtHeadDim
                if present1 then
                    let s = q1_0 * k0 + q1_1 * k1 + q1_2 * k2 + q1_3 * k3 + q1_4 * k4 + q1_5 * k5 + q1_6 * k6 + q1_7 * k7
                    let score = DeviceMath.warpAllSum s
                    if lane = 0 then shared.[1 * AttentionTile + i] <- score / args.SqrtHeadDim
                if present2 then
                    let s = q2_0 * k0 + q2_1 * k1 + q2_2 * k2 + q2_3 * k3 + q2_4 * k4 + q2_5 * k5 + q2_6 * k6 + q2_7 * k7
                    let score = DeviceMath.warpAllSum s
                    if lane = 0 then shared.[2 * AttentionTile + i] <- score / args.SqrtHeadDim
                if present3 then
                    let s = q3_0 * k0 + q3_1 * k1 + q3_2 * k2 + q3_3 * k3 + q3_4 * k4 + q3_5 * k5 + q3_6 * k6 + q3_7 * k7
                    let score = DeviceMath.warpAllSum s
                    if lane = 0 then shared.[3 * AttentionTile + i] <- score / args.SqrtHeadDim
                i <- i + warps
            Group.Barrier()
            // Head h's weights, their sum and its rescaling factor: warp h, one lane per position.
            if warp = 0 && present0 then
                let score = if lane < count then shared.[0 * AttentionTile + lane] else -3.402823466e38f
                let tileMax = DeviceMath.warpAllMax score
                let newMax = if tileMax > maxScore0 then tileMax else maxScore0
                let e = if lane < count then XMath.Exp(score - newMax) else 0.0f
                let tileSum = DeviceMath.warpAllSum e
                if lane < count then shared.[0 * AttentionTile + lane] <- e
                if lane = 0 then
                    shared.[factors + 0] <- XMath.Exp(maxScore0 - newMax)
                    shared.[sums + 0] <- tileSum
                // Only warp 0 needs head 0's running maximum.
                maxScore0 <- newMax
            if warp = 1 && present1 then
                let score = if lane < count then shared.[1 * AttentionTile + lane] else -3.402823466e38f
                let tileMax = DeviceMath.warpAllMax score
                let newMax = if tileMax > maxScore1 then tileMax else maxScore1
                let e = if lane < count then XMath.Exp(score - newMax) else 0.0f
                let tileSum = DeviceMath.warpAllSum e
                if lane < count then shared.[1 * AttentionTile + lane] <- e
                if lane = 0 then
                    shared.[factors + 1] <- XMath.Exp(maxScore1 - newMax)
                    shared.[sums + 1] <- tileSum
                // Only warp 1 needs head 1's running maximum.
                maxScore1 <- newMax
            if warp = 2 && present2 then
                let score = if lane < count then shared.[2 * AttentionTile + lane] else -3.402823466e38f
                let tileMax = DeviceMath.warpAllMax score
                let newMax = if tileMax > maxScore2 then tileMax else maxScore2
                let e = if lane < count then XMath.Exp(score - newMax) else 0.0f
                let tileSum = DeviceMath.warpAllSum e
                if lane < count then shared.[2 * AttentionTile + lane] <- e
                if lane = 0 then
                    shared.[factors + 2] <- XMath.Exp(maxScore2 - newMax)
                    shared.[sums + 2] <- tileSum
                // Only warp 2 needs head 2's running maximum.
                maxScore2 <- newMax
            if warp = 3 && present3 then
                let score = if lane < count then shared.[3 * AttentionTile + lane] else -3.402823466e38f
                let tileMax = DeviceMath.warpAllMax score
                let newMax = if tileMax > maxScore3 then tileMax else maxScore3
                let e = if lane < count then XMath.Exp(score - newMax) else 0.0f
                let tileSum = DeviceMath.warpAllSum e
                if lane < count then shared.[3 * AttentionTile + lane] <- e
                if lane = 0 then
                    shared.[factors + 3] <- XMath.Exp(maxScore3 - newMax)
                    shared.[sums + 3] <- tileSum
                // Only warp 3 needs head 3's running maximum.
                maxScore3 <- newMax
            Group.Barrier()
            if present0 then
                let correction = shared.[factors + 0]
                sum0 <- sum0 * correction + shared.[sums + 0]
                a0_0 <- a0_0 * correction
                a0_1 <- a0_1 * correction
                a0_2 <- a0_2 * correction
                a0_3 <- a0_3 * correction
                a0_4 <- a0_4 * correction
                a0_5 <- a0_5 * correction
                a0_6 <- a0_6 * correction
                a0_7 <- a0_7 * correction
            if present1 then
                let correction = shared.[factors + 1]
                sum1 <- sum1 * correction + shared.[sums + 1]
                a1_0 <- a1_0 * correction
                a1_1 <- a1_1 * correction
                a1_2 <- a1_2 * correction
                a1_3 <- a1_3 * correction
                a1_4 <- a1_4 * correction
                a1_5 <- a1_5 * correction
                a1_6 <- a1_6 * correction
                a1_7 <- a1_7 * correction
            if present2 then
                let correction = shared.[factors + 2]
                sum2 <- sum2 * correction + shared.[sums + 2]
                a2_0 <- a2_0 * correction
                a2_1 <- a2_1 * correction
                a2_2 <- a2_2 * correction
                a2_3 <- a2_3 * correction
                a2_4 <- a2_4 * correction
                a2_5 <- a2_5 * correction
                a2_6 <- a2_6 * correction
                a2_7 <- a2_7 * correction
            if present3 then
                let correction = shared.[factors + 3]
                sum3 <- sum3 * correction + shared.[sums + 3]
                a3_0 <- a3_0 * correction
                a3_1 <- a3_1 * correction
                a3_2 <- a3_2 * correction
                a3_3 <- a3_3 * correction
                a3_4 <- a3_4 * correction
                a3_5 <- a3_5 * correction
                a3_6 <- a3_6 * correction
                a3_7 <- a3_7 * correction
            // Values: each row loaded once for every head of the group.
            i <- warp
            while i < count do
                let pos = start + i
                let at = int64 tables.[table + (pos >>> p.BlockShift)] * p.BlockFloats + valueTile + int64 ((pos &&& p.BlockMask) * headDim)
                let v0 = loadSlot pool at lane 0 slots headDim
                let v1 = loadSlot pool at lane 1 slots headDim
                let v2 = loadSlot pool at lane 2 slots headDim
                let v3 = loadSlot pool at lane 3 slots headDim
                let v4 = loadSlot pool at lane 4 slots headDim
                let v5 = loadSlot pool at lane 5 slots headDim
                let v6 = loadSlot pool at lane 6 slots headDim
                let v7 = loadSlot pool at lane 7 slots headDim
                if present0 then
                    let weight = shared.[0 * AttentionTile + i]
                    a0_0 <- a0_0 + weight * v0
                    a0_1 <- a0_1 + weight * v1
                    a0_2 <- a0_2 + weight * v2
                    a0_3 <- a0_3 + weight * v3
                    a0_4 <- a0_4 + weight * v4
                    a0_5 <- a0_5 + weight * v5
                    a0_6 <- a0_6 + weight * v6
                    a0_7 <- a0_7 + weight * v7
                if present1 then
                    let weight = shared.[1 * AttentionTile + i]
                    a1_0 <- a1_0 + weight * v0
                    a1_1 <- a1_1 + weight * v1
                    a1_2 <- a1_2 + weight * v2
                    a1_3 <- a1_3 + weight * v3
                    a1_4 <- a1_4 + weight * v4
                    a1_5 <- a1_5 + weight * v5
                    a1_6 <- a1_6 + weight * v6
                    a1_7 <- a1_7 + weight * v7
                if present2 then
                    let weight = shared.[2 * AttentionTile + i]
                    a2_0 <- a2_0 + weight * v0
                    a2_1 <- a2_1 + weight * v1
                    a2_2 <- a2_2 + weight * v2
                    a2_3 <- a2_3 + weight * v3
                    a2_4 <- a2_4 + weight * v4
                    a2_5 <- a2_5 + weight * v5
                    a2_6 <- a2_6 + weight * v6
                    a2_7 <- a2_7 + weight * v7
                if present3 then
                    let weight = shared.[3 * AttentionTile + i]
                    a3_0 <- a3_0 + weight * v0
                    a3_1 <- a3_1 + weight * v1
                    a3_2 <- a3_2 + weight * v2
                    a3_3 <- a3_3 + weight * v3
                    a3_4 <- a3_4 + weight * v4
                    a3_5 <- a3_5 + weight * v5
                    a3_6 <- a3_6 + weight * v6
                    a3_7 <- a3_7 + weight * v7
                i <- i + warps
            Group.Barrier()
            start <- start + AttentionTile
        // Partials: [head][warp][dim].
        if present0 then
            let o = (0 * warps + warp) * headDim + lane
            if holds lane 0 slots headDim then partials.[o + 0] <- a0_0
            if holds lane 1 slots headDim then partials.[o + 32] <- a0_1
            if holds lane 2 slots headDim then partials.[o + 64] <- a0_2
            if holds lane 3 slots headDim then partials.[o + 96] <- a0_3
            if holds lane 4 slots headDim then partials.[o + 128] <- a0_4
            if holds lane 5 slots headDim then partials.[o + 160] <- a0_5
            if holds lane 6 slots headDim then partials.[o + 192] <- a0_6
            if holds lane 7 slots headDim then partials.[o + 224] <- a0_7
        if present1 then
            let o = (1 * warps + warp) * headDim + lane
            if holds lane 0 slots headDim then partials.[o + 0] <- a1_0
            if holds lane 1 slots headDim then partials.[o + 32] <- a1_1
            if holds lane 2 slots headDim then partials.[o + 64] <- a1_2
            if holds lane 3 slots headDim then partials.[o + 96] <- a1_3
            if holds lane 4 slots headDim then partials.[o + 128] <- a1_4
            if holds lane 5 slots headDim then partials.[o + 160] <- a1_5
            if holds lane 6 slots headDim then partials.[o + 192] <- a1_6
            if holds lane 7 slots headDim then partials.[o + 224] <- a1_7
        if present2 then
            let o = (2 * warps + warp) * headDim + lane
            if holds lane 0 slots headDim then partials.[o + 0] <- a2_0
            if holds lane 1 slots headDim then partials.[o + 32] <- a2_1
            if holds lane 2 slots headDim then partials.[o + 64] <- a2_2
            if holds lane 3 slots headDim then partials.[o + 96] <- a2_3
            if holds lane 4 slots headDim then partials.[o + 128] <- a2_4
            if holds lane 5 slots headDim then partials.[o + 160] <- a2_5
            if holds lane 6 slots headDim then partials.[o + 192] <- a2_6
            if holds lane 7 slots headDim then partials.[o + 224] <- a2_7
        if present3 then
            let o = (3 * warps + warp) * headDim + lane
            if holds lane 0 slots headDim then partials.[o + 0] <- a3_0
            if holds lane 1 slots headDim then partials.[o + 32] <- a3_1
            if holds lane 2 slots headDim then partials.[o + 64] <- a3_2
            if holds lane 3 slots headDim then partials.[o + 96] <- a3_3
            if holds lane 4 slots headDim then partials.[o + 128] <- a3_4
            if holds lane 5 slots headDim then partials.[o + 160] <- a3_5
            if holds lane 6 slots headDim then partials.[o + 192] <- a3_6
            if holds lane 7 slots headDim then partials.[o + 224] <- a3_7
        Group.Barrier()
        if tid < headDim then
            if present0 then
                let mutable acc = 0.0f
                for v in 0 .. warps - 1 do
                    acc <- acc + partials.[(0 * warps + v) * headDim + tid]
                output.[int64 t * int64 args.OutStride + int64 ((firstHead + 0) * headDim + tid)] <- acc / sum0
            if present1 then
                let mutable acc = 0.0f
                for v in 0 .. warps - 1 do
                    acc <- acc + partials.[(1 * warps + v) * headDim + tid]
                output.[int64 t * int64 args.OutStride + int64 ((firstHead + 1) * headDim + tid)] <- acc / sum1
            if present2 then
                let mutable acc = 0.0f
                for v in 0 .. warps - 1 do
                    acc <- acc + partials.[(2 * warps + v) * headDim + tid]
                output.[int64 t * int64 args.OutStride + int64 ((firstHead + 2) * headDim + tid)] <- acc / sum2
            if present3 then
                let mutable acc = 0.0f
                for v in 0 .. warps - 1 do
                    acc <- acc + partials.[(3 * warps + v) * headDim + tid]
                output.[int64 t * int64 args.OutStride + int64 ((firstHead + 3) * headDim + tid)] <- acc / sum3

    /// The attention kernel for heads of up to 64 dimensions.
    let attention64 output q pool offsets lengths tables args = attentionHeads 2 output q pool offsets lengths tables args

    /// The attention kernel for heads of up to 128 dimensions.
    let attention128 output q pool offsets lengths tables args = attentionHeads 4 output q pool offsets lengths tables args

    /// The attention kernel for heads of up to MaxHeadDim dimensions.
    let attention256 output q pool offsets lengths tables args = attentionHeads 8 output q pool offsets lengths tables args
