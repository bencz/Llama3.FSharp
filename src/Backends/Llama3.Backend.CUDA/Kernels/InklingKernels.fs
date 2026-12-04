namespace Llama3.Backend.Cuda

open System.Runtime.InteropServices
open ILGPU
open ILGPU.Algorithms

/// Scalar arguments of the relative attention kernel.
[<Struct; StructLayout(LayoutKind.Sequential)>]
type RelativeAttentionArgs =
    val Pool: PoolArgs
    val KvMul: int
    val SqrtHeadDim: float32
    val QStride: int
    val OutStride: int
    /// Floats between rows of the relative queries and of the sinks.
    val RStride: int
    val SinkStride: int
    /// Width of a relative query (and of a bias row), the bias rows, the window (0: none).
    val Relative: int
    val Extent: int
    val Window: int

    new(pool, kvMul, sqrtHeadDim, qStride, outStride, rStride, sinkStride, relative, extent, window) =
        { Pool = pool
          KvMul = kvMul
          SqrtHeadDim = sqrtHeadDim
          QStride = qStride
          OutStride = outStride
          RStride = rStride
          SinkStride = sinkStride
          Relative = relative
          Extent = extent
          Window = window }

/// Scalar arguments of the short convolution kernels.
[<Struct; StructLayout(LayoutKind.Sequential)>]
type ConvolutionArgs =
    /// Taps per channel, channels per head of the dynamic taps, floats between rows of the dynamic
    /// taps (0: none), between rows of the input and of the output.
    val Length: int
    val PerHead: int
    val TapStride: int
    val InStride: int
    val OutStride: int
    /// The histories: offset in a slot, floats between their rows, floats per slot.
    val History: int
    val Stride: int
    val SlotFloats: int
    val Norm: float32
    val Rows: int

    new(length, perHead, tapStride, inStride, outStride, history, stride, slotFloats, norm, rows) =
        { Length = length
          PerHead = perHead
          TapStride = tapStride
          InStride = inStride
          OutStride = outStride
          History = history
          Stride = stride
          SlotFloats = slotFloats
          Norm = norm
          Rows = rows }

/// Inkling 2's kernels (CudaInklingOperations): the same definitions as the CPU's
/// InklingOperations, every row's values depending only on that row and its sequence. Elementwise
/// kernels take X as the column and Y as the row.
[<RequireQualifiedAccess>]
module InklingKernels =

    let scaleRows (index: Index2D) (x: ArrayView<float32>) (factors: ArrayView<float32>) (xStride: int) (fStride: int) =
        let at = int64 index.Y * int64 xStride + int64 index.X
        x.[at] <- x.[at] * factors.[int64 index.Y * int64 fStride]

    let sigmoidGate (index: Index2D) (x: ArrayView<float32>) (gate: ArrayView<float32>) (xStride: int) (gStride: int) =
        let at = int64 index.Y * int64 xStride + int64 index.X
        x.[at] <- x.[at] / (1.0f + XMath.Exp(-gate.[int64 index.Y * int64 gStride + int64 index.X]))

    let tanh (index: Index2D) (x: ArrayView<float32>) (stride: int) =
        let at = int64 index.Y * int64 stride + int64 index.X
        x.[at] <- XMath.Tanh x.[at]

    /// SiTU over X below hidden: beta * tanh(g / beta) * sigmoid(g) * up (up capped when lb > 0).
    let situ (index: Index2D) (output: ArrayView<float32>) (gateUp: ArrayView<float32>) (hidden: int) (beta: float32) (linearBeta: float32) (oStride: int) (gStride: int) =
        let row = int64 index.Y * int64 gStride
        let g = gateUp.[row + int64 index.X]
        let up = gateUp.[row + int64 (hidden + index.X)]
        let u = if linearBeta > 0.0f then linearBeta * XMath.Tanh(up / linearBeta) else up
        output.[int64 index.Y * int64 oStride + int64 index.X] <- beta * XMath.Tanh(g / beta) / (1.0f + XMath.Exp(-g)) * u

    /// output = [a | b] over X below aColumns + bColumns.
    let concatenate (index: Index2D) (output: ArrayView<float32>) (a: ArrayView<float32>) (b: ArrayView<float32>) (aColumns: int) (oStride: int) (aStride: int) (bStride: int) =
        let c = index.X
        let t = int64 index.Y
        output.[t * int64 oStride + int64 c] <- if c < aColumns then a.[t * int64 aStride + int64 c] else b.[t * int64 bStride + int64 (c - aColumns)]

    /// cur = cur - forget * cur + gain * message (all of one width).
    let steer (index: Index2D) (current: ArrayView<float32>) (message: ArrayView<float32>) (forget: ArrayView<float32>) (gain: ArrayView<float32>) (stride: int) =
        let at = int64 index.Y * int64 stride + int64 index.X
        let c = current.[at]
        current.[at] <- c - forget.[at] * c + gain.[at] * message.[at]

    /// One warp per (head, row) (grid = heads x rows): the segment scaled by its channels' scale
    /// (when hasScale), then scaled down to an L2 norm of at most threshold.
    let clipHeads (x: ArrayView<float32>) (scale: ArrayView<float32>) (hasScale: int) (width: int) (threshold: float32) (stride: int) =
        let h = Grid.IdxX
        let offset = int64 Grid.IdxY * int64 stride + int64 (h * width)
        let lane = Warp.LaneIdx
        let mutable ss = 0.0f
        let mutable i = lane
        while i < width do
            let v = if hasScale = 1 then x.[offset + int64 i] * scale.[h * width + i] else x.[offset + int64 i]
            x.[offset + int64 i] <- v
            ss <- ss + v * v
            i <- i + 32
        let norm = XMath.Sqrt(DeviceMath.warpAllSum ss)
        let factor = threshold / (if norm > threshold then norm else threshold)
        i <- lane
        while i < width do
            x.[offset + int64 i] <- x.[offset + int64 i] * factor
            i <- i + 32

    /// The value u(t - l) of channel c: the input row when it belongs to the row's sequence in
    /// the step, else the sequence's history (zero before position 0).
    let private lagged
        (input: ArrayView<float32>) (states: ArrayView<float32>) (args: ConvolutionArgs) (slot: int64) (t: int) (f: int) (p0: int) (position: int)
        (l: int) (c: int) =
        let lags = args.Length - 1
        if l <= t - f then input.[int64 (t - l) * int64 args.InStride + int64 c]
        elif position - l < 0 then 0.0f
        else states.[slot + int64 (args.History + (position - l - p0 + lags) * args.Stride + c)]

    /// The convolved output (X: channel, Y: row).
    let convolve
        (index: Index2D) (output: ArrayView<float32>) (input: ArrayView<float32>) (weight: ArrayView<float32>) (taps: ArrayView<float32>)
        (states: ArrayView<float32>) (slots: ArrayView<int>) (positions: ArrayView<int>) (first: ArrayView<int>) (args: ConvolutionArgs) =
        let c = index.X
        let t = index.Y
        let f = first.[t]
        let p0 = positions.[f]
        let position = positions.[t]
        let slot = int64 slots.[t] * int64 args.SlotFloats
        let lags = args.Length - 1
        let u = input.[int64 t * int64 args.InStride + int64 c]
        let mutable sum = 0.0f
        for l in 0 .. lags do
            let value = lagged input states args slot t f p0 position l c
            let dynamic = if args.TapStride > 0 then taps.[int64 t * int64 args.TapStride + int64 ((c / args.PerHead) * args.Length + l)] else 0.0f
            sum <- sum + (weight.[c * args.Length + lags - l] + dynamic) * value
        output.[int64 t * int64 args.OutStride + int64 c] <- (u + sum) * args.Norm

    /// Checkpoints (X: channel, Y: checkpoint): the history after the checkpoint's row, into its
    /// slot (read before the sequences' histories are rewritten).
    let checkpoint
        (index: Index2D) (input: ArrayView<float32>) (states: ArrayView<float32>) (slots: ArrayView<int>) (positions: ArrayView<int>)
        (first: ArrayView<int>) (checkpointRows: ArrayView<int>) (checkpointSlots: ArrayView<int>) (args: ConvolutionArgs) =
        let c = index.X
        let r = checkpointRows.[index.Y]
        let f = first.[r]
        let p0 = positions.[f]
        let pr = positions.[r]
        let lags = args.Length - 1
        let live = int64 slots.[r] * int64 args.SlotFloats
        let target = int64 checkpointSlots.[index.Y] * int64 args.SlotFloats
        for j in 0 .. lags - 1 do
            let position = pr - lags + 1 + j
            let value =
                if position >= p0 then input.[int64 (f + position - p0) * int64 args.InStride + int64 c]
                elif position < 0 then 0.0f
                else states.[live + int64 (args.History + (position - p0 + lags) * args.Stride + c)]
            states.[target + int64 (args.History + j * args.Stride + c)] <- value

    /// Each sequence's new history (X: channel, Y: row; the last row of each sequence acts): its
    /// last taps - 1 inputs, oldest first, so a slot is read before it is rewritten (positions
    /// only move forward).
    let remember
        (index: Index2D) (input: ArrayView<float32>) (states: ArrayView<float32>) (slots: ArrayView<int>) (positions: ArrayView<int>)
        (first: ArrayView<int>) (args: ConvolutionArgs) =
        let c = index.X
        let t = index.Y
        let f = first.[t]
        if t = args.Rows - 1 || first.[t + 1] <> f then
            let slot = int64 slots.[f] * int64 args.SlotFloats
            let p0 = positions.[f]
            let pLast = positions.[t]
            let lags = args.Length - 1
            for j in 0 .. lags - 1 do
                let position = pLast - lags + 1 + j
                let target = slot + int64 (args.History + j * args.Stride + c)
                if position >= p0 then states.[target] <- input.[int64 (f + position - p0) * int64 args.InStride + int64 c]
                elif position < 0 then states.[target] <- 0.0f
                else
                    let source = slot + int64 (args.History + (position - p0 + lags) * args.Stride + c)
                    if source <> target then states.[target] <- states.[source]

    /// One group per row (grid X) for one query: the softmax over the stacked states (state s, row
    /// t at row s * stateStride + t) and the current stream normalized here (eps 1e-6), of
    /// q . S / sqrt(dim), then the weighted sum. Dynamic shared memory: count + 1 scores.
    let mixDepth
        (output: ArrayView<float32>) (states: ArrayView<float32>) (current: ArrayView<float32>) (query: ArrayView<float32>)
        (count: int) (stateStride: int) (dim: int) (outStride: int) (currentStride: int) =
        let scratch = SharedMemory.Allocate<float32>(32)
        let scores = SharedMemory.GetDynamic<float32>()
        let t = Grid.IdxX
        let tid = Group.IdxX
        let cur = int64 t * int64 currentStride
        let mutable ss = 0.0f
        let mutable i = tid
        while i < dim do
            let v = current.[cur + int64 i]
            ss <- ss + v * v
            i <- i + Group.DimX
        let inverse = 1.0f / XMath.Sqrt(DeviceMath.groupSum ss scratch / float32 dim + 1e-6f)
        let root = XMath.Sqrt(float32 dim)
        for s in 0 .. count - 1 do
            let row = (int64 s * int64 stateStride + int64 t) * int64 dim
            let mutable d = 0.0f
            i <- tid
            while i < dim do
                d <- d + query.[i] * states.[row + int64 i]
                i <- i + Group.DimX
            let total = DeviceMath.groupSum d scratch
            if tid = 0 then scores.[s] <- total / root
        let mutable d = 0.0f
        i <- tid
        while i < dim do
            d <- d + query.[i] * current.[cur + int64 i]
            i <- i + Group.DimX
        let total = DeviceMath.groupSum d scratch
        if tid = 0 then
            scores.[count] <- total * inverse / root
            let mutable top = scores.[0]
            for s in 1 .. count do
                if scores.[s] > top then top <- scores.[s]
            let mutable sum = 0.0f
            for s in 0 .. count do
                let e = XMath.Exp(scores.[s] - top)
                scores.[s] <- e
                sum <- sum + e
            for s in 0 .. count do
                scores.[s] <- scores.[s] / sum
        Group.Barrier()
        i <- tid
        while i < dim do
            let mutable o = scores.[count] * inverse * current.[cur + int64 i]
            for s in 0 .. count - 1 do
                o <- o + scores.[s] * states.[(int64 s * int64 stateStride + int64 t) * int64 dim + int64 i]
            output.[int64 t * int64 outStride + int64 i] <- o
            i <- i + Group.DimX

    /// AttentionKernels' attention over the row's positions within its window, the online softmax
    /// starting from the sink: a zero logit with no value (maximum 0, sum 1). A position's logit is
    /// q . k / sqrt headDim plus the relative bias of its distance below the extent (the bias row
    /// dotted with the head's relative query, each bias value loaded once for the group's heads),
    /// minus the head's sink. Grid: AttentionKernels.groups kvHeads KvMul x rows; dynamic shared
    /// memory: AttentionKernels.partialFloats headDim KvMul.
    let inline private relativeAttentionHeads (slots: int)
        (output: ArrayView<float32>) (q: ArrayView<float32>) (r: ArrayView<float32>) (sink: ArrayView<float32>) (bias: ArrayView<float32>)
        (pool: ArrayView<float32>) (positions: ArrayView<int>) (offsets: ArrayView<int>) (tables: ArrayView<int>) (args: RelativeAttentionArgs) =
        // Head h's scores, then weights, of the tile at [h * AttentionKernels.AttentionTile, + AttentionKernels.AttentionTile); then the
        // heads' rescaling factors and the tiles' sums of weights.
        let shared = SharedMemory.Allocate<float32>(AttentionKernels.HeadsPerGroup * (AttentionKernels.AttentionTile + 2))
        let factors = AttentionKernels.HeadsPerGroup * AttentionKernels.AttentionTile
        let sums = factors + AttentionKernels.HeadsPerGroup
        let partials = SharedMemory.GetDynamic<float32>()
        let groupsPerHead = (args.KvMul + AttentionKernels.HeadsPerGroup - 1) / AttentionKernels.HeadsPerGroup
        let kvHead = Grid.IdxX / groupsPerHead
        let firstHead = kvHead * args.KvMul + (Grid.IdxX - kvHead * groupsPerHead) * AttentionKernels.HeadsPerGroup
        let heads = min AttentionKernels.HeadsPerGroup (kvHead * args.KvMul + args.KvMul - firstHead)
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
        let q0_0 = AttentionKernels.loadQuery q qOff0 lane 0 slots headDim present0
        let q0_1 = AttentionKernels.loadQuery q qOff0 lane 1 slots headDim present0
        let q0_2 = AttentionKernels.loadQuery q qOff0 lane 2 slots headDim present0
        let q0_3 = AttentionKernels.loadQuery q qOff0 lane 3 slots headDim present0
        let q0_4 = AttentionKernels.loadQuery q qOff0 lane 4 slots headDim present0
        let q0_5 = AttentionKernels.loadQuery q qOff0 lane 5 slots headDim present0
        let q0_6 = AttentionKernels.loadQuery q qOff0 lane 6 slots headDim present0
        let q0_7 = AttentionKernels.loadQuery q qOff0 lane 7 slots headDim present0
        let rOff0 = int64 t * int64 args.RStride + int64 ((firstHead + 0) * args.Relative)
        let sinkLogit0 = if present0 then sink.[int64 t * int64 args.SinkStride + int64 (firstHead + 0)] else 0.0f
        let present1 = heads > 1
        let qOff1 = qRow + int64 ((firstHead + 1) * headDim)
        let q1_0 = AttentionKernels.loadQuery q qOff1 lane 0 slots headDim present1
        let q1_1 = AttentionKernels.loadQuery q qOff1 lane 1 slots headDim present1
        let q1_2 = AttentionKernels.loadQuery q qOff1 lane 2 slots headDim present1
        let q1_3 = AttentionKernels.loadQuery q qOff1 lane 3 slots headDim present1
        let q1_4 = AttentionKernels.loadQuery q qOff1 lane 4 slots headDim present1
        let q1_5 = AttentionKernels.loadQuery q qOff1 lane 5 slots headDim present1
        let q1_6 = AttentionKernels.loadQuery q qOff1 lane 6 slots headDim present1
        let q1_7 = AttentionKernels.loadQuery q qOff1 lane 7 slots headDim present1
        let rOff1 = int64 t * int64 args.RStride + int64 ((firstHead + 1) * args.Relative)
        let sinkLogit1 = if present1 then sink.[int64 t * int64 args.SinkStride + int64 (firstHead + 1)] else 0.0f
        let present2 = heads > 2
        let qOff2 = qRow + int64 ((firstHead + 2) * headDim)
        let q2_0 = AttentionKernels.loadQuery q qOff2 lane 0 slots headDim present2
        let q2_1 = AttentionKernels.loadQuery q qOff2 lane 1 slots headDim present2
        let q2_2 = AttentionKernels.loadQuery q qOff2 lane 2 slots headDim present2
        let q2_3 = AttentionKernels.loadQuery q qOff2 lane 3 slots headDim present2
        let q2_4 = AttentionKernels.loadQuery q qOff2 lane 4 slots headDim present2
        let q2_5 = AttentionKernels.loadQuery q qOff2 lane 5 slots headDim present2
        let q2_6 = AttentionKernels.loadQuery q qOff2 lane 6 slots headDim present2
        let q2_7 = AttentionKernels.loadQuery q qOff2 lane 7 slots headDim present2
        let rOff2 = int64 t * int64 args.RStride + int64 ((firstHead + 2) * args.Relative)
        let sinkLogit2 = if present2 then sink.[int64 t * int64 args.SinkStride + int64 (firstHead + 2)] else 0.0f
        let present3 = heads > 3
        let qOff3 = qRow + int64 ((firstHead + 3) * headDim)
        let q3_0 = AttentionKernels.loadQuery q qOff3 lane 0 slots headDim present3
        let q3_1 = AttentionKernels.loadQuery q qOff3 lane 1 slots headDim present3
        let q3_2 = AttentionKernels.loadQuery q qOff3 lane 2 slots headDim present3
        let q3_3 = AttentionKernels.loadQuery q qOff3 lane 3 slots headDim present3
        let q3_4 = AttentionKernels.loadQuery q qOff3 lane 4 slots headDim present3
        let q3_5 = AttentionKernels.loadQuery q qOff3 lane 5 slots headDim present3
        let q3_6 = AttentionKernels.loadQuery q qOff3 lane 6 slots headDim present3
        let q3_7 = AttentionKernels.loadQuery q qOff3 lane 7 slots headDim present3
        let rOff3 = int64 t * int64 args.RStride + int64 ((firstHead + 3) * args.Relative)
        let sinkLogit3 = if present3 then sink.[int64 t * int64 args.SinkStride + int64 (firstHead + 3)] else 0.0f
        let position = positions.[t]
        let firstPosition = if args.Window > 0 && position - args.Window + 1 > 0 then position - args.Window + 1 else 0
        let length = position - firstPosition + 1
        let table = offsets.[t]
        // The sink: logit 0 with no value.
        let mutable maxScore0 = 0.0f
        let mutable sum0 = 1.0f
        let mutable a0_0 = 0.0f
        let mutable a0_1 = 0.0f
        let mutable a0_2 = 0.0f
        let mutable a0_3 = 0.0f
        let mutable a0_4 = 0.0f
        let mutable a0_5 = 0.0f
        let mutable a0_6 = 0.0f
        let mutable a0_7 = 0.0f
        // The sink: logit 0 with no value.
        let mutable maxScore1 = 0.0f
        let mutable sum1 = 1.0f
        let mutable a1_0 = 0.0f
        let mutable a1_1 = 0.0f
        let mutable a1_2 = 0.0f
        let mutable a1_3 = 0.0f
        let mutable a1_4 = 0.0f
        let mutable a1_5 = 0.0f
        let mutable a1_6 = 0.0f
        let mutable a1_7 = 0.0f
        // The sink: logit 0 with no value.
        let mutable maxScore2 = 0.0f
        let mutable sum2 = 1.0f
        let mutable a2_0 = 0.0f
        let mutable a2_1 = 0.0f
        let mutable a2_2 = 0.0f
        let mutable a2_3 = 0.0f
        let mutable a2_4 = 0.0f
        let mutable a2_5 = 0.0f
        let mutable a2_6 = 0.0f
        let mutable a2_7 = 0.0f
        // The sink: logit 0 with no value.
        let mutable maxScore3 = 0.0f
        let mutable sum3 = 1.0f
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
            let count = if length - start < AttentionKernels.AttentionTile then length - start else AttentionKernels.AttentionTile
            // Scores: warp w takes positions w, w + warps, ... of the tile, each key row loaded once
            // for every head of the group.
            let mutable i = warp
            while i < count do
                let pos = firstPosition + start + i
                let at = int64 tables.[table + (pos >>> p.BlockShift)] * p.BlockFloats + keyTile + int64 ((pos &&& p.BlockMask) * headDim)
                let k0 = AttentionKernels.loadSlot pool at lane 0 slots headDim
                let k1 = AttentionKernels.loadSlot pool at lane 1 slots headDim
                let k2 = AttentionKernels.loadSlot pool at lane 2 slots headDim
                let k3 = AttentionKernels.loadSlot pool at lane 3 slots headDim
                let k4 = AttentionKernels.loadSlot pool at lane 4 slots headDim
                let k5 = AttentionKernels.loadSlot pool at lane 5 slots headDim
                let k6 = AttentionKernels.loadSlot pool at lane 6 slots headDim
                let k7 = AttentionKernels.loadSlot pool at lane 7 slots headDim
                // The relative bias of the distance (below the extent), each bias value loaded once
                // for every head.
                let distance = position - pos
                let mutable relative0 = 0.0f
                let mutable relative1 = 0.0f
                let mutable relative2 = 0.0f
                let mutable relative3 = 0.0f
                if distance < args.Extent then
                    let mutable k = lane
                    while k < args.Relative do
                        let b = bias.[distance * args.Relative + k]
                        if present0 then relative0 <- relative0 + b * r.[rOff0 + int64 k]
                        if present1 then relative1 <- relative1 + b * r.[rOff1 + int64 k]
                        if present2 then relative2 <- relative2 + b * r.[rOff2 + int64 k]
                        if present3 then relative3 <- relative3 + b * r.[rOff3 + int64 k]
                        k <- k + 32
                if present0 then
                    let dot = q0_0 * k0 + q0_1 * k1 + q0_2 * k2 + q0_3 * k3 + q0_4 * k4 + q0_5 * k5 + q0_6 * k6 + q0_7 * k7
                    let score = DeviceMath.warpAllSum dot / args.SqrtHeadDim + DeviceMath.warpAllSum relative0 - sinkLogit0
                    if lane = 0 then shared.[0 * AttentionKernels.AttentionTile + i] <- score
                if present1 then
                    let dot = q1_0 * k0 + q1_1 * k1 + q1_2 * k2 + q1_3 * k3 + q1_4 * k4 + q1_5 * k5 + q1_6 * k6 + q1_7 * k7
                    let score = DeviceMath.warpAllSum dot / args.SqrtHeadDim + DeviceMath.warpAllSum relative1 - sinkLogit1
                    if lane = 0 then shared.[1 * AttentionKernels.AttentionTile + i] <- score
                if present2 then
                    let dot = q2_0 * k0 + q2_1 * k1 + q2_2 * k2 + q2_3 * k3 + q2_4 * k4 + q2_5 * k5 + q2_6 * k6 + q2_7 * k7
                    let score = DeviceMath.warpAllSum dot / args.SqrtHeadDim + DeviceMath.warpAllSum relative2 - sinkLogit2
                    if lane = 0 then shared.[2 * AttentionKernels.AttentionTile + i] <- score
                if present3 then
                    let dot = q3_0 * k0 + q3_1 * k1 + q3_2 * k2 + q3_3 * k3 + q3_4 * k4 + q3_5 * k5 + q3_6 * k6 + q3_7 * k7
                    let score = DeviceMath.warpAllSum dot / args.SqrtHeadDim + DeviceMath.warpAllSum relative3 - sinkLogit3
                    if lane = 0 then shared.[3 * AttentionKernels.AttentionTile + i] <- score
                i <- i + warps
            Group.Barrier()
            // Head h's weights, their sum and its rescaling factor: warp h, one lane per position.
            if warp = 0 && present0 then
                let score = if lane < count then shared.[0 * AttentionKernels.AttentionTile + lane] else -3.402823466e38f
                let tileMax = DeviceMath.warpAllMax score
                let newMax = if tileMax > maxScore0 then tileMax else maxScore0
                let e = if lane < count then XMath.Exp(score - newMax) else 0.0f
                let tileSum = DeviceMath.warpAllSum e
                if lane < count then shared.[0 * AttentionKernels.AttentionTile + lane] <- e
                if lane = 0 then
                    shared.[factors + 0] <- XMath.Exp(maxScore0 - newMax)
                    shared.[sums + 0] <- tileSum
                // Only warp 0 needs head 0's running maximum.
                maxScore0 <- newMax
            if warp = 1 && present1 then
                let score = if lane < count then shared.[1 * AttentionKernels.AttentionTile + lane] else -3.402823466e38f
                let tileMax = DeviceMath.warpAllMax score
                let newMax = if tileMax > maxScore1 then tileMax else maxScore1
                let e = if lane < count then XMath.Exp(score - newMax) else 0.0f
                let tileSum = DeviceMath.warpAllSum e
                if lane < count then shared.[1 * AttentionKernels.AttentionTile + lane] <- e
                if lane = 0 then
                    shared.[factors + 1] <- XMath.Exp(maxScore1 - newMax)
                    shared.[sums + 1] <- tileSum
                // Only warp 1 needs head 1's running maximum.
                maxScore1 <- newMax
            if warp = 2 && present2 then
                let score = if lane < count then shared.[2 * AttentionKernels.AttentionTile + lane] else -3.402823466e38f
                let tileMax = DeviceMath.warpAllMax score
                let newMax = if tileMax > maxScore2 then tileMax else maxScore2
                let e = if lane < count then XMath.Exp(score - newMax) else 0.0f
                let tileSum = DeviceMath.warpAllSum e
                if lane < count then shared.[2 * AttentionKernels.AttentionTile + lane] <- e
                if lane = 0 then
                    shared.[factors + 2] <- XMath.Exp(maxScore2 - newMax)
                    shared.[sums + 2] <- tileSum
                // Only warp 2 needs head 2's running maximum.
                maxScore2 <- newMax
            if warp = 3 && present3 then
                let score = if lane < count then shared.[3 * AttentionKernels.AttentionTile + lane] else -3.402823466e38f
                let tileMax = DeviceMath.warpAllMax score
                let newMax = if tileMax > maxScore3 then tileMax else maxScore3
                let e = if lane < count then XMath.Exp(score - newMax) else 0.0f
                let tileSum = DeviceMath.warpAllSum e
                if lane < count then shared.[3 * AttentionKernels.AttentionTile + lane] <- e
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
                let pos = firstPosition + start + i
                let at = int64 tables.[table + (pos >>> p.BlockShift)] * p.BlockFloats + valueTile + int64 ((pos &&& p.BlockMask) * headDim)
                let v0 = AttentionKernels.loadSlot pool at lane 0 slots headDim
                let v1 = AttentionKernels.loadSlot pool at lane 1 slots headDim
                let v2 = AttentionKernels.loadSlot pool at lane 2 slots headDim
                let v3 = AttentionKernels.loadSlot pool at lane 3 slots headDim
                let v4 = AttentionKernels.loadSlot pool at lane 4 slots headDim
                let v5 = AttentionKernels.loadSlot pool at lane 5 slots headDim
                let v6 = AttentionKernels.loadSlot pool at lane 6 slots headDim
                let v7 = AttentionKernels.loadSlot pool at lane 7 slots headDim
                if present0 then
                    let weight = shared.[0 * AttentionKernels.AttentionTile + i]
                    a0_0 <- a0_0 + weight * v0
                    a0_1 <- a0_1 + weight * v1
                    a0_2 <- a0_2 + weight * v2
                    a0_3 <- a0_3 + weight * v3
                    a0_4 <- a0_4 + weight * v4
                    a0_5 <- a0_5 + weight * v5
                    a0_6 <- a0_6 + weight * v6
                    a0_7 <- a0_7 + weight * v7
                if present1 then
                    let weight = shared.[1 * AttentionKernels.AttentionTile + i]
                    a1_0 <- a1_0 + weight * v0
                    a1_1 <- a1_1 + weight * v1
                    a1_2 <- a1_2 + weight * v2
                    a1_3 <- a1_3 + weight * v3
                    a1_4 <- a1_4 + weight * v4
                    a1_5 <- a1_5 + weight * v5
                    a1_6 <- a1_6 + weight * v6
                    a1_7 <- a1_7 + weight * v7
                if present2 then
                    let weight = shared.[2 * AttentionKernels.AttentionTile + i]
                    a2_0 <- a2_0 + weight * v0
                    a2_1 <- a2_1 + weight * v1
                    a2_2 <- a2_2 + weight * v2
                    a2_3 <- a2_3 + weight * v3
                    a2_4 <- a2_4 + weight * v4
                    a2_5 <- a2_5 + weight * v5
                    a2_6 <- a2_6 + weight * v6
                    a2_7 <- a2_7 + weight * v7
                if present3 then
                    let weight = shared.[3 * AttentionKernels.AttentionTile + i]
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
            start <- start + AttentionKernels.AttentionTile
        // Partials: [head][warp][dim].
        if present0 then
            let o = (0 * warps + warp) * headDim + lane
            if AttentionKernels.holds lane 0 slots headDim then partials.[o + 0] <- a0_0
            if AttentionKernels.holds lane 1 slots headDim then partials.[o + 32] <- a0_1
            if AttentionKernels.holds lane 2 slots headDim then partials.[o + 64] <- a0_2
            if AttentionKernels.holds lane 3 slots headDim then partials.[o + 96] <- a0_3
            if AttentionKernels.holds lane 4 slots headDim then partials.[o + 128] <- a0_4
            if AttentionKernels.holds lane 5 slots headDim then partials.[o + 160] <- a0_5
            if AttentionKernels.holds lane 6 slots headDim then partials.[o + 192] <- a0_6
            if AttentionKernels.holds lane 7 slots headDim then partials.[o + 224] <- a0_7
        if present1 then
            let o = (1 * warps + warp) * headDim + lane
            if AttentionKernels.holds lane 0 slots headDim then partials.[o + 0] <- a1_0
            if AttentionKernels.holds lane 1 slots headDim then partials.[o + 32] <- a1_1
            if AttentionKernels.holds lane 2 slots headDim then partials.[o + 64] <- a1_2
            if AttentionKernels.holds lane 3 slots headDim then partials.[o + 96] <- a1_3
            if AttentionKernels.holds lane 4 slots headDim then partials.[o + 128] <- a1_4
            if AttentionKernels.holds lane 5 slots headDim then partials.[o + 160] <- a1_5
            if AttentionKernels.holds lane 6 slots headDim then partials.[o + 192] <- a1_6
            if AttentionKernels.holds lane 7 slots headDim then partials.[o + 224] <- a1_7
        if present2 then
            let o = (2 * warps + warp) * headDim + lane
            if AttentionKernels.holds lane 0 slots headDim then partials.[o + 0] <- a2_0
            if AttentionKernels.holds lane 1 slots headDim then partials.[o + 32] <- a2_1
            if AttentionKernels.holds lane 2 slots headDim then partials.[o + 64] <- a2_2
            if AttentionKernels.holds lane 3 slots headDim then partials.[o + 96] <- a2_3
            if AttentionKernels.holds lane 4 slots headDim then partials.[o + 128] <- a2_4
            if AttentionKernels.holds lane 5 slots headDim then partials.[o + 160] <- a2_5
            if AttentionKernels.holds lane 6 slots headDim then partials.[o + 192] <- a2_6
            if AttentionKernels.holds lane 7 slots headDim then partials.[o + 224] <- a2_7
        if present3 then
            let o = (3 * warps + warp) * headDim + lane
            if AttentionKernels.holds lane 0 slots headDim then partials.[o + 0] <- a3_0
            if AttentionKernels.holds lane 1 slots headDim then partials.[o + 32] <- a3_1
            if AttentionKernels.holds lane 2 slots headDim then partials.[o + 64] <- a3_2
            if AttentionKernels.holds lane 3 slots headDim then partials.[o + 96] <- a3_3
            if AttentionKernels.holds lane 4 slots headDim then partials.[o + 128] <- a3_4
            if AttentionKernels.holds lane 5 slots headDim then partials.[o + 160] <- a3_5
            if AttentionKernels.holds lane 6 slots headDim then partials.[o + 192] <- a3_6
            if AttentionKernels.holds lane 7 slots headDim then partials.[o + 224] <- a3_7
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

    /// The relative attention kernel for heads of up to 64 dimensions.
    let relativeAttention64 output q r sink bias pool positions offsets tables args =
        relativeAttentionHeads 2 output q r sink bias pool positions offsets tables args

    /// The relative attention kernel for heads of up to 128 dimensions.
    let relativeAttention128 output q r sink bias pool positions offsets tables args =
        relativeAttentionHeads 4 output q r sink bias pool positions offsets tables args

    /// The relative attention kernel for heads of up to AttentionKernels.MaxHeadDim dimensions.
    let relativeAttention256 output q r sink bias pool positions offsets tables args =
        relativeAttentionHeads 8 output q r sink bias pool positions offsets tables args
