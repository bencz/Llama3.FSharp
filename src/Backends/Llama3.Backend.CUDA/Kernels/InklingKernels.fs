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

    /// Dimension d = lane + 32 j of a head is owned by lane <paramref name="lane"/>.
    let private owns (lane: int) (j: int) (headDim: int) = lane + 32 * j < headDim

    let private load (pool: ArrayView<float32>) (at: int64) (lane: int) (j: int) (headDim: int) =
        if owns lane j headDim then pool.[at + int64 (lane + 32 * j)] else 0.0f

    /// Positions of a tile (as AttentionKernels.attention).
    [<Literal>]
    let Tile = 32

    /// One group per (query head, row) over the row's positions within its window, with an online
    /// softmax in tiles (as AttentionKernels.attention) that starts from the sink: a zero logit
    /// with no value (maximum 0, sum 1). A position's logit is q . k / sqrt headDim plus the
    /// relative bias of its distance below the extent (the bias row dotted with the row's
    /// relative query), minus the row's sink. Dynamic shared memory: one partial per warp.
    let relativeAttention
        (output: ArrayView<float32>) (q: ArrayView<float32>) (r: ArrayView<float32>) (sink: ArrayView<float32>) (bias: ArrayView<float32>)
        (pool: ArrayView<float32>) (positions: ArrayView<int>) (offsets: ArrayView<int>) (tables: ArrayView<int>) (args: RelativeAttentionArgs) =
        let shared = SharedMemory.Allocate<float32>(Tile + 2)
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
        let rOff = int64 t * int64 args.RStride + int64 (h * args.Relative)
        let sinkLogit = sink.[int64 t * int64 args.SinkStride + int64 h]
        let q0 = load q qOff lane 0 headDim
        let q1 = load q qOff lane 1 headDim
        let q2 = load q qOff lane 2 headDim
        let q3 = load q qOff lane 3 headDim
        let q4 = load q qOff lane 4 headDim
        let q5 = load q qOff lane 5 headDim
        let q6 = load q qOff lane 6 headDim
        let q7 = load q qOff lane 7 headDim
        let position = positions.[t]
        let firstPosition = if args.Window > 0 && position - args.Window + 1 > 0 then position - args.Window + 1 else 0
        let length = position - firstPosition + 1
        let table = offsets.[t]
        // The sink: logit 0 with no value.
        let mutable maxScore = 0.0f
        let mutable sum = 1.0f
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
            let count = if length - start < Tile then length - start else Tile
            let mutable i = warp
            while i < count do
                let pos = firstPosition + start + i
                let at = int64 tables.[table + (pos >>> p.BlockShift)] * p.BlockFloats + keyTile + int64 ((pos &&& p.BlockMask) * headDim)
                let dot =
                    q0 * load pool at lane 0 headDim + q1 * load pool at lane 1 headDim
                    + q2 * load pool at lane 2 headDim + q3 * load pool at lane 3 headDim
                    + q4 * load pool at lane 4 headDim + q5 * load pool at lane 5 headDim
                    + q6 * load pool at lane 6 headDim + q7 * load pool at lane 7 headDim
                let distance = position - pos
                let mutable relative = 0.0f
                if distance < args.Extent then
                    let mutable k = lane
                    while k < args.Relative do
                        relative <- relative + bias.[distance * args.Relative + k] * r.[rOff + int64 k]
                        k <- k + 32
                let score = DeviceMath.warpAllSum dot / args.SqrtHeadDim + DeviceMath.warpAllSum relative - sinkLogit
                if lane = 0 then shared.[i] <- score
                i <- i + warps
            Group.Barrier()
            if warp = 0 then
                let score = if lane < count then shared.[lane] else -3.402823466e38f
                let tileMax = DeviceMath.warpAllMax score
                let newMax = if tileMax > maxScore then tileMax else maxScore
                let e = if lane < count then XMath.Exp(score - newMax) else 0.0f
                let tileSum = DeviceMath.warpAllSum e
                if lane < count then shared.[lane] <- e
                if lane = 0 then
                    shared.[Tile] <- XMath.Exp(maxScore - newMax)
                    shared.[Tile + 1] <- tileSum
                maxScore <- newMax
            Group.Barrier()
            let correction = shared.[Tile]
            sum <- sum * correction + shared.[Tile + 1]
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
                let pos = firstPosition + start + i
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
            start <- start + Tile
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
