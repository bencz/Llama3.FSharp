namespace Llama3.Backend.Cpu

open System
open Llama3.Core
open Llama3.Simd

/// The operations of Inkling 2's decoder on the CPU beyond IComputeBackend's, over CPU buffers and
/// weights. Every reduction of a row depends only on that row and its own sequence (its earlier
/// rows in the step and its recurrent state), so a sequence computes the same values alone or in
/// any batch. The costly ones (attention, the mixture over the depth) run on the host's worker
/// pool; job state is set per call and nothing is allocated per call in steady state.
[<Sealed>]
type InklingOperations(backend: CpuBackend) =
    let threads = backend.Threads
    let workers = CpuWorkerPool.Host
    let vector = backend.Kernels.Vector
    /// Below this many multiply-adds a job runs on the calling thread.
    let parallelThreshold = 32_768L * int64 threads
    let mutable ones = Array.empty<float32>

    // ---- attention job state ----
    let mutable attOutput = Unchecked.defaultof<CpuBuffer>
    let mutable attQ = Unchecked.defaultof<CpuBuffer>
    let mutable attR = Unchecked.defaultof<CpuBuffer>
    let mutable attSink = Unchecked.defaultof<CpuBuffer>
    let mutable attBias = Unchecked.defaultof<HostTensor>
    let mutable attPool = Unchecked.defaultof<CpuKvPool>
    let mutable attLayer = 0
    let mutable attPositions = Array.empty<int>
    let mutable attOffsets = Array.empty<int>
    let mutable attTables = Array.empty<int>
    let mutable attHeads = 1
    let mutable attKvHeads = 1
    let mutable attHeadDim = 1
    let mutable attRelative = 1
    let mutable attExtent = 0
    let mutable attWindow = 0

    // ---- depth mixture job state ----
    let mutable mixOutputs = Array.empty<CpuBuffer>
    let mutable mixStates = Array.empty<CpuBuffer>
    let mutable mixCount = 0
    let mutable mixCurrent = Unchecked.defaultof<CpuBuffer>
    let mutable mixQueries = Unchecked.defaultof<HostTensor>
    let mutable mixQueryCount = 0
    let mutable mixScores = Array.empty<float32>

    static let buffer (b: IBuffer) =
        match b with
        | :? CpuBuffer as c -> c
        | other -> invalidArg (nameof b) $"Expected a CPU buffer, got %s{other.GetType().Name}"


    static let hostOf (w: IWeight) =
        match w with
        | :? CpuWeight as c when c.Tensor.Type = GgmlType.F32 && c.FirstRow = 0 && c.RowCount = c.Tensor.Rows -> c.Tensor
        | _ -> invalidArg (nameof w) "Expected a whole F32 CPU weight"

    static let rowsOf (b: IBuffer) (rows: int) (columns: int) (what: string) =
        if rows < 0 || rows > b.Rows then raise (ArgumentOutOfRangeException(what, rows, $"%s{what}: %d{rows} rows of a buffer of %d{b.Rows}"))
        if columns > b.Columns then raise (ArgumentOutOfRangeException(what, columns, $"%s{what}: %d{columns} columns of rows of %d{b.Columns}"))

    let onesOf (n: int) =
        if ones.Length < n then ones <- Array.create n 1.0f
        ReadOnlySpan<float32>(ones, 0, n)

    /// One (row, head) of the attention.
    let attentionHead (job: int) =
        let heads = attHeads
        let t = job / heads
        let h = job - t * heads
        let headDim = attHeadDim
        let pool = attPool
        let p = pool :> IKvPool
        let shift = Numerics.BitOperations.Log2(uint p.BlockSize)
        let mask = p.BlockSize - 1
        let kvHead = h / (heads / attKvHeads)
        let keyTile = pool.Tile(attLayer, 0, kvHead)
        let valueTile = pool.Tile(attLayer, 1, kvHead)
        let scale = 1.0f / MathF.Sqrt(float32 headDim)
        let qh = ReadOnlySpan<float32>(attQ.Data, t * (attQ :> IBuffer).Columns + h * headDim, headDim)
        let rh = ReadOnlySpan<float32>(attR.Data, t * (attR :> IBuffer).Columns + h * attRelative, attRelative)
        let sink = attSink.Data.[t * (attSink :> IBuffer).Columns + h]
        let bias = attBias.AsSingles()
        let position = attPositions.[t]
        let first = if attWindow > 0 then max 0 (position - attWindow + 1) else 0
        let count = position - first + 1
        let table = attOffsets.[t]
        // The scores, then a zero logit: the sink in the softmax's denominator.
        let scores = Span<float32>(Scratch.Scores(count + 1), 0, count + 1)
        for i in 0 .. count - 1 do
            let pos = first + i
            let block = pool.Data.[attTables.[table + (pos >>> shift)]]
            let distance = position - pos
            let relative = if distance < attExtent then vector.DotF32(bias.Slice(distance * attRelative, attRelative), rh) else 0.0f
            scores.[i] <- vector.DotF32(qh, ReadOnlySpan<float32>(block, keyTile + (pos &&& mask) * headDim, headDim)) * scale + relative - sink
        scores.[count] <- 0.0f
        vector.Softmax scores
        let oh = Span<float32>(attOutput.Data, t * (attOutput :> IBuffer).Columns + h * headDim, headDim)
        oh.Clear()
        for i in 0 .. count - 1 do
            let pos = first + i
            let block = pool.Data.[attTables.[table + (pos >>> shift)]]
            vector.Axpy(scores.[i], ReadOnlySpan<float32>(block, valueTile + (pos &&& mask) * headDim, headDim), oh)

    let attentionJob = { new IChunkJob with member _.Execute job = attentionHead job }

    /// One row of the depth mixture: each query's softmax over the normalized states (the stored
    /// blocks, then the current stream normalized here), then their weighted sum.
    let mixRow (t: int) =
        let dim = (mixCurrent :> IBuffer).Columns
        let states = mixCount + 1
        let scores = Span<float32>(mixScores, t * states, states)
        let current = ReadOnlySpan<float32>(mixCurrent.Data, t * dim, dim)
        let inverse = 1.0f / MathF.Sqrt(vector.DotF32(current, current) / float32 dim + 1e-6f)
        let queries = mixQueries.AsSingles()
        let root = MathF.Sqrt(float32 dim)
        for j in 0 .. mixQueryCount - 1 do
            let q = queries.Slice(j * dim, dim)
            for s in 0 .. mixCount - 1 do
                scores.[s] <- vector.DotF32(q, ReadOnlySpan<float32>(mixStates.[s].Data, t * dim, dim)) / root
            scores.[mixCount] <- vector.DotF32(q, current) * inverse / root
            vector.Softmax scores
            let o = Span<float32>(mixOutputs.[j].Data, t * (mixOutputs.[j] :> IBuffer).Columns, dim)
            o.Clear()
            for s in 0 .. mixCount - 1 do
                vector.Axpy(scores.[s], ReadOnlySpan<float32>(mixStates.[s].Data, t * dim, dim), o)
            vector.Axpy(scores.[mixCount] * inverse, current, o)

    let mixJob = { new IChunkJob with member _.Execute t = mixRow t }

    /// The values of an F32 CPU weight (its row range).
    static member private Singles(w: IWeight) : ReadOnlySpan<float32> =
        let c =
            match w with
            | :? CpuWeight as c -> c
            | other -> invalidArg (nameof w) $"Expected a CPU weight, got %s{other.GetType().Name}"
        if c.Tensor.Type <> GgmlType.F32 then invalidArg (nameof w) $"'%s{c.Tensor.Name}' must be F32, it is %A{c.Tensor.Type}"
        c.Tensor.AsSingles().Slice(c.FirstRow * c.Tensor.Columns, c.RowCount * c.Tensor.Columns)

    /// output[t] = x[t] / sqrt(mean(x[t]^2) + eps), with no weight.
    member _.PlainNorm(output: IBuffer, x: IBuffer, rows: int, eps: float32) =
        let n = x.Columns
        rowsOf x rows n "PlainNorm"
        rowsOf output rows n "PlainNorm"
        let o = buffer output
        let i = buffer x
        let w = onesOf n
        for t in 0 .. rows - 1 do
            vector.RmsNorm((o.Row t).Slice(0, n), Span<float32>.op_Implicit (i.Row t), w, eps)

    /// The first <paramref name="columns"/> values of row t multiplied by factors[t].
    member _.ScaleRows(x: IBuffer, rows: int, columns: int, factors: float32[]) =
        rowsOf x rows columns "ScaleRows"
        let b = buffer x
        for t in 0 .. rows - 1 do
            let f = factors.[t]
            let row = (b.Row t).Slice(0, columns)
            for i in 0 .. columns - 1 do row.[i] <- row.[i] * f

    /// Each of the <paramref name="heads"/> segments of <paramref name="width"/> values of every
    /// row multiplied by its channels' scale (a [heads x width] F32 weight, when given), then
    /// scaled down to an L2 norm of at most <paramref name="threshold"/>: x * t / max(|x|, t).
    member _.ClipHeads(x: IBuffer, rows: int, heads: int, width: int, scale: IWeight voption, threshold: float32) =
        rowsOf x rows (heads * width) "ClipHeads"
        let b = buffer x
        for t in 0 .. rows - 1 do
            let row = b.Row t
            for h in 0 .. heads - 1 do
                let segment = row.Slice(h * width, width)
                match scale with
                | ValueSome w ->
                    let s = (InklingOperations.Singles w).Slice(h * width, width)
                    for i in 0 .. width - 1 do segment.[i] <- segment.[i] * s.[i]
                | ValueNone -> ()
                let norm = MathF.Sqrt(vector.DotF32(Span<float32>.op_Implicit segment, Span<float32>.op_Implicit segment))
                let factor = threshold / MathF.Max(norm, threshold)
                for i in 0 .. width - 1 do segment.[i] <- segment.[i] * factor

    /// x[t][i] *= sigmoid(gate[t][i]) for the first <paramref name="columns"/> values.
    member _.SigmoidGate(x: IBuffer, gate: IBuffer, rows: int, columns: int) =
        rowsOf x rows columns "SigmoidGate"
        rowsOf gate rows columns "SigmoidGate"
        let xb = buffer x
        let gb = buffer gate
        for t in 0 .. rows - 1 do
            let row = xb.Row t
            let g = gb.Row t
            for i in 0 .. columns - 1 do row.[i] <- row.[i] / (1.0f + MathF.Exp(-g.[i]))

    /// SiTU of fused gate/up rows: output[t][i] = beta * tanh(g / beta) * sigmoid(g) * up, with
    /// g = gateUp[t][i], up = gateUp[t][hidden + i], up capped as lb * tanh(up / lb) when lb > 0.
    member _.Situ(output: IBuffer, gateUp: IBuffer, rows: int, hidden: int, beta: float32, linearBeta: float32) =
        rowsOf gateUp rows (2 * hidden) "Situ"
        rowsOf output rows hidden "Situ"
        let ob = buffer output
        let gb = buffer gateUp
        for t in 0 .. rows - 1 do
            let o = ob.Row t
            let gu = gb.Row t
            for i in 0 .. hidden - 1 do
                let g = gu.[i]
                let up = gu.[hidden + i]
                let u = if linearBeta > 0.0f then linearBeta * MathF.Tanh(up / linearBeta) else up
                o.[i] <- beta * MathF.Tanh(g / beta) / (1.0f + MathF.Exp(-g)) * u

    /// The first <paramref name="columns"/> values of every row replaced by their tanh.
    member _.Tanh(x: IBuffer, rows: int, columns: int) =
        rowsOf x rows columns "Tanh"
        let b = buffer x
        for t in 0 .. rows - 1 do
            let row = b.Row t
            for i in 0 .. columns - 1 do row.[i] <- MathF.Tanh row.[i]

    /// output[t] = [a[t] | b[t]] (a's columns, then b's).
    member _.Concatenate(output: IBuffer, a: IBuffer, b: IBuffer, rows: int) =
        rowsOf output rows (a.Columns + b.Columns) "Concatenate"
        rowsOf a rows a.Columns "Concatenate"
        rowsOf b rows b.Columns "Concatenate"
        let ob = buffer output
        let ab = buffer a
        let bb = buffer b
        for t in 0 .. rows - 1 do
            let o = ob.Row t
            (ab.Row t).CopyTo(o.Slice(0, a.Columns))
            (bb.Row t).CopyTo(o.Slice(a.Columns, b.Columns))

    /// The loop's control of a stream: cur = cur - forget * cur + gain * message (forget and gain
    /// already through their tanh).
    member _.Steer(current: IBuffer, message: IBuffer, forget: IBuffer, gain: IBuffer, rows: int) =
        let n = current.Columns
        rowsOf message rows n "Steer"
        rowsOf forget rows n "Steer"
        rowsOf gain rows n "Steer"
        rowsOf current rows n "Steer"
        let cb = buffer current
        let mb = buffer message
        let fb = buffer forget
        let gb = buffer gain
        for t in 0 .. rows - 1 do
            let c = cb.Row t
            let m = mb.Row t
            let f = fb.Row t
            let g = gb.Row t
            for i in 0 .. n - 1 do c.[i] <- c.[i] - f.[i] * c.[i] + g.[i] * m.[i]

    /// The causal short convolution of <paramref name="channels"/> channels with a residual: for
    /// row t, out = (u(t) + sum over lags l of (w[c, taps - 1 - l] + dyn) * u(t - l)) / sqrt((dyn ?
    /// 2 : 1) * taps + 1), with weight [channels x taps] and, when given, input-dependent taps
    /// [rows x heads * taps] (per head h of the channels, lag l at h * taps + l). u(t - l) is the
    /// input row t - l when it belongs to the row's sequence in this step (rows of a sequence are
    /// consecutive; first[t] is its first row), else the sequence's history: the last taps - 1
    /// inputs before its first row's position, history[j] for position p - (taps - 1) + j at
    /// states[stateOf[t]][historyOf[t] + j * stride + c]; positions before 0 read 0. Afterwards each sequence's
    /// history holds its last taps - 1 inputs, and each of the <paramref name="checkpointCount"/>
    /// checkpoints (row checkpointRows[i], in the same layout in checkpointStates[i]) the history as
    /// it stands after its row.
    member _.ShortConvolution(output: IBuffer, input: IBuffer, rows: int, channels: int, weight: IWeight, taps: IBuffer voption, heads: int,
                              states: float32[][], stateOf: int[], historyOf: int[], stride: int, positions: int[], first: int[],
                              checkpointRows: int[], checkpointStates: float32[][], checkpointCount: int) =
        rowsOf input rows channels "ShortConvolution"
        rowsOf output rows channels "ShortConvolution"
        let w = InklingOperations.Singles weight
        let length = w.Length / channels
        if w.Length <> channels * length || length < 2 then invalidArg (nameof weight) $"ShortConvolution: weight of %d{w.Length} values for %d{channels} channels"
        match taps with
        | ValueSome d -> rowsOf d rows (heads * length) "ShortConvolution"
        | ValueNone -> ()
        if heads <= 0 || channels % heads <> 0 then invalidArg (nameof heads) $"ShortConvolution: %d{channels} channels in %d{heads} heads"
        let ib = buffer input
        let ob = buffer output
        let perHead = channels / heads
        let norm = 1.0f / MathF.Sqrt(float32 ((if taps.IsSome then 2 else 1) * length + 1))
        let lags = length - 1
        let tapRows = match taps with ValueSome d -> buffer d | ValueNone -> Unchecked.defaultof<CpuBuffer>
        let tapStride = match taps with ValueSome d -> d.Columns | ValueNone -> 0
        let width = input.Columns
        for t in 0 .. rows - 1 do
            let f = first.[t]
            let u = ib.Row t
            let o = ob.Row t
            let p0 = positions.[f]
            let position = positions.[t]
            let history = historyOf.[t]
            let state = states.[stateOf.[t]]
            for c in 0 .. channels - 1 do
                let tapBase = t * tapStride + (c / perHead) * length
                let mutable sum = 0.0f
                for l in 0 .. lags do
                    let value =
                        if l = 0 then u.[c]
                        elif l <= t - f then ib.Data.[(t - l) * width + c]
                        elif position - l < 0 then 0.0f
                        else state.[history + (position - l - p0 + lags) * stride + c]
                    let k = if tapStride > 0 then w.[c * length + lags - l] + tapRows.Data.[tapBase + l] else w.[c * length + lags - l]
                    sum <- sum + k * value
                o.[c] <- (u.[c] + sum) * norm
        // Checkpoints first: the history after their row, from the rows or the old history (read
        // before the live history below is overwritten).
        for c in 0 .. checkpointCount - 1 do
            let r = checkpointRows.[c]
            let f = first.[r]
            let p0 = positions.[f]
            let pr = positions.[r]
            let live = states.[stateOf.[r]]
            let target = checkpointStates.[c]
            let history = historyOf.[r]
            for j in 0 .. lags - 1 do
                let position = pr - lags + 1 + j
                let at = history + j * stride
                if position >= p0 then
                    ReadOnlySpan<float32>(ib.Data, (f + position - p0) * input.Columns, channels).CopyTo(Span<float32>(target, at, channels))
                elif position < 0 then Span<float32>(target, at, channels).Clear()
                else ReadOnlySpan<float32>(live, history + (position - p0 + lags) * stride, channels).CopyTo(Span<float32>(target, at, channels))
        // Each sequence's new history: its last taps - 1 inputs, from its rows or its old history
        // (read before it is overwritten: positions only move forward).
        let mutable t = 0
        while t < rows do
            let f = first.[t]
            let mutable last = t
            while last + 1 < rows && first.[last + 1] = f do last <- last + 1
            let history = historyOf.[f]
            let state = states.[stateOf.[f]]
            let p0 = positions.[f]
            let pLast = positions.[last]
            // Oldest first: each slot j takes the input of position pLast - lags + 1 + j, whose
            // source (a row, or the old slot j + rows) is never a slot already rewritten.
            for j in 0 .. lags - 1 do
                let position = pLast - lags + 1 + j
                let target = history + j * stride
                if position >= p0 then
                    ReadOnlySpan<float32>(ib.Data, (f + position - p0) * input.Columns, channels).CopyTo(Span<float32>(state, target, channels))
                elif position < 0 then Span<float32>(state, target, channels).Clear()
                else
                    let source = history + (position - p0 + lags) * stride
                    if source <> target then ReadOnlySpan<float32>(state, source, channels).CopyTo(Span<float32>(state, target, channels))
            t <- last + 1

    /// Attention of each query over the normalized states: stored (already normalized) blocks and
    /// the current stream (normalized here, eps 1e-6), for each of the queries ([queries x Dim]
    /// F32): out_j[t] = sum_s softmax_s(q_j . S_s / sqrt Dim) S_s, into outputs[j].
    member _.MixDepth(outputs: IBuffer[], states: IBuffer[], count: int, current: IBuffer, queries: IWeight, rows: int) =
        let dim = current.Columns
        let q = hostOf queries
        if q.Columns <> dim || q.Rows > outputs.Length then invalidArg (nameof queries) $"MixDepth: %d{q.Rows} queries of %d{q.Columns} for %d{outputs.Length} outputs of %d{dim}"
        if count > states.Length then invalidArg (nameof count) "MixDepth: more states than given"
        rowsOf current rows dim "MixDepth"
        for j in 0 .. q.Rows - 1 do rowsOf outputs.[j] rows dim "MixDepth"
        for s in 0 .. count - 1 do rowsOf states.[s] rows dim "MixDepth"
        if mixOutputs.Length < outputs.Length then mixOutputs <- Array.zeroCreate outputs.Length
        if mixStates.Length < count then mixStates <- Array.zeroCreate count
        for j in 0 .. q.Rows - 1 do mixOutputs.[j] <- buffer outputs.[j]
        for s in 0 .. count - 1 do mixStates.[s] <- buffer states.[s]
        if mixScores.Length < rows * (count + 1) then mixScores <- Array.zeroCreate (max (rows * (count + 1)) (2 * mixScores.Length))
        mixCount <- count
        mixCurrent <- buffer current
        mixQueries <- q
        mixQueryCount <- q.Rows
        try
            if int64 rows * int64 (count + 1) * int64 dim * int64 (2 * q.Rows) < parallelThreshold then
                for t in 0 .. rows - 1 do mixRow t
            else workers.Run(mixJob, rows, threads)
        finally
            mixCurrent <- Unchecked.defaultof<_>
            mixQueries <- Unchecked.defaultof<_>
            Array.Clear(mixOutputs)
            Array.Clear(mixStates)

    /// Causal attention with a learned relative bias, a sink and an optional window, over the
    /// paged keys and values of <paramref name="layer"/>: for row t (at positions[t]) and head h,
    /// logit(j) = q . k_j / sqrt headDim + bias(d) - sink[t][h] for the keys j at distances d =
    /// position - j within the window (all earlier keys without one), bias(d) = relativeBias[d] .
    /// r[t][h] for d below the extent, else 0; the softmax has one more logit 0 (the sink), and
    /// the output is the mix of the values. q [heads x headDim], r [heads x relative] and sink
    /// [heads] per row; relativeBias [extent x relative] F32.
    member _.RelativeAttention(output: IBuffer, q: IBuffer, r: IBuffer, sink: IBuffer, rows: int, pool: IKvPool, layer: int, attention: AttentionRows,
                               positions: int[], heads: int, relativeBias: IWeight, window: int) =
        let p =
            match pool with
            | :? CpuKvPool as k -> k
            | other -> invalidArg (nameof pool) $"Expected a CPU KV pool, got %s{other.GetType().Name}"
        let headDim = pool.HeadDim
        let bias = hostOf relativeBias
        let relative = bias.Columns
        rowsOf q rows (heads * headDim) "RelativeAttention"
        rowsOf output rows (heads * headDim) "RelativeAttention"
        rowsOf r rows (heads * relative) "RelativeAttention"
        rowsOf sink rows heads "RelativeAttention"
        if heads % pool.KvHeads <> 0 then invalidArg (nameof heads) "RelativeAttention: query heads must be a multiple of KV heads"
        if uint layer >= uint pool.Layers then raise (ArgumentOutOfRangeException(nameof layer, layer, "Layer outside the pool"))
        let indices (b: IIndexBuffer) =
            match b with
            | :? CpuIndexBuffer as c -> c.Data
            | other -> invalidArg (nameof b) $"Expected a CPU index buffer, got %s{other.GetType().Name}"
        attOutput <- buffer output
        attQ <- buffer q
        attR <- buffer r
        attSink <- buffer sink
        attBias <- bias
        attPool <- p
        attLayer <- layer
        attPositions <- positions
        attOffsets <- indices attention.TableOffsets
        attTables <- indices attention.Tables
        attHeads <- heads
        attKvHeads <- pool.KvHeads
        attHeadDim <- headDim
        attRelative <- relative
        attExtent <- bias.Rows
        attWindow <- window
        try
            let mutable work = 0L
            for t in 0 .. rows - 1 do
                work <- work + int64 (if window > 0 then min window (positions.[t] + 1) else positions.[t] + 1)
            if work * int64 heads * int64 headDim < parallelThreshold then
                for job in 0 .. rows * heads - 1 do attentionHead job
            else workers.Run(attentionJob, rows * heads, threads)
        finally
            attOutput <- Unchecked.defaultof<_>
            attQ <- Unchecked.defaultof<_>
            attR <- Unchecked.defaultof<_>
            attSink <- Unchecked.defaultof<_>
            attBias <- Unchecked.defaultof<_>
            attPool <- Unchecked.defaultof<_>
            attPositions <- Array.empty
            attOffsets <- Array.empty
            attTables <- Array.empty
