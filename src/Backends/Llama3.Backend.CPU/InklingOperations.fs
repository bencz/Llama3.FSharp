namespace Llama3.Backend.Cpu

open System
open System.Threading
open Llama3.Core
open Llama3.Simd

/// The convolution histories of the CPU: one array per slot, allocated when the slot is first
/// written (any number of slots costs nothing until used).
[<Sealed>]
type CpuConvolutionStates(slots: int, floatsPerSlot: int) =
    do
        if slots <= 0 then invalidArg (nameof slots) "Convolution states need slots"
        if floatsPerSlot < 0 then invalidArg (nameof floatsPerSlot) "A slot holds no negative count of floats"
    let states = Array.zeroCreate<float32[]> slots
    let check (slot: int) =
        if uint slot >= uint slots then raise (ArgumentOutOfRangeException(nameof slot, slot, "State slot outside the slots"))

    /// Slot <paramref name="slot"/>'s histories (allocated on first use).
    member _.Slot(slot: int) =
        check slot
        if isNull states.[slot] then states.[slot] <- Array.zeroCreate<float32> floatsPerSlot
        states.[slot]

    interface IConvolutionStates with
        member _.Slots = slots
        member _.FloatsPerSlot = floatsPerSlot
        member this.Copy(source, destination) =
            check destination
            if source = -1 then Array.Clear(this.Slot destination)
            else
                check source
                if source <> destination then (this.Slot source).AsSpan().CopyTo((this.Slot destination).AsSpan())
        member _.Dispose() = ()

/// The operations of Inkling 2's decoder on the CPU beyond IComputeBackend's, over CPU buffers and
/// weights. Every reduction of a row depends only on that row and its own sequence (its earlier
/// rows in the step and its recurrent state), so a sequence computes the same values alone or in
/// any batch. The costly ones (attention, the mixture over the depth) run on the host's worker
/// pool; job state is set per call and nothing is allocated per call in steady state. Not
/// reentrant, as the backend: MixDepth and RelativeAttention at once on one instance raise
/// InvalidOperationException.
[<Sealed>]
type InklingOperations(backend: CpuBackend) =
    let threads = backend.Threads
    let workers = CpuWorkerPool.Host
    let vector = backend.Kernels.Vector
    /// Below this many multiply-adds a job runs on the calling thread.
    let parallelThreshold = 32_768L * int64 threads
    let mutable ones = Array.empty<float32>
    let mutable busy = 0

    /// Claims the job state for one operation; paired with release in a finally block.
    let claim () =
        if Interlocked.Exchange(&busy, 1) = 1 then
            invalidOp "InklingOperations is not reentrant: two steps are using it concurrently"

    let release () = Volatile.Write(&busy, 0)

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
    let mutable mixStates = Unchecked.defaultof<CpuBuffer>
    let mutable mixStride = 0
    let mutable mixCount = 0
    let mutable mixCurrent = Unchecked.defaultof<CpuBuffer>
    let mutable mixQueries = Unchecked.defaultof<HostTensor>
    let mutable mixQueryCount = 0
    let mutable mixScores = Array.empty<float32>

    /// n ones (shared): a call works on its own reference, and a longer array replaces the shared
    /// one only while that one is shorter, so it never shrinks under a race.
    let onesOf (n: int) =
        let mutable o = Volatile.Read(&ones)
        if o.Length < n then
            let longer = Array.create n 1.0f
            let mutable seen = o
            while seen.Length < n && not (obj.ReferenceEquals(Interlocked.CompareExchange(&ones, longer, seen), seen)) do
                seen <- Volatile.Read(&ones)
            o <- longer
        ReadOnlySpan<float32>(o, 0, n)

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
                scores.[s] <- vector.DotF32(q, ReadOnlySpan<float32>(mixStates.Data, (s * mixStride + t) * dim, dim)) / root
            scores.[mixCount] <- vector.DotF32(q, current) * inverse / root
            vector.Softmax scores
            let o = Span<float32>(mixOutputs.[j].Data, t * (mixOutputs.[j] :> IBuffer).Columns, dim)
            o.Clear()
            for s in 0 .. mixCount - 1 do
                vector.Axpy(scores.[s], ReadOnlySpan<float32>(mixStates.Data, (s * mixStride + t) * dim, dim), o)
            vector.Axpy(scores.[mixCount] * inverse, current, o)

    let mixJob = { new IChunkJob with member _.Execute t = mixRow t }

    /// output[t] = x[t] / sqrt(mean(x[t]^2) + eps), with no weight.
    member _.PlainNorm(output: IBuffer, x: IBuffer, rows: int, eps: float32) =
        let n = x.Columns
        OperationChecks.bufferRowsColumns x rows n "PlainNorm"
        OperationChecks.bufferRowsColumns output rows n "PlainNorm"
        let o = CpuArgs.buffer output
        let i = CpuArgs.buffer x
        let w = onesOf n
        for t in 0 .. rows - 1 do
            vector.RmsNorm((o.Row t).Slice(0, n), Span<float32>.op_Implicit (i.Row t), w, eps)

    /// The first <paramref name="columns"/> values of row t multiplied by factors[t].
    member _.ScaleRows(x: IBuffer, rows: int, columns: int, factors: IBuffer) =
        OperationChecks.bufferRowsColumns x rows columns "ScaleRows"
        OperationChecks.bufferRows factors rows "ScaleRows"
        let b = CpuArgs.buffer x
        let fb = CpuArgs.buffer factors
        for t in 0 .. rows - 1 do
            let f = fb.Data.[t * factors.Columns]
            let row = (b.Row t).Slice(0, columns)
            for i in 0 .. columns - 1 do row.[i] <- row.[i] * f

    /// Each of the <paramref name="heads"/> segments of <paramref name="width"/> values of every
    /// row multiplied by its channels' scale (a [heads x width] F32 weight, when given), then
    /// scaled down to an L2 norm of at most <paramref name="threshold"/>: x * t / max(|x|, t).
    member _.ClipHeads(x: IBuffer, rows: int, heads: int, width: int, scale: IWeight voption, threshold: float32) =
        OperationChecks.bufferRowsColumns x rows (heads * width) "ClipHeads"
        let b = CpuArgs.buffer x
        for t in 0 .. rows - 1 do
            let row = b.Row t
            for h in 0 .. heads - 1 do
                let segment = row.Slice(h * width, width)
                match scale with
                | ValueSome w ->
                    let s = (CpuArgs.singles w).Slice(h * width, width)
                    for i in 0 .. width - 1 do segment.[i] <- segment.[i] * s.[i]
                | ValueNone -> ()
                let norm = MathF.Sqrt(vector.DotF32(Span<float32>.op_Implicit segment, Span<float32>.op_Implicit segment))
                let factor = threshold / MathF.Max(norm, threshold)
                for i in 0 .. width - 1 do segment.[i] <- segment.[i] * factor

    /// x[t][i] *= sigmoid(gate[t][i]) for the first <paramref name="columns"/> values.
    member _.SigmoidGate(x: IBuffer, gate: IBuffer, rows: int, columns: int) =
        OperationChecks.bufferRowsColumns x rows columns "SigmoidGate"
        OperationChecks.bufferRowsColumns gate rows columns "SigmoidGate"
        let xb = CpuArgs.buffer x
        let gb = CpuArgs.buffer gate
        for t in 0 .. rows - 1 do
            let row = xb.Row t
            let g = gb.Row t
            for i in 0 .. columns - 1 do row.[i] <- row.[i] / (1.0f + MathF.Exp(-g.[i]))

    /// SiTU of fused gate/up rows: output[t][i] = beta * tanh(g / beta) * sigmoid(g) * up, with
    /// g = gateUp[t][i], up = gateUp[t][hidden + i], up capped as lb * tanh(up / lb) when lb > 0.
    member _.Situ(output: IBuffer, gateUp: IBuffer, rows: int, hidden: int, beta: float32, linearBeta: float32) =
        OperationChecks.bufferRowsColumns gateUp rows (2 * hidden) "Situ"
        OperationChecks.bufferRowsColumns output rows hidden "Situ"
        let ob = CpuArgs.buffer output
        let gb = CpuArgs.buffer gateUp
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
        OperationChecks.bufferRowsColumns x rows columns "Tanh"
        let b = CpuArgs.buffer x
        for t in 0 .. rows - 1 do
            let row = b.Row t
            for i in 0 .. columns - 1 do row.[i] <- MathF.Tanh row.[i]

    /// output[t] = [a[t] | b[t]] (a's columns, then b's).
    member _.Concatenate(output: IBuffer, a: IBuffer, b: IBuffer, rows: int) =
        OperationChecks.bufferRowsColumns output rows (a.Columns + b.Columns) "Concatenate"
        OperationChecks.bufferRowsColumns a rows a.Columns "Concatenate"
        OperationChecks.bufferRowsColumns b rows b.Columns "Concatenate"
        let ob = CpuArgs.buffer output
        let ab = CpuArgs.buffer a
        let bb = CpuArgs.buffer b
        for t in 0 .. rows - 1 do
            let o = ob.Row t
            (ab.Row t).CopyTo(o.Slice(0, a.Columns))
            (bb.Row t).CopyTo(o.Slice(a.Columns, b.Columns))

    /// The loop's control of a stream: cur = cur - forget * cur + gain * message (forget and gain
    /// already through their tanh).
    member _.Steer(current: IBuffer, message: IBuffer, forget: IBuffer, gain: IBuffer, rows: int) =
        let n = current.Columns
        OperationChecks.bufferRowsColumns message rows n "Steer"
        OperationChecks.bufferRowsColumns forget rows n "Steer"
        OperationChecks.bufferRowsColumns gain rows n "Steer"
        OperationChecks.bufferRowsColumns current rows n "Steer"
        let cb = CpuArgs.buffer current
        let mb = CpuArgs.buffer message
        let fb = CpuArgs.buffer forget
        let gb = CpuArgs.buffer gain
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
    /// float history + j * stride + c of slot slots[t]; positions before 0 read 0. Afterwards each
    /// sequence's history holds its last taps - 1 inputs, and each of the checkpointCount
    /// checkpoints (row checkpointRows[i], into slot checkpointSlots[i] at the same place) the
    /// history as it stands after its row (IInklingOperations.ShortConvolution).
    member _.ShortConvolution(output: IBuffer, input: IBuffer, rows: int, channels: int, weight: IWeight, taps: IBuffer voption, heads: int,
                              states: IConvolutionStates, slots: IIndexBuffer, history: int, stride: int, positions: IIndexBuffer, first: IIndexBuffer,
                              checkpointRows: IIndexBuffer, checkpointSlots: IIndexBuffer, checkpointCount: int) =
        OperationChecks.bufferRowsColumns input rows channels "ShortConvolution"
        OperationChecks.bufferRowsColumns output rows channels "ShortConvolution"
        let w = CpuArgs.singles weight
        let length = w.Length / channels
        if w.Length <> channels * length || length < 2 then invalidArg (nameof weight) $"ShortConvolution: weight of %d{w.Length} values for %d{channels} channels"
        match taps with
        | ValueSome d -> OperationChecks.bufferRowsColumns d rows (heads * length) "ShortConvolution"
        | ValueNone -> ()
        if heads <= 0 || channels % heads <> 0 then invalidArg (nameof heads) $"ShortConvolution: %d{channels} channels in %d{heads} heads"
        let bank =
            match states with
            | :? CpuConvolutionStates as c -> c
            | other -> invalidArg (nameof states) $"Expected CPU convolution states, got %s{other.GetType().Name}"
        OperationChecks.convolutionHistory states.FloatsPerSlot history stride channels (length - 1)
        let slotOf = CpuArgs.indices slots
        let positions = CpuArgs.indices positions
        let first = CpuArgs.indices first
        let checkpointRows = CpuArgs.indices checkpointRows
        let checkpointSlots = CpuArgs.indices checkpointSlots
        if slotOf.Length < rows || positions.Length < rows || first.Length < rows then
            invalidArg (nameof slots) "ShortConvolution: fewer slots, positions or first rows than rows"
        if checkpointCount < 0 || checkpointRows.Length < checkpointCount || checkpointSlots.Length < checkpointCount then
            invalidArg (nameof checkpointCount) "ShortConvolution: fewer checkpoint rows or slots than checkpoints"
        let ib = CpuArgs.buffer input
        let ob = CpuArgs.buffer output
        let perHead = channels / heads
        let norm = 1.0f / MathF.Sqrt(float32 ((if taps.IsSome then 2 else 1) * length + 1))
        let lags = length - 1
        let tapRows = match taps with ValueSome d -> CpuArgs.buffer d | ValueNone -> Unchecked.defaultof<CpuBuffer>
        let tapStride = match taps with ValueSome d -> d.Columns | ValueNone -> 0
        let width = input.Columns
        for t in 0 .. rows - 1 do
            let f = first.[t]
            let u = ib.Row t
            let o = ob.Row t
            let p0 = positions.[f]
            let position = positions.[t]
            let state = bank.Slot slotOf.[t]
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
            let live = bank.Slot slotOf.[r]
            let target = bank.Slot checkpointSlots.[c]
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
            let state = bank.Slot slotOf.[f]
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
    member _.MixDepth(outputs: IBuffer[], states: IBuffer, stride: int, count: int, current: IBuffer, queries: IWeight, rows: int) =
        let dim = current.Columns
        let q = CpuArgs.wholeF32 queries
        if q.Columns <> dim || q.Rows > outputs.Length then invalidArg (nameof queries) $"MixDepth: %d{q.Rows} queries of %d{q.Columns} for %d{outputs.Length} outputs of %d{dim}"
        OperationChecks.depthStates states stride count rows dim
        OperationChecks.bufferRowsColumns current rows dim "MixDepth"
        for j in 0 .. q.Rows - 1 do OperationChecks.bufferRowsColumns outputs.[j] rows dim "MixDepth"
        claim ()
        try
            if mixOutputs.Length < outputs.Length then mixOutputs <- Array.zeroCreate outputs.Length
            for j in 0 .. q.Rows - 1 do mixOutputs.[j] <- CpuArgs.buffer outputs.[j]
            mixStates <- CpuArgs.buffer states
            mixStride <- stride
            if mixScores.Length < rows * (count + 1) then mixScores <- Array.zeroCreate (max (rows * (count + 1)) (2 * mixScores.Length))
            mixCount <- count
            mixCurrent <- CpuArgs.buffer current
            mixQueries <- q
            mixQueryCount <- q.Rows
            if int64 rows * int64 (count + 1) * int64 dim * int64 (2 * q.Rows) < parallelThreshold then
                for t in 0 .. rows - 1 do mixRow t
            else workers.Run(mixJob, rows, threads)
        finally
            mixCurrent <- Unchecked.defaultof<_>
            mixQueries <- Unchecked.defaultof<_>
            Array.Clear(mixOutputs)
            mixStates <- Unchecked.defaultof<_>
            release ()

    /// Causal attention with a learned relative bias, a sink and an optional window, over the
    /// paged keys and values of <paramref name="layer"/>: for row t (at positions[t]) and head h,
    /// logit(j) = q . k_j / sqrt headDim + bias(d) - sink[t][h] for the keys j at distances d =
    /// position - j within the window (all earlier keys without one), bias(d) = relativeBias[d] .
    /// r[t][h] for d below the extent, else 0; the softmax has one more logit 0 (the sink), and
    /// the output is the mix of the values. q [heads x headDim], r [heads x relative] and sink
    /// [heads] per row; relativeBias [extent x relative] F32.
    member _.RelativeAttention(output: IBuffer, q: IBuffer, r: IBuffer, sink: IBuffer, rows: int, pool: IKvPool, layer: int, attention: AttentionRows,
                               positions: IIndexBuffer, heads: int, relativeBias: IWeight, window: int) =
        let p = CpuArgs.kvPool pool
        let positions = CpuArgs.indices positions
        let headDim = pool.HeadDim
        let bias = CpuArgs.wholeF32 relativeBias
        let relative = bias.Columns
        OperationChecks.bufferRowsColumns q rows (heads * headDim) "RelativeAttention"
        OperationChecks.bufferRowsColumns output rows (heads * headDim) "RelativeAttention"
        OperationChecks.bufferRowsColumns r rows (heads * relative) "RelativeAttention"
        OperationChecks.bufferRowsColumns sink rows heads "RelativeAttention"
        if heads % pool.KvHeads <> 0 then invalidArg (nameof heads) "RelativeAttention: query heads must be a multiple of KV heads"
        OperationChecks.kvLayer pool layer "RelativeAttention"
        if positions.Length < rows then invalidArg (nameof positions) "RelativeAttention: fewer positions than rows"
        if attention.TableOffsets.Length < rows then invalidArg (nameof attention) "RelativeAttention: fewer table offsets than rows"
        claim ()
        try
            attOutput <- CpuArgs.buffer output
            attQ <- CpuArgs.buffer q
            attR <- CpuArgs.buffer r
            attSink <- CpuArgs.buffer sink
            attBias <- bias
            attPool <- p
            attLayer <- layer
            attPositions <- positions
            attOffsets <- CpuArgs.indices attention.TableOffsets
            attTables <- CpuArgs.indices attention.Tables
            attHeads <- heads
            attKvHeads <- pool.KvHeads
            attHeadDim <- headDim
            attRelative <- relative
            attExtent <- bias.Rows
            attWindow <- window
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
            release ()

    /// Rows [sourceRow, sourceRow + rows) of source copied to rows [destinationRow, ...) of
    /// destination (same columns).
    member _.CopyRows(source: IBuffer, sourceRow: int, destination: IBuffer, destinationRow: int, rows: int) =
        OperationChecks.copyRows source sourceRow destination destinationRow rows
        let n = source.Columns
        Array.Copy((CpuArgs.buffer source).Data, sourceRow * n, (CpuArgs.buffer destination).Data, destinationRow * n, rows * n)

    /// The first rows of x set to zero.
    member _.ClearRows(x: IBuffer, rows: int) =
        OperationChecks.bufferRows x rows "ClearRows"
        (CpuArgs.buffer x).Data.AsSpan(0, rows * x.Columns).Clear()

    interface IInklingOperations with
        /// The CPU's operations hold nothing to release.
        member _.Dispose() = ()
        member this.PlainNorm(output, x, rows, eps) = this.PlainNorm(output, x, rows, eps)
        member this.ScaleRows(x, rows, columns, factors) = this.ScaleRows(x, rows, columns, factors)
        member this.ClipHeads(x, rows, heads, width, scale, threshold) = this.ClipHeads(x, rows, heads, width, scale, threshold)
        member this.SigmoidGate(x, gate, rows, columns) = this.SigmoidGate(x, gate, rows, columns)
        member this.Situ(output, gateUp, rows, hidden, beta, linearBeta) = this.Situ(output, gateUp, rows, hidden, beta, linearBeta)
        member this.Tanh(x, rows, columns) = this.Tanh(x, rows, columns)
        member this.Concatenate(output, a, b, rows) = this.Concatenate(output, a, b, rows)
        member this.Steer(current, message, forget, gain, rows) = this.Steer(current, message, forget, gain, rows)
        member this.CopyRows(source, sourceRow, destination, destinationRow, rows) = this.CopyRows(source, sourceRow, destination, destinationRow, rows)
        member this.ClearRows(x, rows) = this.ClearRows(x, rows)
        member _.CreateStates(slots, floatsPerSlot) = new CpuConvolutionStates(slots, floatsPerSlot) :> IConvolutionStates
        member this.ShortConvolution(output, input, rows, channels, weight, taps, heads, states, slots, history, stride, positions, first,
                                     checkpointRows, checkpointSlots, checkpointCount) =
            this.ShortConvolution(output, input, rows, channels, weight, taps, heads, states, slots, history, stride, positions, first,
                                  checkpointRows, checkpointSlots, checkpointCount)
        member this.MixDepth(outputs, states, stride, count, current, queries, rows) = this.MixDepth(outputs, states, stride, count, current, queries, rows)
        member this.RelativeAttention(output, q, r, sink, rows, pool, layer, attention, positions, heads, relativeBias, window) =
            this.RelativeAttention(output, q, r, sink, rows, pool, layer, attention, positions, heads, relativeBias, window)
