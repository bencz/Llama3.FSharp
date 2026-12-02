namespace Llama3.Runtime

open System
open System.Collections.Generic
open System.Numerics
open Llama3.Core
open Llama3.Backend.Cpu

/// One physical Inkling 2 layer's weights on the device, and the products of its attention input
/// (unsteered and steered: a steered window layer has three inputs).
type internal InklingLayer =
    { Swa: bool
      Norms: IWeight[]
      Wq: IWeight
      Wk: IWeight
      Wv: IWeight
      Wo: IWeight
      Gate: IWeight
      QClip: IWeight
      Sink: IWeight
      Relative: IWeight
      RelativeBias: IWeight
      RelativeClip: IWeight
      KConv: IWeight
      VConv: IWeight
      AttentionConv: IWeight
      FfnConv: IWeight
      KTaps: IWeight voption
      VTaps: IWeight voption
      AttentionQuery: IWeight voption
      FfnQuery: IWeight
      FfnNorm: IWeight
      Router: IWeight
      RouterBias: float32[]
      GateUp: IWeight[]
      Down: IWeight[]
      MessageQuery: IWeight voption
      ControlDown: IWeight[]
      ControlGain: IWeight[]
      ControlForget: IWeight[]
      mutable Products: IBuffer[] * IBuffer[] * IWeight[]
      mutable SteeredProducts: IBuffer[] * IBuffer[] * IWeight[] }

/// Inkling 2's decoder on the CPU (block 04): the embedding rows normalized; per layer visit the
/// attention inputs mixed over the depth (learned queries over the normalized outputs of earlier
/// residual blocks and the current stream), separate q/k/v inputs on full-attention layers, causal
/// short convolutions on K, V and both outputs (input-dependent taps on K and V of full-attention
/// layers) with a recurrent history per sequence, L2 clips of q, k and the relative queries, value
/// RMS norms, attention with a learned relative bias by distance, a sink and a sliding window on
/// window layers, q and the relative queries scaled by log position on full-attention layers, a
/// sigmoid output gate; the residual stream restarted at every block's first layer; a
/// sigmoid-routed mixture of experts (selection bias, normalized and scaled weights, SiTU); the loop
/// variant's core layers run several passes, the later ones steered by messages mixed from the
/// previous pass; the output mixed over the depth, normalized, classified and soft-capped. Each
/// layer visit has its own KV layer and its own convolution history. Every reduction of a row
/// depends only on that row and its sequence, so a sequence computes the same values alone or in
/// any batch. Not thread-safe: one caller drives it.
[<Sealed>]
type InklingDecoder(model: HostModel, cpu: CpuBackend, kv: KvLayout, limits: StepLimits, stateSlots: int) =
    let limits = limits.Validate()
    let config = model.Config
    let ic = config.Inkling.Value
    let moe = config.Moe.Value
    let weights = model.Inkling.Value
    let backend = cpu :> IComputeBackend
    let ops = InklingOperations(cpu)
    let dim = config.Dim
    let heads = config.NumHeads
    let kvHeads = config.NumKvHeads
    let headDim = config.HeadDim
    let kvDim = config.KvDim
    let qDim = config.QDim
    let relative = ic.RelativeLength
    let taps = ic.ConvLength
    let lags = taps - 1
    let hidden = moe.ExpertHiddenDim
    let experts = moe.ExpertCount
    let k = moe.ExpertsPerToken
    let eps = config.NormEps
    let visits = ic.Visits config.NumLayers
    /// Channels of a visit's convolution history: K, V, the attention output, the FFN output.
    let channels = 2 * kvDim + 2 * dim
    let historyFloats = int64 visits.Length * int64 lags * int64 channels
    do
        if stateSlots <= 0 then invalidArg (nameof stateSlots) "Inkling 2 needs recurrent state slots"
        if historyFloats > int64 Array.MaxLength then
            invalidArg (nameof model) $"A state slot of %d{historyFloats} floats does not fit an array"
        if kv.BlockSize <= 0 || kv.BlockSize &&& (kv.BlockSize - 1) <> 0 then invalidArg (nameof kv) "The block size is a power of two"
    let slotFloats = int historyFloats
    /// One array per slot (any number of slots), allocated when the slot is first written: the
    /// histories of every visit.
    let states = Array.zeroCreate<float32[]> stateSlots
    let slotOf (s: int) =
        if isNull states.[s] then states.[s] <- Array.zeroCreate<float32> slotFloats
        states.[s]
    let checkpointStates = Array.zeroCreate<float32[]> limits.MaxRows
    /// Per slot, the position its history ends before: the next position a sequence in it feeds.
    let nextPosition = Array.zeroCreate<int> stateSlots
    let blockShift = BitOperations.Log2(uint kv.BlockSize)
    let pushes = visits |> Array.filter (fun ip -> ip % ic.ResidualBlock = 0) |> Array.length
    let resources = List<IDisposable>()
    let track (d: #IDisposable) =
        resources.Add d
        d

    // ---- weights (zero-copy views of the host tensors) ----
    let load (t: HostTensor) = track (backend.LoadWeight t)
    let ones = track (backend.LoadWeight(HostTensor.OfSingles("ones", [| int64 headDim |], ReadOnlySpan(Array.create headDim 1.0f))))
    let tokenNorm = load weights.TokenNorm
    let outputQuery = load weights.OutputQuery
    let outputNorm = load model.OutputNorm
    let classifierStack = load model.Output
    /// The classifier without its padding rows.
    let classifier = track (backend.SliceRows(classifierStack, 0, config.VocabSize))

    let layers =
        weights.Layers
        |> Array.mapi (fun index l ->
            let swa = ic.SlidingWindow.[index]
            let opt (t: HostTensor option) = match t with Some t -> ValueSome(load t) | None -> ValueNone
            let gateUp = load l.GateUp
            let down = load l.Down
            { Swa = swa
              Norms = (if swa then [| load l.Norm.Value |] else [| load l.QNorm.Value; load l.KNorm.Value; load l.VNorm.Value |])
              Wq = load l.Wq
              Wk = load l.Wk
              Wv = load l.Wv
              Wo = load l.Wo
              Gate = load l.Gate
              QClip = load l.QClip
              Sink = load l.Sink
              Relative = load l.Relative
              RelativeBias = load l.RelativeBias
              RelativeClip = load l.RelativeClip
              KConv = load l.KConv
              VConv = load l.VConv
              AttentionConv = load l.AttentionConv
              FfnConv = load l.FfnConv
              KTaps = opt l.KTaps
              VTaps = opt l.VTaps
              AttentionQuery = opt l.AttentionQuery
              FfnQuery = load l.FfnQuery
              FfnNorm = load l.FfnNorm
              Router = load l.Router
              RouterBias = (match l.RouterBias with Some b -> b.AsSingles().ToArray() | None -> Array.zeroCreate experts)
              GateUp = Array.init experts (fun e -> track (backend.SliceRows(gateUp, e * 2 * hidden, 2 * hidden)))
              Down = Array.init experts (fun e -> track (backend.SliceRows(down, e * dim, dim)))
              MessageQuery = (match l.Loop with Some g -> ValueSome(load g.MessageQuery) | None -> ValueNone)
              ControlDown = (match l.Loop with Some g -> g.Down |> Array.map load | None -> Array.empty)
              ControlGain = (match l.Loop with Some g -> g.Gain |> Array.map load | None -> Array.empty)
              ControlForget = (match l.Loop with Some g -> g.Forget |> Array.map load | None -> Array.empty)
              Products = (Array.empty, Array.empty, Array.empty)
              SteeredProducts = (Array.empty, Array.empty, Array.empty) })

    // ---- activations (MaxRows rows each) ----
    let rows' = limits.MaxRows
    let buffer columns = track (backend.Allocate(rows', columns))
    let x = buffer dim
    let saved = buffer dim
    let prelude = buffer dim
    let bankOutput = buffer dim
    let mixed = Array.init 3 (fun _ -> buffer dim)
    let normed = Array.init 3 (fun _ -> buffer dim)
    let messages = Array.init 4 (fun _ -> buffer dim)
    let blocks = Array.init pushes (fun _ -> buffer dim)
    let q = buffer qDim
    let kRaw = buffer kvDim
    let vRaw = buffer kvDim
    let keys = buffer kvDim
    let values = buffer kvDim
    let relativeQ = buffer (heads * relative)
    let sinks = buffer heads
    let gate = buffer qDim
    let attended = buffer qDim
    let kTaps = buffer (kvHeads * taps)
    let vTaps = buffer (kvHeads * taps)
    let projected = buffer dim
    let convolved = buffer dim
    let ffn = buffer dim
    let ffnNormed = buffer dim
    let routerLogits = buffer experts
    let expertOutputs = track (backend.Allocate(rows' * k, dim))
    let expertWeights = buffer k
    let expertInputs = Array.init k (fun _ -> buffer dim)
    let expertGateUp = Array.init k (fun _ -> buffer (2 * hidden))
    let expertActivations = Array.init k (fun _ -> buffer hidden)
    let expertResults = Array.init k (fun _ -> buffer dim)
    let controlNormed = buffer dim
    let messageNormed = buffer dim
    let joined = buffer (2 * dim)
    let rank = match ic.Loop with Some l -> l.GateRank | None -> 1
    let controlGate = buffer rank
    let gain = buffer dim
    let forget = buffer dim
    let outputMixed = buffer dim
    let outputNormed = buffer dim
    let samples = buffer dim
    let logits = track (backend.Allocate(limits.MaxSamples, config.VocabSize))
    let positionsIndex = track (backend.AllocateIndices rows')
    let slotsIndex = track (backend.AllocateIndices rows')
    let offsetsIndex = track (backend.AllocateIndices rows')
    let lengthsIndex = track (backend.AllocateIndices rows')
    let tablesIndex = track (backend.AllocateIndices limits.MaxTableEntries)
    let sampleIndex = track (backend.AllocateIndices limits.MaxSamples)
    let gatherIndices = Array.init k (fun _ -> track (backend.AllocateIndices rows'))
    let scatterIndices = Array.init k (fun _ -> track (backend.AllocateIndices rows'))
    let attention = { TableOffsets = offsetsIndex; Lengths = lengthsIndex; Tables = tablesIndex }
    let pool = track (backend.CreateKvPool(kv.Blocks, kv.BlockSize, visits.Length, kvHeads, headDim, false))

    // ---- per-step host state ----
    let embedded = Array.zeroCreate<float32> (rows' * dim)
    let positions = Array.zeroCreate<int> rows'
    let first = Array.zeroCreate<int> rows'
    let historyOf = Array.zeroCreate<int> rows'
    let stateOf = Array.zeroCreate<int> rows'
    let tau = Array.zeroCreate<float32> rows'
    let gatherHost = Array.init k (fun _ -> Array.zeroCreate<int> rows')
    let scatterHost = Array.init k (fun _ -> Array.zeroCreate<int> rows')
    let chosen = Array.zeroCreate<int> (rows' * k)
    let chosenWeights = Array.zeroCreate<float32> (rows' * k)
    let start = Array.zeroCreate<int> (experts + 1)
    let routed = Array.zeroCreate<int> (rows' * k)
    let selection = Array.zeroCreate<float32> experts
    let taken = Array.zeroCreate<bool> experts
    let gateUpInputs = Array.zeroCreate<IBuffer> k
    let gateUpOutputs = Array.zeroCreate<IBuffer> k
    let gateUpRows = Array.zeroCreate<int> k
    let gateUpWeights = Array.zeroCreate<IWeight> k
    let downWeights = Array.zeroCreate<IWeight> k
    let downRows = Array.zeroCreate<int> k
    let sampled = Array.zeroCreate<float32> (limits.MaxSamples * config.VocabSize)
    let rowLogits = Array.init limits.MaxSamples (fun _ -> Array.zeroCreate<float32> config.VocabSize)
    let pooled = Array.zeroCreate<float32> (rows' * dim)
    let productRows = Array.zeroCreate<int> 8
    let ffnTargets: IBuffer[] = [| ffn |]
    let outputTargets: IBuffer[] = [| outputMixed |]
    let activationBuffers = expertActivations
    let resultBuffers = expertResults
    do
        for j in 0 .. k - 1 do
            gateUpInputs.[j] <- expertInputs.[j]
            gateUpOutputs.[j] <- expertGateUp.[j]
        // Each layer's attention products: q, k, v, the relative queries, the sinks and the gate
        // (and the convolution taps of a full-attention layer) from its normalized inputs.
        for l in layers do
            let build (inputs: IBuffer[]) =
                let products =
                    [| yield struct (inputs.[0], q, l.Wq)
                       yield struct (inputs.[1], kRaw, l.Wk)
                       yield struct (inputs.[2], vRaw, l.Wv)
                       yield struct (inputs.[0], relativeQ, l.Relative)
                       yield struct (inputs.[0], sinks, l.Sink)
                       yield struct (inputs.[0], gate, l.Gate)
                       match l.KTaps, l.VTaps with
                       | ValueSome kt, ValueSome vt ->
                           yield struct (inputs.[1], kTaps, kt)
                           yield struct (inputs.[2], vTaps, vt)
                       | _ -> () |]
                products |> Array.map (fun (struct (i, _, _)) -> i),
                products |> Array.map (fun (struct (_, o, _)) -> o),
                products |> Array.map (fun (struct (_, _, w)) -> w)
            l.Products <- build (if l.Swa then [| normed.[0]; normed.[0]; normed.[0] |] else [| normed.[0]; normed.[1]; normed.[2] |])
            l.SteeredProducts <- build [| normed.[0]; normed.[1]; normed.[2] |]
    let writtenSlots = HashSet<int>()
    let sequenceStates = HashSet<int>()
    let checkpointSlotsSeen = HashSet<int>()
    let blockStates = Array.zeroCreate<IBuffer> pushes
    let bankStates = Array.zeroCreate<IBuffer> pushes
    let mutable blockCount = 0
    let mutable nextBlock = 0

    /// The first rows of source into destination (CPU buffers of one width).
    let copy (source: IBuffer) (destination: IBuffer) (rows: int) =
        Array.Copy((source :?> CpuBuffer).Data, (destination :?> CpuBuffer).Data, rows * source.Columns)

    let release () =
        for r in Seq.rev resources do r.Dispose()
        resources.Clear()

    /// Rejects any batch that could read or write outside its own sequence (as the transformer
    /// does), and rows of a sequence that are not consecutive at consecutive positions with one
    /// state slot and one block table, or whose first row is not the position its slot's history
    /// ends before (a state of another position, never entered into the model).
    let validate (batch: StepBatch) =
        let own = batch.Limits
        let checkpoints = batch.CheckpointCount
        let rows = batch.Rows
        if rows <= 0 || rows > limits.MaxRows || rows > own.MaxRows then
            raise (ArgumentOutOfRangeException("Rows", rows, $"A step carries 1 to %d{min limits.MaxRows own.MaxRows} rows"))
        let tableLength = batch.TableLength
        if tableLength < 0 || tableLength > limits.MaxTableEntries || tableLength > own.MaxTableEntries then
            raise (ArgumentOutOfRangeException("TableLength", tableLength, $"A step references 0 to %d{min limits.MaxTableEntries own.MaxTableEntries} table entries"))
        for i in 0 .. tableLength - 1 do
            if uint batch.Tables.[i] >= uint kv.Blocks then
                raise (ArgumentOutOfRangeException("Tables", batch.Tables.[i], $"Block id outside the pool of %d{kv.Blocks}"))
        writtenSlots.Clear()
        sequenceStates.Clear()
        checkpointSlotsSeen.Clear()
        for t in 0 .. rows - 1 do
            let token = batch.Tokens.[t]
            if uint token >= uint config.VocabSize then
                raise (ArgumentOutOfRangeException("Tokens", token, $"Token outside vocabulary (%d{config.VocabSize})"))
            let position = batch.Positions.[t]
            let offset = batch.TableOffsets.[t]
            if position < 0 || batch.Lengths.[t] <> position + 1 then
                raise (ArgumentOutOfRangeException("Lengths", batch.Lengths.[t], $"Row %d{t}: the length must be the position + 1"))
            if offset < 0 || int64 offset + int64 (position >>> blockShift) >= int64 tableLength then
                raise (ArgumentOutOfRangeException("TableOffsets", offset, $"Row %d{t} attends beyond its block table"))
            let slot = batch.Tables.[offset + (position >>> blockShift)] * kv.BlockSize + (position &&& (kv.BlockSize - 1))
            if batch.Slots.[t] <> slot then
                raise (ArgumentOutOfRangeException("Slots", batch.Slots.[t], $"Row %d{t}: its table puts position %d{position} in slot %d{slot}"))
            if not (writtenSlots.Add slot) then
                raise (ArgumentOutOfRangeException("Slots", slot, $"Row %d{t} writes a slot another row of the step writes"))
            let s = batch.States.[t]
            if uint s >= uint stateSlots then
                raise (ArgumentOutOfRangeException("States", s, $"Row %d{t}: state slot outside the %d{stateSlots} slots"))
            let continues = t > 0 && batch.States.[t - 1] = s
            if continues && (batch.Positions.[t - 1] + 1 <> position || batch.TableOffsets.[t - 1] <> offset) then
                raise (ArgumentOutOfRangeException("Positions", position, $"Row %d{t} does not follow the row before it in its sequence"))
            if not continues then
                if not (sequenceStates.Add s) then
                    raise (ArgumentOutOfRangeException("States", s, $"Row %d{t}: state slot %d{s} names two sequences of the step"))
                if nextPosition.[s] <> position then
                    raise (ArgumentOutOfRangeException("States", s, $"Row %d{t}: state slot %d{s} holds the history before position %d{nextPosition.[s]}, not %d{position}"))
        // Checkpoints: after rows of the step, in increasing order, into distinct slots no row of
        // the step computes in (they are written while those rows run).
        if checkpoints < 0 || checkpoints > rows then
            raise (ArgumentOutOfRangeException("CheckpointCount", checkpoints, $"A step writes 0 to %d{rows} checkpoints"))
        for i in 0 .. checkpoints - 1 do
            let r = batch.CheckpointRows.[i]
            let d = batch.CheckpointSlots.[i]
            if uint r >= uint rows || (i > 0 && r <= batch.CheckpointRows.[i - 1]) then
                raise (ArgumentOutOfRangeException("CheckpointRows", r, "Checkpoint rows are rows of the step in increasing order"))
            if uint d >= uint stateSlots || sequenceStates.Contains d then
                raise (ArgumentOutOfRangeException("CheckpointSlots", d, $"Checkpoint slot %d{d} is outside the slots or computed in by the step"))
            if not (checkpointSlotsSeen.Add d) then
                raise (ArgumentOutOfRangeException("CheckpointSlots", d, $"Checkpoint slot %d{d} is written twice"))
        let samples = batch.SampleCount
        if batch.Hidden && samples <> 0 then
            raise (ArgumentOutOfRangeException("SampleCount", samples, "A step that gives hidden states samples nothing"))
        if samples < 0 || samples > limits.MaxSamples || samples > own.MaxSamples then
            raise (ArgumentOutOfRangeException("SampleCount", samples, $"A step samples 0 to %d{min limits.MaxSamples own.MaxSamples} rows"))
        for i in 0 .. samples - 1 do
            if uint batch.SampleRows.[i] >= uint rows then
                raise (ArgumentOutOfRangeException("SampleRows", batch.SampleRows.[i], "Sampled row outside the step"))

    /// The convolution of one visit's channels [offset, offset + width) of input into output.
    let convolve (output: IBuffer) (input: IBuffer) (rows: int) (width: int) (weight: IWeight) (dynamic: IBuffer voption) (tapHeads: int) (visit: int) (offset: int) (batch: StepBatch) =
        let visitBase = visit * lags * channels + offset
        for t in 0 .. rows - 1 do
            historyOf.[t] <- visitBase
            stateOf.[t] <- batch.States.[t]
        ops.ShortConvolution(output, input, rows, width, weight, dynamic, tapHeads, states, stateOf, historyOf, channels, positions, first,
                             batch.CheckpointRows, checkpointStates, batch.CheckpointCount)

    /// The loop's steering of <paramref name="current"/> by <paramref name="message"/> with
    /// controller c of layer l.
    let steer (l: InklingLayer) (c: int) (current: IBuffer) (message: IBuffer) (rows: int) =
        ops.PlainNorm(controlNormed, current, rows, 1e-6f)
        ops.PlainNorm(messageNormed, message, rows, 1e-6f)
        ops.Concatenate(joined, controlNormed, messageNormed, rows)
        backend.MatMul(controlGate, joined, rows, l.ControlDown.[c])
        backend.MatMul(gain, controlGate, rows, l.ControlGain.[c])
        backend.MatMul(forget, controlGate, rows, l.ControlForget.[c])
        ops.Tanh(gain, rows, dim)
        ops.Tanh(forget, rows, dim)
        ops.Steer(current, message, forget, gain, rows)

    /// Runs the experts of one chunk (gate/up as one job, then down as one job) and scatters their
    /// outputs to the (row, rank) entries they serve.
    let runExpertChunk (used: int) =
        for j in used .. k - 1 do
            gateUpRows.[j] <- 0
            downRows.[j] <- 0
        backend.MatMulBatch(gateUpInputs, gateUpOutputs, gateUpRows, gateUpWeights)
        for j in 0 .. used - 1 do ops.Situ(expertActivations.[j], expertGateUp.[j], downRows.[j], hidden, ic.SituBeta, ic.SituLinearBeta)
        backend.MatMulBatch(activationBuffers, resultBuffers, downRows, downWeights)
        for j in 0 .. used - 1 do backend.ScatterRows(expertOutputs, expertResults.[j], scatterIndices.[j], downRows.[j])

    /// The mixture of experts of ffnNormed into ffn: route every row on the host (sigmoid
    /// probabilities, top-k by probability plus the selection bias, weights normalized and scaled),
    /// group the rows by expert, run the experts in chunks, then add each row's weighted outputs in
    /// rank order.
    let mixtureOfExperts (l: InklingLayer) (rows: int) =
        backend.MatMul(routerLogits, ffnNormed, rows, l.Router)
        let router = (routerLogits :?> CpuBuffer).Data
        let scale = if ic.ExpertWeightsScale = 0.0f || ic.ExpertWeightsScale = 1.0f then 1.0f else ic.ExpertWeightsScale
        for t in 0 .. rows - 1 do
            for e in 0 .. experts - 1 do
                let p = 1.0f / (1.0f + MathF.Exp(-router.[t * experts + e]))
                router.[t * experts + e] <- p
                selection.[e] <- p + l.RouterBias.[e]
                taken.[e] <- false
            // Top k by selection among the experts not taken yet (ties to the lower index, NaN
            // below every number), in descending order: k distinct experts whatever the values.
            for r in 0 .. k - 1 do
                let mutable best = -1
                for e in 0 .. experts - 1 do
                    if not taken.[e] && (best < 0 || selection.[e] > selection.[best] || (Single.IsNaN selection.[best] && not (Single.IsNaN selection.[e]))) then
                        best <- e
                chosen.[t * k + r] <- best
                taken.[best] <- true
            let mutable sum = 0.0f
            for r in 0 .. k - 1 do sum <- sum + router.[t * experts + chosen.[t * k + r]]
            for r in 0 .. k - 1 do
                chosenWeights.[t * k + r] <- router.[t * experts + chosen.[t * k + r]] / (sum + 1e-20f) * scale
        // Counting sort of the (row, rank) pairs by expert; rows stay in order within an expert.
        Array.Clear(start)
        let total = rows * k
        for i in 0 .. total - 1 do start.[chosen.[i] + 1] <- start.[chosen.[i] + 1] + 1
        for e in 1 .. experts do start.[e] <- start.[e] + start.[e - 1]
        for i in 0 .. total - 1 do
            let e = chosen.[i]
            routed.[start.[e]] <- i
            start.[e] <- start.[e] + 1
        backend.Upload(chosenWeights, expertWeights, rows)
        let mutable used = 0
        let mutable firstEntry = 0
        for e in 0 .. experts - 1 do
            let last = start.[e]
            let n = last - firstEntry
            if n > 0 then
                let gather = gatherHost.[used]
                let scatter = scatterHost.[used]
                for i in 0 .. n - 1 do
                    let pair = routed.[firstEntry + i]
                    gather.[i] <- pair / k
                    scatter.[i] <- pair
                backend.UploadIndices(gather, gatherIndices.[used], n)
                backend.UploadIndices(scatter, scatterIndices.[used], n)
                backend.GatherRows(expertInputs.[used], ffnNormed, gatherIndices.[used], n)
                gateUpWeights.[used] <- l.GateUp.[e]
                gateUpRows.[used] <- n
                downWeights.[used] <- l.Down.[e]
                downRows.[used] <- n
                used <- used + 1
                if used = k then
                    runExpertChunk used
                    used <- 0
            firstEntry <- last
        if used > 0 then runExpertChunk used
        (ffn :?> CpuBuffer).Data.AsSpan(0, rows * dim).Clear()
        backend.AddWeightedRows(ffn, expertOutputs, expertWeights, k, rows)

    /// One layer visit: physical layer ip as KV and history layer visit, steered by messages when
    /// given (passes of the loop after the first).
    let layer (visit: int) (ip: int) (steered: bool) (batch: StepBatch) =
        let l = layers.[ip]
        let rows = batch.Rows
        copy x saved rows
        // The q, k and v inputs: the stream, or its mixture over the depth (one for all on a
        // window layer, one each on a full-attention layer); in the loop each is steered by its
        // own controller, so a shared input is copied first.
        match l.AttentionQuery with
        | ValueNone -> ()
        | ValueSome query -> ops.MixDepth(mixed, blockStates, blockCount, x, query, rows)
        if steered then
            if l.Swa then
                copy mixed.[0] mixed.[1] rows
                copy mixed.[0] mixed.[2] rows
            for j in 0 .. 2 do steer l j mixed.[j] messages.[j] rows
            for j in 0 .. 2 do backend.RmsNorm(normed.[j], mixed.[j], rows, (if l.Swa then l.Norms.[0] else l.Norms.[j]), eps)
        else
            let source (j: int) = if l.AttentionQuery.IsNone then x elif l.Swa then mixed.[0] else mixed.[j]
            if l.Swa then backend.RmsNorm(normed.[0], source 0, rows, l.Norms.[0], eps)
            else for j in 0 .. 2 do backend.RmsNorm(normed.[j], source j, rows, l.Norms.[j], eps)
        let (inputs, outputs, products) = if steered then l.SteeredProducts else l.Products
        for i in 0 .. products.Length - 1 do productRows.[i] <- rows
        backend.MatMulBatch(inputs, outputs, productRows, products)
        let dynamicK = if l.Swa then ValueNone else ValueSome kTaps
        let dynamicV = if l.Swa then ValueNone else ValueSome vTaps
        convolve keys kRaw rows kvDim l.KConv dynamicK kvHeads visit 0 batch
        convolve values vRaw rows kvDim l.VConv dynamicV kvHeads visit kvDim batch
        ops.ClipHeads(q, rows, heads, headDim, ValueSome l.QClip, ic.QkClip)
        ops.ClipHeads(keys, rows, kvHeads, headDim, ValueNone, ic.QkClip)
        backend.HeadRmsNorm(values, rows, ones, kvHeads, headDim, eps)
        ops.ClipHeads(relativeQ, rows, heads, relative, ValueSome l.RelativeClip, ic.RelativeClip)
        if not l.Swa then
            ops.ScaleRows(q, rows, qDim, tau)
            ops.ScaleRows(relativeQ, rows, heads * relative, tau)
        backend.WriteKv(pool, visit, keys, values, rows, slotsIndex)
        ops.RelativeAttention(attended, q, relativeQ, sinks, rows, pool, visit, attention, positions, heads, l.RelativeBias, (if l.Swa then ic.Window else 0))
        ops.SigmoidGate(attended, gate, rows, qDim)
        backend.MatMul(projected, attended, rows, l.Wo)
        convolve convolved projected rows dim l.AttentionConv ValueNone 1 visit (2 * kvDim) batch
        // The first layer of each residual block starts a new stream; the earlier one joins the
        // blocks the mixtures read (stored normalized).
        if ip % ic.ResidualBlock = 0 then
            let b = blocks.[nextBlock]
            nextBlock <- nextBlock + 1
            ops.PlainNorm(b, saved, rows, 1e-6f)
            blockStates.[blockCount] <- b
            blockCount <- blockCount + 1
            copy convolved x rows
        else
            copy saved x rows
            backend.Add(x, convolved, rows)
        ops.MixDepth(ffnTargets, blockStates, blockCount, x, l.FfnQuery, rows)
        if steered then steer l 3 ffn messages.[3] rows
        backend.RmsNorm(ffnNormed, ffn, rows, l.FfnNorm, eps)
        mixtureOfExperts l rows
        convolve convolved ffn rows dim l.FfnConv ValueNone 1 visit (2 * kvDim + dim) batch
        backend.Add(x, convolved, rows)

    let runStep (batch: StepBatch) =
        validate batch
        let rows = batch.Rows
        // Slots are allocated on their first write; afterwards this only looks them up.
        for t in 0 .. rows - 1 do slotOf batch.States.[t] |> ignore
        for i in 0 .. batch.CheckpointCount - 1 do checkpointStates.[i] <- slotOf batch.CheckpointSlots.[i]
        for t in 0 .. rows - 1 do
            positions.[t] <- batch.Positions.[t]
            first.[t] <- (if t > 0 && batch.States.[t - 1] = batch.States.[t] then first.[t - 1] else t)
            tau.[t] <- 1.0f + ic.LogScaleAlpha * MathF.Log(MathF.Max(1.0f, float32 (positions.[t] + 1) / float32 ic.LogScaleFloor))
        backend.UploadIndices(batch.Positions, positionsIndex, rows)
        backend.UploadIndices(batch.Slots, slotsIndex, rows)
        backend.UploadIndices(batch.TableOffsets, offsetsIndex, rows)
        backend.UploadIndices(batch.Lengths, lengthsIndex, rows)
        backend.UploadIndices(batch.Tables, tablesIndex, batch.TableLength)
        for t in 0 .. rows - 1 do
            Dequantize.row model.TokenEmbedding batch.Tokens.[t] (Span(embedded, t * dim, dim))
        backend.Upload(embedded, saved, rows)
        backend.RmsNorm(x, saved, rows, tokenNorm, eps)
        blockCount <- 0
        nextBlock <- 0
        let mutable visit = 0
        match ic.Loop with
        | None ->
            for ip in 0 .. config.NumLayers - 1 do
                layer visit ip false batch
                visit <- visit + 1
        | Some loop ->
            for ip in 0 .. loop.Start - 1 do
                layer visit ip false batch
                visit <- visit + 1
            copy x prelude rows
            let preludeBlocks = blockCount
            for pass in 0 .. loop.Passes - 1 do
                let mutable bank = 0
                if pass > 0 then
                    // The bank of the previous pass: its blocks after its first, and its output.
                    for b in preludeBlocks + 1 .. blockCount - 1 do
                        bankStates.[bank] <- blockStates.[b]
                        bank <- bank + 1
                    copy x bankOutput rows
                    copy prelude x rows
                    blockCount <- preludeBlocks
                for ip in loop.Start .. loop.End - 1 do
                    if pass > 0 then ops.MixDepth(messages, bankStates, bank, bankOutput, layers.[ip].MessageQuery.Value, rows)
                    layer visit ip (pass > 0) batch
                    visit <- visit + 1
            for ip in loop.End .. config.NumLayers - 1 do
                layer visit ip false batch
                visit <- visit + 1
        // Each slot's history now ends before its sequence's last row of the step, and each
        // checkpoint's after its row.
        for t in 0 .. rows - 1 do
            if t = rows - 1 || batch.States.[t + 1] <> batch.States.[t] then nextPosition.[batch.States.[t]] <- batch.Positions.[t] + 1
        for i in 0 .. batch.CheckpointCount - 1 do
            nextPosition.[batch.CheckpointSlots.[i]] <- batch.Positions.[batch.CheckpointRows.[i]] + 1
        ops.MixDepth(outputTargets, blockStates, blockCount, x, outputQuery, rows)
        backend.RmsNorm(outputNormed, outputMixed, rows, outputNorm, eps)
        let count = batch.SampleCount
        if batch.Hidden then backend.Download(outputNormed, pooled, rows)
        elif count > 0 then
            backend.UploadIndices(batch.SampleRows, sampleIndex, count)
            backend.GatherRows(samples, outputNormed, sampleIndex, count)
            backend.MatMul(logits, samples, count, classifier)
            backend.Download(logits, sampled, count)
            let cap = ic.LogitSoftcap
            let vocab = config.VocabSize
            for i in 0 .. count - 1 do
                let target = rowLogits.[i]
                if cap > 0.0f then
                    let source = ReadOnlySpan<float32>(sampled, i * vocab, vocab)
                    let inverse = 1.0f / cap
                    for v in 0 .. vocab - 1 do target.[v] <- cap * MathF.Tanh(source.[v] * inverse)
                else Array.Copy(sampled, i * vocab, target, 0, vocab)
        count

    // Every weight is in place; the KV pool and the states are zero.

    member _.Config = config
    member _.Limits = limits
    member _.Pool = pool
    /// Layer visits (the KV pool's layers).
    member _.Visits = visits.Length

    interface IStepDecoder with
        member _.Config = config
        member _.Limits = limits
        member _.BlockSize = kv.BlockSize
        member _.Blocks = kv.Blocks
        member _.StateSlots = stateSlots
        member _.CopyStates(sources, destinations, count) =
            for i in 0 .. count - 1 do
                let d = destinations.[i]
                if uint d >= uint stateSlots then raise (ArgumentOutOfRangeException(nameof destinations, d, "State slot outside the slots"))
                match sources.[i] with
                | -1 ->
                    Array.Clear(slotOf d)
                    nextPosition.[d] <- 0
                | s when uint s < uint stateSlots ->
                    if s <> d then
                        (slotOf s).AsSpan().CopyTo((slotOf d).AsSpan())
                        nextPosition.[d] <- nextPosition.[s]
                | s -> raise (ArgumentOutOfRangeException(nameof sources, s, "State slot outside the slots"))
        member _.Step batch = runStep batch
        member _.Logits sample = rowLogits.[sample]
        member _.Hidden row =
            if row < 0 || row >= limits.MaxRows then raise (ArgumentOutOfRangeException(nameof row, row, "Row outside a step"))
            ReadOnlySpan(pooled, row * dim, dim)

    interface IDisposable with
        member _.Dispose() = release ()
