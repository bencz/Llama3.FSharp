namespace Llama3.Core

open System
open System.Collections.Generic
open System.Numerics

/// Execution of one decoder block. Attention and FFN are placed independently (op-level hybrid):
/// e.g. attention + KV on the GPU while a MoE's experts run on the CPU. The block's keys and
/// values live in layer <c>PoolLayer</c> of <c>Pool</c>, on <c>KvBackend</c>.
type LayerStage =
    { Layer: int
      AttentionBackend: IComputeBackend
      AttentionWeights: ILayerSource
      KvBackend: IComputeBackend
      Pool: IKvPool
      PoolLayer: int
      FfnBackend: IComputeBackend
      FfnWeights: ILayerSource }

/// Final norm + classifier.
type OutputStage =
    { Backend: IComputeBackend
      Norm: IWeight
      Classifier: IWeight }

/// Introspection hooks. Hidden states and routing decisions are only materialised on the host when
/// an observer asks for them, so observers that only want logits cost nothing per layer.
type IForwardObserver =
    abstract CaptureHiddenStates: bool
    /// Residual stream after <paramref name="layer"/> (copied; safe to retain).
    abstract OnHiddenState: layer: int * position: int * hidden: float32[] -> unit
    /// Experts chosen by a MoE layer and their gate weights (copies; safe to retain).
    abstract OnExpertRouting: layer: int * position: int * experts: int[] * weights: float32[] -> unit
    /// Raw logits before sampling (the array is reused by the next step: copy to retain).
    abstract OnLogits: position: int * logits: float32[] -> unit

/// Phases timed by the profiler.
type ForwardPhase =
    | Embedding = 0
    | Attention = 1
    | Transfer = 2
    | Routing = 3
    | Ffn = 4
    | Output = 5

/// Wall-clock breakdown of forward passes per phase and device. While enabled, devices are
/// synchronised at every phase boundary so asynchronous GPU work is attributed to the right
/// phase (this serialises the pipeline: use it to find bottlenecks, not to measure peak speed).
[<Sealed>]
type ForwardProfile() =
    let totals = Dictionary<struct (ForwardPhase * string), int64>()
    let mutable tokens = 0

    member _.Add(phase: ForwardPhase, device: string, ticks: int64) =
        let key = struct (phase, device)
        match totals.TryGetValue key with
        | true, t -> totals.[key] <- t + ticks
        | _ -> totals.[key] <- ticks

    member _.CountTokens(count: int) = tokens <- tokens + count
    member _.Tokens = tokens

    /// (phase, device, milliseconds per token), largest first.
    member _.PerToken() =
        [ for KeyValue(struct (phase, device), ticks) in totals ->
              phase, device, float ticks / float Diagnostics.Stopwatch.Frequency * 1000.0 / float (max 1 tokens) ]
        |> List.sortByDescending (fun (_, _, ms) -> ms)

    member _.Reset() =
        totals.Clear()
        tokens <- 0

/// The decoder over a heterogeneous pipeline of stages, one step at a time: the rows of a step
/// (tokens of any number of sequences, decode and prefill mixed) run through every stage
/// together. Activations stay on a device while consecutive stages run there; crossing a device
/// boundary costs one rows x Dim transfer through host memory. Every reduction of a row depends
/// only on that row and its own sequence, so a sequence computes the same values alone or in any
/// batch (on every backend: no kernel is chosen by the batch's shape). Not thread-safe: one
/// caller (the engine thread) drives it.
[<Sealed>]
type Transformer
    (
        config: ModelConfig,
        embedding: HostTensor,
        ropeFreqFactors: HostTensor option,
        stages: LayerStage[],
        output: OutputStage,
        limits: StepLimits
    ) =
    let limits = limits.Validate()
    do
        if stages.Length = 0 then invalidArg (nameof stages) "A transformer needs at least one stage"
    let blockSize = stages.[0].Pool.BlockSize
    let blocks = stages.[0].Pool.Blocks
    do
        for s in stages do
            if s.Pool.BlockSize <> blockSize || s.Pool.Blocks <> blocks then
                invalidArg (nameof stages) "Every KV pool of a model has the same blocks and block size"
            if s.PoolLayer < 0 || s.PoolLayer >= s.Pool.Layers then
                invalidArg (nameof stages) $"Layer %d{s.Layer} maps to pool layer %d{s.PoolLayer} of %d{s.Pool.Layers}"
            if s.Pool.KvHeads <> config.NumKvHeads || s.Pool.HeadDim <> config.HeadDim then
                invalidArg (nameof stages) $"Layer %d{s.Layer}: the pool's KV heads or head size do not match the model"
    let blockShift = BitOperations.Log2(uint blockSize)
    let summaries = stages.[0].Pool.HasKeySummaries
    do
        for s in stages do
            if s.Pool.HasKeySummaries <> summaries then invalidArg (nameof stages) "Every KV pool of a model keeps key summaries, or none does"
        let mapped = HashSet<struct (IKvPool * int)>(HashIdentity.FromFunctions (fun (struct (p, l)) -> LanguagePrimitives.PhysicalHash p ^^^ l) (fun (struct (a, l1)) (struct (b, l2)) -> obj.ReferenceEquals(a, b) && l1 = l2))
        for s in stages do
            if not (mapped.Add(struct (s.Pool, s.PoolLayer))) then invalidArg (nameof stages) $"Layer %d{s.Layer} shares its pool layer with another layer"
    let workspaces = Dictionary<IComputeBackend, Workspace>(HashIdentity.Reference)
    let ropeFactors = Dictionary<IComputeBackend, IWeight>(HashIdentity.Reference)
    let staging = HostStaging(config, limits)
    let sampled = Array.zeroCreate<float32> (limits.MaxSamples * config.VocabSize)
    let rowLogits = Array.init limits.MaxSamples (fun _ -> Array.zeroCreate<float32> config.VocabSize)
    let summaryRows = Array.zeroCreate<int> limits.MaxRows
    let lastRowOfBlock = Dictionary<int, int>()
    let writtenSlots = HashSet<int>()
    let observers = ResizeArray<IForwardObserver>()
    let mutable hidden = Array.empty<float32>
    /// The final normalized hidden state of every row of the last step run with Hidden.
    let pooled = Array.zeroCreate<float32> (limits.MaxRows * config.Dim)
    let mutable summaryCount = 0
    let mutable step = 0L
    let mutable profile: ForwardProfile option = None
    let mutable mark = 0L

    // A single sequence over the identity block table (block i holds positions i * BlockSize ..),
    // used by Forward and Prefill.
    let single = StepBatch(limits)
    do
        for i in 0 .. min blocks limits.MaxTableEntries - 1 do
            single.Tables.[i] <- i

    /// Closes the current phase: waits for <paramref name="device"/> and charges the elapsed time.
    let lap (phase: ForwardPhase) (device: IComputeBackend) =
        match profile with
        | Some p ->
            device.Synchronize()
            let now = Diagnostics.Stopwatch.GetTimestamp()
            p.Add(phase, device.Name, now - mark)
            mark <- now
        | None -> ()

    let workspace (b: IComputeBackend) =
        match workspaces.TryGetValue b with
        | true, ws -> ws
        | _ ->
            let ws = new Workspace(b, config, limits)
            workspaces.[b] <- ws
            ws

    let ropeSpec (b: IComputeBackend) =
        let factors =
            ropeFreqFactors
            |> Option.map (fun t ->
                match ropeFactors.TryGetValue b with
                | true, w -> w
                | _ ->
                    let w = b.LoadWeight t
                    ropeFactors.[b] <- w
                    w)
        { Mode = config.RopeMode
          Theta = config.RopeTheta
          HeadDim = config.HeadDim
          NumHeads = config.NumHeads
          NumKvHeads = config.NumKvHeads
          FreqFactors = factors }

    let attentionSpec =
        { NumHeads = config.NumHeads
          NumKvHeads = config.NumKvHeads
          HeadDim = config.HeadDim }

    let release () =
        for ws in workspaces.Values do (ws :> IDisposable).Dispose()
        for w in ropeFactors.Values do w.Dispose()
        workspaces.Clear()
        ropeFactors.Clear()

    // Pre-create every workspace and RoPE table (classifier and MoE scratch are allocated on first
    // use). Everything already allocated is released if a later allocation fails.
    do
        try
            for s in stages do
                workspace s.AttentionBackend |> ignore
                workspace s.KvBackend |> ignore
                workspace s.FfnBackend |> ignore
                ropeSpec s.AttentionBackend |> ignore
            workspace output.Backend |> ignore
        with _ ->
            release ()
            reraise ()
    let ropeSpecs = stages |> Array.map (fun s -> ropeSpec s.AttentionBackend)

    /// Uploads the step's indices to a device once per step.
    let prepare (ws: Workspace) (batch: StepBatch) =
        if ws.PreparedStep <> step then
            let b = ws.Backend
            let rows = batch.Rows
            b.UploadIndices(batch.Positions, ws.Positions, rows)
            b.UploadIndices(batch.Slots, ws.Slots, rows)
            b.UploadIndices(batch.TableOffsets, ws.TableOffsets, rows)
            b.UploadIndices(batch.Lengths, ws.Lengths, rows)
            b.UploadIndices(batch.Tables, ws.Tables, batch.TableLength)
            if summaryCount > 0 then b.UploadIndices(summaryRows, ws.SummaryRows, summaryCount)
            ws.PreparedStep <- step

    /// Moves the residual stream of the step's rows from <paramref name="source"/> (ValueNone =
    /// host staging) to <paramref name="target"/>.
    let transfer (source: Workspace voption) (target: Workspace) (rows: int) =
        match source with
        | ValueSome s when obj.ReferenceEquals(s, target) -> ()
        | ValueSome s ->
            s.Backend.Download(s.X, staging.X, rows)
            target.Backend.Upload(staging.X, target.X, rows)
            lap ForwardPhase.Transfer target.Backend
        | ValueNone -> target.Backend.Upload(staging.X, target.X, rows)

    let runAttention (stage: LayerStage) (ws: Workspace) (batch: StepBatch) (rope: RopeSpec) =
        let b = stage.AttentionBackend
        let rows = batch.Rows
        let w = stage.AttentionWeights.AcquireAttention stage.Layer
        let eps = config.NormEps
        b.RmsNorm(ws.Xb, ws.X, rows, w.Norm, eps)
        let weights = ws.QkvWeights
        weights.[0] <- w.Wq
        weights.[1] <- w.Wk
        weights.[2] <- w.Wv
        let counts = ws.QkvRows
        counts.[0] <- rows
        counts.[1] <- rows
        counts.[2] <- rows
        b.MatMulBatch(ws.QkvInputs, ws.QkvOutputs, counts, weights)
        match w.Bq with Some bias -> b.AddBias(ws.Q, rows, bias) | None -> ()
        match w.Bk with Some bias -> b.AddBias(ws.K, rows, bias) | None -> ()
        match w.Bv with Some bias -> b.AddBias(ws.V, rows, bias) | None -> ()
        match w.QNorm with Some n -> b.HeadRmsNorm(ws.Q, rows, n, config.NumHeads, config.HeadDim, eps) | None -> ()
        match w.KNorm with Some n -> b.HeadRmsNorm(ws.K, rows, n, config.NumKvHeads, config.HeadDim, eps) | None -> ()
        b.Rope(ws.Q, ws.K, rows, ws.Positions, rope)
        let kvSide = workspace stage.KvBackend
        prepare kvSide batch
        Attention.step ws kvSide stage.Pool stage.PoolLayer staging rows summaryCount attentionSpec
        b.MatMul(ws.Xb2, ws.AttOut, rows, w.Wo)
        b.Add(ws.X, ws.Xb2, rows)

    /// Runs the experts of one chunk of slots (gate/up as one job, then down as one job) and
    /// scatters their outputs to the (row, rank) entries they serve.
    let runExpertChunk (b: IComputeBackend) (m: MoeScratch) (used: int) =
        for j in used .. m.ExpertsPerToken - 1 do
            m.GateUpRows.[2 * j] <- 0
            m.GateUpRows.[2 * j + 1] <- 0
            m.DownRows.[j] <- 0
        b.MatMulBatch(m.GateUpInputs, m.GateUpOutputs, m.GateUpRows, m.GateUpWeights)
        for j in 0 .. used - 1 do
            b.SwiGlu(m.Gate.[j], m.Up.[j], m.DownRows.[j])
        b.MatMulBatch(m.Gate, m.Output, m.DownRows, m.DownWeights)
        for j in 0 .. used - 1 do
            b.ScatterRows(m.RankOutputs, m.Output.[j], m.ScatterIndices.[j], m.DownRows.[j])

    /// Sparse FFN: route every row on the host (ExpertCount floats per row), group the rows by
    /// expert, run the experts in chunks, then add the weighted expert outputs in rank order.
    let runMoe (stage: LayerStage) (ws: Workspace) (moe: DeviceMoe) (batch: StepBatch) =
        let b = stage.FfnBackend
        let rows = batch.Rows
        let m = ws.Moe
        let moeConfig = config.Moe.Value
        let k = moeConfig.ExpertsPerToken
        let experts = moeConfig.ExpertCount
        b.MatMul(m.RouterLogits, ws.Xb, rows, moe.Router)
        b.Download(m.RouterLogits, m.RouterHost, rows)
        for t in 0 .. rows - 1 do
            MoeRouting.select
                (ReadOnlySpan(m.RouterHost, t * experts, experts))
                moeConfig.NormalizeTopK
                (Span(m.Experts, t * k, k))
                (Span(m.Weights, t * k, k))
        lap ForwardPhase.Routing b
        for o in 0 .. observers.Count - 1 do
            for t in 0 .. rows - 1 do
                observers.[o].OnExpertRouting(stage.Layer, batch.Positions.[t], Array.sub m.Experts (t * k) k, Array.sub m.Weights (t * k) k)
        // Counting sort of the (row, rank) pairs by expert; rows stay in order within an expert.
        let start = m.ExpertStart
        Array.Clear(start)
        let routed = rows * k
        for i in 0 .. routed - 1 do
            start.[m.Experts.[i] + 1] <- start.[m.Experts.[i] + 1] + 1
        for e in 1 .. experts do
            start.[e] <- start.[e] + start.[e - 1]
        for i in 0 .. routed - 1 do
            let e = m.Experts.[i]
            // start.[e] is the cursor while filling; it ends at the next expert's first entry.
            m.Routed.[start.[e]] <- i
            start.[e] <- start.[e] + 1
        b.Upload(m.Weights, m.RankWeights, rows)
        let mutable used = 0
        let mutable first = 0
        for e in 0 .. experts - 1 do
            let last = start.[e]
            let n = last - first
            if n > 0 then
                let gather = m.GatherHost.[used]
                let scatter = m.ScatterHost.[used]
                for i in 0 .. n - 1 do
                    let pair = m.Routed.[first + i]
                    gather.[i] <- pair / k
                    scatter.[i] <- pair
                b.UploadIndices(gather, m.GatherIndices.[used], n)
                b.UploadIndices(scatter, m.ScatterIndices.[used], n)
                b.GatherRows(m.Inputs.[used], ws.Xb, m.GatherIndices.[used], n)
                m.GateUpWeights.[2 * used] <- moe.Gate.[e]
                m.GateUpWeights.[2 * used + 1] <- moe.Up.[e]
                m.GateUpRows.[2 * used] <- n
                m.GateUpRows.[2 * used + 1] <- n
                m.DownWeights.[used] <- moe.Down.[e]
                m.DownRows.[used] <- n
                used <- used + 1
                if used = k then
                    runExpertChunk b m used
                    used <- 0
            first <- last
        if used > 0 then runExpertChunk b m used
        b.AddWeightedRows(ws.X, m.RankOutputs, m.RankWeights, k, rows)

    let runFfn (stage: LayerStage) (ws: Workspace) (batch: StepBatch) =
        let b = stage.FfnBackend
        let rows = batch.Rows
        let f = stage.FfnWeights.AcquireFfn stage.Layer
        b.RmsNorm(ws.Xb, ws.X, rows, f.Norm, config.NormEps)
        match f.Block with
        | DenseBlock(gate, up, down) ->
            let weights = ws.GateUpWeights
            weights.[0] <- gate
            weights.[1] <- up
            ws.GateUpRows.[0] <- rows
            ws.GateUpRows.[1] <- rows
            b.MatMulBatch(ws.GateUpInputs, ws.GateUpOutputs, ws.GateUpRows, weights)
            b.SwiGlu(ws.Hb, ws.Hb2, rows)
            b.MatMul(ws.Xb, ws.Hb, rows, down)
            b.Add(ws.X, ws.Xb, rows)
        | MoeBlock moe -> runMoe stage ws moe batch

    /// Rejects any batch that could read or write outside its own sequence: every count within
    /// both the transformer's and the batch's limits, every block id in the pool, each row's length
    /// equal to its position + 1 and covered by its table, each row's slot the one its table gives
    /// for its position, and no slot written twice in the step.
    let validate (batch: StepBatch) =
        let own = batch.Limits
        let rows = batch.Rows
        if batch.CheckpointCount <> 0 then
            raise (ArgumentOutOfRangeException("CheckpointCount", batch.CheckpointCount, "This decoder has no recurrent state to checkpoint"))
        if rows <= 0 || rows > limits.MaxRows || rows > own.MaxRows then
            raise (ArgumentOutOfRangeException("Rows", rows, $"A step carries 1 to %d{min limits.MaxRows own.MaxRows} rows"))
        let tableLength = batch.TableLength
        if tableLength < 0 || tableLength > limits.MaxTableEntries || tableLength > own.MaxTableEntries then
            raise (ArgumentOutOfRangeException("TableLength", tableLength, $"A step references 0 to %d{min limits.MaxTableEntries own.MaxTableEntries} table entries"))
        for i in 0 .. tableLength - 1 do
            if uint batch.Tables.[i] >= uint blocks then
                raise (ArgumentOutOfRangeException("Tables", batch.Tables.[i], $"Block id outside the pool of %d{blocks}"))
        writtenSlots.Clear()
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
            let slot = batch.Tables.[offset + (position >>> blockShift)] * blockSize + (position &&& (blockSize - 1))
            if batch.Slots.[t] <> slot then
                raise (ArgumentOutOfRangeException("Slots", batch.Slots.[t], $"Row %d{t}: its table puts position %d{position} in slot %d{slot}"))
            if not (writtenSlots.Add slot) then
                raise (ArgumentOutOfRangeException("Slots", slot, $"Row %d{t} writes a slot another row of the step writes"))
        let samples = batch.SampleCount
        if batch.Hidden && samples <> 0 then
            raise (ArgumentOutOfRangeException("SampleCount", samples, "A step that gives hidden states samples nothing"))
        if samples < 0 || samples > limits.MaxSamples || samples > own.MaxSamples then
            raise (ArgumentOutOfRangeException("SampleCount", samples, $"A step samples 0 to %d{min limits.MaxSamples own.MaxSamples} rows"))
        for i in 0 .. samples - 1 do
            if uint batch.SampleRows.[i] >= uint rows then
                raise (ArgumentOutOfRangeException("SampleRows", batch.SampleRows.[i], "Sampled row outside the step"))

    /// Per block written by the step, the row with the highest offset (its summary covers the
    /// block's offsets 0 .. that offset).
    let collectSummaryRows (batch: StepBatch) =
        summaryCount <- 0
        if summaries then
            lastRowOfBlock.Clear()
            for t in 0 .. batch.Rows - 1 do
                let block = batch.Slots.[t] >>> blockShift
                match lastRowOfBlock.TryGetValue block with
                | true, other when (batch.Slots.[other] &&& (blockSize - 1)) >= (batch.Slots.[t] &&& (blockSize - 1)) -> ()
                | _ -> lastRowOfBlock.[block] <- t
            for KeyValue(_, row) in lastRowOfBlock do
                summaryRows.[summaryCount] <- row
                summaryCount <- summaryCount + 1

    let runStep (batch: StepBatch) =
        validate batch
        step <- step + 1L
        let rows = batch.Rows
        collectSummaryRows batch
        mark <- Diagnostics.Stopwatch.GetTimestamp()
        for t in 0 .. rows - 1 do
            Dequantize.row embedding batch.Tokens.[t] (Span(staging.X, t * config.Dim, config.Dim))
        match profile with
        | Some p ->
            let now = Diagnostics.Stopwatch.GetTimestamp()
            p.Add(ForwardPhase.Embedding, "host", now - mark)
            mark <- now
        | None -> ()
        let mutable captureHidden = false
        for o in 0 .. observers.Count - 1 do
            if observers.[o].CaptureHiddenStates then captureHidden <- true
        let mutable current = ValueNone
        for i in 0 .. stages.Length - 1 do
            let stage = stages.[i]
            let attention = workspace stage.AttentionBackend
            prepare attention batch
            transfer current attention rows
            runAttention stage attention batch ropeSpecs.[i]
            lap ForwardPhase.Attention stage.AttentionBackend
            let ffn = workspace stage.FfnBackend
            transfer (ValueSome attention) ffn rows
            runFfn stage ffn batch
            lap ForwardPhase.Ffn stage.FfnBackend
            current <- ValueSome ffn
            if captureHidden then
                if hidden.Length < rows * config.Dim then hidden <- Array.zeroCreate (limits.MaxRows * config.Dim)
                stage.FfnBackend.Download(ffn.X, hidden, rows)
                for t in 0 .. rows - 1 do
                    let copy = Array.sub hidden (t * config.Dim) config.Dim
                    for o in 0 .. observers.Count - 1 do
                        if observers.[o].CaptureHiddenStates then observers.[o].OnHiddenState(stage.Layer, batch.Positions.[t], copy)
        let samples = batch.SampleCount
        if batch.Hidden then
            // Every row's final normalized hidden state: no gather, no classifier.
            let ws = workspace output.Backend
            transfer current ws rows
            let b = output.Backend
            b.RmsNorm(ws.Xb, ws.X, rows, output.Norm, config.NormEps)
            b.Download(ws.Xb, pooled, rows)
            lap ForwardPhase.Output b
        elif samples > 0 then
            let ws = workspace output.Backend
            transfer current ws rows
            let b = output.Backend
            b.UploadIndices(batch.SampleRows, ws.SampleRows, samples)
            b.GatherRows(ws.Samples, ws.X, ws.SampleRows, samples)
            b.RmsNorm(ws.Xb, ws.Samples, samples, output.Norm, config.NormEps)
            b.MatMul(ws.Logits, ws.Xb, samples, output.Classifier)
            b.Download(ws.Logits, sampled, samples)
            lap ForwardPhase.Output b
            for i in 0 .. samples - 1 do
                Array.Copy(sampled, i * config.VocabSize, rowLogits.[i], 0, config.VocabSize)
                for o in 0 .. observers.Count - 1 do
                    observers.[o].OnLogits(batch.Positions.[batch.SampleRows.[i]], rowLogits.[i])
        else
            match current with
            | ValueSome ws -> ws.Backend.Synchronize()
            | ValueNone -> ()
        match profile with
        | Some p -> p.CountTokens rows
        | None -> ()
        samples

    /// Fills row <paramref name="row"/> of the single-sequence batch for <paramref name="position"/>.
    /// Positions a single sequence over the identity block table reaches: the table covers
    /// min(blocks, MaxTableEntries) blocks.
    let capacity = min blocks limits.MaxTableEntries * blockSize

    let singleRow (row: int) (token: int) (position: int) =
        if position < 0 || position >= capacity then
            raise (ArgumentOutOfRangeException(nameof position, $"Position %d{position} outside the single sequence's capacity %d{capacity}"))
        single.Tokens.[row] <- token
        single.Positions.[row] <- position
        single.Slots.[row] <- position
        single.TableOffsets.[row] <- 0
        single.Lengths.[row] <- position + 1

    member _.Config = config
    member _.Stages = stages
    member _.Output = output
    member _.Limits = limits
    member _.BlockSize = blockSize
    member _.Blocks = blocks
    /// Positions a single sequence over the identity block table can reach.
    member _.CacheCapacity = capacity

    /// Enables (Some) or disables (None) per-phase profiling.
    member _.Profile
        with get () = profile
        and set (value: ForwardProfile option) = profile <- value

    /// Adds an observer. Observers are not added or removed from inside their own callbacks.
    member _.AddObserver(o: IForwardObserver) = observers.Add o
    member _.RemoveObserver(o: IForwardObserver) = observers.Remove o |> ignore

    /// Runs one step. Returns how many rows were sampled; their logits are <see cref="Logits"/>
    /// 0 .. n - 1 (buffers reused by the next step).
    member _.Step(batch: StepBatch) : int = runStep batch

    /// Logits of the <paramref name="sample"/>-th sampled row of the last step.
    member _.Logits(sample: int) : float32[] = rowLogits.[sample]

    /// The final normalized hidden state of row <paramref name="row"/> of the last step run with
    /// <c>StepBatch.Hidden</c> (Config.Dim floats, reused by the next such step).
    member _.Hidden(row: int) : ReadOnlySpan<float32> =
        if row < 0 || row >= limits.MaxRows then raise (ArgumentOutOfRangeException(nameof row, row, "Row outside a step"))
        ReadOnlySpan(pooled, row * config.Dim, config.Dim)

    /// One token of a single sequence (identity block table). Returns the logits buffer (reused
    /// across calls) or ValueNone when <paramref name="computeLogits"/> is false.
    member _.Forward(token: int, position: int, computeLogits: bool) : float32[] voption =
        singleRow 0 token position
        single.Rows <- 1
        single.TableLength <- (position >>> blockShift) + 1
        single.SampleRows.[0] <- 0
        single.SampleCount <- (if computeLogits then 1 else 0)
        if runStep single > 0 then ValueSome rowLogits.[0] else ValueNone

    /// Feeds <paramref name="count"/> tokens of a single sequence from <paramref name="startPosition"/>
    /// in steps of up to <c>MaxRows</c> rows. Returns the logits of the last token when
    /// <paramref name="lastLogits"/> is set, else ValueNone.
    member _.Prefill(tokens: int[], first: int, count: int, startPosition: int, lastLogits: bool) : float32[] voption =
        if count <= 0 || first < 0 || first + count > tokens.Length then
            raise (ArgumentOutOfRangeException(nameof count, count, "Token range outside the array"))
        let mutable fed = 0
        let mutable result = ValueNone
        while fed < count do
            let rows = min limits.MaxRows (count - fed)
            for r in 0 .. rows - 1 do
                singleRow r tokens.[first + fed + r] (startPosition + fed + r)
            single.Rows <- rows
            single.TableLength <- ((startPosition + fed + rows - 1) >>> blockShift) + 1
            let last = fed + rows = count
            single.SampleRows.[0] <- rows - 1
            single.SampleCount <- (if last && lastLogits then 1 else 0)
            if runStep single > 0 then result <- ValueSome rowLogits.[0]
            fed <- fed + rows
        result

    /// The embedding of <paramref name="tokens"/> (a single sequence fed from position 0, over the
    /// identity block table, in steps of up to MaxRows rows): the final normalized hidden states
    /// pooled by <paramref name="pooling"/> (the last token's, or the mean of every token's,
    /// accumulated in float64) and scaled to unit length (a zero vector stays zero). The classifier
    /// is not run. A causal model has no CLS pooling (its first token sees nothing after it), and
    /// rank pooling is a reranker's score, not an embedding.
    member _.Embed(tokens: int[], pooling: Pooling) : float32[] =
        if tokens.Length = 0 then raise (ArgumentException("Nothing to embed", nameof tokens))
        match pooling with
        | LastPooling | MeanPooling -> ()
        | ClsPooling -> invalidOp "A causal model cannot embed with CLS pooling"
        | RankPooling -> invalidOp "Rank pooling is a reranker's score, not an embedding"
        | NoPooling -> invalidOp "The model has no pooling: it is not an embedding model"
        let n = tokens.Length
        let sum = Array.zeroCreate<float> config.Dim
        try
            let mutable fed = 0
            while fed < n do
                let rows = min limits.MaxRows (n - fed)
                for r in 0 .. rows - 1 do singleRow r tokens.[fed + r] (fed + r)
                single.Rows <- rows
                single.TableLength <- ((fed + rows - 1) >>> blockShift) + 1
                single.SampleCount <- 0
                let last = fed + rows = n
                // Only the steps whose rows are pooled give hidden states.
                single.Hidden <- pooling = MeanPooling || last
                runStep single |> ignore
                if pooling = MeanPooling then
                    for r in 0 .. rows - 1 do
                        for d in 0 .. config.Dim - 1 do sum.[d] <- sum.[d] + float pooled.[r * config.Dim + d]
                elif last then
                    for d in 0 .. config.Dim - 1 do sum.[d] <- float pooled.[(rows - 1) * config.Dim + d]
                fed <- fed + rows
        finally
            single.Hidden <- false
        if pooling = MeanPooling then
            for d in 0 .. config.Dim - 1 do sum.[d] <- sum.[d] / float n
        let mutable norm = 0.0
        for d in 0 .. config.Dim - 1 do norm <- norm + sum.[d] * sum.[d]
        let scale = if norm > 0.0 then 1.0 / sqrt norm else 0.0
        Array.init config.Dim (fun d -> float32 (sum.[d] * scale))

    interface IStepDecoder with
        member _.Config = config
        member _.Limits = limits
        member _.BlockSize = blockSize
        member _.Blocks = blocks
        member _.StateSlots = 0
        member _.CopyStates(_, _, count) = if count > 0 then invalidOp "This decoder has no recurrent state"
        member this.Step batch = this.Step batch
        member this.Logits sample = this.Logits sample
        member this.Hidden row = this.Hidden row

    interface IDisposable with
        member _.Dispose() = release ()
