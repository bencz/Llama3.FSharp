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

/// A run of consecutive parts of a step that one recording backend computes with nothing for the
/// host in between (Transformer's parts: stage i's attention is part 2i, its FFN 2i + 1, the
/// output stage part 2 * stages), First to Last inclusive.
[<Struct; NoComparison; NoEquality>]
type internal RecordedRegion =
    { First: int
      Last: int
      Backend: IComputeBackend
      Recorder: IRecorder
      /// Whether the region holds a layer part (its operations depend on the step's rows) and an
      /// attention part (it reads the step's indices and key summary rows).
      HasLayers: bool
      HasAttention: bool }

/// What a transformer knows of one shape of one region: its recording (ValueNone until made, and
/// after it was evicted or became stale), how often the shape was seen without one, how many of
/// its recordings failed in a row (a shape whose recordings keep failing runs plain), and the step
/// that last used it.
[<Sealed; AllowNullLiteral>]
type internal RegionShape() =
    member val Recording: IRecording voption = ValueNone with get, set
    member val Seen = 0 with get, set
    member val Failures = 0 with get, set
    member val LastUse = 0L with get, set

/// The decoder over a heterogeneous pipeline of stages, one step at a time: the rows of a step
/// (tokens of any number of sequences, decode and prefill mixed) run through every stage
/// together. Activations stay on a device while consecutive stages run there; crossing a device
/// boundary costs one rows x Dim transfer through host memory. Every reduction of a row depends
/// only on that row and its own sequence, so a sequence computes the same values alone or in any
/// batch (on every backend: a kernel chosen by the batch's shape gives the same bits). Runs of
/// parts on a backend that records (IRecorder) are recorded once per shape and replayed after
/// (RecordingsPerRegion). Not thread-safe: one caller (the engine thread) drives it.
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
    /// Every pair's angle per position, once per model (RopeFrequencies).
    let ropeFrequencies =
        let factors = match ropeFreqFactors with Some t -> t.AsSingles() | None -> ReadOnlySpan.Empty
        RopeFrequencies.compute config.HeadDim config.RopeTheta config.ContextLength config.RopeScaling factors
    let staging = HostStaging(config, limits)
    let sampled =
        let floats = int64 limits.MaxSamples * int64 config.VocabSize
        if floats > int64 Array.MaxLength then
            raise (ArgumentOutOfRangeException("MaxSamples", limits.MaxSamples, $"the logits of %d{limits.MaxSamples} rows of %d{config.VocabSize} tokens do not fit one array"))
        Array.zeroCreate<float32> (int floats)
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
    /// The workspace holding the residual stream so far in the current step (ValueNone: host).
    let mutable current: Workspace voption = ValueNone
    /// Whether an observer of the current step captures hidden states.
    let mutable captureHidden = false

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

    let rope =
        { Mode = config.RopeMode
          HeadDim = config.HeadDim
          NumHeads = config.NumHeads
          NumKvHeads = config.NumKvHeads
          Frequencies = ropeFrequencies
          Magnitude = config.RopeScaling.Magnitude }

    let attentionSpec =
        { NumHeads = config.NumHeads
          NumKvHeads = config.NumKvHeads
          HeadDim = config.HeadDim }

    /// The parts of a step: stage i's attention is part 2i, its FFN part 2i + 1, the output stage
    /// part 2 * stages.Length.
    let outputPart = 2 * stages.Length
    let partBackend (p: int) =
        if p = outputPart then output.Backend
        elif p &&& 1 = 0 then stages.[p >>> 1].AttentionBackend
        else stages.[p >>> 1].FfnBackend
    /// Whether a part may be recorded: its backend records, its weights stay put, and it needs the
    /// host nowhere inside (the attention with its KV on its own backend; a dense FFN, as a MoE
    /// routes on the host; the classifier over sampled rows, uploaded before).
    let recordable (p: int) =
        (partBackend p).Recorder.IsSome
        && (if p = outputPart then true
            else
                let s = stages.[p >>> 1]
                if p &&& 1 = 0 then s.AttentionWeights.Resident && obj.ReferenceEquals(s.KvBackend, s.AttentionBackend)
                else
                    s.FfnWeights.Resident
                    && (match (s.FfnWeights.AcquireFfn s.Layer).Block with
                        | DenseBlock _ -> true
                        | MoeBlock _ -> false))
    /// The maximal runs of recordable parts on one backend, and for each part the run starting
    /// there (-1: none).
    let struct (regions, regionAt) =
        let at = Array.create (outputPart + 1) -1
        let list = ResizeArray<RecordedRegion>()
        let mutable p = 0
        while p <= outputPart do
            if recordable p then
                let b = partBackend p
                let mutable q = p
                while q < outputPart && recordable (q + 1) && obj.ReferenceEquals(partBackend (q + 1), b) do
                    q <- q + 1
                at.[p] <- list.Count
                let lastLayer = min q (outputPart - 1)
                let firstAttention = if p &&& 1 = 0 then p else p + 1
                list.Add
                    { First = p
                      Last = q
                      Backend = b
                      Recorder = b.Recorder.Value
                      HasLayers = p <= lastLayer
                      HasAttention = firstAttention <= lastLayer }
                p <- q + 1
            else p <- p + 1
        struct (list.ToArray(), at)
    /// The shapes each region was seen in: (region, rows, key summaries, sampled rows in it).
    let shapes = Dictionary<struct (int * int * int * int), RegionShape>()
    /// Live recordings per region.
    let recordedIn = Array.zeroCreate<int> regions.Length
    let mutable recordingsPerRegion = 0
    let mutable replays = 0L

    let dropRecording (shape: RegionShape) (region: int) =
        match shape.Recording with
        | ValueSome r ->
            r.Dispose()
            shape.Recording <- ValueNone
            recordedIn.[region] <- recordedIn.[region] - 1
        | ValueNone -> ()

    /// Drops the least recently used recording of a region.
    let evictOldest (region: int) =
        let mutable oldest: RegionShape = null
        for KeyValue(struct (r, _, _, _), other) in shapes do
            if r = region && other.Recording.IsSome && (isNull oldest || other.LastUse < oldest.LastUse) then
                oldest <- other
        if not (isNull oldest) then dropRecording oldest region

    let release () =
        for KeyValue(struct (region, _, _, _), shape) in shapes do dropRecording shape region
        shapes.Clear()
        for ws in workspaces.Values do (ws :> IDisposable).Dispose()
        workspaces.Clear()

    // Pre-create every workspace (classifier and MoE scratch are allocated on first use).
    // Everything already allocated is released if a later allocation fails.
    do
        try
            for s in stages do
                workspace s.AttentionBackend |> ignore
                workspace s.KvBackend |> ignore
                workspace s.FfnBackend |> ignore
            workspace output.Backend |> ignore
        with _ ->
            release ()
            reraise ()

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

    // The MoE FFN being dispatched (set around ExpertDispatch.Run by runMoe).
    let mutable chunkBackend = Unchecked.defaultof<IComputeBackend>
    let mutable chunkScratch = Unchecked.defaultof<MoeScratch>
    let mutable chunkExperts = Unchecked.defaultof<DeviceMoe>
    let mutable chunkInput = Unchecked.defaultof<IBuffer>

    /// The transformer's side of an expert chunk: a slot gathers its expert's rows and takes its
    /// gate, up and down weights; a chunk runs gate and up as one job, SwiGLU, down as one job,
    /// and scatters to the (row, rank) entries.
    let expertChunk =
        { new IExpertChunk with
            member _.Assign(slot, expert, n) =
                let b = chunkBackend
                let m = chunkScratch
                b.UploadIndices(m.Dispatch.Gather.[slot], m.GatherIndices.[slot], n)
                b.UploadIndices(m.Dispatch.Scatter.[slot], m.ScatterIndices.[slot], n)
                b.GatherRows(m.Inputs.[slot], chunkInput, m.GatherIndices.[slot], n)
                m.GateUpWeights.[2 * slot] <- chunkExperts.Gate.[expert]
                m.GateUpWeights.[2 * slot + 1] <- chunkExperts.Up.[expert]
                m.GateUpRows.[2 * slot] <- n
                m.GateUpRows.[2 * slot + 1] <- n
                m.DownWeights.[slot] <- chunkExperts.Down.[expert]
                m.DownRows.[slot] <- n
            member _.Run used = runExpertChunk chunkBackend chunkScratch used }

    /// Sparse FFN: route every row on the host (ExpertCount floats per row), group the rows by
    /// expert (ExpertDispatch), run the experts in chunks, then add the weighted expert outputs in
    /// rank order.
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
        b.Upload(m.Weights, m.RankWeights, rows)
        chunkBackend <- b
        chunkScratch <- m
        chunkExperts <- moe
        chunkInput <- ws.Xb
        try m.Dispatch.Run(m.Experts, rows, expertChunk)
        finally
            chunkBackend <- Unchecked.defaultof<_>
            chunkScratch <- Unchecked.defaultof<_>
            chunkExperts <- Unchecked.defaultof<_>
            chunkInput <- Unchecked.defaultof<_>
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
        if batch.CheckpointCount <> 0 then
            raise (ArgumentOutOfRangeException("CheckpointCount", batch.CheckpointCount, "This decoder has no recurrent state to checkpoint"))
        StepValidation.common limits blocks blockSize config.VocabSize writtenSlots batch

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

    /// Part p of a step, run as plain operations (see outputPart).
    let runPart (p: int) (batch: StepBatch) =
        let stage = stages.[p >>> 1]
        let rows = batch.Rows
        if p &&& 1 = 0 then
            let attention = workspace stage.AttentionBackend
            prepare attention batch
            transfer current attention rows
            runAttention stage attention batch rope
            lap ForwardPhase.Attention stage.AttentionBackend
            current <- ValueSome attention
        else
            let ffn = workspace stage.FfnBackend
            transfer current ffn rows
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

    /// Brings the residual stream to the output stage's workspace and uploads the sampled rows.
    let prepareOutput (ws: Workspace) (batch: StepBatch) =
        transfer current ws batch.Rows
        current <- ValueSome ws
        ws.Backend.UploadIndices(batch.SampleRows, ws.SampleRows, batch.SampleCount)

    /// The classifier over the sampled rows, on the device.
    let outputCore (ws: Workspace) (samples: int) =
        let b = output.Backend
        b.GatherRows(ws.Samples, ws.X, ws.SampleRows, samples)
        b.RmsNorm(ws.Xb, ws.Samples, samples, output.Norm, config.NormEps)
        b.MatMul(ws.Logits, ws.Xb, samples, output.Classifier)

    /// Downloads the sampled logits and hands them to the observers.
    let finishOutput (ws: Workspace) (batch: StepBatch) =
        let b = output.Backend
        let samples = batch.SampleCount
        b.Download(ws.Logits, sampled, samples)
        lap ForwardPhase.Output b
        for i in 0 .. samples - 1 do
            Array.Copy(sampled, i * config.VocabSize, rowLogits.[i], 0, config.VocabSize)
            for o in 0 .. observers.Count - 1 do
                observers.[o].OnLogits(batch.Positions.[batch.SampleRows.[i]], rowLogits.[i])

    /// The operations of region r: its parts, then the classifier when the region holds the
    /// output stage and the step samples (withOutput).
    let regionBody (r: RecordedRegion) (batch: StepBatch) (withOutput: bool) =
        for p in r.First .. min r.Last (outputPart - 1) do
            runPart p batch
        if withOutput then outputCore (workspace r.Backend) batch.SampleCount

    /// Runs region r of the step: its inputs reach the region's workspace first (indices, the
    /// residual stream, the sampled rows), then the recording of the step's shape replays; a shape
    /// seen once before is recorded (its operations recorded, not executed) and replayed. A
    /// recording older than the backend's generation is dropped; one interrupted or failed is
    /// aborted and the region runs plain (a shape whose recordings failed three times in a row
    /// runs plain from then on). Beyond RecordingsPerRegion, the least recently used recording of
    /// the region goes.
    let runRegion (index: int) (batch: StepBatch) (sampledOutput: bool) =
        let r = regions.[index]
        let ws = workspace r.Backend
        // Only a region with an attention part reads the step's indices.
        if r.HasAttention then prepare ws batch
        let withOutput = r.Last = outputPart && sampledOutput
        if withOutput then prepareOutput ws batch
        else
            transfer current ws batch.Rows
            current <- ValueSome ws
        // What changes the region's operations: the rows (layer parts), the key summaries
        // (attention parts) and the sampled rows (the output stage).
        let key =
            struct (index,
                    (if r.HasLayers then batch.Rows else 0),
                    (if r.HasAttention then summaryCount else 0),
                    (if withOutput then batch.SampleCount else 0))
        let shape =
            match shapes.TryGetValue key with
            | true, existing -> existing
            | _ ->
                // Shapes seen without a recording and without a failed one are forgotten once the
                // shapes outnumber what the recordings may hold four times over (a shape seen
                // again starts over); a shape whose recordings failed is kept, so it gives up
                // after three and never tries again.
                if int64 shapes.Count >= 4L * int64 (max 1 recordingsPerRegion) * int64 regions.Length then
                    let idle = [| for KeyValue(k, other) in shapes do if other.Recording.IsNone && other.Failures = 0 then yield k |]
                    for k in idle do shapes.Remove k |> ignore
                let created = RegionShape()
                shapes.[key] <- created
                created
        shape.LastUse <- step
        match shape.Recording with
        | ValueSome recording when recording.Generation <> r.Recorder.Generation -> dropRecording shape index
        | _ -> ()
        match shape.Recording with
        | ValueSome recording ->
            recording.Replay()
            replays <- replays + 1L
        // A shape is recorded the second time a step has it: the first runs plain, which also
        // loads every kernel the region uses before any recording.
        | ValueNone when shape.Failures >= 3 || shape.Seen = 0 ->
            shape.Seen <- shape.Seen + 1
            regionBody r batch withOutput
        | ValueNone ->
            let recorded =
                try
                    r.Recorder.BeginRecording()
                    regionBody r batch withOutput
                    ValueSome(r.Recorder.EndRecording())
                with _ ->
                    r.Recorder.AbortRecording()
                    ValueNone
            match recorded with
            | ValueSome recording ->
                if recordedIn.[index] >= recordingsPerRegion then evictOldest index
                shape.Recording <- ValueSome recording
                shape.Failures <- 0
                recordedIn.[index] <- recordedIn.[index] + 1
                recording.Replay()
                replays <- replays + 1L
            | ValueNone ->
                shape.Failures <- shape.Failures + 1
                shape.Seen <- 1
                regionBody r batch withOutput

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
        captureHidden <- false
        for o in 0 .. observers.Count - 1 do
            if observers.[o].CaptureHiddenStates then captureHidden <- true
        // Recordings replay whole runs of parts: none while a profile times every phase or an
        // observer reads the residual stream between layers.
        let record = recordingsPerRegion > 0 && profile.IsNone && not captureHidden
        let sampledOutput = batch.SampleCount > 0 && not batch.Hidden
        current <- ValueNone
        let mutable p = 0
        let mutable outputDone = false
        while p < outputPart do
            let r = regionAt.[p]
            if record && r >= 0 then
                runRegion r batch sampledOutput
                if regions.[r].Last = outputPart then outputDone <- true
                p <- regions.[r].Last + 1
            else
                runPart p batch
                p <- p + 1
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
            if not outputDone then
                // The output stage alone may be a region of its own.
                let r = regionAt.[outputPart]
                if record && r >= 0 then runRegion r batch sampledOutput
                else
                    prepareOutput ws batch
                    outputCore ws samples
            finishOutput ws batch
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

    /// Recordings kept per region of recordable parts (IRecorder; 0: steps run as plain
    /// operations). Lowering it disposes each region's least recently used recordings past it. A shape of a region (rows, key
    /// summaries, sampled rows) is recorded the second time a step has it.
    member _.RecordingsPerRegion
        with get () = recordingsPerRegion
        and set (value: int) =
            if value < 0 then raise (ArgumentOutOfRangeException(nameof value, value, "Recordings per region cannot be negative"))
            recordingsPerRegion <- value
            for region in 0 .. regions.Length - 1 do
                while recordedIn.[region] > value do evictOldest region

    /// The runs of recordable parts: (first part, last part), parts numbered as stage i's attention
    /// 2i, its FFN 2i + 1, the output stage 2 * stages.
    member _.RecordedRegions = regions |> Array.map (fun r -> struct (r.First, r.Last))
    /// Recordings kept now.
    member _.Recordings = Array.sum recordedIn
    /// Replays so far.
    member _.Replays = replays
    /// Shapes of regions the transformer remembers (with or without a recording).
    member internal _.ShapesKnown = shapes.Count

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

    /// One step of <paramref name="rows"/> rows of token 0 at positions 0 .. rows - 1 over the
    /// identity block table, the first min(rows, MaxSamples) of them sampled (the classifier over
    /// several rows): what an engine's warm-up runs so the kernels of multi-row steps are compiled
    /// before any sequence exists. The KV slots it writes are written again by the first sequence
    /// that holds them before anything attends to them.
    member _.WarmStep(rows: int) =
        if rows < 1 || rows > limits.MaxRows || rows > capacity then
            raise (ArgumentOutOfRangeException(nameof rows, rows, "A warm-up step within the step limit and the cache"))
        let samples = min rows limits.MaxSamples
        for r in 0 .. rows - 1 do
            singleRow r 0 r
        for i in 0 .. samples - 1 do
            single.SampleRows.[i] <- i
        single.Rows <- rows
        single.TableLength <- ((rows - 1) >>> blockShift) + 1
        single.SampleCount <- samples
        runStep single |> ignore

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
