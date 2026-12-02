namespace Llama3.Core

open System
open System.Collections.Generic

/// All-or-nothing device allocation: if any allocation fails (e.g. out of device memory), the
/// buffers already obtained are released before the exception propagates.
module Allocation =
    let all (backend: IComputeBackend) (shapes: struct (int * int)[]) : IBuffer[] =
        let owned = List<IBuffer>(shapes.Length)
        try
            for struct (rows, columns) in shapes do owned.Add(backend.Allocate(rows, columns))
            owned.ToArray()
        with _ ->
            for b in owned do b.Dispose()
            reraise ()

    let indices (backend: IComputeBackend) (lengths: int[]) : IIndexBuffer[] =
        let owned = List<IIndexBuffer>(lengths.Length)
        try
            for n in lengths do owned.Add(backend.AllocateIndices n)
            owned.ToArray()
        with _ ->
            for b in owned do b.Dispose()
            reraise ()

/// Shape of a model's paged KV pools (the same on every device that hosts some of its layers).
type KvLayout =
    { Blocks: int
      /// Tokens per block (a power of two).
      BlockSize: int
      /// Keep per-block key minimum and maximum (see <see cref="IKvPool"/>).
      KeySummaries: bool }

/// Sizes that bound one step on every device.
type StepLimits =
    { /// Tokens (rows) a step may carry.
      MaxRows: int
      /// Block-table entries a step may reference (the sum over its sequences).
      MaxTableEntries: int
      /// Rows whose logits a step may return.
      MaxSamples: int }

    member l.Validate() =
        if l.MaxRows <= 0 then invalidArg "MaxRows" "A step needs at least one row"
        if l.MaxTableEntries <= 0 then invalidArg "MaxTableEntries" "A step needs at least one block-table entry"
        if l.MaxSamples <= 0 || l.MaxSamples > l.MaxRows then
            invalidArg "MaxSamples" $"Sampled rows must be within [1, %d{l.MaxRows}]"
        l

/// The host description of one step, filled by the caller and reused across steps (nothing is
/// allocated per step). Row t computes token <c>Tokens[t]</c> at <c>Positions[t]</c>, writes its K
/// and V into slot <c>Slots[t]</c> and attends over the first <c>Lengths[t]</c> positions of the
/// block table starting at <c>TableOffsets[t]</c> in <c>Tables</c>. The logits of the rows listed
/// in <c>SampleRows</c> are returned in that order, or, with <c>Hidden</c>, every row's final
/// normalized hidden state. A decoder with recurrent state reads and updates the state slot of each
/// row's sequence (<c>States</c>).
[<Sealed>]
type StepBatch(limits: StepLimits) =
    let limits = limits.Validate()
    member _.Limits = limits
    member val Tokens = Array.zeroCreate<int> limits.MaxRows
    member val Positions = Array.zeroCreate<int> limits.MaxRows
    member val Slots = Array.zeroCreate<int> limits.MaxRows
    member val TableOffsets = Array.zeroCreate<int> limits.MaxRows
    member val Lengths = Array.zeroCreate<int> limits.MaxRows
    member val Tables = Array.zeroCreate<int> limits.MaxTableEntries
    member val SampleRows = Array.zeroCreate<int> limits.MaxSamples
    /// The recurrent state slot of each row's sequence (-1: none; decoders without recurrent state
    /// ignore it). The rows of one sequence are consecutive, at consecutive positions.
    member val States = Array.create<int> limits.MaxRows -1
    /// Recurrent checkpoints written during the step: after row CheckpointRows[i] (in increasing
    /// order) the state of its sequence is copied into slot CheckpointSlots[i]. Decoders without
    /// recurrent state refuse any.
    member val CheckpointRows = Array.zeroCreate<int> limits.MaxRows
    member val CheckpointSlots = Array.zeroCreate<int> limits.MaxRows
    member val CheckpointCount = 0 with get, set
    member val Rows = 0 with get, set
    member val TableLength = 0 with get, set
    member val SampleCount = 0 with get, set
    /// When set, the step gives the final normalized hidden state of every row
    /// (<c>Transformer.Hidden</c>) instead of logits: the classifier is not run and nothing is
    /// sampled.
    member val Hidden = false with get, set

/// Scratch for one MoE FFN evaluation over the rows of a step on a device. Routing runs on the
/// host; the rows routed to each expert are gathered, multiplied and scattered into a
/// [rows x ranks] buffer that is added to the residual in rank order (the order a single token
/// adds its experts in, so a token computes the same values alone or in a batch). Experts run in
/// chunks of <c>ExpertsPerToken</c> slots, each sized for every row of the step.
[<Sealed>]
type MoeScratch(backend: IComputeBackend, config: ModelConfig, moe: MoeConfig, limits: StepLimits) =
    let k = moe.ExpertsPerToken
    let r = limits.MaxRows
    let buffers =
        Allocation.all backend
            [| yield struct (r, moe.ExpertCount)
               yield struct (r * k, config.Dim)
               yield struct (r, k)
               for _ in 1 .. k do
                   yield struct (r, config.Dim)
                   yield struct (r, moe.ExpertHiddenDim)
                   yield struct (r, moe.ExpertHiddenDim)
                   yield struct (r, config.Dim) |]
    let indices =
        try Allocation.indices backend (Array.create (2 * k) r)
        with _ ->
            for b in buffers do b.Dispose()
            reraise ()
    let slot (j: int) (i: int) = buffers.[3 + 4 * j + i]
    let inputs = Array.init k (fun j -> slot j 0)
    let gate = Array.init k (fun j -> slot j 1)
    let up = Array.init k (fun j -> slot j 2)
    let output = Array.init k (fun j -> slot j 3)

    member _.ExpertsPerToken = k
    member _.RouterLogits = buffers.[0]
    /// Expert outputs of every (row, rank), row-major: row t rank q is row t * ranks + q.
    member _.RankOutputs = buffers.[1]
    /// Gate weight of every (row, rank).
    member _.RankWeights = buffers.[2]
    member _.Inputs = inputs
    member _.Gate = gate
    member _.Up = up
    member _.Output = output
    member val GatherIndices = indices.[0 .. k - 1]
    member val ScatterIndices = indices.[k .. 2 * k - 1]

    // Host side, preallocated: routing a step allocates nothing.
    member val RouterHost = Array.zeroCreate<float32> (r * moe.ExpertCount)
    member val Experts = Array.zeroCreate<int> (r * k)
    member val Weights = Array.zeroCreate<float32> (r * k)
    /// Per expert: first entry in <c>Routed</c> (counting sort by expert, rows in order).
    member val ExpertStart = Array.zeroCreate<int> (moe.ExpertCount + 1)
    /// Routed (row, rank) pairs as row * ranks + rank, grouped by expert.
    member val Routed = Array.zeroCreate<int> (r * k)
    member val GatherHost = Array.init k (fun _ -> Array.zeroCreate<int> r)
    member val ScatterHost = Array.init k (fun _ -> Array.zeroCreate<int> r)
    member val GateUpInputs = Array.init (2 * k) (fun i -> inputs.[i / 2])
    member val GateUpOutputs = Array.init (2 * k) (fun i -> if i % 2 = 0 then gate.[i / 2] else up.[i / 2])
    member val GateUpRows = Array.zeroCreate<int> (2 * k)
    member val GateUpWeights = Array.zeroCreate<IWeight> (2 * k)
    member val DownRows = Array.zeroCreate<int> k
    member val DownWeights = Array.zeroCreate<IWeight> k

    interface IDisposable with
        member _.Dispose() =
            for b in buffers do b.Dispose()
            for i in indices do i.Dispose()

/// Per-device activation buffers and step indices of the forward pass, sized for the step limits.
/// One workspace exists for every backend that executes at least one stage (attention, FFN, KV
/// attention or classifier).
[<Sealed>]
type Workspace(backend: IComputeBackend, config: ModelConfig, limits: StepLimits) =
    let r = limits.MaxRows
    // Dense FFN buffers are not needed by sparse models (experts use MoeScratch).
    let hiddenDim = if config.Moe.IsSome then 1 else config.HiddenDim
    let hiddenRows = if config.Moe.IsSome then 1 else r
    let buffers =
        Allocation.all backend
            [| struct (r, config.Dim); struct (r, config.Dim); struct (r, config.Dim)
               struct (r, config.QDim); struct (r, config.KvDim); struct (r, config.KvDim); struct (r, config.QDim)
               struct (hiddenRows, hiddenDim); struct (hiddenRows, hiddenDim) |]
    let indexBuffers =
        try Allocation.indices backend [| r; r; r; r; limits.MaxTableEntries; r |]
        with _ ->
            for b in buffers do b.Dispose()
            reraise ()
    let x = buffers.[0]
    let xb = buffers.[1]
    let xb2 = buffers.[2]
    let q = buffers.[3]
    let k = buffers.[4]
    let v = buffers.[5]
    let attOut = buffers.[6]
    let hb = buffers.[7]
    let hb2 = buffers.[8]
    let mutable logits: IBuffer voption = ValueNone
    let mutable samples: IBuffer voption = ValueNone
    let mutable sampleRows: IIndexBuffer voption = ValueNone
    let moe = lazy (config.Moe |> Option.map (fun m -> new MoeScratch(backend, config, m, limits)))

    member _.Backend = backend
    member _.Limits = limits
    /// Residual stream.
    member _.X = x
    member _.Xb = xb
    member _.Xb2 = xb2
    member _.Q = q
    member _.K = k
    member _.V = v
    member _.AttOut = attOut
    member _.Hb = hb
    member _.Hb2 = hb2
    member _.Positions = indexBuffers.[0]
    member _.Slots = indexBuffers.[1]
    member _.TableOffsets = indexBuffers.[2]
    member _.Lengths = indexBuffers.[3]
    member _.Tables = indexBuffers.[4]
    member _.SummaryRows = indexBuffers.[5]
    member _.AttentionRows = { TableOffsets = indexBuffers.[2]; Lengths = indexBuffers.[3]; Tables = indexBuffers.[4] }
    /// The step whose indices are on this device (see <see cref="Transformer"/>).
    member val PreparedStep = -1L with get, set
    member val QkvInputs = [| xb; xb; xb |]
    member val QkvOutputs = [| q; k; v |]
    member val QkvRows = Array.zeroCreate<int> 3
    member val GateUpInputs = [| xb; xb |]
    member val GateUpOutputs = [| hb; hb2 |]
    member val GateUpRows = Array.zeroCreate<int> 2
    /// Per-call weight descriptors, refilled in place (no allocation per layer).
    member val QkvWeights = Array.zeroCreate<IWeight> 3
    member val GateUpWeights = Array.zeroCreate<IWeight> 2

    /// MoE scratch, created on first use by an FFN stage of this device.
    member _.Moe =
        match moe.Value with
        | Some m -> m
        | None -> invalidOp "Model has no mixture-of-experts configuration"

    /// Classifier buffers, created on first use by the output stage of this device.
    member _.Logits =
        match logits with
        | ValueSome l -> l
        | ValueNone ->
            let l = backend.Allocate(limits.MaxSamples, config.VocabSize)
            logits <- ValueSome l
            l

    member _.Samples =
        match samples with
        | ValueSome s -> s
        | ValueNone ->
            let s = backend.Allocate(limits.MaxSamples, config.Dim)
            samples <- ValueSome s
            s

    member _.SampleRows =
        match sampleRows with
        | ValueSome s -> s
        | ValueNone ->
            let s = backend.AllocateIndices limits.MaxSamples
            sampleRows <- ValueSome s
            s

    interface IDisposable with
        member _.Dispose() =
            for b in buffers do b.Dispose()
            for i in indexBuffers do i.Dispose()
            match logits with ValueSome l -> l.Dispose() | ValueNone -> ()
            match samples with ValueSome s -> s.Dispose() | ValueNone -> ()
            match sampleRows with ValueSome s -> s.Dispose() | ValueNone -> ()
            if moe.IsValueCreated then
                match moe.Value with
                | Some m -> (m :> IDisposable).Dispose()
                | None -> ()

/// Host-side staging used when activations cross devices (rows x width, row-major).
[<Sealed>]
type HostStaging(config: ModelConfig, limits: StepLimits) =
    let r = limits.MaxRows
    member val X = Array.zeroCreate<float32> (r * config.Dim)
    member val Q = Array.zeroCreate<float32> (r * config.QDim)
    member val K = Array.zeroCreate<float32> (r * config.KvDim)
    member val V = Array.zeroCreate<float32> (r * config.KvDim)
    member val AttOut = Array.zeroCreate<float32> (r * config.QDim)

module Attention =

    let private runOn (ws: Workspace) (pool: IKvPool) (layer: int) (rows: int) (summaryCount: int) (spec: AttentionSpec) =
        let b = ws.Backend
        b.WriteKv(pool, layer, ws.K, ws.V, rows, ws.Slots)
        if summaryCount > 0 then b.SummarizeKeys(pool, layer, ws.Slots, ws.SummaryRows, summaryCount)
        b.Attention(ws.AttOut, ws.Q, rows, pool, layer, ws.AttentionRows, spec)

    /// Writes k and v of every row into the pool, refreshes the key summaries of the blocks the
    /// step wrote, and attends q over the positions of each row. When the pool lives on another
    /// device than the projections, q/k/v cross over through host memory and only the attention
    /// output comes back. Both workspaces hold the step's indices.
    let step
        (compute: Workspace)
        (kvSide: Workspace)
        (pool: IKvPool)
        (layer: int)
        (staging: HostStaging)
        (rows: int)
        (summaryCount: int)
        (spec: AttentionSpec)
        =
        if obj.ReferenceEquals(compute, kvSide) then runOn compute pool layer rows summaryCount spec
        else
            let cb = compute.Backend
            let kb = kvSide.Backend
            cb.Download(compute.Q, staging.Q, rows)
            cb.Download(compute.K, staging.K, rows)
            cb.Download(compute.V, staging.V, rows)
            kb.Upload(staging.Q, kvSide.Q, rows)
            kb.Upload(staging.K, kvSide.K, rows)
            kb.Upload(staging.V, kvSide.V, rows)
            runOn kvSide pool layer rows summaryCount spec
            kb.Download(kvSide.AttOut, staging.AttOut, rows)
            cb.Upload(staging.AttOut, compute.AttOut, rows)
