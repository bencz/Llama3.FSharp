namespace Llama3.Core

open System
open System.Collections.Generic

/// A group of device buffers allocated together (IComputeBackend.AllocateMany): its float
/// buffers, its index buffers and the owner of the allocation; disposing the group releases all.
[<Sealed>]
type BufferGroup(backend: IComputeBackend, shapes: struct (int * int)[], indexLengths: int[]) =
    let struct (buffers, indices, owner) = backend.AllocateMany(shapes, indexLengths)
    member _.Buffers = buffers
    member _.Indices = indices
    interface IDisposable with
        member _.Dispose() =
            for b in buffers do b.Dispose()
            for i in indices do i.Dispose()
            owner.Dispose()

/// The device buffers of a workspace, group by group (float buffers as rows x columns, then index
/// buffer lengths): what Workspace allocates and what a memory estimate counts.
module WorkspaceShapes =
    /// Activations and step indices: x, xb, xb2, q, k, v, attention output, the dense FFN's two
    /// hidden buffers (one float each for a sparse model), then positions, slots, table offsets,
    /// lengths, block tables and summary rows.
    let activations (config: ModelConfig) (limits: StepLimits) : struct (struct (int * int)[] * int[]) =
        let r = limits.MaxRows
        let hiddenDim = if config.Moe.IsSome then 1 else config.HiddenDim
        let hiddenRows = if config.Moe.IsSome then 1 else r
        struct ([| struct (r, config.Dim); struct (r, config.Dim); struct (r, config.Dim)
                   struct (r, config.QDim); struct (r, config.KvDim); struct (r, config.KvDim); struct (r, config.QDim)
                   struct (hiddenRows, hiddenDim); struct (hiddenRows, hiddenDim) |],
                [| r; r; r; r; limits.MaxTableEntries; r |])

    /// The classifier's: logits and normed rows of the sampled rows, then their row indices.
    let classifier (config: ModelConfig) (limits: StepLimits) : struct (struct (int * int)[] * int[]) =
        struct ([| struct (limits.MaxSamples, config.VocabSize); struct (limits.MaxSamples, config.Dim) |], [| limits.MaxSamples |])

    /// A MoE FFN's: router logits, rank outputs and weights, then per slot its input, gate, up and
    /// output; then the gather and scatter indices of every slot.
    let moe (config: ModelConfig) (moe: MoeConfig) (limits: StepLimits) : struct (struct (int * int)[] * int[]) =
        let k = moe.ExpertsPerToken
        let r = limits.MaxRows
        struct ([| yield struct (r, moe.ExpertCount)
                   yield struct (r * k, config.Dim)
                   yield struct (r, k)
                   for _ in 1 .. k do
                       yield struct (r, config.Dim)
                       yield struct (r, moe.ExpertHiddenDim)
                       yield struct (r, moe.ExpertHiddenDim)
                       yield struct (r, config.Dim) |],
                Array.create (2 * k) r)

    /// A group's group of buffers on a backend.
    let allocate (backend: IComputeBackend) (struct (shapes, lengths): struct (struct (int * int)[] * int[])) =
        new BufferGroup(backend, shapes, lengths)

/// Scratch for one MoE FFN evaluation over the rows of a step on a device. Routing runs on the
/// host; the rows routed to each expert are gathered, multiplied and scattered into a
/// [rows x ranks] buffer that is added to the residual in rank order (the order a single token
/// adds its experts in, so a token computes the same values alone or in a batch). Experts run in
/// chunks of <c>ExpertsPerToken</c> slots, each sized for every row of the step.
[<Sealed>]
type MoeScratch(backend: IComputeBackend, config: ModelConfig, moe: MoeConfig, limits: StepLimits) =
    let k = moe.ExpertsPerToken
    let r = limits.MaxRows
    let group = WorkspaceShapes.allocate backend (WorkspaceShapes.moe config moe limits)
    let buffers = group.Buffers
    let indices = group.Indices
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
    /// Groups the step's (row, rank) entries by expert into chunks of k slots.
    member val Dispatch = ExpertDispatch(r, k, moe.ExpertCount)
    member val GateUpInputs = Array.init (2 * k) (fun i -> inputs.[i / 2])
    member val GateUpOutputs = Array.init (2 * k) (fun i -> if i % 2 = 0 then gate.[i / 2] else up.[i / 2])
    member val GateUpRows = Array.zeroCreate<int> (2 * k)
    member val GateUpWeights = Array.zeroCreate<IWeight> (2 * k)
    member val DownRows = Array.zeroCreate<int> k
    member val DownWeights = Array.zeroCreate<IWeight> k

    interface IDisposable with
        member _.Dispose() = (group :> IDisposable).Dispose()

/// Per-device activation buffers and step indices of the forward pass, sized for the step limits.
/// One workspace exists for every backend that executes at least one stage (attention, FFN, KV
/// attention or classifier).
[<Sealed>]
type Workspace(backend: IComputeBackend, config: ModelConfig, limits: StepLimits) =
    // One group: activations (dense FFN buffers of one float for sparse models, whose experts use
    // MoeScratch) and step indices.
    let group = WorkspaceShapes.allocate backend (WorkspaceShapes.activations config limits)
    let buffers = group.Buffers
    let indexBuffers = group.Indices
    let x = buffers.[0]
    let xb = buffers.[1]
    let xb2 = buffers.[2]
    let q = buffers.[3]
    let k = buffers.[4]
    let v = buffers.[5]
    let attOut = buffers.[6]
    let hb = buffers.[7]
    let hb2 = buffers.[8]
    /// The classifier's group, created on first use by the output stage of this device.
    let mutable classifier: BufferGroup voption = ValueNone
    let classifierGroup () =
        match classifier with
        | ValueSome g -> g
        | ValueNone ->
            let g = WorkspaceShapes.allocate backend (WorkspaceShapes.classifier config limits)
            classifier <- ValueSome g
            g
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
    member _.Logits = (classifierGroup ()).Buffers.[0]
    member _.Samples = (classifierGroup ()).Buffers.[1]
    member _.SampleRows = (classifierGroup ()).Indices.[0]

    interface IDisposable with
        member _.Dispose() =
            (group :> IDisposable).Dispose()
            match classifier with ValueSome g -> (g :> IDisposable).Dispose() | ValueNone -> ()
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
