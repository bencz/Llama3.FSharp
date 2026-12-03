namespace Llama3.Runtime

open System
open Llama3.Core

/// Materialises an <see cref="ExecutionPlan"/>: uploads weights, creates one paged KV pool per
/// device that hosts the attention of some layers, and builds the model's decoder (the transformer
/// pipeline, or Inkling 2's decoder on the CPU). Owns every device resource except the backends
/// themselves.
[<Sealed>]
type ExecutionEngine private (plan: ExecutionPlan, decoder: IStepDecoder, transformer: Transformer option, resources: IDisposable list, backends: IComputeBackend list, kvLayers: struct (IComputeBackend * IKvPool * int)[], numerics: uint64) =
    let mutable disposed = false
    let pipeline () =
        match transformer with
        | Some t -> t
        | None -> raise (NotSupportedException $"%A{decoder.Config.Architecture} runs on a decoder of its own: single-sequence passes, observers and the profile are the transformer's")

    /// The identity of the values this engine computes (EngineNumerics.key): the CPU's activation
    /// mode counts when the plan computes on the CPU a layer part with a weight that takes int8
    /// activations (CpuKernels.usesQuantizedActivations), the GPUs' when they compute one with a
    /// weight their backend multiplies with int8 activations (CudaBackend.UsesInt8). The output
    /// stage never counts: no cached value (keys and values, a pooled embedding) depends on the
    /// classifier.
    member _.Numerics = numerics

    member _.Plan = plan
    /// What runs the steps of the model's sequences.
    member _.Decoder = decoder
    /// The transformer pipeline (NotSupportedException for a model with a decoder of its own).
    member _.Transformer = pipeline ()
    member _.Backends = backends
    /// Where the keys and values of each model layer live: the backend, its pool and the layer's
    /// index inside the pool.
    member _.KvLayers = kvLayers

    member _.Forward(token: int, position: int, computeLogits: bool) = (pipeline ()).Forward(token, position, computeLogits)

    member _.Prefill(tokens: int[], first: int, count: int, startPosition: int, lastLogits: bool) =
        (pipeline ()).Prefill(tokens, first, count, startPosition, lastLogits)

    member _.Step(batch: StepBatch) = decoder.Step batch

    /// <paramref name="gpus"/> is aligned with <c>plan.Gpus</c>; entries the plan does not use may
    /// be None. Every pool has <c>kv.Blocks</c> blocks; steps are bounded by <paramref name="limits"/>.
    /// Without them: blocks for <c>plan.PoolTokens</c> tokens, and the block size and step limits of
    /// <see cref="ModelOptions.Default"/> (Scheduler.stepLimits).
    static member Create(model: HostModel, plan: ExecutionPlan, cpu: IComputeBackend, gpus: IComputeBackend option[], ?kv: KvLayout, ?limits: StepLimits) =
        let defaults = Llama3.ModelOptions.Default
        let kv =
            defaultArg kv { Blocks = Numerics.divUp plan.PoolTokens defaults.KvBlockSize; BlockSize = defaults.KvBlockSize; KeySummaries = false }
        let limits = defaultArg limits (Scheduler.stepLimits defaults plan.Capacity)
        let config = model.Config
        let backendOf placement =
            match placement with
            | OnCpu -> cpu
            | OnGpu g when g < gpus.Length && gpus.[g].IsSome -> gpus.[g].Value
            | OnGpu g -> invalidOp $"The plan places work on GPU%d{g} but no backend was opened for it"
        let resources = ResizeArray<IDisposable>()
        try
            // One resident source per device holding exactly the parts placed there; streamed
            // (dense) layers go to the GPU's streaming source with both of their parts.
            let sourceFor = Collections.Generic.Dictionary<struct (int * LayerPart), ILayerSource>()
            let register (source: ILayerSource) =
                resources.Add source
                for (layer, part) in source.Parts do sourceFor.[struct (layer, part)] <- source
            for placement in OnCpu :: (plan.UsedGpus |> List.map OnGpu) do
                let parts =
                    [| for l in plan.Layers do
                           if l.Weights = Resident then
                               let host = model.Layers.[l.Layer]
                               if l.Attention = placement then yield l.Layer, host, AttentionPart
                               if l.Ffn = placement then yield l.Layer, host, FfnPart |]
                if parts.Length > 0 then register (new ResidentLayerSource(backendOf placement, parts))
            plan.Layers
            |> Array.filter (fun l -> l.Weights = Streamed)
            |> Array.groupBy (fun l ->
                match l.Attention, l.Ffn with
                | OnGpu a, OnGpu f when a = f -> a
                | _ -> invalidOp $"Streamed layer %d{l.Layer} must compute both parts on one GPU")
            |> Array.iter (fun (g, layers) ->
                match backendOf (OnGpu g) with
                | :? IWeightStreaming as s -> register (s.CreateStreamedSource(layers |> Array.map (fun l -> l.Layer, model.Layers.[l.Layer])))
                | b -> invalidOp $"Backend %s{b.Name} cannot stream weights")
            // One pool per KV device, holding the layers whose keys and values live there.
            let poolOf = Collections.Generic.Dictionary<int, struct (IKvPool * int)>()
            plan.Layers
            |> Array.groupBy (fun l -> l.KvCache)
            |> Array.iter (fun (placement, layers) ->
                let pool = (backendOf placement).CreateKvPool(kv.Blocks, kv.BlockSize, layers.Length, config.NumKvHeads, config.HeadDim, kv.KeySummaries)
                resources.Add pool
                layers |> Array.iteri (fun i l -> poolOf.[l.Layer] <- struct (pool, i)))
            let stages =
                plan.Layers
                |> Array.map (fun l ->
                    let struct (pool, poolLayer) = poolOf.[l.Layer]
                    { Layer = l.Layer
                      AttentionBackend = backendOf l.Attention
                      AttentionWeights = sourceFor.[struct (l.Layer, AttentionPart)]
                      KvBackend = backendOf l.KvCache
                      Pool = pool
                      PoolLayer = poolLayer
                      FfnBackend = backendOf l.Ffn
                      FfnWeights = sourceFor.[struct (l.Layer, FfnPart)] })
            let outputBackend = backendOf plan.Output
            // The final norm and the classifier together (one allocation on a GPU).
            let struct (output, outputOwner) = outputBackend.LoadWeights [| model.OutputNorm; model.Output |]
            let norm = output.[0]
            let classifier = output.[1]
            resources.Add outputOwner
            resources.Add norm
            resources.Add classifier
            let transformer =
                new Transformer(
                    config,
                    model.TokenEmbedding,
                    model.RopeFreqFactors,
                    stages,
                    { Backend = outputBackend; Norm = norm; Classifier = classifier },
                    limits)
            // The transformer is disposed before the weights and caches it uses (same order as
            // ExecutionEngine.Dispose), including when the warm-up below fails.
            resources.Add transformer
            // Warm-up: JIT-compiles every kernel the plan uses (ILGPU compiles on first launch) and
            // waits for all uploads: one token, then on a plan with GPUs steps of two rows, of a
            // full int8 pass (QuantizedKernels.RowsPerPass) and of a pass of samples, within the
            // step limits and the cache, every row sampled up to MaxSamples, so the products
            // (classifier included) take their multi-row kernels (staged in shared memory or read
            // from global memory as those row counts choose). The KV slots written here are
            // overwritten by the first real tokens (or hold nothing anyone reads: block tables
            // decide what is attended).
            transformer.Forward(0, 0, true) |> ignore
            if not plan.UsedGpus.IsEmpty then
                let pass = Llama3.Backend.Cuda.QuantizedKernels.RowsPerPass
                for rows in List.distinct [ 2; min pass limits.MaxRows; min pass limits.MaxSamples ] do
                    if rows >= 2 && rows <= limits.MaxRows && rows <= transformer.CacheCapacity then transformer.WarmStep rows
            let backends = cpu :: (plan.UsedGpus |> List.map (fun g -> backendOf (OnGpu g)))
            for b in backends do b.Synchronize()
            let kvLayers = stages |> Array.sortBy (fun s -> s.Layer) |> Array.map (fun s -> struct (s.KvBackend, s.Pool, s.PoolLayer))
            let takesInt8 (tensors: HostTensor list) =
                tensors |> List.exists (fun t -> Llama3.Backend.Cpu.CpuKernels.usesQuantizedActivations t.Type)
            let cpuInt8 =
                plan.Layers
                |> Array.exists (fun l ->
                    (l.Attention = OnCpu && takesInt8 model.Layers.[l.Layer].Attention.Tensors)
                    || (l.Ffn = OnCpu && takesInt8 model.Layers.[l.Layer].Ffn.Tensors))
            // The GPUs' activation mode counts when a layer product they compute takes int8
            // activations (the output stage never counts, as on the CPU).
            let gpuPolicy (placement: Placement) (tensors: HostTensor list) =
                match placement with
                | OnGpu _ ->
                    match backendOf placement with
                    | :? Llama3.Backend.Cuda.CudaBackend as g when tensors |> List.exists (fun t -> g.UsesInt8 t.Type) -> g.Int8Activations
                    | _ -> ValueNone
                | OnCpu -> ValueNone
            let gpuInt8 =
                seq {
                    for l in plan.Layers do
                        yield gpuPolicy l.Attention model.Layers.[l.Layer].Attention.Tensors
                        yield gpuPolicy l.Ffn model.Layers.[l.Layer].Ffn.Tensors }
                |> Seq.tryPick (function ValueSome p -> Some p | ValueNone -> None)
            let cpuPolicy =
                match cpu with
                | :? Llama3.Backend.Cpu.CpuBackend as c when cpuInt8 && c.Options.QuantizedActivations -> ValueSome c.Options.Outliers
                | _ -> ValueNone
            let numerics = Llama3.EngineNumerics.key cpuPolicy (ValueOption.ofOption gpuInt8)
            new ExecutionEngine(plan, transformer, Some transformer, List.ofSeq resources, backends, kvLayers, numerics)
        with _ ->
            for r in Seq.rev resources do r.Dispose()
            reraise ()

    /// The numerics key of Inkling 2 on a GPU with the experts of the layers <paramref name="onHost"/>
    /// names on the host's CPU (<paramref name="cpu"/>): the host's activation mode counts when an
    /// expert it runs takes int8 activations, the GPU's (<paramref name="gpuPolicy"/>) when a
    /// product it computes (every other one) is of a weight <paramref name="gpuUsesInt8"/> names.
    static member internal InklingGpuNumerics(layers: HostInklingLayer[], onHost: bool[], cpu: Llama3.Backend.Cpu.CpuOptions,
                                              gpuUsesInt8: HostTensor -> bool, gpuPolicy: Llama3.Simd.OutlierPolicy voption) =
        let hostInt8 =
            layers
            |> Array.mapi (fun i l ->
                onHost.[i]
                && (Llama3.Backend.Cpu.CpuKernels.usesQuantizedActivations l.GateUp.Type
                    || Llama3.Backend.Cpu.CpuKernels.usesQuantizedActivations l.Down.Type))
            |> Array.exists id
        let gpuInt8 =
            layers
            |> Array.mapi (fun i l ->
                let onDevice (t: HostTensor) =
                    not onHost.[i] || not (obj.ReferenceEquals(t, l.GateUp) || obj.ReferenceEquals(t, l.Down))
                l.Tensors |> List.exists (fun t -> onDevice t && gpuUsesInt8 t))
            |> Array.exists id
        Llama3.EngineNumerics.key
            (if hostInt8 && cpu.QuantizedActivations then ValueSome cpu.Outliers else ValueNone)
            (if gpuInt8 then gpuPolicy else ValueNone)

    /// Inkling 2 on one backend: its decoder over <paramref name="ops"/>, with the experts of the
    /// layers <paramref name="hostExperts"/> names on the host (the decoder owns both operations),
    /// one KV pool layer per layer visit and <paramref name="stateSlots"/> recurrent state slots,
    /// keyed by <paramref name="numerics"/>.
    static member CreateInkling(model: HostModel, plan: ExecutionPlan, backend: IComputeBackend, ops: IInklingOperations, kv: KvLayout, limits: StepLimits,
                                stateSlots: int, numerics: uint64, hostExperts: HostExperts voption) =
        if model.Inkling.IsNone then
            ops.Dispose()
            hostExperts |> ValueOption.iter (fun h -> h.Ops.Dispose())
            invalidArg (nameof model) "Not an Inkling 2 model"
        let decoder = new InklingDecoder(model, backend, ops, kv, limits, stateSlots, hostExperts)
        try
            let kvLayers = Array.init decoder.Visits (fun v -> struct (backend, decoder.Pool, v))
            let backends = match hostExperts with ValueSome h -> [ backend; h.Backend ] | ValueNone -> [ backend ]
            new ExecutionEngine(plan, decoder, None, [ decoder :> IDisposable ], backends, kvLayers, numerics)
        with _ ->
            (decoder :> IDisposable).Dispose()
            reraise ()

    interface IDisposable with
        member _.Dispose() =
            if not disposed then
                disposed <- true
                for r in List.rev resources do r.Dispose()
