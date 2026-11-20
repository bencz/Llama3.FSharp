namespace Llama3.Runtime

open System
open Llama3.Core

/// Materialises an <see cref="ExecutionPlan"/>: uploads weights, creates one paged KV pool per
/// device that hosts the attention of some layers, and builds the transformer pipeline. Owns
/// every device resource except the backends themselves.
[<Sealed>]
type ExecutionEngine private (plan: ExecutionPlan, transformer: Transformer, resources: IDisposable list, backends: IComputeBackend list, kvLayers: struct (IComputeBackend * IKvPool * int)[], numerics: uint64) =
    let mutable disposed = false

    /// The identity of the values this engine computes (EngineNumerics.key): the CPU's activation
    /// mode counts when the plan computes on the CPU a layer part with a weight that takes int8
    /// activations (CpuKernels.usesQuantizedActivations). The output stage never counts: no cached
    /// value (keys and values, a pooled embedding) depends on the classifier.
    member _.Numerics = numerics

    member _.Plan = plan
    member _.Transformer = transformer
    member _.Backends = backends
    /// Where the keys and values of each model layer live: the backend, its pool and the layer's
    /// index inside the pool.
    member _.KvLayers = kvLayers

    member _.Forward(token: int, position: int, computeLogits: bool) = transformer.Forward(token, position, computeLogits)

    member _.Prefill(tokens: int[], first: int, count: int, startPosition: int, lastLogits: bool) =
        transformer.Prefill(tokens, first, count, startPosition, lastLogits)

    member _.Step(batch: StepBatch) = transformer.Step batch

    /// <paramref name="gpus"/> is aligned with <c>plan.Gpus</c>; entries the plan does not use may
    /// be None. Every pool has <c>kv.Blocks</c> blocks; steps are bounded by <paramref name="limits"/>.
    /// Without them: blocks for <c>plan.Capacity</c> tokens of one sequence, and the block size
    /// and step size of <see cref="ModelOptions.Default"/>.
    static member Create(model: HostModel, plan: ExecutionPlan, cpu: IComputeBackend, gpus: IComputeBackend option[], ?kv: KvLayout, ?limits: StepLimits) =
        let defaults = Llama3.ModelOptions.Default
        let kv =
            defaultArg kv { Blocks = Numerics.divUp plan.Capacity defaults.KvBlockSize; BlockSize = defaults.KvBlockSize; KeySummaries = false }
        let limits = defaultArg limits { MaxRows = defaults.StepTokens; MaxTableEntries = kv.Blocks; MaxSamples = 1 }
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
            let norm = outputBackend.LoadWeight model.OutputNorm
            let classifier = outputBackend.LoadWeight model.Output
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
            // waits for all uploads. The KV slot written here is overwritten by the first real token
            // (or holds nothing anyone reads: block tables decide what is attended).
            transformer.Forward(0, 0, true) |> ignore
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
            let numerics =
                match cpu with
                | :? Llama3.Backend.Cpu.CpuBackend as c when cpuInt8 -> Llama3.EngineNumerics.key c.Options.QuantizedActivations c.Options.Outliers
                | _ -> Llama3.EngineNumerics.key false Llama3.Simd.OutlierPolicy.Off
            new ExecutionEngine(plan, transformer, List.ofSeq resources, backends, kvLayers, numerics)
        with _ ->
            for r in Seq.rev resources do r.Dispose()
            reraise ()

    interface IDisposable with
        member _.Dispose() =
            if not disposed then
                disposed <- true
                for r in List.rev resources do r.Dispose()
