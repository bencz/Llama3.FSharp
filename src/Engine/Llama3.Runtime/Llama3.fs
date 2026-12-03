namespace Llama3

open System
open System.Collections.Generic
open System.IO
open System.Threading
open Llama3.Backend.Cpu
open Llama3.Core
open Llama3.Runtime

/// A loaded model ready for inference. Its sequences run on its SequenceEngine, which batches
/// them: generations, chats and embeddings may run from any number of threads at once, each at the
/// CPU priority of the thread that starts it (CpuPriorityScope).
[<Sealed>]
type Llama3Model internal
    (info: ModelInfo, execution: ExecutionEngine, engine: SequenceEngine, devices: DeviceManager, backends: IComputeBackend list, resources: IDisposable list) =
    let mutable disposed = false

    member _.Info = info
    member _.Name = info.Name
    member _.Config = info.Config
    member _.Tokenizer = info.Tokenizer
    member _.Plan = execution.Plan
    member _.Backends = backends |> List.map (fun b -> b.Name)

    /// Sensible defaults for this model (llama3.cu behaviour for llama2.c checkpoints, the
    /// model's recommended sampling otherwise).
    member _.DefaultSettings =
        match info.Config.Architecture with
        | Llama2C -> GenerationSettings.Legacy
        | _ -> { GenerationSettings.Default with Sampling = info.Sampling }

    /// Per-phase timing of the engine's steps (None = disabled). Enabling it synchronises devices
    /// at every phase boundary; with several sequences in a step, a token's time is the step's
    /// over its rows. A model with a decoder of its own (Inkling 2) has none, and enabling it raises
    /// NotSupportedException.
    member _.Profile
        with get () =
            match execution.Decoder with
            | :? Transformer as t -> engine.Invoke(fun () -> t.Profile)
            | _ -> None
        and set (value: ForwardProfile option) =
            match execution.Decoder, value with
            | :? Transformer as t, _ -> engine.Invoke(fun () -> t.Profile <- value)
            | _, None -> ()
            | decoder, Some _ -> raise (NotSupportedException $"%A{decoder.Config.Architecture} runs on a decoder of its own, which has no profile")

    /// Adds an introspection observer (hidden states / routing / logits) of every row of every
    /// step, whichever sequence it belongs to (NotSupportedException for a model with a decoder of
    /// its own).
    member _.AddObserver(observer: IForwardObserver) = engine.Invoke(fun () -> execution.Transformer.AddObserver observer)
    member _.RemoveObserver(observer: IForwardObserver) = engine.Invoke(fun () -> execution.Transformer.RemoveObserver observer)

    /// The engine every sequence of this model runs on.
    member _.Engine = engine
    /// The identity of the values this model's engine computes beyond the model's content
    /// (ExecutionEngine.Numerics): its session files and stored embeddings are keyed by it.
    member _.Numerics = execution.Numerics

    /// Prompt tokens for a single-shot generation, and how many of them are shared with other
    /// sequences (the system prompt's part).
    member private _.Prompt(prompt: string, settings: GenerationSettings) : struct (int[] * int) =
        match settings.UseChatTemplate, info.Protocol with
        | (None | Some true), Some protocol ->
            let messages =
                [ match settings.SystemPrompt with
                  | Some s -> ChatMessage.Create(System, s)
                  | None -> ()
                  ChatMessage.Create(User, prompt) ]
            let now = DateTime.Now
            let tokens = protocol.Encode(messages, { RenderOptions.Default with EnableThinking = Some settings.EnableThinking; Now = now })
            struct (tokens, Prompting.shared (Prompting.sharedPart protocol messages settings.EnableThinking now) tokens)
        | _ ->
            let body = info.Tokenizer.Encode prompt
            let tokens =
                match info.AddBos, info.Tokenizer.BosId with
                | true, Some bos -> Array.append [| bos |] body
                | _ -> body
            if settings.LegacyPromptPatch && info.Config.Architecture = Llama2C && tokens.Length > 1 && tokens.[1] = 306 then
                tokens.[1] <- 76
            // An empty prompt starts from BOS; a model without one has nothing to start from.
            if tokens.Length > 0 then struct (tokens, 0)
            else
                match info.Tokenizer.BosId with
                | Some bos -> struct ([| bos |], 0)
                | None -> invalidArg (nameof prompt) "An empty prompt needs a BOS token to start from, and the model has none"

    /// Prompt tokens for a single-shot generation.
    member this.BuildPrompt(prompt: string, settings: GenerationSettings) : int[] =
        let struct (tokens, _) = this.Prompt(prompt, settings)
        tokens

    /// Streams a completion of <paramref name="prompt"/>, as a sequence of its own (blocks of a
    /// system prompt other sequences hold are shared).
    member this.GenerateStream(prompt: string, settings: GenerationSettings, onToken: GeneratedToken -> unit, ?cancellation: CancellationToken) =
        let struct (tokens, shared) = this.Prompt(prompt, settings)
        let job =
            { Tokens = tokens
              SharedTokens = shared
              Salt = SequenceEngine.NewSalt()
              Session = ValueNone
              Settings = settings
              Priority = CpuPriorityScope.Current
              Hook = ValueNone
              Cancellation = defaultArg cancellation CancellationToken.None }
        (Decoding.run engine info job onToken).Result

    /// Generates a completion and returns the answer text.
    member this.Generate(prompt: string, ?settings: GenerationSettings) : string =
        let result = this.GenerateStream(prompt, defaultArg settings this.DefaultSettings, ignore)
        result.Text

    /// The tokens a text is embedded from: BOS and EOS around it when the tokenizer adds them.
    member _.EmbeddingTokens(text: string) : int[] =
        let body = info.Tokenizer.Encode text
        [| match info.AddBos, info.Tokenizer.BosId with
           | true, Some bos -> yield bos
           | _ -> ()
           yield! body
           match info.AddEos, info.Tokenizer.EosId with
           | true, Some eos -> yield eos
           | _ -> () |]

    /// Tokens an embedding of <paramref name="text"/> can take: a sequence's capacity.
    member _.EmbeddingCapacity = engine.Capacity

    /// The embedding of <paramref name="text"/> by an embedding model (Pooling other than
    /// NoPooling): unit length, Config.Dim components, computed as a sequence of its own (batched
    /// with other embeddings). Raises InvalidOperationException for a model that is not an
    /// embedding model, and, unless <paramref name="truncate"/> is set, ContextOverflowException
    /// when the text does not fit a sequence; with it, a longer text keeps its first
    /// EmbeddingCapacity - 1 tokens and then its last one (the EOS the model adds, when it adds one).
    member this.Embed(text: string, ?truncate: bool) : float32[] =
        if info.Pooling = NoPooling then invalidOp $"Model '%s{info.Name}' is not an embedding model"
        let tokens = this.EmbeddingTokens text
        let capacity = this.EmbeddingCapacity
        if tokens.Length = 0 then invalidArg (nameof text) "Nothing to embed"
        let tokens =
            if tokens.Length <= capacity then tokens
            elif defaultArg truncate false then
                if capacity < 2 then raise (ContextOverflowException $"A context of %d{capacity} tokens cannot hold a cut text")
                let keep = Array.sub tokens 0 capacity
                keep.[capacity - 1] <- tokens.[tokens.Length - 1]
                keep
            else raise (ContextOverflowException $"%d{tokens.Length} tokens do not fit in a context of %d{capacity} tokens")
        engine.Embed(tokens, info.Pooling, CpuPriorityScope.Current)

    /// The raw logits of every token of <paramref name="tokens"/> fed from position 0 as a sequence
    /// of its own (tests, introspection), in position order.
    member _.Logits(tokens: int[]) : float32[][] = engine.Logits(tokens, CpuPriorityScope.Current)

    /// Starts a multi-turn conversation that keeps its keys and values between turns, as a session
    /// of the engine.
    member this.CreateChat(?systemPrompt: string, ?enableThinking: bool) =
        match info.Protocol with
        | None ->
            let reason = match info.ProtocolError with Some e -> $": %s{e}" | None -> ""
            invalidOp $"Model '%s{info.Name}' has no usable chat template%s{reason}"
        | Some protocol -> new ChatSession(engine, info, protocol, systemPrompt, defaultArg enableThinking false)

    interface IEmbedder with
        member _.Name = info.Name
        member _.Pooling = info.Pooling
        member _.Dimensions = info.Config.Dim
        member this.Numerics = this.Numerics
        member this.EmbeddingCapacity = this.EmbeddingCapacity
        member this.EmbeddingTokens text = this.EmbeddingTokens text
        member this.Embed(text, truncate) = this.Embed(text, truncate)

    interface IDisposable with
        member _.Dispose() =
            if not disposed then
                disposed <- true
                // The engine's thread first, then device resources, the backends, the driver and
                // finally the mappings the host weights live in.
                try
                    try
                        (engine :> IDisposable).Dispose()
                        (execution :> IDisposable).Dispose()
                    finally
                        for b in backends do b.Dispose()
                        (devices :> IDisposable).Dispose()
                finally
                    for r in resources do r.Dispose()

/// Entry point: <c>Llama3.load options "model.gguf"</c>.
[<RequireQualifiedAccess>]
module Llama3 =

    let private loadOptions (options: ModelOptions) : LoadOptions =
        { UseMmap = options.UseMmap
          Populate = true
          Concurrency = options.LoadConcurrency |> Option.defaultValue LoadOptions.Default.Concurrency }

    /// GPUs opened for planning, with the warnings gathered on the way (they end up in the plan
    /// notes instead of being printed by the library).
    type private Prepared =
        { Plan: ExecutionPlan
          /// Aligned with Plan.Gpus.
          Opened: IComputeBackend list }

    /// Resolves and opens the requested GPUs, then plans the model over them. On failure every
    /// opened backend is released.
    let private prepare (options: ModelOptions) (model: HostModel) (devices: DeviceManager) : Prepared =
        let warnings = ResizeArray<string>()
        let mutable opened: (GpuDevice * IComputeBackend) list = []
        try
            if options.KvBlockSize <= 0 || options.KvBlockSize &&& (options.KvBlockSize - 1) <> 0 then
                raise (ArgumentOutOfRangeException("KvBlockSize", options.KvBlockSize, "must be a positive power of two"))
            if options.StepTokens <= 0 then raise (ArgumentOutOfRangeException("StepTokens", options.StepTokens, "must be positive"))
            if options.StepSequences <= 0 then raise (ArgumentOutOfRangeException("StepSequences", options.StepSequences, "must be positive"))
            if options.DeviceGraphs < 0 then raise (ArgumentOutOfRangeException("DeviceGraphs", options.DeviceGraphs, "cannot be negative"))
            let cpuOnlyRequest = not options.Devices.IsEmpty && options.Devices |> List.forall ((=) CPU)
            let options = if cpuOnlyRequest then { options with ExecutionMode = CpuOnly } else options
            let requested =
                match options.ExecutionMode with
                | CpuOnly -> []
                | _ ->
                    match devices.ResolveGpus options.Devices with
                    | Ok [] ->
                        devices.CudaUnavailableReason |> Option.iter warnings.Add
                        []
                    | Ok gpus -> gpus
                    | Error e when options.UseCpuFallback ->
                        warnings.Add e
                        []
                    | Error e -> invalidOp e
            opened <-
                requested
                |> List.choose (fun d ->
                    try Some(d, devices.OpenGpu(d, options))
                    with ex when options.UseCpuFallback ->
                        warnings.Add $"could not open %s{d.Name}: %s{ex.Message}"
                        None)
            let capacity = Scheduler.capacityFor options model.Config.ContextLength
            warnings.AddRange(MemoryManager.granularityNotes (opened |> List.map snd))
            let estimate =
                MemoryManager.estimate
                    (MemoryManager.accountingOf (opened |> List.map snd))
                    model
                    (Scheduler.plannedPoolTokens options capacity)
                    options.KvBlockSize
                    (Scheduler.stepLimits options capacity)
            let gpuFree =
                opened |> List.map (fun (d, b) -> d, b.MemoryInfo |> Option.map (fun m -> m.Free) |> Option.defaultValue 0L)
            let stagingBytes (layers: int[]) =
                match opened with
                | [ (_, (:? IWeightStreaming as s)) ] -> s.StagingBytes(layers |> Array.map (fun i -> model.Layers.[i]))
                | _ -> Int64.MaxValue / 4L
            match Scheduler.plan options estimate capacity gpuFree stagingBytes with
            | Ok p -> { Plan = { p with Notes = List.ofSeq warnings @ p.Notes }; Opened = opened |> List.map snd }
            | Error e -> invalidOp e
        with _ ->
            for (_, b) in opened do b.Dispose()
            reraise ()

    /// Inkling 2's plan: everything on the CPU (its decoder has no device kernels), with the KV
    /// pool of KvPoolTokens or one context.
    /// Recurrent state slots: StateSlots, else one per block of the pool (a slot holds about the
    /// keys and values of a block); allocated when first written.
    let private stateSlotsFor (options: ModelOptions) (plan: ExecutionPlan) =
        match options.StateSlots with
        | Some s when s > 0 -> s
        | Some s -> raise (ArgumentOutOfRangeException("StateSlots", s, "must be positive"))
        | None -> max 2 (plan.PoolTokens / options.KvBlockSize)

    /// Device bytes of Inkling 2 on a GPU of <paramref name="device"/>'s accounting, each allocation
    /// padded to its granularity: the fixed part (the global weights and every layer's own, each
    /// group one packed allocation; the KV pool and its summaries; the convolution states; the ones
    /// of the plain norm; the decoder's group of activations and indices, DecoderLayout; the int8
    /// rows of its widest product input when its products take them; the format tables) and the
    /// experts of each layer (one packed allocation each).
    let private inklingGpuBytes (device: DeviceAccounting) (model: HostModel) (poolTokens: int) (slots: int) (limits: StepLimits) =
        let c = model.Config
        let ic = c.Inkling.Value
        let moe = c.Moe.Value
        let g = device.Granularity
        let padded (bytes: int64) = (max 1L bytes + g - 1L) / g * g
        let packed (tensors: HostTensor[]) =
            let struct (_, total) = WeightPacking.layout (tensors |> Array.map device.TensorBytes)
            padded total
        let layers = model.Inkling.Value.Layers
        let experts = layers |> Array.map (fun l -> packed [| l.GateUp; l.Down |])
        let ones = HostTensor.OfSingles("ones", [| int64 c.HeadDim |], ReadOnlySpan(Array.create c.HeadDim 1.0f))
        let weights = packed (InklingDecoder.GlobalTensors(model, ones)) + (layers |> Array.sumBy (fun l -> packed (InklingDecoder.LayerTensors l)))
        let visits = int64 (ic.Visits c.NumLayers).Length
        let lags = int64 (ic.ConvLength - 1)
        let channels = int64 (2 * c.KvDim + 2 * c.Dim)
        let kv = visits * int64 poolTokens * 2L * int64 c.KvDim * 4L + 2L * g
        let states = padded (int64 slots * visits * lags * channels * 4L)
        let plainOnes = padded (4L * int64 c.Dim)
        let layout = DecoderLayout.Of(c, limits)
        let struct (_, groupBytes) = WeightPacking.layout (WeightPacking.groupSizes layout.Builder.Shapes layout.Builder.Lengths)
        let rank = match ic.Loop with Some l -> l.GateRank | None -> 1
        let widest = List.max [ c.Dim * 2; c.QDim; moe.ExpertHiddenDim; rank ]
        let int8 = if device.Int8Rows then padded (4L * int64 limits.MaxRows * int64 (Llama3.Backend.Cuda.QuantizedKernels.rowWords widest)) else 0L
        let tables = match device.TableBytes model with 0L -> 0L | bytes -> padded bytes
        struct (weights + kv + states + plainOnes + padded groupBytes + int8 + tables, experts)

    /// Inkling 2's plan, when the mode allows a GPU: the whole model on the first resolved GPU whose
    /// budget holds it (inklingGpuBytes); else, in Hybrid mode or with the CPU fallback, the hybrid
    /// split on the GPU with the largest budget that holds the fixed part (each layer in order whose
    /// experts still fit, the others on the CPU); else the CPU, with notes saying why. The chosen
    /// GPU is returned with the plan; the others are released.
    let private inklingPlan (options: ModelOptions) (model: HostModel) (devices: DeviceManager) (slots: ExecutionPlan -> int) =
        if options.KvBlockSize <= 0 || options.KvBlockSize &&& (options.KvBlockSize - 1) <> 0 then
            raise (ArgumentOutOfRangeException("KvBlockSize", options.KvBlockSize, "must be a positive power of two"))
        if options.StepTokens <= 0 then raise (ArgumentOutOfRangeException("StepTokens", options.StepTokens, "must be positive"))
        if options.StepSequences <= 0 then raise (ArgumentOutOfRangeException("StepSequences", options.StepSequences, "must be positive"))
        let capacity = Scheduler.capacityFor options model.Config.ContextLength
        let cpuPlan (notes: string list) =
            { Mode = CpuOnly
              Gpus = []
              Capacity = capacity
              PoolTokens = Scheduler.plannedPoolTokens options capacity
              Layers = Array.empty
              Output = OnCpu
              GpuBudgets = Array.empty
              GpuBytes = Array.empty
              StagingBytes = 0L
              Notes = notes }
        let cpuOnlyRequest = not options.Devices.IsEmpty && options.Devices |> List.forall ((=) CPU)
        if options.ExecutionMode = CpuOnly || cpuOnlyRequest then struct (cpuPlan [], None)
        else
            let notes = ResizeArray<string>()
            let gpus =
                match devices.ResolveGpus options.Devices with
                | Ok gpus -> gpus
                | Error e when options.UseCpuFallback ->
                    notes.Add e
                    []
                | Error e -> invalidOp e
            let candidate = cpuPlan []
            let limits = Scheduler.stepLimits options capacity
            // The hybrid split: the experts of the layers in order on the GPU while the budget holds
            // them, the rest on the host (Hybrid mode, or GpuOnly with the CPU fallback).
            let hybridAllowed = options.ExecutionMode = Hybrid || options.UseCpuFallback
            let split (fixedBytes: int64) (expertBytes: int64[]) (budget: int64) =
                let mutable left = budget - fixedBytes
                let onGpu =
                    expertBytes |> Array.map (fun b ->
                        if b <= left then
                            left <- left - b
                            true
                        else false)
                struct (onGpu, budget - left)
            // Every resolved GPU's budget (each opened once to read its free memory); all of them
            // released if one fails.
            let opened = ResizeArray<GpuDevice * IComputeBackend * int64>()
            try
                for d in gpus do
                    let backend =
                        try Some(devices.OpenGpu(d, options))
                        with ex when options.UseCpuFallback ->
                            notes.Add $"could not open %s{d.Name}: %s{ex.Message}"
                            None
                    match backend with
                    | Some b ->
                        opened.Add((d, b, 0L))
                        let free = b.MemoryInfo |> Option.map (fun m -> m.Free) |> Option.defaultValue 0L
                        opened.[opened.Count - 1] <- (d, b, MemoryManager.gpuBudget free d.TotalMemory options.GpuReserveMB options.GpuMemoryLimitMB)
                    | None -> ()
            with _ ->
                for _, b, _ in opened do b.Dispose()
                reraise ()
            let opened = List.ofSeq opened
            notes.AddRange(MemoryManager.granularityNotes (opened |> List.map (fun (_, b, _) -> b)))
            let struct (fixedBytes, expertBytes) =
                inklingGpuBytes (MemoryManager.accountingOf (opened |> List.map (fun (_, b, _) -> b))) model candidate.PoolTokens (slots candidate) limits
            let needed = fixedBytes + Array.sum expertBytes
            // The first GPU that holds the whole model; else, when allowed, the one whose budget
            // keeps the most experts beside the fixed part.
            let chosen =
                match opened |> List.tryFind (fun (_, _, budget) -> needed <= budget) with
                | Some(d, b, budget) -> Some(d, b, budget, Array.create expertBytes.Length true, needed)
                | None ->
                    let fitting = opened |> List.filter (fun (_, _, budget) -> fixedBytes <= budget)
                    if hybridAllowed && not fitting.IsEmpty then
                        let d, b, budget = fitting |> List.maxBy (fun (_, _, budget) -> budget)
                        let struct (onGpu, used) = split fixedBytes expertBytes budget
                        let host = onGpu |> Array.filter not |> Array.length
                        notes.Add $"the experts of %d{host} of %d{onGpu.Length} layers run on the CPU (%s{d.Name} has %s{MemoryManager.formatBytes budget}, the whole model needs %s{MemoryManager.formatBytes needed})"
                        Some(d, b, budget, onGpu, used)
                    else
                        for d, _, budget in opened do
                            notes.Add $"Inkling 2 needs %s{MemoryManager.formatBytes needed} on %s{d.Name}, which has %s{MemoryManager.formatBytes budget}"
                        None
            // Only the chosen GPU stays open.
            for _, b, _ in opened do
                match chosen with
                | Some(_, kept, _, _, _) when obj.ReferenceEquals(kept, b) -> ()
                | _ -> b.Dispose()
            match chosen with
            | Some(d, b, budget, onGpu, used) ->
                let plan =
                    { candidate with
                        Mode = (if Array.forall id onGpu then GpuOnly else Hybrid)
                        Gpus = [ d ]
                        Layers =
                            Array.init model.Config.NumLayers (fun l ->
                                { Layer = l; Attention = OnGpu 0; Ffn = (if onGpu.[l] then OnGpu 0 else OnCpu); Weights = Resident; KvCache = OnGpu 0 })
                        Output = OnGpu 0
                        GpuBudgets = [| budget |]
                        GpuBytes = [| used |]
                        Notes = List.ofSeq notes }
                struct (plan, Some b)
            | None ->
                if gpus.IsEmpty then devices.CudaUnavailableReason |> Option.iter notes.Add
                if not options.UseCpuFallback then invalidOp (String.Join("; ", "Inkling 2 does not fit a GPU" :: List.ofSeq notes))
                notes.Add "Inkling 2 runs on the CPU"
                struct (cpuPlan (List.ofSeq notes), None)

    /// Plans and uploads an already loaded model (custom loaders, synthetic models in tests).
    /// Takes ownership of <c>loaded.Resources</c>: they are released with the model, or right
    /// away if this call fails.
    let fromLoaded (options: ModelOptions) (loaded: LoadedModel) : Llama3Model =
        let releaseMappings () = for r in loaded.Resources do r.Dispose()
        let model = loaded.Model
        let devices = new DeviceManager()
        let mutable owned: IComputeBackend list = []
        try
            let struct (_, gpus, cpu, execution) =
                if model.Inkling.IsSome then
                    let struct (plan, gpu) = inklingPlan options model devices (stateSlotsFor options)
                    gpu |> Option.iter (fun g -> owned <- g :: owned)
                    let cpu = devices.OpenCpu options
                    owned <- (cpu :> IComputeBackend) :: owned
                    let kv = { Blocks = plan.PoolTokens / options.KvBlockSize; BlockSize = options.KvBlockSize; KeySummaries = false }
                    let limits = Scheduler.stepLimits options plan.Capacity
                    let execution =
                        match gpu with
                        | Some(:? Llama3.Backend.Cuda.CudaBackend as cuda) ->
                            let ops = new Llama3.Backend.Cuda.CudaInklingOperations(cuda)
                            try ops.Warm()
                            with _ ->
                                (ops :> IDisposable).Dispose()
                                reraise ()
                            let onHost = plan.Layers |> Array.map (fun l -> l.Ffn = OnCpu)
                            let hostExperts =
                                if Array.exists id onHost then
                                    ValueSome { Backend = cpu; Ops = new Llama3.Backend.Cpu.InklingOperations(cpu); Layers = onHost }
                                else ValueNone
                            let numerics =
                                ExecutionEngine.InklingGpuNumerics(model.Inkling.Value.Layers, onHost, cpu.Options, (fun t -> cuda.UsesInt8 t.Type), cuda.Int8Activations)
                            ExecutionEngine.CreateInkling(model, plan, cuda, ops, kv, limits, stateSlotsFor options plan, numerics, hostExperts)
                        | _ ->
                            let takesInt8 =
                                model.Inkling.Value.Layers
                                |> Array.exists (fun l -> l.Tensors |> List.exists (fun t -> Llama3.Backend.Cpu.CpuKernels.usesQuantizedActivations t.Type))
                            let numerics =
                                Llama3.EngineNumerics.key
                                    (if takesInt8 && cpu.Options.QuantizedActivations then ValueSome cpu.Options.Outliers else ValueNone) ValueNone
                            ExecutionEngine.CreateInkling(
                                model, plan, cpu, new Llama3.Backend.Cpu.InklingOperations(cpu), kv, limits, stateSlotsFor options plan, numerics, ValueNone)
                    struct (plan, [| gpu |], cpu :> IComputeBackend, execution)
                else
                let prepared = prepare options model devices
                let plan = prepared.Plan
                // Release GPUs the plan does not use; keep indices aligned with plan.Gpus.
                let used = plan.UsedGpus
                let gpus =
                    prepared.Opened
                    |> List.mapi (fun i b ->
                        if List.contains i used then
                            owned <- b :: owned
                            Some b
                        else
                            b.Dispose()
                            None)
                    |> Array.ofList
                let cpu = devices.OpenCpu options :> IComputeBackend
                owned <- cpu :: owned
                let kv = { Blocks = plan.PoolTokens / options.KvBlockSize; BlockSize = options.KvBlockSize; KeySummaries = false }
                let engine = ExecutionEngine.Create(model, plan, cpu, gpus, kv, Scheduler.stepLimits options plan.Capacity)
                engine.Transformer.RecordingsPerRegion <- options.DeviceGraphs
                struct (plan, gpus, cpu, engine)
            // Upload staging is only needed while loading.
            for g in gpus do
                match g with
                | Some(:? Llama3.Backend.Cuda.CudaBackend as c) -> c.ReleaseStaging()
                | _ -> ()
            let tokenizer = loaded.Tokenizer
            let info =
                { Name = loaded.Name
                  SourcePath = loaded.SourcePath
                  SourceFiles = loaded.SourceFiles
                  SourceStamps = loaded.SourceStamps
                  Config = model.Config
                  Tokenizer = tokenizer
                  TokenizerFingerprint = loaded.TokenizerFingerprint
                  Protocol = loaded.Protocol
                  ProtocolError = loaded.ProtocolError
                  AddBos = loaded.AddBos
                  AddEos = loaded.AddEos
                  Pooling = loaded.Pooling
                  StopTokens = loaded.StopTokens
                  StopMask =
                      // Sized by the logits width, the range the sampler draws from.
                      let width = max model.Config.VocabSize tokenizer.VocabSize
                      let mask = Array.zeroCreate<uint64> ((width + 63) >>> 6)
                      for t in loaded.StopTokens do
                          if t >= 0 && t < width then mask.[t >>> 6] <- mask.[t >>> 6] ||| (1UL <<< (t &&& 63))
                      mask
                  Sampling = loaded.Sampling
                  SamplingIgnored = loaded.SamplingIgnored
                  Reasoning = loaded.Protocol |> Option.bind (fun p -> p.Reasoning)
                  Answer = loaded.Protocol |> Option.map (fun p -> p.Answer) |> Option.defaultValue Frame.Empty }
            let engine =
                try new SequenceEngine(execution, info.StopMask)
                with _ ->
                    (execution :> IDisposable).Dispose()
                    reraise ()
            new Llama3Model(info, execution, engine, devices, cpu :: (gpus |> Array.choose id |> List.ofArray), loaded.Resources)
        with _ ->
            for b in owned do b.Dispose()
            (devices :> IDisposable).Dispose()
            releaseMappings ()
            reraise ()

    /// Loads a model, plans its placement over the available devices and uploads the weights.
    let load (options: ModelOptions) (path: string) : Llama3Model =
        fromLoaded options (ModelLoader.load path options.TokenizerPath (loadOptions options))

    /// Plans the placement without uploading anything: the file is mapped (tensor data is never
    /// read for natively supported formats) and the GPUs are opened only to query free memory.
    let plan (options: ModelOptions) (path: string) : ExecutionPlan =
        let loaded = ModelLoader.load path options.TokenizerPath { loadOptions options with UseMmap = true; Populate = false }
        try
            use devices = new DeviceManager()
            if loaded.Model.Inkling.IsSome then
                let struct (plan, gpu) = inklingPlan options loaded.Model devices (stateSlotsFor options)
                gpu |> Option.iter (fun g -> g.Dispose())
                plan
            else
                let prepared = prepare options loaded.Model devices
                for b in prepared.Opened do b.Dispose()
                prepared.Plan
        finally
            for r in loaded.Resources do r.Dispose()

    /// GPUs visible to the runtime.
    let devices () : GpuDevice list =
        use dm = new DeviceManager()
        dm.Gpus
