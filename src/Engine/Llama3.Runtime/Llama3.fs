namespace Llama3

open System
open System.Collections.Generic
open System.Threading
open Llama3.Core
open Llama3.Runtime

/// A loaded model ready for inference. Not thread-safe: one generation at a time.
[<Sealed>]
type Llama3Model internal
    (info: ModelInfo, engine: ExecutionEngine, devices: DeviceManager, backends: IComputeBackend list, resources: IDisposable list) =
    /// Identifies who last wrote the KV cache, so chat sessions know when to replay their history.
    let mutable cacheOwner = 0L
    /// Serializes embeddings (they share the cache); a caller that waits lends its CPU priority to
    /// the one embedding.
    let embedGate = Llama3.Backend.Cpu.PriorityLock()
    let mutable disposed = false
    static let mutable nextOwner = 0L

    member _.Info = info
    member _.Name = info.Name
    member _.Config = info.Config
    member _.Tokenizer = info.Tokenizer
    member _.Plan = engine.Plan
    member _.Backends = backends |> List.map (fun b -> b.Name)

    /// Sensible defaults for this model (llama3.cu behaviour for llama2.c checkpoints, the
    /// model's recommended sampling otherwise).
    member _.DefaultSettings =
        match info.Config.Architecture with
        | Llama2C -> GenerationSettings.Legacy
        | _ -> { GenerationSettings.Default with Sampling = info.Sampling }

    /// Per-phase timing of forward passes (None = disabled). Enabling it synchronises devices at
    /// every phase boundary.
    member _.Profile
        with get () = engine.Transformer.Profile
        and set (value: ForwardProfile option) = engine.Transformer.Profile <- value

    /// Adds an introspection observer (hidden states / routing / logits).
    member _.AddObserver(observer: IForwardObserver) = engine.Transformer.AddObserver observer
    member _.RemoveObserver(observer: IForwardObserver) = engine.Transformer.RemoveObserver observer

    member internal _.Engine = engine
    /// The identity of the values this model's engine computes beyond the model's content
    /// (ExecutionEngine.Numerics): its session files and stored embeddings are keyed by it.
    member _.Numerics = engine.Numerics
    member internal _.NewOwner() = Interlocked.Increment(&nextOwner)
    member internal _.CacheOwner with get () = cacheOwner and set v = cacheOwner <- v

    /// Prompt tokens for a single-shot generation.
    member _.BuildPrompt(prompt: string, settings: GenerationSettings) : int[] =
        match settings.UseChatTemplate, info.Protocol with
        | (None | Some true), Some protocol ->
            let messages =
                [ match settings.SystemPrompt with
                  | Some s -> ChatMessage.Create(System, s)
                  | None -> ()
                  ChatMessage.Create(User, prompt) ]
            protocol.Encode(messages, { RenderOptions.Default with EnableThinking = Some settings.EnableThinking; Now = DateTime.Now })
        | _ ->
            let body = info.Tokenizer.Encode prompt
            let tokens =
                match info.AddBos, info.Tokenizer.BosId with
                | true, Some bos -> Array.append [| bos |] body
                | _ -> body
            if settings.LegacyPromptPatch && info.Config.Architecture = Llama2C && tokens.Length > 1 && tokens.[1] = 306 then
                tokens.[1] <- 76
            if tokens.Length = 0 then [| defaultArg info.Tokenizer.BosId 0 |] else tokens

    /// Streams a completion of <paramref name="prompt"/>; the KV cache starts empty.
    member this.GenerateStream(prompt: string, settings: GenerationSettings, onToken: GeneratedToken -> unit, ?cancellation: CancellationToken) =
        let tokens = this.BuildPrompt(prompt, settings)
        cacheOwner <- this.NewOwner()
        let outcome =
            Decoding.run engine info 0 tokens settings onToken (defaultArg cancellation CancellationToken.None) (List<int>())
        outcome.Result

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

    /// Tokens an embedding of <paramref name="text"/> can take: a text longer than the cache keeps
    /// its first tokens and, when the model adds one, its EOS (BOS stays first).
    member this.EmbeddingCapacity = min engine.Plan.Capacity engine.Transformer.CacheCapacity

    /// The embedding of <paramref name="text"/> by an embedding model (Pooling other than
    /// NoPooling): unit length, Config.Dim components. Uses the model's cache from position 0, so a
    /// conversation on the same model feeds its dialogue again at its next turn. Calls are
    /// serialized on the model (embeddings from several threads take turns); generation is not
    /// thread-safe and must not run beside them. Raises InvalidOperationException for a model that
    /// is not an embedding model, and, unless <paramref name="truncate"/> is set,
    /// ContextOverflowException when the text does not fit the cache; with it, a longer text keeps
    /// its first EmbeddingCapacity - 1 tokens and then its last one (the EOS the model adds, when it
    /// adds one).
    member this.Embed(text: string, ?truncate: bool) : float32[] =
      embedGate.Run(fun () ->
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
        cacheOwner <- this.NewOwner()
        engine.Transformer.Embed(tokens, info.Pooling))

    /// Raw forward pass (tests, introspection). Returns a copy of the logits.
    member _.Forward(token: int, position: int) : float32[] =
        cacheOwner <- -1L
        match engine.Forward(token, position, true) with
        | ValueSome logits -> Array.copy logits
        | ValueNone -> Array.empty

    /// Starts a multi-turn conversation that keeps its KV cache between turns.
    member this.CreateChat(?systemPrompt: string, ?enableThinking: bool) =
        match info.Protocol with
        | None ->
            let reason = match info.ProtocolError with Some e -> $": %s{e}" | None -> ""
            invalidOp $"Model '%s{info.Name}' has no usable chat template%s{reason}"
        | Some protocol -> new ChatSession(this, protocol, systemPrompt, defaultArg enableThinking false)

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
                // Device resources first, then the backends, the driver and finally the mappings
                // the host weights live in.
                try
                    try (engine :> IDisposable).Dispose()
                    finally
                        for b in backends do b.Dispose()
                        (devices :> IDisposable).Dispose()
                finally
                    for r in resources do r.Dispose()

/// A conversation. Every turn renders the whole conversation with the model's chat template and
/// feeds only the tokens after the longest prefix already in the KV cache, so the cache always
/// holds exactly what the template produces (a template that rewrites earlier turns, such as one
/// that drops old reasoning, costs a re-feed from the first changed token, never a wrong cache).
/// If another generation used the model in between, the whole conversation is fed again. The
/// template's clock (strftime_now) reads the time the session started, or the clock Load gives.
and [<Sealed>] ChatSession internal (model: Llama3Model, protocol: ModelProtocol, systemPrompt: string option, enableThinking: bool) =
    let owner = model.NewOwner()
    /// Tokens whose KV is in the cache, in position order.
    let history = List<int>()
    let messages = List<ChatMessage>()
    let mutable started = DateTime.Now
    /// The session file this conversation restored from or saved to, kept open so each save
    /// appends only what changed.
    let mutable session: KvSessionLog voption = ValueNone
    /// The last rendering Check made: the messages it rendered (by reference), the new message, the
    /// clock and the tokens. Send reuses it when nothing changed since.
    let mutable rendered: struct (ChatMessage[] * string * DateTime * int[]) voption = ValueNone

    /// The tokens of the conversation with <paramref name="message"/> as the next user turn.
    let render (message: string) =
        match rendered with
        | ValueSome(struct (held, m, clock, tokens))
            when m = message && clock = started && held.Length = messages.Count
                 && (let mutable same = true
                     for i in 0 .. held.Length - 1 do
                         if not (obj.ReferenceEquals(held.[i], messages.[i])) then same <- false
                     same) -> tokens
        | _ ->
            protocol.Encode(
                Seq.append messages [ ChatMessage.Create(User, message) ],
                { RenderOptions.Default with EnableThinking = Some enableThinking; Now = started }
            )

    /// The log of <paramref name="path"/> for <paramref name="fingerprint"/>: the one held when it
    /// is that file of that model, else a new one (the previous one closed); a segment size given
    /// applies to its next writes.
    let logFor (path: string) (fingerprint: Fingerprint) (segmentBytes: int64 voption) =
        let log =
            match session with
            | ValueSome log when log.Path = path && log.Fingerprint = fingerprint -> log
            | held ->
                held |> ValueOption.iter (fun log -> (log :> IDisposable).Dispose())
                let log = new KvSessionLog(path, fingerprint)
                session <- ValueSome log
                log
        segmentBytes |> ValueOption.iter (fun b -> log.SegmentBytes <- b)
        log

    let start () =
        messages.Clear()
        started <- DateTime.Now
        systemPrompt |> Option.iter (fun s -> messages.Add(ChatMessage.Create(System, s)))

    do start ()

    member _.History = history :> IReadOnlyList<int>
    member _.Position = history.Count
    /// The conversation so far (the system prompt, then user and assistant turns).
    member _.Messages = messages :> IReadOnlyList<ChatMessage>

    member _.Reset() =
        history.Clear()
        start ()

    /// The local time the conversation started: what the template's clock reports.
    member _.Started = started

    /// Whether the model's cache holds this conversation's tokens (no other generation used the
    /// model since its last turn; an empty conversation always does): SaveSession can save it.
    member _.HoldsCache = history.Count = 0 || model.CacheOwner = owner

    /// Replaces the conversation by <paramref name="conversation"/> (the system prompt included,
    /// when there is one) started at <paramref name="startedAt"/>, keeping the cache: the next Send
    /// renders it and feeds only what differs from the tokens the cache holds.
    member _.Load(conversation: ChatMessage seq, startedAt: DateTime) =
        let loaded = List<ChatMessage>(conversation)
        messages.Clear()
        messages.AddRange loaded
        started <- startedAt

    /// Brings the session file <paramref name="path"/> of the model whose content fingerprint is
    /// <paramref name="fingerprint"/> up to the cache this conversation holds (its tokens and their
    /// keys and values; KvSessionLog.Sync): what the file already holds of it is kept, the rest is
    /// appended and forced to the device. Returns the tokens the file holds and the positions
    /// written; raises InvalidOperationException when another generation used the model since this
    /// conversation's last turn (its cache is gone). <paramref name="segmentBytes"/> bounds a
    /// segment of the file (KvSessionLog).
    member _.SaveSession(path: string, fingerprint: Fingerprint, ?segmentBytes: int64) : KvSaved =
        if history.Count > 0 && model.CacheOwner <> owner then invalidOp "Another generation used the model since this conversation's last turn"
        (logFor path fingerprint (ValueOption.ofOption segmentBytes)).Sync(model.Engine, history)

    /// Restores a session file into the model's cache for this conversation: its intact segments
    /// (KvSessionLog.Restore); returns what it put back, or why it could not. A refusal changes
    /// nothing (neither this conversation's tokens nor the cache another conversation may hold).
    member _.RestoreSession(path: string, fingerprint: Fingerprint) : Result<KvRestored, KvSessionError> =
        let claim () =
            history.Clear()
            model.CacheOwner <- owner
        let log = logFor path fingerprint ValueNone
        match log.Restore(model.Engine, claim) with
        | Ok restored ->
            history.AddRange log.HeldTokens
            Ok restored
        | Error e -> Error e

    /// Raises what Send would raise before feeding anything for <paramref name="message"/> under
    /// <paramref name="settings"/> (ContextOverflowException when the rendered conversation with it
    /// does not fit the context, ArgumentOutOfRangeException for settings out of range), and
    /// changes nothing.
    /// The rendering is kept: a Send of the same message over the same messages and clock reuses it.
    member _.Check(message: string, ?settings: GenerationSettings) =
        let settings = defaultArg settings GenerationSettings.Default
        let tokens = render message
        rendered <- ValueSome(struct (messages.ToArray(), message, started, tokens))
        // What fits depends only on the whole rendering's length (the cached part counts too).
        Decoding.validate model.Engine 0 tokens.Length settings

    /// Feeds the new turn and generates the reply. The turn is transactional: if it stops before
    /// the whole prompt reached the model (cancellation, token limit) or throws, the conversation
    /// is left as before the call, so the message can simply be sent again.
    member _.Send(message: string, ?settings: GenerationSettings, ?onToken: GeneratedToken -> unit, ?cancellation: CancellationToken) =
        let settings = defaultArg settings GenerationSettings.Default
        let user = ChatMessage.Create(User, message)
        let tokens = render message
        rendered <- ValueNone
        if model.CacheOwner <> owner then history.Clear()
        // Keep the longest prefix the cache already holds; at least one token is fed so the last
        // one yields logits.
        let mutable common = 0
        let limit = min history.Count (tokens.Length - 1)
        while common < limit && history.[common] = tokens.[common] do
            common <- common + 1
        let removed = history.GetRange(common, history.Count - common).ToArray()
        let feed = tokens.[common..]
        // A rejected call (settings, context overflow) changes nothing.
        Decoding.validate model.Engine common feed.Length settings
        history.RemoveRange(common, removed.Length)
        model.CacheOwner <- owner
        // The history follows every token whose KV was written, so it stays exact when the run
        // stops midway; a run that wrote nothing leaves the old tail valid. After an exception the
        // KV past the history is unknown, and the history claims none of it.
        let outcome =
            Decoding.run model.Engine model.Info common feed settings (defaultArg onToken ignore) (defaultArg cancellation CancellationToken.None) history
        if outcome.Fed = 0 then history.AddRange removed
        if outcome.PromptComplete feed then
            messages.Add user
            let reply = outcome.Result
            messages.Add(
                { ChatMessage.Create(Assistant, reply.Text) with
                    Reasoning = (if reply.Thinking.Length > 0 then Some reply.Thinking else None)
                    ContentMarkup = reply.TextMarkup
                    ReasoningMarkup = reply.ThinkingMarkup }
            )
        // The turn's prompt is the whole rendered conversation; the run was given its uncached part.
        { outcome.Result with PromptTokens = tokens.Length }

    interface IDisposable with
        member _.Dispose() =
            session |> ValueOption.iter (fun log -> (log :> IDisposable).Dispose())
            session <- ValueNone
            history.Clear()
            messages.Clear()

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
                    try Some(d, devices.OpenGpu d)
                    with ex when options.UseCpuFallback ->
                        warnings.Add $"could not open %s{d.Name}: %s{ex.Message}"
                        None)
            let capacity = Scheduler.capacityFor options model.Config.ContextLength
            let estimate =
                MemoryManager.estimate Llama3.Backend.Cuda.GpuLayout.deviceBytes model capacity options.KvBlockSize options.StepTokens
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

    /// Plans and uploads an already loaded model (custom loaders, synthetic models in tests).
    /// Takes ownership of <c>loaded.Resources</c>: they are released with the model, or right
    /// away if this call fails.
    let fromLoaded (options: ModelOptions) (loaded: LoadedModel) : Llama3Model =
        let releaseMappings () = for r in loaded.Resources do r.Dispose()
        let model = loaded.Model
        let devices = new DeviceManager()
        let mutable owned: IComputeBackend list = []
        try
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
            let blocks = Numerics.divUp plan.Capacity options.KvBlockSize
            let kv = { Blocks = blocks; BlockSize = options.KvBlockSize; KeySummaries = false }
            let limits = { MaxRows = options.StepTokens; MaxTableEntries = blocks; MaxSamples = 1 }
            let engine = ExecutionEngine.Create(model, plan, cpu, gpus, kv, limits)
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
                  ThinkOpen = loaded.Protocol |> Option.bind (fun p -> p.Thinking) |> Option.map (fun d -> d.Open)
                  ThinkClose = loaded.Protocol |> Option.bind (fun p -> p.Thinking) |> Option.map (fun d -> d.Close) }
            new Llama3Model(info, engine, devices, cpu :: (gpus |> Array.choose id |> List.ofArray), loaded.Resources)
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
            let prepared = prepare options loaded.Model devices
            for b in prepared.Opened do b.Dispose()
            prepared.Plan
        finally
            for r in loaded.Resources do r.Dispose()

    /// GPUs visible to the runtime.
    let devices () : GpuDevice list =
        use dm = new DeviceManager()
        dm.Gpus
