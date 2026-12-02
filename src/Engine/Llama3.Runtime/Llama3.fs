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

    /// The tokens of the leading system messages of <paramref name="messages"/> followed by an
    /// empty user message, as the protocol renders them: the part of a rendering every
    /// conversation with these system messages shares (the prefix-cache blocks within it are
    /// shared by all of them). None without system messages, or when the template cannot render
    /// them alone.
    static member internal SharedPart(protocol: ModelProtocol, messages: IReadOnlyList<ChatMessage>, enableThinking: bool, now: DateTime) =
        let mutable count = 0
        while count < messages.Count && messages.[count].Role = System do count <- count + 1
        if count = 0 then ValueNone
        else
            let part = Seq.append (Seq.take count messages) [ ChatMessage.Create(User, "") ]
            try ValueSome(protocol.Encode(part, { RenderOptions.Default with AddGenerationPrompt = false; EnableThinking = Some enableThinking; Now = now }))
            with :? Jinja.TemplateException -> ValueNone

    /// The length of the common prefix of <paramref name="part"/> and <paramref name="tokens"/>.
    static member internal Shared(part: int[] voption, tokens: int[]) =
        match part with
        | ValueSome p ->
            let n = min p.Length tokens.Length
            let mutable i = 0
            while i < n && p.[i] = tokens.[i] do i <- i + 1
            i
        | ValueNone -> 0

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
            struct (tokens, Llama3Model.Shared(Llama3Model.SharedPart(protocol, messages, settings.EnableThinking, now), tokens))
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

/// A conversation, kept as a session of the model's engine (its parked sequence holds the keys and
/// values of the conversation's tokens between turns). Every turn renders the whole conversation
/// with the model's chat template and continues the session: the engine keeps the keys and values
/// of the longest prefix the session holds and feeds the rest, so the cache always holds exactly
/// what the template produces (a template that rewrites earlier turns, such as one that drops old
/// reasoning, costs a re-feed from the first changed token, never a wrong cache). Under pressure
/// the session may give blocks back to more urgent work; a later turn feeds again what it lost,
/// or, when the conversation has a session file that holds more, restores it from the file first.
/// The template's clock (strftime_now) reads the time the session started, or the clock Load gives.
and [<Sealed>] ChatSession internal (model: Llama3Model, protocol: ModelProtocol, systemPrompt: string option, enableThinking: bool) =
    let engine = model.Engine
    /// The engine session (unique in the process) and the namespace of its own blocks.
    let name = $"chat %d{SequenceEngine.NewSalt()}"
    let salt = SequenceEngine.NewSalt()
    /// The tokens the session held when the last turn ended (or the session file was restored).
    let history = List<int>()
    let messages = List<ChatMessage>()
    let mutable started = DateTime.Now
    /// The session file this conversation restored from or saved to, kept open so each save
    /// appends only what changed.
    let mutable session: KvSessionLog voption = ValueNone
    /// What the session held after the last restore from the file, and what the file held then: a
    /// session the pool could not give more is not restored again until either changes.
    let mutable restoredTo = struct (-1, -1)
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

    /// How many of <paramref name="tokens"/> are shared with other conversations of the same
    /// system messages.
    let sharedOf (tokens: int[]) = Llama3Model.Shared(Llama3Model.SharedPart(protocol, messages, enableThinking, started), tokens)

    let target () =
        { Session = name
          Salt = salt
          SharedOf = sharedOf
          Priority = CpuPriorityScope.Current }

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

    let restore (log: KvSessionLog) =
        match log.Restore(engine, target ()) with
        | Ok restored ->
            history.Clear()
            for i in 0 .. restored.Tokens - 1 do history.Add log.HeldTokens.[i]
            restoredTo <- struct (restored.Tokens, log.Tokens)
            Ok restored
        | Error e -> Error e

    /// The tokens the session holds, as the engine says (after a run that failed).
    let resync () =
        history.Clear()
        try history.AddRange(engine.SessionTokens name)
        with
        | :? ObjectDisposedException
        | :? InvalidOperationException -> ()

    let start () =
        messages.Clear()
        started <- DateTime.Now
        systemPrompt |> Option.iter (fun s -> messages.Add(ChatMessage.Create(System, s)))

    do start ()

    /// The tokens the session held when the last turn ended (or its session file was restored);
    /// the engine may have taken blocks back since.
    member _.History = history :> IReadOnlyList<int>
    member _.Position = history.Count
    /// The conversation so far (the system prompt, then user and assistant turns).
    member _.Messages = messages :> IReadOnlyList<ChatMessage>

    /// Starts again: the session's keys and values are dropped, and its file is forgotten (closed,
    /// left as it is).
    member _.Reset() =
        engine.ReleaseSession name
        session |> ValueOption.iter (fun log -> (log :> IDisposable).Dispose())
        session <- ValueNone
        restoredTo <- struct (-1, -1)
        history.Clear()
        start ()

    /// The local time the conversation started: what the template's clock reports.
    member _.Started = started

    /// Replaces the conversation by <paramref name="conversation"/> (the system prompt included,
    /// when there is one) started at <paramref name="startedAt"/>, keeping the session: the next
    /// Send renders it and feeds only what differs from the tokens the session holds.
    member _.Load(conversation: ChatMessage seq, startedAt: DateTime) =
        let loaded = List<ChatMessage>(conversation)
        messages.Clear()
        messages.AddRange loaded
        started <- startedAt

    /// Brings the session file <paramref name="path"/> of the model whose content fingerprint is
    /// <paramref name="fingerprint"/> up to the keys and values the session holds
    /// (KvSessionLog.Sync): what the file already holds of them is kept, the rest is appended and
    /// forced to the device. Returns the tokens the file holds and the positions written.
    /// <paramref name="segmentBytes"/> bounds a segment of the file (KvSessionLog).
    member _.SaveSession(path: string, fingerprint: Fingerprint, ?segmentBytes: int64) : KvSaved =
        (logFor path fingerprint (ValueOption.ofOption segmentBytes)).Sync(engine, name)

    /// Restores a session file into this conversation's session: its intact segments, as far as
    /// the KV pool makes room for them (KvSessionLog.Restore); returns what it put back, or why it
    /// could not. A refusal changes nothing.
    member _.RestoreSession(path: string, fingerprint: Fingerprint) : Result<KvRestored, KvSessionError> =
        restore (logFor path fingerprint ValueNone)

    /// Raises what Send would raise before feeding anything for <paramref name="message"/> under
    /// <paramref name="settings"/> (ContextOverflowException when the rendered conversation with it
    /// does not fit a sequence, ArgumentOutOfRangeException for settings out of range), and
    /// changes nothing.
    /// The rendering is kept: a Send of the same message over the same messages and clock reuses it.
    member _.Check(message: string, ?settings: GenerationSettings) =
        let settings = defaultArg settings GenerationSettings.Default
        let tokens = render message
        rendered <- ValueSome(struct (messages.ToArray(), message, started, tokens))
        Decoding.validate engine.Capacity tokens.Length settings

    /// Feeds the new turn and generates the reply. The turn is transactional: if it stops before
    /// the whole prompt reached the model (cancellation, token limit) or throws, the conversation
    /// is left as before the call, so the message can simply be sent again; the session keeps the
    /// keys and values it computed (none after a step that failed; a sequence the pool could not
    /// grow keeps what it holds).
    member _.Send(message: string, ?settings: GenerationSettings, ?onToken: GeneratedToken -> unit, ?cancellation: CancellationToken) =
        let settings = defaultArg settings GenerationSettings.Default
        let user = ChatMessage.Create(User, message)
        let tokens = render message
        rendered <- ValueNone
        // A rejected call (settings, context overflow) changes nothing.
        Decoding.validate engine.Capacity tokens.Length settings
        // Blocks the session gave back under pressure come back from its file when it holds more.
        match session with
        | ValueSome log when log.Tokens > engine.SessionLength name ->
            // Only a file that extends what the session holds (the session gave blocks back).
            let held = engine.SessionTokens name
            let file = log.HeldTokens
            let mutable extends = restoredTo <> struct (held.Length, log.Tokens)
            let mutable i = 0
            while extends && i < held.Length do
                if held.[i] <> file.[i] then extends <- false
                i <- i + 1
            if extends then
                // A file that cannot be read is skipped; one that fails while it is written leaves
                // the session as the restore left it (nothing: the turn feeds it again).
                try restore log |> ignore
                with
                | :? IOException
                | :? UnauthorizedAccessException -> resync ()
        | _ -> ()
        let job =
            { Tokens = tokens
              SharedTokens = sharedOf tokens
              Salt = salt
              Session = ValueSome name
              Settings = settings
              Priority = CpuPriorityScope.Current
              Hook = ValueNone
              Cancellation = defaultArg cancellation CancellationToken.None }
        let outcome =
            try Decoding.run engine model.Info job (defaultArg onToken ignore)
            with _ ->
                // The session holds what the engine kept of it (nothing when a step failed).
                resync ()
                reraise ()
        // A run stopped before it opened the session's sequence left the session as it was.
        if outcome.Opened then
            history.Clear()
            let held = min outcome.Computed tokens.Length
            history.AddRange(ArraySegment(tokens, 0, held))
            for i in 0 .. outcome.Computed - held - 1 do history.Add outcome.Published.[i]
        if outcome.PromptComplete then
            messages.Add user
            let reply = outcome.Result
            messages.Add(
                { ChatMessage.Create(Assistant, reply.Text) with
                    Reasoning = (if reply.Thinking.Length > 0 then Some reply.Thinking else None)
                    ContentMarkup = reply.TextMarkup
                    ReasoningMarkup = reply.ThinkingMarkup }
            )
        outcome.Result

    interface IDisposable with
        /// Drops the session's keys and values and closes its file.
        member _.Dispose() =
            session |> ValueOption.iter (fun log -> (log :> IDisposable).Dispose())
            session <- ValueNone
            (try engine.ReleaseSession name
             with
             | :? ObjectDisposedException
             | :? InvalidOperationException -> ())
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
                MemoryManager.estimate
                    Llama3.Backend.Cuda.GpuLayout.deviceBytes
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
    let private inklingPlan (options: ModelOptions) (model: HostModel) : ExecutionPlan =
        if options.KvBlockSize <= 0 || options.KvBlockSize &&& (options.KvBlockSize - 1) <> 0 then
            raise (ArgumentOutOfRangeException("KvBlockSize", options.KvBlockSize, "must be a positive power of two"))
        if options.StepTokens <= 0 then raise (ArgumentOutOfRangeException("StepTokens", options.StepTokens, "must be positive"))
        let capacity = Scheduler.capacityFor options model.Config.ContextLength
        let notes =
            match options.ExecutionMode with
            | CpuOnly -> []
            | _ -> [ "Inkling 2 runs on the CPU (its decoder has no GPU kernels)" ]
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

    /// Recurrent state slots: StateSlots, else one per block of the pool (a slot holds about the
    /// keys and values of a block); allocated when first written.
    let private stateSlotsFor (options: ModelOptions) (plan: ExecutionPlan) =
        match options.StateSlots with
        | Some s when s > 0 -> s
        | Some s -> raise (ArgumentOutOfRangeException("StateSlots", s, "must be positive"))
        | None -> max 2 (plan.PoolTokens / options.KvBlockSize)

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
                    let plan = inklingPlan options model
                    let cpu = devices.OpenCpu options
                    owned <- (cpu :> IComputeBackend) :: owned
                    let kv = { Blocks = plan.PoolTokens / options.KvBlockSize; BlockSize = options.KvBlockSize; KeySummaries = false }
                    let execution = ExecutionEngine.CreateInkling(model, plan, cpu, kv, Scheduler.stepLimits options plan.Capacity, stateSlotsFor options plan)
                    struct (plan, Array.empty<IComputeBackend option>, cpu :> IComputeBackend, execution)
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
                struct (plan, gpus, cpu, ExecutionEngine.Create(model, plan, cpu, gpus, kv, Scheduler.stepLimits options plan.Capacity))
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
            if loaded.Model.Inkling.IsSome then inklingPlan options loaded.Model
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
