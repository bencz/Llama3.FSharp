namespace Llama3.Runtime

open System
open System.Collections.Generic
open System.Diagnostics
open System.Threading
open Llama3
open Llama3.Backend.Cpu
open Llama3.Core
open Llama3.Kv

/// What the hook between two tokens decides about a token a sequence just sampled.
[<Struct>]
type TokenAction =
    /// The token is fed and the next one sampled.
    | Proceed
    /// The token is fed, then these tokens (Provenance.Injected), before the next one is sampled.
    | Inject of tokens: int[]
    /// The sequence stops after the token (it is kept, not fed): StopReason.Halted.
    | Halt

/// The hook between two tokens: called on the engine's thread after a sequence samples a token
/// that is not a stop token, before anything else happens to that sequence. A hook that proceeds
/// costs the engine nothing beyond the call; it must return quickly, must not block and must not
/// call the engine.
type ITokenHook =
    /// <paramref name="tokens"/> are the sequence's tokens before <paramref name="sampled"/> (a view
    /// valid during the call).
    abstract After: tokens: ReadOnlySpan<int> * sampled: int -> TokenAction

/// The KV pool cannot hold a sequence: the blocks it needs are held by sessions or sequences that
/// do not give way to its priority.
type KvPoolExhaustedException(message: string) =
    inherit InvalidOperationException(message)

/// A sequence to generate from, as the engine takes it.
type GenerationJob =
    { /// The tokens to continue (at least one, each in the vocabulary, fewer than the context).
      Tokens: int[]
      /// Blocks wholly within the first SharedTokens tokens (a system prompt) are shared with every
      /// sequence that holds the same tokens; the later ones only within Salt.
      SharedTokens: int
      /// The prefix-cache namespace of the sequence's own blocks (SequenceEngine.NewSalt).
      Salt: uint64
      /// The session the sequence continues (the keys and values of the longest common prefix of
      /// its parked tokens and Tokens are kept) and is parked under at the end; ValueNone: a new
      /// sequence, released at the end. A name is not empty and does not start with U+0001.
      Session: string voption
      Settings: GenerationSettings
      /// The work's urgency: a live turn (Interactive) goes before background work.
      Priority: CpuPriority
      /// The hook between two tokens (ValueNone: none).
      Hook: ITokenHook voption
      Cancellation: CancellationToken }

/// What a run did.
type RunOutcome =
    { StopReason: StopReason
      /// Tokens of the request whose keys and values the sequence held when it started (a session's
      /// tokens, or another sequence's identical prefix).
      Cached: int
      /// Rows of request tokens the run fed (fed again after a preemption: counted again).
      Fed: int
      /// Whether every request token reached the model (sampling started).
      PromptComplete: bool
      /// Tokens sampled (a stop token included).
      Sampled: int
      /// From admission to the first logits.
      PromptTime: TimeSpan
      /// From the first sampled token to the end.
      GenerationTime: TimeSpan
      /// Whether the run opened its sequence (a run stopped before that leaves its session as it
      /// was).
      Opened: bool
      /// Tokens whose keys and values the sequence held at the end (parked under its session, or
      /// released).
      Computed: int }

/// How a run reads the model.
type internal RunMode =
    /// Samples after its last token and goes on.
    | Generating
    /// The logits of every token, then ends.
    | Scoring
    /// The final normalized hidden states, pooled, then ends.
    | Embedding of Pooling

/// Work run on the engine's thread between two steps.
[<Sealed; AllowNullLiteral>]
type internal EngineCall(action: unit -> unit) =
    inherit EngineWork()
    let finished = new ManualResetEventSlim(false)
    let mutable error: exn = null

    member _.Run() =
        try action () with e -> error <- e
        finished.Set()

    member _.Fail(e: exn) =
        error <- e
        finished.Set()

    /// Waits for the call and raises what it raised.
    member _.Wait() =
        finished.Wait()
        finished.Dispose()
        if not (isNull error) then Runtime.ExceptionServices.ExceptionDispatchInfo.Throw error

/// One sequence admitted to a <see cref="SequenceEngine"/>: the client reads what the engine
/// publishes (its tokens as they are sampled or injected, how far the request was fed, the
/// outcome) from any thread; everything else belongs to the engine's thread.
[<Sealed; AllowNullLiteral>]
type SequenceRun internal (mode: RunMode, request: int[], shared: int, salt: uint64, session: string voption, settings: GenerationSettings,
                           priority: CpuPriority, hook: ITokenHook voption, cancellation: CancellationToken, capacity: int) =
    inherit EngineWork()
    // ---- published by the engine's thread ----
    let mutable stream = Array.zeroCreate<int> 16
    let mutable published = 0
    let mutable reached = 0
    let mutable completed = 0
    let mutable outcome = Unchecked.defaultof<RunOutcome>
    let mutable error: exn = null
    let mutable abandoned = 0
    /// No spinning: a waiting client must not take a core from the step's kernels.
    let signal = new ManualResetEventSlim(false, 0)
    // ---- the engine's thread only ----
    let all = List<int>(request)
    let origins =
        let o = List<Provenance>(request.Length)
        for i in 0 .. request.Length - 1 do o.Add(if i < shared then Provenance.System else Provenance.Prompt)
        o
    let sampler = match mode with Generating -> Sampler(settings.Sampling) | _ -> Unchecked.defaultof<Sampler>
    let limit =
        match mode, settings.MaxTotalTokens with
        | Generating, Some m -> min m capacity
        | _ -> capacity

    member internal _.Mode = mode
    /// Samples after its last token (RunMode.Generating).
    member val internal Generates = (match mode with Generating -> true | _ -> false)
    /// Pools hidden states (RunMode.Embedding): its steps give hidden states instead of logits.
    member val internal Pools = (match mode with Embedding _ -> true | _ -> false)
    member internal _.Request = request
    member internal _.Shared = shared
    member internal _.Salt = salt
    member internal _.Session = session
    member internal _.Settings = settings
    member internal _.Level = int priority
    member internal _.Hook = hook
    member internal _.Cancellation = cancellation
    member internal _.Limit = limit
    member internal _.Sampler = sampler
    /// Every token of the sequence: the request, then what was sampled and injected.
    member internal _.All = all
    member internal _.Origins = origins
    member val internal Sequence: Sequence voption = ValueNone with get, set
    /// The session the run is parked under while it is preempted.
    member val internal Parked: string voption = ValueNone with get, set
    member val internal Order = 0L with get, set
    member val internal Cached = -1 with get, set
    member val internal Fed = 0 with get, set
    member val internal Sampled = 0 with get, set
    member val internal Stop: StopReason voption = ValueNone with get, set
    member val internal Started = 0L with get, set
    member val internal FirstSample = 0L with get, set
    /// In the step being composed.
    member val internal Included = false with get, set
    /// The composition that preempted it (it is not opened again in that composition).
    member val internal PreemptedAt = -1L with get, set
    /// Positions already pooled (rows fed again after a preemption are not pooled twice).
    member val internal PooledUpTo = 0 with get, set
    member val internal Pooled: float[] = null with get, set
    member val internal Scores: float32[][] = null with get, set
    member val internal Vector: float32[] = null with get, set

    /// Publishes a token of the sequence's output (engine's thread).
    member internal _.Publish(token: int) =
        if published = stream.Length then
            let grown = Array.zeroCreate<int> (stream.Length * 2)
            Array.blit stream 0 grown 0 published
            Volatile.Write(&stream, grown)
        stream.[published] <- token
        Volatile.Write(&published, published + 1)

    /// Publishes that the request was fed up to <paramref name="tokens"/> (engine's thread).
    member internal _.Reach(tokens: int) = if tokens > reached then Volatile.Write(&reached, tokens)

    /// Wakes the client (engine's thread).
    member internal _.Notify() = signal.Set()

    /// Ends the run: with its outcome, or with <paramref name="failure"/> (non-null). Only the first
    /// call counts.
    member internal _.Complete(result: RunOutcome, failure: exn) =
        if Interlocked.CompareExchange(&completed, 2, 0) = 0 then
            outcome <- result
            error <- failure
            Volatile.Write(&completed, 1)
            signal.Set()

    /// Whether the client gave the run up (Abandon).
    member internal _.Abandoned = Volatile.Read(&abandoned) = 1

    /// Gives the run up: the engine stops it (Cancelled) before its next step.
    member _.Abandon() = Volatile.Write(&abandoned, 1)

    /// Tokens published so far (sampled and injected, in order).
    member _.Published = Volatile.Read(&published)
    /// The <paramref name="index"/>-th published token.
    member _.Token(index: int) =
        if index < 0 || index >= Volatile.Read(&published) then raise (ArgumentOutOfRangeException(nameof index))
        Volatile.Read(&stream).[index]
    /// Request tokens fed so far (the most the run reached).
    member _.Reached = Volatile.Read(&reached)
    member _.IsCompleted = Volatile.Read(&completed) = 1

    /// Blocks until more than <paramref name="tokens"/> tokens are published, more than
    /// <paramref name="fed"/> request tokens were fed, or the run completed.
    member this.WaitBeyond(tokens: int, fed: int) =
        let progressed () = this.IsCompleted || this.Published > tokens || this.Reached > fed
        while not (progressed ()) do
            signal.Reset()
            if not (progressed ()) then signal.Wait()

    /// The outcome of a completed run; raises what failed it.
    member this.Outcome =
        if not this.IsCompleted then invalidOp "The run has not completed"
        if not (isNull error) then Runtime.ExceptionServices.ExceptionDispatchInfo.Throw error
        outcome

/// The host of a model's sequences: it owns an execution engine and the bookkeeping of its paged
/// KV pool (Llama3.Kv), and runs every sequence on one thread of its own, in steps that batch them.
///
/// - **Admission:** work enters through a lock-free queue (EngineWork): a client never waits for
///   the engine or another client to admit.
/// - **Continuous batching:** each step carries, priority level by level (CpuPriority, the most
///   urgent first) and in admission order within a level, first the sequences with one token to
///   feed (decoding) and then chunks of the others (prefill), up to the step's rows; a sequence
///   whose last token is in the step is sampled. Steps that pool hidden states (embeddings) and
///   steps that return logits are not mixed: the most urgent level with work decides, and when it
///   holds both kinds they take turns. Each step's CPU kernels run at the priority of its most
///   urgent sequence. The execution engine's steps must allow sampling every row (MaxSamples at
///   least MaxRows).
/// - **The pool:** a sequence reuses registered blocks of its prefix and continues its session's
///   parked sequence; under pressure, parked sessions no more urgent than the requester give blocks
///   (Llama3.Kv). A sequence that still lacks blocks preempts running sequences less urgent than it
///   (they are parked, then continue from what is left of them); when nothing runs and equals hold
///   the blocks, the most recently admitted give way to the oldest of the most urgent; a sequence
///   that nothing can make room for fails with KvPoolExhaustedException. While a session restore
///   holds blocks, nothing gives way and nothing fails: the engine sleeps until its next call.
/// - **Recurrent state:** on a decoder with state slots every open sequence holds one and the
///   checkpoints of the geometric retention, which the decoder writes during the step that computes
///   their boundary (planned per chunk after its reservation). A sequence short of a slot preempts a
///   less urgent one, else waits while other sequences hold slots, else fails with
///   KvPoolExhaustedException.
/// - **The hook between two tokens** (ITokenHook) runs on this thread after each sampled token.
///
/// A step that fails fails the runs in it (their sequences are released, sessions included); a
/// run that fails alone (its sampling, its hook) keeps its session's computed keys and values; the
/// other runs go on. A failure of the engine itself fails every run, and every later call raises.
/// Clients read a run's tokens as they are published (SequenceRun).
[<Sealed>]
type SequenceEngine(execution: ExecutionEngine, stopMask: uint64[]) =
    let plan = execution.Plan
    let decoder = execution.Decoder
    let config = decoder.Config
    let limits = decoder.Limits
    let bs = decoder.BlockSize
    /// Recurrent state (Inkling 2's convolution histories): each sequence holds a slot, and its
    /// checkpoints are written by the decoder during the steps that compute their boundaries.
    let recurrent = decoder.StateSlots > 0
    do
        if limits.MaxSamples < limits.MaxRows then
            invalidArg (nameof execution) $"The engine samples up to every row of a step: MaxSamples (%d{limits.MaxSamples}) must be at least MaxRows (%d{limits.MaxRows})"
    let capacity = min plan.Capacity (min (decoder.Blocks * bs) (limits.MaxTableEntries * bs))
    let manager =
        KvManager
            { BlockSize = bs
              Blocks = decoder.Blocks
              SessionBudgetBlocks = decoder.Blocks
              StateSlots = decoder.StateSlots
              // The geometric retention keeps at most log2 of a context's blocks + 1.
              CheckpointsPerSequence = (if recurrent then Numerics.BitOperations.Log2(uint (max 1 (capacity / bs))) + 2 else 0) }
    /// Each pool once, with the backend that holds it.
    let pools =
        execution.KvLayers
        |> Array.map (fun (struct (backend, pool, _)) -> struct (backend, pool))
        |> Array.fold (fun (seen: struct (IComputeBackend * IKvPool) list) (struct (backend, pool)) ->
            if seen |> List.exists (fun (struct (_, p)) -> obj.ReferenceEquals(p, pool)) then seen else struct (backend, pool) :: seen) []
        |> List.rev
        |> Array.ofList
    let queue = AdmissionQueue()
    /// One level per CpuPriority value (0 the most urgent).
    let levels = (Enum.GetValues<CpuPriority>() |> Array.map int |> Array.max) + 1
    let running = Array.init levels (fun _ -> List<SequenceRun>())
    /// Runs holding a sequence (and, on a recurrent decoder, a state slot), per level.
    let openAt = Array.zeroCreate<int> levels
    let cells = Array.init levels (fun l -> PriorityCell(enum<CpuPriority> l))
    let step = StepBatch(limits)
    let entryRun = Array.zeroCreate<SequenceRun> limits.MaxRows
    let entryStart = Array.zeroCreate<int> limits.MaxRows
    let entryRows = Array.zeroCreate<int> limits.MaxRows
    let entryRow = Array.zeroCreate<int> limits.MaxRows
    let entrySample = Array.zeroCreate<int> limits.MaxRows
    let mutable copySources = Array.zeroCreate<int> 16
    let mutable copyDestinations = Array.zeroCreate<int> 16
    let mutable stateSources = Array.zeroCreate<int> 16
    let mutable stateDestinations = Array.zeroCreate<int> 16
    let one = Array.zeroCreate<int> 1
    let oneOrigin = Array.zeroCreate<Provenance> 1
    let wake = new ManualResetEventSlim(false)
    let mutable sleeping = 0
    let mutable stopping = false
    let mutable closed = false
    let mutable faulted: exn = null
    let mutable admitted = 0L
    let mutable composition = 0L
    let mutable preemptions = 0L
    /// Where the search for runs that give way stands in the composition (it only moves back).
    let mutable victimLevel = 0
    let mutable victimIndex = 0
    /// The kind of the last step (true: hidden states).
    let mutable lastHidden = false
    /// Sequences a session restore holds while it writes them (KvSessionLog): their blocks come
    /// back when it finishes.
    let mutable restoring = 0
    let shutdown = obj ()
    let mutable thread: Thread = null

    static let mutable salts = 0L

    let isStop (token: int) =
        uint32 token < uint32 (stopMask.Length <<< 6) && ((stopMask.[token >>> 6] >>> (token &&& 63)) &&& 1UL) <> 0UL

    let blocksFor (tokens: int) = (tokens + bs - 1) / bs

    let elapsed (since: int64) = if since = 0L then TimeSpan.Zero else Stopwatch.GetElapsedTime since

    /// Ends a run (engine's thread): its sequence is parked under its session, or released (always
    /// released when it failed); a run parked under a session of its own while preempted gives it up.
    let finish (run: SequenceRun) (failure: exn) (keep: bool) =
        let mutable computed = 0
        match run.Sequence with
        | ValueSome s ->
            computed <- s.Computed
            match run.Session with
            // Kept unless a step failed: its keys and values are the ones computed.
            | ValueSome name when keep -> manager.Park(s, name)
            | _ -> manager.Release s
            run.Sequence <- ValueNone
            openAt.[run.Level] <- openAt.[run.Level] - 1
        | ValueNone ->
            match run.Parked, run.Session with
            | ValueSome name, ValueNone -> manager.ReleaseSession name
            | ValueSome name, ValueSome _ ->
                match manager.TryGetSession name with
                | ValueSome s -> computed <- s.Computed
                | ValueNone -> ()
            | ValueNone, _ -> ()
        run.Parked <- ValueNone
        let promptComplete = run.FirstSample <> 0L
        run.Complete(
            { StopReason = (match run.Stop with ValueSome r -> r | ValueNone -> Cancelled)
              Cached = max 0 run.Cached
              Fed = run.Fed
              PromptComplete = promptComplete
              Sampled = run.Sampled
              PromptTime = (if promptComplete then Stopwatch.GetElapsedTime(run.Started, run.FirstSample) else elapsed run.Started)
              GenerationTime = elapsed run.FirstSample
              Opened = run.Cached >= 0
              Computed = computed },
            failure)

    let stop (run: SequenceRun) (reason: StopReason) = if run.Stop.IsNone then run.Stop <- ValueSome reason

    /// Parks an open run under its session (or one of its own) to give its blocks way; it continues
    /// from what is left of them when it is opened again.
    let preempt (run: SequenceRun) =
        match run.Sequence with
        | ValueSome s ->
            let name = match run.Session with ValueSome n -> n | ValueNone -> $"\u0001run %d{run.Order}"
            manager.Park(s, name)
            run.Sequence <- ValueNone
            openAt.[run.Level] <- openAt.[run.Level] - 1
            run.Parked <- ValueSome name
            run.PreemptedAt <- composition
            Interlocked.Increment(&preemptions) |> ignore
        | ValueNone -> ()

    /// An open run, not in the step being composed, less urgent than <paramref name="level"/>:
    /// the least urgent, the most recently admitted there (null: none). Scans only the levels that
    /// hold open runs, and only when a recurrent model runs out of state slots.
    let stateVictim (level: int) =
        let mutable found = null
        let mutable l = levels - 1
        while isNull found && l > level do
          if openAt.[l] > 0 then
            let list = running.[l]
            let mutable i = list.Count - 1
            while isNull found && i >= 0 do
                let r = list.[i]
                if r.Sequence.IsSome && not r.Included && r.Stop.IsNone then found <- r
                i <- i - 1
          l <- l - 1
        found


    /// Opens the run's sequence when it has none (first admission, or after a preemption): the
    /// session it continues, or the session it was parked under, is resumed. A recurrent model
    /// short of state slots preempts less urgent runs (their parked sessions then give their slots)
    /// and otherwise leaves the run waiting while other runs hold slots; with none held anywhere
    /// the run fails.
    let ensureOpen (run: SequenceRun) =
        match run.Sequence with
        | ValueSome _ -> true
        | ValueNone ->
            let resume = match run.Parked with ValueSome name -> ValueSome name | ValueNone -> run.Session
            // Whether a slot can be had is answered before the request is built: a waiting run
            // costs a few comparisons per composition, whatever the conversation's length.
            let resumes = match resume with ValueSome name -> manager.TryGetSession(name).IsSome | ValueNone -> false
            let mutable available = not recurrent || resumes || manager.CanAllocateState run.Level
            if not available then
                let v = stateVictim run.Level
                if not (isNull v) then
                    preempt v
                    available <- manager.CanAllocateState run.Level
            let opened =
                if not available then ValueNone
                else
                    manager.Open
                        { Tokens = run.All.ToArray()
                          Provenance = run.Origins.ToArray()
                          Salt = run.Salt
                          SaltOffset = run.Shared
                          ExtraKey = 0UL
                          Session = resume
                          Priority = run.Level }
            match opened with
            | ValueSome s ->
                run.Sequence <- ValueSome s
                openAt.[run.Level] <- openAt.[run.Level] + 1
                run.Parked <- ValueNone
                if run.Cached < 0 then run.Cached <- min s.Computed run.Request.Length
                true
            | ValueNone when Array.sum openAt > 0 -> false
            | ValueNone ->
                finish run (KvPoolExhaustedException "The KV pool has no state slot for the sequence, and no sequence holds one") true
                false

    let holdsBlocks (run: SequenceRun) =
        match run.Sequence with
        | ValueSome s -> s.BlockCount > 0
        | ValueNone -> false

    /// The open run, not in the step being composed, that gives way first: the least urgent level
    /// above <paramref name="level"/> (at or above it when <paramref name="equals"/>), the most
    /// recently admitted there; <paramref name="except"/> never. The search goes on from where the
    /// last one in this composition stopped, so a composition scans every run once at most.
    let victim (level: int) (equals: bool) (except: SequenceRun) =
        let mutable found = null
        while isNull found && victimLevel >= 0 && (victimLevel > level || (equals && victimLevel = level)) do
            let list = running.[victimLevel]
            if victimIndex >= list.Count then victimIndex <- list.Count - 1
            if victimIndex < 0 then
                victimLevel <- victimLevel - 1
                if victimLevel >= 0 then victimIndex <- running.[victimLevel].Count - 1
            else
                let r = list.[victimIndex]
                if not (obj.ReferenceEquals(r, except)) && not r.Included && r.Stop.IsNone && holdsBlocks r then found <- r
                victimIndex <- victimIndex - 1
        found

    /// Reserves up to <paramref name="wanted"/> rows of <paramref name="run"/>: all of them, or the
    /// rows to the end of its current block, preempting less urgent runs while that fails. Returns
    /// the rows reserved (0: none).
    let reserve (run: SequenceRun) (s: Sequence) (wanted: int) =
        let toBoundary = min wanted (bs - (s.Computed &&& (bs - 1)))
        let attempt () =
            if manager.Reserve(s, wanted) then wanted
            elif toBoundary < wanted && manager.Reserve(s, toBoundary) then toBoundary
            else 0
        let mutable got = attempt ()
        let mutable go = got = 0
        while go do
            let v = victim run.Level false run
            if isNull v then go <- false
            else
                preempt v
                got <- attempt ()
                go <- got = 0
        got

    /// Adds <paramref name="n"/> rows of <paramref name="run"/> from its Computed to the step.
    let place (run: SequenceRun) (s: Sequence) (n: int) (rows: int) (tableUsed: int) (samples: int) (entries: int) =
        let first = s.Computed
        let table = blocksFor (first + n)
        let tokens = s.Tokens
        for r in 0 .. n - 1 do
            let row = rows + r
            let position = first + r
            step.Tokens.[row] <- tokens.[position]
            step.Positions.[row] <- position
            step.Slots.[row] <- s.SlotOf position
            step.TableOffsets.[row] <- tableUsed
            step.Lengths.[row] <- position + 1
            step.States.[row] <- s.StateSlot
        s.Blocks.Slice(0, table).CopyTo(Span(step.Tables, tableUsed, table))
        if recurrent then
            // The checkpoints the decoder writes while these rows run (rows of the step).
            let k = step.CheckpointCount
            let room = limits.MaxRows - k
            let planned = manager.PlanCheckpoints(s, n, Span(step.CheckpointRows, k, room), Span(step.CheckpointSlots, k, room))
            for i in k .. k + planned - 1 do step.CheckpointRows.[i] <- step.CheckpointRows.[i] + rows
            step.CheckpointCount <- k + planned
        entryRun.[entries] <- run
        entryStart.[entries] <- first
        entryRows.[entries] <- n
        entryRow.[entries] <- rows
        let mutable sampled = 0
        match run.Mode with
        | Generating when first + n = s.Length ->
            step.SampleRows.[samples] <- rows + n - 1
            entrySample.[entries] <- samples
            sampled <- 1
        | Scoring ->
            for r in 0 .. n - 1 do step.SampleRows.[samples + r] <- rows + r
            entrySample.[entries] <- samples
            sampled <- n
        | _ -> entrySample.[entries] <- -1
        run.Included <- true
        struct (table, sampled)

    /// Composes the next step. Returns the entries, and the run that could not get blocks first
    /// (null: none).
    let compose () =
        composition <- composition + 1L
        victimLevel <- levels - 1
        victimIndex <- running.[levels - 1].Count - 1
        step.CheckpointCount <- 0
        let mutable entries = 0
        let mutable rows = 0
        let mutable tableUsed = 0
        let mutable samples = 0
        let mutable urgent = levels
        let mutable blocked: SequenceRun = null
        // When the most urgent level with work holds both kinds, they take turns: decoding runs
        // come first in a step, so embeddings would otherwise wait while any generation decodes.
        let mutable hidden = ValueNone
        let mutable level = 0
        let mutable searching = true
        while searching && level < levels do
            let mutable pools = false
            let mutable logits = false
            for run in running.[level] do
                if run.Stop.IsNone then
                    if run.Pools then pools <- true else logits <- true
            if pools || logits then
                searching <- false
                if pools && logits then hidden <- ValueSome(not lastHidden)
            level <- level + 1
        let preset = hidden.IsSome
        // When the kind whose turn it is cannot run, the composition starts again with no turn.
        let mutable attempt = 0
        while attempt < 2 do
            for level in 0 .. levels - 1 do
                let list = running.[level]
                for pass in 0 .. 1 do
                    for i in 0 .. list.Count - 1 do
                        let run = list.[i]
                        // A cancelled run stops whether or not the step has room for it.
                        if run.Stop.IsNone && not run.Included && (run.Cancellation.IsCancellationRequested || run.Abandoned) then
                            stop run Cancelled
                        if rows < limits.MaxRows && run.Stop.IsNone && not run.IsCompleted && not run.Included && run.PreemptedAt <> composition
                           && (match hidden with ValueSome h -> h = run.Pools | ValueNone -> true) then
                            if ensureOpen run then
                                let s = run.Sequence.Value
                                let pending = s.Length - s.Computed
                                if (pass = 0) = (pending = 1) then
                                    if run.Generates && s.Computed >= run.Limit - 1 then
                                        stop run (if run.Limit < capacity then TokenLimit else ContextFull)
                                    else
                                        let room = if run.Generates then run.Limit - 1 - s.Computed else pending
                                        let wanted = min (min pending room) (limits.MaxRows - rows)
                                        if tableUsed + blocksFor (s.Computed + wanted) <= limits.MaxTableEntries then
                                            let n = reserve run s wanted
                                            if n = 0 then
                                                // The most urgent, then the oldest, keeps its blocks.
                                                if isNull blocked || (run.Level = blocked.Level && run.Order < blocked.Order) then blocked <- run
                                            else
                                                let struct (table, sampled) = place run s n rows tableUsed samples entries
                                                rows <- rows + n
                                                tableUsed <- tableUsed + table
                                                samples <- samples + sampled
                                                entries <- entries + 1
                                                urgent <- min urgent level
                                                hidden <- ValueSome run.Pools
            if entries = 0 && preset && attempt = 0 then
                hidden <- ValueNone
                attempt <- 1
            else attempt <- 2
        step.Rows <- rows
        step.TableLength <- tableUsed
        step.SampleCount <- samples
        step.Hidden <- (match hidden with ValueSome h -> h | ValueNone -> false)
        if entries > 0 then lastHidden <- step.Hidden
        struct (entries, urgent, blocked)

    /// The device copies the bookkeeping listed (copy-on-write), on every pool.
    let replayCopies () =
        let copies = manager.TakeBlockCopies()
        if copies.Length > 0 then
            if copySources.Length < copies.Length then
                copySources <- Array.zeroCreate copies.Length
                copyDestinations <- Array.zeroCreate copies.Length
            for i in 0 .. copies.Length - 1 do
                copySources.[i] <- copies.[i].Source
                copyDestinations.[i] <- copies.[i].Destination
            for struct (backend, pool) in pools do backend.CopyBlocks(pool, copySources, copyDestinations, copies.Length)
        if recurrent && manager.StateCopyCount > 0 then
            let needed = manager.StateCopyCount
            if stateSources.Length < needed then
                stateSources <- Array.zeroCreate (max needed (2 * stateSources.Length))
                stateDestinations <- Array.zeroCreate stateSources.Length
            let n = manager.DrainStateCopies(stateSources, stateDestinations)
            decoder.CopyStates(stateSources, stateDestinations, n)

    let append (s: Sequence) (run: SequenceRun) (token: int) (origin: Provenance) =
        one.[0] <- token
        oneOrigin.[0] <- origin
        manager.Append(s, ReadOnlySpan one, ReadOnlySpan oneOrigin)
        run.All.Add token
        run.Origins.Add origin
        run.Publish token

    /// Samples the next token of a run from <paramref name="logits"/> and applies the hook.
    let sampleNext (run: SequenceRun) (s: Sequence) (logits: float32[]) =
        let next = run.Sampler.Sample(logits, run.All)
        run.Sampled <- run.Sampled + 1
        if run.FirstSample = 0L then run.FirstSample <- Stopwatch.GetTimestamp()
        if isStop next then stop run EndOfTurn
        else
            let action =
                match run.Hook with
                | ValueSome h -> h.After(s.Tokens, next)
                | ValueNone -> Proceed
            append s run next Provenance.Sampled
            match action with
            | Inject tokens ->
                // All or nothing: one token outside the vocabulary fails the run before any of
                // them is appended (and published).
                for t in tokens do
                    if uint t >= uint config.VocabSize then
                        raise (ArgumentOutOfRangeException("tokens", t, $"An injected token is outside the vocabulary (%d{config.VocabSize})"))
                for t in tokens do append s run t Provenance.Injected
            | _ -> ()
            match action with
            | Halt -> stop run Halted
            | _ -> if run.Sampled >= run.Settings.MaxNewTokens then stop run TokenLimit

    /// What the step gave each run: commits, pooling, scores and samples.
    let absorb (entries: int) =
        for e in 0 .. entries - 1 do
            let run = entryRun.[e]
            let s = run.Sequence.Value
            let first = entryStart.[e]
            let n = entryRows.[e]
            try
                manager.Commit(s, n)
                let request = run.Request.Length
                run.Fed <- run.Fed + max 0 (min (first + n) request - first)
                run.Reach(min (first + n) request)
                match run.Mode with
                | Embedding pooling ->
                    let dim = config.Dim
                    if isNull run.Pooled then run.Pooled <- Array.zeroCreate dim
                    for r in 0 .. n - 1 do
                        let position = first + r
                        if position >= run.PooledUpTo && (pooling = MeanPooling || position = s.Length - 1) then
                            let h = decoder.Hidden(entryRow.[e] + r)
                            if pooling = MeanPooling then
                                for d in 0 .. dim - 1 do run.Pooled.[d] <- run.Pooled.[d] + float h.[d]
                            else
                                for d in 0 .. dim - 1 do run.Pooled.[d] <- float h.[d]
                    run.PooledUpTo <- max run.PooledUpTo (first + n)
                    if first + n = s.Length then
                        if pooling = MeanPooling then
                            for d in 0 .. dim - 1 do run.Pooled.[d] <- run.Pooled.[d] / float s.Length
                        let mutable norm = 0.0
                        for d in 0 .. dim - 1 do norm <- norm + run.Pooled.[d] * run.Pooled.[d]
                        let scale = if norm > 0.0 then 1.0 / sqrt norm else 0.0
                        run.Vector <- Array.init dim (fun d -> float32 (run.Pooled.[d] * scale))
                        stop run EndOfTurn
                | Scoring ->
                    if isNull run.Scores then run.Scores <- Array.zeroCreate s.Length
                    for r in 0 .. n - 1 do run.Scores.[first + r] <- Array.copy (decoder.Logits(entrySample.[e] + r))
                    if first + n = s.Length then
                        run.FirstSample <- Stopwatch.GetTimestamp()
                        stop run EndOfTurn
                | Generating ->
                    if entrySample.[e] >= 0 then sampleNext run s (decoder.Logits entrySample.[e])
            with ex ->
                run.Included <- false
                finish run ex true
            run.Included <- false
            run.Notify()

    /// Removes completed runs and finishes stopped ones; returns how many it finished.
    let sweep () =
        let mutable finished = 0
        for list in running do
            let mutable write = 0
            for read in 0 .. list.Count - 1 do
                let run = list.[read]
                if run.Stop.IsSome && not run.IsCompleted then
                    finish run null true
                    finished <- finished + 1
                if not run.IsCompleted then
                    list.[write] <- run
                    write <- write + 1
            list.RemoveRange(write, list.Count - write)
        finished

    let admit (work: EngineWork) =
        match work with
        | :? SequenceRun as run ->
            admitted <- admitted + 1L
            run.Order <- admitted
            run.Started <- Stopwatch.GetTimestamp()
            running.[run.Level].Add run
        | :? EngineCall as call -> call.Run()
        | _ -> ()

    let drain () =
        let mutable work = queue.TryTake()
        while not (isNull work) do
            admit work
            work <- queue.TryTake()

    let anyRunning () =
        let mutable any = false
        for list in running do
            if list.Count > 0 then any <- true
        any

    /// Runs the composed step and hands its results to the runs; a failed step fails its runs.
    let execute (entries: int) (urgent: int) =
        let ok =
            try
                replayCopies ()
                use _ = CpuPriorityScope.Enter cells.[urgent]
                decoder.Step step |> ignore
                true
            with ex ->
                // What the step wrote is unknown: its sequences are released, sessions included.
                for e in 0 .. entries - 1 do
                    let run = entryRun.[e]
                    run.Included <- false
                    finish run ex false
                false
        if ok then absorb entries

    let failAll (reason: exn) =
        for list in running do
            for run in list do
                if not run.IsCompleted then
                    (try finish run reason true with _ -> run.Complete(Unchecked.defaultof<RunOutcome>, reason))
            list.Clear()

    /// Sleeps until work is admitted (or the engine stops).
    let sleepUntilAdmission () =
        Interlocked.Exchange(&sleeping, 1) |> ignore
        if queue.IsEmpty && not (Volatile.Read(&stopping)) then wake.Wait()
        Volatile.Write(&sleeping, 0)
        wake.Reset()

    let loop () =
        try
            while not (Volatile.Read(&stopping)) do
                drain ()
                let struct (entries, urgent, blocked) = compose ()
                if entries > 0 then execute entries urgent
                // Runs that stopped give their blocks back before anything has to give way.
                let finished = sweep ()
                if entries = 0 && finished = 0 && not (isNull blocked) then
                    // Nothing could run: equals that hold blocks give way, the most recently
                    // admitted first, until the oldest of the most urgent runs that could not get
                    // blocks reserves the rows to the end of its block (kept for it: the next step
                    // carries them, and the runs that gave way cannot take them back). When none is
                    // left it fails, unless a session restore holds blocks it will give back.
                    // While a session restore holds blocks, nothing gives way: the engine sleeps
                    // until the restore's next call (which ends it in the end).
                    if restoring > 0 then sleepUntilAdmission ()
                    else
                      match blocked.Sequence with
                      | ValueNone -> ()
                      | ValueSome s ->
                        let rows = min (s.Length - s.Computed) (bs - (s.Computed &&& (bs - 1)))
                        let mutable reserved = manager.Reserve(s, rows)
                        let mutable v = if reserved then null else victim blocked.Level true blocked
                        while not reserved && not (isNull v) do
                            preempt v
                            reserved <- manager.Reserve(s, rows)
                            if not reserved then v <- victim blocked.Level true blocked
                        if not reserved then
                            finish blocked (KvPoolExhaustedException $"The KV pool (%d{decoder.Blocks * bs} tokens) cannot make room for a sequence of %d{s.Length} tokens at priority %A{enum<CpuPriority> blocked.Level}") true
                if entries = 0 && isNull blocked && not (anyRunning ()) then sleepUntilAdmission ()
            failAll (ObjectDisposedException "SequenceEngine")
        with ex ->
            Volatile.Write(&faulted, ex)
            failAll ex
        lock shutdown (fun () ->
            // A full fence between closing and reading the queue: a producer that linked its work
            // after this read sees closed (it reads it after its exchange of the queue's head).
            Interlocked.Exchange(&closed, true) |> ignore
            let mutable work = queue.TryTake()
            while not (isNull work) do
                match work with
                | :? SequenceRun as run -> run.Complete(Unchecked.defaultof<RunOutcome>, ObjectDisposedException "SequenceEngine")
                | :? EngineCall as call -> call.Fail(ObjectDisposedException "SequenceEngine")
                | _ -> ()
                work <- queue.TryTake())

    do
        thread <- Thread(loop, IsBackground = true, Name = "llama3 sequence engine")
        thread.Start()

    let submit (work: EngineWork) =
        let failure = Volatile.Read(&faulted)
        if not (isNull failure) then raise (InvalidOperationException("The sequence engine failed", failure))
        if Volatile.Read(&stopping) then raise (ObjectDisposedException "SequenceEngine")
        queue.Add work
        if Volatile.Read(&sleeping) = 1 then wake.Set()
        // Admitted after the engine closed: nobody else takes it.
        if Volatile.Read(&closed) then
            lock shutdown (fun () ->
                let mutable w = queue.TryTake()
                while not (isNull w) do
                    match w with
                    | :? SequenceRun as run -> run.Complete(Unchecked.defaultof<RunOutcome>, ObjectDisposedException "SequenceEngine")
                    | :? EngineCall as call -> call.Fail(ObjectDisposedException "SequenceEngine")
                    | _ -> ()
                    w <- queue.TryTake())

    let checkPriority (priority: CpuPriority) =
        if int priority < 0 || int priority >= levels then
            raise (ArgumentOutOfRangeException(nameof priority, priority, "not a CpuPriority"))

    let checkTokens (tokens: int[]) =
        if isNull tokens || tokens.Length = 0 then invalidArg (nameof tokens) "A sequence needs at least one token"
        for t in tokens do
            if uint t >= uint config.VocabSize then
                raise (ArgumentOutOfRangeException(nameof tokens, t, $"Token outside the vocabulary (%d{config.VocabSize})"))

    /// Runs <paramref name="action"/> on the engine's thread between two steps and waits for it.
    member internal _.Invoke(action: unit -> unit) =
        if obj.ReferenceEquals(Thread.CurrentThread, thread) then invalidOp "The engine's own thread cannot wait for the engine"
        let call = EngineCall(action)
        submit call
        call.Wait()

    /// Runs <paramref name="f"/> on the engine's thread between two steps and returns its result.
    member internal this.Invoke<'T>(f: unit -> 'T) : 'T =
        let result = ref Unchecked.defaultof<'T>
        this.Invoke(fun () -> result.Value <- f ())
        result.Value

    /// The KV bookkeeping (the engine's thread only).
    member internal _.Manager = manager
    /// A session restore holds a sequence while it writes it (the engine's thread only): a run
    /// that cannot get blocks waits for it instead of failing.
    member internal _.BeginRestore() = restoring <- restoring + 1
    member internal _.EndRestore() = restoring <- restoring - 1
    /// Session restores holding sequences now (the engine's thread only).
    member internal _.Restoring = restoring
    /// Admits an embedding of <paramref name="tokens"/> without waiting for it (Embed waits).
    member internal _.SubmitEmbedding(tokens: int[], pooling: Pooling, priority: CpuPriority) : SequenceRun =
        checkTokens tokens
        checkPriority priority
        match pooling with
        | LastPooling | MeanPooling -> ()
        | ClsPooling -> invalidOp "A causal model cannot embed with CLS pooling"
        | RankPooling -> invalidOp "Rank pooling is a reranker's score, not an embedding"
        | NoPooling -> invalidOp "The model has no pooling: it is not an embedding model"
        if tokens.Length > capacity then raise (ContextOverflowException $"%d{tokens.Length} tokens do not fit in a context of %d{capacity} tokens")
        let run =
            SequenceRun(Embedding pooling, tokens, 0, SequenceEngine.NewSalt(), ValueNone, GenerationSettings.Default, priority, ValueNone,
                        CancellationToken.None, capacity)
        submit run
        run
    /// Runs parked to give their blocks way so far.
    member internal _.Preemptions = Volatile.Read(&preemptions)

    /// The execution engine the sequences run on (owned by the caller; only this engine steps it).
    member _.Execution = execution
    /// Positions one sequence may reach.
    member _.Capacity = capacity
    /// Tokens the KV pool holds for every sequence together.
    member _.PoolTokens = decoder.Blocks * bs
    /// The identity of the values the engine computes (ExecutionEngine.Numerics).
    member _.Numerics = execution.Numerics

    /// A new prefix-cache namespace (never 0, never given twice in a process).
    static member NewSalt() = uint64 (Interlocked.Increment(&salts)) ||| (1UL <<< 63)

    /// Admits a sequence to generate from. Raises ContextOverflowException when its tokens do not
    /// leave a position for a sampled token, ArgumentException for tokens outside the vocabulary,
    /// shared tokens outside them, a session name that is empty or starts with U+0001, settings
    /// out of range or a priority that is not a CpuPriority; InvalidOperationException after the
    /// engine failed, ObjectDisposedException after it was disposed.
    member _.Submit(job: GenerationJob) : SequenceRun =
        checkTokens job.Tokens
        checkPriority job.Priority
        if job.SharedTokens < 0 || job.SharedTokens > job.Tokens.Length then
            raise (ArgumentOutOfRangeException("SharedTokens", job.SharedTokens, "must be within the tokens"))
        if job.Tokens.Length >= capacity then
            raise (ContextOverflowException $"%d{job.Tokens.Length} tokens do not fit in a context of %d{capacity} tokens")
        if job.Settings.MaxNewTokens <= 0 then
            raise (ArgumentOutOfRangeException("MaxNewTokens", job.Settings.MaxNewTokens, "must be positive"))
        match job.Settings.MaxTotalTokens with
        | Some m when m <= 0 -> raise (ArgumentOutOfRangeException("MaxTotalTokens", m, "must be positive"))
        | _ -> ()
        match job.Session with
        | ValueSome name when String.IsNullOrEmpty name || name.[0] = '\u0001' -> invalidArg "Session" "A session needs a name that does not start with U+0001"
        | _ -> ()
        let run =
            SequenceRun(Generating, job.Tokens, job.SharedTokens, job.Salt, job.Session, job.Settings, job.Priority, job.Hook,
                        job.Cancellation, capacity)
        submit run
        run

    /// The final normalized hidden states of <paramref name="tokens"/> (fed from position 0 as a
    /// sequence of their own) pooled by <paramref name="pooling"/> (the last token's, or the mean of
    /// every token's, accumulated in float64) and scaled to unit length (a zero vector stays zero).
    member this.Embed(tokens: int[], pooling: Pooling, priority: CpuPriority) : float32[] =
        let run = this.SubmitEmbedding(tokens, pooling, priority)
        run.WaitBeyond(Int32.MaxValue, Int32.MaxValue)
        run.Outcome |> ignore
        run.Vector

    /// The logits of every token of <paramref name="tokens"/> (fed from position 0 as a sequence of
    /// their own), in position order.
    member _.Logits(tokens: int[], priority: CpuPriority) : float32[][] =
        checkTokens tokens
        checkPriority priority
        if tokens.Length > capacity then raise (ContextOverflowException $"%d{tokens.Length} tokens do not fit in a context of %d{capacity} tokens")
        let run =
            SequenceRun(Scoring, tokens, 0, SequenceEngine.NewSalt(), ValueNone, GenerationSettings.Default, priority, ValueNone,
                        CancellationToken.None, capacity)
        submit run
        run.WaitBeyond(Int32.MaxValue, Int32.MaxValue)
        run.Outcome |> ignore
        run.Scores

    /// The tokens whose keys and values session <paramref name="name"/> holds (empty: none).
    member this.SessionTokens(name: string) : int[] =
        this.Invoke(fun () ->
            match manager.TryGetSession name with
            | ValueSome s -> s.Tokens.Slice(0, s.Computed).ToArray()
            | ValueNone -> Array.empty)

    /// The tokens whose keys and values session <paramref name="name"/> holds (0: none).
    member this.SessionLength(name: string) : int =
        this.Invoke(fun () ->
            match manager.TryGetSession name with
            | ValueSome s -> s.Computed
            | ValueNone -> 0)

    /// Drops what session <paramref name="name"/> holds.
    member this.ReleaseSession(name: string) = this.Invoke(fun () -> manager.ReleaseSession name)

    /// The pool's occupancy.
    member this.Stats : KvStats = this.Invoke(fun () -> manager.Stats)

    interface IDisposable with
        /// Stops the engine's thread: runs not completed fail with ObjectDisposedException. The
        /// execution engine stays the caller's.
        member _.Dispose() =
            // Claimed once, atomically: one caller stops the thread.
            if not (Interlocked.Exchange(&stopping, true)) then
                wake.Set()
                if not (obj.ReferenceEquals(Thread.CurrentThread, thread)) then
                    thread.Join()
                    wake.Dispose()
