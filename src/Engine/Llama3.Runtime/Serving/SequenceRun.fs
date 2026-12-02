namespace Llama3.Runtime

open System
open System.Collections.Generic
open System.Diagnostics
open System.Threading
open Llama3
open Llama3.Backend.Cpu
open Llama3.Core
open Llama3.Kv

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
