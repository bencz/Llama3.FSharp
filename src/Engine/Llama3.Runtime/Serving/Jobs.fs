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
