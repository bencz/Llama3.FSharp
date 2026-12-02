namespace Llama3

open System
open System.Collections.Generic
open System.IO
open System.Threading
open Llama3.Backend.Cpu
open Llama3.Core
open Llama3.Runtime

/// A conversation, kept as a session of the model's engine (its parked sequence holds the keys and
/// values of the conversation's tokens between turns). Every turn renders the whole conversation
/// with the model's chat template and continues the session: the engine keeps the keys and values
/// of the longest prefix the session holds and feeds the rest, so the cache always holds exactly
/// what the template produces (a template that rewrites earlier turns, such as one that drops old
/// reasoning, costs a re-feed from the first changed token, never a wrong cache). Under pressure
/// the session may give blocks back to more urgent work; a later turn feeds again what it lost,
/// or, when the conversation has a session file that holds more, restores it from the file first.
/// The template's clock (strftime_now) reads the time the session started, or the clock Load gives.
[<Sealed>]
type ChatSession internal (engine: SequenceEngine, info: ModelInfo, protocol: ModelProtocol, systemPrompt: string option, enableThinking: bool) =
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
    let sharedOf (tokens: int[]) = Prompting.shared (Prompting.sharedPart protocol messages enableThinking started) tokens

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
            try Decoding.run engine info job (defaultArg onToken ignore)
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
