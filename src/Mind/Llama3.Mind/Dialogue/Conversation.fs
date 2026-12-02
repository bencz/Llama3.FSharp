namespace Llama3.Mind

open System
open System.Collections.Generic
open System.IO
open System.Threading
open System.Threading.Tasks
open NodaTime
open Llama3
open Llama3.Backend.Cpu
open Llama3.Core
open Llama3.Runtime
open Llama3.Storage

/// How a conversation talks to its model.
type ConversationOptions =
    { /// The system prompt every rendering starts with (None: the template's default).
      SystemPrompt: string option
      /// Passed to the chat template as enable_thinking.
      EnableThinking: bool
      /// The clock replies are dated by.
      Clock: IClock
      /// The view each turn embeds its message into (None: no embeddings).
      Embeddings: EmbeddingView option }

    static member Default = { SystemPrompt = None; EnableThinking = false; Clock = SystemClock.Instance; Embeddings = None }

/// One turn to take: what the user said, when, on the user's clock, and how to reply.
type TurnRequest =
    { Text: string
      /// The client the person said it through (printable ASCII, 1 to 255 bytes: its episode's
      /// origin, EpisodeOrigin.Person).
      Client: string
      Said: ZonedDateTime
      Settings: GenerationSettings
      /// Called with each generated token as it comes (None: nothing streamed).
      OnToken: (GeneratedToken -> unit) option
      Cancellation: CancellationToken }

/// What a turn did.
type TurnOutcome =
    { /// The user's episode.
      Turn: uint64
      /// The reply's episode; 0 when the turn stopped before the whole prompt reached the model.
      Reply: uint64
      /// The Shown record; 0 without a reply.
      Shown: uint64
      Result: GenerationResult }

/// A mind's conversation with a model. Every turn records the user's episode (durable before the
/// model runs), renders the dialogue the model is shown with the chat template, continues the
/// conversation's session in the model's engine (ChatSession: only the tokens its keys and values
/// do not hold yet are fed, at the priority of a live turn), records the reply as an assistant
/// episode with its reasoning and markup, records what the turn showed (Shown) and commits. The
/// session's keys and values are saved to <c>kv/&lt;model fingerprint&gt;.kvs</c> in the mind after
/// every committed turn (only what the turn changed) and when it is closed, and restored before its
/// first turn (and, inside the chat's send, whenever the engine took blocks of the session back for
/// more urgent work and the file extends what it holds), so a
/// conversation reopened in another process, also after a crash, continues where its keys and
/// values stopped: the shown dialogue is rebuilt from the Shown records and the next turn feeds
/// what its rendering does not share with the tokens the session holds (only the new message,
/// unless the template's clock renders differently at the new turn).
///
/// It is the cost ruler's baseline: it shows the whole dialogue (a context window), so a turn's
/// cost grows with the conversation. No recall selects what is shown: every rendering is the
/// system prompt followed by every non-suppressed episode of the mind in journal order, and Shown
/// records which episodes those were.
///
/// The dialogue shown is every episode of the mind that is not suppressed, in journal order:
/// episodes said by others between two turns join it, suppressed ones leave it. Each turn costs a
/// rendering of the whole shown dialogue (the template's; the check before recording the message
/// and the send share it) and two passes over it for suppressions (before and after recording the
/// message); what a Shown record stores is the change since the previous one.
///
/// Not thread-safe: one turn at a time. The mind and the model stay owned by the caller.
[<Sealed>]
type Conversation private (mind: Mind, model: Llama3Model, fingerprint: Fingerprint, options: ConversationOptions, chat: ChatSession,
                           shownLsns: List<uint64>, shownRows: List<int>, shownMessages: List<ChatMessage>,
                           added0: List<uint64>, rebase0: bool, seen0: uint64, pending0: Episode voption) =
    /// Episodes joined since the last Shown record (increasing) and those that left it.
    let added = added0
    let removed = List<uint64>()
    /// The next Shown record states the whole set (the chain read at opening was broken).
    let mutable rebase = rebase0
    /// The system prompt every rendering starts with, one object for the whole conversation (the
    /// chat reuses a checked rendering only over the same message objects).
    let systemMessages = options.SystemPrompt |> Option.map (fun s -> ChatMessage.Create(System, s)) |> Option.toList
    /// The highest LSN considered for showing; the shown lists hold every episode up to it that
    /// is shown.
    let mutable seen = seen0
    let mutable restoreTried = false
    let mutable closed = false
    /// The user episode the conversation owes an answer.
    let mutable pending = pending0
    /// The background catch-up of the embedding view (one at a time), and what stops it.
    let mutable background = Task.CompletedTask
    let mutable stopBackground = new CancellationTokenSource()
    /// The mind's upkeep between turns: the records committed since the last verification are
    /// verified (Mind.VerifyTail: each once, called again after each invalid record; each call's
    /// result is an event), then the episode table's
    /// snapshot is written when one is due (a cache: a failure leaves the last one). A turn stops
    /// it between two records or two chunks of the snapshot; the snapshot holds the mind only to
    /// copy the table.
    let upkeep (token: CancellationToken) =
        if not token.IsCancellationRequested && not mind.IsClosed then
            try
                // An invalid record ends a call after passing it: the next call goes on, so every
                // record committed so far is verified (a damaged one ends the verification).
                let mutable verifying = true
                while verifying && not token.IsCancellationRequested do
                    match mind.VerifyTail token with
                    | Error(InvalidRecord _) -> ()
                    | _ -> verifying <- false
                if not token.IsCancellationRequested && mind.SnapshotDue then mind.Snapshot token |> ignore
            with
            | :? OperationCanceledException
            | :? IOException
            | :? UnauthorizedAccessException
            | :? InvalidDataException
            | :? ObjectDisposedException -> ()
    /// The CPU priority of the background catch-up (Background); a turn that waits for it lends it
    /// its own priority for the wait.
    let mutable backgroundPriority = PriorityCell CpuPriority.Background
    /// Stops the background catch-up between two episodes and waits for it: a turn has the
    /// machine. The catch-up finishes its episode at the waiter's priority. Its failure was
    /// already recorded as an event.
    let quiesce () =
        let lent = CpuPriorityScope.Current
        backgroundPriority.Lend lent
        try
            stopBackground.Cancel()
            (try background.Wait() with :? AggregateException -> ())
        finally
            backgroundPriority.Return lent
        stopBackground.Dispose()
        stopBackground <- new CancellationTokenSource()

    static let toMessage (e: Episode) =
        let role = if e.Speaker = Speaker.User then User else Assistant
        let ranges (r: struct (int * int)[]) = r |> Array.map (fun (struct (a, b)) -> a, b) |> List.ofArray
        { ChatMessage.Create(role, e.Text) with
            Reasoning = (match e.Reasoning with ValueSome r -> Some r | ValueNone -> None)
            ContentMarkup = ranges e.TextMarkup
            ReasoningMarkup = ranges e.ReasoningMarkup }

    static let structRanges (r: (int * int) list) = r |> List.map (fun (a, b) -> struct (a, b)) |> Array.ofList

    /// The session file of this mind for the model.
    static member SessionPath(mind: Mind, fingerprint: Fingerprint) =
        Path.Combine(mind.Path, "kv", fingerprint.ToString() + ".kvs")

    member _.Mind = mind

    /// Starts the mind's upkeep in the background (when the conversation opens: what a crashed or
    /// another process committed is verified).
    member private _.StartUpkeep() =
        let token = stopBackground.Token
        background <- Task.Run(fun () -> upkeep token)
    member _.Model = model
    /// LSNs of the episodes the next turn shows before its message (suppressions and episodes said
    /// since the last turn are applied when it starts).
    member _.Shown = shownLsns :> IReadOnlyList<uint64>
    /// The tokens the conversation's session held after its last turn or restore (ChatSession.Position).
    member _.CachedTokens = chat.Position
    /// The background work started after the last turn, or at opening (completed when none runs):
    /// the embedding view's catch-up (it embeds the episodes the turns did not: replies, messages
    /// said elsewhere), then the mind's upkeep (the records committed since the last verification
    /// verified, Mind.VerifyTail; the episode table's snapshot when one is due, Mind.SnapshotDue).
    member _.Background = background
    /// The user episode not answered yet, when the mind's last episode is one said after the last
    /// reply (a turn that stopped or crashed before its reply, or a message said by another part)
    /// and it is not suppressed: Answer answers it; a new Turn shows it as said, before its own
    /// message.
    member _.Pending =
        match pending with
        | ValueSome e when (mind.Table.State(mind.Table.RowOf e.Lsn)).Flags.HasFlag EpisodeFlags.Suppressed -> ValueNone
        | p -> p

    /// Brings the shown dialogue up to <paramref name="before"/> (exclusive): committed episodes
    /// said since the last turn (also while it generated) join it at their place in journal order
    /// unless suppressed; shown ones suppressed since leave it. One pass over the shown dialogue.
    member private _.Refresh(before: uint64) =
        let table = mind.Table
        // Suppressed episodes leave: one compaction of the three lists, then a merge with added.
        let left = List<uint64>()
        let mutable write = 0
        for read in 0 .. shownLsns.Count - 1 do
            if (table.State shownRows.[read]).Flags.HasFlag EpisodeFlags.Suppressed then left.Add shownLsns.[read]
            else
                if write <> read then
                    shownLsns.[write] <- shownLsns.[read]
                    shownRows.[write] <- shownRows.[read]
                    shownMessages.[write] <- shownMessages.[read]
                write <- write + 1
        if left.Count > 0 then
            let gone = shownLsns.Count - write
            shownLsns.RemoveRange(write, gone)
            shownRows.RemoveRange(write, gone)
            shownMessages.RemoveRange(write, gone)
            // Both increasing: a leaving episode still pending in added just leaves it; the others
            // are removed from what the last record showed.
            let mutable j = 0
            let mutable kept = 0
            for i in 0 .. added.Count - 1 do
                let a = added.[i]
                while j < left.Count && left.[j] < a do
                    removed.Add left.[j]
                    j <- j + 1
                if j < left.Count && left.[j] = a then j <- j + 1
                else
                    added.[kept] <- a
                    kept <- kept + 1
            while j < left.Count do
                removed.Add left.[j]
                j <- j + 1
            added.RemoveRange(kept, added.Count - kept)
        if seen + 1UL < before then
            mind.Episodes(seen + 1UL, { new EpisodeVisitor() with
                                         member _.Visit(e) =
                                             if e.Lsn >= before then false
                                             else
                                                 let row = table.RowOf e.Lsn
                                                 let at = shownLsns.BinarySearch e.Lsn
                                                 if at < 0 && row >= 0 && not ((table.State row).Flags.HasFlag EpisodeFlags.Suppressed) then
                                                     // Usually the end; an episode said while a turn
                                                     // generated goes before that turn's reply.
                                                     let at = ~~~at
                                                     shownLsns.Insert(at, e.Lsn)
                                                     shownRows.Insert(at, row)
                                                     shownMessages.Insert(at, toMessage e)
                                                     added.Insert(~~~(added.BinarySearch e.Lsn), e.Lsn)
                                                 true })
            seen <- before - 1UL

    /// Takes a turn: see the type. A message the conversation cannot show at the time of the turn
    /// (the rendered dialogue with it does not fit the context: ContextOverflowException) or
    /// settings out of range are refused before anything is recorded.
    /// Otherwise the user's episode is recorded and durable whatever happens after it, and stays
    /// Pending until a reply is recorded.
    member this.Turn(request: TurnRequest) : TurnOutcome =
        if closed then raise (ObjectDisposedException "Conversation")
        let began = Diagnostics.Stopwatch.GetTimestamp()
        this.Refresh(mind.DurableLsn + 1UL)
        chat.Load(Seq.append systemMessages shownMessages, request.Said.LocalDateTime.ToDateTimeUnspecified())
        chat.Check(request.Text, request.Settings)
        let turn = mind.Say(EpisodeOrigin.Person request.Client, request.Text, request.Said)
        mind.Commit() |> ignore
        mind.Event(EventKind.TurnBegan, turn, Diagnostics.Stopwatch.GetElapsedTime began, int64 turn, 0L, 0L)
        this.Respond(turn, request.Text, request.Said.LocalDateTime, request.Said.Zone, request.Settings, request.OnToken, request.Cancellation, began)

    /// Answers the Pending user episode, as the turn that said it would have: see Turn. Raises
    /// InvalidOperationException when nothing is pending.
    member this.Answer(settings: GenerationSettings, ?onToken: GeneratedToken -> unit, ?cancellation: CancellationToken) : TurnOutcome =
        if closed then raise (ObjectDisposedException "Conversation")
        match this.Pending with
        | ValueNone -> invalidOp "No user episode waits for an answer"
        | ValueSome e ->
            let began = Diagnostics.Stopwatch.GetTimestamp()
            mind.Event(EventKind.TurnBegan, e.Lsn, TimeSpan.Zero, int64 e.Lsn, 0L, 0L)
            // The speaker's zone when the tzdb still knows it, else the offset the clock showed.
            let zone =
                match DateTimeZoneProviders.Tzdb.GetZoneOrNull e.ZoneId with
                | null -> DateTimeZone.ForOffset e.Offset
                | z -> z
            this.Respond(e.Lsn, e.Text, e.Local.LocalDateTime, zone, settings, onToken, defaultArg cancellation CancellationToken.None, began)

    /// Shows the dialogue, feeds and generates the reply to user episode <paramref name="turn"/>,
    /// and records the reply and what was shown.
    member private this.Respond(turn: uint64, text: string, saidLocal: LocalDateTime, zone: DateTimeZone, settings: GenerationSettings,
                                userOnToken: (GeneratedToken -> unit) option, cancellation: CancellationToken, began: int64) : TurnOutcome =
        // A live turn: its CPU kernels go before every other caller's on the host's shared pool.
        use _ = CpuPriorityScope.Enter CpuPriority.Interactive
        pending <- ValueSome(mind.Episode turn)
        quiesce ()
        // The message's embedding, on the turn's path (the view records the time it took). The view
        // is a cache: a file it cannot write does not fail the turn.
        match options.Embeddings with
        | Some view ->
            try view.EmbedEpisode turn |> ignore
            with
            | :? IOException
            | :? UnauthorizedAccessException -> ()
        | None -> ()
        this.Refresh turn
        // The template's clock is the turn's own (the person's clock when the message was said):
        // a header that shows only the date renders the same all day, so the cache keeps it.
        let turnClock = saidLocal.ToDateTimeUnspecified()
        chat.Load(Seq.append systemMessages shownMessages, turnClock)
        if not restoreTried then
            restoreTried <- true
            let started = Diagnostics.Stopwatch.GetTimestamp()
            let path = Conversation.SessionPath(mind, fingerprint)
            let struct (tokens, code, dropped) =
                match chat.RestoreSession(path, fingerprint) with
                | Ok r -> struct (r.Tokens, 0L, r.Dropped)
                | Error(Damaged _) -> struct (0, 1L, 0L)
                | Error(Foreign _) -> struct (0, 2L, 0L)
                | Error(TooLong _) -> struct (0, 3L, 0L)
                | Error(Missing _) -> struct (0, 4L, 0L)
            mind.Event(EventKind.Restored, turn, Diagnostics.Stopwatch.GetElapsedTime started, int64 tokens, code, dropped)
        mind.Event(EventKind.Shown, turn, Diagnostics.Stopwatch.GetElapsedTime began, int64 shownLsns.Count, int64 chat.Position, 0L)
        let before = chat.Messages.Count
        let mutable first = true
        let onToken (t: GeneratedToken) =
            if first then
                first <- false
                mind.Event(EventKind.FirstToken, turn, Diagnostics.Stopwatch.GetElapsedTime began, int64 t.Position, 0L, 0L)
            match userOnToken with
            | Some f -> f t
            | None -> ()
        let result = chat.Send(text, settings, onToken, cancellation)
        let struct (reply, shown) =
            if chat.Messages.Count = before + 2 then
                let user = chat.Messages.[before]
                let answer = chat.Messages.[before + 1]
                let said = options.Clock.GetCurrentInstant().InZone zone
                let reply =
                    mind.Say(EpisodeOrigin.Model fingerprint, answer.Content, said,
                             ?reasoning = answer.Reasoning,
                             textMarkup = structRanges answer.ContentMarkup,
                             reasoningMarkup = structRanges answer.ReasoningMarkup)
                removed.Sort()
                let shown =
                    mind.RecordShown
                        { Turn = turn
                          Reply = reply
                          Clock = turnClock
                          Rebase = rebase
                          Added = added.ToArray()
                          Removed = (if rebase then Array.Empty() else removed.ToArray()) }
                rebase <- false
                added.Clear()
                removed.Clear()
                // The turn and its reply join what the next turn shows, as the chat rendered them.
                for lsn, message in [ turn, user; reply, answer ] do
                    shownLsns.Add lsn
                    shownRows.Add(mind.Table.RowOf lsn)
                    shownMessages.Add message
                    added.Add lsn
                // Episodes said while the turn generated (between it and the reply) join at the
                // next turn.
                seen <- turn
                pending <- ValueNone
                struct (reply, shown)
            else struct (0UL, 0UL)
        let stopCode =
            match result.StopReason with
            | EndOfTurn -> 1L
            | TokenLimit -> 2L
            | ContextFull -> 3L
            | Cancelled -> 4L
            | Halted -> 5L
        mind.Event(EventKind.Stopped, turn, Diagnostics.Stopwatch.GetElapsedTime began, stopCode, int64 result.PromptTokens, int64 chat.Position)
        let durable = mind.Commit()
        // The cache follows the turn to its session file (only what the turn changed), so a crash
        // after this point costs no feeding again. The turn is committed: a save that fails (a
        // file, a device, memory) is a lost cache, not a lost turn; an event records it and the
        // turn goes on.
        try this.SaveSessionOf turn |> ignore
        with _ -> mind.Event(EventKind.SessionSaved, turn, TimeSpan.Zero, 0L, 0L, 1L)
        // The rest of the embeddings in the background, after the turn, until the next turn starts.
        // A file error stops it (an event records it); the next turn starts another.
        let token = stopBackground.Token
        match options.Embeddings with
        | Some view ->
            let priority = PriorityCell CpuPriority.Background
            backgroundPriority <- priority
            background <-
                Task.Run(fun () ->
                    // Nobody waits for it: its kernels run only when no other caller waits.
                    use _ = CpuPriorityScope.Enter priority
                    try view.CatchUp token |> ignore
                    with
                    | :? ObjectDisposedException
                    | :? OperationCanceledException
                    | :? IOException -> ()
                    upkeep token)
        | None -> background <- Task.Run(fun () -> upkeep token)
        mind.Event(EventKind.Ended, turn, Diagnostics.Stopwatch.GetElapsedTime began, int64 result.GeneratedTokens, int64 result.PromptTokensFed, int64 reply)
        mind.Event(EventKind.Committed, turn, TimeSpan.Zero, int64 durable, 0L, 0L)
        { Turn = turn; Reply = reply; Shown = shown; Result = result }

    /// Brings the conversation's session file up to the keys and values its session holds
    /// (ChatSession.SaveSession: what the file holds of them is kept, the rest appended and forced
    /// to the device). Every committed turn does it; closing does it too. Returns the tokens the
    /// file holds and the positions written, or ValueNone when the conversation has not held
    /// anything yet.
    member this.SaveSession() : KvSaved voption = this.SaveSessionOf 0UL

    /// SaveSession, its event recorded under <paramref name="turn"/> (0 outside a turn).
    member private _.SaveSessionOf(turn: uint64) : KvSaved voption =
        if closed then raise (ObjectDisposedException "Conversation")
        // The session lives in the mind's directory: only while the mind holds its claim.
        if mind.IsClosed then raise (ObjectDisposedException "Mind")
        let started = Diagnostics.Stopwatch.GetTimestamp()
        if chat.Position = 0 then ValueNone
        else
            let path = Conversation.SessionPath(mind, fingerprint)
            Directory.CreateDirectory(Path.GetDirectoryName path) |> ignore
            let saved = chat.SaveSession(path, fingerprint)
            mind.Event(EventKind.SessionSaved, turn, Diagnostics.Stopwatch.GetElapsedTime started, int64 saved.Tokens, int64 saved.Written, 0L)
            ValueSome saved

    /// Opens the conversation of <paramref name="mind"/> with <paramref name="model"/>, whose
    /// content fingerprint is <paramref name="fingerprint"/>: the shown dialogue is rebuilt from the
    /// mind's Shown records, as the episode table holds them (its Shown flags and the last record
    /// applied): the journal is read only for that record and the episodes shown. Records the mind
    /// skips are left out.
    static member Open(mind: Mind, model: Llama3Model, fingerprint: Fingerprint, ?options: ConversationOptions) =
        let options = defaultArg options ConversationOptions.Default
        // What was appended becomes durable first (a turn's commit would make it so too), so the
        // table's rows and flags are exactly the committed records the journal can read back.
        let durable = mind.Commit()
        let table = mind.Table
        // The table holds what the Shown records say (its Shown flags, the last record applied,
        // whether the chain since the last rebase broke): nothing of the journal is read but the
        // last record and the episodes shown.
        // Anything appended after that commit (by another thread meanwhile) is left out.
        let last =
            let lsn = table.LastShown
            if lsn = 0UL || lsn > durable then ValueNone
            else
                // A record that does not read back intact is a broken chain.
                try
                    let struct (_, payload) = mind.Record lsn
                    match ShownCodec.decode (ReadOnlySpan payload) with
                    | Ok shown -> ValueSome shown
                    | Error _ -> ValueNone
                with :? InvalidDataException -> ValueNone
        let broken = table.ShownBroken || (table.LastShown <> 0UL && last.IsNone)
        let committedRows =
            let mutable n = table.Count
            while n > 0 && (table.State(n - 1)).Lsn > durable do n <- n - 1
            n
        let shownLsns = List<uint64>()
        let shownRows = List<int>()
        let shownMessages = List<ChatMessage>()
        let added = List<uint64>()
        /// The episode of a row, when it reads intact (an LSN that names no readable episode is
        /// left out).
        let read (row: int) =
            try ValueSome(mind.Episode((table.State row).Lsn)) with :? InvalidDataException -> ValueNone
        let show (row: int) =
            match read row with
            | ValueSome e ->
                shownLsns.Add e.Lsn
                shownRows.Add row
                shownMessages.Add(toMessage e)
            | ValueNone -> ()
        let seen =
            match last with
            | ValueSome shown when not broken ->
                // What the last turn showed, then its message and reply: the session's dialogue.
                for row in 0 .. committedRows - 1 do
                    if (table.State row).Flags.HasFlag EpisodeFlags.Shown then show row
                for lsn in [ shown.Turn; shown.Reply ] do
                    let row = table.RowOf lsn
                    if row >= 0 && not ((table.State row).Flags.HasFlag EpisodeFlags.Shown) then show row
                added.Add shown.Turn
                added.Add shown.Reply
                shown.Turn
            | _ -> 0UL
        match options.Embeddings with
        | Some view when not (obj.ReferenceEquals(view.Mind, mind)) -> invalidArg (nameof options) "The embedding view is another mind's"
        | _ -> ()
        // The system prompt is part of every rendering (Load), not of the chat.
        let chat = model.CreateChat(enableThinking = options.EnableThinking)
        let lastReply = match last with ValueSome shown -> shown.Reply | ValueNone -> 0UL
        let pending =
            let n = committedRows
            if n = 0 then ValueNone
            else
                let s = table.State(n - 1)
                if s.Flags.HasFlag EpisodeFlags.Assistant || s.Flags.HasFlag EpisodeFlags.Suppressed || s.Lsn <= lastReply then ValueNone
                else read (n - 1)
        let c = new Conversation(mind, model, fingerprint, options, chat, shownLsns, shownRows, shownMessages, added, broken, seen, pending)
        c.StartUpkeep()
        c

    interface IDisposable with
        /// Stops the background work (the catch-up and the upkeep, between two episodes or records)
        /// and waits for it, saves the session (a failure is recorded as an event), then closes the
        /// chat.
        member this.Dispose() =
            if not closed then
                // The background work stops between two episodes or records and is waited for.
                quiesce ()
                stopBackground.Dispose()
                try
                    // A save that fails on closing is a lost cache: recorded, never raised.
                    if not mind.IsClosed then
                        try this.SaveSession() |> ignore
                        with _ -> mind.Event(EventKind.SessionSaved, 0UL, TimeSpan.Zero, 0L, 0L, 1L)
                finally
                    closed <- true
                    (chat :> IDisposable).Dispose()

/// A turn being written by clauses: a struct, so clauses copy it on the stack; the settings are
/// composed once, when the turn is built.
[<Struct; NoComparison; NoEquality>]
type TurnDraft =
    { Text: string
      Said: ZonedDateTime
      Client: string
      /// The settings the refinements apply to.
      Base: GenerationSettings
      MaxNewTokens: int voption
      Sampling: SamplingSettings voption
      OnToken: (GeneratedToken -> unit) option
      Cancellation: CancellationToken }

/// The <c>turn</c> computation expression: a TurnRequest written as clauses.
///
/// <code>conversation.Turn(turn { says "hello" said; through "cli"; maxTokens 64; sampling SamplingSettings.Greedy })</code>
///
/// Only custom operations: a turn desugars into direct calls of the inline members below (no
/// closures) over a struct draft, and Run allocates the request and at most one settings record,
/// no more than building them by hand. Run refuses a turn that says nothing or names no client.
[<Struct>]
type TurnBuilder =
    member inline _.Yield(()) =
        { Text = null
          Said = Unchecked.defaultof<ZonedDateTime>
          Client = null
          Base = GenerationSettings.Default
          MaxNewTokens = ValueNone
          Sampling = ValueNone
          OnToken = None
          Cancellation = CancellationToken.None }

    /// The user says <paramref name="text"/> at <paramref name="said"/>, on the user's clock.
    [<CustomOperation("says")>]
    member inline _.Says(d: TurnDraft, text: string, said: ZonedDateTime) = { d with Text = text; Said = said }

    /// The person says it through the client <paramref name="client"/>.
    [<CustomOperation("through")>]
    member inline _.Through(d: TurnDraft, client: string) = { d with Client = client }

    /// The generation settings, whole (refinements before this clause are dropped).
    [<CustomOperation("settings")>]
    member inline _.WithSettings(d: TurnDraft, settings: GenerationSettings) =
        { d with Base = settings; MaxNewTokens = ValueNone; Sampling = ValueNone }

    /// At most <paramref name="n"/> new tokens.
    [<CustomOperation("maxTokens")>]
    member inline _.MaxTokens(d: TurnDraft, n: int) = { d with MaxNewTokens = ValueSome n }

    /// How tokens are sampled.
    [<CustomOperation("sampling")>]
    member inline _.Sampling(d: TurnDraft, sampling: SamplingSettings) = { d with Sampling = ValueSome sampling }

    /// Each generated token is handed to <paramref name="onToken"/> as it comes.
    [<CustomOperation("streaming")>]
    member inline _.Streaming(d: TurnDraft, onToken: GeneratedToken -> unit) = { d with OnToken = Some onToken }

    /// The turn stops when <paramref name="token"/> is cancelled.
    [<CustomOperation("cancelledBy")>]
    member inline _.CancelledBy(d: TurnDraft, token: CancellationToken) = { d with Cancellation = token }

    member _.Run(d: TurnDraft) : TurnRequest =
        if isNull d.Text then invalidArg "says" "A turn says something: the says clause is missing"
        if isNull d.Client then invalidArg "through" "A person says a turn through a client: the through clause is missing"
        let settings =
            match d.MaxNewTokens, d.Sampling with
            | ValueNone, ValueNone -> d.Base
            | ValueSome n, ValueNone -> { d.Base with MaxNewTokens = n }
            | ValueNone, ValueSome s -> { d.Base with Sampling = s }
            | ValueSome n, ValueSome s -> { d.Base with MaxNewTokens = n; Sampling = s }
        { Text = d.Text
          Client = d.Client
          Said = d.Said
          Settings = settings
          OnToken = d.OnToken
          Cancellation = d.Cancellation }

/// The turn syntax.
[<AutoOpen>]
module TurnSyntax =
    /// <c>turn { clauses }</c>: a TurnRequest.
    let turn = TurnBuilder()
