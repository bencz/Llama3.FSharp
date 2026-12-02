/// A mind's conversation with a model: reopened in a new process (a new mind instance, a new model
/// of another block size) it continues token by token, feeding only the new message, also after a
/// crash that never closed it; without its session, or with a damaged one, it still continues
/// exactly; episodes said by others join the
/// shown dialogue and suppressed ones leave it, exactly as a chat given that dialogue directly;
/// reasoning and markup survive; a turn that stops before its prompt reached the model keeps the
/// user's episode; the turn's events are recorded.
module Llama3.Tests.ConversationTests

open System
open System.IO
open System.Threading
open NodaTime
open Xunit
open Llama3
open Llama3.Core
open Llama3.Runtime
open Llama3.Mind
open Llama3.Tests.GgufWriter

let private zone = DateTimeZoneProviders.Tzdb.["America/Sao_Paulo"]
let private t0 = Instant.FromUtc(2026, 11, 19, 12, 0)

/// A clock that moves a second per reading: replies get distinct, reproducible instants.
type private SteppingClock(start: Instant) =
    let mutable now = start
    interface IClock with
        member _.GetCurrentInstant() =
            now <- now + Duration.FromSeconds 1L
            now

let private texts = [ "ol\u00e1, tudo bem?"; "me conte algo"; "e depois?"; "\u4f60\u597d"; "fim" ]

let private greedy n = { GenerationSettings.Default with MaxNewTokens = n; Sampling = SamplingSettings.Greedy }

let private request (i: int) (text: string) =
    { Text = text
      Client = "test"
      Said = (t0 + Duration.FromMinutes(float (10 * i))).InZone zone
      Settings = greedy 6
      OnToken = None
      Cancellation = CancellationToken.None }

type private Fixture(thinking: bool, template: string option) =
    let root = Directory.CreateTempSubdirectory("llama3-conversation-").FullName
    let modelPath =
        writeModelWith root "chat" (ReferenceModel.synthetic 41 GgmlType.Q8_0 false) 1
            [ match template with
              | Some t -> "tokenizer.chat_template", MetaValue.Str t
              | None -> () ]
    let fingerprint = Fingerprint.ofFiles [| modelPath |] 1
    new(thinking: bool) = new Fixture(thinking, None)
    member _.Root = root
    member _.Fingerprint = fingerprint
    member _.Options = { ConversationOptions.Default with SystemPrompt = Some "sistema"; EnableThinking = thinking; Clock = SteppingClock t0 }
    member _.Load(blockSize: int) =
        let options =
            { ModelOptions.Default with
                ExecutionMode = CpuOnly
                ContextLength = Some 512
                QuantizedCpuActivations = false
                CpuThreads = 2
                KvBlockSize = blockSize
                StepTokens = 8 }
        Llama3.fromLoaded options (ModelLoader.load modelPath None LoadOptions.Default)
    member _.Mind(chat: string) =
        match Mind.Open(Path.Combine(root, "minds"), "ana", chat) with
        | Ok m -> m
        | Error e -> failwith $"%A{e}"
    interface IDisposable with
        member _.Dispose() = Directory.Delete(root, true)

/// The uninterrupted conversation: replies, prompt tokens fed per turn, every episode's text.
let private uninterrupted (f: Fixture) (chat: string) =
    use mind = f.Mind chat
    use model = f.Load 16
    use c = Conversation.Open(mind, model, f.Fingerprint, f.Options)
    let outcomes = texts |> List.mapi (fun i t -> c.Turn(request i t))
    // A person said each message through the request's client; this model said each reply.
    for o in outcomes do
        Assert.Equal(EpisodeOrigin.Person "test", (mind.Episode o.Turn).Origin)
        Assert.Equal(EpisodeOrigin.Model f.Fingerprint, (mind.Episode o.Reply).Origin)
    outcomes |> List.map _.Result.Text,
    outcomes |> List.map _.Result.PromptTokensFed,
    [| for o in outcomes do
           yield (mind.Episode o.Turn).Text
           yield (mind.Episode o.Reply).Text |]

let private episodeTexts (mind: Mind) =
    let items = Collections.Generic.List<string>()
    mind.Episodes(1UL, { new EpisodeVisitor() with member _.Visit(e) = items.Add e.Text; true })
    items.ToArray()

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``a conversation reopened in a new process continues token by token`` (thinking: bool) =
    use f = new Fixture(thinking)
    let refReplies, refFed, refEpisodes = uninterrupted f "reference"
    for split in 1 .. texts.Length - 1 do
        for blockSize in [ 16; 4 ] do
            let chat = $"split-%d{split}-%d{blockSize}"
            do
                use mind = f.Mind chat
                use model = f.Load 16
                use c = Conversation.Open(mind, model, f.Fingerprint, f.Options)
                texts |> List.take split |> List.iteri (fun i t -> c.Turn(request i t) |> ignore)
            // The restart: everything closed; a new mind instance, a new model, another block size.
            use mind = f.Mind chat
            use model = f.Load blockSize
            use c = Conversation.Open(mind, model, f.Fingerprint, f.Options)
            Assert.Equal(2 * split, c.Shown.Count)
            let outcomes = texts |> List.indexed |> List.skip split |> List.map (fun (i, t) -> c.Turn(request i t))
            Assert.Equal<string list>(refReplies |> List.skip split, outcomes |> List.map _.Result.Text)
            // Only the new message (and the reply's prompt) is fed: nothing earlier is recomputed.
            Assert.Equal<int list>(refFed |> List.skip split, outcomes |> List.map _.Result.PromptTokensFed)
            Assert.Equal<string[]>(refEpisodes, episodeTexts mind)
            // The mind's events persist across openings: the last restore is this opening's.
            let restored = mind.Events.Recent 1024 |> Array.filter (fun e -> e.Kind = EventKind.Restored)
            Assert.Equal(2, restored.Length)
            Assert.Equal(4L, restored.[0].B)
            Assert.Equal(0L, restored.[1].B)
            Assert.True(restored.[1].A > 0L)

/// Without its session, with a damaged file header (refused) or with a damaged tail (the intact
/// segments restored, the rest left out), a reopened conversation still continues exactly; the
/// restore's event says which.
[<Fact>]
let ``without its session, or with a damaged one, a reopened conversation still continues exactly`` () =
    use f = new Fixture(false)
    let refReplies, refFed, _ = uninterrupted f "reference"
    for damage, code in [ "missing", 4L; "header", 1L; "tail", 0L ] do
        let chat = damage
        do
            use mind = f.Mind chat
            use model = f.Load 16
            use c = Conversation.Open(mind, model, f.Fingerprint, f.Options)
            texts |> List.take 2 |> List.iteri (fun i t -> c.Turn(request i t) |> ignore)
        use mind = f.Mind chat
        let session = Conversation.SessionPath(mind, f.Fingerprint)
        let length = FileInfo(session).Length
        match damage with
        | "missing" -> File.Delete session
        | _ ->
            let bytes = File.ReadAllBytes session
            let at = if damage = "header" then 5 else bytes.Length - 5
            bytes.[at] <- bytes.[at] ^^^ 1uy
            File.WriteAllBytes(session, bytes)
        use model = f.Load 16
        use c = Conversation.Open(mind, model, f.Fingerprint, f.Options)
        let outcomes = texts |> List.indexed |> List.skip 2 |> List.map (fun (i, t) -> c.Turn(request i t))
        Assert.Equal<string list>(refReplies |> List.skip 2, outcomes |> List.map _.Result.Text)
        // The first turn feeds again what the restore did not put back; the later ones only their
        // message.
        Assert.True(outcomes.Head.Result.PromptTokensFed > refFed.[2])
        Assert.Equal<int list>(refFed |> List.skip 3, outcomes.Tail |> List.map _.Result.PromptTokensFed)
        let restored = mind.Events.Recent 1024 |> Array.findBack (fun e -> e.Kind = EventKind.Restored)
        Assert.Equal(code, restored.B)
        if damage = "tail" then
            // The damaged segment and what follows it are left out: at least the byte flipped.
            Assert.True(restored.C > 0L && restored.C <= length - 64L, $"dropped %d{restored.C} of %d{length}")
        else Assert.Equal(0L, restored.A)

/// A process that dies after a turn (the conversation never closed, its session never saved on
/// closing): the reopened conversation restores the cache as the last committed turn left it and
/// feeds only the new message.
[<Fact>]
let ``a conversation that was never closed restores the cache of its last committed turn`` () =
    use f = new Fixture(false)
    let refReplies, refFed, _ = uninterrupted f "reference"
    for split in 1 .. 3 do
        let chat = $"crash-%d{split}"
        let positions =
            let mind = f.Mind chat
            let model = f.Load 16
            let c = Conversation.Open(mind, model, f.Fingerprint, f.Options)
            let last = texts |> List.take split |> List.mapi (fun i t -> c.Turn(request i t)) |> List.last
            // The crash: the claim goes with the process; the conversation is never closed.
            (mind :> IDisposable).Dispose()
            ignore c
            ignore model
            last.Result.FinalPosition
        // A dead process's files are closed: the abandoned objects' handles are finalized.
        GC.Collect()
        GC.WaitForPendingFinalizers()
        use mind = f.Mind chat
        use model = f.Load 16
        use c = Conversation.Open(mind, model, f.Fingerprint, f.Options)
        let outcomes = texts |> List.indexed |> List.skip split |> List.map (fun (i, t) -> c.Turn(request i t))
        Assert.Equal<string list>(refReplies |> List.skip split, outcomes |> List.map _.Result.Text)
        Assert.Equal<int list>(refFed |> List.skip split, outcomes |> List.map _.Result.PromptTokensFed)
        let restored = mind.Events.Recent 1024 |> Array.findBack (fun e -> e.Kind = EventKind.Restored)
        Assert.Equal(0L, restored.B)
        Assert.Equal(int64 positions, restored.A)
        Assert.Equal(0L, restored.C)

/// A session file that cannot be written (a directory stands in its place) costs the cache, not
/// the turns: each turn is committed and answered as without it, and records the failed save.
[<Fact>]
let ``a session that cannot be saved leaves every turn whole`` () =
    use f = new Fixture(false)
    let refReplies, _, refEpisodes = uninterrupted f "reference"
    use mind = f.Mind "unwritable"
    Directory.CreateDirectory(Conversation.SessionPath(mind, f.Fingerprint)) |> ignore
    use model = f.Load 16
    use c = Conversation.Open(mind, model, f.Fingerprint, f.Options)
    let outcomes = texts |> List.mapi (fun i t -> c.Turn(request i t))
    Assert.Equal<string list>(refReplies, outcomes |> List.map _.Result.Text)
    Assert.Equal<string[]>(refEpisodes, episodeTexts mind)
    let failed = mind.Events.Recent 1024 |> Array.filter (fun e -> e.Kind = EventKind.SessionSaved && e.C = 1L)
    Assert.Equal<uint64[]>(outcomes |> List.map _.Turn |> Array.ofList, failed |> Array.map _.Turn)
    let committed = mind.Events.Recent 1024 |> Array.filter (fun e -> e.Kind = EventKind.Committed)
    Assert.Equal(texts.Length, committed.Length)
    // Closing fails to save too, and says so instead of raising.
    (c :> IDisposable).Dispose()
    let closing = mind.Events.Recent 1 |> Array.exactlyOne
    Assert.Equal(EventKind.SessionSaved, closing.Kind)
    Assert.Equal((0UL, 1L), (closing.Turn, closing.C))

/// The reply a plain chat gives to <paramref name="text"/> after exactly the episodes
/// <paramref name="dialogue"/>, rendered with their markup.
let private replyAfter (f: Fixture) (dialogue: Episode list) (clock: DateTime) (text: string) =
    use model = f.Load 16
    use chat = model.CreateChat()
    let message (e: Episode) =
        { ChatMessage.Create((if e.Speaker = Speaker.User then User else Assistant), e.Text) with
            ContentMarkup = e.TextMarkup |> Array.map (fun (struct (a, b)) -> a, b) |> List.ofArray }
    chat.Load(ChatMessage.Create(System, "sistema") :: (dialogue |> List.map message), clock)
    (chat.Send(text, greedy 6)).Text

[<Fact>]
let ``episodes said by others join the shown dialogue, suppressed ones leave it, across reopenings`` () =
    use f = new Fixture(false)
    // The template's clock is each turn's own: the third turn's here.
    let clock = ((request 2 "").Said.LocalDateTime).ToDateTimeUnspecified()
    use mind = f.Mind "others"
    let first, aside, second =
        use model = f.Load 16
        use c = Conversation.Open(mind, model, f.Fingerprint, f.Options)
        let first = c.Turn(request 0 texts.[0])
        // Said by the person outside the turns (through another client or device), then one suppressed.
        let aside = mind.Say(EpisodeTests.person, "uma nota ao lado", (t0 + Duration.FromMinutes 5.0).InZone zone)
        mind.Commit() |> ignore
        let second = c.Turn(request 1 texts.[1])
        Assert.Equal<uint64[]>([| first.Turn; first.Reply; aside; second.Turn; second.Reply |], Seq.toArray c.Shown)
        mind.Decide(Decision.Suppress first.Reply, t0 + Duration.FromHours 1.0) |> ignore
        mind.Commit() |> ignore
        first, aside, second
    // Reopened: the shown dialogue is rebuilt; the suppression applies at the next turn.
    use model = f.Load 16
    use c = Conversation.Open(mind, model, f.Fingerprint, f.Options)
    Assert.Equal<uint64[]>([| first.Turn; first.Reply; aside; second.Turn; second.Reply |], Seq.toArray c.Shown)
    let third = c.Turn(request 2 texts.[2])
    Assert.Equal<uint64[]>([| first.Turn; aside; second.Turn; second.Reply; third.Turn; third.Reply |], Seq.toArray c.Shown)
    // The reply is the one a chat gives after exactly that dialogue.
    let dialogue = [ first.Turn; aside; second.Turn; second.Reply ] |> List.map mind.Episode
    Assert.Equal(replyAfter f dialogue clock texts.[2], third.Result.Text)
    // The Shown record holds the change: the suppressed reply left, the turn before joined.
    let struct (kind, payload) = mind.Record third.Shown
    Assert.Equal(MindRecord.Shown, kind)
    match ShownCodec.decode (ReadOnlySpan payload) with
    | Ok shown ->
        Assert.Equal<uint64[]>([| second.Turn; second.Reply |], shown.Added)
        Assert.Equal<uint64[]>([| first.Reply |], shown.Removed)
        Assert.Equal(clock, shown.Clock)
    | Error e -> failwith e
    // A reply suppressed while still pending in the change (shown since the last record) is in
    // neither list of the next record: the previous one never showed it.
    mind.Decide(Decision.Suppress third.Reply, t0 + Duration.FromHours 2.0) |> ignore
    mind.Commit() |> ignore
    let fourth = c.Turn(request 3 texts.[3])
    let struct (_, payload) = mind.Record fourth.Shown
    match ShownCodec.decode (ReadOnlySpan payload) with
    | Ok shown ->
        Assert.Equal<uint64[]>([| third.Turn |], shown.Added)
        Assert.Empty shown.Removed
    | Error e -> failwith e
    Assert.DoesNotContain(third.Reply, c.Shown)
    Assert.Equal(Ok(), mind.Verify())

[<Fact>]
let ``replies keep their reasoning and markup as the chat rendered them`` () =
    use f = new Fixture(true)
    use mind = f.Mind "reasoning"
    use model = f.Load 16
    use c = Conversation.Open(mind, model, f.Fingerprint, f.Options)
    let mutable reasoned = 0
    let mutable marked = 0
    for i, t in List.indexed (List.take 3 texts) do
        let o = c.Turn({ request i t with Settings = greedy 24 })
        if o.Result.Thinking.Length > 0 then reasoned <- reasoned + 1
        if not o.Result.TextMarkup.IsEmpty || not o.Result.ThinkingMarkup.IsEmpty then marked <- marked + 1
        let e = mind.Episode o.Reply
        Assert.Equal(Speaker.Assistant, e.Speaker)
        Assert.Equal(o.Result.Text, e.Text)
        Assert.Equal((if o.Result.Thinking.Length > 0 then ValueSome o.Result.Thinking else ValueNone), e.Reasoning)
        Assert.Equal<(int * int) list>(o.Result.TextMarkup, e.TextMarkup |> Array.map (fun (struct (a, b)) -> a, b) |> List.ofArray)
        Assert.Equal<(int * int) list>(o.Result.ThinkingMarkup, e.ReasoningMarkup |> Array.map (fun (struct (a, b)) -> a, b) |> List.ofArray)
        Assert.Equal((request i t).Said.Zone.Id, e.ZoneId)
    // The synthetic model reasons and writes control tokens: both paths are exercised.
    Assert.True(reasoned > 0 && marked > 0, $"replies with reasoning %d{reasoned}, with markup %d{marked}")

[<Fact>]
let ``a turn that stops before its prompt reached the model keeps the user's episode`` () =
    use f = new Fixture(false)
    use mind = f.Mind "cancelled"
    use model = f.Load 16
    use c = Conversation.Open(mind, model, f.Fingerprint, f.Options)
    c.Turn(request 0 texts.[0]) |> ignore
    use cancelled = new CancellationTokenSource()
    cancelled.Cancel()
    let stopped = c.Turn({ request 1 texts.[1] with Cancellation = cancelled.Token })
    Assert.Equal(0UL, stopped.Reply)
    Assert.Equal(0UL, stopped.Shown)
    Assert.True(mind.DurableLsn >= stopped.Turn)
    Assert.Equal(texts.[1], (mind.Episode stopped.Turn).Text)
    // The next turn shows it: the dialogue holds both user messages.
    let next = c.Turn(request 2 texts.[2])
    Assert.Contains(stopped.Turn, c.Shown)
    Assert.True(next.Reply > 0UL)
    Assert.Equal(Ok(), mind.Verify())

[<Fact>]
let ``a turn records its events in order, and closing records the saved session`` () =
    use f = new Fixture(false)
    let mind = f.Mind "events"
    let turn =
        use model = f.Load 16
        use c = Conversation.Open(mind, model, f.Fingerprint, f.Options)
        Llama3.Tests.TestWaits.forTask "the upkeep" c.Background
        c.Turn(request 0 texts.[0])
    let events = mind.Events.Recent 64
    // Opening's own events and the background verification's come at their own times.
    let background (k: EventKind) = k = EventKind.Opened || k = EventKind.Snapshot || k = EventKind.Verified
    let kinds = events |> Array.map _.Kind |> Array.filter (background >> not)
    Assert.Equal<EventKind[]>(
        [| EventKind.TurnBegan; EventKind.Restored; EventKind.Shown; EventKind.FirstToken; EventKind.Stopped; EventKind.SessionSaved
           EventKind.Ended; EventKind.Committed; EventKind.SessionSaved |],
        kinds)
    for e in events do
        if not (background e.Kind) && e.Kind <> EventKind.SessionSaved then
            Assert.Equal(turn.Turn, e.Turn)

    let ended = events |> Array.find (fun e -> e.Kind = EventKind.Ended)
    Assert.Equal(int64 turn.Result.GeneratedTokens, ended.A)
    Assert.Equal(int64 turn.Reply, ended.C)
    // The turn saves its session (every position new); closing finds nothing to write.
    let saves = events |> Array.filter (fun e -> e.Kind = EventKind.SessionSaved)
    Assert.Equal(2, saves.Length)
    let saved = saves.[0]
    Assert.Equal(int64 turn.Result.FinalPosition, saved.A)
    Assert.Equal(saved.A, saved.B)
    Assert.Equal(turn.Turn, saved.Turn)
    Assert.Equal(saved.A, saves.[1].A)
    Assert.Equal(0L, saves.[1].B)
    Assert.Equal(0UL, saves.[1].Turn)
    let stopped = events |> Array.find (fun e -> e.Kind = EventKind.Stopped)
    Assert.Equal((match turn.Result.StopReason with EndOfTurn -> 1L | TokenLimit -> 2L | ContextFull -> 3L | Cancelled -> 4L | Halted -> 5L), stopped.A)
    Assert.Equal(int64 turn.Result.PromptTokens, stopped.B)
    Assert.Equal(saved.A, stopped.C)
    // They are in the mind's event file too, after it is closed and reopened.
    (mind :> IDisposable).Dispose()
    use again = f.Mind "events"
    let onDisk = again.Events.ReadAll() |> Array.map _.Kind
    Assert.Equal<EventKind[]>(events |> Array.map _.Kind, onDisk.[.. events.Length - 1])

[<Fact>]
let ``turn clauses build the request a record builds, and allocate the same`` () =
    let said = (t0 + Duration.FromMinutes 3.0).InZone zone
    use cts = new CancellationTokenSource()
    let seen = Collections.Generic.List<int>()
    let onToken (t: GeneratedToken) = seen.Add t.Token
    let viaDsl =
        turn {
            says "ol\u00e1" said
            through "test"
            maxTokens 12
            sampling SamplingSettings.Greedy
            streaming onToken
            cancelledBy cts.Token
        }
    let byHand =
        { Text = "ol\u00e1"
          Client = "test"
          Said = said
          Settings = { GenerationSettings.Default with MaxNewTokens = 12; Sampling = SamplingSettings.Greedy }
          OnToken = Some onToken
          Cancellation = cts.Token }
    Assert.Equal(byHand.Text, viaDsl.Text)
    Assert.Equal(byHand.Client, viaDsl.Client)
    Assert.Equal(byHand.Said, viaDsl.Said)
    Assert.Equal(byHand.Settings, viaDsl.Settings)
    Assert.Equal(byHand.Cancellation, viaDsl.Cancellation)
    Assert.True(obj.ReferenceEquals(byHand.OnToken.Value, viaDsl.OnToken.Value))
    // The settings clause replaces them whole; later clauses refine them.
    let whole = turn { says "x" said; through "test"; maxTokens 3; settings GenerationSettings.Default; maxTokens 5 }
    Assert.Equal({ GenerationSettings.Default with MaxNewTokens = 5 }, whole.Settings)
    Assert.Throws<ArgumentException>(fun () -> turn { through "test"; maxTokens 3 } |> ignore) |> ignore
    Assert.Throws<ArgumentException>(fun () -> turn { says "x" said; maxTokens 3 } |> ignore) |> ignore
    // A turn built by clauses drives a conversation like one built by hand.
    use f = new Fixture(false)
    use mind = f.Mind "dsl"
    use model = f.Load 16
    use c = Conversation.Open(mind, model, f.Fingerprint, f.Options)
    let o = c.Turn(turn { says texts.[0] (request 0 "").Said; through "test"; maxTokens 6; sampling SamplingSettings.Greedy; streaming onToken })
    Assert.Equal(o.Result.GeneratedTokens, seen.Count)
    // Allocation: the request and one settings record, as building them by hand at best.
    let measure (f: unit -> TurnRequest) =
        f () |> ignore
        let before = GC.GetAllocatedBytesForCurrentThread()
        for _ in 1 .. 1000 do f () |> ignore
        GC.GetAllocatedBytesForCurrentThread() - before
    let viaClauses () = turn { says "x" said; through "test"; maxTokens 9; sampling SamplingSettings.Greedy; cancelledBy cts.Token }
    let viaRecords () =
        { Text = "x"
          Client = "test"
          Said = said
          Settings = { GenerationSettings.Default with MaxNewTokens = 9; Sampling = SamplingSettings.Greedy }
          OnToken = None
          Cancellation = cts.Token }
    Assert.Equal(measure viaRecords, measure viaClauses)

[<Fact>]
let ``an episode said while a turn generates joins the dialogue in journal order, live and reopened`` () =
    use f = new Fixture(false)
    // The template's clock is each turn's own: the third turn's here.
    let clock = ((request 2 "").Said.LocalDateTime).ToDateTimeUnspecified()
    use mind = f.Mind "during"
    let mutable during = 0UL
    let live, turns =
        use model = f.Load 16
        use c = Conversation.Open(mind, model, f.Fingerprint, f.Options)
        let first = c.Turn(request 0 texts.[0])
        // The person says something through another client while the second turn generates.
        let saying (_: GeneratedToken) =
            if during = 0UL then during <- mind.Say(EpisodeTests.person, "dito no meio", (t0 + Duration.FromMinutes 11.0).InZone zone)
        let second = c.Turn({ request 1 texts.[1] with OnToken = Some saying })
        Assert.True(second.Turn < during && during < second.Reply)
        let third = c.Turn(request 2 texts.[2])
        let expected = [| first.Turn; first.Reply; second.Turn; during; second.Reply; third.Turn; third.Reply |]
        Assert.Equal<uint64[]>(expected, Seq.toArray c.Shown)
        // The third reply is a chat's after exactly that dialogue.
        let dialogue = expected.[.. 4] |> Array.map mind.Episode |> List.ofArray
        Assert.Equal(replyAfter f dialogue clock texts.[2], third.Result.Text)
        Seq.toArray c.Shown, [ first; second; third ]
    use model = f.Load 16
    use c = Conversation.Open(mind, model, f.Fingerprint, f.Options)
    Assert.Equal<uint64[]>(live, Seq.toArray c.Shown)
    let fourth = c.Turn(request 3 texts.[3])
    Assert.Equal<uint64[]>(Array.append live [| fourth.Turn; fourth.Reply |], Seq.toArray c.Shown)
    Assert.Equal(3, turns.Length)
    Assert.Equal(Ok(), mind.Verify())

[<Fact>]
let ``a broken chain of Shown records is rebased by the next turn`` () =
    use f = new Fixture(false)
    let path, outcomes =
        use mind = f.Mind "broken"
        use model = f.Load 16
        use c = Conversation.Open(mind, model, f.Fingerprint, f.Options)
        let o = [ c.Turn(request 0 texts.[0]); c.Turn(request 1 texts.[1]) ]
        mind.Path, o
    // A Shown record intact on disk but invalid (its reply is no episode) in the chain.
    do
        match Llama3.Storage.Journal.Open(MindLayout.journal path) with
        | Ok j ->
            let bad = { Turn = outcomes.[1].Turn; Reply = 999UL; Clock = DateTime(2026, 1, 1); Rebase = false; Added = [||]; Removed = [||] }
            let b = Array.zeroCreate<byte> (ShownCodec.encodedSize bad)
            ShownCodec.encode (Span b) bad
            j.Append(MindRecord.Shown, ReadOnlySpan b) |> ignore
            // And a decision about no episode after it.
            let d = Array.zeroCreate<byte> DecisionCodec.Size
            DecisionCodec.encode (Span d) (Decision.Suppress 999UL) (Instant.FromUtc(2026, 1, 1, 0, 0))
            j.Append(MindRecord.Suppress, ReadOnlySpan d) |> ignore
            j.Commit() |> ignore
            (j :> IDisposable).Dispose()
        | Error e -> failwith $"%A{e}"
    let live =
        use mind = f.Mind "broken"
        use model = f.Load 16
        use c = Conversation.Open(mind, model, f.Fingerprint, f.Options)
        // The upkeep started at opening verifies what was committed since, finds both invalid
        // records, records each, and goes on past them.
        Llama3.Tests.TestWaits.forTask "the upkeep" c.Background
        let problems = mind.Events.Recent 1024 |> Array.filter (fun e -> e.Kind = EventKind.Verified && e.A = 0L)
        Assert.Equal(2, problems.Length)
        Assert.True(problems.[0].B > int64 outcomes.[1].Shown)
        Assert.Equal(problems.[0].B + 1L, problems.[1].B)
        Assert.Equal(mind.DurableLsn, mind.VerifiedLsn)
        // The chain cannot be trusted: nothing is assumed shown until the next turn shows it all.
        Assert.Empty c.Shown
        let third = c.Turn(request 2 texts.[2])
        let all = [| for o in outcomes do yield o.Turn; yield o.Reply |]
        Assert.Equal<uint64[]>(Array.append all [| third.Turn; third.Reply |], Seq.toArray c.Shown)
        let struct (_, payload) = mind.Record third.Shown
        match ShownCodec.decode (ReadOnlySpan payload) with
        | Ok shown ->
            Assert.True shown.Rebase
            Assert.Equal<uint64[]>(all, shown.Added)
        | Error e -> failwith e
        Seq.toArray c.Shown
    use mind = f.Mind "broken"
    use model = f.Load 16
    use c = Conversation.Open(mind, model, f.Fingerprint, f.Options)
    Assert.Equal<uint64[]>(live, Seq.toArray c.Shown)

[<Fact>]
let ``a message left unanswered is answered after reopening, as the uninterrupted turn`` () =
    use f = new Fixture(false)
    let refReplies, refFed, _ = uninterrupted f "reference"
    do
        use mind = f.Mind "pending"
        use model = f.Load 16
        use c = Conversation.Open(mind, model, f.Fingerprint, f.Options)
        Assert.Equal(ValueNone, c.Pending)
        Assert.Throws<InvalidOperationException>(fun () -> c.Answer(greedy 6) |> ignore) |> ignore
        c.Turn(request 0 texts.[0]) |> ignore
        use cancelled = new CancellationTokenSource()
        cancelled.Cancel()
        let stopped = c.Turn({ request 1 texts.[1] with Cancellation = cancelled.Token })
        Assert.Equal(stopped.Turn, (c.Pending |> ValueOption.map _.Lsn |> ValueOption.defaultValue 0UL))
    // Reopened (a new process): the message still waits, and is answered as it would have been.
    use mind = f.Mind "pending"
    use model = f.Load 16
    use c = Conversation.Open(mind, model, f.Fingerprint, f.Options)
    Assert.Equal(texts.[1], (c.Pending |> ValueOption.map _.Text |> ValueOption.defaultValue ""))
    let answered = c.Answer(greedy 6)
    Assert.Equal(ValueNone, c.Pending)
    Assert.Equal(refReplies.[1], answered.Result.Text)
    Assert.Equal(refFed.[1], answered.Result.PromptTokensFed)
    let rest = texts |> List.indexed |> List.skip 2 |> List.map (fun (i, t) -> c.Turn(request i t))
    Assert.Equal<string list>(refReplies |> List.skip 2, rest |> List.map _.Result.Text)
    Assert.Equal<int list>(refFed |> List.skip 2, rest |> List.map _.Result.PromptTokensFed)
    Assert.Equal(Ok(), mind.Verify())
    // A pending message that is suppressed waits no more, live and after reopening.
    use other = f.Mind "suppressed-pending"
    use c2 = Conversation.Open(other, model, f.Fingerprint, f.Options)
    use cancelled = new CancellationTokenSource()
    cancelled.Cancel()
    let stopped = c2.Turn({ request 0 "uma mensagem retirada" with Cancellation = cancelled.Token })
    Assert.True(c2.Pending.IsSome)
    other.Decide(Decision.Suppress stopped.Turn, t0 + Duration.FromDays 30.0) |> ignore
    other.Commit() |> ignore
    Assert.Equal(ValueNone, c2.Pending)
    Assert.Throws<InvalidOperationException>(fun () -> c2.Answer(greedy 6) |> ignore) |> ignore
    use again = Conversation.Open(other, model, f.Fingerprint, f.Options)
    Assert.Equal(ValueNone, again.Pending)

/// The template's clock is each turn's own: a header showing the date renders the same all day, so
/// a later turn of the same day feeds only what is new, and the first turn of another day renders
/// the new date (its header changed: everything from the first changed token is fed again). Each reply is a chat's
/// after the same dialogue under that turn's clock.
[<Fact>]
let ``the template's clock is the turn's own, and the cache keeps a header that does not change`` () =
    let dated =
        "{{ strftime_now('%Y-%m-%d') }}\n{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
        + "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
    use f = new Fixture(false, Some dated)
    use mind = f.Mind "clock"
    use model = f.Load 16
    use c = Conversation.Open(mind, model, f.Fingerprint, f.Options)
    let at (minutes: float) = (t0 + Duration.FromMinutes minutes).InZone zone
    let morning = c.Turn({ request 0 texts.[0] with Said = at 0.0 })
    let sameDay = c.Turn({ request 1 texts.[1] with Said = at 30.0 })
    let nextDay = c.Turn({ request 2 texts.[2] with Said = at (24.0 * 60.0) })
    Assert.Equal(morning.Result.PromptTokens, morning.Result.PromptTokensFed)
    Assert.True(sameDay.Result.PromptTokensFed < sameDay.Result.PromptTokens, "the same day keeps the cached header")
    // The next day keeps at most the part of the header the two dates share.
    let header = model.Tokenizer.Encode((at (24.0 * 60.0)).LocalDateTime.ToString("yyyy-MM-dd", Globalization.CultureInfo.InvariantCulture) + "\n")
    Assert.True(nextDay.Result.PromptTokens - nextDay.Result.PromptTokensFed < header.Length, "the next day renders a new header")
    // The next day's reply is a chat's after that dialogue under the next day's clock.
    let dialogue = [ morning.Turn; morning.Reply; sameDay.Turn; sameDay.Reply ] |> List.map mind.Episode
    Assert.Equal(replyAfter f dialogue ((at (24.0 * 60.0)).LocalDateTime.ToDateTimeUnspecified()) texts.[2], nextDay.Result.Text)

/// A message the conversation cannot show (the dialogue with it does not fit the context), or a turn
/// with settings out of range, is refused before anything is recorded: the mind holds nothing of
/// it, nothing is pending, and the next turn goes on as if it had never been sent.
[<Fact>]
let ``a message that cannot be shown is refused before it is recorded`` () =
    use f = new Fixture(false)
    use mind = f.Mind "too-long"
    use model = f.Load 16
    use c = Conversation.Open(mind, model, f.Fingerprint, f.Options)
    let first = c.Turn(request 0 texts.[0])
    // A suppression queued for the next Shown record survives the refused turns.
    mind.Decide(Decision.Suppress first.Reply, t0 + Duration.FromMinutes 5.0) |> ignore
    mind.Commit() |> ignore
    let last = mind.LastLsn
    let book = String.Join(" ", Array.init 3000 (fun i -> $"palavra%d{i}"))
    Assert.Throws<ContextOverflowException>(fun () -> c.Turn(request 1 book) |> ignore) |> ignore
    Assert.Throws<ArgumentOutOfRangeException>(fun () -> c.Turn({ request 1 texts.[1] with Settings = { (greedy 6) with MaxNewTokens = 0 } }) |> ignore) |> ignore
    Assert.Equal(last, mind.LastLsn)
    Assert.Equal(ValueNone, c.Pending)
    let second = c.Turn(request 1 texts.[1])
    Assert.Equal<uint64[]>([| first.Turn; second.Turn; second.Reply |], Seq.toArray c.Shown)
    Assert.True(second.Reply > 0UL)
    let struct (_, payload) = mind.Record second.Shown
    match ShownCodec.decode (ReadOnlySpan payload) with
    | Ok shown ->
        Assert.Equal<uint64[]>([| first.Turn |], shown.Added)
        Assert.Equal<uint64[]>([||], shown.Removed)
    | Error e -> failwith e

/// The shown dialogue comes back from the journal alone: with the episode table's snapshot gone
/// (a crash before closing), replaying the Shown records rebuilds what the last turn showed, and
/// the next turn feeds only its own message.
[<Fact>]
let ``the shown dialogue is rebuilt by replaying the Shown records without a snapshot`` () =
    use f = new Fixture(false)
    let outcomes =
        use mind = f.Mind "replay"
        use model = f.Load 16
        use c = Conversation.Open(mind, model, f.Fingerprint, f.Options)
        [ c.Turn(request 0 texts.[0]); c.Turn(request 1 texts.[1]) ]
    let path =
        use mind = f.Mind "replay"
        mind.Path
    File.Delete(MindLayout.snapshot path)
    use mind = f.Mind "replay"
    Assert.True(mind.Replayed > 0UL)
    use model = f.Load 16
    use c = Conversation.Open(mind, model, f.Fingerprint, f.Options)
    let expected = [| for o in outcomes do yield o.Turn; yield o.Reply |]
    Assert.Equal<uint64[]>(expected, Seq.toArray c.Shown)
    let third = c.Turn(request 2 texts.[2])
    Assert.True(third.Result.PromptTokensFed < third.Result.PromptTokens, "the session restored the cache")

/// A message another client said without committing it yet is the conversation's pending message
/// when it opens: opening makes what was appended durable, and the table's last row is read back.
[<Fact>]
let ``a conversation opened over an uncommitted message makes it durable and owes it an answer`` () =
    use f = new Fixture(false)
    use mind = f.Mind "uncommitted"
    use model = f.Load 16
    let first =
        use c = Conversation.Open(mind, model, f.Fingerprint, f.Options)
        c.Turn(request 0 texts.[0])
    let aside = mind.Say(EpisodeTests.person, "dito por outro cliente", (t0 + Duration.FromMinutes 20.0).InZone zone)
    Assert.True(mind.DurableLsn < aside)
    use c = Conversation.Open(mind, model, f.Fingerprint, f.Options)
    Assert.True(mind.DurableLsn >= aside)
    match c.Pending with
    | ValueSome e -> Assert.Equal(aside, e.Lsn)
    | ValueNone -> failwith "the uncommitted message is not pending"
    Assert.Equal<uint64[]>([| first.Turn; first.Reply |], Seq.toArray c.Shown)

/// The background work a conversation owns: when it opens and after each turn, the records
/// committed since the last verification are verified (each once), and after a turn the episode
/// table's snapshot is written when one is due; closing stops the work without an error.
[<Fact>]
let ``a conversation verifies what is committed and writes the table's snapshot when it is due`` () =
    use f = new Fixture(false)
    use mind = f.Mind "background"
    use model = f.Load 16
    use c = Conversation.Open(mind, model, f.Fingerprint, f.Options)
    let first = c.Turn(request 0 texts.[0])
    Llama3.Tests.TestWaits.forTask "the upkeep" c.Background
    Assert.Equal(mind.DurableLsn, mind.VerifiedLsn)
    // As many records as make a snapshot due.
    for i in 1 .. 70000 do mind.Decide(Decision.Touch(first.Turn, 1.0f), t0 + Duration.FromSeconds(float i)) |> ignore
    mind.Commit() |> ignore
    Assert.True mind.SnapshotDue
    let second = c.Turn(request 1 texts.[1])
    Llama3.Tests.TestWaits.forTask "the upkeep" c.Background
    Assert.Equal(mind.DurableLsn, mind.VerifiedLsn)
    Assert.False mind.SnapshotDue
    let snapshot = mind.Events.Recent 1024 |> Array.findBack (fun e -> e.Kind = EventKind.Snapshot)
    Assert.True(uint64 snapshot.A >= second.Shown)
    let verified = mind.Events.Recent 1024 |> Array.findBack (fun e -> e.Kind = EventKind.Verified)
    Assert.True(verified.C >= 70000L)
