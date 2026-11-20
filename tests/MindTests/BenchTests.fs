/// The cost ruler: the reference conversation is the same for a seed (its identity pinned), every
/// question comes after what it asks about, dates resolve against the messages that said them, the
/// zone follows the move, and the clock only moves forward; answers are scored by whole words
/// without case, accents or compatibility forms; a run interrupted mid-turn resumes where it stopped and gives the
/// uninterrupted run's replies, and rows the reports missed are rebuilt from the mind's events. The
/// recall measurement ranks every question and reruns on its mind.
module Llama3.Tests.BenchTests

open System
open System.IO
open System.Threading
open NodaTime
open Xunit
open Llama3
open Llama3.Core
open Llama3.Mind
open Llama3.Cli.Bench
open Llama3.Cli.Bench.ReferenceConversation
open Llama3.Tests.GgufWriter

[<Fact>]
let ``the reference conversation is fixed by its seed`` () =
    let a = build 300 0UL
    Assert.Equal<ScriptTurn[]>(a, build 300 0UL)
    // Pinned: a change to the story or the generator is a new script, made knowingly.
    Assert.Equal("ef615d8072b1cf92", identity a)
    Assert.NotEqual<string>(identity a, identity (build 300 1UL))
    Assert.NotEqual<string>(identity a, identity (build 301 0UL))
    Assert.Equal(300, a.Length)
    let tooFew = Assert.Throws<ArgumentException>(fun () -> build 50 0UL |> ignore)
    Assert.Contains("use at least", tooFew.Message)

[<Theory>]
[<InlineData(0UL, 300)>]
[<InlineData(7UL, 180)>]
[<InlineData(123456789UL, 500)>]
let ``every question comes after what it asks about, on a clock that only moves forward`` (seed: uint64, turns: int) =
    let script = build turns seed
    Assert.Equal<int[]>([| 0 .. turns - 1 |], script |> Array.map _.Index)
    for i in 1 .. script.Length - 1 do
        Assert.True(script.[i].Said.ToInstant() > script.[i - 1].Said.ToInstant(), $"turn %d{i}")
    let told = set [ Fact; Update; LateFact ]
    for t in script do
        match t.Kind with
        | Ask | History | When | Repeat ->
            Assert.True(t.Probe.IsSome)
            Assert.NotEmpty t.About
            for a in t.About do
                Assert.True(a < t.Index, $"turn %d{t.Index} asks about the later turn %d{a}")
                Assert.True(told.Contains script.[a].Kind)
        | Fact | Update | LateFact | Filler ->
            Assert.True(t.Probe.IsNone && t.About.IsEmpty)
    // Late facts are asked about three to five turns after they are told.
    for t in script |> Array.filter (fun t -> t.Kind = LateFact) do
        let asked = script |> Array.filter (fun q -> q.About = [ t.Index ])
        Assert.Single asked |> ignore
        Assert.InRange(asked.[0].Index - t.Index, 3, 5)
    // One question three times: once asked, twice repeated at the end.
    let repeats = script |> Array.filter (fun t -> t.Kind = Repeat)
    Assert.Equal(2, repeats.Length)
    Assert.Equal(3, script |> Array.filter (fun t -> t.Text = repeats.[0].Text) |> Array.length)
    Assert.Equal(Repeat, script.[script.Length - 1].Kind)
    // Updates come after the facts they change, histories after both.
    for t in script |> Array.filter (fun t -> t.Kind = History) do
        Assert.Equal(2, t.About.Length)
        Assert.Equal(Fact, script.[t.About.[0]].Kind)
        Assert.Equal(Update, script.[t.About.[1]].Kind)
    // The zone follows the move: Sao Paulo until the message that says it, Lisbon from it on.
    let moved = script |> Array.findIndex (fun t -> t.Text.Contains "I live in Lisbon now")
    for t in script do
        Assert.Equal((if t.Index < moved then "America/Sao_Paulo" else "Europe/Lisbon"), t.Said.Zone.Id)
    // The move opens a session: a later day on the new clock.
    let lisbon = script.[moved].Said.Zone
    Assert.True(script.[moved].Said.Date > script.[moved - 1].Said.ToInstant().InZone(lisbon).Date)
    // Every unrelated question differs from the others until all subjects were asked.
    let fillers = script |> Array.filter (fun t -> t.Kind = Filler) |> Array.map _.Text
    Assert.Equal(min fillers.Length 60, (Array.distinct fillers.[.. min fillers.Length 60 - 1]).Length)

[<Fact>]
let ``dates are asked for as the messages that told them resolve`` () =
    let script = build 300 0UL
    let whens = script |> Array.filter (fun t -> t.Kind = When)
    Assert.Equal(3, whens.Length)
    for q in whens do
        let told = script.[q.About.Head]
        let date = if told.Text.StartsWith "This morning" then told.Said.Date else told.Said.Date.PlusDays -1
        Assert.Equal<string list list>([ dateForms date ], q.Probe.Value.Expected)
        Assert.True(isRight $"It was on %s{(dateForms date).Head}, a good day." q.Probe.Value)
        Assert.False(isRight $"It was on %s{(dateForms (date.PlusDays 1)).Head}." q.Probe.Value)

[<Fact>]
let ``answers are scored by whole words, without case, accents or compatibility forms`` () =
    let p expected outdated =
        { Expected = expected |> List.map (fun (g: string) -> g.Split('|') |> List.ofArray); Outdated = outdated }
    Assert.True(isRight "You live in LISBOA now." (p [ "lisbon|lisboa" ] []))
    // Accents, ligatures and compatibility forms do not count.
    Assert.True(isRight "Voce mora em Lisb\u00f4a." (p [ "lisboa" ] []))
    Assert.True(isRight "a \ufb01ne day" (p [ "fine" ] []))
    Assert.True(isRight "\uff2c\uff29\uff33\uff22\uff2f\uff2e" (p [ "lisbon" ] []))
    Assert.True(isRight "S\u00c3O PAULO" (p [ "sao paulo" ] []))
    Assert.False(isRight "the bookshops" (p [ "bookshop" ] []))
    Assert.True(isRight "the bookshops" (p [ "bookshop*" ] []))
    Assert.False(isRight "a busy day" (p [ "bus" ] []))
    Assert.False(isRight "a minibus" (p [ "bus" ] []))
    Assert.False(isRight "the minibuses" (p [ "bus*" ] []))
    Assert.True(isRight "by bus, then by bike" (p [ "bus"; "cycl*|bike*" ] []))
    Assert.False(isRight "by bus only" (p [ "bus"; "cycl*|bike*" ] []))
    Assert.True(isRight "ninety-seven years" (p [ "97|ninety-seven" ] []))
    Assert.True(isRight "on August 14th" (p [ "14th of august|august 14|august 14th" ] []))
    Assert.False(isRight "on August 141" (p [ "august 14" ] []))
    Assert.True(mentionsOutdated "you used to live in Curitiba" (p [ "lisbon" ] [ "curitiba" ]))
    Assert.False(mentionsOutdated "Lisbon" (p [ "lisbon" ] [ "curitiba" ]))
    Assert.Equal("ola", normalize "\u00d3L\u00c1")
    // Word boundaries by Unicode data: letters of other scripts are inside words too.
    Assert.False(isRight "\u4e2dbus" (p [ "bus" ] []))
    Assert.True(isRight "\u4e2d bus" (p [ "bus" ] []))
    // A spacing mark (a Devanagari vowel sign) is inside the word it follows.
    Assert.False(isRight "\u0915\u092e\u093e" (p [ "\u0915\u092e" ] []))
    Assert.True(isRight "\u0915\u092e \u0939\u0948" (p [ "\u0915\u092e" ] []))

/// A run of the ruler over the synthetic model in <paramref name="out"/>.
let private runIn (modelPath: string) (out: string) (token: CancellationToken) =
    let options =
        { ModelOptions.Default with
            ExecutionMode = CpuOnly
            ContextLength = Some 256
            QuantizedCpuActivations = false
            CpuThreads = 2
            KvBlockSize = 16
            StepTokens = 8 }
    use model = Llama3.fromLoaded options (ModelLoader.load modelPath None LoadOptions.Default)
    let settings = { GenerationSettings.Default with MaxNewTokens = 6; Sampling = SamplingSettings.Greedy }
    ConversationBench.run model settings { Out = out; Turns = 300; ScriptSeed = 0UL } token

let private columns (line: string) = line.Split('\t')

[<Fact>]
let ``a run interrupted mid-turn resumes where it stopped and gives the uninterrupted replies`` () =
    let dir = Directory.CreateTempSubdirectory("llama3-bench-").FullName
    try
        let modelPath = writeModel dir "chat" (ReferenceModel.synthetic 41 GgmlType.Q8_0 false) 1
        // Uninterrupted: until the synthetic model's 256 tokens are full.
        let whole = Path.Combine(dir, "whole")
        Assert.Equal(0, runIn modelPath whole CancellationToken.None)
        // A crash mid-turn: the first message said and durable, no reply.
        let parts = Path.Combine(dir, "parts")
        let script = build 300 0UL
        do
            match Llama3.Mind.Mind.Open(Path.Combine(parts, "minds"), "bench", "reference") with
            | Ok m ->
                m.Say(EpisodeOrigin.Person ReferenceConversation.BenchClient, script.[0].Text, script.[0].Said) |> ignore
                m.Commit() |> ignore
                (m :> IDisposable).Dispose()
            | Error e -> failwith $"%A{e}"
        // A stop requested before the run: nothing is said or answered.
        use stop = new CancellationTokenSource()
        stop.Cancel()
        Assert.Equal(0, runIn modelPath parts stop.Token)
        Assert.Equal(1, File.ReadAllLines(Path.Combine(parts, "turns.tsv")).Length)
        // Resumed: the message is answered first, then the script goes on.
        Assert.Equal(0, runIn modelPath parts CancellationToken.None)
        let transcript (d: string) = File.ReadAllLines(Path.Combine(d, "transcript.tsv"))
        Assert.True((transcript whole).Length > 2)
        Assert.Equal<string[]>(transcript whole, transcript parts)
        // The same token counts; the first turn of the resumed run is marked.
        let rows (d: string) = File.ReadAllLines(Path.Combine(d, "turns.tsv")) |> Array.skip 1 |> Array.map columns
        Assert.Equal<string[][]>(rows whole |> Array.map (fun c -> c.[0..7]), rows parts |> Array.map (fun c -> c.[0..7]))
        Assert.Equal("1", (rows parts).[0].[13])
        Assert.All((rows parts).[1..], fun c -> Assert.Equal("", c.[13]))
        // The finish is why generation stopped; the cache holds the prompt and the reply.
        // The prompt is the whole rendered dialogue: it grows every turn, and past the first turn
        // most of it is already cached.
        let prompts = rows whole |> Array.map (fun c -> int c.[3])
        for k in 1 .. prompts.Length - 1 do
            Assert.True(prompts.[k] > prompts.[k - 1], $"turn %d{k}")
            Assert.True(prompts.[k] > int (rows whole).[k].[5], $"turn %d{k}")
        for c in rows whole do
            Assert.Contains(c.[7], [ "stop"; "length" ])
            if c.[7] = "length" then Assert.Equal("6", c.[6])
            Assert.True(int64 c.[10] > 0L && int64 c.[3] > 0)
        // Rows and transcript lines the reports lost (a crash after the commit, a torn last line)
        // are rebuilt from the mind's events, each report on its own.
        let turnsPath = Path.Combine(whole, "turns.tsv")
        let lines = File.ReadAllLines turnsPath
        let transcriptPath = Path.Combine(whole, "transcript.tsv")
        let said = File.ReadAllLines transcriptPath
        File.WriteAllText(turnsPath, String.Join("\n", lines.[.. lines.Length - 3]) + "\n" + lines.[lines.Length - 2].Substring(0, 5))
        Assert.Equal(0, runIn modelPath whole CancellationToken.None)
        let rebuilt = File.ReadAllLines turnsPath
        Assert.Equal(lines.Length, rebuilt.Length)
        for i in lines.Length - 2 .. lines.Length - 1 do
            Assert.Equal<string[]>((columns lines.[i]).[0..10], (columns rebuilt.[i]).[0..10])
            Assert.Equal("1", (columns rebuilt.[i]).[13])
        Assert.Equal<string[]>(said, File.ReadAllLines transcriptPath)
        File.WriteAllLines(transcriptPath, said.[.. said.Length - 2])
        Assert.Equal(0, runIn modelPath whole CancellationToken.None)
        Assert.Equal<string[]>(said, File.ReadAllLines transcriptPath)
        Assert.Equal<string[]>(rebuilt, File.ReadAllLines turnsPath)
        // Another script in the same directory is refused.
        use model = Llama3.fromLoaded { ModelOptions.Default with ExecutionMode = CpuOnly; ContextLength = Some 256 } (ModelLoader.load modelPath None LoadOptions.Default)
        Assert.Equal(2, ConversationBench.run model GenerationSettings.Default { Out = whole; Turns = 300; ScriptSeed = 9UL } CancellationToken.None)
    finally
        Directory.Delete(dir, true)

/// The recall metrics on hand-built similarities: ranks are pessimistic (a tie counts against the
/// fact), a fact without a vector is not found, the first fact decides recall at k and the
/// reciprocal rank, all10 needs every fact, and the thresholds count calibrated values; without a
/// calibration there are no threshold columns.
[<Fact>]
let ``recall metrics rank facts pessimistically and count calibrated thresholds`` () =
    let q1 = { RecallBench.Similarities = [| 0.9; 0.2; 0.95; 0.5 |]; RecallBench.Facts = [| 0 |] }
    let q2 = { RecallBench.Similarities = [| 0.4; 0.4; 0.4; nan; 0.1 |]; RecallBench.Facts = [| 1; 3 |] }
    let q3 = { RecallBench.Similarities = Array.init 12 (fun r -> 1.0 - float r / 100.0); RecallBench.Facts = [| 0; 11 |] }
    let c = EmbeddingCalibration.Create(0.0, 0.5, ValueNone, 100, 0)
    let m = RecallBench.score (ValueSome c) [| q1; q2; q3 |]
    // Ranks: q1 fact at 1 (0.95 above); q2 fact 1 at 2 (two ties), fact 3 not found; q3 fact 0 at 0, fact 11 at 11.
    Assert.Equal(3, m.Questions)
    Assert.Equal(1.0 / 3.0, m.At1, 12)
    Assert.Equal(1.0, m.At5, 12)
    Assert.Equal(1.0, m.At10, 12)
    Assert.Equal(1.0 / 3.0, m.All10, 12)
    Assert.Equal((1.0 / 2.0 + 1.0 / 3.0 + 1.0) / 3.0, m.Mrr, 12)
    // Calibrated: x <= 0.5 -> x, above -> 0.5 + (x - 0.5): the identity here.
    let facts = m.FactsAbove.Value
    let others = m.OthersAbove.Value
    // Facts: 0.9 (q1), 0.4 (q2), 1.0 and 0.89 (q3); five facts, one without a vector.
    Assert.Equal(3.0 / 5.0, facts.[0], 12)
    Assert.Equal(3.0 / 5.0, facts.[3], 12)
    Assert.Equal(2.0 / 5.0, facts.[4], 12)
    // Others >= 0.5: q1 0.95 and 0.5, q2 none, q3 rows 1..10 (0.99..0.90): 12 over three questions.
    Assert.Equal(12.0 / 3.0, others.[0], 12)
    // Others >= 0.9: q1 0.95, q3 0.99..0.90 (ten rows).
    Assert.Equal(11.0 / 3.0, others.[4], 12)
    let raw = RecallBench.score ValueNone [| q1; q2; q3 |]
    Assert.Equal(ValueNone, raw.FactsAbove)
    Assert.Equal(m.Mrr, raw.Mrr)
    // Nothing to rank.
    let empty = RecallBench.score (ValueSome c) [||]
    Assert.Equal(0, empty.Questions)
    Assert.Equal(0.0, empty.At1)
    Assert.Equal(0, RecallBench.messageRow 0 0)
    Assert.Equal(7, RecallBench.messageRow 0 7)
    Assert.Equal(14, RecallBench.messageRow 10 7)
    Assert.Equal(20, RecallBench.messageRow 10 10)
    Assert.Equal(23, RecallBench.messageRow 10 13)

/// A cost ruler's output for the tests: its script.tsv header and a mind with the first
/// <paramref name="said"/> messages, the first <paramref name="answered"/> of them answered.
let private fakeRuler (dir: string) (script: ScriptTurn[]) (turns: int) (said: int) (answered: int) =
    Directory.CreateDirectory dir |> ignore
    File.WriteAllLines(Path.Combine(dir, "script.tsv"), [| scriptHeader script turns 0UL |])
    match Mind.Open(Path.Combine(dir, "minds"), "bench", "reference") with
    | Ok mind ->
        use mind = mind
        for i in 0 .. said - 1 do
            mind.Say(EpisodeTests.person, script.[i].Text, script.[i].Said) |> ignore
            if i < answered then mind.Say(EpisodeTests.cortex, $"reply %d{i}", script.[i].Said.PlusMinutes 1) |> ignore
        mind.Commit() |> ignore
    | Error e -> failwith $"%A{e}"

let private measured (out: string) =
    match Mind.Open(Path.Combine(out, "minds"), "bench", "recall") with
    | Ok mind ->
        use mind = mind
        let all = Collections.Generic.List<Episode>()
        mind.Episodes(1UL, { new EpisodeVisitor() with
                               member _.Visit(e) =
                                   all.Add e
                                   true })
        all.ToArray()
    | Error e -> failwith $"%A{e}"

/// The recall measurement on a synthetic encoder: every question of the script is ranked, a second
/// run finds its mind whole, a ruler's replies join their messages (each message at the row
/// messageRow gives), a run stopped while saying is completed, and another script, other replies,
/// a missing ruler and a repeated embedder are refused without touching what exists.
[<Fact>]
let ``the recall measurement ranks every question and reruns on the same mind`` () =
    let root = Directory.CreateTempSubdirectory("llama3-recall-").FullName
    try
        let path, _ = SyntheticEncoder.writeEncoder root "recall" { SyntheticEncoder.EncoderSpec.Default with DType = GgmlType.Q8_0; Positions = 512 }
        let script = ReferenceConversation.build 300 0UL
        let out = Path.Combine(root, "out")
        let options: RecallBench.RecallOptions =
            { Out = out; Turns = 300; ScriptSeed = 0UL; Embedders = [ path ]; Replies = None; ModelOptions = ModelOptions.Default }
        Assert.Equal(0, RecallBench.run options)
        let lines = File.ReadAllLines(Path.Combine(out, "recall.tsv"))
        Assert.Equal(2, lines.Length)
        let header = columns lines.[0]
        let row = columns lines.[1]
        Assert.Equal(header.Length, row.Length)
        Assert.Equal("recall", row.[0])
        let questions = script |> Array.filter (fun t -> not t.About.IsEmpty) |> Array.length
        Assert.Equal(string questions, row.[1])
        for k in 5 .. row.Length - 1 do
            if row.[k] <> "-" then
                let v = Double.Parse(row.[k], Globalization.CultureInfo.InvariantCulture)
                Assert.True(v >= 0.0 && (header.[k].StartsWith "others" || v <= 1.0), $"%s{header.[k]} = %s{row.[k]}")
        Assert.Equal(0, RecallBench.run options)
        Assert.Equal<string[]>(script |> Array.map _.Text, measured out |> Array.map _.Text)
        // Another script on the same mind, and a repeated embedder: refused, the mind unchanged.
        Assert.Equal(2, RecallBench.run { options with Turns = 310 })
        Assert.Equal(2, RecallBench.run { options with Embedders = [ path; path ] })
        Assert.Equal(300, (measured out).Length)
        // A ruler's replies: each message at messageRow, its reply after it.
        let ruler = Path.Combine(root, "ruler")
        fakeRuler ruler script 300 40 37
        let withReplies = { options with Out = Path.Combine(root, "replies"); Replies = Some ruler }
        Assert.Equal(0, RecallBench.run withReplies)
        let episodes = measured withReplies.Out
        Assert.Equal(337, episodes.Length)
        for t in script do
            let e = episodes.[RecallBench.messageRow 37 t.Index]
            Assert.Equal(EpisodeOrigin.Person ReferenceConversation.BenchClient, e.Origin)
            Assert.Equal(t.Text, e.Text)
            if t.Index < 37 then
                // The ruler's reply, with its origin: the cortex that generated it.
                let r = episodes.[RecallBench.messageRow 37 t.Index + 1]
                Assert.Equal($"reply %d{t.Index}", r.Text)
                Assert.Equal(EpisodeTests.cortex, r.Origin)
        // The same mind without the replies (or with others) is another measurement.
        Assert.Equal(2, RecallBench.run { withReplies with Replies = None })
        // A run stopped while saying: what it said is completed.
        let partial = Path.Combine(root, "partial")
        match Mind.Open(Path.Combine(partial, "minds"), "bench", "recall") with
        | Ok mind ->
            use mind = mind
            for t in script.[.. 9] do mind.Say(EpisodeOrigin.Person ReferenceConversation.BenchClient, t.Text, t.Said) |> ignore
            mind.Commit() |> ignore
        | Error e -> failwith $"%A{e}"
        Assert.Equal(0, RecallBench.run { options with Out = partial })
        Assert.Equal(300, (measured partial).Length)
        // A ruler of another script, a ruler whose mind is not the script's, a missing ruler.
        let other = Path.Combine(root, "other")
        fakeRuler other (ReferenceConversation.build 300 1UL) 300 3 3
        Assert.Equal(2, RecallBench.run { options with Out = Path.Combine(root, "o1"); Replies = Some other })
        let forged = Path.Combine(root, "forged")
        fakeRuler forged script 300 0 0
        match Mind.Open(Path.Combine(forged, "minds"), "bench", "reference") with
        | Ok mind ->
            use mind = mind
            mind.Say(EpisodeTests.person, "not the script", ReferenceConversation.start) |> ignore
            mind.Commit() |> ignore
        | Error e -> failwith $"%A{e}"
        Assert.Equal(2, RecallBench.run { options with Out = Path.Combine(root, "o2"); Replies = Some forged })
        let missing = Path.Combine(root, "missing")
        Assert.Equal(2, RecallBench.run { options with Out = Path.Combine(root, "o3"); Replies = Some missing })
        Assert.False(Directory.Exists missing)
    finally
        Directory.Delete(root, true)

/// The command line of the benches: bench recall takes repeated --embedder and --replies, needs
/// --out and an embedder, refuses a prompt and generation flags; bench conversation takes neither
/// recall option.
[<Fact>]
let ``bench recall parses its options and refuses what it cannot mean`` () =
    match Llama3.Cli.Arguments.parse [| "bench"; "recall"; "--out"; "o"; "--embedder"; "a.gguf"; "--embedder"; "b.gguf"; "--replies"; "r"; "--turns"; "40" |] with
    | Ok(Llama3.Cli.Arguments.Run a) ->
        let b = a.Bench.Value
        Assert.Equal(Llama3.Cli.Arguments.Recall, b.Kind)
        Assert.Equal<string list>([ "a.gguf"; "b.gguf" ], b.Embedders)
        Assert.Equal(Some "r", b.Replies)
        Assert.Equal(Some "o", b.Out)
        Assert.Equal(40, b.Turns)
    | other -> failwith $"%A{other}"
    let refused (argv: string[]) (fragment: string) =
        match Llama3.Cli.Arguments.parse argv with
        | Error e -> Assert.Contains(fragment, e)
        | other -> failwith $"%A{argv} parsed as %A{other}"
    refused [| "bench"; "recall"; "--embedder"; "a.gguf" |] "needs --out"
    refused [| "bench"; "recall"; "--out"; "o" |] "--embedder"
    refused [| "bench"; "recall"; "--out"; "o"; "--embedder"; "a"; "hello" |] "no prompt"
    refused [| "bench"; "recall"; "--out"; "o"; "--embedder"; "a"; "--chat" |] "generates nothing"
    refused [| "bench"; "conversation"; "--out"; "o"; "--embedder"; "a" |] "--embedder"
    refused [| "bench"; "conversation"; "--out"; "o"; "--replies"; "r" |] "--replies"
    refused [| "bench"; "other" |] "bench recall"
