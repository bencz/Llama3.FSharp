/// The cost ruler: the reference conversation is the same for a seed (its identity pinned), every
/// question comes after what it asks about, dates resolve against the messages that said them, the
/// zone follows the move, and the clock only moves forward; answers are scored by whole words
/// without case, accents or compatibility forms; a run interrupted mid-turn resumes where it stopped and gives the
/// uninterrupted run's replies, and rows the reports missed are rebuilt from the mind's events.
module Llama3.Tests.BenchTests

open System
open System.IO
open System.Threading
open NodaTime
open Xunit
open Llama3
open Llama3.Core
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
                m.Say(Llama3.Mind.Speaker.User, script.[0].Text, script.[0].Said) |> ignore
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
