/// The cost ruler: the reference conversation run through a mind's Conversation, which shows the
/// whole dialogue every turn, measuring each turn from the mind's own events.
module Llama3.Cli.Bench.ConversationBench

open System
open System.Globalization
open System.IO
open System.Threading
open NodaTime
open Llama3
open Llama3.Core
open Llama3.Mind
open Llama3.Cli.Bench.ReferenceConversation

/// Where and what to run.
type BenchOptions =
    { /// The run's directory: the mind, the script and the reports.
      Out: string
      Turns: int
      ScriptSeed: uint64 }

/// Replies are dated a second after the message they answer: a fixed clock.
type private ScriptClock() =
    let mutable now = Instant.MinValue
    member _.Set(instant: Instant) = now <- instant + Duration.FromSeconds 1L
    interface IClock with
        member _.GetCurrentInstant() = now

/// A turn's time as ISO 8601 with its offset.
let private iso (said: ZonedDateTime) = NodaTime.Text.OffsetDateTimePattern.GeneralIso.Format(said.ToOffsetDateTime())

let private escape (text: string) =
    text.Replace("\\", "\\\\").Replace("\t", "\\t").Replace("\r", "\\r").Replace("\n", "\\n")

let private probeText (p: Probe) =
    String.Join("&", p.Expected |> List.map (fun g -> String.Join("|", g))), String.Join("|", p.Outdated)

/// The bytes of keys and values one token holds in the engine's caches (float32 pools).
let private kvBytesPerToken (model: Llama3Model) =
    let c = model.Config
    int64 c.NumLayers * 2L * int64 c.NumKvHeads * int64 c.HeadDim * 4L

let turnsHeader = "turn\tkind\tsaid\tprompt_tokens\tcached_tokens\tfed_tokens\tgenerated_tokens\tfinish\tttft_ms\tturn_ms\tkv_bytes\tprobe\toutdated\tresumed"

let transcriptHeader = "turn\tuser\treply"

/// One row of turns.tsv, from the events the mind recorded for a turn and the reply's text.
let row (script: ScriptTurn) (events: MindEvent[]) (reply: string) (bytesPerToken: int64) (resumed: bool) =
    let find kind = events |> Array.tryFindBack (fun e -> e.Kind = kind)
    let ms (d: Duration) = d.TotalMilliseconds.ToString("F1", CultureInfo.InvariantCulture)
    let cell (value: 'T option) (f: 'T -> string) = match value with Some v -> f v | None -> ""
    let first = find EventKind.FirstToken
    let ended = find EventKind.Ended
    let stopped = find EventKind.Stopped
    let probe, outdated =
        match script.Probe with
        | Some p -> (if isRight reply p then "right" else "wrong"), (if p.Outdated.IsEmpty then "" elif mentionsOutdated reply p then "yes" else "no")
        | None -> "", ""
    let finish (code: int64) =
        match code with
        | 1L -> "stop"
        | 2L -> "length"
        | 3L -> "context"
        | 4L -> "cancelled"
        | 5L -> "halted"
        | other -> string other
    String.Join(
        "\t",
        [| string script.Index
           string script.Kind
           iso script.Said
           cell stopped (fun e -> string e.B)
           cell (find EventKind.Shown) (fun e -> string e.B)
           cell ended (fun e -> string e.B)
           cell ended (fun e -> string e.A)
           cell stopped (fun e -> finish e.A)
           cell first (fun e -> ms e.Duration)
           cell ended (fun e -> ms e.Duration)
           cell stopped (fun e -> string (e.C * bytesPerToken))
           probe
           outdated
           (if resumed then "1" else "") |])

/// The complete rows of a report: a file without its header (missing, empty, torn while it was
/// created, or another file) is begun again; a last line torn by a crash is cut.
let private completeRows (path: string) (header: string) =
    let text = if File.Exists path then File.ReadAllText path else ""
    if not (text.StartsWith(header + "\n", StringComparison.Ordinal)) then
        File.WriteAllText(path, header + "\n")
        0
    else
        let whole = text.LastIndexOf '\n' + 1
        if whole < text.Length then File.WriteAllText(path, text.Substring(0, whole))
        let mutable lines = 0
        for i in 0 .. whole - 1 do
            if text.[i] = '\n' then lines <- lines + 1
        lines - 1

/// A run's directory holds another conversation.
exception private ScriptMismatch of string

/// Runs (or resumes) the reference conversation; returns the process exit code. A requested stop
/// takes effect between turns (a turn always finishes, so every recorded reply is whole).
let rec run (model: Llama3Model) (settings: GenerationSettings) (options: BenchOptions) (stop: CancellationToken) =
    try runChecked model settings options stop
    with ScriptMismatch message ->
        eprintfn $"error: %s{message}"
        2

and private runChecked (model: Llama3Model) (settings: GenerationSettings) (options: BenchOptions) (stop: CancellationToken) =
    let script = build options.Turns options.ScriptSeed
    Directory.CreateDirectory options.Out |> ignore
    let scriptPath = Path.Combine(options.Out, "script.tsv")
    let header = scriptHeader script options.Turns options.ScriptSeed
    if File.Exists scriptPath && File.ReadLines(scriptPath) |> Seq.head <> header then
        eprintfn $"error: %s{options.Out} holds another script; use another --out"
        2
    else
        if not (File.Exists scriptPath) then
            File.WriteAllLines(
                scriptPath,
                [| yield header
                   yield "turn\tkind\tsaid\ttext\texpected\toutdated\tabout"
                   for t in script do
                       let expected, outdated = match t.Probe with Some p -> probeText p | None -> "", ""
                       yield String.Join("\t", [| string t.Index; string t.Kind; iso t.Said; escape t.Text; expected; outdated; String.Join(",", t.About) |]) |])
        let root = Path.Combine(options.Out, "minds")
        match Mind.Open(root, "bench", "reference") with
        | Error e ->
            eprintfn $"error: the mind cannot be opened: %A{e}"
            1
        | Ok mind ->
            use mind = mind
            let fingerprint = ModelFingerprints.get root model.Info.SourceFiles model.Info.SourceStamps Environment.ProcessorCount
            let clock = ScriptClock()
            use conversation = Conversation.Open(mind, model, fingerprint, { ConversationOptions.Default with Clock = clock })
            // The mind is the truth: its user episodes are the turns said, its replies the turns
            // answered.
            let users = Collections.Generic.List<Episode>()
            let replies = Collections.Generic.List<Episode>()
            mind.Episodes(1UL, { new EpisodeVisitor() with
                                   member _.Visit(e) =
                                       (if e.Speaker = Speaker.User then users else replies).Add e
                                       true })
            let bytesPerToken = kvBytesPerToken model
            let turnsPath = Path.Combine(options.Out, "turns.tsv")
            let transcriptPath = Path.Combine(options.Out, "transcript.tsv")
            if users.Count > script.Length || Seq.exists2 (fun (u: Episode) (t: ScriptTurn) -> u.Text <> t.Text) users script then
                raise (ScriptMismatch $"the mind in %s{options.Out} holds turns that are not the script's")
            // Rows of turns answered before an interruption that a report missed, from the mind's
            // events grouped by turn in one pass.
            let rowsWritten = completeRows turnsPath turnsHeader
            let linesWritten = completeRows transcriptPath transcriptHeader
            if rowsWritten < replies.Count then
                let byTurn = Collections.Generic.Dictionary<uint64, Collections.Generic.List<MindEvent>>()
                let first = users.[rowsWritten].Lsn
                for e in mind.Events.ReadAll() do
                    if e.Turn >= first then
                        match byTurn.TryGetValue e.Turn with
                        | true, l -> l.Add e
                        | _ -> byTurn.[e.Turn] <- Collections.Generic.List [ e ]
                for i in rowsWritten .. replies.Count - 1 do
                    let turnEvents = match byTurn.TryGetValue users.[i].Lsn with | true, l -> l.ToArray() | _ -> Array.empty
                    File.AppendAllText(turnsPath, row script.[i] turnEvents replies.[i].Text bytesPerToken true + "\n")
            for i in linesWritten .. replies.Count - 1 do
                File.AppendAllText(transcriptPath, $"%d{i}\t%s{escape users.[i].Text}\t%s{escape replies.[i].Text}\n")
            let take (index: int) (outcome: TurnOutcome) (resumed: bool) =
                let turnEvents = mind.Events.Recent 64 |> Array.filter (fun e -> e.Turn = outcome.Turn)
                let reply = outcome.Result.Text
                File.AppendAllText(turnsPath, row script.[index] turnEvents reply bytesPerToken resumed + "\n")
                File.AppendAllText(transcriptPath, $"%d{index}\t%s{escape script.[index].Text}\t%s{escape reply}\n")
                let ended = turnEvents |> Array.tryFindBack (fun e -> e.Kind = EventKind.Ended)
                let first = turnEvents |> Array.tryFindBack (fun e -> e.Kind = EventKind.FirstToken)
                let probe =
                    match script.[index].Probe with
                    | Some p -> if isRight reply p then " probe right" else " probe wrong"
                    | None -> ""
                eprintfn
                    $"turn %d{index} %A{script.[index].Kind}: prompt %d{outcome.Result.PromptTokens} tok, fed %d{outcome.Result.PromptTokensFed}, generated %d{outcome.Result.GeneratedTokens}, first token %.0f{(first |> Option.map (fun e -> e.Duration.TotalMilliseconds) |> Option.defaultValue 0.0)} ms, turn %.1f{(ended |> Option.map (fun e -> e.Duration.TotalSeconds) |> Option.defaultValue 0.0)} s%s{probe}"
            eprintfn $"reference conversation %s{identity script}: %d{script.Length} turns, %d{replies.Count} answered before this run"
            let mutable index = replies.Count
            let mutable resumed = users.Count > 0
            let mutable stopped = false
            try
                // A turn said but not answered (a crash mid-turn) is answered first.
                match conversation.Pending with
                | ValueSome e when not stop.IsCancellationRequested && index < script.Length && e.Text = script.[index].Text ->
                    clock.Set(script.[index].Said.ToInstant())
                    let outcome = conversation.Answer settings
                    if outcome.Reply = 0UL then stopped <- true
                    else
                        take index outcome resumed
                        resumed <- false
                        index <- index + 1
                | _ -> ()
                while not stopped && index < script.Length && not stop.IsCancellationRequested do
                    let t = script.[index]
                    clock.Set(t.Said.ToInstant())
                    let outcome =
                        conversation.Turn(
                            { Text = t.Text
                              Client = BenchClient
                              Said = t.Said
                              Settings = settings
                              OnToken = None
                              Cancellation = CancellationToken.None })
                    if outcome.Reply = 0UL then stopped <- true
                    else
                        take index outcome resumed
                        resumed <- false
                        index <- index + 1
                if index = script.Length then eprintfn "the reference conversation is complete"
                else eprintfn $"stopped before turn %d{index}; run again to resume"
                0
            with :? ContextOverflowException as e ->
                eprintfn $"the conversation filled the context at turn %d{index}: %s{e.Message}"
                0
