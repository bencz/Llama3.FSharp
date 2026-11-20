/// The recall measurement (llama3 bench recall): the reference conversation's messages, embedded by
/// each embedder, with every question ranked against what was said before it; the answers are
/// the turns that told what each question asks about (ScriptTurn.About).
module Llama3.Cli.Bench.RecallBench

open System
open System.Collections.Generic
open System.IO
open Llama3
open Llama3.Core
open Llama3.Mind
open Llama3.Cli.Bench.ReferenceConversation

/// What the recall measurement runs on.
type RecallOptions =
    { Out: string
      Turns: int
      ScriptSeed: uint64
      /// Embedding models (GGUF): an encoder (architecture bert) or an embedding model of the
      /// engine. Each file once.
      Embedders: string list
      /// A cost ruler's output (bench conversation) whose replies join the messages they answer.
      Replies: string option
      /// How the engine's embedding models run.
      ModelOptions: ModelOptions }

/// Calibrated thresholds reported.
let thresholds = [| 0.5; 0.6; 0.7; 0.8; 0.9 |]

/// One question as ranked: the similarity of the question to every episode said before it (NaN
/// for an episode with no vector) and the rows of the episodes that told what it asks about.
[<Struct>]
type RankedQuestion = { Similarities: float[]; Facts: int[] }

/// The metrics over the questions.
type RecallMetrics =
    { Questions: int
      /// Questions with a fact in the first k (1, 5, 10), and with all their facts in the first 10.
      At1: float
      At5: float
      At10: float
      All10: float
      /// Mean reciprocal rank of the first fact.
      Mrr: float
      /// Per threshold, with a calibration: the share of facts calibrated at or above it, and the
      /// mean count per question of other episodes at or above it.
      FactsAbove: float[] voption
      OthersAbove: float[] voption }

/// The metrics of <paramref name="questions"/>. A fact's rank is pessimistic: the count of the
/// other episodes at or above its similarity (a tie counts against it), so the result does not
/// depend on any sort order; a fact without a vector is not found. The thresholds compare the
/// calibrated similarity (no threshold columns without a calibration). O(facts x rows) per question.
let score (calibration: EmbeddingCalibration voption) (questions: RankedQuestion[]) : RecallMetrics =
    let mutable at1, at5, at10, all10, mrr, facts = 0, 0, 0, 0, 0.0, 0
    let factsAbove = Array.zeroCreate<int> thresholds.Length
    let othersAbove = Array.zeroCreate<int> thresholds.Length
    for q in questions do
        let s = q.Similarities
        let isFact = HashSet<int>(q.Facts)
        facts <- facts + isFact.Count
        let rankOf (f: int) =
            let v = s.[f]
            if Double.IsNaN v then Int32.MaxValue
            else
                let mutable above = 0
                for r in 0 .. s.Length - 1 do
                    if r <> f && s.[r] >= v then above <- above + 1
                above
        let ranks = [| for f in isFact -> rankOf f |]
        let first = if ranks.Length = 0 then Int32.MaxValue else Array.min ranks
        if first < 1 then at1 <- at1 + 1
        if first < 5 then at5 <- at5 + 1
        if first < 10 then at10 <- at10 + 1
        if first < Int32.MaxValue then mrr <- mrr + 1.0 / float (first + 1)
        if ranks.Length > 0 && ranks |> Array.forall (fun r -> r < 10) then all10 <- all10 + 1
        match calibration with
        | ValueSome c ->
            for r in 0 .. s.Length - 1 do
                if not (Double.IsNaN s.[r]) then
                    let v = c.Apply s.[r]
                    let fact = isFact.Contains r
                    for k in 0 .. thresholds.Length - 1 do
                        if v >= thresholds.[k] then
                            if fact then factsAbove.[k] <- factsAbove.[k] + 1 else othersAbove.[k] <- othersAbove.[k] + 1
        | ValueNone -> ()
    let n = float (max 1 questions.Length)
    let calibrated (values: int[]) (over: float) =
        match calibration with
        | ValueSome _ -> ValueSome(values |> Array.map (fun c -> float c / over))
        | ValueNone -> ValueNone
    { Questions = questions.Length
      At1 = float at1 / n
      At5 = float at5 / n
      At10 = float at10 / n
      All10 = float all10 / n
      Mrr = mrr / n
      FactsAbove = calibrated factsAbove (float (max 1 facts))
      OthersAbove = calibrated othersAbove n }

/// The row of turn <paramref name="turn"/>'s message when the first <paramref name="replies"/>
/// messages are each followed by their reply.
let messageRow (replies: int) (turn: int) = turn + min turn replies

/// Why a run stops: the exit code and the message.
exception private Refused of code: int * message: string

/// The replies of a cost ruler's output, in turn order, as its mind holds them (with their origin,
/// the cortex that generated them): its script.tsv must be this script's, and its mind's messages
/// the script's.
let private rulerReplies (dir: string) (script: ScriptTurn[]) (options: RecallOptions) =
    let scriptPath = Path.Combine(dir, "script.tsv")
    if not (File.Exists scriptPath) then raise (Refused(2, $"%s{dir} is not a cost ruler's output (no script.tsv)"))
    if File.ReadLines scriptPath |> Seq.head <> scriptHeader script options.Turns options.ScriptSeed then
        raise (Refused(2, $"the ruler in %s{dir} ran another script (use its --turns and --script-seed)"))
    if not (Directory.Exists(Path.Combine(dir, "minds"))) then raise (Refused(2, $"the ruler in %s{dir} has no mind"))
    match Mind.Open(Path.Combine(dir, "minds"), "bench", "reference") with
    | Error e -> raise (Refused(1, $"the ruler's mind in %s{dir} cannot be opened: %A{e}"))
    | Ok mind ->
        use mind = mind
        let users = List<Episode>()
        let replies = List<Episode>()
        mind.Episodes(1UL, { new EpisodeVisitor() with
                               member _.Visit(e) =
                                   (if e.Speaker = Speaker.User then users else replies).Add e
                                   true })
        if users.Count = 0 then raise (Refused(2, $"the ruler in %s{dir} has said nothing"))
        if users.Count > script.Length || replies.Count > users.Count
           || Seq.exists2 (fun (u: Episode) (t: ScriptTurn) -> u.Text <> t.Text) users script then
            raise (Refused(2, $"the mind of the ruler in %s{dir} holds turns that are not the script's"))
        replies.ToArray()

/// The mind of the measurement: every message of the script at its date, said through the bench's
/// client, each of the first replies a minute after its message, from the cortex that generated it.
/// What it holds must begin the same sequence (a run stopped while saying it is completed); anything
/// else is another run's and refused.
let private measurementMind (root: string) (script: ScriptTurn[]) (replies: Episode[]) =
    let expected =
        [| for t in script do
               yield struct (EpisodeOrigin.Person BenchClient, t.Text, t.Said)
               if t.Index < replies.Length then
                   yield struct (replies.[t.Index].Origin, replies.[t.Index].Text, t.Said.PlusMinutes 1) |]
    match Mind.Open(root, "bench", "recall") with
    | Error e -> raise (Refused(1, $"the measurement mind cannot be opened: %A{e}"))
    | Ok mind ->
        try
            let held = List<Episode>()
            mind.Episodes(1UL, { new EpisodeVisitor() with
                                   member _.Visit(e) =
                                       held.Add e
                                       true })
            let matches (i: int) =
                let struct (origin, text, _) = expected.[i]
                held.[i].Origin = origin && held.[i].Text = text
            if held.Count > expected.Length || not (Seq.forall matches (seq { 0 .. held.Count - 1 })) then
                raise (Refused(2, $"%s{root} holds another measurement (another script or other replies); use another --out"))
            for i in held.Count .. expected.Length - 1 do
                let struct (origin, text, said) = expected.[i]
                mind.Say(origin, text, said) |> ignore
            mind.Commit() |> ignore
            mind
        with _ ->
            (mind :> IDisposable).Dispose()
            reraise ()

/// Loads an embedder: an encoder for GGUF architecture bert, otherwise an embedding model.
let private loadEmbedder (options: ModelOptions) (path: string) : IEmbedder * IDisposable =
    if EncoderLoader.isEncoder path then
        let e = EncoderEmbedder.Load path
        e :> IEmbedder, e :> IDisposable
    else
        let m = Llama3.load options path
        m :> IEmbedder, m :> IDisposable

/// Every question ranked against the episodes said before it, by the view's stored vectors.
/// The query of a message: the stored vectors of all its passages.
let private queryOf (view: EmbeddingView) (row: int) =
    match view.Passages row with
    | ValueSome(struct (first, n)) when n > 0 ->
        let vectors = Array.init n (fun i -> view.Vector(first + i))
        if vectors |> Array.forall _.IsSome then ValueSome(vectors |> Array.map _.Value) else ValueNone
    | _ -> ValueNone

/// An episode's similarity to a query: the best of its passages' to any of the query's (NaN with
/// none).
let private episodeSimilarity (view: EmbeddingView) (query: float32[][]) (row: int) =
    match view.Passages row with
    | ValueSome(struct (first, n)) when n > 0 ->
        let mutable best = Double.NegativeInfinity
        for p in first .. first + n - 1 do
            for part in query do
                match view.Similarity(part, p) with
                | ValueSome c when c > best -> best <- c
                | _ -> ()
        best
    | _ -> nan

let private rank (view: EmbeddingView) (script: ScriptTurn[]) (replies: int) =
    [| for q in script do
           if not q.About.IsEmpty then
               let row = messageRow replies q.Index
               let similarities =
                   match queryOf view row with
                   | ValueSome query -> Array.init row (episodeSimilarity view query)
                   | ValueNone -> Array.create row nan
               yield { Similarities = similarities; Facts = [| for i in q.About -> messageRow replies i |] } |]

/// How much the signatures lose: for every question, the share of the 10 passages said before it
/// that Nearest finds with its default candidates (40, by Hamming distance) among the 10 it finds
/// with every passage a candidate (the exact ranking), averaged over the questions.
let private candidateOverlap (view: EmbeddingView) (script: ScriptTurn[]) (replies: int) =
    let shares =
        [| for q in script do
               if not q.About.IsEmpty then
                   match queryOf view (messageRow replies q.Index) with
                   | ValueSome query ->
                       let before = { RecallQuery.Any with Count = 10; UntilSeconds = q.Said.ToInstant().ToUnixTimeSeconds() - 1L }
                       let exact = view.Nearest(query, before, max 10 view.PassageCount) |> Array.map _.Passage |> set
                       if not exact.IsEmpty then
                           let found = view.Nearest(query, before) |> Array.filter (fun n -> exact.Contains n.Passage)
                           yield float found.Length / float exact.Count
                   | ValueNone -> () |]
    if shares.Length = 0 then nan else Array.average shares

/// The report's lines: a header and one row per embedder (its file name, calibration and metrics).
let private report (results: (string * EmbeddingCalibration voption * RecallMetrics * float) list) =
    let f (x: float) = x.ToString("0.000", Globalization.CultureInfo.InvariantCulture)
    [ yield
          "embedder\tquestions\trandom\trandom_p90\treply\tat1\tat5\tat10\tall10\tmrr\thamming10\t"
          + String.Join("\t", thresholds |> Array.map (fun t -> $"facts>=%s{f t}\tothers>=%s{f t}"))
      for name, calibration, m, overlap in results ->
          let anchors =
              match calibration with
              | ValueSome c -> [| f c.Random; f c.RandomP90; (match c.Reply with ValueSome r -> f r | ValueNone -> "-") |]
              | ValueNone -> [| "-"; "-"; "-" |]
          let column (values: float[] voption) (k: int) = match values with ValueSome v -> f v.[k] | ValueNone -> "-"
          String.Join(
              "\t",
              [| yield name
                 yield string m.Questions
                 yield! anchors
                 yield! [| m.At1; m.At5; m.At10; m.All10; m.Mrr; overlap |] |> Array.map f
                 for k in 0 .. thresholds.Length - 1 do
                     yield column m.FactsAbove k
                     yield column m.OthersAbove k |]) ]

/// Runs the measurement; returns the process exit code.
let run (options: RecallOptions) =
    try
        let paths = options.Embedders |> List.map Path.GetFullPath
        if List.distinct paths <> paths then raise (Refused(2, "an --embedder is given twice"))
        let script = build options.Turns options.ScriptSeed
        let replies =
            match options.Replies with
            | Some dir -> rulerReplies dir script options
            | None -> Array.empty
        Directory.CreateDirectory options.Out |> ignore
        let root = Path.Combine(options.Out, "minds")
        use mind = measurementMind root script replies
        let results =
            [ for path in paths ->
                let embedder, owner = loadEmbedder options.ModelOptions path
                use _ = owner
                let fingerprint = ModelFingerprints.get root [| path |] [| FileStamp.Of path |] Environment.ProcessorCount
                let view = EmbeddingView.Open(mind, embedder, fingerprint, EmbeddingFormat.Float16)
                let sw = Diagnostics.Stopwatch.StartNew()
                let embedded = view.CatchUp()
                let name = Path.GetFileNameWithoutExtension path
                eprintfn $"%s{name}: %d{embedded} episodes embedded in %.1f{sw.Elapsed.TotalSeconds} s"
                let calibration = view.Calibrate()
                name, calibration, score calibration (rank view script replies.Length), candidateOverlap view script replies.Length ]
        let lines = report results
        File.WriteAllLines(Path.Combine(options.Out, "recall.tsv"), lines)
        for l in lines do printfn "%s" l
        0
    with Refused(code, message) ->
        eprintfn $"error: %s{message}"
        code
