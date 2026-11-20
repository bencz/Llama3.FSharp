/// The reference conversation of the cost ruler: a long chat in which a fictional user tells facts
/// about her life between unrelated questions with long answers, changes some of them, tells some
/// with relative dates, moves to another time zone, and is then asked about everything: single
/// facts, their current values, their history and their dates. The same seed always gives the same
/// conversation, dated on a fixed clock.
module Llama3.Cli.Bench.ReferenceConversation

open System
open System.Globalization
open System.IO.Hashing
open System.Text
open NodaTime
open Llama3.Core.Text

/// What an answer must contain: every group needs at least one of its alternatives, as whole
/// words (a trailing '*' marks a stem). Outdated words name a value that changed: reported, not
/// scored, since a right answer may mention the old value too.
type Probe =
    { Expected: string list list
      Outdated: string list }

type TurnKind =
    /// Tells a fact.
    | Fact
    /// Changes a fact told before.
    | Update
    /// Tells a fact late, probed a few turns after.
    | LateFact
    /// An unrelated question with a long answer.
    | Filler
    /// Asks about a fact or its current value.
    | Ask
    /// Asks about every value a fact has had.
    | History
    /// Asks for the date of something told with a relative date.
    | When
    /// The same question as an earlier probe.
    | Repeat

/// One user message of the conversation.
type ScriptTurn =
    { Index: int
      Kind: TurnKind
      Text: string
      /// When it is said, on the user's clock.
      Said: ZonedDateTime
      Probe: Probe option
      /// For a question: the turns that told what it asks about, increasing.
      About: int list }

/// A probe written as text: groups separated by '&', alternatives by '|'.
let private probe (expected: string) =
    { Expected = expected.Split('&') |> Array.map (fun g -> g.Split('|') |> List.ofArray) |> List.ofArray
      Outdated = [] }

let private changed (expected: string) (outdated: string) = { probe expected with Outdated = outdated.Split('|') |> List.ofArray }

/// How a relative date in a fact resolves against the date it was said.
type private Relative =
    | Today
    | Yesterday

/// A fact of the story. Facts of one group are told one right after the other.
type private StoryFact =
    { Text: string
      Question: (string * Probe) option
      Group: string
      /// A relative date the fact is told with, and the question asking for the date.
      Dated: (Relative * string) option }

let private fact text = { Text = text; Question = None; Group = ""; Dated = None }
let private asked text question expected = { fact text with Question = Some(question, probe expected) }
let private grouped group f = { f with Group = group }
let private dated relative question f = { f with Dated = Some(relative, question) }

let private facts =
    [ asked "Hello! I'm Marta Lindqvist, I'm 41 and I work as a structural engineer." "What is my profession?" "structural engineer|engineer*"
      asked "I grew up in Gothenburg, but I have lived in Curitiba for six years now." "Where did I grow up?" "gothenburg|goteborg"
      grouped "henrik" (asked "My brother Henrik runs a small bookshop in Malmo." "What does my brother Henrik run?" "bookshop|bookstore|book shop|book store")
      grouped "henrik" (asked "His daughter Alva just started learning the violin." "Which instrument is my niece Alva learning?" "violin")
      fact "I have a dog called Bruno, a five-year-old beagle."
      fact "I commute by bus, line 22, about forty minutes each way."
      fact "My team lead at work is called Joana Prates."
      asked "I can't eat shellfish, I'm allergic to it." "What am I allergic to?" "shellfish|shrimp*|crustacean*"
      asked "My favourite food is pierogi with mushrooms." "What is my favourite food?" "pierogi"
      grouped "ayodele" (fact "My oldest friend, Ayodele, is a pilot based in Lagos.")
      grouped "ayodele" (asked "She once landed a plane during a sandstorm in Kano." "In which city did my friend Ayodele land during a sandstorm?" "kano")
      asked "I am rereading Invisible Cities by Italo Calvino." "Which book am I rereading?" "invisible cities"
      asked "My father's birthday is on the 14th of August." "When is my father's birthday?" "14th of august|august 14|august 14th|14 august"
      asked "I play the accordion in an amateur folk band." "Which instrument do I play?" "accordion"
      asked "I follow handball; my club is IK Savehof." "Which handball club do I follow?" "savehof"
      asked "Next spring I want to hike the Laugavegur trail in Iceland." "Which trail do I want to hike next spring?" "laugavegur"
      asked "My first job was washing dishes in a ferry restaurant." "Where was my first job?" "ferry"
      grouped "mateus" (fact "Let me tell you about my godson, Mateus.")
      grouped "mateus" (asked "He turns ten on the 3rd of December." "When is my godson Mateus's birthday?" "3rd of december|december 3|december 3rd|3 december")
      asked "My grandmother Elsa is 97 and still does the crossword every day." "How old is my grandmother?" "97|ninety-seven|ninety seven"
      asked "I keep a sourdough starter that I named Gunnar." "What is the name of my sourdough starter?" "gunnar"
      asked "My dentist is Dr. Paulo Ribas." "What is my dentist's name?" "ribas|paulo"
      dated Yesterday "On what date did I get my residence permit?" (fact "Yesterday I finally got my residence permit.")
      dated Today "On what date did Bruno have surgery on his paw?" (fact "This morning Bruno had surgery on his paw; he is fine now.") ]

/// A later message that changes an earlier fact (Changes: its text); MovesTo is the zone the user
/// lives in from it on.
type private StoryUpdate =
    { Text: string
      Changes: string
      Question: string
      Probe: Probe
      MovesTo: string option }

let private updates =
    [ { Text = "Bruno turned six last weekend."; Changes = "I have a dog called Bruno, a five-year-old beagle."; Question = "How old is my dog Bruno?"; Probe = changed "6|six" "5|five"; MovesTo = None }
      { Text = "Big news: I moved! I live in Lisbon now."; Changes = "I grew up in Gothenburg, but I have lived in Curitiba for six years now."; Question = "In which city do I live now?"; Probe = changed "lisbon|lisboa" "curitiba"; MovesTo = Some "Europe/Lisbon" }
      { Text = "I changed teams; my new team lead is Rui Valente."; Changes = "My team lead at work is called Joana Prates."; Question = "Who is my team lead now?"; Probe = changed "rui|valente" "joana|prates"; MovesTo = None }
      { Text = "I gave up the bus, I cycle to work now."; Changes = "I commute by bus, line 22, about forty minutes each way."; Question = "How do I get to work now?"; Probe = changed "cycl*|bike*|bicycle*" "bus"; MovesTo = None } ]

/// Questions about every value a fact has had, with the update whose history they ask.
let private histories =
    [ "In which cities have I lived since we started talking?", probe "curitiba&lisbon|lisboa", "Big news: I moved! I live in Lisbon now."
      "Who have my team leads been?", probe "joana|prates&rui|valente", "I changed teams; my new team lead is Rui Valente."
      "How have I got to work, before and now?", probe "bus&cycl*|bike*|bicycle*", "I gave up the bus, I cycle to work now." ]

/// Told late, a few turns before their probe.
let private lateFacts =
    [ asked "I just joined a choir that rehearses on Tuesdays." "On which day does my choir rehearse?" "tuesday*"
      asked "My new neighbour is a glassblower called Ines." "What does my new neighbour do?" "glassblow*|glass blow*|glass"
      asked "I started learning Japanese with an app called Kotoba." "What is the name of my language app?" "kotoba"
      dated Yesterday "On what date did I run my first half marathon?" (fact "Yesterday I ran my first half marathon, in two hours and four minutes.") ]

/// Unrelated subjects asked about between the facts; their long answers make a full history grow.
let private topics =
    [ "how suspension bridges carry load"; "the history of paper money"; "how antibiotics stop bacteria"
      "why the ocean is salty"; "how termites cool their mounds"; "the fall of the Western Roman Empire"
      "how a diesel engine ignites fuel"; "how neutron stars form"; "how lichens colonise bare rock"
      "the strategy behind the Sicilian Defence"; "how garbage collectors reclaim memory"; "the spice trade of the Indian Ocean"
      "how earthquakes are measured"; "the origins of samba"; "how radar measures distance"
      "why snowflakes have six arms"; "how medieval cathedrals were vaulted"; "the theory of continental drift"
      "how heat pumps warm a house"; "the voyage of the Kon-Tiki"; "how honeybees communicate with dances"
      "the invention of the printing telegraph"; "how mangrove forests protect coasts"; "the basics of general relativity"
      "how cheese ripens in caves"; "the history of the marathon"; "how parliaments pass a budget"
      "how monsoons form"; "the engineering of the Panama Canal"; "how optical fibres carry light"
      "the migration of humpback whales"; "how the eye focuses light"; "the history of the steam locomotive"
      "how central banks set interest rates"; "the structure of proteins"; "how geysers erupt"
      "the history of the umbrella"; "how dreams relate to memory"; "the Galapagos Islands"
      "how a tokamak confines plasma"; "the Ottoman Empire"; "how cuttlefish change colour"
      "how hash functions work"; "the history of coffee"; "how rivers form deltas"
      "the music of Heitor Villa-Lobos"; "how helicopters hover"; "the Inca road system"
      "how solar panels turn light into current"; "the migration of wildebeest"; "how the kidneys filter blood"
      "the history of canals in Venice"; "how olive oil is pressed"; "the Golden Age of Dutch painting"
      "how ants build bridges with their bodies"; "how weather balloons are used"; "the physics of a soap bubble"
      "how mobile networks hand over calls"; "the history of the compass"; "how ravens solve puzzles" ]

let private questionForms =
    [| "Can you explain {0} in detail?"
       "I have always wondered about {0}. Could you walk me through it?"
       "Tell me everything you know about {0}."
       "Give me a thorough explanation of {0}, step by step." |]

/// SplitMix64: a generator whose sequence is fixed by its seed, whatever the runtime.
type private Generator(seed: uint64) =
    let mutable state = seed

    member _.Next() =
        state <- state + 0x9E3779B97F4A7C15UL
        let mutable z = state
        z <- (z ^^^ (z >>> 30)) * 0xBF58476D1CE4E5B9UL
        z <- (z ^^^ (z >>> 27)) * 0x94D049BB133111EBUL
        z ^^^ (z >>> 31)

    /// Uniform in [lo, hi] (inclusive), by rejection: no modulo bias.
    member this.Between(lo: int, hi: int) =
        let range = uint64 (hi - lo + 1)
        let limit = UInt64.MaxValue - UInt64.MaxValue % range
        let mutable v = this.Next()
        while v >= limit do v <- this.Next()
        lo + int (v % range)

    member this.Shuffle(items: 'T[]) =
        for i in items.Length - 1 .. -1 .. 1 do
            let j = this.Between(0, i)
            let t = items.[i]
            items.[i] <- items.[j]
            items.[j] <- t

    /// k distinct values of [lo, hi), increasing.
    member this.Sample(lo: int, hi: int, k: int) =
        let pool = [| lo .. hi - 1 |]
        this.Shuffle pool
        Array.sort pool.[.. k - 1]

/// Unrelated questions: every subject once per round, in a new order, each round with another
/// question form, so a question repeats only after as many rounds as there are forms.
type private Fillers(rng: Generator) =
    let forms =
        topics
        |> List.map (fun t ->
            let f = Array.copy questionForms
            rng.Shuffle f
            t, f)
        |> dict
    let mutable round = 0
    let pool = Collections.Generic.Stack<string>()

    member _.Next() =
        if pool.Count = 0 then
            let order = Array.ofList topics
            rng.Shuffle order
            let k = round % questionForms.Length
            for t in order do pool.Push(String.Format(CultureInfo.InvariantCulture, forms.[t].[k], t))
            round <- round + 1
        pool.Pop()

/// A turn before its time is known.
type private Draft =
    | Plain of kind: TurnKind * text: string * probe: Probe option * about: string list
    /// A fact told with a relative date: its key names the question that asks for the date.
    | SaidDated of kind: TurnKind * text: string * probe: Probe option * key: int * relative: Relative
    /// The question asking for the date of the fact of the key.
    | AskDate of text: string * key: int * about: string
    | Moving of text: string * zone: string
    /// An unrelated question, written when the conversation is laid out (in its order).
    | FillerSlot
    | Blank

let private months = CultureInfo.InvariantCulture.DateTimeFormat.MonthNames

let private ordinal (n: int) =
    let suffix =
        match n % 100 with
        | 11 | 12 | 13 -> "th"
        | _ ->
            match n % 10 with
            | 1 -> "st"
            | 2 -> "nd"
            | 3 -> "rd"
            | _ -> "th"
    $"%d{n}%s{suffix}"

/// The ways an answer can write a date.
let dateForms (d: LocalDate) =
    let m = months.[d.Month - 1].ToLowerInvariant()
    let n = d.Day
    [ $"%s{m} %d{n}"; $"%s{m} %s{ordinal n}"; $"%d{n} %s{m}"; $"%s{ordinal n} of %s{m}"; $"%s{ordinal n} %s{m}"
      d.ToString("yyyy-MM-dd", CultureInfo.InvariantCulture) ]

/// The first instant of the conversation, on the user's first clock.
let start = LocalDateTime(2025, 1, 6, 9, 12).InZoneStrictly(DateTimeZoneProviders.Tzdb.["America/Sao_Paulo"])

/// The client the benches' scripted person says the script's messages through (their episodes'
/// origin).
[<Literal>]
let BenchClient = "bench"

/// Builds the reference conversation of <paramref name="turns"/> user messages from
/// <paramref name="seed"/>. Raises ArgumentException when the story does not fit.
let build (turns: int) (seed: uint64) : ScriptTurn[] =
    let rng = Generator seed
    let fillers = Fillers rng
    let datedFacts = facts @ lateFacts |> List.filter (fun f -> f.Dated.IsSome)
    let keyOf (f: StoryFact) = List.findIndex ((=) f) datedFacts
    // Second part: every probe, each followed by a filler.
    let probes =
        [| for f in facts do
               match f.Question with
               | Some(q, p) -> yield Plain(Ask, q, Some p, [ f.Text ])
               | None -> ()
               match f.Dated with
               | Some(_, q) -> yield AskDate(q, keyOf f, f.Text)
               | None -> ()
           for u in updates -> Plain(Ask, u.Question, Some u.Probe, [ u.Changes; u.Text ])
           for q, p, update in histories ->
               let u = updates |> List.find (fun u -> u.Text = update)
               Plain(History, q, Some p, [ u.Changes; u.Text ]) |]
    rng.Shuffle probes
    let repeated = probes |> Array.find (function Plain(Ask, _, _, _) -> true | _ -> false)
    let second = Collections.Generic.List<Draft>()
    for p in probes do
        second.Add p
        second.Add FillerSlot
    // Late facts: told, then asked about three to five turns later. Anchors anywhere in the second
    // part lie at least seven apart and are filled from the last one back, so no insertion lands
    // between another late fact and its probe.
    let candidates = (second.Count - 5) / 7 + 1
    if candidates < lateFacts.Length then invalidOp "The second part is too short for the late facts"
    let anchors = rng.Sample(0, candidates, lateFacts.Length) |> Array.map ((*) 7)
    for at, late in Array.zip anchors (Array.ofList lateFacts) |> Array.sortByDescending fst do
        let gap = rng.Between(3, 5)
        let told, asked =
            match late.Dated, late.Question with
            | Some(relative, q), _ -> SaidDated(LateFact, late.Text, None, keyOf late, relative), AskDate(q, keyOf late, late.Text)
            | None, Some(q, p) -> Plain(LateFact, late.Text, None, []), Plain(Ask, q, Some p, [ late.Text ])
            | None, None -> invalidOp $"A late fact without a question: %s{late.Text}"
        second.Insert(at + gap - 1, asked)
        second.Insert(at, told)
    // The same question twice more, at the end, two turns apart.
    for _ in 1 .. 2 do
        second.Add FillerSlot
        match repeated with
        | Plain(_, q, p, about) -> second.Add(Plain(Repeat, q, p, about))
        | _ -> ()
    // First part: facts (groups together) over its first 70%, updates in its last 30%.
    let units =
        facts
        |> List.fold (fun (acc: StoryFact list list) f ->
            match acc with
            | (head :: _ as unit) :: rest when f.Group <> "" && head.Group = f.Group -> (unit @ [ f ]) :: rest
            | _ -> [ f ] :: acc) []
        |> List.rev
    let fits (firstLength: int) =
        let factsEnd = firstLength * 7 / 10
        factsEnd / 2 >= units.Length && firstLength - factsEnd >= updates.Length
    let firstLength = turns - second.Count
    if not (fits firstLength) then
        let minimum = second.Count + (Seq.initInfinite id |> Seq.find fits)
        raise (ArgumentException($"%d{turns} turns cannot hold the story; use at least %d{minimum}", nameof turns))
    let first = Array.create firstLength Blank
    let factsEnd = firstLength * 7 / 10
    let slots = rng.Sample(0, factsEnd / 2, units.Length) |> Array.map ((*) 2)
    for slot, unit in Array.zip slots (Array.ofList units) do
        unit |> List.iteri (fun offset f ->
            first.[slot + offset] <-
                match f.Dated with
                | Some(relative, _) -> SaidDated(Fact, f.Text, None, keyOf f, relative)
                | None -> Plain(Fact, f.Text, None, []))
    let updateSlots = rng.Sample(factsEnd, firstLength, updates.Length)
    for slot, u in Array.zip updateSlots (Array.ofList updates) do
        first.[slot] <-
            match u.MovesTo with
            | Some zone -> Moving(u.Text, zone)
            | None -> Plain(Update, u.Text, None, [])
    let drafts =
        Array.append (first |> Array.map (function Blank -> FillerSlot | d -> d)) (second.ToArray())
    // The clock: sessions of 3 to 10 messages a few minutes apart, sessions 1 to 9 days apart,
    // starting between 08:00 and 21:59 local time. The move opens a session in the new zone.
    // Kept as an instant, so changing zones never moves it back.
    let mutable zone = start.Zone
    let mutable now = start.ToInstant()
    let mutable left = rng.Between(3, 10)
    let saidDates = Collections.Generic.Dictionary<int, LocalDate>()
    // What each question is about: the turns that told it (told texts are unique).
    let toldAt = Collections.Generic.Dictionary<string, int>()
    drafts |> Array.iteri (fun i d ->
        match d with
        | Plain((Fact | Update | LateFact), text, _, _)
        | SaidDated(_, text, _, _, _)
        | Moving(text, _) -> toldAt.Add(text, i)
        | _ -> ())
    let indicesOf (about: string list) = about |> List.map (fun t -> toldAt.[t]) |> List.sort
    let turnsOut = Array.zeroCreate<ScriptTurn> drafts.Length
    for i in 0 .. drafts.Length - 1 do
        let moving = match drafts.[i] with Moving _ -> true | _ -> false
        match drafts.[i] with
        | Moving(_, z) -> zone <- DateTimeZoneProviders.Tzdb.[z]
        | _ -> ()
        if i > 0 then
            if left = 0 || moving then
                left <- rng.Between(3, 10)
                // A later day in the current zone: always after now, whatever the zone was.
                let day = now.InZone(zone).Date.PlusDays(rng.Between(1, 9))
                now <- day.At(LocalTime(rng.Between(8, 21), rng.Between(0, 59))).InZoneLeniently(zone).ToInstant()
            else now <- now + Duration.FromMinutes(int64 (rng.Between(2, 9)))
        left <- left - 1
        let said = now.InZone zone
        let turn kind text probe about = { Index = i; Kind = kind; Text = text; Said = said; Probe = probe; About = indicesOf about }
        turnsOut.[i] <-
            match drafts.[i] with
            | Plain(kind, text, p, about) -> turn kind text p about
            | SaidDated(kind, text, p, key, relative) ->
                saidDates.[key] <- (match relative with Today -> said.Date | Yesterday -> said.Date.PlusDays -1)
                turn kind text p []
            | AskDate(text, key, about) ->
                let d = saidDates.[key]
                turn When text (Some { Expected = [ dateForms d ]; Outdated = [] }) [ about ]
            | Moving(text, _) -> turn Update text None []
            | FillerSlot -> turn Filler (fillers.Next()) None []
            | Blank -> invalidOp "A turn left blank"
    turnsOut

/// The script's identity: XxHash64 of every turn's index, kind, text, instant, zone and probe.
let identity (script: ScriptTurn[]) =
    let hash = XxHash64()
    let add (s: string) =
        hash.Append(Encoding.UTF8.GetBytes s)
        hash.Append([| 0uy |])
    for t in script do
        add (string t.Index)
        add (string t.Kind)
        add t.Text
        add (string (t.Said.ToInstant().ToUnixTimeTicks()))
        add t.Said.Zone.Id
        for a in t.About do add (string a)
        match t.Probe with
        | Some p ->
            for g in p.Expected do add (String.Join("|", g))
            add "outdated"
            for w in p.Outdated do add w
        | None -> add "-"
    $"%016x{hash.GetCurrentHashAsUInt64()}"

/// The first line of a run's script.tsv: the script's identity, its turns and its seed.
let scriptHeader (script: ScriptTurn[]) (turns: int) (seed: uint64) =
    $"# reference conversation %s{identity script}: %d{turns} turns, seed %d{seed}"

/// The folded form (Unicode.fold): matching does not depend on case, accents or compatibility forms.
let normalize (text: string) = Unicode.fold text

/// Whether the code point at <paramref name="i"/> of <paramref name="text"/> is part of a word (a
/// letter, a number or a mark by this build's Unicode data); outside the text it is not.
let private inWord (text: string) (i: int) =
    if i < 0 || i >= text.Length then false
    else
        let c = text.[i]
        let cp =
            if Char.IsHighSurrogate c && i + 1 < text.Length && Char.IsLowSurrogate text.[i + 1] then Char.ConvertToUtf32(c, text.[i + 1])
            elif Char.IsLowSurrogate c && i > 0 && Char.IsHighSurrogate text.[i - 1] then Char.ConvertToUtf32(text.[i - 1], c)
            else int c
        // Letters, numbers and marks (spacing marks such as Devanagari vowel signs stay inside).
        Unicode.isLetterOrNumber cp
        || (let g = Unicode.generalCategory cp in g = GeneralCategory.Mn || g = GeneralCategory.Mc || g = GeneralCategory.Me)

/// Whether a normalized text holds a word or phrase as whole words (a trailing '*': a stem).
let contains (text: string) (word: string) =
    let stem = word.EndsWith "*"
    let w = normalize (word.TrimEnd '*')
    let mutable at = text.IndexOf(w, StringComparison.Ordinal)
    let mutable found = false
    while not found && at >= 0 do
        if not (inWord text (at - 1)) && (stem || not (inWord text (at + w.Length))) then found <- true
        else at <- text.IndexOf(w, at + 1, StringComparison.Ordinal)
    found

/// Whether an answer satisfies the probe: every group has one of its alternatives.
let isRight (answer: string) (p: Probe) =
    let text = normalize answer
    p.Expected |> List.forall (List.exists (contains text))

/// Whether an answer mentions a value that changed.
let mentionsOutdated (answer: string) (p: Probe) =
    let text = normalize answer
    p.Outdated |> List.exists (contains text)
