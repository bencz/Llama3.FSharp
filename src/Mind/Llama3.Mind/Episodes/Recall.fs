namespace Llama3.Mind

open System
open NodaTime

/// A query over an episode table: the strongest episodes whose flags have none of Exclude, said in
/// [From, Until] (Unix seconds, inclusive; the table keeps seconds).
[<Struct>]
type RecallQuery =
    { Count: int
      Exclude: EpisodeFlags
      FromSeconds: int64
      UntilSeconds: int64 }

    /// Every episode: no count yet, nothing excluded, any time.
    static member Any = { Count = 0; Exclude = EpisodeFlags.None; FromSeconds = Int64.MinValue; UntilSeconds = Int64.MaxValue }

    /// The rows of <paramref name="table"/> the query selects, strongest first
    /// (EpisodeTable.Strongest).
    member q.Run(table: EpisodeTable) = table.Strongest(q.Count, q.Exclude, q.FromSeconds, q.UntilSeconds)

/// The <c>recall</c> computation expression: a query written as clauses, run over a table.
///
/// <code>recall mind.Table { strongest 6; excluding EpisodeFlags.Suppressed; saidBetween a b }</code>
///
/// Clauses compose in any order: excluding adds flags; each time clause narrows the interval.
/// The builder has only custom operations, so a query desugars into direct calls of the inline
/// members below (no closures): it costs what building the struct by hand costs.
[<Struct>]
type RecallBuilder(table: EpisodeTable) =
    member inline _.Yield(()) = RecallQuery.Any

    /// At most <paramref name="k"/> episodes.
    [<CustomOperation("strongest")>]
    member inline _.Strongest(q: RecallQuery, k: int) = { q with Count = k }

    /// None whose flags have any of <paramref name="flags"/>.
    [<CustomOperation("excluding")>]
    member inline _.Excluding(q: RecallQuery, flags: EpisodeFlags) = { q with Exclude = q.Exclude ||| flags }

    /// Said at or after <paramref name="from"/> and at or before <paramref name="until"/> (to the second).
    [<CustomOperation("saidBetween")>]
    member inline _.SaidBetween(q: RecallQuery, from: Instant, until: Instant) =
        { q with
            FromSeconds = max q.FromSeconds (from.ToUnixTimeSeconds())
            UntilSeconds = min q.UntilSeconds (until.ToUnixTimeSeconds()) }

    /// Said at or after <paramref name="from"/> (to the second).
    [<CustomOperation("saidSince")>]
    member inline _.SaidSince(q: RecallQuery, from: Instant) = { q with FromSeconds = max q.FromSeconds (from.ToUnixTimeSeconds()) }

    /// Said at or before <paramref name="until"/> (to the second).
    [<CustomOperation("saidUntil")>]
    member inline _.SaidUntil(q: RecallQuery, until: Instant) = { q with UntilSeconds = min q.UntilSeconds (until.ToUnixTimeSeconds()) }

    /// Runs the query: the rows, strongest first.
    member _.Run(q: RecallQuery) = q.Run table

/// The recall syntax.
[<AutoOpen>]
module RecallSyntax =
    /// <c>recall table { clauses }</c>: the rows of the table the clauses select.
    let recall (table: EpisodeTable) = RecallBuilder table
