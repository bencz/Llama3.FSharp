namespace Llama3.Mind

open System

/// A piecewise-linear map from one embedder's cosine to a calibrated score, so one threshold means
/// the same with every embedder: the mean cosine of random pairs of episodes (a passage of each)
/// maps to 0, their 90th percentile to 0.5, the mean cosine of a user message and the reply that
/// follows it to 0.75 (when it lies between the 90th percentile and 1; otherwise that anchor is
/// left out), and 1 to 1. Between anchors the map is linear; below the mean the first segment goes
/// on, down to -1; it is 1 at and above 1. The calibrated values of the anchors are part of the
/// definition, the same for every embedder. Invariant (checked by Create): -1 &lt;= Random &lt;
/// RandomP90 &lt; 1 and RandomP90 &lt; Reply &lt; 1, so the map rises everywhere.
[<Sealed>]
type EmbeddingCalibration private (random: float, p90: float, reply: float voption, pairs: int, replies: int) =
    /// Mean cosine of random pairs of episodes (a passage of each).
    member _.Random = random
    /// Their 90th percentile.
    member _.RandomP90 = p90
    /// Mean cosine of a user message and its reply, when it is an anchor.
    member _.Reply = reply
    /// Random pairs and message-reply pairs sampled.
    member _.Pairs = pairs
    member _.Replies = replies

    /// A calibration from its anchors; a reply that is not between the 90th percentile and 1 is
    /// left out. ArgumentException unless -1 &lt;= random &lt; p90 &lt; 1.
    static member Create(random: float, p90: float, reply: float voption, pairs: int, replies: int) =
        if not (random >= -1.0 && random < p90 && p90 < 1.0) then
            invalidArg (nameof p90) $"The anchors must rise: random %g{random}, 90th percentile %g{p90}"
        let reply = match reply with ValueSome r when r > p90 && r < 1.0 -> ValueSome r | _ -> ValueNone
        EmbeddingCalibration(random, p90, reply, pairs, replies)

    /// The calibrated score of <paramref name="cosine"/>.
    member _.Apply(cosine: float) =
        let segment (x0: float) (y0: float) (x1: float) (y1: float) (x: float) = y0 + (x - x0) * (y1 - y0) / (x1 - x0)
        if Double.IsNaN cosine then nan
        elif cosine >= 1.0 then 1.0
        elif cosine <= p90 then max -1.0 (segment random 0.0 p90 0.5 cosine)
        else
            match reply with
            | ValueSome r when cosine <= r -> segment p90 0.5 r 0.75 cosine
            | ValueSome r -> segment r 0.75 1.0 1.0 cosine
            | ValueNone -> segment p90 0.5 1.0 1.0 cosine

    override _.Equals(other: obj) =
        match other with
        | :? EmbeddingCalibration as c -> c.Random = random && c.RandomP90 = p90 && c.Reply = reply && c.Pairs = pairs && c.Replies = replies
        | _ -> false

    override _.GetHashCode() = HashCode.Combine(random, p90, reply, pairs, replies)

    override _.ToString() = $"calibration (random %g{random}, 90th %g{p90}, reply %A{reply}, %d{pairs} pairs, %d{replies} replies)"


/// A passage of an episode: the episode's row and LSN, the passage's span in the episode's text
/// (UTF-16 offsets, end exclusive), and which of its episode's passages it is.
[<Struct>]
type PassageInfo = { Row: int; Lsn: uint64; Start: int; End: int; Part: int; Parts: int }

/// A passage a view found near a query: the passage, its episode and span, the similarity of its
/// stored vector to the query, and the Hamming distance of its signature to the query's.
[<Struct>]
type Neighbor = { Passage: int; Row: int; Lsn: uint64; Start: int; End: int; Similarity: float; Distance: int }

/// How an embedding view stores vectors.
type EmbeddingFormat =
    /// One signed byte per component and a scale per vector (maximum magnitude / 127).
    | Int8 = 1
    /// One IEEE half per component.
    | Float16 = 2
