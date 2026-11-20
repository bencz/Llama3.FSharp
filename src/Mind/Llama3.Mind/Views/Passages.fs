namespace Llama3.Mind

open System
open System.Collections.Generic
open Llama3.Core.Text

/// The passages of a text: the spans (UTF-16 offsets, start inclusive, end exclusive) an embedder
/// takes one at a time, so a long text is reached by every part of it instead of by its first
/// tokens. Spans follow the text's sentences (UAX #29): consecutive sentences are joined while their
/// token counts add up to at most the budget; a sentence over the budget is cut at its word
/// boundaries the same way, and a stretch with no boundary inside the budget (a long word, a run of
/// symbols) is cut by halving its length until it fits. Spans cover the text in order without gaps
/// or overlaps, except that a span made only of white space, or one whose pieces give no token, is
/// left out; a text with nothing else has no passage. A text's tokens are not always the sum of its
/// pieces' (a tokenizer can merge across the joint), so every span of more than one piece is counted
/// again whole, and one over the budget is cut at its middle piece until each part fits: every span
/// is within the budget by its own count (a single code point over the budget excepted). Each
/// sentence, word or halved piece is counted once and each span once more in the plain case, so the
/// work is O(n log n) in the text's length.
module Passages =

    /// The spans of <paramref name="text"/> whose token counts (by <paramref name="count"/>, which
    /// counts the tokens an embedder takes for a piece of text) are at most
    /// <paramref name="budget"/>, joined in order.
    let split (text: string) (count: string -> int) (budget: int) : struct (int * int)[] =
        if budget < 1 then raise (ArgumentOutOfRangeException(nameof budget, budget, "At least one token"))
        let spans = List<struct (int * int)>()
        // The span being built: its pieces' ends (each piece starts where the previous one ends,
        // the first at start) and its token count by the pieces.
        let mutable start = 0
        let mutable stop = 0
        let mutable tokens = 0
        let ends = List<int>()
        let counts = List<int>()
        /// Emits the pieces [lo, hi) of the span (lo's start at a): whole when it is one piece or
        /// its own count fits, else halved at its middle piece. A span of no token is left out.
        let rec emit (a: int) (lo: int) (hi: int) =
            let b = ends.[hi - 1]
            let n = if hi - lo = 1 then counts.[lo] else count (text.Substring(a, b - a))
            if hi - lo = 1 || n <= budget then
                if n > 0 && not (String.IsNullOrWhiteSpace(text.Substring(a, b - a))) then spans.Add(struct (a, b))
            else
                let mid = lo + (hi - lo) / 2
                emit a lo mid
                emit ends.[mid - 1] mid hi
        let flush () =
            if stop > start && tokens > 0 then emit start 0 ends.Count
            start <- stop
            tokens <- 0
            ends.Clear()
            counts.Clear()
        /// Appends the piece [a, b) of n tokens: to the span when it fits, else as a new span.
        let add (a: int) (b: int) (n: int) =
            if tokens > 0 && tokens + n > budget then flush ()
            if tokens = 0 then
                start <- a
                ends.Clear()
                counts.Clear()
            stop <- b
            ends.Add b
            counts.Add n
            tokens <- tokens + n
        /// A stretch with no boundary that fits: halves until each half fits.
        let rec halve (a: int) (b: int) =
            let n = count (text.Substring(a, b - a))
            // One code point is never cut, even over the budget.
            let single = b - a <= 1 || (b - a = 2 && Char.IsHighSurrogate text.[a] && Char.IsLowSurrogate text.[a + 1])
            if n <= budget || single then add a b n
            else
                // Never inside a surrogate pair: the middle moves to the pair's start, or past it.
                let mutable mid = a + (b - a) / 2
                if Char.IsLowSurrogate text.[mid] && Char.IsHighSurrogate text.[mid - 1] then
                    mid <- if mid - 1 > a then mid - 1 else mid + 1
                halve a mid
                halve mid b
        for struct (s0, length) in Segmentation.sentences text do
            let s1 = s0 + length
            let n = count (text.Substring(s0, length))
            if n <= budget then add s0 s1 n
            else
                // The sentence by its words; the stretches between word segments join the next word.
                flush ()
                start <- s0
                stop <- s0
                let boundaries = Segmentation.wordBoundaries(text.AsSpan(s0, s1 - s0))
                for i in 0 .. boundaries.Length - 2 do
                    let w0 = s0 + boundaries.[i]
                    let w1 = s0 + boundaries.[i + 1]
                    let m = count (text.Substring(w0, w1 - w0))
                    if m <= budget then add w0 w1 m else halve w0 w1
                flush ()
        flush ()
        spans.ToArray()
