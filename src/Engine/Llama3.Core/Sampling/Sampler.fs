namespace Llama3.Core

open System
open System.Collections.Generic

type SamplingSettings =
    { /// 0 = greedy argmax (the only strategy of the original llama3.cu).
      Temperature: float32
      /// Keep the K most likely tokens (0 = disabled).
      TopK: int
      /// Nucleus threshold (1 = disabled).
      TopP: float32
      /// Drop tokens whose probability is below MinP x p(max) (0 = disabled).
      MinP: float32
      /// CTRL-style penalty applied to recently generated tokens (1 = disabled).
      RepetitionPenalty: float32
      RepetitionWindow: int
      Seed: int option }

    static member Greedy =
        { Temperature = 0.0f
          TopK = 0
          TopP = 1.0f
          MinP = 0.0f
          RepetitionPenalty = 1.0f
          RepetitionWindow = 64
          Seed = None }

    /// The model-independent default (llama.cpp's sampler defaults); a model's own
    /// recommendation comes from its general.sampling.* metadata.
    static member Default =
        { SamplingSettings.Greedy with
            Temperature = 0.8f
            TopK = 40
            TopP = 0.95f
            MinP = 0.05f }

/// Stateful sampler (owns the RNG and scratch buffers; not thread-safe). Steady state allocates
/// nothing per token: candidates are unique 64-bit ranks in a reused array, sorted as integers.
/// NaN logits are never drawn; infinite ones take the softmax's limit (equally likely, the rest
/// never); a row with no logit above -inf gives its argmax.
[<Sealed>]
type Sampler(settings: SamplingSettings) =
    let rng = match settings.Seed with Some s -> Random(s) | None -> Random()
    let seen = HashSet<int>()
    let heap = PriorityQueue<int, uint64>()
    /// Candidates as rank keys (rankOf): a plain ascending sort is descending logits, ties to the
    /// lower id; the id is the low 32 bits.
    let mutable order = Array.empty<uint64>
    let mutable probs = Array.empty<float>

    let ensure (n: int) =
        if order.Length < n then
            order <- Array.zeroCreate n
            probs <- Array.zeroCreate n

    /// The rank of token <paramref name="id"/> with logit <paramref name="logit"/> (not NaN): the
    /// logit's bits mapped to an order-preserving unsigned key and complemented (larger logits
    /// first), then the id (lower ids first among equal logits). Keys are unique.
    static let rankOf (logit: float32) (id: int) =
        // -0 is +0 (as every comparison takes it), so their ties go to the lower id too.
        let bits = match BitConverter.SingleToUInt32Bits logit with 0x80000000u -> 0u | b -> b
        let ascending = if bits &&& 0x80000000u <> 0u then ~~~bits else bits ||| 0x80000000u
        (uint64 (~~~ascending) <<< 32) ||| uint64 (uint32 id)

    /// Index of the largest value; ties resolve to the lowest index (same as sample_argmax in C).
    /// NaN ranks below every number (index 0 when every value is NaN).
    static member Argmax(logits: ReadOnlySpan<float32>) =
        if logits.IsEmpty then invalidArg (nameof logits) "No logits to choose from"
        let mutable best = 0
        let mutable bestValue = logits.[0]
        for i in 1 .. logits.Length - 1 do
            if logits.[i] > bestValue || (Single.IsNaN bestValue && not (Single.IsNaN logits.[i])) then
                best <- i
                bestValue <- logits.[i]
        best

    member _.Settings = settings

    /// Samples the next token. <paramref name="logits"/> may be modified in place (penalties).
    member _.Sample(logits: float32[], history: IReadOnlyList<int>) : int =
        if settings.RepetitionPenalty <> 1.0f && history.Count > 0 then
            seen.Clear()
            let start = max 0 (history.Count - settings.RepetitionWindow)
            for i in start .. history.Count - 1 do
                let t = history.[i]
                if seen.Add t && t >= 0 && t < logits.Length then
                    let l = logits.[t]
                    logits.[t] <- if l > 0.0f then l / settings.RepetitionPenalty else l * settings.RepetitionPenalty

        if settings.Temperature <= 0.0f then Sampler.Argmax(ReadOnlySpan logits)
        else
            let n = logits.Length
            let invT = 1.0f / settings.Temperature
            let mutable maxLogit = Single.NegativeInfinity
            for l in logits do
                if l > maxLogit then maxLogit <- l
            let truncates = (settings.TopK > 0 && settings.TopK < n) || settings.TopP < 1.0f || settings.MinP > 0.0f
            // A logit's unnormalized probability (NaN: none).
            let inline weight (l: float32) = if Single.IsNaN l then 0.0 else exp (float ((l - maxLogit) * invT))
            if Single.IsNegativeInfinity maxLogit then Sampler.Argmax(ReadOnlySpan logits)
            elif Single.IsPositiveInfinity maxLogit then
                // The softmax's limit: the infinite logits are equally likely, the rest never.
                let mutable infinite = 0
                for l in logits do
                    if Single.IsPositiveInfinity l then infinite <- infinite + 1
                let mutable pick = rng.Next infinite
                let mutable chosen = 0
                while pick >= 0 do
                    if Single.IsPositiveInfinity logits.[chosen] then pick <- pick - 1
                    if pick >= 0 then chosen <- chosen + 1
                chosen
            elif not truncates then
                // Plain temperature sampling: one pass for Z, one cumulative pass to draw.
                let mutable z = 0.0
                for l in logits do z <- z + weight l
                let r = rng.NextDouble() * z
                let mutable acc = 0.0
                let mutable chosen = n - 1
                let mutable i = 0
                while i < n do
                    acc <- acc + weight logits.[i]
                    if r < acc then
                        chosen <- i
                        i <- n
                    else i <- i + 1
                chosen
            else
                ensure (if settings.TopK > 0 && settings.TopK < n then settings.TopK else n)
                let mutable count = 0
                if settings.TopK > 0 && settings.TopK < n then
                    // Bounded heap of the best TopK ranks, the worst on top (priority: the rank
                    // complemented): O(n log k) instead of sorting the vocabulary. NaN logits are
                    // no candidates.
                    heap.Clear()
                    for i in 0 .. n - 1 do
                        if not (Single.IsNaN logits.[i]) then
                            let rank = rankOf logits.[i] i
                            if heap.Count < settings.TopK then heap.Enqueue(i, ~~~rank)
                            else
                                let mutable worst = 0
                                let mutable worstPriority = 0UL
                                if heap.TryPeek(&worst, &worstPriority) && rank < ~~~worstPriority then
                                    heap.DequeueEnqueue(i, ~~~rank) |> ignore
                    while heap.Count > 0 do
                        let i = heap.Dequeue()
                        order.[count] <- rankOf logits.[i] i
                        count <- count + 1
                else
                    // Pre-filter tokens that cannot reach the nucleus (llama2.c trick); the most
                    // likely tokens always pass (a cutoff above them, from a top-p near 0, would
                    // leave nothing).
                    let mutable z = 0.0
                    for l in logits do z <- z + weight l
                    let cutoff = if settings.TopP < 1.0f then (1.0 - float settings.TopP) / float (n - 1) else 0.0
                    for i in 0 .. n - 1 do
                        if not (Single.IsNaN logits.[i]) && (logits.[i] = maxLogit || weight logits.[i] / z >= cutoff) then
                            order.[count] <- rankOf logits.[i] i
                            count <- count + 1
                // Descending logits, ties to the lower id: the ranks are unique, so the order does
                // not depend on the sort's stability.
                Array.Sort(order, 0, count)
                let mutable sum = 0.0
                for c in 0 .. count - 1 do
                    let p = exp (float ((logits.[int (uint32 order.[c])] - maxLogit) * invT))
                    probs.[c] <- p
                    sum <- sum + p
                let mutable keep = count
                if settings.MinP > 0.0f then
                    let threshold = float settings.MinP * probs.[0]
                    let mutable k = 1
                    while k < keep && probs.[k] >= threshold do k <- k + 1
                    keep <- k
                if settings.TopP < 1.0f then
                    let mutable cumulative = 0.0
                    let mutable k = 0
                    let target = float settings.TopP * sum
                    while k < keep && cumulative < target do
                        cumulative <- cumulative + probs.[k]
                        k <- k + 1
                    keep <- max 1 k
                let mutable total = 0.0
                for k in 0 .. keep - 1 do total <- total + probs.[k]
                let r = rng.NextDouble() * total
                let mutable acc = 0.0
                let mutable chosen = keep - 1
                let mutable k = 0
                while k < keep do
                    acc <- acc + probs.[k]
                    if r < acc then
                        chosen <- k
                        k <- keep
                    else k <- k + 1
                int (uint32 order.[chosen])
