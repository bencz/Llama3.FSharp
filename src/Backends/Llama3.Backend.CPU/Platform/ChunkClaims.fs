namespace Llama3.Backend.Cpu

open System
open System.Threading

/// The claims of one job's chunks by node: one contiguous range per node, sized in proportion to
/// the node's workers (so, when every worker takes part, each node works on the same rows of a
/// weight every token, from its own caches); a thread claims from its node's range first, then
/// steals from the others in node order. Each chunk is claimed exactly once. Each counter has 128
/// bytes of its own, away from the array header (cores with 128-byte lines and adjacent-line
/// prefetch included).
[<Sealed>]
type ChunkClaims(nodes: int) =
    do if nodes < 1 then invalidArg (nameof nodes) "At least one node"
    /// Ints per counter slot (128 bytes); slot 0 is left empty, next to the array header.
    [<Literal>]
    let Stride = 32
    let next = Array.zeroCreate<int> ((nodes + 1) * Stride)
    let ends = Array.zeroCreate<int> nodes

    member _.Nodes = nodes

    /// Splits chunks 0 .. count-1 over the nodes in proportion to <paramref name="weights"/> (one
    /// per node, not negative; all zero means equal shares). Not concurrent with Claim.
    member _.Reset(count: int, weights: int[]) =
        if weights.Length <> nodes then invalidArg (nameof weights) $"%d{nodes} weights expected"
        let mutable total = 0L
        for w in weights do
            if w < 0 then invalidArg (nameof weights) "Weights are not negative"
            total <- total + int64 w
        let mutable start = 0
        let mutable acc = 0L
        for k in 0 .. nodes - 1 do
            acc <- acc + (if total = 0L then 1L else int64 weights.[k])
            let finish = if k = nodes - 1 then count else int (int64 count * acc / (if total = 0L then int64 nodes else total))
            next.[(k + 1) * Stride] <- start
            ends.[k] <- max start finish
            start <- max start finish

    /// The next chunk for a thread of <paramref name="node"/>, or -1 when every chunk is claimed.
    member _.Claim(node: int) : int =
        let mutable k = if node >= 0 && node < nodes then node else 0
        let mutable tried = 0
        let mutable result = -1
        while result < 0 && tried < nodes do
            if Volatile.Read(&next.[(k + 1) * Stride]) < ends.[k] then
                let c = Interlocked.Increment(&next.[(k + 1) * Stride]) - 1
                if c < ends.[k] then result <- c
            if result < 0 then
                k <- if k + 1 = nodes then 0 else k + 1
                tried <- tried + 1
        result
