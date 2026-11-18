namespace Llama3.Kv

open System
open System.Numerics
open System.Runtime.CompilerServices

/// 128-bit chained hash of a KV block (its parent's hash, its tokens, its namespace and extra key).
/// It is a lookup key, deterministic across processes so it can also key data on disk; equality
/// of KV is never decided by it alone (see <see cref="BlockPool"/>, which verifies content and the
/// parent block's identity).
[<Struct; CustomEquality; NoComparison>]
type BlockHash =
    val Lo: uint64
    val Hi: uint64

    new(lo, hi) = { Lo = lo; Hi = hi }

    /// Parent of the first block of every sequence.
    static member Root = BlockHash(0x243F6A8885A308D3UL, 0x13198A2E03707344UL)

    member h.Same(o: BlockHash) = h.Lo = o.Lo && h.Hi = o.Hi

    override h.Equals(other: obj) =
        match other with
        | :? BlockHash as o -> h.Same o
        | _ -> false

    override h.GetHashCode() = int h.Lo ^^^ int (h.Lo >>> 32)
    override h.ToString() = $"%016x{h.Hi}%016x{h.Lo}"

    interface IEquatable<BlockHash> with
        member h.Equals(o) = h.Same o

/// Chained block hashing: two 64-bit multiply-xorshift lanes, each seeded from both halves of the
/// parent hash and finished with the murmur3 finalizer. Quality only affects how often a lookup
/// misses; correctness never depends on it.
module BlockHashing =

    [<Literal>]
    let private K1 = 0xBF58476D1CE4E5B9UL

    [<Literal>]
    let private K2 = 0x94D049BB133111EBUL

    [<Literal>]
    let private K3 = 0x9E3779B97F4A7C15UL

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let private step (h: uint64) (v: uint64) (k: uint64) =
        let x = (h ^^^ v) * k
        x ^^^ (x >>> 31)

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let private finalize (h: uint64) =
        let mutable x = h
        x <- x ^^^ (x >>> 33)
        x <- x * 0xFF51AFD7ED558CCDUL
        x <- x ^^^ (x >>> 33)
        x <- x * 0xC4CEB9FE1A85EC53UL
        x ^^^ (x >>> 33)

    /// Hash of one block: <paramref name="parent"/> is the previous block's hash (Root for the
    /// first), <paramref name="ns"/> the namespace (0 = shared), <paramref name="extra"/> anything
    /// else that changes the KV (an adapter id), <paramref name="tokens"/> the block's tokens.
    let compute (parent: BlockHash) (ns: uint64) (extra: uint64) (tokens: ReadOnlySpan<int>) : BlockHash =
        let mutable a = step (parent.Lo ^^^ BitOperations.RotateLeft(parent.Hi, 29)) ns K1
        let mutable b = step (parent.Hi ^^^ BitOperations.RotateLeft(parent.Lo, 17)) (ns + K3) K2
        a <- step a extra K2
        b <- step b (extra ^^^ K3) K1
        for i in 0 .. tokens.Length - 1 do
            let v = uint64 (uint32 tokens.[i])
            a <- step a v K1
            b <- step b (v + K3) K2
        let n = uint64 tokens.Length
        BlockHash(finalize (a ^^^ n ^^^ BitOperations.RotateLeft(b, 32)), finalize (b + n * K3))
