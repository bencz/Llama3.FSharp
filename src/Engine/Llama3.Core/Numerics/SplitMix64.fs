namespace Llama3.Core

open System

/// SplitMix64 (Steele, Lea and Flood): a 64-bit generator whose sequence is fixed by its seed on
/// every runtime and machine, for draws that must repeat (a benchmark's conversation, the samples
/// of a calibration). Not for secrets; not thread-safe.
[<Sealed>]
type SplitMix64(seed: uint64) =
    let mutable state = seed

    /// The next 64 bits.
    member _.Next() =
        state <- state + 0x9E3779B97F4A7C15UL
        let mutable z = state
        z <- (z ^^^ (z >>> 30)) * 0xBF58476D1CE4E5B9UL
        z <- (z ^^^ (z >>> 27)) * 0x94D049BB133111EBUL
        z ^^^ (z >>> 31)

    /// Uniform in [0, <paramref name="bound"/>), with no modulo bias: draws at or above the largest
    /// multiple of the bound not above 2^64 - 1 are rejected and drawn again.
    /// ArgumentOutOfRangeException unless the bound is positive.
    member this.Below(bound: int) =
        if bound <= 0 then raise (ArgumentOutOfRangeException(nameof bound, bound, "The bound is positive"))
        let range = uint64 bound
        let limit = UInt64.MaxValue - UInt64.MaxValue % range
        let mutable v = this.Next()
        while v >= limit do v <- this.Next()
        int (v % range)

    /// Uniform in [<paramref name="lo"/>, <paramref name="hi"/>] (inclusive), as Below.
    /// ArgumentOutOfRangeException unless lo &lt;= hi and the range holds at most Int32.MaxValue
    /// values.
    member this.Between(lo: int, hi: int) =
        let size = int64 hi - int64 lo + 1L
        if size < 1L || size > int64 Int32.MaxValue then
            raise (ArgumentOutOfRangeException(nameof hi, hi, $"[%d{lo}, %d{hi}] is no range of 1 to Int32.MaxValue values"))
        lo + this.Below(int size)

    /// Shuffles <paramref name="items"/> in place (Fisher-Yates), every order equally likely.
    member this.Shuffle(items: 'T[]) =
        for i in items.Length - 1 .. -1 .. 1 do
            let j = this.Between(0, i)
            let t = items.[i]
            items.[i] <- items.[j]
            items.[j] <- t
