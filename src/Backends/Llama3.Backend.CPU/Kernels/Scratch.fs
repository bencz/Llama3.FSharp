namespace Llama3.Backend.Cpu

open System
open Llama3.Simd

/// Per-thread decode scratch for the float reference path.
type internal Scratch private () =
    [<ThreadStatic; DefaultValue>]
    static val mutable private buffer: float32[]

    static member Get() =
        if isNull Scratch.buffer then Scratch.buffer <- Array.zeroCreate 256
        Scratch.buffer

    [<ThreadStatic; DefaultValue>]
    static val mutable private scores: float32[]

    [<ThreadStatic; DefaultValue>]
    static val mutable private decoded: float32[]

    /// One weight row decoded to floats (the exact path), grown to the widest row seen.
    static member Decoded(length: int) =
        if isNull Scratch.decoded || Scratch.decoded.Length < length then
            Scratch.decoded <- Array.zeroCreate (max 1024 (int (System.Numerics.BitOperations.RoundUpToPowerOf2(uint length))))
        Scratch.decoded

    [<ThreadStatic; DefaultValue>]
    static val mutable private results: float32[]

    [<ThreadStatic; DefaultValue>]
    static val mutable private panel: float32[]

    /// Results of one Q8_0 panel over <paramref name="rows"/> activation rows, grown in powers of two.
    static member Panel(rows: int) =
        let length = rows * KernelGuards.PanelRows
        if isNull Scratch.panel || Scratch.panel.Length < length then
            Scratch.panel <- Array.zeroCreate (int (System.Numerics.BitOperations.RoundUpToPowerOf2(uint length)))
        Scratch.panel

    /// Results of one multi-row dot.
    static member Results() =
        if isNull Scratch.results then Scratch.results <- Array.zeroCreate KernelGuards.RowsPerDot
        Scratch.results

    /// Attention scores of one (row, head), or of a block of query rows of dense attention, grown
    /// geometrically (powers of two, from 1024) to the longest context seen by this thread, so a
    /// growing decode reallocates O(log n) times.
    static member Scores(length: int) =
        if isNull Scratch.scores || Scratch.scores.Length < length then
            Scratch.scores <- Array.zeroCreate (max 1024 (int (System.Numerics.BitOperations.RoundUpToPowerOf2(uint length))))
        Scratch.scores
