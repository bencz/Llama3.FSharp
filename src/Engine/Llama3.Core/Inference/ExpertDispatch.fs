namespace Llama3.Core

open System

/// The device side of a chunk of experts, implemented once per decoder (an object made once, so
/// a step allocates nothing): the dispatch assigns each slot an expert and its rows, then runs the
/// slots it assigned.
type IExpertChunk =
    /// Slot <paramref name="slot"/> of the chunk serves expert <paramref name="expert"/> for
    /// <paramref name="rows"/> rows: entries 0 .. rows - 1 of the dispatch's <c>Gather</c> (the row
    /// of the step) and <c>Scatter</c> (the (row, rank) entry, row * ranks + rank) for that slot.
    abstract Assign: slot: int * expert: int * rows: int -> unit
    /// Runs slots 0 .. <paramref name="used"/> - 1.
    abstract Run: used: int -> unit

/// Groups the (row, rank) entries of a step's routing by expert and hands them to the device in
/// chunks of <c>ranks</c> slots: a counting sort by expert (rows in order within an expert, so an
/// expert sees its rows as a single token's step would), then each expert with rows, in expert
/// order, takes the next slot; a full chunk runs, and the last one runs with the slots it has.
/// Host arrays sized once for <paramref name="maxRows"/> rows; one dispatch per decoder or
/// workspace (not reentrant).
[<Sealed>]
type ExpertDispatch(maxRows: int, ranks: int, experts: int) =
    let start = Array.zeroCreate<int> (experts + 1)
    let routed = Array.zeroCreate<int> (maxRows * ranks)

    /// Per slot, the rows of the step its expert serves (first entries).
    member val Gather = Array.init ranks (fun _ -> Array.zeroCreate<int> maxRows)
    /// Per slot, the (row, rank) entries its expert's outputs go to (first entries).
    member val Scatter = Array.init ranks (fun _ -> Array.zeroCreate<int> maxRows)

    /// Dispatches <paramref name="rows"/> rows whose experts are <paramref name="chosen"/>
    /// (row-major, <c>ranks</c> per row, each in 0 .. experts - 1, distinct within a row as every
    /// router gives them, so an expert serves at most one entry per row) to
    /// <paramref name="chunk"/>.
    member this.Run(chosen: int[], rows: int, chunk: IExpertChunk) =
        if rows < 0 || rows > maxRows then raise (ArgumentOutOfRangeException(nameof rows, rows, $"0 to %d{maxRows} rows"))
        if chosen.Length < rows * ranks then raise (ArgumentException($"%d{rows} rows need %d{rows * ranks} chosen experts", nameof chosen))
        Array.Clear(start)
        let total = rows * ranks
        for i in 0 .. total - 1 do
            let e = chosen.[i]
            if uint e >= uint experts then raise (ArgumentOutOfRangeException(nameof chosen, e, $"Expert outside the %d{experts}"))
            start.[e + 1] <- start.[e + 1] + 1
        for e in 1 .. experts do start.[e] <- start.[e] + start.[e - 1]
        for i in 0 .. total - 1 do
            // start.[e] is the cursor while filling; it ends at the next expert's first entry.
            let e = chosen.[i]
            routed.[start.[e]] <- i
            start.[e] <- start.[e] + 1
        let mutable used = 0
        let mutable first = 0
        for e in 0 .. experts - 1 do
            let last = start.[e]
            let n = last - first
            if n > 0 then
                let gather = this.Gather.[used]
                let scatter = this.Scatter.[used]
                for i in 0 .. n - 1 do
                    let pair = routed.[first + i]
                    gather.[i] <- pair / ranks
                    scatter.[i] <- pair
                chunk.Assign(used, e, n)
                used <- used + 1
                if used = ranks then
                    chunk.Run used
                    used <- 0
            first <- last
        if used > 0 then chunk.Run used
