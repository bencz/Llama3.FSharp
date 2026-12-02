/// The signature index: the rows nearest a query by Hamming distance are the ones a brute force
/// over every held row finds (ties to the newer row), across chunks, with gaps, cleared rows,
/// filters and counts from zero past the rows held; adversarial signatures (all equal, all at the
/// same distance) come out newest first.
module Llama3.Tests.SignatureIndexTests

open System
open System.Numerics
open Xunit
open Llama3.Simd
open Llama3.Mind

let private next (rng: Random) = (uint64 (rng.Next()) <<< 33) ^^^ (uint64 (rng.Next()) <<< 11) ^^^ uint64 (rng.Next())

/// The brute force: every held row the filter accepts, by distance, the newer row first on ties.
let private bruteForce (signatures: Collections.Generic.Dictionary<int, uint64[]>) (query: uint64[]) (count: int) (accept: int -> bool) =
    signatures
    |> Seq.filter (fun kv -> accept kv.Key)
    |> Seq.map (fun kv -> { Row = kv.Key; Distance = Array.fold2 (fun acc (a: uint64) b -> acc + BitOperations.PopCount(a ^^^ b)) 0 kv.Value query })
    |> Seq.sortWith (fun a b -> if a.Distance <> b.Distance then compare a.Distance b.Distance else compare b.Row a.Row)
    |> Seq.truncate count
    |> Array.ofSeq

/// The host pool with workers, so a query's chunks run on several threads.
let private parallelPool () = Llama3.Backend.Cpu.CpuWorkerPool.Host.Reserve 4

[<Fact>]
let ``the nearest rows are the brute force's, on every ISA`` () =
    parallelPool ()
    for kernels in SimdKernels.available () do
        let rng = Random 3
        for words in [ 1; 16; 33 ] do
            let index = SignatureIndex(words, kernels)
            let held = Collections.Generic.Dictionary<int, uint64[]>()
            // Three chunks, rows set out of order with gaps, a few set twice, a few cleared.
            for _ in 1 .. 6000 do
                let row = rng.Next(0, 40000)
                let s = Array.init words (fun _ -> next rng)
                index.Set(row, ReadOnlySpan s)
                held.[row] <- s
            for row in held.Keys |> Seq.filter (fun r -> r % 7 = 0) |> Array.ofSeq do
                index.Clear row
                held.Remove row |> ignore
            index.Clear 39999
            held.Remove 39999 |> ignore
            Assert.Equal(held.Count, index.Held)
            for row in 0 .. 40000 do Assert.Equal(held.ContainsKey row, index.Holds row)
            for count in [ 0; 1; 7; 100; held.Count; held.Count + 5 ] do
                let query = Array.init words (fun _ -> next rng)
                for accept in [ (fun (_: int) -> true); (fun r -> r % 3 <> 0); (fun _ -> false) ] do
                    let expected = bruteForce held query count accept
                    let got = index.Nearest(ReadOnlySpan query, count, accept)
                    Assert.True((expected = got), $"%A{kernels.Isa} words %d{words} count %d{count}")
                    // The same rows again, however the chunks were spread over the threads.
                    Assert.True((got = index.Nearest(ReadOnlySpan query, count, accept)))
            // Counts past what any heap could hold: bounded by the rows held.
            let all = index.Nearest(ReadOnlySpan(Array.init words (fun _ -> next rng)), Int32.MaxValue, fun _ -> true)
            Assert.Equal(held.Count, all.Length)

[<Fact>]
let ``equal signatures come out newest first, and the filter is asked only about rows that enter`` () =
    let index = SignatureIndex(2, SimdKernels.Best())
    for row in 0 .. 99 do index.Set(row, ReadOnlySpan [| 5UL; 9UL |])
    let got = index.Nearest(ReadOnlySpan [| 5UL; 9UL |], 10, fun _ -> true)
    Assert.Equal<int[]>([| 99 .. -1 .. 90 |], got |> Array.map _.Row)
    Assert.True(got |> Array.forall (fun m -> m.Distance = 0))
    // A query of the complement: every row at the same distance, still newest first.
    let far = index.Nearest(ReadOnlySpan [| ~~~5UL; ~~~9UL |], 3, fun _ -> true)
    Assert.Equal<int[]>([| 99; 98; 97 |], far |> Array.map _.Row)
    Assert.True(far |> Array.forall (fun m -> m.Distance = 128))
    // One nearer row among them: first, whatever its age.
    index.Set(3, ReadOnlySpan [| 5UL; 8UL |])
    let near = index.Nearest(ReadOnlySpan [| 5UL; 8UL |], 2, fun _ -> true)
    Assert.Equal<int[]>([| 3; 99 |], near |> Array.map _.Row)
    // Rows farther the later they are: the heap fills with the first two, and no later row is
    // near enough to be asked about.
    let growing = SignatureIndex(1, SimdKernels.Best())
    for row in 0 .. 59 do growing.Set(row, ReadOnlySpan [| (1UL <<< row) - 1UL |])
    let asked = Collections.Generic.List<int>()
    let first = growing.Nearest(ReadOnlySpan [| 0UL |], 2, fun r -> asked.Add r; true)
    Assert.Equal<int[]>([| 0; 1 |], first |> Array.map _.Row)
    Assert.Equal<int[]>([| 0; 1 |], asked.ToArray())

[<Fact>]
let ``wrong sizes are refused and an empty index finds nothing`` () =
    let index = SignatureIndex(4, SimdKernels.Best())
    Assert.Empty(index.Nearest(ReadOnlySpan(Array.zeroCreate 4), 5, fun _ -> true))
    Assert.Throws<ArgumentException>(fun () -> index.Set(0, ReadOnlySpan(Array.zeroCreate 3))) |> ignore
    Assert.Throws<ArgumentOutOfRangeException>(fun () -> index.Set(-1, ReadOnlySpan(Array.zeroCreate 4))) |> ignore
    Assert.Throws<ArgumentException>(fun () -> index.Nearest(ReadOnlySpan(Array.zeroCreate 5), 1, fun _ -> true) |> ignore) |> ignore
    Assert.Throws<ArgumentOutOfRangeException>(fun () -> SignatureIndex(0, SimdKernels.Best()) |> ignore) |> ignore
    index.Clear 7
    Assert.Equal(0, index.Held)

/// A set of rows in chunks: the chunk boundary, rows chunks apart (the list of chunks growing by
/// doubling past gaps), Set and Clear saying whether they changed anything, negative and far rows.
[<Fact>]
let ``row bits hold the rows set across chunks`` () =
    let bits = RowBits()
    Assert.False(bits.Get 0)
    for row in [ 0; 63; 64; 16383; 16384; 16385; 100000; 3 * 16384 + 7 ] do
        Assert.True(bits.Set row, $"%d{row}")
        Assert.False(bits.Set row)
        Assert.True(bits.Get row)
    for row in [ 1; 16382; 16386; 99999; 200000; -1 ] do Assert.False(bits.Get row, $"%d{row}")
    Assert.True(bits.Clear 16384)
    Assert.False(bits.Clear 16384)
    Assert.False(bits.Get 16384)
    Assert.False(bits.Clear 500000)
    Assert.False(bits.Clear -3)
    Assert.Throws<ArgumentOutOfRangeException>(fun () -> bits.Set -1 |> ignore) |> ignore
    // Chunks not touched by any row stay unallocated.
    Assert.True(bits.Chunks |> Array.filter (fun c -> not (isNull c)) |> Array.length <= 5)

/// One writer setting rows across several chunks while readers on other threads query: a row a
/// reader sees set (RowBits) or found (SignatureIndex) has the words the writer gave it, and the
/// distances reported are those words' distances; at the end every row is there.
[<Fact>]
let ``readers beside one writer see whole rows across chunks`` () =
    Llama3.Backend.Cpu.CpuWorkerPool.Host.Reserve 4
    let words = 4
    let rows = 3 * 16384 + 500
    let signatureOf (row: int) = Array.init words (fun w -> uint64 row * 0x9E3779B97F4A7C15UL + uint64 w * 0xBF58476D1CE4E5B9UL)
    let index = SignatureIndex(words, SimdKernels.Best())
    let bits = RowBits()
    let failures = Collections.Concurrent.ConcurrentQueue<string>()
    let mutable done' = 0
    let writer =
        Threading.Tasks.Task.Run(fun () ->
            for row in 0 .. rows - 1 do
                index.Set(row, ReadOnlySpan(signatureOf row))
                bits.Set row |> ignore
            Threading.Volatile.Write(&done', 1))
    let reader (seed: int) () =
        let rng = Random seed
        let mutable seen = 0
        while Threading.Volatile.Read(&done') = 0 || seen < 50 do
            seen <- seen + 1
            let row = rng.Next rows
            if bits.Get row && not (index.Holds row) then failures.Enqueue $"row %d{row} set but not held"
            let query = signatureOf (rng.Next rows)
            for m in index.Nearest(ReadOnlySpan query, 5, fun _ -> true) do
                let expected = Array.fold2 (fun acc (a: uint64) b -> acc + BitOperations.PopCount(a ^^^ b)) 0 (signatureOf m.Row) query
                if m.Distance <> expected then failures.Enqueue $"row %d{m.Row}: distance %d{m.Distance}, words give %d{expected}"
    let readers = [| for i in 1 .. 3 -> Threading.Tasks.Task.Run(reader i) |]
    Llama3.Tests.TestWaits.forTask "the writer" writer
    Llama3.Tests.TestWaits.forTasks "the readers" readers
    Assert.Empty(failures)
    Assert.Equal(rows, index.Held)
    for row in [ 0; 16383; 16384; rows - 1 ] do Assert.True(bits.Get row && index.Holds row)

/// Rows set far apart leave the chunks between them unallocated: clearing a row there, or a row not
/// held in an allocated chunk, changes nothing and the far rows are still found.
[<Fact>]
let ``clearing rows of chunks never allocated changes nothing`` () =
    let index = SignatureIndex(2, SimdKernels.Best())
    index.Set(50000, ReadOnlySpan [| 7UL; 7UL |])
    index.Set(3, ReadOnlySpan [| 1UL; 1UL |])
    for row in [ 20000; 40000; 16384; 4; 49999 ] do index.Clear row
    Assert.Equal(2, index.Held)
    Assert.Equal<int[]>([| 50000; 3 |], index.Nearest(ReadOnlySpan [| 7UL; 7UL |], 5, fun _ -> true) |> Array.map _.Row)
    index.Clear 50000
    Assert.Equal<int[]>([| 3 |], index.Nearest(ReadOnlySpan [| 7UL; 7UL |], 5, fun _ -> true) |> Array.map _.Row)

/// An int per row across chunks: rows never set read 0, values are kept across the chunk boundary
/// and chunks apart, and negative rows are refused when set and read as 0.
[<Fact>]
let ``row values hold their values across chunks`` () =
    let values = RowValues()
    Assert.Equal(0, values.Get 5)
    for row, v in [ 0, 7; 16383, -1; 16384, 42; 100000, Int32.MaxValue; 3 * 16384 + 1, Int32.MinValue ] do
        values.Set(row, v)
        Assert.Equal(v, values.Get row)
    for row in [ 1; 16385; 99999; 500000; -2 ] do Assert.Equal(0, values.Get row)
    values.Set(16384, 9)
    Assert.Equal(9, values.Get 16384)
    Assert.Throws<ArgumentOutOfRangeException>(fun () -> values.Set(-1, 3)) |> ignore

/// An int64 per row across chunks, as RowValues, and read whole: a reader beside the writer never
/// sees a value with the halves of two writes (each value packs a row and its complement).
[<Fact>]
let ``row longs hold whole values across chunks`` () =
    let values = RowLongs()
    Assert.Equal(0L, values.Get 5)
    for row, v in [ 0, 7L; 16383, -1L; 16384, Int64.MaxValue; 100000, Int64.MinValue; 3 * 16384 + 1, 0x1234_5678_9ABC_DEF0L ] do
        values.Set(row, v)
        Assert.Equal(v, values.Get row)
    for row in [ 1; 16385; 99999; 500000; -2 ] do Assert.Equal(0L, values.Get row)
    Assert.Throws<ArgumentOutOfRangeException>(fun () -> values.Set(-1, 3L)) |> ignore
    let packed (row: int) (k: int) = (int64 (row + k) <<< 32) ||| int64 (uint32 (~~~(row + k)))
    // A column of its own: every value a reader can see is 0 or a packed one.
    let values = RowLongs()
    let rows = 3 * 16384
    let mutable stop = 0
    let mutable torn = 0
    use reading = new Threading.ManualResetEventSlim(false)
    let reader =
        Threading.Tasks.Task.Run(fun () ->
            reading.Set()
            while Threading.Volatile.Read(&stop) = 0 do
                for row in 0 .. 997 .. rows - 1 do
                    let v = values.Get row
                    if v <> 0L && int (v >>> 32) <> ~~~(int (uint32 v)) then Threading.Interlocked.Increment(&torn) |> ignore)
    // The writer starts once the reader runs, so they overlap.
    Assert.True(reading.Wait Llama3.Tests.TestWaits.Patience)
    for k in 1 .. 20 do
        for row in 0 .. rows - 1 do values.Set(row, packed row k)
    Threading.Volatile.Write(&stop, 1)
    Llama3.Tests.TestWaits.forTask "the reader" reader
    Assert.Equal(0, torn)
    for row in 0 .. 997 .. rows - 1 do Assert.Equal(packed row 20, values.Get row)
