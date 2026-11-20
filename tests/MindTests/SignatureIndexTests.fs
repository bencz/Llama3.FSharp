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
