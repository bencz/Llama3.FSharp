namespace Llama3.Backend.Cpu

open System
open System.Collections.Concurrent
open System.Diagnostics
open System.Threading
open Llama3.Core
open Llama3.Simd

/// Routes every operation to the implementation selected for it on this machine.
[<Sealed>]
type TunedKernels(f32: IWeightKernels, q8_0: IWeightKernels, q4_K: IWeightKernels, q6_K: IWeightKernels, groups: IWeightKernels) =
    let name (k: IWeightKernels) = sprintf "%A" k.Isa

    interface IWeightKernels with
        /// A tuned set mixes ISAs; this reports the one serving the Q4_K path (the most common format).
        member _.Isa = q4_K.Isa
        member _.Description =
            $"autotuned (F32=%s{name f32}, Q8_0=%s{name q8_0}, Q4_K=%s{name q4_K}, Q6_K=%s{name q6_K}, groups=%s{name groups}; %s{CpuFeatures.describe ()})"
        /// The float kernels of the family that won the F32 dot.
        member _.Vector = f32.Vector
        member _.DotQ8_0(row, blocks, xq) = q8_0.DotQ8_0(row, blocks, xq)
        member _.DotQ4_K(row, superBlocks, xq) = q4_K.DotQ4_K(row, superBlocks, xq)
        member _.DotQ6_K(row, superBlocks, xq) = q6_K.DotQ6_K(row, superBlocks, xq)
        // Multi-row dots use the same implementation as the single-row dot of their format, so a
        // row computes the same bits alone or in a batch.
        member _.DotQ4_KRows(row, superBlocks, xq, first, count, results) = q4_K.DotQ4_KRows(row, superBlocks, xq, first, count, results)
        member _.DotQ6_KRows(row, superBlocks, xq, first, count, results) = q6_K.DotQ6_KRows(row, superBlocks, xq, first, count, results)
        /// The group sums of every group format (GroupDots), chosen on Q5_K rows.
        member _.SumGroups16(q, x, sums) = groups.SumGroups16(q, x, sums)
        member _.DotQ8_0Panel(weights, rowBytes, wRows, blocks, xq, first, count, results) =
            q8_0.DotQ8_0Panel(weights, rowBytes, wRows, blocks, xq, first, count, results)

/// Per-machine kernel selection by measurement. Instruction-set availability does not imply speed
/// (512-bit VNNI loses to AVX2 on some client cores and wins on server cores), so each candidate
/// runs the same work under decode-like conditions: a weight set larger than typical last-level
/// caches, swept by the real number of threads. The cost is the best of a few runs; candidates
/// within <c>Margin</c> of the fastest resolve by a fixed preference (widest vectors first), so
/// the choice is stable across runs instead of flipping on noise.
module Autotune =

    [<Literal>]
    let private Columns = 4096

    /// Bytes of synthetic weights per format (well above a client L3, streamed like real decoding).
    [<Literal>]
    let private WorkingSetBytes = 32 * 1024 * 1024

    [<Literal>]
    let private RowsPerChunk = 64

    let private Margin = 1.10

    let private preference (isa: CpuIsa) =
        match isa with
        | X86Avx512Vnni -> 0
        | X86Avx2 -> 1
        | ArmNeon -> 2
        | Portable -> 3

    /// Deterministic random blocks with sane scale fields (content is irrelevant; every candidate
    /// does identical work).
    let private synthetic (dtype: GgmlType) =
        let rowBytes = int (GgmlTypes.rowBytes dtype (int64 Columns))
        let rows = WorkingSetBytes / rowBytes
        let bytes = GC.AllocateUninitializedArray<byte>(rows * rowBytes)
        Random(1234).NextBytes bytes
        let setHalf (o: int) (v: float32) =
            let h = Numerics.singleToHalfBits v
            bytes.[o] <- byte h
            bytes.[o + 1] <- byte (h >>> 8)
        match dtype with
        | GgmlType.Q8_0 -> for b in 0 .. bytes.Length / 34 - 1 do setHalf (b * 34) 0.01f
        | GgmlType.Q4_K ->
            for b in 0 .. bytes.Length / 144 - 1 do
                setHalf (b * 144) 0.001f
                setHalf (b * 144 + 2) 0.001f
        | GgmlType.Q6_K -> for b in 0 .. bytes.Length / 210 - 1 do setHalf (b * 210 + 208) 0.001f
        | GgmlType.Q5_K ->
            for b in 0 .. bytes.Length / 176 - 1 do
                setHalf (b * 176) 0.001f
                setHalf (b * 176 + 2) 0.001f
        | _ ->
            // F32: replace the random bit patterns by finite values.
            let floats = Runtime.InteropServices.MemoryMarshal.Cast<byte, float32>(Span<byte>(bytes))
            for i in 0 .. floats.Length - 1 do floats.[i] <- float32 (i % 7) * 0.1f
        bytes, rows, rowBytes

    /// Sweeps every row of a synthetic matrix with one candidate on the pool.
    [<Sealed>]
    type private Sweep(data: byte[], rows: int, rowBytes: int, dtype: GgmlType, x: float32[], xq: QuantizedActivations) =
        let sinks = Array.zeroCreate<float32> (Numerics.divUp rows RowsPerChunk)
        let one = [| xq |]
        /// The panel outputs of each chunk (Q8_0 is swept in panels, as the backend runs it).
        let panels = Array.zeroCreate<float32> (sinks.Length * KernelGuards.PanelRows)
        /// When the first chunk of the current run started (0 before it): a run is timed from
        /// there, so waiting for the pool's admission does not count.
        let mutable started = 0L
        member val Kernels = Unchecked.defaultof<IWeightKernels> with get, set
        member _.Started = Volatile.Read(&started)
        member _.Reset() = Volatile.Write(&started, 0L)
        member _.Chunks = sinks.Length
        member _.Sink = Array.sum sinks
        interface IChunkJob with
            member this.Execute chunk =
                Interlocked.CompareExchange(&started, Stopwatch.GetTimestamp(), 0L) |> ignore
                let mutable s = 0.0f
                let k = this.Kernels
                let last = min rows ((chunk + 1) * RowsPerChunk)
                if dtype = GgmlType.Q8_0 then
                    let out = Span<float32>(panels, chunk * KernelGuards.PanelRows, KernelGuards.PanelRows)
                    let mutable r = chunk * RowsPerChunk
                    while r < last do
                        let n = min KernelGuards.PanelRows (last - r)
                        k.DotQ8_0Panel(ReadOnlySpan<byte>(data, r * rowBytes, n * rowBytes), rowBytes, n, Columns / 32, one, 0, 1, out)
                        for j in 0 .. n - 1 do s <- s + out.[j]
                        r <- r + n
                else
                    for r in chunk * RowsPerChunk .. last - 1 do
                        let row = ReadOnlySpan<byte>(data, r * rowBytes, rowBytes)
                        s <-
                            s
                            + match dtype with
                              | GgmlType.Q4_K -> k.DotQ4_K(row, Columns / 256, xq)
                              | GgmlType.Q6_K -> k.DotQ6_K(row, Columns / 256, xq)
                              | GgmlType.Q5_K -> GroupDots.dot k GroupFormat.Q5_K row (Columns / 256) xq
                              | _ -> k.Vector.DotF32(Runtime.InteropServices.MemoryMarshal.Cast<byte, float32> row, ReadOnlySpan x)
                sinks.[chunk] <- s

    let private tune (threads: int) : IWeightKernels =
        let all = SimdKernels.availableWeights ()
        // The portable path is only a contender when no vector ISA exists.
        let candidates =
            match all |> List.filter (fun k -> k.Isa <> Portable) with
            | [] -> all
            | vector -> vector
        match candidates with
        | [ only ] -> only
        | _ ->
            // The host's pool, admitted like any caller, so tuning never runs beside another job;
            // a run is timed from its first chunk, so waiting for admission does not count.
            let pool = CpuWorkerPool.Host
            pool.Reserve threads
            let rng = Random 99
            let x = Array.init Columns (fun _ -> float32 (rng.NextDouble() * 2.0 - 1.0))
            let xq = QuantizedActivations(Columns)
            xq.Quantize(ReadOnlySpan x)
            let select (dtype: GgmlType) =
                let data, rows, rowBytes = synthetic dtype
                let sweep = Sweep(data, rows, rowBytes, dtype, x, xq)
                let cost (k: IWeightKernels) =
                    sweep.Kernels <- k
                    pool.Run(sweep, sweep.Chunks, threads) // warm-up: pages, caches, JIT
                    let mutable best = Int64.MaxValue
                    for _ in 1 .. 3 do
                        sweep.Reset()
                        pool.Run(sweep, sweep.Chunks, threads)
                        best <- min best (Stopwatch.GetTimestamp() - sweep.Started)
                    if Single.IsNaN sweep.Sink then best + 1L else best
                let timed = candidates |> List.map (fun k -> k, float (cost k))
                let fastest = timed |> List.minBy snd |> snd
                timed
                |> List.filter (fun (_, t) -> t <= fastest * Margin)
                |> List.minBy (fun (k, _) -> preference k.Isa)
                |> fst
            TunedKernels(select GgmlType.F32, select GgmlType.Q8_0, select GgmlType.Q4_K, select GgmlType.Q6_K, select GgmlType.Q5_K) :> IWeightKernels

    let private cache = ConcurrentDictionary<int, Lazy<IWeightKernels>>()

    /// Kernels tuned for <paramref name="threads"/> workers (measured once per process and count).
    let best (threads: int) : IWeightKernels = cache.GetOrAdd(threads, fun t -> lazy (tune t)).Value
