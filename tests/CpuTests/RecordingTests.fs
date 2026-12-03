/// Recorded regions of the transformer (Transformer.RecordingsPerRegion over an IRecorder): runs
/// of parts on a recording backend replay the bits plain steps give, whatever the shapes, the
/// interruptions, the stale generations and the evictions; a MoE breaks runs at its routing; a
/// profile or an observer of hidden states runs plain.
module Llama3.Tests.RecordingTests

open System
open Xunit
open Llama3
open Llama3.Backend.Cpu
open Llama3.Core
open Llama3.Runtime

/// A CPU backend that records as a device queue does (IRecorder): while recording, every device
/// operation is queued and nothing runs, its array arguments copied (a graph keeps the values it
/// was given); an operation that needs the host raises RecordingInterruptedException before
/// acting. A recording replays its queue. The generation, failures of the next recordings (at
/// their k-th operation) and failures of the next starts of a recording are the test's to set.
type RecordingBackend(inner: IComputeBackend) =
    let queue = ResizeArray<unit -> unit>()
    let mutable recording = false
    let mutable generation = 0
    let mutable failNext = 0
    let mutable failAt = 0
    let mutable failBegins = 0
    let mutable made = 0
    let mutable aborted = 0
    let mutable live = 0
    let mutable staleReplays = 0
    /// Runs or queues a device operation.
    let device (op: unit -> unit) =
        if recording then
            if failNext > 0 && queue.Count >= failAt then
                failNext <- failNext - 1
                // Alternate the kinds of failure: an interruption and any other error.
                if failNext % 2 = 0 then raise (RecordingInterruptedException "injected interruption")
                else invalidOp "injected failure"
            queue.Add op
        else op ()
    /// Refuses a host operation while recording.
    let host (name: string) =
        if recording then raise (RecordingInterruptedException $"%s{name} needs the host")
    let recorder =
        { new IRecorder with
            member _.BeginRecording() =
                if recording then invalidOp "already recording"
                if failBegins > 0 then
                    failBegins <- failBegins - 1
                    invalidOp "injected failure to start"
                recording <- true
                queue.Clear()
            member _.EndRecording() =
                if not recording then invalidOp "not recording"
                recording <- false
                let ops = queue.ToArray()
                queue.Clear()
                made <- made + 1
                live <- live + 1
                let at = generation
                let mutable disposed = false
                { new IRecording with
                    member _.Generation = at
                    member _.Replay() =
                        if disposed then raise (ObjectDisposedException "recording")
                        if at <> generation then staleReplays <- staleReplays + 1
                        for op in ops do op ()
                    member _.Dispose() =
                        if not disposed then
                            disposed <- true
                            live <- live - 1 }
            member _.AbortRecording() =
                recording <- false
                queue.Clear()
                aborted <- aborted + 1
            member _.Generation = generation }
    /// Recordings made, aborted, and alive (made and not disposed).
    member _.Made = made
    member _.Aborted = aborted
    member _.Live = live
    /// Replays of a recording older than the generation (memory a device replaced).
    member _.StaleReplays = staleReplays
    member _.Generation
        with get () = generation
        and set v = generation <- v
    /// The next n recordings fail at operation FailAt (0: their first).
    member _.FailNext
        with get () = failNext
        and set v = failNext <- v
    member _.FailAt
        with get () = failAt
        and set v = failAt <- v
    /// The next n starts of a recording fail.
    member _.FailBegins
        with get () = failBegins
        and set v = failBegins <- v
    interface IComputeBackend with
        member _.Name = "recording " + inner.Name
        member _.Kind = inner.Kind
        member _.DeviceIndex = inner.DeviceIndex
        member _.MemoryInfo = inner.MemoryInfo
        member _.Allocate(rows, columns) =
            host "Allocate"
            inner.Allocate(rows, columns)
        member _.AllocateIndices length =
            host "AllocateIndices"
            inner.AllocateIndices length
        member _.Upload(source, destination, rows) =
            host "Upload"
            inner.Upload(source, destination, rows)
        member _.Download(source, destination, rows) =
            host "Download"
            inner.Download(source, destination, rows)
        member _.UploadIndices(source, destination, count) =
            host "UploadIndices"
            inner.UploadIndices(source, destination, count)
        member _.LoadWeight tensor =
            host "LoadWeight"
            inner.LoadWeight tensor
        member _.LoadWeights tensors =
            host "LoadWeights"
            inner.LoadWeights tensors
        member _.AllocateMany(shapes, lengths) =
            host "AllocateMany"
            inner.AllocateMany(shapes, lengths)
        member _.SliceRows(weight, first, count) = inner.SliceRows(weight, first, count)
        member _.CreateKvPool(blocks, blockSize, layers, kvHeads, headDim, summaries) =
            host "CreateKvPool"
            inner.CreateKvPool(blocks, blockSize, layers, kvHeads, headDim, summaries)
        member _.RmsNorm(output, x, rows, weight, eps) = device (fun () -> inner.RmsNorm(output, x, rows, weight, eps))
        member _.HeadRmsNorm(x, rows, weight, heads, headDim, eps) = device (fun () -> inner.HeadRmsNorm(x, rows, weight, heads, headDim, eps))
        member _.MatMul(output, x, rows, weight) = device (fun () -> inner.MatMul(output, x, rows, weight))
        member _.MatMulBatch(inputs, outputs, rows, weights) =
            let inputs, outputs, rows, weights = Array.copy inputs, Array.copy outputs, Array.copy rows, Array.copy weights
            device (fun () -> inner.MatMulBatch(inputs, outputs, rows, weights))
        member _.Add(target, other, rows) = device (fun () -> inner.Add(target, other, rows))
        member _.AddBias(target, rows, bias) = device (fun () -> inner.AddBias(target, rows, bias))
        member _.SwiGlu(gate, up, rows) = device (fun () -> inner.SwiGlu(gate, up, rows))
        member _.Rope(q, k, rows, positions, spec) = device (fun () -> inner.Rope(q, k, rows, positions, spec))
        member _.WriteKv(pool, layer, k, v, rows, slots) = device (fun () -> inner.WriteKv(pool, layer, k, v, rows, slots))
        member _.SummarizeKeys(pool, layer, slots, summaryRows, count) = device (fun () -> inner.SummarizeKeys(pool, layer, slots, summaryRows, count))
        member _.Attention(output, q, rows, pool, layer, attention, spec) = device (fun () -> inner.Attention(output, q, rows, pool, layer, attention, spec))
        member _.CopyBlocks(pool, sources, destinations, count) =
            let sources, destinations = Array.copy sources, Array.copy destinations
            device (fun () -> inner.CopyBlocks(pool, sources, destinations, count))
        member _.ReadBlocks(pool, blocks, count, destination) =
            host "ReadBlocks"
            inner.ReadBlocks(pool, blocks, count, destination)
        member _.WriteBlocks(pool, blocks, count, source) =
            host "WriteBlocks"
            inner.WriteBlocks(pool, blocks, count, source)
        member _.GatherRows(output, x, indices, count) = device (fun () -> inner.GatherRows(output, x, indices, count))
        member _.ScatterRows(output, x, indices, count) = device (fun () -> inner.ScatterRows(output, x, indices, count))
        member _.AddWeightedRows(target, x, weights, ranks, rows) = device (fun () -> inner.AddWeightedRows(target, x, weights, ranks, rows))
        member _.Synchronize() =
            host "Synchronize"
            inner.Synchronize()
        member _.Recorder = ValueSome recorder
        member _.Dispose() = inner.Dispose()

let private limits = { MaxRows = 4; MaxTableEntries = 16; MaxSamples = 4 }

/// A plan over the synthetic model: layer i on the recording "GPU" when onGpu i, on the CPU
/// otherwise (attention, FFN and KV together), the output on the GPU.
let private planOf (model: HostModel) (onGpu: int -> bool) =
    { Mode = Hybrid
      Gpus = []
      Capacity = 64
      PoolTokens = 64
      Layers = Array.init model.Config.NumLayers (fun i ->
          let at = if onGpu i then OnGpu 0 else OnCpu
          { Layer = i; Attention = at; Ffn = at; Weights = Resident; KvCache = at })
      Output = OnGpu 0
      GpuBudgets = Array.empty
      GpuBytes = Array.empty
      StagingBytes = 0L
      Notes = [] }

/// An engine over a recording backend and a CPU, recording (recordings per region) or not.
type private Rig(model: HostModel, onGpu: int -> bool, recordings: int) =
    let cpu = new CpuBackend({ CpuOptions.Default with Threads = 1 })
    let gpu = new RecordingBackend(new CpuBackend({ CpuOptions.Default with Threads = 1 }))
    let engine =
        ExecutionEngine.Create(model, planOf model onGpu, cpu, [| Some(gpu :> IComputeBackend) |], { Blocks = 4; BlockSize = 16; KeySummaries = true }, limits)
    do engine.Transformer.RecordingsPerRegion <- recordings
    member _.Gpu = gpu
    member _.Transformer = engine.Transformer
    /// What every KV pool holds for positions 0 .. n - 1 of the identity table, pool by pool: each
    /// block's rows below n, then the blocks' key summaries (rows past n hold whatever an earlier
    /// session left there).
    member _.Pools(n: int) =
        [| for struct (backend, pool, _) in engine.KvLayers |> Array.distinctBy (fun (struct (_, p, _)) -> LanguagePrimitives.PhysicalHash p) ->
               let bs, hd, heads = pool.BlockSize, pool.HeadDim, pool.KvHeads
               let used = (n + bs - 1) / bs
               let blockFloats = pool.Layers * 2 * heads * bs * hd
               let summaryFloats = pool.Layers * heads * 2 * hd
               let all = Array.zeroCreate<float32> (used * (blockFloats + summaryFloats))
               backend.ReadBlocks(pool, Array.init used id, used, all)
               [| for b in 0 .. used - 1 do
                      let rows = min bs (n - b * bs)
                      for run in 0 .. pool.Layers * 2 * heads - 1 do
                          yield! all.[b * blockFloats + run * bs * hd .. b * blockFloats + run * bs * hd + rows * hd - 1]
                  yield! all.[used * blockFloats ..] |] |]
    interface IDisposable with
        member _.Dispose() =
            (engine :> IDisposable).Dispose()
            (gpu :> IComputeBackend).Dispose()
            (cpu :> IDisposable).Dispose()

/// One step of four rows of a single sequence over the identity table, at positions start ..
/// start + 3, every row sampled: their logits.
let private sampledStep (t: Transformer) (tokens: int[]) (start: int) =
    let b = StepBatch(t.Limits)
    for r in 0 .. 3 do
        b.Tokens.[r] <- tokens.[r]
        b.Positions.[r] <- start + r
        b.Slots.[r] <- start + r
        b.TableOffsets.[r] <- 0
        b.Lengths.[r] <- start + r + 1
        b.SampleRows.[r] <- r
    for i in 0 .. t.Blocks - 1 do b.Tables.[i] <- i
    b.Rows <- 4
    b.TableLength <- (start + 3) / t.BlockSize + 1
    b.SampleCount <- 4
    t.Step b |> ignore
    [| for r in 0 .. 3 -> Array.copy (t.Logits r) |]

/// Steps of two sequences decoding side by side, positions 0 .. 5 one step at a time, both rows
/// sampled: sequence A in block a, B in block b, the table [a; b] (A's offset 0, B's 1) or, when
/// reversed, [b; a] (A's offset 1, B's 0). Their logits in order.
let private twoSequences (t: Transformer) (a: int) (b: int) (reversed: bool) =
    let batch = StepBatch(t.Limits)
    [| for p in 0 .. 5 do
           let offsetA, offsetB = if reversed then 1, 0 else 0, 1
           batch.Tokens.[0] <- 4 + p
           batch.Positions.[0] <- p
           batch.Slots.[0] <- a * t.BlockSize + p
           batch.TableOffsets.[0] <- offsetA
           batch.Lengths.[0] <- p + 1
           batch.Tokens.[1] <- 9 + 2 * p
           batch.Positions.[1] <- p
           batch.Slots.[1] <- b * t.BlockSize + p
           batch.TableOffsets.[1] <- offsetB
           batch.Lengths.[1] <- p + 1
           batch.Tables.[offsetA] <- a
           batch.Tables.[offsetB] <- b
           batch.TableLength <- 2
           batch.Rows <- 2
           batch.SampleRows.[0] <- 0
           batch.SampleRows.[1] <- 1
           batch.SampleCount <- 2
           t.Step batch |> ignore
           yield Array.copy (t.Logits 0)
           yield Array.copy (t.Logits 1) |]

/// A run of steps of every shape the tests need: a prompt of eighteen tokens, two rows then
/// steps of four rows from position 2, the last one across a block boundary (two key summaries
/// where the others have one), none sampled; a prompt of ten in steps of four, four and two rows
/// (the last one sampled); decoding one row at a time with and without logits; steps of four
/// rows sampling one, then steps of four rows sampling all four; two sequences over blocks 3 and
/// 2, then 2 and 3, then 3 and 2 with the table reversed (one shape over other tables and
/// offsets); a mean-pooled embedding (steps of hidden states). Returns every logits row and the
/// embedding in order, and the KV pools right after the step across the boundary.
let private session (t: Transformer) (pools: int -> float32[][]) (between: int -> unit) =
    let tokens = [| 5; 9; 2; 11; 7; 3; 14; 1; 8; 6 |]
    let out = ResizeArray<float32[]>()
    let long = Array.init 18 (fun i -> tokens.[i % tokens.Length] + i % 3)
    t.Prefill(long, 0, 2, 0, false) |> ignore
    t.Prefill(long, 2, long.Length - 2, 2, false) |> ignore
    out.AddRange(pools long.Length)
    out.Add(Array.copy (t.Prefill(tokens, 0, tokens.Length, 0, true)).Value)
    for pos in tokens.Length .. tokens.Length + 13 do
        between pos
        match t.Forward(tokens.[pos % tokens.Length], pos, pos % 4 <> 3) with
        | ValueSome logits -> out.Add(Array.copy logits)
        | ValueNone -> ()
    // Four rows sampling one, then four rows sampling four: the same rows and key summaries.
    for _ in 1 .. 2 do
        out.Add(Array.copy (t.Prefill(tokens, 0, 4, 0, true)).Value)
    for k in 1 .. 3 do
        out.AddRange(sampledStep t [| 3 + k; 12; 7; 9 + k |] 4)
    t.WarmStep 4
    out.Add(Array.copy (t.Logits 3))
    out.AddRange(twoSequences t 3 2 false)
    out.AddRange(twoSequences t 2 3 false)
    out.AddRange(twoSequences t 3 2 true)
    out.Add(t.Embed(tokens, MeanPooling))
    // Positions 0 .. 9 were written again: the prompt is fed again before decoding goes on.
    out.Add(Array.copy (t.Prefill(tokens, 0, tokens.Length, 0, true)).Value)
    out.ToArray()

let private assertSame (expected: float32[][]) (actual: float32[][]) =
    Assert.Equal(expected.Length, actual.Length)
    for i in 0 .. expected.Length - 1 do
        TestSupport.assertSameBits $"logits row %d{i}" expected.[i] actual.[i]

[<Fact>]
let ``recorded regions replay the bits of plain steps`` () =
    let model = ReferenceModel.synthetic 41 GgmlType.Q8_0 false
    let onGpu i = i <> 1
    use plain = new Rig(model, onGpu, 0)
    let expected = session plain.Transformer plain.Pools ignore
    Assert.Equal(0, plain.Gpu.Made)
    use recorded = new Rig(model, onGpu, 8)
    // Layer 0 (parts 0 and 1), then layer 2 and the output (parts 4 to 6).
    Assert.Equal<struct (int * int)[]>([| struct (0, 1); struct (4, 6) |], recorded.Transformer.RecordedRegions)
    assertSame expected (session recorded.Transformer recorded.Pools ignore)
    // The KV pools too, key summaries included.
    assertSame (plain.Pools 24) (recorded.Pools 24)
    Assert.True(recorded.Transformer.Replays > int64 recorded.Gpu.Made, $"%d{recorded.Transformer.Replays} replays of %d{recorded.Gpu.Made} recordings")
    Assert.Equal(recorded.Gpu.Live, recorded.Transformer.Recordings)
    Assert.Equal(0, recorded.Gpu.Aborted)
    Assert.Equal(0, recorded.Gpu.StaleReplays)
    // Lowering the limit keeps each region's most recently used recordings.
    recorded.Transformer.RecordingsPerRegion <- 1
    Assert.True(recorded.Transformer.Recordings <= 2 && recorded.Gpu.Live = recorded.Transformer.Recordings)
    assertSame expected (session recorded.Transformer recorded.Pools ignore)
    // Lowering the limit to none releases every recording; steps go on, plain.
    recorded.Transformer.RecordingsPerRegion <- 0
    Assert.Equal(0, recorded.Gpu.Live)
    Assert.Equal(0, recorded.Transformer.Recordings)
    Assert.Throws<ArgumentOutOfRangeException>(fun () -> recorded.Transformer.RecordingsPerRegion <- -1) |> ignore

[<Fact>]
let ``interrupted, failed, stale and evicted recordings leave the bits unchanged`` () =
    let model = ReferenceModel.synthetic 43 GgmlType.Q4_K false
    let onGpu i = i <> 1
    use plain = new Rig(model, onGpu, 0)
    let expected = session plain.Transformer plain.Pools ignore
    // Two failed recordings (an interruption, an error): aborted, retried at a later sighting.
    use retried = new Rig(model, onGpu, 8)
    retried.Gpu.FailNext <- 2
    retried.Gpu.FailAt <- 5
    retried.Gpu.FailBegins <- 1
    assertSame expected (session retried.Transformer retried.Pools ignore)
    Assert.Equal(3, retried.Gpu.Aborted)
    Assert.True(retried.Gpu.Made > 0)
    // Recordings that always fail: each shape gives up after three in a row and runs plain for
    // good, so the aborted recordings stop growing (three per shape) once every shape was seen
    // four times; with one recording per region the shapes outnumber what the table keeps and
    // are pruned, but not the shapes that gave up.
    for perRegion in [ 8; 1 ] do
        use failing = new Rig(model, onGpu, perRegion)
        failing.Gpu.FailNext <- Int32.MaxValue
        let mutable previous = -1
        let mutable sessions = 0
        while failing.Gpu.Aborted <> previous && sessions < 8 do
            previous <- failing.Gpu.Aborted
            assertSame expected (session failing.Transformer failing.Pools ignore)
            sessions <- sessions + 1
        Assert.Equal(previous, failing.Gpu.Aborted)
        Assert.True(previous > 0 && previous % 3 = 0, $"%d{previous} aborted recordings after %d{sessions} sessions")
        Assert.Equal(0, failing.Gpu.Made)
    // A new generation mid-run: the stale recordings are dropped and made again.
    use stale = new Rig(model, onGpu, 8)
    let mutable before = 0
    let bump pos =
        if pos = 16 then
            before <- stale.Gpu.Made
            stale.Gpu.Generation <- stale.Gpu.Generation + 1
    assertSame expected (session stale.Transformer stale.Pools bump)
    Assert.True(stale.Gpu.Made > before && before > 0, $"%d{before} recordings before the new generation, %d{stale.Gpu.Made} after")
    Assert.Equal(0, stale.Gpu.StaleReplays)
    Assert.Equal(stale.Gpu.Live, stale.Transformer.Recordings)
    // One recording per region: shapes take turns evicting each other, and the shapes seen without
    // a recording are pruned whenever they reach four times what the recordings hold.
    use evicting = new Rig(model, onGpu, 1)
    let mutable most = 0
    assertSame expected (session evicting.Transformer evicting.Pools (fun _ -> most <- max most evicting.Transformer.ShapesKnown))
    Assert.True(most <= 4 * 1 * 2, $"%d{most} shapes known with room for 8")
    Assert.True(evicting.Transformer.Recordings <= 2, $"%d{evicting.Transformer.Recordings} recordings kept for two regions")
    Assert.Equal(evicting.Gpu.Live, evicting.Transformer.Recordings)
    Assert.True(evicting.Gpu.Made > evicting.Gpu.Live)
    Assert.Equal(0, evicting.Gpu.StaleReplays)

[<Fact>]
let ``a MoE records its attention, and profiles and hidden-state observers run plain`` () =
    let model = ReferenceModel.synthetic 47 GgmlType.Q8_0 true
    use plain = new Rig(model, (fun _ -> true), 0)
    let expected = session plain.Transformer plain.Pools ignore
    use recorded = new Rig(model, (fun _ -> true), 8)
    // Each layer's attention alone (its experts route on the host), the output alone.
    Assert.Equal<struct (int * int)[]>([| struct (0, 0); struct (2, 2); struct (4, 4); struct (6, 6) |], recorded.Transformer.RecordedRegions)
    assertSame expected (session recorded.Transformer recorded.Pools ignore)
    Assert.True(recorded.Transformer.Replays > 0L)
    // A profile times every phase, an observer reads hidden states between layers: no replay.
    let replays = recorded.Transformer.Replays
    recorded.Transformer.Profile <- Some(ForwardProfile())
    assertSame expected (session recorded.Transformer recorded.Pools ignore)
    recorded.Transformer.Profile <- None
    let observer =
        { new IForwardObserver with
            member _.CaptureHiddenStates = true
            member _.OnHiddenState(_, _, _) = ()
            member _.OnExpertRouting(_, _, _, _) = ()
            member _.OnLogits(_, _) = () }
    recorded.Transformer.AddObserver observer
    assertSame expected (session recorded.Transformer recorded.Pools ignore)
    recorded.Transformer.RemoveObserver observer
    Assert.Equal(replays, recorded.Transformer.Replays)
    assertSame expected (session recorded.Transformer recorded.Pools ignore)
    Assert.True(recorded.Transformer.Replays > replays)
