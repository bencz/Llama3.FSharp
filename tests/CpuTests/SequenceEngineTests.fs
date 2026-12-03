/// The sequence engine: sequences batched in steps compute what each computes alone (chats,
/// single prompts, embeddings, logits), from any number of threads; a pool too small for all of
/// them preempts the less urgent and recomputes exactly; a sequence nothing can make room for
/// fails alone; the hook between two tokens injects and halts; cancelled, abandoned and failed
/// runs stop without disturbing the others; a session given back under pressure comes back from
/// its file; a disposed engine fails what it did not complete.
module Llama3.Tests.SequenceEngineTests

open System
open System.IO
open System.Threading
open System.Threading.Tasks
open Xunit
open Llama3
open Llama3.Backend.Cpu
open Llama3.Core
open Llama3.Runtime
open Llama3.Tests.GgufWriter

/// A CPU backend whose block reads or products fail on demand: a device that goes away.
type FlakyBackend(inner: IComputeBackend) =
    let mutable reads = 0
    member val FailReadsAfter = Int32.MaxValue with get, set
    /// WriteBlocks calls allowed before they fail.
    member val FailWritesAfter = Int32.MaxValue with get, set
    member val FailProducts = false with get, set
    /// LoadWeights calls allowed before they fail.
    member val FailLoadWeightsAfter = Int32.MaxValue with get, set
    /// LoadWeights calls so far, and the owners they returned that were disposed.
    member val LoadWeightsCalls = 0 with get, set
    member val OwnersDisposed = 0 with get, set
    /// Whether block copies fail.
    member val FailCopies = false with get, set
    /// Called on the engine's thread with the number of block reads before each one.
    member val OnRead: int -> unit = ignore with get, set
    /// Called on the engine's thread before each layer's KV write of a step.
    member val OnWriteKv: unit -> unit = ignore with get, set
    /// ReadBlocks calls so far.
    member _.Reads = reads
    interface IComputeBackend with
        member _.Name = inner.Name
        member _.Kind = inner.Kind
        member _.DeviceIndex = inner.DeviceIndex
        member _.MemoryInfo = inner.MemoryInfo
        member _.Allocate(rows, columns) = inner.Allocate(rows, columns)
        member _.AllocateIndices length = inner.AllocateIndices length
        member _.Upload(source, destination, rows) = inner.Upload(source, destination, rows)
        member _.Download(source, destination, rows) = inner.Download(source, destination, rows)
        member _.UploadIndices(source, destination, count) = inner.UploadIndices(source, destination, count)
        member _.LoadWeight tensor = inner.LoadWeight tensor
        member this.LoadWeights tensors =
            this.LoadWeightsCalls <- this.LoadWeightsCalls + 1
            if this.LoadWeightsCalls > this.FailLoadWeightsAfter then raise (OutOfMemoryException "LoadWeights failed on purpose")
            let struct (weights, owner) = inner.LoadWeights tensors
            struct (weights, { new IDisposable with member _.Dispose() = this.OwnersDisposed <- this.OwnersDisposed + 1; owner.Dispose() })
        member _.AllocateMany(shapes, lengths) = inner.AllocateMany(shapes, lengths)
        member _.SliceRows(weight, first, count) = inner.SliceRows(weight, first, count)
        member _.CreateKvPool(blocks, blockSize, layers, kvHeads, headDim, summaries) = inner.CreateKvPool(blocks, blockSize, layers, kvHeads, headDim, summaries)
        member _.RmsNorm(output, x, rows, weight, eps) = inner.RmsNorm(output, x, rows, weight, eps)
        member _.HeadRmsNorm(x, rows, weight, heads, headDim, eps) = inner.HeadRmsNorm(x, rows, weight, heads, headDim, eps)
        member this.MatMul(output, x, rows, weight) =
            if this.FailProducts then raise (IOException "the device went away")
            inner.MatMul(output, x, rows, weight)
        member this.MatMulBatch(inputs, outputs, rows, weights) =
            if this.FailProducts then raise (IOException "the device went away")
            inner.MatMulBatch(inputs, outputs, rows, weights)
        member _.Add(target, other, rows) = inner.Add(target, other, rows)
        member _.AddBias(target, rows, bias) = inner.AddBias(target, rows, bias)
        member _.SwiGlu(gate, up, rows) = inner.SwiGlu(gate, up, rows)
        member _.Rope(q, k, rows, positions, spec) = inner.Rope(q, k, rows, positions, spec)
        member this.WriteKv(pool, layer, k, v, rows, slots) =
            this.OnWriteKv()
            inner.WriteKv(pool, layer, k, v, rows, slots)
        member _.SummarizeKeys(pool, layer, slots, summaryRows, count) = inner.SummarizeKeys(pool, layer, slots, summaryRows, count)
        member _.Attention(output, q, rows, pool, layer, attention, spec) = inner.Attention(output, q, rows, pool, layer, attention, spec)
        member this.CopyBlocks(pool, sources, destinations, count) =
            if this.FailCopies then raise (IOException "the device went away")
            inner.CopyBlocks(pool, sources, destinations, count)
        member this.ReadBlocks(pool, blocks, count, destination) =
            if reads >= this.FailReadsAfter then raise (IOException "the device went away")
            this.OnRead reads
            reads <- reads + 1
            inner.ReadBlocks(pool, blocks, count, destination)
        member this.WriteBlocks(pool, blocks, count, source) =
            if this.FailWritesAfter <= 0 then raise (IOException "the device went away")
            this.FailWritesAfter <- this.FailWritesAfter - 1
            inner.WriteBlocks(pool, blocks, count, source)
        member _.GatherRows(output, x, indices, count) = inner.GatherRows(output, x, indices, count)
        member _.ScatterRows(output, x, indices, count) = inner.ScatterRows(output, x, indices, count)
        member _.AddWeightedRows(target, x, weights, ranks, rows) = inner.AddWeightedRows(target, x, weights, ranks, rows)
        member _.Synchronize() = inner.Synchronize()
        member _.Recorder = inner.Recorder
    interface IDisposable with
        member _.Dispose() = ()

/// An execution engine over <paramref name="model"/> on <paramref name="cpu"/> (every layer, key
/// summaries kept) and the sequence engine over it: <paramref name="blocks"/> blocks of
/// <paramref name="blockSize"/> tokens, sequences of up to <paramref name="capacity"/> positions,
/// steps of <paramref name="stepRows"/> rows of which <paramref name="samples"/> may be sampled, no
/// stop token.
type Served(model: HostModel, cpu: IComputeBackend, blockSize: int, blocks: int, capacity: int, stepRows: int, samples: int) =
    let execution = Served.Bare(model, cpu, blockSize, blocks, capacity, stepRows, samples)
    let engine = new SequenceEngine(execution, Array.empty)
    new(model, cpu, blockSize, blocks, capacity, stepRows) = new Served(model, cpu, blockSize, blocks, capacity, stepRows, stepRows)
    new(model, cpu, blockSize, blocks) = new Served(model, cpu, blockSize, blocks, blocks * blockSize, 8)
    member _.Engine = engine
    member _.Execution = execution
    /// The execution engine alone (no sequence engine owns it).
    static member Bare(model: HostModel, cpu: IComputeBackend, blockSize: int, blocks: int, capacity: int, stepRows: int) =
        Served.Bare(model, cpu, blockSize, blocks, capacity, stepRows, stepRows)
    /// The execution engine alone, with <paramref name="samples"/> sampled rows per step.
    static member Bare(model: HostModel, cpu: IComputeBackend, blockSize: int, blocks: int, capacity: int, stepRows: int, samples: int) =
      let plan =
        { Mode = CpuOnly
          Gpus = []
          Capacity = capacity
          PoolTokens = blocks * blockSize
          Layers = Array.init model.Config.NumLayers (fun i -> { Layer = i; Attention = OnCpu; Ffn = OnCpu; Weights = Resident; KvCache = OnCpu })
          Output = OnCpu
          GpuBudgets = Array.empty
          GpuBytes = Array.empty
          StagingBytes = 0L
          Notes = [] }
      ExecutionEngine.Create(
          model, plan, cpu, Array.empty,
          { Blocks = blocks; BlockSize = blockSize; KeySummaries = true },
          // Tables as the planner sizes them: twice the sampled sequences, at most the rows.
          { MaxRows = stepRows; MaxTableEntries = min stepRows (2 * samples) * ((capacity + blockSize - 1) / blockSize); MaxSamples = samples })
    interface IDisposable with
        member _.Dispose() =
            (engine :> IDisposable).Dispose()
            (execution :> IDisposable).Dispose()

let greedyOf n = { GenerationSettings.Default with MaxNewTokens = n; Sampling = SamplingSettings.Greedy }

/// A job continuing session <paramref name="session"/> (salt 1) with <paramref name="tokens"/>.
let jobOf (tokens: int[]) (session: string voption) (settings: GenerationSettings) (priority: CpuPriority) =
    { Tokens = tokens
      SharedTokens = 0
      Salt = 1UL
      Session = session
      Settings = settings
      Priority = priority
      Hook = ValueNone
      Cancellation = CancellationToken.None }

/// Holds the engine's thread at the <paramref name="at"/>-th sampled token until released: a test
/// acts while the engine is between two steps.
type HoldAt(at: int) =
    let mutable calls = 0
    member val Entered = new ManualResetEventSlim(false)
    member val Gate = new ManualResetEventSlim(false)
    interface ITokenHook with
        member this.After(_, _) =
            calls <- calls + 1
            if calls = at then
                this.Entered.Set()
                // Bounded: a test that fails before it releases the engine must not hang it.
                this.Gate.Wait(TimeSpan.FromMinutes 2.0) |> ignore
            Proceed

    /// Waits for the hold (bounded), runs <paramref name="action"/> while the engine is held, and
    /// releases it whatever happens.
    member this.While(action: unit -> 'T) : 'T =
        try
            Assert.True(this.Entered.Wait(TimeSpan.FromMinutes 2.0), "the run never reached the held token")
            action ()
        finally
            this.Gate.Set()

/// Waits for a run and returns its outcome and the tokens it published.
let finish (run: SequenceRun) =
    Llama3.Tests.TestWaits.within "the run" (fun () -> run.WaitBeyond(Int32.MaxValue, Int32.MaxValue))
    let outcome = run.Outcome
    outcome, Array.init run.Published run.Token

/// Feeds <paramref name="tokens"/> into session <paramref name="session"/> (one greedy token
/// sampled after them): the session then holds their keys and values.
let feed (engine: SequenceEngine) (session: string) (tokens: int[]) =
    finish (engine.Submit(jobOf tokens (ValueSome session) (greedyOf 1) CpuPriority.Normal)) |> fst

/// The blocks session <paramref name="session"/> holds, in table order, per pool (data, then
/// summaries), as ReadBlocks gives them.
let sessionBlocks (engine: SequenceEngine) (session: string) =
    engine.Invoke(fun () ->
        match engine.Manager.TryGetSession session with
        | ValueSome s ->
            let ids = s.Blocks.ToArray()
            [| for struct (backend, pool, _) in engine.Execution.KvLayers |> Array.distinctBy (fun (struct (_, p, _)) -> LanguagePrimitives.PhysicalHash p) ->
                   let perBlock = pool.Layers * 2 * pool.KvHeads * pool.BlockSize * pool.HeadDim + pool.Layers * pool.KvHeads * 2 * pool.HeadDim
                   let all = Array.zeroCreate<float32> (ids.Length * perBlock)
                   backend.ReadBlocks(pool, ids, ids.Length, all)
                   all |]
        | ValueNone -> Array.empty)

let private inTemp f = Llama3.Tests.TestFiles.inTempDirectory "llama3-engine-" f

let private modelOptions (steps: int) (context: int) (pool: int option) =
    { ModelOptions.Default with
        ExecutionMode = CpuOnly
        ContextLength = Some context
        KvPoolTokens = pool
        QuantizedCpuActivations = false
        CpuThreads = 2
        KvBlockSize = 4
        StepTokens = steps }

let private loadChat (dir: string) (options: ModelOptions) =
    let path = Path.Combine(dir, "chat.gguf")
    let path = if File.Exists path then path else writeModel dir "chat" (ReferenceModel.synthetic 41 GgmlType.Q8_0 false) 1
    Llama3.fromLoaded options (ModelLoader.load path None LoadOptions.Default)

let private conversations =
    [| for c in 0 .. 5 -> [ $"hello %d{c}"; String.replicate (c + 1) "more words "; $"the end of %d{c}" ] |]

/// Each conversation alone: its replies and the prompt tokens each turn fed.
let private alone (model: Llama3Model) (turns: string list) =
    use chat = model.CreateChat(systemPrompt = "a shared system prompt")
    turns |> List.map (fun t -> let r = chat.Send(t, greedyOf 5) in r.Text, r.PromptTokensFed)

[<Fact>]
let ``conversations from many threads compute what each computes alone`` () =
    inTemp (fun dir ->
        use model = loadChat dir (modelOptions 3 256 (Some 4096))
        // The system prompt's blocks are registered first, so every conversation reuses them
        // whatever the order (the prompt tokens each turn feeds do not depend on it).
        alone model conversations.[0] |> ignore
        let expected = conversations |> Array.map (alone model)
        // Every conversation at once, half of them as background work, twice over.
        for _ in 1 .. 2 do
            let actual =
                conversations
                |> Array.mapi (fun i turns ->
                    Task.Run(fun () ->
                        use _ = CpuPriorityScope.Enter(if i % 2 = 0 then CpuPriority.Interactive else CpuPriority.Background)
                        alone model turns))
                |> Llama3.Tests.TestWaits.results "the conversations"
            for i in 0 .. conversations.Length - 1 do
                Assert.Equal<(string * int) list>(expected.[i], actual.[i]))

[<Fact>]
let ``a pool smaller than every conversation together preempts and recomputes exactly`` () =
    inTemp (fun dir ->
        let expected =
            use model = loadChat dir (modelOptions 3 256 (Some 4096))
            alone model conversations.[0] |> ignore
            conversations |> Array.map (alone model)
        // One context of pool for six conversations, alive together: they take blocks from each
        // other and feed again what they lost.
        use model = loadChat dir (modelOptions 3 256 None)
        Assert.Equal(256, model.Plan.PoolTokens)
        use together = new Barrier(conversations.Length)
        let actual =
            conversations
            |> Array.map (fun turns ->
                Task.Factory.StartNew((fun () -> together.SignalAndWait(); alone model turns), TaskCreationOptions.LongRunning))
            |> Llama3.Tests.TestWaits.results "the conversations"
        for i in 0 .. conversations.Length - 1 do
            Assert.Equal<string list>(List.map fst expected.[i], List.map fst actual.[i])
        let fed (all: (string * int) list[]) = all |> Array.sumBy (List.sumBy snd)
        Assert.True(fed actual > fed expected, $"%d{fed actual} fed, %d{fed expected} alone")
        let stats = model.Engine.Stats
        Assert.Equal(0, stats.Sessions))

[<Fact>]
let ``a more urgent sequence takes the blocks of a less urgent one, which continues exactly`` () =
    let model = ReferenceModel.synthetic 23 GgmlType.Q8_0 false
    use backend = new CpuBackend({ CpuOptions.Default with Threads = 2; QuantizedActivations = false })
    let rng = Random 4
    let background = Array.init 10 (fun _ -> rng.Next(1, model.Config.VocabSize))
    let urgent = Array.init 120 (fun _ -> rng.Next(1, model.Config.VocabSize))
    let long = { greedyOf 400 with MaxTotalTokens = None }
    // Each alone (a pool of 256 tokens: 64 blocks of 4).
    let expectedBackground, expectedUrgent =
        use served = new Served(model, backend, 4, 64, 256, 8)
        let _, b = finish (served.Engine.Submit(jobOf background ValueNone long CpuPriority.Background))
        let _, u = finish (served.Engine.Submit(jobOf urgent ValueNone (greedyOf 5) CpuPriority.Interactive))
        b, u
    use served = new Served(model, backend, 4, 64, 256, 8)
    let engine = served.Engine
    // Once the background sequence holds more than the urgent one leaves free (its 150th token),
    // the engine is held between two steps while the urgent one is admitted.
    let hold = HoldAt 150
    let slow = engine.Submit { jobOf background ValueNone long CpuPriority.Background with Hook = ValueSome(hold :> ITokenHook) }
    let fast = hold.While(fun () -> engine.Submit(jobOf urgent ValueNone (greedyOf 5) CpuPriority.Interactive))
    let fastOutcome, fastTokens = finish fast
    let slowOutcome, slowTokens = finish slow
    Assert.True(engine.Preemptions > 0L)
    // What each held when it started: nothing (a preemption does not change it).
    Assert.Equal(0, slowOutcome.Cached)
    Assert.Equal(0, fastOutcome.Cached)
    Assert.Equal<int[]>(expectedUrgent, fastTokens)
    Assert.Equal<int[]>(expectedBackground, slowTokens)
    Assert.Equal(TokenLimit, fastOutcome.StopReason)
    Assert.Equal(ContextFull, slowOutcome.StopReason)

[<Fact>]
let ``idle sessions of any priority give blocks before a sequence fails, least recently parked first`` () =
    let model = ReferenceModel.synthetic 23 GgmlType.Q8_0 false
    use backend = new CpuBackend({ CpuOptions.Default with Threads = 2; QuantizedActivations = false })
    let rng = Random 8
    let tokens n = Array.init n (fun _ -> rng.Next(1, model.Config.VocabSize))
    // 16 blocks of 4: sessions parked at Interactive hold 15 of them.
    use served = new Served(model, backend, 4, 16, 64, 8)
    let engine = served.Engine
    let a = tokens 40
    let b = tokens 20
    finish (engine.Submit(jobOf a (ValueSome "a") (greedyOf 1) CpuPriority.Interactive)) |> ignore
    finish (engine.Submit(jobOf b (ValueSome "b") (greedyOf 1) CpuPriority.Interactive)) |> ignore
    Assert.Equal(40, engine.SessionLength "a")
    Assert.Equal(20, engine.SessionLength "b")
    // Background work the urgent sessions would refuse is served once nothing else could run:
    // they are caches of what they computed, and the least recently parked gives first.
    let request = tokens 30
    let expected =
        use alone = new Served(model, backend, 4, 16, 64, 8)
        snd (finish (alone.Engine.Submit(jobOf request ValueNone (greedyOf 2) CpuPriority.Background)))
    let outcome, generated = finish (engine.Submit(jobOf request ValueNone (greedyOf 2) CpuPriority.Background))
    Assert.Equal(TokenLimit, outcome.StopReason)
    Assert.Equal<int[]>(expected, generated)
    Assert.True(engine.SessionLength "a" < 40)
    Assert.Equal(20, engine.SessionLength "b")
    // A background session grows the same way, taking from a first.
    let c = Array.append b.[.. 1] (tokens 2)
    finish (engine.Submit(jobOf c (ValueSome "c") (greedyOf 1) CpuPriority.Background)) |> ignore
    let grow, _ = finish (engine.Submit(jobOf (Array.append c (tokens 30)) (ValueSome "c") (greedyOf 2) CpuPriority.Background))
    Assert.Equal(TokenLimit, grow.StopReason)
    Assert.True(engine.SessionLength "c" > 30)
    // Work as urgent as the sessions takes their blocks, least recently used first.
    let outcome, _ = finish (engine.Submit(jobOf (tokens 30) ValueNone (greedyOf 2) CpuPriority.Interactive))
    Assert.Equal(TokenLimit, outcome.StopReason)

[<Fact>]
let ``a sequence that stopped gives its blocks back before anything has to give way`` () =
    let model = ReferenceModel.synthetic 23 GgmlType.Q8_0 false
    use backend = new CpuBackend({ CpuOptions.Default with Threads = 2; QuantizedActivations = false })
    let rng = Random 17
    let first = Array.init 10 (fun _ -> rng.Next(1, model.Config.VocabSize))
    let second = Array.init 30 (fun _ -> rng.Next(1, model.Config.VocabSize))
    let expected =
        use served = new Served(model, backend, 4, 16, 64, 8)
        snd (finish (served.Engine.Submit(jobOf second ValueNone (greedyOf 3) CpuPriority.Normal)))
    // One context of pool: the first sequence runs to the end of the context, holding every block
    // when it stops; the second is admitted at its last token (the 54th sampled: 10 + 54 = 64), so
    // it lacks blocks in the very composition where the first stops.
    use served = new Served(model, backend, 4, 16, 64, 8)
    let engine = served.Engine
    let hold = HoldAt 54
    let full = engine.Submit { jobOf first ValueNone { greedyOf 400 with MaxTotalTokens = None } CpuPriority.Normal with Hook = ValueSome(hold :> ITokenHook) }
    let waiting = hold.While(fun () -> engine.Submit(jobOf second ValueNone (greedyOf 3) CpuPriority.Normal))
    let fullOutcome, _ = finish full
    Assert.Equal(ContextFull, fullOutcome.StopReason)
    let outcome, tokens = finish waiting
    Assert.Equal(TokenLimit, outcome.StopReason)
    Assert.Equal<int[]>(expected, tokens)

[<Fact>]
let ``a sequence waits for the blocks a session restore holds instead of failing`` () =
    let model = ReferenceModel.synthetic 23 GgmlType.Q8_0 false
    use backend = new CpuBackend({ CpuOptions.Default with Threads = 2; QuantizedActivations = false })
    use served = new Served(model, backend, 4, 16, 64, 8)
    let engine = served.Engine
    let prompt = Array.init 30 (fun i -> 2 + i)
    let _, expected = finish (engine.Submit(jobOf prompt ValueNone (greedyOf 3) CpuPriority.Normal))
    // A restore holds every block of the pool while it writes them.
    let held =
        engine.Invoke(fun () ->
            let m = engine.Manager
            let s =
                (m.Open
                    { Tokens = Array.init 64 (fun i -> 100 + i)
                      Provenance = Array.create 64 Llama3.Kv.Provenance.Prompt
                      Salt = 99UL
                      SaltOffset = 0
                      ExtraKey = 0UL
                      Session = ValueNone
                      Priority = int CpuPriority.Normal }).Value
            Assert.True(m.Reserve(s, 64))
            engine.BeginRestore()
            s)
    let waiting = engine.Submit(jobOf prompt ValueNone (greedyOf 3) CpuPriority.Normal)
    // Steps go by (another engine call runs between them) while it waits.
    for _ in 1 .. 20 do engine.Invoke(fun () -> ())
    Assert.False(waiting.IsCompleted)
    engine.Invoke(fun () ->
        engine.EndRestore()
        engine.Manager.Release held)
    let outcome, tokens = finish waiting
    Assert.Equal(TokenLimit, outcome.StopReason)
    Assert.Equal<int[]>(expected, tokens)

/// Inside an engine call: opens session <paramref name="session"/> (blocks of <paramref
/// name="blockSize"/> tokens) again with its first <paramref name="kept"/> tokens followed by
/// others (it diverges inside a sealed block) and reserves the rest, which lists a copy of that
/// block. Returns the sequence, the block copied and its private copy.
let private divergeInsideSealedBlock (engine: SequenceEngine) (blockSize: int) (session: string) (prompt: int[]) (kept: int) =
    engine.Invoke(fun () ->
        let m = engine.Manager
        let tokens = Array.append prompt.[.. kept - 1] [| 297; 298; 299 |]
        let s =
            (m.Open
                { Tokens = tokens
                  Provenance = Array.create tokens.Length Llama3.Kv.Provenance.Prompt
                  Salt = 1UL
                  SaltOffset = 0
                  ExtraKey = 0UL
                  Session = ValueSome session
                  Priority = int CpuPriority.Normal }).Value
        Assert.Equal(kept, s.Computed)
        let index = kept / blockSize
        let old = s.Blocks.[index]
        Assert.True(m.Reserve(s, tokens.Length - kept))
        struct (s, old, s.Blocks.[index]))

/// The data rows of blocks <paramref name="ids"/> on every pool, as ReadBlocks gives them.
let private blockData (engine: SequenceEngine) (ids: int[]) =
    engine.Invoke(fun () ->
        let seen = Collections.Generic.HashSet<obj>(HashIdentity.Reference)
        [| for struct (backend, pool, _) in engine.Execution.KvLayers do
             if seen.Add(box pool) then
               let data = pool.Layers * 2 * pool.KvHeads * pool.BlockSize * pool.HeadDim
               let summaries = pool.Layers * pool.KvHeads * 2 * pool.HeadDim
               let all = Array.zeroCreate<float32> (ids.Length * (data + summaries))
               backend.ReadBlocks(pool, ids, ids.Length, all)
               yield Array.init ids.Length (fun i -> all.[i * data .. (i + 1) * data - 1]) |])

[<Fact>]
let ``a copy a call lists lands before the next call reads the blocks`` () =
    let model = ReferenceModel.synthetic 23 GgmlType.Q8_0 false
    use backend = new CpuBackend({ CpuOptions.Default with Threads = 2; QuantizedActivations = false })
    use served = new Served(model, backend, 4, 16, 64, 8)
    let engine = served.Engine
    let prompt = Array.init 14 (fun i -> 2 + i)
    feed engine "a" prompt |> ignore
    // Positions 8 and 9 are kept of the sealed block 8..11: its private copy needs their rows.
    let struct (s, old, copy) = divergeInsideSealedBlock engine 4 "a" prompt 10
    Assert.NotEqual(old, copy)
    for pool in blockData engine [| old; copy |] do
        Assert.True(pool.[0] |> Array.exists (fun v -> v <> 0.0f))
        Assert.True((pool.[0] = pool.[1]), "the private copy differs from the block it copies")
    // The sequence then continues exactly: its next tokens are a fresh run's.
    engine.Invoke(fun () -> engine.Manager.Release s)
    let tokens = Array.append prompt.[.. 9] [| 297; 298; 299 |]
    let _, expected =
        use fresh = new Served(model, backend, 4, 16, 64, 8)
        finish (fresh.Engine.Submit(jobOf tokens ValueNone (greedyOf 4) CpuPriority.Normal))
    let _, resumed = finish (engine.Submit(jobOf tokens (ValueSome "a") (greedyOf 4) CpuPriority.Normal))
    Assert.Equal<int[]>(expected, resumed)

[<Fact>]
let ``a block copy that fails faults the engine and fails what waits`` () =
    let model = ReferenceModel.synthetic 23 GgmlType.Q8_0 false
    use cpu = new CpuBackend({ CpuOptions.Default with Threads = 2; QuantizedActivations = false })
    let flaky = new FlakyBackend(cpu)
    use served = new Served(model, flaky, 4, 16, 64, 8)
    let engine = served.Engine
    let prompt = Array.init 14 (fun i -> 2 + i)
    feed engine "a" prompt |> ignore
    flaky.FailCopies <- true
    divergeInsideSealedBlock engine 4 "a" prompt 10 |> ignore
    // The next step lands the copy first: the step's run fails with the copy's error, and the
    // engine admits nothing more (the copy belonged to a sequence outside the step).
    let waiting = engine.Submit(jobOf [| 5; 6; 7 |] ValueNone (greedyOf 4) CpuPriority.Normal)
    let failure = Assert.ThrowsAny<exn>(fun () -> finish waiting |> ignore)
    Assert.Contains("the device went away", failure.ToString())
    Assert.ThrowsAny<exn>(fun () -> engine.Invoke(fun () -> ()) |> ignore) |> ignore

[<Fact>]
let ``a call that meets a failing block copy fails with its error`` () =
    let model = ReferenceModel.synthetic 23 GgmlType.Q8_0 false
    use cpu = new CpuBackend({ CpuOptions.Default with Threads = 2; QuantizedActivations = false })
    let flaky = new FlakyBackend(cpu)
    use served = new Served(model, flaky, 4, 16, 64, 8)
    let engine = served.Engine
    let prompt = Array.init 14 (fun i -> 2 + i)
    feed engine "a" prompt |> ignore
    flaky.FailCopies <- true
    divergeInsideSealedBlock engine 4 "a" prompt 10 |> ignore
    // The next call lands the copy before it runs: it fails with the copy's error and never runs.
    let mutable ran = false
    let failure = Assert.ThrowsAny<exn>(fun () -> engine.Invoke(fun () -> ran <- true))
    Assert.IsType<IOException>(failure) |> ignore
    Assert.False ran
    // The engine is faulted: what comes next is refused with that error.
    let refused = Assert.Throws<InvalidOperationException>(fun () -> engine.Submit(jobOf [| 5 |] ValueNone (greedyOf 1) CpuPriority.Normal) |> ignore)
    Assert.IsType<IOException>(refused.InnerException) |> ignore

[<Fact>]
let ``when equals hold the pool the oldest keeps its blocks`` () =
    let model = ReferenceModel.synthetic 23 GgmlType.Q8_0 false
    use backend = new CpuBackend({ CpuOptions.Default with Threads = 2; QuantizedActivations = false })
    let rng = Random 23
    let older = Array.init 54 (fun _ -> rng.Next(1, model.Config.VocabSize))
    let newer = [| 7; 8 |]
    let olderJob = jobOf older ValueNone (greedyOf 4) CpuPriority.Normal
    // The newer one continues a session that holds its prompt: it decodes from its first step.
    let newerJob = jobOf newer (ValueSome "b") { greedyOf 400 with MaxTotalTokens = None } CpuPriority.Normal
    let expectedOlder, expectedNewer =
        use served = new Served(model, backend, 4, 15, 60, 8)
        let o = snd (finish (served.Engine.Submit olderJob))
        feed served.Engine "b" newer |> ignore
        o, snd (finish (served.Engine.Submit newerJob))
    // Both admitted together (the engine held), in a pool of 15 blocks: the older one fills its
    // prompt (14 blocks) in chunks while the newer decodes, and runs short with prompt rows still
    // to feed; the newer then runs short too, and is the first of them a step visits.
    use served = new Served(model, backend, 4, 15, 60, 8)
    let engine = served.Engine
    feed engine "b" newer |> ignore
    let hold = HoldAt 1
    let holder = engine.Submit { jobOf [| 3 |] ValueNone (greedyOf 1) CpuPriority.Normal with Hook = ValueSome(hold :> ITokenHook) }
    let struct (a, b) = hold.While(fun () -> struct (engine.Submit olderJob, engine.Submit newerJob))
    finish holder |> ignore
    let aOutcome, aTokens = finish a
    let _, bTokens = finish b
    Assert.True(engine.Preemptions > 0L)
    // The older one never gave way: its prompt was fed once.
    Assert.Equal(older.Length, aOutcome.Fed)
    Assert.Equal<int[]>(expectedOlder, aTokens)
    Assert.Equal<int[]>(expectedNewer, bTokens)

/// Injects two tokens after the second sampled token and halts after the fourth.
type private Scripted(injected: int[]) =
    let mutable calls = 0
    member val Seen = Collections.Generic.List<int>()
    interface ITokenHook with
        member this.After(tokens, _) =
            calls <- calls + 1
            this.Seen.Add tokens.Length
            match calls with
            | 2 -> Inject injected
            | 4 -> Halt
            | _ -> Proceed

[<Fact>]
let ``the hook between two tokens injects tokens the sequence then continues from, and halts it`` () =
    let model = ReferenceModel.synthetic 23 GgmlType.Q8_0 false
    use backend = new CpuBackend({ CpuOptions.Default with Threads = 2; QuantizedActivations = false })
    use served = new Served(model, backend, 4, 64, 256, 8)
    let engine = served.Engine
    let rng = Random 12
    let prompt = Array.init 9 (fun _ -> rng.Next(1, model.Config.VocabSize))
    let injected = [| 5; 6; 7 |]
    let hook = Scripted injected
    let outcome, published = finish (engine.Submit { jobOf prompt ValueNone (greedyOf 50) CpuPriority.Normal with Hook = ValueSome(hook :> ITokenHook) })
    Assert.Equal(Halted, outcome.StopReason)
    Assert.Equal(4, outcome.Sampled)
    Assert.Equal(4 + injected.Length, published.Length)
    Assert.Equal<int[]>(injected, published.[2 .. 4])
    // The hook saw the tokens before each sampled one.
    Assert.Equal<int list>([ 9; 10; 14; 15 ], List.ofSeq hook.Seen)
    // Each token after the injection is the greedy continuation of everything before it.
    let all = Array.append prompt published
    let logits = engine.Logits(all, CpuPriority.Normal)
    for i in [ 5; 6 ] do
        Assert.Equal(published.[i], Sampler.Argmax(ReadOnlySpan logits.[prompt.Length + i - 1]))
    // A token outside the vocabulary fails that run only, and none of the injection is published
    // (the valid token before it included).
    let bad = engine.Submit { jobOf prompt ValueNone (greedyOf 50) CpuPriority.Normal with Hook = ValueSome(Scripted [| 5; model.Config.VocabSize |] :> ITokenHook) }
    Llama3.Tests.TestWaits.within "the run" (fun () -> bad.WaitBeyond(Int32.MaxValue, Int32.MaxValue))
    Assert.Throws<ArgumentOutOfRangeException>(fun () -> bad.Outcome |> ignore) |> ignore
    Assert.Equal(2, bad.Published)
    let again, tokens = finish (engine.Submit(jobOf prompt ValueNone (greedyOf 2) CpuPriority.Normal))
    Assert.Equal(TokenLimit, again.StopReason)
    Assert.Equal<int[]>(published.[.. 1], tokens)

/// Cancels <paramref name="cts"/> when the <paramref name="at"/>-th token is sampled.
type private CancelAt(cts: CancellationTokenSource, at: int) =
    let mutable calls = 0
    interface ITokenHook with
        member _.After(_, _) =
            calls <- calls + 1
            if calls = at then cts.Cancel()
            Proceed

[<Fact>]
let ``cancelled and abandoned runs stop before their next step, and the engine goes on`` () =
    let model = ReferenceModel.synthetic 23 GgmlType.Q8_0 false
    use backend = new CpuBackend({ CpuOptions.Default with Threads = 2; QuantizedActivations = false })
    use served = new Served(model, backend, 4, 64, 256, 8)
    let engine = served.Engine
    let prompt = Array.init 11 (fun i -> 2 + 3 * i)
    let _, reference = finish (engine.Submit(jobOf prompt ValueNone (greedyOf 40) CpuPriority.Normal))
    // Cancelled when the third token is sampled: the run stops before the next step.
    use cts = new CancellationTokenSource()
    let outcome, published =
        finish (engine.Submit { jobOf prompt (ValueSome "c") (greedyOf 40) CpuPriority.Normal with Hook = ValueSome(CancelAt(cts, 3) :> ITokenHook); Cancellation = cts.Token })
    Assert.Equal(Cancelled, outcome.StopReason)
    Assert.Equal(3, outcome.Sampled)
    Assert.Equal<int[]>(reference.[.. 2], published)
    // The session keeps what the run computed: the prompt and the two tokens fed after it.
    Assert.Equal(prompt.Length + 2, engine.SessionLength "c")
    // Continued with the prompt alone: the session held all of it but the last token, which is
    // fed again for its logits.
    let continued, _ = finish (engine.Submit(jobOf prompt (ValueSome "c") (greedyOf 1) CpuPriority.Normal))
    Assert.Equal(prompt.Length - 1, continued.Cached)
    // Abandoned while the engine is held between two steps: it stops before the next one.
    let hold = HoldAt 5
    let long = engine.Submit { jobOf prompt ValueNone (greedyOf 200) CpuPriority.Normal with Hook = ValueSome(hold :> ITokenHook) }
    hold.While(fun () -> long.Abandon())
    let abandoned, _ = finish long
    Assert.Equal(Cancelled, abandoned.StopReason)
    Assert.Equal(5, abandoned.Sampled)
    // Cancelled before admission: nothing is fed.
    use before = new CancellationTokenSource()
    before.Cancel()
    let early, nothing = finish (engine.Submit { jobOf prompt ValueNone (greedyOf 40) CpuPriority.Normal with Cancellation = before.Token })
    Assert.Equal(Cancelled, early.StopReason)
    Assert.Equal(0, early.Fed)
    Assert.Empty(nothing)
    inTemp (fun dir ->
        use chatModel = loadChat dir (modelOptions 2 256 None)
        let settings = greedyOf 40
        let expected = (chatModel.GenerateStream("hello there", settings, ignore)).Text
        // A callback that raises gives the run up; the exception reaches the caller.
        Assert.Throws<InvalidDataException>(fun () ->
            chatModel.GenerateStream("hello there", settings, (fun _ -> raise (InvalidDataException "stop"))) |> ignore) |> ignore
        Assert.Equal(expected, (chatModel.GenerateStream("hello there", settings, ignore)).Text))

[<Fact>]
let ``a step that fails fails its sequences, drops their sessions, and the engine goes on`` () =
    let model = ReferenceModel.synthetic 23 GgmlType.Q8_0 false
    use inner = new CpuBackend({ CpuOptions.Default with Threads = 2; QuantizedActivations = false })
    let flaky = new FlakyBackend(inner)
    use served = new Served(model, flaky, 4, 64, 256, 8)
    let engine = served.Engine
    let prompt = Array.init 12 (fun i -> 3 + i)
    let _, expected = finish (engine.Submit(jobOf prompt ValueNone (greedyOf 6) CpuPriority.Normal))
    feed engine "kept" prompt |> ignore
    flaky.FailProducts <- true
    let failed = engine.Submit(jobOf (Array.append prompt [| 9 |]) (ValueSome "kept") (greedyOf 6) CpuPriority.Normal)
    Llama3.Tests.TestWaits.within "the run" (fun () -> failed.WaitBeyond(Int32.MaxValue, Int32.MaxValue))
    Assert.Throws<IOException>(fun () -> failed.Outcome |> ignore) |> ignore
    flaky.FailProducts <- false
    Assert.Equal(0, engine.SessionLength "kept")
    let _, again = finish (engine.Submit(jobOf prompt ValueNone (greedyOf 6) CpuPriority.Normal))
    Assert.Equal<int[]>(expected, again)

[<Fact>]
let ``embeddings and generations on one model batch without changing a bit`` () =
    inTemp (fun dir ->
        let path = writeModelWith dir "embed" (ReferenceModel.synthetic 19 GgmlType.Q8_0 false) 1 [ "qwen3.pooling_type", U32 1u ]
        use model = Llama3.fromLoaded (modelOptions 3 128 None) (ModelLoader.load path None LoadOptions.Default)
        let texts = [| for i in 0 .. 11 -> String.replicate (i + 1) $"text %d{i} " |]
        let expected = texts |> Array.map (fun t -> model.Embed t)
        let reply = (model.GenerateStream("hello there", greedyOf 8, ignore)).Text
        let embeddings = texts |> Array.map (fun t -> Task.Run(fun () -> model.Embed t))
        let replies = [| for _ in 1 .. 3 -> Task.Run(fun () -> (model.GenerateStream("hello there", greedyOf 8, ignore)).Text) |]
        let embedded = Llama3.Tests.TestWaits.results "the embeddings" embeddings
        for i in 0 .. texts.Length - 1 do
            TestSupport.assertSameBits texts.[i] expected.[i] embedded.[i]
        for r in Llama3.Tests.TestWaits.results "the replies" replies do Assert.Equal(reply, r))

[<Fact>]
let ``an embedding preempted and recomputed pools every row once`` () =
    let model = ReferenceModel.synthetic 23 GgmlType.Q8_0 false
    use backend = new CpuBackend({ CpuOptions.Default with Threads = 2; QuantizedActivations = false })
    let rng = Random 14
    let text = Array.init 200 (fun _ -> rng.Next(1, model.Config.VocabSize))
    let urgent = Array.init 120 (fun _ -> rng.Next(1, model.Config.VocabSize))
    let alone =
        use served = new Served(model, backend, 4, 64, 256, 8)
        served.Engine.Embed(text, MeanPooling, CpuPriority.Background)
    let flaky = new FlakyBackend(backend)
    use served = new Served(model, flaky, 4, 64, 256, 8)
    let engine = served.Engine
    // Once the embedding holds more than the urgent sequence leaves free, the urgent one is
    // submitted from inside a step: the embedding gives way and feeds again what it lost.
    let mutable admitted = false
    flaky.OnWriteKv <- fun () ->
        if not admitted && engine.Manager.Stats.FreeBlocks <= 20 then
            admitted <- true
            engine.Submit(jobOf urgent ValueNone (greedyOf 2) CpuPriority.Interactive) |> ignore
    let pooled = engine.Embed(text, MeanPooling, CpuPriority.Background)
    Assert.True admitted
    Assert.True(engine.Preemptions > 0L)
    TestSupport.assertSameBits "pooled" alone pooled

/// Reads the engine thread's allocation counter at two sampled tokens.
type private AllocationProbe(first: int, last: int) =
    let mutable calls = 0
    member val Bytes = -1L with get, set
    member val Start = 0L with get, set
    interface ITokenHook with
        member this.After(_, _) =
            calls <- calls + 1
            if calls = first then this.Start <- GC.GetAllocatedBytesForCurrentThread()
            elif calls = last then this.Bytes <- GC.GetAllocatedBytesForCurrentThread() - this.Start
            Proceed

[<Fact>]
let ``the engine allocates nothing per token in steady state`` () =
    let model = ReferenceModel.synthetic 23 GgmlType.Q8_0 false
    use backend = new CpuBackend({ CpuOptions.Default with Threads = 2; QuantizedActivations = false })
    use served = new Served(model, backend, 16, 64, 512, 8)
    // Between the 150th and the 250th token no growing array doubles: tokens and output at 128 and
    // 256, blocks and sealed blocks of 16 tokens at 9 and 17.
    let probe = AllocationProbe(150, 250)
    let outcome, _ = finish (served.Engine.Submit { jobOf [| 1; 2 |] ValueNone (greedyOf 300) CpuPriority.Normal with Hook = ValueSome(probe :> ITokenHook) })
    Assert.Equal(TokenLimit, outcome.StopReason)
    Assert.Equal(0L, probe.Bytes)

[<Fact>]
let ``an embedding does not wait for the generations of its level to end`` () =
    let model = ReferenceModel.synthetic 23 GgmlType.Q8_0 false
    use backend = new CpuBackend({ CpuOptions.Default with Threads = 2; QuantizedActivations = false })
    use served = new Served(model, backend, 4, 128, 512, 8)
    let engine = served.Engine
    let rng = Random 21
    let text = Array.init 60 (fun _ -> rng.Next(1, model.Config.VocabSize))
    let alone = engine.Embed(text, MeanPooling, CpuPriority.Normal)
    // A long generation decodes at the same level; the embedding takes turns with it.
    let hold = HoldAt 10
    let generation = engine.Submit { jobOf [| 5; 6 |] ValueNone (greedyOf 400) CpuPriority.Normal with Hook = ValueSome(hold :> ITokenHook) }
    // Admitted while the engine is held.
    let embedding = hold.While(fun () -> engine.SubmitEmbedding(text, MeanPooling, CpuPriority.Normal))
    Llama3.Tests.TestWaits.within "the run" (fun () -> embedding.WaitBeyond(Int32.MaxValue, Int32.MaxValue))
    embedding.Outcome |> ignore
    Assert.False(generation.IsCompleted)
    TestSupport.assertSameBits "embedding" alone embedding.Vector
    finish generation |> ignore

[<Fact>]
let ``the logits of a sequence are the forward pass's at every position`` () =
    let model = ReferenceModel.synthetic 23 GgmlType.Q8_0 false
    use backend = new CpuBackend({ CpuOptions.Default with Threads = 2; QuantizedActivations = false })
    let rng = Random 2
    let tokens = Array.init 30 (fun _ -> rng.Next(1, model.Config.VocabSize))
    use single = Served.Bare(model, backend, 4, 64, 256, 8)
    let forward = [| for p in 0 .. tokens.Length - 1 -> Array.copy (single.Forward(tokens.[p], p, true)).Value |]
    use served = new Served(model, backend, 4, 64, 256, 8)
    let logits = served.Engine.Logits(tokens, CpuPriority.Normal)
    for p in 0 .. tokens.Length - 1 do
        TestSupport.assertSameBits $"position %d{p}" forward.[p] logits.[p]

/// A step samples at most its sample rows (2 of 8 here): decoding sequences beyond them wait for
/// the next step, a prompt whose last token would sample past them stops one token short, and
/// scoring continues in the next step; every sequence still computes what it computes alone, and
/// prompts keep getting rows while many sequences decode.
[<Fact>]
let ``a step samples at most its sample rows and every sequence computes what it computes alone`` () =
    let model = ReferenceModel.synthetic 23 GgmlType.Q8_0 false
    use backend = new CpuBackend({ CpuOptions.Default with Threads = 2; QuantizedActivations = false })
    let rng = Random 5
    let prompts = [| for i in 0 .. 5 -> Array.init (3 + 5 * i) (fun _ -> rng.Next(1, model.Config.VocabSize)) |]
    let scored = Array.init 13 (fun _ -> rng.Next(1, model.Config.VocabSize))
    let expected, expectedLogits =
        use alone = new Served(model, backend, 4, 128, 128, 8)
        prompts |> Array.map (fun p -> snd (finish (alone.Engine.Submit(jobOf p ValueNone (greedyOf 7) CpuPriority.Normal)))),
        alone.Engine.Logits(scored, CpuPriority.Normal)
    use served = new Served(model, backend, 4, 128, 128, 8, 2)
    // Everything admitted at once while the engine is held.
    let hold = HoldAt 1
    let holder = served.Engine.Submit { jobOf [| 3 |] ValueNone (greedyOf 1) CpuPriority.Normal with Hook = ValueSome(hold :> ITokenHook) }
    let runs = hold.While(fun () -> prompts |> Array.map (fun p -> served.Engine.Submit(jobOf p ValueNone (greedyOf 7) CpuPriority.Normal)))
    let logits = Threading.Tasks.Task.Run(fun () -> served.Engine.Logits(scored, CpuPriority.Normal))
    finish holder |> ignore
    for i in 0 .. runs.Length - 1 do
        Assert.Equal<int[]>(expected.[i], snd (finish runs.[i]))
    let scoredLogits = logits.Result
    for p in 0 .. scored.Length - 1 do
        TestSupport.assertSameBits $"scored position %d{p}" expectedLogits.[p] scoredLogits.[p]

[<Fact>]
let ``a disposed engine fails what it has not completed and admits nothing`` () =
    let model = ReferenceModel.synthetic 23 GgmlType.Q8_0 false
    use backend = new CpuBackend({ CpuOptions.Default with Threads = 2; QuantizedActivations = false })
    let served = new Served(model, backend, 4, 64, 256, 8)
    let engine = served.Engine
    // One run holds the engine while it is disposed: none of them can have completed.
    let hold = HoldAt 2
    let held = engine.Submit { jobOf [| 3; 4 |] ValueNone (greedyOf 250) CpuPriority.Background with Hook = ValueSome(hold :> ITokenHook) }
    let runs, disposing =
        hold.While(fun () ->
            let runs = [| for i in 1 .. 8 -> engine.Submit(jobOf [| i; i + 1 |] ValueNone (greedyOf 250) CpuPriority.Background) |]
            let disposing = Task.Run(fun () -> (served :> IDisposable).Dispose())
            // Released once the engine is closing (admission refuses).
            let refused () =
                try
                    engine.Submit(jobOf [| 1 |] ValueNone (greedyOf 1) CpuPriority.Normal) |> ignore
                    false
                with :? ObjectDisposedException -> true
            Assert.True(SpinWait.SpinUntil((fun () -> refused ()), TimeSpan.FromMinutes 2.0))
            runs, disposing)
    Llama3.Tests.TestWaits.forTask "the disposal" disposing
    for run in Array.append [| held |] runs do
        Llama3.Tests.TestWaits.within "the run" (fun () -> run.WaitBeyond(Int32.MaxValue, Int32.MaxValue))
        Assert.Throws<ObjectDisposedException>(fun () -> run.Outcome |> ignore) |> ignore
    Assert.Throws<ObjectDisposedException>(fun () -> engine.Submit(jobOf [| 1 |] ValueNone (greedyOf 1) CpuPriority.Normal) |> ignore) |> ignore

[<Fact>]
let ``a session that went another way than its file is not replaced by it`` () =
    inTemp (fun dir ->
        let fp = Fingerprint.ofBytes "engine-test" (ReadOnlySpan "chat"B)
        /// Two turns (saved to a file when given), the first message replaced by a short one, then
        /// two more turns: the prompt tokens the last one feeds.
        let lastFed (session: string option) =
            use model = loadChat dir (modelOptions 3 256 None)
            use chat = model.CreateChat()
            for t in [ String.replicate 5 "a long first message "; "and again" ] do
                chat.Send(t, greedyOf 5) |> ignore
                session |> Option.iter (fun path -> chat.SaveSession(path, fp) |> ignore)
            let changed = chat.Messages |> Seq.toArray
            changed.[0] <- ChatMessage.Create(User, "short")
            chat.Load(changed, chat.Started)
            chat.Send("a third", greedyOf 5) |> ignore
            (chat.Send("a fourth", greedyOf 5)).PromptTokensFed
        // The session holds fewer tokens than the file, but not the file's: it is kept.
        Assert.Equal(lastFed None, lastFed (Some(Path.Combine(dir, "stale.kvs")))))

[<Fact>]
let ``a session given back under pressure comes back from its file`` () =
    inTemp (fun dir ->
        let fp = Fingerprint.ofBytes "engine-test" (ReadOnlySpan "chat"B)
        let turns = [ "hello there"; "and again"; "a third one" ]
        let expectedFed =
            use model = loadChat dir (modelOptions 3 128 None)
            use chat = model.CreateChat()
            turns |> List.map (fun t -> (chat.Send(t, greedyOf 5)).PromptTokensFed)
        // One context of pool: another conversation as urgent takes blocks of the first.
        use model = loadChat dir (modelOptions 3 128 None)
        let filler =
            let mutable k = 1
            while model.Tokenizer.Encode(String.replicate (k + 1) "fill ").Length < 100 do k <- k + 1
            String.replicate k "fill "
        let thirdFed (session: string option) =
            use chat = model.CreateChat()
            for t in turns |> List.take 2 do
                chat.Send(t, greedyOf 5) |> ignore
                session |> Option.iter (fun path -> chat.SaveSession(path, fp) |> ignore)
            do
                use other = model.CreateChat()
                other.Send(filler, greedyOf 5) |> ignore
            (chat.Send(turns.[2], greedyOf 5)).PromptTokensFed
        // Without a file the third turn feeds what the pressure took; with one, only its message.
        Assert.True(thirdFed None > expectedFed.[2])
        Assert.Equal(expectedFed.[2], thirdFed (Some(Path.Combine(dir, "chat.kvs")))))

/// Resident layer parts load each part's tensors together; when a part fails to load, what the
/// parts before it loaded is released (their owners) before the error propagates, and a source
/// that loaded disposes every owner once.
[<Fact>]
let ``a resident layer source releases what it loaded when a part fails`` () =
    let model = ReferenceModel.synthetic 3 GgmlType.Q8_0 false
    use cpu = new CpuBackend({ CpuOptions.Default with Threads = 1 })
    let flaky = new FlakyBackend(cpu)
    let parts = [| (0, model.Layers.[0], AttentionPart); (0, model.Layers.[0], FfnPart); (1, model.Layers.[1], AttentionPart) |]
    flaky.FailLoadWeightsAfter <- 2
    Assert.Throws<OutOfMemoryException>(fun () -> new ResidentLayerSource(flaky, parts) |> ignore) |> ignore
    Assert.Equal(3, flaky.LoadWeightsCalls)
    Assert.Equal(2, flaky.OwnersDisposed)
    // Loaded whole: one call per part, every owner disposed once with the source.
    let whole = new FlakyBackend(cpu)
    do
        use source = new ResidentLayerSource(whole, parts)
        Assert.Equal(3, whole.LoadWeightsCalls)
        Assert.Equal(0, whole.OwnersDisposed)
        Assert.NotNull((source :> ILayerSource).AcquireAttention 1)
    Assert.Equal(3, whole.OwnersDisposed)
