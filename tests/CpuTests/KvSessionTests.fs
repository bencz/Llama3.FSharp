/// KV sessions in files: a conversation saved, the process "restarted" (a new engine, other block
/// sizes), restored and continued exactly as if it had never stopped; damaged, foreign, oversized
/// and missing files refused without touching the cache another conversation holds; an engine
/// restored with the keys, values and key summaries of the uninterrupted one, bit for bit.
module Llama3.Tests.KvSessionTests

open System
open System.IO
open Xunit
open Llama3
open Llama3.Core
open Llama3.Runtime
open Llama3.Tests.GgufWriter

let private options blockSize context =
    { ModelOptions.Default with
        ExecutionMode = CpuOnly
        ContextLength = Some context
        QuantizedCpuActivations = false
        CpuThreads = 2
        KvBlockSize = blockSize
        StepTokens = 8 }

let private greedy n = { GenerationSettings.Default with MaxNewTokens = n; Sampling = SamplingSettings.Greedy }

let private inTempDirectory (f: string -> unit) =
    let dir = Directory.CreateTempSubdirectory("llama3-kvsession-").FullName
    try f dir
    finally Directory.Delete(dir, true)

let private fingerprintOf (path: string) = Fingerprint.ofFiles [| path |] 1

let private turns = [ "hello there"; "and again"; "a third turn \u00e7\u00e3o"; "fourth" ]

/// The uninterrupted conversation: each reply, the tokens each turn fed, and the final cache tokens.
let private reference (model: Llama3Model) =
    use chat = model.CreateChat()
    let results = turns |> List.map (fun t -> chat.Send(t, greedy 6))
    results |> List.map _.Text, results |> List.map _.PromptTokensFed, chat.History |> Seq.toArray

[<Fact>]
let ``a conversation saved, restored after a restart and continued is the uninterrupted one`` () =
    inTempDirectory (fun dir ->
        let modelPath = writeModel dir "chat" (ReferenceModel.synthetic 41 GgmlType.Q8_0 false) 1
        let fp = fingerprintOf modelPath
        let load blockSize context = Llama3.fromLoaded (options blockSize context) (ModelLoader.load modelPath None LoadOptions.Default)
        let refReplies, refFed, refHistory =
            use model = load 16 256
            reference model
        for split in 1 .. turns.Length - 1 do
            for blockSize in [ 16; 4; 32 ] do
                let session = Path.Combine(dir, $"s%d{split}-%d{blockSize}.kvs")
                // Before the restart: the first turns, then the session saved with the conversation.
                let saved, started, savedTokens =
                    use model = load 16 256
                    use chat = model.CreateChat()
                    for t in turns |> List.take split do chat.Send(t, greedy 6) |> ignore
                    let count = chat.SaveSession(session, fp)
                    Seq.toArray chat.Messages, chat.Started, count
                // After it: another engine (another block size), the conversation and its cache back.
                use model = load blockSize 256
                use chat = model.CreateChat()
                chat.Load(saved, started)
                match chat.RestoreSession(session, fp) with
                | Ok n -> Assert.Equal(savedTokens, n)
                | Error e -> failwith $"split %d{split}, block %d{blockSize}: %A{e}"
                Assert.Equal(savedTokens, chat.Position)
                let results = turns |> List.skip split |> List.map (fun t -> chat.Send(t, greedy 6))
                Assert.Equal<string list>(refReplies |> List.skip split, results |> List.map _.Text)
                // Each turn feeds what it fed without the restart: nothing earlier is recomputed.
                Assert.Equal<int list>(refFed |> List.skip split, results |> List.map _.PromptTokensFed)
                Assert.Equal<int[]>(refHistory, chat.History |> Seq.toArray))

[<Fact>]
let ``damaged, foreign and oversized sessions are refused and the conversation stays exact`` () =
    inTempDirectory (fun dir ->
        let modelPath = writeModel dir "chat" (ReferenceModel.synthetic 41 GgmlType.Q8_0 false) 1
        let otherPath = writeModel dir "other" (ReferenceModel.synthetic 7 GgmlType.Q8_0 false) 1
        let fp = fingerprintOf modelPath
        let load (path: string) context = Llama3.fromLoaded (options 16 context) (ModelLoader.load path None LoadOptions.Default)
        let refReplies, _, refHistory =
            use model = load modelPath 256
            reference model
        let session = Path.Combine(dir, "good.kvs")
        let saved, started =
            use model = load modelPath 256
            use chat = model.CreateChat()
            for t in turns |> List.take 2 do chat.Send(t, greedy 6) |> ignore
            chat.SaveSession(session, fp) |> ignore
            Seq.toArray chat.Messages, chat.Started
        let good = File.ReadAllBytes session
        let continuesExactly (model: Llama3Model) (path: string) (expected: KvSessionError -> bool) =
            use chat = model.CreateChat()
            chat.Load(saved, started)
            match chat.RestoreSession(path, fp) with
            | Ok _ -> failwith $"%s{path}: restored"
            | Error e -> Assert.True(expected e, $"%A{e}")
            Assert.Equal(0, chat.Position)
            let replies = turns |> List.skip 2 |> List.map (fun t -> (chat.Send(t, greedy 6)).Text)
            Assert.Equal<string list>(refReplies |> List.skip 2, replies)
            Assert.Equal<int[]>(refHistory, chat.History |> Seq.toArray)
        use model = load modelPath 256
        let variant (name: string) (bytes: byte[]) =
            let p = Path.Combine(dir, name)
            File.WriteAllBytes(p, bytes)
            p
        let flip (at: int) =
            let b = Array.copy good
            b.[at] <- b.[at] ^^^ 0x04uy
            b
        let damaged = function Damaged _ -> true | _ -> false
        for at in [ 0; 9; 17; 40; 61; 64; good.Length / 2; good.Length - 1 ] do
            continuesExactly model (variant $"flip%d{at}.kvs" (flip at)) damaged
        continuesExactly model (variant "cut.kvs" good.[.. good.Length - 5]) damaged
        continuesExactly model (variant "grown.kvs" (Array.append good [| 0uy |])) damaged
        continuesExactly model (variant "empty.kvs" [||]) damaged
        // The right bytes under another model's fingerprint.
        do
            use chat = model.CreateChat()
            match chat.RestoreSession(session, fingerprintOf otherPath) with
            | Error(Foreign _) -> ()
            | other -> failwith $"%A{other}"
        // Another geometry: a session of a model of other dimensions.
        let otherSession = Path.Combine(dir, "other.kvs")
        do
            let spec = ReferenceModel.SyntheticSpec.Create(9, GgmlType.Q8_0, false)
            let otherModelPath = writeModel dir "geometry" (ReferenceModel.syntheticWith { spec with Layers = spec.Layers + 1 }) 1
            use other = load otherModelPath 256
            use chat = other.CreateChat()
            chat.Send("hello there", greedy 2) |> ignore
            chat.SaveSession(otherSession, fp) |> ignore
        continuesExactly model otherSession (function Foreign _ -> true | _ -> false)
        // A context too short for the session.
        use small = load modelPath 16
        use chat = small.CreateChat()
        match chat.RestoreSession(session, fp) with
        | Error(TooLong(n, capacity)) -> Assert.True(n > capacity)
        | other -> failwith $"%A{other}")

[<Fact>]
let ``blocks moved through the host keep their data and the summaries the kernel computes`` () =
    let model = ReferenceModel.synthetic 5 GgmlType.Q8_0 false
    let config = model.Config
    use backend = new Llama3.Backend.Cpu.CpuBackend({ Llama3.Backend.Cpu.CpuOptions.Default with Threads = 1; QuantizedActivations = false })
    let cpu = backend :> IComputeBackend
    do
        let pool = cpu.CreateKvPool(6, 4, 2, config.NumKvHeads, config.HeadDim, true)
        let blockFloats = 2 * 2 * config.NumKvHeads * 4 * config.HeadDim
        let summaryFloats = 2 * config.NumKvHeads * 2 * config.HeadDim
        // Random keys in three blocks, summaries computed by the kernel (blocks 0, 1 whole, 2 cut at 2 rows).
        let rng = Random 3
        let data = Array.init (3 * (blockFloats + summaryFloats)) (fun _ -> float32 (rng.NextDouble() * 2.0 - 1.0))
        cpu.WriteBlocks(pool, [| 0; 1; 2 |], 3, data)
        let slots = cpu.AllocateIndices 3
        cpu.UploadIndices([| 3; 7; 9 |], slots, 3)
        let rows = cpu.AllocateIndices 3
        cpu.UploadIndices([| 0; 1; 2 |], rows, 3)
        for layer in 0 .. 1 do cpu.SummarizeKeys(pool, layer, slots, rows, 3)
        let kernel = Array.zeroCreate<float32> data.Length
        cpu.ReadBlocks(pool, [| 0; 1; 2 |], 3, kernel)
        Assert.True(ReadOnlySpan(data, 0, 3 * blockFloats).SequenceEqual(ReadOnlySpan(kernel, 0, 3 * blockFloats)))
        // Moving blocks through ReadBlocks/WriteBlocks keeps data and summaries exactly.
        cpu.WriteBlocks(pool, [| 5; 4; 3 |], 3, kernel)
        let moved = Array.zeroCreate<float32> data.Length
        cpu.ReadBlocks(pool, [| 5; 4; 3 |], 3, moved)
        Assert.True(ReadOnlySpan(kernel).SequenceEqual(ReadOnlySpan moved))
        Assert.Throws<ArgumentOutOfRangeException>(fun () -> cpu.ReadBlocks(pool, [| 6 |], 1, moved)) |> ignore
        Assert.Throws<ArgumentException>(fun () -> cpu.ReadBlocks(pool, [| 0; 1 |], 2, Array.zeroCreate 10)) |> ignore

/// An engine over the synthetic model with key summaries, its KV blocks read whole.
let private engineWith (model: HostModel) (cpu: IComputeBackend) (blockSize: int) =
    let plan =
        { Mode = CpuOnly
          Gpus = []
          Capacity = 64
          Layers = Array.init model.Config.NumLayers (fun i -> { Layer = i; Attention = OnCpu; Ffn = OnCpu; Weights = Resident; KvCache = OnCpu })
          Output = OnCpu
          GpuBudgets = Array.empty
          GpuBytes = Array.empty
          StagingBytes = 0L
          Notes = [] }
    ExecutionEngine.Create(model, plan, cpu, Array.empty, { Blocks = 64 / blockSize; BlockSize = blockSize; KeySummaries = true })

/// Every block of the engine's pools as ReadBlocks gives them (data, then summaries).
let private blocksOf (engine: ExecutionEngine) =
    [| for struct (backend, pool, _) in engine.KvLayers |> Array.distinctBy (fun (struct (_, p, _)) -> p) ->
           let perBlock = pool.Layers * 2 * pool.KvHeads * pool.BlockSize * pool.HeadDim + pool.Layers * pool.KvHeads * 2 * pool.HeadDim
           let all = Array.zeroCreate<float32> (pool.Blocks * perBlock)
           backend.ReadBlocks(pool, Array.init pool.Blocks id, pool.Blocks, all)
           all |]

[<Fact>]
let ``a restored engine holds the keys, values and key summaries of the uninterrupted one`` () =
    inTempDirectory (fun dir ->
        let model = ReferenceModel.synthetic 23 GgmlType.Q8_0 false
        use backend = new Llama3.Backend.Cpu.CpuBackend({ Llama3.Backend.Cpu.CpuOptions.Default with Threads = 1; QuantizedActivations = false })
        let cpu = backend :> IComputeBackend
        let fp = Fingerprint.ofBytes "kv-session-test" (ReadOnlySpan "synthetic 23"B)
        let rng = Random 11
        let tokens = Array.init 40 (fun _ -> rng.Next(1, model.Config.VocabSize))
        // 18 tokens: a partial last block under every block size used.
        let n = 18
        let feed (engine: ExecutionEngine) first last =
            [| for p in first .. last -> (engine.Forward(tokens.[p], p, true)).Value |]
        for savedBlock, restoredBlock in [ 4, 8; 8, 4; 16, 16; 2, 32 ] do
            let path = Path.Combine(dir, $"e%d{savedBlock}-%d{restoredBlock}.kvs")
            do
                use saved = engineWith model cpu savedBlock
                feed saved 0 (n - 1) |> ignore
                KvSession.save saved fp tokens.[.. n - 1] path
            use uninterrupted = engineWith model cpu restoredBlock
            feed uninterrupted 0 (n - 1) |> ignore
            use restored = engineWith model cpu restoredBlock
            let mutable claimed = false
            match KvSession.restore restored fp path (fun () -> claimed <- true) with
            | Ok back -> Assert.Equal<int[]>(tokens.[.. n - 1], back)
            | Error e -> failwith $"%A{e}"
            Assert.True claimed
            // Bit for bit: data of every position, zeros past n, the summaries the kernel computes.
            let expected = blocksOf uninterrupted
            let actual = blocksOf restored
            for p in 0 .. expected.Length - 1 do
                Assert.True(ReadOnlySpan(expected.[p]).SequenceEqual(ReadOnlySpan actual.[p]), $"saved %d{savedBlock}, restored %d{restoredBlock}")
            // And the continuation computes the same logits.
            let a = feed uninterrupted n (tokens.Length - 1)
            let b = feed restored n (tokens.Length - 1)
            for p in 0 .. a.Length - 1 do
                Assert.True(ReadOnlySpan(a.[p]).SequenceEqual(ReadOnlySpan b.[p]), $"position %d{n + p}"))

[<Fact>]
let ``a refused or missing session changes nothing, and an empty one round-trips`` () =
    inTempDirectory (fun dir ->
        let modelPath = writeModel dir "chat" (ReferenceModel.synthetic 41 GgmlType.Q8_0 false) 1
        let fp = fingerprintOf modelPath
        let load () = Llama3.fromLoaded (options 16 256) (ModelLoader.load modelPath None LoadOptions.Default)
        let _, refFed, refHistory =
            use model = load ()
            reference model
        use model = load ()
        // A conversation owns the cache; another chat's refused restores do not take it away.
        use chat = model.CreateChat()
        chat.Send(turns.[0], greedy 6) |> ignore
        let damaged = Path.Combine(dir, "damaged.kvs")
        File.WriteAllBytes(damaged, Array.create 200 7uy)
        use other = model.CreateChat()
        match other.RestoreSession(Path.Combine(dir, "absent.kvs"), fp) with
        | Error(Missing _) -> ()
        | r -> failwith $"%A{r}"
        match other.RestoreSession(damaged, fp) with
        | Error(Damaged _) -> ()
        | r -> failwith $"%A{r}"
        // Refusals that pass the header: content that fails its hash, another model's fingerprint.
        let good = Path.Combine(dir, "good.kvs")
        chat.SaveSession(good, fp) |> ignore
        let flipped = File.ReadAllBytes good
        flipped.[flipped.Length - 3] <- flipped.[flipped.Length - 3] ^^^ 0x10uy
        let badHash = Path.Combine(dir, "hash.kvs")
        File.WriteAllBytes(badHash, flipped)
        match other.RestoreSession(badHash, fp) with
        | Error(Damaged _) -> ()
        | r -> failwith $"%A{r}"
        match other.RestoreSession(good, Fingerprint.ofBytes "kv-session-test" (ReadOnlySpan "another"B)) with
        | Error(Foreign _) -> ()
        | r -> failwith $"%A{r}"
        let rest = turns |> List.skip 1 |> List.map (fun t -> chat.Send(t, greedy 6))
        Assert.Equal<int list>(refFed |> List.skip 1, rest |> List.map _.PromptTokensFed)
        Assert.Equal<int[]>(refHistory, chat.History |> Seq.toArray)
        // A chat that never spoke saves an empty session, which restores to nothing.
        use empty = model.CreateChat()
        let path = Path.Combine(dir, "empty.kvs")
        Assert.Equal(0, empty.SaveSession(path, fp))
        use again = model.CreateChat()
        match again.RestoreSession(path, fp) with
        | Ok 0 -> ()
        | r -> failwith $"%A{r}"
        Assert.Equal(0, again.Position))
