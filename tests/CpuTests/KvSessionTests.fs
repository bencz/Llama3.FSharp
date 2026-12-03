/// KV sessions in files: a conversation saved, the process "restarted" (a new engine, other block
/// sizes), restored and continued exactly as if it had never stopped; damaged, foreign, oversized
/// and missing files refused without touching what another conversation holds; a restored
/// session holding the keys, values and key summaries of the uninterrupted one, bit for bit; saves
/// that fail or meet a session giving its blocks back.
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

let private inTempDirectory f = Llama3.Tests.TestFiles.inTempDirectory "llama3-kvsession-" f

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
                    let saved = chat.SaveSession(session, fp)
                    Assert.Equal(chat.Position, saved.Written)
                    Seq.toArray chat.Messages, chat.Started, saved.Tokens
                // After it: another engine (another block size), the conversation and its cache back.
                use model = load blockSize 256
                use chat = model.CreateChat()
                chat.Load(saved, started)
                match chat.RestoreSession(session, fp) with
                | Ok r ->
                    Assert.Equal(savedTokens, r.Tokens)
                    Assert.Equal(0L, r.Dropped)
                | Error e -> failwith $"split %d{split}, block %d{blockSize}: %A{e}"
                Assert.Equal(savedTokens, chat.Position)
                let results = turns |> List.skip split |> List.map (fun t -> chat.Send(t, greedy 6))
                Assert.Equal<string list>(refReplies |> List.skip split, results |> List.map _.Text)
                // Each turn feeds what it fed without the restart: nothing earlier is recomputed.
                Assert.Equal<int list>(refFed |> List.skip split, results |> List.map _.PromptTokensFed)
                Assert.Equal<int[]>(refHistory, chat.History |> Seq.toArray))

/// The segments of a session file as its format lays them out: (first position, count, offset of
/// the header, bytes with the body), read from the bytes, up to the first unsound header. A body is
/// the tokens and a row of head-dim floats per run (layers x K|V x KV heads) and position.
/// Segment bytes holding <paramref name="positions"/> positions of the synthetic model 41.
let private segment (positions: int) =
    let c = (ReferenceModel.synthetic 41 GgmlType.Q8_0 false).Config
    64L + int64 positions * 4L * (1L + int64 c.NumLayers * 2L * int64 c.NumKvHeads * int64 c.HeadDim)

let private segmentsOf (bytes: byte[]) =
    let segments = Collections.Generic.List<struct (int * int * int * int)>()
    if bytes.Length >= 64 then
        let runs = BitConverter.ToInt32(bytes, 16) * 2 * BitConverter.ToInt32(bytes, 20)
        let headDim = BitConverter.ToInt32(bytes, 24)
        let mutable at = 64
        let mutable go = true
        while go && at + 64 <= bytes.Length do
            let count = BitConverter.ToInt32(bytes, at + 12)
            let size = 64 + 4 * count * (1 + runs * headDim)
            if BitConverter.ToUInt64(bytes, at) <> BitConverter.ToUInt64("LLKVSEG1"B, 0) || count < 1 || at + size > bytes.Length then go <- false
            else
                segments.Add(struct (BitConverter.ToInt32(bytes, at + 8), count, at, size))
                at <- at + size
    segments.ToArray()

/// A damaged file header, another model or geometry, a context too short and an empty file are
/// refused; damage after the header (in any part of any segment, a cut anywhere, bytes grown)
/// leaves that segment and the rest out and restores the segments before it. Either way the
/// conversation goes on exactly, feeding what the restore did not put back.
[<Fact>]
let ``damaged sessions restore their intact prefix or are refused, and the conversation stays exact`` () =
    inTempDirectory (fun dir ->
        let modelPath = writeModel dir "chat" (ReferenceModel.synthetic 41 GgmlType.Q8_0 false) 1
        let otherPath = writeModel dir "other" (ReferenceModel.synthetic 7 GgmlType.Q8_0 false) 1
        let fp = fingerprintOf modelPath
        let load (path: string) context = Llama3.fromLoaded (options 16 context) (ModelLoader.load path None LoadOptions.Default)
        let refReplies, _, refHistory =
            use model = load modelPath 256
            reference model
        // Three turns, saved after each.
        let session = Path.Combine(dir, "good.kvs")
        let saved, started, whole =
            use model = load modelPath 256
            use chat = model.CreateChat()
            // Segments of five positions: several per save, and saves that keep some of them.
            for t in turns |> List.take 3 do
                chat.Send(t, greedy 6) |> ignore
                chat.SaveSession(session, fp, segment 5) |> ignore
            Seq.toArray chat.Messages, chat.Started, chat.Position
        let good = File.ReadAllBytes session
        let segments = segmentsOf good
        Assert.True(segments.Length >= 2, $"%d{segments.Length} segments")
        let struct (lastFirst, lastCount, _, _) = segments.[segments.Length - 1]
        Assert.Equal(whole, lastFirst + lastCount)
        let continuesExactly (model: Llama3Model) (path: string) (expected: Result<KvRestored, KvSessionError> -> bool) =
            use chat = model.CreateChat()
            chat.Load(saved, started)
            let r = chat.RestoreSession(path, fp)
            Assert.True(expected r, $"%s{path}: %A{r}")
            let replies = turns |> List.skip 3 |> List.map (fun t -> (chat.Send(t, greedy 6)).Text)
            Assert.Equal<string list>(refReplies |> List.skip 3, replies)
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
        let damaged = function Error(Damaged _) -> true | _ -> false
        let restores tokens dropped = function Ok(r: KvRestored) -> r.Tokens = tokens && r.Dropped = int64 dropped | _ -> false
        // The file header: refused.
        for at in [ 0; 9; 17; 22; 26; 40; 50; 61 ] do
            continuesExactly model (variant $"header%d{at}.kvs" (flip at)) damaged
        // Any part of segment k (its magic, first, count, hash, CRC, tokens, rows, last byte): the
        // segments before it restored, the file from it on left out.
        for k, struct (first, _, offset, size) in Array.indexed segments do
            for at in [ 0; 9; 13; 21; 61; 64; 64 + (size - 64) / 2; size - 1 ] do
                continuesExactly model (variant $"flip%d{k}-%d{at}.kvs" (flip (offset + at))) (restores first (good.Length - offset))
            // A write torn inside segment k, at every kind of place.
            for keep in [ 1; 63; 64; size - 1 ] do
                continuesExactly model (variant $"cut%d{k}-%d{keep}.kvs" good.[.. offset + keep - 1]) (restores first keep)
            continuesExactly model (variant $"at%d{k}.kvs" good.[.. offset - 1]) (restores first 0)
        continuesExactly model (variant "grown.kvs" (Array.append good [| 0uy; 1uy; 2uy |])) (restores whole 3)
        // Whole, sound segments that do not follow: one taken out, one repeated. The chain stops
        // at the first that does not start where the previous ended.
        for k, struct (first, _, offset, size) in Array.indexed segments do
            if k < segments.Length - 1 then
                let without = Array.append good.[.. offset - 1] good.[offset + size ..]
                continuesExactly model (variant $"without%d{k}.kvs" without) (restores first (good.Length - size - offset))
            let repeated = Array.concat [ good.[.. offset + size - 1]; good.[offset .. offset + size - 1]; good.[offset + size ..] ]
            let struct (_, count, _, _) = segments.[k]
            continuesExactly model (variant $"twice%d{k}.kvs" repeated) (restores (first + count) (good.Length - offset))
        continuesExactly model (variant "empty.kvs" [||]) damaged
        continuesExactly model (variant "short.kvs" good.[.. 62]) damaged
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
        continuesExactly model otherSession (function Error(Foreign _) -> true | _ -> false)
        // A context too short for the session: refused, but the log knows the file, so a save of
        // a conversation that shares none of it starts again from the header.
        do
            use small = load modelPath 48
            use chat = small.CreateChat()
            match chat.RestoreSession(session, fp) with
            | Error(TooLong(n, capacity)) -> Assert.True(n > capacity)
            | other -> failwith $"%A{other}"
            chat.Send("hi", greedy 2) |> ignore
            let history = chat.History |> Seq.toArray
            let mutable common = 0
            while common < history.Length && history.[common] = refHistory.[common] do common <- common + 1
            let kept = segmentsOf (File.ReadAllBytes session) |> Array.filter (fun (struct (f, c, _, _)) -> f + c <= common) |> Array.sumBy (fun (struct (_, c, _, _)) -> c)
            Assert.Equal({ Tokens = chat.Position; Written = chat.Position - kept }, chat.SaveSession(session, fp))
            use roomy = load modelPath 256
            use back = roomy.CreateChat()
            match back.RestoreSession(session, fp) with
            | Ok r -> Assert.Equal({ Tokens = chat.Position; Dropped = 0L }, r)
            | other -> failwith $"%A{other}"
            Assert.Equal<int[]>(history, back.History |> Seq.toArray)
        // Another model's file under this name: refused, then replaced by this model's session.
        do
            use chat = model.CreateChat()
            chat.Send("hello there", greedy 2) |> ignore
            match chat.RestoreSession(otherSession, fp) with
            | Error(Foreign _) -> ()
            | other -> failwith $"%A{other}"
            chat.Send("and again", greedy 2) |> ignore
            let saved = chat.SaveSession(otherSession, fp)
            Assert.Equal({ Tokens = chat.Position; Written = chat.Position }, saved)
            use again = model.CreateChat()
            match again.RestoreSession(otherSession, fp) with
            | Ok r -> Assert.Equal(chat.Position, r.Tokens)
            | other -> failwith $"%A{other}")

/// Saving after every turn keeps what the file already holds of the conversation: each save
/// writes the positions from the last segment inside the common prefix of the file's tokens and
/// the conversation's on (the rest kept byte for byte), the file always restores the conversation
/// as it was at that save, and a save with nothing new writes nothing.
[<Theory; InlineData(0); InlineData(5); InlineData(1)>]
let ``saving after every turn writes only what the turn changed`` (positions: int) =
    inTempDirectory (fun dir ->
        let save (chat: ChatSession) (path: string) (fp: Fingerprint) =
            if positions = 0 then chat.SaveSession(path, fp) else chat.SaveSession(path, fp, segment positions)
        let modelPath = writeModel dir "chat" (ReferenceModel.synthetic 41 GgmlType.Q8_0 false) 1
        let fp = fingerprintOf modelPath
        let load () = Llama3.fromLoaded (options 16 256) (ModelLoader.load modelPath None LoadOptions.Default)
        let refReplies, refFed, refHistory =
            use model = load ()
            reference model
        let session = Path.Combine(dir, "turns.kvs")
        use model = load ()
        use chat = model.CreateChat()
        let mutable before = Array.empty<byte>
        let mutable held = Array.empty<int>
        for i, t in List.indexed turns do
            chat.Send(t, greedy 6) |> ignore
            let history = chat.History |> Seq.toArray
            let mutable common = 0
            while common < min held.Length history.Length && held.[common] = history.[common] do common <- common + 1
            let kept = segmentsOf before |> Array.filter (fun (struct (f, c, _, _)) -> f + c <= common) |> Array.sumBy (fun (struct (_, c, _, _)) -> c)
            let keptBytes = segmentsOf before |> Array.filter (fun (struct (f, c, _, _)) -> f + c <= common) |> Array.sumBy (fun (struct (_, _, _, size)) -> size)
            let saved = save chat session fp
            Assert.Equal({ Tokens = history.Length; Written = history.Length - kept }, saved)
            let after = File.ReadAllBytes session
            // What was kept is the same bytes.
            if before.Length > 0 then Assert.True(ReadOnlySpan(before, 0, 64 + keptBytes).SequenceEqual(ReadOnlySpan(after, 0, 64 + keptBytes)), $"turn %d{i}")
            Assert.Equal({ Tokens = history.Length; Written = 0 }, save chat session fp)
            Assert.True(ReadOnlySpan(after).SequenceEqual(ReadOnlySpan(File.ReadAllBytes session)))
            // The same chat restores the file its log keeps open, and goes on from it.
            match chat.RestoreSession(session, fp) with
            | Ok r -> Assert.Equal({ Tokens = history.Length; Dropped = 0L }, r)
            | Error e -> failwith $"%A{e}"
            before <- after
            held <- history
            // The file restores this point of the conversation, and the rest follows exactly.
            use other = load ()
            use restored = other.CreateChat()
            restored.Load(chat.Messages |> Seq.toArray, chat.Started)
            match restored.RestoreSession(session, fp) with
            | Ok r -> Assert.Equal({ Tokens = history.Length; Dropped = 0L }, r)
            | Error e -> failwith $"%A{e}"
            let rest = turns |> List.skip (i + 1) |> List.map (fun t -> restored.Send(t, greedy 6))
            Assert.Equal<string list>(refReplies |> List.skip (i + 1), rest |> List.map _.Text)
            Assert.Equal<int list>(refFed |> List.skip (i + 1), rest |> List.map _.PromptTokensFed)
            Assert.Equal<int[]>(refHistory, restored.History |> Seq.toArray)
        // A conversation that goes another way (an earlier message replaced): the file follows it,
        // keeping the segments before the change.
        let changed = chat.Messages |> Seq.toArray
        let userAt = changed |> Array.findIndex (fun m -> m.Role = User)
        changed.[userAt] <- ChatMessage.Create(User, "something else entirely")
        chat.Load(changed, chat.Started)
        chat.Send("after the change", greedy 6) |> ignore
        let saved = save chat session fp
        Assert.Equal(chat.Position, saved.Tokens)
        Assert.True(saved.Written > 0 && saved.Written <= chat.Position)
        use other = load ()
        use restored = other.CreateChat()
        restored.Load(chat.Messages |> Seq.toArray, chat.Started)
        match restored.RestoreSession(session, fp) with
        | Ok r -> Assert.Equal(chat.Position, r.Tokens)
        | Error e -> failwith $"%A{e}"
        Assert.Equal<int[]>(chat.History |> Seq.toArray, restored.History |> Seq.toArray)
        // Garbage after the last segment (a crash during a later save) is cut by the next save.
        let clean = File.ReadAllBytes session
        File.AppendAllBytes(session, [| 1uy; 2uy; 3uy |])
        do
            use third = other.CreateChat()
            third.Load(chat.Messages |> Seq.toArray, chat.Started)
            match third.RestoreSession(session, fp) with
            | Ok r -> Assert.Equal({ Tokens = chat.Position; Dropped = 3L }, r)
            | Error e -> failwith $"%A{e}"
            Assert.Equal({ Tokens = chat.Position; Written = 0 }, save third session fp)
        Assert.True(ReadOnlySpan(File.ReadAllBytes session).SequenceEqual(ReadOnlySpan clean))
        match restored.RestoreSession(session, fp) with
        | Ok r -> Assert.Equal({ Tokens = chat.Position; Dropped = 0L }, r)
        | Error e -> failwith $"%A{e}")

/// A KV block's layout: the tiles [layer][K|V][kv head] tile the block in that order with no gap or
/// overlap, the summary pairs [layer][kv head] tile the summaries, a host copy is the block plus,
/// when kept, its summaries, and sizes that are not positive or a block size that is no power of
/// two are refused.
[<Fact>]
let ``a KV block's layout tiles the block and its summaries in order`` () =
    for blockSize, layers, kvHeads, headDim in [ 1, 1, 1, 1; 4, 2, 2, 8; 16, 3, 5, 64; 256, 1, 8, 128 ] do
        let l = KvBlockLayout.Create(blockSize, layers, kvHeads, headDim)
        let mutable next = 0L
        for layer in 0 .. layers - 1 do
            for kind in 0 .. 1 do
                for head in 0 .. kvHeads - 1 do
                    Assert.Equal(next, l.Tile(layer, kind, head))
                    next <- next + l.TileFloats
        Assert.Equal(l.BlockFloats, next)
        let mutable summary = 0L
        for layer in 0 .. layers - 1 do
            for head in 0 .. kvHeads - 1 do
                Assert.Equal(summary, l.Summary(layer, head))
                summary <- summary + 2L * int64 headDim
        Assert.Equal(l.SummaryFloats, summary)
        Assert.Equal(l.BlockFloats + l.SummaryFloats, l.HostFloats true)
        Assert.Equal(l.BlockFloats, l.HostFloats false)
    for blockSize, layers, kvHeads, headDim in
        [ 0, 1, 1, 1; 3, 1, 1, 1; -4, 1, 1, 1; 4, 0, 1, 1; 4, 1, 0, 1; 4, 1, 1, -1
          // More floats than an int64 counts.
          1 <<< 30, 1 <<< 30, 1 <<< 30, 8 ] do
        Assert.Throws<ArgumentException>(fun () -> KvBlockLayout.Create(blockSize, layers, kvHeads, headDim) |> ignore) |> ignore
    // The largest offsets are counted in 64 bits, past any int32.
    let wide = KvBlockLayout.Create(1 <<< 20, 64, 64, 128)
    Assert.Equal(wide.BlockFloats - wide.TileFloats, wide.Tile(63, 1, 63))
    // A pool's layout is the one its sizes create, and its size the host floats of its blocks.
    use backend = new Llama3.Backend.Cpu.CpuBackend({ Llama3.Backend.Cpu.CpuOptions.Default with Threads = 1; QuantizedActivations = false })
    use pool = (backend :> IComputeBackend).CreateKvPool(3, 8, 2, 2, 16, true)
    Assert.Equal(KvBlockLayout.Create(8, 2, 2, 16), KvBlockLayout.Of pool)
    Assert.Equal(3L * (KvBlockLayout.Of pool).HostFloats true * 4L, pool.SizeInBytes)

/// The CPU backend refuses every invalid call of the shared contract with the exception it names,
/// and accepts every call at the limits.
[<Fact>]
let ``the CPU backend refuses invalid calls and accepts those at the limits as the contract says`` () =
    use backend = new Llama3.Backend.Cpu.CpuBackend({ Llama3.Backend.Cpu.CpuOptions.Default with Threads = 1; QuantizedActivations = false })
    use contract = Llama3.Tests.BackendContracts.contractOn backend
    for name, call, expected in contract.Invalid do
        let struct (ok, e) = Llama3.Tests.BackendContracts.refusedByContract call expected
        Assert.True(ok, $"%s{name}: %A{e}, expected %s{expected.Name} from the contract")
    for name, call in contract.Valid do
        let e = Record.Exception(fun () -> call ())
        Assert.True(isNull e, $"%s{name}: %A{e}")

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
        TestSupport.assertSameBits "summarized blocks" data.[.. 3 * blockFloats - 1] kernel.[.. 3 * blockFloats - 1]
        // Moving blocks through ReadBlocks/WriteBlocks keeps data and summaries exactly.
        cpu.WriteBlocks(pool, [| 5; 4; 3 |], 3, kernel)
        let moved = Array.zeroCreate<float32> data.Length
        cpu.ReadBlocks(pool, [| 5; 4; 3 |], 3, moved)
        TestSupport.assertSameBits "moved blocks" kernel moved
        Assert.Throws<ArgumentOutOfRangeException>(fun () -> cpu.ReadBlocks(pool, [| 6 |], 1, moved)) |> ignore
        Assert.Throws<ArgumentException>(fun () -> cpu.ReadBlocks(pool, [| 0; 1 |], 2, Array.zeroCreate 10)) |> ignore

/// A restore target: session "s" of salt 1, nothing shared.
let private target = { Session = "s"; Salt = 1UL; SharedOf = (fun _ -> 0); Priority = Llama3.Backend.Cpu.CpuPriority.Normal }

/// Records the logits of every sampled row.
type private LogitsRecorder() =
    member val Rows = Collections.Generic.List<float32[]>()
    interface IForwardObserver with
        member _.CaptureHiddenStates = false
        member _.OnHiddenState(_, _, _) = ()
        member _.OnExpertRouting(_, _, _, _) = ()
        member this.OnLogits(_, logits) = this.Rows.Add(Array.copy logits)

[<Fact>]
let ``a restored session holds the keys, values and key summaries of the uninterrupted one`` () =
    inTempDirectory (fun dir ->
        let model = ReferenceModel.synthetic 23 GgmlType.Q8_0 false
        use backend = new Llama3.Backend.Cpu.CpuBackend({ Llama3.Backend.Cpu.CpuOptions.Default with Threads = 1; QuantizedActivations = false })
        let cpu = backend :> IComputeBackend
        let fp = Fingerprint.ofBytes "kv-session-test" (ReadOnlySpan "synthetic 23"B)
        let rng = Random 11
        let tokens = Array.init 40 (fun _ -> rng.Next(1, model.Config.VocabSize))
        // 18 tokens: a partial last block under every block size used.
        let n = 18
        let c = model.Config
        let positionBytes = 4L * (1L + int64 c.NumLayers * 2L * int64 c.NumKvHeads * int64 c.HeadDim)
        /// The continuation of session "s" after the 18 tokens: the logits of every step.
        let continuation (served: SequenceEngineTests.Served) =
            let recorder = LogitsRecorder()
            served.Engine.Invoke(fun () -> served.Execution.Transformer.AddObserver recorder)
            SequenceEngineTests.finish (served.Engine.Submit(SequenceEngineTests.jobOf tokens (ValueSome "s") (SequenceEngineTests.greedyOf 3) Llama3.Backend.Cpu.CpuPriority.Normal)) |> ignore
            served.Engine.Invoke(fun () -> served.Execution.Transformer.RemoveObserver recorder)
            recorder.Rows.ToArray()
        // One segment, and segments of 3 and 7 positions written over two saves (10 positions,
        // then 18): segments crossing block boundaries, rows of one block from two segments.
        for savedBlock, restoredBlock, segmentPositions in [ 4, 8, 0; 8, 4, 0; 16, 16, 0; 2, 32, 0; 4, 8, 3; 16, 2, 7; 8, 8, 1 ] do
            let path = Path.Combine(dir, $"e%d{savedBlock}-%d{restoredBlock}-%d{segmentPositions}.kvs")
            do
                use saved = new SequenceEngineTests.Served(model, cpu, savedBlock, 64 / savedBlock)
                let engine = saved.Engine
                if segmentPositions = 0 then
                    SequenceEngineTests.feed engine "s" tokens.[.. n - 1] |> ignore
                    use log = new KvSessionLog(path, fp)
                    Assert.Equal({ Tokens = n; Written = n }, log.Sync(engine, "s"))
                else
                    use log = new KvSessionLog(path, fp, 64L + int64 segmentPositions * positionBytes)
                    SequenceEngineTests.feed engine "s" tokens.[.. 9] |> ignore
                    Assert.Equal({ Tokens = 10; Written = 10 }, log.Sync(engine, "s"))
                    SequenceEngineTests.feed engine "s" tokens.[.. n - 1] |> ignore
                    // The first save's segments all end by position 10: kept, the second writes the rest.
                    Assert.Equal({ Tokens = n; Written = n - 10 }, log.Sync(engine, "s"))
                    let segmentsOf positions = (positions + segmentPositions - 1) / segmentPositions
                    Assert.Equal(segmentsOf 10 + segmentsOf (n - 10), log.Segments)
            use uninterrupted = new SequenceEngineTests.Served(model, cpu, restoredBlock, 64 / restoredBlock)
            SequenceEngineTests.feed uninterrupted.Engine "s" tokens.[.. n - 1] |> ignore
            use restored = new SequenceEngineTests.Served(model, cpu, restoredBlock, 64 / restoredBlock)
            do
                use log = new KvSessionLog(path, fp)
                match log.Restore(restored.Engine, target) with
                | Ok back -> Assert.Equal({ Tokens = n; Dropped = 0L }, back)
                | Error e -> failwith $"%A{e}"
            Assert.Equal<int[]>(tokens.[.. n - 1], restored.Engine.SessionTokens "s")
            // Bit for bit: data of every position, zeros past n, the summaries the kernel computes.
            let expected = SequenceEngineTests.sessionBlocks uninterrupted.Engine "s"
            let actual = SequenceEngineTests.sessionBlocks restored.Engine "s"
            Assert.Equal(expected.Length, actual.Length)
            for p in 0 .. expected.Length - 1 do
                TestSupport.assertSameBits $"saved %d{savedBlock}, restored %d{restoredBlock}, position %d{p}" expected.[p] actual.[p]
            // And the continuation computes the same logits.
            let a = continuation uninterrupted
            let b = continuation restored
            Assert.Equal(a.Length, b.Length)
            for p in 0 .. a.Length - 1 do
                TestSupport.assertSameBits $"step %d{p}" a.[p] b.[p])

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
        // Another chat's refused restores take nothing from a conversation.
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
        // A refusal that passes the header: another model's fingerprint.
        let good = Path.Combine(dir, "good.kvs")
        chat.SaveSession(good, fp) |> ignore
        match other.RestoreSession(good, Fingerprint.ofBytes "kv-session-test" (ReadOnlySpan "another"B)) with
        | Error(Foreign _) -> ()
        | r -> failwith $"%A{r}"
        let rest = turns |> List.skip 1 |> List.map (fun t -> chat.Send(t, greedy 6))
        Assert.Equal<int list>(refFed |> List.skip 1, rest |> List.map _.PromptTokensFed)
        Assert.Equal<int[]>(refHistory, chat.History |> Seq.toArray)
        // A chat that never spoke saves an empty session, which restores to nothing.
        use empty = model.CreateChat()
        let path = Path.Combine(dir, "empty.kvs")
        Assert.Equal({ Tokens = 0; Written = 0 }, empty.SaveSession(path, fp))
        use again = model.CreateChat()
        match again.RestoreSession(path, fp) with
        | Ok { Tokens = 0; Dropped = 0L } -> ()
        | r -> failwith $"%A{r}"
        Assert.Equal(0, again.Position))

/// A save that fails while it reads the device (before its first segment, or after some of them)
/// keeps what earlier saves made durable: the file still restores at least the previous save, and
/// the next save writes only from the cut the failed one made, not the whole sequence again.
[<Fact>]
let ``a save that fails keeps what earlier saves wrote, and the next save starts from its cut`` () =
    inTempDirectory (fun dir ->
        let model = ReferenceModel.synthetic 23 GgmlType.Q8_0 false
        use inner = new Llama3.Backend.Cpu.CpuBackend({ Llama3.Backend.Cpu.CpuOptions.Default with Threads = 1; QuantizedActivations = false })
        let flaky = new SequenceEngineTests.FlakyBackend(inner)
        let fp = Fingerprint.ofBytes "kv-session-test" (ReadOnlySpan "synthetic 23"B)
        let c = model.Config
        let segmentOf positions = 64L + int64 positions * 4L * (1L + int64 c.NumLayers * 2L * int64 c.NumKvHeads * int64 c.HeadDim)
        let rng = Random 5
        let tokens = Array.init 18 (fun _ -> rng.Next(1, c.VocabSize))
        use served = new SequenceEngineTests.Served(model, flaky, 4, 16)
        let engine = served.Engine
        let feed n = SequenceEngineTests.feed engine "s" tokens.[.. n - 1] |> ignore
        /// Syncs with the device failing after <paramref name="reads"/> more block reads.
        let failing (log: KvSessionLog) (reads: int) =
            flaky.FailReadsAfter <- flaky.Reads + reads
            try Assert.Throws<IOException>(fun () -> log.Sync(engine, "s") |> ignore) |> ignore
            finally flaky.FailReadsAfter <- Int32.MaxValue
        // Segments of 3 positions after the first 10: [10, 13), [13, 16), [16, 18), one read each.
        for reads in [ 0; 1; 2 ] do
            let path = Path.Combine(dir, $"fail%d{reads}.kvs")
            do
                use log = new KvSessionLog(path, fp, segmentOf 3)
                feed 10
                Assert.Equal({ Tokens = 10; Written = 10 }, log.Sync(engine, "s"))
                feed 18
                failing log reads
                Assert.Equal(10, log.Tokens)
                // The same log restores (its writer closed first): at least the previous save.
                match log.Restore(engine, target) with
                | Ok r -> Assert.True(r.Tokens >= 10 && Seq.toArray log.HeldTokens = tokens.[.. log.Tokens - 1], $"%d{r.Tokens}")
                | Error e -> failwith $"%A{e}"
            do
                // A log that knows only the previous save (the failed one's segments forgotten).
                use log = new KvSessionLog(path, fp, segmentOf 3)
                feed 10
                Assert.Equal({ Tokens = 10; Written = 10 }, log.Sync(engine, "s"))
                feed 18
                failing log reads
                Assert.Equal({ Tokens = 18; Written = 8 }, log.Sync(engine, "s"))
            use log = new KvSessionLog(path, fp)
            match log.Restore(engine, target) with
            | Ok r -> Assert.Equal(18, r.Tokens)
            | Error e -> failwith $"%A{e}"
            Assert.Equal<int[]>(tokens, engine.SessionTokens "s"))

/// A save of a session that gives its blocks back while it is read (trimmed under pressure) ends
/// at the last whole segment read; a session holding a prefix of its file never shortens it.
[<Fact>]
let ``a save ends where the session gave its blocks back, and never shortens the file`` () =
    inTempDirectory (fun dir ->
        let model = ReferenceModel.synthetic 23 GgmlType.Q8_0 false
        use backend = new Llama3.Backend.Cpu.CpuBackend({ Llama3.Backend.Cpu.CpuOptions.Default with Threads = 1; QuantizedActivations = false })
        let fp = Fingerprint.ofBytes "kv-session-test" (ReadOnlySpan "synthetic 23"B)
        let c = model.Config
        let segmentOf positions = 64L + int64 positions * 4L * (1L + int64 c.NumLayers * 2L * int64 c.NumKvHeads * int64 c.HeadDim)
        let rng = Random 6
        let tokens = Array.init 40 (fun _ -> rng.Next(1, c.VocabSize))
        use served = new SequenceEngineTests.Served(model, backend, 4, 16, 64, 8)
        let engine = served.Engine
        let path = Path.Combine(dir, "trimmed.kvs")
        use log = new KvSessionLog(path, fp, segmentOf 4)
        SequenceEngineTests.feed engine "s" tokens |> ignore
        Assert.Equal({ Tokens = 40; Written = 40 }, log.Sync(engine, "s"))
        let bytes = File.ReadAllBytes path
        // Work as urgent takes most of the session's blocks.
        SequenceEngineTests.finish (engine.Submit(SequenceEngineTests.jobOf (Array.init 40 (fun i -> 1 + i)) ValueNone (SequenceEngineTests.greedyOf 2) Llama3.Backend.Cpu.CpuPriority.Normal)) |> ignore
        let held = engine.SessionLength "s"
        Assert.True(held < 40, $"%d{held}")
        // The session holds a prefix of the file: nothing is written, the file keeps the rest.
        Assert.Equal({ Tokens = 40; Written = 0 }, log.Sync(engine, "s"))
        Assert.Equal<byte[]>(bytes, File.ReadAllBytes path)
        // Restored from the file, the session holds all of it again.
        match log.Restore(engine, target) with
        | Ok r -> Assert.Equal(40, r.Tokens)
        | Error e -> failwith $"%A{e}"
        Assert.Equal<int[]>(tokens, engine.SessionTokens "s")
        // A save while the session gives its blocks back mid-read: at its third block read, a
        // sequence as urgent takes the session's tail on the engine's thread; the save ends after
        // that read, and the file restores those positions with their own keys and values.
        let flaky = new SequenceEngineTests.FlakyBackend(backend)
        use pressed = new SequenceEngineTests.Served(model, flaky, 4, 16, 64, 8)
        SequenceEngineTests.feed pressed.Engine "s" tokens |> ignore
        let other = Path.Combine(dir, "midway.kvs")
        use second = new KvSessionLog(other, fp, segmentOf 4)
        let start = flaky.Reads
        flaky.OnRead <- fun reads ->
            if reads = start + 2 then
                let m = pressed.Engine.Manager
                let taker =
                    m.Open
                        { Tokens = Array.init 50 (fun i -> 2 + i)
                          Provenance = Array.create 50 Llama3.Kv.Provenance.Prompt
                          Salt = 77UL
                          SaltOffset = 0
                          ExtraKey = 0UL
                          Session = ValueNone
                          Priority = int Llama3.Backend.Cpu.CpuPriority.Normal }
                Assert.True(m.Reserve(taker.Value, 49))
                m.Release taker.Value
        let saved = second.Sync(pressed.Engine, "s")
        flaky.OnRead <- ignore
        Assert.Equal({ Tokens = 12; Written = 12 }, saved)
        use fresh = new SequenceEngineTests.Served(model, backend, 4, 16, 64, 8)
        SequenceEngineTests.feed fresh.Engine "s" tokens.[.. 11] |> ignore
        use back = new SequenceEngineTests.Served(model, backend, 4, 16, 64, 8)
        use reader = new KvSessionLog(other, fp)
        match reader.Restore(back.Engine, target) with
        | Ok r -> Assert.Equal(12, r.Tokens)
        | Error e -> failwith $"%A{e}"
        Assert.Equal<int[]>(tokens.[.. 11], back.Engine.SessionTokens "s")
        let expected = SequenceEngineTests.sessionBlocks fresh.Engine "s"
        let actual = SequenceEngineTests.sessionBlocks back.Engine "s"
        Assert.Equal(expected.Length, actual.Length)
        for p in 0 .. expected.Length - 1 do
            TestSupport.assertSameBits $"position %d{p}" expected.[p] actual.[p])

/// A save while another sequence resumes the session and parks it again with other tokens ends
/// where the session stopped being the sequence it began reading: the file never pairs the first
/// tokens with the second sequence's keys and values.
[<Fact>]
let ``a save ends where its session was resumed by another sequence`` () =
    inTempDirectory (fun dir ->
        let model = ReferenceModel.synthetic 23 GgmlType.Q8_0 false
        use inner = new Llama3.Backend.Cpu.CpuBackend({ Llama3.Backend.Cpu.CpuOptions.Default with Threads = 1; QuantizedActivations = false })
        let flaky = new SequenceEngineTests.FlakyBackend(inner)
        let fp = Fingerprint.ofBytes "kv-session-test" (ReadOnlySpan "synthetic 23"B)
        let c = model.Config
        let segmentOf positions = 64L + int64 positions * 4L * (1L + int64 c.NumLayers * 2L * int64 c.NumKvHeads * int64 c.HeadDim)
        let rng = Random 13
        let tokens = Array.init 40 (fun _ -> rng.Next(1, c.VocabSize))
        let other = Array.append tokens.[.. 33] (Array.init 6 (fun _ -> rng.Next(1, c.VocabSize)))
        use served = new SequenceEngineTests.Served(model, flaky, 4, 64, 64, 8)
        let engine = served.Engine
        SequenceEngineTests.feed engine "s" tokens |> ignore
        let path = Path.Combine(dir, "resumed.kvs")
        use log = new KvSessionLog(path, fp, segmentOf 4)
        // At the second block read, another sequence continues the session with other tokens; it
        // runs one step and parks the session again before the save's next read.
        let start = flaky.Reads
        flaky.OnRead <- fun reads ->
            if reads = start + 1 then
                engine.Submit(SequenceEngineTests.jobOf other (ValueSome "s") (SequenceEngineTests.greedyOf 1) Llama3.Backend.Cpu.CpuPriority.Normal) |> ignore
        let saved = log.Sync(engine, "s")
        flaky.OnRead <- ignore
        // The resumed sequence parks again within a read or two (one step), long before the save
        // reaches the changed positions (34 on): the save stopped there, at whole segments.
        Assert.True(saved.Tokens >= 8 && saved.Tokens <= 32 && saved.Tokens % 4 = 0, $"%A{saved}")
        Assert.Equal<int[]>(other, engine.SessionTokens "s")
        // The file restores its tokens with their own keys and values.
        let n = saved.Tokens
        use fresh = new SequenceEngineTests.Served(model, inner, 4, 64, 64, 8)
        SequenceEngineTests.feed fresh.Engine "s" tokens.[.. n - 1] |> ignore
        use back = new SequenceEngineTests.Served(model, inner, 4, 64, 64, 8)
        use reader = new KvSessionLog(path, fp)
        match reader.Restore(back.Engine, target) with
        | Ok r -> Assert.Equal(n, r.Tokens)
        | Error e -> failwith $"%A{e}"
        let expected = SequenceEngineTests.sessionBlocks fresh.Engine "s"
        let actual = SequenceEngineTests.sessionBlocks back.Engine "s"
        Assert.Equal(expected.Length, actual.Length)
        for p in 0 .. expected.Length - 1 do
            TestSupport.assertSameBits $"position %d{p}" expected.[p] actual.[p])

/// A restore the pool cannot hold whole puts back the whole blocks it makes room for (and the file
/// keeps the rest); one whose device writes fail gives back every block it took; a file restored
/// with a shared prefix is continued under the same namespaces, and only under them.
[<Fact>]
let ``restores the pool cannot hold, that fail while they write, and that share a prefix`` () =
    inTempDirectory (fun dir ->
        let model = ReferenceModel.synthetic 23 GgmlType.Q8_0 false
        use inner = new Llama3.Backend.Cpu.CpuBackend({ Llama3.Backend.Cpu.CpuOptions.Default with Threads = 1; QuantizedActivations = false })
        let fp = Fingerprint.ofBytes "kv-session-test" (ReadOnlySpan "synthetic 23"B)
        let rng = Random 19
        let tokens = Array.init 60 (fun _ -> rng.Next(1, model.Config.VocabSize))
        let path = Path.Combine(dir, "whole.kvs")
        do
            use saved = new SequenceEngineTests.Served(model, inner, 4, 16, 64, 8)
            SequenceEngineTests.feed saved.Engine "s" tokens |> ignore
            use log = new KvSessionLog(path, fp)
            Assert.Equal({ Tokens = 60; Written = 60 }, log.Sync(saved.Engine, "s"))
        // A pool of 16 blocks where a more urgent session holds 8: half of the file fits.
        let flaky = new SequenceEngineTests.FlakyBackend(inner)
        use small = new SequenceEngineTests.Served(model, flaky, 4, 16, 64, 8)
        let engine = small.Engine
        SequenceEngineTests.finish (engine.Submit(SequenceEngineTests.jobOf (Array.init 32 (fun i -> 3 + i)) (ValueSome "x") (SequenceEngineTests.greedyOf 1) Llama3.Backend.Cpu.CpuPriority.Interactive)) |> ignore
        Assert.Equal(32, engine.SessionLength "x")
        use log = new KvSessionLog(path, fp)
        match log.Restore(engine, target) with
        | Ok r -> Assert.Equal({ Tokens = 32; Dropped = 0L }, r)
        | Error e -> failwith $"%A{e}"
        Assert.Equal<int[]>(tokens.[.. 31], engine.SessionTokens "s")
        Assert.Equal(32, engine.SessionLength "x")
        use fresh = new SequenceEngineTests.Served(model, inner, 4, 16, 64, 8)
        SequenceEngineTests.feed fresh.Engine "s" tokens.[.. 31] |> ignore
        let expected = SequenceEngineTests.sessionBlocks fresh.Engine "s"
        let actual = SequenceEngineTests.sessionBlocks engine "s"
        Assert.Equal(expected.Length, actual.Length)
        for p in 0 .. expected.Length - 1 do
            TestSupport.assertSameBits $"position %d{p}" expected.[p] actual.[p]
        // The file keeps what the pool could not hold.
        Assert.Equal({ Tokens = 60; Written = 0 }, log.Sync(engine, "s"))
        // Device writes that fail (with room for the rest of the file): the restore raises and
        // takes nothing with it.
        engine.ReleaseSession "x"
        flaky.FailWritesAfter <- 0
        Assert.Throws<IOException>(fun () -> log.Restore(engine, target) |> ignore) |> ignore
        flaky.FailWritesAfter <- Int32.MaxValue
        Assert.Equal(0, engine.SessionLength "s")
        Assert.Equal(16, engine.Stats.FreeBlocks)
        // Its hold on the engine ended with it.
        Assert.Equal(0, engine.Invoke(fun () -> engine.Restoring))
        // And the engine goes on: a restore that writes puts the whole file back.
        match log.Restore(engine, target) with
        | Ok r -> Assert.Equal(60, r.Tokens)
        | Error e -> failwith $"%A{e}"
        // A shared prefix of 8 tokens: the restored keys and values stay the conversation's own (a
        // file reaches no one else), so another sequence sharing those tokens computes them, while
        // the session continues whatever it shares.
        use roomy = new SequenceEngineTests.Served(model, inner, 4, 64, 64, 8)
        let shared = { target with SharedOf = fun _ -> 8 }
        match log.Restore(roomy.Engine, shared) with
        | Ok r -> Assert.Equal(60, r.Tokens)
        | Error e -> failwith $"%A{e}"
        let other = { SequenceEngineTests.jobOf (Array.append tokens.[.. 11] [| 7 |]) ValueNone (SequenceEngineTests.greedyOf 1) Llama3.Backend.Cpu.CpuPriority.Normal with SharedTokens = 8; Salt = 77UL }
        Assert.Equal(0, (fst (SequenceEngineTests.finish (roomy.Engine.Submit other))).Cached)
        let continueWith (sharedTokens: int) =
            let job = { SequenceEngineTests.jobOf (Array.append tokens [| 7 |]) (ValueSome "s") (SequenceEngineTests.greedyOf 1) Llama3.Backend.Cpu.CpuPriority.Normal with SharedTokens = sharedTokens }
            fst (SequenceEngineTests.finish (roomy.Engine.Submit job))
        Assert.Equal(60, (continueWith 8).Cached)
        Assert.Equal(60, (continueWith 4).Cached)
        // Salt 0 is the namespace every conversation shares: a restore into it is refused.
        Assert.Throws<ArgumentException>(fun () -> log.Restore(roomy.Engine, { shared with Salt = 0UL }) |> ignore) |> ignore)

/// A crash can leave a later save's segment followed by an earlier save's stale ones (the cut not
/// on the device): positions follow and every hash holds, but the chain does not, and the restore
/// stops after the later save's segment.
[<Fact>]
let ``a stale segment after a rewritten one is never restored`` () =
    inTempDirectory (fun dir ->
        let model = ReferenceModel.synthetic 23 GgmlType.Q8_0 false
        use backend = new Llama3.Backend.Cpu.CpuBackend({ Llama3.Backend.Cpu.CpuOptions.Default with Threads = 1; QuantizedActivations = false })
        let fp = Fingerprint.ofBytes "kv-session-test" (ReadOnlySpan "synthetic 23"B)
        let c = model.Config
        let positionBytes = 4 * (1 + c.NumLayers * 2 * c.NumKvHeads * c.HeadDim)
        let rng = Random 9
        let earlier = Array.init 18 (fun _ -> rng.Next(1, c.VocabSize))
        let later = Array.copy earlier
        later.[7] <- (earlier.[7] % (c.VocabSize - 1)) + 1
        let path = Path.Combine(dir, "spliced.kvs")
        use served = new SequenceEngineTests.Served(model, backend, 4, 16)
        let engine = served.Engine
        let before, after =
            use log = new KvSessionLog(path, fp, 64L + 3L * int64 positionBytes)
            SequenceEngineTests.feed engine "s" earlier |> ignore
            log.Sync(engine, "s") |> ignore
            let before = File.ReadAllBytes path
            SequenceEngineTests.feed engine "s" later |> ignore
            // The change at 7 falls in the segment [6, 9): kept [0, 6), rewritten from 6.
            Assert.Equal({ Tokens = 18; Written = 12 }, log.Sync(engine, "s"))
            before, File.ReadAllBytes path
        let segment = 64 + 3 * positionBytes
        // The later save's segment [6, 9), then the earlier save's [9, 12) onward.
        let spliced = Array.append after.[.. 64 + 3 * segment - 1] before.[64 + 3 * segment ..]
        File.WriteAllBytes(path, spliced)
        use log = new KvSessionLog(path, fp)
        match log.Restore(engine, target) with
        | Ok r -> Assert.Equal(9, r.Tokens)
        | Error e -> failwith $"%A{e}"
        Assert.Equal<int[]>(later.[.. 8], engine.SessionTokens "s"))

/// Keys and values computed by other engine numerics (here int8 CPU activations instead of float)
/// are never restored, the refusal changes nothing, and saving under the new numerics writes the
/// file again from its header (nothing of the old values kept). The numerics key changes with each
/// device's activation mode and outlier policy, and keeps its layout for engines without GPU int8.
[<Fact>]
let ``keys and values of other engine numerics are refused and written again`` () =
    let off = Llama3.Simd.OutlierPolicy.Off
    let byDefault = Llama3.Simd.OutlierPolicy.Default
    // Engines without GPU int8 keep the layout they always hashed (version, CPU flag, CPU policy in
    // 16 bytes), so their session files and stored embeddings stay valid.
    let legacy (cpu: Llama3.Simd.OutlierPolicy voption) =
        let bytes = Array.zeroCreate<byte> 16
        System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(Span(bytes, 0, 4), EngineNumerics.Version)
        cpu |> ValueOption.iter (fun p ->
            bytes.[4] <- 1uy
            System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(Span(bytes, 8, 4), p.Ratio)
            System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(Span(bytes, 12, 4), p.Dominance))
        System.IO.Hashing.XxHash64.HashToUInt64(ReadOnlySpan bytes)
    for cpu in [ ValueNone; ValueSome off; ValueSome byDefault ] do
        Assert.Equal(legacy cpu, EngineNumerics.key cpu ValueNone)
    Assert.NotEqual(EngineNumerics.key ValueNone ValueNone, EngineNumerics.key (ValueSome off) ValueNone)
    Assert.NotEqual(EngineNumerics.key (ValueSome off) ValueNone, EngineNumerics.key (ValueSome byDefault) ValueNone)
    Assert.NotEqual(EngineNumerics.key (ValueSome byDefault) ValueNone, EngineNumerics.key (ValueSome { byDefault with Ratio = 8.0f }) ValueNone)
    // The GPU's int8 activations are keyed apart from the CPU's, both together apart from either,
    // each device's policy apart.
    let keys =
        [ EngineNumerics.key ValueNone ValueNone; EngineNumerics.key (ValueSome byDefault) ValueNone
          EngineNumerics.key ValueNone (ValueSome byDefault); EngineNumerics.key (ValueSome byDefault) (ValueSome byDefault)
          EngineNumerics.key ValueNone (ValueSome { byDefault with Ratio = 8.0f })
          EngineNumerics.key (ValueSome byDefault) (ValueSome { byDefault with Dominance = 3.0f })
          EngineNumerics.key (ValueSome { byDefault with Dominance = 3.0f }) (ValueSome byDefault) ]
    Assert.Equal(keys.Length, (List.distinct keys).Length)
    inTempDirectory (fun dir ->
        let modelPath = writeModel dir "chat" (ReferenceModel.synthetic 41 GgmlType.Q8_0 false) 1
        let fp = fingerprintOf modelPath
        let load quantized =
            Llama3.fromLoaded { options 16 256 with QuantizedCpuActivations = quantized } (ModelLoader.load modelPath None LoadOptions.Default)
        let session = Path.Combine(dir, "s.kvs")
        let floatNumerics, saved, started =
            use model = load false
            use chat = model.CreateChat()
            chat.Send(turns.[0], greedy 6) |> ignore
            chat.SaveSession(session, fp) |> ignore
            model.Numerics, Seq.toArray chat.Messages, chat.Started
        let bytes = File.ReadAllBytes session
        use model = load true
        Assert.NotEqual(floatNumerics, model.Numerics)
        Assert.Equal(model.Numerics, (model :> IEmbedder).Numerics)
        use chat = model.CreateChat()
        chat.Load(saved, started)
        match chat.RestoreSession(session, fp) with
        | Error(Foreign _) -> ()
        | r -> failwith $"%A{r}"
        Assert.Equal(0, chat.Position)
        Assert.Equal<byte[]>(bytes, File.ReadAllBytes session)
        // The turn recomputes everything under the new numerics, and the save replaces the file.
        chat.Send(turns.[1], greedy 6) |> ignore
        let again = chat.SaveSession(session, fp)
        Assert.Equal(chat.Position, again.Written)
        use model2 = load true
        use chat2 = model2.CreateChat()
        match chat2.RestoreSession(session, fp) with
        | Ok r -> Assert.Equal(chat.Position, r.Tokens)
        | r -> failwith $"%A{r}")

/// One log synced by engines of other numerics: the second sync writes the file again from its
/// header (nothing of the first engine's values kept under the second's), the file then restores
/// into an engine of the second's numerics and is refused by one of the first's; a file of another
/// format version with a sound header is Foreign, not Damaged; a plan whose CPU computes no weight
/// that takes int8 activations (F32 weights) has the same numerics under both activation modes.
[<Fact>]
let ``one log synced by engines of other numerics keeps nothing of the first`` () =
    inTempDirectory (fun dir ->
        let model = ReferenceModel.synthetic 23 GgmlType.Q8_0 false
        let backendOf quantized = new Llama3.Backend.Cpu.CpuBackend({ Llama3.Backend.Cpu.CpuOptions.Default with Threads = 1; QuantizedActivations = quantized })
        use floatBackend = backendOf false
        use int8Backend = backendOf true
        let fp = Fingerprint.ofBytes "kv-session-test" (ReadOnlySpan "synthetic 23"B)
        let rng = Random 5
        let tokens = Array.init 20 (fun _ -> rng.Next(1, model.Config.VocabSize))
        use floatServed = new SequenceEngineTests.Served(model, floatBackend, 8, 8)
        use int8Served = new SequenceEngineTests.Served(model, int8Backend, 8, 8)
        Assert.NotEqual(floatServed.Engine.Numerics, int8Served.Engine.Numerics)
        let path = Path.Combine(dir, "mixed.kvs")
        do
            use log = new KvSessionLog(path, fp)
            SequenceEngineTests.feed floatServed.Engine "s" tokens.[.. 11] |> ignore
            Assert.Equal({ Tokens = 12; Written = 12 }, log.Sync(floatServed.Engine, "s"))
            SequenceEngineTests.feed int8Served.Engine "s" tokens.[.. 15] |> ignore
            // The first 12 tokens are the same, but their values are not: all 16 written again.
            Assert.Equal({ Tokens = 16; Written = 16 }, log.Sync(int8Served.Engine, "s"))
        let restore (served: SequenceEngineTests.Served) file =
            use log = new KvSessionLog(file, fp)
            log.Restore(served.Engine, target) |> Result.map (fun _ -> served.Engine.SessionTokens "s")
        match restore int8Served path with
        | Ok held -> Assert.Equal<int[]>(tokens.[.. 15], held)
        | r -> failwith $"%A{r}"
        match restore floatServed path with
        | Error(Foreign _) -> ()
        | r -> failwith $"%A{r}"
        // Another format version, its header otherwise sound.
        let bytes = File.ReadAllBytes path
        Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(Span(bytes, 8, 4), 1u)
        Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(Span(bytes, 60, 4), IO.Hashing.Crc32.HashToUInt32(ReadOnlySpan(bytes, 0, 60)))
        let old = Path.Combine(dir, "old.kvs")
        File.WriteAllBytes(old, bytes)
        match restore int8Served old with
        | Error(Foreign reason) -> Assert.Contains("version", reason)
        | r -> failwith $"%A{r}"
        // F32 weights take no int8 activations: one numerics under both modes.
        let exact = ReferenceModel.synthetic 23 GgmlType.F32 false
        use a = new SequenceEngineTests.Served(exact, floatBackend, 8, 8)
        use b = new SequenceEngineTests.Served(exact, int8Backend, 8, 8)
        Assert.Equal(a.Engine.Numerics, b.Engine.Numerics))
