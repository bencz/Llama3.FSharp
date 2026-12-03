module Llama3.Tests.LoaderTests

open System
open System.IO
open System.Text
open Xunit
open Llama3
open Llama3.Core
open Llama3.Backend.Cpu
open Llama3.Runtime
open Llama3.Tests.TestSupport
open Llama3.Tests.GgufWriter

let private tokens = [| 3; 77; 300; 12 |]

/// Fresh scratch directory, removed afterwards (mapped files are released before deletion).
let private inTempDirectory f = Llama3.Tests.TestFiles.inTempDirectory "llama3-tests-" f

/// Logits of a host model on the exact (float) CPU path.
let private cpuLogits (model: HostModel) =
    let n = model.Config.NumLayers
    let plan =
        { Mode = CpuOnly
          Gpus = []
          Capacity = 32
          PoolTokens = 32
          Layers = Array.init n (fun i -> { Layer = i; Attention = OnCpu; Ffn = OnCpu; Weights = Resident; KvCache = OnCpu })
          Output = OnCpu
          GpuBudgets = Array.empty
          GpuBytes = Array.empty
          StagingBytes = 0L
          Notes = [] }
    use cpu = new CpuBackend({ CpuOptions.Default with Threads = 2; QuantizedActivations = false })
    use engine = ExecutionEngine.Create(model, plan, cpu, Array.empty)
    tokens |> Array.mapi (fun pos t -> Array.copy (engine.Forward(t, pos, true)).Value)

/// A Q4_0 tensor whose Q8_0 form would pass the host tensor limit (a sparse mapped file of 1.15
/// GB) is refused before anything is allocated.
[<Fact>]
let ``a Q4_0 tensor past the limit as Q8_0 is refused`` () =
    inTempDirectory (fun dir ->
        let path = Path.Combine(dir, "q4.bin")
        let cols, rows = 4096, 500000
        let bytes = int64 rows * int64 (cols / 32 * 18)
        do
            use f = File.Create path
            f.SetLength bytes
        use file = new MappedFile(path)
        let tensor = HostTensor("big", GgmlType.Q4_0, [| int64 cols; int64 rows |], MappedStorage(file, 0L, bytes))
        let e = Assert.Throws<NotSupportedException>(fun () -> TensorConversion.toComputeFormat tensor |> ignore)
        Assert.Contains("2 GiB", e.Message))

/// A single sequence reaches only the blocks its identity table covers: a pool larger than the
/// table refuses positions past the table at once, naming the capacity.
[<Fact>]
let ``a single sequence stops at the blocks its table covers`` () =
    let model = ReferenceModel.synthetic 3 GgmlType.Q8_0 false
    let n = model.Config.NumLayers
    let plan =
        { Mode = CpuOnly
          Gpus = []
          Capacity = 32
          PoolTokens = 128
          Layers = Array.init n (fun i -> { Layer = i; Attention = OnCpu; Ffn = OnCpu; Weights = Resident; KvCache = OnCpu })
          Output = OnCpu
          GpuBudgets = Array.empty
          GpuBytes = Array.empty
          StagingBytes = 0L
          Notes = [] }
    use cpu = new CpuBackend({ CpuOptions.Default with Threads = 1; QuantizedActivations = false })
    // Eight blocks of 16 tokens, a step's table of two.
    let kv = { Blocks = 8; BlockSize = 16; KeySummaries = false }
    use engine = ExecutionEngine.Create(model, plan, cpu, Array.empty, kv, { MaxRows = 4; MaxTableEntries = 2; MaxSamples = 4 })
    let capacity = engine.Transformer.CacheCapacity
    Assert.True(capacity < engine.Transformer.Blocks * engine.Transformer.BlockSize, "the pool must outgrow the table")
    Assert.True(engine.Forward(1, capacity - 1, true).IsSome)
    let e = Assert.Throws<ArgumentOutOfRangeException>(fun () -> engine.Forward(1, capacity, true) |> ignore)
    Assert.Contains($"capacity %d{capacity}", e.Message)

/// llama2.c headers that cannot describe a checkpoint are refused as such: a vocabulary of
/// Int32.MinValue (whose size has no positive form) and sizes whose product overflows 64 bits.
[<Fact>]
let ``llama2.c headers past what a file can hold are refused`` () =
    inTempDirectory (fun dir ->
        let header (name: string) (values: int[]) =
            let path = Path.Combine(dir, name + ".bin")
            do
                use w = new BinaryWriter(File.Create path)
                for v in values do w.Write v
                w.Write(Array.zeroCreate<byte> 64)
            path
        for name, values in
            [ "min-vocab", [| 8; 16; 1; 2; 2; Int32.MinValue; 16 |]
              "overflow", [| Int32.MaxValue - 1; Int32.MaxValue; Int32.MaxValue; 2; 2; Int32.MaxValue; Int32.MaxValue |]
              // The layers' product wraps to a positive size while every sum stays in range.
              "product-wraps", [| 1 <<< 20; 1 <<< 20; 1076138276; 2; 2; 1000; 16 |]
              // More key/value heads than heads: a negative key/value width in 32 bits.
              "kv-heads", [| 65536; 16; 1; 1; 65535; 1000; 16 |] ] do
            let e = Assert.Throws<InvalidDataException>(fun () -> ModelLoader.load (header name values) (Some storiesTokenizer) LoadOptions.Default |> ignore)
            Assert.Contains("is not a llama2.c checkpoint", e.Message))

/// Host tensors refuse rows past an int32 or empty ones, before anything reads them.
[<Fact>]
let ``host tensors refuse rows they cannot index`` () =
    let wide = Assert.Throws<ArgumentException>(fun () -> HostTensor("wide", GgmlType.F32, [| (1L <<< 31); 1L |], Array.empty<byte>) |> ignore)
    Assert.Contains($"1 to %d{Int32.MaxValue}", wide.Message)
    Assert.Throws<ArgumentException>(fun () -> HostTensor("empty", GgmlType.F32, [| 0L; 1L |], Array.empty<byte>) |> ignore) |> ignore

let loadCases () =
    let data = TheoryData<bool, int, bool>()
    for moe in [ false; true ] do
        for parts in [ 1; 3 ] do
            for mmap in [ true; false ] do
                data.Add(moe, parts, mmap)
    data

[<Theory; MemberData(nameof loadCases)>]
let ``GGUF models load identically through mmap, buffered reads and splits`` (moe: bool, parts: int, mmap: bool) =
    inTempDirectory (fun dir ->
        let spec = { ReferenceModel.SyntheticSpec.Create(23, GgmlType.Q4_K, moe) with QkvBias = not moe; TiedClassifier = moe }
        let model = ReferenceModel.syntheticWith spec
        let path = writeModel dir "synthetic" model parts
        let loaded = ModelLoader.load path None { UseMmap = mmap; Populate = mmap; Concurrency = 3 }
        try
            Assert.Equal(model.Config, loaded.Model.Config)
            Assert.Equal(mmap, not loaded.Resources.IsEmpty)
            Assert.Equal(model.TiedEmbeddings, loaded.Model.TiedEmbeddings)
            // Payloads are byte-identical to what was written.
            let original = model.Layers.[1].Attention.Wv
            let restored = loaded.Model.Layers.[1].Attention.Wv
            Assert.True(original.Bytes.SequenceEqual(restored.Bytes), "tensor payload differs")
            let expected = ReferenceModel.forward model tokens
            let actual = cpuLogits loaded.Model
            for pos in 0 .. tokens.Length - 1 do
                let reference = expected.[pos] |> Array.map float32
                Assert.True(relativeError actual.[pos] reference < 1e-3f, $"position %d{pos}")
            Assert.Equal(Some(model.Config.VocabSize - 3), loaded.Tokenizer.TryGetSpecial "<|im_end|>")
            Assert.True(loaded.Protocol.IsSome, $"chat template unusable: %A{loaded.ProtocolError}")
            Assert.Equal(loaded.Tokenizer.TryGetSpecial "<|im_end|>", loaded.Protocol.Value.EndOfTurn)
            Assert.Contains(loaded.Protocol.Value.EndOfTurn.Value, loaded.StopTokens)
        finally
            for r in loaded.Resources do r.Dispose())

[<Fact>]
let ``a split model must be opened through its first part and needs every part`` () =
    inTempDirectory (fun dir ->
        let model = ReferenceModel.synthetic 3 GgmlType.Q8_0 false
        let first = writeModel dir "split" model 3
        let second = first.Replace("-00001-of-", "-00002-of-")
        Assert.Throws<InvalidDataException>(fun () -> ModelLoader.load second None LoadOptions.Default |> ignore) |> ignore
        File.Delete(first.Replace("-00001-of-", "-00003-of-"))
        Assert.Throws<FileNotFoundException>(fun () -> ModelLoader.load first None LoadOptions.Default |> ignore) |> ignore)

/// A tensor named in two parts of a split model is damage (llama.cpp refuses it too): opening the
/// parts refuses it (the encoder's twin is in EncoderTests).
[<Fact>]
let ``a split model whose parts repeat a tensor is refused`` () =
    inTempDirectory (fun dir ->
        let model = ReferenceModel.synthetic 3 GgmlType.Q8_0 false
        let first = writeModel dir "twice" model 2
        let second = first.Replace("-00001-of-", "-00002-of-")
        // The parts as written: the second rewritten with a tensor of the first appended.
        let tensorsIn (path: string) =
            let file = GgufFile.Open path
            use handle = File.OpenHandle path
            [ for info in file.Tensors -> info.Name, file.ReadTensor(handle, info) ]
        let fromFirst = tensorsIn first
        let repeated = List.head fromFirst
        let own = tensorsIn second
        let split = [ "split.no", U32 1u; "split.count", U32 2u; "split.tensors.count", U32(uint32 (fromFirst.Length + own.Length)) ]
        writeFile second split (own @ [ repeated ])
        for open' in [ (fun () -> ModelLoader.splitFilesStamped first |> ignore); (fun () -> ModelLoader.load first None LoadOptions.Default |> ignore) ] do
            let e = Assert.Throws<InvalidDataException>(open')
            Assert.Contains(fst repeated, e.Message)
            Assert.Contains("more than one split file", e.Message))

/// Raw GGUF prefix (magic, version, counts) for hand-made malformed files.
let private header (w: BinaryWriter) (tensors: uint64) (kvs: uint64) =
    w.Write 0x46554747u
    w.Write 3u
    w.Write tensors
    w.Write kvs

/// A hand-made file refused with InvalidDataException, its message holding <paramref name="fragment"/>.
let private malformedWith (name: string) (fragment: string) (build: BinaryWriter -> unit) =
    inTempDirectory (fun dir ->
        let path = Path.Combine(dir, name + ".gguf")
        do
            use w = new BinaryWriter(File.Create path)
            build w
        let e = Assert.Throws<InvalidDataException>(fun () -> GgufFile.Open path |> ignore)
        Assert.Contains(fragment, e.Message))

let private malformed (name: string) (build: BinaryWriter -> unit) = malformedWith name "" build

[<Fact>]
let ``malformed GGUF files are rejected with InvalidDataException`` () =
    // A key length far beyond the file.
    malformed "huge-string" (fun w ->
        header w 0UL 1UL
        w.Write(1UL <<< 40))
    // An array count that cannot fit in the remaining bytes.
    malformed "huge-array" (fun w ->
        header w 0UL 1UL
        w.Write 1UL
        w.Write "k"B
        w.Write 9u
        w.Write 5u
        w.Write(1UL <<< 50))
    // Alignment must be a positive power of two.
    malformed "alignment" (fun w ->
        header w 0UL 1UL
        w.Write(uint64 "general.alignment".Length)
        w.Write(Encoding.ASCII.GetBytes "general.alignment")
        w.Write 4u
        w.Write 3u)
    // Unknown tensor type.
    malformed "tensor-type" (fun w ->
        header w 1UL 0UL
        w.Write 1UL
        w.Write "t"B
        w.Write 1u
        w.Write 32UL
        w.Write 99u
        w.Write 0UL)
    // Truncated mid-header.
    malformed "truncated" (fun w ->
        header w 2UL 3UL
        w.Write 5UL)
    // A key length inside a large (sparse) file but past what an array holds.
    malformedWith "array-length" "the largest array" (fun w ->
        header w 0UL 1UL
        w.Write(uint64 Array.MaxLength + 1UL)
        w.BaseStream.SetLength(3L <<< 30))

[<Fact>]
let ``tensor data beyond the end of the file is rejected`` () =
    inTempDirectory (fun dir ->
        let path = writeModel dir "cut" (ReferenceModel.synthetic 9 GgmlType.Q8_0 false) 1
        do
            use f = new FileStream(path, FileMode.Open)
            f.SetLength(f.Length / 2L)
        Assert.Throws<InvalidDataException>(fun () -> GgufFile.Open path |> ignore) |> ignore)

[<Fact>]
let ``files are stamped before they are read, and a change after that is refused`` () =
    inTempDirectory (fun dir ->
        let first = writeModel dir "stamped" (ReferenceModel.synthetic 4 GgmlType.Q8_0 false) 3
        let struct (files, stamps) = ModelLoader.splitFilesStamped first
        Assert.Equal(3, files.Length)
        Assert.Equal<FileStamp[]>(files |> Array.map (fun f -> FileStamp.Of f.Path), stamps)
        let paths = files |> Array.map (fun f -> f.Path)
        ModelLoader.ensureUnchanged paths stamps
        // Another modification time, then another size.
        File.SetLastWriteTimeUtc(paths.[1], DateTime(2031, 1, 1, 0, 0, 0, DateTimeKind.Utc))
        Assert.Throws<IOException>(fun () -> ModelLoader.ensureUnchanged paths stamps) |> ignore
        let restamped = paths |> Array.map FileStamp.Of
        ModelLoader.ensureUnchanged paths restamped
        do
            use s = new FileStream(paths.[2], FileMode.Append)
            s.WriteByte 0uy
        Assert.Throws<IOException>(fun () -> ModelLoader.ensureUnchanged paths restamped) |> ignore)

/// Per-layer integer keys may be one value or one per layer (as llama.cpp's get_key_or_arr reads
/// them), for every architecture: uniform arrays load as the scalar would, arrays of another depth,
/// layers that differ and values past 32 bits are refused.
[<Theory; InlineData(false); InlineData(true)>]
let ``per-layer counts load as arrays of the layers' depth`` (moe: bool) =
    inTempDirectory (fun dir ->
        let model = ReferenceModel.synthetic 12 GgmlType.Q8_0 moe
        let c = model.Config
        let arch = if moe then "qwen3moe" else "qwen3"
        let k (s: string) = $"%s{arch}.%s{s}"
        let load (stem: string) (extra: (string * MetaValue) list) =
            let loaded = ModelLoader.load (writeModelWith dir stem model 1 extra) None LoadOptions.Default
            for r in loaded.Resources do r.Dispose()
            loaded.Model.Config
        let arrays =
            [ k "attention.head_count", I32s(Array.create c.NumLayers c.NumHeads)
              k "attention.head_count_kv", I32s(Array.create c.NumLayers c.NumKvHeads)
              k "feed_forward_length", I32s(Array.create c.NumLayers c.HiddenDim) ]
            @ (match c.Moe with
               | Some m -> [ k "expert_used_count", I32s(Array.create c.NumLayers m.ExpertsPerToken) ]
               | None -> [])
        Assert.Equal(load "scalars" [], load "arrays" arrays)
        let refused (stem: string) (extra: (string * MetaValue) list) (fragment: string) =
            let e = Assert.ThrowsAny<exn>(fun () -> load stem extra |> ignore)
            Assert.True((e :? InvalidDataException || e :? NotSupportedException), e.ToString())
            Assert.Contains(fragment, e.Message)
        refused "short" [ k "attention.head_count_kv", I32s(Array.create (c.NumLayers - 1) c.NumKvHeads) ] "values for"
        refused "empty" [ k "attention.head_count_kv", I32s [||] ] "values for"
        refused "uneven" [ k "attention.head_count_kv", I32s(Array.init c.NumLayers (fun i -> if i = 0 then 1 else c.NumKvHeads)) ] "differs between layers"
        refused "wide" [ k "attention.head_count", U64((1UL <<< 32) + uint64 c.NumHeads) ] "does not fit")
