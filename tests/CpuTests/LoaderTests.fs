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

// ------------------------------------------------------------------------------------------------
// Tensors past the largest managed array (sparse files: gigabytes that cost no disk or memory)
// ------------------------------------------------------------------------------------------------

/// Rows of 4096 columns past the largest array: 500000 Q8_0 rows are 2.18 GB.
let private bigRows = 500000

/// The rows the big-tensor tests write and check: the first, the one across byte 2^31 of the
/// payload (Q8_0 rows of 4352 bytes), the last; every other row reads as zeros.
let private marked = [| 0; 493447; bigRows - 1 |]

/// Row r of a marked tensor: blocks of <paramref name="blockBytes"/> bytes, each an f16 scale of
/// 0.01 followed by bytes that depend on the row and the position.
let private markedRow (rowBytes: int) (blockBytes: int) (r: int) =
    let row = Array.init rowBytes (fun i -> byte ((i * 31 + r * 7) % 251))
    let scale = Numerics.singleToHalfBits 0.01f
    for b in 0 .. rowBytes / blockBytes - 1 do
        row.[b * blockBytes] <- byte scale
        row.[b * blockBytes + 1] <- byte (scale >>> 8)
    row

/// A GGUF holding a tensor "big" of <paramref name="dtype"/> (Q8_0 or Q4_0), 4096 x bigRows,
/// sparse but for the marked rows, then a one-row Q8_0 tensor "tail"; returns where the payloads
/// start.
let private sparseGguf (path: string) (dtype: GgmlType) =
    let cols = 4096
    let blockBytes = GgmlTypes.typeSize dtype
    let rowBytes = cols / 32 * blockBytes
    let bigBytes = int64 rowBytes * int64 bigRows
    let tailOffset = Numerics.alignUp bigBytes 32L
    use stream = File.Create path
    use w = new BinaryWriter(stream)
    header w 2UL 0UL
    let info (name: byte[]) (rows: int) (t: GgmlType) (offset: int64) =
        w.Write(uint64 name.Length)
        w.Write name
        w.Write 2u
        w.Write(uint64 cols)
        w.Write(uint64 rows)
        w.Write(uint32 t)
        w.Write(uint64 offset)
    info "big"B bigRows dtype 0L
    info "tail"B 1 GgmlType.Q8_0 tailOffset
    while stream.Position % 32L <> 0L do w.Write 0uy
    let start = stream.Position
    stream.SetLength(start + tailOffset + int64 (cols / 32 * 34))
    for r in marked do
        stream.Position <- start + int64 rowBytes * int64 r
        w.Write(markedRow rowBytes blockBytes r)
    start

/// A tensor past the largest array, read without mapping, lands in unmanaged memory with the
/// file's bytes (marked rows, a zero row), through the synchronous and the asynchronous reads and
/// the loader's buffered reads (which own it among the model's resources); freed, it refuses reads.
[<Fact>]
let ``a tensor past the largest array reads without mapping into unmanaged memory`` () =
    inTempDirectory (fun dir ->
        let path = Path.Combine(dir, "big.gguf")
        sparseGguf path GgmlType.Q8_0 |> ignore
        let gguf = GgufFile.Open path
        let info = (gguf.TryFindTensor "big").Value
        Assert.True(info.SizeInBytes > int64 Array.MaxLength)
        use file = new MappedFile(path)
        let mapped = HostTensor("big", info.Type, info.Shape, MappedStorage(file, info.FileOffset, info.SizeInBytes))
        let check (what: string) (t: HostTensor) =
            Assert.True((t.Storage :? NativeStorage), $"%s{what}: %s{t.Storage.GetType().Name}")
            for r in Array.append marked [| 250000 |] do
                Assert.True(t.RowSpan(r).SequenceEqual(mapped.RowSpan r), $"%s{what}: row %d{r}")
            TensorStorages.release t.Storage
            Assert.Throws<ObjectDisposedException>(fun () -> t.RowSpan(0).Length |> ignore) |> ignore
        do
            use handle = File.OpenHandle path
            check "ReadTensor" (gguf.ReadTensor(handle, info))
            check "ReadTensorAsync" (gguf.ReadTensorAsync(handle, info, Threading.CancellationToken.None).GetAwaiter().GetResult())
        let resources = Collections.Generic.List<IDisposable>()
        let options = { LoadOptions.Default with UseMmap = false }
        let tensors = ModelLoader.readTensors [| gguf |] [| info, 0 |] options Threading.CancellationToken.None resources
        let t = tensors.["big"]
        Assert.Contains(t.Storage :> obj, resources |> Seq.map box)
        check "readTensors" t)

/// A Q4_0 tensor whose Q8_0 form passes the largest array converts row by row into unmanaged
/// memory, every row decoding to the source's values (marked rows, the one across 2^31 of the
/// output, a zero row).
[<Fact>]
let ``a Q4_0 tensor past the largest array as Q8_0 converts into unmanaged memory`` () =
    inTempDirectory (fun dir ->
        let path = Path.Combine(dir, "q4.gguf")
        sparseGguf path GgmlType.Q4_0 |> ignore
        let gguf = GgufFile.Open path
        let info = (gguf.TryFindTensor "big").Value
        use file = new MappedFile(path)
        let source = HostTensor("big", info.Type, info.Shape, MappedStorage(file, info.FileOffset, info.SizeInBytes))
        let resources = Collections.Generic.List<IDisposable>()
        let converted = ModelLoader.converted resources TensorConversion.toComputeFormat source
        try
            Assert.Equal(GgmlType.Q8_0, converted.Type)
            Assert.True((converted.Storage :? NativeStorage), converted.Storage.GetType().Name)
            Assert.Contains(converted.Storage :> obj, resources |> Seq.map box)
            for r in Array.append marked [| 250000 |] do
                let expected = Array.zeroCreate<float32> 4096
                let actual = Array.zeroCreate<float32> 4096
                Dequantize.row source r (Span expected)
                Dequantize.row converted r (Span actual)
                assertSameBits $"row %d{r}" expected actual
        finally TensorStorages.release converted.Storage)

/// Reads past the largest array that fail: a file cut inside the payload after it was opened
/// gives EndOfStreamException to both reads, a cancelled read stops with the cancellation, and a
/// buffered load whose later read fails leaves the payload it completed among the resources the
/// caller frees.
[<Fact>]
let ``reads past the largest array that fail leave nothing unowned`` () =
    inTempDirectory (fun dir ->
        let path = Path.Combine(dir, "cut.gguf")
        let start = sparseGguf path GgmlType.Q8_0
        let gguf = GgufFile.Open path
        let big = (gguf.TryFindTensor "big").Value
        let tail = (gguf.TryFindTensor "tail").Value
        do
            use handle = File.OpenHandle path
            Assert.ThrowsAny<OperationCanceledException>(fun () ->
                gguf.ReadTensorAsync(handle, big, Threading.CancellationToken(true)).GetAwaiter().GetResult() |> ignore) |> ignore
        // The tail cut short: the big tensor reads whole, the tail does not.
        do
            use f = new FileStream(path, FileMode.Open, FileAccess.Write)
            f.SetLength(start + tail.FileOffset + 100L)
        let resources = Collections.Generic.List<IDisposable>()
        let options = { LoadOptions.Default with UseMmap = false; Concurrency = 1 }
        Assert.Throws<EndOfStreamException>(fun () ->
            ModelLoader.readTensors [| gguf |] [| big, 0; tail, 0 |] options Threading.CancellationToken.None resources |> ignore) |> ignore
        let owned = resources |> Seq.filter (fun r -> r :? NativeStorage) |> List.ofSeq
        Assert.Equal(1, owned.Length)
        for r in resources do r.Dispose()
        // The big tensor cut short.
        do
            use f = new FileStream(path, FileMode.Open, FileAccess.Write)
            f.SetLength(start + (1L <<< 30))
        use handle = File.OpenHandle path
        Assert.Throws<EndOfStreamException>(fun () -> gguf.ReadTensor(handle, big) |> ignore) |> ignore
        Assert.Throws<EndOfStreamException>(fun () ->
            gguf.ReadTensorAsync(handle, big, Threading.CancellationToken.None).GetAwaiter().GetResult() |> ignore) |> ignore)

/// The loader's conversion frees an original in unmanaged memory once converted (and drops it
/// from the resources), and leaves a tensor that needs no conversion as it is.
[<Fact>]
let ``a converted original in unmanaged memory is freed and leaves the resources`` () =
    let resources = Collections.Generic.List<IDisposable>()
    let bytes = 4 * 18
    let storage = new NativeStorage(int64 bytes)
    let block = markedRow bytes 18 3
    block.AsSpan().CopyTo(TensorStorages.writable storage 0L bytes)
    resources.Add storage
    let original = HostTensor("small", GgmlType.Q4_0, [| 128L; 1L |], storage)
    let expected = Array.zeroCreate<float32> 128
    Dequantize.row original 0 (Span expected)
    let converted = ModelLoader.converted resources TensorConversion.toComputeFormat original
    Assert.Equal(GgmlType.Q8_0, converted.Type)
    Assert.Empty resources
    Assert.Throws<ObjectDisposedException>(fun () -> original.RowSpan(0).Length |> ignore) |> ignore
    let actual = Array.zeroCreate<float32> 128
    Dequantize.row converted 0 (Span actual)
    assertSameBits "converted row" expected actual
    let kept = new NativeStorage(34L)
    let native = HostTensor("native", GgmlType.Q8_0, [| 32L; 1L |], kept)
    resources.Add kept
    Assert.Same(native, ModelLoader.converted resources TensorConversion.toComputeFormat native)
    Assert.Equal(1, resources.Count)
    TensorStorages.release native.Storage

/// Unmanaged storage: its windows read what was written, ranges outside it and a disposed storage
/// are refused, and the allocator chooses an array up to the largest one.
[<Fact>]
let ``native storage reads what it holds and refuses what it does not`` () =
    let n = new NativeStorage(4096L)
    let w = TensorStorages.writable n 100L 200
    for i in 0 .. w.Length - 1 do w.[i] <- byte i
    Assert.Equal(199uy, n.Slice(100L, 200).[199])
    Assert.Equal(7uy, n.Slice(107L, 1).[0])
    for offset, count in [ -1L, 1; 0L, 4097; 4000L, 97; 4096L, 1 ] do
        Assert.Throws<ArgumentOutOfRangeException>(fun () -> n.Slice(offset, count).Length |> ignore) |> ignore
    TensorStorages.release n
    Assert.Throws<ObjectDisposedException>(fun () -> n.Slice(0L, 1).Length |> ignore) |> ignore
    Assert.Throws<ArgumentException>(fun () -> new NativeStorage(0L) |> ignore) |> ignore
    Assert.IsType<ArrayStorage>(TensorStorages.allocate (int64 Array.MaxLength)) |> ignore
    let big = TensorStorages.allocate (int64 Array.MaxLength + 1L)
    try Assert.IsType<NativeStorage>(big) |> ignore
    finally TensorStorages.release big
