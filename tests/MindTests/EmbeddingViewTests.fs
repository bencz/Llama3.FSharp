/// A mind's embedding view: every committed episode embedded once, as the embedding model gives it
/// (int8 within half a scale step, float16 within half precision), its signature the sign of what
/// is stored; the turn's message embedded at its row while older rows wait; the prefix and the rows
/// past it found again after reopening, also when the header lags; a damaged record embedded again
/// when read; a view of another mind built again; uncommitted episodes never embedded.
module Llama3.Tests.EmbeddingViewTests

open System
open System.IO
open System.Threading
open NodaTime
open Xunit
open Llama3
open Llama3.Core
open Llama3.Mind
open Llama3.Tests.GgufWriter

let private t0 = Instant.FromUtc(2026, 3, 1, 9, 0)

type private Fixture() =
    let root = Directory.CreateTempSubdirectory("llama3-embview-").FullName
    let modelPath =
        writeModelWith root "embedder" (ReferenceModel.synthetic 23 GgmlType.Q8_0 false) 1
            [ "qwen3.pooling_type", U32 3u; "tokenizer.ggml.add_eos_token", Bool true ]
    let options = { ModelOptions.Default with ExecutionMode = CpuOnly; ContextLength = Some 64; QuantizedCpuActivations = false; CpuThreads = 2 }
    let embedder = Llama3.load options modelPath
    let fingerprint = Fingerprint.ofFiles [| modelPath |] 1
    member _.Root = root
    member _.Embedder = embedder
    member _.Fingerprint = fingerprint
    member _.Mind(chat: string) =
        match Mind.Open(Path.Combine(root, "minds"), "eva", chat) with
        | Ok m -> m
        | Error e -> failwith $"%A{e}"
    interface IDisposable with
        member _.Dispose() =
            (embedder :> IDisposable).Dispose()
            Directory.Delete(root, true)

let private say (m: Mind) (i: int) (text: string) =
    m.Say((if i % 2 = 0 then Speaker.User else Speaker.Assistant), text, (t0 + Duration.FromMinutes(float i)).InUtc())

let private texts = [| "eu moro em Curitiba"; "hello there"; "\u4f60\u597d"; "a much longer message about bridges and tides"; "x"; "fim" |]

let private viewPath (v: EmbeddingView) (name: string) = Path.Combine(v.Directory, name)

[<Theory>]
[<InlineData(EmbeddingFormat.Int8)>]
[<InlineData(EmbeddingFormat.Float16)>]
let ``every committed episode is embedded as the model gives it, with its signature`` (format: EmbeddingFormat) =
    use f = new Fixture()
    use mind = f.Mind $"all-%A{format}"
    texts |> Array.iteri (fun i t -> say mind i t |> ignore)
    mind.Commit() |> ignore
    // Pending (not committed): never embedded.
    say mind 99 "not yet" |> ignore
    let view = EmbeddingView.Open(mind, f.Embedder, f.Fingerprint, format)
    Assert.Equal(texts.Length, view.CatchUp())
    Assert.Equal(texts.Length, view.Prefix)
    Assert.False(view.Covers texts.Length)
    Assert.Equal(0, view.CatchUp())
    let words = (f.Embedder.Config.Dim + 63) / 64
    let signatures = Array.zeroCreate<uint64> (texts.Length * words)
    view.Signatures(0, texts.Length, signatures)
    for row in 0 .. texts.Length - 1 do
        let exact = f.Embedder.Embed texts.[row]
        let stored = (view.Vector row).Value
        let step = (exact |> Array.map abs |> Array.max) / 127.0f
        for i in 0 .. exact.Length - 1 do
            let tolerance = if format = EmbeddingFormat.Int8 then step / 2.0f + 1e-6f else abs exact.[i] * 1e-3f + 1e-7f
            Assert.True(abs (stored.[i] - exact.[i]) <= tolerance, $"row %d{row} component %d{i}: %g{stored.[i]} vs %g{exact.[i]}")
            let bit = (signatures.[row * words + (i >>> 6)] >>> (i &&& 63)) &&& 1UL = 1UL
            Assert.Equal(stored.[i] > 0.0f, bit)
        let sim = (view.Similarity(exact, row)).Value
        Assert.True(abs (sim - 1.0) < (if format = EmbeddingFormat.Int8 then 0.02 else 1e-3), $"%g{sim}")
    Assert.Equal(ValueNone, view.Vector texts.Length)
    let embedded = mind.Events.Recent 64 |> Array.filter (fun e -> e.Kind = EventKind.Embedded)
    Assert.Equal(int64 texts.Length, embedded.[0].A)

[<Fact>]
let ``the turn's message is embedded at its row while older rows wait, and both survive reopening`` () =
    use f = new Fixture()
    let path =
        use mind = f.Mind "turn"
        texts |> Array.iteri (fun i t -> say mind i t |> ignore)
        mind.Commit() |> ignore
        let view = EmbeddingView.Open(mind, f.Embedder, f.Fingerprint, EmbeddingFormat.Int8)
        let last = (mind.Table.State(texts.Length - 1)).Lsn
        Assert.True(view.EmbedEpisode last)
        Assert.False(view.EmbedEpisode last)
        Assert.Equal(0, view.Prefix)
        Assert.True(view.Covers(texts.Length - 1))
        Assert.False(view.Covers 0)
        let e = mind.Events.Recent 8 |> Array.findBack (fun e -> e.Kind = EventKind.Embedded)
        Assert.Equal(last, e.Turn)
        mind.Path
    // Reopened: the row past the prefix is found again; catching up fills the rest around it.
    use mind = f.Mind "turn"
    let view = EmbeddingView.Open(mind, f.Embedder, f.Fingerprint, EmbeddingFormat.Int8)
    Assert.True(view.Covers(texts.Length - 1))
    Assert.Equal(texts.Length - 1, view.CatchUp())
    Assert.Equal(texts.Length, view.Prefix)
    Assert.True(Directory.Exists path)

[<Fact>]
let ``a lagging header, a damaged record and another mind's view are each handled`` () =
    use f = new Fixture()
    let directory =
        use mind = f.Mind "repair"
        texts |> Array.iteri (fun i t -> say mind i t |> ignore)
        mind.Commit() |> ignore
        let view = EmbeddingView.Open(mind, f.Embedder, f.Fingerprint, EmbeddingFormat.Float16)
        view.CatchUp() |> ignore
        view.Directory
    let vectors = Path.Combine(directory, "vectors.bin")
    // The header's prefix set back to 0 (its CRC kept valid): every row is read again and kept.
    do
        let bytes = File.ReadAllBytes vectors
        Buffers.Binary.BinaryPrimitives.WriteInt64LittleEndian(Span(bytes, 24, 8), 0L)
        Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(Span(bytes, 60, 4), IO.Hashing.Crc32.HashToUInt32(ReadOnlySpan(bytes, 0, 60)))
        File.WriteAllBytes(vectors, bytes)
    do
        use mind = f.Mind "repair"
        let view = EmbeddingView.Open(mind, f.Embedder, f.Fingerprint, EmbeddingFormat.Float16)
        Assert.Equal(texts.Length, view.Prefix)
        Assert.Equal(0, view.CatchUp())
    // A flipped byte inside a row's vector: read back, the row is embedded again from its text.
    do
        let bytes = File.ReadAllBytes vectors
        let recordSize = 24 + 2 * f.Embedder.Config.Dim
        bytes.[64 + 2 * recordSize + 40] <- bytes.[64 + 2 * recordSize + 40] ^^^ 0x10uy
        File.WriteAllBytes(vectors, bytes)
    do
        use mind = f.Mind "repair"
        let view = EmbeddingView.Open(mind, f.Embedder, f.Fingerprint, EmbeddingFormat.Float16)
        let exact = f.Embedder.Embed texts.[2]
        let stored = (view.Vector 2).Value
        Assert.True(Array.forall2 (fun (a: float32) b -> abs (a - b) <= abs b * 1e-3f + 1e-7f) stored exact)
    // Another mind's view copied over this one's: built again, empty.
    use other = f.Mind "other"
    say other 0 "something else" |> ignore
    other.Commit() |> ignore
    let otherView = EmbeddingView.Open(other, f.Embedder, f.Fingerprint, EmbeddingFormat.Float16)
    otherView.CatchUp() |> ignore
    let otherDirectory = otherView.Directory
    (other :> IDisposable).Dispose()
    File.Copy(Path.Combine(directory, "vectors.bin"), Path.Combine(otherDirectory, "vectors.bin"), true)
    use other2 = f.Mind "other"
    let rebuilt = EmbeddingView.Open(other2, f.Embedder, f.Fingerprint, EmbeddingFormat.Float16)
    Assert.Equal(0, rebuilt.Prefix)
    Assert.Equal(1, rebuilt.CatchUp())

[<Fact>]
let ``a catch-up stops when asked, and a long text is embedded from its beginning`` () =
    use f = new Fixture()
    use mind = f.Mind "stop"
    texts |> Array.iteri (fun i t -> say mind i t |> ignore)
    say mind 7 (String.replicate 200 "word ") |> ignore
    mind.Commit() |> ignore
    let view = EmbeddingView.Open(mind, f.Embedder, f.Fingerprint, EmbeddingFormat.Int8)
    use cancelled = new CancellationTokenSource()
    cancelled.Cancel()
    Assert.Equal(0, view.CatchUp cancelled.Token)
    Assert.Equal(texts.Length + 1, view.CatchUp())
    Assert.True((view.Vector texts.Length).IsSome)
    // The same view for the same key; another format is another view.
    Assert.Same(view, EmbeddingView.Open(mind, f.Embedder, f.Fingerprint, EmbeddingFormat.Int8))
    Assert.NotEqual<string>(view.Directory, (EmbeddingView.Open(mind, f.Embedder, f.Fingerprint, EmbeddingFormat.Float16)).Directory)

[<Fact>]
let ``a conversation embeds each turn's message on the turn's path`` () =
    use f = new Fixture()
    use mind = f.Mind "conversation"
    let chatPath = writeModel f.Root "chat" (ReferenceModel.synthetic 41 GgmlType.Q8_0 false) 1
    use cortex = Llama3.load { ModelOptions.Default with ExecutionMode = CpuOnly; ContextLength = Some 256; QuantizedCpuActivations = false; CpuThreads = 2 } chatPath
    let view = EmbeddingView.Open(mind, f.Embedder, f.Fingerprint, EmbeddingFormat.Int8)
    let options = { ConversationOptions.Default with Embeddings = Some view }
    use c = Conversation.Open(mind, cortex, Fingerprint.ofFiles [| chatPath |] 1, options)
    let greedy = { GenerationSettings.Default with MaxNewTokens = 4; Sampling = SamplingSettings.Greedy }
    let turns =
        [ for i, text in List.indexed [ "first message"; "second one" ] ->
              c.Turn(turn { says text ((t0 + Duration.FromMinutes(float (10 * i))).InUtc()); settings greedy }) ]
    for o in turns do
        Assert.True(view.Covers(mind.Table.RowOf o.Turn))
        let e = mind.Events.Recent 128 |> Array.find (fun e -> e.Kind = EventKind.Embedded && e.Turn = o.Turn)
        Assert.Equal(1L, e.A)
    // The replies are embedded by the background catch-up started after each turn.
    c.Background.Wait()
    Assert.Equal(0, view.CatchUp())
    Assert.Equal(4, view.Prefix)
    // A view of another mind is refused.
    use other = f.Mind "elsewhere"
    let otherView = EmbeddingView.Open(other, f.Embedder, f.Fingerprint, EmbeddingFormat.Int8)
    Assert.Throws<ArgumentException>(fun () ->
        Conversation.Open(mind, cortex, Fingerprint.ofFiles [| chatPath |] 1, { options with Embeddings = Some otherView }) |> ignore) |> ignore

[<Fact>]
let ``records of a mind with the same LSNs but other text are not taken`` () =
    use f = new Fixture()
    let viewOf (chat: string) (words: string[]) =
        use mind = f.Mind chat
        words |> Array.iteri (fun i t -> say mind i t |> ignore)
        mind.Commit() |> ignore
        let view = EmbeddingView.Open(mind, f.Embedder, f.Fingerprint, EmbeddingFormat.Int8)
        view.CatchUp() |> ignore
        view.Directory
    let source = viewOf "source" texts
    // The twin: as many episodes (the same LSNs), other words.
    let twin = viewOf "twin" (texts |> Array.map (fun t -> t + " (twin)"))
    for lagging in [ false; true ] do
        let bytes = File.ReadAllBytes(Path.Combine(source, "vectors.bin"))
        if lagging then
            // The header's prefix at 0: every record is read, and each names another payload.
            Buffers.Binary.BinaryPrimitives.WriteInt64LittleEndian(Span(bytes, 24, 8), 0L)
            Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(Span(bytes, 60, 4), IO.Hashing.Crc32.HashToUInt32(ReadOnlySpan(bytes, 0, 60)))
        File.WriteAllBytes(Path.Combine(twin, "vectors.bin"), bytes)
        use mind = f.Mind "twin"
        let view = EmbeddingView.Open(mind, f.Embedder, f.Fingerprint, EmbeddingFormat.Int8)
        Assert.Equal(0, view.Prefix)
        Assert.Equal(texts.Length, view.CatchUp())
        let exact = f.Embedder.Embed(texts.[0] + " (twin)")
        Assert.True(((view.Similarity(exact, 0)).Value) > 0.98)

[<Fact>]
let ``views of one embedder embed side by side, and a closing mind stops a catch-up`` () =
    use f = new Fixture()
    let many = Array.init 24 (fun i -> $"message number %d{i} about %s{texts.[i % texts.Length]}")
    let expected = many |> Array.map (fun t -> f.Embedder.Embed(t, truncate = true))
    use mind = f.Mind "together"
    many |> Array.iteri (fun i t -> say mind i t |> ignore)
    mind.Commit() |> ignore
    let a = EmbeddingView.Open(mind, f.Embedder, f.Fingerprint, EmbeddingFormat.Float16)
    let b = EmbeddingView.Open(mind, f.Embedder, f.Fingerprint, EmbeddingFormat.Int8)
    // Two catch-ups, turn-path embeddings and reads at once, on one embedding model.
    let work =
        [| Tasks.Task.Run(fun () -> a.CatchUp() |> ignore)
           Tasks.Task.Run(fun () -> b.CatchUp() |> ignore)
           Tasks.Task.Run(fun () -> for row in [ 23; 11; 5 ] do a.EmbedEpisode((mind.Table.State row).Lsn) |> ignore)
           Tasks.Task.Run(fun () -> for row in 0 .. 23 do b.Vector row |> ignore) |]
    Tasks.Task.WaitAll work
    Assert.Equal(24, a.Prefix)
    Assert.Equal(24, b.Prefix)
    for row in 0 .. 23 do
        let v = (a.Vector row).Value
        Assert.True(Array.forall2 (fun (x: float32) y -> abs (x - y) <= abs y * 1e-3f + 1e-7f) v expected.[row], $"row %d{row}")
    // A catch-up running when its mind closes stops between two episodes, without an error.
    use other = f.Mind "closing"
    many |> Array.iteri (fun i t -> say other i t |> ignore)
    other.Commit() |> ignore
    let view = EmbeddingView.Open(other, f.Embedder, f.Fingerprint, EmbeddingFormat.Int8)
    let running = Tasks.Task.Run(fun () -> view.CatchUp())
    Thread.Sleep 20
    (other :> IDisposable).Dispose()
    let done' = running.Result
    Assert.InRange(done', 0, 24)

[<Fact>]
let ``torn, deleted and damaged files are recovered or rebuilt`` () =
    use f = new Fixture()
    let make () =
        use mind = f.Mind "files"
        if mind.Table.Count = 0 then
            texts |> Array.iteri (fun i t -> say mind i t |> ignore)
            mind.Commit() |> ignore
        let view = EmbeddingView.Open(mind, f.Embedder, f.Fingerprint, EmbeddingFormat.Int8)
        view.CatchUp() |> ignore
        let words = view.SignatureWords
        let sigs = Array.zeroCreate<uint64> (texts.Length * words)
        view.Signatures(0, texts.Length, sigs)
        view.Directory, sigs
    let directory, original = make ()
    let vectors = Path.Combine(directory, "vectors.bin")
    let signatures = Path.Combine(directory, "signatures.bin")
    let reopen (check: EmbeddingView -> unit) =
        use mind = f.Mind "files"
        let view = EmbeddingView.Open(mind, f.Embedder, f.Fingerprint, EmbeddingFormat.Int8)
        check view
        view.CatchUp() |> ignore
        Assert.Equal(texts.Length, view.Prefix)
        let sigs = Array.zeroCreate<uint64> (texts.Length * view.SignatureWords)
        view.Signatures(0, texts.Length, sigs)
        Assert.Equal<uint64[]>(original, sigs)
    // The signature file deleted: rebuilt from the records, no row embedded again.
    File.Delete signatures
    reopen (fun v -> Assert.Equal(texts.Length, v.Prefix))
    // A torn last record (and a prefix that still names it): the rows before it stay, it is redone.
    do
        let bytes = File.ReadAllBytes vectors
        File.WriteAllBytes(vectors, bytes.[.. bytes.Length - 10])
    reopen (fun v ->
        Assert.Equal(texts.Length - 1, v.Prefix)
        Assert.Equal(1, v.CatchUp()))
    // A header that is not the view's (magic, CRC, version, a prefix past the mind's rows): begun again.
    for edit in [ (fun (b: byte[]) -> b.[0] <- b.[0] ^^^ 1uy)
                  (fun (b: byte[]) -> b.[61] <- b.[61] ^^^ 1uy)
                  (fun (b: byte[]) ->
                      Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(Span(b, 8, 4), 2u)
                      Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(Span(b, 60, 4), IO.Hashing.Crc32.HashToUInt32(ReadOnlySpan(b, 0, 60))))
                  (fun (b: byte[]) ->
                      Buffers.Binary.BinaryPrimitives.WriteInt64LittleEndian(Span(b, 24, 8), 1000L)
                      Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(Span(b, 60, 4), IO.Hashing.Crc32.HashToUInt32(ReadOnlySpan(b, 0, 60)))) ] do
        let bytes = File.ReadAllBytes vectors
        edit bytes
        File.WriteAllBytes(vectors, bytes)
        reopen (fun v -> Assert.Equal(0, v.Prefix))

[<Fact>]
let ``an episode with nothing to embed is a zero vector, and a conversation's model is not its embedder`` () =
    use f = new Fixture()
    // An embedding model that adds neither BOS nor EOS: the empty text has no token.
    let bare = writeModelWith f.Root "bare" (ReferenceModel.synthetic 29 GgmlType.Q8_0 false) 1 [ "qwen3.pooling_type", U32 3u ]
    use embedder = Llama3.load { ModelOptions.Default with ExecutionMode = CpuOnly; ContextLength = Some 64; QuantizedCpuActivations = false; CpuThreads = 2 } bare
    use mind = f.Mind "empty"
    say mind 0 "" |> ignore
    say mind 1 "words" |> ignore
    mind.Commit() |> ignore
    let view = EmbeddingView.Open(mind, embedder, Fingerprint.ofFiles [| bare |] 1, EmbeddingFormat.Int8)
    Assert.Equal(2, view.CatchUp())
    Assert.True(Array.forall ((=) 0.0f) (view.Vector 0).Value)
    let failed = mind.Events.Recent 32 |> Array.find (fun e -> e.Kind = EventKind.EmbeddingFailed)
    Assert.Equal(0L, failed.A)
    Assert.Equal(1L, failed.B)
    // The embedding model as the conversation's own model: the background would run beside turns.
    Assert.Throws<ArgumentException>(fun () ->
        Conversation.Open(mind, embedder, Fingerprint.ofFiles [| bare |] 1, { ConversationOptions.Default with Embeddings = Some view }) |> ignore) |> ignore

/// A view of an encoder served on the CPU (bge-m3's kind): every row is the encoder's embedding
/// as stored, its score the double sum over the stored components, its signature their signs;
/// reopened, the rows are the same bytes.
[<Theory>]
[<InlineData(EmbeddingFormat.Int8)>]
[<InlineData(EmbeddingFormat.Float16)>]
let ``a view of an encoder embeds, scores and reopens like a view of a decoder`` (format: EmbeddingFormat) =
    let root = Directory.CreateTempSubdirectory("llama3-embview-encoder-").FullName
    try
        let path, _ = SyntheticEncoder.writeEncoder root "encoder" { SyntheticEncoder.EncoderSpec.Default with DType = GgmlType.Q8_0 }
        use encoder = EncoderEmbedder.Load(path, { EncoderOptions.Default with CpuThreads = 2 })
        let fingerprint = Fingerprint.ofFiles [| path |] 1
        let openMind () =
            match Mind.Open(Path.Combine(root, "minds"), "eva", $"encoder-%A{format}") with
            | Ok m -> m
            | Error e -> failwith $"%A{e}"
        let stored =
            use mind = openMind ()
            texts |> Array.iteri (fun i t -> say mind i t |> ignore)
            mind.Commit() |> ignore
            let view = EmbeddingView.Open(mind, encoder, fingerprint, format)
            Assert.Equal(texts.Length, view.CatchUp())
            let words = view.SignatureWords
            let signatures = Array.zeroCreate<uint64> (texts.Length * words)
            view.Signatures(0, texts.Length, signatures)
            [| for row in 0 .. texts.Length - 1 ->
                let exact = encoder.Embed(texts.[row], true)
                let vector = (view.Vector row).Value
                let step = (exact |> Array.map abs |> Array.max) / 127.0f
                for i in 0 .. exact.Length - 1 do
                    let tolerance = if format = EmbeddingFormat.Int8 then step / 2.0f + 1e-6f else abs exact.[i] * 1e-3f + 1e-7f
                    Assert.True(abs (vector.[i] - exact.[i]) <= tolerance, $"row %d{row} [%d{i}]: %g{vector.[i]} vs %g{exact.[i]}")
                    Assert.Equal(vector.[i] > 0.0f, (signatures.[row * words + (i >>> 6)] >>> (i &&& 63)) &&& 1UL = 1UL)
                let score = (view.Similarity(exact, row)).Value
                let direct = Array.fold2 (fun acc (q: float32) (c: float32) -> acc + float q * float c) 0.0 exact vector
                Assert.True(abs (score - direct) <= 1e-12, $"%g{score} vs %g{direct}")
                Assert.True(abs (score - 1.0) < (if format = EmbeddingFormat.Int8 then 0.02 else 1e-3), $"%g{score}")
                vector |]
        use mind = openMind ()
        let view = EmbeddingView.Open(mind, encoder, fingerprint, format)
        Assert.Equal(texts.Length, view.Prefix)
        Assert.Equal(0, view.CatchUp())
        for row in 0 .. texts.Length - 1 do
            Assert.True(((view.Vector row).Value = stored.[row]), $"row %d{row} after reopening")
    finally
        Directory.Delete(root, true)

/// The calibration map: each anchor lands on its calibrated value, the map rises everywhere,
/// goes on below the random mean down to -1, is 1 from 1 on, and without a reply anchor runs from
/// the 90th percentile straight to 1; anchors that do not rise are refused and a reply outside
/// (90th percentile, 1) is left out.
[<Fact>]
let ``the calibration maps its anchors and rises everywhere`` () =
    let c = EmbeddingCalibration.Create(0.3, 0.45, ValueSome 0.7, 2048, 40)
    Assert.Equal(0.0, c.Apply 0.3, 12)
    Assert.Equal(0.5, c.Apply 0.45, 12)
    Assert.Equal(0.75, c.Apply 0.7, 12)
    Assert.Equal(1.0, c.Apply 1.0)
    Assert.Equal(1.0, c.Apply 1.3)
    Assert.Equal(-1.0, c.Apply -1.0)
    Assert.True(Double.IsNaN(c.Apply nan))
    Assert.Equal(-0.5, c.Apply 0.15, 12)
    let grid = [| for i in -100 .. 100 -> float i / 100.0 |] |> Array.map c.Apply
    for i in 1 .. grid.Length - 1 do Assert.True(grid.[i] >= grid.[i - 1])
    let noReply = EmbeddingCalibration.Create(0.3, 0.45, ValueNone, 2048, 0)
    Assert.Equal(0.75, noReply.Apply 0.725, 12)
    Assert.Equal(c.Apply 0.2, noReply.Apply 0.2)
    for reply in [ 0.45; 0.4; 1.0; nan ] do
        Assert.Equal(ValueNone, (EmbeddingCalibration.Create(0.3, 0.45, ValueSome reply, 1, 1)).Reply)
    for random, p90 in [ 0.45, 0.45; 0.5, 0.45; 0.3, 1.0; -1.5, 0.2; nan, 0.4; 0.3, nan ] do
        Assert.Throws<ArgumentException>(fun () -> EmbeddingCalibration.Create(random, p90, ValueNone, 1, 0) |> ignore) |> ignore

/// An embedder that gives no token to embed for one text (so its episodes are stored as zero
/// vectors) and passes everything else to the encoder.
type private Silent(inner: IEmbedder, silence: string) =
    interface IEmbedder with
        member _.Name = inner.Name
        member _.Pooling = inner.Pooling
        member _.Dimensions = inner.Dimensions
        member _.EmbeddingCapacity = inner.EmbeddingCapacity
        member _.EmbeddingTokens(text) = if text = silence then Array.empty else inner.EmbeddingTokens text
        member _.Embed(text, truncate) = inner.Embed(text, truncate)

/// A mind of <paramref name="count"/> episodes, user and assistant in turn, of random words.
let private calibrationMind (root: string) (chat: string) (count: int) (text: int -> string) =
    match Mind.Open(Path.Combine(root, "minds"), "eva", chat) with
    | Error e -> failwith $"%A{e}"
    | Ok mind ->
        for i in 0 .. count - 1 do
            mind.Say((if i % 2 = 0 then Speaker.User else Speaker.Assistant), text i, (t0 + Duration.FromMinutes(float i)).InUtc()) |> ignore
        mind.Commit() |> ignore
        mind

let private calibrationEncoder (root: string) =
    let path, _ = SyntheticEncoder.writeEncoder root "calibrated" { SyntheticEncoder.EncoderSpec.Default with DType = GgmlType.Q8_0 }
    path, EncoderEmbedder.Load(path, { EncoderOptions.Default with CpuThreads = 2 })

let private randomText (seed: int) =
    let words = [| "a"; "b"; "ab"; "the"; "x"; "c"; "\u4f60\u597d"; "e"; "t"; "h" |]
    let rng = Random seed
    fun (_: int) -> String.Join(" ", Array.init (rng.Next(1, 7)) (fun _ -> words.[rng.Next words.Length]))

/// A view calibrates on its own episodes: the random pairs below their 90th percentile, the
/// message-reply pairs counted from consecutive user and assistant rows, the same result twice,
/// nothing with fewer than 16 embedded rows; the sampled anchors stand for every pair of rows.
[<Fact>]
let ``a view calibrates its embedder on its own episodes`` () =
    let root = Directory.CreateTempSubdirectory("llama3-calibration-").FullName
    try
        let path, encoder = calibrationEncoder root
        use encoder = encoder
        let text = randomText 3
        use mind = calibrationMind root "calibration" 8 text
        let view = EmbeddingView.Open(mind, encoder, Fingerprint.ofFiles [| path |] 1, EmbeddingFormat.Float16)
        view.CatchUp() |> ignore
        Assert.Equal(ValueNone, view.Calibrate())
        for i in 8 .. 59 do
            mind.Say((if i % 2 = 0 then Speaker.User else Speaker.Assistant), text i, (t0 + Duration.FromMinutes(float i)).InUtc()) |> ignore
        mind.Commit() |> ignore
        view.CatchUp() |> ignore
        match view.Calibrate 512 with
        | ValueNone -> failwith "no calibration with 60 rows"
        | ValueSome c ->
            Assert.True(c.Random < c.RandomP90 && c.RandomP90 < 1.0, $"%O{c}")
            Assert.Equal(512, c.Pairs)
            Assert.Equal(30, c.Replies)
            Assert.Equal(ValueSome c, view.Calibrate 512)
            Assert.Equal(0.0, c.Apply c.Random, 12)
            Assert.Equal(0.5, c.Apply c.RandomP90, 12)
            // About 90% of all pairs lie at or below the sampled 90th percentile, and the sampled
            // mean is within four standard errors of the mean of all pairs.
            let vectors = Array.init 60 (fun r -> (view.Vector r).Value)
            let cos (a: float32[]) (b: float32[]) =
                let dot = Array.fold2 (fun acc (x: float32) y -> acc + float x * float y) 0.0 a b
                dot / (sqrt (Array.sumBy (fun x -> float x * float x) a) * sqrt (Array.sumBy (fun x -> float x * float x) b))
            let all = [| for i in 0 .. 59 do for j in 0 .. 59 do if i <> j then yield cos vectors.[i] vectors.[j] |]
            let below = (all |> Array.filter (fun x -> x <= c.RandomP90) |> Array.length |> float) / float all.Length
            Assert.True(below > 0.84 && below < 0.96, $"%.3f{below} of all pairs at or below the 90th percentile")
            let mean = Array.average all
            let spread = sqrt (all |> Array.averageBy (fun x -> (x - mean) * (x - mean)))
            Assert.True(abs (c.Random - mean) < 4.0 * spread / sqrt 512.0, $"mean %.4f{c.Random} vs %.4f{mean}")
            // The message-reply mean is the mean over the 30 consecutive pairs.
            let replyMean = Array.average [| for u in 0 .. 2 .. 58 -> cos vectors.[u] vectors.[u + 1] |]
            match c.Reply with
            | ValueSome r -> Assert.Equal(replyMean, r, 9)
            | ValueNone -> Assert.False(replyMean > c.RandomP90 && replyMean < 1.0, $"reply %.4f{replyMean} left out")
        // Fewer samples than pairs: a fixed sample of each, the same twice.
        match view.Calibrate 16 with
        | ValueSome c ->
            Assert.Equal(16, c.Pairs)
            Assert.Equal(16, c.Replies)
            Assert.Equal(ValueSome c, view.Calibrate 16)
        | ValueNone -> failwith "no calibration of 16 samples"
        Assert.Throws<ArgumentException>(fun () -> view.Calibrate 8 |> ignore) |> ignore
    finally
        Directory.Delete(root, true)

/// Only rows the view holds take part: the prefix and the rows embedded ahead of it (the reply
/// pairs among them counted, none across the gap), and rows stored as zero vectors are left out.
[<Fact>]
let ``calibration takes the rows ahead and leaves zero vectors out`` () =
    let root = Directory.CreateTempSubdirectory("llama3-calibration-ahead-").FullName
    try
        let path, encoder = calibrationEncoder root
        use encoder = encoder
        let fingerprint = Fingerprint.ofFiles [| path |] 1
        use mind = calibrationMind root "ahead" 20 (randomText 5)
        let view = EmbeddingView.Open(mind, encoder, fingerprint, EmbeddingFormat.Float16)
        view.CatchUp() |> ignore
        let late = Array.init 40 (fun i -> mind.Say((if i % 2 = 0 then Speaker.User else Speaker.Assistant), randomText (100 + i) 0, (t0 + Duration.FromMinutes(float (20 + i))).InUtc()))
        mind.Commit() |> ignore
        // Rows 50..59 embedded ahead of the prefix (20), as a turn's EmbedEpisode does.
        for lsn in late.[30..] do Assert.True(view.EmbedEpisode lsn)
        Assert.Equal(20, view.Prefix)
        match view.Calibrate 512 with
        | ValueSome c -> Assert.Equal(10 + 5, c.Replies)
        | ValueNone -> failwith "no calibration over 30 rows"
        // Every message silent: no message-reply pair has two vectors.
        let words = randomText 7
        use silentMind = calibrationMind root "silent" 60 (fun i -> if i % 2 = 0 then "a b" else words i)
        let silent = EmbeddingView.Open(silentMind, Silent(encoder, "a b"), fingerprint, EmbeddingFormat.Float16)
        silent.CatchUp() |> ignore
        Assert.True((silent.Vector 0).IsNone || (silent.Vector 0).Value |> Array.forall ((=) 0.0f))
        match silent.Calibrate 64 with
        | ValueSome c ->
            Assert.Equal(0, c.Replies)
            Assert.Equal(ValueNone, c.Reply)
            Assert.True(c.Pairs >= 16 && c.Pairs <= 64, $"%d{c.Pairs} pairs")
        | ValueNone -> failwith "no calibration over 30 assistant rows"
        // The first ten messages silent: a sample of 16 of the 30 reply pairs is drawn from all of
        // them, not the first 16 (which hold only six pairs with two vectors).
        let later = randomText 9
        use partlySilent = calibrationMind root "partly" 60 (fun i -> if i % 2 = 0 && i < 20 then "a b" else later i)
        let partly = EmbeddingView.Open(partlySilent, Silent(encoder, "a b"), fingerprint, EmbeddingFormat.Float16)
        partly.CatchUp() |> ignore
        match partly.Calibrate 16 with
        | ValueSome c -> Assert.True(c.Replies > 6, $"%d{c.Replies} reply pairs with vectors")
        | ValueNone -> failwith "no calibration over 50 rows"
    finally
        Directory.Delete(root, true)

/// Every embedded row the query admits, by its stored vector's similarity (highest first, the newer
/// row on ties): what Nearest gives when every row is a candidate.
let private exactNearest (view: EmbeddingView) (mind: Mind) (query: float32[]) (q: RecallQuery) =
    [| for row in 0 .. mind.Table.Count - 1 do
           let s = mind.Table.State row
           if s.Flags &&& q.Exclude = EpisodeFlags.None && s.SaidSeconds >= q.FromSeconds && s.SaidSeconds <= q.UntilSeconds then
               match view.Similarity(query, row), view.Vector row with
               | ValueSome c, ValueSome v when v |> Array.exists ((<>) 0.0f) -> yield struct (row, c)
               | _ -> () |]
    |> Array.sortWith (fun (struct (ra, a)) (struct (rb, b)) -> if a <> b then compare b a else compare rb ra)
    |> Array.truncate q.Count
    |> Array.map (fun (struct (r, _)) -> r)

/// An embedder whose vector for one text has no positive component (its signature is all zeros,
/// yet it is no zero vector), passing everything else to the inner one.
type private Negative(inner: IEmbedder, negative: string) =
    interface IEmbedder with
        member _.Name = inner.Name
        member _.Pooling = inner.Pooling
        member _.Dimensions = inner.Dimensions
        member _.EmbeddingCapacity = inner.EmbeddingCapacity
        member _.EmbeddingTokens(text) = inner.EmbeddingTokens text
        member _.Embed(text, truncate) =
            if text = negative then Array.create inner.Dimensions (-1.0f / sqrt (float32 inner.Dimensions)) else inner.Embed(text, truncate)

/// The nearest episodes, in both formats: with every row a candidate, exactly the ranking by stored
/// vectors; with the default candidates, rows of that ranking's order and similarities; suppressed
/// episodes and those outside the time window never; rows stored as zero vectors never, a vector
/// with no positive component (a signature of zero words) yes; rows embedded ahead of the prefix
/// too; the same after the mind is reopened (the index rebuilt from the file).
[<Theory; InlineData(EmbeddingFormat.Float16); InlineData(EmbeddingFormat.Int8)>]
let ``the nearest episodes follow the stored vectors and the query's filters`` (format: EmbeddingFormat) =
    Llama3.Backend.Cpu.CpuWorkerPool.Host.Reserve 4
    let root = Directory.CreateTempSubdirectory("llama3-nearest-").FullName
    try
        let path, encoder = calibrationEncoder root
        use encoder = encoder
        let fingerprint = Fingerprint.ofFiles [| path |] 1
        let words = randomText 21
        // Every fifth message is silent (stored as a zero vector); every seventh one has no
        // positive component.
        let text i = if i % 5 = 4 then "a b" elif i % 7 = 6 then "the x" else words i
        let embedder = Negative(Silent(encoder, "a b"), "the x")
        let negatives = [| for r in 239 .. -1 .. 0 do if r % 5 <> 4 && r % 7 = 6 then yield r |]
        let suppressed, results =
            use mind = calibrationMind root "nearest" 240 text
            // The last 30 episodes are said but embedded ahead of the prefix only in part.
            let view = EmbeddingView.Open(mind, embedder, fingerprint, format)
            view.CatchUp() |> ignore
            let late = Array.init 30 (fun i -> mind.Say(Speaker.User, words (1000 + i), (t0 + Duration.FromMinutes(float (240 + i))).InUtc()))
            mind.Commit() |> ignore
            for lsn in late.[10 ..] do view.EmbedEpisode lsn |> ignore
            let suppressed = [| for row in 0 .. 239 do if row % 9 = 0 then yield (mind.Table.State row).Lsn |]
            for lsn in suppressed do mind.Decide(Decision.Suppress lsn, t0 + Duration.FromHours 10.0) |> ignore
            mind.Commit() |> ignore
            let queries = [| for row in [ 3; 50; 128; 255 ] -> (view.Vector row).Value |]
            let window = { RecallQuery.Any with Count = 12; FromSeconds = (t0 + Duration.FromMinutes 30.0).ToUnixTimeSeconds(); UntilSeconds = (t0 + Duration.FromMinutes 200.0).ToUnixTimeSeconds() }
            let variants =
                [ { RecallQuery.Any with Count = 10 }
                  { RecallQuery.Any with Count = 10; Exclude = EpisodeFlags.Suppressed }
                  window
                  { RecallQuery.Any with Count = 400 } ]
            let results =
                [ for query in queries do
                      for q in variants do
                          let exact = exactNearest view mind query q
                          let all = view.Nearest(query, q, 1000)
                          Assert.Equal<int[]>(exact, all |> Array.map _.Row)
                          for n in all do
                              Assert.Equal((view.Similarity(query, n.Row)).Value, n.Similarity)
                              Assert.Equal((mind.Table.State n.Row).Lsn, n.Lsn)
                              Assert.True(n.Row % 5 <> 4 || n.Row >= 240, $"a zero vector at row %d{n.Row}")
                          // The default candidates: in the exact order, never more than asked.
                          let some = view.Nearest(query, q)
                          Assert.True(some.Length <= q.Count)
                          let ranking = exactNearest view mind query { q with Count = Int32.MaxValue }
                          let order = some |> Array.map (fun n -> Array.IndexOf(ranking, n.Row))
                          Assert.True(order |> Array.forall (fun i -> i >= 0), $"%A{order}")
                          for i in 1 .. order.Length - 1 do Assert.True(order.[i - 1] < order.[i], $"%A{order}")
                          for i in 1 .. some.Length - 1 do Assert.True(some.[i - 1].Similarity >= some.[i].Similarity)
                          yield all |> Array.map _.Row ]
            // Vectors with no positive component are found: the episodes that share one rank first
            // for it, newest first.
            let negative = (view.Vector 6).Value
            Assert.True(negative |> Array.forall (fun x -> x <= 0.0f) && negative |> Array.exists ((<>) 0.0f))
            Assert.Equal<int[]>(negatives, view.Nearest(negative, { RecallQuery.Any with Count = negatives.Length }, 1000) |> Array.map _.Row)
            // The rows embedded ahead are found; those not embedded are not.
            let everything = view.Nearest(queries.[0], { RecallQuery.Any with Count = 1000 }, 1000) |> Array.map _.Row |> set
            for i in 0 .. 29 do Assert.Equal(i >= 10, everything.Contains(240 + i))
            for lsn in suppressed do
                Assert.DoesNotContain(mind.Table.RowOf lsn, view.Nearest(queries.[1], variants.[1], 1000) |> Array.map _.Row)
            suppressed, results
        ignore suppressed
        // Reopened: the index is rebuilt from the signature file and finds the same rows.
        use mind = calibrationMind root "nearest" 0 text
        let view = EmbeddingView.Open(mind, embedder, fingerprint, format)
        let queries = [| for row in [ 3; 50; 128; 255 ] -> (view.Vector row).Value |]
        let window = { RecallQuery.Any with Count = 12; FromSeconds = (t0 + Duration.FromMinutes 30.0).ToUnixTimeSeconds(); UntilSeconds = (t0 + Duration.FromMinutes 200.0).ToUnixTimeSeconds() }
        let again =
            [ for query in queries do
                  for q in [ { RecallQuery.Any with Count = 10 }; { RecallQuery.Any with Count = 10; Exclude = EpisodeFlags.Suppressed }; window; { RecallQuery.Any with Count = 400 } ] ->
                      view.Nearest(query, q, 1000) |> Array.map _.Row ]
        Assert.Equal<int[] list>(results, again)
        Assert.Equal<int[]>(negatives, view.Nearest((view.Vector 6).Value, { RecallQuery.Any with Count = negatives.Length }, 1000) |> Array.map _.Row)
        Assert.Throws<ArgumentException>(fun () -> view.Nearest(Array.zeroCreate 3, RecallQuery.Any) |> ignore) |> ignore
    finally
        Directory.Delete(root, true)

/// An embedder that takes a while per text, so a writer is still writing while readers read.
type private Slow(inner: IEmbedder) =
    interface IEmbedder with
        member _.Name = inner.Name
        member _.Pooling = inner.Pooling
        member _.Dimensions = inner.Dimensions
        member _.EmbeddingCapacity = inner.EmbeddingCapacity
        member _.EmbeddingTokens(text) = inner.EmbeddingTokens text
        member _.Embed(text, truncate) =
            Threading.Thread.Sleep 2
            inner.Embed(text, truncate)

/// Readers on several threads at once beside the writers: while a catch-up embeds in order and a
/// turn embeds later episodes ahead of it, and a calibration reads, a row a reader sees covered
/// reads back whole (its vector the one a view embedded alone holds, its record never found
/// damaged), every neighbor found is covered with its stored similarity, and nothing
/// throws; the readers do overlap the writers (they see rows not covered yet). When the writers are
/// done, the readers see what a reader alone sees; closing the mind under running readers only
/// makes them fail with ObjectDisposedException.
[<Fact>]
let ``readers run beside the writers without a lock and see only whole rows`` () =
    Llama3.Backend.Cpu.CpuWorkerPool.Host.Reserve 4
    let root = Directory.CreateTempSubdirectory("llama3-readers-").FullName
    try
        let path, encoder = calibrationEncoder root
        use encoder = encoder
        let fingerprint = Fingerprint.ofFiles [| path |] 1
        let count = 300
        // The final vectors, from a view embedded alone.
        let expected =
            use mind = calibrationMind root "alone" count (randomText 31)
            let view = EmbeddingView.Open(mind, encoder, fingerprint, EmbeddingFormat.Float16)
            view.CatchUp() |> ignore
            Array.init count (fun r -> (view.Vector r).Value)
        let mind = calibrationMind root "shared" count (randomText 31)
        let view = EmbeddingView.Open(mind, Slow encoder, fingerprint, EmbeddingFormat.Float16)
        let failures = Collections.Concurrent.ConcurrentQueue<string>()
        let mutable writing = 1
        let catchUp = Threading.Tasks.Task.Run(fun () -> view.CatchUp() |> ignore)
        let ahead =
            Threading.Tasks.Task.Run(fun () ->
                for row in count - 1 .. -7 .. count - 70 do view.EmbedEpisode((mind.Table.State row).Lsn) |> ignore)
        let calibrating = Threading.Tasks.Task.Run(fun () -> try view.Calibrate() |> ignore with e -> failures.Enqueue(e.ToString()))
        let uncovered = ref 0
        let reads = ref 0
        let reader (seed: int) () =
            let rng = Random seed
            try
                while Threading.Volatile.Read(&writing) = 1 do
                    Threading.Interlocked.Increment reads |> ignore
                    let row = rng.Next count
                    if view.Covers row then
                        match view.Vector row with
                        | ValueSome v when v = expected.[row] -> ()
                        | other -> failures.Enqueue $"row %d{row}: %A{other |> ValueOption.map (Array.truncate 3)}"
                    else Threading.Interlocked.Increment uncovered |> ignore
                    let query = expected.[rng.Next count]
                    for n in view.Nearest(query, { RecallQuery.Any with Count = 8 }, 64) do
                        if not (view.Covers n.Row) then failures.Enqueue $"neighbor %d{n.Row} not covered"
                        elif n.Similarity <> (view.Similarity(query, n.Row)).Value then failures.Enqueue $"neighbor %d{n.Row}: similarity"
            with e -> failures.Enqueue(e.ToString())
        let readers = [| for i in 1 .. 3 -> Threading.Tasks.Task.Run(reader i) |]
        Threading.Tasks.Task.WaitAll [| catchUp; ahead; calibrating |]
        Threading.Volatile.Write(&writing, 0)
        Threading.Tasks.Task.WaitAll readers
        Assert.Empty(failures)
        Assert.True(uncovered.Value > 0 && reads.Value > uncovered.Value, $"%d{reads.Value} reads, %d{uncovered.Value} rows not yet covered")
        Assert.Equal(0, view.DamagedReads)
        Assert.Equal(count, view.Prefix)
        for r in 0 .. count - 1 do Assert.Equal<float32[]>(expected.[r], (view.Vector r).Value)
        let query = expected.[17]
        Assert.Equal<int[]>(exactNearest view mind query { RecallQuery.Any with Count = 20 }, view.Nearest(query, { RecallQuery.Any with Count = 20 }, 1000) |> Array.map _.Row)
        // Closing under running readers: they stop with ObjectDisposedException, nothing else.
        let mutable reading = 1
        let closing =
            [| for i in 1 .. 3 ->
                   Threading.Tasks.Task.Run(fun () ->
                       let rng = Random i
                       try
                           while Threading.Volatile.Read(&reading) = 1 do
                               view.Vector(rng.Next count) |> ignore
                               view.Nearest(expected.[rng.Next count], { RecallQuery.Any with Count = 4 }) |> ignore
                       with
                       | :? ObjectDisposedException -> ()
                       | e -> failures.Enqueue(e.ToString())) |]
        Threading.Thread.Sleep 20
        (mind :> IDisposable).Dispose()
        Threading.Volatile.Write(&reading, 0)
        Threading.Tasks.Task.WaitAll closing
        Assert.Empty(failures)
    finally
        Directory.Delete(root, true)
