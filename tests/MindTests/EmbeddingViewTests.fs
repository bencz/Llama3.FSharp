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
