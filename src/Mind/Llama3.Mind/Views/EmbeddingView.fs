namespace Llama3.Mind

open System
open System.Buffers.Binary
open System.Collections.Generic
open System.IO
open System.IO.Hashing
open System.Runtime.InteropServices
open System.Threading
open Microsoft.Win32.SafeHandles
open Llama3
open Llama3.Core
open Llama3.Simd
open Llama3.Backend.Cpu

/// A piecewise-linear map from one embedder's cosine to a calibrated score, so one threshold means
/// the same with every embedder: the mean cosine of random pairs of episodes (a passage of each)
/// maps to 0, their 90th percentile to 0.5, the mean cosine of a user message and the reply that
/// follows it to 0.75 (when it lies between the 90th percentile and 1; otherwise that anchor is
/// left out), and 1 to 1. Between anchors the map is linear; below the mean the first segment goes
/// on, down to -1; it is 1 at and above 1. The calibrated values of the anchors are part of the
/// definition, the same for every embedder. Invariant (checked by Create): -1 &lt;= Random &lt;
/// RandomP90 &lt; 1 and RandomP90 &lt; Reply &lt; 1, so the map rises everywhere.
[<Sealed>]
type EmbeddingCalibration private (random: float, p90: float, reply: float voption, pairs: int, replies: int) =
    /// Mean cosine of random pairs of episodes (a passage of each).
    member _.Random = random
    /// Their 90th percentile.
    member _.RandomP90 = p90
    /// Mean cosine of a user message and its reply, when it is an anchor.
    member _.Reply = reply
    /// Random pairs and message-reply pairs sampled.
    member _.Pairs = pairs
    member _.Replies = replies

    /// A calibration from its anchors; a reply that is not between the 90th percentile and 1 is
    /// left out. ArgumentException unless -1 &lt;= random &lt; p90 &lt; 1.
    static member Create(random: float, p90: float, reply: float voption, pairs: int, replies: int) =
        if not (random >= -1.0 && random < p90 && p90 < 1.0) then
            invalidArg (nameof p90) $"The anchors must rise: random %g{random}, 90th percentile %g{p90}"
        let reply = match reply with ValueSome r when r > p90 && r < 1.0 -> ValueSome r | _ -> ValueNone
        EmbeddingCalibration(random, p90, reply, pairs, replies)

    /// The calibrated score of <paramref name="cosine"/>.
    member _.Apply(cosine: float) =
        let segment (x0: float) (y0: float) (x1: float) (y1: float) (x: float) = y0 + (x - x0) * (y1 - y0) / (x1 - x0)
        if Double.IsNaN cosine then nan
        elif cosine >= 1.0 then 1.0
        elif cosine <= p90 then max -1.0 (segment random 0.0 p90 0.5 cosine)
        else
            match reply with
            | ValueSome r when cosine <= r -> segment p90 0.5 r 0.75 cosine
            | ValueSome r -> segment r 0.75 1.0 1.0 cosine
            | ValueNone -> segment p90 0.5 1.0 1.0 cosine

    override _.Equals(other: obj) =
        match other with
        | :? EmbeddingCalibration as c -> c.Random = random && c.RandomP90 = p90 && c.Reply = reply && c.Pairs = pairs && c.Replies = replies
        | _ -> false

    override _.GetHashCode() = HashCode.Combine(random, p90, reply, pairs, replies)

    override _.ToString() = $"calibration (random %g{random}, 90th %g{p90}, reply %A{reply}, %d{pairs} pairs, %d{replies} replies)"


/// A passage of an episode: the episode's row and LSN, the passage's span in the episode's text
/// (UTF-16 offsets, end exclusive), and which of its episode's passages it is.
[<Struct>]
type PassageInfo = { Row: int; Lsn: uint64; Start: int; End: int; Part: int; Parts: int }

/// A passage a view found near a query: the passage, its episode and span, the similarity of its
/// stored vector to the query, and the Hamming distance of its signature to the query's.
[<Struct>]
type Neighbor = { Passage: int; Row: int; Lsn: uint64; Start: int; End: int; Similarity: float; Distance: int }

/// How an embedding view stores vectors.
type EmbeddingFormat =
    /// One signed byte per component and a scale per vector (maximum magnitude / 127).
    | Int8 = 1
    /// One IEEE half per component.
    | Float16 = 2

/// The embeddings of a mind's episodes under one embedding model, in
/// <c>views/embeddings-&lt;key&gt;/</c>: a cache rebuilt from the text. An episode is embedded as its
/// passages (Passages.split under the view's token budget), so a long text is reached by every part
/// of it; an episode whose text gives no token has none.
///
/// Files: <c>passages.bin</c>, an append-only log of passage records (the episode's LSN, a CRC-32,
/// the int8 scale, the tie to the episode's payload, the span, the part and the parts, the vector);
/// <c>signatures.bin</c>, per passage its signature (a bit per component, set when the stored
/// component is positive) and its episode's row, part and parts; <c>episodes.bin</c>, per episode
/// row (at its place) the LSN, the first passage and the count, with a CRC-32. An episode's passages
/// are appended one after another, then its entry is written, so the turn's message is embedded at
/// once while older episodes are still being caught up.
///
/// The headers of passages.bin and episodes.bin keep the passages and the episode prefix forced to
/// the device (a checkpoint, every 64 episodes of a catch-up and when the view closes). Opening
/// reads only what came after: passage records that are intact, name the mind's committed episodes
/// and complete their episode's run are kept (the log is cut after the last complete run), and an
/// entry past the prefix is kept when it is intact, names its row's episode and points at kept
/// passages of that episode. The entries are kept in RAM. Every vector read checks its record's CRC
/// and LSN, and a damaged record is embedded again from the text first.
///
/// Writers (EmbedEpisode, CatchUp, checkpoints, closing) are serialized by a PriorityLock that a
/// waiting thread lends its CPU priority; readers take no lock and see a passage only once its
/// record, owner and signature are in place and an episode only once its entry is. The embedding
/// model serializes embeddings across views.
[<Sealed>]
type EmbeddingView private (directory: string, key: Fingerprint, mind: Mind, embedder: IEmbedder, format: EmbeddingFormat, dim: int, budget: int,
                            passageFile: SafeFileHandle, signatureFile: SafeFileHandle, episodeFile: SafeFileHandle,
                            count0: int, prefix0: int, entries0: struct (int * int * int)[], owners0: int[]) =
    static let HeaderSize = 64
    static let EntrySize = 24
    static let PassageMagic = BinaryPrimitives.ReadUInt64LittleEndian("LLEMBPS1"B)
    static let SignatureMagic = BinaryPrimitives.ReadUInt64LittleEndian("LLEMBSG2"B)
    static let EpisodeMagic = BinaryPrimitives.ReadUInt64LittleEndian("LLEMBEP1"B)
    /// Serializes the writers; a thread that waits for it lends the holder its CPU priority.
    let writer = PriorityLock()
    let recordSize = EmbeddingView.RecordSize(format, dim)
    let signatureWords = ((dim + 63) >>> 6)
    let signatureSize = EmbeddingView.SignatureSize dim
    /// The writer's buffers.
    let record = Array.zeroCreate<byte> recordSize
    let signature = Array.zeroCreate<uint64> signatureWords
    let signatureBytes = Array.zeroCreate<byte> signatureSize
    let components = Array.zeroCreate<float32> dim
    let entry = Array.zeroCreate<byte> EntrySize
    /// Passages [0, count) are written (published with release, read with acquire).
    let mutable count = count0
    /// Episode rows [0, prefix) are all embedded; ahead holds the embedded rows past it (writer's).
    let mutable prefix = prefix0
    let ahead = HashSet<int>()
    /// Every embedded episode row, for readers on any thread, and its first passage and count.
    let covered = RowBits()
    /// Each embedded episode's first passage (high 32 bits) and count (low 32), in one value so a
    /// reader never sees one without the other.
    let spans = RowLongs()
    let pack (first: int) (n: int) = (int64 first <<< 32) ||| int64 (uint32 n)
    let firstOf (row: int) = int (spans.Get row >>> 32)
    let countOf (row: int) = int (uint32 (spans.Get row))
    /// Each passage's episode row (-1: none, a record no entry vouches for).
    let owners = RowValues()
    /// The passages' signatures in RAM (the file is their durable copy).
    let index = SignatureIndex(signatureWords, SimdKernels.Best())
    /// The counts the headers say (forced to the device with what they cover).
    let mutable checkpointedCount = count0
    let mutable checkpointedPrefix = prefix0
    let mutable closed = false
    /// Reads of a passage whose record did not read back intact.
    let mutable damagedReads = 0

    do
        for struct (row, first, n) in entries0 do
            spans.Set(row, pack first n)
            covered.Set row |> ignore
            if row >= prefix0 then ahead.Add row |> ignore
        // The passages' signatures, read in batches; a passage of no episode is not indexed.
        let size = EmbeddingView.SignatureSize dim
        let batch = 4096
        let bytes = Array.zeroCreate<byte> (batch * size)
        let words = Array.zeroCreate<uint64> ((dim + 63) >>> 6)
        let mutable first = 0
        while first < count0 do
            let n = min batch (count0 - first)
            let got = RandomAccess.Read(signatureFile, Span(bytes, 0, n * size), int64 HeaderSize + int64 first * int64 size)
            if got < n * size then raise (InvalidDataException "The signature file is shorter than the passages")
            for i in 0 .. n - 1 do
                let p = first + i
                owners.Set(p, owners0.[p])
                if owners0.[p] >= 0 then
                    let at = i * size
                    for w in 0 .. words.Length - 1 do words.[w] <- BinaryPrimitives.ReadUInt64LittleEndian(ReadOnlySpan(bytes, at + 8 * w, 8))
                    index.Set(p, ReadOnlySpan words)
            first <- first + n

    /// The span kernels of the widest instruction-set family this CPU runs (Llama3.Simd).
    static member internal Kernels = SimdKernels.Best()

    /// The embedding implementation: raised when the engine can embed a text differently.
    static member ImplementationVersion = 2

    /// The view's files.
    static member FileNames = [| "passages.bin"; "signatures.bin"; "episodes.bin" |]

    /// The token budget of a passage when none is given (at most the embedder's capacity).
    static member DefaultPassageTokens = 256

    /// Bytes of a passage record: LSN (8), CRC-32 (4), int8 scale (4), tie (8), start (4), end (4),
    /// part (4), parts (4), the components.
    static member internal RecordSize(format: EmbeddingFormat, dim: int) = 40 + dim * (if format = EmbeddingFormat.Int8 then 1 else 2)

    /// Bytes of a signature record: the words, the episode's row (4), the part (4), the parts (4)
    /// and 4 reserved.
    static member internal SignatureSize(dim: int) = 8 * ((dim + 63) >>> 6) + 16

    /// The tie of an episode: XxHash64 of its record's payload in the mind's journal.
    static member internal TieOf(mind: Mind, lsn: uint64) =
        let struct (_, payload) = mind.Record lsn
        XxHash64.HashToUInt64(ReadOnlySpan payload)

    /// The view key: the embedding model's content fingerprint and numerics (IEmbedder.Numerics),
    /// the format, the dimensions, the passage budget, the implementation, and what the passages'
    /// token ids depend on beyond the model: the tokenizers' implementation
    /// (Tokenization.ImplementationVersion) and the runtime's major version (whose Unicode tables
    /// the pre-tokenizers read).
    static member KeyOf(fingerprint: Fingerprint, numerics: uint64, format: EmbeddingFormat, dim: int, budget: int) =
        EmbeddingView.KeyWith(fingerprint, numerics, format, dim, budget, Tokenization.ImplementationVersion, Environment.Version.Major)

    /// The view key under a given tokenizer implementation version and runtime major version.
    static member internal KeyWith(fingerprint: Fingerprint, numerics: uint64, format: EmbeddingFormat, dim: int, budget: int, tokenization: int, runtime: int) =
        let bytes = Array.zeroCreate<byte> 32
        BinaryPrimitives.WriteInt32LittleEndian(Span(bytes, 0, 4), int format)
        BinaryPrimitives.WriteInt32LittleEndian(Span(bytes, 4, 4), dim)
        BinaryPrimitives.WriteInt32LittleEndian(Span(bytes, 8, 4), EmbeddingView.ImplementationVersion)
        BinaryPrimitives.WriteInt32LittleEndian(Span(bytes, 12, 4), budget)
        BinaryPrimitives.WriteUInt64LittleEndian(Span(bytes, 16, 8), numerics)
        BinaryPrimitives.WriteInt32LittleEndian(Span(bytes, 24, 4), tokenization)
        BinaryPrimitives.WriteInt32LittleEndian(Span(bytes, 28, 4), runtime)
        Fingerprint.combine "llama3.view.embeddings.v2" [ fingerprint; Fingerprint.ofBytes "llama3.view.embeddings.format.v2" (ReadOnlySpan bytes) ]

    member _.Directory = directory
    member _.Key = key
    member _.Mind = mind
    member _.Embedder = embedder
    member _.Format = format
    member _.Dimensions = dim
    /// The most tokens of a passage.
    member _.PassageTokens = budget
    /// Words (u64) of one signature.
    member _.SignatureWords = signatureWords
    /// Episode rows [0, Prefix) are all embedded.
    member _.Prefix = Volatile.Read(&prefix)
    /// Passages written: [0, PassageCount).
    member _.PassageCount = Volatile.Read(&count)

    /// Whether episode row <paramref name="row"/> has its passages.
    member _.Covers(row: int) = covered.Get row

    [<ThreadStatic; DefaultValue>]
    static val mutable private readBuffer: byte[]

    /// A buffer of at least <paramref name="size"/> bytes for this thread's reads.
    static member private ReadBuffer(size: int) =
        if isNull EmbeddingView.readBuffer || EmbeddingView.readBuffer.Length < size then EmbeddingView.readBuffer <- Array.zeroCreate size
        EmbeddingView.readBuffer

    static member internal Header(magic: uint64, format: EmbeddingFormat, dim: int, budget: int, value: int) =
        let h = Array.zeroCreate<byte> HeaderSize
        BinaryPrimitives.WriteUInt64LittleEndian(Span h, magic)
        BinaryPrimitives.WriteUInt32LittleEndian(Span(h, 8, 4), 1u)
        BinaryPrimitives.WriteUInt32LittleEndian(Span(h, 12, 4), uint32 format)
        BinaryPrimitives.WriteUInt32LittleEndian(Span(h, 16, 4), uint32 dim)
        BinaryPrimitives.WriteUInt32LittleEndian(Span(h, 20, 4), uint32 budget)
        BinaryPrimitives.WriteInt64LittleEndian(Span(h, 24, 8), int64 value)
        BinaryPrimitives.WriteUInt32LittleEndian(Span(h, 60, 4), Crc32.HashToUInt32(ReadOnlySpan(h, 0, 60)))
        h

    /// Forces the files to the device, then the passage count, then the episode prefix: the prefix
    /// never vouches for entries whose passages the count does not.
    static member internal WriteHeaders(passageFile: SafeFileHandle, signatureFile: SafeFileHandle, episodeFile: SafeFileHandle,
                                        format: EmbeddingFormat, dim: int, budget: int, passages: int, episodes: int) =
        RandomAccess.FlushToDisk signatureFile
        RandomAccess.FlushToDisk passageFile
        RandomAccess.FlushToDisk episodeFile
        RandomAccess.Write(passageFile, ReadOnlySpan(EmbeddingView.Header(PassageMagic, format, dim, budget, passages)), 0L)
        RandomAccess.FlushToDisk passageFile
        RandomAccess.Write(episodeFile, ReadOnlySpan(EmbeddingView.Header(EpisodeMagic, format, dim, budget, episodes)), 0L)

    /// Writes the counts into the headers when they moved. Writer held.
    member private _.Checkpoint() =
        if count <> checkpointedCount || prefix <> checkpointedPrefix then
            EmbeddingView.WriteHeaders(passageFile, signatureFile, episodeFile, format, dim, budget, count, prefix)
            checkpointedCount <- count
            checkpointedPrefix <- prefix

    /// The record bytes of passage <paramref name="info"/> with <paramref name="vector"/>, and its
    /// signature; <paramref name="scratch"/> holds the stored components after.
    static member internal Encode(format: EmbeddingFormat, info: PassageInfo, tie: uint64, vector: float32[], into: byte[], signature: uint64[], scratch: float32[]) =
        let dim = vector.Length
        Array.Clear(into)
        BinaryPrimitives.WriteUInt64LittleEndian(Span(into, 0, 8), info.Lsn)
        BinaryPrimitives.WriteUInt64LittleEndian(Span(into, 16, 8), tie)
        BinaryPrimitives.WriteInt32LittleEndian(Span(into, 24, 4), info.Start)
        BinaryPrimitives.WriteInt32LittleEndian(Span(into, 28, 4), info.End)
        BinaryPrimitives.WriteInt32LittleEndian(Span(into, 32, 4), info.Part)
        BinaryPrimitives.WriteInt32LittleEndian(Span(into, 36, 4), info.Parts)
        match format with
        | EmbeddingFormat.Int8 ->
            let mutable maxAbs = 0.0f
            for v in vector do maxAbs <- max maxAbs (abs v)
            let scale = maxAbs / 127.0f
            BinaryPrimitives.WriteSingleLittleEndian(Span(into, 12, 4), scale)
            for i in 0 .. dim - 1 do
                let q = if scale > 0.0f then int (MathF.Round(vector.[i] / scale)) |> max -127 |> min 127 else 0
                into.[40 + i] <- byte (sbyte q)
        | _ ->
            for i in 0 .. dim - 1 do
                BinaryPrimitives.WriteHalfLittleEndian(Span(into, 40 + 2 * i, 2), Half.op_Explicit vector.[i])
        // The signature is the sign of the stored components.
        EmbeddingView.Decode(format, dim, ReadOnlySpan into, Span(scratch, 0, dim))
        EmbeddingView.Kernels.PositiveBits(ReadOnlySpan(scratch, 0, dim), Span signature)
        let crc = Crc32()
        crc.Append(ReadOnlySpan(into, 0, 8))
        crc.Append(ReadOnlySpan(into, 12, into.Length - 12))
        BinaryPrimitives.WriteUInt32LittleEndian(Span(into, 8, 4), crc.GetCurrentHashAsUInt32())

    /// Whether <paramref name="bytes"/> is an intact passage record, and what it says.
    static member internal Check(bytes: ReadOnlySpan<byte>) =
        let lsn = BinaryPrimitives.ReadUInt64LittleEndian bytes
        let crc = Crc32()
        crc.Append(bytes.Slice(0, 8))
        crc.Append(bytes.Slice 12)
        struct (lsn <> 0UL && crc.GetCurrentHashAsUInt32() = BinaryPrimitives.ReadUInt32LittleEndian(bytes.Slice 8),
                lsn,
                BinaryPrimitives.ReadUInt64LittleEndian(bytes.Slice 16))

    /// The span, part and parts a record holds.
    static member internal SpanOf(bytes: ReadOnlySpan<byte>) =
        struct (BinaryPrimitives.ReadInt32LittleEndian(bytes.Slice 24), BinaryPrimitives.ReadInt32LittleEndian(bytes.Slice 28),
                BinaryPrimitives.ReadInt32LittleEndian(bytes.Slice 32), BinaryPrimitives.ReadInt32LittleEndian(bytes.Slice 36))

    /// The components a record holds, as stored, into <paramref name="destination"/>.
    static member internal Decode(format: EmbeddingFormat, dim: int, bytes: ReadOnlySpan<byte>, destination: Span<float32>) =
        if format = EmbeddingFormat.Int8 then
            EmbeddingView.Kernels.DecodeInt8(MemoryMarshal.Cast<byte, sbyte>(bytes.Slice(40, dim)), BinaryPrimitives.ReadSingleLittleEndian(bytes.Slice 12), destination)
        else EmbeddingView.Kernels.DecodeHalves(bytes.Slice(40, 2 * dim), destination)

    /// The entry bytes of an episode: its LSN, first passage and count, CRC-32 of the 16 before.
    static member internal Entry(lsn: uint64, first: int, passages: int, into: byte[]) =
        Array.Clear(into)
        BinaryPrimitives.WriteUInt64LittleEndian(Span(into, 0, 8), lsn)
        BinaryPrimitives.WriteInt32LittleEndian(Span(into, 8, 4), first)
        BinaryPrimitives.WriteInt32LittleEndian(Span(into, 12, 4), passages)
        BinaryPrimitives.WriteUInt32LittleEndian(Span(into, 16, 4), Crc32.HashToUInt32(ReadOnlySpan(into, 0, 16)))

    /// The passages of <paramref name="text"/> for this view's embedder: its body tokens (the
    /// embedder's own tokens around every text counted once, not per piece) within the budget.
    member private _.Split(text: string) =
        let specials = embedder.EmbeddingTokens(String.Empty).Length
        Passages.split text (fun t -> max 0 ((embedder.EmbeddingTokens t).Length - specials)) (max 1 (budget - specials))

    /// The text of episode <paramref name="lsn"/> and its passages' spans; no text when it cannot
    /// be read (damage found after opening).
    member private this.SpansOf(lsn: uint64) : struct (string * struct (int * int)[]) voption =
        let struct (kind, payload) = mind.Record lsn
        match (try ValueSome((mind.DecodeEpisode(lsn, kind, ReadOnlySpan payload)).Text) with :? InvalidDataException -> ValueNone) with
        | ValueSome text -> ValueSome(struct (text, this.Split text))
        | ValueNone -> ValueNone

    /// Embeds passage <paramref name="p"/> (part <paramref name="part"/> of episode row
    /// <paramref name="row"/>, span [start, end) of its text) and writes its record and signature;
    /// the signature stays in the writer's buffer. Writer held.
    member private _.WritePassage(p: int, row: int, lsn: uint64, tie: uint64, text: string, part: int, parts: int, start: int, finish: int) =
        // Never truncated: Split made every passage fit the embedder.
        let vector = embedder.Embed(text.Substring(start, finish - start), false)
        EmbeddingView.Encode(format, { Row = row; Lsn = lsn; Start = start; End = finish; Part = part; Parts = parts }, tie, vector, record, signature, components)
        Array.Clear signatureBytes
        for w in 0 .. signatureWords - 1 do BinaryPrimitives.WriteUInt64LittleEndian(Span(signatureBytes, 8 * w, 8), signature.[w])
        BinaryPrimitives.WriteInt32LittleEndian(Span(signatureBytes, 8 * signatureWords, 4), row)
        BinaryPrimitives.WriteInt32LittleEndian(Span(signatureBytes, 8 * signatureWords + 4, 4), part)
        BinaryPrimitives.WriteInt32LittleEndian(Span(signatureBytes, 8 * signatureWords + 8, 4), parts)
        RandomAccess.Write(signatureFile, ReadOnlySpan signatureBytes, int64 HeaderSize + int64 p * int64 signatureSize)
        RandomAccess.Write(passageFile, ReadOnlySpan record, int64 HeaderSize + int64 p * int64 recordSize)

    /// Embeds episode row <paramref name="row"/> (episode <paramref name="lsn"/>) as its passages,
    /// appended to the log (each with its owner and signature in place before the count shows it),
    /// then writes its entry. An episode whose text cannot be read or gives no passage has none.
    /// Writer held.
    member private this.Write(row: int, lsn: uint64) = this.Write(row, lsn, 0UL, this.SpansOf lsn)

    /// Write with the episode's text and spans already split.
    /// Its events carry <paramref name="turn"/> (the turn's message, 0 outside a turn).
    member private this.Write(row: int, lsn: uint64, turn: uint64, split: struct (string * struct (int * int)[]) voption) =
        let first = count
        let n =
            match split with
            | ValueSome(struct (text, spans)) ->
                let tie = EmbeddingView.TieOf(mind, lsn)
                for k in 0 .. spans.Length - 1 do
                    let struct (a, b) = spans.[k]
                    let p = first + k
                    this.WritePassage(p, row, lsn, tie, text, k, spans.Length, a, b)
                    owners.Set(p, row)
                    index.Set(p, ReadOnlySpan signature)
                spans.Length
            | ValueNone ->
                mind.Event(EventKind.EmbeddingFailed, turn, TimeSpan.Zero, int64 row, 1L, 0L)
                0
        // The records are in place: readers may take the passages.
        Volatile.Write(&count, first + n)
        EmbeddingView.Entry(lsn, first, n, entry)
        RandomAccess.Write(episodeFile, ReadOnlySpan entry, int64 HeaderSize + int64 row * int64 EntrySize)
        spans.Set(row, pack first n)
        covered.Set row |> ignore
        if row = prefix then
            let mutable next = prefix + 1
            while ahead.Remove next do next <- next + 1
            Volatile.Write(&prefix, next)
        elif row > prefix then ahead.Add row |> ignore

    /// Embeds the committed episode <paramref name="lsn"/> now, unless it is already: the turn's
    /// message. A message of more than one passage (a long text) is left to the background catch-up,
    /// so a turn never waits for a long text to be embedded. Returns whether it embedded it. Nothing
    /// is forced to the device (the next checkpoint does it).
    member this.EmbedEpisode(lsn: uint64) : bool =
        let row = mind.Table.RowOf lsn
        if row < 0 then raise (ArgumentException($"LSN %d{lsn} is no episode of the mind", nameof lsn))
        writer.Run(fun () ->
            if closed then raise (ObjectDisposedException "EmbeddingView")
            if covered.Get row then false
            else
                let started = Diagnostics.Stopwatch.GetTimestamp()
                // One count of the whole text decides (O(n)): over one passage's budget, it waits.
                let struct (kind, payload) = mind.Record lsn
                let text = try ValueSome((mind.DecodeEpisode(lsn, kind, ReadOnlySpan payload)).Text) with :? InvalidDataException -> ValueNone
                let specials = embedder.EmbeddingTokens(String.Empty).Length
                match text with
                | ValueSome t when (embedder.EmbeddingTokens t).Length - specials > max 1 (budget - specials) -> false
                | _ ->
                    this.Write(row, lsn, lsn, (match text with ValueSome t -> ValueSome(struct (t, this.Split t)) | ValueNone -> ValueNone))
                    mind.Event(EventKind.Embedded, lsn, Diagnostics.Stopwatch.GetElapsedTime started, 1L, int64 prefix, 0L)
                    true)

    /// Embeds the committed episodes not embedded yet, oldest first, taking the writer lock one
    /// episode at a time (a turn's embedding waits for one episode at most, lending the holder its
    /// priority) and stopping between two once <paramref name="cancellation"/> is set or the mind
    /// closes; checkpoints every 64 episodes and at the end. Returns how many it embedded. Work for
    /// the background, not for a turn.
    member this.CatchUp(?cancellation: CancellationToken) : int =
        let cancellation = defaultArg cancellation CancellationToken.None
        let started = Diagnostics.Stopwatch.GetTimestamp()
        let mutable embedded = 0
        let durable = mind.DurableLsn
        let table = mind.Table
        let mutable row = Volatile.Read(&prefix)
        let mutable going = true
        while going do
            going <- writer.Run(fun () ->
                if closed || cancellation.IsCancellationRequested || row >= table.Count then false
                else
                    let lsn = (table.State row).Lsn
                    if lsn > durable then false
                    elif not (covered.Get row) then
                        try
                            this.Write(row, lsn)
                            embedded <- embedded + 1
                            if embedded % 64 = 0 then this.Checkpoint()
                            true
                        with :? IOException ->
                            // A file error stops the catch-up; the next one tries again.
                            mind.Event(EventKind.EmbeddingFailed, 0UL, TimeSpan.Zero, int64 row, 0L, 0L)
                            reraise ()
                    else true)
            row <- row + 1
        writer.Run(fun () ->
            if not closed && embedded > 0 then
                this.Checkpoint()
                mind.Event(EventKind.Embedded, 0UL, Diagnostics.Stopwatch.GetElapsedTime started, int64 embedded, int64 prefix, 0L))
        embedded

    /// The passages of episode row <paramref name="row"/>: the first and the count, or ValueNone
    /// when the episode is not embedded.
    member _.Passages(row: int) : struct (int * int) voption =
        if covered.Get row then
            let v = spans.Get row
            ValueSome(struct (int (v >>> 32), int (uint32 v)))
        else ValueNone

    /// Whether passage <paramref name="p"/> is one of its episode's current passages (not one an
    /// episode embedded again left behind, nor one of no episode).
    member _.Current(p: int) =
        p >= 0 && p < Volatile.Read(&count)
        && (let row = owners.Get p
            row >= 0 && row < mind.Table.Count && covered.Get row
            && (let v = spans.Get row in p >= int (v >>> 32) && p - int (v >>> 32) < int (uint32 v)))

    /// Whether passage <paramref name="p"/>'s record reads into <paramref name="buffer"/> intact
    /// for its episode.
    member private _.ReadsIntact(buffer: byte[], p: int, lsn: uint64) =
        let got = RandomAccess.Read(passageFile, Span(buffer, 0, recordSize), int64 HeaderSize + int64 p * int64 recordSize)
        got = recordSize && (let struct (ok, stored, _) = EmbeddingView.Check(ReadOnlySpan(buffer, 0, recordSize)) in ok && stored = lsn)

    /// Reads passage <paramref name="p"/>'s record into this thread's buffer and returns it. A
    /// record that does not read back intact for its episode is embedded again in place first
    /// (under the writer lock), or, when the episode's text no longer splits into the same passages,
    /// the episode is embedded again as new passages and this one is no longer current (ValueNone).
    /// ValueNone too for a passage of no episode. No lock is held while it reads.
    member private this.Read(p: int) : byte[] voption =
        let buffer = EmbeddingView.ReadBuffer recordSize
        let row = owners.Get p
        if p < 0 || p >= Volatile.Read(&count) || row < 0 || row >= mind.Table.Count then ValueNone
        else
            let lsn = (mind.Table.State row).Lsn
            if this.ReadsIntact(buffer, p, lsn) then ValueSome buffer
            else
                Interlocked.Increment(&damagedReads) |> ignore
                writer.Run(fun () ->
                    if closed then raise (ObjectDisposedException "EmbeddingView")
                    // Another thread may have written it meanwhile; a passage that is not one of
                    // its episode's current ones is not repaired.
                    if this.ReadsIntact(buffer, p, lsn) then ValueSome buffer
                    elif not (this.Current p) then ValueNone
                    else
                        let bytes = Span(signatureBytes)
                        let got = RandomAccess.Read(signatureFile, bytes, int64 HeaderSize + int64 p * int64 signatureSize)
                        let part = if got = signatureSize then BinaryPrimitives.ReadInt32LittleEndian(bytes.Slice(8 * signatureWords + 4, 4)) else -1
                        let parts = if got = signatureSize then BinaryPrimitives.ReadInt32LittleEndian(bytes.Slice(8 * signatureWords + 8, 4)) else -1
                        match this.SpansOf lsn with
                        | ValueSome(struct (text, spans)) when spans.Length = parts && part >= 0 && part < parts ->
                            let struct (a, b) = spans.[part]
                            this.WritePassage(p, row, lsn, EmbeddingView.TieOf(mind, lsn), text, part, parts, a, b)
                            index.Set(p, ReadOnlySpan signature)
                            if this.ReadsIntact(buffer, p, lsn) then ValueSome buffer
                            else raise (IOException $"Passage %d{p} of the embedding view does not read back after it was written")
                        | _ ->
                            // The episode as it splits now: new passages and entry.
                            this.Write(row, lsn)
                            ValueNone)

    /// Reads of a passage that found its record damaged.
    member internal _.DamagedReads = Volatile.Read(&damagedReads)

    /// Passage <paramref name="p"/>: its episode, span and part, or ValueNone when not written or
    /// of no episode.
    member this.Passage(p: int) : PassageInfo voption =
        if closed then raise (ObjectDisposedException "EmbeddingView")
        if p < 0 || p >= Volatile.Read(&count) then ValueNone
        else
            match this.Read p with
            | ValueSome stored ->
                let bytes = ReadOnlySpan(stored, 0, recordSize)
                let struct (start, finish, part, parts) = EmbeddingView.SpanOf bytes
                ValueSome { Row = owners.Get p; Lsn = BinaryPrimitives.ReadUInt64LittleEndian bytes; Start = start; End = finish; Part = part; Parts = parts }
            | ValueNone -> ValueNone

    /// The stored vector of passage <paramref name="p"/> (dequantized), or ValueNone when it is not
    /// written or of no episode.
    member this.Vector(p: int) : float32[] voption =
        if closed then raise (ObjectDisposedException "EmbeddingView")
        if p < 0 || p >= Volatile.Read(&count) then ValueNone
        else
            match this.Read p with
            | ValueSome stored ->
                let vector = Array.zeroCreate<float32> dim
                EmbeddingView.Decode(format, dim, ReadOnlySpan(stored, 0, recordSize), Span vector)
                ValueSome vector
            | ValueNone -> ValueNone

    /// The dot product of <paramref name="query"/> (unit length) with passage
    /// <paramref name="p"/>'s stored vector, computed on the record without decoding it; ValueNone
    /// when the passage is not written or of no episode.
    member this.Similarity(query: float32[], p: int) : float voption =
        if query.Length <> dim then raise (ArgumentException($"A query of %d{dim} components", nameof query))
        if closed then raise (ObjectDisposedException "EmbeddingView")
        if p < 0 || p >= Volatile.Read(&count) then ValueNone
        else
            match this.Read p with
            | ValueSome stored ->
                let bytes = ReadOnlySpan(stored, 0, recordSize)
                if format = EmbeddingFormat.Int8 then
                    ValueSome(EmbeddingView.Kernels.DotInt8(ReadOnlySpan query, MemoryMarshal.Cast<byte, sbyte>(bytes.Slice(40, dim)), BinaryPrimitives.ReadSingleLittleEndian(bytes.Slice 12)))
                else ValueSome(EmbeddingView.Kernels.DotHalves(ReadOnlySpan query, bytes.Slice(40, 2 * dim)))
            | ValueNone -> ValueNone

    /// The calibration of this view's embedder on its own episodes (EmbeddingCalibration): up to
    /// <paramref name="samples"/> random pairs, each of two episodes with passages and a random
    /// passage of each (SplitMix64 from a fixed seed, so the same episodes give the same result;
    /// drawing the episode first keeps a long text from weighing as all its passages), and as many
    /// user message - reply pairs (the first passages of consecutive rows of the table, a user's then
    /// an assistant's; a fixed reservoir sample when there are more). Every episode counts,
    /// superseded and suppressed ones too (it measures the embedder, not what enters the model).
    /// ValueNone with fewer than 16 episodes with passages or random pairs, or when the 90th
    /// percentile is not above the mean (or not below 1). Work for the background: memory is
    /// O(samples), and it reads without a lock.
    member this.Calibrate(?samples: int) : EmbeddingCalibration voption =
        let samples = defaultArg samples 2048
        if samples < 16 then invalidArg (nameof samples) "At least 16 samples"
        if closed then raise (ObjectDisposedException "EmbeddingView")
        let table = mind.Table
        let rows = table.Count
        // The episodes with passages, drawn from directly (O(rows) memory, background work).
        let withPassages = [| for r in 0 .. rows - 1 do if covered.Get r && countOf r > 0 then yield r |]
        if withPassages.Length < 16 then ValueNone
        else
            let a = Array.zeroCreate<float32> dim
            let b = Array.zeroCreate<float32> dim
            let norm (v: float32[]) =
                let mutable s = 0.0
                for x in v do s <- s + float x * float x
                sqrt s
            let decode (p: int) (into: float32[]) =
                match this.Read p with
                | ValueSome stored ->
                    EmbeddingView.Decode(format, dim, ReadOnlySpan(stored, 0, recordSize), Span into)
                    true
                | ValueNone -> false
            let cosine (i: int) (j: int) =
                if not (decode i a && decode j b) then nan
                else
                    let na = norm a
                    let nb = norm b
                    if na = 0.0 || nb = 0.0 then nan
                    else
                        let mutable d = 0.0
                        for k in 0 .. dim - 1 do d <- d + float a.[k] * float b.[k]
                        d / (na * nb)
            // SplitMix64 from a fixed seed: the same episodes give the same pairs.
            let mutable state = 0x9E3779B97F4A7C15UL
            let next (bound: int) =
                state <- state + 0x9E3779B97F4A7C15UL
                let mutable z = state
                z <- (z ^^^ (z >>> 30)) * 0xBF58476D1CE4E5B9UL
                z <- (z ^^^ (z >>> 27)) * 0x94D049BB133111EBUL
                int ((z ^^^ (z >>> 31)) % uint64 bound)
            /// A random passage of a random episode with passages.
            let draw () =
                let row = withPassages.[next withPassages.Length]
                let v = spans.Get row
                let n = int (uint32 v)
                if n > 0 then int (v >>> 32) + next n else -1
            let random = ResizeArray<float>()
            let mutable attempts = 0
            while random.Count < samples && attempts < 8 * samples do
                attempts <- attempts + 1
                let i = draw ()
                let j = draw ()
                if i >= 0 && j >= 0 && owners.Get i <> owners.Get j then
                    let c = cosine i j
                    if not (Double.IsNaN c) then random.Add c
            // Message-reply pairs by reservoir sampling over the table, O(samples) memory.
            let chosen = ResizeArray<struct (int * int)>()
            let mutable seen = 0
            for u in 0 .. rows - 2 do
                let r = u + 1
                if covered.Get u && covered.Get r && countOf u > 0 && countOf r > 0
                   && not ((table.State u).Flags.HasFlag EpisodeFlags.Assistant) && (table.State r).Flags.HasFlag EpisodeFlags.Assistant then
                    seen <- seen + 1
                    let pair = struct (firstOf u, firstOf r)
                    if chosen.Count < samples then chosen.Add pair
                    else
                        let slot = next seen
                        if slot < samples then chosen.[slot] <- pair
            let replies = [| for struct (u, r) in chosen do
                                 let c = cosine u r
                                 if not (Double.IsNaN c) then yield c |]
            if random.Count < 16 then ValueNone
            else
                random.Sort()
                let mean = Seq.average random
                // Nearest rank: the smallest value with at least 90% of the sample at or below it.
                let p90 = random.[max 0 (int (ceil (0.9 * float random.Count)) - 1)]
                if not (p90 > mean && p90 < 1.0) then ValueNone
                else
                    let reply = if replies.Length = 0 then ValueNone else ValueSome(Array.average replies)
                    ValueSome(EmbeddingCalibration.Create(mean, p90, reply, random.Count, replies.Length))

    /// The <c>q.Count</c> current passages nearest to <paramref name="query"/> (unit length) among
    /// those whose episodes the query's flags and time admit, by the exact similarity of their
    /// stored vectors (highest first; ties: the later passage). Candidates come from the signatures
    /// in RAM: the <paramref name="candidates"/> passages (4 q.Count by default, at least q.Count)
    /// at the least Hamming distance from the query's signature, ties to the later passage
    /// (SignatureIndex), whose stored vectors then decide. Episodes never touched are taken (unlike
    /// RecallQuery.Run, which ranks by salience). It takes no lock and reads only RAM until the
    /// candidates' records; the signatures are searched as a job of the host's CPU pool, so Nearest
    /// is not called from a chunk of another job on that pool (SignatureIndex.Nearest).
    member this.Nearest(query: float32[], q: RecallQuery, ?candidates: int) : Neighbor[] =
        match candidates with
        | Some c -> this.Nearest([| query |], q, c)
        | None -> this.Nearest([| query |], q)

    /// Nearest for a query of several passages (EmbedQuery of a long text): each passage's
    /// candidates are taken, and a passage found is ranked by its best similarity to any of them
    /// (its Distance the least to any of them), so every part of the query reaches the memories
    /// it is about. Its cost is one search per query passage.
    member this.Nearest(queries: float32[][], q: RecallQuery, ?candidates: int) : Neighbor[] =
        for query in queries do
            if isNull query || query.Length <> dim then raise (ArgumentException($"A query of %d{dim} components", nameof queries))
        if q.Count < 0 then raise (ArgumentOutOfRangeException(nameof q, q.Count, "A count is not negative"))
        if closed then raise (ObjectDisposedException "EmbeddingView")
        let candidates = max q.Count (defaultArg candidates (if q.Count > Int32.MaxValue / 4 then Int32.MaxValue else 4 * q.Count))
        let bits = Array.zeroCreate<uint64> signatureWords
        let table = mind.Table
        let accept (p: int) =
            this.Current p
            && (let s = table.State(owners.Get p)
                s.Flags &&& q.Exclude = EpisodeFlags.None && s.SaidSeconds >= q.FromSeconds && s.SaidSeconds <= q.UntilSeconds)
        // A passage's best similarity over the queries, and its least distance.
        let best = Dictionary<int, Neighbor>()
        for query in queries do
            EmbeddingView.Kernels.PositiveBits(ReadOnlySpan query, Span bits)
            for m in index.Nearest(ReadOnlySpan bits, candidates, accept) do
                match this.Passage m.Row with
                | ValueSome info ->
                    match this.Similarity(query, m.Row) with
                    | ValueSome c when not (Double.IsNaN c) && this.Current m.Row ->
                        match best.TryGetValue m.Row with
                        | true, seen ->
                            best.[m.Row] <- { seen with Similarity = max seen.Similarity c; Distance = min seen.Distance m.Distance }
                        | _ ->
                            best.[m.Row] <- { Passage = m.Row; Row = info.Row; Lsn = info.Lsn; Start = info.Start; End = info.End; Similarity = c; Distance = m.Distance }
                    | _ -> ()
                | ValueNone -> ()
        let found = Array.ofSeq best.Values
        Array.sortInPlaceWith (fun (a: Neighbor) (b: Neighbor) -> if a.Similarity <> b.Similarity then compare b.Similarity a.Similarity else compare b.Passage a.Passage) found
        if found.Length > q.Count then Array.sub found 0 q.Count else found

    /// The signature words of passages [<paramref name="first"/>, first + count) into
    /// <paramref name="into"/> (SignatureWords per passage, one after another), read by position
    /// without a lock; passages past the file read as zeros.
    member _.Signatures(first: int, count: int, into: uint64[]) =
        if count * signatureWords > into.Length then raise (ArgumentException("The destination is too short", nameof into))
        let bytes = Array.zeroCreate<byte> signatureSize
        for i in 0 .. count - 1 do
            let got = RandomAccess.Read(signatureFile, Span bytes, int64 HeaderSize + int64 (first + i) * int64 signatureSize)
            if got < signatureSize then Array.Clear bytes
            for w in 0 .. signatureWords - 1 do into.[i * signatureWords + w] <- BinaryPrimitives.ReadUInt64LittleEndian(ReadOnlySpan(bytes, 8 * w, 8))

    /// The embeddings of <paramref name="text"/> by the view's model as a query: one per passage
    /// (split as episodes are), so a long text is a query by every part of it, never cut; a text
    /// with no passage gives none. Its cost is one embedding per passage.
    member this.EmbedQuery(text: string) : float32[][] =
        if isNull text then nullArg (nameof text)
        [| for struct (a, b) in this.Split text -> embedder.Embed(text.Substring(a, b - a), false) |]

    /// Opens the view of <paramref name="embedder"/> (content fingerprint
    /// <paramref name="fingerprint"/>) over <paramref name="mind"/> in <paramref name="format"/>
    /// with passages of at most <paramref name="passageTokens"/> tokens (DefaultPassageTokens, and
    /// never more than the embedder takes): the instance the mind holds for that key, or the view on
    /// disk when it can be used, or a new empty one in place of what cannot.
    static member Open(mind: Mind, embedder: IEmbedder, fingerprint: Fingerprint, format: EmbeddingFormat, ?passageTokens: int) : EmbeddingView =
        if embedder.Pooling = NoPooling || embedder.Pooling = RankPooling then invalidArg (nameof embedder) "Not an embedding model"
        let budget = min embedder.EmbeddingCapacity (defaultArg passageTokens EmbeddingView.DefaultPassageTokens)
        // Room for any code point (four bytes, a token each by byte fallback) besides the
        // embedder's own tokens, so a passage never overflows the embedder.
        if budget < embedder.EmbeddingTokens(String.Empty).Length + 4 then
            invalidArg (nameof passageTokens) "A passage has room for the embedder's own tokens and four more"
        let dim = embedder.Dimensions
        let key = EmbeddingView.KeyOf(fingerprint, embedder.Numerics, format, dim, budget)
        let directory = Path.Combine(mind.Path, TokenView.ViewsDirectory, $"embeddings-%O{key}")
        mind.View(directory, fun () ->
            Directory.CreateDirectory directory |> ignore
            let handles = List<SafeFileHandle>()
            try
                for name in EmbeddingView.FileNames do
                    handles.Add(File.OpenHandle(Path.Combine(directory, name), FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.Read))
                let passageFile, signatureFile, episodeFile = handles.[0], handles.[1], handles.[2]
                let recordSize = EmbeddingView.RecordSize(format, dim)
                let signatureSize = EmbeddingView.SignatureSize dim
                let words = (dim + 63) >>> 6
                let table = mind.Table
                let header (file: SafeFileHandle) (magic: uint64) =
                    let h = Array.zeroCreate<byte> HeaderSize
                    let expected = EmbeddingView.Header(magic, format, dim, budget, 0)
                    if RandomAccess.Read(file, Span h, 0L) = HeaderSize
                       && BinaryPrimitives.ReadUInt32LittleEndian(ReadOnlySpan(h, 60, 4)) = Crc32.HashToUInt32(ReadOnlySpan(h, 0, 60))
                       && ReadOnlySpan(h, 0, 24).SequenceEqual(ReadOnlySpan(expected, 0, 24)) then
                        ValueSome(BinaryPrimitives.ReadInt64LittleEndian(ReadOnlySpan(h, 24, 8)))
                    else ValueNone
                let available (file: SafeFileHandle) (size: int) = int ((max 0L (RandomAccess.GetLength file - int64 HeaderSize)) / int64 size)
                let record = Array.zeroCreate<byte> recordSize
                let sigBytes = Array.zeroCreate<byte> signatureSize
                let scratch = Array.zeroCreate<float32> dim
                let signatureWords = Array.zeroCreate<uint64> words
                // Each episode's tie is computed once.
                let ties = Dictionary<uint64, uint64>()
                let tieOf (lsn: uint64) =
                    match ties.TryGetValue lsn with
                    | true, t -> t
                    | _ ->
                        let t = EmbeddingView.TieOf(mind, lsn)
                        ties.[lsn] <- t
                        t
                let readRecord (p: int) = RandomAccess.Read(passageFile, Span record, int64 HeaderSize + int64 p * int64 recordSize) = recordSize
                let intact () = let struct (ok, _, _) = EmbeddingView.Check(ReadOnlySpan record) in ok
                /// Passage p's record is intact and names a committed episode of the mind (its LSN,
                /// its payload's tie); the record stays in `record`. Its row, or -1.
                let rowOf (p: int) =
                    if not (readRecord p) then -1
                    else
                        let struct (ok, lsn, tie) = EmbeddingView.Check(ReadOnlySpan record)
                        if not ok || lsn > mind.DurableLsn then -1
                        else
                            let row = table.RowOf lsn
                            if row >= 0 && tieOf lsn = tie then row else -1
                /// Writes passage p's signature record from its record (in `record`) and row.
                let writeSignature (p: int) (row: int) =
                    Array.Clear sigBytes
                    EmbeddingView.Decode(format, dim, ReadOnlySpan record, Span scratch)
                    EmbeddingView.Kernels.PositiveBits(ReadOnlySpan scratch, Span signatureWords)
                    for w in 0 .. words - 1 do BinaryPrimitives.WriteUInt64LittleEndian(Span(sigBytes, 8 * w, 8), signatureWords.[w])
                    let struct (_, _, part, parts) = EmbeddingView.SpanOf(ReadOnlySpan record)
                    BinaryPrimitives.WriteInt32LittleEndian(Span(sigBytes, 8 * words, 4), row)
                    BinaryPrimitives.WriteInt32LittleEndian(Span(sigBytes, 8 * words + 4, 4), part)
                    BinaryPrimitives.WriteInt32LittleEndian(Span(sigBytes, 8 * words + 8, 4), parts)
                    RandomAccess.Write(signatureFile, ReadOnlySpan sigBytes, int64 HeaderSize + int64 p * int64 signatureSize)
                let entryAt (row: int) (into: byte[]) =
                    RandomAccess.Read(episodeFile, Span into, int64 HeaderSize + int64 row * int64 EntrySize) = EntrySize
                    && BinaryPrimitives.ReadUInt32LittleEndian(ReadOnlySpan(into, 16, 4)) = Crc32.HashToUInt32(ReadOnlySpan(into, 0, 16))
                let state =
                    match header passageFile PassageMagic, header episodeFile EpisodeMagic with
                    | ValueSome claimedCount, ValueSome claimedPrefix
                        when claimedCount >= 0L && claimedCount <= int64 Int32.MaxValue && claimedPrefix >= 0L && claimedPrefix <= int64 table.Count ->
                        let present = available passageFile recordSize
                        // A log shorter than its header (the device lost its end) keeps what is left.
                        let short = claimedCount > int64 present
                        let vouched = int (min claimedCount (int64 present))
                        let claimedPrefix = int claimedPrefix
                        // What the headers vouch for must be this mind's: the last intact passage
                        // record and the last intact entry among the last ones they vouch for (an
                        // intact record of another mind proves the view is not this one's; damage
                        // alone does not).
                        let foreignPassage =
                            let mutable p = vouched - 1
                            let mutable verdict = ValueNone
                            while verdict.IsNone && p >= 0 && p >= vouched - 16 do
                                if readRecord p && intact () then verdict <- ValueSome(rowOf p < 0)
                                p <- p - 1
                            match verdict with
                            | ValueSome v -> v
                            | ValueNone -> vouched > 0
                        let foreignEntry =
                            let e = Array.zeroCreate<byte> EntrySize
                            let mutable row = claimedPrefix - 1
                            let mutable verdict = ValueNone
                            while verdict.IsNone && row >= 0 && row >= claimedPrefix - 16 do
                                if entryAt row e then verdict <- ValueSome(BinaryPrimitives.ReadUInt64LittleEndian(ReadOnlySpan e) <> (table.State row).Lsn)
                                row <- row - 1
                            match verdict with
                            | ValueSome v -> v
                            | ValueNone -> claimedPrefix > 0
                        if foreignPassage || foreignEntry then ValueNone
                        else
                        // The signature file: rebuilt from the records when it is not the view's or
                        // is shorter than what the header vouches for.
                        let rebuild = (header signatureFile SignatureMagic).IsNone || available signatureFile signatureSize < vouched
                        if rebuild then
                            // Not the view's while it is rebuilt: a crash on the way rebuilds it again.
                            RandomAccess.Write(signatureFile, ReadOnlySpan(Array.zeroCreate<byte> HeaderSize), 0L)
                            RandomAccess.FlushToDisk signatureFile
                            RandomAccess.SetLength(signatureFile, int64 HeaderSize + int64 present * int64 signatureSize)
                            for p in 0 .. vouched - 1 do
                                let row = rowOf p
                                if readRecord p then writeSignature p row
                        // Trusted: the passages vouched for, back to the start of the last run that
                        // still has a record of the mind when the log was cut short.
                        let trusted =
                            if not short then vouched
                            else
                                let mutable last = vouched - 1
                                while last >= 0 && rowOf last < 0 do last <- last - 1
                                if last < 0 then 0 else (let struct (_, _, part, _) = EmbeddingView.SpanOf(ReadOnlySpan record) in max 0 (last - part))
                        // Past it: whole runs of records of the mind's episodes (part 0 .. parts - 1
                        // of one episode in a row), each signature written again from its record.
                        let mutable kept = trusted
                        let mutable p = trusted
                        let mutable going = true
                        while going && p < present do
                            let row = rowOf p
                            let struct (_, _, part, parts) = EmbeddingView.SpanOf(ReadOnlySpan record)
                            if row < 0 || part <> 0 || parts < 1 || int64 p + int64 parts > int64 present then going <- false
                            else
                                let lsn = (table.State row).Lsn
                                let mutable whole = true
                                for k in 0 .. parts - 1 do
                                    if whole then
                                        whole <- rowOf (p + k) = row
                                                 && (let struct (_, _, part', parts') = EmbeddingView.SpanOf(ReadOnlySpan record) in part' = k && parts' = parts)
                                                 && BinaryPrimitives.ReadUInt64LittleEndian(ReadOnlySpan record) = lsn
                                        // The signature record of a passage past the header is written
                                        // again from its record (the two files' tails are not ordered).
                                        if whole then writeSignature (p + k) row
                                if whole then
                                    p <- p + parts
                                    kept <- p
                                else going <- false
                        // The passages' owners, from their signature records.
                        let owners = Array.zeroCreate<int> kept
                        do
                            let batch = 4096
                            let bytes = Array.zeroCreate<byte> (batch * signatureSize)
                            let mutable first = 0
                            while first < kept do
                                let n = min batch (kept - first)
                                let got = RandomAccess.Read(signatureFile, Span(bytes, 0, n * signatureSize), int64 HeaderSize + int64 first * int64 signatureSize)
                                for i in 0 .. n - 1 do
                                    let row = if (i + 1) * signatureSize <= got then BinaryPrimitives.ReadInt32LittleEndian(ReadOnlySpan(bytes, i * signatureSize + 8 * words, 4)) else -1
                                    owners.[first + i] <- if row >= 0 && row < table.Count then row else -1
                                first <- first + n
                        // The entries: those the prefix vouches for (unless the log was cut short)
                        // need only be intact and of their row's episode; past it, they must also
                        // point at the episode's run of kept passages. Others are cleared.
                        let vouchedPrefix = if short then 0 else claimedPrefix
                        let entries = List<struct (int * int * int)>()
                        let mutable prefix = -1
                        let mutable last = -1
                        do
                            // Read in batches; each entry checked against its row and its passages'
                            // owners (all of the run must be the row's).
                            let rows = min (available episodeFile EntrySize) table.Count
                            let batch = 4096
                            let bytes = Array.zeroCreate<byte> (batch * EntrySize)
                            let e = Array.zeroCreate<byte> EntrySize
                            let mutable start = 0
                            while start < rows do
                                let n' = min batch (rows - start)
                                let got = RandomAccess.Read(episodeFile, Span(bytes, 0, n' * EntrySize), int64 HeaderSize + int64 start * int64 EntrySize)
                                for i in 0 .. n' - 1 do
                                    let row = start + i
                                    Array.Clear e
                                    if (i + 1) * EntrySize <= got then Array.blit bytes (i * EntrySize) e 0 EntrySize
                                    let lsn = (table.State row).Lsn
                                    let intactEntry = BinaryPrimitives.ReadUInt32LittleEndian(ReadOnlySpan(e, 16, 4)) = Crc32.HashToUInt32(ReadOnlySpan(e, 0, 16))
                                    let first = BinaryPrimitives.ReadInt32LittleEndian(ReadOnlySpan(e, 8, 4))
                                    let n = BinaryPrimitives.ReadInt32LittleEndian(ReadOnlySpan(e, 12, 4))
                                    let ok =
                                        intactEntry && BinaryPrimitives.ReadUInt64LittleEndian(ReadOnlySpan e) = lsn && lsn <> 0UL && lsn <= mind.DurableLsn
                                        && first >= 0 && n >= 0 && int64 first + int64 n <= int64 kept
                                        && (let mutable mine = true
                                            for q in first .. first + n - 1 do if owners.[q] <> row then mine <- false
                                            mine)
                                        && (row < vouchedPrefix
                                            || n = 0
                                            || (rowOf first = row && (let struct (_, _, part, parts) = EmbeddingView.SpanOf(ReadOnlySpan record) in part = 0 && parts = n)))
                                    if ok then
                                        entries.Add(struct (row, first, n))
                                        last <- row
                                    else
                                        if prefix < 0 then prefix <- row
                                        if e |> Array.exists ((<>) 0uy) then
                                            Array.Clear e
                                            RandomAccess.Write(episodeFile, ReadOnlySpan e, int64 HeaderSize + int64 row * int64 EntrySize)
                                start <- start + n'
                        let prefix = if prefix < 0 then last + 1 else prefix
                        // Everything past what is kept is cut.
                        RandomAccess.SetLength(passageFile, int64 HeaderSize + int64 kept * int64 recordSize)
                        RandomAccess.SetLength(signatureFile, int64 HeaderSize + int64 kept * int64 signatureSize)
                        RandomAccess.SetLength(episodeFile, int64 HeaderSize + int64 (last + 1) * int64 EntrySize)
                        if rebuild then
                            RandomAccess.FlushToDisk signatureFile
                            RandomAccess.Write(signatureFile, ReadOnlySpan(EmbeddingView.Header(SignatureMagic, format, dim, budget, 0)), 0L)
                        // The headers say what is now on the device.
                        if int64 kept <> claimedCount || prefix <> claimedPrefix then
                            EmbeddingView.WriteHeaders(passageFile, signatureFile, episodeFile, format, dim, budget, kept, prefix)
                        ValueSome(struct (kept, prefix, entries.ToArray(), owners))
                    | _ -> ValueNone
                let struct (kept, prefix, entries, owners) =
                    match state with
                    | ValueSome s -> s
                    | ValueNone ->
                        // A cache: what cannot be used is begun again, empty, its headers written once
                        // the empty files are on the device.
                        for h in handles do RandomAccess.SetLength(h, 0L)
                        for h in handles do RandomAccess.FlushToDisk h
                        RandomAccess.Write(signatureFile, ReadOnlySpan(EmbeddingView.Header(SignatureMagic, format, dim, budget, 0)), 0L)
                        EmbeddingView.WriteHeaders(passageFile, signatureFile, episodeFile, format, dim, budget, 0, 0)
                        struct (0, 0, Array.empty, Array.empty)
                let view = new EmbeddingView(directory, key, mind, embedder, format, dim, budget, passageFile, signatureFile, episodeFile, kept, prefix, entries, owners)
                struct (box view, view.Close)
            with _ ->
                for h in handles do h.Dispose()
                reraise ()) :?> EmbeddingView

    /// Checkpoints and closes the files; only the mind that owns the view calls it, when it closes.
    member private this.Close() =
        writer.Run(fun () ->
            if not closed then
                (try this.Checkpoint() with :? IOException -> ())
                closed <- true
                passageFile.Dispose()
                signatureFile.Dispose()
                episodeFile.Dispose())
