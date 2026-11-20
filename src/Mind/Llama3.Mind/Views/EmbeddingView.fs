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

/// A piecewise-linear map from one embedder's cosine to a calibrated score, so one threshold
/// means the same with every embedder: the mean cosine of random pairs of episodes maps to 0,
/// their 90th percentile to 0.5, the mean cosine of a user message and the reply that follows it
/// to 0.75 (when it lies between the 90th percentile and 1; otherwise that anchor is left out),
/// and 1 to 1. Between anchors the map is linear; below the mean the first segment goes on, down
/// to -1; it is 1 at and above 1. The calibrated values of the anchors are part of the
/// definition, the same for every embedder. Invariant (checked by Create): -1 &lt;= Random &lt;
/// RandomP90 &lt; 1 and RandomP90 &lt; Reply &lt; 1, so the map rises everywhere.
[<Sealed>]
type EmbeddingCalibration private (random: float, p90: float, reply: float voption, pairs: int, replies: int) =
    /// Mean cosine of random pairs of episodes.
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

/// An episode a view found near a query: its row and LSN, the similarity of its stored vector to
/// the query, and the Hamming distance of its signature to the query's.
[<Struct>]
type Neighbor = { Row: int; Lsn: uint64; Similarity: float; Distance: int }

/// How an embedding view stores vectors.
type EmbeddingFormat =
    /// One signed byte per component and a scale per vector (maximum magnitude / 127).
    | Int8 = 1
    /// One IEEE half per component.
    | Float16 = 2

/// The embeddings of a mind's episodes under one embedding model, in
/// <c>views/embeddings-&lt;key&gt;/</c>: a cache rebuilt from the text, one fixed-size record per row
/// of the episode table (the row's LSN, a CRC-32, the int8 scale, the tie to the episode, the
/// vector) in <c>vectors.bin</c>, and its signature (a bit per component, set when the stored
/// component is positive) in <c>signatures.bin</c>. A record sits at its row's place, so the turn's
/// message is embedded at once while older rows are still being caught up.
///
/// The header of vectors.bin keeps a prefix: rows below it are all filled, and both files were
/// forced to the device before the header said so (a checkpoint, every 64 rows of a catch-up and
/// when the view closes). Opening reads only the records past it, keeps the intact ones that name
/// the mind's rows (by LSN and by the XxHash64 of the episode's payload, the tie), rewrites their
/// signatures and clears those of the rest; a view whose records name other episodes, or rows the
/// mind does not have, is built again, and a signature file that is not the view's is rebuilt from
/// the records. Every vector read checks its record's CRC and LSN, and a damaged record is embedded
/// again from the text first. Writers (EmbedEpisode, CatchUp, checkpoints, closing) are serialized
/// by a PriorityLock that a waiting thread lends its CPU priority; readers (Covers, Prefix, Vector,
/// Similarity, Nearest, Signatures, Calibrate) take no lock and see a row only once its record and
/// signature are written. The embedding model serializes embeddings across views.
[<Sealed>]
type EmbeddingView private (directory: string, key: Fingerprint, mind: Mind, embedder: IEmbedder, format: EmbeddingFormat, dim: int,
                            vectors: SafeFileHandle, signatures: SafeFileHandle, prefix0: int, ahead0: HashSet<int>) =
    static let HeaderSize = 64
    static let VectorMagic = BinaryPrimitives.ReadUInt64LittleEndian("LLEMBVW1"B)
    static let SignatureMagic = BinaryPrimitives.ReadUInt64LittleEndian("LLEMBSG1"B)
    /// Serializes the writers (embedding, checkpoints, closing); a thread that waits for it (a turn
    /// behind the background catch-up) lends the holder its CPU priority. Readers take no lock.
    let writer = PriorityLock()
    let recordSize = EmbeddingView.RecordSize(format, dim)
    let signatureWords = ((dim + 63) >>> 6)
    let signatureSize = 8 * signatureWords
    /// The writer's buffers.
    let record = Array.zeroCreate<byte> recordSize
    let signature = Array.zeroCreate<uint64> signatureWords
    let signatureBytes = Array.zeroCreate<byte> signatureSize
    let components = Array.zeroCreate<float32> dim
    /// Rows [0, prefix) are filled (written by the writer with release, read with acquire); ahead
    /// holds the filled rows at or past it (the writer's only).
    let mutable prefix = prefix0
    let ahead = ahead0
    /// Every filled row, for readers on any thread.
    let covered =
        let bits = RowBits()
        for row in 0 .. prefix0 - 1 do bits.Set row |> ignore
        for row in ahead0 do bits.Set row |> ignore
        bits
    /// The prefix the header says (forced to the device with the rows below it).
    let mutable checkpointed = prefix0
    let mutable closed = false
    /// Reads of a covered row whose record did not read back intact (damage, or a row seen covered
    /// before its record was written).
    let mutable damagedReads = 0
    /// The filled rows' signatures in RAM (the file is their durable copy), without the rows stored
    /// as zero vectors (they never match): a signature of zero words is checked against its record.
    let index =
        let index = SignatureIndex(signatureWords, SimdKernels.Best())
        let batch = 4096
        let words = Array.zeroCreate<uint64> (batch * signatureWords)
        let load (first: int) (count: int) =
            let bytes = MemoryMarshal.AsBytes(Span(words, 0, count * signatureWords))
            let got = RandomAccess.Read(signatures, bytes, int64 HeaderSize + int64 first * int64 signatureSize)
            bytes.Slice(got).Clear()
            if not BitConverter.IsLittleEndian then
                for w in 0 .. count * signatureWords - 1 do words.[w] <- BinaryPrimitives.ReverseEndianness words.[w]
            for r in 0 .. count - 1 do
                let row = first + r
                let signature = ReadOnlySpan(words, r * signatureWords, signatureWords)
                if signature.IndexOfAnyExcept 0UL >= 0 then index.Set(row, signature)
                else
                    // No positive component: a zero vector, or one whose components are all
                    // negative or zero (it still matches).
                    let stored = Array.zeroCreate<byte> recordSize
                    let got = RandomAccess.Read(vectors, Span stored, int64 HeaderSize + int64 row * int64 recordSize)
                    let zero =
                        got = recordSize
                        && (if format = EmbeddingFormat.Int8 then BinaryPrimitives.ReadSingleLittleEndian(ReadOnlySpan(stored, 12, 4)) = 0.0f
                            else Seq.forall (fun i -> BinaryPrimitives.ReadUInt16LittleEndian(ReadOnlySpan(stored, 24 + 2 * i, 2)) &&& 0x7FFFus = 0us) (seq { 0 .. dim - 1 }))
                    if not zero then index.Set(row, signature)
        let mutable first = 0
        while first < prefix0 do
            let count = min batch (prefix0 - first)
            load first count
            first <- first + count
        for row in ahead0 do load row 1
        index

    /// The span kernels of the widest instruction-set family this CPU runs (Llama3.Simd).
    static member internal Kernels = SimdKernels.Best()

    /// The embedding implementation: raised when the engine can embed a text differently.
    static member ImplementationVersion = 1

    static member FileNames = struct ("vectors.bin", "signatures.bin")

    /// Bytes of a record: LSN (8), CRC-32 (4), int8 scale (4), the tie (8), the components.
    static member internal RecordSize(format: EmbeddingFormat, dim: int) = 24 + dim * (if format = EmbeddingFormat.Int8 then 1 else 2)

    /// The tie of an episode: XxHash64 of its record's payload in the mind's journal.
    static member internal TieOf(mind: Mind, lsn: uint64) =
        let struct (_, payload) = mind.Record lsn
        XxHash64.HashToUInt64(ReadOnlySpan payload)

    /// The view key: the embedding model's content fingerprint, the format and the implementation.
    static member KeyOf(fingerprint: Fingerprint, format: EmbeddingFormat, dim: int) =
        let bytes = Array.zeroCreate<byte> 12
        BinaryPrimitives.WriteInt32LittleEndian(Span(bytes, 0, 4), int format)
        BinaryPrimitives.WriteInt32LittleEndian(Span(bytes, 4, 4), dim)
        BinaryPrimitives.WriteInt32LittleEndian(Span(bytes, 8, 4), EmbeddingView.ImplementationVersion)
        Fingerprint.combine "llama3.view.embeddings.v1" [ fingerprint; Fingerprint.ofBytes "llama3.view.embeddings.format.v1" (ReadOnlySpan bytes) ]

    member _.Directory = directory
    member _.Key = key
    member _.Mind = mind
    member _.Embedder = embedder
    member _.Format = format
    member _.Dimensions = dim
    /// Words (u64) of one signature.
    member _.SignatureWords = signatureWords
    /// Rows [0, Prefix) are all embedded.
    member _.Prefix = Volatile.Read(&prefix)

    /// Whether row <paramref name="row"/> of the episode table has its embedding.
    member _.Covers(row: int) = covered.Get row

    /// A buffer of at least <paramref name="size"/> bytes for this thread's record reads.
    [<ThreadStatic; DefaultValue>]
    static val mutable private readBuffer: byte[]

    static member private ReadBuffer(size: int) =
        if isNull EmbeddingView.readBuffer || EmbeddingView.readBuffer.Length < size then EmbeddingView.readBuffer <- Array.zeroCreate size
        EmbeddingView.readBuffer

    static member internal Header(format: EmbeddingFormat, dim: int, prefix: int) =
        let h = Array.zeroCreate<byte> HeaderSize
        BinaryPrimitives.WriteUInt64LittleEndian(Span h, VectorMagic)
        BinaryPrimitives.WriteUInt32LittleEndian(Span(h, 8, 4), 1u)
        BinaryPrimitives.WriteUInt32LittleEndian(Span(h, 12, 4), uint32 format)
        BinaryPrimitives.WriteUInt32LittleEndian(Span(h, 16, 4), uint32 dim)
        BinaryPrimitives.WriteUInt32LittleEndian(Span(h, 20, 4), uint32 (EmbeddingView.RecordSize(format, dim)))
        BinaryPrimitives.WriteInt64LittleEndian(Span(h, 24, 8), int64 prefix)
        BinaryPrimitives.WriteUInt32LittleEndian(Span(h, 60, 4), Crc32.HashToUInt32(ReadOnlySpan(h, 0, 60)))
        h

    static member internal SignatureHeader(dim: int) =
        let h = Array.zeroCreate<byte> HeaderSize
        BinaryPrimitives.WriteUInt64LittleEndian(Span h, SignatureMagic)
        BinaryPrimitives.WriteUInt32LittleEndian(Span(h, 8, 4), 1u)
        BinaryPrimitives.WriteUInt32LittleEndian(Span(h, 12, 4), uint32 dim)
        BinaryPrimitives.WriteUInt32LittleEndian(Span(h, 60, 4), Crc32.HashToUInt32(ReadOnlySpan(h, 0, 60)))
        h

    /// Forces both files to the device, then writes the prefix into the header. Writer held.
    member private _.Checkpoint() =
        if prefix <> checkpointed then
            RandomAccess.FlushToDisk signatures
            RandomAccess.FlushToDisk vectors
            RandomAccess.Write(vectors, ReadOnlySpan(EmbeddingView.Header(format, dim, prefix)), 0L)
            checkpointed <- prefix

    /// The record bytes of <paramref name="vector"/> for <paramref name="lsn"/>, and its signature.
    static member internal Encode(format: EmbeddingFormat, lsn: uint64, tie: uint64, vector: float32[], into: byte[], signature: uint64[], scratch: float32[]) =
        let dim = vector.Length
        Array.Clear(into)
        BinaryPrimitives.WriteUInt64LittleEndian(Span(into, 0, 8), lsn)
        BinaryPrimitives.WriteUInt64LittleEndian(Span(into, 16, 8), tie)
        match format with
        | EmbeddingFormat.Int8 ->
            let mutable maxAbs = 0.0f
            for v in vector do maxAbs <- max maxAbs (abs v)
            let scale = maxAbs / 127.0f
            BinaryPrimitives.WriteSingleLittleEndian(Span(into, 12, 4), scale)
            for i in 0 .. dim - 1 do
                let q = if scale > 0.0f then int (MathF.Round(vector.[i] / scale)) |> max -127 |> min 127 else 0
                into.[24 + i] <- byte (sbyte q)
        | _ ->
            for i in 0 .. dim - 1 do
                BinaryPrimitives.WriteHalfLittleEndian(Span(into, 24 + 2 * i, 2), Half.op_Explicit vector.[i])
        // The signature is the sign of the stored components, as SignatureOf reads it back.
        EmbeddingView.Decode(format, dim, ReadOnlySpan into, Span(scratch, 0, dim))
        EmbeddingView.Kernels.PositiveBits(ReadOnlySpan(scratch, 0, dim), Span signature)
        let crc = Crc32()
        crc.Append(ReadOnlySpan(into, 0, 8))
        crc.Append(ReadOnlySpan(into, 12, into.Length - 12))
        BinaryPrimitives.WriteUInt32LittleEndian(Span(into, 8, 4), crc.GetCurrentHashAsUInt32())

    /// Whether <paramref name="bytes"/> is an intact record, its LSN and its tie.
    static member internal Check(bytes: ReadOnlySpan<byte>) =
        let lsn = BinaryPrimitives.ReadUInt64LittleEndian bytes
        let crc = Crc32()
        crc.Append(bytes.Slice(0, 8))
        crc.Append(bytes.Slice 12)
        struct (lsn <> 0UL && crc.GetCurrentHashAsUInt32() = BinaryPrimitives.ReadUInt32LittleEndian(bytes.Slice 8),
                lsn,
                BinaryPrimitives.ReadUInt64LittleEndian(bytes.Slice 16))

    /// The components a record holds, as stored, into <paramref name="destination"/> (Decode.int8
    /// or Decode.halves).
    static member internal Decode(format: EmbeddingFormat, dim: int, bytes: ReadOnlySpan<byte>, destination: Span<float32>) =
        if format = EmbeddingFormat.Int8 then
            EmbeddingView.Kernels.DecodeInt8(MemoryMarshal.Cast<byte, sbyte>(bytes.Slice(24, dim)), BinaryPrimitives.ReadSingleLittleEndian(bytes.Slice 12), destination)
        else EmbeddingView.Kernels.DecodeHalves(bytes.Slice(24, 2 * dim), destination)

    /// The signature of a record's stored components into <paramref name="into"/> (little-endian
    /// words as bytes); <paramref name="scratch"/> and <paramref name="words"/> hold dim values and
    /// ((dim + 63) >>> 6) words.
    static member internal SignatureOf(format: EmbeddingFormat, dim: int, bytes: ReadOnlySpan<byte>, into: Span<byte>, scratch: float32[], words: uint64[]) =
        EmbeddingView.Decode(format, dim, bytes, Span(scratch, 0, dim))
        EmbeddingView.Kernels.PositiveBits(ReadOnlySpan(scratch, 0, dim), Span words)
        for w in 0 .. words.Length - 1 do BinaryPrimitives.WriteUInt64LittleEndian(into.Slice(8 * w, 8), words.[w])

    /// Embeds row <paramref name="row"/> (episode <paramref name="lsn"/>) and writes its record and
    /// signature. Writer held.
    member private _.Write(row: int, lsn: uint64) =
        let struct (kind, payload) = mind.Record lsn
        // An episode whose text cannot be read (damage found after opening) or that gives no
        // token to embed is stored as a zero vector: it never matches, and it is not retried.
        let vector =
            let zero () =
                mind.Event(EventKind.EmbeddingFailed, lsn, TimeSpan.Zero, int64 row, 1L, 0L)
                Array.zeroCreate<float32> dim
            match (try ValueSome((mind.DecodeEpisode(lsn, kind, ReadOnlySpan payload)).Text) with :? InvalidDataException -> ValueNone) with
            | ValueSome text when (embedder.EmbeddingTokens text).Length > 0 -> embedder.Embed(text, true)
            | _ -> zero ()
        EmbeddingView.Encode(format, lsn, XxHash64.HashToUInt64(ReadOnlySpan payload), vector, record, signature, components)
        for w in 0 .. signatureWords - 1 do BinaryPrimitives.WriteUInt64LittleEndian(Span(signatureBytes, 8 * w, 8), signature.[w])
        RandomAccess.Write(signatures, ReadOnlySpan signatureBytes, int64 HeaderSize + int64 row * int64 signatureSize)
        RandomAccess.Write(vectors, ReadOnlySpan record, int64 HeaderSize + int64 row * int64 recordSize)
        // The record is in place: readers may take the row, then find it by its signature (zero as
        // stored, the decoded components Encode left, is never found, as opening judges it).
        covered.Set row |> ignore
        if Array.forall (fun (x: float32) -> x = 0.0f) components then index.Clear row else index.Set(row, ReadOnlySpan signature)
        if row = prefix then
            let mutable next = prefix + 1
            while ahead.Remove next do next <- next + 1
            Volatile.Write(&prefix, next)
        elif row > prefix then ahead.Add row |> ignore

    /// Embeds the committed episode <paramref name="lsn"/> now, unless it is already: the turn's
    /// message. Returns whether it embedded it. Nothing is forced to the device (the next
    /// checkpoint does it).
    member this.EmbedEpisode(lsn: uint64) : bool =
        let row = mind.Table.RowOf lsn
        if row < 0 then raise (ArgumentException($"LSN %d{lsn} is no episode of the mind", nameof lsn))
        writer.Run(fun () ->
            if closed then raise (ObjectDisposedException "EmbeddingView")
            if covered.Get row then false
            else
                let started = Diagnostics.Stopwatch.GetTimestamp()
                this.Write(row, lsn)
                mind.Event(EventKind.Embedded, lsn, Diagnostics.Stopwatch.GetElapsedTime started, 1L, int64 prefix, 0L)
                true)

    /// Embeds the committed episodes not embedded yet, oldest first, taking the writer lock one
    /// episode at a time (a turn's EmbedEpisode waits for one episode at most, lending the holder its
    /// priority) and stopping between two once
    /// <paramref name="cancellation"/> is set or the mind closes; checkpoints every 64 rows and at
    /// the end. Returns how many it embedded. Work for the background, not for a turn.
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
                            mind.Event(EventKind.EmbeddingFailed, lsn, TimeSpan.Zero, int64 row, 0L, 0L)
                            reraise ()
                    else true)
            row <- row + 1
        writer.Run(fun () ->
            if not closed && embedded > 0 then
                this.Checkpoint()
                mind.Event(EventKind.Embedded, 0UL, Diagnostics.Stopwatch.GetElapsedTime started, int64 embedded, int64 prefix, 0L))
        embedded

    /// Reads row <paramref name="row"/>'s record into this thread's buffer and returns it, embedding
    /// the row again first (under the writer lock) when it does not read back intact for the row's
    /// episode. The row is covered; no lock is held while it reads.
    member private this.Read(row: int) : byte[] =
        let buffer = EmbeddingView.ReadBuffer recordSize
        let lsn = (mind.Table.State row).Lsn
        if not (this.ReadsIntact(buffer, row, lsn)) then
            Interlocked.Increment(&damagedReads) |> ignore
            writer.Run(fun () ->
                if closed then raise (ObjectDisposedException "EmbeddingView")
                // Another thread may have written it meanwhile; else it is written again here.
                if not (this.ReadsIntact(buffer, row, lsn)) then
                    this.Write(row, lsn)
                    if not (this.ReadsIntact(buffer, row, lsn)) then
                        raise (IOException $"Row %d{row} of the embedding view does not read back after it was written"))
        buffer

    /// Whether row <paramref name="row"/>'s record reads into <paramref name="buffer"/> intact for
    /// episode <paramref name="lsn"/>.
    member private _.ReadsIntact(buffer: byte[], row: int, lsn: uint64) =
        let got = RandomAccess.Read(vectors, Span(buffer, 0, recordSize), int64 HeaderSize + int64 row * int64 recordSize)
        got = recordSize && (let struct (ok, stored, _) = EmbeddingView.Check(ReadOnlySpan(buffer, 0, recordSize)) in ok && stored = lsn)

    /// Reads of a covered row that found its record damaged (each then had it written again, or
    /// found another writer had).
    member internal _.DamagedReads = Volatile.Read(&damagedReads)

    /// The stored vector of row <paramref name="row"/> (dequantized), or ValueNone when the row is
    /// not embedded.
    member this.Vector(row: int) : float32[] voption =
        if closed then raise (ObjectDisposedException "EmbeddingView")
        if not (covered.Get row) then ValueNone
        else
            let stored = this.Read row
            let vector = Array.zeroCreate<float32> dim
            EmbeddingView.Decode(format, dim, ReadOnlySpan(stored, 0, recordSize), Span vector)
            ValueSome vector

    /// The calibration of this view's embedder on its own episodes (EmbeddingCalibration): up to
    /// <paramref name="samples"/> random pairs of embedded rows (SplitMix64 from a fixed seed, so
    /// the same rows give the same result) and as many user message - reply pairs (consecutive
    /// rows of the table, a user's then an assistant's; a fixed reservoir sample when there are
    /// more). Every episode counts, superseded and suppressed ones too (it measures the embedder,
    /// not what enters the cortex); rows stored as zero vectors are left out. ValueNone with fewer
    /// than 16 embedded rows or random pairs, or when the 90th percentile is not above the mean
    /// (or not below 1). Work for the background: memory is O(samples), and it reads without a
    /// lock (the writer lock is taken once, to see the rows ahead of the prefix).
    member this.Calibrate(?samples: int) : EmbeddingCalibration voption =
        let samples = defaultArg samples 2048
        if samples < 16 then invalidArg (nameof samples) "At least 16 samples"
        // The rows embedded now: [0, prefix) and the sorted rows ahead of it.
        let struct (embedded, aheadRows) =
            writer.Run(fun () ->
                if closed then raise (ObjectDisposedException "EmbeddingView")
                let rows = Array.ofSeq ahead
                Array.sortInPlace rows
                struct (prefix, rows))
        let count = embedded + aheadRows.Length
        let rowAt (k: int) = if k < embedded then k else aheadRows.[k - embedded]
        let isEmbedded (r: int) = r < embedded || Array.BinarySearch(aheadRows, r) >= 0
        if count < 16 then ValueNone
        else
            let a = Array.zeroCreate<float32> dim
            let b = Array.zeroCreate<float32> dim
            let norm (v: float32[]) =
                let mutable s = 0.0
                for x in v do s <- s + float x * float x
                sqrt s
            let cosine (i: int) (j: int) =
                if closed then raise (ObjectDisposedException "EmbeddingView")
                EmbeddingView.Decode(format, dim, ReadOnlySpan(this.Read i, 0, recordSize), Span a)
                EmbeddingView.Decode(format, dim, ReadOnlySpan(this.Read j, 0, recordSize), Span b)
                let na = norm a
                let nb = norm b
                if na = 0.0 || nb = 0.0 then nan
                else
                    let mutable d = 0.0
                    for k in 0 .. dim - 1 do d <- d + float a.[k] * float b.[k]
                    d / (na * nb)
            // SplitMix64 from a fixed seed: the same rows give the same pairs.
            let mutable state = 0x9E3779B97F4A7C15UL
            let next (bound: int) =
                state <- state + 0x9E3779B97F4A7C15UL
                let mutable z = state
                z <- (z ^^^ (z >>> 30)) * 0xBF58476D1CE4E5B9UL
                z <- (z ^^^ (z >>> 27)) * 0x94D049BB133111EBUL
                int ((z ^^^ (z >>> 31)) % uint64 bound)
            let random = ResizeArray<float>()
            let mutable attempts = 0
            while random.Count < samples && attempts < 4 * samples do
                attempts <- attempts + 1
                let i = rowAt (next count)
                let j = rowAt (next count)
                if i <> j then
                    let c = cosine i j
                    if not (Double.IsNaN c) then random.Add c
            // Message-reply pairs by reservoir sampling over the table, O(samples) memory.
            let chosen = ResizeArray<struct (int * int)>()
            let mutable seen = 0
            let table = mind.Table
            let last = if aheadRows.Length = 0 then embedded - 1 else max (embedded - 1) aheadRows.[aheadRows.Length - 1]
            for u in 0 .. last - 1 do
                let r = u + 1
                if isEmbedded u && isEmbedded r
                   && not ((table.State u).Flags.HasFlag EpisodeFlags.Assistant)
                   && (table.State r).Flags.HasFlag EpisodeFlags.Assistant then
                    seen <- seen + 1
                    if chosen.Count < samples then chosen.Add(struct (u, r))
                    else
                        let slot = next seen
                        if slot < samples then chosen.[slot] <- struct (u, r)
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

    /// The dot product of <paramref name="query"/> (unit length) with row <paramref name="row"/>'s
    /// stored vector, computed on the record without decoding it; ValueNone when the row is not
    /// embedded.
    member this.Similarity(query: float32[], row: int) : float voption =
        if query.Length <> dim then raise (ArgumentException($"A query of %d{dim} components", nameof query))
        if closed then raise (ObjectDisposedException "EmbeddingView")
        if not (covered.Get row) then ValueNone
        else
            let bytes = ReadOnlySpan(this.Read row, 0, recordSize)
            if format = EmbeddingFormat.Int8 then
                ValueSome(EmbeddingView.Kernels.DotInt8(ReadOnlySpan query, MemoryMarshal.Cast<byte, sbyte>(bytes.Slice(24, dim)), BinaryPrimitives.ReadSingleLittleEndian(bytes.Slice 12)))
            else ValueSome(EmbeddingView.Kernels.DotHalves(ReadOnlySpan query, bytes.Slice(24, 2 * dim)))

    /// The <c>q.Count</c> embedded rows nearest to <paramref name="query"/> (unit length) among
    /// those the query's flags and time admit, by the exact similarity of their stored vectors
    /// (highest first; ties: the newer row). Candidates come from the signatures in RAM: the
    /// <paramref name="candidates"/> rows (4 q.Count by default, at least q.Count) at the least
    /// Hamming distance from the query's signature, ties to the newer row (SignatureIndex), whose
    /// stored vectors then decide. A row stored as a zero vector is never a candidate; episodes
    /// never touched are (unlike RecallQuery.Run, which ranks by pheromone). It takes no lock: it
    /// runs beside the writers and other readers. The signatures are searched as a job of the
    /// host's CPU pool, so Nearest is not called from a chunk of another job on that pool
    /// (SignatureIndex.Nearest).
    member this.Nearest(query: float32[], q: RecallQuery, ?candidates: int) : Neighbor[] =
        if query.Length <> dim then raise (ArgumentException($"A query of %d{dim} components", nameof query))
        if q.Count < 0 then raise (ArgumentOutOfRangeException(nameof q, q.Count, "A count is not negative"))
        let candidates = max q.Count (defaultArg candidates (if q.Count > Int32.MaxValue / 4 then Int32.MaxValue else 4 * q.Count))
        if closed then raise (ObjectDisposedException "EmbeddingView")
        let bits = Array.zeroCreate<uint64> signatureWords
        EmbeddingView.Kernels.PositiveBits(ReadOnlySpan query, Span bits)
        let table = mind.Table
        let accept (row: int) =
            row < table.Count
            && (let s = table.State row
                s.Flags &&& q.Exclude = EpisodeFlags.None && s.SaidSeconds >= q.FromSeconds && s.SaidSeconds <= q.UntilSeconds)
        let found =
            index.Nearest(ReadOnlySpan bits, candidates, accept)
            |> Array.choose (fun m ->
                match this.Similarity(query, m.Row) with
                | ValueSome c when not (Double.IsNaN c) -> Some { Row = m.Row; Lsn = (table.State m.Row).Lsn; Similarity = c; Distance = m.Distance }
                | _ -> None)
        Array.sortInPlaceWith (fun (a: Neighbor) (b: Neighbor) -> if a.Similarity <> b.Similarity then compare b.Similarity a.Similarity else compare b.Row a.Row) found
        if found.Length > q.Count then Array.sub found 0 q.Count else found

    /// The signatures of rows [<paramref name="first"/>, first + count) into
    /// <paramref name="into"/> (SignatureWords per row, row after row), read straight into it; rows
    /// past the file read as zeros. Signatures choose candidates; Vector checks them.
    member _.Signatures(first: int, count: int, into: uint64[]) =
        if count * signatureWords > into.Length then raise (ArgumentException("The destination is too short", nameof into))
        // A positional read: no lock.
        let bytes = MemoryMarshal.AsBytes(Span(into, 0, count * signatureWords))
        let got = RandomAccess.Read(signatures, bytes, int64 HeaderSize + int64 first * int64 signatureSize)
        bytes.Slice(got).Clear()
        if not BitConverter.IsLittleEndian then
            for w in 0 .. count * signatureWords - 1 do into.[w] <- BinaryPrimitives.ReverseEndianness into.[w]

    /// The embedding of <paramref name="text"/> by the view's model (a query).
    member _.Embed(text: string) = embedder.Embed(text, true)

    /// Opens the view of <paramref name="embedder"/> (content fingerprint
    /// <paramref name="fingerprint"/>) over <paramref name="mind"/> in <paramref name="format"/>: the
    /// instance the mind holds for that key, or the view on disk when it can be used, or a new empty
    /// one in place of what cannot.
    static member Open(mind: Mind, embedder: IEmbedder, fingerprint: Fingerprint, format: EmbeddingFormat) : EmbeddingView =
        if embedder.Pooling = NoPooling || embedder.Pooling = RankPooling then invalidArg (nameof embedder) "Not an embedding model"
        let dim = embedder.Dimensions
        let key = EmbeddingView.KeyOf(fingerprint, format, dim)
        let directory = Path.Combine(mind.Path, TokenView.ViewsDirectory, $"embeddings-%O{key}")
        mind.View(directory, fun () ->
            Directory.CreateDirectory directory |> ignore
            let struct (vectorsName, signaturesName) = EmbeddingView.FileNames
            let open' (name: string) = File.OpenHandle(Path.Combine(directory, name), FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.Read)
            let vectors = open' vectorsName
            let signatures =
                try open' signaturesName
                with _ ->
                    vectors.Dispose()
                    reraise ()
            try
                let recordSize = EmbeddingView.RecordSize(format, dim)
                let signatureSize = 8 * ((dim + 63) / 64)
                let table = mind.Table
                let expected = EmbeddingView.Header(format, dim, 0)
                let header = Array.zeroCreate<byte> HeaderSize
                let headerOk =
                    RandomAccess.Read(vectors, Span header, 0L) = HeaderSize
                    && BinaryPrimitives.ReadUInt32LittleEndian(ReadOnlySpan(header, 60, 4)) = Crc32.HashToUInt32(ReadOnlySpan(header, 0, 60))
                    && ReadOnlySpan(header, 0, 24).SequenceEqual(ReadOnlySpan(expected, 0, 24))
                let record = Array.zeroCreate<byte> recordSize
                let read (row: int) =
                    let got = RandomAccess.Read(vectors, Span record, int64 HeaderSize + int64 row * int64 recordSize)
                    if got = recordSize then EmbeddingView.Check(ReadOnlySpan record) else struct (false, 0UL, 0UL)
                // A record belongs to the mind when it names the row's committed episode and its payload.
                let belongs (row: int) (lsn: uint64) (tie: uint64) =
                    row < table.Count && (table.State row).Lsn = lsn && lsn <= mind.DurableLsn && EmbeddingView.TieOf(mind, lsn) = tie
                let rows = int ((max 0L (RandomAccess.GetLength vectors - int64 HeaderSize)) / int64 recordSize)
                let ahead = HashSet<int>()
                // The prefix the header claims, its last row checked against the mind; then the
                // records past it: intact ones must name the mind's rows.
                let usable, prefix, claimed =
                    if not headerOk then false, 0, 0
                    else
                        let claimed = BinaryPrimitives.ReadInt64LittleEndian(ReadOnlySpan(header, 24, 8))
                        if claimed < 0L || claimed > int64 table.Count then false, 0, 0
                        else
                            // A file cut short (a torn end) keeps the rows it still holds; a record
                            // the cut damaged is embedded again when it is read.
                            let claimed = int (min claimed (int64 rows))
                            let mutable foreign =
                                claimed > 0 && (let struct (intact, lsn, tie) = read (claimed - 1) in intact && not (belongs (claimed - 1) lsn tie))
                            for row in claimed .. rows - 1 do
                                if not foreign then
                                    let struct (intact, lsn, tie) = read row
                                    if intact then
                                        if belongs row lsn tie then ahead.Add row |> ignore else foreign <- true
                            let mutable p = claimed
                            while ahead.Remove p do p <- p + 1
                            not foreign, p, claimed
                if not usable then
                    // A cache: what cannot be used is begun again, empty.
                    RandomAccess.SetLength(vectors, 0L)
                    RandomAccess.SetLength(signatures, 0L)
                    ahead.Clear()
                let rows = if usable then rows else 0
                // The signature file: rebuilt from the records when it is not the view's or is
                // shorter than the rows it should hold; otherwise rewritten past the header's prefix
                // (cleared where no intact record is).
                let sigHeader = Array.zeroCreate<byte> HeaderSize
                let signatureOk =
                    RandomAccess.Read(signatures, Span sigHeader, 0L) = HeaderSize
                    && ReadOnlySpan(sigHeader).SequenceEqual(ReadOnlySpan(EmbeddingView.SignatureHeader dim))
                    && RandomAccess.GetLength signatures >= int64 HeaderSize + int64 claimed * int64 signatureSize
                let sigBits = Array.zeroCreate<byte> signatureSize
                let sigScratch = Array.zeroCreate<float32> dim
                let sigWords = Array.zeroCreate<uint64> (((dim + 63) >>> 6))
                let from = if signatureOk then claimed else 0
                // Rows the vectors do not hold have no signature.
                RandomAccess.SetLength(signatures, int64 HeaderSize + int64 rows * int64 signatureSize)
                for row in from .. rows - 1 do
                    let struct (intact, _, _) = read row
                    if intact && (row < prefix || ahead.Contains row) then
                        EmbeddingView.SignatureOf(format, dim, ReadOnlySpan record, Span sigBits, sigScratch, sigWords)
                    else Array.Clear sigBits
                    RandomAccess.Write(signatures, ReadOnlySpan sigBits, int64 HeaderSize + int64 row * int64 signatureSize)
                // A rebuilt file is trusted only once its rows are on the device.
                if not signatureOk then
                    RandomAccess.FlushToDisk signatures
                    RandomAccess.Write(signatures, ReadOnlySpan(EmbeddingView.SignatureHeader dim), 0L)
                let prefix = if usable then prefix else 0
                // The header as found (or new): the prefix it vouches for moves at the next checkpoint.
                let checkpointed = if usable then claimed else 0
                if not usable then RandomAccess.Write(vectors, ReadOnlySpan(EmbeddingView.Header(format, dim, 0)), 0L)
                let view = new EmbeddingView(directory, key, mind, embedder, format, dim, vectors, signatures, prefix, ahead)
                view.SetCheckpointed checkpointed
                struct (box view, view.Close)
            with _ ->
                vectors.Dispose()
                signatures.Dispose()
                reraise ()) :?> EmbeddingView

    member private _.SetCheckpointed(value: int) = checkpointed <- value

    /// Checkpoints and closes the files; only the mind that owns the view calls it, when it closes.
    member private this.Close() =
        writer.Run(fun () ->
            if not closed then
                (try this.Checkpoint() with :? IOException -> ())
                closed <- true
                vectors.Dispose()
                signatures.Dispose())
