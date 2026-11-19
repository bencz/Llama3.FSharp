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
/// again from the text first. Every member is serialized on the view's lock; the embedding model
/// serializes embeddings across views.
[<Sealed>]
type EmbeddingView private (directory: string, key: Fingerprint, mind: Mind, embedder: IEmbedder, format: EmbeddingFormat, dim: int,
                            vectors: SafeFileHandle, signatures: SafeFileHandle, prefix0: int, ahead0: HashSet<int>) =
    static let HeaderSize = 64
    static let VectorMagic = BinaryPrimitives.ReadUInt64LittleEndian("LLEMBVW1"B)
    static let SignatureMagic = BinaryPrimitives.ReadUInt64LittleEndian("LLEMBSG1"B)
    let gate = obj ()
    let recordSize = EmbeddingView.RecordSize(format, dim)
    let signatureWords = ((dim + 63) >>> 6)
    let signatureSize = 8 * signatureWords
    let record = Array.zeroCreate<byte> recordSize
    let signature = Array.zeroCreate<uint64> signatureWords
    let signatureBytes = Array.zeroCreate<byte> signatureSize
    let components = Array.zeroCreate<float32> dim
    /// Rows [0, prefix) are filled; ahead holds the filled rows at or past it.
    let mutable prefix = prefix0
    let ahead = ahead0
    /// The prefix the header says (forced to the device with the rows below it).
    let mutable checkpointed = prefix0
    let mutable closed = false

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
    member _.Prefix = lock gate (fun () -> prefix)

    /// Whether row <paramref name="row"/> of the episode table has its embedding.
    member _.Covers(row: int) = lock gate (fun () -> row < prefix || ahead.Contains row)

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

    /// Forces both files to the device, then writes the prefix into the header. Gate held.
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
    /// signature. Gate held.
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
        if row = prefix then
            prefix <- prefix + 1
            while ahead.Remove prefix do prefix <- prefix + 1
        elif row > prefix then ahead.Add row |> ignore

    /// Embeds the committed episode <paramref name="lsn"/> now, unless it is already: the turn's
    /// message. Returns whether it embedded it. Nothing is forced to the device (the next
    /// checkpoint does it).
    member this.EmbedEpisode(lsn: uint64) : bool =
        lock gate (fun () ->
            if closed then raise (ObjectDisposedException "EmbeddingView")
            let row = mind.Table.RowOf lsn
            if row < 0 then raise (ArgumentException($"LSN %d{lsn} is no episode of the mind", nameof lsn))
            if row < prefix || ahead.Contains row then false
            else
                let started = Diagnostics.Stopwatch.GetTimestamp()
                this.Write(row, lsn)
                mind.Event(EventKind.Embedded, lsn, Diagnostics.Stopwatch.GetElapsedTime started, 1L, int64 prefix, 0L)
                true)

    /// Embeds the committed episodes not embedded yet, oldest first, taking the lock one episode at
    /// a time (a turn's EmbedEpisode waits for one episode at most) and stopping between two once
    /// <paramref name="cancellation"/> is set or the mind closes; checkpoints every 64 rows and at
    /// the end. Returns how many it embedded. Work for the background, not for a turn.
    member this.CatchUp(?cancellation: CancellationToken) : int =
        let cancellation = defaultArg cancellation CancellationToken.None
        let started = Diagnostics.Stopwatch.GetTimestamp()
        let mutable embedded = 0
        let durable = mind.DurableLsn
        let table = mind.Table
        let mutable row = lock gate (fun () -> prefix)
        let mutable going = true
        while going do
            lock gate (fun () ->
                if closed || cancellation.IsCancellationRequested || row >= table.Count then going <- false
                else
                    let lsn = (table.State row).Lsn
                    if lsn > durable then going <- false
                    elif row >= prefix && not (ahead.Contains row) then
                        try
                            this.Write(row, lsn)
                            embedded <- embedded + 1
                            if embedded % 64 = 0 then this.Checkpoint()
                        with :? IOException ->
                            // A file error stops the catch-up; the next one tries again.
                            mind.Event(EventKind.EmbeddingFailed, lsn, TimeSpan.Zero, int64 row, 0L, 0L)
                            reraise ())
            row <- row + 1
        lock gate (fun () ->
            if not closed && embedded > 0 then
                this.Checkpoint()
                mind.Event(EventKind.Embedded, 0UL, Diagnostics.Stopwatch.GetElapsedTime started, int64 embedded, int64 prefix, 0L))
        embedded

    /// Reads row <paramref name="row"/>'s record into the record buffer, embedding it again first
    /// when it does not read back intact for the row's episode. Gate held; the row is covered.
    member private this.Load(row: int) =
        let lsn = (mind.Table.State row).Lsn
        let got = RandomAccess.Read(vectors, Span record, int64 HeaderSize + int64 row * int64 recordSize)
        let struct (intact, stored, _) = if got = recordSize then EmbeddingView.Check(ReadOnlySpan record) else struct (false, 0UL, 0UL)
        if not intact || stored <> lsn then this.Write(row, lsn)

    /// The stored vector of row <paramref name="row"/> (dequantized), or ValueNone when the row is
    /// not embedded.
    member this.Vector(row: int) : float32[] voption =
        lock gate (fun () ->
            if closed then raise (ObjectDisposedException "EmbeddingView")
            if not (row < prefix || ahead.Contains row) then ValueNone
            else
                this.Load row
                let vector = Array.zeroCreate<float32> dim
                EmbeddingView.Decode(format, dim, ReadOnlySpan record, Span vector)
                ValueSome vector)

    /// The dot product of <paramref name="query"/> (unit length) with row <paramref name="row"/>'s
    /// stored vector, computed on the record without decoding it; ValueNone when the row is not
    /// embedded.
    member this.Similarity(query: float32[], row: int) : float voption =
        if query.Length <> dim then raise (ArgumentException($"A query of %d{dim} components", nameof query))
        lock gate (fun () ->
            if closed then raise (ObjectDisposedException "EmbeddingView")
            if not (row < prefix || ahead.Contains row) then ValueNone
            else
                this.Load row
                let bytes = ReadOnlySpan record
                if format = EmbeddingFormat.Int8 then
                    ValueSome(EmbeddingView.Kernels.DotInt8(ReadOnlySpan query, MemoryMarshal.Cast<byte, sbyte>(bytes.Slice(24, dim)), BinaryPrimitives.ReadSingleLittleEndian(bytes.Slice 12)))
                else ValueSome(EmbeddingView.Kernels.DotHalves(ReadOnlySpan query, bytes.Slice(24, 2 * dim))))

    /// The signatures of rows [<paramref name="first"/>, first + count) into
    /// <paramref name="into"/> (SignatureWords per row, row after row), read straight into it; rows
    /// past the file read as zeros. Signatures choose candidates; Vector checks them.
    member _.Signatures(first: int, count: int, into: uint64[]) =
        if count * signatureWords > into.Length then raise (ArgumentException("The destination is too short", nameof into))
        lock gate (fun () ->
            let bytes = MemoryMarshal.AsBytes(Span(into, 0, count * signatureWords))
            let got = RandomAccess.Read(signatures, bytes, int64 HeaderSize + int64 first * int64 signatureSize)
            bytes.Slice(got).Clear()
            if not BitConverter.IsLittleEndian then
                for w in 0 .. count * signatureWords - 1 do into.[w] <- BinaryPrimitives.ReverseEndianness into.[w])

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
        lock gate (fun () ->
            if not closed then
                (try this.Checkpoint() with :? IOException -> ())
                closed <- true
                vectors.Dispose()
                signatures.Dispose())
