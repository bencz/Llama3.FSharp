namespace Llama3.Mind

open System
open System.Buffers.Binary
open System.Collections.Generic
open System.IO
open System.Runtime.InteropServices
open System.Threading
open Microsoft.Win32.SafeHandles
open Llama3
open Llama3.Core
open Llama3.Backend.Cpu

/// The embeddings of a mind's episodes under one embedding model, in
/// <c>views/embeddings-&lt;key&gt;/</c>: a cache rebuilt from the text. An episode is embedded as its
/// passages (Passages.split under the view's token budget), so a long text is reached by every part
/// of it; an episode whose text gives no token has none.
///
/// Files: <c>passages.bin</c>, an append-only log of passage records (the episode's LSN, a CRC-32,
/// the int8 scale, the tie to the episode's payload, the span, the part and the parts, the vector);
/// <c>signatures.bin</c>, per passage its signature (a bit per component, set when the stored
/// component is positive) and its episode's row, part and parts; <c>episodes.bin</c>, per episode
/// row (at its place) the LSN, the first passage and the count, with a CRC-32 (the layout is
/// EmbeddingCodec's, the recovery at opening EmbeddingRecovery's). An episode's passages are
/// appended one after another, then its entry is written, so the turn's message is embedded at once
/// while older episodes are still being caught up.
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
    /// Serializes the writers; a thread that waits for it lends the holder its CPU priority.
    let writer = PriorityLock()
    let recordSize = EmbeddingCodec.recordSize format dim
    let signatureWords = EmbeddingCodec.signatureWords dim
    let signatureSize = EmbeddingCodec.signatureSize dim
    /// The writer's buffers.
    let record = Array.zeroCreate<byte> recordSize
    let signature = Array.zeroCreate<uint64> signatureWords
    let signatureBytes = Array.zeroCreate<byte> signatureSize
    let components = Array.zeroCreate<float32> dim
    let entry = Array.zeroCreate<byte> EmbeddingCodec.EntrySize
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
    let index = SignatureIndex(signatureWords, EmbeddingCodec.kernels)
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
        let size = signatureSize
        let batch = 4096
        let bytes = Array.zeroCreate<byte> (batch * size)
        let words = Array.zeroCreate<uint64> signatureWords
        let mutable first = 0
        while first < count0 do
            let n = min batch (count0 - first)
            let got = RandomAccess.Read(signatureFile, Span(bytes, 0, n * size), EmbeddingCodec.offset first size)
            if got < n * size then raise (InvalidDataException "The signature file is shorter than the passages")
            for i in 0 .. n - 1 do
                let p = first + i
                owners.Set(p, owners0.[p])
                if owners0.[p] >= 0 then
                    let at = i * size
                    for w in 0 .. words.Length - 1 do words.[w] <- BinaryPrimitives.ReadUInt64LittleEndian(ReadOnlySpan(bytes, at + 8 * w, 8))
                    index.Set(p, ReadOnlySpan words)
            first <- first + n

    /// The embedding implementation: raised when the engine can embed a text differently.
    static member ImplementationVersion = 2

    /// The view's files.
    static member FileNames = [| "passages.bin"; "signatures.bin"; "episodes.bin" |]

    /// The token budget of a passage when none is given (at most the embedder's capacity).
    static member DefaultPassageTokens = 256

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

    /// Writes the counts into the headers when they moved. Writer held.
    member private _.Checkpoint() =
        if count <> checkpointedCount || prefix <> checkpointedPrefix then
            EmbeddingCodec.writeHeaders passageFile signatureFile episodeFile format dim budget count prefix
            checkpointedCount <- count
            checkpointedPrefix <- prefix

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
        EmbeddingCodec.encode format { Row = row; Lsn = lsn; Start = start; End = finish; Part = part; Parts = parts } tie vector record signature components
        EmbeddingCodec.signatureRecord (ReadOnlySpan signature) row part parts signatureBytes
        RandomAccess.Write(signatureFile, ReadOnlySpan signatureBytes, EmbeddingCodec.offset p signatureSize)
        RandomAccess.Write(passageFile, ReadOnlySpan record, EmbeddingCodec.offset p recordSize)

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
                let tie = EmbeddingCodec.tieOf mind lsn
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
        EmbeddingCodec.entry lsn first n entry
        RandomAccess.Write(episodeFile, ReadOnlySpan entry, EmbeddingCodec.offset row EmbeddingCodec.EntrySize)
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
        let got = RandomAccess.Read(passageFile, Span(buffer, 0, recordSize), EmbeddingCodec.offset p recordSize)
        got = recordSize && (let struct (ok, stored, _) = EmbeddingCodec.check (ReadOnlySpan(buffer, 0, recordSize)) in ok && stored = lsn)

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
                        let got = RandomAccess.Read(signatureFile, Span signatureBytes, EmbeddingCodec.offset p signatureSize)
                        let struct (_, part, parts) =
                            if got = signatureSize then EmbeddingCodec.signatureFields (ReadOnlySpan signatureBytes) signatureWords
                            else struct (-1, -1, -1)
                        match this.SpansOf lsn with
                        | ValueSome(struct (text, spans)) when spans.Length = parts && part >= 0 && part < parts ->
                            let struct (a, b) = spans.[part]
                            this.WritePassage(p, row, lsn, EmbeddingCodec.tieOf mind lsn, text, part, parts, a, b)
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
                let struct (start, finish, part, parts) = EmbeddingCodec.spanOf bytes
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
                EmbeddingCodec.decode format dim (ReadOnlySpan(stored, 0, recordSize)) (Span vector)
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
                    ValueSome(EmbeddingCodec.kernels.DotInt8(ReadOnlySpan query, MemoryMarshal.Cast<byte, sbyte>(bytes.Slice(40, dim)), BinaryPrimitives.ReadSingleLittleEndian(bytes.Slice 12)))
                else ValueSome(EmbeddingCodec.kernels.DotHalves(ReadOnlySpan query, bytes.Slice(40, 2 * dim)))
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
                    EmbeddingCodec.decode format dim (ReadOnlySpan(stored, 0, recordSize)) (Span into)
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
            EmbeddingCodec.kernels.PositiveBits(ReadOnlySpan query, Span bits)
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
            let got = RandomAccess.Read(signatureFile, Span bytes, EmbeddingCodec.offset (first + i) signatureSize)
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
                let r = EmbeddingRecovery.recover mind format dim budget passageFile signatureFile episodeFile
                let view = new EmbeddingView(directory, key, mind, embedder, format, dim, budget, passageFile, signatureFile, episodeFile, r.Passages, r.Prefix, r.Entries, r.Owners)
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
