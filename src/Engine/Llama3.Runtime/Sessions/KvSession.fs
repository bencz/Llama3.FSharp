namespace Llama3.Runtime

open System
open System.Buffers
open System.Buffers.Binary
open System.Collections.Generic
open System.IO
open System.IO.Hashing
open System.Runtime.InteropServices
open System.Threading.Tasks
open Microsoft.Win32.SafeHandles
open Llama3.Backend.Cpu
open Llama3.Core
open Llama3.Kv

/// Why a session file could not be restored (nothing was changed).
type KvSessionError =
    /// Not a session file, or a damaged file header.
    | Damaged of reason: string
    /// A session of another model (content fingerprint), of other engine numerics, of another
    /// geometry or of another version of the file format.
    | Foreign of reason: string
    /// More tokens than a sequence of the engine may hold.
    | TooLong of tokens: int * capacity: int
    /// No session file.
    | Missing of path: string

/// What a restore put back: the tokens of positions 0 .. Tokens - 1 (the file's intact segments, as
/// far as the KV pool could make room for them), and the bytes of the file past its last intact
/// segment (a write a crash tore, or damage), which were left out.
[<Struct>]
type KvRestored = { Tokens: int; Dropped: int64 }

/// What a save did: the tokens the file now holds, and the positions it wrote (the rest it kept).
[<Struct>]
type KvSaved = { Tokens: int; Written: int }

/// One segment of a session log: positions [First, First + Count) at byte Offset (its header), and
/// the chain of the tokens of positions 0 .. First + Count - 1.
[<Struct>]
type internal KvSegment = { First: int; Count: int; Offset: int64; Chain: uint64 }

/// Where a session file is restored to: the engine session it becomes, with the prefix-cache
/// namespace of that session's sequences (GenerationJob), and the urgency that makes room for it.
type KvSessionTarget =
    { Session: string
      Salt: uint64
      /// The shared tokens (GenerationJob.SharedTokens) of a sequence holding the given tokens.
      SharedOf: int[] -> int
      Priority: CpuPriority }

/// The keys and values of an engine session (SequenceEngine: the computed tokens of the sequence
/// parked under it) kept in a file as a log of segments, restored into the session bit for bit, and
/// brought up to date by appending only what changed, so saving after every turn costs the turn,
/// not the conversation. Every device access runs on the engine's thread, between two steps, a
/// group of blocks at a time; the file is read and written on the caller's.
///
/// File: a 64-byte header (magic "LLKVLOG1", version 2, layers at 16, KV heads at 20, head dim at
/// 24, the model's content fingerprint at 32, the engine's numerics at 48
/// (ExecutionEngine.Numerics: keys and values computed another way are never restored), CRC-32 of
/// bytes 0..59 at 60), then segments. A segment is a 64-byte header (magic "LLKVSEG1", its first
/// position at 8, its position count at 12, XxHash64 of its body at 16, its chain at 24, CRC-32 of
/// bytes 0..59 at 60) and a body: its tokens (i32), then for each run (a layer, K or V, a KV head,
/// in that order) the run's float32 rows of its positions, [position][head dim]. Each segment
/// starts where the previous one ends; a segment holds at most <c>segmentBytes</c> (16 MiB by
/// default, at least one position), which bounds what a save rewrites when the tokens change inside
/// the last segment kept. The layout depends neither on the block size, nor on the blocks a
/// sequence holds, nor on the device each layer's cache is on, so a session restores into any plan
/// of the same model and numerics.
///
/// A segment's chain is XxHash64 of its tokens seeded with the previous segment's chain (0 for the
/// first): it stands for every token from position 0, which is what a row's keys and values depend
/// on, so a segment written after an earlier one changed never follows a segment it does not
/// belong after, whatever a crash left on the device.
///
/// Restoring keeps the segments up to the first that is torn, damaged or out of place (a header
/// that fails its CRC, a position that does not follow, a chain that does not follow, a body past
/// the end of the file or failing its hash) and leaves the rest out. Saving reads the tokens the
/// session holds, compares them with the tokens the file holds, keeps the segments inside their
/// common prefix, cuts the file after them and appends segments for the rest, then forces the file
/// to the device: a crash loses at most the save in flight. A save that fails forgets only the
/// segments it appended: the next one cuts the file there again. Not thread-safe; one log per file
/// (the owner's claim on the directory keeps other writers out).
[<Sealed>]
type KvSessionLog(path: string, fingerprint: Fingerprint, ?segmentBytes: int64) =
    let mutable segmentBytes = defaultArg segmentBytes (16L <<< 20)
    do if segmentBytes < 1L then raise (ArgumentOutOfRangeException(nameof segmentBytes, segmentBytes, "At least one byte"))
    /// The intact segments the file holds, and their tokens.
    let segments = List<KvSegment>()
    let tokens = List<int>()
    /// The bytes of the file that hold its header and the intact segments; 0 when nothing of the
    /// file is known to be usable (the next save writes it again from the header).
    let mutable intactEnd = 0L
    /// The engine numerics (ExecutionEngine.Numerics) of the segments this log knows.
    let mutable knownNumerics = 0UL
    let mutable handle: SafeFileHandle = null
    let mutable disposed = false

    static let fileMagic = BinaryPrimitives.ReadUInt64LittleEndian("LLKVLOG1"B)
    static let segmentMagic = BinaryPrimitives.ReadUInt64LittleEndian("LLKVSEG1"B)

    [<Literal>]
    static let HeaderSize = 64

    /// Bytes moved between a device and the host at once: as many blocks as fit (at least one).
    [<Literal>]
    static let GroupBytes = 67108864L

    /// Blocks per group, and the floats of a block with its summaries, for a pool.
    static let grouping (pool: IKvPool) =
        let layout = KvBlockLayout.Of pool
        let blockFloats = layout.BlockFloats
        let summaryFloats = if pool.HasKeySummaries then layout.SummaryFloats else 0L
        let blocks = int (max 1L (GroupBytes / (4L * (blockFloats + summaryFloats))))
        if int64 blocks * (blockFloats + summaryFloats) > int64 Array.MaxLength then
            invalidOp "One KV block is larger than an array can hold"
        struct (blocks, int blockFloats, int summaryFloats)

    /// The geometry every layer shares.
    static let geometry (engine: SequenceEngine) =
        // A file holds keys and values only: a model with recurrent state could not resume from it.
        if engine.Execution.Decoder.StateSlots > 0 then
            raise (NotSupportedException $"%A{engine.Execution.Decoder.Config.Architecture} keeps recurrent state, which session files do not hold")
        let struct (_, pool, _) = engine.Execution.KvLayers.[0]
        struct (engine.Execution.KvLayers.Length, pool.KvHeads, pool.HeadDim, pool.BlockSize)

    /// The pools and, for each, its model layers in pool-layer order.
    static let poolsOf (engine: SequenceEngine) =
        engine.Execution.KvLayers
        |> Array.mapi (fun layer (struct (backend, pool, poolLayer)) -> struct (layer, backend, pool, poolLayer))
        |> Array.groupBy (fun (struct (_, _, pool, _)) -> pool)
        |> Array.map (fun (pool, members) ->
            let struct (_, backend, _, _) = members.[0]
            struct (backend, pool, members |> Array.map (fun (struct (layer, _, _, poolLayer)) -> struct (layer, poolLayer))))

    static let runIndex (kvHeads: int) (layer: int) (kind: int) (head: int) = (layer * 2 + kind) * kvHeads + head

    /// Bytes of a segment body of <paramref name="count"/> positions.
    static let bodyBytes (runs: int) (headDim: int) (count: int) = 4L * int64 count * (1L + int64 runs * int64 headDim)

    /// Offset within a segment body of position <paramref name="index"/> (from the segment's first)
    /// of run <paramref name="run"/>.
    static let rowOffset (count: int) (headDim: int) (run: int) (index: int) =
        4L * int64 count + 4L * (int64 run * int64 count + int64 index) * int64 headDim

    static let writeHeader (span: Span<byte>) (layers: int) (kvHeads: int) (headDim: int) (fingerprint: Fingerprint) (numerics: uint64) =
        span.Slice(0, HeaderSize).Clear()
        BinaryPrimitives.WriteUInt64LittleEndian(span, fileMagic)
        BinaryPrimitives.WriteUInt32LittleEndian(span.Slice 8, 2u)
        BinaryPrimitives.WriteUInt64LittleEndian(span.Slice 48, numerics)
        BinaryPrimitives.WriteInt32LittleEndian(span.Slice 16, layers)
        BinaryPrimitives.WriteInt32LittleEndian(span.Slice 20, kvHeads)
        BinaryPrimitives.WriteInt32LittleEndian(span.Slice 24, headDim)
        fingerprint.WriteTo(span.Slice(32, 16))
        Llama3.Storage.SealedHeader.seal span

    /// The chain of a segment whose tokens are <paramref name="tokens"/> after a segment of chain
    /// <paramref name="previous"/>.
    static let chainOf (previous: uint64) (tokens: ReadOnlySpan<byte>) = XxHash64.HashToUInt64(tokens, int64 previous)

    /// Reads exactly <paramref name="destination"/>'s bytes of the file at <paramref name="offset"/>
    /// (positional reads, no mapping: an I/O error or a file cut while it is read is IOException,
    /// never a fault that ends the process).
    static let readExactly (file: SafeFileHandle) (offset: int64) (destination: Span<byte>) =
        let mutable read = 0
        while read < destination.Length do
            let n = RandomAccess.Read(file, destination.Slice read, offset + int64 read)
            if n = 0 then raise (IOException "The session file ended while it was read")
            read <- read + n

    /// A segment's tokens (4 * count bytes at offset) into a pooled buffer the caller returns.
    static let readTokens (file: SafeFileHandle) (offset: int64) (count: int) =
        let bytes = ArrayPool<byte>.Shared.Rent(4 * count)
        readExactly file offset (Span(bytes, 0, 4 * count))
        bytes

    /// The segments of the file (<paramref name="length"/> bytes) that follow one another from
    /// position 0 with sound headers, chains that follow and bodies inside the file, in order; their
    /// body hashes are not checked yet.
    static let walk (file: SafeFileHandle) (length: int64) (runs: int) (headDim: int) =
        let found = List<struct (KvSegment * uint64)>()
        let h = Array.zeroCreate<byte> HeaderSize
        let mutable offset = int64 HeaderSize
        let mutable next = 0
        let mutable chain = 0UL
        let mutable go = true
        while go && offset + int64 HeaderSize <= length do
            readExactly file offset (Span h)
            let header = ReadOnlySpan h
            let first = BinaryPrimitives.ReadInt32LittleEndian(header.Slice 8)
            let count = BinaryPrimitives.ReadInt32LittleEndian(header.Slice 12)
            let expectedChain = BinaryPrimitives.ReadUInt64LittleEndian(header.Slice 24)
            let followsChain () =
                let bytes = readTokens file (offset + int64 HeaderSize) count
                try chainOf chain (ReadOnlySpan(bytes, 0, 4 * count)) = expectedChain
                finally ArrayPool<byte>.Shared.Return bytes
            if not (Llama3.Storage.SealedHeader.isSealed header segmentMagic)
               || first <> next || count < 1 || int64 next + int64 count > int64 Int32.MaxValue
               || offset + int64 HeaderSize + bodyBytes runs headDim count > length
               || not (followsChain ()) then
                go <- false
            else
                chain <- BinaryPrimitives.ReadUInt64LittleEndian(header.Slice 24)
                found.Add(struct ({ First = first; Count = count; Offset = offset; Chain = chain }, BinaryPrimitives.ReadUInt64LittleEndian(header.Slice 16)))
                offset <- offset + int64 HeaderSize + bodyBytes runs headDim count
                next <- first + count
        found

    /// XxHash64 of a segment body, read in chunks of a pooled buffer.
    static let hashBody (file: SafeFileHandle) (offset: int64) (length: int64) =
        let hash = XxHash64()
        let buffer = ArrayPool<byte>.Shared.Rent(1 <<< 20)
        try
            let mutable at = 0L
            while at < length do
                let n = int (min (int64 buffer.Length) (length - at))
                readExactly file (offset + at) (Span(buffer, 0, n))
                hash.Append(ReadOnlySpan(buffer, 0, n))
                at <- at + int64 n
        finally ArrayPool<byte>.Shared.Return buffer
        hash.GetCurrentHashAsUInt64()

    let ensureOpen () =
        if disposed then raise (ObjectDisposedException "KvSessionLog")
        if isNull handle then
            handle <- File.OpenHandle(path, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.Read)

    let forget () =
        segments.Clear()
        tokens.Clear()
        intactEnd <- 0L

    /// The path of the session file.
    member _.Path = path
    /// The model's content fingerprint the file is for.
    member _.Fingerprint = fingerprint
    /// The most bytes a segment this log writes holds (one position at least); a change applies to
    /// the segments written after it.
    member _.SegmentBytes
        with get () = segmentBytes
        and set (value: int64) =
            if value < 1L then raise (ArgumentOutOfRangeException(nameof value, value, "At least one byte"))
            segmentBytes <- value
    /// The tokens the file holds (positions 0 .. Tokens - 1), as far as this log knows it.
    member _.Tokens = tokens.Count
    /// The tokens of those positions.
    member _.HeldTokens = tokens :> IReadOnlyList<int>
    /// The segments the file holds.
    member _.Segments = segments.Count

    /// Restores the file into session <paramref name="target"/> of <paramref name="engine"/>:
    /// returns what it put back, or why it cannot. The header, the model, the numerics, the
    /// geometry, every segment kept and the capacity are verified (the hashes in parallel) before
    /// the engine is touched; a refusal changes nothing. Then the session's parked sequence, if any,
    /// is replaced by one holding the file's tokens, all in the conversation's own namespace (salt
    /// offset 0: nothing read from a file enters the namespace other conversations share; the
    /// session continues under any shared offset): blocks the prefix cache holds for them there are
    /// reused, the KV pool makes room for the rest at the target's priority (as far as it can, in
    /// whole blocks; the tokens past what it holds are left out), and they are written from the
    /// file a group of blocks at a time. The log then knows the file's intact segments (even when
    /// the engine holds fewer of them), so the next Sync keeps what still matches.
    member _.Restore(engine: SequenceEngine, target: KvSessionTarget) : Result<KvRestored, KvSessionError> =
        if disposed then raise (ObjectDisposedException "KvSessionLog")
        // Salt 0 is the namespace every conversation shares: what a file holds never goes there.
        if target.Salt = 0UL then invalidArg (nameof target) "A restored session needs a salt of its own (not 0)"
        let struct (layers, kvHeads, headDim, blockSize) = geometry engine
        let runs = layers * 2 * kvHeads
        forget ()
        // The file is read through a handle of its own: this log's writer handle is closed first (a
        // save opens it again).
        if not (isNull handle) then
            handle.Dispose()
            handle <- null
        if not (File.Exists path) then Error(Missing path)
        elif FileInfo(path).Length < int64 HeaderSize then Error(Damaged "shorter than a header")
        else
            use file = File.OpenHandle(path, FileMode.Open, FileAccess.Read, FileShare.Read)
            let fileLength = RandomAccess.GetLength file
            let headerBytes = Array.zeroCreate<byte> HeaderSize
            readExactly file 0L (Span headerBytes)
            let header = ReadOnlySpan headerBytes
            if not (Llama3.Storage.SealedHeader.isSealed header fileMagic) then
                Error(Damaged "not a session file, or a damaged header")
            elif BinaryPrimitives.ReadUInt32LittleEndian(header.Slice 8) <> 2u then
                Error(Foreign $"format version %d{BinaryPrimitives.ReadUInt32LittleEndian(header.Slice 8)}, this build reads 2")
            elif Fingerprint.Read(header.Slice(32, 16)) <> fingerprint then Error(Foreign "another model")
            elif BinaryPrimitives.ReadUInt64LittleEndian(header.Slice 48) <> engine.Numerics then
                Error(Foreign "keys and values computed by other engine numerics")
            else
                let fileLayers = BinaryPrimitives.ReadInt32LittleEndian(header.Slice 16)
                let fileHeads = BinaryPrimitives.ReadInt32LittleEndian(header.Slice 20)
                let fileDim = BinaryPrimitives.ReadInt32LittleEndian(header.Slice 24)
                if fileLayers <> layers || fileHeads <> kvHeads || fileDim <> headDim then
                    Error(Foreign $"geometry %d{fileLayers}x%d{fileHeads}x%d{fileDim}, the engine has %d{layers}x%d{kvHeads}x%d{headDim}")
                else
                    let found = walk file fileLength runs headDim
                    let sound = Array.zeroCreate<bool> found.Count
                    // A read that fails is the IOException it raised, not the parallel loop's wrapper.
                    try
                        Parallel.For(0, found.Count, fun i ->
                            let struct (s, expected) = found.[i]
                            sound.[i] <- hashBody file (s.Offset + int64 HeaderSize) (bodyBytes runs headDim s.Count) = expected) |> ignore
                    with :? AggregateException as e when e.InnerExceptions.Count > 0 ->
                        Runtime.ExceptionServices.ExceptionDispatchInfo.Throw e.InnerExceptions.[0]
                    let kept = match Array.tryFindIndex not sound with Some k -> k | None -> found.Count
                    for i in 0 .. kept - 1 do
                        let struct (s, _) = found.[i]
                        segments.Add s
                        let body = readTokens file (s.Offset + int64 HeaderSize) s.Count
                        try
                            for p in 0 .. s.Count - 1 do tokens.Add(BinaryPrimitives.ReadInt32LittleEndian(ReadOnlySpan(body, 4 * p, 4)))
                        finally ArrayPool<byte>.Shared.Return body
                    knownNumerics <- engine.Numerics
                    intactEnd <-
                        if kept = 0 then int64 HeaderSize
                        else
                            let s = segments.[kept - 1]
                            s.Offset + int64 HeaderSize + bodyBytes runs headDim s.Count
                    let n = tokens.Count
                    let dropped = fileLength - intactEnd
                    if n > engine.Capacity then Error(TooLong(n, engine.Capacity))
                    elif n = 0 then
                        engine.ReleaseSession target.Session
                        Ok { Tokens = 0; Dropped = dropped }
                    else
                        let held = tokens.ToArray()
                        let shared = max 0 (min n (target.SharedOf held))
                        let manager () = engine.Manager
                        // Verified: the session's sequence is replaced by one holding the file's
                        // tokens; blocks the prefix cache holds for them are kept, room is made
                        // for the rest, block by block, as far as the pool gives it.
                        let struct (sequence, start, count, ids) =
                            engine.Invoke(fun () ->
                                let m = manager ()
                                m.ReleaseSession target.Session
                                let request =
                                    { Tokens = held
                                      Provenance = Array.init n (fun i -> if i < shared then Provenance.System else Provenance.Prompt)
                                      Salt = target.Salt
                                      // Keys and values read from a file are this conversation's
                                      // alone: none enters the namespace every conversation
                                      // shares (a damaged or planted file reaches no one else).
                                      SaltOffset = 0
                                      ExtraKey = 0UL
                                      Session = ValueNone
                                      Priority = int target.Priority }
                                match m.Open request with
                                | ValueNone -> invalidOp "The KV pool has no state slot for the session"
                                | ValueSome s ->
                                  try
                                    let start = s.Computed
                                    let wanted = n - start
                                    // All of it, else the most whole blocks the pool gives: a
                                    // binary search (a reservation that fails changes nothing,
                                    // one that succeeds is kept and only grows).
                                    let mutable count = 0
                                    if m.Reserve(s, wanted) then count <- wanted
                                    else
                                        let mutable lo = 0
                                        let mutable hi = (wanted - 1) / blockSize
                                        while lo < hi do
                                            let mid = (lo + hi + 1) / 2
                                            if m.Reserve(s, mid * blockSize) then lo <- mid else hi <- mid - 1
                                        count <- lo * blockSize
                                    let first = start / blockSize
                                    let ids = s.Blocks.Slice(first, (start + count + blockSize - 1) / blockSize - first).ToArray()
                                    engine.BeginRestore()
                                    struct (s, start, count, ids)
                                  with _ ->
                                    m.Release s
                                    reraise ())
                        /// The restore's hold on the engine ends once (EndRestore).
                        let mutable held = true
                        try
                            let firsts = segments |> Seq.map _.First |> Array.ofSeq
                            /// Rows [position, position + count) of a run, from the segments that hold
                            /// them, into destination[start ..].
                            let copyRows (run: int) (position: int) (count: int) (destination: float32[]) (start: int) =
                                let mutable p = position
                                let mutable at = 0
                                while p < position + count do
                                    let i = let k = Array.BinarySearch(firsts, p) in if k >= 0 then k else ~~~k - 1
                                    let s = segments.[i]
                                    let take = min (position + count) (s.First + s.Count) - p
                                    let offset = s.Offset + int64 HeaderSize + rowOffset s.Count headDim run (p - s.First)
                                    readExactly file offset (MemoryMarshal.AsBytes(Span(destination, start + at * headDim, take * headDim)))
                                    p <- p + take
                                    at <- at + take
                            let restoredEnd = start + count
                            for struct (backend, pool, members) in poolsOf engine do
                                let struct (groupBlocks, blockFloats, summaryFloats) = grouping pool
                                let layout = KvBlockLayout.Of pool
                                let group = Array.zeroCreate<int> groupBlocks
                                let buffer = ArrayPool<float32>.Shared.Rent(groupBlocks * (blockFloats + summaryFloats))
                                try
                                    let mutable first = 0
                                    while first < ids.Length do
                                        let blocks = min groupBlocks (ids.Length - first)
                                        Array.Clear(buffer, 0, blocks * (blockFloats + summaryFloats))
                                        for i in 0 .. blocks - 1 do
                                            group.[i] <- ids.[first + i]
                                            let blockStart = start + (first + i) * blockSize
                                            let rows = min blockSize (restoredEnd - blockStart)
                                            for struct (layer, poolLayer) in members do
                                                for kind in 0 .. 1 do
                                                    for head in 0 .. kvHeads - 1 do
                                                        let at = i * blockFloats + int (layout.Tile(poolLayer, kind, head))
                                                        copyRows (runIndex kvHeads layer kind head) blockStart rows buffer at
                                            // Key summaries (min and max of each dimension over the block's
                                            // rows), derived from the keys just read, as SummarizeKeys does.
                                            if summaryFloats > 0 then
                                                for poolLayer in 0 .. pool.Layers - 1 do
                                                    for head in 0 .. kvHeads - 1 do
                                                        let keys = i * blockFloats + int (layout.Tile(poolLayer, 0, head))
                                                        let summary = blocks * blockFloats + i * summaryFloats + int (layout.Summary(poolLayer, head))
                                                        for d in 0 .. headDim - 1 do
                                                            let mutable lo = buffer.[keys + d]
                                                            let mutable hi = lo
                                                            for r in 1 .. rows - 1 do
                                                                let v = buffer.[keys + r * headDim + d]
                                                                if v < lo then lo <- v
                                                                if v > hi then hi <- v
                                                            buffer.[summary + d] <- lo
                                                            buffer.[summary + headDim + d] <- hi
                                        engine.Invoke(fun () -> backend.WriteBlocks(pool, group, blocks, buffer))
                                        first <- first + blocks
                                finally
                                    ArrayPool<float32>.Shared.Return buffer
                            engine.Invoke(fun () ->
                                let m = manager ()
                                held <- false
                                engine.EndRestore()
                                m.Commit(sequence, count)
                                m.Park(sequence, target.Session))
                            Ok { Tokens = restoredEnd; Dropped = dropped }
                        with _ ->
                            // What was written is unknown: the sequence is given up.
                            (try
                                engine.Invoke(fun () ->
                                    if held then
                                        held <- false
                                        engine.EndRestore()
                                    if sequence.Owner = Live then (manager ()).Release sequence)
                             with _ -> ())
                            reraise ()

    /// Brings the file up to session <paramref name="session"/> of <paramref name="engine"/>: the
    /// tokens whose keys and values its parked sequence holds. The segments inside the common prefix
    /// of the file's tokens and these are kept, the file is cut after them, segments for the rest
    /// are appended, and the file is forced to the device. Returns the tokens the file holds and the
    /// positions written. Nothing is written when the file holds the session's tokens followed by
    /// more or none (a session that gave blocks back under pressure never shortens the file that
    /// restores it; bytes past the file's intact segments are cut); a log that knows nothing of its
    /// file writes it again from its header. When
    /// the session gives blocks back while it is read (its sequence was trimmed under pressure, or
    /// resumed), the save ends at the last whole segment read. A failed save leaves a file whose
    /// intact segments restore a prefix, and this log knowing the segments before the cut it made,
    /// so the next save starts from that cut. Segments this log knows of other numerics than the
    /// engine's are not kept: the file starts again from its header.
    member _.Sync(engine: SequenceEngine, session: string) : KvSaved =
        // Refused (a recurrent model) before the file is created.
        let struct (layers, kvHeads, headDim, blockSize) = geometry engine
        ensureOpen ()
        let runs = layers * 2 * kvHeads
        let manager () = engine.Manager
        let struct (sequence, current) =
            engine.Invoke(fun () ->
                match (manager ()).TryGetSession session with
                | ValueSome s -> struct (ValueSome s, s.Tokens.Slice(0, s.Computed).ToArray())
                | ValueNone -> struct (ValueNone, Array.empty))
        // Segments of other numerics are not kept: the file starts again.
        if intactEnd > 0L && knownNumerics <> engine.Numerics then forget ()
        let n = current.Length
        let mutable common = 0
        let limit = min n tokens.Count
        while common < limit && tokens.[common] = current.[common] do common <- common + 1
        let mutable keep = segments.Count
        while keep > 0 && segments.[keep - 1].First + segments.[keep - 1].Count > common do keep <- keep - 1
        let keptPositions = if keep = 0 then 0 else segments.[keep - 1].First + segments.[keep - 1].Count
        // The file holds these tokens, or more after them: a session that gave blocks back never
        // shortens its file (the file is what restores it); bytes past its intact segments (a save
        // a crash tore) are cut.
        if intactEnd > 0L && common = n then
            if RandomAccess.GetLength handle <> intactEnd then
                RandomAccess.SetLength(handle, intactEnd)
                RandomAccess.FlushToDisk handle
            { Tokens = tokens.Count; Written = 0 }
        else
            // Where this save cut the file: what precedes it was made durable by an earlier save.
            let mutable cutEnd = 0L
            let mutable cutSegments = 0
            let mutable cutPositions = 0
            try
                if intactEnd = 0L then
                    // Nothing usable: the file starts again from its header.
                    forget ()
                    RandomAccess.SetLength(handle, 0L)
                    let header = Array.zeroCreate<byte> HeaderSize
                    writeHeader (Span header) layers kvHeads headDim fingerprint engine.Numerics
                    knownNumerics <- engine.Numerics
                    RandomAccess.Write(handle, ReadOnlySpan header, 0L)
                    // The header is not on the device yet: a failure from here on starts the next
                    // save from it again (cutEnd stays 0).
                    intactEnd <- int64 HeaderSize
                else
                    let cut = if keep = 0 then int64 HeaderSize else segments.[keep - 1].Offset + int64 HeaderSize + bodyBytes runs headDim segments.[keep - 1].Count
                    segments.RemoveRange(keep, segments.Count - keep)
                    tokens.RemoveRange(keptPositions, tokens.Count - keptPositions)
                    intactEnd <- cut
                    cutEnd <- cut
                    cutSegments <- keep
                    cutPositions <- keptPositions
                    RandomAccess.SetLength(handle, cut)
                // Positions per segment: as many as SegmentBytes holds, at least one, and no more than
                // one array holds.
                let positionBytes = 4L * (1L + int64 runs * int64 headDim)
                let largest = (int64 Array.MaxLength - int64 HeaderSize) / positionBytes
                if largest < 1L then invalidOp "One position is larger than an array can hold"
                let perSegment = int (max 1L (min largest ((segmentBytes - int64 HeaderSize) / positionBytes)))
                // One block buffer per pool for the whole save, sized to a segment's blocks (a group
                // at most), and one block id list.
                let pools =
                    poolsOf engine
                    |> Array.map (fun (struct (backend, pool, members)) ->
                        let struct (groupBlocks, blockFloats, summaryFloats) = grouping pool
                        let layout = KvBlockLayout.Of pool
                        let touched = int64 (min perSegment (n - tokens.Count)) / int64 blockSize + 2L
                        let blocks = int (min (int64 groupBlocks) touched)
                        struct (backend, pool, members, blocks, blockFloats, layout, ArrayPool<float32>.Shared.Rent(blocks * (blockFloats + summaryFloats))))
                let ids = Array.zeroCreate<int> (pools |> Array.fold (fun m (struct (_, _, _, b, _, _, _)) -> max m b) 1)
                /// Reads blocks [b0, b0 + group) of the session's sequence on the engine's thread,
                /// while the session still parks that sequence with positions to end computed.
                let read (backend: IComputeBackend) (pool: IKvPool) (b0: int) (group: int) (buffer: float32[]) (finish: int) =
                    engine.Invoke(fun () ->
                        match (manager ()).TryGetSession session, sequence with
                        | ValueSome s, ValueSome held when obj.ReferenceEquals(s, held) && s.Computed >= finish ->
                            let blocks = s.Blocks
                            for i in 0 .. group - 1 do ids.[i] <- blocks.[b0 + i]
                            backend.ReadBlocks(pool, ids, group, buffer)
                            true
                        | _ -> false)
                try
                let mutable first = tokens.Count
                let mutable reading = true
                while reading && first < n do
                    let count = min perSegment (n - first)
                    let size = int64 HeaderSize + bodyBytes runs headDim count
                    if size > int64 Array.MaxLength then invalidOp "One position is larger than an array can hold"
                    let segment = ArrayPool<byte>.Shared.Rent(int size)
                    let mutable chain = 0UL
                    try
                        let body = Span(segment, HeaderSize, int size - HeaderSize)
                        for p in 0 .. count - 1 do BinaryPrimitives.WriteInt32LittleEndian(body.Slice(4 * p), current.[first + p])
                        let firstBlock = first / blockSize
                        let lastBlock = (first + count - 1) / blockSize
                        for struct (backend, pool, members, groupBlocks, blockFloats, layout, buffer) in pools do
                                let mutable b0 = firstBlock
                                while reading && b0 <= lastBlock do
                                    let group = min groupBlocks (lastBlock - b0 + 1)
                                    if not (read backend pool b0 group buffer (first + count)) then reading <- false
                                    else
                                        let floats = MemoryMarshal.Cast<byte, float32>(Span(segment, HeaderSize, int size - HeaderSize))
                                        for i in 0 .. group - 1 do
                                            let block = b0 + i
                                            let rowStart = max first (block * blockSize)
                                            let rowEnd = min (first + count) ((block + 1) * blockSize)
                                            let rows = rowEnd - rowStart
                                            for struct (layer, poolLayer) in members do
                                                for kind in 0 .. 1 do
                                                    for head in 0 .. kvHeads - 1 do
                                                        let source = i * blockFloats + int (layout.Tile(poolLayer, kind, head)) + (rowStart - block * blockSize) * headDim
                                                        let target = int (rowOffset count headDim (runIndex kvHeads layer kind head) (rowStart - first) / 4L)
                                                        ReadOnlySpan(buffer, source, rows * headDim).CopyTo(floats.Slice(target, rows * headDim))
                                        b0 <- b0 + group
                        if reading then
                            let h = Span(segment, 0, HeaderSize)
                            h.Clear()
                            BinaryPrimitives.WriteUInt64LittleEndian(h, segmentMagic)
                            BinaryPrimitives.WriteInt32LittleEndian(h.Slice 8, first)
                            BinaryPrimitives.WriteInt32LittleEndian(h.Slice 12, count)
                            chain <- chainOf (if segments.Count = 0 then 0UL else segments.[segments.Count - 1].Chain) (Span<byte>.op_Implicit (body.Slice(0, 4 * count)))
                            BinaryPrimitives.WriteUInt64LittleEndian(h.Slice 16, XxHash64.HashToUInt64(Span<byte>.op_Implicit body))
                            BinaryPrimitives.WriteUInt64LittleEndian(h.Slice 24, chain)
                            Llama3.Storage.SealedHeader.seal h
                            RandomAccess.Write(handle, ReadOnlySpan(segment, 0, int size), intactEnd)
                    finally
                        ArrayPool<byte>.Shared.Return segment
                    if reading then
                        segments.Add { First = first; Count = count; Offset = intactEnd; Chain = chain }
                        for p in 0 .. count - 1 do tokens.Add current.[first + p]
                        intactEnd <- intactEnd + size
                        first <- first + count
                finally
                    for struct (_, _, _, _, _, _, buffer) in pools do ArrayPool<float32>.Shared.Return buffer
                RandomAccess.FlushToDisk handle
                { Tokens = tokens.Count; Written = tokens.Count - keptPositions }
            with _ ->
                if cutEnd = 0L then
                    // The header itself may not have been written: the next save starts from it.
                    forget ()
                else
                    // Only what this save appended is in doubt: the next save cuts there again.
                    segments.RemoveRange(cutSegments, segments.Count - cutSegments)
                    tokens.RemoveRange(cutPositions, tokens.Count - cutPositions)
                    intactEnd <- cutEnd
                reraise ()

    interface IDisposable with
        member _.Dispose() =
            if not disposed then
                disposed <- true
                if not (isNull handle) then handle.Dispose()
