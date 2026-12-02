namespace Llama3.Storage

open System
open System.Buffers
open System.Buffers.Binary
open System.Collections.Generic
open System.IO
open System.IO.Hashing
open System.Threading
open Microsoft.Win32.SafeHandles

type JournalOptions =
    { /// A segment is closed once the next record would take it past this size (a record larger
      /// than a whole segment gets a segment of its own). At most JournalFormat.MaxSegmentBytes.
      SegmentBytes: int64 }

    static member Default = { SegmentBytes = 64L <<< 20 }

/// Why a journal could not be opened, or where a verification found damage. A journal that fails
/// to open is left as it was found.
type JournalError =
    /// Committed data is damaged or missing: the file, the byte offset and what was found.
    | Corrupt of file: string * offset: int64 * reason: string
    | Unreadable of path: string * reason: string

/// What opening a journal found and read.
type RecoveryReport =
    { /// Segments found on disk and kept (0 when the journal started empty).
      Segments: int
      /// The committed records (the LSN the commit file vouches for).
      Records: uint64
      /// Bytes past the committed LSN, written by a commit that never completed, cut from the end.
      DiscardedBytes: int64
      DiscardedSegments: int
      /// Sealed segments opened through their index, without reading them.
      IndexedSegments: int
      /// Segment bytes read and verified record by record: the last segment, and sealed segments
      /// whose index was missing or stale (it is rebuilt).
      WalkedBytes: int64 }

/// Receives records in LSN order; returning false stops the scan.
[<AbstractClass>]
type RecordVisitor() =
    abstract Visit: lsn: uint64 * kind: uint32 * payload: ReadOnlySpan<byte> -> bool

/// Damage found while reading, raised as an InvalidDataException that carries where it is.
module internal JournalDamage =

    let private pathKey = "Llama3.Storage.Journal.Path"
    let private offsetKey = "Llama3.Storage.Journal.Offset"

    let create (path: string) (offset: int64) (message: string) =
        let ex = InvalidDataException message
        ex.Data.[pathKey] <- path
        ex.Data.[offsetKey] <- offset
        ex

    /// Where the damage an exception reports is, when a journal raised it.
    let tryLocation (ex: InvalidDataException) =
        match ex.Data.[pathKey], ex.Data.[offsetKey] with
        | (:? string as path), (:? int64 as offset) -> ValueSome(struct (path, offset))
        | _ -> ValueNone

/// Record offsets of one segment, in order (the offset of record firstLsn + i at i). The writer
/// appends; readers read entries below the published count without locks: chunks never move, the
/// chunk table is replaced (never resized in place), and both are published with release writes.
[<Sealed>]
type internal OffsetTable() =
    static let chunkBits = 14
    static let chunkSize = 1 <<< chunkBits
    let mutable chunks: int[][] = Array.Empty<int[]>()
    let mutable count = 0

    member _.Add(offset: int) =
        let c = count >>> chunkBits
        if c = chunks.Length then
            let grown = Array.zeroCreate<int[]> (max 4 (2 * chunks.Length))
            Array.blit chunks 0 grown 0 chunks.Length
            grown.[c] <- Array.zeroCreate chunkSize
            Volatile.Write(&chunks, grown)
        elif isNull chunks.[c] then chunks.[c] <- Array.zeroCreate chunkSize
        chunks.[c].[count &&& (chunkSize - 1)] <- offset
        Volatile.Write(&count, count + 1)

    member _.Count = Volatile.Read &count

    /// Offset of entry <paramref name="i"/> (below Count).
    member _.Get(i: int) =
        let table = Volatile.Read &chunks
        int64 table.[i >>> chunkBits].[i &&& (chunkSize - 1)]

/// What healing a segment's table did.
type internal HealOutcome =
    | Replaced
    | Retry
    | Failed

/// A segment file. The active one has its table from the start; a sealed one opened through its
/// index loads its table on first use (from the index, or by walking the segment when the index
/// went bad after opening). A table that came from an index is replaced, once, by one walked from
/// the segment when a read through it finds damage (Heal): an index that passed its checks but
/// does not describe the records cannot make healthy records unreadable.
[<Sealed>]
type internal Segment(path: string, firstLsn: uint64, ordinal: int, handle: SafeFileHandle, initial: Lazy<OffsetTable>, sealedCount: int, fromIndex: bool) =
    let mutable table = initial
    let mutable healable = fromIndex
    let healLock = obj ()
    member _.Path = path
    member _.FirstLsn = firstLsn
    member _.Ordinal = ordinal
    member _.Handle = handle
    member _.Table = (Volatile.Read &table).Value
    /// Records in the segment: those indexed so far (committed or not) once the table is loaded,
    /// else the count its index states.
    member _.Count =
        let t = Volatile.Read &table
        if t.IsValueCreated then t.Value.Count else sealedCount
    /// Bytes assigned to records, written or still pending (writer only).
    member val Reserved = 0L with get, set
    /// End of the last committed record: readers never look past it.
    member val DurableEnd = 0L with get, set

    /// After a read through <paramref name="observed"/> found damage: Replaced when this call
    /// replaced a table that came from the index by a different one <paramref name="walk"/> rebuilt
    /// from the segment; Retry when another reader already replaced it; Failed when the walked
    /// table is the same (the damage is in the records), the walk fails, or the table was healed
    /// before.
    member _.Heal(observed: OffsetTable, walk: unit -> OffsetTable voption) : HealOutcome =
        lock healLock (fun () ->
            if not (obj.ReferenceEquals((Volatile.Read &table).Value, observed)) then Retry
            elif not healable then Failed
            else
                healable <- false
                match walk () with
                | ValueSome walked when walked.Count <> observed.Count || Seq.exists (fun i -> walked.Get i <> observed.Get i) (seq { 0 .. walked.Count - 1 }) ->
                    Volatile.Write(&table, Lazy<OffsetTable>.CreateFromValue walked)
                    Replaced
                | _ -> Failed)

[<Sealed>]
type internal Pending(segment: Segment, offset: int64) =
    member _.Segment = segment
    member _.Offset = offset
    member val Buffer: byte[] = Array.Empty<byte>() with get, set
    member val Length = 0 with get, set

/// Reading and writing segment files outside a live journal: walking records, and indexes.
module internal SegmentFiles =

    /// How a walk of a segment's records ended.
    [<Struct>]
    type WalkEnd =
        /// The record at the stop LSN was walked.
        | Reached
        /// The data ended at a record boundary.
        | Ended
        /// The bytes at the end offset are not the next record (damaged, cut, or never written).
        | Broken of reason: string

    let readFull (handle: SafeFileHandle) (dest: Span<byte>) (offset: int64) =
        // A read may return fewer bytes than asked (network and user-space file systems).
        let mutable read = 0
        let mutable more = dest.Length > 0
        while more do
            let n = RandomAccess.Read(handle, dest.Slice read, offset + int64 read)
            read <- read + n
            more <- n > 0 && read < dest.Length
        read

    /// Walks the records of a segment from its header on, in blocks, checking each one's checksum
    /// and LSN, until record <paramref name="stop"/> was walked or the data ends. Returns the
    /// offsets walked, the offset after the last record walked and how the walk ended.
    let walk (handle: SafeFileHandle) (firstLsn: uint64) (length: int64) (stop: uint64) =
        let table = OffsetTable()
        let mutable buffer = Array.zeroCreate<byte> (int (min (4L <<< 20) (max 4096L length)))
        let mutable offset = int64 JournalFormat.SegmentHeaderSize
        let mutable expected = firstLsn
        let mutable finish = ValueNone
        while finish.IsNone do
            if expected > stop then finish <- ValueSome Reached
            elif offset >= length then finish <- ValueSome Ended
            else
                let fill = int (min (int64 buffer.Length) (length - offset))
                let read = readFull handle (Span(buffer, 0, fill)) offset
                if read < fill then finish <- ValueSome(Broken "the segment is shorter than its length")
                else
                    let mutable at = 0
                    let mutable inBlock = true
                    while inBlock && finish.IsNone do
                        if expected > stop then finish <- ValueSome Reached
                        elif at = read then inBlock <- false
                        else
                            match JournalFormat.probeRecord (ReadOnlySpan(buffer, at, read - at)) expected with
                            | JournalFormat.Intact(_, _, padded) when at + padded <= read ->
                                table.Add(int (offset + int64 at))
                                expected <- expected + 1UL
                                at <- at + padded
                            | JournalFormat.Incomplete when offset + int64 read < length ->
                                // The record continues past the block: read again from it, in a block
                                // large enough for it, its length checked against the file before
                                // anything is allocated for it.
                                if at = 0 then
                                    let need = JournalFormat.recordLength (ReadOnlySpan(buffer, 0, JournalFormat.RecordHeaderSize))
                                    if need < JournalFormat.RecordHeaderSize || need - JournalFormat.RecordHeaderSize > JournalFormat.MaxPayload
                                       || offset + int64 (JournalFormat.paddedSize (need - JournalFormat.RecordHeaderSize)) > length then
                                        finish <- ValueSome(Broken $"record %d{expected} states a length that does not fit its segment")
                                    else buffer <- Array.zeroCreate (JournalFormat.paddedSize (need - JournalFormat.RecordHeaderSize))
                                inBlock <- false
                            | _ ->
                                finish <- ValueSome(Broken $"record %d{expected} is damaged or cut")
                    offset <- offset + int64 at
        struct (table, offset, finish.Value)

    /// The first 8 bytes (CRC and length) of the record at <paramref name="offset"/>, when the
    /// segment holds them.
    let tryRecordHead (handle: SafeFileHandle) (offset: int64) =
        let head = Array.zeroCreate<byte> 8
        if readFull handle (Span head) offset = 8 then ValueSome(BinaryPrimitives.ReadUInt64LittleEndian(ReadOnlySpan head)) else ValueNone

    /// Whether an index header describes the segment as it is now: its first LSN, its length, and
    /// a last record whose head on disk is the one the index recorded and that ends the segment.
    let private describes (handle: SafeFileHandle) (firstLsn: uint64) (length: int64) (first: uint64) (count: uint64) (covered: int64) (lastOffset: uint32) (lastHead: uint64) =
        first = firstLsn && covered = length && count >= 1UL && count <= uint64 Int32.MaxValue
        && int64 lastOffset + int64 JournalFormat.RecordHeaderSize <= length
        && (let recordLength = int (uint32 (lastHead >>> 32))
            recordLength >= JournalFormat.RecordHeaderSize && recordLength - JournalFormat.RecordHeaderSize <= JournalFormat.MaxPayload
            && int64 lastOffset + int64 (JournalFormat.paddedSize (recordLength - JournalFormat.RecordHeaderSize)) = length)
        && tryRecordHead handle (int64 lastOffset) = ValueSome lastHead

    /// The offsets an index file holds for the segment starting at <paramref name="firstLsn"/>,
    /// <paramref name="length"/> bytes long, when the index is intact, describes exactly that
    /// segment and its offsets are a valid chain (the first right after the header, increasing,
    /// aligned, the last the one the header names).
    let tryLoadIndex (path: string) (handle: SafeFileHandle) (firstLsn: uint64) (length: int64) =
        try
            let bytes = File.ReadAllBytes path
            match JournalFormat.tryReadIndexHeader (ReadOnlySpan bytes) with
            | ValueSome(struct (first, count, covered, bodyCrc, lastOffset, lastHead)) when
                describes handle firstLsn length first count covered lastOffset lastHead
                && int64 bytes.Length = int64 JournalFormat.IndexHeaderSize + 4L * int64 count ->
                let body = ReadOnlySpan(bytes, JournalFormat.IndexHeaderSize, bytes.Length - JournalFormat.IndexHeaderSize)
                if Crc32.HashToUInt32 body <> bodyCrc then ValueNone
                else
                    let table = OffsetTable()
                    let mutable previous = -1L
                    let mutable ok = true
                    let mutable i = 0
                    while ok && i < int count do
                        let o = int64 (BinaryPrimitives.ReadUInt32LittleEndian(body.Slice(4 * i)))
                        ok <- (if i = 0 then o = int64 JournalFormat.SegmentHeaderSize else o > previous)
                              && o &&& 7L = 0L && o + int64 JournalFormat.RecordHeaderSize <= length
                        table.Add(int o)
                        previous <- o
                        i <- i + 1
                    if ok && previous = int64 lastOffset then ValueSome table else ValueNone
            | _ -> ValueNone
        with
        | :? IOException
        | :? UnauthorizedAccessException -> ValueNone

    /// The record count an index header states, when it describes the segment as it is now.
    let tryIndexCount (path: string) (handle: SafeFileHandle) (firstLsn: uint64) (length: int64) =
        try
            use stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1, FileOptions.None)
            let header = Array.zeroCreate<byte> JournalFormat.IndexHeaderSize
            if stream.ReadAtLeast(Span header, header.Length, false) < header.Length then ValueNone
            else
                match JournalFormat.tryReadIndexHeader (ReadOnlySpan header) with
                | ValueSome(struct (first, count, covered, _, lastOffset, lastHead)) when
                    describes handle firstLsn length first count covered lastOffset lastHead
                    && stream.Length = int64 JournalFormat.IndexHeaderSize + 4L * int64 count -> ValueSome(int count)
                | _ -> ValueNone
        with
        | :? IOException
        | :? UnauthorizedAccessException -> ValueNone

    /// Writes the index of a sealed segment. It is a cache: streamed in pooled blocks to a temporary
    /// file, flushed to the device and renamed (the directory is not flushed; a lost index is
    /// rebuilt). A failure to write it,
    /// including a journal disposed meanwhile, is not an error: the next opening walks the segment.
    let writeIndex (path: string) (handle: SafeFileHandle) (firstLsn: uint64) (table: OffsetTable) (length: int64) =
        let temporary = path + "." + Guid.NewGuid().ToString "N" + ".tmp"
        try
            let count = table.Count
            if count > 0 then
                let lastOffset = table.Get(count - 1)
                match tryRecordHead handle lastOffset with
                | ValueNone -> ()
                | ValueSome lastHead ->
                    let crc = Crc32()
                    let buffer = ArrayPool<byte>.Shared.Rent(64 <<< 10)
                    try
                        use stream = new FileStream(temporary, FileMode.Create, FileAccess.Write, FileShare.None, 1, FileOptions.None)
                        let header = Array.zeroCreate<byte> JournalFormat.IndexHeaderSize
                        stream.Write(header, 0, header.Length)
                        let mutable i = 0
                        while i < count do
                            let n = min (count - i) (buffer.Length / 4)
                            for k in 0 .. n - 1 do
                                BinaryPrimitives.WriteUInt32LittleEndian(Span(buffer, 4 * k, 4), uint32 (table.Get(i + k)))
                            crc.Append(ReadOnlySpan(buffer, 0, 4 * n))
                            stream.Write(buffer, 0, 4 * n)
                            i <- i + n
                        JournalFormat.writeIndexHeader (Span header) firstLsn (uint64 count) length (crc.GetCurrentHashAsUInt32()) (uint32 lastOffset) lastHead
                        stream.Position <- 0L
                        stream.Write(header, 0, header.Length)
                        // On the device before the rename: a power cut cannot leave the name on
                        // bytes that never arrived.
                        stream.Flush true
                    finally
                        ArrayPool<byte>.Shared.Return buffer
                    File.Move(temporary, path, true)
        with
        | :? IOException
        | :? UnauthorizedAccessException
        | :? ObjectDisposedException -> try File.Delete temporary with _ -> ()

    /// A segment's offsets rebuilt by walking it whole: exactly <paramref name="count"/> records
    /// ending at <paramref name="length"/>, or nothing.
    let rewalk (handle: SafeFileHandle) (firstLsn: uint64) (length: int64) (count: int) =
        match walk handle firstLsn length UInt64.MaxValue with
        | struct (t, finish, Ended) when finish = length && t.Count = count -> ValueSome t
        | _ -> ValueNone

/// An append-only, crash-safe log of typed records: the one source of truth a store is built on.
///
/// Durability: Append only buffers; Commit makes everything appended so far durable (group
/// commit: concurrent committers share one flush). A commit writes the records, flushes every
/// segment it touched, flushes the directory when a segment was created, and last writes and
/// flushes the commit slot naming the last LSN; it returns only then. Opening keeps exactly the
/// records the commit file vouches for: anything after them was written by a commit that never
/// returned and is cut.
///
/// Opening reads the header of every segment, the header of each sealed segment's index and the
/// last record's first bytes, and the last segment's records: its cost grows with the number of
/// segments, not with the bytes of sealed ones. A sealed segment's records are verified when they
/// are read, and Verify checks everything. Missing segments, damaged headers and
/// damage in the last segment are corruption at opening, reported with nothing committed changed.
///
/// Thread safety: every member may be called from any thread. Reads see committed records only and
/// verify each record's checksum and length, so damage on disk is reported, never returned. A
/// failed write poisons the journal: it accepts nothing more, so no hole is left.
[<Sealed>]
type Journal private (directory: string, options: JournalOptions, segmentList: List<Segment>, commitHandle: SafeFileHandle, generation0: uint64, lastLsn0: uint64, report: RecoveryReport) =
    let writeLock = obj ()
    let flushLock = obj ()
    let pool = ArrayPool<byte>.Shared
    let pending = List<Pending>()
    let mutable published: Segment[] = segmentList.ToArray()
    let mutable lastLsn = lastLsn0
    let mutable durable = lastLsn0
    let mutable generation = generation0
    let mutable failed: exn option = None
    let mutable created = List<Segment>()
    /// Sealed segments whose index is not written yet (writer lock).
    let unindexed = List<Segment>()
    let mutable disposed = false
    let mutable commits = 0L
    let mutable flushes = 0L

    let active () = segmentList.[segmentList.Count - 1]

    let ensureHealthy () =
        if disposed then raise (ObjectDisposedException "Journal")
        match failed with
        | Some ex -> raise (IOException("The journal failed an earlier write and accepts no more", ex))
        | None -> ()

    let openPending (segment: Segment) =
        let p = Pending(segment, segment.Reserved)
        pending.Add p
        p

    /// Writer lock held.
    let createSegment (firstLsn: uint64) =
        let path = Path.Combine(directory, JournalFormat.segmentName firstLsn)
        let mutable handle: SafeFileHandle = null
        try
            handle <- File.OpenHandle(path, FileMode.CreateNew, FileAccess.ReadWrite, FileShare.Read)
            let header = Array.zeroCreate<byte> JournalFormat.SegmentHeaderSize
            JournalFormat.writeSegmentHeader (Span header) firstLsn (uint64 segmentList.Count) (DateTimeOffset.UtcNow.ToUnixTimeMilliseconds())
            RandomAccess.Write(handle, ReadOnlySpan header, 0L)
        with ex ->
            if not (isNull handle) then handle.Dispose()
            failed <- Some ex
            reraise ()
        if segmentList.Count > 0 then unindexed.Add(active ())
        let segment = Segment(path, firstLsn, segmentList.Count, handle, Lazy<OffsetTable>.CreateFromValue(OffsetTable()), 0, false)
        segment.Reserved <- int64 JournalFormat.SegmentHeaderSize
        segment.DurableEnd <- segment.Reserved
        segmentList.Add segment
        Volatile.Write(&published, segmentList.ToArray())
        created.Add segment
        openPending segment |> ignore

    let readExactly (segment: Segment) (offset: int64) (dest: Span<byte>) =
        let mutable got = 0
        while got < dest.Length do
            let n = RandomAccess.Read(segment.Handle, dest.Slice got, offset + int64 got)
            if n = 0 then raise (JournalDamage.create segment.Path offset ($"Journal segment '%s{segment.Path}' ends before offset %d{offset + int64 dest.Length}"))
            got <- got + n

    /// The segment holding <paramref name="lsn"/>: the last one starting at or before it.
    let segmentOf (segments: Segment[]) (lsn: uint64) =
        let mutable lo = 0
        let mutable hi = segments.Length - 1
        while lo < hi do
            let mid = (lo + hi + 1) >>> 1
            if segments.[mid].FirstLsn <= lsn then lo <- mid else hi <- mid - 1
        segments.[lo]

    /// Where the record after entry <paramref name="i"/> of a segment starts when it is indexed in
    /// the same segment, else -1. Every committed record is indexed before its commit, so for a
    /// committed record below the last one this finds the next unless it opens a segment.
    let nextOffset (table: OffsetTable) (i: int) =
        if i + 1 < table.Count then table.Get(i + 1) else -1L

    /// The bytes record <paramref name="lsn"/> at <paramref name="offset"/> occupies, from the
    /// length its header states, or -1 when that length is impossible or does not fill exactly the
    /// space the record has: up to <paramref name="next"/> when the next record's offset in the same
    /// segment is known (not -1); up to <paramref name="limit"/>, the segment's committed end, when a
    /// later record is committed in another segment (the commit covering it set that end, and the
    /// segment takes nothing more); at most up to the limit for the last committed record, whose
    /// segment a concurrent commit may still extend.
    let boundedSize (header: ReadOnlySpan<byte>) (lsn: uint64) (last: uint64) (offset: int64) (next: int64) (limit: int64) =
        let length = int64 (JournalFormat.recordLength header)
        if length < int64 JournalFormat.RecordHeaderSize || length - int64 JournalFormat.RecordHeaderSize > int64 JournalFormat.MaxPayload then -1L
        else
            let finish = offset + int64 (JournalFormat.paddedSize (int length - JournalFormat.RecordHeaderSize))
            let fits =
                if next >= 0L then finish = next
                elif lsn < last then finish = limit
                else finish <= limit
            if fits then finish - offset else -1L

    let damaged (segment: Segment) (offset: int64) (lsn: uint64) =
        JournalDamage.create segment.Path offset $"Journal record %d{lsn} in '%s{segment.Path}' at offset %d{offset} is damaged on disk"

    /// Writes the indexes of sealed segments whose records are all durable. Runs after a commit,
    /// outside the commit locks: each segment is taken once, under the writer lock.
    let writeIndexes (upto: uint64) =
        let ready =
            lock writeLock (fun () ->
                let ready = List<Segment>()
                if not disposed then
                    for s in unindexed do
                        if s.FirstLsn + uint64 s.Count - 1UL <= upto then ready.Add s
                    for s in ready do unindexed.Remove s |> ignore
                ready)
        for s in ready do
            SegmentFiles.writeIndex (Path.Combine(directory, JournalFormat.indexName s.FirstLsn)) s.Handle s.FirstLsn s.Table s.DurableEnd

    /// Heals a segment whose read through <paramref name="table"/> found damage (Segment.Heal); a
    /// replaced table gets its index rewritten.
    let heal (segment: Segment) (table: OffsetTable) =
        match segment.Heal(table, fun () -> SegmentFiles.rewalk segment.Handle segment.FirstLsn segment.DurableEnd segment.Count) with
        | Replaced ->
            SegmentFiles.writeIndex (Path.Combine(directory, JournalFormat.indexName segment.FirstLsn)) segment.Handle segment.FirstLsn segment.Table segment.DurableEnd
            true
        | Retry -> true
        | Failed -> false

    /// Whether an exception is damage a journal read found (not one a visitor raised).
    let isDamage (ex: exn) =
        match ex with
        | :? InvalidDataException as d -> (JournalDamage.tryLocation d).IsSome
        | _ -> false

    do if segmentList.Count > 0 then openPending segmentList.[segmentList.Count - 1] |> ignore

    /// What opening the journal found.
    member _.Recovery = report
    member _.Directory = directory
    /// The last LSN appended, committed or not.
    member _.LastLsn = Volatile.Read &lastLsn
    /// The last LSN made durable.
    member _.DurableLsn = Volatile.Read &durable
    /// Commit calls, and the flushes they needed (fewer under concurrency: group commit).
    member _.Commits = Interlocked.Read &commits
    member _.Flushes = Interlocked.Read &flushes

    /// Buffers a record; returns its LSN. Not durable until a Commit covers it.
    member _.Append(kind: uint32, payload: ReadOnlySpan<byte>) : uint64 =
        if payload.Length > JournalFormat.MaxPayload then
            raise (ArgumentOutOfRangeException(nameof payload, payload.Length, $"A record holds at most %d{JournalFormat.MaxPayload} bytes"))
        let padded = JournalFormat.paddedSize payload.Length
        Monitor.Enter writeLock
        try
            ensureHealthy ()
            let segment = active ()
            if segment.Reserved > int64 JournalFormat.SegmentHeaderSize && segment.Reserved + int64 padded > options.SegmentBytes then
                createSegment (lastLsn + 1UL)
            let owner = active ()
            let p = pending.[pending.Count - 1]
            if p.Buffer.Length - p.Length < padded then
                let wanted = max (int64 p.Length + int64 padded) (2L * int64 p.Buffer.Length)
                let grown = pool.Rent(int (min wanted (int64 Array.MaxLength)))
                Buffer.BlockCopy(p.Buffer, 0, grown, 0, p.Length)
                if p.Buffer.Length > 0 then pool.Return p.Buffer
                p.Buffer <- grown
            let lsn = lastLsn + 1UL
            JournalFormat.writeRecord (Span(p.Buffer, p.Length, padded)) lsn kind payload |> ignore
            owner.Table.Add(int owner.Reserved)
            p.Length <- p.Length + padded
            owner.Reserved <- owner.Reserved + int64 padded
            Volatile.Write(&lastLsn, lsn)
            lsn
        finally
            Monitor.Exit writeLock

    /// Makes every record appended so far durable; returns the durable LSN. Concurrent callers
    /// share flushes: one leader writes and flushes for everyone waiting. Sealed segments whose
    /// records became durable get their index written after the commit is durable.
    member _.Commit() : uint64 =
        Interlocked.Increment &commits |> ignore
        let target = lock writeLock (fun () -> ensureHealthy (); lastLsn)
        if Volatile.Read &durable < target then
            lock flushLock (fun () ->
                if Volatile.Read &durable < target then
                    let struct (work, newSegments, upto) =
                        lock writeLock (fun () ->
                            ensureHealthy ()
                            let work = pending.ToArray()
                            pending.Clear()
                            openPending (active ()) |> ignore
                            let newSegments = created
                            created <- List<Segment>()
                            struct (work, newSegments, lastLsn))
                    try
                        try
                            let touched = SortedDictionary<uint64, Segment>()
                            for p in work do
                                if p.Length > 0 then
                                    RandomAccess.Write(p.Segment.Handle, ReadOnlySpan(p.Buffer, 0, p.Length), p.Offset)
                                    touched.[p.Segment.FirstLsn] <- p.Segment
                            for s in newSegments do touched.[s.FirstLsn] <- s
                            for s in touched.Values do RandomAccess.FlushToDisk s.Handle
                            if newSegments.Count > 0 then Durable.syncDirectory directory
                            let next = generation + 1UL
                            let slot = Array.zeroCreate<byte> JournalFormat.CommitSlotSize
                            JournalFormat.writeCommitSlot (Span slot) next upto
                            RandomAccess.Write(commitHandle, ReadOnlySpan slot, int64 (next % 2UL) * int64 JournalFormat.CommitSlotStride)
                            RandomAccess.FlushToDisk commitHandle
                            generation <- next
                            lock writeLock (fun () ->
                                for p in work do
                                    if p.Length > 0 then p.Segment.DurableEnd <- p.Offset + int64 p.Length)
                            Interlocked.Increment &flushes |> ignore
                            Volatile.Write(&durable, upto)
                        with ex ->
                            lock writeLock (fun () -> failed <- Some ex)
                            reraise ()
                    finally
                        for p in work do
                            if p.Buffer.Length > 0 then pool.Return p.Buffer)
        let reached = Volatile.Read &durable
        writeIndexes reached
        reached

    /// Calls <paramref name="visitor"/> for every committed record from <paramref name="fromLsn"/>
    /// on, in order, until it returns false. Records are read in large sequential blocks and each
    /// one's length and checksum are verified.
    member _.Scan(fromLsn: uint64, visitor: RecordVisitor) =
        let last = Volatile.Read &durable
        let segments = Volatile.Read &published
        let mutable lsn = max 1UL fromLsn
        let mutable buffer = pool.Rent(1 <<< 20)
        try
            let mutable go = true
            while go && lsn <= last do
                let segment = segmentOf segments lsn
                let table = segment.Table
                // Damage a visitor meets (reading other records) is its own, never a reason to heal.
                let mutable visiting = false
                try
                    let mutable i = int (lsn - segment.FirstLsn)
                    let start = table.Get i
                    let limit = segment.DurableEnd
                    let fill = int (min (int64 buffer.Length) (limit - start))
                    readExactly segment start (Span(buffer, 0, fill))
                    // The current record's offset; the next one's is carried over, one lookup per record.
                    let mutable offset = start
                    let mutable inBlock = true
                    while go && inBlock && lsn <= last do
                        let at = int (offset - start)
                        if at + JournalFormat.RecordHeaderSize > fill then
                            if at = 0 then raise (damaged segment offset lsn)
                            inBlock <- false
                        else
                            let next = nextOffset table i
                            let size = boundedSize (ReadOnlySpan(buffer, at, JournalFormat.RecordHeaderSize)) lsn last offset next limit
                            if size < 0L then raise (damaged segment offset lsn)
                            elif int64 at + size > int64 fill then
                                // The record does not fit what is left of the block: refill from it,
                                // with a block of its own when it is larger than a whole block.
                                if at = 0 then
                                    pool.Return buffer
                                    buffer <- Array.Empty<byte>()
                                    buffer <- pool.Rent(int size)
                                inBlock <- false
                            else
                                match JournalFormat.probeRecord (ReadOnlySpan(buffer, at, int size)) lsn with
                                | JournalFormat.Intact(kind, length, padded) when int64 padded = size ->
                                    visiting <- true
                                    go <- visitor.Visit(lsn, kind, ReadOnlySpan(buffer, at + JournalFormat.RecordHeaderSize, length))
                                    visiting <- false
                                    lsn <- lsn + 1UL
                                    i <- i + 1
                                    // A record without a successor in this segment ends it: the next
                                    // one, if any, opens another segment.
                                    if next < 0L then inBlock <- false else offset <- next
                                | _ -> raise (damaged segment offset lsn)
                // The failing record was not visited yet: after healing, the scan reads on from it.
                with ex when not visiting && isDamage ex && heal segment table -> ()
        finally
            if buffer.Length > 0 then pool.Return buffer

    /// The kind and payload of committed record <paramref name="lsn"/> (length and checksum
    /// verified). One read when the next record's offset is known, which bounds this one exactly.
    member _.Read(lsn: uint64) : struct (uint32 * byte[]) =
        let last = Volatile.Read &durable
        if lsn = 0UL || lsn > last then
            raise (ArgumentOutOfRangeException(nameof lsn, lsn, "Only committed records can be read"))
        let segments = Volatile.Read &published
        let segment = segmentOf segments lsn
        let readThrough (table: OffsetTable) =
            let i = int (lsn - segment.FirstLsn)
            let offset = table.Get i
            let next = nextOffset table i
            let limit = segment.DurableEnd
            // The whole record when its end is known; else a first window its header usually fits in.
            let window = if next >= 0L then next - offset else min (limit - offset) 4096L
            if window < int64 JournalFormat.RecordHeaderSize || window > int64 (JournalFormat.paddedSize JournalFormat.MaxPayload) then
                raise (damaged segment offset lsn)
            let mutable bytes = pool.Rent(int window)
            try
                readExactly segment offset (Span(bytes, 0, int window))
                let size = boundedSize (ReadOnlySpan(bytes, 0, JournalFormat.RecordHeaderSize)) lsn last offset next limit
                if size < 0L then raise (damaged segment offset lsn)
                if size > window then
                    let whole = pool.Rent(int size)
                    Buffer.BlockCopy(bytes, 0, whole, 0, int window)
                    let first = bytes
                    bytes <- whole
                    pool.Return first
                    readExactly segment (offset + window) (Span(bytes, int window, int (size - window)))
                match JournalFormat.probeRecord (ReadOnlySpan(bytes, 0, int size)) lsn with
                | JournalFormat.Intact(kind, length, padded) when int64 padded = size ->
                    struct (kind, ReadOnlySpan(bytes, JournalFormat.RecordHeaderSize, length).ToArray())
                | _ -> raise (damaged segment offset lsn)
            finally
                pool.Return bytes
        let table = segment.Table
        try readThrough table
        with ex when isDamage ex && heal segment table -> readThrough segment.Table

    /// Reads and verifies every committed record (checksum, LSN, and that each record ends where
    /// the next begins): the check opening does not make on sealed segments. Each record is also
    /// passed to <paramref name="check"/>, whose false stops the verification (the caller keeps what
    /// it found). Returns where the first damage is.
    member this.Verify(check: RecordVisitor) : Result<unit, JournalError> = this.Verify(1UL, check)

    /// Verify from <paramref name="fromLsn"/> on.
    member this.Verify(fromLsn: uint64, check: RecordVisitor) : Result<unit, JournalError> =
        try
            this.Scan(fromLsn, check)
            Ok()
        with
        | :? InvalidDataException as ex when isDamage ex ->
            match JournalDamage.tryLocation ex with
            | ValueSome(struct (path, offset)) -> Error(Corrupt(path, offset, ex.Message))
            | ValueNone -> Error(Corrupt(directory, 0L, ex.Message))
        | :? IOException as ex -> Error(Unreadable(directory, ex.Message))
        | :? UnauthorizedAccessException as ex -> Error(Unreadable(directory, ex.Message))

    /// Verify with no check of its own.
    member this.Verify() : Result<unit, JournalError> =
        this.Verify { new RecordVisitor() with member _.Visit(_, _, _) = true }

    member private _.StartFirstSegment() =
        lock writeLock (fun () -> createSegment (lastLsn + 1UL))
        // The new segment's header and its directory entry are durable before anything goes in.
        lock flushLock (fun () ->
            lock writeLock (fun () ->
                for s in created do RandomAccess.FlushToDisk s.Handle
                created.Clear())
            Durable.syncDirectory directory)

    /// Opens the journal in <paramref name="directory"/>, creating an empty one when the directory
    /// holds none. The caller owns the directory (see DirectoryClaim).
    static member Open(directory: string, ?options: JournalOptions) : Result<Journal, JournalError> =
        let options = defaultArg options JournalOptions.Default
        if options.SegmentBytes < int64 (JournalFormat.SegmentHeaderSize + JournalFormat.RecordHeaderSize)
           || options.SegmentBytes > JournalFormat.MaxSegmentBytes then
            raise (ArgumentOutOfRangeException(nameof options, options.SegmentBytes, $"Segments hold between one record and %d{JournalFormat.MaxSegmentBytes} bytes"))
        let handles = List<SafeFileHandle>()
        let closeAll () = for h in handles do h.Dispose()
        try
            let dir = Durable.createDirectory directory
            // Temporary files of index writes and file replacements a crash left behind.
            for t in Directory.GetFiles(dir, "*.tmp") do File.Delete t
            let commitPath = Path.Combine(dir, JournalFormat.CommitFileName)
            let files =
                Directory.GetFiles dir
                |> Array.choose (fun p ->
                    match JournalFormat.tryParseSegmentName (Path.GetFileName p) with
                    | ValueSome lsn -> Some(struct (lsn, p))
                    | ValueNone -> None)
                |> Array.sortBy (fun (struct (lsn, _)) -> lsn)
            if not (File.Exists commitPath) && files.Length > 0 then
                Error(Corrupt(commitPath, 0L, "the commit file is missing but segments exist"))
            else
                if not (File.Exists commitPath) then
                    let initial = Array.zeroCreate<byte> (JournalFormat.CommitSlotStride + JournalFormat.CommitSlotSize)
                    JournalFormat.writeCommitSlot (Span initial) 0UL 0UL
                    Durable.replaceFile commitPath (ReadOnlySpan initial)
                let commitHandle = File.OpenHandle(commitPath, FileMode.Open, FileAccess.ReadWrite, FileShare.Read)
                handles.Add commitHandle
                let readSlot (i: int) =
                    let slot = Array.zeroCreate<byte> JournalFormat.CommitSlotSize
                    let n = RandomAccess.Read(commitHandle, Span slot, int64 (i * JournalFormat.CommitSlotStride))
                    if n = slot.Length then JournalFormat.tryReadCommitSlot (ReadOnlySpan slot) else ValueNone
                let best =
                    match readSlot 0, readSlot 1 with
                    | ValueSome(struct (g0, c0)), ValueSome(struct (g1, c1)) -> ValueSome(if g1 > g0 then struct (g1, c1) else struct (g0, c0))
                    | ValueSome s, ValueNone
                    | ValueNone, ValueSome s -> ValueSome s
                    | ValueNone, ValueNone -> ValueNone
                match best with
                | ValueNone ->
                    closeAll ()
                    Error(Corrupt(commitPath, 0L, "no intact commit slot"))
                | ValueSome(struct (generation, committed)) ->
                    // The slot just read may still be only in the page cache (a crash between its
                    // write and its flush): make it durable before anything is served or cut by it.
                    RandomAccess.FlushToDisk commitHandle
                    // Segments starting after the committed LSN hold only records of commits that
                    // never returned; the last one starting at or before it holds the committed end.
                    let kept = files |> Array.filter (fun (struct (first, _)) -> first <= committed)
                    let segments = List<Segment>()
                    let mutable expected = 1UL
                    let mutable error = None
                    let mutable cutBytes = 0L
                    let mutable indexed = 0
                    let mutable walked = 0L
                    let toIndex = List<Segment>()
                    let mutable i = 0
                    while error.IsNone && i < kept.Length do
                        let struct (first, path) = kept.[i]
                        let indexPath = Path.ChangeExtension(path, ".idx")
                        if first <> expected then
                            error <- Some(Corrupt(path, 0L, $"the segment starts at LSN %d{first}, expected %d{expected}"))
                        else
                            let handle = File.OpenHandle(path, FileMode.Open, FileAccess.ReadWrite, FileShare.Read)
                            handles.Add handle
                            let length = RandomAccess.GetLength handle
                            let header = Array.zeroCreate<byte> JournalFormat.SegmentHeaderSize
                            let got = if length >= int64 header.Length then SegmentFiles.readFull handle (Span header) 0L else 0
                            match (if got = header.Length then JournalFormat.tryReadSegmentHeader (ReadOnlySpan header) else ValueNone) with
                            | ValueSome(struct (headerFirst, _)) when headerFirst = first && length <= int64 Int32.MaxValue ->
                                let last = i = kept.Length - 1
                                // An index is used only for a sealed segment, and only when its count
                                // chains to the next segment's first LSN; otherwise the segment is walked.
                                let indexCount =
                                    if last then ValueNone
                                    else
                                        let struct (nextFirst, _) = kept.[i + 1]
                                        match SegmentFiles.tryIndexCount indexPath handle first length with
                                        | ValueSome count when first + uint64 count = nextFirst -> ValueSome count
                                        | _ -> ValueNone
                                match indexCount with
                                | ValueSome count ->
                                    // A sealed segment with a valid index: its table loads on first use.
                                    let loader () =
                                        match SegmentFiles.tryLoadIndex indexPath handle first length with
                                        | ValueSome t when t.Count = count -> t
                                        | _ ->
                                            match SegmentFiles.rewalk handle first length count with
                                            | ValueSome t ->
                                                SegmentFiles.writeIndex indexPath handle first t length
                                                t
                                            | ValueNone ->
                                                raise (JournalDamage.create path 0L $"Journal segment '%s{path}' does not hold the %d{count} records its index states")
                                    let segment = Segment(path, first, segments.Count, handle, Lazy<OffsetTable>(loader, LazyThreadSafetyMode.PublicationOnly), count, true)
                                    segment.Reserved <- length
                                    segment.DurableEnd <- length
                                    segments.Add segment
                                    expected <- first + uint64 count
                                    indexed <- indexed + 1
                                | ValueNone ->
                                    // The last segment, or a sealed one without a valid index: walk it.
                                    walked <- walked + length
                                    let struct (table, finish, ending) = SegmentFiles.walk handle first length committed
                                    let reachedCommitted = first + uint64 table.Count - 1UL = committed
                                    match ending with
                                    | SegmentFiles.Broken reason ->
                                        error <- Some(Corrupt(path, finish, $"%s{reason}, but the commit file vouches for LSN %d{committed}"))
                                    | _ when last && not reachedCommitted ->
                                        error <- Some(Corrupt(path, finish, $"the segment ends at LSN %d{first + uint64 table.Count - 1UL}, but the commit file vouches for LSN %d{committed}"))
                                    | _ when not last && finish <> length ->
                                        error <- Some(Corrupt(path, finish, "the sealed segment does not end with its last record"))
                                    | _ ->
                                        let segment = Segment(path, first, segments.Count, handle, Lazy<OffsetTable>.CreateFromValue table, table.Count, false)
                                        if last then
                                            // The tail of a commit that never returned is cut; the
                                            // segment is active again, so an index of it is stale.
                                            if finish < length then
                                                cutBytes <- cutBytes + (length - finish)
                                                RandomAccess.SetLength(handle, finish)
                                                RandomAccess.FlushToDisk handle
                                            if File.Exists indexPath then File.Delete indexPath
                                        elif table.Count > 0 then toIndex.Add segment
                                        segment.Reserved <- finish
                                        segment.DurableEnd <- finish
                                        segments.Add segment
                                        expected <- first + uint64 table.Count
                            | _ ->
                                error <- Some(Corrupt(path, 0L, "the segment header is damaged"))
                        i <- i + 1
                    match error with
                    | Some e ->
                        closeAll ()
                        Error e
                    | None ->
                        if expected - 1UL < committed then
                            closeAll ()
                            Error(Corrupt(dir, 0L, $"the commit file vouches for LSN %d{committed} but the segments end at LSN %d{expected - 1UL}"))
                        else
                            let mutable dropped = 0
                            for struct (first, path) in files do
                                if first > committed then
                                    // The index first: a crash in between leaves no index without its segment.
                                    let indexPath = Path.ChangeExtension(path, ".idx")
                                    if File.Exists indexPath then File.Delete indexPath
                                    cutBytes <- cutBytes + FileInfo(path).Length
                                    File.Delete path
                                    dropped <- dropped + 1
                            if dropped > 0 then Durable.syncDirectory dir
                            // Sealed segments that had to be walked get their index back.
                            for s in toIndex do
                                SegmentFiles.writeIndex (Path.ChangeExtension(s.Path, ".idx")) s.Handle s.FirstLsn s.Table s.DurableEnd
                            let report =
                                { Segments = segments.Count
                                  Records = committed
                                  DiscardedBytes = cutBytes
                                  DiscardedSegments = dropped
                                  IndexedSegments = indexed
                                  WalkedBytes = walked }
                            let journal = new Journal(dir, options, segments, commitHandle, generation, committed, report)
                            if segments.Count = 0 then
                                try journal.StartFirstSegment()
                                with _ ->
                                    (journal :> IDisposable).Dispose()
                                    reraise ()
                            Ok journal
        with
        | :? IOException as ex ->
            closeAll ()
            Error(Unreadable(directory, ex.Message))
        | :? UnauthorizedAccessException as ex ->
            closeAll ()
            Error(Unreadable(directory, ex.Message))

    interface IDisposable with
        member _.Dispose() =
            // An in-flight commit finishes first.
            lock flushLock (fun () ->
                lock writeLock (fun () ->
                    if not disposed then
                        disposed <- true
                        for p in pending do
                            if p.Buffer.Length > 0 then pool.Return p.Buffer
                        pending.Clear()
                        for s in segmentList do s.Handle.Dispose()
                        commitHandle.Dispose()))
