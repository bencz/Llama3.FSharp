namespace Llama3.Storage

open System
open System.Buffers
open System.Collections.Generic
open System.IO
open System.Threading
open Microsoft.Win32.SafeHandles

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
            Durable.removeTemporaries dir
            match Recovery.recover dir handles with
            | Error e ->
                closeAll ()
                Error e
            | Ok r ->
                let journal = new Journal(dir, options, r.Segments, r.CommitHandle, r.Generation, r.Committed, r.Report)
                if r.Segments.Count = 0 then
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
