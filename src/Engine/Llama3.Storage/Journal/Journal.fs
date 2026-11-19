namespace Llama3.Storage

open System
open System.Buffers
open System.Buffers.Binary
open System.Collections.Generic
open System.IO
open System.Threading
open Microsoft.Win32.SafeHandles

type JournalOptions =
    { /// A segment is closed once the next record would take it past this size (a record larger
      /// than a whole segment gets a segment of its own). At most JournalFormat.MaxSegmentBytes.
      SegmentBytes: int64 }

    static member Default = { SegmentBytes = 64L <<< 20 }

/// Why a journal could not be opened. A journal in error is left exactly as it was found.
type JournalError =
    /// Committed data is damaged or missing: the file, the byte offset and what was found.
    | Corrupt of file: string * offset: int64 * reason: string
    | Unreadable of path: string * reason: string

/// What opening a journal found.
type RecoveryReport =
    { /// Segments found on disk and kept (0 when the journal started empty).
      Segments: int
      /// The committed records (the LSN the commit file vouches for).
      Records: uint64
      /// Bytes past the committed LSN, written by a commit that never completed, cut from the end.
      DiscardedBytes: int64
      DiscardedSegments: int }

/// Receives records in LSN order; returning false stops the scan.
[<AbstractClass>]
type RecordVisitor() =
    abstract Visit: lsn: uint64 * kind: uint32 * payload: ReadOnlySpan<byte> -> bool

[<Sealed>]
type internal Segment(path: string, firstLsn: uint64, ordinal: int, handle: SafeFileHandle) =
    member _.Path = path
    member _.FirstLsn = firstLsn
    member _.Ordinal = ordinal
    member _.Handle = handle
    /// Bytes assigned to records, written or still pending (writer only).
    member val Reserved = 0L with get, set
    /// End of the last committed record: readers never look past it.
    member val DurableEnd = 0L with get, set

[<Sealed>]
type internal Pending(segment: Segment, offset: int64) =
    member _.Segment = segment
    member _.Offset = offset
    member val Buffer: byte[] = Array.Empty<byte>() with get, set
    member val Length = 0 with get, set

/// Where each record lives: segment ordinal (33 bits) and byte offset (31 bits: segments stay below
/// 2 GiB) packed in a word, in chunks that never move. One writer adds; readers index entries below
/// the published count without locks: the chunk table is replaced, never resized in place, and
/// published with a release write.
[<Sealed>]
type internal LocationIndex() =
    static let chunkBits = 16
    static let chunkSize = 1 <<< chunkBits
    static let offsetBits = 31
    let mutable chunks: uint64[][] = Array.Empty<uint64[]>()
    let mutable count = 0L

    member _.Add(ordinal: int, offset: int64) =
        let c = int (count >>> chunkBits)
        if c = chunks.Length then
            let grown = Array.zeroCreate<uint64[]> (max 4 (2 * chunks.Length))
            Array.blit chunks 0 grown 0 chunks.Length
            Volatile.Write(&chunks, grown)
        if isNull chunks.[c] then chunks.[c] <- Array.zeroCreate chunkSize
        chunks.[c].[int (count &&& int64 (chunkSize - 1))] <- (uint64 ordinal <<< offsetBits) ||| uint64 offset
        Volatile.Write(&count, count + 1L)

    member _.Count = Volatile.Read &count

    /// Location of record <paramref name="index"/> (0-based, below Count).
    member _.Get(index: int64) =
        let table = Volatile.Read &chunks
        let packed = table.[int (index >>> chunkBits)].[int (index &&& int64 (chunkSize - 1))]
        struct (int (packed >>> offsetBits), int64 (packed &&& ((1UL <<< offsetBits) - 1UL)))

/// An append-only, crash-safe log of typed records: the one source of truth a store is built on.
///
/// Durability: Append only buffers; Commit makes everything appended so far durable (group
/// commit: concurrent committers share one flush). A commit writes the records, flushes every
/// segment it touched, flushes the directory when a segment was created, and last writes and
/// flushes the commit slot naming the last LSN; it returns only then. Opening keeps exactly the
/// records the commit file vouches for: anything after them was written by a commit that never
/// returned and is cut; anything missing or damaged at or before them is corruption, reported with
/// nothing on disk changed.
///
/// Thread safety: every member may be called from any thread. Reads see committed records only and
/// verify each record's checksum, so damage that appears on disk after opening is reported, not
/// returned. A failed write poisons the journal: it accepts nothing more, so no hole is left.
[<Sealed>]
type Journal private (directory: string, options: JournalOptions, segmentList: List<Segment>, index: LocationIndex, commitHandle: SafeFileHandle, generation0: uint64, lastLsn0: uint64, report: RecoveryReport) =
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
        let segment = Segment(path, firstLsn, segmentList.Count, handle)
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
            if n = 0 then raise (InvalidDataException $"Journal segment '%s{segment.Path}' ends before offset %d{offset + int64 dest.Length}")
            got <- got + n

    /// Where the record after <paramref name="lsn"/> starts when it is indexed in the same segment
    /// (<paramref name="ordinal"/>), else -1. Every committed record is indexed before its commit,
    /// so for a committed record below the last one this finds the next unless it opens a segment.
    let nextOffset (lsn: uint64) (ordinal: int) (indexed: int64) =
        if int64 lsn < indexed then
            let struct (nextOrdinal, next) = index.Get(int64 lsn)
            if nextOrdinal = ordinal then next else -1L
        else -1L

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
        InvalidDataException $"Journal record %d{lsn} in '%s{segment.Path}' at offset %d{offset} is damaged on disk"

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
            index.Add(owner.Ordinal, owner.Reserved)
            p.Length <- p.Length + padded
            owner.Reserved <- owner.Reserved + int64 padded
            Volatile.Write(&lastLsn, lsn)
            lsn
        finally
            Monitor.Exit writeLock

    /// Makes every record appended so far durable; returns the durable LSN. Concurrent callers
    /// share flushes: one leader writes and flushes for everyone waiting.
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
                            let touched = SortedDictionary<int, Segment>()
                            for p in work do
                                if p.Length > 0 then
                                    RandomAccess.Write(p.Segment.Handle, ReadOnlySpan(p.Buffer, 0, p.Length), p.Offset)
                                    touched.[p.Segment.Ordinal] <- p.Segment
                            for s in newSegments do touched.[s.Ordinal] <- s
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
        Volatile.Read &durable

    /// Calls <paramref name="visitor"/> for every committed record from <paramref name="fromLsn"/>
    /// on, in order, until it returns false. Records are read in large sequential blocks and each
    /// one's length and checksum are verified.
    member _.Scan(fromLsn: uint64, visitor: RecordVisitor) =
        let last = Volatile.Read &durable
        let segments = Volatile.Read &published
        // Read after the durable LSN: covers every committed record.
        let indexed = index.Count
        let mutable lsn = max 1UL fromLsn
        let mutable buffer = pool.Rent(1 <<< 20)
        try
            let mutable go = true
            while go && lsn <= last do
                let struct (ordinal, start) = index.Get(int64 (lsn - 1UL))
                let segment = segments.[ordinal]
                let limit = segment.DurableEnd
                let fill = int (min (int64 buffer.Length) (limit - start))
                readExactly segment start (Span(buffer, 0, fill))
                // The current record's offset; the next one's is carried over, one index lookup per record.
                let mutable offset = start
                let mutable inBlock = true
                while go && inBlock && lsn <= last do
                    let at = int (offset - start)
                    if at + JournalFormat.RecordHeaderSize > fill then
                        if at = 0 then raise (damaged segment offset lsn)
                        inBlock <- false
                    else
                        let next = nextOffset lsn ordinal indexed
                        let size = boundedSize (ReadOnlySpan(buffer, at, JournalFormat.RecordHeaderSize)) lsn last offset next limit
                        if size < 0L then raise (damaged segment offset lsn)
                        elif int64 at + size > int64 fill then
                            // The record does not fit what is left of the block: refill from it, with
                            // a block of its own when it is larger than a whole block.
                            if at = 0 then
                                pool.Return buffer
                                buffer <- Array.Empty<byte>()
                                buffer <- pool.Rent(int size)
                            inBlock <- false
                        else
                            match JournalFormat.probeRecord (ReadOnlySpan(buffer, at, int size)) lsn with
                            | JournalFormat.Intact(kind, length, padded) when int64 padded = size ->
                                go <- visitor.Visit(lsn, kind, ReadOnlySpan(buffer, at + JournalFormat.RecordHeaderSize, length))
                                lsn <- lsn + 1UL
                                // A record without a successor in this segment ends it: the next one,
                                // if any, opens another segment.
                                if next < 0L then inBlock <- false else offset <- next
                            | _ -> raise (damaged segment offset lsn)
        finally
            if buffer.Length > 0 then pool.Return buffer

    /// The kind and payload of committed record <paramref name="lsn"/> (length and checksum
    /// verified). One read when the next record's offset is known, which bounds this one exactly.
    member _.Read(lsn: uint64) : struct (uint32 * byte[]) =
        let last = Volatile.Read &durable
        if lsn = 0UL || lsn > last then
            raise (ArgumentOutOfRangeException(nameof lsn, lsn, "Only committed records can be read"))
        let segments = Volatile.Read &published
        let struct (ordinal, offset) = index.Get(int64 (lsn - 1UL))
        let segment = segments.[ordinal]
        let next = nextOffset lsn ordinal index.Count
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
                    let segments = List<Segment>()
                    let index = LocationIndex()
                    let mutable expected = 1UL
                    let mutable error = None
                    let mutable tailFrom = files.Length
                    let mutable cutBytes = 0L
                    let mutable buffer = Array.zeroCreate<byte> (4 <<< 20)
                    let mutable i = 0
                    while error.IsNone && i < tailFrom do
                        let struct (nameLsn, path) = files.[i]
                        if expected > committed then
                            // Everything from here on was written after the last commit returned.
                            tailFrom <- i
                        elif nameLsn <> expected then
                            error <- Some(Corrupt(path, 0L, $"the segment starts at LSN %d{nameLsn}, expected %d{expected}"))
                        else
                            let handle = File.OpenHandle(path, FileMode.Open, FileAccess.ReadWrite, FileShare.Read)
                            handles.Add handle
                            let length = RandomAccess.GetLength handle
                            let header = Array.zeroCreate<byte> JournalFormat.SegmentHeaderSize
                            let got = if length >= int64 header.Length then RandomAccess.Read(handle, Span header, 0L) else 0
                            match (if got = header.Length then JournalFormat.tryReadSegmentHeader (ReadOnlySpan header) else ValueNone) with
                            | ValueSome(struct (first, _)) when first = nameLsn && length <= int64 Int32.MaxValue ->
                                let segment = Segment(path, nameLsn, segments.Count, handle)
                                segments.Add segment
                                // Walk the records in blocks; a record may cross a block boundary.
                                let mutable offset = int64 JournalFormat.SegmentHeaderSize
                                let mutable walking = true
                                while walking && error.IsNone do
                                    if expected > committed then
                                        // The tail of a commit that never returned: cut it.
                                        cutBytes <- cutBytes + (length - offset)
                                        if length > offset then
                                            RandomAccess.SetLength(handle, offset)
                                            RandomAccess.FlushToDisk handle
                                        tailFrom <- i + 1
                                        walking <- false
                                    else
                                        let fill = int (min (int64 buffer.Length) (length - offset))
                                        // A read may return fewer bytes than asked (network and
                                        // user-space file systems): read until the block is full.
                                        let mutable read = 0
                                        let mutable more = fill > 0
                                        while more do
                                            let n = RandomAccess.Read(handle, Span(buffer, read, fill - read), offset + int64 read)
                                            read <- read + n
                                            more <- n > 0 && read < fill
                                        let mutable at = 0
                                        let mutable inBlock = read > 0
                                        if read = 0 then
                                            if offset < length then error <- Some(Unreadable(path, "short read"))
                                            walking <- false
                                        while inBlock && expected <= committed do
                                            match JournalFormat.probeRecord (ReadOnlySpan(buffer, at, read - at)) expected with
                                            | JournalFormat.Intact(_, _, padded) when at + padded <= read ->
                                                index.Add(segment.Ordinal, offset + int64 at)
                                                expected <- expected + 1UL
                                                at <- at + padded
                                                if at = read then inBlock <- false
                                            | JournalFormat.Incomplete when offset + int64 read < length ->
                                                // The record continues past the block: read again from
                                                // it, in a block large enough for it.
                                                if at = 0 then
                                                    let need = JournalFormat.recordLength (ReadOnlySpan(buffer, 0, JournalFormat.RecordHeaderSize))
                                                    // Checked against the file before anything is
                                                    // allocated for it: a damaged length is corruption.
                                                    if need < JournalFormat.RecordHeaderSize || need - JournalFormat.RecordHeaderSize > JournalFormat.MaxPayload
                                                       || offset + int64 (JournalFormat.paddedSize (need - JournalFormat.RecordHeaderSize)) > length then
                                                        error <- Some(Corrupt(path, offset, $"record %d{expected} states a length that does not fit its segment"))
                                                    else buffer <- Array.zeroCreate (JournalFormat.paddedSize (need - JournalFormat.RecordHeaderSize))
                                                inBlock <- false
                                            | _ ->
                                                error <- Some(Corrupt(path, offset + int64 at, $"record %d{expected} is damaged or cut, but the commit file vouches for LSN %d{committed}"))
                                                inBlock <- false
                                        offset <- offset + int64 at
                                        if offset >= length && expected <= committed then walking <- false
                                segment.Reserved <- RandomAccess.GetLength handle
                                segment.DurableEnd <- segment.Reserved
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
                            // Segments after the cut hold only records of commits that never returned.
                            let mutable dropped = 0
                            for j in tailFrom .. files.Length - 1 do
                                let struct (_, path) = files.[j]
                                cutBytes <- cutBytes + FileInfo(path).Length
                                File.Delete path
                                dropped <- dropped + 1
                            if dropped > 0 then Durable.syncDirectory dir
                            let report = { Segments = segments.Count; Records = committed; DiscardedBytes = cutBytes; DiscardedSegments = dropped }
                            let journal = new Journal(dir, options, segments, index, commitHandle, generation, committed, report)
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
