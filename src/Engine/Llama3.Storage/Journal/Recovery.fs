namespace Llama3.Storage

open System
open System.Collections.Generic
open System.IO
open System.Threading
open Microsoft.Win32.SafeHandles

/// A journal directory brought back at opening: the newest intact commit slot (made durable before
/// anything is served or cut by it), then the segments up to the committed LSN in order (a sealed
/// segment through its index when the index's count chains to the next segment's first LSN, the
/// last one and sealed ones without a valid index walked), the tail of commits that never returned
/// cut from the last segment, segments starting after the committed LSN removed (each index before
/// its segment), and walked sealed segments indexed again. Any inconsistency is corruption,
/// reported before anything committed is changed.
module internal Recovery =

    /// What a recovery hands to the journal.
    [<NoEquality; NoComparison>]
    type Recovered =
        { Segments: List<Segment>
          CommitHandle: SafeFileHandle
          Generation: uint64
          Committed: uint64
          Report: RecoveryReport }

    /// The state of a recovery as it goes through the segments.
    [<Sealed>]
    type private Progress() =
        member val Segments = List<Segment>()
        /// Sealed segments walked: their index is written again once recovery succeeded.
        member val ToIndex = List<Segment>()
        /// The first LSN the next segment must start at.
        member val Expected = 1UL with get, set
        member val CutBytes = 0L with get, set
        member val Indexed = 0 with get, set
        member val Walked = 0L with get, set

    /// The segment files of <paramref name="dir"/>, by first LSN.
    let private segmentFiles (dir: string) =
        Directory.GetFiles dir
        |> Array.choose (fun p ->
            match JournalFormat.tryParseSegmentName (Path.GetFileName p) with
            | ValueSome lsn -> Some(struct (lsn, p))
            | ValueNone -> None)
        |> Array.sortBy (fun (struct (lsn, _)) -> lsn)

    /// Opens the commit file (created with an empty commit when missing) and reads its newest
    /// intact slot: the handle (added to <paramref name="handles"/>), the generation and the
    /// committed LSN.
    let private openCommit (commitPath: string) (handles: List<SafeFileHandle>) =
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
        | ValueNone -> Error(Corrupt(commitPath, 0L, "no intact commit slot"))
        | ValueSome(struct (generation, committed)) ->
            // The slot just read may still be only in the page cache (a crash between its write
            // and its flush): make it durable before anything is served or cut by it.
            RandomAccess.FlushToDisk commitHandle
            Ok(struct (commitHandle, generation, committed))

    /// A sealed segment with a valid index of <paramref name="count"/> records: its table loads on
    /// first use (from the index, else walked again and indexed).
    let private addIndexed (p: Progress) (handle: SafeFileHandle) (path: string) (indexPath: string) (first: uint64) (length: int64) (count: int) =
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
        let segment = Segment(path, first, p.Segments.Count, handle, Lazy<OffsetTable>(loader, LazyThreadSafetyMode.PublicationOnly), count, true)
        segment.Reserved <- length
        segment.DurableEnd <- length
        p.Segments.Add segment
        p.Expected <- first + uint64 count
        p.Indexed <- p.Indexed + 1

    /// The last segment, or a sealed one without a valid index, walked: the corruption found, if
    /// any. The last one's tail past the committed LSN is cut and its index removed (it is active
    /// again).
    let private addWalked (p: Progress) (handle: SafeFileHandle) (path: string) (indexPath: string) (first: uint64) (length: int64) (last: bool) (committed: uint64) =
        p.Walked <- p.Walked + length
        let struct (table, finish, ending) = SegmentFiles.walk handle first length committed
        let reachedCommitted = first + uint64 table.Count - 1UL = committed
        match ending with
        | SegmentFiles.Broken reason ->
            Some(Corrupt(path, finish, $"%s{reason}, but the commit file vouches for LSN %d{committed}"))
        | _ when last && not reachedCommitted ->
            Some(Corrupt(path, finish, $"the segment ends at LSN %d{first + uint64 table.Count - 1UL}, but the commit file vouches for LSN %d{committed}"))
        | _ when not last && finish <> length ->
            Some(Corrupt(path, finish, "the sealed segment does not end with its last record"))
        | _ ->
            let segment = Segment(path, first, p.Segments.Count, handle, Lazy<OffsetTable>.CreateFromValue table, table.Count, false)
            if last then
                // The tail of a commit that never returned is cut; the segment is active again, so
                // an index of it is stale.
                if finish < length then
                    p.CutBytes <- p.CutBytes + (length - finish)
                    RandomAccess.SetLength(handle, finish)
                    RandomAccess.FlushToDisk handle
                if File.Exists indexPath then File.Delete indexPath
            elif table.Count > 0 then p.ToIndex.Add segment
            segment.Reserved <- finish
            segment.DurableEnd <- finish
            p.Segments.Add segment
            p.Expected <- first + uint64 table.Count
            None

    /// Opens segment <paramref name="i"/> of <paramref name="kept"/> (its handle added to
    /// <paramref name="handles"/>) and adds it: the corruption found, if any.
    let private addSegment (p: Progress) (handles: List<SafeFileHandle>) (kept: struct (uint64 * string)[]) (i: int) (committed: uint64) =
        let struct (first, path) = kept.[i]
        let indexPath = Path.ChangeExtension(path, ".idx")
        if first <> p.Expected then Some(Corrupt(path, 0L, $"the segment starts at LSN %d{first}, expected %d{p.Expected}"))
        else
            let handle = File.OpenHandle(path, FileMode.Open, FileAccess.ReadWrite, FileShare.Read)
            handles.Add handle
            let length = RandomAccess.GetLength handle
            let header = Array.zeroCreate<byte> JournalFormat.SegmentHeaderSize
            let got = if length >= int64 header.Length then SegmentFiles.readFull handle (Span header) 0L else 0
            match (if got = header.Length then JournalFormat.tryReadSegmentHeader (ReadOnlySpan header) else ValueNone) with
            | ValueSome(struct (headerFirst, _)) when headerFirst = first && length <= int64 Int32.MaxValue ->
                let last = i = kept.Length - 1
                // An index is used only for a sealed segment, and only when its count chains to the
                // next segment's first LSN; otherwise the segment is walked.
                let indexCount =
                    if last then ValueNone
                    else
                        let struct (nextFirst, _) = kept.[i + 1]
                        match SegmentFiles.tryIndexCount indexPath handle first length with
                        | ValueSome count when first + uint64 count = nextFirst -> ValueSome count
                        | _ -> ValueNone
                match indexCount with
                | ValueSome count ->
                    addIndexed p handle path indexPath first length count
                    None
                | ValueNone -> addWalked p handle path indexPath first length last committed
            | _ -> Some(Corrupt(path, 0L, "the segment header is damaged"))

    /// Recovers the journal in <paramref name="dir"/> (which exists); every file handle it opens is
    /// added to <paramref name="handles"/>, which the caller closes when it fails.
    let recover (dir: string) (handles: List<SafeFileHandle>) : Result<Recovered, JournalError> =
        let commitPath = Path.Combine(dir, JournalFormat.CommitFileName)
        let files = segmentFiles dir
        if not (File.Exists commitPath) && files.Length > 0 then
            Error(Corrupt(commitPath, 0L, "the commit file is missing but segments exist"))
        else
            match openCommit commitPath handles with
            | Error e -> Error e
            | Ok(struct (commitHandle, generation, committed)) ->
                // Segments starting after the committed LSN hold only records of commits that never
                // returned; the last one starting at or before it holds the committed end.
                let kept = files |> Array.filter (fun (struct (first, _)) -> first <= committed)
                let p = Progress()
                let mutable error = None
                let mutable i = 0
                while error.IsNone && i < kept.Length do
                    error <- addSegment p handles kept i committed
                    i <- i + 1
                match error with
                | Some e -> Error e
                | None when p.Expected - 1UL < committed ->
                    Error(Corrupt(dir, 0L, $"the commit file vouches for LSN %d{committed} but the segments end at LSN %d{p.Expected - 1UL}"))
                | None ->
                    let mutable dropped = 0
                    for struct (first, path) in files do
                        if first > committed then
                            // The index first: a crash in between leaves no index without its
                            // segment.
                            let indexPath = Path.ChangeExtension(path, ".idx")
                            if File.Exists indexPath then File.Delete indexPath
                            p.CutBytes <- p.CutBytes + FileInfo(path).Length
                            File.Delete path
                            dropped <- dropped + 1
                    if dropped > 0 then Durable.syncDirectory dir
                    // Sealed segments that had to be walked get their index back.
                    for s in p.ToIndex do
                        SegmentFiles.writeIndex (Path.ChangeExtension(s.Path, ".idx")) s.Handle s.FirstLsn s.Table s.DurableEnd
                    Ok
                        { Segments = p.Segments
                          CommitHandle = commitHandle
                          Generation = generation
                          Committed = committed
                          Report =
                            { Segments = p.Segments.Count
                              Records = committed
                              DiscardedBytes = p.CutBytes
                              DiscardedSegments = dropped
                              IndexedSegments = p.Indexed
                              WalkedBytes = p.Walked } }
