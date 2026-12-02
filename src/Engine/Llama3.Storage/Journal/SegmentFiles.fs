namespace Llama3.Storage

open System
open System.Buffers
open System.Buffers.Binary
open System.IO
open System.IO.Hashing
open Microsoft.Win32.SafeHandles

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
                        Durable.writeThrough path 1 true (fun stream ->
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
                            stream.Write(header, 0, header.Length))
                    finally
                        ArrayPool<byte>.Shared.Return buffer
        with
        | :? IOException
        | :? UnauthorizedAccessException
        | :? ObjectDisposedException -> ()

    /// A segment's offsets rebuilt by walking it whole: exactly <paramref name="count"/> records
    /// ending at <paramref name="length"/>, or nothing.
    let rewalk (handle: SafeFileHandle) (firstLsn: uint64) (length: int64) (count: int) =
        match walk handle firstLsn length UInt64.MaxValue with
        | struct (t, finish, Ended) when finish = length && t.Count = count -> ValueSome t
        | _ -> ValueNone
