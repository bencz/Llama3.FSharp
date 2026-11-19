namespace Llama3.Storage

open System
open System.Buffers.Binary
open System.IO.Hashing

/// The on-disk layout of a journal (all integers little endian).
///
/// Segment file <c>%016x.seg</c> (named by its first LSN): a 64-byte header, then records, each
/// starting at a multiple of 8. Header: magic u64, version u32, header size u32, first LSN u64,
/// segment ordinal u64, creation time (unix ms) i64, 20 reserved zero bytes, CRC-32 of bytes
/// 0..59 at 60.
///
/// Record: CRC-32 u32, length u32 (header plus payload, before padding), kind u32, flags u32
/// (zero), LSN u64, then the payload and zero padding to the next multiple of 8. The CRC covers
/// every byte after it up to the end of the payload (length, kind, LSN, payload), so a record cannot
/// be cut, lengthened, renumbered or moved without detection.
///
/// Commit file <c>commit</c>: two 32-byte slots written alternately, each at the start of its own
/// 4 KiB block (a torn block write can damage one slot, never both). Slot: magic u64, generation
/// u64, committed LSN u64, reserved u32, CRC-32 of bytes 0..27 at 28. The slot with the highest
/// valid generation holds the last LSN made durable.
///
/// Segment index file <c>%016x.idx</c> (named like its segment): a cache of where each record of a
/// sealed segment starts, so opening never reads a sealed segment. A 64-byte header: magic u64,
/// version u32, first LSN u64 at 16, record count u64 at 24, the segment length it describes u64 at
/// 32, CRC-32 of the offsets u32 at 40, the last record's offset u32 at 44 and its first 8 bytes
/// (its CRC and length) at 48, CRC-32 of bytes 0..59 at 60; then one u32 offset per record. The
/// last record's bytes tie the index to the segment's content: an index left from an earlier
/// content of the same length does not match them. An index that is missing, damaged or does not
/// describe the segment is ignored and rebuilt from it.
///
/// Checksums are CRC-32 (IEEE) from System.IO.Hashing, vectorized with carry-less multiply.
module JournalFormat =

    let SegmentMagic = BinaryPrimitives.ReadUInt64LittleEndian("LLJRNL01"B)
    let CommitMagic = BinaryPrimitives.ReadUInt64LittleEndian("LLJCMT01"B)
    let IndexMagic = BinaryPrimitives.ReadUInt64LittleEndian("LLJIDX01"B)

    [<Literal>]
    let Version = 1u

    [<Literal>]
    let SegmentHeaderSize = 64

    [<Literal>]
    let RecordHeaderSize = 24

    [<Literal>]
    let IndexHeaderSize = 64

    [<Literal>]
    let CommitSlotSize = 32

    /// Distance between the two commit slots (one storage block each).
    [<Literal>]
    let CommitSlotStride = 4096

    /// The largest segment size a journal accepts (a segment with one record of MaxPayload stays
    /// below 2 GiB, the most a 31-bit offset addresses).
    [<Literal>]
    let MaxSegmentBytes = 1073741824L

    /// The largest payload of one record.
    [<Literal>]
    let MaxPayload = 1073741824

    [<Literal>]
    let CommitFileName = "commit"

    /// Bytes a record occupies in a segment (header, payload, padding).
    let inline paddedSize (payload: int) = (RecordHeaderSize + payload + 7) &&& ~~~7

    let segmentName (firstLsn: uint64) = $"%016x{firstLsn}.seg"

    let indexName (firstLsn: uint64) = $"%016x{firstLsn}.idx"

    /// The first LSN a segment file name states, when the name is a segment name.
    let tryParseSegmentName (name: string) =
        if name.Length = 20 && name.EndsWith(".seg", StringComparison.Ordinal) then
            match UInt64.TryParse(name.AsSpan(0, 16), Globalization.NumberStyles.AllowHexSpecifier, Globalization.CultureInfo.InvariantCulture) with
            | true, v -> ValueSome v
            | _ -> ValueNone
        else ValueNone

    let writeSegmentHeader (dest: Span<byte>) (firstLsn: uint64) (ordinal: uint64) (createdMs: int64) =
        dest.Slice(0, SegmentHeaderSize).Clear()
        BinaryPrimitives.WriteUInt64LittleEndian(dest, SegmentMagic)
        BinaryPrimitives.WriteUInt32LittleEndian(dest.Slice 8, Version)
        BinaryPrimitives.WriteUInt32LittleEndian(dest.Slice 12, uint32 SegmentHeaderSize)
        BinaryPrimitives.WriteUInt64LittleEndian(dest.Slice 16, firstLsn)
        BinaryPrimitives.WriteUInt64LittleEndian(dest.Slice 24, ordinal)
        BinaryPrimitives.WriteInt64LittleEndian(dest.Slice 32, createdMs)
        BinaryPrimitives.WriteUInt32LittleEndian(dest.Slice 60, Crc32.HashToUInt32(Span<byte>.op_Implicit (dest.Slice(0, 60))))

    /// A segment header's first LSN and ordinal, when the header is intact.
    let tryReadSegmentHeader (src: ReadOnlySpan<byte>) =
        if src.Length < SegmentHeaderSize then ValueNone
        elif BinaryPrimitives.ReadUInt64LittleEndian src <> SegmentMagic then ValueNone
        elif BinaryPrimitives.ReadUInt32LittleEndian(src.Slice 8) <> Version then ValueNone
        elif BinaryPrimitives.ReadUInt32LittleEndian(src.Slice 12) <> uint32 SegmentHeaderSize then ValueNone
        elif BinaryPrimitives.ReadUInt32LittleEndian(src.Slice 60) <> Crc32.HashToUInt32(src.Slice(0, 60)) then ValueNone
        else ValueSome(struct (BinaryPrimitives.ReadUInt64LittleEndian(src.Slice 16), BinaryPrimitives.ReadUInt64LittleEndian(src.Slice 24)))

    /// The length a record header states (header plus payload).
    let inline recordLength (src: ReadOnlySpan<byte>) = int (BinaryPrimitives.ReadUInt32LittleEndian(src.Slice 4))

    /// Writes a record (header, payload, zero padding) at the start of <paramref name="dest"/>;
    /// returns the bytes written.
    let writeRecord (dest: Span<byte>) (lsn: uint64) (kind: uint32) (payload: ReadOnlySpan<byte>) =
        let length = RecordHeaderSize + payload.Length
        let padded = paddedSize payload.Length
        BinaryPrimitives.WriteUInt32LittleEndian(dest.Slice 4, uint32 length)
        BinaryPrimitives.WriteUInt32LittleEndian(dest.Slice 8, kind)
        BinaryPrimitives.WriteUInt32LittleEndian(dest.Slice 12, 0u)
        BinaryPrimitives.WriteUInt64LittleEndian(dest.Slice 16, lsn)
        payload.CopyTo(dest.Slice RecordHeaderSize)
        dest.Slice(length, padded - length).Clear()
        BinaryPrimitives.WriteUInt32LittleEndian(dest, Crc32.HashToUInt32(Span<byte>.op_Implicit (dest.Slice(4, length - 4))))
        padded

    /// What the bytes at a record position hold.
    [<Struct>]
    type RecordProbe =
        /// An intact record with the expected LSN: its kind, payload length and padded size.
        | Intact of kind: uint32 * payloadLength: int * padded: int
        /// Fewer bytes than the record needs (a write cut short, or the end of the data).
        | Incomplete
        /// Bytes that are not the expected record (damaged, or never written).
        | Damaged

    /// Checks the record at the start of <paramref name="src"/> against <paramref name="expectedLsn"/>.
    let probeRecord (src: ReadOnlySpan<byte>) (expectedLsn: uint64) =
        if src.Length < RecordHeaderSize then Incomplete
        else
            let length = recordLength src
            if length < RecordHeaderSize || length - RecordHeaderSize > MaxPayload then Damaged
            elif length > src.Length then Incomplete
            elif BinaryPrimitives.ReadUInt32LittleEndian src <> Crc32.HashToUInt32(src.Slice(4, length - 4)) then Damaged
            elif BinaryPrimitives.ReadUInt32LittleEndian(src.Slice 12) <> 0u then Damaged
            elif BinaryPrimitives.ReadUInt64LittleEndian(src.Slice 16) <> expectedLsn then Damaged
            else Intact(BinaryPrimitives.ReadUInt32LittleEndian(src.Slice 8), length - RecordHeaderSize, paddedSize (length - RecordHeaderSize))

    let writeCommitSlot (dest: Span<byte>) (generation: uint64) (committed: uint64) =
        dest.Slice(0, CommitSlotSize).Clear()
        BinaryPrimitives.WriteUInt64LittleEndian(dest, CommitMagic)
        BinaryPrimitives.WriteUInt64LittleEndian(dest.Slice 8, generation)
        BinaryPrimitives.WriteUInt64LittleEndian(dest.Slice 16, committed)
        BinaryPrimitives.WriteUInt32LittleEndian(dest.Slice 28, Crc32.HashToUInt32(Span<byte>.op_Implicit (dest.Slice(0, 28))))

    /// A commit slot's generation and committed LSN, when the slot is intact.
    let tryReadCommitSlot (src: ReadOnlySpan<byte>) =
        if src.Length < CommitSlotSize then ValueNone
        elif BinaryPrimitives.ReadUInt64LittleEndian src <> CommitMagic then ValueNone
        elif BinaryPrimitives.ReadUInt32LittleEndian(src.Slice 28) <> Crc32.HashToUInt32(src.Slice(0, 28)) then ValueNone
        else ValueSome(struct (BinaryPrimitives.ReadUInt64LittleEndian(src.Slice 8), BinaryPrimitives.ReadUInt64LittleEndian(src.Slice 16)))

    /// Writes an index header for <paramref name="count"/> records of the segment starting at
    /// <paramref name="firstLsn"/>, <paramref name="covered"/> bytes long, whose offsets have CRC
    /// <paramref name="bodyCrc"/>.
    let writeIndexHeader (dest: Span<byte>) (firstLsn: uint64) (count: uint64) (covered: int64) (bodyCrc: uint32) (lastOffset: uint32) (lastHead: uint64) =
        dest.Slice(0, IndexHeaderSize).Clear()
        BinaryPrimitives.WriteUInt64LittleEndian(dest, IndexMagic)
        BinaryPrimitives.WriteUInt32LittleEndian(dest.Slice 8, Version)
        BinaryPrimitives.WriteUInt64LittleEndian(dest.Slice 16, firstLsn)
        BinaryPrimitives.WriteUInt64LittleEndian(dest.Slice 24, count)
        BinaryPrimitives.WriteInt64LittleEndian(dest.Slice 32, covered)
        BinaryPrimitives.WriteUInt32LittleEndian(dest.Slice 40, bodyCrc)
        BinaryPrimitives.WriteUInt32LittleEndian(dest.Slice 44, lastOffset)
        BinaryPrimitives.WriteUInt64LittleEndian(dest.Slice 48, lastHead)
        BinaryPrimitives.WriteUInt32LittleEndian(dest.Slice 60, Crc32.HashToUInt32(Span<byte>.op_Implicit (dest.Slice(0, 60))))

    /// An index header's first LSN, record count, covered length, offsets CRC, last record offset and
    /// last record head, when the header is intact.
    let tryReadIndexHeader (src: ReadOnlySpan<byte>) =
        if src.Length < IndexHeaderSize then ValueNone
        elif BinaryPrimitives.ReadUInt64LittleEndian src <> IndexMagic then ValueNone
        elif BinaryPrimitives.ReadUInt32LittleEndian(src.Slice 8) <> Version then ValueNone
        elif BinaryPrimitives.ReadUInt32LittleEndian(src.Slice 60) <> Crc32.HashToUInt32(src.Slice(0, 60)) then ValueNone
        else
            ValueSome(
                struct (BinaryPrimitives.ReadUInt64LittleEndian(src.Slice 16),
                        BinaryPrimitives.ReadUInt64LittleEndian(src.Slice 24),
                        BinaryPrimitives.ReadInt64LittleEndian(src.Slice 32),
                        BinaryPrimitives.ReadUInt32LittleEndian(src.Slice 40),
                        BinaryPrimitives.ReadUInt32LittleEndian(src.Slice 44),
                        BinaryPrimitives.ReadUInt64LittleEndian(src.Slice 48)))
