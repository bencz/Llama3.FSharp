namespace Llama3.Storage

open System
open System.Buffers.Binary
open System.IO.Hashing

/// The 64-byte headers of the engine's binary files (journal segments and indexes, session files
/// and segments, the mind's snapshot, views and event log): an 8-byte magic at 0 (little-endian),
/// the format's own fields in bytes 8..59, and the CRC-32 of bytes 0..59 at 60, written last.
module SealedHeader =
    [<Literal>]
    let Size = 64

    /// Writes the CRC-32 of bytes 0..59 at 60: the last step of writing a header.
    let seal (header: Span<byte>) =
        BinaryPrimitives.WriteUInt32LittleEndian(header.Slice 60, Crc32.HashToUInt32(Span<byte>.op_Implicit (header.Slice(0, 60))))

    /// Whether <paramref name="header"/> holds at least Size bytes, starts with
    /// <paramref name="magic"/> and its CRC-32 at 60 is that of bytes 0..59 (the format checks its
    /// own fields after).
    let isSealed (header: ReadOnlySpan<byte>) (magic: uint64) =
        header.Length >= Size
        && BinaryPrimitives.ReadUInt64LittleEndian header = magic
        && BinaryPrimitives.ReadUInt32LittleEndian(header.Slice 60) = Crc32.HashToUInt32(header.Slice(0, 60))
