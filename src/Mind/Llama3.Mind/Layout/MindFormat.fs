namespace Llama3.Mind

open System
open System.Buffers.Binary
open System.IO
open System.IO.Hashing
open Llama3.Storage

/// The format marker of a mind: the file <c>format</c> in the mind's directory, naming the version
/// of the record formats the mind holds. It is written (atomically and durably) before the mind's
/// journal exists, and a build that writes records an older build cannot read raises it first, so
/// an older build refuses such a mind at opening without reading its records.
///
/// Layout (32 bytes, little endian): magic u64 "LLMIND01", version u32, 16 reserved zero bytes,
/// CRC-32 of bytes 0..27 at 28.
module MindFormat =

    /// The newest record format version this build reads and writes. Version 1 holds episodes;
    /// version 2 adds decisions (MindRecord). A mind is created at this version; a mind of version 1
    /// is raised to 2 before its first decision is written.
    [<Literal>]
    let Version = 2u

    [<Literal>]
    let FileName = "format"

    [<Literal>]
    let Size = 32

    let private magic = BinaryPrimitives.ReadUInt64LittleEndian("LLMIND01"B)

    let internal encode (version: uint32) =
        let bytes = Array.zeroCreate<byte> Size
        BinaryPrimitives.WriteUInt64LittleEndian(Span bytes, magic)
        BinaryPrimitives.WriteUInt32LittleEndian(Span(bytes, 8, 4), version)
        BinaryPrimitives.WriteUInt32LittleEndian(Span(bytes, 28, 4), Crc32.HashToUInt32(ReadOnlySpan(bytes, 0, 28)))
        bytes

    /// The version a marker holds, or why the bytes are not a marker.
    let internal decode (bytes: ReadOnlySpan<byte>) =
        if bytes.Length <> Size then Error "the format file has the wrong size"
        elif BinaryPrimitives.ReadUInt64LittleEndian bytes <> magic then Error "the format file has the wrong magic"
        elif BinaryPrimitives.ReadUInt32LittleEndian(bytes.Slice 28) <> Crc32.HashToUInt32(bytes.Slice(0, 28)) then Error "the format file is damaged"
        elif bytes.Slice(12, 16).IndexOfAnyExcept(0uy) >= 0 then Error "the format file is damaged"
        else Ok(BinaryPrimitives.ReadUInt32LittleEndian(bytes.Slice 8))

    /// Writes the marker of <paramref name="version"/> into <paramref name="mindPath"/>, atomically
    /// and durably.
    let internal write (mindPath: string) (version: uint32) =
        Durable.replaceFile (Path.Combine(mindPath, FileName)) (ReadOnlySpan(encode version))

/// The kinds of record in a mind's journal.
module MindRecord =

    /// An episode (EpisodeCodec). Format 1 and later.
    [<Literal>]
    let Episode = 1u

    /// A decision (DecisionCodec): pheromone deposited on an episode. Format 2 and later.
    [<Literal>]
    let Touch = 2u

    /// A decision: an episode suppressed. Format 2 and later.
    [<Literal>]
    let Suppress = 3u

    /// A decision: an episode replaced by another. Format 2 and later.
    [<Literal>]
    let Supersede = 4u

    /// Whether a mind of format <paramref name="version"/> may hold records of <paramref name="kind"/>.
    let isKnown (version: uint32) (kind: uint32) =
        kind = Episode || (version >= 2u && (kind = Touch || kind = Suppress || kind = Supersede))
