namespace Llama3.Mind

open System
open System.Buffers.Binary
open System.IO
open System.IO.Hashing
open System.Runtime.InteropServices
open Microsoft.Win32.SafeHandles
open Llama3.Simd

/// The files of an embedding view (EmbeddingView): each starts with a 64-byte sealed header (its
/// magic, version 1, the format, the dimensions, the passage budget and a count), then fixed-size
/// records at <c>HeaderSize + index * size</c>.
///
/// - A passage record (<c>passages.bin</c>): the episode's LSN (8), a CRC-32 (4) of everything
///   but itself, the int8 scale (4), the tie to the episode's payload (8), the span's start and end
///   (4 each), the part and the parts (4 each), then the components (a signed byte each for Int8,
///   an IEEE half each for Float16).
/// - A signature record (<c>signatures.bin</c>): the signature's words (a bit per stored component,
///   set when it is positive), the episode's row (4), the part (4), the parts (4) and 4 reserved.
/// - An entry (<c>episodes.bin</c>, at its episode's row): the LSN (8), the first passage (4), the
///   count (4), a CRC-32 of those 16 bytes (4) and 4 reserved.
module internal EmbeddingCodec =

    [<Literal>]
    let HeaderSize = 64

    [<Literal>]
    let EntrySize = 24

    let PassageMagic = BinaryPrimitives.ReadUInt64LittleEndian("LLEMBPS1"B)
    let SignatureMagic = BinaryPrimitives.ReadUInt64LittleEndian("LLEMBSG2"B)
    let EpisodeMagic = BinaryPrimitives.ReadUInt64LittleEndian("LLEMBEP1"B)

    /// The span kernels of the widest instruction-set family this CPU runs (Llama3.Simd).
    let kernels = SimdKernels.Best()

    /// Words (u64) of the signature of <paramref name="dim"/> components.
    let signatureWords (dim: int) = (dim + 63) >>> 6

    /// Bytes of a passage record.
    let recordSize (format: EmbeddingFormat) (dim: int) = 40 + dim * (if format = EmbeddingFormat.Int8 then 1 else 2)

    /// Bytes of a signature record.
    let signatureSize (dim: int) = 8 * signatureWords dim + 16

    /// Where record <paramref name="index"/> of <paramref name="size"/> bytes starts in its file.
    let inline offset (index: int) (size: int) = int64 HeaderSize + int64 index * int64 size

    /// The tie of an episode: XxHash64 of its record's payload in the mind's journal.
    let tieOf (mind: Mind) (lsn: uint64) =
        let struct (_, payload) = mind.Record lsn
        XxHash64.HashToUInt64(ReadOnlySpan payload)

    /// A sealed header of one of the view's files holding <paramref name="value"/>.
    let header (magic: uint64) (format: EmbeddingFormat) (dim: int) (budget: int) (value: int) =
        let h = Array.zeroCreate<byte> HeaderSize
        BinaryPrimitives.WriteUInt64LittleEndian(Span h, magic)
        BinaryPrimitives.WriteUInt32LittleEndian(Span(h, 8, 4), 1u)
        BinaryPrimitives.WriteUInt32LittleEndian(Span(h, 12, 4), uint32 format)
        BinaryPrimitives.WriteUInt32LittleEndian(Span(h, 16, 4), uint32 dim)
        BinaryPrimitives.WriteUInt32LittleEndian(Span(h, 20, 4), uint32 budget)
        BinaryPrimitives.WriteInt64LittleEndian(Span(h, 24, 8), int64 value)
        Llama3.Storage.SealedHeader.seal (Span h)
        h

    /// The value <paramref name="file"/>'s header holds, when the header is sealed with
    /// <paramref name="magic"/> and is of this format, dimensions and budget.
    let readHeader (file: SafeFileHandle) (magic: uint64) (format: EmbeddingFormat) (dim: int) (budget: int) =
        let h = Array.zeroCreate<byte> HeaderSize
        let expected = header magic format dim budget 0
        if RandomAccess.Read(file, Span h, 0L) = HeaderSize
           && Llama3.Storage.SealedHeader.isSealed (ReadOnlySpan h) magic
           && ReadOnlySpan(h, 0, 24).SequenceEqual(ReadOnlySpan(expected, 0, 24)) then
            ValueSome(BinaryPrimitives.ReadInt64LittleEndian(ReadOnlySpan(h, 24, 8)))
        else ValueNone

    /// Forces the files to the device, then the passage count, then the episode prefix: the prefix
    /// never vouches for entries whose passages the count does not.
    let writeHeaders (passageFile: SafeFileHandle) (signatureFile: SafeFileHandle) (episodeFile: SafeFileHandle)
                     (format: EmbeddingFormat) (dim: int) (budget: int) (passages: int) (episodes: int) =
        RandomAccess.FlushToDisk signatureFile
        RandomAccess.FlushToDisk passageFile
        RandomAccess.FlushToDisk episodeFile
        RandomAccess.Write(passageFile, ReadOnlySpan(header PassageMagic format dim budget passages), 0L)
        RandomAccess.FlushToDisk passageFile
        RandomAccess.Write(episodeFile, ReadOnlySpan(header EpisodeMagic format dim budget episodes), 0L)

    /// The components a record holds, as stored, into <paramref name="destination"/>.
    let decode (format: EmbeddingFormat) (dim: int) (bytes: ReadOnlySpan<byte>) (destination: Span<float32>) =
        if format = EmbeddingFormat.Int8 then
            kernels.DecodeInt8(MemoryMarshal.Cast<byte, sbyte>(bytes.Slice(40, dim)), BinaryPrimitives.ReadSingleLittleEndian(bytes.Slice 12), destination)
        else kernels.DecodeHalves(bytes.Slice(40, 2 * dim), destination)

    /// The signature of a record: the sign of its stored components (decoded into
    /// <paramref name="scratch"/>, dim values) into <paramref name="signature"/>.
    let storedSignature (format: EmbeddingFormat) (dim: int) (record: ReadOnlySpan<byte>) (scratch: float32[]) (signature: Span<uint64>) =
        decode format dim record (Span(scratch, 0, dim))
        kernels.PositiveBits(ReadOnlySpan(scratch, 0, dim), signature)

    /// The record bytes of passage <paramref name="info"/> with <paramref name="vector"/>, and its
    /// signature; <paramref name="scratch"/> holds the stored components after.
    let encode (format: EmbeddingFormat) (info: PassageInfo) (tie: uint64) (vector: float32[]) (into: byte[]) (signature: uint64[]) (scratch: float32[]) =
        let dim = vector.Length
        Array.Clear(into)
        BinaryPrimitives.WriteUInt64LittleEndian(Span(into, 0, 8), info.Lsn)
        BinaryPrimitives.WriteUInt64LittleEndian(Span(into, 16, 8), tie)
        BinaryPrimitives.WriteInt32LittleEndian(Span(into, 24, 4), info.Start)
        BinaryPrimitives.WriteInt32LittleEndian(Span(into, 28, 4), info.End)
        BinaryPrimitives.WriteInt32LittleEndian(Span(into, 32, 4), info.Part)
        BinaryPrimitives.WriteInt32LittleEndian(Span(into, 36, 4), info.Parts)
        match format with
        | EmbeddingFormat.Int8 ->
            let mutable maxAbs = 0.0f
            for v in vector do maxAbs <- max maxAbs (abs v)
            let scale = maxAbs / 127.0f
            BinaryPrimitives.WriteSingleLittleEndian(Span(into, 12, 4), scale)
            for i in 0 .. dim - 1 do
                let q = if scale > 0.0f then int (MathF.Round(vector.[i] / scale)) |> max -127 |> min 127 else 0
                into.[40 + i] <- byte (sbyte q)
        | _ ->
            for i in 0 .. dim - 1 do
                BinaryPrimitives.WriteHalfLittleEndian(Span(into, 40 + 2 * i, 2), Half.op_Explicit vector.[i])
        storedSignature format dim (ReadOnlySpan into) scratch (Span signature)
        let crc = Crc32()
        crc.Append(ReadOnlySpan(into, 0, 8))
        crc.Append(ReadOnlySpan(into, 12, into.Length - 12))
        BinaryPrimitives.WriteUInt32LittleEndian(Span(into, 8, 4), crc.GetCurrentHashAsUInt32())

    /// Whether <paramref name="bytes"/> is an intact passage record, its LSN and its tie.
    let check (bytes: ReadOnlySpan<byte>) =
        let lsn = BinaryPrimitives.ReadUInt64LittleEndian bytes
        let crc = Crc32()
        crc.Append(bytes.Slice(0, 8))
        crc.Append(bytes.Slice 12)
        struct (lsn <> 0UL && crc.GetCurrentHashAsUInt32() = BinaryPrimitives.ReadUInt32LittleEndian(bytes.Slice 8),
                lsn,
                BinaryPrimitives.ReadUInt64LittleEndian(bytes.Slice 16))

    /// The span, part and parts a passage record holds.
    let spanOf (bytes: ReadOnlySpan<byte>) =
        struct (BinaryPrimitives.ReadInt32LittleEndian(bytes.Slice 24), BinaryPrimitives.ReadInt32LittleEndian(bytes.Slice 28),
                BinaryPrimitives.ReadInt32LittleEndian(bytes.Slice 32), BinaryPrimitives.ReadInt32LittleEndian(bytes.Slice 36))

    /// The signature record of <paramref name="signature"/> for part <paramref name="part"/> of
    /// <paramref name="parts"/> of episode row <paramref name="row"/>, into
    /// <paramref name="into"/>.
    let signatureRecord (signature: ReadOnlySpan<uint64>) (row: int) (part: int) (parts: int) (into: byte[]) =
        Array.Clear into
        let words = signature.Length
        for w in 0 .. words - 1 do BinaryPrimitives.WriteUInt64LittleEndian(Span(into, 8 * w, 8), signature.[w])
        BinaryPrimitives.WriteInt32LittleEndian(Span(into, 8 * words, 4), row)
        BinaryPrimitives.WriteInt32LittleEndian(Span(into, 8 * words + 4, 4), part)
        BinaryPrimitives.WriteInt32LittleEndian(Span(into, 8 * words + 8, 4), parts)

    /// The episode row, part and parts a signature record of <paramref name="words"/> words holds.
    let signatureFields (bytes: ReadOnlySpan<byte>) (words: int) =
        struct (BinaryPrimitives.ReadInt32LittleEndian(bytes.Slice(8 * words, 4)),
                BinaryPrimitives.ReadInt32LittleEndian(bytes.Slice(8 * words + 4, 4)),
                BinaryPrimitives.ReadInt32LittleEndian(bytes.Slice(8 * words + 8, 4)))

    /// The entry bytes of an episode: its LSN, first passage and count, CRC-32 of the 16 before.
    let entry (lsn: uint64) (first: int) (passages: int) (into: byte[]) =
        Array.Clear(into)
        BinaryPrimitives.WriteUInt64LittleEndian(Span(into, 0, 8), lsn)
        BinaryPrimitives.WriteInt32LittleEndian(Span(into, 8, 4), first)
        BinaryPrimitives.WriteInt32LittleEndian(Span(into, 12, 4), passages)
        BinaryPrimitives.WriteUInt32LittleEndian(Span(into, 16, 4), Crc32.HashToUInt32(ReadOnlySpan(into, 0, 16)))

    /// Whether <paramref name="bytes"/> is an intact entry, its LSN, first passage and count.
    let readEntry (bytes: ReadOnlySpan<byte>) =
        struct (BinaryPrimitives.ReadUInt32LittleEndian(bytes.Slice(16, 4)) = Crc32.HashToUInt32(bytes.Slice(0, 16)),
                BinaryPrimitives.ReadUInt64LittleEndian bytes,
                BinaryPrimitives.ReadInt32LittleEndian(bytes.Slice(8, 4)),
                BinaryPrimitives.ReadInt32LittleEndian(bytes.Slice(12, 4)))
