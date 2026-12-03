namespace Llama3.Core

open System
open System.Buffers
open System.Buffers.Binary
open System.IO
open System.IO.Hashing
open System.Text
open System.Threading.Tasks

/// A 128-bit content hash that names what is derived from a model or a tokenizer: caches are
/// stored under it and rebuilt from their source when it changes. Equal content gives an equal
/// fingerprint; different content gives a different one except by an XxHash128 collision.
[<Struct>]
type Fingerprint =
    { High: uint64
      Low: uint64 }

    /// 32 lowercase hex digits.
    override f.ToString() = $"%016x{f.High}%016x{f.Low}"

    /// Writes the 16 bytes (big endian, as ToString reads).
    member f.WriteTo(dest: Span<byte>) =
        BinaryPrimitives.WriteUInt64BigEndian(dest, f.High)
        BinaryPrimitives.WriteUInt64BigEndian(dest.Slice 8, f.Low)

    static member Read(src: ReadOnlySpan<byte>) =
        { High = BinaryPrimitives.ReadUInt64BigEndian src
          Low = BinaryPrimitives.ReadUInt64BigEndian(src.Slice 8) }

    /// The fingerprint 32 hex digits name, when they do.
    static member TryParse(text: string) =
        if isNull text || text.Length <> 32 then ValueNone
        else
            let hex = Globalization.NumberStyles.AllowHexSpecifier
            let culture = Globalization.CultureInfo.InvariantCulture
            match UInt64.TryParse(text.AsSpan(0, 16), hex, culture), UInt64.TryParse(text.AsSpan(16, 16), hex, culture) with
            | (true, high), (true, low) -> ValueSome { High = high; Low = low }
            | _ -> ValueNone

/// What identifies a file's content cheaply: its size, its last modification time (UTC ticks) and
/// the digest of a sample of its bytes (<see cref="FileStamp.SampleOf"/>), so a file rewritten in
/// place with the same size and time (weights quantized again, a copy that kept its time) has
/// another stamp unless every sampled region is unchanged.
[<Struct>]
type FileStamp =
    { Size: int64
      WriteTicks: int64
      Sample: Fingerprint }

    /// Bytes of each sampled region at the ends of a file, and of the regions spread over it.
    static member EndBytes = 1 <<< 20
    static member SpreadBytes = 64 <<< 10
    static member SpreadRegions = 16

    /// The XxHash128 of the file's size, first and last MiB and sixteen 64 KiB regions at evenly
    /// spread offsets (the whole file when it is no larger than those), so its cost does not grow
    /// with the file: at most 3 MiB read.
    static member SampleOf(path: string) : Fingerprint =
        let hash = XxHash128()
        let ends = FileStamp.EndBytes
        let spread = FileStamp.SpreadBytes
        let buffer = ArrayPool<byte>.Shared.Rent ends
        try
            use handle = File.OpenHandle(path, FileMode.Open, FileAccess.Read, FileShare.Read ||| FileShare.Delete)
            let size = RandomAccess.GetLength handle
            let scratch = Array.zeroCreate<byte> 8
            BinaryPrimitives.WriteInt64LittleEndian(Span scratch, size)
            hash.Append(ReadOnlySpan scratch)
            let region (offset: int64) (length: int) =
                let span = Span(buffer, 0, length)
                let mutable read = 0
                while read < length do
                    let n = RandomAccess.Read(handle, span.Slice read, offset + int64 read)
                    if n = 0 then raise (IOException $"'%s{path}' ended while it was sampled")
                    read <- read + n
                hash.Append(Span<byte>.op_Implicit span)
            if size <= int64 (2 * ends + FileStamp.SpreadRegions * spread) then
                let mutable at = 0L
                while at < size do
                    let n = int (min (int64 ends) (size - at))
                    region at n
                    at <- at + int64 n
            else
                region 0L ends
                for k in 0 .. FileStamp.SpreadRegions - 1 do
                    region ((size - int64 spread) * int64 k / int64 (FileStamp.SpreadRegions - 1)) spread
                region (size - int64 ends) ends
            Fingerprint.Read(ReadOnlySpan(hash.GetCurrentHash()))
        finally
            ArrayPool<byte>.Shared.Return buffer

    /// The file's stamp now (its sample read).
    static member Of(path: string) =
        let info = FileInfo path
        { Size = info.Length; WriteTicks = info.LastWriteTimeUtc.Ticks; Sample = FileStamp.SampleOf path }

/// Computing fingerprints.
module Fingerprint =

    /// Bytes of a file hashed as one leaf of the tree hash: a constant of the fingerprint
    /// definition (changing it changes every file fingerprint), not a tuning of the machine.
    [<Literal>]
    let LeafBytes = 64L <<< 20

    /// An XxHash128 stream with a scratch buffer for the framing of what it hashes.
    [<Sealed>]
    type private Hasher(domain: string) as this =
        let hash = XxHash128()
        let scratch = Array.zeroCreate<byte> 16
        do this.Text domain

        member _.Bytes(bytes: ReadOnlySpan<byte>) = hash.Append bytes

        member _.Byte(value: byte) =
            scratch.[0] <- value
            hash.Append(ReadOnlySpan(scratch, 0, 1))

        member _.UInt64(value: uint64) =
            BinaryPrimitives.WriteUInt64LittleEndian(Span scratch, value)
            hash.Append(ReadOnlySpan(scratch, 0, 8))

        member this.Text(text: string) =
            let length = Encoding.UTF8.GetByteCount text
            this.UInt64(uint64 length)
            let rented = ArrayPool<byte>.Shared.Rent(max 1 length)
            try
                Encoding.UTF8.GetBytes(text, 0, text.Length, rented, 0) |> ignore
                hash.Append(ReadOnlySpan(rented, 0, length))
            finally
                ArrayPool<byte>.Shared.Return rented

        member _.Fingerprint(value: Fingerprint) =
            value.WriteTo(Span scratch)
            hash.Append(ReadOnlySpan(scratch, 0, 16))

        member _.Finish() =
            hash.GetCurrentHash(Span scratch) |> ignore
            Fingerprint.Read(ReadOnlySpan(scratch, 0, 16))

    /// The fingerprint of some bytes, under a domain tag that keeps fingerprints of different kinds
    /// of content apart.
    let ofBytes (domain: string) (bytes: ReadOnlySpan<byte>) =
        let hasher = Hasher domain
        hasher.UInt64(uint64 bytes.Length)
        hasher.Bytes bytes
        hasher.Finish()

    /// Combines fingerprints in order under a domain tag.
    let combine (domain: string) (parts: Fingerprint seq) =
        let hasher = Hasher domain
        for p in parts do hasher.Fingerprint p
        hasher.Finish()

    /// The tree hash of ofFiles over leaves of <paramref name="leafBytes"/> instead of LeafBytes
    /// (small leaves reach leaf boundaries with small files). Only LeafBytes gives the fingerprint
    /// caches are named by.
    let ofFilesWith (leafBytes: int64) (paths: string[]) (parallelism: int) =
        if leafBytes < 1L then raise (ArgumentOutOfRangeException(nameof leafBytes, leafBytes, "At least one byte"))
        if parallelism < 1 then raise (ArgumentOutOfRangeException(nameof parallelism, parallelism, "At least one"))
        let lengths = paths |> Array.map (fun p -> FileInfo(p).Length)
        let leaves =
            [| for f in 0 .. paths.Length - 1 do
                   let count = max 1L ((lengths.[f] + leafBytes - 1L) / leafBytes)
                   for l in 0L .. count - 1L -> struct (f, l * leafBytes, min leafBytes (lengths.[f] - l * leafBytes)) |]
        let hashes = Array.zeroCreate<Fingerprint> leaves.Length
        let handles = paths |> Array.map (fun p -> File.OpenHandle(p, FileMode.Open, FileAccess.Read, FileShare.Read, FileOptions.SequentialScan))
        try
            let options = ParallelOptions(MaxDegreeOfParallelism = parallelism)
            try
                Parallel.For(0, leaves.Length, options, fun i ->
                    let struct (f, start, length) = leaves.[i]
                    let buffer = ArrayPool<byte>.Shared.Rent(4 <<< 20)
                    try
                        let hash = Hasher "llama3.leaf.v1"
                        let mutable done' = 0L
                        while done' < length do
                            let want = int (min (int64 buffer.Length) (length - done'))
                            let n = RandomAccess.Read(handles.[f], Span(buffer, 0, want), start + done')
                            if n = 0 then raise (IOException $"'%s{paths.[f]}' changed while it was being fingerprinted")
                            hash.Bytes(ReadOnlySpan(buffer, 0, n))
                            done' <- done' + int64 n
                        hashes.[i] <- hash.Finish()
                    finally
                        ArrayPool<byte>.Shared.Return buffer) |> ignore
            with :? AggregateException as ex ->
                // A leaf's own exception (a file that shrank: IOException), not the wrapper; leaves
                // failing together fail for one cause, so the first one stands for all.
                Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(ex.Flatten().InnerExceptions.[0]).Throw()
        finally
            for h in handles do h.Dispose()
        let root = Hasher "llama3.files.v1"
        root.UInt64(uint64 paths.Length)
        for length in lengths do root.UInt64(uint64 length)
        for h in hashes do root.Fingerprint h
        root.Finish()

    /// The fingerprint of the contents of <paramref name="paths"/>, in order (names and places do
    /// not count). It is a tree hash: each file is cut in LeafBytes leaves hashed in parallel (up to
    /// <paramref name="parallelism"/> at once), and the root hashes the file count, each file's
    /// length and the leaf hashes in order. It reads every byte once.
    let ofFiles (paths: string[]) (parallelism: int) = ofFilesWith LeafBytes paths parallelism

    /// The fingerprint of a llama2.c tokenizer: the bytes of its <c>tokenizer.bin</c> and the
    /// vocabulary size the checkpoint reads of it (two checkpoints sharing the file but not the size
    /// tokenize differently).
    let ofLlama2cTokenizer (bytes: ReadOnlySpan<byte>) (vocabSize: int) =
        let hasher = Hasher "llama3.tokenizer.llama2c.v1"
        hasher.UInt64(uint64 vocabSize)
        hasher.UInt64(uint64 bytes.Length)
        hasher.Bytes bytes
        hasher.Finish()

    /// Whether a GGUF metadata key belongs to the tokenizer: every <c>tokenizer.</c> key except the
    /// chat templates, which shape prompts, not how text becomes tokens.
    let isTokenizerKey (key: string) =
        key.StartsWith("tokenizer.", StringComparison.Ordinal)
        && key <> "tokenizer.chat_template"
        && not (key.StartsWith("tokenizer.chat_template.", StringComparison.Ordinal))

    /// The fingerprint of a GGUF model's tokenizer: every tokenizer key and its typed value, in
    /// ordinal key order. Two models that tokenize alike by their metadata share it.
    let ofGgufTokenizer (metadata: Collections.Generic.IReadOnlyDictionary<string, GgufValue>) =
        let hasher = Hasher "llama3.tokenizer.gguf.v1"
        let keys = metadata.Keys |> Seq.filter isTokenizerKey |> Seq.sortWith (fun a b -> String.CompareOrdinal(a, b)) |> Seq.toArray
        hasher.UInt64(uint64 keys.Length)
        for key in keys do
            hasher.Text key
            match metadata.[key] with
            | GInt v -> hasher.Byte 1uy; hasher.UInt64(uint64 v)
            | GUInt v -> hasher.Byte 2uy; hasher.UInt64 v
            | GFloat v -> hasher.Byte 3uy; hasher.UInt64(uint64 (BitConverter.DoubleToInt64Bits v))
            | GBool v -> hasher.Byte 4uy; hasher.Byte(if v then 1uy else 0uy)
            | GString v -> hasher.Byte 5uy; hasher.Text v
            | GStringArray vs ->
                hasher.Byte 6uy
                hasher.UInt64(uint64 vs.Length)
                for v in vs do hasher.Text v
            | GIntArray vs ->
                hasher.Byte 7uy
                hasher.UInt64(uint64 vs.Length)
                for v in vs do hasher.UInt64(uint64 v)
            | GFloatArray vs ->
                hasher.Byte 8uy
                hasher.UInt64(uint64 vs.Length)
                for v in vs do hasher.UInt64(uint64 (BitConverter.DoubleToInt64Bits v))
            | GBoolArray vs ->
                hasher.Byte 9uy
                hasher.UInt64(uint64 vs.Length)
                for v in vs do hasher.Byte(if v then 1uy else 0uy)
        hasher.Finish()
