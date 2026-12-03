namespace Llama3.Mind

open System
open System.Buffers.Binary
open System.IO
open System.IO.Hashing
open System.Security.Cryptography
open Llama3.Core

/// Content fingerprints of models (Fingerprint.ofFiles over every file of the model), computed once
/// and kept under the host root in <c>root/%models/</c>: reading a model's every byte happens again
/// only when one of its files changes path, size, modification time or sampled content.
///
/// The files must still have the stamps they had when the model was loaded (size, time and sampled
/// content, FileStamp), before and after they are read, else IOException: the fingerprint names the
/// content in memory. A file rewritten in place with the same size and time (weights quantized
/// again, a copy that kept its time) therefore is refused after loading and misses the cache when
/// loaded again; a rewrite that leaves every sampled region as it was is not seen. One cache file
/// per list of files, named by the SHA-256 of the list: magic u64 "LLMODFP3", file count u32, then
/// per file its full path (u32 count of UTF-16 code units, then the units, little-endian), size i64
/// and modification time (UTC ticks) i64, then the sample's digest (16 bytes), the fingerprint (16
/// bytes), then CRC-32 of everything before it. A cache file that is missing, damaged or describes
/// other files is recomputed; one that cannot be written is not an error. The files must still be
/// the ones the model was loaded from (LoadedModel.SourceStamps), before and after they are read.
module ModelFingerprints =

    let private magic = BinaryPrimitives.ReadUInt64LittleEndian("LLMODFP3"B)

    /// What identifies the files on disk now: full path, size, modification time.
    let private describe (files: string[]) =
        files |> Array.map (fun f ->
            let full = Path.GetFullPath f
            let info = FileInfo full
            struct (full, info.Length, info.LastWriteTimeUtc.Ticks))

    /// One digest of the files' samples (FileStamp.Sample), in order.
    let internal sample (stamps: FileStamp[]) : Fingerprint =
        let hash = XxHash128()
        let bytes = Array.zeroCreate<byte> 16
        for s in stamps do
            s.Sample.WriteTo(Span bytes)
            hash.Append(ReadOnlySpan bytes)
        Fingerprint.Read(ReadOnlySpan(hash.GetCurrentHash()))

    /// The cache file's bytes for <paramref name="stamps"/>, the content <paramref name="sampled"/>
    /// and <paramref name="fingerprint"/>. Paths are their UTF-16 code units, so every path (a lone
    /// surrogate included) is kept exactly.
    let internal encode (stamps: struct (string * int64 * int64)[]) (sampled: Fingerprint) (fingerprint: Fingerprint) =
        let mutable size = 8L + 4L + 16L + 16L + 4L
        for struct (path, _, _) in stamps do size <- size + 4L + 2L * int64 path.Length + 16L
        // A cache that cannot be written is not an error: get swallows IOException.
        if size > int64 Array.MaxLength then raise (IOException "The paths are too long for one cache file")
        let bytes = Array.zeroCreate<byte> (int size)
        let out = Span bytes
        BinaryPrimitives.WriteUInt64LittleEndian(out, magic)
        BinaryPrimitives.WriteUInt32LittleEndian(out.Slice 8, uint32 stamps.Length)
        let mutable at = 12
        for struct (path, length, ticks) in stamps do
            BinaryPrimitives.WriteUInt32LittleEndian(out.Slice at, uint32 path.Length)
            at <- at + 4
            for c in path do
                BinaryPrimitives.WriteUInt16LittleEndian(out.Slice at, uint16 c)
                at <- at + 2
            BinaryPrimitives.WriteInt64LittleEndian(out.Slice at, length)
            BinaryPrimitives.WriteInt64LittleEndian(out.Slice(at + 8), ticks)
            at <- at + 16
        sampled.WriteTo(out.Slice(at, 16))
        fingerprint.WriteTo(out.Slice(at + 16, 16))
        BinaryPrimitives.WriteUInt32LittleEndian(out.Slice(at + 32), Crc32.HashToUInt32(ReadOnlySpan(bytes, 0, at + 32)))
        bytes

    /// The fingerprint a cache file holds, when it is intact and describes exactly these files and
    /// this sampled content: every length is bounded by what is left, and every field is compared
    /// without decoding text.
    let internal tryDecode (bytes: byte[]) (stamps: struct (string * int64 * int64)[]) (sampled: Fingerprint) =
        let data = ReadOnlySpan bytes
        if bytes.Length < 8 + 4 + 16 + 16 + 4
           || BinaryPrimitives.ReadUInt32LittleEndian(data.Slice(bytes.Length - 4)) <> Crc32.HashToUInt32(data.Slice(0, bytes.Length - 4))
           || BinaryPrimitives.ReadUInt64LittleEndian data <> magic
           || int64 (BinaryPrimitives.ReadUInt32LittleEndian(data.Slice 8)) <> int64 stamps.Length then ValueNone
        else
            let body = bytes.Length - 4 - 32
            let mutable at = 12
            let mutable same = true
            let mutable i = 0
            while same && i < stamps.Length do
                let struct (path, length, ticks) = stamps.[i]
                if at + 4 > body then same <- false
                else
                    let units = int64 (BinaryPrimitives.ReadUInt32LittleEndian(data.Slice at))
                    if units <> int64 path.Length || int64 at + 4L + 2L * units + 16L > int64 body then same <- false
                    else
                        at <- at + 4
                        let mutable k = 0
                        while same && k < path.Length do
                            same <- BinaryPrimitives.ReadUInt16LittleEndian(data.Slice(at + 2 * k)) = uint16 path.[k]
                            k <- k + 1
                        at <- at + 2 * path.Length
                        same <- same && BinaryPrimitives.ReadInt64LittleEndian(data.Slice at) = length
                                     && BinaryPrimitives.ReadInt64LittleEndian(data.Slice(at + 8)) = ticks
                        at <- at + 16
                i <- i + 1
            if same && at = body && Fingerprint.Read(data.Slice(at, 16)) = sampled then ValueSome(Fingerprint.Read(data.Slice(at + 16, 16)))
            else ValueNone

    /// The cache file of a list of files under <paramref name="root"/>: named by the SHA-256 of the
    /// full paths' UTF-16 code units, separated by U+0000.
    let cachePath (root: string) (files: string[]) =
        let key = files |> Array.map Path.GetFullPath |> String.concat "\u0000"
        let units = Array.zeroCreate<byte> (2 * key.Length)
        for k in 0 .. key.Length - 1 do BinaryPrimitives.WriteUInt16LittleEndian(Span(units, 2 * k, 2), uint16 key.[k])
        MindLayout.modelFingerprint root (Convert.ToHexStringLower(SHA256.HashData(ReadOnlySpan units)))

    /// The content fingerprint of the model made of <paramref name="files"/> (in order) as it was
    /// loaded, when the files still are what <paramref name="loaded"/> recorded at loading: from
    /// the cache under <paramref name="root"/>, else computed with up to <paramref
    /// name="parallelism"/> leaves hashed at once and cached. Raises IOException when a file
    /// changed since loading or while it was read: the fingerprint would not name the content in
    /// memory.
    let get (root: string) (files: string[]) (loaded: FileStamp[]) (parallelism: int) : Fingerprint =
        if loaded.Length <> files.Length then
            raise (ArgumentException("One stamp per file", nameof loaded))
        let path = cachePath root files
        let stamps = describe files
        let unchanged () = Array.forall2 (fun (f: string) (s: FileStamp) -> FileStamp.Of f = s) files loaded
        if not (unchanged ()) then
            raise (IOException "The model's files changed since it was loaded")
        // The cache names the loaded content: its sizes, times and samples.
        let sampled = sample loaded
        let cached =
            try
                if File.Exists path then tryDecode (File.ReadAllBytes path) stamps sampled else ValueNone
            with
            | :? IOException
            | :? UnauthorizedAccessException -> ValueNone
        match cached with
        | ValueSome fp -> fp
        | ValueNone ->
            let fp = Fingerprint.ofFiles (stamps |> Array.map (fun (struct (p, _, _)) -> p)) parallelism
            if not (unchanged ()) then
                raise (IOException "The model's files changed while they were fingerprinted")
            try
                // A cache (checksummed, not flushed to the device): this file's temporaries a crash
                // left are swept, a failed write is only a miss later.
                Directory.CreateDirectory(Path.GetDirectoryName path) |> ignore
                Llama3.Storage.Durable.removeTemporariesOf path
                let bytes = encode stamps sampled fp
                Llama3.Storage.Durable.writeThrough path 1 false (fun stream -> stream.Write(bytes, 0, bytes.Length))
            with
            | :? IOException
            | :? UnauthorizedAccessException -> ()
            fp
