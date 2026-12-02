namespace Llama3.Mind

open System
open System.Buffers.Binary
open System.IO
open System.IO.Hashing
open System.Security.Cryptography
open System.Text
open Llama3.Core

/// Content fingerprints of models (Fingerprint.ofFiles over every file of the model), computed once
/// and kept under the host root in <c>root/%models/</c>: reading a model's every byte happens again
/// only when one of its files changes path, size or modification time.
///
/// A file rewritten in place with the same size and modification time keeps its cached
/// fingerprint: the cache trusts what the file system reports. One cache file per list of files,
/// named by the SHA-256 of the list: magic u64 "LLMODFP1", file count u32, then per file its full
/// path (u32 length, UTF-8), size i64 and modification time (UTC ticks) i64, then the fingerprint
/// (16 bytes), then CRC-32 of everything before it. A cache file that is missing, damaged or
/// describes other files is recomputed; one that cannot be written is not an error. The files must
/// still be the ones the model was loaded from (LoadedModel.SourceStamps), before and after they
/// are read.
module ModelFingerprints =

    /// The cache directory's name under the root ('%' keeps it apart from every user directory).
    [<Literal>]
    let DirectoryName = "%models"

    let private magic = BinaryPrimitives.ReadUInt64LittleEndian("LLMODFP1"B)

    /// What identifies the files on disk now: full path, size, modification time.
    let private describe (files: string[]) =
        files |> Array.map (fun f ->
            let full = Path.GetFullPath f
            let info = FileInfo full
            struct (full, info.Length, info.LastWriteTimeUtc.Ticks))

    let internal encode (stamps: struct (string * int64 * int64)[]) (fingerprint: Fingerprint) =
        use stream = new MemoryStream()
        use w = new BinaryWriter(stream, UTF8Encoding(false, true), true)
        w.Write magic
        w.Write(uint32 stamps.Length)
        for struct (path, size, ticks) in stamps do
            let bytes = Encoding.UTF8.GetBytes path
            w.Write(uint32 bytes.Length)
            w.Write bytes
            w.Write size
            w.Write ticks
        let fp = Array.zeroCreate<byte> 16
        fingerprint.WriteTo(Span fp)
        w.Write fp
        w.Flush()
        let body = stream.ToArray()
        let crc = Array.zeroCreate<byte> 4
        BinaryPrimitives.WriteUInt32LittleEndian(Span crc, Crc32.HashToUInt32(ReadOnlySpan body))
        Array.append body crc

    /// The fingerprint a cache file holds, when it is intact and describes exactly these files.
    let internal tryDecode (bytes: byte[]) (stamps: struct (string * int64 * int64)[]) =
        if bytes.Length < 8 + 4 + 16 + 4 then ValueNone
        elif BinaryPrimitives.ReadUInt32LittleEndian(ReadOnlySpan(bytes, bytes.Length - 4, 4)) <> Crc32.HashToUInt32(ReadOnlySpan(bytes, 0, bytes.Length - 4)) then ValueNone
        else
            try
                use r = new BinaryReader(new MemoryStream(bytes, 0, bytes.Length - 4), UTF8Encoding(false, true))
                if r.ReadUInt64() <> magic || int64 (r.ReadUInt32()) <> int64 stamps.Length then ValueNone
                else
                    let mutable same = true
                    for struct (path, size, ticks) in stamps do
                        // Every field is read whatever the comparison says, and lengths are bounded
                        // by what is left.
                        let length = int64 (r.ReadUInt32())
                        if length > r.BaseStream.Length - r.BaseStream.Position then raise (EndOfStreamException())
                        let stored = Encoding.UTF8.GetString(r.ReadBytes(int length))
                        let storedSize = r.ReadInt64()
                        let storedTicks = r.ReadInt64()
                        same <- same && stored = path && storedSize = size && storedTicks = ticks
                    let fp = r.ReadBytes 16
                    if same && fp.Length = 16 && r.BaseStream.Position = r.BaseStream.Length then ValueSome(Fingerprint.Read(ReadOnlySpan fp))
                    else ValueNone
            with
            | :? EndOfStreamException
            | :? DecoderFallbackException -> ValueNone

    /// The cache file of a list of files under <paramref name="root"/>.
    let cachePath (root: string) (files: string[]) =
        let key = files |> Array.map Path.GetFullPath |> String.concat "\u0000"
        Path.Combine(Path.GetFullPath root, DirectoryName, Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes key)) + ".fp")

    /// The content fingerprint of the model made of <paramref name="files"/> (in order) as it was
    /// loaded, when the files still are what <paramref name="loaded"/> recorded at loading: from the
    /// cache under <paramref name="root"/>, else computed with up to <paramref name="parallelism"/>
    /// leaves hashed at once and cached. Raises IOException when a file changed since loading or
    /// while it was read: the fingerprint would not name the content in memory.
    let get (root: string) (files: string[]) (loaded: FileStamp[]) (parallelism: int) : Fingerprint =
        if loaded.Length <> files.Length then
            raise (ArgumentException("One stamp per file", nameof loaded))
        let path = cachePath root files
        let stamps = describe files
        let matches (current: struct (string * int64 * int64)[]) =
            Array.forall2 (fun (struct (_, size, ticks)) (s: FileStamp) -> size = s.Size && ticks = s.WriteTicks) current loaded
        if not (matches stamps) then
            raise (IOException "The model's files changed since it was loaded")
        let cached =
            try
                if File.Exists path then tryDecode (File.ReadAllBytes path) stamps else ValueNone
            with
            | :? IOException
            | :? UnauthorizedAccessException -> ValueNone
        match cached with
        | ValueSome fp -> fp
        | ValueNone ->
            let fp = Fingerprint.ofFiles (stamps |> Array.map (fun (struct (p, _, _)) -> p)) parallelism
            if not (matches (describe files)) then
                raise (IOException "The model's files changed while they were fingerprinted")
            try
                // A cache (checksummed, not flushed to the device): this file's temporaries a crash
                // left are swept, a failed write is only a miss later.
                Directory.CreateDirectory(Path.GetDirectoryName path) |> ignore
                Llama3.Storage.Durable.removeTemporariesOf path
                let bytes = encode stamps fp
                Llama3.Storage.Durable.writeThrough path 1 false (fun stream -> stream.Write(bytes, 0, bytes.Length))
            with
            | :? IOException
            | :? UnauthorizedAccessException -> ()
            fp
