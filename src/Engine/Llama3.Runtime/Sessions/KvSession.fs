namespace Llama3.Runtime

open System
open System.Buffers
open System.Buffers.Binary
open System.IO
open System.IO.Hashing
open System.IO.MemoryMappedFiles
open System.Runtime.CompilerServices
open System.Runtime.InteropServices
open System.Threading.Tasks
open Llama3.Core

/// Why a session file could not be restored. The engine's cache is then unknown past position 0.
type KvSessionError =
    /// Not a session file, or damaged (checksums, sizes, content hash).
    | Damaged of reason: string
    /// A session of another model (content fingerprint) or another geometry.
    | Foreign of reason: string
    /// More tokens than the engine's cache holds.
    | TooLong of tokens: int * capacity: int
    /// No session file.
    | Missing of path: string

/// A new file of a given length mapped read-write, written through byref spans (no pointer types).
/// Its space is reserved before it is mapped (fallocate on Linux): a full disk raises IOException
/// when the file is created instead of a fault when a page of a sparse mapping is written.
[<Sealed>]
type internal WritableMapping(path: string, length: int64) =
    let fileHandle = File.OpenHandle(path, FileMode.CreateNew, FileAccess.ReadWrite, FileShare.None, FileOptions.None, length)
    let file =
        try MemoryMappedFile.CreateFromFile(fileHandle, null, length, MemoryMappedFileAccess.ReadWrite, HandleInheritability.None, false)
        with _ ->
            fileHandle.Dispose()
            reraise ()
    let view =
        try file.CreateViewAccessor(0L, length, MemoryMappedFileAccess.ReadWrite)
        with _ ->
            file.Dispose()
            reraise ()
    let handle = view.SafeMemoryMappedViewHandle
    let mutable referenced = false
    do handle.DangerousAddRef(&referenced)
    let baseAddress = handle.DangerousGetHandle() + nativeint view.PointerOffset

    member _.Slice(offset: int64, count: int) : Span<byte> =
        if offset < 0L || count < 0 || offset + int64 count > length then
            raise (ArgumentOutOfRangeException(nameof offset, $"[%d{offset}, +%d{count}) outside a %d{length}-byte mapping"))
        let start = &Unsafe.AddByteOffset(&Unsafe.NullRef<byte>(), unativeint (baseAddress + nativeint offset))
        MemoryMarshal.CreateSpan(&start, count)

    member _.Flush() = view.Flush()

    interface IDisposable with
        member _.Dispose() =
            if referenced then handle.DangerousRelease()
            view.Dispose()
            file.Dispose()

/// The keys and values of one sequence (positions 0 .. n-1 over the identity block table) saved to a
/// file and restored into an engine, bit for bit.
///
/// File: a 64-byte header (magic "LLKVSES1", version 1, the token count at 16, layers at 20, KV heads
/// at 24, head dim at 28, the model's content fingerprint at 32, the content hash at 48, CRC-32 of
/// bytes 0..59 at 60), the tokens (i32), then for each model layer its keys and its values, each
/// [kv head][position][head dim] float32: independent of the block size and of the device each
/// layer's cache is on, so a session restores into any plan of the same model. Each run (one layer,
/// K or V, one head, every position) is contiguous; the content hash is the sum (mod 2^64) of
/// XxHash64 of the tokens (seed 0) and of each run (seed: its index + 1), computed over runs in
/// parallel. Both directions map the file and move blocks between the devices and the mapping in
/// groups through pooled buffers; restoring verifies everything before the engine's cache is
/// written.
[<RequireQualifiedAccess>]
module KvSession =

    [<Literal>]
    let HeaderSize = 64

    let private magic = BinaryPrimitives.ReadUInt64LittleEndian("LLKVSES1"B)

    /// Bytes moved between a device and the host at once: the group of blocks is as many blocks as
    /// fit (at least one), whatever the model's size.
    [<Literal>]
    let private GroupBytes = 64L <<< 20

    /// Blocks per group, and the floats of a block with its summaries, for a pool.
    let private grouping (pool: IKvPool) =
        let blockFloats = int64 pool.Layers * 2L * int64 pool.KvHeads * int64 pool.BlockSize * int64 pool.HeadDim
        let summaryFloats = if pool.HasKeySummaries then int64 pool.Layers * int64 pool.KvHeads * 2L * int64 pool.HeadDim else 0L
        let blocks = int (max 1L (GroupBytes / (4L * (blockFloats + summaryFloats))))
        if int64 blocks * (blockFloats + summaryFloats) > int64 Array.MaxLength then
            invalidOp "One KV block is larger than an array can hold"
        struct (blocks, int blockFloats, int summaryFloats)

    /// Bytes fed to a hash at once (Slice takes an int count).
    [<Literal>]
    let private HashChunk = 1 <<< 30

    /// The geometry every layer shares.
    let private geometry (engine: ExecutionEngine) =
        let struct (_, pool, _) = engine.KvLayers.[0]
        struct (engine.KvLayers.Length, pool.KvHeads, pool.HeadDim, pool.BlockSize)

    let private runIndex (kvHeads: int) (layer: int) (kind: int) (head: int) = (layer * 2 + kind) * kvHeads + head

    /// File offset of position <paramref name="position"/> of run <paramref name="run"/>.
    let private offsetOf (tokens: int) (headDim: int) (run: int) (position: int) =
        int64 HeaderSize + 4L * int64 tokens + 4L * (int64 run * int64 tokens + int64 position) * int64 headDim

    /// Reads a file's bytes (a mapping).
    type private Slicer = delegate of offset: int64 * count: int -> ReadOnlySpan<byte>

    /// XxHash64 of <paramref name="length"/> bytes at <paramref name="offset"/>, fed in chunks.
    let private hashRange (slice: Slicer) (offset: int64) (length: int64) (seed: int64) =
        let hash = XxHash64 seed
        let mutable at = 0L
        while at < length do
            let count = int (min (int64 HashChunk) (length - at))
            hash.Append(slice.Invoke(offset + at, count))
            at <- at + int64 count
        hash.GetCurrentHashAsUInt64()

    /// The content hash over a file's tokens and runs.
    let private contentHash (runs: int) (tokens: int) (headDim: int) (slice: Slicer) =
        let runHashes = Array.zeroCreate<uint64> runs
        let runBytes = 4L * int64 tokens * int64 headDim
        Parallel.For(0, runs, fun r -> runHashes.[r] <- hashRange slice (offsetOf tokens headDim r 0) runBytes (int64 r + 1L)) |> ignore
        let mutable sum = hashRange slice (int64 HeaderSize) (4L * int64 tokens) 0L
        for h in runHashes do sum <- sum + h
        sum

    /// The pools and, for each, its model layers in pool-layer order.
    let private poolsOf (engine: ExecutionEngine) =
        engine.KvLayers
        |> Array.mapi (fun layer (struct (backend, pool, poolLayer)) -> struct (layer, backend, pool, poolLayer))
        |> Array.groupBy (fun (struct (_, _, pool, _)) -> pool)
        |> Array.map (fun (pool, members) ->
            let struct (_, backend, _, _) = members.[0]
            struct (backend, pool, members |> Array.map (fun (struct (layer, _, _, poolLayer)) -> struct (layer, poolLayer))))

    /// Writes the cache of positions 0 .. tokens.Length - 1 of <paramref name="engine"/> and the
    /// tokens they hold to <paramref name="path"/>, through <c>path.tmp</c> renamed over it: one
    /// writer per path at a time.
    let save (engine: ExecutionEngine) (fingerprint: Fingerprint) (tokens: int[]) (path: string) =
        let struct (layers, kvHeads, headDim, blockSize) = geometry engine
        let n = tokens.Length
        let runs = layers * 2 * kvHeads
        // One name per session: a temporary file a crash left behind is replaced, never accumulated.
        let temporary = path + ".tmp"
        File.Delete temporary
        try
            do
                use file = new WritableMapping(temporary, offsetOf n headDim runs 0)
                let tokenBytes = file.Slice(int64 HeaderSize, 4 * n)
                for i in 0 .. n - 1 do BinaryPrimitives.WriteInt32LittleEndian(tokenBytes.Slice(4 * i), tokens.[i])
                let blocks = (n + blockSize - 1) / blockSize
                for struct (backend, pool, members) in poolsOf engine do
                    let struct (groupBlocks, blockFloats, summaryFloats) = grouping pool
                    let ids = Array.zeroCreate<int> groupBlocks
                    let buffer = ArrayPool<float32>.Shared.Rent(groupBlocks * (blockFloats + summaryFloats))
                    try
                        let mutable first = 0
                        while first < blocks do
                            let count = min groupBlocks (blocks - first)
                            for i in 0 .. count - 1 do ids.[i] <- first + i
                            backend.ReadBlocks(pool, ids, count, buffer)
                            for i in 0 .. count - 1 do
                                let block = first + i
                                let rows = min blockSize (n - block * blockSize)
                                for struct (layer, poolLayer) in members do
                                    for kind in 0 .. 1 do
                                        for head in 0 .. kvHeads - 1 do
                                            let start = i * blockFloats + ((poolLayer * 2 + kind) * kvHeads + head) * blockSize * headDim
                                            let run = runIndex kvHeads layer kind head
                                            MemoryMarshal.AsBytes(ReadOnlySpan(buffer, start, rows * headDim))
                                                .CopyTo(file.Slice(offsetOf n headDim run (block * blockSize), 4 * rows * headDim))
                            first <- first + count
                    finally
                        ArrayPool<float32>.Shared.Return buffer
                let hash = contentHash runs n headDim (Slicer(fun offset count -> Span<byte>.op_Implicit (file.Slice(offset, count))))
                let header = file.Slice(0L, HeaderSize)
                header.Clear()
                BinaryPrimitives.WriteUInt64LittleEndian(header, magic)
                BinaryPrimitives.WriteUInt32LittleEndian(header.Slice 8, 1u)
                BinaryPrimitives.WriteInt32LittleEndian(header.Slice 16, n)
                BinaryPrimitives.WriteInt32LittleEndian(header.Slice 20, layers)
                BinaryPrimitives.WriteInt32LittleEndian(header.Slice 24, kvHeads)
                BinaryPrimitives.WriteInt32LittleEndian(header.Slice 28, headDim)
                fingerprint.WriteTo(header.Slice(32, 16))
                BinaryPrimitives.WriteUInt64LittleEndian(header.Slice 48, hash)
                BinaryPrimitives.WriteUInt32LittleEndian(header.Slice 60, Crc32.HashToUInt32(Span<byte>.op_Implicit (header.Slice(0, 60))))
                file.Flush()
            File.Move(temporary, path, true)
        with _ ->
            try File.Delete temporary with _ -> ()
            reraise ()

    /// Restores a session file into <paramref name="engine"/>: returns the tokens whose keys and
    /// values now occupy positions 0 .. n-1, or why it cannot. Everything is verified (presence,
    /// header, sizes, model, geometry, capacity, content hash) before <paramref name="claim"/> is
    /// called and the cache is written; a refusal changes nothing.
    let restore (engine: ExecutionEngine) (fingerprint: Fingerprint) (path: string) (claim: unit -> unit) : Result<int[], KvSessionError> =
        let struct (layers, kvHeads, headDim, blockSize) = geometry engine
        let runs = layers * 2 * kvHeads
        if not (File.Exists path) then Error(Missing path)
        elif FileInfo(path).Length < int64 HeaderSize then Error(Damaged "shorter than a header")
        else
            use file = new MappedFile(path)
            let header = file.Slice(0L, HeaderSize)
            let n = BinaryPrimitives.ReadInt32LittleEndian(header.Slice 16)
            let fileLayers = BinaryPrimitives.ReadInt32LittleEndian(header.Slice 20)
            let fileHeads = BinaryPrimitives.ReadInt32LittleEndian(header.Slice 24)
            let fileDim = BinaryPrimitives.ReadInt32LittleEndian(header.Slice 28)
            let expectedHash = BinaryPrimitives.ReadUInt64LittleEndian(header.Slice 48)
            let capacity = min engine.Plan.Capacity engine.Transformer.CacheCapacity
            if BinaryPrimitives.ReadUInt64LittleEndian header <> magic
               || BinaryPrimitives.ReadUInt32LittleEndian(header.Slice 8) <> 1u
               || BinaryPrimitives.ReadUInt32LittleEndian(header.Slice 60) <> Crc32.HashToUInt32(header.Slice(0, 60)) then
                Error(Damaged "not a session file, or a damaged header")
            elif Fingerprint.Read(header.Slice(32, 16)) <> fingerprint then Error(Foreign "another model")
            elif fileLayers <> layers || fileHeads <> kvHeads || fileDim <> headDim then
                Error(Foreign $"geometry %d{fileLayers}x%d{fileHeads}x%d{fileDim}, the engine has %d{layers}x%d{kvHeads}x%d{headDim}")
            elif n < 0 || offsetOf n headDim runs 0 <> file.Length then Error(Damaged "the size does not match the token count")
            elif n > capacity then Error(TooLong(n, capacity))
            else
                file.Prefetch(0L, file.Length)
                if contentHash runs n headDim (Slicer(fun offset count -> file.Slice(offset, count))) <> expectedHash then
                    Error(Damaged "the content hash does not match")
                else
                    let tokenBytes = file.Slice(int64 HeaderSize, 4 * n)
                    let tokens = Array.zeroCreate<int> n
                    for i in 0 .. n - 1 do tokens.[i] <- BinaryPrimitives.ReadInt32LittleEndian(tokenBytes.Slice(4 * i))
                    // Verified: only now does the caller give up what the cache held.
                    claim ()
                    let blocks = (n + blockSize - 1) / blockSize
                    for struct (backend, pool, members) in poolsOf engine do
                        let struct (groupBlocks, blockFloats, summaryFloats) = grouping pool
                        let ids = Array.zeroCreate<int> groupBlocks
                        let buffer = ArrayPool<float32>.Shared.Rent(groupBlocks * (blockFloats + summaryFloats))
                        try
                            let mutable first = 0
                            while first < blocks do
                                let count = min groupBlocks (blocks - first)
                                Array.Clear(buffer, 0, count * (blockFloats + summaryFloats))
                                for i in 0 .. count - 1 do
                                    ids.[i] <- first + i
                                    let block = first + i
                                    let rows = min blockSize (n - block * blockSize)
                                    for struct (layer, poolLayer) in members do
                                        for kind in 0 .. 1 do
                                            for head in 0 .. kvHeads - 1 do
                                                let start = i * blockFloats + ((poolLayer * 2 + kind) * kvHeads + head) * blockSize * headDim
                                                let run = runIndex kvHeads layer kind head
                                                file.Slice(offsetOf n headDim run (block * blockSize), 4 * rows * headDim)
                                                    .CopyTo(MemoryMarshal.AsBytes(Span(buffer, start, rows * headDim)))
                                    // Key summaries (min and max of each dimension over the block's
                                    // rows), derived from the keys just read, as SummarizeKeys does.
                                    if summaryFloats > 0 then
                                        for poolLayer in 0 .. pool.Layers - 1 do
                                            for head in 0 .. kvHeads - 1 do
                                                let keys = i * blockFloats + ((poolLayer * 2) * kvHeads + head) * blockSize * headDim
                                                let summary = count * blockFloats + i * summaryFloats + (poolLayer * kvHeads + head) * 2 * headDim
                                                for d in 0 .. headDim - 1 do
                                                    let mutable lo = buffer.[keys + d]
                                                    let mutable hi = lo
                                                    for r in 1 .. rows - 1 do
                                                        let v = buffer.[keys + r * headDim + d]
                                                        if v < lo then lo <- v
                                                        if v > hi then hi <- v
                                                    buffer.[summary + d] <- lo
                                                    buffer.[summary + headDim + d] <- hi
                                backend.WriteBlocks(pool, ids, count, buffer)
                                first <- first + count
                        finally
                            ArrayPool<float32>.Shared.Return buffer
                    Ok tokens
