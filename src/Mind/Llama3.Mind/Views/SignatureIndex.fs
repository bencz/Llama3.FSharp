namespace Llama3.Mind

open System
open System.Threading
open System.Numerics
open Llama3.Simd
open Llama3.Backend.Cpu

/// A row chosen by its signature: its row and its Hamming distance to the query's signature.
[<Struct>]
type SignatureMatch = { Row: int; Distance: int }

/// The signatures of a view's rows in RAM, laid out for HammingBlocks: chunks of 16384 rows that
/// never move once allocated, each of 2048 blocks of eight rows with their words transposed (word w
/// of row 8b + j at ((b * W + w) * 8 + j)), and a bit per row saying whether the row holds a
/// signature. A query computes the distance of every row of a chunk with one kernel call and keeps
/// the nearest, the chunks in parallel on the host's CPU pool; memory is 8 W bytes per row plus a
/// bit, and a query's own O(chunks x count).
///
/// One writer (Set, Clear) and any number of readers on other threads at once, without a lock: a
/// chunk is published before the bit of any row in it, a row's words are written before its bit is
/// set (release) and its bit cleared before its words are, and a reader snapshots the rows and the
/// chunks once (acquire). The scan of a chunk reads its row bits (acquire) before its words, so a
/// row it takes is scored from the words that set it; only a row written again while the scan runs
/// may be scored from words of both writes (the distance only chooses candidates, which their
/// stored vectors then judge). The list of chunks grows by doubling.
[<Sealed>]
type SignatureIndex(words: int, kernels: VectorKernels) =
    do if words < 1 then raise (ArgumentOutOfRangeException(nameof words, words, "At least one word"))
    // The geometry of the row bits (RowChunks): chunk c of signatures pairs with chunk c of bits.
    static let ChunkRows = RowChunks.Rows
    static let ChunkShift = RowChunks.Shift
    let store = ChunkList<uint64>(ChunkRows * words)
    let filled = RowBits()
    let mutable rows = 0
    let mutable held = 0

    /// One chunk's distances, per thread (the chunks of a query run on the pool's threads).
    [<ThreadStatic; DefaultValue>]
    static val mutable private distances: int[]

    static member private Distances =
        if isNull SignatureIndex.distances then SignatureIndex.distances <- Array.zeroCreate ChunkRows
        SignatureIndex.distances

    /// One chunk's row bits as a query read them, per thread.
    [<ThreadStatic; DefaultValue>]
    static val mutable private bits: uint64[]

    static member private Bits =
        if isNull SignatureIndex.bits then SignatureIndex.bits <- Array.zeroCreate RowChunks.BitWords
        SignatureIndex.bits

    /// Words per signature.
    member _.Words = words
    /// One past the highest row ever set (rows below it may still be empty).
    member _.Rows = Volatile.Read(&rows)
    /// Rows that hold a signature.
    member _.Held = Volatile.Read(&held)

    /// Whether <paramref name="row"/> holds a signature.
    member _.Holds(row: int) = filled.Get row

    /// Sets the signature of <paramref name="row"/> (Words words, the view's little-endian bit
    /// order).
    member this.Set(row: int, signature: ReadOnlySpan<uint64>) =
        if row < 0 then raise (ArgumentOutOfRangeException(nameof row, row, "A row is not negative"))
        if signature.Length <> words then invalidArg (nameof signature) $"%d{signature.Length} words where %d{words} are needed"
        let chunk = store.Ensure(row >>> ChunkShift)
        let inChunk = row &&& (ChunkRows - 1)
        let block = inChunk >>> 3
        let lane = inChunk &&& 7
        for w in 0 .. words - 1 do chunk.[(block * words + w) * 8 + lane] <- signature.[w]
        // The words, then the bit, then the row count: a reader that sees either sees the words.
        if filled.Set row then Volatile.Write(&held, held + 1)
        if row >= rows then Volatile.Write(&rows, row + 1)

    /// Forgets the signature of <paramref name="row"/> (the row no longer holds one).
    member _.Clear(row: int) =
        if row >= 0 && row < rows then
            // The bit first: a reader no longer takes the row before its words go.
            if filled.Clear row then Volatile.Write(&held, held - 1)
            // A chunk never allocated (rows set only past it) has no words to clear.
            let chunk = store.Existing(row >>> ChunkShift)
            if not (isNull chunk) then
                let inChunk = row &&& (ChunkRows - 1)
                for w in 0 .. words - 1 do chunk.[((inChunk >>> 3) * words + w) * 8 + (inChunk &&& 7)] <- 0UL

    /// The nearest <paramref name="count"/> rows of chunk <paramref name="c"/> into
    /// rows/distances[at ..]: a max-heap on (distance, -row) whose root is the worst row kept.
    /// Returns how many it kept.
    member private _.ChunkNearest(c: int, chunk: uint64[], live: uint64[], rows: int, query: ReadOnlySpan<uint64>, count: int, accept: int -> bool, heapRows: int[], heapDistances: int[], at: int) =
        let first = c <<< ChunkShift
        let used = min ChunkRows (rows - first)
        let mutable size = 0
        // A chunk not allocated, or without a bit set, holds no row.
        if used > 0 && not (isNull chunk) && not (isNull live) then
            let distances = SignatureIndex.Distances
            // The rows held, read with acquire before the words: a row taken was set before its
            // words were read, so they are the words that set it.
            let bits = SignatureIndex.Bits
            for w in 0 .. RowChunks.BitWords - 1 do bits.[w] <- Volatile.Read(&live.[w])
            let worse (a: int) (b: int) =
                heapDistances.[at + a] > heapDistances.[at + b] || (heapDistances.[at + a] = heapDistances.[at + b] && heapRows.[at + a] < heapRows.[at + b])
            let swap (a: int) (b: int) =
                let r = heapRows.[at + a]
                let d = heapDistances.[at + a]
                heapRows.[at + a] <- heapRows.[at + b]
                heapDistances.[at + a] <- heapDistances.[at + b]
                heapRows.[at + b] <- r
                heapDistances.[at + b] <- d
            let rec up (i: int) =
                if i > 0 then
                    let parent = (i - 1) >>> 1
                    if worse i parent then
                        swap i parent
                        up parent
            let rec down (i: int) (size: int) =
                let l = 2 * i + 1
                let r = l + 1
                let mutable top = i
                if l < size && worse l top then top <- l
                if r < size && worse r top then top <- r
                if top <> i then
                    swap i top
                    down top size
            let blocks = (used + 7) >>> 3
            kernels.HammingBlocks(query, ReadOnlySpan(chunk, 0, blocks * 8 * words), Span(distances, 0, 8 * blocks))
            let lanes = Vector<int>.Count
            let mutable i = 0
            while i < used do
                // Once the heap is full, a group of rows none of which is as near as its worst is
                // skipped by one comparison.
                if size = count && i + lanes <= used
                   && Vector.LessThanOrEqualAny(Vector<int>(ReadOnlySpan(distances, i, lanes)), Vector<int>(heapDistances.[at])) |> not then
                    i <- i + lanes
                else
                    let stop = min used (i + lanes)
                    while i < stop do
                        if (bits.[i >>> 6] >>> (i &&& 63)) &&& 1UL = 1UL then
                            let d = distances.[i]
                            let row = first + i
                            // Rows come in increasing order: at an equal distance the new row wins.
                            if size < count then
                                if accept row then
                                    heapRows.[at + size] <- row
                                    heapDistances.[at + size] <- d
                                    size <- size + 1
                                    up (size - 1)
                            elif d <= heapDistances.[at] && accept row then
                                heapRows.[at] <- row
                                heapDistances.[at] <- d
                                down 0 size
                        i <- i + 1
        size

    /// The <paramref name="count"/> rows nearest to <paramref name="query"/> (Words words) among
    /// those that hold a signature and that <paramref name="accept"/> takes, nearest first; of two
    /// at the same distance the later row (the newer episode) comes first. <c>accept</c> is asked
    /// only about rows near enough to enter, possibly from several threads at once. The chunks run
    /// as one job on the host's CPU pool (CpuWorkerPool.Host, admitted by the caller's priority):
    /// each takes one HammingBlocks call and keeps its own nearest rows in a heap, and the chunks'
    /// rows are merged in that order, so the result does not depend on the threads. O(rows + entries
    /// log count) work; a query's memory is a heap per chunk of min(count, rows held, 16384) rows.
    /// The job is one of the host pool's: Nearest is not called from a chunk of another job on that
    /// pool (the pool refuses a job inside its own, InvalidOperationException, once the index has
    /// more than one chunk and the pool has workers).
    member this.Nearest(query: ReadOnlySpan<uint64>, count: int, accept: int -> bool) : SignatureMatch[] =
        if query.Length <> words then invalidArg (nameof query) $"%d{query.Length} words where %d{words} are needed"
        if count < 0 then raise (ArgumentOutOfRangeException(nameof count, count, "Not negative"))
        // The snapshot: the row count first, then what it covers (published before it).
        let rows = Volatile.Read(&rows)
        let chunks = store.Snapshot
        let bits = filled.Chunks
        let count = min count (Volatile.Read(&held))
        if count = 0 || rows = 0 then Array.empty
        else
            let n = min chunks.Length ((rows + ChunkRows - 1) >>> ChunkShift)
            // A chunk keeps at most its rows: the stride of its heap.
            let stride = min count ChunkRows
            let heapRows = Array.zeroCreate<int> (n * stride)
            let heapDistances = Array.zeroCreate<int> (n * stride)
            let sizes = Array.zeroCreate<int> n
            let q = query.ToArray()
            let job =
                { new IChunkJob with
                    member _.Execute c =
                        let bitsOf = if c < bits.Length then Volatile.Read(&bits.[c]) else null
                        sizes.[c] <- this.ChunkNearest(c, Volatile.Read(&chunks.[c]), bitsOf, rows, ReadOnlySpan q, stride, accept, heapRows, heapDistances, c * stride) }
            CpuWorkerPool.Host.Run(job, n)
            let found = Array.zeroCreate<SignatureMatch> (Array.sum sizes)
            let mutable k = 0
            for c in 0 .. n - 1 do
                for i in 0 .. sizes.[c] - 1 do
                    found.[k] <- { Row = heapRows.[c * stride + i]; Distance = heapDistances.[c * stride + i] }
                    k <- k + 1
            Array.sortInPlaceWith (fun (a: SignatureMatch) (b: SignatureMatch) -> if a.Distance <> b.Distance then compare a.Distance b.Distance else compare b.Row a.Row) found
            if found.Length > count then Array.sub found 0 count else found
