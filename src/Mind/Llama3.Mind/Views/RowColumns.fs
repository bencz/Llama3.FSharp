namespace Llama3.Mind

open System
open System.Threading

/// A list of chunks of a fixed number of values that never move once published: one writer,
/// readers on any thread without a lock. A chunk is allocated before the slot or the list that
/// holds it is published (release writes, read with acquire), so a reader that finds a chunk finds
/// it whole; slots past the chunks allocated are null. The list grows by doubling, so growing to C
/// chunks copies O(C) references in all.
[<Sealed>]
type internal ChunkList<'T>(length: int) =
    let mutable chunks: 'T[][] = Array.empty

    /// The chunks as published now (a reader's snapshot); a null slot is a chunk never allocated.
    member _.Snapshot = Volatile.Read(&chunks)

    /// Chunk <paramref name="c"/> (not negative) as published (any thread), null when it was never
    /// allocated.
    member _.Published(c: int) : 'T[] =
        let cs = Volatile.Read(&chunks)
        if c >= cs.Length then null else Volatile.Read(&cs.[c])

    /// Chunk <paramref name="c"/> (not negative) as the writer sees it (the writer only), null when
    /// it was never allocated.
    member _.Existing(c: int) : 'T[] = if c < chunks.Length then chunks.[c] else null

    /// Chunk <paramref name="c"/> (not negative), allocated (zeroed) and published when it was not
    /// (the writer only).
    member _.Ensure(c: int) : 'T[] =
        if c < chunks.Length then
            let chunk = chunks.[c]
            if isNull chunk then
                let fresh = Array.zeroCreate length
                Volatile.Write(&chunks.[c], fresh)
                fresh
            else chunk
        else
            let grown = Array.zeroCreate<'T[]> (max (c + 1) (2 * chunks.Length))
            Array.blit chunks 0 grown 0 chunks.Length
            let fresh = Array.zeroCreate length
            grown.[c] <- fresh
            Volatile.Write(&chunks, grown)
            fresh

/// The row geometry of RowBits, RowValues, RowLongs and the signature index: chunks of 16384
/// rows, so chunk c of each covers the same rows (a scan pairs a chunk of signatures with the
/// chunk of row bits of the same index).
module internal RowChunks =
    [<Literal>]
    let Shift = 14

    /// Rows per chunk.
    [<Literal>]
    let Rows = 1 <<< Shift

    [<Literal>]
    let Mask = Rows - 1

    /// The 64-bit words of a chunk of row bits.
    [<Literal>]
    let BitWords = Rows >>> 6

    let checkRow (row: int) =
        if row < 0 then raise (ArgumentOutOfRangeException(nameof row, row, "A row is not negative"))

/// A set of rows, a bit each, in chunks of 16384 rows (ChunkList): one writer, readers on any
/// thread without a lock. A bit is written with release semantics and Get reads it with acquire,
/// so a reader that sees a row in the set sees what the writer did before adding it.
[<Sealed>]
type internal RowBits() =
    let bitWords = ChunkList<uint64>(RowChunks.BitWords)

    /// The chunks as published now (a reader's snapshot); a null chunk holds no row.
    member _.Chunks = bitWords.Snapshot

    /// Whether <paramref name="row"/> is in the set.
    member _.Get(row: int) =
        if row < 0 then false
        else
            let chunk = bitWords.Published(row >>> RowChunks.Shift)
            not (isNull chunk) && (Volatile.Read(&chunk.[(row &&& RowChunks.Mask) >>> 6]) >>> (row &&& 63)) &&& 1UL = 1UL

    /// Adds <paramref name="row"/> (the writer only); returns whether it was not in the set.
    member _.Set(row: int) =
        RowChunks.checkRow row
        let word = &(bitWords.Ensure(row >>> RowChunks.Shift)).[(row &&& RowChunks.Mask) >>> 6]
        let mask = 1UL <<< (row &&& 63)
        if word &&& mask = 0UL then
            Volatile.Write(&word, word ||| mask)
            true
        else false

    /// Removes <paramref name="row"/> (the writer only); returns whether it was in the set.
    member _.Clear(row: int) =
        let chunk = if row < 0 then null else bitWords.Existing(row >>> RowChunks.Shift)
        if isNull chunk then false
        else
            let word = &chunk.[(row &&& RowChunks.Mask) >>> 6]
            let mask = 1UL <<< (row &&& 63)
            if word &&& mask <> 0UL then
                Volatile.Write(&word, word &&& ~~~mask)
                true
            else false

/// An int per row, in chunks of 16384 rows (ChunkList): one writer, readers on any thread without a
/// lock (a value is written with release semantics and read with acquire; a row never set reads
/// as 0).
[<Sealed>]
type internal RowValues() =
    let values = ChunkList<int>(RowChunks.Rows)

    /// The value of <paramref name="row"/>, 0 when never set.
    member _.Get(row: int) =
        if row < 0 then 0
        else
            let chunk = values.Published(row >>> RowChunks.Shift)
            if isNull chunk then 0 else Volatile.Read(&chunk.[row &&& RowChunks.Mask])

    /// Sets the value of <paramref name="row"/> (the writer only).
    member _.Set(row: int, value: int) =
        RowChunks.checkRow row
        Volatile.Write(&(values.Ensure(row >>> RowChunks.Shift)).[row &&& RowChunks.Mask], value)

/// An int64 per row, in chunks of 16384 rows (ChunkList): one writer, readers on any thread without
/// a lock (a value is written with release semantics and read with acquire, whole: two fields
/// packed in one value are never seen torn; a row never set reads as 0).
[<Sealed>]
type internal RowLongs() =
    let values = ChunkList<int64>(RowChunks.Rows)

    /// The value of <paramref name="row"/>, 0 when never set.
    member _.Get(row: int) =
        if row < 0 then 0L
        else
            let chunk = values.Published(row >>> RowChunks.Shift)
            if isNull chunk then 0L else Volatile.Read(&chunk.[row &&& RowChunks.Mask])

    /// Sets the value of <paramref name="row"/> (the writer only).
    member _.Set(row: int, value: int64) =
        RowChunks.checkRow row
        Volatile.Write(&(values.Ensure(row >>> RowChunks.Shift)).[row &&& RowChunks.Mask], value)
