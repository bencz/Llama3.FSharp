namespace Llama3.Storage

open System
open System.IO
open System.Threading
open Microsoft.Win32.SafeHandles

/// Record offsets of one segment, in order (the offset of record firstLsn + i at i). The writer
/// appends; readers read entries below the published count without locks: chunks never move, the
/// chunk table is replaced (never resized in place), and both are published with release writes.
[<Sealed>]
type internal OffsetTable() =
    static let chunkBits = 14
    static let chunkSize = 1 <<< chunkBits
    let mutable chunks: int[][] = Array.Empty<int[]>()
    let mutable count = 0

    member _.Add(offset: int) =
        let c = count >>> chunkBits
        if c = chunks.Length then
            let grown = Array.zeroCreate<int[]> (max 4 (2 * chunks.Length))
            Array.blit chunks 0 grown 0 chunks.Length
            grown.[c] <- Array.zeroCreate chunkSize
            Volatile.Write(&chunks, grown)
        elif isNull chunks.[c] then chunks.[c] <- Array.zeroCreate chunkSize
        chunks.[c].[count &&& (chunkSize - 1)] <- offset
        Volatile.Write(&count, count + 1)

    member _.Count = Volatile.Read &count

    /// Offset of entry <paramref name="i"/> (below Count).
    member _.Get(i: int) =
        let table = Volatile.Read &chunks
        int64 table.[i >>> chunkBits].[i &&& (chunkSize - 1)]

/// What healing a segment's table did.
type internal HealOutcome =
    | Replaced
    | Retry
    | Failed

/// A segment file. The active one has its table from the start; a sealed one opened through its
/// index loads its table on first use (from the index, or by walking the segment when the index
/// went bad after opening). A table that came from an index is replaced, once, by one walked from
/// the segment when a read through it finds damage (Heal): an index that passed its checks but
/// does not describe the records cannot make healthy records unreadable.
[<Sealed>]
type internal Segment(path: string, firstLsn: uint64, ordinal: int, handle: SafeFileHandle, initial: Lazy<OffsetTable>, sealedCount: int, fromIndex: bool) =
    let mutable table = initial
    let mutable healable = fromIndex
    let healLock = obj ()
    member _.Path = path
    member _.FirstLsn = firstLsn
    member _.Ordinal = ordinal
    member _.Handle = handle
    member _.Table = (Volatile.Read &table).Value
    /// Records in the segment: those indexed so far (committed or not) once the table is loaded,
    /// else the count its index states.
    member _.Count =
        let t = Volatile.Read &table
        if t.IsValueCreated then t.Value.Count else sealedCount
    /// Bytes assigned to records, written or still pending (writer only).
    member val Reserved = 0L with get, set
    /// End of the last committed record: readers never look past it.
    member val DurableEnd = 0L with get, set

    /// After a read through <paramref name="observed"/> found damage: Replaced when this call
    /// replaced a table that came from the index by a different one <paramref name="walk"/> rebuilt
    /// from the segment; Retry when another reader already replaced it; Failed when the walked
    /// table is the same (the damage is in the records), the walk fails, or the table was healed
    /// before.
    member _.Heal(observed: OffsetTable, walk: unit -> OffsetTable voption) : HealOutcome =
        lock healLock (fun () ->
            if not (obj.ReferenceEquals((Volatile.Read &table).Value, observed)) then Retry
            elif not healable then Failed
            else
                healable <- false
                match walk () with
                | ValueSome walked when walked.Count <> observed.Count || Seq.exists (fun i -> walked.Get i <> observed.Get i) (seq { 0 .. walked.Count - 1 }) ->
                    Volatile.Write(&table, Lazy<OffsetTable>.CreateFromValue walked)
                    Replaced
                | _ -> Failed)

[<Sealed>]
type internal Pending(segment: Segment, offset: int64) =
    member _.Segment = segment
    member _.Offset = offset
    member val Buffer: byte[] = Array.Empty<byte>() with get, set
    member val Length = 0 with get, set
