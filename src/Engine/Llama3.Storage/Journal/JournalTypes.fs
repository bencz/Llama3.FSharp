namespace Llama3.Storage

open System
open System.IO

type JournalOptions =
    { /// A segment is closed once the next record would take it past this size (a record larger
      /// than a whole segment gets a segment of its own). At most JournalFormat.MaxSegmentBytes.
      SegmentBytes: int64 }

    static member Default = { SegmentBytes = 64L <<< 20 }

/// Why a journal could not be opened, or where a verification found damage. A journal that fails
/// to open is left as it was found.
type JournalError =
    /// Committed data is damaged or missing: the file, the byte offset and what was found.
    | Corrupt of file: string * offset: int64 * reason: string
    | Unreadable of path: string * reason: string

/// What opening a journal found and read.
type RecoveryReport =
    { /// Segments found on disk and kept (0 when the journal started empty).
      Segments: int
      /// The committed records (the LSN the commit file vouches for).
      Records: uint64
      /// Bytes past the committed LSN, written by a commit that never completed, cut from the end.
      DiscardedBytes: int64
      DiscardedSegments: int
      /// Sealed segments opened through their index, without reading them.
      IndexedSegments: int
      /// Segment bytes read and verified record by record: the last segment, and sealed segments
      /// whose index was missing or stale (it is rebuilt).
      WalkedBytes: int64 }

/// Receives records in LSN order; returning false stops the scan.
[<AbstractClass>]
type RecordVisitor() =
    abstract Visit: lsn: uint64 * kind: uint32 * payload: ReadOnlySpan<byte> -> bool

/// Damage found while reading, raised as an InvalidDataException that carries where it is.
module internal JournalDamage =

    let private pathKey = "Llama3.Storage.Journal.Path"
    let private offsetKey = "Llama3.Storage.Journal.Offset"

    let create (path: string) (offset: int64) (message: string) =
        let ex = InvalidDataException message
        ex.Data.[pathKey] <- path
        ex.Data.[offsetKey] <- offset
        ex

    /// Where the damage an exception reports is, when a journal raised it.
    let tryLocation (ex: InvalidDataException) =
        match ex.Data.[pathKey], ex.Data.[offsetKey] with
        | (:? string as path), (:? int64 as offset) -> ValueSome(struct (path, offset))
        | _ -> ValueNone
