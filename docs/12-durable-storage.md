# Durable storage

> Block on state that must survive crashes and power cuts: the append-only journal (segments,
> records, the commit file, group commit, recovery), directory claims and atomic file replacement.
> Code: `src/Engine/Llama3.Storage`.

## 1. The journal (`Journal/Journal.fs`, `Journal/JournalFormat.fs`)

A `Journal` is an append-only log of typed records in one directory, numbered by LSN from 1. It
is a source of truth: anything else a store keeps is rebuilt from it.

| Member | Meaning |
|---|---|
| `Journal.Open(directory, options)` | opens (and recovers) the journal, creating an empty one in an empty directory; `Error` when committed data is damaged or the directory cannot be read |
| `Append(kind, payload)` | buffers a record and returns its LSN; nothing is durable yet |
| `Commit()` | makes every appended record durable; returns the durable LSN |
| `Scan(fromLsn, visitor)` | visits committed records in order, until the visitor returns false |
| `Read(lsn)` | the kind and payload of one committed record |
| `LastLsn`, `DurableLsn`, `Recovery`, `Commits`, `Flushes` | state, what opening found, and commit statistics |

Every member may be called from any thread. Readers see committed records only, and every read
checks the record's checksum and its length against the space it has (exactly up to the next
record, or to its segment's committed end when the next record is in another segment): damage that
appears on disk after opening raises `InvalidDataException`, it is never returned. A read takes one
read call when the next record's offset is known; a scan reads 1 MiB blocks. A failed write
poisons the journal: it accepts nothing more, so a hole is never left in the log.

### Limits

- `SegmentBytes` lies between one header plus one record (88 bytes) and 1 GiB; a record holds at
  most 1 GiB, so even a segment holding one maximal record stays below 2 GiB.
- The location of each record is packed in 64 bits (segment ordinal 33 bits, byte offset 31 bits),
  eight bytes per record in memory.

### Files

All integers are little endian.

- **Segments** `%016x.seg`, named by their first LSN. A 64-byte header (magic `LLJRNL01`, version,
  header size, first LSN, ordinal, creation time, CRC-32 of the header), then records, each at a
  multiple of 8. A segment is closed when the next record would take it past
  `JournalOptions.SegmentBytes` (64 MiB by default); a record larger than a whole segment gets a
  segment of its own.
- **Records**: CRC-32 u32, length u32 (header plus payload), kind u32, flags u32 (zero), LSN u64,
  the payload, zero padding. The CRC covers every byte after it up to the end of the payload, so a
  record cannot be cut, lengthened, renumbered or moved without detection.
- **Commit file** `commit`: two 32-byte slots written alternately, each at the start of its own 4
  KiB block (magic `LLJCMT01`, generation, committed LSN, CRC-32). The intact slot with the highest
  generation names the last LSN made durable; a slot torn by a crash leaves the other one.

Checksums are CRC-32 (IEEE) from `System.IO.Hashing`, vectorized with carry-less multiplication.

### Commit

`Append` writes the record into a pooled buffer of the segment it will occupy (its LSN and its
location are fixed at that moment). `Commit` is a group commit: the first caller becomes the leader,
takes every pending buffer, and the others wait for it. The leader writes the buffers at their
offsets, flushes every segment touched (in order), flushes the directory when a segment was created,
and last writes and flushes the commit slot. Appends go on meanwhile into fresh buffers.

### Recovery

Opening reads the commit file, flushes it (the slot it trusts may have reached only the page
cache before a crash), and keeps exactly the records it vouches for. It walks the segments
in LSN order in 4 MiB blocks (a record larger than the block gets one of its own), checking each
record's checksum and LSN; a stated length that does not fit the segment is corruption, found
before anything is allocated for it:

- damage or a missing record or segment at or before the committed LSN is **corruption**: `Open`
  returns `Corrupt` with the file and byte offset, and nothing on disk is changed;
- every byte after the committed LSN was written by a commit that never returned (it may even be
  intact, in a page the device never received): the segment is cut there, later segments are
  deleted and the directory is flushed. A commit that did not return promises nothing.

A missing commit file next to existing segments, or two damaged slots, is corruption. Recovery is
idempotent: a crash during it leaves a state it handles again the same way.

## 2. Files (`Files/Durable.fs`, `Files/DirectoryClaim.fs`)

- `Durable.syncDirectory` flushes a directory, so files created, renamed or removed in it survive
  a power cut (on Windows NTFS journals directory metadata itself).
- `Durable.replaceFile` writes a temporary file in the same directory, flushes it, renames it over
  the target and flushes the directory: after a crash the file holds the old or the new contents,
  never a mix.
- `Durable.createDirectory` creates a directory and its missing parents, flushing each parent.
- `DirectoryClaim.Acquire` takes an operating-system lock (`flock` on Unix, a share-none handle on
  Windows) on `.lock` inside a directory, creating it when missing. A second claim, from this or
  another process, gets `Held`; the lock disappears with the process.
