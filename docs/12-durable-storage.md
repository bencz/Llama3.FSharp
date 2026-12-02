# Durable storage

> Block on state that must survive crashes and power cuts: the append-only journal (segments,
> records, the commit file, group commit, recovery), sealed 64-byte headers, directory claims and
> atomic file replacement.
> Code: `src/Engine/Llama3.Storage`.

## 1. The journal (`Journal/`)

`Journal/Journal.fs` holds the journal itself, `Journal/JournalTypes.fs` its public options, errors,
report and visitor, `Journal/JournalFormat.fs` the on-disk format, `Journal/Segment.fs` a segment's
in-memory state (its offset table, healed once, and its pending writes), `Journal/SegmentFiles.fs`
walking and indexing segment files, and `Journal/Recovery.fs` opening (below).

A `Journal` is an append-only log of typed records in one directory, numbered by LSN from 1. It
is a source of truth: anything else a store keeps is rebuilt from it.

| Member | Meaning |
|---|---|
| `Journal.Open(directory, options)` | opens (and recovers) the journal, creating an empty one in an empty directory; `Error` when committed data is damaged or the directory cannot be read |
| `Append(kind, payload)` | buffers a record and returns its LSN; nothing is durable yet |
| `Commit()` | makes every appended record durable; returns the durable LSN |
| `Scan(fromLsn, visitor)` | visits committed records in order, until the visitor returns false |
| `Read(lsn)` | the kind and payload of one committed record |
| `Verify()`, `Verify(check)`, `Verify(fromLsn, check)` | reads and verifies every committed record (from `fromLsn` on when given), passing each to `check` when given (its false stops the pass); `Error(Corrupt ...)` names the file and offset of the first damage |
| `LastLsn`, `DurableLsn`, `Recovery`, `Commits`, `Flushes` | state, what opening found and read (`IndexedSegments`, `WalkedBytes`), and commit statistics |

Every member may be called from any thread. Readers see committed records only, and every read
checks the record's checksum and its length against the space it has (exactly up to the next
record, or to its segment's committed end when the next record is in another segment): damage that
on disk raises `InvalidDataException`, it is never returned. A read takes one
read call when the next record's offset is known; a scan reads 1 MiB blocks. A failed write
poisons the journal: it accepts nothing more, so a hole is never left in the log.

### Limits

- `SegmentBytes` lies between one header plus one record (88 bytes) and 1 GiB; a record holds at
  most 1 GiB, so even a segment holding one maximal record stays below 2 GiB.
- Where each record starts is kept per segment (four bytes per record, in chunks that never
  move). A sealed segment's offsets are loaded on its first read and then kept: memory holds the
  segments read since opening (all of them after a full scan or `Verify`). A record is found by a
  binary search over segment first LSNs.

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
- **Indexes** `%016x.idx`, one per sealed segment: a cache of where each of its records starts. A
  64-byte header (magic `LLJIDX01`, version, first LSN, record count, the segment length it
  describes, CRC-32 of the offsets, the last record's offset and first 8 bytes (its CRC and length),
  CRC-32 of the header), then one u32 offset per record. The last record's bytes, read from the
  segment at opening (8 bytes per segment), tie the index to the segment's content: an index left
  from an earlier content of the same length does not match them. Written after the commit that
  makes a sealed segment's last record durable, outside the commit locks, streamed in pooled blocks
  to a temporary file flushed to the device and renamed (the directory is not flushed: after a power
  cut the name holds the new index, the old one or none, never bytes that never arrived); a failure
  to write it never fails the commit: an index that is missing, damaged, does not describe its
  segment, or whose offsets are not a valid chain (the first right after the header, increasing,
  aligned, ending at the last record) is ignored and rebuilt from its segment. An index is protected
  against accidental damage and stale content, not against forgery: when a read through an index
  finds damage, the segment is walked once, and if the walk gives other offsets the table is
  replaced, the index rewritten (by the reader that replaced it) and the read retried. Damage a
  scan's visitor meets while reading other records is the visitor's: it never heals the segment
  being scanned. `Verify` follows each record from the segment header on, so it is the authority.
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

### Recovery (`Journal/Recovery.fs`)

Opening reads the commit file, flushes it (the slot it trusts may have reached only the page cache
before a crash), and keeps exactly the records it vouches for. Its cost grows with the number of
segments, not with their bytes: it reads the header of every segment, the index header of every
sealed segment and the 8 bytes of its last record, and walks only the last segment (and any sealed
segment whose index is missing, stale, or whose record count does not chain exactly to the next
segment's first LSN), in 4 MiB blocks (a record larger than the block gets one of its own), checking
each record's checksum and LSN; a stated length that does not fit the segment is corruption, found
before anything is allocated for it.

- A missing segment (a gap in first LSNs, or segments that end before the committed LSN), a damaged
  segment header, and damage or a cut in a walked segment at or before the committed LSN are
  **corruption**: `Open` returns `Corrupt` with the file and byte offset, and nothing committed is
  changed.
- Every byte after the committed LSN was written by a commit that never returned (it may even be
  intact, in a page the device never received): the segment is cut there, its index (now stale)
  is deleted, later segments are deleted (each index before its segment) and the directory is
  flushed. Temporary files a crash left are removed. A commit
  that did not return promises nothing.
- Damage inside an indexed sealed segment is not looked for at opening: every read verifies the
  records it returns, and `Verify` reads everything (a host runs it as background work).

A missing commit file next to existing segments, or two damaged slots, is corruption. Recovery is
idempotent: a crash during it leaves a state it handles again the same way.

## 2. Files (`Files/SealedHeader.fs`, `Files/Durable.fs`, `Files/DirectoryClaim.fs`)

- `SealedHeader` is the 64-byte header of the engine's binary files that have one (journal segments
  and indexes, session files and their segments, the mind's snapshot, views and event log): an
  8-byte magic at 0, the format's fields in bytes 8..59 and the CRC-32 of bytes 0..59 at 60, written
  last (`seal`); `isSealed` accepts a header only whole (64 bytes, its magic, its CRC), and each
  format checks its own fields after.

- `Durable.syncDirectory` flushes a directory, so files created, renamed or removed in it survive
  a power cut (on Windows NTFS journals directory metadata itself).
- `Durable.writeThrough` writes a file through a temporary one next to it (a unique name ending in
  `.tmp`): the caller fills it, it is flushed to the device when asked (then a power cut leaves the
  old file, the new one or none, never a name on bytes that never arrived) and renamed over the
  target; a failure (cancellation included) deletes the temporary file and propagates. The journal's
  indexes and the mind's snapshot are written through it and flushed, the model fingerprint cache
  (checksummed) without the flush. `Durable.removeTemporaries` deletes the `.tmp` files a crash left
  in a directory no other writer uses at the time (the journal and the mind at opening, under their
  claims); `Durable.removeTemporariesOf` those of one file alone (the fingerprint cache before a
  write, in a directory other writers share).
- `Durable.replaceFile` is `writeThrough` followed by a flush of the directory: after a crash the
  file holds the old or the new contents, never a mix.
- `Durable.createDirectory` creates a directory and its missing parents, flushing each parent.
- `DirectoryClaim.Acquire` takes an operating-system lock (`flock` on Unix, a share-none handle on
  Windows) on `.lock` inside a directory, creating it when missing. A second claim, from this or
  another process, gets `Held`; the lock disappears with the process.
