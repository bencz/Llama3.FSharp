# The mind on disk

> Block on a conversation's mind as stored state: user and chat names as directory segments, the
> mind's directory and its claim, and the mind's journal of episodes dated when they were said.
> Code: `src/Mind/Llama3.Mind`.

## 1. Layout (`Layout/MindNames.fs`, `Mind.fs`)

A mind is the directory `<root>/<user>/<chat>/`, where each name is turned into one directory
segment by `MindNames.segment`:

- names are identifiers given by the host and compared exactly (ordinally): two names that differ
  in any way, case or Unicode form included, are two minds;
- a name of 1 to 64 characters from `a-z`, `0-9`, `_` and `-` that is not a Windows device name
  (`con`, `prn`, `aux`, `nul`, `com0`-`com9`, `lpt0`-`lpt9`) is kept as it is;
- any other name becomes `%` followed by the SHA-256 of its UTF-8 bytes in lowercase hex (65
  characters). `%` never appears in a kept name, so a name can never take another
  name's directory, and no segment can leave its parent. Uppercase is hashed because macOS and
  Windows fold case in file names;
- an empty name, or one holding a lone surrogate (it would encode like another name), is refused.

Inside a mind:

| Path | Content |
|---|---|
| `.lock` | the claim (`DirectoryClaim`): one owner at a time, in this process or any other |
| `format` | the format marker (`MindFormat`): the record format version the mind holds |
| `journal/` | the mind's journal (block 12): the one truth of the mind |

The format marker is 32 bytes (magic `LLMIND01`, version u32, 16 reserved zero bytes, CRC-32 of
bytes 0..27 at 28). It is written atomically and durably before the journal exists; a build that
writes records an older build cannot read raises it before writing them. This build reads and
writes version 1: episodes of episode version 1.

## 2. The mind (`Mind.fs`)

| Member | Meaning |
|---|---|
| `Mind.Open(root, user, chat, options)` | claims and opens the mind, creating it when missing; `Error` with `InvalidName`, `Busy` (another owner has it), `Unavailable`, `Corrupt` (its files are damaged on disk) or `NewerFormat` |
| `Say(speaker, text, said)` | buffers an episode and returns its LSN; nothing is durable yet |
| `Commit()` | makes everything said so far durable at once: one group commit per turn |
| `Episode(lsn)`, `Episodes(fromLsn, visitor)` | committed episodes, one or in order |
| `Verify()` | reads and verifies every committed record in one pass (checksums and lengths, and that each is a valid record of the format); the first problem as `Corrupt` or `InvalidRecord` |
| `Path`, `User`, `Chat`, `LastLsn`, `DurableLsn`, `Recovery` | identity, journal state and what opening the journal read |

Opening reads no record but those of the journal's last segment: it removes temporary files a crash
left, checks the format marker and opens the journal, whose cost grows with its number of segments,
not with their bytes (block 12). A marker above this build's version is `NewerFormat`; a damaged
marker, one naming version 0, or a missing one next to a journal, is `Corrupt`. Either way the mind
is not opened, nothing is changed and the claim is released. Records are verified when they are
read: a damaged episode, or a record of no kind of the format, raises `InvalidDataException` from
`Episode` and `Episodes` and is never returned; `Verify` reads everything and is run by a host as
background work. A turn is durable whole or not at all: the episodes of a turn whose commit did not
return are cut on the next open (block 12). Every member may be called from any thread.

## 3. Episodes (`Episodes/Episode.fs`)

An `Episode` is something said in the conversation, as it was said: the truth every other part of
a mind is derived from.

| Field | Meaning |
|---|---|
| `Lsn` | its place in the journal: unique, and the order in which the mind received it |
| `Speaker` | `User` or `Assistant` |
| `Said` | the instant it was said (not when it was processed), to the nanosecond |
| `ZoneId` | the speaker's zone: a tzdb id or a fixed-offset id |
| `Offset` | the UTC offset the speaker's clock showed then, kept as it was: a later tzdb that redraws the zone's history does not move it |
| `Text` | the text, exactly |
| `Local` | the local date and time the speaker saw (`Said` at `Offset`) |

`Say` takes the time as a NodaTime `ZonedDateTime`, so the reading always comes from a valid
clock. It refuses (with `ArgumentException`, appending nothing) text that is not well-formed
Unicode and zone ids that are not printable ASCII (spaces included: Windows ids hold them).

### Record format

Journal record kind 1 (`MindRecord.Episode`), little endian:

| Offset | Size | Field |
|---|---|---|
| 0 | 1 | version (1) |
| 1 | 1 | speaker (1 user, 2 assistant) |
| 2 | 2 | zone id length in bytes |
| 4 | 4 | UTC offset in seconds (within +-18 h) |
| 8 | 8 | Unix seconds of the instant (floored) |
| 16 | 4 | nanoseconds within that second |
| 20 | n | zone id (printable ASCII, 0x20 to 0x7E) |
| 20+n | rest | text (UTF-8) |

Decoding accepts exactly what encoding produces from a valid clock reading: every field is
range-checked (the instant, and the local time it shows at the offset, within NodaTime's range) and
the text must be well-formed UTF-8, so a damaged payload is refused, never misread. Format 1 holds
episode version 1 only: a newer episode version comes with a newer format marker.
