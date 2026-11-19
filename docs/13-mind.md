# The mind on disk

> Block on a conversation's mind as stored state: user and chat names as directory segments, the
> mind's directory and its claim, the mind's journal of episodes dated when they were said and of
> the decisions made about them, the episode table and its snapshot, the cache of model
> fingerprints and the views derived per model.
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

Beside the users, the root holds `%models/`, the cache of model fingerprints (section 5); `%` keeps
it apart from every user directory.

Inside a mind:

| Path | Content |
|---|---|
| `.lock` | the claim (`DirectoryClaim`): one owner at a time, in this process or any other |
| `format` | the format marker (`MindFormat`): the record format version the mind holds |
| `journal/` | the mind's journal (block 12): the one truth of the mind, episodes and decisions |
| `snap/episodes.snap` | a snapshot of the episode table (section 6), a cache |
| `views/` | views derived from the journal, one directory per model-dependent key (section 4) |

The format marker is 32 bytes (magic `LLMIND01`, version u32, 16 reserved zero bytes, CRC-32 of
bytes 0..27 at 28). It is written atomically and durably before the journal exists; a build that
writes records an older build cannot read raises it before writing them. This build reads versions
1 and 2 and writes version 2. Version 1 holds episodes (record kind 1); version 2 adds decisions
(kinds 2 Touch, 3 Suppress, 4 Supersede). A mind is created at version 2; a mind of version 1 is
raised to 2 before its first decision is written.

## 2. The mind (`Mind.fs`)

| Member | Meaning |
|---|---|
| `Mind.Open(root, user, chat, options)` | claims and opens the mind, creating it when missing; `Error` with `InvalidName`, `Busy` (another owner has it), `Unavailable`, `Corrupt` (its files are damaged on disk) or `NewerFormat`. `MindOptions`: the journal's options and the pheromone's half-life (14 days by default) |
| `Say(speaker, text, said)` | buffers an episode, adds it to the episode table and returns its LSN; nothing is durable yet |
| `Decide(decision, at)` | buffers a decision made at `at` (section 6), applies it to the table and returns its LSN; `ArgumentException`, appending nothing, when it names no episode, an episode would replace itself or close a loop of replacements, or a Touch amount is not finite and positive |
| `Commit()` | makes everything said so far durable at once: one group commit per turn |
| `Episode(lsn)`, `Episodes(fromLsn, visitor)` | committed episodes, one or in order |
| `Verify()` | reads and verifies every committed record in one pass (checksums and lengths, and that each is a valid record of the format); the first problem as `Corrupt` or `InvalidRecord` |
| `Table` | the episode table (section 6), readable from any thread |
| `Snapshot()`, `SnapshotDue` | commits and writes the table's snapshot; whether the records since the last one are at least as many as the table's rows (and at least 65536), so snapshots taken when due cost O(1) per record |
| `Path`, `User`, `Chat`, `LastLsn`, `DurableLsn`, `Recovery`, `Format`, `Replayed`, `Skipped` | identity, journal state, what opening read, the format on disk, the records applied to the table at opening and those it left out |

Opening removes temporary files a crash left, checks the format marker, opens the journal (whose
cost grows with its number of segments, not with their bytes, block 12) and builds the episode
table: from the snapshot when it can be used, applying only the records after it, else from every
record once. A marker above this build's version is `NewerFormat`; a damaged marker, one naming
version 0, or a missing one next to a journal, is `Corrupt`. Either way the mind is not opened,
nothing is changed and the claim is released. Records are verified when they are read: a damaged
episode, or a record of no kind of the format, raises `InvalidDataException` from `Episode` and
`Episodes` and is never returned. A record after the snapshot that the table cannot apply at opening
(not a valid record of the format, a decision naming no earlier episode, a replacement closing a
loop) is left out of it and listed in `Skipped`. `Verify` reads everything, also checking that each
decision names earlier episodes and that no replacement closes a loop, and is run by a host as
background work. A turn is durable whole or not at all: the episodes of a turn whose commit did not
return are cut on the next open (block 12). Closing writes the table's snapshot when nothing is
pending, and never commits. `Say` and `Decide` append and apply under one lock, so the table's rows
follow the journal; every member may be called from any thread.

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

## 4. Views (`Views/TokenView.fs`)

A view is a cache derived from the mind's journal for one model: it is rebuilt from the text
whenever it is missing, damaged, stale or made for another model, and the views of other models
are never touched. Switching the cortex therefore rebuilds only the caches of the new model, and
switching back reuses the old ones. The mind owns its views: opening a view returns the one
instance of its key for as long as the mind is open, and closing the mind closes them.

`TokenView` holds the token ids of each episode under one tokenizer, in `views/tokens-<key>/`: a
journal (block 12) whose record n derives from the mind's record n and has its kind (the XxHash64
of the mind record's payload, then for an episode the token ids, little-endian i32). The key
combines the tokenizer's fingerprint (block 02), `Tokenization.ImplementationVersion` (raised
whenever an encoder of this build can give other ids), the runtime's major version (its Unicode
tables) and the ids the tokenizer gives a fixed probe of texts in many scripts, so a tokenizer that
tokenizes differently under the same metadata gets another view.

| Member | Meaning |
|---|---|
| `TokenView.Open(mind, tokenizer, fingerprint, options)` | the mind's instance of the view, or the view on disk when it can be used, or a new empty one in place of what cannot; a view directory that cannot be read for another reason (no handles, no access) raises instead of being removed |
| `CatchUp()` | tokenizes the mind's records committed since the view last caught up, committing a segment's worth at a time and at the end; returns the LSN covered. Calls are serialized; it is work for the background, not for a turn |
| `Tokens(lsn)` | an episode's ids: from the view when it covers the LSN and the record reads back, else from the tokenizer (a damaged view record, or a journal a failed catch-up is replacing, is a cache miss); any thread, also during a catch-up |
| `Key`, `Directory`, `Covered`, `TokenView.KeyOf` | the view's identity and progress |

A catch-up that fails (the tokenizer, a damaged mind record, a record of a kind the mind's format
does not have) drops what it had not committed and raises; the next one goes on from the last
commit, and each view record must take the LSN of its mind record. Closing the mind stops a running
catch-up at its next record (it commits what it did); once its mind is closed a view refuses to
catch up (`ObjectDisposedException`) and never reopens its files. Opening uses a view only when it
is not ahead of the mind and its last record still derives from the mind's record of the same LSN
(an old view under a mind restored from elsewhere is rebuilt).

## 5. Model fingerprints (`Layout/ModelFingerprints.fs`)

`ModelFingerprints.get root files stamps parallelism` gives the content fingerprint of a model
(`Fingerprint.ofFiles` over `LoadedModel.SourceFiles`) as it was loaded: the files must still match
`LoadedModel.SourceStamps` before and after they are read, else it raises `IOException` (the
fingerprint would not name the content in memory). It comes from a cache under `root/%models/` when
the files are unchanged, so a model's every byte is read again only when one of its files changes
path, size or modification time. A file rewritten in place with the same size and modification time
keeps its cached fingerprint: the cache trusts what the file system reports.

One cache file per list of files, named by the SHA-256 of the full paths: magic `LLMODFP1`, file
count, then per file its path (length and UTF-8), size and modification time (UTC ticks), the
fingerprint, and CRC-32 of everything before. A cache file that is missing, damaged or describes
other files is recomputed; one that cannot be written is not an error. Nothing is cached when the
files change while they are read.

## 6. Decisions and the episode table (`Episodes/Decision.fs`, `Episodes/EpisodeTable.fs`)

A decision is something the mind decides about an episode after it was said; episodes are never
rewritten. Each is a journal record, dated when it was made:

| Decision | Effect |
|---|---|
| `Touch(target, amount)` | the episode was used: deposits `amount` of pheromone |
| `Suppress target` | the episode must not enter the cortex's state any more |
| `Supersede(target, by)` | the episode is replaced by `by`: it becomes history, with `by` as its parent |

Record format (40 bytes, little endian; the record kind says which decision): version (1), 7 zero
bytes, target LSN at 8, Unix seconds of the instant at 16, nanoseconds at 24, the Touch amount (a
finite positive float) at 28, the replacing LSN of a Supersede at 32; fields a decision does not use
are zero. Decoding accepts exactly what encoding produces.

The `EpisodeTable` is the state the journal implies, one row per episode in LSN order, in chunks of
16384 rows that never move, each column a contiguous array (struct of arrays): LSN, when it was
said (Unix seconds), flags (`Assistant`, `Suppressed`, `Superseded`), pheromone, parent. Readers on
any thread need no lock: the chunk table and the row count are published with release writes, and
each column value is one aligned 8-byte word. Costs: adding a row O(1), finding an episode's row
O(log n) (binary search on the LSN column), applying a decision O(1), following a replacement chain
O(chain) (a chain that loops, only possible in forged state, raises instead of spinning).

The pheromone is a sum of deposits that halve every half-life H. The table keeps `L = log2(sum(a_i *
2^((t_i - origin) / H)))` (origin 2000-01-01), so the strength at t is `2^(L - (t - origin) / H)`:
ranking by current strength is ranking by L whatever the time, deposits commute (dated in any order
they give the same state, up to rounding), a deposit is a log-sum-exp, and nothing overflows for
millennia. The relative error of a strength is about `|t - origin| / H * 2^-52`.

`Strongest(k, exclude, from, to)` returns the k strongest touched episodes whose flags have none of
`exclude` and that were said in `[from, to]`, strongest first (ties: the earlier row): one pass over
the pheromone, flags and said columns with `Vector<T>`, lanes that pass every filter and beat the
current k-th checked by a k-heap, O(n log k).

The snapshot `snap/episodes.snap` is a 64-byte header (magic `LLEPTAB1`, version, rows, the LSN of
the last record applied, a hash tying it to that record, the half-life, CRC-32 of the data, CRC-32
of the header) and the five columns whole. It is a cache, written to a temporary file and renamed.
It is used only when both checksums hold, its half-life is the mind's, it is not ahead of the
journal, the record it was made at hashes to its tie (rows always name such a record), and its rows
are well formed (LSNs increasing, known flags, parents among the episodes, no loop of replacements,
checked in one walk per chain); otherwise the table is built from every record.
