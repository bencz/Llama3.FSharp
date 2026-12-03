# The mind on disk

> Block on a conversation's mind as stored state: user and chat names as directory segments, the
> mind's directory and its claim, the mind's journal of episodes dated when they were said, of the
> decisions made about them and of what each turn showed the model, the episode table, its snapshot
> and the recall query, the cache of model fingerprints, the views derived per model, the mind's
> events, and the conversation of a mind with a model.
> Code: `src/Mind/Llama3.Mind`.

## 1. Layout (`Layout/MindNames.fs`, `Layout/MindLayout.fs`, `Mind.fs`)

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

Inside a mind (every path comes from `MindLayout`, but the claim's `.lock`, named by
`DirectoryClaim`, and the journal's own files):

| Path | Content |
|---|---|
| `.lock` | the claim (`DirectoryClaim`): one owner at a time, in this process or any other |
| `format` | the format marker (`MindFormat`): the record format version the mind holds |
| `journal/` | the mind's journal (block 12): the one truth of the mind, episodes and decisions |
| `snap/episodes.snap` | a snapshot of the episode table (section 6), a cache |
| `views/` | views derived from the journal, one directory per model-dependent key (sections 4 and 10) |
| `kv/<model fingerprint>.kvs` | the conversation's KV session for one model (section 8, block 08), a cache |
| `events.bin` | the mind's events (section 9), telemetry |

The format marker is 32 bytes (magic `LLMIND01`, version u32, 16 reserved zero bytes, CRC-32 of
bytes 0..27 at 28). It is written atomically and durably before the journal exists. This build
reads and writes version 4: episodes of encoding version 3 (record kind 1, with their origin),
decisions (kinds 2 Touch, 3 Suppress, 4 Supersede) and Shown records (kind 5, section 7). A mind is
created at version 4; a mind of another version is refused at opening.

## 2. The mind (`Mind.fs`)

| Member | Meaning |
|---|---|
| `Mind.Open(root, user, chat, options)` | claims and opens the mind, creating it when missing; `Error` with `InvalidName`, `Busy` (another owner has it), `Unavailable`, `Corrupt` (its files are damaged on disk), `NewerFormat` or `OlderFormat`. `MindOptions`: the journal's options and the salience's half-life (14 days by default) |
| `Say(origin, text, said, ?reasoning, ?textMarkup, ?reasoningMarkup)` | buffers an episode said by `origin` (a person through a client, or the model; with the reasoning that preceded it and the character ranges written as control tokens, when there are), adds it to the episode table and returns its LSN; nothing is durable yet |
| `Decide(decision, at)` | buffers a decision made at `at` (section 6), applies it to the table and returns its LSN; `ArgumentException`, appending nothing, when it names no episode, an episode would replace itself, be replaced a second time (its current value is what a new value replaces) or close a loop of replacements, or a Touch amount is not finite and positive |
| `Commit()` | makes everything said so far durable at once: one group commit per turn |
| `Episode(lsn)`, `Episodes(fromLsn, visitor)` | committed episodes, one or in order |
| `Verify(cancellation)` | reads and verifies every committed record in one pass (checksums and lengths, and that each is a valid record of the format); the first problem as `Corrupt` or `InvalidRecord`, recorded as a `Verified` event; `OperationCanceledException`, recording nothing, when the token stops it between two records. Its cost grows with the journal: a maintenance tool |
| `VerifyTail(cancellation)`, `VerifiedLsn` | verifies the committed records after `VerifiedLsn`, once each (they read back intact, are valid records of the format, and the table applied them), advancing `VerifiedLsn` record by record, so its cost is the records since the last call and a cancelled call resumes where it stopped; an invalid record ends the call: it is returned and recorded as a `Verified` event (none when nothing was verified), `VerifiedLsn` passes that record only, and the next call reports the next one; a call while another runs returns at once (the other advances `VerifiedLsn`); `OperationCanceledException` when the token stops it between two records (what it verified stays verified and is recorded); a damaged record stops it before that record, so each call reads it again; a replacement that closes a loop is reported when the table refused it at opening (the full `Verify` walks every chain); `VerifiedLsn` is kept in the table's snapshot, written again for it alone when it advanced. A conversation runs it in the background when it opens and after each turn |
| `Table` | the episode table (section 6), readable from any thread |
| `Snapshot(cancellation)`, `SnapshotDue` | commits and writes the table's snapshot (to a temporary file flushed to the device, then renamed, so a power cut leaves the new snapshot, the old one or none, never a name on bytes that never arrived; appends wait only for the commit and a copy of the table, O(rows) memory copied into rented buffers per chunk; the file is written without the mind's lock, under the snapshot lock that closing waits for (none is written after closing), a call while another write runs returns without writing (the next due snapshot, or closing, writes it), and a cancellation stops it between two chunks, leaving the last snapshot); whether the records since the last one are at least as many as the table's rows (and at least 65536), so snapshots taken when due cost O(1) per record |
| `Events` | the mind's event log (section 9) |
| `Path`, `User`, `Chat`, `LastLsn`, `DurableLsn`, `Recovery`, `Format`, `Replayed`, `Skipped` | identity, journal state, what opening read, the format on disk, the records applied to the table at opening and those it left out |

Opening removes temporary files a crash left, checks the format marker, opens the journal (whose
cost grows with its number of segments, not with their bytes, block 12) and builds the episode
table: from the snapshot when it can be used, applying only the records after it, else from every
record once. A marker above this build's version is `NewerFormat`, one below it `OlderFormat`; a
damaged marker, one naming version 0, or a missing one next to a journal, is `Corrupt`. Either way
the mind is not opened, nothing is changed and the claim is released. Records are verified when they
are read: a damaged episode, or a record of no kind of the format, raises `InvalidDataException`
from `Episode` and `Episodes` and is never returned. A record after the snapshot that the table
cannot apply at opening (not a valid record of the format, a decision `Decide` would refuse by the
same rules (`RecordRules.decisionProblem`: naming no earlier episode, a second replacement of an
episode, a replacement closing a loop), a Shown record whose turn, reply or episodes are not earlier
episodes of the right speakers) is left out of it and listed in `Skipped`. `Verify` reads
everything, also checking that each decision and Shown record names earlier episodes that no episode
is replaced twice and that no replacement closes a loop; it is a maintenance tool (conversations run
`VerifyTail`, section 2). A turn is durable whole or not at all: the episodes of a turn whose commit
did not return are cut on the next open (block 12). Closing writes the table's snapshot when nothing
is pending, and never commits. `Say` and `Decide` append and apply under one lock, so the table's
rows follow the journal; every member may be called from any thread.

## 3. Episodes (`Episodes/Episode.fs`)

An `Episode` is something said in the conversation, as it was said: the truth every other part of
a mind is derived from.

| Field | Meaning |
|---|---|
| `Lsn` | its place in the journal: unique, and the order in which the mind received it |
| `Origin` | who said it (`EpisodeOrigin`): `Person client`, a person typing through the client named (printable ASCII, 1 to 255 bytes), or `Model fingerprint`, the model (its content fingerprint) whose generation it is. These are the only sources of what a conversation says and no other kind of origin exists: code that is neither (an embedder, a summary, any other code) never calls `Say`, and an origin claimed is recorded with the episode. `Say` is called by the conversation (the person's message through the request's client, the model's reply) and by hosts recording a person's message |
| `Said` | the instant it was said (not when it was processed), to the nanosecond |
| `ZoneId` | the speaker's zone: a tzdb id or a fixed-offset id |
| `Offset` | the UTC offset the speaker's clock showed then, kept as it was: a later tzdb that redraws the zone's history does not move it |
| `Text` | the text, exactly |
| `Reasoning` | the reasoning that preceded a reply (models that reason), when there was one |
| `TextMarkup`, `ReasoningMarkup` | character ranges `[start, end)` of the text and of the reasoning that the model wrote as control or user-defined tokens: they render as those tokens again, the rest is data |
| `Local` | the local date and time the speaker saw (`Said` at `Offset`) |
| `Speaker` | `User` for a person, `Assistant` for the model (`Origin.Speaker`) |

`Say` takes the time as a NodaTime `ZonedDateTime`, so the reading always comes from a valid
clock. It refuses (with `ArgumentException`, appending nothing) text or reasoning that is not
well-formed Unicode, markup ranges that are not increasing, disjoint, non-empty and inside their
text, zone ids that are not printable ASCII (spaces included: Windows ids hold them) and client
names that are empty, longer than 255 characters or not printable ASCII.

### Record format

Journal record kind 1 (`MindRecord.Episode`), little endian, encoding version 3:

| Offset | Size | Field |
|---|---|---|
| 0 | 1 | version (3) |
| 1 | 1 | origin (1 a person, 2 the model) |
| 2 | 2 | zone id length in bytes |
| 4 | 4 | UTC offset in seconds (within +-18 h) |
| 8 | 8 | Unix seconds of the instant (floored) |
| 16 | 4 | nanoseconds within that second |
| 20 | 4 | text length in bytes |
| 24 | 4 | reasoning length in bytes + 1 (0: no reasoning) |
| 28 | 2 | text markup ranges |
| 30 | 2 | reasoning markup ranges |
| 32 | 2 | origin length in bytes (a person: the client's name, 1 to 255; the model: 16) |
| 34 | 2 | zero |
| 36 | n | zone id (printable ASCII, 0x20 to 0x7E) |
| 36+n | m | origin: the client's name (printable ASCII), or the model's content fingerprint |
| 36+n+m | | text (UTF-8), reasoning (UTF-8), then each range as two u32 (start, end), the text's first |

Decoding accepts exactly what encoding produces from a valid clock reading: every field is
range-checked (the instant, and the local time it shows at the offset, within NodaTime's range),
texts must be well-formed UTF-8, the sizes must add up to the payload and markup ranges must be
valid over their text (in UTF-16 characters), so a damaged payload is refused, never misread.

## 4. Views (`Views/TokenView.fs`)

A view is a cache derived from the mind's journal for one model: it is rebuilt from the text
whenever it is missing, damaged, stale or made for another model, and the views of other models
are never touched. Switching the model therefore rebuilds only the caches of the new model, and
switching back reuses the old ones. The mind owns its views: opening a view returns the one
instance of its key for as long as the mind is open, and closing the mind closes them. A view is
created outside the lock of the mind's registry of views (`Mind.View`): opening another view and
`IsClosed` go on while a slow view recovers its files, and requests of that view wait for its one
creation and share its failure, which leaves nothing behind (the next request creates it again).
Closing the mind waits for the views being created and closes every view, each once, the others
even when one fails to close (the first failure then reaches the caller), before the snapshot is
written and the claim released; a request that ends after the mind closed fails, so no view is
handed out after closing.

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
path, size, modification time or sampled content. The stamps (`FileStamp`: size, modification time
and the digest of a sample of the file, `FileStamp.SampleOf`: its size, its first and last MiB and
sixteen 64 KiB regions spread evenly over it, the whole file up to 3 MiB) are taken when the model
is loaded and compared on every use, so a file rewritten in place with the same size and time
(weights quantized again, a copy that kept its time) is refused after loading and fingerprinted
again when loaded again; a rewrite that leaves every sampled region as it was is not seen.

One cache file per list of files, named by the SHA-256 of the full paths' UTF-16 code units: magic
`LLMODFP3`, file count, then per file its path (the count of its UTF-16 code units and the units, so
every path, a lone surrogate included, is kept exactly), size and modification time (UTC ticks), the
digest of the loaded stamps' samples (XxHash128), the fingerprint, and CRC-32 of everything before.
A cache file that is missing, damaged or describes other files is recomputed; one that cannot be
written is not an error. It is written through `Durable.writeThrough` without a flush to the device
(its checksum refuses a torn file), and the temporary files a crash left for that cache file are
removed before each write. Files that change while they are read raise `IOException`, and nothing is
cached.

## 6. Decisions, the episode table and recall (`Episodes/Decision.fs`, `Episodes/EpisodeTable.fs`, `Episodes/RecordRules.fs`, `Episodes/Recall.fs`)

A decision is something the mind decides about an episode after it was said; episodes are never
rewritten. Each is a journal record, dated when it was made:

| Decision | Effect |
|---|---|
| `Touch(target, amount)` | the model attended to the episode (what its attention read of it, not that the episode was shown or reached a turn): deposits `amount` of salience |
| `Suppress target` | the episode must not enter the model's state any more |
| `Supersede(target, by)` | the episode is replaced by `by`: it becomes history, with `by` as its parent. An episode is replaced once: a later value replaces its current value, so a chain only grows at its end. `Decide` refuses and the opening skips a decision that breaks these rules (`RecordRules.decisionProblem`, one definition for both) |

Record format (40 bytes, little endian; the record kind says which decision): version (1), 7 zero
bytes, target LSN at 8, Unix seconds of the instant at 16, nanoseconds at 24, the Touch amount (a
finite positive float) at 28, the replacing LSN of a Supersede at 32; fields a decision does not use
are zero. Decoding accepts exactly what encoding produces.

The `EpisodeTable` is the state the journal implies, one row per episode in LSN order, in chunks of
16384 rows that never move, each column a contiguous array (struct of arrays): LSN, when it was
said (Unix seconds), flags (`Assistant`, `Suppressed`, `Superseded`, `Shown`), salience, parent.
Readers on any thread need no lock: the chunk table and the row count are published with release
writes, and each column value is one aligned 8-byte word. Costs: adding a row O(1), finding an
episode's row O(log n) (binary search on the LSN column), applying a decision O(1), checking a
replacement for a loop and finding an episode's current value O(log n) amortized (the episodes'
rows by binary search, then the chain's end through a union-find link per row, `Jump`, a
replacement linking to the end of its chain, shortened by path halving by every walk, readers
included (an int32 link only ever moved further along its chain, so racing walks stay correct), and
rebuilt from the parent column when a snapshot loads; valid since an episode is replaced once, so
its chain never changes; a loop, only possible in forged state, raises instead of spinning). Shown
records set the `Shown` flags (section 7): the episodes added are flagged and those removed
cleared, a rebase clearing every row first (O(rows); a rebase is rare); the table keeps the LSN of
the last Shown record applied (`LastShown`) and whether one since the last rebase could not be
applied (`ShownBroken`, cleared by a rebase), so what the last turn showed is known without reading
the journal.

The salience is a sum of deposits that halve every half-life H. The table keeps `L = log2(sum(a_i *
2^((t_i - origin) / H)))` (origin 2000-01-01), so the strength at t is `2^(L - (t - origin) / H)`:
ranking by current strength is ranking by L whatever the time, deposits commute (dated in any order
they give the same state, up to rounding), a deposit is a log-sum-exp, and nothing overflows for
millennia. The relative error of a strength is about `|t - origin| / H * 2^-52`.

`Strongest(k, exclude, from, to)` returns the k strongest touched episodes whose flags have none of
`exclude` and that were said in `[from, to]`, strongest first (ties: the earlier row): one pass over
the salience, flags and said columns with `Vector<T>`, lanes that pass every filter and beat the
current k-th checked by a k-heap, O(n log k).

A query can be written as clauses of the `recall` computation expression, run over a table:
`recall mind.Table { strongest 6; excluding EpisodeFlags.Suppressed; saidBetween a b }` gives the
rows `Strongest` gives. Clauses compose in any order: `strongest k` sets the count (0 when absent),
`excluding` adds flags, and `saidBetween`, `saidSince` and `saidUntil` narrow the interval (to the
second, the table's unit). The builder has only custom operations over a struct `RecallQuery`, so a
query desugars into direct calls of inline members: it allocates and costs what the direct call
does.

The snapshot `snap/episodes.snap` is a 64-byte header (magic `LLEPTAB1`, version 3, whether the
Shown chain is broken, rows, the LSN through which every record was verified, the LSN of the last
record applied, a hash tying it to that record, the half-life, CRC-32 of the data, the LSN of the
last Shown record applied, CRC-32 of the header) and the five columns whole. It is a cache: a copy
of the table (`EpisodeTable.Capture`) taken under the mind's lock, written to a temporary file
without it, flushed to the device and renamed (of two writers, the later LSN stays). It is used only
when both checksums hold, its half-life is the mind's, it is not ahead of the journal (nor its last
Shown record or verified LSN ahead of its last record), the record it was made at hashes to its tie
(rows always name such a record), and its rows are well formed (LSNs increasing, known flags,
parents among the episodes, no loop of replacements, checked in one walk per chain); otherwise the
table is built from every record.

## 7. What turns showed (`Episodes/Shown.fs`)

A `Shown` record (kind 5) says what a turn showed the model: the episodes rendered before the
turn's user episode, as a change to what the previous Shown record in the journal showed (nothing
before the first) or, for a rebase, whole, and the clock the chat template read. A rebase restarts
the chain: records before it, an invalid one included, no longer count. After the turn the
conversation's session holds exactly the rendering of the shown episodes, the user episode and the
reply, so a conversation reopened from the last record knows the dialogue its session holds. Storing the change
keeps a record's size independent of the conversation's length.

| Field | Meaning |
|---|---|
| `Turn` | the turn's user episode |
| `Reply` | the reply (an assistant episode after the turn) |
| `Clock` | the local time the template's clock reported (`DateTime` ticks) |
| `Rebase` | `Added` is the whole set shown and `Removed` is empty |
| `Added` | episodes shown that the previous record did not show, increasing |
| `Removed` | episodes the previous record showed that this one does not, increasing |

Record format, little endian: version (1), flags (1: rebase), 6 zero bytes, turn at 8, reply at 16, clock ticks at 24,
added count (i32) at 32, removed count at 36, 8 zero bytes, then the added LSNs and the removed
LSNs (u64 each) from 48. Decoding accepts exactly what encoding produces: lists strictly increasing
and disjoint, every LSN above 0 and below the turn, the reply after the turn, nothing removed by a
rebase, the clock within
`DateTime`'s range, sizes adding up to the payload. That the turn is a user episode, the reply an
assistant episode before the record and every listed LSN an episode is the mind's check (section 2).

## 8. The conversation (`Dialogue/Conversation.fs`)

The conversation is the cost ruler's baseline (block 10, section 4): a turn's cost grows with the
conversation. No recall selects what is shown: every rendering is the system prompt followed by
every non-suppressed episode of the mind in journal order, and `Shown` records which episodes those
were.

`Conversation.Open(mind, model, fingerprint, options)` binds a mind to a model (`Llama3Model`,
block 08) whose content fingerprint is `fingerprint` (section 5). Opening commits what was appended
(other parts' records too, as a turn's commit does; anything appended after that commit is left
out), then rebuilds the dialogue the next turn shows from the Shown records as the episode table
holds them (section 6): the rows flagged `Shown`, then the last record's turn and reply (an LSN
that names no readable episode is left out); the journal is read only for that record and the
episodes shown, never scanned. When a Shown record after the last rebase is invalid (`ShownBroken`)
or the last one does not read back intact, the chain cannot be trusted: nothing is taken as shown,
the next turn shows the whole dialogue and its record is a rebase. `ConversationOptions`: the
system prompt every rendering starts with, `EnableThinking`, the clock replies are dated by, and
the embedding view (section 10) each turn embeds its message into, when there is one (a view of the
same mind). Opening also starts the mind's upkeep in the background (`Background`):
`Mind.VerifyTail` verifies what was committed since the last verification (by a process that
crashed, or another one), each record once, calling it again after each invalid record until
everything committed is verified (a damaged record, an unreadable journal, cancellation or
another verification running ends it).

`Turn(request)` takes one turn (`TurnRequest`: the text, the client the person said it through,
when it was said on the user's clock, the generation settings, an optional token callback and a
cancellation token). The message is the person's episode (`Person client`), the reply the model's
(`Model` with the conversation's model fingerprint). A message the conversation cannot show at the
time of the turn (the rendered dialogue with it does not fit the context:
`ContextOverflowException`) or settings out of range are refused before anything is recorded
(`ChatSession.Check`, whose rendering the send reuses when nothing changed in between). Otherwise:

1. the user's episode is recorded and committed: it is durable before the model runs, whatever
   happens after; with an embedding view, it is embedded now when it fits one passage (whatever
   episodes before it still wait; a longer text is left to the background catch-up; a file the
   view cannot write does not fail the turn);
2. the shown dialogue is brought up to date: committed episodes said since the last turn by other
   parts of the system (also while the last turn generated: they go before its reply) join it at
   their place in journal order unless suppressed, and shown episodes suppressed since leave it.
   The dialogue shown is every episode that is not suppressed, in journal order;
3. the dialogue is loaded into the chat (`ChatSession.Load`) with the template clock: the turn's
   local time on the user's clock (carried by its Shown record), so a header that shows only the
   date renders the same all day and the session keeps it; the first turn of another day renders the
   new date and feeds the dialogue again from its first changed token (with a dated header, the
   whole dialogue once a day; a template that shows the time of day does it every turn). The
   episodes are rendered as the template renders messages: when each was said is not shown;
4. before the first turn after opening, the conversation's session (a session of the model's
   engine, block 08) is restored from the session file `kv/<fingerprint>.kvs`: its intact
   segments; a missing, damaged or foreign file, or a torn tail, only means feeding what was not
   restored (recorded as a `Restored` event). A later turn whose session gave blocks back to more
   urgent work restores them from the file inside the chat's send (block 08; not recorded);
5. the chat sends the message at the priority of a live turn (`Interactive`), feeding only the
   tokens the session does not hold;
6. when the whole prompt reached the model, the reply is recorded (a reply cut by cancellation
   too: it was shown) as an assistant episode (with its
   reasoning and markup as the chat rendered them, dated by the clock in the user's zone) and a
   Shown record with the change since the previous one, and the turn and reply join the shown
   dialogue; a turn that stopped before (cancellation, a limit) has no reply and no Shown record,
   and its user episode joins the dialogue at the next turn;
7. everything is committed: two group commits per turn. With an embedding view, a catch-up of the
   view starts in the background (`Background`, at `CpuPriority.Background`, while the turn runs at
   `Interactive`: on the host's CPU pool a turn's kernels go first, block 05; a turn that waits for
   the catch-up lends it its own priority for the wait), embedding what the turns did not (the
   replies, messages said elsewhere) until the next turn starts: a turn stops it between two
   episodes and waits for it (at most one episode) before anything else, and closing the
   conversation does the same. A file error stops a catch-up (an event records it); the next turn
   starts another. After the catch-up (or alone, without a view), the mind's upkeep runs in the
   background: the turn's records are verified (`Mind.VerifyTail`, each record once, again after
   each invalid record), then the
   episode table's snapshot is written when one is due (`Mind.SnapshotDue`), so the records
   replayed at opening stay bounded; a failed snapshot leaves the last one. A turn stops the upkeep
   between two records or two chunks of a snapshot and waits for it (a record, or a chunk of 16384
   rows); a snapshot holds the mind only while it copies the table, so a turn's `Say` waits at most
   for that copy (O(rows) memory copied, once per snapshot).

A turn's user episode is `Pending` from the moment it is said until its reply is recorded. On
opening, the mind's last episode is `Pending` when it is a user episode said after the last reply
(a turn that stopped or crashed before its reply, or a message said by another part). A
suppressed episode is never `Pending`.
`Answer(settings)` answers it as the turn that said it would have (in the speaker's zone, the tzdb
id or else the offset the clock showed), without saying it again; a new `Turn` instead shows it as
said, before its own message.

`TurnOutcome` gives the turn's and the reply's LSNs, the Shown record's LSN (0 without a reply) and
the generation result. `SaveSession()` brings the session file up to the keys and values the
conversation's session holds (nothing before the conversation held anything): it appends only what
changed and forces the file to the device, never shortens a file that holds more than a session
that gave blocks back, and returns what the file holds and what it wrote. It raises
`ObjectDisposedException` once the mind is closed (the file lives under its claim). Every committed
turn saves the session right after its commit, so a process that dies after a turn (never closing
the conversation) reopens with the keys and values of that turn. The turn is committed before it saves: a
save that fails for any reason (a file, a device, memory) is recorded (`SessionSaved` under the
turn, C = 1) and the turn returns its outcome as usual. Closing the conversation saves it too while
its mind is open (a failure recorded the same way, under turn 0, never raised), then closes its
chat. The mind and the
model belong to the caller. A conversation is used by one turn at a time.

Each turn renders the whole shown dialogue once (the template's work; the check before recording
the message and the send share the rendering) and makes two passes over it for suppressions (before
and after recording the message), so a turn's rendering cost grows with the dialogue; feeding stays
proportional to what is new, except when the template's clock renders a changed header (step 3).

A turn can be written as clauses of the `turn` computation expression:
`c.Turn(turn { says "hello" said; through "cli"; maxTokens 64; sampling SamplingSettings.Greedy })`, with
`settings` (whole settings; refinements before it are dropped), `streaming f` and `cancelledBy
token`. The clauses build a struct `TurnDraft` through inline members (no closures) and `Run`
builds the request and at most one settings record; a turn without `says` or `through` is refused.

## 9. Events (`Events/EventLog.fs`)

The mind keeps a log of what happened to it, for its own loops (homeostasis) and for long tests:
telemetry, not truth. `MindEvent`: kind, the instant, the turn (the user episode's LSN, 0 outside
turns), the duration and three numbers whose meaning depends on the kind:

| Kind | A, B, C |
|---|---|
| `Opened` | records applied at opening, records skipped, 1 when a snapshot was used |
| `Snapshot` | the snapshot's LSN, rows |
| `Verified` | 1 when sound, the LSN of the first invalid record (0: none), the records verified |
| `CaughtUp` | the LSN a view covers, records it added |
| `TurnBegan` | the user episode's LSN |
| `Shown` | episodes shown, `ChatSession.Position` before the turn (what the session held after its last turn or restore) |
| `Restored` | tokens restored, 0 when restored else why not (1 damaged header, 2 foreign, 3 too long, 4 none), bytes of the file left out (a torn or damaged tail) |
| `FirstToken` | the first token's position |
| `Embedded` | episodes embedded (EmbeddingView), the view's prefix after; on the turn's path its turn is the message |
| `EmbeddingFailed` | an episode's row, and 1 when its text could not be read (it has no passage), 0 when a file error stopped the catch-up; its turn is the message when `EmbedEpisode` embeds it (the turn's), 0 elsewhere |
| `Stopped` | why generation stopped (1 end of turn, 2 token limit, 3 context full, 4 cancelled, 5 halted by the hook between two tokens), the prompt's tokens, the tokens the conversation's session holds after the turn |
| `Ended` | reply tokens, prompt tokens fed, the reply's LSN |
| `SessionSaved` | tokens the file holds, positions written, 1 when the save failed (under the turn that saved, 0 on closing) |
| `Committed` | the durable LSN |

`events.bin` is a 64-byte header (magic `LLEVENT1`, version 1, record size 64, CRC-32 of bytes 0..59
at 60) and 64-byte records: CRC-32 of bytes 4..63, kind (u16), a zero u16, the instant in Unix
nanoseconds, the turn, the duration in nanoseconds (both clamped to the int64 range, about 292 years
each way, exact inside it; the RAM ring holds the clamped values too), A, B, C, eight zero bytes.
Records are written to the operating system as they come, never flushed to the device: a power cut
may lose the last ones. Each record is one write with no buffer in the process: a crash of the
process loses none and other readers see it at once. A write that fails (a full disk) turns the log
to RAM only, as does a file that cannot be opened, read or written: the mind's work never fails for
its telemetry. Records are appended whole, so a crash tears only the end: opening checks from the
end back, cuts the records that are not intact and reads the last ones into a ring in RAM
(`MindOptions.EventRing`, 1024 by default), whatever the file's length. A damaged record in the
middle is skipped by reads and left out of the ring. A header torn while the log was created is
written again; a file whose header is not an event log's is never written, and the log then lives in
RAM only (`Persistent` false).

| Member | Meaning |
|---|---|
| `Record(e)` | appends an event (any thread) |
| `Recent(n)` | the last n events held in RAM, oldest first |
| `Read(first, count)` | up to `count` intact events of the file from record `first` on, in order, read in chunks (without a file, from the ring) |
| `ReadAll()` | every intact event of the file, in order (more than an array holds raises: read ranges) |
| `Count`, `Persistent`, `Path` | events in the log, whether it reaches the file, its path |

## 10. Embeddings (`Views/Embedding*.fs`, `Views/Passages.fs`, `Views/RowColumns.fs`, `Views/SignatureIndex.fs`)

`EmbeddingView.Open(mind, embedder, fingerprint, format, passageTokens)` gives the embeddings of a
mind's episodes under one embedder (an `IEmbedder`, block 08: an embedding model of the host or an
encoder such as bge-m3 on the CPU), a view in `views/embeddings-<key>/`; the key combines the
model's content fingerprint, the embedder's numerics (block 07), the format, the dimensions, the
passage budget, `EmbeddingView.ImplementationVersion`, and what the passages' token ids depend on
beyond the model: `Tokenization.ImplementationVersion` and the runtime's major version (whose
Unicode tables the pre-tokenizers read). Like every view it is a cache built from
the text, one instance per key for as long as the mind is open, closed with it.

An episode is embedded as its passages, so a long text (a message pasted by the user, a long reply)
is reached by every part of it, not by its first tokens. `Passages.split` cuts a text at its
sentences (UAX #29, block 03): consecutive sentences are joined while their token counts add up to
at most the budget (`passageTokens`, `DefaultPassageTokens` = 256 tokens, never more than the
embedder takes; each sentence is counted once, by its body tokens: the embedder's own tokens around
every text, BOS/EOS or CLS/SEP, are counted once per passage, not per piece); a sentence over the
budget is cut at its word boundaries the same way, and a stretch with no boundary inside the budget
is cut by halving it (a code point is never cut, a surrogate pair stays whole). The spans (UTF-16
offsets) cover the text in order; a span of white space only, or whose pieces give no token, is
left out, so a text with nothing to embed has no passage. A text's tokens are not always the sum of
its pieces' (a tokenizer can merge across the joint), so a span of more than one piece is counted
again whole and, when over the budget, cut at its middle piece until each part fits (a part of no
token left out): every passage fits the embedder by its own count and is embedded without
truncation. A budget without room for the embedder's own tokens and four more (any code point by
byte fallback) is refused. The work is O(n log n) in the text's length.

| Format | Vector of a passage |
|---|---|
| `Int8` | one signed byte per component and the scale (the largest magnitude / 127) |
| `Float16` | one IEEE half per component |

`EmbeddingView.fs` holds the view, `EmbeddingTypes.fs` its public types (`EmbeddingFormat`,
`PassageInfo`, `Neighbor`, `EmbeddingCalibration`), `EmbeddingCodec.fs` the layout of its files
below and `EmbeddingRecovery.fs` what opening keeps of them. Each file has a 64-byte header (magic,
version, format, dimensions, passage budget, a count, CRC-32 of bytes 0..59):

| File | Content |
|---|---|
| `passages.bin` (`LLEMBPS1`) | the passages written and forced to the device; an append-only log of records: the episode's LSN, a CRC-32, the int8 scale, the tie (the XxHash64 of the episode's payload in the journal), the span, the part and the parts, the components |
| `signatures.bin` (`LLEMBSG2`) | per passage, at its place: a bit per component (set when the stored component is positive, packed by `PositiveBits` of `SimdKernels.Best()`, block 05), the episode's row, the part and the parts (32 bits each) |
| `episodes.bin` (`LLEMBEP1`) | the episode prefix forced to the device; per episode row, at its place: the LSN, the first passage and the count, CRC-32 of the 16 bytes before |

Embedding an episode appends its passages one after another (records and signatures, each with its
owner and its signature in RAM before the passage count shows it), then writes its entry (also kept
in RAM, its first passage and count in one value so a reader never sees one without the other), so
the turn's message is embedded at once while older episodes are still being caught up (their
passages go after it in the log). An episode whose text cannot be read (damage found after opening)
has no passage and records an `EmbeddingFailed` event.

| Member | Meaning |
|---|---|
| `EmbedEpisode(lsn)` | embeds a committed episode now unless it is already (the turn's message), whatever episodes before it wait; a message over one passage's budget (a long text, decided by one count of the whole text) is left to the background catch-up, so a turn never waits for a long text; nothing forced to the device |
| `CatchUp(cancellation)` | embeds the committed episodes not embedded yet, oldest first, one episode per hold of the writer lock (a turn's embedding waits for one episode at most, lending the holder its priority), stopping between two when asked or when the mind closes, with a checkpoint every 64 episodes and at the end; work for the background |
| `Covers(row)`, `Prefix` | whether an episode is embedded; rows below the prefix all are |
| `Passages(row)` | an embedded episode's first passage and count |
| `PassageCount`, `Passage(p)`, `Current(p)` | the passages written; a passage's episode row and LSN, span, part and parts; whether it is one of its episode's current passages (not one an episode embedded again left behind, nor a record of no episode) |
| `Vector(p)`, `Similarity(query, p)` | a passage's stored vector (`DecodeInt8` or `DecodeHalves`), its dot product with a unit query computed on the record in double (`DotInt8`, `DotHalves`); ValueNone for a passage not written or of no episode |
| `Signatures(first, count, into)` | the signature words (`SignatureWords` per passage) of a range of passages, read by position (zeros past the file) |
| `Nearest(query, q, candidates)` | the `q.Count` current passages nearest a unit query among those whose episodes the query's flags and time window admit (a `RecallQuery`, section 6), by their stored vectors' similarity (highest first, the later passage on ties), as `Neighbor`s (passage, episode row and LSN, span, similarity, Hamming distance); the candidates are the `candidates` passages (4 `q.Count` by default) nearest by signature |
| `Nearest(queries, q, candidates)` | Nearest for a query of several passages: each one's candidates are taken, and a passage found is ranked by its best similarity to any of them (its least Hamming distance), once; one search per query passage |
| `EmbedQuery(text)` | a query's embeddings by the view's model, one per passage of the text (split as episodes are, never truncated; one embedding per passage); none for a text with no passage |
| `Calibrate(samples)` | the embedder's calibration on this view's episodes (below), or ValueNone with fewer than 16 episodes with passages or a degenerate sample |

The passages' signatures are also kept in RAM (`SignatureIndex`), with each passage's episode row,
loaded from `signatures.bin` when the view opens and set as passages are written. The index lays
them out for `HammingBlocks` (block 05): chunks of 16384 passages that never move, each of 2048
blocks of eight with their words transposed, and a bit per passage saying whether it holds a
signature. A query takes the sign bits of the query vector (`PositiveBits`), and the chunks run as
one job on the host's CPU pool, admitted by the caller's priority: each chunk computes the distance
of all its passages with one kernel call and keeps its nearest in a heap; once the heap is full, a
vector of distances all farther than its worst is skipped by one comparison, and the query's filter
(the episode's flags and time, read from the episode table from any thread, and that the passage is
current) is asked only about passages near enough to enter. At an equal distance the later passage
wins; the chunks' passages are merged in that order, so the result does not depend on the threads.
The memory is the signature words and a bit per passage; a query's own is a heap per chunk of at
most the passages held. `Nearest` then reads the candidates' stored vectors and ranks them by exact
similarity; unlike `RecallQuery.Run` it takes episodes never touched. It takes no lock, and its
search is a job of the host's pool, so it is not called from a chunk of another job on that pool
(the pool refuses a job inside its own once the index has more than one chunk).

Records, signatures and entries are written without forcing them to the device; a checkpoint forces
the three files, then writes the passage count, forces it, then writes the episode prefix (every 64
episodes of a catch-up and when the view closes; a turn's embedding writes no header), so the
headers vouch for what they count and the prefix never for entries whose passages the count does
not. Opening first checks that what the headers vouch for is this mind's: among the last 16
passages and entries they vouch for, the last intact record must name a committed episode of the
mind (its LSN, its payload's tie) and the last intact entry its row's LSN; an intact record or
entry of another mind (a view of another mind with the same LSNs) begins the view again, damage
alone does not. A signature file that is not the view's or is shorter than what the passage header
vouches for is rebuilt from the records (no embedding again; a record that is not intact gets no
episode): its header is made invalid and forced to the device first (a crash on the way rebuilds it
again), and written once its rows are on the device. Opening then reads only what came after:
passage records that are intact, name a committed episode of the mind and complete their episode's
run of parts are kept (their signatures written again from them, the two files' tails being
unordered), and the log is cut after the last complete run; each episode's tie is computed once. A
log shorter than its header says (the device lost its end) keeps what is left up to the start of
the last run that still has a record of the mind. The entries are read into RAM in batches: those
the prefix vouches for (unless the log was cut short) must be intact, of their row's episode and
point at kept passages all owned by that row; past the prefix they must also point at the start of
the episode's run, with as many parts as the entry counts. Other entries are cleared, so their
episodes are embedded again. When what is kept differs from what the headers said, the headers are
written again before the view is used. A view whose headers are not the view's (magic, version,
format, dimensions, budget, CRC) or whose episode prefix is past the mind's rows is begun again,
empty. Every vector read checks its record's CRC and LSN; a record that does not read back intact
(a power cut, damage) is embedded again in place from its episode's text when it is one of its
episode's current passages (a passage left behind is not repaired), or, when the text no longer
splits into the parts its run says, the episode is embedded again as new passages and the old one
is no longer current.

A cosine means different things to different embedders (unrelated messages sit at different levels),
so similarities are compared to thresholds only after `EmbeddingCalibration` maps them: the mean
cosine of random pairs of the view's episodes (a passage of each) to 0, their 90th percentile to
0.5, the mean cosine of a user message and the reply that follows it (their first passages) to 0.75
(when that lies between the 90th percentile and 1; otherwise the anchor is left out), and 1 to 1,
linearly between anchors, the first segment going on below the mean down to -1. The calibrated
values of the anchors are part of the definition; `EmbeddingCalibration.Create` refuses anchors that
do not rise (-1 <= mean < 90th percentile < 1), so the map rises everywhere. `Calibrate` samples up
to 2048 random pairs, each of two episodes with passages and a random passage of each (`SplitMix64`
from a fixed seed, drawn without modulo bias, so the same episodes give the same anchors; drawing
the episode first keeps a long text from weighing as all its passages), and as many message-reply
pairs (consecutive rows of the table, a user's then an assistant's, both with passages, their first
passages; a fixed reservoir sample when there are more). Every episode counts, superseded and
suppressed ones too (it measures the embedder, not what enters the model). It is background work:
its memory is O(samples), one pass over the table finds the reply pairs, and it reads without a
lock.

Writers and readers do not wait for each other. Writing (`EmbedEpisode`, `CatchUp`, checkpoints,
closing) is serialized by a `PriorityLock` (block 05): a thread that waits for it lends the holder
its CPU priority, so a turn behind the background catch-up does not wait behind every other caller
of the host's pool. Reading (`Covers`, `Prefix`, `Passages`, `Passage`, `Current`, `Vector`,
`Similarity`, `Nearest`, `Signatures`, `Calibrate`) takes no lock: the passages written are a count
published with release once their records are written and read with acquire, the episodes embedded
are a set of bits in chunks that never move (`RowBits` over a `ChunkList`, which the view's
per-episode and per-passage values (`RowValues`, `RowLongs`) and the signature index's words share,
all with the same chunks of 16384 rows: a chunk published before any bit in it, a bit set with
release once the episode's entry is written; the list of chunks grows by doubling), the signature
index follows the same rule (a scan reads a chunk's bits with acquire before its words, so a passage
it takes is scored from the words that set it), records are read by position into a buffer of the
reading thread, and a record that does not read back intact is written again under the writer lock
(after checking again that no other writer did it). The embedding model serializes embeddings across
views (several minds, or both formats of one, share an embedder).
