# KV bookkeeping (`Llama3.Kv`)

> Block on the host bookkeeping of a paged KV cache: which device blocks each sequence owns, how
> full blocks are shared by prefix, copy-on-write, sessions kept between requests, and recurrent
> state slots. It never touches KV data: a backend following it uses the block tables and replays
> the copies it lists. It depends on nothing else in the solution and is tested on its own against
> a simulated device. Its block tables and copies are what the paged pools of the backends consume
> (see [04](04-transformer-and-device-abstraction.md)); the runtime's sequence engine keeps every
> sequence of a model through it (see [08](08-generation-sessions-and-sampling.md)). Inkling 2 is
> the recurrent architecture supported (its convolution histories, block 04). Code:
> `src/Engine/Llama3.Kv`.

## 1. Concepts

| Type | Role |
|---|---|
| `KvConfig` | `BlockSize` (tokens per block, a power of two), `Blocks` (pool size), `SessionBudgetBlocks`, `StateSlots` (0 for attention-only models), `CheckpointsPerSequence` |
| `BlockPool` | per-block metadata as struct-of-arrays: live and parked reference counts, registration (hash, parent registration, namespace, extra key, tokens), free lists |
| `BlockIdentity` | one registration of a block: block id and registration generation, packed in 64 bits |
| `StatePool` | recurrent state slots with reference counts and a checkpoint cache keyed by `BlockIdentity` |
| `Sequence` | tokens and their `Provenance`, block table, chain of sealed blocks, `Computed`, state slot, checkpoints and the checkpoints planned for the step in flight, the prompt boundary, owner (`Live`, `Parked session`, `Released`), priority |
| `KvManager` | the operations below; not thread-safe (one owner thread) |
| `BlockCopy`, `StateCopy` | device copies to replay, in issue order, before the next step's writes |

The types a caller hands to and gets from the manager (`KvConfig`, `OpenRequest`, `BlockCopy`,
`StateCopy`, `KvStats`) are in `KvTypes.fs`, the manager in `KvManager.fs`, the pools and
sequences in `Blocks/`, `State/`, `Sequences/` and the block hash in `Hashing/`.

A sequence's KV for position `p` lives in slot `Blocks[p / BlockSize] * BlockSize + p % BlockSize`
(`SlotOf`).

## 2. Prefix sharing

A full block of exact KV is **sealed** when it is computed: its 128-bit chained hash covers the
parent block's hash, the tokens, the namespace and an extra key (an adapter id), and it is
registered under the parent's registration (`BlockIdentity`). A block id is reused once its
registration ends (eviction bumps the generation), so registrations, not ids, name content.

- **Lookups** accept a registration only when tokens, namespace and extra key are equal and it was
  made under the very parent registration the caller matched one level up, which must still be
  current. A walk from the root only crosses current registrations, each verified by content and by
  its parent's identity: a hash collision is a miss.
- **Sealing** returns the registration that stands for the content: the block's own, or an identical
  one made earlier under the same parent (the block then stays private and the chain names the
  earlier one). It fails, and sealing stops for the rest of the sequence, when the parent's
  registration has ended, when the block is already registered under another hash, or when the hash
  indexes other content whose parent registration is still current.
- **Orphans:** a registration whose parent's registration ended can never be reached; it keeps its
  hash slot only until a block with the same hash is sealed, which evicts it (a free orphan moves to
  the clean list).
- **Chain repair:** before a seal or a prefix lookup extends a chain, every entry from the first one
  whose registration has ended is registered again from the sequence's own blocks (which hold the
  same exact KV), so the chain stays reachable from the root. The chain is only scanned when
  registrations ended since it was last found current, and only up to its last entry that names
  another block than the sequence's own at that index (`Sequence.LastForeign`, kept at least that
  high): past it every entry is the sequence's own block, which it holds and which therefore never
  leaves through eviction, ending only as an orphan after an earlier entry ended. A conversation
  pays for its shared prefix, not for its length. If re-registering fails the chain is cut there and
  sealing stops.

**Namespaces:** blocks that end at or before a sequence's `SaltOffset` (the request's, or a resumed
session's own) use namespace 0 (shared by everyone: a system prompt); the block containing the
offset and every later one use its `Salt` (a private conversation).

**Provenance:** every token carries where it came from: `System` (the system prompt), `Prompt` (the
conversation's messages as the chat template renders them), `Sampled` (generated), `Injected`
(placed between two generated tokens by the caller driving the sequence) and `Spliced` (keys and
values reused from another position or sequence). There is no provenance for memory. Blocks
containing `Spliced` tokens are never sealed, and sealing stops for the rest of the sequence.

`Open` reuses registered blocks of the longest prefix but never covers the last prompt token (its
logits must be computed); this holds for fresh and resumed sequences.

## 3. Free blocks

A block nobody references sits in one of two lists: **clean** (not registered, reused first) or
**reclaimable** (still registered, revived by a later prefix hit, evicted oldest first, which ends
its registration).

## 4. Operations

| Operation | Effect |
|---|---|
| `Open request` | fresh sequence with a prefix match, or the continuation of a session (below); allocates no block |
| `Append` | tokens with their provenance (sampled, injected) |
| `BlocksNeeded(s, count)` | blocks `Reserve` would take for the next `count` tokens (`count` within the uncomputed tokens; not for a released handle) |
| `Reserve(s, count)` | make the next `count` tokens writable: allocate missing blocks; replace shared or registered blocks by private ones, listing a copy only for the block that already holds earlier tokens of this sequence. All or nothing |
| `Reserve(s, count, fromAnySession)` | the same, where with `fromAnySession` every parked session may give blocks whatever its priority: the last resort of a request nothing else can serve |
| `PlanCheckpoints(s, count, rows, slots)` | recurrent models: the checkpoints the device writes while the next `count` reserved tokens are computed (section 6) |
| `Commit(s, count)` | the KV of those tokens was written: seal full blocks, record the planned checkpoints |
| `Fork s` | a live copy sharing every block that holds computed KV (copy-on-write); blocks reserved beyond `Computed` stay with `s`, and a reservation of `s` covering its shared partial block must be made again |
| `Truncate(s, n)` | roll back to `n` tokens |
| `Release s` | free everything |
| `Park(s, session)` | hand the sequence to a session (below) |
| `ReleaseSession` | drop what a session keeps |
| `TakeBlockCopies`, `TakeStateCopies` | the pending device copies, in order |
| `StateCopyCount`, `DrainStateCopies(sources, destinations)` | the pending state copies moved into caller buffers, in order (no allocation) |
| `CanAllocateState priority` | whether a new sequence at that priority would get a state slot (one is free, or a session that may yield holds one), at a cost independent of the sessions held |

Sequences belong to the manager that created them; using one with another manager, or a released
handle, fails loudly. Counts and pool sizes are checked against overflow.

## 5. Sessions

`Park` keeps a sequence's computed blocks (partial last block included) under a session name; the
session's earlier sequence, if any, is released. `Open` with that session continues from it under a
new handle (the old handle is released) when the request allows it (below): the common token prefix
keeps its KV to the token, the rest of the prompt is appended, and when the kept part ends on a
sealed block boundary the shared prefix cache extends it further. A session continues when the
request has its salt and extra key and a salt offset no smaller than its own (it keeps its offset:
its blocks stay as private as they were); with another salt or key, or a smaller offset (the session
shares more than the request allows), the parked sequence is released and a fresh one starts.

- **Budget:** the blocks pinned by sessions (referenced by at least one parked sequence, counted
  once however many share them) never exceed `SessionBudgetBlocks`. Only `Park` can raise that
  count; on `Park`, other sessions that may yield give up tails, and the newly parked session is
  trimmed last, as far as needed.
- **Pressure:** when `Reserve` lacks blocks, sessions whose priority number is at least the
  requester's (lower is more urgent) give up blocks from their end; with `fromAnySession` (the
  engine's last resort) every session does. A block counts only when every parked reference to it is
  dropped and nothing live holds it, or when the only live holder is the requester and the block is
  unregistered and in its write range (dropping the parked references makes it writable in place,
  with no copy). The plan must cover the whole shortfall, or nothing is trimmed.
- **Trimming order** (budget and pressure): least recently used sessions first; first the tails each
  session holds alone (every dropped block gains at once), then, if still short, the shared tails
  the plan allows. A tail passes blocks a live sequence holds (dropping the session's reference
  loses nothing: the live holder keeps the block and its registration, which the session matches
  again when it resumes, while the registrations under it stay current), ends at its deepest block
  that dropping gains, and stops at the first block that is neither (one a protected session also
  holds). The tails sessions hold alone are found first by walking only the sessions and blocks they
  trim, stopping once they cover the shortfall (the blocks freed, plus the blocks live sequences
  hold at the end of the sessions passed; no allocation); the full plan (every candidate's blocks
  counted in a table) runs only when they do not cover it, or when a block a live sequence holds and
  other sessions also park needs it to decide.
- **Failure memo:** a failed plan is remembered; a later request no more urgent, needing no fewer
  blocks and with nothing in its write range to take back fails at once until something changes.
- **State slots:** when `Open` or `Fork` of a recurrent model needs a live state slot, yielding
  sessions first give up checkpoints whose release makes a slot available (oldest first), then whole
  sessions (their live slot is theirs alone). Planned checkpoints never trim sessions.

## 6. Recurrent state

Each sequence of a recurrent model (`StateSlots > 0`) owns one live state slot and keeps
checkpoints: the state at block boundaries, as (boundary, slot), oldest first.

- **Planned in the step:** after `Reserve`, `PlanCheckpoints(s, count, rows, slots)` takes a slot
  for each block boundary b the next `count` tokens reach that the retention keeps once they are
  computed, or that is registered for other sequences, and gives, in order, the row of the chunk
  after which the state is the one at b (b - `Computed` - 1). The device writes those checkpoints
  while it computes the chunk (a chunk need not end at a boundary), and `Commit` records them,
  registering the registered ones when their block is sealed. With no slot available a checkpoint
  is not taken, and a registered-only one is not planned when its block cannot be sealed (a broken
  chain, spliced tokens); a plan holds at most `CheckpointsPerSequence`. A plan is replaced by the
  next one and given back by `Truncate`, `Park`, `Release` and every other release of the sequence
  (a failed step). The device runs every listed state copy before it writes the step's
  checkpoints, so a slot given back and planned again in one step is never read after it is
  overwritten.
- **Retention:** with n whole blocks computed, the checkpoint at the end of block i is kept while
  n - i < 2^(tz(i) + 1), tz the trailing zeros of i: one i per power of two qualifies, so a sequence
  keeps at most log2 n + 1 of them (and at most `CheckpointsPerSequence`, the oldest going first).
  As n grows the rule only turns false, so for a sequence computed forward since its last rollback
  a rollback by d blocks restarts at most about 2d blocks back (the checkpoints dropped before a
  rollback are not taken again). It is applied by `PlanCheckpoints`, `Commit` and a prefix match that extends a
  resumed sequence.
- **Registration:** only two checkpoints of a sequence are registered under their block's
  registration: the one at the end of its last block of the shared namespace (a system prompt;
  when the sequence has a salt) and the one at its prompt boundary (the last block boundary before
  the last token of the request that opened or resumed it). A prefix hit stops at the deepest block
  with a registered checkpoint and starts from it. Registered checkpoints that only the cache
  references are reclaimable, least recently used first.
- **Rollback:** `Truncate` rolls `Computed` back to the newest checkpoint at or before the new
  length and lists the restoring copy (with no such checkpoint, `Computed` falls to 0 and the state
  is reset to its initial value).
