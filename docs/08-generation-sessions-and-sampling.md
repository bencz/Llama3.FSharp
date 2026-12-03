# Generation, chat sessions and sampling

> Block on producing text: the sequence engine every sequence of a model runs on (admission,
> continuous batching by priority, the KV pool, preemption, the hook between two tokens), the
> client side of a generation shared by single prompts and chats, the transactional chat session
> and its sessions in files, the thinking channel, stop conditions and the sampler.
> Code: `src/Engine/Llama3.Runtime/Serving/`, `src/Engine/Llama3.Runtime/Generation/`,
> `src/Engine/Llama3.Runtime/Llama3.fs`, `src/Engine/Llama3.Runtime/Sessions/`,
> `src/Engine/Llama3.Runtime/Embedding/`, `src/Engine/Llama3.Core/Sampling/Sampler.fs`.

## 1. Settings

`GenerationSettings` (`Default`, and `Legacy` for llama2.c checkpoints):

| Field | Default | Legacy |
|---|---|---|
| `MaxNewTokens` | 512 | unbounded |
| `MaxTotalTokens` (sequence length including the prompt) | None | 50 (llama3.cu "steps") |
| `Sampling` | `SamplingSettings.Default` | `SamplingSettings.Greedy` |
| `SystemPrompt`, `EnableThinking` | None, false | |
| `UseChatTemplate` | the model's template when it has one | off |
| `EchoPrompt` | false | true (llama3.cu prints the prompt) |
| `LegacyPromptPatch` | false | true (llama3.cu's prompt token 306 -> 76 patch) |

`Llama3Model.DefaultSettings` picks `Legacy` for llama2.c models, and otherwise `Default` with the
model's recommended sampling (`general.sampling.*`, see [02](02-models-formats-and-loading.md)).
`MaxNewTokens` and `MaxTotalTokens` must be positive.

## 2. The sequence engine (`Serving/SequenceEngine.fs`, `Serving/Admission.fs`, `Serving/Jobs.fs`, `Serving/SequenceRun.fs`)

`SequenceEngine(execution, stopMask)` hosts every sequence of a model: it owns the bookkeeping of
the execution engine's paged KV pool (`Llama3.Kv`, block 09: one block per `BlockSize` positions,
the pool's blocks, every block a session may pin, and the decoder's recurrent state slots) and runs
the sequences on a thread of its own, in steps of the execution engine's decoder (`IStepDecoder`,
block 04: the transformer, or Inkling 2's decoder) that batch them. Only it steps that execution
engine.
`Capacity` is the positions one sequence may reach (the plan's context), `PoolTokens` what the
pool holds for every sequence together.

- **Admission:** work enters through a lock-free multi-producer queue (an intrusive queue of the
  work itself: a client swaps it in as the head with one atomic exchange and links its
  predecessor to it), so admitting never waits for the engine or another client; the engine's
  thread sleeps only when no work is queued or running, and a client wakes it.
- **Steps:** each step carries, priority level by level (`CpuPriority`: `Interactive` first, then
  `Normal`, then `Background`) and in admission order within a level, first the sequences with one
  token to feed (decoding) and then chunks of the others (prefill), up to `StepTokens` rows; a
  sequence whose last token is in the step is sampled from that row's logits. A step samples at most
  `MaxSamples` rows (`StepSequences`): past them decoding sequences wait until samples are free (the
  earlier admitted first), a prompt stops one token short of its sampled last token, and scoring
  continues in the next step; the block tables hold twice the sampled sequences of a whole context,
  so prompts keep getting rows while many sequences decode. A step either returns logits or gives
  hidden states (embeddings): the most urgent level with work decides, and when it holds both kinds
  they take turns. The step's CPU kernels run at the priority of its most urgent sequence. The
  copies the bookkeeping lists (copy-on-write) are replayed on every pool, and its recurrent state
  copies (resets, restores from checkpoints, forks) on the decoder, before anything touches device
  blocks: before each step and before each engine call (a reservation outside a step, such as the
  one that ends a wait for blocks, or a call of its own, lists them). A copy that fails faults the
  engine, since the copy may belong to a sequence outside the step: the runs going on and the call
  that met the copy fail with its error, work still queued fails with ObjectDisposedException, and
  what is submitted later is refused with InvalidOperationException holding the error.
- **Recurrent state:** with a decoder that has state slots, every sequence holds one (each row of
  the step carries its slot) and the checkpoints of the geometric retention (block 09; at most
  log2 of a context's blocks + 2). For each chunk of the step the engine plans, after reserving it,
  the checkpoints the decoder writes while computing it (`StepBatch.CheckpointRows`,
  `CheckpointSlots`, rows of the step), so chunks are cut only by the step's rows and a prompt
  leaves checkpoints at the end of its shared prefix and at its last boundary before its last token
  in the same step that feeds it. A sequence that would find no slot (asked of the bookkeeping
  before anything is built) preempts a running sequence less urgent than it (its parked session
  then gives its slot, block 09); with none, it waits while other runs hold sequences, and fails
  with `KvPoolExhaustedException` only when none does.
- **The pool:** a sequence reuses the registered blocks of its prefix (blocks wholly within its
  `SharedTokens` are shared with every sequence holding the same tokens; the later ones only within
  its `Salt`) and continues its session's parked sequence (the longest common prefix keeps its keys
  and values). When blocks run short, parked sessions no more urgent than the sequence give blocks
  back (block 09); a sequence that still lacks them preempts running sequences less urgent than it
  (they are parked, under their session or one of their own, and continue later from what is left of
  them, recomputing the rest exactly); a composition looks for such runs from where its last search
  stopped, so it scans every run once at most. Runs that stopped give their blocks back first; then,
  when nothing can run and equals hold the blocks, the most recently admitted give way until the
  oldest of the most urgent runs that could not get blocks reserves the rows to the end of its
  block. If it still lacks them, every parked session gives blocks whatever its priority (sessions
  are caches of what they computed, restored or recomputed when they resume), so idle sessions never
  make a request fail for want of blocks (a recurrent model's state slots still go only to work at
  least as urgent); a sequence nothing can make room for even then fails alone with
  `KvPoolExhaustedException`; while a session restore holds blocks, nothing gives way and nothing
  fails: the engine sleeps until the restore's next call. One that continues a session is parked
  under it with what it holds.
- **The hook between two tokens** (`ITokenHook.After(tokens, sampled)`) runs on the engine's thread
  after a sequence samples a token that is not a stop token: `Proceed` (the token is fed), `Inject
  tokens` (fed after it, provenance `Injected`, before the next sample) or `Halt` (the sequence
  stops after it: `StopReason.Halted`). Proceeding costs nothing beyond the call; a hook must not
  block or call the engine. An injected token outside the vocabulary fails that sequence before any
  token of the injection is appended. Injected tokens are published at once; when a limit
  (`MaxNewTokens`, the context) stops the sequence before the next step, they stay in the sequence
  unfed.
- **Failures:** a step that fails fails the runs in it (their sequences are released, their
  sessions included); the other runs go on. A run whose sampling or hook fails fails alone and
  keeps its session's computed keys and values. A failure of the engine itself fails every run,
  and every later call raises `InvalidOperationException`. Disposing the engine stops its thread;
  runs not completed fail with `ObjectDisposedException`, as does any later admission.

`Submit(job)` admits a sequence to generate from (`GenerationJob`: its tokens, `SharedTokens`,
`Salt` from `SequenceEngine.NewSalt`, the session it continues and is parked under at the end, or
none (released at the end), the generation settings, the priority, the hook and a cancellation
token). Tokens outside the vocabulary, tokens that leave no position for a sampled token
(`ContextOverflowException`), settings out of range, a priority that is not a `CpuPriority` and a
session name that is empty or starts with U+0001 (the engine's own names) are refused before
admission. The run
(`SequenceRun`) publishes, readable from any thread, the tokens it samples or injects (`Published`,
`Token i`), how far its request was fed (`Reached`), and its `Outcome` once completed: the stop
reason, the request tokens its sequence already held (`Cached`), the request rows it fed (fed again
after a preemption: counted again), whether every request token reached the model
(`PromptComplete`), the tokens sampled, the prompt time (admission to the first logits) and the
generation time, whether it opened its sequence (`Opened`: a run cancelled before its first step
leaves its session as it was: the engine opened no sequence for it) and the tokens whose keys and
values the sequence held at the end
(`Computed`). `WaitBeyond(tokens, fed)` blocks until there is more; `Abandon()` stops the run
before its next step. Cancellation and abandonment are checked for every run before each step,
whether or not the step has room for it. `Embed(tokens, pooling, priority)`
and `Logits(tokens, priority)` run sequences of their own (a new salt: nothing shared) and return
the pooled embedding (the last token's, or the mean of every token's in float64, scaled to unit
length; a causal model refuses CLS, rank and no pooling) or the logits of every position.
`SessionTokens`, `SessionLength` and `ReleaseSession` read and drop what a session holds; `Stats`
is the pool's occupancy. Nothing on the engine's per-token path allocates in steady state (the
arrays that grow with a sequence double).

## 3. Generating (`Generation/Decoding.fs`)

The client side of a generation submits the job and, on the calling thread, turns what the run
publishes into text until it completes:

- the prompt (its tokens, the cached part included) must leave one position free for the first
  sampled token, else `ContextOverflowException` before anything is submitted; settings out of
  range are refused the same way;
- each published token is read through the frame reader (below), decoded through
  `Utf8StreamDecoder` and delivered as a `GeneratedToken` (token, text, channel, position, whether it
  is an echoed prompt token), in order; the tokens of a completed frame are not delivered, and a
  special token that may begin a frame is delivered when the next token (or the end) settles it;
  echoed prompt tokens (`EchoPrompt`) are delivered as the run reaches them and are not part of the
  result's text; bytes of an incomplete UTF-8 sequence are flushed into the stream on their channel
  when a frame changes it and at the end;
- stop reasons: `EndOfTurn` (a stop token was sampled, checked with one bit of
  `ModelInfo.StopMask`; it is not fed or published), `TokenLimit` (`MaxNewTokens` sampled tokens,
  or `MaxTotalTokens` positions, the prompt included), `ContextFull` (the context), `Cancelled`
  (the cancellation token) and `Halted` (the hook); a callback that raises abandons the run (the
  engine stops it as cancelled) and the exception propagates;
- a control token the model writes as output (one that is neither a stop token nor part of a
  completed frame) keeps its token text;
  control and user-defined tokens the model writes are recorded as character ranges of the answer
  and thinking text (`TextMarkup`, `ThinkingMarkup`), so a chat session renders them as the same
  tokens on the next turn;
- the result (`GenerationResult`) carries the answer text, the thinking text, the prompt's tokens
  (for a chat turn, the whole rendered conversation) and the rows of them fed, the generated tokens,
  the prompt time and the generation time (from the first sampled token), the stop reason and the
  final position (the tokens whose keys and values the sequence holds). The prompt rate is the
  tokens fed over the prompt time; the decode rate is the tokens generated after the first over
  the generation time. Both times include waiting for the other sequences of each step.

### Thinking channel

The decode loop reads the prompt and then the output through a `FrameReader` over the frames the
chat protocol discovered (`ModelInfo.Reasoning` and `Answer`, from `ModelProtocol`, see
[03](03-tokenization-and-chat.md)). Tokens inside the reasoning frame are delivered on
`TokenChannel.Thinking` and accumulated in `Thinking`, the rest on `TokenChannel.Answer` and
accumulated in `Text`; the frame tokens themselves are not emitted, so a turn of framed messages
leaves only its contents in the result, and a turn of one reasoning message and one answer message
renders back to the same tokens (several messages of one kind are joined into one, which the next
turn feeds again from the first difference). The end of the prompt is read first without output,
so a prompt that leaves reasoning open (as a generation prompt that pre-fills its opener does)
starts the output on the thinking channel: a rendered prompt holds whole turns before its
generation prompt, so only its last `GenerationPromptBound` tokens and the longest frame are read,
whatever the conversation's length (nothing when the model has no frames). When the prompt is
echoed, only its first token is read that way and the echoed tokens are read as they are fed.
Special tokens held at the end of the output (the start of a frame cut by a limit) are output as
their own text. `EnableThinking` reaches the template as `enable_thinking`; what it changes is up
to the template (a hybrid reasoning model's template, for instance, pre-fills an empty reasoning
block when it is off).

## 4. Single prompts (`Llama3.fs`, `Generation/Prompting.fs`)

A `Llama3Model`'s generations, chats and embeddings may run from any number of threads at once:
each is a sequence of its engine (`Engine`), at the CPU priority of the thread that starts it
(`CpuPriorityScope`).

`GenerateStream(prompt, settings, onToken, cancellation)` builds the prompt (the chat protocol
rendering the optional system prompt and the user message with the generation prompt, when the model
has one and `UseChatTemplate` allows it; otherwise BOS plus the encoded text; an empty text is BOS
alone, and `ArgumentException` for a model without one) and generates from it as a sequence of its
own: its shared part is the rendering of the system prompt followed by an empty user message, as far
as it agrees with the prompt (the part every prompt with that system prompt starts with; nothing
without a system prompt or when the template cannot render it alone), and the rest has a new salt.
`Generate` returns the answer text. `Logits(tokens)` gives the raw logits of every position of a
token sequence fed from position 0 (tests, introspection).

`Embed(text, truncate)` gives an embedding model's embedding of a text (`Config.Dim` components,
unit length): the tokens of `EmbeddingTokens(text)` (BOS and EOS around the encoded text when the
model adds them) pooled as its metadata says (section 2), computed as a sequence of its own (batched
with other embeddings; generations on the same model run in other steps). `EmbeddingCapacity` is a
sequence's capacity. With `truncate`, a text longer than it keeps its first `EmbeddingCapacity - 1`
tokens and then its last one (its EOS when the model adds one). A model without pooling, or with a
pooling a causal model cannot embed with (CLS, rank), raises `InvalidOperationException`; a text
longer than a sequence raises `ContextOverflowException` (without `truncate`, or when a sequence
holds fewer than two tokens), and
an empty text of a model that adds neither BOS nor EOS raises `ArgumentException`.

`IEmbedder` (`Embedding/Embedder.fs`) is what reads text into vectors for the rest of the system:
`Name`, `Pooling`, `Dimensions`, `Numerics` (the identity of the values it computes, block 07: a
model's is its engine's, an encoder's is its CPU activation mode's when its weights take int8
activations), `EmbeddingCapacity`, `EmbeddingTokens` and `Embed(text, truncate)`, with the contract
above. `Llama3Model` implements it, and so does `EncoderEmbedder` (`Embedding/EncoderEmbedder.fs`),
a bidirectional encoder (block 02) served on a CPU backend of its own (`EncoderOptions`:
`CpuThreads`, `QuantizedActivations`, `Outliers`, `CpuIsa`, and `ContextLength`, at least 1 and at
most the position table; a load that fails releases the backend and the mappings). Its tokens are
CLS and SEP around the encoded text as the vocabulary's flags say (`add_bos_token`, default false,
and `add_eos_token`, default true, as llama.cpp reads them); each token's row is its token,
position and first token-type embeddings summed (token plus type, then position, the BERT
definition's order), then a LayerNorm; each layer runs the biased Q, K and V projections, dense
attention of every token over every token, the biased output projection, LayerNorm over that plus
the layer's input, the biased up projection, GELU, the biased down projection and LayerNorm over
that plus its input (block 05); the result is pooled as the model says, in double precision, and
scaled to unit length. `EmbedTokens` embeds given tokens (each in the vocabulary, at most the
capacity). Working buffers grow to the longest text (doubling, at most the capacity) and are
reused; only a step's rows are read, so an embedding does not depend on earlier texts or on the
thread count. Calls are serialized by a `PriorityLock` (block 05: a caller that waits lends its CPU
priority to the running embedding); a disposed encoder raises `ObjectDisposedException`.

## 5. Chat sessions (`Sessions/ChatSession.fs`)

`CreateChat(systemPrompt, enableThinking)` (models with a usable chat protocol only). The chat is a
session of the model's engine (a name and a salt of its own, unique in the process): between turns
its parked sequence holds the keys and values of the conversation's tokens. It keeps the
conversation (`Messages`: the system prompt, then user and assistant turns, each reply with its
reasoning) and the tokens its session held when the last turn ended or its file was restored
(`History`, `Position`; the engine may have taken blocks back since).

- **Each turn renders the whole conversation** with the chat protocol (the new user message and the
  generation prompt included) and continues the session with it: the engine keeps the longest
  prefix the session holds that equals the rendered tokens and feeds the rest; at least one token
  is fed so the last one yields logits. The session therefore always holds exactly what the
  template renders. A template that renders earlier turns differently once they are history
  (dropping old reasoning, or an empty reasoning block) costs a re-feed from the first changed
  token; a template that renders them unchanged costs only the new turn. The shared part of a
  rendering (its blocks shared with every conversation of the same system messages) is computed as
  for single prompts, from the leading system messages.
- **Pressure:** under pressure the session gives blocks back to work at least as urgent, and to any
  work that nothing else can serve (block 09); the next turn feeds again what it lost, or, when the
  chat has a session file whose tokens extend the session's (below), restores it from the file first
  (a file that cannot be read is skipped, and a restore whose device writes fail leaves the session
  empty, fed again by the turn; a session the pool could not give more than the last restore did is
  not restored again until the session or the file changes).
- **The session's clock:** the template's `strftime_now` reads the time the session started (or
  was reset), or the clock `Load` gives, so a header that shows the date does not change between
  turns unless the caller moves the clock.
- **Replies keep their markup:** an assistant turn is stored with its reasoning and with the
  ranges the model wrote as control or user-defined tokens, which render as those tokens again.
- **Transactional turns:** the conversation changes only when the whole prompt reached the model.
  Settings and the context size are checked before anything changes; a prompt longer than the
  context raises `ContextOverflowException` without side effects. If a turn is cancelled or stops
  on a limit while feeding, the messages are unchanged and the session keeps every token whose
  keys and values were written (a turn cancelled before the engine opened its sequence leaves it
  as it was), so
  the next turn reuses whatever it holds. If the run throws, `History` is read back from the
  engine (empty after a step that failed, the engine having dropped the session, or when the
  engine itself failed). The message can simply be sent again.
- **Checking a turn:** `Check(message, settings)` raises what `Send` would raise before feeding
  anything for that message (a rendering that does not fit the context, settings out of range)
  and changes nothing in the conversation or the session; it keeps its rendering, which the next
  `Send` reuses when the messages (the same ones, by reference), the message and the clock are the
  ones it checked, and renders again otherwise.
- **Loading a conversation:** `Load(messages, started)` replaces the messages (system prompt
  included) and the clock, keeping the session: the next turn feeds only what differs. `Started`
  is the clock. `Reset()` drops the session, forgets its file (closed, left as it is) and starts
  again; disposing the chat drops the session and closes the file.

### Sessions in files (`KvSessionLog`)

`SaveSession(path, fingerprint)` brings the session file up to the keys and values the chat's
session holds (`KvSessionLog.Sync`: a chat that has not sent anything saves an empty session), and
returns the tokens the file holds and the positions it wrote (`KvSaved`). `RestoreSession(path,
fingerprint)` puts the file's intact segments back into the chat's session (`KvSessionLog.Restore`)
and returns the tokens restored and the bytes of the file it left out (`KvRestored`), or why it
could not (`KvSessionError`: `Missing`, `Damaged` for a file that is not a session or a damaged
file header, `Foreign` for another model, other engine numerics (block 07), another geometry or
another version of the file format, `TooLong` for more tokens than a sequence may hold).
Everything is verified before the engine is touched, so a refusal changes nothing: neither this
conversation's session nor any other. A conversation loaded with its messages and clock and
restored continues exactly as if it had never stopped on the same ISA family and devices
(elsewhere within the rounding differences block 07 leaves unkeyed), feeding only what the restore
did not put back. The chat keeps the file's log open between saves. A file holds keys and values
only, so a model with recurrent state (Inkling 2) has no session files: `SaveSession` and
`RestoreSession` raise `NotSupportedException`.

Every device access of a log (`KvSessionLog`, `KvSessionTarget` names the session restored to, its
salt, how many of the file's tokens are shared, and the priority that makes room) runs on the
engine's thread between two steps, a group of blocks at a time; the file is read and written on the
caller's thread. A save reads the tokens the session holds, then their blocks through the session's
block table, as long as the session still parks that sequence with those positions computed (a
session that gives blocks back while it is read ends the save at the last whole segment read); it
never shortens a file that holds the session's tokens followed by more (a session that gave blocks
back keeps the file that restores it; bytes past the file's intact segments are cut), and a log that
knows nothing of its file writes it again from its header. A restore replaces the session's parked
sequence by one holding the file's tokens, all in the conversation's own namespace (salt offset 0:
what a file holds never enters the namespace other conversations share, so a damaged or planted file
reaches no one else, and a target of salt 0, the shared namespace itself, is refused; the session
then continues under any shared offset, block 09, keeping its own private copy of the shared prompt
until it is released): blocks the prefix cache holds for them in that namespace are reused, the pool
makes room for the rest at the target's priority, block by block, as far as it can (the tokens past
that are left out), the blocks are written from the file, committed (full blocks are sealed for the
conversation's own reuse) and parked under the session.

The file is a log of segments: a 64-byte header (magic `LLKVLOG1`, version, layers, KV heads, head
dim, the model's content fingerprint, the engine's numerics, CRC-32 of the header), then segments,
each a 64-byte header (magic `LLKVSEG1`, its first position, its position count, XxHash64 of its
body, its chain, CRC-32 of the header) and a body: its tokens, then for each run (a layer, K or V,
a KV head) the run's float32 rows of its positions. Each segment starts where the previous one ends
and holds at most 16 MiB (at least one position; `SaveSession` takes another bound). The layout
depends neither on the block size, nor on the blocks a sequence holds, nor on the device each
layer's cache is on, so a session restores
into any plan of the same model and numerics (a plan splitting the cache between devices and a
CPU-only one exchange the same bytes); a save under other numerics writes the file again from its
header. A segment's chain is XxHash64 of its tokens seeded with the previous segment's chain (0 for
the first): it stands for every token from position 0, which is what a row's keys and values depend
on, so a segment from an earlier save never follows a segment a later save rewrote, whatever a
crash left on the device.

A save compares the tokens to save with the tokens the file holds, keeps the segments inside their
common prefix, cuts the file after them and appends segments for the rest (blocks read from the
devices in groups of up to 64 MiB and at most a segment's blocks, through buffers rented once per
save), then forces the file to the device; a save with nothing new writes nothing. A save that fails
forgets only the segments it appended (what precedes its cut was forced to the device by an earlier
save), so the next save cuts the file there again; a save that started the file from its header and
failed starts the next one from the header again. Restoring closes the log's own handle before it
reads the file. A save therefore writes what changed plus at most one segment (when the tokens
change inside the last segment kept), never the whole conversation; it reads the session's tokens
(four bytes each) and compares them with the file's. A restore keeps the segments up to the first
one that is torn, damaged or out of place (a header that fails its CRC, a position or a chain that
does not follow, a body past the end of the file or failing its hash; the body hashes are checked in
parallel) and leaves the rest out, so a crash during a save costs at most what that save was
writing; it derives key summaries from the keys when the pool keeps them, exactly as the kernel
computes them. Rows past the last token are left out of the file; a device pool is not cleared, so
they hold whatever its memory held, and nothing attends to them. The file is read with positional
reads (no mapping): an I/O error, or a file cut by another process while it is restored, raises
`IOException` (the restore's sequence is released) instead of a fault that would end the process.

## 6. Sampler (`Sampler.fs`)

`SamplingSettings`: `Temperature` (0 = greedy argmax), `TopK` (0 = off), `TopP` (1 = off), `MinP`
(relative to the most likely token; 0 = off), `RepetitionPenalty` over the last `RepetitionWindow`
tokens (1 = off), `Seed`. `Greedy` and `Default` (the model-independent default: temperature 0.8,
top-k 40, top-p 0.95, min-p 0.05, the values of llama.cpp's defaults) are predefined; a model's own
recommendation comes from its metadata (`general.sampling.*`; `penalty_last_n` -1 is the whole
history). The steps run in this order: repetition penalty, temperature, top-k, then min-p and top-p
on the top-k distribution (llama.cpp applies the temperature last, so its min-p and top-p see
probabilities at temperature 1; vLLM applies min-p first, so its nucleus is measured on what min-p
kept). `Problems` lists the invalid fields and `Validate` refuses them
(`ArgumentOutOfRangeException` naming the field): a temperature that is not finite or is negative, a
negative top-k, a top-p or min-p outside [0, 1] or NaN, a repetition penalty that is not finite and
positive, a negative window. A sampler, a submitted job and a decoding run validate their settings;
an invalid metadata value leaves its field at the generic default and is listed in `SamplingIgnored`
by its key (the CLI prints it).

- Greedy ties resolve to the lowest index (same as `llama3.cu`); NaN ranks below every number and
  -0 equals +0.
- NaN logits are never drawn; infinite logits take the softmax's limit (they are equally likely,
  the rest never); a row with no logit above -inf gives its argmax. The most likely token weighs 1
  whatever the temperature, so a temperature so small that 1 / T is infinite gives the argmax.
- Plain temperature sampling makes two passes over the logits (normalizer, cumulative draw).
- With truncation each candidate is one unique 64-bit rank (the logit's order-preserving bits, then
  the id), so ties go to the lower id on every path whatever the sort: top-k keeps the best ranks
  in a bounded heap (O(n log k), NaN logits excluded); otherwise tokens that cannot reach the
  nucleus are filtered first (a probability below (1 - top-p) / (n - 1) of the whole distribution;
  the most likely always pass, so a top-p of 0 keeps them); the ranks are sorted, then min-p and
  top-p cut the list before the draw. Top-p measures its nucleus against the top-k survivors'
  mass with top-k, and against the whole distribution's without (never against what the
  pre-filter kept, which would shrink the nucleus).
- The repetition penalty divides positive logits and multiplies negative ones of every distinct
  token in the window. The sampler counts the window incrementally over the history it is given
  (each token enters and leaves the count once), so a token costs O(1) amortized plus the
  distinct tokens of the window, never the length of the history; a history that does not extend
  the one given before (another list, a shorter one, or one whose last counted token changed) is
  counted again.
- Buffers are owned by the sampler and reused: steady-state sampling allocates nothing.
