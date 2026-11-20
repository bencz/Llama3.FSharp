# Generation, chat sessions and sampling

> Block on producing text: the decode loop shared by single prompts and chats, the transactional
> chat session and its sessions in files, the thinking channel, stop conditions and the sampler.
> Code: `src/Engine/Llama3.Runtime/Generation/Generation.fs`, `src/Engine/Llama3.Runtime/Llama3.fs`,
> `src/Engine/Llama3.Runtime/Sessions/KvSession.fs`, `src/Engine/Llama3.Runtime/Embedding/`,
> `src/Engine/Llama3.Core/Sampling/Sampler.fs`.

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

## 2. The decode loop (`Decoding.run`)

Feeds the given tokens from a start position, then samples until a stop condition:

- the prompt is fed in steps of up to `StepTokens` tokens (the CPU reads each weight row once per
  step);
  only the step holding the last prompt token computes logits, and cancellation and the token
  limit are checked between steps; echoed prompt tokens are delivered to the stream after their
  step and are not part of the result's text;
- each sampled token is decoded through `Utf8StreamDecoder` and delivered as a `GeneratedToken`
  (token, text, channel, position, whether it is an echoed prompt token); bytes of an incomplete
  UTF-8 sequence left at the end are flushed into the stream too;
- stop reasons: `EndOfTurn` (a stop token was sampled, checked with one bit of `ModelInfo.StopMask`;
  it is not fed), `TokenLimit` (`MaxNewTokens` or `MaxTotalTokens`), `ContextFull` (the KV capacity)
  and `Cancelled` (the cancellation token);
- one cache slot stays free for the first sampled token; tokens that would not fit in the context
  raise `ContextOverflowException` before anything is fed;
- a control token the model writes as output (one that is not a stop token) keeps its token text;
  control and user-defined tokens the model writes are recorded as character ranges of the answer
  and thinking text (`TextMarkup`, `ThinkingMarkup`), so a chat session renders them as the same
  tokens on the next turn;
- the result (`GenerationResult`) carries the answer text, the thinking text, the prompt's tokens
  (for a chat turn, the whole rendered conversation, its cached part included) and those fed, the
  generated tokens, the prompt time (feeding the prompt, the step that yields
  the first logits included) and the generation time (from the first sampled token), the stop
  reason and the final position. The prompt rate is the tokens fed over the prompt time; the
  decode rate is the tokens generated after the first over the generation time.

### Thinking channel

Tokens between the reasoning delimiters the chat protocol discovered (`ModelProtocol.Thinking`, see
[03](03-tokenization-and-chat.md)) are delivered on `TokenChannel.Thinking` and accumulated in
`Thinking`; the delimiters themselves are not emitted. When the prompt (the cached prefix included)
leaves reasoning open (its last delimiter is the opener, as a generation prompt that pre-fills it
does), the output starts on the thinking channel; when the prompt is echoed, the channel starts from
the state before the echoed tokens and their delimiters switch it. `EnableThinking` reaches the
template as `enable_thinking`; what it changes is up to the template (a hybrid reasoning model's
template, for instance, pre-fills an empty reasoning block when it is off).

## 3. Single prompts

`GenerateStream(prompt, settings, onToken, cancellation)` builds the prompt (the chat protocol
rendering the optional system prompt and the user message with the generation prompt, when the model
has one and `UseChatTemplate` allows it; otherwise BOS plus the encoded text) and runs the loop from
position 0. `Generate` returns the answer text. `Forward(token, position)` exposes raw logits.

`Embed(text, truncate)` gives an embedding model's embedding of a text (`Config.Dim` components,
unit length): the tokens of `EmbeddingTokens(text)` (BOS and EOS around the encoded text when the
model adds them) pooled as its metadata says (block 04). With `truncate`, a text longer than
`EmbeddingCapacity` keeps its first `EmbeddingCapacity - 1` tokens and then its last one (its EOS
when the model adds one). Embeddings are serialized on the model, so several threads may embed
(generation must not run beside them). It uses the model's cache from position 0, so a
conversation on the same model feeds its dialogue again at its next turn, exactly. A model without
pooling, or with a pooling a causal model cannot embed with (CLS, rank), raises
`InvalidOperationException`; a text longer than the cache raises `ContextOverflowException`
(without `truncate`, or when the cache holds fewer than two tokens), and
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
priority to the running embedding), as `Llama3Model.Embed` is; a disposed encoder raises
`ObjectDisposedException`.

## 4. Chat sessions (`ChatSession`)

`CreateChat(systemPrompt, enableThinking)` (models with a usable chat protocol only). The session
keeps the conversation (`Messages`: the system prompt, then user and assistant turns, each reply
with its reasoning) and the tokens whose KV is in the cache (`History`).

- **Each turn renders the whole conversation** with the chat protocol (the new user message and the
  generation prompt included), keeps the longest prefix of `History` that equals the rendered tokens
  and feeds the rest; at least one token is fed so the last one yields logits. The cache therefore
  always holds exactly what the template renders. A template that renders earlier turns differently
  once they are history (dropping old reasoning, or an empty reasoning block) costs a re-feed from
  the first changed token; a template that renders them unchanged costs only the new turn.
- **Shared model:** every session and single-prompt generation marks the cache as its own; a
  session whose cache was overwritten by someone else feeds its whole conversation again.
- **The session's clock:** the template's `strftime_now` reads the time the session started (or
  was reset), or the clock `Load` gives, so a header that shows the date does not change between
  turns unless the caller moves the clock.
- **Replies keep their markup:** an assistant turn is stored with its reasoning and with the
  ranges the model wrote as control or user-defined tokens, which render as those tokens again.
- **Transactional turns:** the conversation changes only when the whole prompt reached the model.
  Settings and the context size are checked before anything changes; a prompt longer than the
  context raises `ContextOverflowException` without side effects. If a turn is cancelled or stops
  on a limit while feeding, the messages are unchanged and `History` follows every token whose KV
  was written (keeping the old tail when nothing was written), so the next turn reuses whatever the
  cache holds. If the run throws, `History` claims nothing past the tokens it had fed. The message
  can simply be sent again.
- **Checking a turn:** `Check(message, settings)` raises what `Send` would raise before feeding
  anything for that message (a rendering that does not fit the context, settings out of range)
  and changes nothing in the conversation or the cache; it keeps its rendering, which the next
  `Send` reuses when the messages (the same ones, by reference), the message and the clock are the
  ones it checked, and renders again otherwise.
- **Loading a conversation:** `Load(messages, started)` replaces the messages (system prompt
  included) and the clock, keeping the cache: the next turn feeds only what differs. `Started` is
  the clock.

### Sessions in files (`KvSessionLog`)

`SaveSession(path, fingerprint)` brings the session file up to the cache a conversation holds: its
tokens and their keys and values (a conversation that has not sent anything saves an empty
session), and returns the tokens the file holds and the positions it wrote (`KvSaved`).
`HoldsCache` says whether the model's cache still holds them (no other generation used the model
since the conversation's last turn), else saving raises. `RestoreSession(path, fingerprint)` puts
the file's intact segments back into the model's cache for this conversation and returns the tokens
restored and the bytes of the file it left out (`KvRestored`), or why it could not
(`KvSessionError`: `Missing`, `Damaged` for a file that is not a session or a damaged file header,
`Foreign` for another model, other engine numerics (block 07), another geometry or another version
of the file format, `TooLong` for more tokens than the engine's capacity). Everything is verified
before the conversation takes the cache, so a refusal changes nothing: neither this conversation's
tokens nor the cache another conversation holds. A conversation loaded with its messages and clock
and restored continues exactly as if it had never stopped on the same ISA family and devices
(elsewhere within the rounding differences block 07 leaves unkeyed), feeding only what the restore
did not put back. The chat keeps the file's log open between saves.

The file is a log of segments: a 64-byte header (magic `LLKVLOG1`, version, layers, KV heads, head
dim, the model's content fingerprint, the engine's numerics, CRC-32 of the header), then segments,
each a 64-byte header (magic `LLKVSEG1`, its first position, its position count, XxHash64 of its
body, its chain, CRC-32 of the header) and a body: its tokens, then for each run (a layer, K or V,
a KV head) the run's float32 rows of its positions. Each segment starts where the previous one ends
and holds at most 16 MiB (at least one position; `SaveSession` takes another bound). The layout
does not depend on the block size or on the device each layer's cache is on, so a session restores
into any plan of the same model and numerics (a plan splitting the cache between devices and a
CPU-only one exchange the same bytes); a save under other numerics writes the file again from its
header. A segment's chain is XxHash64 of its tokens seeded with the previous segment's chain (0 for
the first): it stands for every token from position 0, which is what a row's keys and values depend
on, so a segment from an earlier save never follows a segment a later save rewrote, whatever a
crash left on the device.

A save compares the tokens to save with the tokens the file holds, keeps the segments inside their
common prefix, cuts the file after them and appends segments for the rest (blocks read from the
devices in groups of up to 64 MiB and at most a segment's blocks, through buffers rented once per
save), then forces the file to the device; a save with nothing new writes nothing. A save that
fails forgets only the segments it appended (what precedes its cut was forced to the device by an
earlier save), so the next save cuts the file there again; a save that started the file from its
header and failed starts the next one from the header again. Restoring closes the log's own handle
before it maps the file. A save therefore costs what changed plus at most one segment (when the
tokens change inside the last segment kept), never the whole conversation. A restore keeps the
segments up to the first one that is torn, damaged or out of place (a header that fails its CRC, a
position or a chain that does not follow, a body past the end of the file or failing its hash; the
body hashes are checked in parallel) and leaves the rest out, so a crash during a save costs at
most what that save was writing; it derives key summaries from the keys when the pool keeps them,
exactly as the kernel computes them. Rows past the last token and blocks not used are left out of
the file; a device pool is not cleared, so they hold whatever its memory held, and nothing attends
to them. The file must not be changed by another process while it is restored (it is mapped).
`KvSession.save` and `KvSession.restore` save and restore a whole engine sequence at once.

## 5. Sampler (`Sampler.fs`)

`SamplingSettings`: `Temperature` (0 = greedy argmax), `TopK` (0 = off), `TopP` (1 = off), `MinP`
(relative to the most likely token; 0 = off), `RepetitionPenalty` over the last `RepetitionWindow`
tokens (1 = off), `Seed`. `Greedy` and `Default` (the model-independent default, llama.cpp's:
temperature 0.8, top-k 40, top-p 0.95, min-p 0.05) are predefined; a model's own recommendation
comes from its metadata.

- Greedy ties resolve to the lowest index (same as `llama3.cu`).
- Plain temperature sampling makes two passes over the logits (normalizer, cumulative draw).
- With truncation, top-k uses a bounded min-heap (O(n log k)); otherwise tokens that cannot reach
  the nucleus are filtered first; candidates are sorted by key arrays, then min-p and top-p cut the
  list before the draw.
- Buffers are owned by the sampler and reused: steady-state sampling allocates nothing.
