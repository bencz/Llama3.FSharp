# Generation, chat sessions and sampling

> Block on producing text: the decode loop shared by single prompts and chats, the transactional
> chat session, the thinking channel, stop conditions and the sampler.
> Code: `src/Engine/Llama3.Runtime/Generation/Generation.fs`, `src/Engine/Llama3.Runtime/Llama3.fs`,
> `src/Engine/Llama3.Core/Sampling/Sampler.fs`.

## 1. Settings

`GenerationSettings` (`Default`, and `Legacy` for llama2.c checkpoints):

| Field | Default | Legacy |
|---|---|---|
| `MaxNewTokens` | 512 | unbounded |
| `MaxTotalTokens` (sequence length including the prompt) | None | 50 (llama3.cu "steps") |
| `Sampling` | `SamplingSettings.Chat` | `SamplingSettings.Greedy` |
| `SystemPrompt`, `EnableThinking` | None, false | |
| `UseChatTemplate` | the model's template when it has one | off |
| `EchoPrompt` | false | true (llama3.cu prints the prompt) |
| `LegacyPromptPatch` | false | true (llama3.cu's prompt token 306 -> 76 patch) |

`Llama3Model.DefaultSettings` picks `Legacy` for llama2.c models and `Default` otherwise.
`MaxNewTokens` and `MaxTotalTokens` must be positive.

## 2. The decode loop (`Decoding.run`)

Feeds the given tokens from a start position, then samples until a stop condition:

- the prompt is fed in steps of up to `StepTokens` tokens (the CPU reads each weight row once per
  step);
  only the step holding the last prompt token computes logits, and cancellation and the token
  limit are checked between steps; echoed prompt tokens are delivered after their step;
- each sampled token is decoded through `Utf8StreamDecoder` and delivered as a `GeneratedToken`
  (token, text, channel, position, whether it is an echoed prompt token); bytes of an incomplete
  UTF-8 sequence left at the end are flushed into the stream too;
- stop reasons: `EndOfTurn` (a stop token was sampled; it is not fed), `TokenLimit` (`MaxNewTokens`
  or `MaxTotalTokens`), `ContextFull` (the KV capacity) and `Cancelled` (the cancellation token);
- one cache slot stays free for the last sampled token, which the next chat turn feeds; tokens that
  would not fit in the context raise `ContextOverflowException` before anything is fed;
- the result (`GenerationResult`) carries the answer text, the thinking text, the prompt tokens
  given and fed, the generated tokens, the prompt time (feeding the prompt, the step that yields
  the first logits included) and the generation time (from the first sampled token), the stop
  reason and the final position. The prompt rate is the tokens fed over the prompt time; the
  decode rate is the tokens generated after the first over the generation time.

### Thinking channel

Reasoning models wrap their chain of thought in `<think>` ... `</think>`. Tokens between them are
delivered on `TokenChannel.Thinking` and accumulated in `Thinking`; the markers themselves are not
emitted. With a template that supports the toggle and thinking disabled, the prompt pre-fills an
empty reasoning block (see [03](03-tokenization-and-chat.md)).

## 3. Single prompts

`GenerateStream(prompt, settings, onToken, cancellation)` builds the prompt (the chat template when
applicable, otherwise BOS plus the encoded text) and runs the loop from position 0. `Generate`
returns the answer text. `Forward(token, position)` exposes raw logits.

## 4. Chat sessions (`ChatSession`)

`CreateChat(systemPrompt, enableThinking)` (models with a chat template only). Each `Send` feeds
only the new tokens: the conversation start on the first turn, then the end of the previous
assistant turn and the new user turn. The KV cache of earlier turns is reused verbatim.

- **Shared model:** every session and single-prompt generation marks the cache as its own; a
  session whose cache was overwritten by someone else replays its whole history transparently.
- **Stop token at the end of the previous turn:** the last sampled token is fed lazily by the next
  turn, except a stop token (end of turn or end of text), which is replaced by the template's end of
  turn.
- **Transactional turns:** if a turn stops before its whole prompt reached the model (cancelled, or
  a token limit) or throws, the session is restored exactly as before the call (history, pending
  token, started flag; after a partial replay the cache is marked foreign so the next turn replays).
  The message can simply be sent again. A prompt longer than the context raises
  `ContextOverflowException` without side effects.

## 5. Sampler (`Sampler.fs`)

`SamplingSettings`: `Temperature` (0 = greedy argmax), `TopK` (0 = off), `TopP` (1 = off), `MinP`
(relative to the most likely token; 0 = off), `RepetitionPenalty` over the last `RepetitionWindow`
tokens (1 = off), `Seed`. `Greedy` and `Chat` (Qwen3's recommended non-thinking settings:
temperature 0.7, top-k 20, top-p 0.8) are predefined.

- Greedy ties resolve to the lowest index (same as `llama3.cu`).
- Plain temperature sampling makes two passes over the logits (normalizer, cumulative draw).
- With truncation, top-k uses a bounded min-heap (O(n log k)); otherwise tokens that cannot reach
  the nucleus are filtered first; candidates are sorted by key arrays, then min-p and top-p cut the
  list before the draw.
- Buffers are owned by the sampler and reused: steady-state sampling allocates nothing.
