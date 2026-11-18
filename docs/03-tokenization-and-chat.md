# Tokenization and chat templates

> Block on text to token ids and back: the tokenizer interface, byte-level BPE (GGUF models),
> SentencePiece (llama2.c), chat templates rendered at token level, and UTF-8 streaming.
> Code: `src/Engine/Llama3.Core/Tokenization`.

## 1. Interface

`ITokenizer`: `VocabSize`, `BosId`, `EosId`, `Encode text` (plain text; special-token markup inside
the text is never interpreted), `Decode(previous, token)` (raw bytes of a token after another,
which may split a UTF-8 sequence), `TryGetSpecial literal` (id of a special token such as
`<|im_start|>`), `Kind token` (`TokenKind`: Normal, Unknown, Control, UserDefined, Unused, Byte) and
`TokenText token`.

## 2. Byte-level BPE (`BpeTokenizer.fs`)

Built from GGUF metadata by `BpeTokenizer.FromGguf`: `tokenizer.ggml.model` must be `gpt2`;
`tokens`, `token_type`, `merges`, `pre`, `bos_token_id`, `eos_token_id` are read. Every one of the
256 byte symbols must be in the vocabulary.

### Pre-tokenization

`PreTokenizers.forName` maps `tokenizer.ggml.pre` (`default` when the key is absent) to a cascade
of regular expressions, as llama.cpp does:

| `pre` | Patterns | Merges |
|---|---|---|
| `qwen2`, `deepseek-r1-qwen` | Qwen2 pattern | applied |
| `llama3`, `llama-v3`, `llama-bpe`, `falcon3` | Llama 3 pattern | `ignore_merges`: a word already in the vocabulary is one token |
| `gpt-2`, `gpt2`, `phi-2` | GPT-2 pattern | applied |
| `smollm`, `starcoder`, `refact`, `command-r`, `codeshell`, `exaone`, `minerva` | single digits, then GPT-2 | applied |
| `default` | punctuation, GPT-2, digit runs, three-digit groups | applied |

Any other value is rejected (`NotSupportedException`) rather than tokenized wrongly.

.NET regular expressions see UTF-16 code units, so a supplementary-plane character (emoji, CJK
extension B) would be two surrogates matching neither `\p{L}` nor `\p{N}`. The splitter replaces
each such character with a one-character representative of its Unicode category (letter `a`,
number `0`, punctuation `!`, other U+2603) in a shadow string, matches there, and maps the piece
boundaries back: the result has the code-point semantics of llama.cpp and Hugging Face tokenizers.

### Merging

Each piece is encoded byte-level and merged with a priority queue keyed by `(merge rank, position)`
(O(n log n) per piece instead of rescanning). Words up to 32 characters are cached in a concurrent
dictionary. `EncodeWithSpecials` encodes text in which special-token literals are meant as control
tokens (templates); `Encode` never does that, so user text can never become control tokens.

## 3. SentencePiece (`SentencePieceTokenizer.fs`)

The llama2.c `tokenizer.bin` format: pieces with scores, greedy merging by best score, byte
fallback (`<0xNN>`), BOS 1, EOS 2. It reproduces `llama3.cu`'s encoding, including the leading
space handling.

## 4. Chat templates (`ChatTemplate.fs`)

`ChatTemplate.TryDetect` reads the Jinja source in `tokenizer.chat_template` and recognizes two
formats:

| Format | Detected by | Turn structure |
|---|---|---|
| `ChatML` (Qwen) | `<|im_start|>` | `<|im_start|>role\n ... <|im_end|>\n` |
| `Llama3Headers` | `<|start_header_id|>` | `<|start_header_id|>role<|end_header_id|>\n\n ... <|eot_id|>` |

`SupportsThinkingToggle` is set when the template mentions `enable_thinking` (Qwen3 hybrid
reasoning models); with thinking disabled the assistant prompt is prefilled with an empty
`<think>\n\n</think>\n\n` block, as the official template does.

Templates are rendered as `PromptPart` lists (`Special literal` or `Text`): `Begin systemPrompt`,
`UserTurn(content, enableThinking)`, `EndAssistantTurn`, `EndOfTurnMarker`. `PromptEncoding.encode`
turns parts into ids: special parts through `TryGetSpecial`, adjacent text parts tokenized together
(so BPE boundaries match a tokenizer that sees the rendered string split only at special tokens).
A chat session feeds only the parts it has not fed yet, which keeps the KV cache of earlier turns
valid (see [08](08-generation-sessions-and-sampling.md)).

## 5. UTF-8 streaming

`Utf8StreamDecoder` reassembles text from token bytes across token boundaries (`Push` returns only
complete characters; `Flush` emits what is left at the end, with replacement characters for an
incomplete sequence). The SentencePiece decoder drops lone ASCII control bytes other than
whitespace, as `llama3.cu`'s `safe_printf` does, but keeps bytes >= 0x80 so UTF-8 is reassembled
(the original turned them into Latin-1 or dropped them).
