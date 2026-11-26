# Models, formats and loading

> Block on how a model file becomes a `LoadedModel` (or, for an encoder, a `LoadedEncoder`): file
> formats, memory mapping, split files, validation, the host tensor representation, the model
> configuration and fingerprints.
> Code: `src/Engine/Llama3.Core/{Storage,Tensors,Model,Formats,Identity,Loading}`.

## 1. Entry point

`ModelLoader.load path tokenizerPath options` picks the loader by content: a file that starts with
the GGUF magic goes to `loadGguf`; anything else must be a llama2.c checkpoint. The result is a
`LoadedModel`:

| Field | Meaning |
|---|---|
| `Name`, `SourcePath` | `general.name` (or the file name) and the path |
| `SourceFiles` | every file the weights and the tokenizer come from, full paths in order: the GGUF splits, or the llama2.c checkpoint and its tokenizer |
| `SourceStamps` | the size and modification time of each source file (`FileStamp`), taken before the file is opened; loading raises `IOException` when a file no longer has its stamp at the end |
| `Model` | the `HostModel` (config, tensors per layer, embedding, classifier, RoPE factors) |
| `Tokenizer` | an `ITokenizer` (byte-level BPE for GGUF, SentencePiece for llama2.c) |
| `TokenizerFingerprint` | the tokenizer's fingerprint (section 7): GGUF tokenizer metadata, or the bytes of the llama2.c `tokenizer.bin` and the vocabulary size read of it (the file is read once, for both) |
| `Protocol`, `ProtocolError` | the chat protocol from `tokenizer.chat_template` (see [03](03-tokenization-and-chat.md)), or why the template could not be used |
| `AddBos` | prepend BOS to raw prompts |
| `AddEos` | append EOS to a text to embed (`tokenizer.ggml.add_eos_token`, when the tokenizer has an EOS) |
| `Pooling` | how an embedding model pools its hidden states (`<arch>.pooling_type`: 0 none, 1 mean, 2 CLS, 3 last token, 4 rank, llama.cpp's numbering; another value fails the load); `NoPooling` for generative models and llama2.c |
| `StopTokens` | sampling any of them ends generation |
| `Sampling` | the model's recommended sampling: `general.sampling.temp`, `top_k`, `top_p`, `min_p`, `penalty_repeat`, `penalty_last_n` (-1: the whole context) over `SamplingSettings.Default` |
| `Resources` | the file mappings that back the tensors; disposed after every consumer of the weights |

`LoadOptions` controls how payloads are brought in: `UseMmap` (map the files, the default),
`Populate` (fault every page in at load time) and `Concurrency` (reads in flight when not mapping,
and the parallelism used to populate a mapping).

## 2. Memory mapping (`Storage/MappedFile.fs`)

- `MappedFile` maps a whole file read-only. Tensors are views into it: `MappedStorage` slices the
  mapping with byref arithmetic from its base address (no pointer types), so a tensor can exceed
  2 GiB and nothing is copied. `ArrayStorage` is the managed alternative (buffered loading,
  converted tensors, tests).
- `Populate` faults the mapping in before inference, the equivalent of llama.cpp's `MAP_POPULATE`:
  64 MiB chunks in parallel with `madvise(MADV_POPULATE_READ)`; kernels without it fall back to
  touching one byte per page. Decoding then never stalls on page faults, and the pages stay shared
  with the OS page cache (a second process or run maps them for free).
- `Prefetch` asks for asynchronous readahead (`posix_madvise WILLNEED`); planning-only loads use it
  instead of populating.

## 3. GGUF (`Formats/Gguf.fs`)

`GgufFile.Open` parses the header, the metadata (`GgufValue`: integers, floats, booleans, strings
and arrays of each) and the tensor directory, and validates before allocating anything:

- every count and length is checked against the bytes left in the file (a huge string or array
  count is rejected instead of exhausting memory);
- at most 4 dimensions per tensor, checked element counts, only known `GgmlType`s;
- `general.alignment` must be a positive power of two; every tensor offset must be aligned and its
  data must lie inside the file;
- a truncated header raises `InvalidDataException`, like every other format error.

`ReadTensor` and `ReadTensorAsync` read one payload with positional I/O (used when not mapping);
a payload read this way lives in a managed array, so it is limited to 2 GiB per tensor (mapped
tensors have no such limit).

### Split files

`ModelLoader.splitFiles` follows llama.cpp's naming, `<prefix>-00001-of-0000N.gguf`, when the first
file declares `split.count > 1`. Opening any other part, or missing a part, is an error.
`tensorDirectory` locates every tensor the configuration needs across the parts.

### Configuration (`configOf`)

| `ModelConfig` field | GGUF key (prefixed by `general.architecture`) |
|---|---|
| `Architecture` | `general.architecture`: `llama`, `qwen2`, `qwen3`, `qwen3moe` |
| `Dim`, `HiddenDim`, `NumLayers` | `embedding_length`, `feed_forward_length`, `block_count` |
| `NumHeads`, `NumKvHeads`, `HeadDim` | `attention.head_count`, `attention.head_count_kv`, `attention.key_length` (defaults: heads, dim / heads) |
| `VocabSize` | second dimension of `token_embd.weight` |
| `ContextLength`, `RopeTheta`, `NormEps` | `context_length` (4096), `rope.freq_base` (10000), `attention.layer_norm_rms_epsilon` (1e-5) |
| `RopeMode` | `Interleaved` for llama and llama2.c, `NeoX` for the Qwen families |
| `Moe` | `expert_count`, `expert_used_count`, `expert_feed_forward_length` (else the dense size), `expert_weights_norm` (default true) |

`ModelConfig.Validate` rejects non-positive or inconsistent dimensions.

### Tensors

Names follow llama.cpp: `token_embd.weight`, `output_norm.weight`, `output.weight` (absent when
the classifier is tied to the embedding), `rope_freqs.weight`, and per layer `blk.N.attn_norm`,
`attn_q/k/v/output`, optional `attn_q/k/v.bias`, optional `attn_q_norm`/`attn_k_norm`, `ffn_norm`,
then either `ffn_gate/up/down` or the MoE set `ffn_gate_inp` (router) and
`ffn_gate_exps/ffn_up_exps/ffn_down_exps` (three-dimensional, one slice per expert).

Each tensor is taken out of the loaded set as it is converted, so converted originals become
garbage immediately. `ModelValidation.model` checks every tensor's shape against the
configuration and fails at load time instead of later on a device.

### Stop tokens, BOS

Stop tokens (`ModelLoader.stopTokens`, from `StopMetadata` and the chat protocol) come from
metadata and the chat template only: the EOS id, `tokenizer.ggml.eot_token_id`,
`tokenizer.ggml.eom_token_id`, the padding id when it is a control token, the token that closes an
assistant turn, the tokens that structure turns (a model that opens a new turn has finished its
own), and every control token the chat template never writes (end-of-text and other markers
outside the conversation format; without a template, every control token). Control tokens the
template writes that are not turn structure (tool-call or channel markers) are output, and so are
the tokens of the reasoning and answer frames and the tool-call delimiters. EOS and the template's
end of turn always stop; a metadata end of turn or of message that is a frame's token or a
tool-call delimiter (an end of message that closes every span of a turn) stops only when the
template has no end of turn of its own. `AddBos` follows `tokenizer.ggml.add_bos_token` (default: true for `llama`).

## 4. llama2.c checkpoints

`loadLlama2C` reads the 7 int32 header (dim, hidden, layers, heads, kv heads, vocab, sequence
length), rejects implausible values, and checks that the file size equals what the header implies
before reading any weight (a negative vocab size means an untied classifier). The tokenizer is the
separate `tokenizer.bin` next to the checkpoint (or the path given). Stop token: BOS (1), as in
`llama3.cu`.

## 5. Host tensors and formats (`Tensors/`)

- `HostTensor(name, type, shape, storage)`: GGUF shape order (`[columns; rows; ...]`), row access
  as spans (`RowSpan`, `RowsSpan`), `Bytes` for tensors under 2 GiB, `AsSingles` for F32.
- `GgmlType` covers every type GGUF defines; `isKnown` is what the parser accepts, `isDecodable`
  what can be converted to F32 (F32, F16, BF16, Q4_0, Q8_0, Q4_K, Q6_K), `isNativeComputeType`
  what the backends consume directly (F32, F16, BF16, Q8_0, Q4_K, Q6_K).
- `TensorConversion.toComputeFormat` keeps native types as they are, converts Q4_0 to Q8_0 exactly
  (the values `(q - 8) * d` are representable with the same scale), decodes the other decodable
  types to F32 and rejects the rest (`NotSupportedException`). Vectors consumed element-wise (norms,
  biases, RoPE factors) are always F32.
- `Dequantize` decodes every supported block format to float32 (K-quant scales follow ggml's
  `get_scale_min_k4`); `Dequantize.element` decodes a single element of a Q8_0, Q4_K or Q6_K row
  with the same arithmetic as the block decoders.

## 6. Host model (`Model/HostModel.fs`)

`HostModel` holds the config, the token embedding (looked up on the host every token), the layers
(`HostAttention` with optional biases and QK norms; `HostFfn` with a `Dense` or `Moe` block), the
final norm, the classifier (`TiedEmbeddings` when it is the embedding object) and optional RoPE
frequency factors. A MoE expert is a row range of the stacked tensor viewed as 2-D.

### Encoders (`Model/EncoderModel.fs`, `Loading/EncoderLoader.fs`)

`EncoderLoader.load path` reads a bidirectional encoder of GGUF architecture `bert` (BERT and
XLM-RoBERTa conversions such as bge-m3) from its file or split files, its tensors mapped, into a
`LoadedEncoder`: name, source files and stamps (checked again at the end, as for decoders), the
`EncoderModel`, the tokenizer (`UnigramTokenizer`, vocabulary model `t5`, block 03), its
fingerprint, `AddBos` and `AddEos` (`tokenizer.ggml.add_bos_token`, default false, and
`add_eos_token`, default true, as llama.cpp reads them for unigram vocabularies, when the
vocabulary has the token) and the mappings. `EncoderLoader.isEncoder path` tells such
a file apart (false for a file that is not GGUF, is cut short or is damaged).

| `EncoderConfig` field | GGUF key |
|---|---|
| `Dim`, `HiddenDim`, `NumLayers`, `NumHeads` | `bert.embedding_length`, `feed_forward_length`, `block_count`, `attention.head_count` |
| `HeadDim` | `Dim / NumHeads` (at least one head, and it must divide) |
| `VocabSize`, `ContextLength` | rows of `token_embd.weight` (the vocabulary must have as many tokens) and of `position_embd.weight` |
| `NormEps` | `bert.attention.layer_norm_epsilon` (required) |
| `Pooling` | `bert.pooling_type` (required); an encoder embeds with CLS, mean or last-token pooling |

Tensors: `token_embd`, `position_embd`, the optional `token_types` (its row 0 is added), the
LayerNorm `token_embd_norm` (weight and bias), and per layer `attn_q`, `attn_k`, `attn_v`,
`attn_output` with biases, `attn_output_norm`, `ffn_up` and `ffn_down` with biases and
`layer_output_norm`. Matrices go through `TensorConversion.toComputeFormat` and vectors through
`toSingleVector`, as for decoders. Every tensor's shape is checked against the configuration
(`ModelValidation`: the projections Dim x Dim, `ffn_up` HiddenDim x Dim, `ffn_down` Dim x
HiddenDim, every bias and norm as long as its rows, the embedding tables Dim wide and decodable).
A causal `bert` (`bert.attention.causal` true), another architecture, a missing key or tensor, a
shape that disagrees and a bad configuration are refused.

## 7. Fingerprints (`Identity/Fingerprint.fs`)

A `Fingerprint` is a 128-bit XxHash128 value (printed as 32 hex digits) that names what is derived
from a model or a tokenizer: caches are stored under it and rebuilt when it changes. Every
fingerprint starts from a domain tag, so fingerprints of different kinds of content never meet.

- `Fingerprint.ofFiles paths parallelism`: the contents of files, in order (names and places do not
  count). A tree hash: each file is cut in 64 MiB leaves (`LeafBytes`, part of the definition)
  hashed in parallel, and the root hashes the file count, each file's length and the leaf hashes. It
  reads every byte once; a file that shrinks while it is read raises `IOException`. `ofFilesWith`
  builds the same tree over other leaf sizes.
- `Fingerprint.ofGgufTokenizer metadata`: every `tokenizer.` key and its typed value, in ordinal
  key order, except the chat templates (`tokenizer.chat_template` and `tokenizer.chat_template.*`),
  which shape prompts and not how text becomes tokens.
- `Fingerprint.ofLlama2cTokenizer bytes vocabSize`: a llama2.c `tokenizer.bin` and the vocabulary
  size a checkpoint reads of it (two checkpoints sharing the file but not the size tokenize
  differently).
- `Fingerprint.ofBytes domain bytes` and `Fingerprint.combine domain parts` for other content.

Fingerprints are stable across processes and machines; the tests pin the values of fixed inputs,
so a change of definition (which would orphan every cache) cannot go unnoticed.
