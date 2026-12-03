# Models, formats and loading

> Block on how a model file becomes a `LoadedModel` (or, for an encoder, a `LoadedEncoder`): file
> formats, memory mapping, split files, validation, the host tensor representation, the model
> configuration and fingerprints.
> Code: `src/Engine/Llama3.Core/{Storage,Tensors,Model,Formats,Identity,Loading}`.

## 1. Entry point (`Loading/`)

`Loading/ModelLoader.fs` holds the loaders, `Loading/LoadedModel.fs` what they return and take
(`LoadedModel`, `StopMetadata`, `LoadOptions`), `Loading/GgufConfig.fs` the configuration a GGUF
file describes and the tensor names it may use, `Loading/ModelValidation.fs` the shape checks, and
`Loading/EncoderLoader.fs` the encoders (section 6).

`ModelLoader.load path tokenizerPath options` picks the loader by content: a file that starts with
the GGUF magic goes to `loadGguf`; anything else must be a llama2.c checkpoint. The result is a
`LoadedModel`:

| Field | Meaning |
|---|---|
| `Name`, `SourcePath` | `general.name` (or the file name) and the path |
| `SourceFiles` | every file the weights and the tokenizer come from, full paths in order: the GGUF splits, or the llama2.c checkpoint and its tokenizer |
| `SourceStamps` | the size, modification time and sampled content of each source file (`FileStamp`, at most 3 MiB read per file), taken before the file is opened; loading raises `IOException` when a file no longer has its stamp at the end |
| `Model` | the `HostModel` (config, tensors per layer, embedding, classifier, RoPE factors) |
| `Tokenizer` | an `ITokenizer` (byte-level BPE for GGUF, SentencePiece for llama2.c) |
| `TokenizerFingerprint` | the tokenizer's fingerprint (section 7): GGUF tokenizer metadata, or the bytes of the llama2.c `tokenizer.bin` and the vocabulary size read of it (the file is read once, for both) |
| `Protocol`, `ProtocolError` | the chat protocol from `tokenizer.chat_template` (see [03](03-tokenization-and-chat.md)), or why the template could not be used |
| `AddBos` | prepend BOS to raw prompts |
| `AddEos` | append EOS to a text to embed (`tokenizer.ggml.add_eos_token`, when the tokenizer has an EOS) |
| `Pooling` | how an embedding model pools its hidden states (`<arch>.pooling_type`: 0 none, 1 mean, 2 CLS, 3 last token, 4 rank, llama.cpp's numbering; another value fails the load); `NoPooling` for generative models and llama2.c |
| `StopTokens` | sampling any of them ends generation |
| `Sampling` | the model's recommended sampling: `general.sampling.temp`, `top_k`, `top_p`, `min_p`, `penalty_repeat`, `penalty_last_n` (-1: the whole context) over `SamplingSettings.Default`; a key of another type is ignored |
| `Resources` | the file mappings that back the tensors; disposed after every consumer of the weights |

`LoadOptions` controls how payloads are brought in: `UseMmap` (map the files, the default),
`Populate` (fault every page in at load time) and `Concurrency` (reads in flight when not mapping,
and the parallelism used to populate a mapping).

## 2. Memory mapping (`Storage/MappedFile.fs`)

- `MappedFile` maps a whole file read-only. Tensors are views into it: `MappedStorage` slices the
  mapping with byref arithmetic from its base address (no pointer types), so a tensor can exceed 2
  GiB and nothing is copied. `ArrayStorage` is the managed alternative (buffered loading, converted
  tensors, tests) and `NativeStorage` the unmanaged one, for tensors past the largest managed array:
  memory from `Marshal.AllocHGlobal` owned by a `SafeHandle`, sliced by byref arithmetic from its
  address (`Writable` windows while it is filled, `Address` to page-lock it for a device), freed by
  `Dispose` or, if never disposed, when collected. `TensorStorages.allocate` picks an array when the
  length fits one and unmanaged memory otherwise; `writable` and `release` work on either.
- `Populate` faults the mapping in before inference, the equivalent of llama.cpp's `MAP_POPULATE`:
  64 MiB chunks in parallel with `madvise(MADV_POPULATE_READ)`; kernels without it fall back to
  touching one byte per page. Decoding then never stalls on page faults, and the pages stay shared
  with the OS page cache (a second process or run maps them for free).
- `Prefetch` asks for asynchronous readahead (`posix_madvise WILLNEED`); planning-only loads and
  encoders use it instead of populating.

## 3. GGUF (`Formats/Gguf.fs`)

`GgufFile.Open` parses the header, the metadata (`GgufValue`: integers, floats, booleans, strings
and arrays of each) and the tensor directory, and validates before allocating anything:

- every count and length is checked against the bytes left in the file (a huge string or array
  count is rejected instead of exhausting memory);
- at most 4 dimensions per tensor, checked element counts, only known `GgmlType`s;
- `general.alignment` must be a positive power of two; every tensor offset must be aligned and its
  data must lie inside the file; tensor data follows the directory's order, each payload padded to
  the alignment (an offset elsewhere would alias another tensor or leave a hole, as llama.cpp
  refuses too); a tensor's rows hold whole blocks of its type;
- a metadata key or a tensor name written twice is refused (as llama.cpp does);
- a string longer than the file or than an array can hold is refused;
- a truncated header raises `InvalidDataException`, like every other format error, and so does a
  required key read with `GetInt` or `GetString` that is missing or of another type.

`ReadTensor` and `ReadTensorAsync` read one payload with positional I/O (used when not mapping) into
`TensorStorages.allocate`, a managed array or, past the largest one, unmanaged memory, freed if the
read fails: `ReadTensor` fills 64 MiB windows of the storage, `ReadTensorAsync` reads an array in
place and unmanaged memory through a 64 MiB managed chunk. `ModelLoader.readTensors` adds each
unmanaged payload to the model's `Resources` as soon as its read completes (a load that fails later
frees it with the rest), and `ModelLoader.converted` keeps them exact through the load-time
conversions (an unmanaged original is freed once converted, an unmanaged result joins them).

### Split files

`ModelLoader.splitFilesStamped` follows llama.cpp's naming, `<prefix>-00001-of-0000N.gguf`, when the
first file declares `split.count > 1`. Opening any other part, missing a part, or a tensor name in
two parts (llama.cpp refuses it too) is an error. `tensorDirectory` locates every tensor the
configuration needs across the parts.

### Configuration (`GgufConfig.configOf`)

| `ModelConfig` field | GGUF key (prefixed by `general.architecture`) |
|---|---|
| `Architecture` | `general.architecture`: `llama`, `qwen2`, `qwen3`, `qwen3moe`, `inkling2` and `inkling2_loop` (both `Inkling2`) |
| `Dim`, `HiddenDim`, `NumLayers` | `embedding_length`, `feed_forward_length`, `block_count` |
| `NumHeads`, `NumKvHeads`, `HeadDim` | `attention.head_count`, `attention.head_count_kv`, `attention.key_length` (defaults: heads, dim / heads) |
| `VocabSize` | second dimension of `token_embd.weight`; for Inkling 2 `vocab_size_unpadded` (its embedding and classifier have padding rows past the vocabulary, and its tokenizer must have exactly that many tokens) |
| `ContextLength`, `RopeTheta`, `NormEps` | `context_length` (4096), `rope.freq_base` (10000), `attention.layer_norm_rms_epsilon` (1e-5) |
| `RopeMode` | `Interleaved` for llama and llama2.c, `NeoX` for the Qwen families (and Inkling 2, which has no RoPE and never reads it) |
| `RopeScaling` | `rope.scaling.type` (`none`, `linear` (default), `yarn`), `rope.scaling.factor` (or `rope.scale_linear`; 0 or absent: none), `rope.scaling.original_context_length` (else `context_length`), `rope.scaling.attn_factor`, `rope.scaling.yarn_ext_factor` (1 for YaRN, else 0), `rope.scaling.yarn_attn_factor`, `rope.scaling.yarn_beta_fast` (32) and `yarn_beta_slow` (1), as llama.cpp reads them; a scaling that changes nothing is `RopeScaling.None` (Inkling 2: always none) |
| `Moe` | `expert_count`, `expert_used_count`, `expert_feed_forward_length` (else the dense size), `expert_weights_norm` (default true; Inkling 2 always normalizes) |
| `Inkling` (Inkling 2 only, `InklingConfig`) | `attention.sliding_window_pattern` (one flag per layer, as booleans or integers) and `attention.sliding_window`, `attention.relative_length`, `attention.relative_extent`, `attention.qk_clip`, `attention.relative_clip`, `attention.log_scale_floor`, `attention.log_scale_alpha`, `shortconv.l_cache`, `attn_res.block_size`, `activation.situ_beta`, `activation.situ_linear_beta`, optional `final_logit_softcapping` and `expert_weights_scale`; for `inkling2_loop` the loop `loop.start`, `loop.end`, `loop.count`, `loop.gate_rank` and optional `loop.varying` (trained for a varying number of passes: one pass is then allowed; `loop.count` passes always run) |

Every integer key read through the per-layer reader (the head counts, `attention.key_length`,
`context_length`, `expert_count`, `expert_used_count`, `expert_feed_forward_length`,
`feed_forward_length`) may be one value or one value per layer: an array of another length than
`block_count` or a value that is not an integer is `InvalidDataException`, per-layer values that
differ are refused (`NotSupportedException`), and an integer that does not fit 32 bits is
`InvalidDataException` (so are `block_count`, `embedding_length`, `pooling_type`, the Inkling 2
keys, the integer sampling defaults and the encoder's keys); a missing `general.architecture`,
`block_count` or `embedding_length`, and a `pooling_type` outside 0 to 4, are `InvalidDataException`
too, and so is a token id key (BOS, EOS, end of turn, end of message, padding, unknown) that fits
neither a signed nor an unsigned 32-bit integer; a negative id or one past `Int32.MaxValue` (the -1
and 0xFFFFFFFF sentinels), or a value of another type, is no token. For Inkling 2, a missing Inkling
key, a missing `vocab_size_unpadded`, `vocab_size`, `expert_used_count`,
`expert_feed_forward_length` or `attention.layer_norm_rms_epsilon` (keys llama.cpp requires of it),
a `vocab_size` other than the embedding's rows or below the unpadded size, or a window pattern of
another length than the layers is `InvalidDataException`; window layers of another head size
(`attention.key_length_swa`, `attention.value_length_swa`, or `attention.value_length` different
from the head size) and multi-token-prediction layers (`nextn_predict_layers` above 0) are
`NotSupportedException`; `feed_forward_length` is optional (it has no dense FFN). For the other
architectures, what the shared decoder block does not implement is `NotSupportedException`: a RoPE
scaling type other than none, linear and yarn (longrope included),
`rope.scaling.yarn_log_multiplier` or `rope.scaling.alpha` other than 0, `rope.dimension_count` or
`attention.value_length` other than the head size, and an `attention.scale` other than 1 / sqrt(head
size).

`ModelConfig.Validate` rejects non-positive or inconsistent dimensions and an odd head size (RoPE;
not for Inkling 2), a RoPE base that is not finite and above 1, and a scaling whose scale, magnitude
or betas are not finite and positive, whose extrapolation factor is negative or whose original
context is negative. For Inkling 2 it also rejects any of: a non-positive window, relative length,
extent, log-scale floor or block size; clips, norm epsilon and SiTU betas that are not finite and
positive; a negative or non-finite log-scale alpha, expert weight scale or logit cap; convolutions
of fewer than 2 or more than 64 taps; no expert configuration; and a loop of fewer passes than two
(one when trained for a varying number), a gate rank that is not positive, or a core that does not
start after the first layer, is empty, ends past the layers or does not lie on residual-block
boundaries. These are `InvalidOperationException`.

### Tensors

Names follow llama.cpp: `token_embd.weight`, `output_norm.weight`, `output.weight` (absent when the
classifier is tied to the embedding), and per layer `blk.N.attn_norm`, `attn_q/k/v/output`,
`ffn_norm`, then either `ffn_gate/up/down` or the MoE set `ffn_gate_inp` (router) and
`ffn_gate_exps/ffn_up_exps/ffn_down_exps` (three-dimensional, one slice per expert). Every
architecture may carry `attn_q/k/v.bias`; `llama` adds `rope_freqs.weight`, `qwen3` and `qwen3moe`
the per-head `attn_q_norm`/`attn_k_norm` (`GgufConfig.tensorNames`, the tensors llama.cpp creates
for each that the forward pass applies). A file holding any tensor its architecture has no use for
(a bias the forward pass does not apply, a correction of another architecture, a layer past the
last) is refused with `InvalidDataException` naming it, instead of loading a model that skips a
weight.

Inkling 2 adds `token_embd_norm` and `output_res_query`, and per layer: `attn_norm` (window
layers) or `attn_q/k/v_inp_norm` (full-attention layers), `attn_q/k/v/output`, `attn_gate`,
`attn_q_clip`, `attn_sink_proj`, `attn_rel`, `attn_rel_bias` (distances by relative length: the
window on window layers, the extent on full-attention layers), `attn_rel_clip`,
`attn_k/v_conv`, `attn_post_conv`, `ffn_post_conv`, `attn_k/v_conv_proj` (full-attention layers),
`attn_res_query` (every layer but the first: one query on window layers, three on full-attention
layers), `ffn_res_query`, `ffn_norm`, `ffn_gate_inp`, optional `exp_probs_b`, the fused
`ffn_gate_up_exps` and `ffn_down_exps`, and in the loop's core `loop_msg_query` and the
controllers `loop_{q,k,v,ffn}_ctrl_{down,gain,forget}`.

Each tensor is taken out of the loaded set as it is converted, so converted originals become garbage
immediately. `ModelValidation.model` checks every tensor's shape against the configuration (for
Inkling 2 also that each layer has the norms and taps of its kind and the loop's gates exactly in
its core) and fails at load time instead of later on a device.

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
length), rejects implausible values (a vocabulary of `Int32.MinValue`, key/value heads that do
not divide the heads), and checks that
the file size equals what the header implies, computed in checked 64-bit arithmetic (sizes that
overflow are refused), before reading any weight (a negative vocab size means an untied
classifier). The tokenizer is the
separate `tokenizer.bin` next to the checkpoint (or the path given). Stop token: BOS (1), as in
`llama3.cu`.

## 5. Host tensors and formats (`Tensors/`)

- `HostTensor(name, type, shape, storage)`: GGUF shape order (`[columns; rows; ...]`; rows of 1 to
  `Int32.MaxValue` columns and at most `Int32.MaxValue` rows), row access as spans (`RowSpan`,
  `RowsSpan`), `Bytes` for tensors under 2 GiB, `AsSingles` for F32.
- `GgmlType` covers every type GGUF defines; `isKnown` is what the parser accepts, `isDecodable`
  what can be converted to F32 (F32, F16, BF16, Q4_0, Q5_0, Q8_0, Q4_K, Q6_K and the group formats),
  `isNativeComputeType` what the backends consume directly (all of them but Q4_0 and Q5_0).
  `groupFormat` maps the group formats to `Llama3.Simd.GroupFormat`: Q2_K, Q3_K, Q5_K, IQ4_NL,
  IQ4_XS, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M, Q4_1 and Q5_1, which every backend
  decodes with one shared description (block 05, section 2, and block 06).
- `TensorConversion.toComputeFormat` keeps native types as they are, converts Q4_0 and Q5_0 to Q8_0
  exactly (the values `(q - 8) * d` and `(q - 16) * d` are representable with the same scale),
  decodes the other decodable types to F32 and rejects the rest (`NotSupportedException`);
  conversions run row by row into `TensorStorages.allocate`, so neither side needs one span (a row
  longer than a span is refused). Vectors consumed element-wise (norms, biases, RoPE factors) are
  always F32.
- `Dequantize` decodes every supported block format to float32 (K-quant scales follow ggml's
  `get_scale_min_k4`); `Dequantize.element` decodes a single element of a Q8_0, Q4_K or Q6_K row
  with the same arithmetic as the block decoders. The group formats decode through
  `GroupDequantize` (`Tensors/GroupDequantize.fs`): reference decoders that follow each format's
  published dequantization step by step, one 32-element sub-block at a time (`subBlock`), so a unit
  decodes as its eight sub-blocks and an element alone as its sub-block (`element`). The IQ formats
  read the lattice tables of `Llama3.Simd.IqGridData`, the format constants ggml-common.h publishes;
  the eighth sign bit of IQ2 and IQ3 is computed (the parity of the other seven).

## 6. Host model (`Model/HostModel.fs`)

`HostModel` holds the config, the token embedding (looked up on the host every token), the layers
(`HostAttention` with optional biases and QK norms; `HostFfn` with a `Dense` or `Moe` block), the
final norm, the classifier (`TiedEmbeddings` when it is the embedding object) and optional RoPE
frequency factors. A MoE expert is a row range of the stacked tensor viewed as 2-D. An Inkling 2
model has no `Layers`; its `Inkling` (`HostInkling`) holds the embedding norm, the output query
and one `HostInklingLayer` per physical layer (`Tensors` lists its tensors), with
`HostInklingLoop` in the loop's core layers.

### Encoders (`Model/EncoderModel.fs`, `Loading/EncoderLoader.fs`)

`EncoderLoader.load path` reads a bidirectional encoder of GGUF architecture `bert` (BERT and
XLM-RoBERTa conversions such as bge-m3) from its file or split files, its tensors mapped and
prefetched (`UseMmap` without `Populate`, through the decoders' reader `ModelLoader.readTensors`),
into a `LoadedEncoder`: name, source files and stamps (checked again at the end, as for decoders),
the `EncoderModel`, the tokenizer (`UnigramTokenizer`, vocabulary model `t5`, block 03), its
fingerprint, `AddBos` and `AddEos` (`tokenizer.ggml.add_bos_token`, default false, and
`add_eos_token`, default true, as llama.cpp reads them for unigram vocabularies, when the vocabulary
has the token) and the mappings. `EncoderLoader.isEncoder path` tells such a file apart (false for a
file that is not GGUF, is cut short or is damaged).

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
