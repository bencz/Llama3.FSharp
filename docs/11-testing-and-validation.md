# Testing and validation

> Block on how correctness is established: the test projects and what each checks, the independent
> references they compare against, how GPUs and models are found, the ARM64 run and the RunPod
> pods. Code: `tests/`, `tools/`.

## 1. Projects

| Project | Content |
|---|---|
| `tests/CpuTests` | formats and dequantization, the instruction-set layer per family (span and weight kernels), the encoder kernels, the unigram tokenizer and the encoder, loader, runtime (sampler, planner and the KV pool, generation), the sequence engine, chat protocol, chat sessions and their files, Inkling 2 |
| `tests/CudaTests` | every GPU kernel against float64 or CPU references |
| `tests/KvTests` | `Llama3.Kv`: unit tests and model-based random tests against a simulated device |
| `tests/StorageTests` | `Llama3.Storage`: the journal (round trips, crashes, corruption, concurrency), sealed headers (their on-disk layout; recognized only whole: every byte flipped, another magic, a short span), files written through a temporary one (whole or untouched, no temporary left by a failure or by a replacement, crash leftovers swept, one file's leftovers alone) and the file helpers |
| `tests/MindTests` | `Llama3.Mind`: names, the episode and Shown codecs, minds on disk, decisions, the episode table and recall, model fingerprints, token views, events, the conversation; the cost ruler of the CLI |
| `tests/NumericalParityTests` | end to end against `llama3.cu`'s golden output, the NumPy reference and the float64 reference model; every placement (models load with a KV pool of one context, so test processes share the GPU) |
| `tests/Shared` | linked into the projects (not referenced): `TestFiles` (temporary directories) and `TestWaits` (bounded waits), which depend on nothing of the engine (the storage tests link them too); `TestSupport`, `BackendContracts` (the calls every backend refuses, and accepts at the limits, the same way), `ReferenceModel`, `GgufWriter`, `SyntheticEncoder`, `SyntheticInkling` |

All use xUnit v3 on Microsoft.Testing.Platform (`dotnet test --solution Llama3.FSharp.slnx -c
Release`). `NumericalParityTests` disables test parallelization (large models, one GPU).

## 2. Prerequisites and skipping

- `TestSupport.repoRoot` finds the directory containing `Llama3.FSharp.slnx`; the llama2.c golden
  checkpoint and tokenizer are in `models/`.
- GGUF models are looked up in `$LLAMA3_MODELS_DIR` or `~/models` (for example
  `Qwen3-0.6B-F32.gguf`, `Qwen3-0.6B-Q8_0.gguf`, the Qwen3-30B-A3B MoE).
- A missing GPU or model skips the test (`skipUnavailable`); with `LLAMA3_REQUIRE_ALL=1` it fails.
- `LLAMA3_SLOW_TESTS=1` enables the end-to-end MoE test and the Inkling-2-Mini test
  (`Inkling-2-Mini-Q8_0.gguf`, 28 GB). The slow tier's models and the streamed layer of 2.4 GB do
  not share one GPU with another test process: the slow tier runs with
  `--max-parallel-test-modules 1`.
- "Bit for bit" below means float values compared by their bits (`TestSupport.assertSameBits` for
  arrays, `TestSupport.sameBits` where a thread cannot assert): -0 and +0 differ and NaNs match
  only with the same payload, where float equality (`=`, `SequenceEqual`, `Assert.Equal`) treats
  -0 and +0 as equal and NaN by its own rule. `SimdTests` checks the helper and its message.
- Every wait on a thread or task a test starts is bounded, through `TestWaits` (at most
  `Patience`, two minutes) or inside a body run by `TestWaits.within`: a hang fails the test,
  naming what never finished, instead of stopping the run; `FileTests` checks that a hang fails
  and that a failure inside a task propagates.

## 3. Independent references

- **Golden output:** `stories15M` must reproduce `llama3.cu`'s output byte for byte in seven
  configurations: CPU, CPU portable kernels, GPU, hybrid 3+3, KV on the host, every layer streaming
  on the GPU and a hybrid plan with the first layer resident beside streamed ones (the smallest
  budgets giving each, found by bisection over the planner). CPU and GPU logits must agree at every
  position.
- **NumPy float64 reference** (`tools/reference/qwen3_reference.py`): a Qwen3 forward pass with its
  own GGUF reader (F32 and Q8_0 weights) and Hugging Face semantics (`rotate_half`), sharing no code
  with the engine. Its outputs are stored in `tests/NumericalParityTests/data` (with `--embed` it
  regenerates its embedding file from that file's own texts and tokens): for Qwen3-0.6B F32 the
  engine must match the top-1 token at every position and the top-10 logits within 2e-3 on CPU, GPU
  and hybrid; for Qwen3-Embedding-0.6B Q8_0 (`--embed`: the last token's normalized hidden state at
  unit length) the tokens of three texts (English, Portuguese, Chinese with symbols) and every
  component within 1e-6 on the exact CPU path, 5e-3 with int8 activations, 1e-3 on GPU and hybrid
  with float activations and 5e-3 on the GPU with int8 activations.
- **NumPy float64 Inkling 2 reference** (`tools/reference/inkling2_reference.py`): the forward pass
  of `inkling2` and `inkling2_loop` written from the model definition, with qwen3_reference's GGUF
  reader (one expert sliced out of a stacked tensor at a time), sharing no code with the engine. For
  Inkling-2-Mini Q8_0 its top-10 logits of five positions are in
  `tests/NumericalParityTests/data/inkling2-mini-reference.json`: the engine must match the top-1
  token and the top-10 logits within 5e-3 on the exact CPU path and 0.1 with int8 activations, and
  answer a question in chat, ending with its own end of turn. With `--all` it writes every logit of
  every position: `tests/CpuTests/data/inkling2-synthetic.json` holds them for the two synthetic
  Q8_0 models of `tests/Shared/SyntheticInkling.fs` (eight layers, with and without the loop, whose
  core spans two residual blocks: window and full-attention layers, a sequence of 14 tokens across
  the window of 6, the relative extent of 5 and the log-scale floor of 4), with the SHA-256 of each
  file, which the tests check before comparing. It is regenerated by writing the two files with
  `SyntheticInkling.write` (seed 2026, Q8_0, stems `plain` and `looped`), running the reference from
  `tools/reference` with `--all` on each over the tokens the golden stores for it, and storing each
  model's hash, tokens and logits (rounded to 7 decimals) under `models.plain` and `models.looped`.
- **float64 reference model** (`tests/Shared/ReferenceModel.fs`): synthetic dense and MoE models and
  a forward pass written from the model definition (pre-norm decoder, GQA, RoPE in both modes, QK
  norm, SwiGLU, softmax then top-k then renormalized MoE routing).
- **gguf-py's dequantizers** (`tools/reference/group_formats_reference.py`, run with a llama.cpp
  checkout): for each group format and for Q5_0, the first and last rows of one real tensor of the
  Qwen3-0.6B quantizations under `matrix/` and `matrix2/` dequantized by llama.cpp's NumPy code;
  `tests/CpuTests/data/group_formats.json` keeps their SHA-256 and sums, which the reference
  decoders must give; Q5_0 converted to Q8_0 decodes to the same floats as Q5_0, on that real tensor
  and on random blocks with every fifth-bit pattern. The IQ tables are compared with the checkout's
  `ggml-common.h` (`$LLAMA3_LLAMACPP_DIR`, else a sibling `llama.cpp-v*` directory; skipped without
  one).
- **NumPy float64 encoder reference** (`tools/reference/bert_reference.py`): a forward pass of GGUF
  `bert` encoders written from the Hugging Face BERT definition (exact erf GELU, CLS pooling), with
  qwen3_reference's GGUF reader (F32, F16 and Q8_0). For bge-m3 Q8_0 the engine must embed six
  texts (English, Portuguese, Chinese, Arabic, full-width forms, the empty text) within 1e-6 on the
  exact path and 3e-3 with int8 activations; `tests/NumericalParityTests/data` keeps its
  embeddings and the ids `llama-tokenize --no-parse-special --no-escape` gives for 201 texts (scripts, compatibility
  forms the character map folds, runs of spaces, tabs and newlines, controls, emoji, rare
  characters, random mixtures), which the unigram tokenizer must give too.
- **float64 encoder reference** (`tests/Shared/SyntheticEncoder.fs`): synthetic unigram
  vocabularies, precompiled character maps built as SentencePiece lays them out (XOR-compressed
  double array in whole 256-unit blocks), synthetic `bert` encoders (single or split files, two
  token types or one stored as a vector) and their forward pass written from the definition, with
  an erf far more exact than the 2e-7 the tests allow. `tests/CpuTests/data/unigram-llama-ids.json`
  holds the ids `llama-tokenize --no-parse-special --no-escape` gives for 300 texts over its oracle
  vocabulary (user-defined pieces, one a prefix of another, and a character map), in the four
  combinations of the space flags.

## 4. What is checked

- **Batches:** three sequences (prompts of 5, 9 and 2 tokens, then 4 decoded tokens each) compute
  the same logits alone (one token per step, their own block tables) and batched (every prompt in
  one step, then one row per sequence per decode step, over other, shuffled blocks, with key
  summaries), bit for bit on every placement (CPU with the exact and the integer paths, GPU, split
  parts, KV on the host, two-GPU pipeline), dense and MoE; the key summaries of every block the
  batch wrote match a recount of the pool's keys. Steps whose slots, lengths, tables or sampled
  rows could touch another sequence's KV are rejected.
- **Placements:** synthetic dense and MoE models (Q8_0 and Q4_K) against the float64 reference under
  nine placements: CPU, GPU, attention on the GPU with the FFN on the CPU and the reverse,
  alternating layers, KV on the host, streaming, a two-GPU pipeline, and attention and FFN of one
  layer on different GPUs. Two-GPU cases run on one card through two independent CUDA contexts.
  Architecture variants (Llama 3.1 with interleaved RoPE and frequency factors; Qwen2 with QKV bias
  and a tied classifier; models whose streamed layers wrap around the two slots) on CPU, GPU, split
  and streamed placements.
- **Inkling 2** (`InklingTests`):
  - Loading: every hyper-parameter and tensor of both synthetic files (the configuration, the layer
    visits of the loop, the unpadded vocabulary); the encodings llama.cpp also takes (the window
    pattern as integers, per-layer counts as arrays, no dense FFN size, an equal window head size);
    a loop trained for a varying number of passes run with one, which computes the same bits as the
    same tensors written as a plain `inkling2` file. Refused: one pass of a loop not trained for it,
    layers of different head counts, a per-layer array of another depth, a count, the layer count,
    the width, the pooling type, a sampling default or a token id (EOS, end of turn) past 32 bits (a
    BOS or EOS outside the vocabulary, 0xFFFFFFFF included, loads as no token), a missing layer
    count or architecture, an unknown pooling type or one that is not an integer, a metadata key or
    a tensor written twice (a sampling default of another type is loaded as no default), window
    layers of another head size, multi-token-prediction layers, a SiTU linear cap of 0, a tokenizer
    past the unpadded vocabulary, a window pattern of another depth, a missing required key (an
    Inkling key, `expert_used_count`, the norm epsilon, the expert size), a padded vocabulary other
    than the embedding's rows, a relative bias of the wrong extent, a missing loop gate, a
    full-attention layer without its input norms, convolutions of one tap, a negative log-scale
    alpha, a loop core off the residual blocks or past the layers, a wrong number of depth queries,
    a loop gate of another rank.
  - The decoder: within 1e-3 of the reference at every position (top-1 equal); bit for bit the
    same in one step, one token per step and random chunks, on the exact and the integer paths;
    three sequences sharing steps of uneven chunks (one decoding) compute what each computes alone;
    a checkpoint copied at position 20 continues the original and a fork over shared blocks; a reset
    slot computes what a fresh one does; resuming at the right position from another sequence's
    state changes the result, and from a slot whose history ends at another position is refused;
    copies of one call run in order (a chain of four); state copies, rows with slots out of range,
    rows of one slot with two block tables, and checkpoints into a slot the step computes in, into
    one slot twice, after rows out of order or outside the step are refused, and a checkpoint
    written in a step resumes to the logits the step gave; steps of four sequences, plain and
    looped, exact and integer, allocate nothing in steady state (one thread, three windows of eight
    steps).
  - Through the engine: steps of three rows give the logits and the pooled hidden state of one
    wide step, exact and integer (unit length); five conversations at once, half of them background
    work, give what each gives alone, with steps wider than every prompt and room for all (every
    first turn resumes from the system prompt's checkpoint, written in the middle of a chunk) and
    with steps of three rows in one context (preemptions happen); a background sequence held by its
    hook while an urgent one arrives gives way (with two slots it gives its checkpoint's slot and
    keeps its live state, feeding its prompt once; with one its session gives the slot and it feeds
    its prompt again) and continues exactly; a background sequence that loses blocks to an urgent one
    continues exactly; a prompt of 30 or 32 tokens leaves a checkpoint at 28, where the same prompt
    resumes, in steps of six rows and in one step; a request no slot can be found for fails with
    `KvPoolExhaustedException` and leaves the session that holds the slot intact; the plan is
    CPU-only with a note in another mode, and a state slot count of 0, a block size that is not a
    power of two and empty steps are refused; session files, enabling the profile and adding an
    observer are refused, and the model serves after.
- **KV pool planning:** the pool is one context when some layer keeps its keys and values in host
  memory or a GPU has no room beyond the plan; on one GPU and on two, it fits every budget and one
  block more would not fit one of them; a given size is kept in whole blocks and one smaller than a
  context is refused; a step's limits sample every row and hold the tables of as many contexts. The
  memory estimate pads every part, the workspace and the output to the device's granularity (a
  packed part never below its tensors aligned nor a granularity above them), the int8 rows and the
  format tables each one padded allocation only when the device has them, the keys and values
  unpadded per layer, a finer granularity never counting more, a granularity that is not positive
  refused; packed layouts align every tensor in order (none, one byte, sizes around the alignment,
  an empty one); a resident layer source whose third part fails to load releases the two parts
  loaded (their owners) before the error, and one loaded whole disposes each owner once.
- **Loader:** the GGUF writer serializes synthetic models with a tokenizer and a ChatML-style
  template (generation prompt, reasoning, a thinking toggle) whose end of turn must be discovered,
  as single files and as three-way splits; mapped and buffered loading must give identical payloads
  and the reference logits, and a split whose parts repeat a tensor is refused. Malformed files
  (huge strings or arrays, a string inside a sparse 3 GiB file but longer than an array, bad
  alignment, unknown types, truncation, data past the end, rows that split a block, two tensors over
  the same bytes, a hole between tensors, data out of the directory's order) must be rejected, and
  data in order with padding after an unaligned payload is read. Synthetic Llama (correction
  factors), Qwen2 (biases) and Qwen3 (q/k norms, with and without biases) files load with what they
  hold; a tensor the architecture does not use (Llama output and FFN biases, Qwen3 rope_freqs and
  output bias, Qwen2 norms, a router in a dense model, a layer past the last) refuses the file,
  naming it. RoPE scaling: YaRN's correction dimensions (three geometries, Qwen3 128K among them)
  and magnitude are llama.cpp's float32 values, its frequencies keep, blend and divide the pairs as
  the ramp says, linear divides every pair; scaling keys load as llama.cpp reads them (YaRN, linear,
  the old linear key, none whatever the factor, a factor of 1, an attention factor) and longrope, an
  unknown type, a YaRN log multiplier, NTK alpha, a partial rotation, values of another width and
  another attention scale are refused; linear and YaRN models through a GGUF match the float64
  reference written from llama.cpp's rope_yarn, and differ from the plain model. Per-layer counts
  (head counts, FFN and expert sizes) stored as uniform arrays load as the scalars do, dense and
  MoE; arrays of another depth, empty ones, layers that differ and values past 32 bits are refused.
  llama2.c headers with a vocabulary of `Int32.MinValue` or sizes past 64 bits (a layers' product
  that wraps to a small size included) or more key/value heads than heads are refused as no
  checkpoint; tensors past the largest managed array, from sparse files (rows marked at the start,
  across byte 2^31 and at the end): read without mapping (synchronously, asynchronously and by
  `readTensors`, which owns them) into unmanaged memory equal to the mapping and refusing reads once
  freed, and a Q4_0 tensor converted to a Q8_0 one past the largest array, every checked row
  decoding to the source's values; those reads failing (a file cut inside the payload after it was
  opened, a cancelled read, a buffered load whose later read fails, which leaves the payload it
  completed among the resources); unmanaged storage reading what it holds and refusing ranges
  outside it, a disposed storage and an empty one; host tensors refuse rows past an int32 and empty
  ones; a single sequence over a pool larger than its block table stops at the table's capacity,
  naming it.
- **Seeded generator** (`KernelTests`): `SplitMix64` gives the reference sequence for seed 0, draws
  stay in their range and cover it evenly, a shuffle is a permutation, empty and overflowing ranges
  are refused, and a draw at the top of 2^64 (a seed found by inverting the output function) is
  rejected for every bound, the next one taken.
- **Sampler** (`RuntimeTests`): greedy ties go to the lowest index and NaN ranks below every number
  (an empty row refused); top-k 1 and top-p near 0 give the argmax; tied logits (300 of them, two
  values) give the lowest id under top-k 1, top-k with a tiny top-p, a tiny top-p alone and a top-k
  past the ties, for 20 seeds each (a lower admitted logit among them), a top-k boundary among ties
  with a better logit last keeps the lowest tied ids, and -0 ties +0; NaN logits are never drawn on
  any path (a row of them gives its argmax), infinite logits are drawn equally and alone, and a
  top-p of 0 on a flat row keeps the most likely token; seeded runs repeat; the repetition penalty
  demotes recent tokens, and over growing histories (one token or several at a time, another history
  now and then, the same list cut short and drawn from, cut and grown past its old length, windows
  of 1 to the whole history) its penalized logits equal a fresh count of the window; top-p without
  top-k keeps the nucleus of the whole distribution (a token the pre-filter keeps but a nucleus
  measured on the survivors would drop is drawn at its rate); every invalid setting (NaN, infinite,
  negative, out of range) is refused naming its field, and a temperature whose inverse is infinite
  gives the argmax on every path; invalid `general.sampling.*` values keep the generic defaults and
  are reported (`LoaderTests`).
- **Tokenizer:** byte-level BPE ids identical to `llama-tokenize` (accents, CJK, emoji, digits,
  contractions, special tokens); special-token markup in user text is never a control token. The
  o200k pre-tokenizer (`inkling2`) gives the ids the model's own tokenizer (Hugging Face
  `tokenizers` on its `tokenizer.json`) gives for the 468 texts of
  `tests/CpuTests/data/inkling2-hf-ids.json` (contractions in every case, cased runs of non-ASCII
  letters, titlecase and modifier letters, combining marks, supplementary-plane letters of either
  case, marks and digits, digit runs, slashes and newlines, whitespace runs, scripts, emoji, random
  mixtures), and every text decodes back exactly; its pieces are those the models' own
  pre-tokenizer gives for the 313 texts of `tests/CpuTests/data/o200k-pieces.json`, dense in
  supplementary-plane characters of every category (cased and modifier letters, marks, digits,
  letter and other numbers, punctuation, symbols, private use, format); a lone surrogate is cut as
  U+FFFD is, and the `default` cascade's three-digit groups leave a run of supplementary digits
  whole. Pre-tokenizers are named by
  `tokenizer.ggml.pre`: `inkling2` ignores merges, `gpt-4o` applies them with the same pattern,
  `minerva-7b` takes StarCoder's patterns (llama.cpp's names), and an unknown name (`minerva`
  included) raises `NotSupportedException`.
- **Chat protocol** (`ProtocolTests`, data in `tests/CpuTests/data`): the Jinja interpreter renders
  every case of `jinja-cases.json` (whitespace control, raw blocks, loops and per-iteration scope,
  namespaces, macros, filters, tests, string methods, slicing, operators, literals, dictionary keys,
  printf formatting, tojson, strftime, errors; stable sorts reversed or not, blank lines of Unicode
  spaces before a tag, DEL under `ensure_ascii`, `int` and `float` of texts with signs, prefixes,
  bases 0 to 36, misplaced and doubled underscores, the int64 limits and floats, decimal digits and
  spaces of other scripts, ASCII controls and NUL, a base-0 decimal with a leading zero past 2^53,
  radix literals with single, doubled and trailing underscores and ending at the base's digits,
  decimal literals with leading zeros, repetitions of nothing and by zero or less, a boolean
  `tojson` indent, literals in every base) exactly as jinja2 configured like Hugging Face's
  `apply_chat_template` does; the chat templates of Qwen3 (0.6B and 4B-2507), Qwen2.5, Llama 3.2,
  Gemma 3 and Inkling 2 render every scenario of `protocol-scenarios.json` to the SHA-256 that
  jinja2 produced (`protocol-goldens.txt`, keyed by template hash; templates that raise must raise);
  the discovered end of turn, reasoning and answer frames, structure, tool-call tokens and thinking
  toggle are the expected ones per family (Inkling's turns of framed messages with no generation
  prompt included); on synthetic templates an assistant header is never taken for a reasoning frame,
  the outermost tool-call pair is chosen, a reasoning opener written only by the generation prompt
  is discovered, turns of framed messages are discovered with and without a generation prompt (a
  header the model writes again between its messages is part of a frame and never a stop) and when
  the template closes the conversation differently when nothing follows, and the stop set holds
  exactly the end of turn, the turn structure and the control tokens the template never writes; a
  metadata end of turn or of message inside a frame does not stop while the template has its own end
  of turn and stops when it has none, EOS always stops, and the generation prompt's bound is its
  UTF-8 length (Qwen3's, its thinking-off prompt); frames are refused when text stands on either
  side of the reasoning or between a frame's tokens, when opening and closing are equal, when the
  opening is the answer's, when a frame holds a token only a user turn writes or the end of turn,
  and when an answer's closing would hold the end of turn (whose tokens then still stop or stay out
  of the structure, a token the model writes in its turn never being structure, frame or not); the
  stop tokens of each family include its end-of-turn and end-of-text tokens (and Llama's end of
  message) and exclude the frames and delimiters (Inkling's end of message among them); the frame
  reader drops completed frames and outputs everything else in order (partial frames, a frame a
  longer one extends, single-token frames, no frames, a shared closing frame by channel, held tokens
  at the end) and allocates nothing per token; ranges the model wrote as control tokens render as
  control tokens again; message content holding control-token markup yields the same control tokens
  as plain content, also after the template splits and strips it; the encoding equals tokenizing the
  rendered text with specials when the content holds no markup; provenance survives slicing,
  splitting, trimming and concatenation, and every derived value (dictionary keys, formatting
  arguments, fill characters, clock formats, namespaces, reversed slices) keeps data as data;
  hostile templates (deep nesting, nesting limits that compound through macros and blocks,
  self-referencing namespaces, oversized literals in every base and ranges, integer overflow, `int`
  of texts and floats past int64 and of infinity, repetitions past the largest array or string
  (failing before allocating), indents past 32 bits, runaway recursion) fail with
  `TemplateException`, also on a thread with a small stack, and string building stays linear.
- **Inkling 2 on the GPU:** the decoder on a CUDA backend within 1e-3 of the float64 reference at
  every position of both synthetic models with the same top-1, the same bits whatever the split into
  steps, and the facade planning the model whole on the GPU with the same logits on the float path;
  the same with the experts of every other layer, and of every layer, on the host's CPU backend. By
  default the facade's GPU (with dp4a) computes with int8 activations, named by the engine's
  numerics key, at every position within 1e-5 of the CPU's integer path on the plain model and 5e-2
  on the looped one (whose integer path is itself more than the logits away from the exact one);
  that key names the host's mode only when experts it runs take int8 activations and the GPU's only
  when a product it computes does (experts placed on the host excluded), each under its own policy.
  Inkling-2-Mini against the NumPy reference also runs on a GPU on the float path, whole or with the
  experts that do not fit on the exact CPU path, and is planned under a 3000 MB budget as the hybrid
  split (experts on the CPU, the GPU's bytes within its budget, a note) and refused in GpuOnly
  without the CPU fallback.
- **Inkling operations:** the short convolution called alone against its definition computed in
  the test (two sequences, one resuming from its slot's history, a checkpoint into a third slot,
  then every slot's history), a history past its slot refused, state slots copied, cleared and
  copied onto themselves with slots outside refused, row copies with offsets and row clears with
  mismatched widths and ranges outside either buffer refused, and the depth mixture's stacked
  states past the stack or closer than a state's rows refused.
- **CPU kernels:** two steps at once on one backend or `InklingOperations` (paged attention, RoPE,
  the mixture over the depth, the relative attention, each call with its own inputs, and its outputs
  poisoned or, for RoPE, its inputs uploaded again before each call) are refused as reentrancy,
  every call that runs gives the bits it gives alone, and a refused or failed call (a buffer of no
  CPU backend) leaves the job state free, the next call giving the same bits; the relative attention
  refuses rows without positions or table offsets. The autotuned kernels give the bits of the
  preferred family for F32, Q4_K, Q6_K, Q8_0 and Q5_K products with 1, 3 and 4 threads (meaningful
  where the CPU has more than one vector family); a product over a buffer wider than its weight,
  whose other columns hold huge values and NaN while its own hold outliers, gives the bits of a
  buffer of the weight's width, alone and in a batch with a full-width product in either order.
  Every ISA available on the machine against exact references; single elements decoded alone equal
  the full decoder; dominant outliers leave their block (two comparable outliers in one block both
  leave) and the corrected integer dot follows the float dot on every ISA and format; Q8_0 panels
  equal to the definition (each block's exact integer sum, then an FMA in block order) bit for bit
  on every ISA, for 1 to 16 weight rows, 0 to 9 activation rows from an offset, block counts around
  the chunks of 16 (0 to 50), packed and strided rows, weights of -128 and 127 against activations
  of +-127, writing nothing past their results, and the single-row dot the same value; panels and
  dots refusing heights outside 1 to 16, short weights, short strides, rows outside the activation
  array, short activations, short results and block counts whose byte counts wrap in 32 bits, before
  writing anything; activation quantization equal to its definition (half away from zero with exact
  ties, scales, the 16- and 32-element sums plain and scaled, with outliers, NaN, infinity and
  blocks too small for a finite inverse scale); a batch of products over distinct inputs (Q8_0, Q4_K
  and F32), quantized on the pool, then a larger one that grows the quantized rows, equal to each
  input row's single-row dots; multi-row Q4_K and Q6_K dots equal to the single-row dots bit for bit
  for every ISA, row count and offset; the group formats: each a ggml type of the same geometry, the
  engine's unpacking equal to the reference decoders bit for bit (random units, all zero and all one
  bits, whose NaN scales give NaN, its sign the machine's) and every element decoded alone equal to
  its value in the row, the group sums of every ISA exact (random values, +-127, zeros, tails of one
  to three groups below and past the 4-group and 16-group steps) with partial groups, short
  activations and short sums refused, every ISA's dot equal to the documented chain computed in the
  test and within 1e-5 of the float64 dot of the decoded weights, multi-row dots equal to the
  single-row dots without writing past their rows, the backend's integer path (with two planted
  outliers) within 2% of the exact path, and short rows, short activations, wrapping unit counts and
  short units refused; matrix products split over activation rows, with outliers planted in some
  rows, equal to the single-row dots; the exact path of Q8_0, Q4_K, Q6_K and F16 over more
  activation rows than a tile holds, on one thread (several tiles per chunk) and on four, equal to
  the single-row float dots bit for bit; every lane width of the half decoder (Vector, 128, 256 and
  512 bits) equal to the scalar decoder for all 65536 halves; Hamming distances over transposed
  eight-row blocks exact on every ISA (one word to 40, across the byte sums' flush, zeros, ones and
  random bits) and wrong lengths refused before anything is written; BF16 rows, the worker pool
  (thousands of back-to-back jobs, failure propagation), MoE routing with NaN logits and with
  infinite ones (shared probability, normalized or not); the expert dispatch (its ordered events
  against the definition: entries grouped by expert, rows in order, slots in expert order, each
  chunk run before the next, a partial last chunk or none, no rows, a full step, steps one after
  another; an expert outside the count, too many rows and too few chosen experts refused) and the
  biased sigmoid routing (the bias ordering, ties, NaN, normalized and scaled weights, over scratch
  a previous row left).
- **Host pool and admission:** callers of three priorities queued lowest first are admitted highest
  first; callers of one priority in arrival order, a caller that returns at once going behind them;
  a waiter whose priority is raised moves ahead, and an interrupted waiter leaves its queue and lets
  the next go; after an interactive job a background waiter waits out the reservation unless the
  turn comes back first; callers of three priorities alternating across reservations of 30 us finish
  thousands of jobs without a stall; loans are counted and a loan never made is refused; a loan to a
  thread waiting for a lock passes on to the lock's holder; a `PriorityLock` refuses reentry, and a
  holder that leaves and comes back while a turn waits gets the turn's loan again; chunk claims
  split by node in proportion to the weights, take a node's own range first, steal the rest in node
  order and give each chunk once, also to eight concurrent claimers; workers spread over nodes in
  proportion to their cores (16 cores and one core: 32 and 2 workers); pools of two and three
  simulated nodes run every chunk of thousands of jobs once; NUMA nodes are read from a built sysfs
  as their allowed CPUs and one per allowed physical core (the lowest allowed sibling, also when
  only second siblings are allowed); an affinity mask selects exactly its CPUs and restricting a
  thread to one CPU moves it there; a job uses at most its participants; six callers of mixed
  priorities sharing a pool never run two jobs at once, survive failing jobs, and a chunk that runs
  a job on its own pool is refused; a turn waiting for a `PriorityLock` that background work holds
  lends it its priority until the holder leaves; scopes nest and restore and invalid priorities are
  refused. Every test that could block fails within `TestWaits.Patience` instead of hanging when the
  protocol deadlocks.
- **CPU paths against each other** (NumericalParityTests): on Qwen3-0.6B Q8_0 the GPU matches the
  exact CPU path within 1e-3 relative error at every position, and the integer path stays within the
  bound of section 8. With int8 activations on both devices, the GPU is closer to the CPU's integer
  path at position 0 (no attention over earlier positions) than half the CPU's distance to the exact
  path, stays within 5e-2 of the exact path at every position with a mean error below 1.25 times the
  CPU's integer path, and picks the CPU's top-1 token; the engines' numerics keys of the GPU on the
  float and integer paths, the integer CPU path and a split plan computing int8 on both differ, and
  the float GPU key equals the exact CPU's. Nine Qwen3-0.6B quantizations that together hold every
  group format (Q5_K_M, IQ4_XS, IQ4_NL, Q3_K_M, Q2_K, IQ3_XXS, IQ2_M, IQ2_XS, UD-IQ1_S) go through
  the same paths: the GPU within 1e-3 of the exact path with float activations and within the
  integer path's bounds with its default int8 ones, the integer path within a bound per file of the
  exact one with a least count of equal top-1 tokens, and the exact path's top-1 equal to the F32
  reference's at a least share of positions, each bound set per file and lower for fewer bits (a
  1-bit model amplifies the int8 rounding chaotically). The smallest GPU budget the planner accepts
  for the Q2_K file streams every layer through the slots (no group-format weight resident, the grid
  table uploaded by the first product) and matches the exact path within 1e-3 with float
  activations.
- **Steady state:** on the CPU (exact and integer paths, dense and MoE), forward passes with and
  without logits and chat sampling with a repetition penalty allocate nothing: one thread runs every
  chunk on the calling thread and, after a warm-up past the repetition window and the first
  attention on the worker pool, five consecutive windows of 64 steps must each allocate zero
  bytes.
- **Recorded regions** (`RecordingTests`, over a CPU backend that records as a device queue does:
  operations queued with copies of their array arguments, host operations refused while recording,
  its generation, failures of its next recordings at their k-th operation and failures to start a
  recording set by the test): synthetic dense models with one layer on the CPU (two regions, the
  output in the second) and a MoE (each attention and the output alone) give, recording, the logits
  of plain steps bit for bit, and the KV pools with their key summaries right after a prompt step
  across a block boundary, over prompts in steps of several rows, decoding with and without logits,
  steps of four rows sampling one and then all four, two sequences side by side over other block
  tables and offsets in steps of one shape, and a mean-pooled embedding (steps of hidden states);
  recordings that fail to start, are interrupted midway or fail otherwise are aborted and retried; a
  shape whose recordings always fail gives up after three for good, the shapes outnumbering what the
  table keeps included; a new generation drops the stale recordings (none replayed) and makes them
  again; one recording per region evicts in turn and the shapes known stay within four times what
  the recordings hold; lowering the limit keeps the most recently used, lowering it to none releases
  them all, and a negative one is refused; a profile or an observer of hidden states runs plain. On
  the GPU (`CudaKernelTests`): a recorded span (an int8 Q8_0 product, an F32 product, an addition)
  runs nothing until replayed and then gives, replay after replay, the bits of direct launches; a
  download or a wait while recording is refused and the aborted recording leaves the backend
  working; a growth of the int8 rows raises the generation; a disposed recording refuses to replay;
  engines of int8 Q4_K and F32 layers split between the GPU and the CPU give, recording CUDA graphs,
  the bits of plain engines over the same steps, a growth of the int8 rows between two steps
  included; four consecutive windows of eight replayed decoding steps each allocate nothing on the
  host; streamed layers are never recorded (only the output stage).
- **GPU kernels:** against float64 or the CPU backend, over several rows per call: every storage
  format including BF16 and the fourteen group formats (rows of seven blocks for the 32-element
  ones), shapes with row tails, Q8_0 block tails, IQ4_NL rows shorter than a warp's eight blocks and
  rows beyond shared memory; uploads that never read the host array after they return and never wait
  for the kernels ahead (one array rewritten after each of 1200 uploads queued behind 300 large
  kernels, on a backend whose ring wraps; an upload larger than the ring; one larger than the ring
  ever grows; indices); Q8_0, Q4_K and Q6_K products with int8 activations (rows of 288 or 256, 4096
  and 14336 columns, the last staged fewer rows than four per pass; eleven activation rows and a
  batch of six, passes of four, three and two, dominant outliers at every place of a pass; an odd
  count of weight rows beyond one sweep of the grid) within 1e-5 of the CPU's integer path and 2e-2
  of the exact one, every row alone equal bit for bit to the same row in the batch, a short pass
  leaving the output rows after it untouched, an input written again between two products quantized
  again, and the outlier rule bringing the outlier rows closer to the exact path than
  `OutlierPolicy.Off`; one `MatMulBatch` of three Q8_0, one F16 and one Q4_K product over one input,
  a Q8_0 product over the first half of its columns, an output wider than its weight's rows and a
  larger input growing the quantized buffer within the batch, each product equal bit for bit to
  itself alone and within 1e-5 of the CPU's integer path; Q8_0, Q4_K and Q6_K rows of dense outliers
  at 2048 and 14336 columns (four in one lane's word, a block made only of outliers, one in every
  block: outlier lists longer than one ballot; at 14336 columns the batch's passes take fewer rows
  than four, with the same bits as each row alone), NaN and infinity (NaN rows on both devices),
  zeros and subnormals (the threshold underflows and every element leaves as an outlier: the float
  product) against the CPU; Q8_0, Q4_K and Q6_K rows at the narrowest width whose single row and
  outlier lists exceed the device's shared memory (the single-row global kernel; outliers in several
  elements of one block, in more blocks than one sweep of the lanes, in one block and none, over an
  odd count of weight rows) within 1e-5 of the CPU's integer path, each row alone equal bit for bit
  to the four-row batch and writing no output row past its own; Q8_0, Q4_K and Q6_K float products
  (the exact path) at widths that stage four rows per pass (288 columns, an odd block count for
  Q8_0), two, one and none (the narrowest width beyond shared memory, read from global memory)
  within 1e-5 of the CPU's float path, each of seven rows alone equal bit for bit to the batch, and
  no output row past the product written; dp4a required from compute capability 6.1, the exact
  backend never using int8, Q8_0, Q4_K and Q6_K the formats taking it; row slices of Q8_0, Q4_K and
  Q6_K weights (an odd first row and count) giving the whole weight's rows bit for bit and the CPU's
  integer path within 1e-5; the driver's allocation granularity (a power of two of at least a page,
  the same through the platform, the layer and MemoryInfo); weights loaded together (Q8_0, F32,
  Q4_K, Q6_K, F16, IQ4_NL in one allocation, at aligned offsets) giving the products of the same
  weights loaded alone, bit for bit; an engine of 23 or 24 synthetic layers under a 192 MiB budget
  whose every allocation, rounded to the granularity, stays within the budget and within the plan's
  own count less the two granularities it keeps for the pool (one allocation per tensor or per
  workspace buffer, a planner padding to 512 bytes, padding each workspace buffer apart, missing the
  pool's rounding or, on a device with dp4a, the int8 rows fail it), and both synthetic Inkling 2
  models on the GPU held to their plan's count the same way, the driver taking for the test process
  (nvidia-smi per process, which other processes on the GPU do not move) no more than the count and
  the reserve in both; the format tables counted for a model whose group-format tensors are only an
  Inkling 2 model's layers; a plan's accounting taking the coarsest granularity of its devices and
  int8 rows when one quantizes; grouped buffers of odd sizes written and read back independently on
  the CPU and the GPU; a row too wide for a pass's outlier lists in shared memory refused; norms,
  bias, RoPE at per-row positions up to 200000 (both pairings, plain, with rope_freqs factors,
  linear and YaRN) on the GPU and the CPU within 2e-6 of a float64 rotation written in the test;
  paged attention over shuffled block tables with rows of different lengths, from 1 to 13002
  positions, head sizes 32 to 256 (whole and partial warps of lanes, each kernel variant at and past
  its bound), 1 to 8 query heads per KV head (groups filled, short, and several per KV head), a row
  alone equal bit for bit to the same row in a batch and over a copied block, and the heads beside
  query heads turned to NaN keeping their bits; KV writes; key summaries against a host recount, and
  copied with their block; gather, scatter and rank-ordered weighted rows; in the slow tier, a
  streamed layer of 2.4 GB staged in chunks of rows and copied whole, its products (one across byte
  2^31 of the staging memory) against float64; every Inkling 2 operation against the CPU's over the
  same inputs (the elementwise ones, the clips with and without a scale and wider than a warp, row
  copies and clears, the short convolution with dynamic taps, a resumed sequence and checkpoints
  from the step's rows, across the old history and before position 0, and the histories it leaves,
  the depth mixture over none and three stacked states, the relative attention without a window and
  with windows of 6 and 40 over positions across blocks and two tiles of the online softmax, with 1
  to 5 query heads per KV head over heads of each kernel variant at and past its bound, and the
  heads beside heads whose query, relative query and sink are NaN keeping their bits). The warm-up's
  sampled steps: an engine over a cache of two positions is created (the steps that do not fit are
  skipped) and answers, `WarmStep` refuses no rows and rows past the step limit or the cache, and a
  sequence fed after more warm-up steps gives the logits it gave before, bit for bit.
- **Sequence engine:** conversations from many threads at once, at mixed priorities, give the
  replies and fed tokens of each alone (the shared system prompt's blocks registered first); six
  conversations alive together in a pool of one context give each one's replies and feed more than
  alone (they take blocks from each other); a background sequence holding most of the pool, held by
  its hook at its 150th token while an urgent one is admitted, is preempted, and both give what each
  gives alone (the background one recomputing what it lost, each having held nothing when it
  started); an embedding preempted by an urgent sequence submitted from inside a step gives the
  embedding computed alone bit for bit (every row pooled once); an embedding admitted while a long
  generation of its level decodes ends before it; a sequence that stops at the end of the context
  while another waits for blocks gives them back to it, which gives what it gives alone; when an
  older sequence filling its prompt and a newer one decoding (continuing a session) both run short,
  the newer gives way and the older feeds its prompt once; a sequence that lacks blocks while a
  session restore holds them waits for them instead of failing; when sessions parked at a more
  urgent priority hold the pool, background work is served from them once nothing else could run
  (the least recently parked gives first, the other keeps everything, the request computes what it
  computes alone), a background session grows the same way, and work as urgent as the sessions takes
  their blocks; the hook between two tokens injects tokens the sequence continues from (each later
  token the greedy continuation of everything before it), halts it, sees the tokens before each
  sample, and an injected token outside the vocabulary fails that run alone with none of its
  injection published; a run cancelled at its third token stops before the next step and its session
  keeps exactly what it computed (continued with its prompt, it held all of it but the last token),
  a run abandoned while its hook holds the engine stops with the tokens sampled until then, a run
  cancelled before admission feeds nothing, a callback that raises abandons its run and the model
  goes on; a step whose products fail fails its run and drops its session, and the next run gives
  the expected tokens; a copy listed by a call (a session resumed inside a sealed block) has landed
  when the next call reads the block, and the sequence then continues like a fresh run; a block copy
  that fails faults the engine, and the next run, or the next call (which never runs), fails with
  its error and nothing more is admitted; embeddings and generations on one model, from many
  threads, equal each alone bit for bit; the logits of a sequence equal the forward pass's of an
  execution engine without a sequence engine at every position bit for bit; with 2 sampled rows in
  steps of 8, six prompts admitted at once and a scored sequence compute what each computes alone;
  the engine's thread allocates nothing between two tokens of a decoding sequence (a window where no
  growing array doubles); an engine disposed while a run's hook holds it fails every run not
  completed with `ObjectDisposedException` and admits nothing; a conversation whose session gave its
  blocks back under pressure feeds again what it lost without a file, and with one restores it and
  feeds only its new message; a session that went another way than its file (an earlier message
  replaced) is not replaced by the file, and feeds what it feeds without one.
- **Sessions:** on a synthetic GGUF with greedy decoding: an empty raw prompt is BOS alone, refused
  for a model without BOS; a turn cancelled before or during its prompt leaves the conversation as
  it was and the conversation then continues token for token like an uninterrupted one; interleaved
  sessions and generations leave a session in place (its next turn feeds only the new turn); a
  sampled stop token is replaced by the template's end of turn; after every turn, with thinking on
  and off, the session holds the tokens the template renders for the conversation; an oversized
  prompt raises `ContextOverflowException` without side effects; streamed pieces reassemble the
  result, echoed prompt tokens stay out of it, and a generation prompt that opens reasoning starts
  the output on the thinking channel, echoed or not (the echoed opener switches the channel and is
  not shown), turn after turn with a history longer than what the prompt's end is read over; a
  framed turn the template renders, read back through the frame reader, gives back its reasoning and
  answer, which render to the same tokens; with a protocol of framed messages, a reply injected
  between the hook's calls leaves only its reasoning on the thinking channel and its answer (with
  the model's own tokens around it) in the text, no frame token is streamed, a character left
  incomplete when a frame closes the reasoning stays on the reasoning, an output cut right after a
  header keeps the header as its own text, and over three turns of a chat the cache holds the prompt
  the template renders and no reply holds a frame token. On Qwen3-0.6B (NumericalParityTests), a
  chat continued on its session equals the same chat with another generation between its turns,
  which feeds what the first fed, and a chat loaded with the first turn and fed whole at its second;
  a check raises what a send would (past the context, settings out of range) changing nothing, and a
  send after it reuses its rendering only over the same messages, message and clock (another
  conversation of as many messages, or another message, is rendered again: each send gives what a
  session that never checked gives).
- **Journal:** records of every size around the alignment boundaries, empty ones, ones larger than a
  segment and larger than the read block, and 70000 more (past several chunks of a segment's
  offsets) round-trip by scan and by LSN; uncommitted records are invisible and vanish on reopening;
  segment sizes outside the limits are refused. A crash is simulated at every byte of every segment
  (headers included) with the commit file of four points of the history, with later segments either
  removed or partly left behind, and with the segments' indexes present or not: the journal opens
  with exactly the committed records, continues and reopens, and refuses (as corruption) exactly
  when a committed record is not whole. Damaged committed data found at opening (a flipped bit in
  the last segment or in a sealed segment without index, a damaged header, a missing middle or last
  segment, every segment missing behind a commit file that vouches for records, a missing commit
  file, both slots damaged, a committed segment cut short, also behind its index) is refused with
  every file byte for byte as it was, a flipped bit in an indexed sealed segment is found by
  `Verify` at its file and offset and by reads of that record while its neighbours still read, and a
  damaged length is refused without allocating for it; records larger than the 4 MiB recovery block
  reopen and a cut one is refused; a journal whose every segment lies past the commit starts over
  cleanly. Damage made on disk after opening, including a record forged with a valid checksum whose
  length overlaps the next record, runs past the committed end, or falls short of the end of its
  closed segment, is reported by reads and scans, never returned. A torn newest commit slot falls
  back to the older one (and its later records are cut); zeros and garbage after the last commit are
  discarded; every single-bit change of a record and every cut is detected. Eight threads appending
  and committing share flushes and every record survives in each thread's order; readers beside a
  writer always see whole committed records; disposing during commits loses no returned commit;
  sessions separated by crashes between a commit's records and its commit slot keep exactly what was
  committed. A journal of 60000 records in more than 40 segments opens through the indexes of every
  sealed segment, reading only the last segment; indexes deleted, damaged in the header or in the
  offsets, describing another length, or stating a count that does not chain to the next segment are
  walked or rebuilt (and used again on the next opening), an index forged with valid checksums and
  shifted offsets is healed by the first read or scan that meets it (the segment walked, the table
  replaced, every record read right), and one whose offsets are no valid chain is refused and the
  segment walked; an index left from an earlier content of the same length (a segment cut by
  recovery, refilled and sealed again) is not trusted, and a segment that is the last one again
  after recovery (the segments after it and its own last records past the commit) is cut, loses its
  index and keeps what is appended to it. Damage a scan's visitor meets elsewhere, while the scanned
  segment's index is a lie, reaches the caller with every record visited once and the segment
  unhealed. Indexes that cannot be written (a directory in their place) never fail a commit, and
  leftover temporary files are removed when the journal opens. Claims refuse a second holder, in
  this process and in another one (`flock(1)`), until released; file replacement leaves no temporary
  file.
- **Mind:** plain names are kept and every other one (uppercase, dots, separators, device names,
  NUL, every script) is hashed to `%` and 64 hex digits; empty names and lone surrogates are
  refused; case and Unicode form make different names; 50000 random names of thirteen scripts map to
  distinct segments that stay inside the root. Episodes round-trip exactly for texts of every script
  (surrogate pairs, combining marks, NUL, controls, right-to-left), instants to the nanosecond
  across NodaTime's whole range, zones with odd offsets and every origin (a person through clients
  of one and of 255 characters, a model), and a reading whose local time leaves the range is
  refused; every malformed payload (each field out of range, cut, grown, invalid or overlong UTF-8,
  an encoded surrogate, sizes that do not add up, another encoding version, an unknown origin, a
  client's name empty, of 256 bytes (the sizes kept consistent), past the payload or not printable
  ASCII, a model fingerprint of other than 16 bytes, the reserved field set) is refused; origins
  that cannot be stored (an empty client, one of 256 characters, one outside printable ASCII) are
  refused before encoding, and a mind refuses them in `Say` (and a missing origin) appending
  nothing. Reasoning and markup round-trip for texts of every script; markup that does not fit its
  text (empty, reversed, overlapping, past the end, reasoning markup without reasoning) is refused
  before encoding and when decoding. Shown records round-trip (empty lists, the extremes of LSNs and
  clock, thousands of LSNs, a rebase); each invalid field is refused before encoding and, written
  past that check, when decoding, as are cuts, growth, reserved bytes, an unknown flag, a rebase
  that removes, negative and moved counts and clocks out of range. A conversation over five years
  and three zones, across a daylight-saving change, reopens with every episode dated on the
  speaker's clock; a turn whose commit did not return vanishes whole; a mind has one owner (in this
  process and in another one) while other minds of the same user or chat name stay independent;
  hostile names stay inside the root; the places of a mind's files are pinned as written out (a
  renamed file or directory fails); text or zones (from a custom provider) that cannot be stored
  append nothing and Windows ids with spaces are stored; a flipped byte in the journal's last
  segment refuses the open; a format marker of a newer version, of version 0, damaged, cut, empty,
  with reserved bytes set or missing next to a journal refuses the open with every file unchanged
  and the claim released; records intact on disk but invalid for the format (unknown kind, another
  episode version, bad text, empty) are found by `Verify` at their LSN and by reads, while the
  episodes around them still read, and Shown records naming no reply, naming themselves or cut are
  found by `Verify`, skipped at opening and passed over by reads of episodes; a conversation of
  20000 episodes in more than 20 segments opens through the indexes, reading only its last segment;
  every state a crash can leave while a mind is created (its directory and lock only, the marker
  with its temporary file left, the marker without a journal, an empty journal) opens and works; a
  root that is a file is unavailable; damage made while a mind is open is reported by reads, never
  returned; episodes are read from any point and a visitor can stop; eight concurrent speakers keep
  their order and a 2 MB episode reopens whole.
- **llama2.c tokenizer:** the ids are those of the reference algorithm (kept in the tests) for
  3000 random texts of thirteen Unicode ranges and controls, edge and adversarial inputs (empty,
  spaces, long runs, lone surrogates, NUL, emoji runs), at the full vocabulary and at 300 pieces;
  a vocabulary with a duplicated byte piece and byte-only merges gives the reference ids; so do 300
  adversarial vocabularies (empty pieces, also in place of bytes, duplicated pieces, many equal
  scores, -0.0, NaN, infinities and the neighbours of the -1e10 floor) over texts whose merges
  chain, and an empty byte piece merges into its neighbour; a
  400000-character text encodes and decodes back exactly; concurrent encodings from many threads
  stay exact.
- **Text by Unicode data:** word and sentence boundaries pass every case of the UAX #29
  conformance tests of the data's version (their ASCII copies in `tests/CpuTests/data/ucd/`);
  properties decode as the database gives them (breaks, categories, scripts, flags, the ends of
  the range refused), and the runtime's categories agree wherever both versions assign a character
  but for at most a handful changed between versions; folding is idempotent and leaves no
  nonspacing mark for every code point and for 20000 random strings of letters, marks of every
  kind, surrogate halves, ligatures and Hangul, puts kept marks of nonzero class in canonical
  order, turns lone surrogates into U+FFFD (a mark between two halves never joins them), and joins
  case, accents, ligatures, fullwidth and mathematical forms, final sigma, Turkish dotted I and
  Hangul syllables with their jamo, while different words stay different; words are the segments with a letter or a number in several
  scripts (ideographs one by one, emoji and flags not words, lone surrogates kept apart);
  sentences cut where UAX #29 cuts them; sentence ends are found in token texts across scripts; a
  vocabulary's bits are exactly its normal and byte tokens that end a sentence, a period and a
  newline set and a comma not, and in the llama2.c vocabulary the newline byte token ends a
  sentence while partial UTF-8 bytes and control tokens do not; runs of 400000 regional
  indicators, marks, spaces after a period and digits before a lowercase letter give the right
  boundaries in linear time.
- **Instruction-set layer:** every family the machine runs (theories over `SimdKernels.available`;
  the ARM64 run adds NEON) against references and against the portable implementation as the
  `VectorKernels` contract says: every one of the 65536 halves decodes to the single .NET gives
  (NaN: the same sign and payload), in the vector body and in the tail; int8 components are the
  single product with the scale for every value and scale (zero, negative, subnormal, huge); dot
  products with halves and int8 are within the bound of any order of double additions of the
  exact terms, also for magnitudes from 1e-6 to 1e4 with cancelling signs; sign bits are the scalar
  comparison for zeros of both signs, NaN of both signs, infinities and subnormals, clear past the
  last value and blind to later words; GELU stays within 2e-7 relative of the exact GELU from -40
  to 40, on random values and on tiny ones, its tail within the fit of its vector body,
  infinities, NaN and the far tails as defined, -infinity at every lane of a full body; LayerNorm
  matches the float64 formula for rows with offsets up to 3e5 and gives the bias for a constant
  row, also in place; the float dot, Axpy and RMSNorm match float64; the decoders and sign bits
  give the portable bits and Add, Softmax, SwiGlu, RoPE (both pairings) and the bf16 dot are the
  portable code; `Gemm` matches float64 to FMA rounding for 1 to 9 rows, 1 to 70 columns and depths
  0 to 129 with wide strides, writes nothing past its columns, refuses short or negative strides
  before writing and gives the portable bits; the
  vector softmax matches float64 within the rounding of its exponent and sums to one, minus
  infinity giving 0; every member refuses short spans before it writes anything; the detected family
  is the widest, others are refused, and each family's weight kernels carry its own vector kernels.
  Lengths cover empty, one value, every vector width and its neighbors and long rows.
- **Encoder:** element-wise weights are the F32 values of the weight's own rows (another type
  refused, a sliced weight read from its rows); the backend's LayerNorm and GELU on the pool equal
  the row kernels for 1 to 300 rows on one and four threads and leave later rows alone; dense
  attention matches float64 within the rounding of its scores (also with scores near 2000), is equal
  on one and three threads (also for 97 rows, where both run on the pool), reuses its key buffer
  across longer and shorter steps, and neither reads rows past the step (filled with NaN and 1e30)
  nor writes columns past the heads; shapes are checked. The unigram tokenizer gives llama.cpp's ids
  for the 300 recorded texts, follows its space rules in the four combinations of prefix and merging
  and its defaults when the flags are missing, gives the segmentation an exhaustive search finds
  (after splitting at the user-defined pieces, longest first) for over 500 texts on 25 random
  vocabularies (normal, user-defined, unused and control pieces, a two-byte letter, unknown code
  points), keeps the last of two equal pieces, scores the unknown token exactly the lowest normal
  score minus 10, splits user-defined pieces out and keeps a prefix of one outside the character
  map, merges unknown code points in a row (a lone surrogate included), replaces the longest key of
  a character map built here, deletes, folds widths and feeds the space rules, turns an orphan byte
  into U+FFFD, accepts a last replacement without its NUL, refuses damaged maps (a size not in whole
  units or past the data, a root outside the units, a value past the strings) and vocabularies it
  cannot read (a 0xFFFFFFFF unknown counts as missing; a 0xFFFFFFFF BOS or EOS is absent), and
  decodes normal pieces with spaces and user-defined ones as they are. The synthetic encoder matches
  the float64 reference within 3e-6 for F32 and Q8_0 weights, CLS, mean and last pooling, with two
  token types, one stored as a vector and none, and within 2e-2 with int8 activations; an encoder
  split in three files gives the bits of the whole one, one whose split files repeat a tensor is
  refused, `isEncoder` tells encoders from decoders, llama2.c checkpoints and a file cut short,
  tensors whose shapes disagree with the metadata (feed-forward width, embedding width, layer count)
  are refused, and the exact path matches the reference on every family; an embedding is the same
  bits after longer and shorter texts, on one or four threads and from 32 concurrent callers; a text
  past the positions is refused, or cut to its first tokens and its SEP (also under a smaller
  `ContextLength`); tokens outside the vocabulary, an empty token list and a context of 0 are
  refused; a disposed encoder refuses; CLS and SEP follow the vocabulary's flags and llama.cpp's
  defaults without them; a causal model, another architecture, no or rank pooling, heads that do not
  divide the width, no heads, a head count past 32 bits, a missing tensor, width, pooling or epsilon
  and a vocabulary of another size are refused; an encoder's numerics follow its activation mode
  only with Q8_0 weights (int8 and float differ, F32 agrees).
- **Embeddings:** a synthetic model written with an embedding model's metadata embeds four texts
  (English, accents and ideographs, one letter, a long one) as the float64 reference does, by the
  last token and by the mean, at unit length, its tokens the encoded text and the tokenizer's EOS;
  steps of 1, 3, 8 and 64 rows give the same bits; a model without pooling and a causal model asked
  for CLS pooling refuse, a text longer than a sequence (`EmbeddingCapacity`) overflows, the empty
  text is its EOS alone, and a conversation whose turns are interleaved with embeddings on the same
  model gives the replies and fed tokens of one that never shared it; a text longer than a sequence is refused, or with `truncate`
  embedded as the reference embeds its first tokens and its EOS; eight embeddings from eight
  threads equal those made one by one; a step that fails inside an embedding (a token outside the
  vocabulary) leaves the engine giving logits, and rank, CLS and empty inputs are refused before
  anything runs.
- **KV sessions:** a conversation of four turns, saved after one, two or three turns and restored
  into a new engine with block size 16, 4 or 32, gives the uninterrupted conversation's replies and
  session tokens and feeds each turn exactly what it fed uninterrupted. Saved after every turn (one
  segment, or segments of five or one position), each save writes exactly the positions from the
  last segment inside the common prefix of the file's and the conversation's tokens on, keeps the
  rest byte for byte, and a save with nothing new writes nothing; the file restores every point of
  the conversation, which then continues exactly; a conversation that goes another way (an earlier
  message replaced) is followed, and bytes after the last segment are left out by a restore and cut
  by the next save; the same chat restores the file its log keeps open. A save whose device reads
  fail (before its first segment or after some) keeps what earlier saves wrote, and the next save
  writes only from its cut; a session that gave blocks back holds a prefix of its file, whose save
  writes nothing and keeps the file, which then restores the whole session; a save during which the
  session gives its blocks back (a sequence as urgent takes its tail at the third block read) ends
  after that read, and the file restores those positions with their own keys and values bit for bit;
  a save during which another sequence resumes the session and parks it with other tokens ends
  before the changed positions, at whole segments, which restore with their own keys and values; a
  restore the pool cannot hold whole (a more urgent session holding half of it) puts back the blocks
  it makes room for, bit for bit, and the next save keeps the file; a restore whose device writes
  fail raises and gives back every block; a file restored with a shared prefix stays the
  conversation's own (another sequence sharing those tokens computes them) and is continued under
  the same shared tokens and under fewer (everything kept), and a restore into salt 0 is refused; a
  later save's segment followed by an earlier save's stale segments (positions and hashes sound, the
  chain not) restores only up to the later segment. A flipped byte in the file header, an empty and
  a short file are `Damaged`; a flipped byte in any part of any segment, a cut at every kind of
  place inside it, a segment taken out or repeated restore the segments before it, report the bytes
  left out, and the conversation continues exactly; another model's fingerprint and another geometry
  are `Foreign`, and so are keys and values of other engine numerics (int8 CPU activations instead
  of float: refused without touching the file, the next save writing it again from its header, the
  numerics key changing with the activation mode and the outlier policy and ignoring the policy
  without int8 activations, the GPU's int8 activations and policy keyed apart from the CPU's and
  both together apart from either, the key without GPU int8 equal to the hash of its 16-byte layout,
  one log synced by an engine of other numerics writing the file again from its header and then
  refused by the first engine's numerics, F32 weights giving one numerics under both modes), a sound
  header of another format version is `Foreign`, a flip in the numerics field is `Damaged`, a
  context too short is `TooLong` (and a save after it keeps the segments the conversation shares
  with the file), a missing file is `Missing`, another model's file is replaced by a save; a refusal
  that passes the header (another model) leaves another conversation's session in place; a
  conversation that never spoke saves and restores an empty session. A session restored into an
  engine with key summaries from a session saved under another block size (in one segment, or in
  segments of 1, 3 or 7 positions over two saves, crossing blocks) holds the uninterrupted session's
  blocks bit for bit (data, zeros past the last token, summaries, in its table's order) and computes
  the same logits after; on the GPU, a plan splitting the cache between GPU and CPU (pool layers
  that are not the model's layers) and a CPU-only plan of another block size save the same bytes,
  and the split plan restored holds the uninterrupted session's rows and summaries and continues
  with its logits. Blocks written and read back through the host keep data and key summaries bit for
  bit on the CPU, and on the GPU in any order and in the CPU's layout. A KV block's layout tiles the
  block and its summaries in order with no gap or overlap, and bad sizes are refused. The CPU and
  the GPU refuse every invalid call of `BackendContracts` (KV writes and summaries, attention, RoPE,
  row gathers, scatters and weighted rows, block copies and transfers) with the same exception and
  the message of the shared check (a later failure of the unchecked call does not count), and accept
  every call at a limit (the last layer or block, a count equal to what is listed, a host array of
  exactly the size needed).
- **Fingerprints:** the definition is pinned (fixed inputs give fixed values). File fingerprints
  depend on contents and order only: equal under other names, equal at every parallelism, different
  for another order, a concatenation, an empty file added, every single flipped byte of a file of
  many leaves, one byte cut or added, files of leaf-boundary sizes, and another leaf size. A
  tokenizer fingerprint changes with every tokenizer key (a token's text or boundaries, a type,
  merges, the pre-tokenizer, a special id, a value's type, a flag, a key added or removed, a key
  whose name only starts like the template's) and not with the chat templates, other keys or
  insertion order. Loaded models carry their full source paths; models with one vocabulary and
  different weights share a tokenizer fingerprint and differ in content; the llama2.c tokenizer
  fingerprint is that of its file and its vocabulary size (the same file read for another size
  tokenizes differently and fingerprints differently); loaded models record their files' stamps,
  taken before each file is read, and a file that changes after that (time or size) is refused; a
  file that shrinks while it is fingerprinted raises `IOException`, never a wrapper.
- **Episode table:** salience deposits commute (random orders), match the direct sum of decayed
  deposits, halve every half-life and stay finite at both ends of the calendar within the stated
  error; decisions change state in place, replacement chains end at the current value, loops, a
  second replacement of an episode and decisions about non-episodes are refused (a check whose
  target is already replaced too); a forged loop makes Current raise; readers following chains
  beside the writer that builds them (forwards and backwards) always get a value on the episode's
  chain, and the chain's end once it is built; a chain of 100000 episodes built backwards (the worst
  case for walking it) is checked and followed in nearly constant time, also loaded from its
  snapshot; the SIMD top-k scan equals a brute-force reference over 70000 rows with many ties,
  suppressed and superseded rows, for k from 0 to past the row count, four exclusions and three time
  ranges; readers beside a writer always see consistent rows; Shown records set the Shown flags
  (added flagged, removed cleared, a rebase clearing every row first, the other flags untouched),
  the last record applied is kept, a broken chain stays broken until a rebase, and a record naming
  no episode is refused before anything changes (a rebase's clearing included); a snapshot made at
  any point of a chain of Shown records (rebases, additions, removals) and the records after it
  replayed give the whole journal's state, and so does replaying without a snapshot; a snapshot
  whose last Shown record or verified LSN is after its last record applied is refused; the journal's
  tail is verified once, incrementally (a cancelled call raises and records nothing, as a cancelled
  snapshot leaves the last one, a second call finds nothing and records nothing, later records are
  verified by the next call, two forged records are reported once each, in order, one per call, and
  passed, the verified LSN survives closing in the snapshot, also written again for the verification
  alone); snapshots round-trip (the Shown state and the verified LSN included; a captured table is
  not changed by what the table does after the capture), and another half-life, a cut, a grown file,
  a flipped byte anywhere, a forged parent and a forged loop of replacements with valid checksums
  are refused; a snapshot of rows that names no record falls back to replaying everything; k far
  beyond the rows is served. A mind refuses invalid decisions appending nothing, keeps its table
  across reopenings (from the snapshot with nothing replayed, from an older snapshot replaying the
  tail, from no snapshot replaying everything, all to the same state), uses a snapshot only over the
  journal it was made from (another text, or a journal behind it), refuses a mind of an older format
  (1, 2 or 3) at opening without changing its marker, never commits when it closes, skips at opening
  the records the table cannot apply (a decision about no episode, a replacement closing a loop, a
  second replacement of an episode) while Verify and the verification of the tail report them, and
  is released when it closes even if its last record went bad. Recall queries written as clauses (in
  any order, repeated, intersecting intervals) select what direct calls select over 50000 rows under
  random filters, and allocate the same.
- **Embedding view:** every committed episode is embedded (each short text one passage, its index
  its order) with a signature that is the signs of what is stored and its similarity to its own text
  near 1, while a pending episode is never embedded; the turn's message is embedded while older
  episodes wait (a message over one passage's budget is left to the background catch-up, which
  embeds it whole), and after reopening it is found again and a catch-up fills the rest around it;
  headers whose passage count and episode prefix lag (set back to 0) lose nothing, a flipped byte in
  a passage's record is embedded again in place when read (one damaged read), and another mind's
  files copied over a view make it begin again, also from a mind with the same LSNs and other words,
  with the headers intact or at 0; a catch-up asked to stop does nothing, a text longer than a
  passage is embedded as passages that cover it in order, each within the budget, with its parts and
  its row, one key gives one instance and another format another view (the key also changes with the
  tokenizers' implementation version and the runtime's major version); a conversation embeds each
  turn's message on the turn's path (an event per turn), its background catch-up embeds the replies,
  and a view of another mind is refused; two views of one embedder catching up at once beside
  turn-path embeddings and reads give, for every passage, the embedding a lone model gives of its
  span, and a catch-up running when its mind closes stops quietly; a deleted or shortened signature
  file is rebuilt from the records with nothing embedded again, a torn last record the headers still
  count leaves the passages before it and its episode is embedded again, a long episode's run of
  passages torn in its middle is cut where it began and embedded again into the same passages, an
  entry whose count was damaged to 0 (its CRC broken) is dropped under the prefix too and its
  episode embedded again, headers with another magic, CRC or version (either file) or an episode
  prefix past the mind's rows begin the view again (nothing but the headers left of the files), and
  a passage count past the log keeps what the log holds; an episode with no token to embed (a model
  adding neither BOS nor EOS) has no passage and no failure event; passages an episode embedded
  again left behind are not current and never found, and such a passage damaged is not repaired and
  adds no passage; a record in the middle of a long episode's run damaged with the signature file
  lost takes the episode's entry away and a catch-up embeds it again; a damaged record of one
  episode with the signature file lost leaves that passage of no episode, the search working and the
  episode embedded again; a log cut short leaves headers that say what is left; the last record the
  headers vouch for damaged keeps the view and is embedded again when read; a damaged passage whose
  run no longer matches the episode's split makes the episode embedded again as new passages; a long
  text's passages are as full as the budget allows (two joined do not fit, the embedder's own tokens
  counted once); readers beside the writers also read the newest passages by index, each whole and
  its episode's; no reader of views embedding side by side ever meets a damaged record; a view of a
  synthetic encoder embeds every passage as the encoder does its span, scores each as the double sum
  over its stored components, and gives the same bytes after reopening; the calibration maps its
  anchors to 0, 0.5, 0.75 and 1, rises everywhere, goes on below the mean down to -1, runs without a
  reply anchor, refuses anchors that do not rise and leaves out a reply outside (90th percentile,
  1); a view calibrates on its own episodes (a random passage of each; none with fewer than 16
  episodes with passages, the replies counted from consecutive user and assistant rows, the reply
  anchor the mean of those pairs, the same result twice, a fixed sample when samples are fewer than
  pairs), its sampled 90th percentile has 84% to 96% of all pairs at or below it and its mean is
  within four standard errors of the mean of all pairs; episodes embedded ahead of the prefix take
  part (no reply pair across the gap), episodes without passages are left out, and the reply sample
  is drawn from all pairs, not the first ones. Passages: in order without overlap, covering
  everything but white space, each within the budget, as many whole sentences per passage as fit, a
  sentence over the budget cut at its words, a stretch with no boundary halved, empty and blank
  texts without passage, over Chinese, Arabic, Cyrillic, emoji sequences and astral characters with
  surrogate pairs kept whole, and with counters that do not add up, every passage within the budget
  by its own count also when joining costs more than the pieces, and a piece of no token a split
  isolates left out; a budget with no room for a code point is refused.
- **Signature index:** on every ISA and with the chunks on several of the pool's threads, the rows
  nearest a query are the brute force's (ties to the newer row) over three chunks of rows set out of
  order with gaps, set twice and cleared, for counts from 0 past the rows held (and the largest
  count, bounded by the rows held) and filters that take all, some or none, the same on a second
  run; equal signatures come out newest first, a nearer old row first, and the filter is asked only
  about rows that enter; wrong sizes are refused. A view of the same model under other numerics is
  another view, empty, in its own directory. A long query is embedded by all its passages (a fact
  said at its end found first, each passage found once with its best similarity over the query's
  passages, with every passage a candidate the exact ranking by the best similarity over the query's
  passages). A view's `Nearest` with every passage a candidate is exactly the ranking by stored
  vectors (the later passage on ties) for counts up to all passages, with suppressed episodes
  excluded and a time window applied, in both formats; with the default candidates it keeps that
  ranking's order; episodes with no passage never come out, vectors with no positive component (a
  signature of zero words) do, newest first among equal ones, episodes embedded ahead of the prefix
  do, and a reopened mind (the index rebuilt from the file) gives the same passages. Three readers
  on other threads (`Covers`, `Vector`, `Nearest`, `Similarity`) beside a catch-up with a slow
  embedder, a turn embedding later episodes ahead of it and a calibration see only whole rows (each
  covered row's vector the one a view embedded alone holds, no record of a covered row ever read
  damaged), every neighbor covered with its stored similarity, nothing thrown, and they do overlap
  the writers; after the writers they see what a reader alone sees; closing the mind under running
  readers makes them fail only with `ObjectDisposedException`. An int per row and an int64 per row
  hold their values across chunks (rows never set read 0, negative rows refused), and a reader
  beside the writer never sees an int64 with the halves of two writes. A set of row bits holds rows
  across the chunk boundary and chunks apart, Set and Clear say whether they changed anything;
  readers beside one writer setting rows across four chunks see every row set also held by the index
  and every distance the words' own; clearing rows in chunks never allocated, or rows not held,
  changes nothing.
- **Recall measurement:** the metrics on hand-built similarities (pessimistic ranks with ties, a
  fact without a vector, all10, the reciprocal rank, calibrated threshold counts, none without a
  calibration); on a synthetic encoder and the 300-turn script every question is ranked, a second
  run finds the mind whole, the script's messages are a person's through the bench's client, a
  ruler's replies follow their messages at the rows `messageRow` gives with their origin (the
  model that generated them), a run stopped while saying is completed, and another script, other
  replies, a ruler of another script or with other messages, a missing ruler (not created) and a
  repeated embedder are refused; the command line of `bench recall` and its refusals.
- **Events:** instants and durations past the int64 nanosecond range are recorded clamped to its
  ends (the ends exact, the ring as the file); events round-trip through the file and the RAM ring
  (reopened with another ring size); a torn tail is cut at the last intact record whether it was cut
  inside a record, grown with garbage, zeroed at the end or flipped in its last record, and appends
  continue right after it; a header torn while the log was created is begun again; a damaged record
  in the middle is skipped by reads and left out of the ring; a file that is not an event log (text,
  a short file, zeros) is never written and the log stays in RAM, as does a log over a device that
  is always full and one recorded after it closed, nothing raised; ranges read what the whole read
  gives (across chunk boundaries, past the end) and another reader sees each record as soon as it is
  recorded; eight concurrent writers leave every record whole and each writer's order.
- **Conversation:** opening and each turn verify what was committed since the last verification in
  the background (every record verified, a forged invalid record found and recorded), and after a
  turn the table's snapshot is written when due (70000 decisions, all verified); every message is
  the person's episode through the request's client and every reply the model's, of the
  conversation's model fingerprint; a message that cannot be shown (the dialogue with it past the
  context) and settings out of range are refused before anything is recorded, nothing pending, the
  next turn going on with the suppression queued before them in its Shown record; a conversation
  opened over a message another client appended without committing makes it durable and owes it an
  answer; the template's clock is each turn's own (a dated header kept by the cache within a day,
  rendered again from its first changed token the next day, the reply a chat's under that clock);
  with the table's snapshot gone, replaying the Shown records rebuilds the shown dialogue and the
  next turn feeds only its message; a conversation of five turns closed after one to four turns and
  reopened (a new mind instance, a new model of block size 16 or 4), with and without reasoning,
  gives the uninterrupted conversation's replies and episodes and feeds each turn exactly what it
  fed uninterrupted (only the new message), its restore event saying so; a conversation never
  closed (the process died after one to three turns) restores the cache of its last committed turn
  and feeds only the new message; without its session, with a damaged file header (refused) or a
  damaged tail (its intact prefix restored, the bytes left out reported) it still gives the same
  replies, feeding again what was not restored; a session file that cannot be written leaves every
  turn committed and answered as without it, each turn and the closing recording the failed save;
  episodes said by others join the shown dialogue and a suppressed reply leaves it across a
  reopening, the next reply being the one a chat gives after exactly that dialogue and the Shown
  record holding just the change, and a reply suppressed while still pending in the change is in
  neither list of the next record; an episode said while a turn generates joins the dialogue before
  that turn's reply, live and reopened, the next reply being a chat's after exactly that dialogue;
  a Shown record intact on disk but invalid in the middle of the chain, followed by an invalid
  decision, has the opening's upkeep report both (one event each) and verify everything, and makes
  the reopened conversation assume nothing shown, and the next turn writes a rebase with the whole
  dialogue that
  the next opening reproduces; replies keep reasoning and markup as the chat rendered them (both
  exercised); a turn cancelled before its prompt reached the model keeps the user's episode,
  durable, shown at the next turn; a turn records its events in order (its session saved inside the
  turn with every position new, and again on closing with nothing to write) and they read back from
  the file after reopening; turns written as clauses build the request a record builds, drive a
  conversation, refuse a turn without `says` or without `through`, and allocate what building the
  records by hand allocates; a message left unanswered by a cancelled turn is `Pending`, still
  after reopening, and `Answer` gives the uninterrupted turn's reply feeding what it fed, the later
  turns following exactly (answering with nothing pending is refused), and a pending message that
  is suppressed waits no more, live and after reopening; a turn's stop event gives why it stopped,
  the prompt's tokens and the session's.
- **Cost ruler:** the reference conversation is the same for a seed (its identity pinned) and
  changes with the seed or the length; too few turns name the minimum; for three seeds and
  lengths every question comes after the turns it names, which tell (facts, updates, late facts),
  late facts are asked three to five turns after, one question is asked three times ending the
  conversation, histories name a fact and its update, the zone is Sao Paulo before the move and
  Lisbon from it on (the move a later day on the new clock), the clock only moves forward and
  subjects do not repeat within a round; asked dates are the dates of the messages that told them
  (yesterday and this morning) in every written form, and the next day is wrong. Scoring needs whole
  words (not inside "busy" or "minibus"), stems match longer words, every group must be named,
  case, accents and compatibility forms do not count, and spacing marks stay inside words. A run whose first message was said but not answered (a crash
  mid-turn) does nothing while a stop is requested, then resumes and gives the uninterrupted run's
  transcript and token counts, its first row marked resumed; every finish is why generation
  stopped (`length` only at the token limit) and every row has prompt tokens and cache bytes; rows
  lost with a torn last line, and transcript lines lost alone, are rebuilt from the mind's events
  equal to the originals; a directory of another script is refused.
- **Model fingerprint cache and views:** paths are kept exactly (lone surrogates and every script
  read back as themselves; two paths a lenient UTF-8 would merge stay apart, in the record and in
  the file name, as do units that differ only in their high byte); cache files forged with a valid
  CRC-32 (counts that overrun, fall short or are huge, another file count, a byte too many or too
  few, a body too short, a path matching every byte past the end of the file) are misses, never an
  exception; a leftover temporary of a cache is swept by its next write while another cache's stays;
  a model's fingerprint is computed once (a forged cached value proves the files are not read
  again), recomputed for a file rewritten with the same size and time and for another time, size,
  order or path; a file rewritten after loading with the same size and the loaded time is refused;
  the sample changes with a byte in a file's first MiB, its last MiB outside the spread regions and
  a spread region of an 8 MiB file, not with a byte between the regions, and with any byte of a file
  up to 3 MiB (empty, exactly 3 MiB) but not of one byte more; files changed since loading (another
  size, or the same size with another time) are refused; every single-bit change of a cache file,
  every cut, and a directory in its place still give the right fingerprint. Each tokenizer has its
  own view, caught up exactly from the mind (uncommitted episodes excluded, more than one segment);
  switching tokenizers leaves the first view byte for byte as it was and switching back reuses it;
  the same metadata fingerprint with other merges gets another view; a deleted, damaged, commit-less
  or garbage view, one ahead of its mind, and one derived from other text are rebuilt and read
  right. A catch-up that fails midway (records committed before the failure, two pending at it)
  drops what it did not commit and resumes to exact tokens; readers beside a catch-up get exact
  tokens; a view stops a running catch-up when its mind closes and refuses to catch up once it is
  closed and the reopened mind gives a new instance that goes on; the implementation and runtime
  versions change the key; a view directory that cannot be read raises and is left as it was; a
  record of a kind the format does not have stops a catch-up before it; one key gives one instance
  per mind, closed with the mind; a damaged record in the middle of a sealed view segment is a cache
  miss that still gives the right tokens.
- **KV bookkeeping:** a simulated device (`tests/KvTests/DeviceModel.fs`) stores in every KV slot
  and state slot the identity of what produced it (the whole token prefix, its namespace and extra
  key). Thousands of random operations (open, prefix hits, single and batched steps with one copy
  replay, sampling, fork, truncate, park and resume, release) on small pools under constant
  pressure, for attention-only and hybrid models, check after each operation that every sequence
  reads exactly its own KV and state; that reference counts match an independent recount; that
  registered blocks are never written and never hold spliced tokens; that no block is shared across
  namespaces or extra keys; that sessions stay within budget; that a reservation never trims a more
  urgent session and changes nothing when it fails; and that an open or fork fails only when no
  yielding session holds a state slot; and that every sequence's checkpoints follow the geometric
  retention (in order, each kept by its rule, at most log2 of its blocks + 1, none left planned).
  Unit tests cover one chunk over many blocks leaving the retained checkpoints, a rollback
  recomputing at most twice its distance over a sequence of 256 blocks, only the end of the shared
  namespace and the prompt boundary being registered (another salt starts from the first, the same
  salt from the second), and planned checkpoints given back by a new plan, a truncate, a park (no
  plan moves with a resumed session) and a release, refused before a reservation or past the
  uncomputed tokens, and not taken when no slot is left. The simulated device plans a step's
  checkpoints after the reservation and before it replays the copies, as the engine does. A session
  whose last block a live sequence holds (matched from the prefix cache when it resumed) gives the
  private blocks under it to a request, and no more than it lacks. A session continues under a
  request that shares more (keeping its own offset) and starts fresh under another salt, another key
  or a request that shares less. Reclaiming from 64 sessions of 8 blocks for 64 live one-block
  sequences visits at most 4 blocks per block freed; a conversation of 150 own blocks that grows by
  15 blocks while other work evicts registrations at every step checks fewer than 60 chain entries;
  and when a repair names another sequence's blocks past the chain's first entry and those
  registrations end (the first still held), the chain is found ended and registered again, so a
  later request shares all of it.

## 5. Deliberate-bug checks

Core invariants are also verified by mutation: a deliberate bug is introduced into the code an
invariant depends on, and the suite must fail. For the group formats it covers the Q3_K high bit,
the high bit of Q5_K's upper nibbles, the IQ sign parity, the IQ1 shift's sign, IQ2_S's high index
bits, IQ1_M's spread scale, IQ4_XS's high scale bits, the offset and activation block of each dot
term, the multi-row dot's cleared results, the AVX2 group order and two-group tail, the AVX-512
reduction's 32-bit adds, the reference's Q3_K high bit, the element's sub-block index and the group
sums' length check; on the GPU the rotated layouts, the Q3_K high bit, IQ1_M's scale, the sign
parity, the IQ4 value packing, IQ4_NL's pieces per unit, the Q5_K layout, the IQ2_XXS aux word and
the grid table of a GPU whose group weights are all streamed. On the GPU it also covers the upload
ring used again without waiting and every upload sharing one region. For the KV bookkeeping it also
covers the exclusive-tail fast path (disabled, or counting shared blocks), the chain check bounded
by the last foreign entry (scanning the whole chain, or not recording foreign entries when sealing
or repairing), and the engine's last resort over sessions of any priority. For Q4_1, Q5_1 and Q5_0
it covers Q5_1's fifth bit of the high half on the CPU and on the GPU, Q4_1's offsets on the CPU and
its minimum on the GPU, and Q5_0's offset of 16 in the conversion to Q8_0. For tensors past the
largest managed array it covers the bounds and the disposal check of unmanaged storage, the
allocator's threshold, the offsets of the synchronous and asynchronous reads, the loader owning what
it reads, freeing a converted original and owning a converted result, the row offset of conversions
and the chunk offset of the streaming stage. For `Llama3.Kv` this covers copy-on-write of registered
blocks, the last prompt token never being covered by a prefix hit, namespaces and extra keys, the
priority rule, the session budget, the parent registration checked by lookups, chain re-registration
after eviction, orphan eviction, the order and credit rules of reclaim, trim tails passing blocks a
live sequence holds, checkpoint release under pressure and the failure memo. For `Llama3.Storage` it
covers the record checksum on recovery, the validation of index offsets, the index tie to the last
record, the writing of indexes by commits, healing through a walked table, visitor damage never
healing, index write failures staying inside the index, the removal of leftovers, the last segment
always being walked, the corruption rule at the committed LSN, the length check before allocating
during recovery, and the checksum and length checks of reads. For GGUF files it covers the refusal
of a metadata key or a tensor written twice, the length of strings against an array's, the 32-bit
check of the layer count, the pooling type and the sampling defaults, sampling defaults of another
type staying unread, and the format error of a missing required key and of an unknown pooling type.
For the llama2.c tokenizer it covers the tie rule, the score order, the stale-candidate check, the
first-id lookup of merges, the merges of the empty piece and the suffix hashes of the merge table.
For text by Unicode data it covers the lookaheads of WB6 and SB8, the parity of regional indicators,
the spaces rule of SB9, the two-stage lookup and the final jamo of Hangul folding. For `Llama3.Mind`
it covers the nanoseconds of the episode instant, the loop and second-replacement rules shared by
`Decide` and the opening, the clamp of event instants, the UTF-8 check of episode text, the format
version check when a mind opens, the missing-marker and version-0 rules, the removal of the marker's
temporary file, the record check of `Verify`, the stop of `VerifyTail` at an invalid record and the
upkeep's next call after it, the case rule of plain names, the view's tie to the mind and its
not-ahead rule, the probe in the view key, the modification time in the fingerprint cache, the
sample's comparison, its last MiB, its spread regions and the stamp's sample, the drop of a failed
catch-up's pending records, the cache-miss rule of damaged view records, the closed state of views,
the unknown-kind rule of catch-ups and the versions in the view key; the SIMD filters of the top-k
scan, the log-sum-exp of deposits, the loop check of replacements, the replace-once rule (in replay
and in verification), the path halving of chain links, the snapshot's tie to its journal, the rule
that a snapshot's rows name a record, the loop check of loaded snapshots and of Verify, the
no-commit rule of closing, the origin rules of the episode codec (a client of 1 to 255 printable
bytes, a model of 16), the refusal of older minds, the speaker of an episode's header, the
disjointness check of Shown records, the cut of a torn event tail, and in the conversation the
restore before the first turn, the reply in the reopened dialogue, the turn and reply in the next
Shown change, the removal of suppressed episodes (also pending ones), the scan of episodes said
during a turn, the rebase of a broken chain, the unbuffered writes of the event log and the end of
Pending at a reply; for the cost ruler the answer of a pending turn on resume, the rebuild of
missing rows and of missing transcript lines, the cut of a torn line, the stop between turns, the
resolution of relative dates, the session opened by the move, the start boundary of whole words and
the all-groups rule; the stop codes of the stop event and the rule that a suppressed message is not
pending; for the embedding view the read repair of damaged records, the tie of records to their
episodes' payloads, the committed-only catch-up, the signature from the stored value, the rebuild of
a lost signature file, the background catch-up of conversations, the serialization of embeddings on
the model, the passages kept from a log cut short (to the start of its last run), the token-less
passages left out, the check that the last passages and entries the headers vouch for are the
mind's, the range and owner of an entry's passages, the headers written again at opening, an intact
record of another mind (not damage) beginning the view again, the whole episode embedded again when
its split changed, the embedder's own tokens counted once per passage, owners and signatures in
place before the passage count, the repair of passages left behind, the owners of a whole run, the
passages left behind never found, the joining of sentences, a surrogate pair kept whole, and the
refusal of a conversation's own model as its embedder, the scale in its int8 scores, and the anchors
of its calibration (the reply's value, the 90th percentile, the direction of message-reply pairs,
the fixed seed, the reservoir, the rows ahead); for the recall measurement the tie rule of ranks,
all10, the message rows and the check of a reused mind; for the instruction-set layer the infinity
and NaN mask of half decoding (portable and AVX-512), the scale of int8 dots, the strict sign
comparison (AVX2), the shift and the floor of AVX-512's sign bits and GELU, the mean of its
LayerNorm, the second half of its half decoding, the divisor of the portable LayerNorm variance, the
bias correction of the VNNI Q8_0 panel and of its 16-block chain, the block order of the chain's
reduction, the accumulators carried across the panels' chunks (AVX-512 and AVX2), the second pass of
the AVX2 panel, the sign of the x86 block term, the row offset of `chain4`'s remaining blocks, the
ties, the sign mask and the second half's sum of the activation quantizer, the 32-bit wrap of the
kernel guards, the row ranges of the parallel quantization and the input and row each quantized row
comes from, the zero quantization of a block too small for its inverse scale, the infinity mask and
the subnormal selection of the 256- and 128-bit half decoders, the rows of each tile of the exact
path and its chunk size, the flush of the 512-bit Hamming byte sums and the rows of the portable
one, for the signature index the tie rule, the skip at the threshold and the merge order, for the
view's nearest passages the time window, for the view's readers the coverage check, the row set
covered before its record (with the window widened) and the similarity of a row not covered, for the
signature index the clearing of a row in a chunk never allocated, for KV session logs the segments
kept by a save, the cut of the file, the hash check, the chain of positions, the chain of tokens and
its seed, the state a failed save leaves, the segment holding a row and the hash over the tokens,
the save after every turn and the catch of a failed one, the fourth row and the fused tail of
`Gemm`, the normalization of the vector softmax, the head of the transposed keys in dense attention
and the pairing of each family's weight and vector kernels; for the host pool one job at a time, the
order of the queues, the move of a raised waiter, the exit of an interrupted one, the timed wait of
a held-back head, the reservation, the participants limit, the counting of loans, their passing
along a lock, the lending per tenure and the returning of `PriorityLock`, the stealing and the node
preference of chunk claims, the allowed CPUs of the NUMA nodes and the bit of the affinity mask; for
the encoder the step's rows in dense attention (also as the encoder passes them, and on the calling
thread), the attention scale, the last row of a row chunk, the token-type row, the head of a cut
text, the shape checks and the files of a split encoder; for the unigram tokenizer the merge of
unknown tokens, the zero score of user-defined pieces, the longest character-map key, the unknown
penalty, the split at user-defined pieces and its longest-first order, the prefix rule of the
normalizer and the last of two equal pieces; for the Jinja interpreter the stability of reversed
`sort` and `dictsort`, DEL under `ensure_ascii`, the sign, the negative limit, the letters of bases
past 16, the doubled underscores and the underscore after a prefix of `int`, the exact int64 bound
of a float's `int`, the underscores of `float`, the int64 bound of literals in every base, the
underscores and the base's digits of radix literals, the leading zero of decimal literals, the
digits and spaces of other scripts, the ASCII strip, the characters of a float, the base-0 leading
zero, the repetition of nothing, the bound of string repetition, a boolean indent and the 32-bit
bound of indents; for GGUF token ids their 32-bit bound, the 0xFFFFFFFF sentinel and a BOS outside
the vocabulary; for prompts the refusal of an empty one without BOS; for the sampler the id in its
ranks, -0 as +0, the heap's eviction of the worst rank, NaN in the argmax and in the weights, a row
of NaN, infinite logits and the most likely tokens passing the pre-filter; for MoE routing the limit
of infinite logits and its normalization, the rows the dispatch gathers, its counts reset between
steps, its last partial chunk and no empty one, its refusal of an unknown expert, NaN in the biased
routing and its reset of the taken experts; for loading the table capacity of a single sequence, the
`Int32.MinValue` vocabulary, the key/value heads and the checked sizes of llama2.c headers and the
row bound of host tensors; the pinned definition covers the chat-template rule and the file framing
of fingerprints. For Inkling 2 it covers the attention window, the relative extent, the sink logit,
the steering's forget term, the convolution history, the SiTU cap, the selection bias and the weight
scale of the experts, the blocks of the loop's bank, the log scale of full-attention layers, the
logit cap and the rows of one sequence in a step; in the sequence engine the injection checked
before it is appended, the state copies, each row's slot, waiting and preempting for state slots and
the checkpoints planned per chunk (and their rows in the step), the count of open runs that tells
waiting from failing; for `Llama3.Kv` the retention rule (wider and narrower), the retention after a
prefix match, the registration rule (every boundary, and without the shared end), the plan given
back by a truncate, by a park and by a release, and the planned rows; in the decoder the
checkpoint's positions, its reads of the old history, the position a checkpoint slot keeps,
checkpoints into a slot the step computes in, the slot position check and the distinct experts of
the routing. A test added for an invariant names it.

## 6. ARM64

`tools/test-arm64.sh` publishes the CPU test project and the CLI self-contained for linux-arm64 and
runs them in an arm64 container (podman by default, `ENGINE=docker` otherwise) through qemu-user,
so the real ARM64 JIT runs on an emulated CPU with DotProd, SVE and SVE2. It runs the `stories15M`
golden with `--cpu-isa neon` and `--cpu-isa portable`, then the CPU suite (ISA theories expand to
Portable and NEON). Requirements: qemu-user-static with binfmt registered; models are mounted from
`$LLAMA3_MODELS_DIR` when present.

## 7. RunPod

`tools/runpod.sh` prepares a RunPod pod whose network volume is mounted on `/workspace` and is run
again on every new pod (it skips what is done). It prints the hardware (GPUs with compute capability
and driver, the links between GPUs, the CPU topology and its instruction sets), installs the system
packages and the .NET SDK (`DOTNET_CHANNEL`, default 11.0) into the volume with the NuGet cache,
clones or updates the repository at `REF` (default `main`), builds it in Release and writes
`/workspace/env.sh` (the SDK on `PATH`, `LLAMA3_MODELS_DIR`, `$L` the CLI). `MODELS` names the model
sets to download from Hugging Face, resumed after an interruption and fetched again whole when the
file changed upstream: `test` (every model the suite looks up), `bench` (dense Llama and Qwen3 from
8B to 70B for large GPUs), `large` (Qwen3-235B-A22B Q4_K_M); `EXTRA` adds repository and path pairs.
Before a `bench`, `large` or `EXTRA` file is downloaded its GGUF header is read over HTTP ranges (a
server that does not answer ranges is refused), and a file whose architecture or tensor types the
loader does not accept is skipped with the reason. Files converted or quantized on the reference
machine (the F32 Qwen3-0.6B and three of its `matrix2` quantizations) are listed with the `rsync`
command that copies them. `TESTS=fast` or `TESTS=slow` then runs the suite from the repository (its
`global.json` selects Microsoft.Testing.Platform), the slow tier one test process at a time, with
`LLAMA3_REQUIRE_ALL=1` when the pod has a GPU (`STRICT=0` turns it off), and writes its log under
`/workspace/logs`. `MODELS_ONLY=1` only downloads (no SDK, repository, build or tests), for a cheap
CPU pod on the same volume. A Hugging Face token is taken from `HF_TOKEN` and kept only in `/root`
for the run.

## 8. Deviation of the integer CPU path

The int8 activation path is approximate by design. Qwen3's attention sink drives a few residual
dimensions to thousands at position 0; without outlier handling they set block scales that round the
rest of their blocks to zero, and the logits at position 0 deviate by tens of percent. The test on
Qwen3-0.6B Q8_0 (autotuned kernels, default outlier policy) asserts a relative logit error below 7%
at every position, position 0 included; that position 0 deviates more than four times as much with
`OutlierPolicy.Off`; and top-1 agreement with the exact path at all but one position. The remaining
error depends on the preferred family of the machine's CPU, never on timing. Greedy continuations
can differ from the exact path where the exact path itself is nearly tied; `--exact-cpu` removes the
deviation. The GPU's int8 path (same quantizer and outlier rule) deviates by as much and
`--exact-gpu` removes it.
