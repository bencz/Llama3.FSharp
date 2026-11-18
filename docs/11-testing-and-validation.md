# Testing and validation

> Block on how correctness is established: the test projects and what each checks, the independent
> references they compare against, how GPUs and models are found, and the ARM64 run. Code: `tests/`,
> `tools/`.

## 1. Projects

| Project | Content |
|---|---|
| `tests/CpuTests` | formats and dequantization, CPU kernels per ISA, loader, runtime (sampler, planner, generation), chat sessions |
| `tests/CudaTests` | every GPU kernel against float64 or CPU references |
| `tests/KvTests` | `Llama3.Kv`: unit tests and model-based random tests against a simulated device |
| `tests/NumericalParityTests` | end to end against `llama3.cu`'s golden output, the NumPy reference and the float64 reference model; every placement |
| `tests/Shared` | linked into the projects (not referenced): `TestSupport`, `ReferenceModel`, `GgufWriter` |

All use xUnit v3 on Microsoft.Testing.Platform (`dotnet test --solution Llama3.FSharp.slnx -c
Release`). `NumericalParityTests` disables test parallelization (large models, one GPU).

## 2. Prerequisites and skipping

- `TestSupport.repoRoot` finds the directory containing `Llama3.FSharp.slnx`; the llama2.c golden
  checkpoint and tokenizer are in `models/`.
- GGUF models are looked up in `$LLAMA3_MODELS_DIR` or `~/models` (for example
  `Qwen3-0.6B-F32.gguf`, `Qwen3-0.6B-Q8_0.gguf`, the Qwen3-30B-A3B MoE).
- A missing GPU or model skips the test (`skipUnavailable`); with `LLAMA3_REQUIRE_ALL=1` it fails.
- `LLAMA3_SLOW_TESTS=1` enables the end-to-end MoE test.

## 3. Independent references

- **Golden output:** `stories15M` must reproduce `llama3.cu`'s output byte for byte in seven
  configurations: CPU, CPU portable kernels, GPU, hybrid 3+3, KV on the host, full streaming, mixed
  streaming. CPU and GPU logits must agree at every position.
- **NumPy float64 reference** (`tools/reference/qwen3_reference.py`): a Qwen3 forward pass with its
  own GGUF reader and Hugging Face semantics (`rotate_half`), sharing no code with the engine. Its
  output for Qwen3-0.6B F32 is stored in `tests/NumericalParityTests/data`; the engine must match
  the top-1 token at every position and the top-10 logits within 2e-3 on CPU, GPU and hybrid.
- **float64 reference model** (`tests/Shared/ReferenceModel.fs`): synthetic dense and MoE models and
  a forward pass written from the model definition (pre-norm decoder, GQA, RoPE in both modes, QK
  norm, SwiGLU, softmax then top-k then renormalized MoE routing).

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
- **Loader:** the GGUF writer serializes synthetic models with a tokenizer and a ChatML template, as
  single files and as three-way splits; mapped and buffered loading must give identical payloads and
  the reference logits. Malformed files (huge strings or arrays, bad alignment, unknown types,
  truncation, data past the end) must be rejected.
- **Tokenizer:** byte-level BPE ids identical to `llama-tokenize` (accents, CJK, emoji, digits,
  contractions, special tokens); special-token markup in user text is never a control token.
- **CPU kernels:** every ISA available on the machine against exact references; single elements
  decoded alone equal the full decoder; dominant outliers leave their block (two comparable
  outliers in one block both leave) and the corrected integer dot follows the float dot on every ISA
  and format; multi-row integer dots equal to the single-row dots bit for bit for every ISA, format,
  row count and offset; matrix products split over activation rows, with outliers planted in some
  rows, equal to the single-row dots; BF16 rows, the
  worker pool (thousands of back-to-back jobs, failure propagation), MoE routing with NaN logits.
- **CPU paths against each other** (NumericalParityTests): on Qwen3-0.6B Q8_0 the GPU matches the
  exact CPU path within 1e-3 relative error at every position, and the integer path stays within the
  bound of section 7.
- **Steady state:** on the CPU (exact and integer paths, dense and MoE), forward passes with and
  without logits and chat sampling with a repetition penalty allocate nothing: one thread runs every
  chunk on the calling thread and, after a warm-up past the repetition window and the first
  attention on the worker pool, five consecutive windows of 64 steps must each allocate zero
  bytes.
- **GPU kernels:** against float64 or the CPU backend, over several rows per call: six storage
  formats including BF16, shapes with row tails, Q8_0 block tails and rows beyond shared memory;
  norms, bias, RoPE at per-row positions with and without factors; paged attention over shuffled
  block tables with rows of different lengths, from 1 to 13002 positions, head sizes 48 to 256
  (whole and partial warps of lanes), a row alone equal bit for bit to the same row in a batch and
  over a copied block; KV writes; key summaries against a host recount, and copied with their
  block; gather, scatter and rank-ordered weighted rows.
- **Sessions:** on a synthetic GGUF with greedy decoding: a turn cancelled before or during its
  prompt leaves the session as it was and the conversation then continues token for token like an
  uninterrupted one; interleaved sessions replay correctly; a sampled stop token is replaced by the
  template's end of turn; an oversized prompt raises `ContextOverflowException` without side
  effects; streamed pieces reassemble the result. Incremental chat equals replaying the
  conversation.
- **KV bookkeeping:** a simulated device (`tests/KvTests/DeviceModel.fs`) stores in every KV slot
  and state slot the identity of what produced it (the whole token prefix, its namespace and extra
  key). Thousands of random operations (open, prefix hits, single and batched steps with one copy
  replay, sampling, fork, truncate, park and resume, release) on small pools under constant
  pressure, for attention-only and hybrid models, check after each operation that every sequence
  reads exactly its own KV and state; that reference counts match an independent recount; that
  registered blocks are never written and never hold spliced tokens; that no block is shared across
  namespaces or extra keys; that sessions stay within budget; that a reservation never trims a more
  urgent session and changes nothing when it fails; and that an open or fork fails only when no
  yielding session holds a state slot.

## 5. Deliberate-bug checks

Core invariants are also verified by mutation: a deliberate bug is introduced into the code an
invariant depends on, and the suite must fail. For `Llama3.Kv` this covers copy-on-write of
registered blocks, the last prompt token never being covered by a prefix hit, namespaces and extra
keys, the priority rule, the session budget, the parent registration checked by lookups, chain
re-registration after eviction, orphan eviction, the order and credit rules of reclaim, checkpoint
release under pressure and the failure memo. A test added for an invariant names it.

## 6. ARM64

`tools/test-arm64.sh` publishes the CPU test project and the CLI self-contained for linux-arm64 and
runs them in an arm64 container (podman by default, `ENGINE=docker` otherwise) through qemu-user,
so the real ARM64 JIT runs on an emulated CPU with DotProd, SVE and SVE2. It runs the `stories15M`
golden with `--cpu-isa neon` and `--cpu-isa portable`, then the CPU suite (ISA theories expand to
Portable and NEON). Requirements: qemu-user-static with binfmt registered; models are mounted from
`$LLAMA3_MODELS_DIR` when present.

## 7. Deviation of the integer CPU path

The int8 activation path is approximate by design. Qwen3's attention sink drives a few residual
dimensions to thousands at position 0; without outlier handling they set block scales that round
the rest of their blocks to zero, and the logits at position 0 deviate by tens of percent. The test
on Qwen3-0.6B Q8_0 (autotuned kernels, default outlier policy) asserts a relative logit error below
7% at every position, position 0 included; that position 0 deviates more than four times as much
with `OutlierPolicy.Off`; and top-1 agreement with the exact path at all but one position. The
remaining error varies slightly with the ISA the autotune picks. Greedy continuations can differ
from the exact path where the exact path itself is nearly tied; `--exact-cpu` removes the
deviation.
