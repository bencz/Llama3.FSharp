# Llama3.FSharp: overview and documentation map

> Purpose of this documentation: give an LLM, or a person new to the project, a complete
> understanding of the code, its rules, data model and execution paths without reading the whole
> source. Each block is a standalone file. Start here (the map), then open the block you need.

## 1. What it is

An inference engine for decoder-only transformer models (Llama 2/3, Qwen2, Qwen3, Qwen3-MoE, and
Inkling 2) written in F# 11 on .NET 11. One device-agnostic implementation of the transformer runs
on the CPU, on NVIDIA GPUs through CUDA, or on both at once (hybrid), with memory planning, op-level
and multi-GPU placement, and weight streaming from pinned host memory; Inkling 2 has a decoder of
its own, on the CPU or one GPU, under the same sequence engine. It started from `llama3.cu`
(likejazz/llama3.cuda) and still reproduces its output byte for byte on the llama2.c `stories15M`
checkpoint.

## 2. Technology stack

| Concern | Technology |
|---|---|
| Language and runtime | F# 11, .NET 11, central package management, every warning an error |
| CPU kernels | `System.Runtime.Intrinsics` (AVX2, AVX-512 VNNI, ARM64 AdvSimd and DotProd) and portable `Vector<T>` |
| GPU kernels | ILGPU 1.5 (F# kernels compiled to PTX at runtime); only the NVIDIA driver is needed |
| Model formats | GGUF (memory-mapped, llama.cpp splits) and llama2.c checkpoints |
| Tests | xUnit v3 on Microsoft.Testing.Platform |

## 3. Layers

```
Llama3.CLI (+ Llama3.Mind) -> Llama3.Runtime ----------> Llama3.Backend.CPU  --+
(src/Hosts)                  (planning, execution,  +-> Llama3.Backend.CUDA --+--> Llama3.Core
                              sequence engine,      |                                (formats, model,
                              generation, facade)   |
                                                    +---------------------------------> tokenizers,
                                                                                         transformer,
Llama3.Kv (paged KV bookkeeping, depends on nothing) <-- Llama3.Runtime                    device abstraction)
Llama3.Storage (journal, sealed headers, directory claims, atomic files; depends on nothing) <-- Llama3.Runtime
Llama3.Simd (instruction-set layer; depends on nothing) <-- Llama3.Core (so every project), Llama3.Backend.CPU, Llama3.Mind
Llama3.Mind (src/Mind: a conversation's mind) --> Llama3.Runtime, Llama3.Storage, Llama3.Simd, Llama3.Core
```

- `Llama3.Core` knows no device: it defines `IComputeBackend` and runs the transformer as a
  pipeline of stages over whatever backends it is given.
- Backends implement `IComputeBackend` (and optionally `IWeightStreaming`).
- `Llama3.Runtime` discovers devices, estimates memory, plans placement, builds the execution
  engine and the sequence engine that runs every sequence of a model over it, and exposes the
  public API (`Llama3.load`, `Llama3Model`, `ChatSession`).
- `Llama3.Kv` is the host bookkeeping of a paged KV cache (blocks, prefix sharing, sessions,
  recurrent state slots). It depends on nothing and is tested on its own against a simulated
  device; the runtime's sequence engine keeps every sequence through it.
- `Llama3.Storage` keeps durable state: the crash-safe append-only journal, sealed 64-byte headers,
  directory claims and atomic file replacement.
- `Llama3.Simd` is the instruction-set layer: the ISA families and their detection, the span
  kernels every project uses (float dots, activations, normalizations, decoders and dots of stored
  vectors, sign bits) and the integer kernels of the ggml weight formats with quantized
  activations, each family in its folder. It depends on nothing.
- `Llama3.Mind` is a conversation's mind: names and layout under the root, the claim, the journal
  of episodes dated when they were said (NodaTime), decisions and what each turn showed, the
  episode table and recall, the cache of model fingerprints, the views derived per model from the
  journal, the mind's events, and the conversation of a mind with a model (runtime).

## 4. Repository map

| Path | Content | Doc |
|---|---|---|
| `src/Engine/Llama3.Core` | numerics, mapped storage, tensors and dequantization, model config and host model, encoder model, GGUF, fingerprints, tokenizers (BPE, SentencePiece, unigram), text by Unicode data, Jinja interpreter and chat protocol, loading (decoders, encoders), sampler, device abstraction, the step-decoder interface, transformer | 02, 03, 04, 08 |
| `src/Engine/Llama3.Kv` | block pool, chained hashing, sequences, sessions, recurrent state slots | 09 |
| `src/Engine/Llama3.Runtime` | options, device manager, memory estimate and scheduler, execution engine, Inkling 2's decoder, the sequence engine (admission, batching, the KV pool, recurrent state), generation, chat sessions and sessions in files, public facade, embedders (`IEmbedder`, `EncoderEmbedder`) | 04, 07, 08 |
| `src/Engine/Llama3.Simd` | ISA families and detection, lanes, span kernels and weight-format kernels per family (portable, x86, ARM), the group formats (IQ tables, unpacking, dots), dispatch | 05 |
| `src/Engine/Llama3.Storage` | journal (segments, records, commit file, group commit, recovery), sealed 64-byte headers, directory claims, atomic file replacement | 12 |
| `src/Mind/Llama3.Mind` | user and chat names, the mind's directory, claim and format marker, episodes, decisions and Shown records and their formats, the episode table, its snapshot and recall, model fingerprints, views (token, embedding by passages, the signature index), events, the conversation | 13 |
| `src/Backends/Llama3.Backend.CPU` | CPU topology and worker pool, row dots by tensor format, autotune, CPU backend, encoder kernels, Inkling 2's operations | 04, 05 |
| `src/Backends/Llama3.Backend.CUDA` | ILGPU kernels, device layouts, uploads and streaming, CUDA backend and platform, Inkling 2's operations | 06 |
| `src/Hosts/Llama3.CLI` | command line; the cost ruler (`bench conversation`) | 10 |
| `tests/` | CpuTests, CudaTests, KvTests, NumericalParityTests, StorageTests, MindTests, Shared | 11 |
| `tools/` | NumPy float64 references for Qwen3, Inkling 2 and bidirectional encoders (bert), gguf-py decodings of the group formats, ARM64 test script, RunPod pod preparation, the Unicode data generator | 03, 11 |
| `models/` | the llama2.c golden checkpoint and its tokenizer (GGUF models live outside the repository) | 02, 11 |

## 5. Documentation blocks

| Block | Subject |
|---|---|
| [01 Conventions and build](01-conventions-and-build.md) | build policy, coding rules, organization, test tiers |
| [02 Models, formats and loading](02-models-formats-and-loading.md) | GGUF, llama2.c, memory mapping, splits, validation, tensor formats |
| [03 Tokenization and chat protocol](03-tokenization-and-chat.md) | byte-level BPE, SentencePiece, Jinja interpreter and chat protocol, UTF-8 streaming, text by Unicode data |
| [04 Transformer and device abstraction](04-transformer-and-device-abstraction.md) | `IComputeBackend` over the rows of a step, paged KV pools, steps and stages, batched MoE, observers, profiler, step decoders and Inkling 2 |
| [05 CPU backend](05-cpu-backend.md) | the instruction-set layer (`Llama3.Simd`: families, span and weight kernels, int8 activations), autotune, worker pool, topology, encoder kernels |
| [06 CUDA backend](06-cuda-backend.md) | ILGPU kernels, device layouts, uploads, weight streaming |
| [07 Runtime planning and execution](07-runtime-planning-and-execution.md) | options, devices, memory estimate, placement plans, execution engine, facade |
| [08 Generation, sessions and sampling](08-generation-sessions-and-sampling.md) | the sequence engine, generating, chat sessions and their files, sampler, thinking channel |
| [09 KV bookkeeping](09-kv-bookkeeping.md) | `Llama3.Kv`: blocks, prefix sharing, sessions, recurrent state |
| [10 Command line](10-cli.md) | `llama3` options and behavior |
| [11 Testing and validation](11-testing-and-validation.md) | test suites, references, golden output, ARM64, deliberate-bug checks |
| [12 Durable storage](12-durable-storage.md) | `Llama3.Storage`: journal, recovery, sealed headers, directory claims, atomic files |
| [13 The mind on disk](13-mind.md) | `Llama3.Mind`: names and layout, the claim and format marker, episodes, decisions, the episode table and recall, views, model fingerprints, Shown records, the conversation, events |

## 6. Glossary

| Term | Meaning |
|---|---|
| Backend | an `IComputeBackend` implementation for one device (the CPU, or one CUDA device) |
| Stage | one decoder layer as the transformer runs it: attention backend, FFN backend, KV backend with its pool and pool layer |
| Placement | where each part of each layer computes (`OnCpu`, `OnGpu i`) and where its KV cache lives |
| Resident / Streamed | weights kept on the device versus copied in from pinned host memory every step |
| Host model | the model's tensors on the host (`HostModel`), possibly views into a mapped file |
| Block | `BlockSize` consecutive token positions of a paged KV pool (every hosted layer, keys and values) |
| Step | one run of the decoder over a batch of rows (tokens of any number of sequences) |
| Session | a sequence kept between two requests (`Llama3.Kv`, parked in the sequence engine's pool); `ChatSession` is a multi-turn chat kept as one |
| Provenance | where a token came from (system, prompt, sampled, injected, spliced; none for memory) |
