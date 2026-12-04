# Conventions, build policy and organization

> Cross-cutting block: how code is written in this repository. Follow these rules when generating
> or changing code so the result fits the rest of the project. `AGENTS.md` holds the hard rules for
> agents (approval, commits, documentation).

## 1. Build policy

`Directory.Build.props` applies to every project:

- `TargetFramework` net11.0, `LangVersion` latest, deterministic builds, invariant globalization.
- `TreatWarningsAsErrors`, `MSBuildTreatWarningsAsErrors` and `CodeAnalysisTreatWarningsAsErrors`
  are on; F# warnings 1182 (unused bindings) and 3390 (malformed XML doc comments) are turned on.
  Warnings are fixed at the cause, never suppressed.
- `GenerateDocumentationFile` is on for library projects (XML doc comments are checked); test
  projects turn it off because their method names are sentences.
- `TieredPGO` on; workstation, non-concurrent GC.
- FSharp.Core is referenced explicitly (`DisableImplicitFSharpCoreReference`) because central
  package management cannot version the SDK's implicit reference. Versions live in
  `Directory.Packages.props`.
- `global.json` selects Microsoft.Testing.Platform as the test runner.

## 2. Coding rules

The quality bar is that of a production engine, never tutorial code: functional domain modeling
(discriminated unions, struct unions on hot paths, active patterns, `inline` and statically
resolved type parameters), the full .NET runtime (hardware intrinsics, spans and byrefs,
struct-of-arrays layouts, lock-free protocols with explicit ordering) and bit-level techniques
(packed encodings, branchless selection, power-of-two masks, bit counting) are the default tools.
Complex code is accepted when it is faster, more exact or more scalable, provided its invariants are
documented, tested and its gains measured. The specific rules:

- **Text:** English and ASCII in code, comments, XML docs, documentation and user-visible
  messages; no emoji and no em dash. Mathematical notation is ASCII (`sum(q*x)`, `->`, `>=`).
- **No nullable reference types.** Absence is `option` or `voption`; `null` is handled only at
  interop boundaries.
- **Hot paths allocate nothing per token:** spans and `MemoryMarshal` instead of copies, reusable
  buffers owned by the component, struct records and value options, no closures on the per-token
  path (claim/release pairs in `finally` blocks instead of lambdas). The CPU path is covered by an
  allocation test ([11](11-testing-and-validation.md)); a change to a hot path keeps it passing.
- **SIMD through byrefs:** `Vector128/256/512.LoadUnsafe(ref ...)`, `MemoryMarshal` and `Unsafe`
  over byrefs (including byrefs into memory-mapped files); no `NativePtr` and no pointer types.
  Kernels reach optimized code through tiered compilation (on-stack replacement for loops, then tier
  1 with dynamic PGO); the F# compiler does not emit `MethodImplOptions.AggressiveOptimization`, so
  it is not used. The Q8_0 and group-format kernels are warmed by the autotune before a model runs
  (the float, Q4_K and Q6_K kernels are not timed: they warm up on the first steps).
- **Nothing sized for one machine:** thread counts, chunk counts, budgets and capacities are
  derived from the machine (topology, measured free memory, device properties) or configurable.
- **Exactness:** numerical paths are tested against independent references; when a faster path
  changes numerics (int8 activations), the deviation is measured and documented.
- **Model independence:** behavior comes from model metadata (GGUF keys, the chat template,
  special tokens) rather than from model-specific strings or word lists. The conversation format,
  the end-of-turn, reasoning and tool-call tokens and the stop tokens are taken from the model's
  own chat template and keys (see [02](02-models-formats-and-loading.md) and
  [03](03-tokenization-and-chat.md)).
- **Kernels for ILGPU** are curried F# module functions bound with F# 11 direct delegates; the
  CUDA project disables tail calls (ILGPU rejects the `tail.` prefix). Unsigned integers are
  converted to float through `int` in device code (`conv.r.un` goes through float64).

## 3. Organization

- Solution folders mirror the directories: `src/Engine`, `src/Backends`, `src/Hosts`, `tests`,
  `tools`, `docs`; `Solution Items` holds the build files, `README.md` and `AGENTS.md`.
- Each project is split by responsibility (for example `Numerics`, `Storage`, `Tensors`,
  `Formats`, `Tokenization`, `Loading`, `Inference` in Core; `Isa`, `Lanes`, `Contracts`,
  `Portable`, `X86`, `Arm`, `Dispatch` in Simd; `Platform`, `Kernels` in the CPU backend;
  `Kernels`, `Memory` in CUDA;
  `Configuration`, `Devices`, `Planning`, `Execution`, `Serving`, `Sessions`, `Generation`,
  `Embedding` in Runtime).
- F# compile order follows dependencies; a new file is placed in the folder of its domain and in
  the matching position of the `.fsproj`.
- Internal APIs shared with tests use `InternalsVisibleTo` (Llama3.Core, Llama3.Kv, Llama3.Storage,
  Llama3.Runtime, Llama3.Mind) rather than widening visibility.

## 4. Test tiers

| Tier | Command | Content |
|---|---|---|
| Fast | `dotnet test --solution Llama3.FSharp.slnx -c Release` | everything except large models; runs on every change |
| Slow | `LLAMA3_SLOW_TESTS=1` and `--max-parallel-test-modules 1` added | end to end on Qwen3-30B-A3B (about 19 GB), one test process at a time on the GPU |
| Strict | `LLAMA3_REQUIRE_ALL=1` added | a missing GPU or model fails the test instead of skipping it |
| ARM64 | `tools/test-arm64.sh` | the CPU suite and the golden run on linux-arm64 under qemu |
| RunPod | `tools/runpod.sh` | prepares a pod (SDK, build, models) and runs the suite on its GPUs |

GGUF models are looked up in `~/models` or `$LLAMA3_MODELS_DIR`. See
[11](11-testing-and-validation.md).

## 5. Validation before a change is complete

```bash
dotnet build Llama3.FSharp.slnx -c Release           # zero warnings
dotnet test --solution Llama3.FSharp.slnx -c Release
git diff --check
LC_ALL=C git grep -n -P '[^\x00-\x7F]' -- ':!tests/NumericalParityTests/data' ':!tests/CpuTests/FormatTests.fs' ':!tests/Shared/GgufWriter.fs'
```

The last command reports only intentional test data (Unicode tokenizer inputs, model prompts).
