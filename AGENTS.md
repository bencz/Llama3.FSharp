# AGENTS.md

Instructions for coding agents working in Llama3.FSharp: an inference engine for Llama/Qwen-family
models written in F# 11 on .NET 11, with CPU, CUDA (ILGPU) and hybrid execution. The rules marked
HARD RULE are binding; everything else describes how the repository is meant to be worked on.

Before changing anything, read the documentation in `docs/` (start at
`docs/00-overview-and-map.md`, then the blocks of the area being changed) and the code of that
area. The documentation says where things live and which rules and invariants hold; the code is
the final authority. The plan and the engine design are kept outside the repository, in the
tracker the user maintains; this repository describes only what is implemented (see Durable
documentation).

## Documentation always up to date (HARD RULE)

**EVERY CHANGE KEEPS THE DOCUMENTATION IN `docs/` UP TO DATE, IN THE SAME COMMIT. A CHANGE WITH
STALE DOCUMENTATION IS NOT FINISHED. STALE DOCUMENTATION IS A BUG.**

- Before working on an area, read its blocks in `docs/` (and `docs/00-overview-and-map.md`) to
  understand where things live and which rules and invariants hold.
- While changing code, update every block whose content the change touches: behavior, APIs,
  options, defaults, invariants, file layout, tests and validation. Update the map when files,
  projects or blocks move. `README.md` and `AGENTS.md` are updated too when what they say changes.
- When a change reveals that the documentation was already wrong, fix it in the same change.
- Before every commit, read the documentation diff together with the code diff; the independent
  reviewer checks that the documentation matches the code.
- How documentation is written is in "Durable documentation" below.

## Explicit user approval before any addition (HARD RULE)

**DO NOT CREATE OR ADD ANYTHING WITHOUT THE USER'S EXPLICIT PRIOR AUTHORIZATION.**

- Before adding any functionality, configuration, dependency (NuGet package included), file,
  project, public API or architectural component, tell the user what you propose, explain its
  purpose and impact, and wait for explicit confirmation.
- A specific addition explicitly requested or already confirmed by the user is authorized. Do not
  extend that authorization to other additions. A clear positive reaction to a proposal the user
  was shown approves exactly what was shown.
- Do not invent requirements under the justification of best practices, security, production
  readiness, optimization or UX. Propose them for approval before implementing them.
- If a new decision is necessary and has not been authorized, stop that part of the work, ask and
  wait.

## Complete implementations (HARD RULE)

- Never leave parts "for later". When a design or a review names a piece, implement and test it in
  the same change. If something truly cannot be done (hardware, a missing model, access), say so
  plainly with the reason instead of listing it as later work.
- Think before implementing: read the relevant code and docs again, understand the problem, then
  write the code. When a result is wrong, look for the cause in our implementation before blaming
  the model or the hardware.

## Real implementations, deep tests (HARD RULE)

**NEVER WRITE A STUB, A FAKE OR A SPECIAL CASE IN PRODUCTION CODE TO MAKE A TEST PASS. NEVER BE
LAZY WITH TESTS.**

- Production code never knows it is under test: no stub methods, no placeholder returns, no values,
  branches or shortcuts that only serve the tested input. Code that works for the test and fails
  for anything else is a bug, however green the suite is.
- Every implementation is complete and general: it handles every input its contract allows, not
  the ones the tests happen to use.
- Tests go deep. Besides the plain case they cover:
  - **mixtures**: features combined, as real use combines them (several sessions at once, a restart
    in the middle of a conversation, a model change under an existing store);
  - **edge cases**: empty, single, huge, Unicode of every script, boundaries of every limit;
  - **failure**: corrupt and truncated input, crashes at every write step, concurrency and races;
  - **adversarial input**: content built to break the invariant under test;
  - **deliberate bugs**: a core invariant is checked by breaking it on purpose and seeing the
    tests fail.
- Test doubles stand only at true outside boundaries, they live in the test projects, and they
  never replace the logic under test.

## Quality bar: a production engine, not tutorial code (HARD RULE)

**THE QUALITY BAR IS EXTREMELY HIGH. DO NOT WRITE SIMPLE OR TUTORIAL CODE. USE THE MOST ADVANCED
AND POWERFUL TOOLS OF F# AND .NET, AND DO NOT BE AFRAID OF COMPLEX CODE WHEN IT IS THE RIGHT CODE.**

- **Functional design to the full.** Model the domain with discriminated unions (struct unions on
  hot paths), records, active patterns, exhaustive matching, immutable data at the boundaries,
  computation expressions where they clarify control flow, `inline` and statically resolved type
  parameters for zero-cost generic numerics, units of measure where they prevent unit errors.
  Mutation is local and contained behind a functional surface.
- **The .NET runtime as a machine.** Hardware intrinsics (`Vector128/256/512`, AVX2, AVX-512, VNNI,
  AdvSimd, DotProd) and `Vector<T>`; `Span`, `ReadOnlySpan`, `byref`, reinterpretation through
  `MemoryMarshal` and `Unsafe` over byrefs, including byrefs into memory-mapped files (no
  `NativePtr` or pointer types); struct-of-arrays layouts sized for cache lines; pooled and reused
  buffers; tiered compilation with dynamic PGO (F# does not emit `AggressiveOptimization`: warm
  hot kernels instead); the newest stable F# and .NET features (F# 11 direct delegates,
  `Task.parallelLimit`), not preview ones.
- **Bit-level engineering.** Bit manipulation, packed encodings, branchless selection,
  population counts, leading/trailing zero counts, power-of-two masks and shifts instead of
  division, hashing over raw bytes, lock-free protocols with explicit memory ordering
  (`Interlocked`, `Volatile`) when they beat locks.
- **Allocation-free hot paths.** Nothing on the per-token path allocates in steady state (opt-in
  observers that copy data excepted). Verify it with allocation counters when changing a hot path;
  do not assume it.
- **Complexity is earned, never avoided out of caution.** Advanced code is welcome when it is
  faster, more exact or more scalable; it must still be correct by construction, carry XML docs that
  state its invariants, be covered by tests (including deliberate-bug checks for core invariants)
  and have its gains measured.

## Warnings are errors (HARD RULE)

**EVERY WARNING IS AN ERROR.**

- `Directory.Build.props` sets TreatWarningsAsErrors for the compiler, MSBuild and code analysis,
  and turns on FS1182 (unused bindings) and FS3390 (malformed XML doc comments).
- Fix the cause of a warning. Never silence it with `#nowarn`, `NoWarn`, lowered severity or a
  suppression attribute without the user's explicit authorization for that specific case.
- A change is not complete while any warning remains.

## No emoji, no em dash, English ASCII text (HARD RULE)

- **Emoji and the em dash character are forbidden** in every line written or changed: source,
  comments, XML docs, user-visible and error messages, documentation and commit messages. Use a
  period, comma, colon, parentheses or a plain hyphen instead.
- Code, comments and documentation are written in English and in ASCII. Mathematical notation is
  written in ASCII too (`sum(q*x)`, `->`, `>=`). Unicode stays only where it is test data (tokenizer
  inputs, model prompts).
- Conversation with the user is in Brazilian Portuguese.

## Commits (HARD RULE)

- **NEVER ADD A `Co-Authored-By` TRAILER (OR ANY OTHER AGENT ATTRIBUTION) TO A COMMIT MESSAGE.**
  This includes `Co-authored-by:`, `Assisted-by:` and `Generated-by:`, and holds for messages
  written, suggested or prepared for the user.
- **Before every commit**, an independent reviewer agent reads the whole diff (one reviewer per
  area for large changes); its findings are fixed or answered before committing. The covering
  tests run, and the documentation is updated in the same commit.
- Use agents only for that review. Any other use of agents (implementation, research, exploration)
  needs the user's authorization; do that work in the main session. Never leave agents or
  background processes running when the user may need to restart the machine.
- The user authorizes `git add`, `git commit` and `git push` in this repository, within these
  rules.

## Branches, remotes and confidentiality (HARD RULE)

- `origin` is the private repository `github.com/ThalaHive/Llama3.FSharp`; `main` and `colmeia`
  are pushed there.
- `main` is also published in the public repository `github.com/bencz/Llama3.FSharp`. Only `main`
  ever goes there. Before any public push, an independent reviewer checks every commit reachable
  from `main` for secrets and for confidential vocabulary: colmeia, ThalaHive, hive, and the terms
  of the Colmeia section in their brain-system sense (brain, cortex, thalamus, areas, sleep, immune
  system, quorum, honey, engram, mycelium, castes, metacognition). Generic engineering uses of these
  words (a worker pool that sleeps) are not confidential.
- The `colmeia` branch holds the confidential brain system (see Colmeia). Nothing of it (code,
  comments, documentation, commit messages, plans, design notes) may reach `main` or any public
  place. `AGENTS.md` on `main` is a neutral version of this file: it omits the Colmeia section, the
  private remote and branch, the confidential word list and private paths (it names a data directory
  outside the repository instead); everything else is kept in step. Generic engine code written on
  `colmeia` uses neutral vocabulary (sessions, budgets, priorities) so it can later move to `main`
  with the user's approval.
- Never commit secrets, tokens, credentials or private paths. Model files other than the small
  llama2.c golden checkpoint in `models/` stay out of the repository (`*.gguf` is ignored).

## Durable documentation (HARD RULE)

**DOCUMENTATION DESCRIBES ONLY THE CURRENT IMPLEMENTED STATE. IT IS NEVER A CHANGELOG, WORK LOG,
PLAN, REVIEW REPORT OR RECORD OF USER/AGENT DECISIONS.**

- `docs/` is the canonical documentation: numbered blocks (`NN-subject.md`) indexed by
  `docs/00-overview-and-map.md`, each opening with a purpose blockquote and the code it covers.
  Integrate information into the block and section it belongs to instead of appending sections;
  a new block needs the user's approval and an entry in the map.
- `README.md` is the front page only: what the project is, quick start, the table of measured
  results and a pointer to `docs/`. It does not duplicate the documentation. The measured-results
  table (hardware, model, tokens per second) is the one place for performance numbers; it states
  current figures, is updated when a change moves them, and never narrates a run.
- Do not create a Markdown file (design note, plan, report, audit, summary) unless the user
  explicitly authorizes that exact file and its purpose.
- Never narrate when, in which commit or session, by whom or why behavior was introduced or
  changed. Do not document proposed or unimplemented behavior; plans live in the tracker.
- Never store execution results, dated evidence or temporary verification notes in documentation.
  Report validation results to the user instead.
- Before committing, read the whole documentation diff and remove temporal narration, duplicated
  explanations, dangling references and claims the code does not support.

## Engineering rules

- **Nothing sized for one machine.** No constant tied to a core count, a GPU count, a VRAM size or
  a concurrency level. Derive from the machine (topology, measured free memory, device
  capabilities) or make it configurable; the code must scale from this workstation to 256-core and
  multi-GPU hosts.
- **Portable CPU code.** Everything written per instruction set lives in `Llama3.Simd`
  (`Isa`, `Lanes`, `Contracts`, `Portable`, `X86`, `Arm`, `Dispatch`); each family inherits the portable
  `Vector<T>` implementation and overrides what its instructions do better, and every path is
  validated on ARM64 with `tools/test-arm64.sh`.
- **No F# nullable reference types** (`| null` annotations). Use options and value options; handle
  null only at interop boundaries.
- **Organization by responsibility.** `src/Engine` (Core, Kv, Runtime, Simd, Storage),
  `src/Backends` (CPU, CUDA), `src/Hosts` (CLI), `src/Mind` (Mind, on `colmeia` only), each
  project split into responsibility folders, mirrored as solution folders in
  `Llama3.FSharp.slnx`. Before adding a file, decide which domain and folder it belongs to.
- **Exactness first.** Engine changes keep results exact against the existing references (the
  float64 reference model, the llama3.cu golden, batched equal to sequential). Performance claims
  are measured, and every finished point is reported to the user with a before/after comparison of
  speed, quality and cost, including what got worse or was not measured.
- **Model independence.** No model- or family-specific strings, word lists or prompt text in code;
  behavior comes from the model's own metadata (GGUF keys, chat template, special tokens).

## Machine and environment

- The user keeps the solution open in Rider: do not delete `bin`/`obj` without saying so first
  (it breaks the IDE's restore state; suggest Reload All Projects if the editor turns red).
- When the user asks for the CPU or GPU to be free, stop heavy work and start nothing new until
  they say so. Never share the GPU between a measurement and another job.
- Large outputs (logs, dumps, model outputs) go under `~/colmeia-data`, never to `/tmp`: it is
  RAM-backed on this machine.
- Remote GPUs (RunPod) are used only for measurements the user approves; delete the pod when the
  work is done and report the cost.

## Validation

```bash
dotnet build Llama3.FSharp.slnx -c Release                 # zero warnings
dotnet test --solution Llama3.FSharp.slnx -c Release        # fast tier, run on every change
LLAMA3_SLOW_TESTS=1 dotnet test --solution Llama3.FSharp.slnx -c Release   # slow tier (large models)
LLAMA3_REQUIRE_ALL=1 ...                                    # a missing GPU or model fails instead of skipping
tools/test-arm64.sh                                         # after touching CPU kernels
git diff --check
LC_ALL=C git grep -n -P '[^\x00-\x7F]' -- ':!tests/NumericalParityTests/data' ':!tests/CpuTests/FormatTests.fs' ':!tests/Shared/GgufWriter.fs'
```

The last command must report only intentional test data. Models for the tests are looked up in
`~/models` or `$LLAMA3_MODELS_DIR`. Core invariants (such as the KV bookkeeping in `Llama3.Kv`) are
also checked by introducing a deliberate bug and confirming the tests fail.

## Colmeia (branch `colmeia` only)

Colmeia is a brain-like system built around an LLM cortex: areas as small computers that talk only
by binary messages (Smalltalk-style late binding, a VM with a supervisor, `doesNotUnderstand` that
teaches), an exact ALU called between two tokens, a memory substrate recalled by activation, sleep,
an immune system, quorum, the KV of each conversation kept as state, taps and metacognition.

### Premises (HARD RULE on this branch)

Every design and every change on `colmeia` serves these premises; a design that contradicts one is
wrong, however well it measures on something else.

- **Integrated, not a plugin.** The engine's host is the colmeia host: minds are engine sessions,
  areas run on the process's worker pool, the request classes of minds are the scheduler's
  priorities, every model of the brain (cortex, castes, specialists, embedders, the twin) is a
  model of the same host, and the hook between two tokens and the taps are used from inside. No
  part of colmeia reaches the engine through an outside API, and engine work exists to serve a
  colmeia part. The architecture and its plan live in the tracker.

- **There is no context window.** The cost of a turn does not depend on how long the conversation
  has been: GPU time, prefill tokens and KV bytes per turn stay flat as a conversation grows from
  minutes to years. The cortex sees a bounded working memory chosen by activation (what was just
  said, similarity, exact words, links), never cut by position or kept for being recent. What was
  just said is the most active memory, not the tail of a transcript.
- **Conversations last years.** One conversation may run for years, across restarts, crashes and
  model changes: a power cut loses at most the turn in flight, a restart continues where it
  stopped, and the substrate scales to millions of memories per conversation without loading
  everything into RAM.
- **Time is first class.** Everything is dated when it was said (not when it was processed). A
  replaced fact is history, not noise: the past comes with the present, and spans (since when, for
  how long) are computed by the system in calendar units, never left to the model's arithmetic.
  Relative dates ("yesterday") resolve against the date of the message that said them. Temporal
  order ("what came first", "which part of the conversation") is answerable, and events carry times.
- **A brain, not a retriever.** It is never top-k text pasted into a prompt with a recent window
  and summaries (RAG). Memory reaches the cortex as state: its own KV kept between turns, KV of
  memories made in their neighborhood, gated additions to the residual stream, attention over its
  own past chosen by its own queries.
- **Episodes are the truth.** Text is the truth; tokens, embeddings, KV and signatures are caches
  keyed by a model fingerprint and rebuilt from text. Areas decide and link episodes; they never
  rewrite them. Auxiliary models answer short questions; they write no text into memory.
- **Verified before it enters.** Anything written into the model's state (a vector, a KV block)
  passes a check first, on the backend that serves it; superseded and suppressed memories never
  enter.
- **The cortex is the last resort.** An area that can answer, answers; what the cortex answers once
  leaves something behind (a reflex, a rule, a method) so it is not asked again. The share of turns
  and steps that need the cortex goes down over time.
- **Areas are objects.** Each area is a VM object with its own model slot (the cortex, a caste
  adapter, a specialist of another family, or none), messages are binary, behavior is late bound,
  `doesNotUnderstand` asks a peer or teaches instead of failing, and a supervisor isolates what
  keeps failing. The VM runs on the CLR and uses F#'s functional structure.
- **Performance first, at server scale.** Hundreds of users with many conversations each, served by
  one engine: one KV pool, one prefix cache, one scheduler, where a live turn has priority over
  background work. Most of the brain runs on the CPU (VM, ALU, substrate, judges); the GPU runs the
  cortex and its castes. SIMD, bit-level formats and compact binary encodings everywhere; no JSON
  on hot paths or on disk.
- **Permanent memory is in force all the time.** The user's rules (global, per user, per
  conversation) and the system's knowledge of itself are standing state or VM methods, not recalled
  by similarity.
- **Long texts are documents, not messages.** A book or a long paste goes to the reader and study
  areas and is reached by activation like any memory.
- **Nothing hard-coded, never tied to a model.** No word or phrase lists, no model-specific
  strings; what reads text is learned, judged by a model or comes from Unicode data. Layers are
  chosen by fraction of depth, protocols by the chat template. Trained parts are optional slots.
- **Measured before built,** on at least two model families; the cost ruler comes first, and each
  step names the measurement that accepts it.
- **Engine primitives are native.** Sessions, KV splice, token injection, taps, priorities and the
  hook between two tokens are parts of this engine, not add-ons, and they stay exact.

### References

- The llama.cpp fork (`~/programming/llama.cpp`, branch `colmeia`, `docs/colmeia*.md`) and the vLLM
  fork (`~/programming/ThalaHive/vllm`, `docs/colmeia-vllm.md`, `vllm/colmeia/`) are references,
  never sources of code. Bring their ideas, formats and measurements (and the failures they
  document, such as model-written summaries inventing facts); design each part again for this
  engine.
