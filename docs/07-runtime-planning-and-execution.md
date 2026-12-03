# Runtime: options, devices, planning and execution

> Block on `Llama3.Runtime` up to the point where a model is ready to generate: the options, device
> discovery, the memory estimate, the placement plan for every execution mode, the execution engine
> that materializes it, and the public entry points.
> Code: `src/Engine/Llama3.Runtime/{Configuration,Devices,Planning,Execution}` and `Llama3.fs`.

## 1. Options (`Configuration/Options.fs`)

`ModelOptions` (`ModelOptions.Default` in parentheses):

| Field | Meaning |
|---|---|
| `ExecutionMode` (Hybrid) | `CpuOnly`, `GpuOnly` (everything computes on GPUs, streaming weights that do not fit) or `Hybrid` (layers split between GPUs and the CPU by budget) |
| `Devices` ([]) | GPUs to use, in pipeline order (`CUDA id`); empty means every GPU; only `CPU` means CpuOnly |
| `UseCpuFallback` (true) | run on the CPU instead of failing when a GPU is missing or too small |
| `GpuMemoryLimitMB` (None) | cap on what the plan uses per GPU |
| `GpuReserveMB` (None) | VRAM left free per GPU; None means max(256 MiB, 1/64 of the device) |
| `CpuThreads` (0) | CPU workers; 0 means physical cores |
| `GpuLayers` (None) | Hybrid: force this many layers onto the GPUs |
| `Offload` (CpuCompute) | Hybrid: what happens to layers that do not fit: `CpuCompute` or `StreamWeights` |
| `KvCache` (WithCompute) | `WithCompute`, or `HostMemory` (attention of GPU layers runs on the CPU next to the cache) |
| `ContextLength` (None) | positions one sequence may reach; None means min(model context, 4096) |
| `KvPoolTokens` (None) | tokens the KV pool holds for every sequence together, at least one context; None derives it from memory (section 4) |
| `StateSlots` (None) | recurrent state slots of a model with recurrent state (Inkling 2): each sequence holds one for its live state and one per checkpoint it keeps; None means one per block of the KV pool (at least two); on the CPU a slot's memory is taken when it is first written, on the GPU every slot is allocated with the model |
| `KvBlockSize` (16) | tokens per KV block (a power of two) |
| `StepTokens` (512) | rows of a forward step: decoding sequences and chunks of prompts share them |
| `StepSequences` (128) | rows of a step whose logits are taken (decoding sequences, prompts' last tokens, scored rows; at most `StepTokens`): it sizes the logits buffers and, twice over, the step's block tables |
| `DeviceGraphs` (32) | recordings (CUDA graphs) kept per run of layer parts a GPU computes with nothing for the host in between (`Transformer.RecordingsPerRegion`, block 04); 0 launches every kernel of every step |
| `QuantizedCpuActivations` (true) | integer dot products on the CPU |
| `QuantizedGpuActivations` (true) | integer dot products on the GPU for the weights that have an integer kernel (Q8_0, Q4_K, Q6_K), on devices with dp4a (compute capability 6.1 and later; others keep the float path, see [06](06-cuda-backend.md)) |
| `ActivationOutliers` (`OutlierPolicy.Default`) | activation outliers kept in float on the integer paths of the CPU and the GPU (see [05](05-cpu-backend.md)) |
| `CpuIsa` (None) | force CPU kernels; None means autotuned |
| `TokenizerPath` (None) | llama2.c tokenizer (default: `tokenizer.bin` next to the model) |
| `UseMmap` (true), `LoadConcurrency` (None) | loading (see [02](02-models-formats-and-loading.md)) |

## 2. Devices (`Devices/DeviceManager.fs`)

`DeviceManager` opens the CUDA platform lazily. `Gpus` lists the devices (kind, index, name, total
memory, architecture); `CudaUnavailableReason` says why the list is empty; `ResolveGpus` maps the
requested devices to available ones and reports unknown ids; `OpenGpu` and `OpenCpu` create backends
computing as the model options say (the activation modes of section 1).

## 3. Memory estimate (`Planning/MemoryManager.fs`)

`MemoryManager.estimate device model poolTokens blockSize limits` returns, under the accelerator's
`DeviceAccounting` (`accountingOf` the GPUs in use: their tensor layout, the coarsest of their
`AllocationGranularity`, the tables they upload for the model's formats and whether their products
take int8 activations), every allocation rounded up to that granularity (the driver gives whole
large pages to allocations of a megabyte or more and sub-allocates smaller ones in its own
undocumented steps, so the count is exact for the large allocations and an upper bound for the few
small ones left): attention weights and FFN weights per layer (separately, so MoE parts can be
placed independently; each part one packed allocation, its tensors at multiples of
`WeightPacking.Alignment`), KV bytes per layer for the whole blocks that hold the pool and per token
(float32 keys and values), the output stage (final norm and classifier, one packed allocation), one
device workspace for a step within `limits` (its groups as `WorkspaceShapes` gives them and
`AllocateMany` packs them: activations with step indices and block tables, the classifier output of
its sampled rows, the MoE scratch; the RoPE table, the int8 activation rows of its widest product
input when the GPUs take them, the format tables (the IQ grids), and the rounding of the KV pool's
two allocations, whose summaries the engine's pools do not keep) and the embedding (always on the
host). `gpuBudget free total reserve limit` is free memory minus the reserve, capped by the limit.

## 4. Placement plans (`Planning/Scheduler.fs`)

An `ExecutionPlan` holds, for every layer, where attention computes, where the FFN computes, whether
its weights are `Resident` or `Streamed`, and where its KV cache lives; plus the context
(`Capacity`), the KV pool (`PoolTokens`), the classifier's placement, the GPUs, their budgets and
planned bytes, the streaming slot bytes and notes for the user. `Describe` prints it, grouping
consecutive identical layers.

Policies:

- **CpuOnly**, or no usable GPU with fallback: everything on the CPU.
- **Inkling 2** (`inklingPlan` in `Llama3.fs`): unless the mode is CpuOnly (or only the CPU is
  requested), the whole model on the first resolved GPU whose budget holds what it needs
  (`inklingGpuBytes`, under the opened GPUs' `DeviceAccounting`, every allocation padded to the
  granularity: the global weights (`GlobalTensors`) and every layer's own (`LayerTensors`), each
  group one packed allocation, and each layer's experts one, a KV pool of one layer per visit with
  its two allocations, the convolution histories of every state slot, the ones of the plain norm,
  the decoder's group of activations and indices (`DecoderLayout`, the device expert site's buffers
  included), the int8 rows and the format tables as above; a measured granularity is noted as for
  other models), every layer placed there; when only the experts do not fit and the mode is Hybrid
  or the CPU fallback is allowed, the hybrid split on the GPU with the largest budget that holds the
  rest: everything else there, and each layer in order whose experts still fit, the others on the
  CPU (`HostExperts`, a note gives the count); else the CPU, with a note giving each GPU's need and
  budget (an error without `UseCpuFallback`); on the GPU the KV pool and the states live there
  whatever `KvCache` says, and the operations' kernels compile at load
  (`CudaInklingOperations.Warm`). The context and pool as below (`KvPoolTokens`, else one context).
- **Hybrid, CpuCompute**: the classifier goes to the last GPU when it fits; GPUs take the longest
  suffix of whole layers that fits (`fillBackward`: the last GPU fills first), so the activation
  crosses PCIe once per step; the CPU runs the prefix.
- **Hybrid, forced `GpuLayers = k`**: 0 keeps everything on the CPU; the last k layers go to the
  GPUs; layers beyond the budget stream (with `StreamWeights`, one GPU, dense models) or over-commit
  the GPU with the most room, which is charged in `GpuBytes` and reported in the notes.
- **GpuOnly, or Hybrid with StreamWeights**: on one GPU, the first k layers are resident and the
  rest stream through two slots, choosing the largest k whose resident bytes plus slots fit. Several
  GPUs: every layer resident, split across them in proportion to their room (streaming is
  single-GPU). When this does not fit (MoE experts are never streamed), GpuOnly with
  `UseCpuFallback` and Hybrid with StreamWeights fall back to the hybrid split (with a note);
  GpuOnly without the fallback fails.
- **MoE models**: attention and KV of every layer go to the GPUs first (small, used every token), in
  contiguous segments proportional to each GPU's room (`fillProportional`), so no GPU is idle. Then
  each layer's experts join their attention GPU while budget remains; leftovers use any other GPU
  with room (one activation round trip); the rest run on the CPU. Experts are never streamed. If
  even the attention parts do not fit, whole layers are split as for dense models.

Splits proportional to each GPU's room are used where every layer goes to the GPUs (GpuOnly and
StreamWeights plans, MoE attention); hybrid splits of dense models always fill backwards, so with
several GPUs a model that fits on the last one leaves the others unused.

Components are placed with the KV of the pool the plan is made for (`plannedPoolTokens`:
`KvPoolTokens` in whole blocks, at least the context, or one context when it is not given), then the
pool is sized (`withPool`, `PoolTokens` of the plan): `KvPoolTokens` when given; else one context
plus the whole blocks every GPU that holds keys and values can still take for its layers within its
budget (what its planned bytes leave: the rounding of the pool's allocation is in the workspace)
(the fewest over those GPUs: every pool has the same blocks), as long as no layer keeps its keys and
values in host memory (the host has no budget in the plan, so the pool is one context there).
`stepLimits` bounds a step: `StepTokens` rows, `StepSequences` of them sampled (at most
`StepTokens`), and the block tables of twice as many sequences of a whole context (at most
`StepTokens`), so the sampled sequences and as many chunks of prompts fit at once.

## 5. Execution engine (`Execution/ExecutionEngine.fs`)

`ExecutionEngine.Create(model, plan, cpu, gpus, kv, limits)` materializes a plan:

1. one `ResidentLayerSource` per device holding exactly the layer parts placed there;
2. one streamed source per GPU for its `Streamed` layers (both parts on that GPU);
3. one paged KV pool per device that holds the KV of some layers, with those layers (the pool
   layout and the step limits are parameters; without them, blocks for `plan.PoolTokens` tokens and
   the block size and step limits of `ModelOptions.Default`);
4. the classifier and final norm on their device, then the `Transformer`;
5. a warm-up token at position 0, then, on a plan with GPUs, `Transformer.WarmStep` steps of two
   rows, of `QuantizedKernels.RowsPerPass` rows and of that many samples, each within the step
   limits and the cache capacity, every row sampled up to `MaxSamples` (compiles every GPU kernel
   the plan uses, the products' and the classifier's multi-row kernels included, and waits for all
   uploads; the KV slots they write, in block 0 onward, are written again by the first sequence
   that holds them, before anything attends to them).

`ExecutionEngine.CreateInkling(model, plan, backend, ops, kv, limits, stateSlots, numerics)` builds
Inkling 2's engine instead: its decoder (block 04) on one backend and its operations (which it
owns), one KV pool layer per layer visit and `stateSlots` recurrent state slots, no warm-up; they
count the activation mode of each device that computes a product of a weight taking int8 activations
there (on a GPU, `ExecutionEngine.InklingGpuNumerics`: the host's mode when experts it runs take
them, the GPU's when any other product does).

Anything allocated is released in reverse order if a step fails, and on `Dispose`. The engine
exposes its `Decoder` (`IStepDecoder`: what the sequence engine drives), the transformer when it
runs one (`Transformer` raises `NotSupportedException` for Inkling 2), its `Step` (any batch within
its limits), and `Forward` and `Prefill` (one sequence over the identity block table, for an engine
no sequence engine owns; transformer only). `Numerics` is the identity of the values the engine
computes beyond the model's content (`EngineNumerics.key` in `Configuration/Options.fs`):
`EngineNumerics.Version`, raised by every change that alters a value the engine computes for the
same model, input, ISA family and device (a kernel, RoPE, attention, a quantization, an accumulation
order), and, when the plan computes on the CPU a layer part with a weight that takes int8
activations (Q8_0, Q4_K, Q6_K, the group formats), the CPU's activation mode (int8 activations and
their outlier policy; the policy counts only with them), and, when the plan computes on a GPU a
layer part with a weight the backend multiplies with int8 activations (`CudaBackend.UsesInt8`), the
GPUs' activation mode and policy, keyed apart from the CPU's (without GPU int8 the key covers only
the version and the CPU's mode, so such keys do not depend on the GPU's). The output stage never
counts (no cached value depends on the classifier). It keys approximation choices; rounding-order
differences between ISA families and between devices are not keyed, so caches stay portable across
machines and plans (close there, not bit-identical), and the thread count and the step size give the
same bits. Caches of computed values are keyed by it: session files (block 08) and stored embeddings
(block 13). `Llama3Model.Numerics` is its engine's.

## 6. Public entry points (`Llama3.fs`)

- `Llama3.load options path`: load (memory-mapped and populated by default), open the requested
  GPUs, plan with their free memory, release GPUs the plan does not use, build the execution engine
  (pools of `KvBlockSize`-token blocks for the plan's pool, steps bounded by `stepLimits`) and the
  sequence engine over it (block 08), release upload staging, and return a `Llama3Model`. Warnings
  (a missing GPU with fallback, a GPU that would not open) become plan notes. Failure releases
  backends, devices and mappings.
- `Llama3.fromLoaded options loadedModel`: the same from an already loaded model (custom loaders,
  synthetic models); it takes ownership of the model's mappings. An Inkling 2 model gets its
  plan, its GPU's or the CPU's operations and `CreateInkling` with `StateSlots` slots.
- `Llama3.plan options path`: the plan only. The file is mapped without populating, so even a very
  large model is planned without reading its weights.
- `Llama3.devices ()`: the visible GPUs.

`Llama3Model` exposes `Info`, `Config`, `Tokenizer`, `Plan`, `Backends`, `DefaultSettings`, the
profiler and observers (of every row of every step, set on the engine's thread; a model with a
decoder of its own has no profile, and enabling one or adding an observer raises
`NotSupportedException`), `Engine` (its
sequence engine), `GenerateStream`, `Generate`, `Logits` (raw logits of every position),
`BuildPrompt`, `Embed` and `CreateChat` (see [08](08-generation-sessions-and-sampling.md)). Dispose
is idempotent and frees the sequence engine's thread, the execution engine, the backends, the
driver context and the mappings, in that order.
