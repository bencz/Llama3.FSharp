# Transformer and device abstraction

> Block on the device-agnostic core: the backend interface every device implements, how the
> transformer runs a pipeline of stages over heterogeneous devices, MoE routing, and the hooks for
> introspection and profiling. Code: `src/Engine/Llama3.Core/{Compute,Inference}`.

## 1. The backend interface (`Compute/Backend.fs`)

`IComputeBackend` is all the transformer knows about a device:

| Group | Members |
|---|---|
| Identity | `Name`, `Kind` (`Cpu`, `Cuda`; `OpenCL` is declared but has no backend), `DeviceIndex`, `MemoryInfo` (free and total bytes, when the device reports them) |
| Memory | `Allocate length` (float32 `IBuffer`), `Upload`, `Download` (lengths must match exactly), `LoadWeight HostTensor` (`IWeight` in the device's own layout), `SliceRows` (a row range of a weight: one MoE expert), `CreateKvCache(capacity, kvDim)` (`IKvCache`) |
| Math | `RmsNorm`, `HeadRmsNorm` (Qwen3 per-head QK norm), `MatVec`, `MatVecBatch` (several products as one job; inputs may repeat), `Add`, `AddBias`, `AddScaled`, `Rope` (q and k in place, `RopeSpec`: mode, theta, head size, optional frequency factors), `StoreKv`, `Attention` (grouped-query, `AttentionSpec`), `SwiGlu` |
| Ordering | `Synchronize` (wait for queued device work) |

`IWeightStreaming` is the optional capability of copying layers in from pinned host memory
(`StagingBytes`, `CreateStreamedSource`).

A new kind of device is added by implementing `IComputeBackend` (and optionally
`IWeightStreaming`) and opening it from `DeviceManager`; the transformer and the scheduler do not
change.

Weights reach a stage through an `ILayerSource` (`Parts`, `AcquireAttention layer`, `AcquireFfn
layer`). `ResidentLayerSource` uploads the parts placed on one backend once (releasing everything
already uploaded if an upload fails); a streamed source pages layers in on demand
([06](06-cuda-backend.md)). `DeviceWeights` builds the device view of a layer (`DeviceAttention`,
`DeviceFfn` with a `DenseBlock` or a `MoeBlock` whose experts are row slices of the stacked
tensors).

## 2. Stages and the forward pass (`Inference/Transformer.fs`)

A `LayerStage` describes one decoder layer as it runs: the layer index, the attention backend and
its weight source, the backend and cache holding its KV, the FFN backend and its weight source.
An `OutputStage` holds the final norm and classifier on their backend.

`Transformer.Forward(token, position, computeLogits)` runs one token:

1. The embedding row is read on the host and uploaded to the first stage's device.
2. For each stage: if the residual stream lives on another device, it crosses through host memory
   (one `Dim`-sized download and upload); attention runs (norm, Q/K/V as one `MatVecBatch`,
   biases, QK norms, RoPE, KV store and attention, output projection, residual add); then the FFN
   (dense SwiGLU, or MoE routing as below).
3. When logits are requested, the final norm and classifier run and the logits are downloaded into
   a buffer reused across calls (`ValueSome logits`); prompt tokens skip this (`ValueNone`).

Each backend that executes any stage gets one `Workspace` (activation buffers, attention scores
sized for the cache capacity); the workspaces and the RoPE factor weights are created up front, and
a failed allocation releases what was already allocated. The MoE scratch and the logits buffer of a
workspace are allocated on first use. Per-token descriptor arrays
are reused, so a forward pass allocates nothing in steady state unless an observer asks for copies
(hidden states, expert routing). Observers are not added or removed from inside their callbacks.

Attention whose KV cache lives on another device than the projections (`KvCache = HostMemory`)
ships q, k and v to the cache's device and only the attention output back
(`Attention.step`, `HostStaging`).

## 3. Mixture of experts

On a `MoeBlock` stage: the router matvec runs on the FFN device, its logits (one float per expert)
are downloaded, `MoeRouting.select` picks the top-k on the host (softmax over all experts, then
top-k; renormalized when `NormalizeTopK`; ties go to the lower index; NaN logits rank below every
number; with no usable logit the experts are weighted uniformly), and the chosen experts run as two
batched jobs (all gate and up products, then all down products), each output added to the residual
scaled by its gate weight.

## 4. Introspection hooks

`IForwardObserver` (added with `AddObserver`):

- `CaptureHiddenStates` and `OnHiddenState(layer, position, hidden)`: the residual stream after each
  layer (copied, safe to keep);
- `OnExpertRouting(layer, position, experts, weights)`: what each MoE layer chose;
- `OnLogits(position, logits)`: raw logits before sampling (the array is reused).

## 5. Profiler

`ForwardProfile` (set through `Transformer.Profile`) accumulates wall-clock time per
`ForwardPhase` (Embedding, Attention, Transfer, Routing, Ffn, Output) and per device, reported per
token by `PerToken`. While enabled, devices are synchronized at every phase boundary so asynchronous
GPU work is charged to the right phase; this serializes the pipeline, so it locates bottlenecks
rather than measuring peak speed.
