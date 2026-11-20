# Transformer and device abstraction

> Block on the device-agnostic core: the backend interface every device implements, how the
> transformer runs a pipeline of stages over heterogeneous devices, MoE routing, and the hooks for
> introspection and profiling. Code: `src/Engine/Llama3.Core/{Compute,Inference}`.

## 1. The backend interface (`Compute/Backend.fs`)

`IComputeBackend` is all the transformer knows about a device. Every operation acts on the first
`rows` rows of its buffers: the tokens of the current step. A single token is the case rows = 1
of the same code, and no kernel is chosen by the batch's shape, so a sequence computes the same
bits alone or in any batch.

| Group | Members |
|---|---|
| Identity | `Name`, `Kind` (`Cpu`, `Cuda`; `OpenCL` is declared but has no backend), `DeviceIndex`, `MemoryInfo` (free and total bytes, when the device reports them) |
| Memory | `Allocate(rows, columns)` (row-major float32 `IBuffer`), `AllocateIndices length` (int32 `IIndexBuffer`), `Upload` and `Download` of the first rows, `UploadIndices`, `LoadWeight HostTensor` (`IWeight` in the device's own layout), `SliceRows` (a row range of a weight: one MoE expert), `CreateKvPool` |
| Math over rows | `RmsNorm`, `HeadRmsNorm` (Qwen3 per-head QK norm), `MatMul` (output row t = W x row t), `MatMulBatch` (several products in one call, each with its own row count; inputs may repeat, and a backend may schedule them as one job), `Add`, `AddBias`, `SwiGlu`, `Rope` (q and k in place at a position per row, `RopeSpec`: mode, theta, head size, optional frequency factors) |
| Paged KV | `WriteKv` (k and v of each row into the slot of that row), `SummarizeKeys`, `Attention` (grouped-query, `AttentionSpec`, rows described by `AttentionRows`), `CopyBlocks`, `ReadBlocks` and `WriteBlocks` (whole blocks to and from the host in the pool layout `[layer][K\|V][kv head][token][head dim]` float32, then the blocks' key summaries when the pool keeps them) |
| Row movement | `GatherRows`, `ScatterRows`, `AddWeightedRows` (adds k weighted rows per target row, in rank order) |
| Ordering | `Synchronize` (wait for queued device work) |

### Paged KV pool

An `IKvPool` holds the keys and values of the layers whose attention reads them on one device, in
blocks of `BlockSize` positions (a power of two). A block is laid out as
[layer][K|V][kv head][token][head dim], so one block is one contiguous copy. Block ids are global
to a model: the same id names the same token range on every device. A row writes into slot
`block * BlockSize + offset` and attends through `AttentionRows`: row t reads the first
`Lengths[t]` positions of the block table that starts at `TableOffsets[t]` in `Tables` (position p
lives in block `Tables[offset + p / BlockSize]`). A row's length is its position + 1, which makes
prefill causal.

With key summaries, each block also keeps, per layer, KV head and dimension, the minimum and
maximum of its keys. `SummarizeKeys` recomputes them over offsets 0 .. o of the block of each listed
row; the transformer lists, per block written in a step, the row with the highest offset, so
summaries are exact even after a block is rewritten and no two rows race on one block.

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

## 2. Steps and the pipeline (`Inference/Transformer.fs`, `Inference/Attention.fs`)

A `LayerStage` describes one decoder layer as it runs: the layer index, the attention backend and
its weight source, the backend holding its KV with the pool and the pool-local layer, and the FFN
backend and its weight source. An `OutputStage` holds the final norm and classifier on their
backend. Every pool of a model has the same blocks and block size.

`StepLimits` bounds a step (`MaxRows`, `MaxTableEntries`, `MaxSamples`). A `StepBatch` is the
host description of one step, filled by the caller and reused (nothing is allocated per step): per
row the token, position, slot, table offset and length; the block tables; and either the rows whose
logits are returned or, with `Hidden`, every row's final normalized hidden state
(`Transformer.Hidden row`; such a step samples nothing). `Transformer.Step batch` validates the
batch (every count within both limits, block ids in the pool, each row's length equal to its
position + 1 and covered by its table, each row's slot the one its table gives for its position, no
slot written twice in the step), so a step can never touch another sequence's KV, and runs it:

1. The embedding rows are read on the host and uploaded to the first stage's device. Each device
   that runs attention or holds KV receives the step's indices once per step; the classifier's
   device receives the sampled rows.
2. For each stage: if the residual stream lives on another device, its rows cross through host
   memory (one rows x `Dim` download and upload); attention runs (norm, Q/K/V as one
   `MatMulBatch`, biases, QK norms, RoPE, KV write, key summaries when the pool keeps them,
   attention, output projection, residual add); then the FFN (dense SwiGLU, or MoE routing as
   below).
3. The sampled rows are gathered, normalized and multiplied by the classifier; their logits are
   downloaded into buffers reused across steps (`Transformer.Logits i`). A `Hidden` step instead
   normalizes every row and downloads it (no gather, no classifier).

`Forward(token, position, computeLogits)` and `Prefill(tokens, first, count, start, lastLogits)`
run a single sequence over the identity block table (block i holds positions i * BlockSize ..), for
a transformer no sequence engine (block 08) owns:
`Prefill` feeds a token range in steps of up to `MaxRows` rows and returns the logits of the last
token when asked. `Embed(tokens, pooling)` feeds a text from position 0 the same way, but the
steps whose rows it pools give the final normalized hidden state of every row instead of logits
(the output stage normalizes the residual rows and downloads them; no gather, no classifier): the
last token's for `LastPooling` (only the last step), or the mean of every token's for
`MeanPooling` (summed in float64), scaled to unit length (a zero vector stays zero). A causal model
refuses CLS pooling (its first token sees nothing after it), rank pooling (a reranker's score, not
an embedding) and no pooling, and an empty token list. A step that fails leaves the engine giving
logits again.

Each backend that executes any stage gets one `Workspace` (activation buffers for `MaxRows` rows
and the step's index buffers); the workspaces and the RoPE factor weights are created up front, and
a failed allocation releases what was already allocated. The MoE scratch and the classifier
buffers of a workspace are allocated on first use. Per-step descriptor arrays are reused, so a step
allocates nothing in steady state unless an observer asks for copies (hidden states, expert
routing). Observers are not added or removed from inside their callbacks.

Attention whose KV lives on another device than the projections (`KvCache = HostMemory`) ships the
q, k and v rows to the pool's device and only the attention output back (`Attention.step`,
`HostStaging`).

## 3. Mixture of experts

On a `MoeBlock` stage: the router runs on the FFN device and its logits (one float per expert per
row) are downloaded. `MoeRouting.select` picks the top-k of each row on the host (softmax over all
experts, then top-k; renormalized when `NormalizeTopK`; ties go to the lower index; NaN logits rank
below every number; with no usable logit the experts are weighted uniformly). The (row, rank)
pairs are sorted by expert with a counting sort, and the active experts run in chunks of k slots:
each slot gathers its rows, the chunk's gate and up products run as one job and the down products as
another, and the outputs are scattered to their (row, rank) entries. Finally `AddWeightedRows` adds
each row's k expert outputs to the residual, scaled by the gate weights, in rank order: the order a
single token adds its experts in.

## 4. Introspection hooks

`IForwardObserver` (added with `AddObserver`):

- `CaptureHiddenStates` and `OnHiddenState(layer, position, hidden)`: the residual stream of each
  row after each layer (copied, safe to keep);
- `OnExpertRouting(layer, position, experts, weights)`: what each MoE layer chose for each row;
- `OnLogits(position, logits)`: raw logits of each sampled row before sampling (the array is
  reused).

## 5. Profiler

`ForwardProfile` (set through `Transformer.Profile`) accumulates wall-clock time per `ForwardPhase`
(Embedding, Attention, Transfer, Routing, Ffn, Output) and per device, reported per token (rows of
every step) by `PerToken`. While enabled, devices are synchronized at every phase boundary so
asynchronous GPU work is charged to the right phase; this serializes the pipeline, so it locates
bottlenecks rather than measuring peak speed.
