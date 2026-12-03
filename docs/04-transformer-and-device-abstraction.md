# Transformer and device abstraction

> Block on the device-agnostic core: the backend interface every device implements, how the
> transformer runs a pipeline of stages over heterogeneous devices, MoE routing, the hooks for
> introspection and profiling, and the step-decoder interface with Inkling 2's decoder.
> Code: `src/Engine/Llama3.Core/{Compute,Inference}`, `src/Engine/Llama3.Runtime/Execution/InklingDecoder.fs`,
> `src/Backends/Llama3.Backend.CPU/InklingOperations.fs`,
> `src/Backends/Llama3.Backend.CUDA/CudaInklingOperations.fs`.

## 1. The backend interface (`Compute/Backend.fs`, `Compute/KvBlockLayout.fs`, `Compute/OperationChecks.fs`)

`IComputeBackend` is all the transformer knows about a device. Every operation acts on the first
`rows` rows of its buffers: the tokens of the current step. A single token is the case rows = 1
of the same code, and a kernel a backend chooses by the batch's shape gives the same bits, so a
sequence computes the same bits alone or in any batch.

| Group | Members |
|---|---|
| Identity | `Name`, `Kind` (`Cpu`, `Cuda`; `OpenCL` is declared but has no backend), `DeviceIndex`, `MemoryInfo` (free and total bytes and the granularity the device rounds an allocation up to, when the device reports them) |
| Memory | `Allocate(rows, columns)` (row-major float32 `IBuffer`), `AllocateIndices length` (int32 `IIndexBuffer`), `AllocateMany` (buffers and index buffers of one group allocated together, all or nothing: one allocation of views and its owner on a device that rounds allocations up, each alone on the CPU), `Upload` and `Download` of the first rows, `UploadIndices`, `LoadWeight HostTensor` (`IWeight` in the device's own layout), `LoadWeights` (tensors loaded together: a device that rounds allocations up packs them into one, each at a multiple of `WeightPacking.Alignment` (`WeightPacking.layout`), the weights views of it and an owner that releases it; the CPU loads each alone), `SliceRows` (a row range of a weight: one MoE expert), `CreateKvPool` |
| Math over rows | `RmsNorm`, `HeadRmsNorm` (Qwen3 per-head QK norm), `MatMul` (output row t = W x row t), `MatMulBatch` (several products in one call, each with its own row count; inputs may repeat, and a backend may schedule them as one job), `Add`, `AddBias`, `SwiGlu`, `Rope` (q and k in place at a position per row, `RopeSpec`: mode, head size, heads, the float64 angle per position of each pair and the magnitude of cos and sin; fewer frequencies than pairs or a magnitude that is not finite are refused) |
| Paged KV | `WriteKv` (k and v of each row into the slot of that row), `SummarizeKeys`, `Attention` (grouped-query, `AttentionSpec`, rows described by `AttentionRows`), `CopyBlocks`, `ReadBlocks` and `WriteBlocks` (whole blocks to and from the host in the pool layout `[layer][K\|V][kv head][token][head dim]` float32, then the blocks' key summaries when the pool keeps them) |
| Row movement | `GatherRows`, `ScatterRows`, `AddWeightedRows` (adds k weighted rows per target row, in rank order) |
| Ordering | `Synchronize` (wait for queued device work) |
| Recording | `Recorder` (`IRecorder voption`, ValueNone on the CPU): `BeginRecording`, `EndRecording` (an `IRecording`: `Replay`, `Generation`, `Dispose`), `AbortRecording` and `Generation` (raised when the backend replaces memory its operations read); while recording, operations are recorded and not executed, and one that needs the host (a transfer, a wait, an allocation) raises `RecordingInterruptedException` before acting |

### Paged KV pool

An `IKvPool` holds the keys and values of the layers whose attention reads them on one device, in
blocks of `BlockSize` positions (a power of two). A block is laid out as [layer][K|V][kv
head][token][head dim], so one block is one contiguous copy, and its key summaries as [layer][kv
head][min|max][head dim]; `KvBlockLayout` (`Compute/KvBlockLayout.fs`) gives these sizes and offsets
to every backend, to the host copies and to saving and restoring sessions. Block ids are global to a
model: the same id names the same token range on every device. A row writes into slot
`block * BlockSize + offset` and attends through `AttentionRows`: row t reads the first `Lengths[t]`
positions of the block table that starts at `TableOffsets[t]` in `Tables` (position p lives in block
`Tables[offset + p / BlockSize]`). A row's length is its position + 1, which makes prefill causal.

With key summaries, each block also keeps, per layer, KV head and dimension, the minimum and
maximum of its keys. `SummarizeKeys` recomputes them over offsets 0 .. o of the block of each listed
row; the transformer lists, per block written in a step, the row with the highest offset, so
summaries are exact even after a block is rewritten and no two rows race on one block.

`IWeightStreaming` is the optional capability of copying layers in from pinned host memory
(`StagingBytes`, `CreateStreamedSource`).

`OperationChecks`, which every backend calls, checks the row counts of every operation on rows of a
buffer and all the arguments of RoPE, KV writes, key summaries, attention, row gathers and scatters,
weighted rows, block copies and block transfers to and from the host, and of Inkling's row copies,
convolution histories and stacked depth states, so every backend refuses these calls the same way:
an index, a count or a layer out of range, or a row or column count beyond a buffer's, raises
`ArgumentOutOfRangeException`; a shape that does not fit the operation (rows too short for its
heads, fewer positions, slots or table entries than rows), a host array too short, or a pool that
lacks what the operation needs raises `ArgumentException`. The widths of the other row operations, a
device's own limits (a CUDA grid, a head size the GPU kernel holds) and the values of indices (a
slot inside the pool), which only the host reads, are checked by each backend.

A new kind of device is added by implementing `IComputeBackend` (and optionally
`IWeightStreaming`) and opening it from `DeviceManager`; the transformer and the scheduler do not
change.

Weights reach a stage through an `ILayerSource` (`Parts`, `AcquireAttention layer`, `AcquireFfn
layer`, `Resident`: whether acquiring a part does no device work and returns the same weights).
`ResidentLayerSource` uploads the parts placed on one backend once, the tensors of each part
together (`LoadWeights`: one allocation per part on a GPU), releasing everything already uploaded if
an upload fails; a streamed source pages layers in on demand ([06](06-cuda-backend.md)).
`DeviceWeights` builds the device view of a layer (`DeviceAttention`, `DeviceFfn` with a
`DenseBlock` or a `MoeBlock` whose experts are row slices of the stacked tensors).

## 2. Steps and the pipeline (`Inference/Step.fs`, `Inference/Workspace.fs`, `Inference/Attention.fs`, `Inference/Transformer.fs`)

A `LayerStage` describes one decoder layer as it runs: the layer index, the attention backend and
its weight source, the backend holding its KV with the pool and the pool-local layer, and the FFN
backend and its weight source. An `OutputStage` holds the final norm and classifier on their
backend. Every pool of a model has the same blocks and block size.

`StepLimits` bounds a step (`MaxRows`, `MaxTableEntries`, `MaxSamples`). A `StepBatch` is the host
description of one step, filled by the caller and reused (nothing is allocated per step): per row
the token, position, slot, table offset, length and recurrent state slot (`States`, read only by
decoders with recurrent state, section 6); the recurrent checkpoints to write (section 6); the block
tables; and either the rows whose logits are returned or, with `Hidden`, every row's final
normalized hidden state (`Transformer.Hidden row`; such a step samples nothing). `Transformer.Step
batch` validates the batch with `StepValidation.common`, the checks every decoder makes (every count
within both limits, block ids in the pool, each row's length equal to its position + 1 and covered
by its table, each row's slot the one its table gives for its position, no slot written twice in the
step), so a step can never touch another sequence's KV, and runs it:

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
run a single sequence over the identity block table (block i holds positions i * BlockSize ..; it
covers min(Blocks, MaxTableEntries) blocks, `CacheCapacity` positions, and a position past it is
refused at once), for a transformer no sequence engine (block 08) owns:
`Prefill` feeds a token range in steps of up to `MaxRows` rows and returns the logits of the last
token when asked; `WarmStep(rows)` runs one step of token 0 at positions 0 .. rows - 1 with the
first `min(rows, MaxSamples)` rows sampled (an engine's warm-up of multi-row kernels).
`Embed(tokens, pooling)` feeds a text from position 0 the same way, but the steps whose rows it
pools give the final normalized hidden state of every row instead of logits
(the output stage normalizes the residual rows and downloads them; no gather, no classifier): the
last token's for `LastPooling` (only the last step), or the mean of every token's for
`MeanPooling` (summed in float64), scaled to unit length (a zero vector stays zero). A causal model
refuses CLS pooling (its first token sees nothing after it), rank pooling (a reranker's score, not
an embedding) and no pooling, and an empty token list. A step that fails leaves the engine giving
logits again.

### Recorded regions

The step runs as parts in order: stage i's attention is part 2i, its FFN part 2i + 1, the output
stage part 2 * stages. A part is recordable when its backend has a `Recorder`, its weights are
`Resident` and it needs no host inside: the attention with its KV on its own backend, a dense FFN
(a MoE routes on the host), the classifier over the sampled rows. The maximal runs of recordable
parts on one backend are the regions (`RecordedRegions`: first and last part). With
`RecordingsPerRegion` above 0 (0 when the transformer is built; `Llama3.load` sets it from
`DeviceGraphs`, block 07, for transformer models), a region's inputs reach its workspace first (the
step's indices when it holds an attention part, the residual stream, the sampled rows when it holds
the output stage of a sampling step), then the recording of the step's shape replays in place of
the region's operations. The shape is what changes them: the rows (when the region holds a layer
part), the key summaries (an attention part) and the sampled rows (the output stage). A shape is
recorded the second time a step has it (the first runs plain, which also loads every kernel the
region uses): its operations are recorded, not executed, and the recording is replayed at once. A
recording of an older `Generation` than its backend's is dropped and made again; a recording that
fails to start, is interrupted or fails is aborted and the region runs as plain operations, and a
shape whose recordings failed three times in a row runs plain for good. Beyond
`RecordingsPerRegion`, the least recently used recording of the region is disposed; shapes without
a recording and without a failed one are forgotten once the shapes outnumber four times what the
recordings may hold. A replay runs the same operations over the same memory, so it gives the bits a
plain step gives. Steps run plain while a profile is set or an observer captures hidden states.
`Recordings` counts the recordings kept and `Replays` the replays so far; lowering
`RecordingsPerRegion` disposes each region's least recently used recordings past it.

`Step.fs` holds `KvLayout`, `StepLimits`, `StepBatch` and `StepValidation`; `Workspace.fs` the
buffer groups (`BufferGroup`, `WorkspaceShapes`: the shapes of each group, which the memory estimate
counts too), the workspaces, the MoE scratch and the host staging; `Attention.fs` the attention of a
stage. Each backend that executes any stage gets one `Workspace` (activation buffers for `MaxRows`
rows and the step's index buffers, one group: `AllocateMany`); the workspaces are created up front
(the RoPE frequency table, `RopeFrequencies.compute`, once per model on the host), and a failed
allocation releases what was already allocated. The MoE scratch and the classifier buffers of a
workspace (a group each) are allocated on first use. Per-step descriptor arrays are reused, so a
step allocates nothing in steady state unless an observer asks for copies (hidden states, expert
routing). Observers are not added or removed from inside their callbacks.

Attention whose KV lives on another device than the projections (`KvCache = HostMemory`) ships the
q, k and v rows to the pool's device and only the attention output back (`Attention.step`,
`HostStaging`).

## 3. Mixture of experts

On a `MoeBlock` stage: the router runs on the FFN device and its logits (one float per expert per
row) are downloaded. `MoeRouting.select` picks the top-k of each row on the host (softmax over all
experts, then top-k; renormalized when `NormalizeTopK`; ties go to the lower index; NaN logits rank
below every number; with no usable logit the experts are weighted uniformly; infinite logits take
the softmax's limit, sharing the probability while the rest get none). `ExpertDispatch`
(`Inference/ExpertDispatch.fs`, shared with Inkling 2) sorts the (row, rank) pairs by expert with a
counting sort (rows in order within an expert) and hands the active experts, in expert order, to the
decoder's `IExpertChunk` in chunks of k slots: each slot gathers its rows, the chunk's gate and up
products run as one job and the down products as another, and the outputs are scattered to their
(row, rank) entries. Finally `AddWeightedRows` adds each row's k expert outputs to the residual,
scaled by the gate weights, in rank order: the order a single token adds its experts in.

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

## 6. Step decoders (`Inference/StepDecoder.fs`) and Inkling 2

`IStepDecoder` is the decoder the sequence engine (block 08) drives: `Config`, `Limits`, `BlockSize`
and `Blocks` of its KV pool, `StateSlots` (recurrent state slots, 0 for a decoder without recurrent
state), `CopyStates(sources, destinations, count)` (each destination slot takes the state of its
source slot, in order; source -1 resets it to zeros), `Step batch` (returns the rows sampled),
`Logits i` and `Hidden row`. The transformer is one (no state slots: a state copy raises, and so
does a step that asks for checkpoints). A decoder with recurrent state reads each row's slot from
`StepBatch.States`; the rows of one sequence in a step are consecutive, at consecutive positions,
with one slot and one block table. `StepBatch.CheckpointRows` and `CheckpointSlots`
(`CheckpointCount` of them, rows in increasing order) ask it to copy, while the step runs, the state
of a row's sequence as it stands after that row into a slot no row of the step computes in. Every
decoder refuses a step with `StepValidation.common` and checks what is its own (the transformer: no
checkpoints; Inkling 2: the state slots and the checkpoints).

### Inkling 2 (`Execution/InklingDecoder.fs`, `Compute/InklingOperations.fs`)

`InklingDecoder` runs `inkling2` and `inkling2_loop` (block 02) on one backend and its
`IInklingOperations` (`Compute/InklingOperations.fs`): the operations of the model beyond
`IComputeBackend`'s (`PlainNorm`, `ScaleRows`, `ClipHeads`, `SigmoidGate`, `Situ`, `Tanh`,
`Concatenate`, `Steer`, `CopyRows`, `ClearRows`, `ShortConvolution`, `MixDepth`,
`RelativeAttention`) over that backend's buffers, weights, index buffers and KV pool, with the
convolution histories in an `IConvolutionStates` it creates. Every per-row input of a step
(positions, first rows of sequences, state slots, checkpoints, the log-position factors) reaches the
operations as the backend's buffers. The CPU implements them (`InklingOperations`,
`CpuConvolutionStates`) and so does the GPU (`CudaInklingOperations`, `CudaConvolutionStates`, block
06); the runtime places the model whole on one GPU or on the CPU (block 07). Its weights load in
groups (`LoadWeights`: the global ones, each layer's own, each layer's experts on the backend that
runs them) and its activations and step indices in one (`DecoderLayout`, the device expert site's
buffers included: `ExpertSite.Shapes`; a host site's in a group on the host). It has no RoPE. A
step:

1. The embedding rows are decoded on the host and RMS-normalized (`token_embd_norm`).
2. Each layer visit (the physical layers in order; in the loop variant the core layers
   [Start, End) once per pass, `InklingConfig.Visits`) has its own KV layer and its own
   convolution history. The attention input is the stream or its mixture over the depth
   (`MixDepth`: one learned query per input, softmax over the normalized outputs of the earlier
   residual blocks and the normalized current stream, scaled by 1 / sqrt Dim): one mixture for a
   sliding-window layer, separate q, k and v inputs with their own norms on a full-attention layer.
   Q, K, V, the output gate, the sink logits, the relative queries and, on full-attention layers,
   the input-dependent convolution taps of K and V are one `MatMulBatch`.
3. K and V go through causal short convolutions with a residual (`ShortConvolution`: taps
   `ConvLength`, the current token's included: (u(t) + sum over lags l of w_l * u(t - l)) /
   sqrt(m * taps + 1); on full-attention layers each head's taps also get input-dependent offsets
   from the `attn_k/v_conv_proj` products and m = 2, else m = 1), q, k and the relative queries are
   L2-clipped per head
   (`ClipHeads`, q and the relative queries scaled per channel first), values RMS-normalized per
   head without a weight, and on full-attention layers q and the relative queries scaled by
   1 + alpha * ln(max(1, (p + 1) / LogScaleFloor)).
4. `RelativeAttention`: logit(j) = q . k_j / sqrt headDim + bias(d) - sink, with d the distance to
   key j, bias(d) the relative query dotted with row d of the layer's bias table below
   `RelativeExtent` (a window layer's table spans its window) and 0 beyond; a window layer sees the
   last `Window` positions; the softmax has one extra logit 0 (the sink). The output is gated by
   sigmoid(gate), projected, and convolved (the attention output's history).
5. The first layer of each residual block (`ResidualBlock` layers) restarts the stream from that
   output and stores the block's previous stream, normalized, for the depth mixtures; the other
   layers add it to the stream. The FFN input is the depth mixture of the FFN query, RMS-normalized.
6. The mixture of experts: router logits on the backend, then on the host
   (`MoeRouting.selectBiased`) sigmoid probabilities, top-k by probability plus the selection bias
   (`exp_probs_b`; ties to the lower index), weights the chosen probabilities normalized to sum 1
   and multiplied by `ExpertWeightsScale`; the experts run as in section 3 with fused gate/up
   products and the SiTU activation (`Situ`: beta * tanh(g / beta) * sigmoid(g) * lb * tanh(up /
   lb)), each layer's experts at their site (`ExpertSite`: the decoder's device, or the host's
   CPU backend and operations for the layers `HostExperts` names, whose normalized rows go down and
   the weighted mixture comes back up). The output is convolved (the FFN output's history) and added to
   the stream.
7. In the loop, each pass after the first starts again from the stream before the core; before
   each core layer, four messages are mixed over the previous pass's blocks after its first and its
   output (`loop_msg_query`), and each of the q, k, v and FFN inputs is steered by its controller:
   gate = down([norm(input) | norm(message)]), cur = cur - tanh(forget(gate)) * cur +
   tanh(gain(gate)) * message.
8. The output stream is the depth mixture of `output_res_query`, RMS-normalized and multiplied by
   the classifier without its padding rows; the logits are capped as cap * tanh(x / cap) on the
   host. A `Hidden` step downloads the normalized output rows instead.

The recurrent state of a slot is, per visit, the last `ConvLength - 1` inputs of its four
convolutions (K, V, attention output, FFN output: 2 * kvDim + 2 * Dim channels) before a position
the decoder keeps per slot (0 after a reset, copied with the slot); positions before 0 read 0, so a
sequence that starts at position 0 does not depend on what its slot held. A step whose sequence
starts at another position than its slot's is refused, so a state of another position never enters
the model. After a step each sequence's slot holds its last inputs, and each checkpoint slot the
inputs before the position after its row (taken from the step's rows and the slot's old history
before that is overwritten). The CPU's states keep one array per slot, allocated when first written.
The depth mixtures read the stored blocks stacked in one buffer (block s at rows s * MaxRows
onward); in the loop the previous pass's blocks are copied to a bank stack before the pass's own
take their places. Every reduction of a row depends only on that row, its sequence's KV and its
state, so a sequence computes the same bits alone, in any batch and in any split into steps. The
decoder has no profile and takes no observers (the facade raises `NotSupportedException` for them,
block 07). Not thread-safe: one caller (the engine thread) drives it.
