namespace Llama3.Core

open System

/// The short-convolution histories of every recurrent state slot of an Inkling 2 decoder, on the
/// device that convolves: per slot, the last taps - 1 inputs of every convolved channel of every
/// layer visit, <c>FloatsPerSlot</c> floats laid out by the decoder. A slot reads as zeros until it
/// is first written.
type IConvolutionStates =
    inherit IDisposable
    abstract Slots: int
    abstract FloatsPerSlot: int
    /// Slot <paramref name="destination"/> takes slot <paramref name="source"/>'s histories, or
    /// zeros when <paramref name="source"/> is -1.
    abstract Copy: source: int * destination: int -> unit

/// The operations of Inkling 2's decoder beyond IComputeBackend's, over one backend's buffers,
/// weights, index buffers and KV pool. Every reduction of a row depends only on that row and its
/// own sequence (its earlier rows in the step and its recurrent state), so a sequence computes the
/// same values alone or in any batch. Not reentrant: one step at a time. Index buffers are trusted
/// as the step decoder validates them: a sequence's rows are consecutive, at consecutive positions,
/// with one slot of its own; checkpoint rows exist and their slots are distinct from each other
/// and from every sequence's slot. Disposing releases what the implementation holds (the decoder
/// that uses it owns it).
type IInklingOperations =
    inherit IDisposable
    /// output[t] = x[t] / sqrt(mean(x[t]^2) + eps), with no weight.
    abstract PlainNorm: output: IBuffer * x: IBuffer * rows: int * eps: float32 -> unit
    /// The first <paramref name="columns"/> values of row t multiplied by factors[t] (a buffer of
    /// one column).
    abstract ScaleRows: x: IBuffer * rows: int * columns: int * factors: IBuffer -> unit
    /// Each of the <paramref name="heads"/> segments of <paramref name="width"/> values of every
    /// row multiplied by its channels' scale (a [heads x width] F32 weight, when given), then
    /// scaled down to an L2 norm of at most <paramref name="threshold"/>: x * t / max(|x|, t).
    abstract ClipHeads: x: IBuffer * rows: int * heads: int * width: int * scale: IWeight voption * threshold: float32 -> unit
    /// x[t][i] *= sigmoid(gate[t][i]) for the first <paramref name="columns"/> values.
    abstract SigmoidGate: x: IBuffer * gate: IBuffer * rows: int * columns: int -> unit
    /// SiTU of fused gate/up rows: output[t][i] = beta * tanh(g / beta) * sigmoid(g) * up, with
    /// g = gateUp[t][i], up = gateUp[t][hidden + i], up capped as lb * tanh(up / lb) when lb > 0.
    abstract Situ: output: IBuffer * gateUp: IBuffer * rows: int * hidden: int * beta: float32 * linearBeta: float32 -> unit
    /// The first <paramref name="columns"/> values of every row replaced by their tanh.
    abstract Tanh: x: IBuffer * rows: int * columns: int -> unit
    /// output[t] = [a[t] | b[t]] (a's columns, then b's).
    abstract Concatenate: output: IBuffer * a: IBuffer * b: IBuffer * rows: int -> unit
    /// The loop's control of a stream: cur = cur - forget * cur + gain * message (forget and gain
    /// already through their tanh).
    abstract Steer: current: IBuffer * message: IBuffer * forget: IBuffer * gain: IBuffer * rows: int -> unit
    /// Rows [sourceRow, sourceRow + rows) of <paramref name="source"/> copied to rows
    /// [destinationRow, destinationRow + rows) of <paramref name="destination"/> (same columns).
    abstract CopyRows: source: IBuffer * sourceRow: int * destination: IBuffer * destinationRow: int * rows: int -> unit
    /// The first rows of <paramref name="x"/> set to zero.
    abstract ClearRows: x: IBuffer * rows: int -> unit
    /// Histories of <paramref name="slots"/> slots of <paramref name="floatsPerSlot"/> floats.
    abstract CreateStates: slots: int * floatsPerSlot: int -> IConvolutionStates
    /// The causal short convolution of <paramref name="channels"/> channels with a residual: for
    /// row t, out = (u(t) + sum over lags l of (w[c, taps - 1 - l] + dyn) * u(t - l)) /
    /// sqrt((dyn ? 2 : 1) * taps + 1), with weight [channels x taps] and, when given,
    /// input-dependent taps [rows x heads * taps] (per head h of the channels, lag l at
    /// h * taps + l). u(t - l) is the input row t - l when it belongs to the row's sequence in
    /// this step (rows of a sequence are consecutive; first[t] is its first row), else the
    /// sequence's history: the last taps - 1 inputs before its first row's position, history[j]
    /// for position p - (taps - 1) + j at float <paramref name="history"/> + j * stride + c of
    /// slot slots[t]; positions before 0 read 0. Afterwards each sequence's history holds its last
    /// taps - 1 inputs, and each of the <paramref name="checkpointCount"/> checkpoints (row
    /// checkpointRows[i], into slot checkpointSlots[i] at the same place) the history as it stands
    /// after its row.
    abstract ShortConvolution:
        output: IBuffer * input: IBuffer * rows: int * channels: int * weight: IWeight * taps: IBuffer voption * heads: int *
        states: IConvolutionStates * slots: IIndexBuffer * history: int * stride: int * positions: IIndexBuffer * first: IIndexBuffer *
        checkpointRows: IIndexBuffer * checkpointSlots: IIndexBuffer * checkpointCount: int -> unit
    /// Attention of each query over the normalized states: <paramref name="count"/> stored (already
    /// normalized) states stacked in <paramref name="states"/> (state s, row t at row
    /// s * stride + t) and the current stream (normalized here, eps 1e-6), for each of the queries
    /// ([queries x Dim] F32): out_j[t] = sum_s softmax_s(q_j . S_s / sqrt Dim) S_s, into outputs[j].
    abstract MixDepth: outputs: IBuffer[] * states: IBuffer * stride: int * count: int * current: IBuffer * queries: IWeight * rows: int -> unit
    /// Causal attention with a learned relative bias, a sink and an optional window, over the
    /// paged keys and values of <paramref name="layer"/>: for row t (at positions[t]) and head h,
    /// logit(j) = q . k_j / sqrt headDim + bias(d) - sink[t][h] for the keys j at distances d =
    /// position - j within the window (all earlier keys without one), bias(d) = relativeBias[d] .
    /// r[t][h] for d below the extent, else 0; the softmax has one more logit 0 (the sink), and
    /// the output is the mix of the values. q [heads x headDim], r [heads x relative] and sink
    /// [heads] per row; relativeBias [extent x relative] F32.
    abstract RelativeAttention:
        output: IBuffer * q: IBuffer * r: IBuffer * sink: IBuffer * rows: int * pool: IKvPool * layer: int * attention: AttentionRows *
        positions: IIndexBuffer * heads: int * relativeBias: IWeight * window: int -> unit
