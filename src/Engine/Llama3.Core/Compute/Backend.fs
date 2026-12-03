namespace Llama3.Core

open System

/// Family of a compute device. New vendors (ROCm/HIP, OpenCL, Metal...) extend this union and
/// provide an <see cref="IComputeBackend"/>; the transformer itself never changes.
type DeviceKind =
    | Cpu
    | Cuda
    | OpenCL

/// A float32 activation matrix resident on one device: <c>Rows</c> x <c>Columns</c>, row-major.
/// Every operation acts on the first <c>rows</c> rows it is given (the tokens of the current
/// step); the rest of the capacity is untouched.
type IBuffer =
    inherit IDisposable
    abstract Rows: int
    abstract Columns: int

/// An int32 vector resident on one device (positions, KV slots, block tables, row indices).
type IIndexBuffer =
    inherit IDisposable
    abstract Length: int

/// A weight tensor resident on (or visible to) one device, in a compute format.
type IWeight =
    inherit IDisposable
    abstract Name: string
    abstract Type: GgmlType
    abstract Rows: int
    abstract Columns: int
    abstract SizeInBytes: int64

/// Paged keys and values of the layers whose attention reads them on one device. A block holds
/// <c>BlockSize</c> consecutive token positions of every hosted layer, laid out as
/// [block][layer][K|V][kv head][token][head dim], so one block is one contiguous copy. Block ids
/// are global to a model (the same id names the same token range on every device). With key
/// summaries, each block also keeps per layer, KV head and dimension the minimum and maximum of
/// its keys, laid out as [block][layer][kv head][min|max][head dim].
type IKvPool =
    inherit IDisposable
    abstract Blocks: int
    abstract BlockSize: int
    /// Layers hosted by this pool (pool-local indices 0 .. Layers - 1).
    abstract Layers: int
    abstract KvHeads: int
    abstract HeadDim: int
    abstract HasKeySummaries: bool
    abstract SizeInBytes: int64

/// Where each row of a step attends: row t reads the first <c>Lengths[t]</c> positions of the
/// sequence whose block table starts at <c>TableOffsets[t]</c> in <c>Tables</c> (position p lives
/// in block <c>Tables[TableOffsets[t] + p / BlockSize]</c>). Rows of one sequence share its table;
/// a row's length is its position + 1, which makes prefill causal.
[<Struct>]
type AttentionRows =
    { TableOffsets: IIndexBuffer
      Lengths: IIndexBuffer
      Tables: IIndexBuffer }

type RopeSpec =
    { Mode: RopeMode
      HeadDim: int
      NumHeads: int
      NumKvHeads: int
      /// The angle per position of each of the HeadDim / 2 pairs, in float64 (RopeFrequencies:
      /// base frequencies, rope_freqs factors and position scaling folded in). Backends turn pair j
      /// of a row at position p by p * Frequencies[j] computed in float64, and may keep a device
      /// copy keyed by this array's identity (one array per model, never mutated).
      Frequencies: float[]
      /// Multiplies cos and sin (RopeScaling.Magnitude; 1: none).
      Magnitude: float32 }

type AttentionSpec =
    { NumHeads: int
      NumKvHeads: int
      HeadDim: int }

    member s.KvMul = s.NumHeads / s.NumKvHeads
    member s.KvDim = s.NumKvHeads * s.HeadDim

/// Packed weight allocations (IComputeBackend.LoadWeights).
[<RequireQualifiedAccess>]
module WeightPacking =
    /// Byte alignment of each tensor inside a packed allocation.
    [<Literal>]
    let Alignment = 256L

    /// Bytes of a group of float buffers (rows, columns) and int index buffers allocated together
    /// (IComputeBackend.AllocateMany), the buffers first: the sizes WeightPacking.layout packs.
    let groupSizes (shapes: struct (int * int)[]) (indexLengths: int[]) : int64[] =
        [| for struct (rows, columns) in shapes -> 4L * int64 rows * int64 columns
           for n in indexLengths -> 4L * int64 n |]

    /// Offsets of tensors of <paramref name="sizes"/> bytes packed in order, and the total.
    let layout (sizes: int64[]) : struct (int64[] * int64) =
        let offsets = Array.zeroCreate<int64> sizes.Length
        let mutable at = 0L
        for i in 0 .. sizes.Length - 1 do
            offsets.[i] <- at
            at <- at + (sizes.[i] + Alignment - 1L) / Alignment * Alignment
        struct (offsets, at)

/// A device's memory: free and total bytes, and the granularity it rounds an allocation up to (a
/// planner pads every allocation it counts to it).
type MemoryInfo =
    { Free: int64
      Total: int64
      AllocationGranularity: int64 }

/// Raised by a backend that is recording (IRecorder) when an operation needs the host (a
/// transfer, a wait, an allocation): nothing of the span was executed, and the recording is to be
/// aborted (IRecorder.AbortRecording) and the span run as plain operations.
type RecordingInterruptedException(message: string) =
    inherit InvalidOperationException(message)

/// A span of operations a backend recorded (a device graph): replaying it executes the same
/// kernels with the same arguments over the same memory, in the order they were recorded, on the
/// backend's queue.
type IRecording =
    inherit IDisposable
    /// The recorder's generation when the span was recorded: a recording of an older generation
    /// may read memory the backend has since replaced, and is never replayed.
    abstract Generation: int
    abstract Replay: unit -> unit

/// Optional backend capability: record a span of operations once and replay it at every later
/// step of the same shape. While recording, operations are recorded and not executed; one that
/// needs the host raises RecordingInterruptedException before doing anything. The backend's calls
/// come from one thread at a time, as every IComputeBackend call does.
type IRecorder =
    abstract BeginRecording: unit -> unit
    /// Ends the recording and returns its span (not yet executed: replay it to run it).
    abstract EndRecording: unit -> IRecording
    /// Ends a recording that was interrupted or failed, discarding what it recorded and any state
    /// the recorded operations left on the host side of the backend.
    abstract AbortRecording: unit -> unit
    /// Raised whenever the backend replaces memory that operations it executes may read (a buffer
    /// it grows): recordings of earlier generations are stale.
    abstract Generation: int

/// The operations a device must provide to run the decoder over the T tokens (rows) of a step.
/// All calls are enqueued in order on the device's compute stream; only <c>Download</c> and
/// <c>Synchronize</c> block the caller. A single token is the case rows = 1 of the same kernels,
/// so a sequence computes the same values alone or in any batch.
type IComputeBackend =
    inherit IDisposable
    abstract Name: string
    abstract Kind: DeviceKind
    abstract DeviceIndex: int
    abstract MemoryInfo: MemoryInfo option

    abstract Allocate: rows: int * columns: int -> IBuffer
    abstract AllocateIndices: length: int -> IIndexBuffer
    /// Buffers of <paramref name="shapes"/> (rows, columns) and index buffers of
    /// <paramref name="indexLengths"/> allocated together: a device that rounds allocations up
    /// places them in one allocation (in order, each at a multiple of WeightPacking.Alignment), every
    /// buffer a view of it and the owner releasing it; others allocate each alone. All or nothing:
    /// a failure releases what was obtained. Dispose the buffers and the owner.
    abstract AllocateMany: shapes: struct (int * int)[] * indexLengths: int[] -> struct (IBuffer[] * IIndexBuffer[] * IDisposable)
    /// Copies the first rows x Columns values of <paramref name="source"/> into the buffer.
    abstract Upload: source: float32[] * destination: IBuffer * rows: int -> unit
    /// Copies the first rows of the buffer into <paramref name="destination"/> and waits for them.
    abstract Download: source: IBuffer * destination: float32[] * rows: int -> unit
    abstract UploadIndices: source: int[] * destination: IIndexBuffer * count: int -> unit
    abstract LoadWeight: tensor: HostTensor -> IWeight
    /// Loads <paramref name="tensors"/> together: a device that rounds each allocation up (a GPU)
    /// packs them into one allocation, each at a multiple of WeightPacking.Alignment, every weight
    /// a view of it; others load each as LoadWeight does. Disposing the owner releases the packed
    /// allocation, disposing a weight what it alone owns (nothing for a packed view): dispose both.
    abstract LoadWeights: tensors: HostTensor[] -> struct (IWeight[] * IDisposable)
    /// Non-owning view of rows [firstRow, firstRow + rowCount) of a loaded weight (MoE experts are
    /// row ranges of one stacked tensor). Disposing the view does not release the parent.
    abstract SliceRows: weight: IWeight * firstRow: int * rowCount: int -> IWeight
    abstract CreateKvPool: blocks: int * blockSize: int * layers: int * kvHeads: int * headDim: int * keySummaries: bool -> IKvPool

    /// out[t] = x[t] / rms(x[t]) * weight for every row t.
    abstract RmsNorm: output: IBuffer * x: IBuffer * rows: int * weight: IWeight * eps: float32 -> unit
    /// In-place RMSNorm applied independently to each head of every row (Qwen3 QK-norm).
    abstract HeadRmsNorm: x: IBuffer * rows: int * weight: IWeight * numHeads: int * headDim: int * eps: float32 -> unit
    /// output[t] = W * x[t] for every row t (W has Rows outputs of Columns inputs).
    abstract MatMul: output: IBuffer * x: IBuffer * rows: int * weight: IWeight -> unit
    /// outputs[i][t] = weights[i] * inputs[i][t] for t below rows[i], as one job. Inputs may repeat
    /// (Q/K/V and gate/up share theirs): a backend may quantize each distinct input once and
    /// schedule all products together, so no output may be an input of the same batch. A product
    /// with 0 rows is skipped.
    abstract MatMulBatch: inputs: IBuffer[] * outputs: IBuffer[] * rows: int[] * weights: IWeight[] -> unit
    /// target[t] += other[t]
    abstract Add: target: IBuffer * other: IBuffer * rows: int -> unit
    /// target[t] += bias
    abstract AddBias: target: IBuffer * rows: int * bias: IWeight -> unit
    /// gate[t] = silu(gate[t]) * up[t]
    abstract SwiGlu: gate: IBuffer * up: IBuffer * rows: int -> unit
    /// Rotary embedding of q (NumHeads) and k (NumKvHeads) of row t at position positions[t].
    abstract Rope: q: IBuffer * k: IBuffer * rows: int * positions: IIndexBuffer * spec: RopeSpec -> unit
    /// Writes k[t] and v[t] into slot slots[t] (block * BlockSize + offset) of pool layer
    /// <paramref name="layer"/>.
    abstract WriteKv: pool: IKvPool * layer: int * k: IBuffer * v: IBuffer * rows: int * slots: IIndexBuffer -> unit
    /// For each of the first <paramref name="count"/> rows listed in <paramref name="summaryRows"/>,
    /// recomputes the key summaries of the block of its slot over offsets 0 .. its offset. The
    /// caller lists, per block written in the step, the row with the highest offset.
    abstract SummarizeKeys: pool: IKvPool * layer: int * slots: IIndexBuffer * summaryRows: IIndexBuffer * count: int -> unit
    /// Causal multi-head attention of q[t] over the positions <paramref name="attention"/> gives row t.
    abstract Attention: output: IBuffer * q: IBuffer * rows: int * pool: IKvPool * layer: int * attention: AttentionRows * spec: AttentionSpec -> unit
    /// Copies whole blocks (every layer, keys, values and summaries) from sources[i] to
    /// destinations[i], in order.
    abstract CopyBlocks: pool: IKvPool * sources: int[] * destinations: int[] * count: int -> unit
    /// Copies the first <paramref name="count"/> blocks listed in <paramref name="blocks"/> to the
    /// host, one after another: each block's floats in the pool layout
    /// [layer][K|V][kv head][token][head dim] (Layers * 2 * KvHeads * BlockSize * HeadDim of them),
    /// then, when the pool keeps key summaries, each block's summaries [layer][kv head][min|max][head
    /// dim] (Layers * KvHeads * 2 * HeadDim each) after all the blocks. Waits for the copy.
    abstract ReadBlocks: pool: IKvPool * blocks: int[] * count: int * destination: float32[] -> unit
    /// The inverse of ReadBlocks: writes the listed blocks (and their summaries, when the pool
    /// keeps them) from <paramref name="source"/> in the same layout.
    abstract WriteBlocks: pool: IKvPool * blocks: int[] * count: int * source: float32[] -> unit
    /// output[i] = x[indices[i]] for i below count.
    abstract GatherRows: output: IBuffer * x: IBuffer * indices: IIndexBuffer * count: int -> unit
    /// output[indices[i]] = x[i] for i below count (indices are distinct).
    abstract ScatterRows: output: IBuffer * x: IBuffer * indices: IIndexBuffer * count: int -> unit
    /// target[t] += weights[t][r] * x[t * ranks + r] for r = 0 .. ranks - 1 in that order, for every
    /// row t (the routed experts of a MoE layer, added in rank order).
    abstract AddWeightedRows: target: IBuffer * x: IBuffer * weights: IBuffer * ranks: int * rows: int -> unit
    abstract Synchronize: unit -> unit
    /// The backend's recording of spans of operations (device graphs), when it has one.
    abstract Recorder: IRecorder voption

/// Attention weights of one block on a device.
type DeviceAttention =
    { Norm: IWeight
      Wq: IWeight
      Wk: IWeight
      Wv: IWeight
      Wo: IWeight
      Bq: IWeight option
      Bk: IWeight option
      Bv: IWeight option
      QNorm: IWeight option
      KNorm: IWeight option }

/// Mixture of experts on a device. Per-expert views are created once at load time, so routing a
/// token allocates nothing.
type DeviceMoe =
    { Router: IWeight
      /// Owning stacked tensors (disposed with the block).
      Stacks: IWeight[]
      Gate: IWeight[]
      Up: IWeight[]
      Down: IWeight[] }

type DeviceFfnBlock =
    | DenseBlock of gate: IWeight * up: IWeight * down: IWeight
    | MoeBlock of DeviceMoe

/// Feed-forward weights of one block on a device.
type DeviceFfn = { Norm: IWeight; Block: DeviceFfnBlock }

/// The two halves of a decoder block. They can live on different devices (op-level placement).
type LayerPart =
    | AttentionPart
    | FfnPart

module DeviceWeights =

    let attention (h: HostAttention) (load: HostTensor -> IWeight) : DeviceAttention =
        { Norm = load h.Norm
          Wq = load h.Wq
          Wk = load h.Wk
          Wv = load h.Wv
          Wo = load h.Wo
          Bq = h.Bq |> Option.map load
          Bk = h.Bk |> Option.map load
          Bv = h.Bv |> Option.map load
          QNorm = h.QNorm |> Option.map load
          KNorm = h.KNorm |> Option.map load }

    /// <paramref name="slice"/> creates a row view (see <see cref="IComputeBackend.SliceRows"/>).
    let ffn (h: HostFfn) (load: HostTensor -> IWeight) (slice: IWeight * int * int -> IWeight) : DeviceFfn =
        let block =
            match h.Block with
            | Dense d -> DenseBlock(load d.Gate, load d.Up, load d.Down)
            | Moe m ->
                let gate = load m.GateExperts
                let up = load m.UpExperts
                let down = load m.DownExperts
                let experts = m.ExpertCount
                let split (w: IWeight) =
                    let rows = w.Rows / experts
                    Array.init experts (fun e -> slice (w, e * rows, rows))
                MoeBlock
                    { Router = load m.Router
                      Stacks = [| gate; up; down |]
                      Gate = split gate
                      Up = split up
                      Down = split down }
        { Norm = load h.Norm; Block = block }

    let disposeAttention (a: DeviceAttention) =
        for w in [ a.Norm; a.Wq; a.Wk; a.Wv; a.Wo ] do w.Dispose()
        for w in [ a.Bq; a.Bk; a.Bv; a.QNorm; a.KNorm ] do w |> Option.iter (fun w -> w.Dispose())

    let disposeFfn (f: DeviceFfn) =
        f.Norm.Dispose()
        match f.Block with
        | DenseBlock(g, u, d) -> for w in [ g; u; d ] do w.Dispose()
        | MoeBlock m ->
            m.Router.Dispose()
            for w in m.Stacks do w.Dispose()

/// Supplies the weights of layer parts right before they execute. Resident sources return
/// preloaded tensors; streaming sources page weights in from host memory (offloading).
/// For a given layer the runtime acquires the attention part before the FFN part.
type ILayerSource =
    inherit IDisposable
    abstract Parts: (int * LayerPart)[]
    /// Whether acquiring a part does no device work and returns the same weights every time (they
    /// stay on the device between steps): a recorded span of operations may cover these parts.
    abstract Resident: bool
    abstract AcquireAttention: layer: int -> DeviceAttention
    abstract AcquireFfn: layer: int -> DeviceFfn

/// Optional backend capability: execute whole layers whose weights live in host memory.
type IWeightStreaming =
    /// Bytes of device memory the streaming machinery needs for the given layers.
    abstract StagingBytes: layers: HostLayer[] -> int64
    abstract CreateStreamedSource: layers: (int * HostLayer)[] -> ILayerSource

/// Keeps the assigned layer parts permanently on one backend. If an upload fails midway (e.g.
/// out of device memory), every weight already uploaded is released before the error propagates.
[<Sealed>]
type ResidentLayerSource(backend: IComputeBackend, parts: (int * HostLayer * LayerPart)[]) =
    let uploaded = Collections.Generic.List<IWeight>()
    let owners = Collections.Generic.List<IDisposable>()
    /// The part's tensors loaded together (LoadWeights: one allocation on a GPU), looked up by
    /// identity; a tensor the part does not list is loaded alone.
    let loaderOf (tensors: HostTensor list) =
        let seen = Collections.Generic.HashSet<HostTensor>(HashIdentity.Reference)
        let distinct = tensors |> List.filter seen.Add |> Array.ofList
        let struct (weights, owner) = backend.LoadWeights distinct
        owners.Add owner
        uploaded.AddRange weights
        let byTensor = Collections.Generic.Dictionary<HostTensor, IWeight>(HashIdentity.Reference)
        for i in 0 .. distinct.Length - 1 do byTensor.[distinct.[i]] <- weights.[i]
        fun (t: HostTensor) ->
            match byTensor.TryGetValue t with
            | true, w -> w
            | _ ->
                let w = backend.LoadWeight t
                uploaded.Add w
                w
    let attention, ffn =
        try
            let attention =
                parts
                |> Array.choose (fun (i, h, p) ->
                    if p = AttentionPart then Some(i, DeviceWeights.attention h.Attention (loaderOf h.Attention.Tensors)) else None)
                |> dict
            let ffn =
                parts
                |> Array.choose (fun (i, h, p) ->
                    if p = FfnPart then Some(i, DeviceWeights.ffn h.Ffn (loaderOf h.Ffn.Tensors) backend.SliceRows) else None)
                |> dict
            attention, ffn
        with _ ->
            for w in uploaded do w.Dispose()
            for o in owners do o.Dispose()
            reraise ()
    let partList = parts |> Array.map (fun (i, _, p) -> i, p)
    let mutable disposed = false

    interface ILayerSource with
        member _.Parts = partList
        member _.Resident = true
        member _.AcquireAttention(layer) = attention.[layer]
        member _.AcquireFfn(layer) = ffn.[layer]
        member _.Dispose() =
            if not disposed then
                disposed <- true
                attention.Values |> Seq.iter DeviceWeights.disposeAttention
                ffn.Values |> Seq.iter DeviceWeights.disposeFfn
                for o in owners do o.Dispose()
