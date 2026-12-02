namespace Llama3.Backend.Cpu

open System
open System.Collections.Generic
open System.IO
open System.Threading
open Llama3.Core
open Llama3.Simd

type CpuOptions =
    { /// Worker threads for matrix-vector products (0 = physical cores, see CpuTopology).
      Threads: int
      /// Quantize activations to int8 for Q8_0/Q4_K/Q6_K weights (llama.cpp-style integer dot
      /// products). Disable for bit-closer parity with float reference implementations.
      QuantizedActivations: bool
      /// Kernel implementation; None = measured per format on this machine (see <see cref="Autotune"/>).
      Isa: CpuIsa option
      /// With quantized activations, the elements kept in float (see <see cref="OutlierPolicy"/>).
      Outliers: OutlierPolicy }

    static member Default = { Threads = 0; QuantizedActivations = true; Isa = None; Outliers = OutlierPolicy.Default }

/// Row-major rows x columns activations on the host.
[<Sealed>]
type CpuBuffer(rows: int, columns: int) =
    let data = Array.zeroCreate<float32> (rows * columns)
    member _.Data = data
    member _.Row(t: int) = Span<float32>(data, t * columns, columns)
    interface IBuffer with
        member _.Rows = rows
        member _.Columns = columns
        member _.Dispose() = ()

[<Sealed>]
type CpuIndexBuffer(length: int) =
    member val Data = Array.zeroCreate<int> length
    interface IIndexBuffer with
        member _.Length = length
        member _.Dispose() = ()

/// Weights stay in the host tensor (zero copy). A weight may cover only a row range of its tensor
/// (an expert of a stacked MoE tensor).
[<Sealed>]
type CpuWeight(tensor: HostTensor, firstRow: int, rowCount: int) =
    do
        if firstRow < 0 || rowCount < 0 || firstRow + rowCount > tensor.Rows then
            invalidArg (nameof rowCount) $"Rows [%d{firstRow}, %d{firstRow + rowCount}) outside '%s{tensor.Name}' (%d{tensor.Rows} rows)"

    new(tensor: HostTensor) = new CpuWeight(tensor, 0, tensor.Rows)

    member _.Tensor = tensor
    member _.FirstRow = firstRow
    member _.RowCount = rowCount

    interface IWeight with
        member _.Name = tensor.Name
        member _.Type = tensor.Type
        member _.Rows = rowCount
        member _.Columns = tensor.Columns
        member _.SizeInBytes = int64 rowCount * int64 tensor.RowBytes
        member _.Dispose() = ()

/// Paged keys and values on the host: one array per block, [layer][K|V][kv head][token][head dim],
/// so a pool is not limited by the largest array and copying a block is one array copy. Key
/// summaries are one array per block, [layer][kv head][min|max][head dim].
[<Sealed>]
type CpuKvPool(blocks: int, blockSize: int, layers: int, kvHeads: int, headDim: int, keySummaries: bool) =
    do
        if blocks <= 0 || layers <= 0 || kvHeads <= 0 || headDim <= 0 then invalidArg (nameof blocks) "A KV pool needs positive sizes"
        if blockSize <= 0 || blockSize &&& (blockSize - 1) <> 0 then invalidArg (nameof blockSize) "Block size must be a positive power of two"
        if int64 layers * 2L * int64 kvHeads * int64 blockSize * int64 headDim > int64 Array.MaxLength then
            invalidArg (nameof blockSize) "One block exceeds the largest array"
    let tile = blockSize * headDim
    let blockFloats = layers * 2 * kvHeads * tile
    let summaryFloats = layers * kvHeads * 2 * headDim
    let data = Array.init blocks (fun _ -> Array.zeroCreate<float32> blockFloats)
    let summaries = if keySummaries then Array.init blocks (fun _ -> Array.zeroCreate<float32> summaryFloats) else Array.empty
    member _.Data = data
    member _.Summaries = summaries
    /// Offset in a block's array of the [token][head dim] tile of (layer, K or V, kv head).
    member _.Tile(layer: int, kind: int, head: int) = ((layer * 2 + kind) * kvHeads + head) * tile
    /// Offset in a block's summary array of the [min|max][head dim] pair of (layer, kv head).
    member _.Summary(layer: int, head: int) = (layer * kvHeads + head) * 2 * headDim
    interface IKvPool with
        member _.Blocks = blocks
        member _.BlockSize = blockSize
        member _.Layers = layers
        member _.KvHeads = kvHeads
        member _.HeadDim = headDim
        member _.HasKeySummaries = keySummaries
        member _.SizeInBytes = int64 blocks * int64 (blockFloats + (if keySummaries then summaryFloats else 0)) * 4L
        member _.Dispose() = ()

/// Per-thread decode scratch for the float reference path.
type internal Scratch private () =
    [<ThreadStatic; DefaultValue>]
    static val mutable private buffer: float32[]

    static member Get() =
        if isNull Scratch.buffer then Scratch.buffer <- Array.zeroCreate 256
        Scratch.buffer

    [<ThreadStatic; DefaultValue>]
    static val mutable private scores: float32[]

    [<ThreadStatic; DefaultValue>]
    static val mutable private decoded: float32[]

    /// One weight row decoded to floats (the exact path), grown to the widest row seen.
    static member Decoded(length: int) =
        if isNull Scratch.decoded || Scratch.decoded.Length < length then
            Scratch.decoded <- Array.zeroCreate (max 1024 (int (System.Numerics.BitOperations.RoundUpToPowerOf2(uint length))))
        Scratch.decoded

    [<ThreadStatic; DefaultValue>]
    static val mutable private results: float32[]

    [<ThreadStatic; DefaultValue>]
    static val mutable private panel: float32[]

    /// Results of one Q8_0 panel over <paramref name="rows"/> activation rows, grown in powers of two.
    static member Panel(rows: int) =
        let length = rows * KernelGuards.PanelRows
        if isNull Scratch.panel || Scratch.panel.Length < length then
            Scratch.panel <- Array.zeroCreate (int (System.Numerics.BitOperations.RoundUpToPowerOf2(uint length)))
        Scratch.panel

    /// Results of one multi-row dot.
    static member Results() =
        if isNull Scratch.results then Scratch.results <- Array.zeroCreate KernelGuards.RowsPerDot
        Scratch.results

    /// Attention scores of one (row, head), or of a block of query rows of dense attention, grown
    /// geometrically (powers of two, from 1024) to the longest context seen by this thread, so a
    /// growing decode reallocates O(log n) times.
    static member Scores(length: int) =
        if isNull Scratch.scores || Scratch.scores.Length < length then
            Scratch.scores <- Array.zeroCreate (max 1024 (int (System.Numerics.BitOperations.RoundUpToPowerOf2(uint length))))
        Scratch.scores

/// A unit of matmul work: weight rows [Start, End) of product Matrix, for activation rows
/// [First, Last).
[<Struct>]
type internal RowChunk = { Matrix: int; Start: int; End: int; First: int; Last: int }

/// Host memory as seen by the kernel (MemAvailable accounts for reclaimable page cache).
module internal HostMemory =
    let read () : MemoryInfo option =
        if not (OperatingSystem.IsLinux()) then None
        else
            try
                let values =
                    File.ReadLines "/proc/meminfo"
                    |> Seq.choose (fun line ->
                        let parts = line.Split([| ':'; ' ' |], StringSplitOptions.RemoveEmptyEntries)
                        if parts.Length >= 2 then Some(parts.[0], int64 parts.[1] * 1024L) else None)
                    |> Map.ofSeq
                match values.TryFind "MemAvailable", values.TryFind "MemTotal" with
                | Some free, Some total -> Some { Free = free; Total = total }
                | _ -> None
            with :? IOException | :? FormatException -> None


/// IComputeBackend on the host CPU. Not reentrant: one step at a time (concurrent calls are
/// detected and rejected). Parallel kernels run on a persistent <see cref="CpuWorkerPool"/>.
[<Sealed>]
type CpuBackend(options: CpuOptions) =
    let threads = if options.Threads > 0 then options.Threads else CpuTopology.physicalCores.Value
    /// The host's pool, shared with every other backend of the process; this backend's jobs use
    /// <c>threads</c> of its threads.
    let workers =
        let pool = CpuWorkerPool.Host
        pool.Reserve threads
        pool
    let kernels =
        match options.Isa with
        | Some isa -> SimdKernels.weightsForIsa isa
        | None -> Autotune.best threads
    /// Below this many multiply-adds a job runs on the calling thread: the fork-join cost grows
    /// with the worker count, so the threshold scales with it.
    let parallelThreshold = 32_768L * int64 threads
    /// The span kernels of the same family (Llama3.Simd).
    let vector = kernels.Vector

    /// Quantized activations, one per input row of the current job (grown on demand, reused).
    let mutable quantRows = Array.empty<QuantizedActivations>
    let chunks = List<RowChunk>()
    let mutable batchInputs = Array.empty<CpuBuffer>
    let mutable batchOutputs = Array.empty<CpuBuffer>
    let mutable batchWeights = Array.empty<CpuWeight>
    let mutable batchRows = Array.empty<int>
    /// First quantized row of each product's input (-1: float path).
    let mutable batchQuant = Array.empty<int>
    /// For each quantized row of the current job: the product whose input holds it and its row
    /// there (the rows of one input are consecutive).
    let mutable quantProduct = Array.empty<int>
    let mutable quantRow = Array.empty<int>
    let mutable quantCount = 0
    /// Chunks of the parallel quantization (each a contiguous range of rows).
    let mutable quantChunks = 1
    let mutable busy = 0

    /// Inverse RoPE frequencies per (theta, head_dim, factors weight), computed once. A model has one
    /// or two such specs, so a linear scan by reference beats hashing (and allocates nothing).
    let ropeTables = List<struct (float32 * int * IWeight voption * float32[])>()
    let mutable ropeCos = Array.empty<float32>
    let mutable ropeSin = Array.empty<float32>

    // Attention job state (set per call, read by the pool's chunks = rows x heads).
    let mutable attOutput = Unchecked.defaultof<CpuBuffer>
    let mutable attQ = Unchecked.defaultof<CpuBuffer>
    let mutable attPool = Unchecked.defaultof<CpuKvPool>
    let mutable attLayer = 0
    let mutable attOffsets = Array.empty<int>
    let mutable attLengths = Array.empty<int>
    let mutable attTables = Array.empty<int>
    let mutable attSpec = { NumHeads = 1; NumKvHeads = 1; HeadDim = 2 }

    static let buffer (b: IBuffer) =
        match b with
        | :? CpuBuffer as c -> c
        | other -> invalidArg (nameof b) $"Expected a CPU buffer, got %s{other.GetType().Name}"

    static let indices (b: IIndexBuffer) =
        match b with
        | :? CpuIndexBuffer as c -> c.Data
        | other -> invalidArg (nameof b) $"Expected a CPU index buffer, got %s{other.GetType().Name}"

    static let cpuWeight (w: IWeight) =
        match w with
        | :? CpuWeight as c -> c
        | other -> invalidArg (nameof w) $"Expected a CPU weight, got %s{other.GetType().Name}"

    static let kvPool (p: IKvPool) =
        match p with
        | :? CpuKvPool as k -> k
        | other -> invalidArg (nameof p) $"Expected a CPU KV pool, got %s{other.GetType().Name}"

    /// Whole-tensor F32 view (norm weights, biases, RoPE factors).
    static let singles (w: IWeight) = (cpuWeight w).Tensor.AsSingles()

    static let rowsOf (b: IBuffer) (rows: int) (what: string) =
        if rows < 0 || rows > b.Rows then raise (ArgumentOutOfRangeException(what, rows, $"%s{what}: %d{rows} rows of a buffer of %d{b.Rows}"))

    /// Claims the shared job state (batch arrays, attention fields) for one operation; paired with
    /// <c>release</c> in a finally block at each call site, so no closure is allocated per call.
    let claim () =
        if Interlocked.Exchange(&busy, 1) = 1 then
            invalidOp "CpuBackend is not reentrant: two steps are using it concurrently"

    let release () = Volatile.Write(&busy, 0)

    let ensureBatchCapacity n =
        if batchInputs.Length < n then
            batchInputs <- Array.zeroCreate n
            batchOutputs <- Array.zeroCreate n
            batchWeights <- Array.zeroCreate n
            batchRows <- Array.zeroCreate n
            batchQuant <- Array.zeroCreate n

    /// Activation rows per tile: quantized rows (int8 quants plus scales and sums) filling half the
    /// L1 data cache, a multiple of RowsPerDot.
    let activationTile (width: int) =
        let rowBytes = int64 width + int64 width / 4L
        let rows = int (CpuTopology.dataCaches.Value.L1 / 2L / rowBytes)
        max KernelGuards.RowsPerDot (rows / KernelGuards.RowsPerDot * KernelGuards.RowsPerDot)

    /// Float activation rows per tile of the exact path: half the L2.
    let floatTile (width: int) =
        max 1 (int (CpuTopology.dataCaches.Value.L2 / 2L / (4L * int64 width)))

    /// Weight rows per tile: half the L2.
    let weightTileRows (tensor: HostTensor) =
        max 1 (int (CpuTopology.dataCaches.Value.L2 / 2L / int64 tensor.RowBytes))

    /// Activation rows [First, Last) of the product against weight rows [Start, End): each weight
    /// row is read once for all those rows (it stays in cache), and every output is the same dot
    /// product a single row computes.
    let runChunk (c: RowChunk) =
        let w = batchWeights.[c.Matrix]
        let x = batchInputs.[c.Matrix]
        let o = batchOutputs.[c.Matrix]
        let q = batchQuant.[c.Matrix]
        let xCols = (x :> IBuffer).Columns
        let oCols = (o :> IBuffer).Columns
        let xd = x.Data
        let od = o.Data
        let scratch = Span<float32>(Scratch.Get())
        if q >= 0 && w.Tensor.Type = GgmlType.Q8_0 then
            // Q8_0 in panels: a tile of weight rows sized for half the L2 is swept by tiles of
            // activation rows sized for half the L1, each in panels of PanelRows weight rows; every
            // output is the panel's chain (the same bits whatever the tiles and the row count),
            // plus the correction of the row's outliers.
            let rowTile = activationTile xCols
            // Whole panels per weight tile (a tile of wide rows can be shorter than a panel).
            let weightTile = Numerics.alignUp (int64 (weightTileRows w.Tensor)) (int64 KernelGuards.PanelRows) |> int
            let blocks = w.Tensor.Columns / 32
            let rowBytes = w.Tensor.RowBytes
            let panel = Span<float32>(Scratch.Panel rowTile)
            let mutable r0 = c.Start
            while r0 < c.End do
                let r1 = min c.End (r0 + weightTile)
                let mutable t0 = c.First
                while t0 < c.Last do
                    let t1 = min c.Last (t0 + rowTile)
                    let n = t1 - t0
                    let mutable p = r0
                    while p < r1 do
                        let wRows = min KernelGuards.PanelRows (r1 - p)
                        kernels.DotQ8_0Panel(w.Tensor.RowsSpan(w.FirstRow + p, wRows), rowBytes, wRows, blocks, quantRows, q + t0, n, panel)
                        for k in 0 .. n - 1 do
                            let x = quantRows.[q + t0 + k]
                            let at = (t0 + k) * oCols + p
                            if x.OutlierCount = 0 then
                                for j in 0 .. wRows - 1 do od.[at + j] <- panel.[k * KernelGuards.PanelRows + j]
                            else
                                for j in 0 .. wRows - 1 do
                                    od.[at + j] <- panel.[k * KernelGuards.PanelRows + j] + CpuKernels.outlierCorrection w.Tensor (w.FirstRow + p + j) x
                        p <- p + wRows
                    t0 <- t1
                r0 <- r1
        elif q >= 0 then
            // Integer path, tiled: a tile of activation rows sized for half the L1 data cache is
            // swept by a tile of weight rows sized for half the L2, so both are read from cache;
            // within a tile, groups of up to RowsPerDot activation rows share each weight row's
            // unpacking. Every output is still the same dot product.
            let results = Span<float32>(Scratch.Results())
            let rowTile = activationTile xCols
            let weightTile = weightTileRows w.Tensor
            let mutable r0 = c.Start
            while r0 < c.End do
                let r1 = min c.End (r0 + weightTile)
                let mutable t0 = c.First
                while t0 < c.Last do
                    let t1 = min c.Last (t0 + rowTile)
                    for r in r0 .. r1 - 1 do
                        let row = w.FirstRow + r
                        let mutable t = t0
                        while t < t1 do
                            let count = min KernelGuards.RowsPerDot (t1 - t)
                            if count = 1 then
                                od.[t * oCols + r] <- CpuKernels.dotRow kernels w.Tensor row (ReadOnlySpan<float32>(xd, t * xCols, xCols)) (ValueSome quantRows.[q + t]) scratch
                            else
                                CpuKernels.dotRowsQuantized kernels w.Tensor row quantRows (q + t) count results
                                for k in 0 .. count - 1 do
                                    od.[(t + k) * oCols + r] <- results.[k]
                            t <- t + count
                    t0 <- t1
                r0 <- r1
        else
            // F32 and BF16 rows are dotted as stored; a decoded format with one activation row does
            // not repay decoding its whole row first (the chunked single-row dot, same bits).
            let direct =
                match w.Tensor.Type with
                | GgmlType.F32 | GgmlType.BF16 -> true
                | _ -> c.Last - c.First = 1
            match w.Tensor.Type with
            | _ when direct ->
                for r in c.Start .. c.End - 1 do
                    let row = w.FirstRow + r
                    for t in c.First .. c.Last - 1 do
                        od.[t * oCols + r] <- CpuKernels.dotRow kernels w.Tensor row (ReadOnlySpan<float32>(xd, t * xCols, xCols)) ValueNone scratch
            | dtype ->
                // Exact path of a quantized format, tiled: each weight row is decoded once per tile
                // of activation rows (sized for half the L2), and every activation row of the tile
                // takes the same float dot the single-row path takes.
                let cols = w.Tensor.Columns
                let decoded = Span<float32>(Scratch.Decoded cols, 0, cols)
                let rowTile = floatTile xCols
                let mutable t0 = c.First
                while t0 < c.Last do
                    let t1 = min c.Last (t0 + rowTile)
                    for r in c.Start .. c.End - 1 do
                        CpuKernels.decodeRow dtype (w.Tensor.RowSpan(w.FirstRow + r)) cols decoded
                        let ro = Span<float32>.op_Implicit decoded
                        for t in t0 .. t1 - 1 do
                            od.[t * oCols + r] <- CpuKernels.dotPredecoded kernels dtype ro (ReadOnlySpan<float32>(xd, t * xCols, cols))
                    t0 <- t1

    let matMulJob = { new IChunkJob with member _.Execute i = runChunk chunks.[i] }

    /// Quantizes rows [first, last) of the current job (see quantProduct).
    let quantizeRows (first: int) (last: int) =
        for slot in first .. last - 1 do
            let x = batchInputs.[quantProduct.[slot]]
            let width = (x :> IBuffer).Columns
            quantRows.[slot].Quantize(ReadOnlySpan<float32>(x.Data, quantRow.[slot] * width, width), options.Outliers)

    /// Chunk i of quantChunks quantizes its share of the job's rows.
    let quantizeJob =
        { new IChunkJob with
            member _.Execute i =
                quantizeRows (int (int64 quantCount * int64 i / int64 quantChunks)) (int (int64 quantCount * int64 (i + 1) / int64 quantChunks)) }

    /// Products over batchInputs/Outputs/Weights/Rows[0..n-1]. Every distinct input (by reference
    /// and row count) consumed by an integer kernel is quantized exactly once per row, then all
    /// weight rows of all products are scheduled as one balanced job.
    let matMulBatch (n: int) =
        let mutable totalWork = 0L
        for i in 0 .. n - 1 do
            // A product without weight rows has no output to compute.
            if batchRows.[i] > 0 && batchWeights.[i].RowCount = 0 then batchRows.[i] <- 0
            let rows = batchRows.[i]
            if rows > 0 then
                let w = batchWeights.[i]
                let x = batchInputs.[i] :> IBuffer
                let o = batchOutputs.[i] :> IBuffer
                let cols = w.Tensor.Columns
                if x.Columns < cols then invalidArg "inputs" $"Weight '%s{w.Tensor.Name}' expects %d{cols} inputs, rows have %d{x.Columns}"
                if o.Columns < w.RowCount then invalidArg "outputs" $"Output rows for '%s{w.Tensor.Name}' are too short (%d{o.Columns} < %d{w.RowCount})"
                rowsOf x rows "inputs"
                rowsOf o rows "outputs"
                totalWork <- totalWork + int64 w.RowCount * int64 cols * int64 rows
        let mutable used = 0
        let mutable quantElements = 0L
        for i in 0 .. n - 1 do
            batchQuant.[i] <- -1
            let rows = batchRows.[i]
            let x = batchInputs.[i]
            if rows > 0 && options.QuantizedActivations && CpuKernels.usesQuantizedActivations batchWeights.[i].Tensor.Type then
                let width = (x :> IBuffer).Columns
                if width % 32 <> 0 then
                    invalidOp $"Activations of length %d{width} cannot feed the integer kernels (multiple of 32 required)"
                let mutable j = 0
                while j < i && batchQuant.[i] < 0 do
                    if obj.ReferenceEquals(batchInputs.[j], x) && batchRows.[j] = rows && batchQuant.[j] >= 0 then batchQuant.[i] <- batchQuant.[j]
                    j <- j + 1
                if batchQuant.[i] < 0 then
                    if quantRows.Length < used + rows then
                        let size = max (used + rows) (2 * quantRows.Length)
                        let grown = Array.zeroCreate<QuantizedActivations> size
                        Array.blit quantRows 0 grown 0 quantRows.Length
                        quantRows <- grown
                        Array.Resize(&quantProduct, size)
                        Array.Resize(&quantRow, size)
                    for t in 0 .. rows - 1 do
                        let slot = used + t
                        if isNull (box quantRows.[slot]) || quantRows.[slot].Quants.Length < width then
                            quantRows.[slot] <- QuantizedActivations(max width 4096)
                        quantProduct.[slot] <- i
                        quantRow.[slot] <- t
                        quantElements <- quantElements + int64 width
                    batchQuant.[i] <- used
                    used <- used + rows
        // Every row is quantized on its own (the same bits whoever runs it): in parallel over
        // contiguous ranges of rows once the job repays a fork.
        quantCount <- used
        if quantElements < parallelThreshold || threads = 1 then quantizeRows 0 used
        else
            quantChunks <- min used (2 * threads)
            workers.Run(quantizeJob, quantChunks, threads)
        chunks.Clear()
        if totalWork < parallelThreshold || threads = 1 then
            for m in 0 .. n - 1 do
                if batchRows.[m] > 0 then runChunk { Matrix = m; Start = 0; End = batchWeights.[m].RowCount; First = 0; Last = batchRows.[m] }
        else
            // Roughly 4 chunks per thread over the whole job, each product getting its share. A
            // product is split over weight rows (never below 8 per chunk); when that gives fewer
            // chunks than its share (narrow weights: router, K/V, experts), its activation rows are
            // split too. Every output is still one dot product, so the split changes no value.
            let targetChunks = int64 threads * 4L
            for m in 0 .. n - 1 do
                let rows = batchRows.[m]
                if rows > 0 then
                    let w = batchWeights.[m]
                    let wRows = w.RowCount
                    let share = max 1 (int (targetChunks * int64 wRows * int64 w.Tensor.Columns * int64 rows / totalWork))
                    // Q8_0 products with int8 activations run in panels: chunks of whole panels.
                    let size =
                        if batchQuant.[m] >= 0 && w.Tensor.Type = GgmlType.Q8_0 then
                            Numerics.alignUp (int64 (max 8 (Numerics.divUp wRows share))) (int64 KernelGuards.PanelRows) |> int
                        else max 8 (Numerics.divUp wRows share)
                    let rowChunks = Numerics.divUp wRows size
                    let rowSplits = min rows (max 1 (share / rowChunks))
                    let span = Numerics.divUp rows rowSplits
                    let mutable first = 0
                    while first < rows do
                        let last = min rows (first + span)
                        let mutable s = 0
                        while s < wRows do
                            chunks.Add { Matrix = m; Start = s; End = min wRows (s + size); First = first; Last = last }
                            s <- s + size
                        first <- last
            workers.Run(matMulJob, chunks.Count, threads)
        // Drop references to the caller's buffers and weights once the job is done.
        Array.Clear(batchInputs, 0, n)
        Array.Clear(batchOutputs, 0, n)
        Array.Clear(batchWeights, 0, n)

    /// One (row, head) of paged attention: scores over the row's positions, softmax, value mix,
    /// in the same order as for a single token.
    let attentionHead (job: int) =
        let spec = attSpec
        let t = job / spec.NumHeads
        let h = job - t * spec.NumHeads
        let headDim = spec.HeadDim
        let pool = attPool
        let p = pool :> IKvPool
        let shift = System.Numerics.BitOperations.Log2(uint p.BlockSize)
        let mask = p.BlockSize - 1
        let kvHead = h / spec.KvMul
        let keyTile = pool.Tile(attLayer, 0, kvHead)
        let valueTile = pool.Tile(attLayer, 1, kvHead)
        let scale = MathF.Sqrt(float32 headDim)
        let qh = ReadOnlySpan<float32>(attQ.Data, t * (attQ :> IBuffer).Columns + h * headDim, headDim)
        let length = attLengths.[t]
        let table = attOffsets.[t]
        let scores = Span<float32>(Scratch.Scores length, 0, length)
        for pos in 0 .. length - 1 do
            let block = pool.Data.[attTables.[table + (pos >>> shift)]]
            scores.[pos] <- vector.DotF32(qh, ReadOnlySpan<float32>(block, keyTile + (pos &&& mask) * headDim, headDim)) / scale
        vector.Softmax scores
        let oh = Span<float32>(attOutput.Data, t * (attOutput :> IBuffer).Columns + h * headDim, headDim)
        oh.Clear()
        for pos in 0 .. length - 1 do
            let block = pool.Data.[attTables.[table + (pos >>> shift)]]
            vector.Axpy(scores.[pos], ReadOnlySpan<float32>(block, valueTile + (pos &&& mask) * headDim, headDim), oh)

    let attentionJob = { new IChunkJob with member _.Execute job = attentionHead job }

    let inverseFrequencies (spec: RopeSpec) =
        let sameFactors (stored: IWeight voption) =
            match stored, spec.FreqFactors with
            | ValueNone, None -> true
            | ValueSome a, Some b -> obj.ReferenceEquals(a, b)
            | _ -> false
        let mutable found = -1
        let mutable i = 0
        while found < 0 && i < ropeTables.Count do
            let struct (theta, headDim, factors, _) = ropeTables.[i]
            if theta = spec.Theta && headDim = spec.HeadDim && sameFactors factors then found <- i
            i <- i + 1
        if found >= 0 then
            let struct (_, _, _, table) = ropeTables.[found]
            table
        else
            let half = spec.HeadDim / 2
            let factors = spec.FreqFactors |> Option.map (fun f -> (singles f).ToArray())
            let table =
                Array.init half (fun j ->
                    let freq = 1.0f / MathF.Pow(spec.Theta, float32 (2 * j) / float32 spec.HeadDim)
                    match factors with
                    | Some f -> freq / f.[j]
                    | None -> freq)
            ropeTables.Add(struct (spec.Theta, spec.HeadDim, (match spec.FreqFactors with Some f -> ValueSome f | None -> ValueNone), table))
            table

    // Dense attention job state (set per call, read by the pool's chunks).
    let mutable denseOutput = Unchecked.defaultof<CpuBuffer>
    let mutable denseQ = Unchecked.defaultof<CpuBuffer>
    let mutable denseK = Unchecked.defaultof<CpuBuffer>
    let mutable denseV = Unchecked.defaultof<CpuBuffer>
    let mutable denseRows = 0
    let mutable denseHeads = 0
    let mutable denseHeadDim = 0
    /// Keys transposed per head (heads x headDim x rows), grown to the largest step and reused.
    let mutable denseKeys = Array.empty<float32>
    /// Query rows per attention job: each block of keys and values is read once for them.
    [<Literal>]
    let DenseBlock = 4

    /// Pre-pass job h: head h's keys transposed, so each score row is a product with them.
    let transposeHead (h: int) =
        let n = denseRows
        let d = denseHeadDim
        let kCols = (denseK :> IBuffer).Columns
        let keys = denseK.Data
        let target = Span<float32>(denseKeys, h * d * n, d * n)
        for j in 0 .. n - 1 do
            let source = j * kCols + h * d
            for e in 0 .. d - 1 do target.[e * n + j] <- keys.[source + e]

    /// Job (head, block of up to DenseBlock query rows): scores = Q K^T / sqrt(headDim) by one
    /// product, softmax per row, then the value mix P V by another product.
    let denseBlock (job: int) =
        let blocks = (denseRows + DenseBlock - 1) / DenseBlock
        let h = job / blocks
        let t0 = (job - h * blocks) * DenseBlock
        let r = min DenseBlock (denseRows - t0)
        let n = denseRows
        let d = denseHeadDim
        let scale = MathF.Sqrt(float32 d)
        let qCols = (denseQ :> IBuffer).Columns
        let vCols = (denseV :> IBuffer).Columns
        let oCols = (denseOutput :> IBuffer).Columns
        let scores = Span<float32>(Scratch.Scores(DenseBlock * n), 0, r * n)
        vector.Gemm(ReadOnlySpan(denseQ.Data, t0 * qCols + h * d, (r - 1) * qCols + d), qCols,
                    ReadOnlySpan(denseKeys, h * d * n, d * n), n,
                    scores, n, r, n, d)
        for k in 0 .. r - 1 do
            let row = scores.Slice(k * n, n)
            for j in 0 .. n - 1 do row.[j] <- row.[j] / scale
            vector.SoftmaxVector row
        vector.Gemm(Span<float32>.op_Implicit scores, n,
                    ReadOnlySpan(denseV.Data, h * d, (n - 1) * vCols + d), vCols,
                    Span(denseOutput.Data, t0 * oCols + h * d, (r - 1) * oCols + d), oCols, r, d, n)

    let transposeJob = { new IChunkJob with member _.Execute h = transposeHead h }
    let denseJob = { new IChunkJob with member _.Execute job = denseBlock job }

    // Row-wise encoder job state (LayerNorm and GELU, chunks of rows on the pool).
    let mutable rowsOutput = Unchecked.defaultof<CpuBuffer>
    let mutable rowsInput = Unchecked.defaultof<CpuBuffer>
    let mutable rowsWeight = Unchecked.defaultof<HostTensor>
    let mutable rowsBias = Unchecked.defaultof<HostTensor>
    let mutable rowsEps = 0.0f
    let mutable rowsCount = 0
    let mutable rowsPerChunk = 1
    let mutable rowsGelu = false

    let rowChunk (chunk: int) =
        let first = chunk * rowsPerChunk
        let last = min rowsCount (first + rowsPerChunk) - 1
        for t in first .. last do
            if rowsGelu then vector.Gelu(rowsInput.Row t)
            else
                let n = (rowsInput :> IBuffer).Columns
                vector.LayerNorm(
                    (rowsOutput.Row t).Slice(0, n), Span<float32>.op_Implicit (rowsInput.Row t),
                    rowsWeight.AsSingles().Slice(0, n), rowsBias.AsSingles().Slice(0, n), rowsEps)

    let rowJob = { new IChunkJob with member _.Execute chunk = rowChunk chunk }

    /// Runs <c>rowChunk</c> over <paramref name="rows"/> rows of <paramref name="columns"/> values:
    /// one chunk per worker share, none smaller than the parallel threshold's worth of values.
    let runRows (rows: int) (columns: int) =
        let perRow = max 1L (int64 columns * 16L)
        let byWork = int (min (int64 rows) (max 1L (int64 rows * perRow / (parallelThreshold / int64 threads))))
        let chunks = max 1 (min byWork (4 * threads))
        rowsPerChunk <- (rows + chunks - 1) / chunks
        rowsCount <- rows
        workers.Run(rowJob, (rows + rowsPerChunk - 1) / rowsPerChunk, threads)

    member _.Threads = threads
    member _.Kernels = kernels
    member _.Options = options

    /// LayerNorm over each of the first <paramref name="rows"/> rows of <paramref name="x"/> into
    /// <paramref name="output"/>: (x - mean) / sqrt(variance + eps) * weight + bias, the mean and
    /// variance accumulated in double precision. Encoders (block 05).
    member _.LayerNorm(output: IBuffer, x: IBuffer, rows: int, weight: IWeight, bias: IWeight, eps: float32) =
        rowsOf x rows "LayerNorm"
        rowsOf output rows "LayerNorm"
        if output.Columns < x.Columns then invalidArg (nameof output) "LayerNorm: output rows shorter than input rows"
        let w = (cpuWeight weight).Tensor
        let b = (cpuWeight bias).Tensor
        if w.Type <> GgmlType.F32 || b.Type <> GgmlType.F32 || w.Rows * w.Columns < x.Columns || b.Rows * b.Columns < x.Columns then
            invalidArg (nameof weight) "LayerNorm: weight and bias are F32 vectors as long as the rows"
        if rows > 0 then
            claim ()
            try
                rowsOutput <- buffer output
                rowsInput <- buffer x
                rowsWeight <- w
                rowsBias <- b
                rowsEps <- eps
                rowsGelu <- false
                runRows rows x.Columns
            finally
                rowsOutput <- Unchecked.defaultof<_>
                rowsInput <- Unchecked.defaultof<_>
                rowsWeight <- Unchecked.defaultof<_>
                rowsBias <- Unchecked.defaultof<_>
                release ()

    /// GELU of every value of the first <paramref name="rows"/> rows of <paramref name="x"/>, in
    /// place: x * Phi(x) (VectorKernels.Gelu), rows in chunks on the worker pool.
    member _.Gelu(x: IBuffer, rows: int) =
        rowsOf x rows "Gelu"
        if rows > 0 then
            claim ()
            try
                rowsInput <- buffer x
                rowsGelu <- true
                runRows rows x.Columns
            finally
                rowsInput <- Unchecked.defaultof<_>
                release ()

    /// Bidirectional attention over the first <paramref name="rows"/> rows: for each row and head,
    /// softmax(q k^T / sqrt headDim) over every row's key, then the mix of their values, into
    /// <paramref name="output"/>. Each head's keys are transposed once, then each job takes a head
    /// and a block of query rows: the scores by one product with the keys (VectorKernels.Gemm), a
    /// vector softmax per row, the output by one product with the values.
    member _.DenseAttention(output: IBuffer, q: IBuffer, k: IBuffer, v: IBuffer, rows: int, heads: int, headDim: int) =
        if heads <= 0 || headDim <= 0 then invalidArg (nameof heads) $"DenseAttention: %d{heads} heads of %d{headDim}"
        let check (b: IBuffer) (what: string) =
            rowsOf b rows "DenseAttention"
            if b.Columns < heads * headDim then invalidArg what $"DenseAttention: %s{what} rows are shorter than %d{heads} heads of %d{headDim}"
        check output "output"
        check q "q"
        check k "k"
        check v "v"
        claim ()
        try
            denseOutput <- buffer output
            denseQ <- buffer q
            denseK <- buffer k
            denseV <- buffer v
            denseRows <- rows
            denseHeads <- heads
            denseHeadDim <- headDim
            if denseKeys.Length < heads * headDim * rows then
                denseKeys <- Array.zeroCreate (max (heads * headDim * rows) (2 * denseKeys.Length))
            let jobs = heads * ((rows + DenseBlock - 1) / DenseBlock)
            // Below the parallel threshold the jobs run on the calling thread.
            if int64 rows * int64 rows * int64 (heads * headDim) < parallelThreshold then
                for h in 0 .. heads - 1 do transposeHead h
                for job in 0 .. jobs - 1 do denseBlock job
            else
                workers.Run(transposeJob, heads, threads)
                workers.Run(denseJob, jobs, threads)
        finally
            denseOutput <- Unchecked.defaultof<_>
            denseQ <- Unchecked.defaultof<_>
            denseK <- Unchecked.defaultof<_>
            denseV <- Unchecked.defaultof<_>
            release ()
    /// Built once: the profiler reads it at every phase boundary.
    member val private DisplayName = $"CPU (%d{threads} threads, %s{kernels.Description})"

    interface IComputeBackend with
        member this.Name = this.DisplayName
        member _.Kind = Cpu
        member _.DeviceIndex = 0
        member _.MemoryInfo = HostMemory.read ()

        member _.Allocate(rows, columns) =
            if rows <= 0 || columns <= 0 then invalidArg (nameof rows) $"A buffer needs positive sizes, got %d{rows} x %d{columns}"
            if int64 rows * int64 columns > int64 Array.MaxLength then invalidArg (nameof rows) $"%d{rows} x %d{columns} values exceed one buffer"
            new CpuBuffer(rows, columns) :> IBuffer

        member _.AllocateIndices(length) =
            if length <= 0 then invalidArg (nameof length) "An index buffer needs a positive length"
            new CpuIndexBuffer(length) :> IIndexBuffer

        member _.Upload(source, destination, rows) =
            let d = buffer destination
            rowsOf destination rows "Upload"
            let n = rows * destination.Columns
            if source.Length < n then invalidArg (nameof source) $"Upload of %d{rows} rows needs %d{n} values, got %d{source.Length}"
            Array.Copy(source, d.Data, n)

        member _.Download(source, destination, rows) =
            let s = buffer source
            rowsOf source rows "Download"
            let n = rows * source.Columns
            if destination.Length < n then invalidArg (nameof destination) $"Download of %d{rows} rows needs %d{n} values, got %d{destination.Length}"
            Array.Copy(s.Data, destination, n)

        member _.UploadIndices(source, destination, count) =
            let d = indices destination
            if count < 0 || count > d.Length || count > source.Length then
                raise (ArgumentOutOfRangeException(nameof count, count, $"Index upload of %d{count} into %d{d.Length}"))
            Array.Copy(source, d, count)

        member _.LoadWeight(t) = new CpuWeight(t) :> IWeight

        member _.SliceRows(weight, firstRow, rowCount) =
            let w = cpuWeight weight
            if firstRow + rowCount > w.RowCount then
                invalidArg (nameof rowCount) $"Slice [%d{firstRow}, %d{firstRow + rowCount}) exceeds %d{w.RowCount} rows"
            new CpuWeight(w.Tensor, w.FirstRow + firstRow, rowCount) :> IWeight

        member _.CreateKvPool(blocks, blockSize, layers, kvHeads, headDim, keySummaries) =
            new CpuKvPool(blocks, blockSize, layers, kvHeads, headDim, keySummaries) :> IKvPool

        member _.RmsNorm(output, x, rows, weight, eps) =
            let xb = buffer x
            let ob = buffer output
            rowsOf x rows "RmsNorm"
            rowsOf output rows "RmsNorm"
            if output.Columns < x.Columns then invalidArg (nameof output) "RmsNorm: output rows shorter than input rows"
            let w = singles weight
            for t in 0 .. rows - 1 do
                vector.RmsNorm((ob.Row t).Slice(0, x.Columns), Span<float32>.op_Implicit (xb.Row t), w, eps)

        member _.HeadRmsNorm(x, rows, weight, numHeads, headDim, eps) =
            let xb = buffer x
            rowsOf x rows "HeadRmsNorm"
            if numHeads * headDim > x.Columns then invalidArg (nameof numHeads) "HeadRmsNorm: heads exceed the row"
            let w = singles weight
            for t in 0 .. rows - 1 do
                let row = xb.Row t
                for h in 0 .. numHeads - 1 do
                    let span = row.Slice(h * headDim, headDim)
                    vector.RmsNorm(span, Span<float32>.op_Implicit span, w, eps)

        member _.MatMul(output, x, rows, weight) =
            claim ()
            try
                ensureBatchCapacity 1
                batchInputs.[0] <- buffer x
                batchOutputs.[0] <- buffer output
                batchWeights.[0] <- cpuWeight weight
                batchRows.[0] <- rows
                matMulBatch 1
            finally release ()

        member _.MatMulBatch(inputs, outputs, rows, weights) =
            let n = weights.Length
            if inputs.Length <> n || outputs.Length <> n || rows.Length < n then
                invalidArg (nameof weights) "inputs, outputs, rows and weights must describe the same products"
            claim ()
            try
                ensureBatchCapacity n
                for i in 0 .. n - 1 do
                    batchRows.[i] <- rows.[i]
                    if rows.[i] > 0 then
                        batchInputs.[i] <- buffer inputs.[i]
                        batchOutputs.[i] <- buffer outputs.[i]
                        batchWeights.[i] <- cpuWeight weights.[i]
                matMulBatch n
            finally release ()

        member _.Add(target, other, rows) =
            rowsOf target rows "Add"
            rowsOf other rows "Add"
            if other.Columns <> target.Columns then invalidArg (nameof other) "Add: operand rows differ in width"
            let n = rows * target.Columns
            vector.Add(Span((buffer target).Data, 0, n), ReadOnlySpan((buffer other).Data, 0, n))

        member _.AddBias(target, rows, bias) =
            let tb = buffer target
            rowsOf target rows "AddBias"
            let b = singles bias
            if b.Length < target.Columns then invalidArg (nameof bias) $"Bias '%s{bias.Name}' is shorter than the rows"
            for t in 0 .. rows - 1 do
                vector.Add(tb.Row t, b.Slice(0, target.Columns))

        member _.SwiGlu(gate, up, rows) =
            rowsOf gate rows "SwiGlu"
            rowsOf up rows "SwiGlu"
            if up.Columns <> gate.Columns then invalidArg (nameof up) "SwiGlu: gate and up rows differ in width"
            let n = rows * gate.Columns
            vector.SwiGlu(Span((buffer gate).Data, 0, n), ReadOnlySpan((buffer up).Data, 0, n))

        member _.Rope(q, k, rows, positions, spec) =
            let qb = buffer q
            let kb = buffer k
            let pos = indices positions
            rowsOf q rows "Rope"
            rowsOf k rows "Rope"
            if q.Columns < spec.NumHeads * spec.HeadDim || k.Columns < spec.NumKvHeads * spec.HeadDim then
                invalidArg (nameof q) "Rope: q/k rows too short"
            let half = spec.HeadDim / 2
            if ropeCos.Length < half then
                ropeCos <- Array.zeroCreate half
                ropeSin <- Array.zeroCreate half
            let inverse = inverseFrequencies spec
            for t in 0 .. rows - 1 do
                let position = float32 pos.[t]
                for j in 0 .. half - 1 do
                    let angle = position * inverse.[j]
                    ropeCos.[j] <- MathF.Cos angle
                    ropeSin.[j] <- MathF.Sin angle
                let cos = ReadOnlySpan<float32>(ropeCos, 0, half)
                let sin = ReadOnlySpan<float32>(ropeSin, 0, half)
                vector.Rope((qb.Row t).Slice(0, spec.NumHeads * spec.HeadDim), spec.NumHeads, spec.HeadDim, (spec.Mode = NeoX), cos, sin)
                vector.Rope((kb.Row t).Slice(0, spec.NumKvHeads * spec.HeadDim), spec.NumKvHeads, spec.HeadDim, (spec.Mode = NeoX), cos, sin)

        member _.WriteKv(pool, layer, k, v, rows, slots) =
            let p = kvPool pool
            let kd = buffer k
            let vd = buffer v
            let s = indices slots
            rowsOf k rows "WriteKv"
            rowsOf v rows "WriteKv"
            let headDim = pool.HeadDim
            let kvDim = pool.KvHeads * headDim
            if k.Columns < kvDim || v.Columns < kvDim then invalidArg (nameof k) "WriteKv: k/v rows shorter than the pool's KV width"
            if uint layer >= uint pool.Layers then raise (ArgumentOutOfRangeException(nameof layer, layer, "Layer outside the pool"))
            let shift = System.Numerics.BitOperations.Log2(uint pool.BlockSize)
            let mask = pool.BlockSize - 1
            let capacity = pool.Blocks * pool.BlockSize
            for t in 0 .. rows - 1 do
                let slot = s.[t]
                if uint slot >= uint capacity then raise (ArgumentOutOfRangeException(nameof slots, slot, "KV slot outside the pool"))
                let block = p.Data.[slot >>> shift]
                let offset = (slot &&& mask) * headDim
                for h in 0 .. pool.KvHeads - 1 do
                    Array.Copy(kd.Data, t * k.Columns + h * headDim, block, p.Tile(layer, 0, h) + offset, headDim)
                    Array.Copy(vd.Data, t * v.Columns + h * headDim, block, p.Tile(layer, 1, h) + offset, headDim)

        member _.SummarizeKeys(pool, layer, slots, summaryRows, count) =
            let p = kvPool pool
            if not pool.HasKeySummaries then invalidOp "This KV pool keeps no key summaries"
            if uint layer >= uint pool.Layers then raise (ArgumentOutOfRangeException(nameof layer, layer, "Layer outside the pool"))
            let s = indices slots
            let r = indices summaryRows
            if count < 0 || count > r.Length then raise (ArgumentOutOfRangeException(nameof count, count, "More summary rows than listed"))
            let capacity = pool.Blocks * pool.BlockSize
            let headDim = pool.HeadDim
            let shift = System.Numerics.BitOperations.Log2(uint pool.BlockSize)
            let mask = pool.BlockSize - 1
            for i in 0 .. count - 1 do
                let slot = s.[r.[i]]
                if uint slot >= uint capacity then raise (ArgumentOutOfRangeException(nameof slots, slot, "KV slot outside the pool"))
                let blockIndex = slot >>> shift
                let block = p.Data.[blockIndex]
                let summary = p.Summaries.[blockIndex]
                let last = slot &&& mask
                for h in 0 .. pool.KvHeads - 1 do
                    let tile = p.Tile(layer, 0, h)
                    let target = p.Summary(layer, h)
                    for d in 0 .. headDim - 1 do
                        let mutable lo = block.[tile + d]
                        let mutable hi = lo
                        for o in 1 .. last do
                            let v = block.[tile + o * headDim + d]
                            if v < lo then lo <- v
                            if v > hi then hi <- v
                        summary.[target + d] <- lo
                        summary.[target + headDim + d] <- hi

        member _.Attention(output, q, rows, pool, layer, attention, spec) =
            let p = kvPool pool
            rowsOf q rows "Attention"
            rowsOf output rows "Attention"
            if q.Columns < spec.NumHeads * spec.HeadDim || output.Columns < spec.NumHeads * spec.HeadDim then
                invalidArg (nameof q) "Attention: q/output rows too short"
            if spec.NumKvHeads <> pool.KvHeads || spec.HeadDim <> pool.HeadDim then invalidArg (nameof spec) "Attention: spec does not match the pool"
            if spec.NumHeads % spec.NumKvHeads <> 0 then invalidArg (nameof spec) "Attention: query heads must be a multiple of KV heads"
            if uint layer >= uint pool.Layers then raise (ArgumentOutOfRangeException(nameof layer, layer, "Layer outside the pool"))
            claim ()
            try
                attOutput <- buffer output
                attQ <- buffer q
                attPool <- p
                attLayer <- layer
                attOffsets <- indices attention.TableOffsets
                attLengths <- indices attention.Lengths
                attTables <- indices attention.Tables
                attSpec <- spec
                let mutable work = 0L
                for t in 0 .. rows - 1 do
                    work <- work + int64 attLengths.[t]
                if work * int64 spec.NumHeads * int64 spec.HeadDim < parallelThreshold then
                    for job in 0 .. rows * spec.NumHeads - 1 do attentionHead job
                else workers.Run(attentionJob, rows * spec.NumHeads, threads)
            finally
                // Drop references to the caller's buffers and indices.
                attOutput <- Unchecked.defaultof<_>
                attQ <- Unchecked.defaultof<_>
                attPool <- Unchecked.defaultof<_>
                attOffsets <- Array.empty
                attLengths <- Array.empty
                attTables <- Array.empty
                release ()

        member _.CopyBlocks(pool, sources, destinations, count) =
            let p = kvPool pool
            if count < 0 || count > sources.Length || count > destinations.Length then
                raise (ArgumentOutOfRangeException(nameof count, count, "Fewer sources or destinations than copies"))
            for i in 0 .. count - 1 do
                if uint sources.[i] >= uint pool.Blocks || uint destinations.[i] >= uint pool.Blocks then
                    raise (ArgumentOutOfRangeException(nameof sources, $"Block copy %d{sources.[i]} -> %d{destinations.[i]} outside the pool"))
            for i in 0 .. count - 1 do
                let src = sources.[i]
                let dst = destinations.[i]
                Array.Copy(p.Data.[src], p.Data.[dst], p.Data.[src].Length)
                if pool.HasKeySummaries then Array.Copy(p.Summaries.[src], p.Summaries.[dst], p.Summaries.[src].Length)

        member _.ReadBlocks(pool, blocks, count, destination) =
            let p = kvPool pool
            let blockFloats = p.Data.[0].Length
            let summaryFloats = if pool.HasKeySummaries then p.Summaries.[0].Length else 0
            if count < 0 || count > blocks.Length then raise (ArgumentOutOfRangeException(nameof count, count, "More blocks than listed"))
            if int64 destination.Length < int64 count * int64 (blockFloats + summaryFloats) then
                invalidArg (nameof destination) "ReadBlocks: the destination is shorter than the blocks"
            for i in 0 .. count - 1 do
                if uint blocks.[i] >= uint pool.Blocks then raise (ArgumentOutOfRangeException(nameof blocks, blocks.[i], "Block outside the pool"))
            for i in 0 .. count - 1 do
                Array.Copy(p.Data.[blocks.[i]], 0, destination, i * blockFloats, blockFloats)
                if summaryFloats > 0 then
                    Array.Copy(p.Summaries.[blocks.[i]], 0, destination, count * blockFloats + i * summaryFloats, summaryFloats)

        member _.WriteBlocks(pool, blocks, count, source) =
            let p = kvPool pool
            let blockFloats = p.Data.[0].Length
            let summaryFloats = if pool.HasKeySummaries then p.Summaries.[0].Length else 0
            if count < 0 || count > blocks.Length then raise (ArgumentOutOfRangeException(nameof count, count, "More blocks than listed"))
            if int64 source.Length < int64 count * int64 (blockFloats + summaryFloats) then
                invalidArg (nameof source) "WriteBlocks: the source is shorter than the blocks"
            for i in 0 .. count - 1 do
                if uint blocks.[i] >= uint pool.Blocks then raise (ArgumentOutOfRangeException(nameof blocks, blocks.[i], "Block outside the pool"))
            for i in 0 .. count - 1 do
                Array.Copy(source, i * blockFloats, p.Data.[blocks.[i]], 0, blockFloats)
                if summaryFloats > 0 then
                    Array.Copy(source, count * blockFloats + i * summaryFloats, p.Summaries.[blocks.[i]], 0, summaryFloats)

        member _.GatherRows(output, x, rowIndices, count) =
            let o = buffer output
            let xb = buffer x
            let idx = indices rowIndices
            rowsOf output count "GatherRows"
            if output.Columns < x.Columns then invalidArg (nameof output) "GatherRows: output rows shorter than input rows"
            for i in 0 .. count - 1 do
                let r = idx.[i]
                if uint r >= uint x.Rows then raise (ArgumentOutOfRangeException(nameof rowIndices, r, "Row outside the input"))
                Array.Copy(xb.Data, r * x.Columns, o.Data, i * output.Columns, x.Columns)

        member _.ScatterRows(output, x, rowIndices, count) =
            let o = buffer output
            let xb = buffer x
            let idx = indices rowIndices
            rowsOf x count "ScatterRows"
            if output.Columns < x.Columns then invalidArg (nameof output) "ScatterRows: output rows shorter than input rows"
            for i in 0 .. count - 1 do
                let r = idx.[i]
                if uint r >= uint output.Rows then raise (ArgumentOutOfRangeException(nameof rowIndices, r, "Row outside the output"))
                Array.Copy(xb.Data, i * x.Columns, o.Data, r * output.Columns, x.Columns)

        member _.AddWeightedRows(target, x, weights, ranks, rows) =
            let tb = buffer target
            let xb = buffer x
            let wb = buffer weights
            rowsOf target rows "AddWeightedRows"
            rowsOf weights rows "AddWeightedRows"
            if ranks <= 0 || weights.Columns < ranks || x.Rows < rows * ranks || x.Columns < target.Columns then
                invalidArg (nameof ranks) "AddWeightedRows: shapes do not match"
            let width = target.Columns
            for t in 0 .. rows - 1 do
                let row = tb.Row t
                for r in 0 .. ranks - 1 do
                    vector.Axpy(wb.Data.[t * weights.Columns + r], ReadOnlySpan<float32>(xb.Data, (t * ranks + r) * x.Columns, width), row)

        member _.Synchronize() = ()
        member _.Dispose() = ()
