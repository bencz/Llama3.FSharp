namespace Llama3.Backend.Cpu

open System
open System.Collections.Generic
open System.Threading
open Llama3.Core
open Llama3.Simd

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
    /// The matrix products (guarded by claim, as every job state of the backend).
    let matMul = MatMul(kernels, workers, threads, parallelThreshold, options)
    /// The encoder kernels (guarded by claim too).
    let encoder = EncoderKernels(vector, workers, threads, parallelThreshold)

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

    /// Claims the shared job state (batch arrays, attention fields) for one operation; paired with
    /// <c>release</c> in a finally block at each call site, so no closure is allocated per call.
    let claim () =
        if Interlocked.Exchange(&busy, 1) = 1 then
            invalidOp "CpuBackend is not reentrant: two steps are using it concurrently"

    let release () = Volatile.Write(&busy, 0)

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
            let factors = spec.FreqFactors |> Option.map (fun f -> (CpuArgs.singles f).ToArray())
            let table =
                Array.init half (fun j ->
                    let freq = 1.0f / MathF.Pow(spec.Theta, float32 (2 * j) / float32 spec.HeadDim)
                    match factors with
                    | Some f -> freq / f.[j]
                    | None -> freq)
            ropeTables.Add(struct (spec.Theta, spec.HeadDim, (match spec.FreqFactors with Some f -> ValueSome f | None -> ValueNone), table))
            table

    member _.Threads = threads
    member _.Kernels = kernels
    member _.Options = options

    /// LayerNorm over each of the first <paramref name="rows"/> rows of <paramref name="x"/> into
    /// <paramref name="output"/>: (x - mean) / sqrt(variance + eps) * weight + bias, the mean and
    /// variance accumulated in double precision. Encoders (block 05).
    member _.LayerNorm(output: IBuffer, x: IBuffer, rows: int, weight: IWeight, bias: IWeight, eps: float32) =
        CpuArgs.checkRows x rows "LayerNorm"
        CpuArgs.checkRows output rows "LayerNorm"
        if output.Columns < x.Columns then invalidArg (nameof output) "LayerNorm: output rows shorter than input rows"
        let w = (CpuArgs.weight weight).Tensor
        let b = (CpuArgs.weight bias).Tensor
        if w.Type <> GgmlType.F32 || b.Type <> GgmlType.F32 || w.Rows * w.Columns < x.Columns || b.Rows * b.Columns < x.Columns then
            invalidArg (nameof weight) "LayerNorm: weight and bias are F32 vectors as long as the rows"
        if rows > 0 then
            claim ()
            try encoder.LayerNorm(CpuArgs.buffer output, CpuArgs.buffer x, rows, w, b, eps)
            finally release ()

    /// GELU of every value of the first <paramref name="rows"/> rows of <paramref name="x"/>, in
    /// place: x * Phi(x) (VectorKernels.Gelu), rows in chunks on the worker pool.
    member _.Gelu(x: IBuffer, rows: int) =
        CpuArgs.checkRows x rows "Gelu"
        if rows > 0 then
            claim ()
            try encoder.Gelu(CpuArgs.buffer x, rows)
            finally release ()

    /// Bidirectional attention over the first <paramref name="rows"/> rows: for each row and head,
    /// softmax(q k^T / sqrt headDim) over every row's key, then the mix of their values, into
    /// <paramref name="output"/>. Each head's keys are transposed once, then each job takes a head
    /// and a block of query rows: the scores by one product with the keys (VectorKernels.Gemm), a
    /// vector softmax per row, the output by one product with the values.
    member _.DenseAttention(output: IBuffer, q: IBuffer, k: IBuffer, v: IBuffer, rows: int, heads: int, headDim: int) =
        if heads <= 0 || headDim <= 0 then invalidArg (nameof heads) $"DenseAttention: %d{heads} heads of %d{headDim}"
        let check (b: IBuffer) (what: string) =
            CpuArgs.checkRows b rows "DenseAttention"
            if b.Columns < heads * headDim then invalidArg what $"DenseAttention: %s{what} rows are shorter than %d{heads} heads of %d{headDim}"
        check output "output"
        check q "q"
        check k "k"
        check v "v"
        claim ()
        try encoder.DenseAttention(CpuArgs.buffer output, CpuArgs.buffer q, CpuArgs.buffer k, CpuArgs.buffer v, rows, heads, headDim)
        finally release ()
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
            let d = CpuArgs.buffer destination
            CpuArgs.checkRows destination rows "Upload"
            let n = rows * destination.Columns
            if source.Length < n then invalidArg (nameof source) $"Upload of %d{rows} rows needs %d{n} values, got %d{source.Length}"
            Array.Copy(source, d.Data, n)

        member _.Download(source, destination, rows) =
            let s = CpuArgs.buffer source
            CpuArgs.checkRows source rows "Download"
            let n = rows * source.Columns
            if destination.Length < n then invalidArg (nameof destination) $"Download of %d{rows} rows needs %d{n} values, got %d{destination.Length}"
            Array.Copy(s.Data, destination, n)

        member _.UploadIndices(source, destination, count) =
            let d = CpuArgs.indices destination
            if count < 0 || count > d.Length || count > source.Length then
                raise (ArgumentOutOfRangeException(nameof count, count, $"Index upload of %d{count} into %d{d.Length}"))
            Array.Copy(source, d, count)

        member _.LoadWeight(t) = new CpuWeight(t) :> IWeight

        member _.SliceRows(weight, firstRow, rowCount) =
            let w = CpuArgs.weight weight
            if firstRow + rowCount > w.RowCount then
                invalidArg (nameof rowCount) $"Slice [%d{firstRow}, %d{firstRow + rowCount}) exceeds %d{w.RowCount} rows"
            new CpuWeight(w.Tensor, w.FirstRow + firstRow, rowCount) :> IWeight

        member _.CreateKvPool(blocks, blockSize, layers, kvHeads, headDim, keySummaries) =
            new CpuKvPool(blocks, blockSize, layers, kvHeads, headDim, keySummaries) :> IKvPool

        member _.RmsNorm(output, x, rows, weight, eps) =
            let xb = CpuArgs.buffer x
            let ob = CpuArgs.buffer output
            CpuArgs.checkRows x rows "RmsNorm"
            CpuArgs.checkRows output rows "RmsNorm"
            if output.Columns < x.Columns then invalidArg (nameof output) "RmsNorm: output rows shorter than input rows"
            let w = CpuArgs.singles weight
            for t in 0 .. rows - 1 do
                vector.RmsNorm((ob.Row t).Slice(0, x.Columns), Span<float32>.op_Implicit (xb.Row t), w, eps)

        member _.HeadRmsNorm(x, rows, weight, numHeads, headDim, eps) =
            let xb = CpuArgs.buffer x
            CpuArgs.checkRows x rows "HeadRmsNorm"
            if numHeads * headDim > x.Columns then invalidArg (nameof numHeads) "HeadRmsNorm: heads exceed the row"
            let w = CpuArgs.singles weight
            for t in 0 .. rows - 1 do
                let row = xb.Row t
                for h in 0 .. numHeads - 1 do
                    let span = row.Slice(h * headDim, headDim)
                    vector.RmsNorm(span, Span<float32>.op_Implicit span, w, eps)

        member _.MatMul(output, x, rows, weight) =
            claim ()
            try matMul.One(output, x, rows, weight)
            finally release ()

        member _.MatMulBatch(inputs, outputs, rows, weights) =
            let n = weights.Length
            if inputs.Length <> n || outputs.Length <> n || rows.Length < n then
                invalidArg (nameof weights) "inputs, outputs, rows and weights must describe the same products"
            claim ()
            try matMul.Batch(inputs, outputs, rows, weights)
            finally release ()

        member _.Add(target, other, rows) =
            CpuArgs.checkRows target rows "Add"
            CpuArgs.checkRows other rows "Add"
            if other.Columns <> target.Columns then invalidArg (nameof other) "Add: operand rows differ in width"
            let n = rows * target.Columns
            vector.Add(Span((CpuArgs.buffer target).Data, 0, n), ReadOnlySpan((CpuArgs.buffer other).Data, 0, n))

        member _.AddBias(target, rows, bias) =
            let tb = CpuArgs.buffer target
            CpuArgs.checkRows target rows "AddBias"
            let b = CpuArgs.singles bias
            if b.Length < target.Columns then invalidArg (nameof bias) $"Bias '%s{bias.Name}' is shorter than the rows"
            for t in 0 .. rows - 1 do
                vector.Add(tb.Row t, b.Slice(0, target.Columns))

        member _.SwiGlu(gate, up, rows) =
            CpuArgs.checkRows gate rows "SwiGlu"
            CpuArgs.checkRows up rows "SwiGlu"
            if up.Columns <> gate.Columns then invalidArg (nameof up) "SwiGlu: gate and up rows differ in width"
            let n = rows * gate.Columns
            vector.SwiGlu(Span((CpuArgs.buffer gate).Data, 0, n), ReadOnlySpan((CpuArgs.buffer up).Data, 0, n))

        member _.Rope(q, k, rows, positions, spec) =
            let qb = CpuArgs.buffer q
            let kb = CpuArgs.buffer k
            let pos = CpuArgs.indices positions
            CpuArgs.checkRows q rows "Rope"
            CpuArgs.checkRows k rows "Rope"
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
            let p = CpuArgs.kvPool pool
            let kd = CpuArgs.buffer k
            let vd = CpuArgs.buffer v
            let s = CpuArgs.indices slots
            CpuArgs.checkRows k rows "WriteKv"
            CpuArgs.checkRows v rows "WriteKv"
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
            let p = CpuArgs.kvPool pool
            if not pool.HasKeySummaries then invalidOp "This KV pool keeps no key summaries"
            if uint layer >= uint pool.Layers then raise (ArgumentOutOfRangeException(nameof layer, layer, "Layer outside the pool"))
            let s = CpuArgs.indices slots
            let r = CpuArgs.indices summaryRows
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
            let p = CpuArgs.kvPool pool
            CpuArgs.checkRows q rows "Attention"
            CpuArgs.checkRows output rows "Attention"
            if q.Columns < spec.NumHeads * spec.HeadDim || output.Columns < spec.NumHeads * spec.HeadDim then
                invalidArg (nameof q) "Attention: q/output rows too short"
            if spec.NumKvHeads <> pool.KvHeads || spec.HeadDim <> pool.HeadDim then invalidArg (nameof spec) "Attention: spec does not match the pool"
            if spec.NumHeads % spec.NumKvHeads <> 0 then invalidArg (nameof spec) "Attention: query heads must be a multiple of KV heads"
            if uint layer >= uint pool.Layers then raise (ArgumentOutOfRangeException(nameof layer, layer, "Layer outside the pool"))
            claim ()
            try
                attOutput <- CpuArgs.buffer output
                attQ <- CpuArgs.buffer q
                attPool <- p
                attLayer <- layer
                attOffsets <- CpuArgs.indices attention.TableOffsets
                attLengths <- CpuArgs.indices attention.Lengths
                attTables <- CpuArgs.indices attention.Tables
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
            let p = CpuArgs.kvPool pool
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
            let p = CpuArgs.kvPool pool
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
            let p = CpuArgs.kvPool pool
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
            let o = CpuArgs.buffer output
            let xb = CpuArgs.buffer x
            let idx = CpuArgs.indices rowIndices
            CpuArgs.checkRows output count "GatherRows"
            if output.Columns < x.Columns then invalidArg (nameof output) "GatherRows: output rows shorter than input rows"
            for i in 0 .. count - 1 do
                let r = idx.[i]
                if uint r >= uint x.Rows then raise (ArgumentOutOfRangeException(nameof rowIndices, r, "Row outside the input"))
                Array.Copy(xb.Data, r * x.Columns, o.Data, i * output.Columns, x.Columns)

        member _.ScatterRows(output, x, rowIndices, count) =
            let o = CpuArgs.buffer output
            let xb = CpuArgs.buffer x
            let idx = CpuArgs.indices rowIndices
            CpuArgs.checkRows x count "ScatterRows"
            if output.Columns < x.Columns then invalidArg (nameof output) "ScatterRows: output rows shorter than input rows"
            for i in 0 .. count - 1 do
                let r = idx.[i]
                if uint r >= uint output.Rows then raise (ArgumentOutOfRangeException(nameof rowIndices, r, "Row outside the output"))
                Array.Copy(xb.Data, i * x.Columns, o.Data, r * output.Columns, x.Columns)

        member _.AddWeightedRows(target, x, weights, ranks, rows) =
            let tb = CpuArgs.buffer target
            let xb = CpuArgs.buffer x
            let wb = CpuArgs.buffer weights
            CpuArgs.checkRows target rows "AddWeightedRows"
            CpuArgs.checkRows weights rows "AddWeightedRows"
            if ranks <= 0 || weights.Columns < ranks || x.Rows < rows * ranks || x.Columns < target.Columns then
                invalidArg (nameof ranks) "AddWeightedRows: shapes do not match"
            let width = target.Columns
            for t in 0 .. rows - 1 do
                let row = tb.Row t
                for r in 0 .. ranks - 1 do
                    vector.Axpy(wb.Data.[t * weights.Columns + r], ReadOnlySpan<float32>(xb.Data, (t * ranks + r) * x.Columns, width), row)

        member _.Synchronize() = ()
        member _.Dispose() = ()
