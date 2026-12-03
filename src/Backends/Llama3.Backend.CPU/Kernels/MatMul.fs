namespace Llama3.Backend.Cpu

open System
open System.Collections.Generic
open Llama3.Core
open Llama3.Simd

/// A unit of matmul work: weight rows [Start, End) of product Matrix, for activation rows
/// [First, Last).
[<Struct>]
type internal RowChunk = { Matrix: int; Start: int; End: int; First: int; Last: int }

/// The matrix products of a CpuBackend: tiled for the caches, Q8_0 in panels, K-quants in
/// multi-row dots, the exact path decoding each weight row once per tile, the activations of the
/// integer paths quantized once per row (on the pool for large jobs), and all products of a batch
/// split into balanced chunks on the worker pool. Every output is the value a single row computes.
/// Not reentrant: the backend runs one operation at a time. <paramref name="parallelThreshold"/>:
/// the backend's, in multiply-adds; a job below it runs on the calling thread.
[<Sealed>]
type internal MatMul(kernels: IWeightKernels, workers: CpuWorkerPool, threads: int, parallelThreshold: int64, options: CpuOptions) =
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
    /// The quantized rows of a job by what they quantize (input, rows, columns): products that
    /// consume the same columns of the same rows share them, found in O(1) each.
    let quantGroups =
        Dictionary<struct (obj * int * int), int>(
            { new IEqualityComparer<struct (obj * int * int)> with
                member _.Equals(struct (a, ra, ca), struct (b, rb, cb)) = obj.ReferenceEquals(a, b) && ra = rb && ca = cb
                member _.GetHashCode(struct (a, r, c)) = HashCode.Combine(Runtime.CompilerServices.RuntimeHelpers.GetHashCode a, r, c) })
    /// Chunks of the parallel quantization (each a contiguous range of rows).
    let mutable quantChunks = 1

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
            let product = quantProduct.[slot]
            let x = batchInputs.[product]
            // Only the columns the weight consumes: the row's other columns (stale data of a wider
            // earlier use of the buffer) never move the outlier threshold.
            let cols = batchWeights.[product].Tensor.Columns
            quantRows.[slot].Quantize(ReadOnlySpan<float32>(x.Data, quantRow.[slot] * (x :> IBuffer).Columns, cols), options.Outliers)

    /// Chunk i of quantChunks quantizes its share of the job's rows.
    let quantizeJob =
        { new IChunkJob with
            member _.Execute i =
                quantizeRows (int (int64 quantCount * int64 i / int64 quantChunks)) (int (int64 quantCount * int64 (i + 1) / int64 quantChunks)) }

    /// Products over batchInputs/Outputs/Weights/Rows[0..n-1]. Every distinct input (by reference,
    /// row count and the columns its weight consumes) of an integer kernel is quantized exactly once
    /// per row, from those columns only, then all weight rows of all products are scheduled as one
    /// balanced job.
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
                OperationChecks.bufferRows x rows "inputs"
                OperationChecks.bufferRows o rows "outputs"
                totalWork <- totalWork + int64 w.RowCount * int64 cols * int64 rows
        let mutable used = 0
        let mutable quantElements = 0L
        quantGroups.Clear()
        for i in 0 .. n - 1 do
            batchQuant.[i] <- -1
            let rows = batchRows.[i]
            let x = batchInputs.[i]
            if rows > 0 && options.QuantizedActivations && CpuKernels.usesQuantizedActivations batchWeights.[i].Tensor.Type then
                let width = batchWeights.[i].Tensor.Columns
                if width % 32 <> 0 then
                    invalidOp $"Activations of length %d{width} cannot feed the integer kernels (multiple of 32 required)"
                let key = struct (box x, rows, width)
                let mutable shared = 0
                if quantGroups.TryGetValue(key, &shared) then batchQuant.[i] <- shared
                else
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
                    quantGroups.[key] <- used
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
        quantGroups.Clear()

    /// output = x * weight^T over the first <paramref name="rows"/> rows.
    member _.One(output: IBuffer, x: IBuffer, rows: int, weight: IWeight) =
        ensureBatchCapacity 1
        batchInputs.[0] <- CpuArgs.buffer x
        batchOutputs.[0] <- CpuArgs.buffer output
        batchWeights.[0] <- CpuArgs.weight weight
        batchRows.[0] <- rows
        matMulBatch 1

    /// Every product i: outputs[i] = inputs[i] * weights[i]^T over its first rows[i] rows, as one
    /// job.
    member _.Batch(inputs: IBuffer[], outputs: IBuffer[], rows: int[], weights: IWeight[]) =
        let n = weights.Length
        ensureBatchCapacity n
        for i in 0 .. n - 1 do
            batchRows.[i] <- rows.[i]
            if rows.[i] > 0 then
                batchInputs.[i] <- CpuArgs.buffer inputs.[i]
                batchOutputs.[i] <- CpuArgs.buffer outputs.[i]
                batchWeights.[i] <- CpuArgs.weight weights.[i]
        matMulBatch n
