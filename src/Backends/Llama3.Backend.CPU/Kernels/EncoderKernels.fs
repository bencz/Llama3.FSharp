namespace Llama3.Backend.Cpu

open System
open Llama3.Core
open Llama3.Simd

/// The encoder kernels of a CpuBackend (block 05): LayerNorm and GELU row by row in chunks of
/// rows on the worker pool, and dense bidirectional attention (each head's keys transposed once,
/// then jobs of a head and a block of query rows: scores by one Gemm, a vector softmax per row,
/// the output by another Gemm). Every output is computed alone, so it does not depend on the
/// thread count. Not reentrant: the backend runs one operation at a time.
/// <paramref name="parallelThreshold"/>: the backend's, in multiply-adds; dense attention below it
/// runs on the calling thread, and it sizes the chunks of rows (LayerNorm and GELU always run on
/// the pool).
[<Sealed>]
type internal EncoderKernels(vector: VectorKernels, workers: CpuWorkerPool, threads: int, parallelThreshold: int64) =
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

    /// LayerNorm of each of the first <paramref name="rows"/> rows of <paramref name="x"/> into
    /// <paramref name="output"/> (the caller validated the arguments).
    member _.LayerNorm(output: CpuBuffer, x: CpuBuffer, rows: int, weight: HostTensor, bias: HostTensor, eps: float32) =
        try
            rowsOutput <- output
            rowsInput <- x
            rowsWeight <- weight
            rowsBias <- bias
            rowsEps <- eps
            rowsGelu <- false
            runRows rows (x :> IBuffer).Columns
        finally
            rowsOutput <- Unchecked.defaultof<_>
            rowsInput <- Unchecked.defaultof<_>
            rowsWeight <- Unchecked.defaultof<_>
            rowsBias <- Unchecked.defaultof<_>

    /// GELU of the first <paramref name="rows"/> rows of <paramref name="x"/>, in place.
    member _.Gelu(x: CpuBuffer, rows: int) =
        try
            rowsInput <- x
            rowsGelu <- true
            runRows rows (x :> IBuffer).Columns
        finally rowsInput <- Unchecked.defaultof<_>

    /// Bidirectional attention of <paramref name="heads"/> heads over the first
    /// <paramref name="rows"/> rows (the caller validated the arguments).
    member _.DenseAttention(output: CpuBuffer, q: CpuBuffer, k: CpuBuffer, v: CpuBuffer, rows: int, heads: int, headDim: int) =
        try
            denseOutput <- output
            denseQ <- q
            denseK <- k
            denseV <- v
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
