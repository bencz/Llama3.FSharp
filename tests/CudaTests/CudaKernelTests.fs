module Llama3.Tests.CudaKernelTests

open System
open Xunit
open Llama3.Core
open Llama3.Backend.Cpu
open Llama3.Backend.Cuda
open ILGPU.Runtime
open Llama3.Tests.TestSupport
open Llama3.Runtime

/// One CUDA backend for the whole test class (kernel JIT is expensive), and backends with int8
/// activations under the outlier policies the tests use, created on first use.
type GpuFixture() =
    let platform = CudaPlatform.TryCreate() |> Result.toOption
    let backend = platform |> Option.map (fun p -> p.CreateBackend 0 :> IComputeBackend)
    let int8 = Collections.Generic.Dictionary<Llama3.Simd.OutlierPolicy, CudaBackend>()
    member _.Backend = backend
    member _.Platform = platform
    /// A shared backend computing with int8 activations under <paramref name="policy"/>.
    member _.Int8(policy: Llama3.Simd.OutlierPolicy) =
        match int8.TryGetValue policy with
        | true, b -> b
        | _ ->
            let b = platform.Value.CreateBackend(0, ValueSome policy)
            int8.[policy] <- b
            b
    interface IDisposable with
        member _.Dispose() =
            for b in int8.Values do (b :> IDisposable).Dispose()
            backend |> Option.iter (fun b -> b.Dispose())
            platform |> Option.iter (fun p -> (p :> IDisposable).Dispose())

let private requireGpu (f: GpuFixture) =
    match f.Backend with
    | Some b -> b
    | None ->
        skipUnavailable "No CUDA device available"
        Unchecked.defaultof<_>

let private cpu = new CpuBackend({ CpuOptions.Default with Threads = 1; QuantizedActivations = false }) :> IComputeBackend

/// GPU memory this process holds, as the driver reports it per process (nvidia-smi, MiB): unlike
/// free memory, other processes using the GPU do not move it. None when the tool or this process's
/// row is missing (a container, a partitioned GPU).
let private processGpuBytes () : int64 option =
    try
        let info = Diagnostics.ProcessStartInfo("nvidia-smi", "--query-compute-apps=pid,used_memory --format=csv,noheader,nounits", RedirectStandardOutput = true)
        use tool = Diagnostics.Process.Start info
        let text = tool.StandardOutput.ReadToEnd()
        tool.WaitForExit()
        text.Split('\n')
        |> Array.tryPick (fun line ->
            match line.Split(',') with
            | [| pid; mib |] when pid.Trim() = string Environment.ProcessId -> Some(int64 (mib.Trim()) <<< 20)
            | _ -> None)
    with :? ComponentModel.Win32Exception | :? InvalidOperationException | :? FormatException -> None

/// What the device's driver took for this process since <paramref name="before"/> is what the
/// backend counted, beyond it only the new context and kernel images the reserve keeps room for
/// (one MiB more: the tool reports whole MiB).
let private assertDriverAgrees (before: int64 option) (gpu: CudaBackend) =
    match before, processGpuBytes () with
    | Some b, Some a ->
        let reserve = MemoryManager.gpuReserveBytes gpu.Device.TotalMemory None
        Assert.True(a - b <= gpu.AllocatedBytes + reserve + (1L <<< 20), $"the process took %d{a - b} bytes, %d{gpu.AllocatedBytes} counted")
    | _ -> ()

/// The fixture's int8 backend under <paramref name="policy"/>; skipped on a device without dp4a.
let private requireInt8 (f: GpuFixture) (policy: Llama3.Simd.OutlierPolicy) =
    requireGpu f |> ignore
    let b = f.Int8 policy
    if b.Int8Activations.IsNone then skipUnavailable "The CUDA device has no dp4a (sm_61)"
    b :> IComputeBackend

/// A one-thread CPU backend computing with int8 activations under <paramref name="policy"/>.
let private cpuInt8Of (policy: Llama3.Simd.OutlierPolicy) =
    new CpuBackend({ CpuOptions.Default with Threads = 1; QuantizedActivations = true; Outliers = policy })

/// A rows x columns buffer holding <paramref name="data"/> (row-major).
let private upload (b: IComputeBackend) (rows: int) (data: float32[]) =
    let buf = b.Allocate(rows, data.Length / rows)
    b.Upload(data, buf, rows)
    buf

let private download (b: IComputeBackend) (buf: IBuffer) =
    let result = Array.zeroCreate<float32> (buf.Rows * buf.Columns)
    b.Download(buf, result, buf.Rows)
    result

let private uploadIndices (b: IComputeBackend) (data: int[]) =
    let buf = b.AllocateIndices data.Length
    b.UploadIndices(data, buf, data.Length)
    buf

type CudaKernelTests(fixture: GpuFixture) =

    static member MatVecCases: TheoryData<GgmlType, int, int> =
        let data = TheoryData<GgmlType, int, int>()
        let groupTypes = Enum.GetValues<GgmlType>() |> Array.filter (fun t -> (GgmlTypes.groupFormat t).IsSome) |> List.ofArray
        for t in [ GgmlType.F32; GgmlType.F16; GgmlType.BF16; GgmlType.Q8_0; GgmlType.Q4_K; GgmlType.Q6_K ] @ groupTypes do
            // Row counts that are not multiples of the 8 rows per group exercise the tail; 16384
            // columns exceed the shared-memory staging of x (global-memory kernels).
            for rows, cols in [ (37, 768); (130, 2560); (8, 256); (9, 16384) ] do
                data.Add(t, rows, cols)
        // Q8_0 rows of 9 blocks: an odd count, the last chunk of 64 weights without its high block.
        data.Add(GgmlType.Q8_0, 21, 288)
        data.Add(GgmlType.F16, 5, 290)
        data.Add(GgmlType.BF16, 5, 290)
        // Rows of 7 blocks of the 32-element formats: fewer than the 8 blocks of 32 lanes, and not
        // a multiple of 256.
        for t in [ GgmlType.IQ4_NL; GgmlType.Q4_1; GgmlType.Q5_1 ] do data.Add(t, 11, 224)
        data

    /// The GPU refuses every invalid call of the shared contract with the exception the CPU raises,
    /// and accepts every call at the limits.
    [<Fact>]
    member _.``the GPU refuses invalid calls and accepts those at the limits as the CPU does`` () =
        let gpu = requireGpu fixture
        use onCpu = Llama3.Tests.BackendContracts.contractOn cpu
        use onGpu = Llama3.Tests.BackendContracts.contractOn gpu
        for (name, cpuCall, expected), (_, gpuCall, _) in Array.zip onCpu.Invalid onGpu.Invalid do
            for backend, call in [ "CPU", cpuCall; "GPU", gpuCall ] do
                let struct (ok, e) = Llama3.Tests.BackendContracts.refusedByContract call expected
                Assert.True(ok, $"%s{backend}, %s{name}: %A{e}, expected %s{expected.Name} from the contract")
        for (name, cpuCall), (_, gpuCall) in Array.zip onCpu.Valid onGpu.Valid do
            for backend, call in [ "CPU", cpuCall; "GPU", gpuCall ] do
                let e = Record.Exception(fun () -> call (); gpu.Synchronize())
                Assert.True(isNull e, $"%s{backend}, %s{name}: %A{e}")

    /// Three activation rows: each output row must equal the single-row product of its input row.
    [<Theory; MemberData(nameof CudaKernelTests.MatVecCases)>]
    member _.``matmul over several rows matches the float64 reference`` (dtype: GgmlType, rows: int, cols: int) =
        let gpu = requireGpu fixture
        let rng = Random(rows * 31 + cols + int dtype)
        let w = randomTensor rng dtype rows cols
        let xs = Array.init 3 (fun _ -> randomVector rng cols)
        use weight = gpu.LoadWeight w
        use xb = upload gpu 3 (Array.concat xs)
        use out = gpu.Allocate(3, rows)
        gpu.MatMul(out, xb, 3, weight)
        let actual = download gpu out
        for t in 0 .. 2 do
            let expected = referenceMatVec w xs.[t]
            let err = relativeError actual.[t * rows .. (t + 1) * rows - 1] expected
            Assert.True(err < 2e-5f, $"%A{dtype} %d{rows}x%d{cols} row %d{t}: relative error %g{err}")

    /// A row range of a group-format weight (an MoE expert's slice) is a view at whole device
    /// units: its product equals those rows of the full product's reference.
    [<Fact>]
    member _.``row slices of group-format weights match the float64 reference`` () =
        let gpu = requireGpu fixture
        let rng = Random 61
        for t in Enum.GetValues<GgmlType>() |> Array.filter (fun t -> (GgmlTypes.groupFormat t).IsSome) do
            let cols = if GgmlTypes.blockSize t = 32 then 224 else 512
            let w = randomTensor rng t 40 cols
            let x = randomVector rng cols
            use weight = gpu.LoadWeight w
            use slice = gpu.SliceRows(weight, 13, 9)
            use xb = upload gpu 1 x
            use out = gpu.Allocate(1, 9)
            gpu.MatMul(out, xb, 1, slice)
            let expected = (referenceMatVec w x).[13 .. 21]
            let err = relativeError (download gpu out) expected
            Assert.True(err < 2e-5f, $"%A{t}: relative error %g{err}")

    /// A streamed layer past one span (2.4 GB of F32 FFN) is staged and copied whole: products of
    /// its gate (1.2 GB, staged in two chunks of rows) and of its down projection, which lies
    /// across byte 2^31 of the staging memory, match the float64 reference (the up projection is
    /// one row: only staging is under test). Slow tier: 2.4 GB pinned on the host and on the GPU.
    [<Fact>]
    member _.``a streamed layer past one span is staged whole`` () =
        if Environment.GetEnvironmentVariable "LLAMA3_SLOW_TESTS" <> "1" then Assert.Skip "Set LLAMA3_SLOW_TESTS=1 to run"
        let gpu = requireGpu fixture
        let dim, hidden = 384, 786432
        let values (n: int) (seed: int) =
            Array.init n (fun i -> float32 (((uint32 i * 2654435761u + uint32 seed) >>> 22) % 1000u) / 1000.0f - 0.5f)
        let tensor (name: string) (rows: int) (cols: int) (seed: int) =
            HostTensor.OfSingles(name, [| int64 cols; int64 rows |], ReadOnlySpan(values (rows * cols) seed))
        let vector (name: string) = HostTensor.OfSingles(name, [| int64 dim |], ReadOnlySpan(Array.create dim 1.0f))
        let layer =
            { Attention =
                { Norm = vector "attn_norm"; Wq = tensor "q" dim dim 1; Wk = tensor "k" dim dim 2; Wv = tensor "v" dim dim 3
                  Wo = tensor "o" dim dim 4; Bq = None; Bk = None; Bv = None; QNorm = None; KNorm = None }
              Ffn =
                { Norm = vector "ffn_norm"
                  Block = Dense { Gate = tensor "gate" hidden dim 5; Up = tensor "up" 1 dim 6; Down = tensor "down" dim hidden 7 } } }
        let streaming = gpu :?> IWeightStreaming
        let needed = streaming.StagingBytes [| layer |]
        Assert.True(needed > int64 Int32.MaxValue, $"%d{needed} bytes")
        match gpu.MemoryInfo with
        | Some m when m.Free < needed + (256L <<< 20) -> skipUnavailable $"%d{m.Free} bytes free on the GPU, %d{needed} needed"
        | _ -> ()
        use source = streaming.CreateStreamedSource [| (0, layer) |]
        source.AcquireAttention 0 |> ignore
        match (source.AcquireFfn 0).Block with
        | DenseBlock (gate, _, down) ->
            for w, host in [ gate, layer.Ffn.Block |> function Dense d -> d.Gate | _ -> failwith "dense"
                             down, layer.Ffn.Block |> function Dense d -> d.Down | _ -> failwith "dense" ] do
                let x = values host.Columns 11
                use xb = upload gpu 1 x
                use out = gpu.Allocate(1, host.Rows)
                gpu.MatMul(out, xb, 1, w)
                let err = relativeError (download gpu out) (referenceMatVec host x)
                Assert.True(err < 1e-4f, $"%s{host.Name}: relative error %g{err}")
        | MoeBlock _ -> Assert.Fail "a dense layer"

    /// Every Inkling 2 operation on the GPU against the CPU's, over the same inputs: the
    /// elementwise ones, the clips (with and without a channel scale), row copies and clears, the
    /// short convolution (dynamic taps, a sequence resuming from its history, a checkpoint) with the
    /// histories it leaves, the depth mixture over stacked states (none and three, a stride past
    /// the rows) and the relative attention (with and without a window, positions across blocks).
    [<Fact>]
    member _.``Inkling operations on the GPU match the CPU's`` () =
        let gpu = requireGpu fixture
        let rng = Random 23
        use cpuBackend = new CpuBackend({ CpuOptions.Default with Threads = 1; QuantizedActivations = false })
        use cpuOps = new InklingOperations(cpuBackend) :> IInklingOperations
        use gpuOps = new CudaInklingOperations(gpu :?> CudaBackend) :> IInklingOperations
        let backends = [| cpuBackend :> IComputeBackend, cpuOps; gpu, gpuOps |]
        let close (what: string) (tolerance: float32) (results: float32[][]) =
            let err = relativeError results.[1] results.[0]
            Assert.True(err < tolerance, $"%s{what}: relative error %g{err}")
        let rows, dim = 5, 96
        let data (n: int) = randomVector rng n
        // Elementwise operations, the clips and row copies.
        let x0, g0, m0 = data (rows * dim), data (rows * dim), data (rows * dim)
        let factors = data rows
        let gateUp = data (rows * 2 * 48)
        let scale = data (4 * 24)
        let stackInit = data (3 * rows * dim)
        let results =
            backends |> Array.map (fun (b, ops) ->
                use x = upload b rows x0
                use g = upload b rows g0
                use m = upload b rows m0
                use f = upload b rows factors
                use o = b.Allocate(rows, dim)
                use w = b.LoadWeight(HostTensor.OfSingles("scale", [| 24L; 4L |], ReadOnlySpan scale))
                use gu = upload b rows gateUp
                use situ = b.Allocate(rows, 48)
                use joined = b.Allocate(rows, 2 * dim)
                // Every row of the stack holds a known value first: only some are copied or cleared.
                use stack = upload b (3 * rows) stackInit
                ops.PlainNorm(o, x, rows, 1e-6f)
                let norm = download b o
                ops.ScaleRows(x, rows, 80, f)
                ops.SigmoidGate(x, g, rows, dim)
                ops.ClipHeads(x, rows, 4, 24, ValueSome w, 0.7f)
                ops.ClipHeads(g, rows, 2, 40, ValueNone, 1.3f)
                ops.Situ(situ, gu, rows, 48, 4.0f, 25.0f)
                ops.Tanh(m, rows, dim)
                ops.Concatenate(joined, x, g, rows)
                ops.Steer(x, m, g, o, rows)
                ops.CopyRows(x, 1, stack, 7, 3)
                ops.ClearRows(stack, 2)
                Array.concat [ norm; download b x; download b g; download b situ; download b m; download b joined; download b stack ])
        close "elementwise operations" 1e-5f results
        // The short convolution: 12 channels in 3 heads of dynamic taps, 3 taps, two sequences.
        let channels, taps, heads = 12, 3, 3
        let lags = taps - 1
        let positions = [| 0; 1; 2; 5; 6 |]
        let first = [| 0; 0; 0; 3; 3 |]
        let slots = [| 0; 0; 0; 1; 1 |]
        let input = data (rows * channels)
        let dynamic = data (rows * heads * taps)
        let w = data (channels * taps)
        let resumed = data (lags * channels)
        let results =
            backends |> Array.map (fun (b, ops) ->
                use states = ops.CreateStates(5, 2 * lags * channels)
                // Slot 1's history (at offset lags * channels of each slot): the convolution of
                // its last inputs as a sequence ending at position 4.
                do
                    use history = upload b lags resumed
                    use carrier = b.Allocate(lags, channels)
                    use sIdx = uploadIndices b [| 1; 1 |]
                    use pIdx = uploadIndices b [| 3; 4 |]
                    use fIdx = uploadIndices b [| 0; 0 |]
                    use none = uploadIndices b [| 0 |]
                    use wb = b.LoadWeight(HostTensor.OfSingles("w", [| int64 taps; int64 channels |], ReadOnlySpan w))
                    ops.ShortConvolution(carrier, history, lags, channels, wb, ValueNone, 1, states, sIdx, lags * channels, channels, pIdx, fIdx, none, none, 0)
                use x = upload b rows input
                use wb = b.LoadWeight(HostTensor.OfSingles("w", [| int64 taps; int64 channels |], ReadOnlySpan w))
                use d = upload b rows dynamic
                use out = b.Allocate(rows, channels)
                use sIdx = uploadIndices b slots
                use pIdx = uploadIndices b positions
                use fIdx = uploadIndices b first
                // Checkpoints from the step's rows (row 1), across the old history (row 3, position
                // 5 reaches position 4) and before position 0 (row 0).
                use cRows = uploadIndices b [| 1; 3; 0 |]
                use cSlots = uploadIndices b [| 2; 3; 4 |]
                ops.ShortConvolution(out, x, rows, channels, wb, ValueSome d, heads, states, sIdx, lags * channels, channels, pIdx, fIdx, cRows, cSlots, 3)
                let histories =
                    match states with
                    | :? CpuConvolutionStates as c -> Array.concat [ for i in 0 .. 4 -> c.Slot i ]
                    | :? CudaConvolutionStates as c -> c.View.GetAsArray()
                    | other -> failwith (other.GetType().Name)
                Array.append (download b out) histories)
        close "short convolution and its histories" 1e-5f results
        // The depth mixture: two queries over 0 and 3 stacked states, 8 rows apart.
        let queries = data (2 * dim)
        let stacked = data (3 * 8 * dim)
        let results =
            backends |> Array.map (fun (b, ops) ->
                use q = b.LoadWeight(HostTensor.OfSingles("queries", [| int64 dim; 2L |], ReadOnlySpan queries))
                use states = upload b 24 stacked
                use current = upload b rows x0
                use o1 = b.Allocate(rows, dim)
                use o2 = b.Allocate(rows, dim)
                [| for count in [ 0; 3 ] do
                       ops.MixDepth([| o1; o2 |], states, 8, count, current, q, rows)
                       yield! download b o1
                       yield! download b o2 |])
        close "depth mixture" 1e-5f results
        // The relative attention: blocks of 4, relative queries of 6 against a bias of 5 distances;
        // rows at positions 47 (A: two tiles of the online softmax) and 7 (B); query heads per KV
        // head that leave a group short (2, 3, 1), fill it (4) or take two (5), over heads of each
        // kernel variant, at and past their bounds. Heads whose query, relative query and sink
        // turn to NaN leave the others' bits.
        for kvHeads, headDim, attHeads in [ 2, 32, 4; 2, 96, 6; 3, 64, 3; 1, 160, 5; 2, 128, 8; 1, 129, 4; 1, 256, 2 ] do
            let relative, extent, blockSize = 6, 5, 4
            let tableA, tableB = [| 3; 0; 5; 1; 6; 7; 8; 9; 10; 11; 12; 13 |], [| 2; 4 |]
            let keys, values = data (48 * kvHeads * headDim), data (48 * kvHeads * headDim)
            let q, r, sink, bias = data (2 * attHeads * headDim), data (2 * attHeads * relative), data (2 * attHeads), data (extent * relative)
            let results =
                backends |> Array.map (fun (b, ops) ->
                    use pool = b.CreateKvPool(14, blockSize, 1, kvHeads, headDim, false)
                    for table, count in [ tableA, 48; tableB, 8 ] do
                        use kb = upload b count keys.[0 .. count * kvHeads * headDim - 1]
                        use vb = upload b count values.[0 .. count * kvHeads * headDim - 1]
                        use slot = uploadIndices b (Array.init count (fun p -> table.[p / blockSize] * blockSize + p % blockSize))
                        b.WriteKv(pool, 0, kb, vb, count, slot)
                    use biasWeight = b.LoadWeight(HostTensor.OfSingles("bias", [| int64 relative; int64 extent |], ReadOnlySpan bias))
                    use qb = upload b 2 q
                    use rb = upload b 2 r
                    use sb = upload b 2 sink
                    use out = b.Allocate(2, attHeads * headDim)
                    use offsets = uploadIndices b [| 0; tableA.Length |]
                    use lengths = uploadIndices b [| 48; 8 |]
                    use tables = uploadIndices b (Array.append tableA tableB)
                    use pIdx = uploadIndices b [| 47; 7 |]
                    let rowsOf = { TableOffsets = offsets; Lengths = lengths; Tables = tables }
                    let outputs =
                        [| for window in [ 0; 6; 40 ] do
                               ops.RelativeAttention(out, qb, rb, sb, 2, pool, 0, rowsOf, pIdx, attHeads, biasWeight, window)
                               yield! download b out |]
                    let keptHead (width: int) (i: int) = (i % (attHeads * width)) / width % 3 = 0
                    let poison (width: int) (x: float32[]) = x |> Array.mapi (fun i v -> if keptHead width i then v else nanf)
                    use qp = upload b 2 (poison headDim q)
                    use rp = upload b 2 (poison relative r)
                    use sp = upload b 2 (poison 1 sink)
                    ops.RelativeAttention(out, qp, rp, sp, 2, pool, 0, rowsOf, pIdx, attHeads, biasWeight, 0)
                    let keptOf (x: float32[]) = x |> Array.mapi (fun i v -> if keptHead headDim i then v else 0.0f)
                    TestSupport.assertSameBits "relative attention beside poisoned heads" (keptOf outputs.[0 .. 2 * attHeads * headDim - 1]) (keptOf (download b out))
                    outputs)
            close $"relative attention (%d{attHeads} heads over %d{kvHeads} of %d{headDim})" 1e-5f results

    [<Fact>]
    member _.``row-wise norms, swiglu, add and bias match the CPU backend`` () =
        let gpu = requireGpu fixture
        let rng = Random 7
        let rows = 3
        let n = 1024
        let x = randomVector rng (rows * n)
        let w = HostTensor.OfSingles("w", [| int64 n |], ReadOnlySpan(randomVector rng n))
        let hw = HostTensor.OfSingles("hw", [| 128L |], ReadOnlySpan(randomVector rng 128))
        let run (b: IComputeBackend) =
            use xb = upload b rows x
            use o = b.Allocate(rows, n)
            use ww = b.LoadWeight w
            use hww = b.LoadWeight hw
            b.RmsNorm(o, xb, rows, ww, 1e-6f)
            let norm = download b o
            b.HeadRmsNorm(xb, rows, hww, 8, 128, 1e-6f)
            let heads = download b xb
            use up = upload b rows (Array.rev x)
            b.SwiGlu(xb, up, rows)
            let glu = download b xb
            b.Add(xb, o, rows)
            let added = download b xb
            b.AddBias(xb, rows, ww)
            let biased = download b xb
            norm, heads, glu, added, biased
        let (n1, h1, g1, a1, b1) = run cpu
        let (n2, h2, g2, a2, b2) = run gpu
        for name, c, g in [ "rmsnorm", n1, n2; "headnorm", h1, h2; "swiglu", g1, g2; "add", a1, a2; "bias", b1, b2 ] do
            Assert.True(relativeError g c < 1e-5f, $"%s{name}: %g{relativeError g c}")

    /// Q8_0, Q4_K and Q6_K products with int8 activations on the GPU: close to the CPU's integer path (the same
    /// quantizer and outlier rule) and to the exact float path, a row alone gives the bits it gives
    /// in a batch (every place of a pass of QuantizedKernels.RowsPerPass rows, and a short last
    /// pass), and dominant outliers (an attention sink) handled by the rule bring the result closer
    /// to the exact one than quantizing them in their blocks. Rows of 14336 columns are longer than
    /// four rows' staging in shared memory, so their passes take fewer rows.
    [<Theory>]
    [<InlineData(GgmlType.Q8_0, 288); InlineData(GgmlType.Q8_0, 4096); InlineData(GgmlType.Q8_0, 14336)>]
    [<InlineData(GgmlType.Q4_K, 256); InlineData(GgmlType.Q4_K, 4096); InlineData(GgmlType.Q4_K, 14336)>]
    [<InlineData(GgmlType.Q6_K, 256); InlineData(GgmlType.Q6_K, 4096); InlineData(GgmlType.Q6_K, 14336)>]
    member _.``int8 activation products match the CPU's integer path`` (dtype: GgmlType, cols: int) =
        let gpu = requireInt8 fixture Llama3.Simd.OutlierPolicy.Default
        let rng = Random(cols)
        // Odd: the warps' last lane group repeats the last row. The narrow rows take more weight
        // rows than one sweep of the largest grid covers (its groups of eight warps, each warp
        // 32 / lanesPerRow rows), so the grid-stride loop turns; the wide ones a fixed count (the
        // loop is the same code in every kernel).
        let sweep =
            (fixture.Int8 Llama3.Simd.OutlierPolicy.Default).StrideGroups * MatVecKernels.MatVecRowsPerGroup
            * (32 / QuantizedKernels.lanesPerRow cols)
        let rows, outRows = 11, (if cols < 14336 then sweep + 3 else 301)
        let x = randomVector rng (rows * cols)
        // Dominant elements in every row but row 4, so each place of a pass sees outliers.
        let sink t = t % 5 <> 4
        for t in 0 .. rows - 1 do
            if sink t then
                x.[t * cols + 5] <- 400.0f
                x.[t * cols + cols / 2 + 7] <- -250.0f
        let w = randomTensor rng dtype outRows cols
        let product (b: IComputeBackend) (n: int) (input: float32[]) =
            use xb = upload b n input
            use wb = b.LoadWeight w
            use o = b.Allocate(n, outRows)
            b.MatMul(o, xb, n, wb)
            download b o
        use cpuInt8 = cpuInt8Of Llama3.Simd.OutlierPolicy.Default
        let exact = product cpu rows x
        let cpuQuantized = product cpuInt8 rows x
        do
            let gpuQuantized = product gpu rows x
            Assert.True(relativeError gpuQuantized cpuQuantized < 1e-5f, $"against the CPU's integer path: %g{relativeError gpuQuantized cpuQuantized}")
            Assert.True(relativeError gpuQuantized exact < 2e-2f, $"against the exact path: %g{relativeError gpuQuantized exact}")
            // A row alone gives the bits it gives in the batch, and so does a batch of six (passes
            // of four and two; the eleven are four, four and three).
            for t in 0 .. rows - 1 do
                let alone = product gpu 1 x.[t * cols .. (t + 1) * cols - 1]
                TestSupport.assertSameBits $"row %d{t}" gpuQuantized.[t * outRows .. (t + 1) * outRows - 1] alone
            TestSupport.assertSameBits "six rows" gpuQuantized.[.. 6 * outRows - 1] (product gpu 6 x.[.. 6 * cols - 1])
            // A short pass writes only its own rows: rows past the product keep their contents.
            do
                use xb = upload gpu 1 x.[0 .. cols - 1]
                use wb = gpu.LoadWeight w
                use o = upload gpu 4 (Array.create (4 * outRows) 7.0f)
                gpu.MatMul(o, xb, 1, wb)
                let after = download gpu o
                Assert.True(after.[outRows ..] |> Array.forall (fun v -> v = 7.0f), "a short pass wrote past its rows")
            // The same input buffer written again between two products is quantized again.
            use xb = upload gpu rows x
            use wb = gpu.LoadWeight w
            use o = gpu.Allocate(rows, outRows)
            gpu.MatMul(o, xb, rows, wb)
            let x2 = randomVector rng (rows * cols)
            gpu.Upload(x2, xb, rows)
            gpu.MatMul(o, xb, rows, wb)
            Assert.True(relativeError (download gpu o) (product cpuInt8 rows x2) < 1e-5f, "a written input was not quantized again by MatMul")
            let x3 = randomVector rng (rows * cols)
            gpu.Upload(x3, xb, rows)
            gpu.MatMulBatch([| xb |], [| o |], [| rows |], [| wb |])
            Assert.True(relativeError (download gpu o) (product cpuInt8 rows x3) < 1e-5f, "a written input was not quantized again by MatMulBatch")
            // The sink rows: the outlier rule beats quantizing the sink in its block.
            let noRule = product (requireInt8 fixture Llama3.Simd.OutlierPolicy.Off) rows x
            let sinkRows (v: float32[]) = [| for t in 0 .. rows - 1 do if sink t then yield! v.[t * outRows .. (t + 1) * outRows - 1] |]
            Assert.True(relativeError (sinkRows gpuQuantized) (sinkRows exact) < relativeError (sinkRows noRule) (sinkRows exact))

    /// The lanes that share a weight row in the chunk products: of 32, 16 and 8, the one leaving the
    /// fewest lanes idle over a row's chunks of 64 weights, the larger on a tie (4 chunks: 8; 16:
    /// 16; 40: 8; 64: 32; 152: 8; 9 blocks: 5 chunks, 8), and a function of the width alone.
    [<Fact>]
    member _.``lanes per weight row leave the fewest lanes idle`` () =
        for cols, lanes in [ (256, 8); (288, 8); (1024, 16); (2560, 8); (4096, 32); (9728, 8); (14336, 32) ] do
            Assert.Equal(lanes, QuantizedKernels.lanesPerRow cols)
        for blocks in 1 .. 600 do
            let cols = 32 * blocks
            let chunks = (blocks + 1) / 2
            let idle l = (chunks + l - 1) / l * l - chunks
            let chosen = QuantizedKernels.lanesPerRow cols
            Assert.Contains(chosen, [ 8; 16; 32 ])
            for l in [ 8; 16; 32 ] do
                Assert.True(idle chosen < idle l || (idle chosen = idle l && chosen >= l), $"%d{cols} columns: %d{chosen} lanes against %d{l}")

    /// Float products of Q8_0, Q4_K and Q6_K weights (the exact path: chunks of 64 weights against
    /// float rows) at widths that stage four rows per pass (288 columns, an odd block count for
    /// Q8_0), two (4096), one (9984) and none (the narrowest width beyond the device's shared memory,
    /// read from global memory): within 1e-5 of the CPU's float path, each of seven rows alone equal
    /// bit for bit to the same row in the batch, and no output row past the product written.
    [<Theory>]
    [<InlineData(GgmlType.Q8_0); InlineData(GgmlType.Q4_K); InlineData(GgmlType.Q6_K)>]
    member _.``float products give a row's bits alone or batched`` (dtype: GgmlType) =
        let gpu = requireGpu fixture
        let shared = (fixture.Int8 Llama3.Simd.OutlierPolicy.Default).SharedColumns
        let beyond = Seq.initInfinite (fun k -> 256 * (k + 1)) |> Seq.find (fun c -> QuantizedKernels.floatStagedWords c > shared)
        let widths = [ (if dtype = GgmlType.Q8_0 then 288 else 256); 4096; 9984; beyond ]
        let rng = Random 29
        for cols in widths do
            let rows, outRows = 7, 45
            let x = randomVector rng (rows * cols)
            let w = randomTensor rng dtype outRows cols
            let product (b: IComputeBackend) (n: int) (input: float32[]) =
                use xb = upload b n input
                use wb = b.LoadWeight w
                use o = b.Allocate(n, outRows)
                b.MatMul(o, xb, n, wb)
                download b o
            let got = product gpu rows x
            let expected = product cpu rows x
            Assert.True(relativeError got expected < 1e-5f, $"%A{dtype} %d{cols} columns: %g{relativeError got expected}")
            for t in 0 .. rows - 1 do
                let alone = product gpu 1 x.[t * cols .. (t + 1) * cols - 1]
                TestSupport.assertSameBits $"%A{dtype} %d{cols} columns, row %d{t} alone" got.[t * outRows .. (t + 1) * outRows - 1] alone
            use xb = upload gpu 2 x.[.. 2 * cols - 1]
            use wb = gpu.LoadWeight w
            use o = upload gpu 4 (Array.create (4 * outRows) 7.0f)
            gpu.MatMul(o, xb, 2, wb)
            Assert.True((download gpu o).[2 * outRows ..] |> Array.forall (fun v -> v = 7.0f), $"%A{dtype} %d{cols} columns: rows past the product were written")

    /// Row slices of Q8_0, Q4_K and Q6_K weights (MoE experts are slices of a stacked tensor) with int8
    /// activations: an odd first row and count give, bit for bit, the same rows of the whole
    /// weight's product, within 1e-5 of the CPU's integer path.
    [<Theory; InlineData(GgmlType.Q8_0); InlineData(GgmlType.Q4_K); InlineData(GgmlType.Q6_K)>]
    member _.``int8 products of weight slices match the whole weight's rows`` (dtype: GgmlType) =
        let gpu = requireInt8 fixture Llama3.Simd.OutlierPolicy.Default
        let rng = Random 63
        let cols, rows = 512, 3
        let w = randomTensor rng dtype 40 cols
        let x = randomVector rng (rows * cols)
        x.[17] <- 80.0f
        use weight = gpu.LoadWeight w
        use slice = gpu.SliceRows(weight, 13, 9)
        use xb = upload gpu rows x
        use whole = gpu.Allocate(rows, 40)
        use part = gpu.Allocate(rows, 9)
        gpu.MatMul(whole, xb, rows, weight)
        gpu.MatMul(part, xb, rows, slice)
        let all = download gpu whole
        let got = download gpu part
        let expected = [| for t in 0 .. rows - 1 do yield! all.[t * 40 + 13 .. t * 40 + 21] |]
        TestSupport.assertSameBits "slice rows" expected got
        use cpuInt8 = cpuInt8Of Llama3.Simd.OutlierPolicy.Default
        use cx = upload cpuInt8 rows x
        use cw = (cpuInt8 :> IComputeBackend).LoadWeight w
        use cs = (cpuInt8 :> IComputeBackend).SliceRows(cw, 13, 9)
        use co = (cpuInt8 :> IComputeBackend).Allocate(rows, 9)
        (cpuInt8 :> IComputeBackend).MatMul(co, cx, rows, cs)
        Assert.True(relativeError got (download cpuInt8 co) < 1e-5f)

    /// The policy is fixed at construction and needs dp4a: compute capability 6.1 and later only.
    [<Fact>]
    member _.``int8 activations need dp4a`` () =
        Assert.False(CudaBackend.HasDp4a(5, 2))
        Assert.False(CudaBackend.HasDp4a(6, 0))
        Assert.True(CudaBackend.HasDp4a(6, 1))
        Assert.True(CudaBackend.HasDp4a(7, 0))
        Assert.True(CudaBackend.HasDp4a(9, 0))
        Assert.True(CudaBackend.HasDp4a(12, 0))
        requireGpu fixture |> ignore
        let exact = fixture.Backend.Value :?> CudaBackend
        Assert.True(exact.Int8Activations.IsNone)
        Assert.False(exact.UsesInt8 GgmlType.Q8_0)
        let int8 = fixture.Int8 Llama3.Simd.OutlierPolicy.Default
        Assert.Equal(fixture.Platform.Value.Devices.[0].Dp4a, int8.Int8Activations.IsSome)
        if int8.Int8Activations.IsSome then
            Assert.True(int8.UsesInt8 GgmlType.Q8_0)
            Assert.True(int8.UsesInt8 GgmlType.Q4_K)
            Assert.True(int8.UsesInt8 GgmlType.Q6_K)
            for t in [ GgmlType.F32; GgmlType.F16; GgmlType.BF16; GgmlType.Q2_K; GgmlType.Q5_K; GgmlType.IQ4_NL ] do
                Assert.False(int8.UsesInt8 t)

    /// A row so wide that a pass's outlier lists exceed the device's shared memory per group is
    /// refused with its name, before anything is launched.
    [<Fact>]
    member _.``int8 products refuse rows whose outlier lists do not fit`` () =
        requireInt8 fixture Llama3.Simd.OutlierPolicy.Default |> ignore
        let own = fixture.Int8 Llama3.Simd.OutlierPolicy.Default
        let gpu = own :> IComputeBackend
        let cols = (own.SharedColumns / QuantizedKernels.RowsPerPass + 1) * 32
        Assert.True(QuantizedKernels.listWords cols > own.SharedColumns)
        let rng = Random 3
        use wb = gpu.LoadWeight(randomTensor rng GgmlType.Q8_0 2 cols)
        use xb = upload gpu 1 (randomVector rng cols)
        use o = gpu.Allocate(1, 2)
        let e = Assert.Throws<ArgumentException>(fun () -> gpu.MatMul(o, xb, 1, wb))
        Assert.Contains("outlier lists", e.Message)

    /// One MatMulBatch mixing products as a layer does: three Q8_0 weights and an F16 one over one
    /// input, and (after the larger input) a Q8_0 then a Q4_K one over it again, the Q4_K product
    /// taking the rows the Q8_0 one quantized (sharing across formats), a Q8_0 weight reading only the first half of that input's columns
    /// (its own quantization: the column count is part of what is shared), an output wider than
    /// its weight's rows (columns past them untouched), and a later product over a larger input
    /// that grows the quantized buffer within the batch (on a backend of its own, at its first
    /// size), then the first input again. Every product equals the same product alone, bit for
    /// bit, and the CPU's integer path within 1e-5.
    [<Fact>]
    member _.``int8 activation batches share, grow and keep their strides`` () =
        requireInt8 fixture Llama3.Simd.OutlierPolicy.Default |> ignore
        use own = fixture.Platform.Value.CreateBackend(0, ValueSome Llama3.Simd.OutlierPolicy.Default)
        let gpu = own :> IComputeBackend
        use cpuInt8 = cpuInt8Of Llama3.Simd.OutlierPolicy.Default
        let rng = Random 77
        let cols, rows, wideRows, wideCols = 1024, 5, 11, 3072
        let x = randomVector rng (rows * cols)
        for t in 0 .. rows - 1 do x.[t * cols + 9] <- 300.0f
        let wide = randomVector rng (wideRows * wideCols)
        let weights =
            [| randomTensor rng GgmlType.Q8_0 256 cols; randomTensor rng GgmlType.Q8_0 128 cols
               randomTensor rng GgmlType.F16 96 cols; randomTensor rng GgmlType.Q8_0 128 cols
               randomTensor rng GgmlType.Q8_0 160 (cols / 2); randomTensor rng GgmlType.Q8_0 200 wideCols
               randomTensor rng GgmlType.Q8_0 64 cols; randomTensor rng GgmlType.Q4_K 97 cols |]
        use xb = upload gpu rows x
        use wb = upload gpu wideRows wide
        let inputs = [| xb; xb; xb; xb; xb; wb; xb; xb |]
        let counts = [| rows; rows; rows; rows; rows; wideRows; rows; rows |]
        // Product 0 writes into rows of 256 + 37 columns, prefilled.
        let widths = weights |> Array.mapi (fun i w -> if i = 0 then w.Rows + 37 else w.Rows)
        let loaded = weights |> Array.map gpu.LoadWeight
        let outputs = Array.init weights.Length (fun i -> upload gpu counts.[i] (Array.create (counts.[i] * widths.[i]) 3.0f))
        try
            gpu.MatMulBatch(Array.map (fun b -> b :> IBuffer) inputs, outputs, counts, loaded)
            for i in 0 .. weights.Length - 1 do
                let got = download gpu outputs.[i]
                let n = weights.[i].Rows
                let w = widths.[i]
                let rowsOf (v: float32[]) = [| for t in 0 .. counts.[i] - 1 do yield! v.[t * w .. t * w + n - 1] |]
                Assert.True([| for t in 0 .. counts.[i] - 1 do yield! got.[t * w + n .. t * w + w - 1] |] |> Array.forall (fun v -> v = 3.0f),
                            $"product %d{i} wrote past its weight's rows")
                // Alone, through MatMul on a fresh input buffer.
                let source = if i = 5 then wide else x
                let width = if i = 5 then wideCols else cols
                use alone = upload gpu counts.[i] source
                use out = gpu.Allocate(counts.[i], n)
                gpu.MatMul(out, alone, counts.[i], loaded.[i])
                TestSupport.assertSameBits $"product %d{i}" (download gpu out) (rowsOf got)
                use cx = upload cpuInt8 counts.[i] source
                use cw = (cpuInt8 :> IComputeBackend).LoadWeight weights.[i]
                use co = (cpuInt8 :> IComputeBackend).Allocate(counts.[i], n)
                (cpuInt8 :> IComputeBackend).MatMul(co, cx, counts.[i], cw)
                let expected = download cpuInt8 co
                Assert.True(relativeError (rowsOf got) expected < 1e-5f, $"product %d{i} (%d{width} columns): %g{relativeError (rowsOf got) expected}")
        finally
            for o in outputs do o.Dispose()
            for l in loaded do l.Dispose()

    /// Rows built against the quantizer: four outliers in one lane's word and in two blocks (the
    /// multi-bit correction), a block made only of outliers (nothing left to scale), an outlier in
    /// every block (outlier lists longer than one ballot), NaN, infinity, zeros and subnormals, under
    /// a policy that lets a whole block leave; at 14336 columns the batch's passes take fewer rows
    /// than four, and every row alone gives the batch's bits. NaN and infinity make
    /// their rows NaN on both devices and a zero row gives zeros; in a subnormal row the sum of
    /// squares underflows, the threshold is zero and every element leaves as an outlier, so both
    /// devices give the float product; every other row follows the CPU's integer path within 1e-5.
    [<Theory>]
    [<InlineData(GgmlType.Q8_0, 2048); InlineData(GgmlType.Q8_0, 14336); InlineData(GgmlType.Q4_K, 2048); InlineData(GgmlType.Q4_K, 14336)>]
    [<InlineData(GgmlType.Q6_K, 2048); InlineData(GgmlType.Q6_K, 14336)>]
    member _.``int8 activations handle dense outliers and special values as the CPU does`` (dtype: GgmlType, cols: int) =
        let policy = { Llama3.Simd.OutlierPolicy.Default with Ratio = 2.0f }
        let gpu = requireInt8 fixture policy
        use cpuInt8 = cpuInt8Of policy
        let rng = Random 91
        let outRows = 200
        let rows = 8
        let x = randomVector rng (rows * cols)
        // Row 0: elements 0-3 (one lane's word) and 40-43 dominate.
        for e in [ 0; 1; 2; 3; 40; 41; 42; 43 ] do x.[e] <- (if e % 2 = 0 then 500.0f else -470.0f) + float32 e
        // Row 1: block 2 made only of large values, above twice the row's root mean square.
        for e in 64 .. 95 do x.[cols + e] <- (if e % 3 = 0 then -90.0f else 85.0f)
        x.[2 * cols + 17] <- Single.NaN
        x.[3 * cols + 300] <- Single.PositiveInfinity
        for e in 0 .. cols - 1 do x.[4 * cols + e] <- 0.0f
        for e in 0 .. cols - 1 do x.[5 * cols + e] <- float32 (rng.NextDouble() - 0.5) * 1e-39f
        // Row 7: one dominant element in every block.
        for b in 0 .. cols / 32 - 1 do x.[7 * cols + b * 32 + (b * 7) % 32] <- (if b % 2 = 0 then 120.0f else -110.0f)
        let w = randomTensor rng dtype outRows cols
        let product (b: IComputeBackend) =
            use xb = upload b rows x
            use wb = b.LoadWeight w
            use o = b.Allocate(rows, outRows)
            b.MatMul(o, xb, rows, wb)
            download b o
        let got = product gpu
        let expected = product cpuInt8
        for t in 0 .. rows - 1 do
            use one = upload gpu 1 x.[t * cols .. (t + 1) * cols - 1]
            use wb = gpu.LoadWeight w
            use o = gpu.Allocate(1, outRows)
            gpu.MatMul(o, one, 1, wb)
            TestSupport.assertSameBits $"row %d{t} alone" got.[t * outRows .. (t + 1) * outRows - 1] (download gpu o)
        let row (v: float32[]) t = v.[t * outRows .. (t + 1) * outRows - 1]
        for t in [ 0; 1; 5; 6; 7 ] do
            Assert.True(relativeError (row got t) (row expected t) < 1e-5f, $"row %d{t}: %g{relativeError (row got t) (row expected t)}")
        for t in [ 2; 3 ] do
            Assert.True(row expected t |> Array.forall Single.IsNaN, $"cpu row %d{t}")
            Assert.True(row got t |> Array.forall Single.IsNaN, $"gpu row %d{t}")
        Assert.True(row got 4 |> Array.forall (fun v -> v = 0.0f), "gpu zero row")
        Assert.True(row expected 4 |> Array.forall (fun v -> v = 0.0f), "cpu zero row")
        let exact = product cpu
        Assert.True(relativeError (row got 5) (row exact 5) < 1e-5f, $"subnormal row against the float product: %g{relativeError (row got 5) (row exact 5)}")

    /// A row too long for even one row's staging and outlier lists in the device's shared memory
    /// (the narrowest such width the device allows, a multiple of 256) takes the single-row kernel
    /// that reads it from global memory: the products follow the CPU's integer path, and each row
    /// alone gives the bits it gives in a batch (the four-row global kernel), whose rows hold
    /// outliers in several elements of one block, in more blocks than one sweep of the lanes
    /// takes, in one block only, and none (an odd count of weight rows: the last lane group repeats
    /// the last row); the single row writes no output row past its own.
    [<Theory>]
    [<InlineData(GgmlType.Q8_0); InlineData(GgmlType.Q4_K); InlineData(GgmlType.Q6_K)>]
    member _.``a row beyond shared memory takes the global single-row kernel`` (dtype: GgmlType) =
        let gpu = requireInt8 fixture Llama3.Simd.OutlierPolicy.Default
        let shared = (fixture.Int8 Llama3.Simd.OutlierPolicy.Default).SharedColumns
        let staged c = QuantizedKernels.stagedWords c + QuantizedKernels.listWords c
        let cols = Seq.initInfinite (fun k -> 256 * (k + 1)) |> Seq.find (fun c -> staged c > shared)
        Assert.True(QuantizedKernels.listWords cols <= shared, $"%d{cols} columns: the lists alone exceed shared memory")
        let rng = Random 17
        let rows, outRows = 5, 37
        let x = randomVector rng (rows * cols)
        for e in 0 .. 3 do x.[e] <- 300.0f + float32 e
        for b in 0 .. 39 do x.[cols + b * 61 * 32 % cols + b % 32] <- (if b % 2 = 0 then 150.0f else -140.0f)
        x.[2 * cols + cols / 2 + 9] <- 220.0f
        let w = randomTensor rng dtype outRows cols
        let product (b: IComputeBackend) (n: int) (input: float32[]) =
            use xb = upload b n input
            use wb = b.LoadWeight w
            use o = b.Allocate(n, outRows)
            b.MatMul(o, xb, n, wb)
            download b o
        use cpuInt8 = cpuInt8Of Llama3.Simd.OutlierPolicy.Default
        let got = product gpu rows x
        let expected = product cpuInt8 rows x
        Assert.True(relativeError got expected < 1e-5f, $"%d{cols} columns: %g{relativeError got expected}")
        for t in 0 .. rows - 1 do
            let alone = product gpu 1 x.[t * cols .. (t + 1) * cols - 1]
            TestSupport.assertSameBits $"row %d{t} alone" got.[t * outRows .. (t + 1) * outRows - 1] alone
        // The single row writes only its own output row.
        use xb = upload gpu 1 x.[0 .. cols - 1]
        use wb = gpu.LoadWeight w
        use o = upload gpu 3 (Array.create (3 * outRows) 7.0f)
        gpu.MatMul(o, xb, 1, wb)
        Assert.True((download gpu o).[outRows ..] |> Array.forall (fun v -> v = 7.0f), "a single row wrote past its output row")

    /// The driver's allocation granularity of the device: a power of two of at least a page, the
    /// same through the platform, the layer and MemoryInfo, and what measuring it finds.
    [<Fact>]
    member _.``the allocation granularity comes from the driver`` () =
        requireGpu fixture |> ignore
        for d in fixture.Platform.Value.Devices do
            Assert.True(d.AllocationGranularity >= 4096L, $"%s{d.Name}: %d{d.AllocationGranularity}")
            Assert.Equal(0L, d.AllocationGranularity &&& (d.AllocationGranularity - 1L))
            if not d.GranularityMeasured then Assert.Equal(Ok d.AllocationGranularity, CudaDriver.allocationGranularity d.Ordinal)
        Assert.Equal(fixture.Platform.Value.Devices.[0].AllocationGranularity, fixture.Backend.Value.MemoryInfo.Value.AllocationGranularity)
        // The measurement a device whose driver cannot report it gets finds what this driver reports.
        let d0 = fixture.Platform.Value.Devices.[0]
        if not d0.GranularityMeasured then
            Assert.Equal(d0.AllocationGranularity, fixture.Platform.Value.MeasureGranularity 0)

    /// The accounting of a plan over several backends: the coarsest of their allocation
    /// granularities, int8 rows when one of them multiplies with int8 activations.
    [<Fact>]
    member _.``a plan's accounting takes the coarsest granularity of its devices`` () =
        let exact = requireGpu fixture
        let gpuGranularity = exact.MemoryInfo.Value.AllocationGranularity
        let hostGranularity = (cpu.MemoryInfo |> Option.map (fun m -> m.AllocationGranularity) |> Option.defaultValue 1L)
        let both = MemoryManager.accountingOf [ cpu; exact ]
        Assert.Equal(max gpuGranularity hostGranularity, both.Granularity)
        Assert.False both.Int8Rows
        Assert.Equal(1L, (MemoryManager.accountingOf []).Granularity)
        let int8 = fixture.Int8 Llama3.Simd.OutlierPolicy.Default
        Assert.Equal(int8.Int8Activations.IsSome, (MemoryManager.accountingOf [ exact; int8 ]).Int8Rows)

    /// The tables a GPU uploads for a model's formats: the IQ grids when any tensor is in a group
    /// format, an Inkling 2 model's own layers and globals included (its Layers are empty), none
    /// otherwise.
    [<Fact>]
    member _.``format tables are counted for every model's tensors`` () =
        let grids = 4L * int64 GroupKernels.GridWords
        let inkling (dtype: GgmlType) = SyntheticInkling.model { Seed = 7; Looped = false; DType = dtype }
        Assert.Equal(grids, GpuLayout.tableBytes (inkling GgmlType.IQ4_NL))
        // Only its layers in a group format (the classifier Q8_0): still counted.
        Assert.Equal(grids, GpuLayout.tableBytes { inkling GgmlType.IQ4_NL with Output = (inkling GgmlType.Q8_0).Output })
        Assert.Equal(0L, GpuLayout.tableBytes (inkling GgmlType.Q8_0))
        Assert.Equal(grids, GpuLayout.tableBytes (ReferenceModel.synthetic 4 GgmlType.IQ4_NL false))
        Assert.Equal(0L, GpuLayout.tableBytes (ReferenceModel.synthetic 4 GgmlType.Q4_K false))

    /// A group of buffers and indices (AllocateMany) on either backend: every buffer its own rows,
    /// written and read back without touching its neighbours (odd sizes: the packing's alignment
    /// between them), the group released whole.
    [<Fact>]
    member _.``grouped buffers are independent on every backend`` () =
        let gpu = requireGpu fixture
        let shapes = [| struct (3, 5); struct (1, 1); struct (7, 33); struct (2, 64) |]
        let lengths = [| 1; 9; 70 |]
        for b in [ cpu; gpu ] do
            let struct (buffers, indices, owner) = b.AllocateMany(shapes, lengths)
            try
                let data = buffers |> Array.mapi (fun i x -> Array.init (x.Rows * x.Columns) (fun j -> float32 (1000 * i + j)))
                for i in 0 .. buffers.Length - 1 do b.Upload(data.[i], buffers.[i], buffers.[i].Rows)
                for i in 0 .. indices.Length - 1 do b.UploadIndices(Array.init lengths.[i] (fun j -> 100 * i + j), indices.[i], lengths.[i])
                for i in 0 .. buffers.Length - 1 do
                    Assert.Equal(shapes.[i], struct (buffers.[i].Rows, buffers.[i].Columns))
                    Assert.Equal<float32[]>(data.[i], download b buffers.[i])
                Assert.Equal<int[]>(lengths, indices |> Array.map (fun i -> i.Length))
            finally
                for x in buffers do x.Dispose()
                for i in indices do i.Dispose()
                owner.Dispose()

    /// Tensors loaded together share one allocation (WeightPacking.layout: each at a multiple of
    /// the alignment) and give, format by format, the products of the same tensors loaded alone,
    /// bit for bit; the owner releases the allocation, the views own nothing.
    [<Fact>]
    member _.``packed weights give the products of weights loaded alone`` () =
        let gpu = requireGpu fixture
        let rng = Random 17
        let cols = 512
        let tensors =
            [| randomTensor rng GgmlType.Q8_0 33 cols; randomTensor rng GgmlType.F32 7 cols; randomTensor rng GgmlType.Q4_K 65 cols
               randomTensor rng GgmlType.Q6_K 3 cols; randomTensor rng GgmlType.F16 9 cols; randomTensor rng GgmlType.IQ4_NL 5 cols |]
        let struct (offsets, total) = WeightPacking.layout (tensors |> Array.map GpuLayout.deviceBytes)
        Assert.True(offsets |> Array.forall (fun o -> o % WeightPacking.Alignment = 0L))
        Assert.True(total >= Array.sum (tensors |> Array.map GpuLayout.deviceBytes))
        let x = randomVector rng (2 * cols)
        use xb = upload gpu 2 x
        let struct (packed, owner) = gpu.LoadWeights tensors
        try
            for i in 0 .. tensors.Length - 1 do
                use alone = gpu.LoadWeight tensors.[i]
                use a = gpu.Allocate(2, tensors.[i].Rows)
                use b = gpu.Allocate(2, tensors.[i].Rows)
                gpu.MatMul(a, xb, 2, alone)
                gpu.MatMul(b, xb, 2, packed.[i])
                TestSupport.assertSameBits $"tensor %d{i} (%A{tensors.[i].Type})" (download gpu a) (download gpu b)
        finally
            for w in packed do w.Dispose()
            owner.Dispose()

    /// Every device allocation of an engine on the GPU, each rounded up to the device's
    /// granularity, fits the plan's budget, which the KV pool grows to fill: with 23 or 24 layers
    /// of tensors far below the granularity, one allocation per tensor would exceed it (an odd
    /// layer count leaves the pool's allocation a size the granularity rounds up).
    [<Theory; InlineData(23); InlineData(24)>]
    member _.``an engine's GPU allocations fit the plan's budget`` (layers: int) =
        requireGpu fixture |> ignore
        TestFiles.inTempDirectory "llama3-allocation" (fun dir ->
            let spec = { ReferenceModel.SyntheticSpec.Create(5, GgmlType.Q8_0, false) with Layers = layers }
            let host = ReferenceModel.syntheticWith spec
            let path = GgufWriter.writeModel dir "layers" host 1
            let options =
                { Llama3.ModelOptions.Default with
                    ExecutionMode = Llama3.GpuOnly; UseCpuFallback = false; ContextLength = Some 64; GpuMemoryLimitMB = Some 192 }
            let before = processGpuBytes ()
            use model = Llama3.Llama3.load options path
            model.Logits [| 1; 2; 3 |] |> ignore
            let gpu = model.Engine.Execution.Backends |> List.pick (function :? CudaBackend as c -> Some c | _ -> None)
            let budget = model.Plan.GpuBudgets.[0]
            Assert.True(model.Plan.PoolTokens > 64, $"the pool did not grow: %d{model.Plan.PoolTokens} tokens")
            Assert.True(gpu.AllocatedBytes <= budget, $"%d{gpu.AllocatedBytes} bytes allocated, %d{budget} budgeted")
            // The plan's own count: its GPU bytes (one context of keys and values included) and the
            // blocks the pool grew by. The allocations stay within it, and below it by no more
            // than the two granularities it keeps for the pool's allocations (rounded or not).
            let granularity = fixture.Platform.Value.Devices.[0].AllocationGranularity
            let kvPerToken = int64 layers * 2L * int64 host.Config.KvDim * 4L
            let planned = model.Plan.GpuBytes.[0] + int64 (model.Plan.PoolTokens - 64) * kvPerToken
            Assert.True(gpu.AllocatedBytes <= planned, $"%d{gpu.AllocatedBytes} bytes allocated, %d{planned} counted by the plan")
            Assert.True(gpu.AllocatedBytes >= planned - 2L * granularity, $"%d{gpu.AllocatedBytes} bytes allocated, %d{planned} counted by the plan")
            assertDriverAgrees before gpu)

    /// Inkling 2 on the GPU (both synthetic models, the whole model on it): every allocation, rounded to the granularity, stays within the plan's count of the
    /// GPU's bytes and below it by no more than the two granularities kept for the KV pool; the
    /// driver takes for the process no more than that count and the reserve (assertDriverAgrees).
    [<Theory; InlineData(false); InlineData(true)>]
    member _.``Inkling's GPU allocations match the plan's count`` (looped: bool) =
        requireGpu fixture |> ignore
        TestFiles.inTempDirectory "llama3-inkling-allocation" (fun dir ->
            let path = SyntheticInkling.write dir "inkling" { Seed = 2026; Looped = looped; DType = GgmlType.Q8_0 }
            let before = processGpuBytes ()
            let options = { Llama3.ModelOptions.Default with ExecutionMode = Llama3.GpuOnly; UseCpuFallback = false; ContextLength = Some 64 }
            use model = Llama3.Llama3.load options path
            model.Logits [| 1; 2; 3 |] |> ignore
            let gpu = model.Engine.Execution.Backends |> List.pick (function :? CudaBackend as c -> Some c | _ -> None)
            let planned = model.Plan.GpuBytes.[0]
            let granularity = gpu.Device.AllocationGranularity
            Assert.True(gpu.AllocatedBytes <= planned, $"%d{gpu.AllocatedBytes} bytes allocated, %d{planned} counted by the plan")
            Assert.True(gpu.AllocatedBytes >= planned - 2L * granularity, $"%d{gpu.AllocatedBytes} bytes allocated, %d{planned} counted by the plan")
            assertDriverAgrees before gpu)

    /// Uploads copy the host data before they return and queue the device copy without waiting:
    /// one host array rewritten after every upload leaves each queued copy its own values, kernels
    /// queued between them read the values uploaded before them, and more data than the upload ring
    /// holds (it then waits once and starts again) or one upload larger than it (it grows) arrive
    /// whole.
    [<Fact>]
    member _.``uploads never read the host array after they return`` () =
        requireGpu fixture |> ignore
        // A backend of its own: its upload ring has its first size (the shared one grew in other
        // tests, and would never wrap here).
        use platform = match CudaPlatform.TryCreate() with Ok p -> p | Error e -> failwith e
        use own = platform.CreateBackend 0
        // Kept at its first megabyte: the uploads below wrap it instead of growing it.
        own.UploadRing.MaxBytes <- 1L <<< 20
        let gpu = own :> IComputeBackend
        let width = 1000
        let count = 600 // 600 x 4 KB: more than the ring's first megabyte
        let host = Array.zeroCreate<float32> width
        let targets = Array.init count (fun _ -> gpu.Allocate(1, width))
        let sums = Array.init count (fun _ -> gpu.Allocate(1, width))
        // Work queued ahead keeps the copies waiting behind it while the host fills the ring past
        // its end: a region used again before its copy ran would deliver the later values.
        use busy = gpu.Allocate(1, 8 <<< 20)
        try
            let clock = Diagnostics.Stopwatch.StartNew()
            for _ in 1 .. 300 do gpu.Add(busy, busy, 1)
            let mutable firstUpload = TimeSpan.Zero
            for i in 0 .. count - 1 do
                for j in 0 .. width - 1 do host.[j] <- float32 (i * width + j)
                gpu.Upload(host, targets.[i], 1)
                if i = 0 then firstUpload <- clock.Elapsed
                // sums[i] = target[i] + target[i]: queued after the upload, before the next one.
                gpu.Upload(host, sums.[i], 1)
                gpu.Add(sums.[i], targets.[i], 1)
            gpu.Synchronize()
            // The first upload did not wait for the kernels queued ahead of it.
            Assert.True(firstUpload.TotalMilliseconds * 4.0 < clock.Elapsed.TotalMilliseconds,
                        $"first upload returned at %.1f{firstUpload.TotalMilliseconds} ms of %.1f{clock.Elapsed.TotalMilliseconds} ms")
            for i in 0 .. count - 1 do
                let expected = Array.init width (fun j -> float32 (i * width + j))
                Assert.Equal<float32[]>(expected, download gpu targets.[i])
                Assert.Equal<float32[]>(expected |> Array.map (fun v -> v + v), download gpu sums.[i])
            // One upload larger than the ring, which then grows to hold it.
            own.UploadRing.MaxBytes <- 256L <<< 20
            let big = Array.init (3 <<< 20) float32
            use target = gpu.Allocate(1, big.Length)
            gpu.Upload(big, target, 1)
            Array.fill big 0 big.Length 0.0f
            Assert.Equal<float32[]>(Array.init (3 <<< 20) float32, download gpu target)
            // Larger than the ring ever grows: copied directly.
            let huge = Array.init ((256 <<< 20) / 4 + 16) float32
            use hugeTarget = gpu.Allocate(1, huge.Length)
            gpu.Upload(huge, hugeTarget, 1)
            Array.fill huge 0 huge.Length 0.0f
            let back = download gpu hugeTarget
            Assert.True(back |> Array.mapi (fun i v -> v = float32 i) |> Array.forall id)
            // Indices too.
            let ids = Array.init 5000 id
            use idsBuffer = gpu.AllocateIndices 5000
            gpu.UploadIndices(ids, idsBuffer, 5000)
            Array.fill ids 0 ids.Length -1
            use gathered = gpu.Allocate(5000, 1)
            use source = gpu.Allocate(5000, 1)
            gpu.Upload(Array.init 5000 float32, source, 5000)
            gpu.GatherRows(gathered, source, idsBuffer, 5000)
            Assert.Equal<float32[]>(Array.init 5000 float32, download gpu gathered)
        finally
            for b in targets do b.Dispose()
            for b in sums do b.Dispose()

    /// RoPE on the GPU against a float64 rotation written here (not the CPU backend's): plain,
    /// with rope_freqs factors, linear and YaRN scaling, at positions up to 200000, where an angle
    /// in float32 loses its fractional turns.
    [<Theory; InlineData(true); InlineData(false)>]
    member _.``rope at per-row positions matches a float64 rotation`` (neox: bool) =
        let gpu = requireGpu fixture
        let rng = Random 11
        let headDim, heads, kvHeads = 128, 4, 2
        let half = headDim / 2
        let rows = 5
        let q = randomVector rng (rows * heads * headDim)
        let k = randomVector rng (rows * kvHeads * headDim)
        let positions = [| 1234; 0; 77; 131071; 200000 |]
        let factors = Array.init half (fun i -> 1.0f + float32 i / 16.0f)
        for scaling in [ RopeScaling.None; RopeScaling.Linear 4.0f; RopeScaling.Yarn(4.0f, 32768) ] do
            for useFactors in [ false; true ] do
                let frequencies =
                    RopeFrequencies.compute headDim 1_000_000.0f 131072 scaling (if useFactors then ReadOnlySpan factors else ReadOnlySpan.Empty)
                let spec =
                    { Mode = (if neox then NeoX else Interleaved)
                      HeadDim = headDim
                      NumHeads = heads
                      NumKvHeads = kvHeads
                      Frequencies = frequencies
                      Magnitude = scaling.Magnitude }
                let rotate (values: float32[]) (count: int) =
                    let out = Array.copy values
                    for t in 0 .. rows - 1 do
                        for h in 0 .. count - 1 do
                            for j in 0 .. half - 1 do
                                let a = float positions.[t] * frequencies.[j]
                                let i0, i1 = if neox then j, j + half else 2 * j, 2 * j + 1
                                let o = t * count * headDim + h * headDim
                                let x0, x1 = float values.[o + i0], float values.[o + i1]
                                let m = float scaling.Magnitude
                                out.[o + i0] <- float32 ((x0 * cos a - x1 * sin a) * m)
                                out.[o + i1] <- float32 ((x0 * sin a + x1 * cos a) * m)
                    out
                let expected = Array.append (rotate q heads) (rotate k kvHeads)
                let run (b: IComputeBackend) =
                    use qb = upload b rows q
                    use kb = upload b rows k
                    use pb = uploadIndices b positions
                    b.Rope(qb, kb, rows, pb, spec)
                    Array.append (download b qb) (download b kb)
                for name, b in [ "gpu", gpu; "cpu", cpu ] do
                    let err = relativeError (run b) expected
                    Assert.True(err < 2e-6f, $"%s{name} rope (%A{scaling}, factors=%b{useFactors}): %g{err}")

    /// Three rows of two sequences over shuffled block tables (a prefill pair of one sequence and
    /// a decode row of another), with key summaries, block copies and every layer of the pool, over
    /// head sizes that fill whole warps of lanes or leave lanes idle (each kernel variant, at and
    /// past its bound), short contexts and one longer than any GPU's shared memory per group, and
    /// query heads per KV head that fill groups of AttentionKernels.HeadsPerGroup, fill several, or
    /// leave the last group short (1, 2, 3, 4, 5, 6, 8).
    [<Theory>]
    [<InlineData(0, 64, 8, 2); InlineData(1, 64, 8, 2); InlineData(77, 64, 8, 2); InlineData(300, 64, 8, 2); InlineData(13000, 64, 8, 2)>]
    [<InlineData(300, 48, 8, 2); InlineData(300, 96, 8, 2); InlineData(300, 128, 8, 2); InlineData(300, 256, 8, 2); InlineData(40, 80, 8, 2)>]
    [<InlineData(300, 32, 3, 1); InlineData(77, 65, 4, 4); InlineData(300, 64, 6, 3); InlineData(300, 128, 10, 2)>]
    [<InlineData(40, 160, 12, 2); InlineData(300, 64, 16, 2); InlineData(13000, 128, 6, 2); InlineData(5, 129, 5, 1)>]
    member _.``paged attention, KV writes, summaries and block copies match the CPU backend`` (position: int, headDim: int, heads: int, kvHeads: int) =
        let gpu = requireGpu fixture
        let rng = Random(position * 7 + headDim + 1000 * heads + 100000 * kvHeads)
        let spec = { NumHeads = heads; NumKvHeads = kvHeads; HeadDim = headDim }
        let blockSize = 16
        let blocks = 2 * ((position + 2 + blockSize - 1) / blockSize) + 2
        let layers = 2
        let layer = 1
        let length = position + 1
        let used = (length + 1 + blockSize - 1) / blockSize
        // Sequence A (positions 0 .. position + 1) and sequence B (positions 0 .. position).
        // Two disjoint shuffled tables: A takes the even blocks, B the odd ones, both permuted.
        let shuffled () = Array.init used id |> Array.sortBy (fun _ -> rng.Next())
        let tableA = shuffled () |> Array.map (fun i -> 2 * i)
        let tableB = shuffled () |> Array.map (fun i -> 2 * i + 1)
        let slotOf (table: int[]) (p: int) = table.[p / blockSize] * blockSize + p % blockSize
        let keys = Array.init (2 * (length + 1)) (fun _ -> randomVector rng spec.KvDim)
        let values = Array.init (2 * (length + 1)) (fun _ -> randomVector rng spec.KvDim)
        let q = randomVector rng (3 * spec.NumHeads * spec.HeadDim)
        let width = spec.NumHeads * spec.HeadDim
        /// Key minimum and maximum of every (kv head, dim) over the first n positions of the block
        /// that holds position p of sequence s: [kv head][min|max][dim], as the pools store them.
        let expectedSummary (s: int) (p: int) =
            let first = p / blockSize * blockSize
            [| for h in 0 .. spec.NumKvHeads - 1 do
                   let column d = [| for o in first .. p -> keys.[s * (length + 1) + o].[h * headDim + d] |]
                   yield! Array.init headDim (fun d -> Array.min (column d))
                   yield! Array.init headDim (fun d -> Array.max (column d)) |]
        let summaryFloats = layers * spec.NumKvHeads * 2 * headDim
        let layerSummary (all: float32[]) (block: int) =
            all.[block * summaryFloats + layer * spec.NumKvHeads * 2 * headDim .. block * summaryFloats + (layer + 1) * spec.NumKvHeads * 2 * headDim - 1]
        let run (b: IComputeBackend) (readSummaries: IKvPool -> float32[]) =
            use pool = b.CreateKvPool(blocks, blockSize, layers, spec.NumKvHeads, spec.HeadDim, true)
            // History: all positions of each sequence as one multi-row write.
            for s, table in [ 0, tableA; 1, tableB ] do
                use kb = upload b (length + 1) (Array.concat keys.[s * (length + 1) .. s * (length + 1) + length])
                use vb = upload b (length + 1) (Array.concat values.[s * (length + 1) .. s * (length + 1) + length])
                use slot = uploadIndices b (Array.init (length + 1) (slotOf table))
                b.WriteKv(pool, layer, kb, vb, length + 1, slot)
            // Rows: A at position (prefill pair with position + 1), then B at position.
            use slots = uploadIndices b [| slotOf tableA position; slotOf tableA (position + 1); slotOf tableB position |]
            use summaryRows = uploadIndices b [| 1; 2 |]
            b.SummarizeKeys(pool, layer, slots, summaryRows, 2)
            let tables = Array.append tableA tableB
            use offsets = uploadIndices b [| 0; 0; used |]
            use lengths = uploadIndices b [| length; length + 1; length |]
            use tableBuffer = uploadIndices b tables
            use qb = upload b 3 q
            use out = b.Allocate(3, width)
            b.Attention(out, qb, 3, pool, layer, { TableOffsets = offsets; Lengths = lengths; Tables = tableBuffer }, spec)
            let attended = download b out
            // The same rows with every query head but those of index divisible by 3 turned to NaN:
            // a head shares its group's key and value loads, never their values.
            use poisonedQ =
                upload b 3 (q |> Array.mapi (fun i v -> if (i % width) / headDim % 3 = 0 then v else nanf))
            b.Attention(out, poisonedQ, 3, pool, layer, { TableOffsets = offsets; Lengths = lengths; Tables = tableBuffer }, spec)
            let kept = download b out |> Array.mapi (fun i v -> if (i % width) / headDim % 3 = 0 then v else 0.0f)
            // B's row alone in its own launch.
            use bOffset = uploadIndices b [| used |]
            use bLength = uploadIndices b [| length |]
            use qB = upload b 1 q.[2 * width .. 3 * width - 1]
            use outB = b.Allocate(1, width)
            b.Attention(outB, qB, 1, pool, layer, { TableOffsets = bOffset; Lengths = bLength; Tables = tableBuffer }, spec)
            let alone = download b outB
            // A copy of A's last block must read back identically through a table that points at it.
            let last = tableA.[used - 1]
            let spare = blocks - 1
            b.CopyBlocks(pool, [| last |], [| spare |], 1)
            let copiedTable = Array.append tableA.[.. used - 2] [| spare |]
            use copiedTables = uploadIndices b copiedTable
            use oneOffset = uploadIndices b [| 0 |]
            use oneLength = uploadIndices b [| length + 1 |]
            use q1 = upload b 1 q.[width .. 2 * width - 1]
            use out1 = b.Allocate(1, width)
            b.Attention(out1, q1, 1, pool, layer, { TableOffsets = oneOffset; Lengths = oneLength; Tables = copiedTables }, spec)
            b.Synchronize()
            let summaries = readSummaries pool
            attended, kept, alone, download b out1, summaries
        let gpuOut, gpuKept, gpuAlone, gpuCopy, gpuSummaries = run gpu (fun p -> (p :?> CudaKvPool).Summaries.GetAsArray())
        let cpuOut, cpuKept, cpuAlone, cpuCopy, cpuSummaries = run cpu (fun p -> Array.concat (p :?> CpuKvPool).Summaries)
        let err = relativeError gpuOut cpuOut
        Assert.True(err < 1e-5f, $"attention @%d{position} head %d{headDim}, %d{heads} heads over %d{kvHeads}: %g{err}")
        // A row computes the same bits alone or in a batch, and over a copied block.
        TestSupport.assertSameBits "CPU: B alone" (cpuOut.[2 * width .. 3 * width - 1]) cpuAlone
        TestSupport.assertSameBits "GPU: B alone" (gpuOut.[2 * width .. 3 * width - 1]) gpuAlone
        // The heads kept beside poisoned ones give their bits.
        let keptOf (out: float32[]) = out |> Array.mapi (fun i v -> if (i % width) / headDim % 3 = 0 then v else 0.0f)
        TestSupport.assertSameBits "CPU: heads beside poisoned heads" (keptOf cpuOut) cpuKept
        TestSupport.assertSameBits "GPU: heads beside poisoned heads" (keptOf gpuOut) gpuKept
        TestSupport.assertSameBits "CPU: through the copied block" (cpuOut.[width .. 2 * width - 1]) cpuCopy
        TestSupport.assertSameBits "GPU: through the copied block" (gpuOut.[width .. 2 * width - 1]) gpuCopy
        // Key summaries of the two listed blocks, and of the copy, against a host recount. A
        // summary promises the minimum and maximum values, not which zero or NaN they are:
        // compared by value (the copy, a pure move, by bits).
        for (summaries: float32[]) in [ cpuSummaries; gpuSummaries ] do
            Assert.Equal<float32[]>(expectedSummary 0 (position + 1), layerSummary summaries tableA.[(position + 1) / blockSize])
            Assert.Equal<float32[]>(expectedSummary 1 position, layerSummary summaries tableB.[position / blockSize])
            TestSupport.assertSameBits "summary of the copied block" (layerSummary summaries tableA.[used - 1]) (layerSummary summaries (blocks - 1))

    [<Fact>]
    member _.``gather, scatter and rank-ordered weighted rows match the CPU backend`` () =
        let gpu = requireGpu fixture
        let rng = Random 5
        let width = 96
        let rows = 4
        let ranks = 3
        let x = randomVector rng (rows * width)
        let experts = randomVector rng (rows * ranks * width)
        let weights = randomVector rng (rows * ranks)
        let run (b: IComputeBackend) =
            use xb = upload b rows x
            use gathered = b.Allocate(rows, width)
            use order = uploadIndices b [| 2; 0; 3; 1 |]
            b.GatherRows(gathered, xb, order, rows)
            use scattered = b.Allocate(rows, width)
            b.ScatterRows(scattered, gathered, order, rows)
            let restored = download b scattered
            use eb = upload b (rows * ranks) experts
            use wb = upload b rows weights
            b.AddWeightedRows(scattered, eb, wb, ranks, rows)
            download b gathered, restored, download b scattered
        let gg, gr, gs = run gpu
        let cg, cr, cs = run cpu
        TestSupport.assertSameBits "gathered rows" cg gg
        // Scattering by the same order undoes the gather.
        TestSupport.assertSameBits "CPU: scattered back" x cr
        TestSupport.assertSameBits "GPU: scattered back" x gr
        Assert.True(relativeError gs cs < 1e-6f, $"weighted rows: %g{relativeError gs cs}")

    [<Fact>]
    member _.``blocks read and written through the host round-trip exactly, in the CPU layout`` () =
        let gpu = requireGpu fixture
        let blocks, blockSize, layers, kvHeads, headDim = 9, 8, 3, 2, 32
        let blockFloats = layers * 2 * kvHeads * blockSize * headDim
        let summaryFloats = layers * kvHeads * 2 * headDim
        for summaries in [ false; true ] do
            use gpuPool = gpu.CreateKvPool(blocks, blockSize, layers, kvHeads, headDim, summaries)
            use cpuPool = cpu.CreateKvPool(blocks, blockSize, layers, kvHeads, headDim, summaries)
            let per = blockFloats + (if summaries then summaryFloats else 0)
            let rng = Random 11
            let data = Array.init (4 * per) (fun _ -> float32 (rng.NextDouble() * 4.0 - 2.0))
            // Written in one order, read back in another: each block keeps its own floats.
            let ids = [| 7; 2; 5; 0 |]
            gpu.WriteBlocks(gpuPool, ids, 4, data)
            cpu.WriteBlocks(cpuPool, ids, 4, data)
            let readBack (b: IComputeBackend) (pool: IKvPool) (order: int[]) =
                let out = Array.zeroCreate<float32> (order.Length * per)
                b.ReadBlocks(pool, order, order.Length, out)
                out
            TestSupport.assertSameBits "written and read in one order" data (readBack gpu gpuPool ids)
            TestSupport.assertSameBits "read in another order" (readBack cpu cpuPool [| 0; 5; 2; 7 |]) (readBack gpu gpuPool [| 0; 5; 2; 7 |])
            // A block copy on the device is seen by the next read.
            gpu.CopyBlocks(gpuPool, [| 7 |], [| 8 |], 1)
            TestSupport.assertSameBits "copied block" (readBack gpu gpuPool [| 7 |]) (readBack gpu gpuPool [| 8 |])

    /// CUDA graphs at the backend (IRecorder): a recorded span (an int8 Q8_0 product, an F32
    /// product and an addition) runs nothing until replayed, then gives, replay after replay, the
    /// bits the same operations give launched directly; an operation that needs the host while
    /// recording is refused before it acts and the recording aborts, the backend unharmed; a
    /// growth of the int8 rows raises the generation; a disposed recording refuses to replay.
    [<Fact>]
    member _.``recordings replay the bits of direct launches`` () =
        let gpu = requireInt8 fixture Llama3.Simd.OutlierPolicy.Default
        let recorder = gpu.Recorder.Value
        let rng = Random 77
        let rows, cols = 3, 512
        let x = randomVector rng (rows * cols)
        x.[7] <- 90.0f
        use xb = upload gpu rows x
        use q = gpu.LoadWeight(randomTensor rng GgmlType.Q8_0 64 cols)
        use f = gpu.LoadWeight(randomTensor rng GgmlType.F32 64 cols)
        use a = gpu.Allocate(rows, 64)
        use b = gpu.Allocate(rows, 64)
        let span () =
            gpu.MatMul(a, xb, rows, q)
            gpu.MatMul(b, xb, rows, f)
            gpu.Add(a, b, rows)
        let zero () =
            gpu.Upload(Array.zeroCreate (rows * 64), a, rows)
            gpu.Upload(Array.zeroCreate (rows * 64), b, rows)
        span ()
        let direct = download gpu a
        zero ()
        recorder.BeginRecording()
        span ()
        use recording = recorder.EndRecording()
        Assert.True(download gpu a |> Array.forall (fun v -> v = 0.0f), "a recorded span ran before its replay")
        for _ in 1 .. 3 do
            zero ()
            recording.Replay()
            TestSupport.assertSameBits "replayed span" direct (download gpu a)
        Assert.Equal(recorder.Generation, recording.Generation)
        // A host operation while recording: refused, the recording aborted, the backend unharmed.
        recorder.BeginRecording()
        gpu.MatMul(a, xb, rows, q)
        Assert.Throws<RecordingInterruptedException>(fun () -> download gpu a |> ignore) |> ignore
        Assert.Throws<RecordingInterruptedException>(fun () -> gpu.Synchronize()) |> ignore
        recorder.AbortRecording()
        span ()
        TestSupport.assertSameBits "after an aborted recording" direct (download gpu a)
        // The int8 rows grow for a wider product: recordings of the old generation are stale.
        let tall = int ((gpu :?> CudaBackend).QuantizedCapacity / int64 (QuantizedKernels.rowWords 2048)) + 4
        use big = gpu.Allocate(tall, 2048)
        use bigW = gpu.LoadWeight(randomTensor rng GgmlType.Q8_0 8 2048)
        use bigOut = gpu.Allocate(tall, 8)
        let before = recorder.Generation
        gpu.MatMul(bigOut, big, tall, bigW)
        Assert.True(recorder.Generation > before, "the int8 rows grew without a new generation")
        Assert.NotEqual(recorder.Generation, recording.Generation)
        recording.Dispose()
        Assert.Throws<ObjectDisposedException>(fun () -> recording.Replay()) |> ignore

    /// Engines recording CUDA graphs give the bits of engines that launch every kernel: int8 Q4_K
    /// and float F32 layers split between the GPU and the CPU (two recorded regions, the output in
    /// the second), over prompts in steps of several rows (one across a block boundary), decoding
    /// with and without logits and steps of four rows sampling one and then four; a growth of the int8 rows between two steps makes the recordings
    /// stale, and they are made again; replayed decoding steps allocate nothing on the host;
    /// streamed layers are never recorded.
    [<Theory>]
    [<InlineData(GgmlType.Q4_K); InlineData(GgmlType.F32)>]
    member _.``recorded engines give the bits of plain ones`` (dtype: GgmlType) =
        let gpu = requireInt8 fixture Llama3.Simd.OutlierPolicy.Default
        let model = ReferenceModel.synthetic 53 dtype false
        let limits = { MaxRows = 4; MaxTableEntries = 16; MaxSamples = 4 }
        let planOf (weights: WeightResidency) =
            { Mode = Llama3.Hybrid
              Gpus = []
              Capacity = 64
              PoolTokens = 64
              Layers = Array.init model.Config.NumLayers (fun i ->
                  let at = if i = 1 then OnCpu else OnGpu 0
                  { Layer = i; Attention = at; Ffn = at; Weights = (if i = 1 then Resident else weights); KvCache = at })
              Output = OnGpu 0
              GpuBudgets = Array.empty
              GpuBytes = Array.empty
              StagingBytes = 0L
              Notes = [] }
        let tokens = [| 5; 9; 2; 11; 7; 3; 14; 1; 8; 6 |]
        /// Four rows at positions start .. start + 3, all sampled.
        let sampledStep (t: Transformer) (rowTokens: int[]) (start: int) =
            let b = StepBatch(t.Limits)
            for r in 0 .. 3 do
                b.Tokens.[r] <- rowTokens.[r]
                b.Positions.[r] <- start + r
                b.Slots.[r] <- start + r
                b.TableOffsets.[r] <- 0
                b.Lengths.[r] <- start + r + 1
                b.SampleRows.[r] <- r
            for i in 0 .. t.Blocks - 1 do b.Tables.[i] <- i
            b.Rows <- 4
            b.TableLength <- (start + 3) / t.BlockSize + 1
            b.SampleCount <- 4
            t.Step b |> ignore
            [| for r in 0 .. 3 -> Array.copy (t.Logits r) |]
        // A prompt whose last step of four rows crosses a block boundary, a prompt sampled at its
        // end, decoding with and without logits, four rows sampling one and then all four.
        let session (t: Transformer) (between: int -> unit) =
            let out = ResizeArray<float32[]>()
            let long = Array.init 18 (fun i -> tokens.[i % tokens.Length] + i % 3)
            t.Prefill(long, 0, 2, 0, false) |> ignore
            t.Prefill(long, 2, long.Length - 2, 2, false) |> ignore
            out.Add(Array.copy (t.Prefill(tokens, 0, tokens.Length, 0, true)).Value)
            for pos in tokens.Length .. tokens.Length + 13 do
                between pos
                match t.Forward(tokens.[pos % tokens.Length], pos, pos % 4 <> 3) with
                | ValueSome logits -> out.Add(Array.copy logits)
                | ValueNone -> ()
            for _ in 1 .. 2 do
                out.Add(Array.copy (t.Prefill(tokens, 0, 4, 0, true)).Value)
            for k in 1 .. 3 do
                out.AddRange(sampledStep t [| 3 + k; 12; 7; 9 + k |] 4)
            out.ToArray()
        let run (weights: WeightResidency) (recordings: int) (between: Transformer -> int -> unit) =
            use engine = ExecutionEngine.Create(model, planOf weights, cpu, [| Some gpu |], { Blocks = 4; BlockSize = 16; KeySummaries = true }, limits)
            let t = engine.Transformer
            t.RecordingsPerRegion <- recordings
            let logits = session t (between t)
            struct (logits, t.RecordedRegions, t.Replays)
        let struct (expected, _, _) = run Resident 0 (fun _ _ -> ())
        let same (logits: float32[][]) =
            Assert.Equal(expected.Length, logits.Length)
            for i in 0 .. expected.Length - 1 do TestSupport.assertSameBits $"logits row %d{i}" expected.[i] logits.[i]
        let struct (recorded, regions, replays) = run Resident 8 (fun _ _ -> ())
        Assert.Equal<struct (int * int)[]>([| struct (0, 1); struct (4, 6) |], regions)
        Assert.True(replays > 20L, $"%d{replays} replays")
        same recorded
        // The int8 rows grow mid-run (a wide product on the same backend): a new generation.
        let recorder = gpu.Recorder.Value
        let mutable generations = 0
        let grow (t: Transformer) (pos: int) =
            if pos = 16 then
                let before = recorder.Generation
                let tall = int ((gpu :?> CudaBackend).QuantizedCapacity / int64 (QuantizedKernels.rowWords 2048)) + 4
                use big = gpu.Allocate(tall, 2048)
                use w = gpu.LoadWeight(randomTensor (Random pos) GgmlType.Q8_0 4 2048)
                use o = gpu.Allocate(tall, 4)
                gpu.MatMul(o, big, tall, w)
                generations <- recorder.Generation - before
                Assert.True(t.Recordings > 0)
        let struct (afterGrowth, _, _) = run Resident 8 grow
        same afterGrowth
        if (gpu :?> CudaBackend).UsesInt8 dtype then Assert.True(generations > 0, "the int8 rows did not grow")
        // Replayed decoding steps allocate nothing on the host.
        do
            use engine = ExecutionEngine.Create(model, planOf Resident, cpu, [| Some gpu |], { Blocks = 4; BlockSize = 16; KeySummaries = true }, limits)
            let t = engine.Transformer
            t.RecordingsPerRegion <- 8
            t.Prefill(tokens, 0, tokens.Length, 0, false) |> ignore
            for pos in tokens.Length .. tokens.Length + 3 do t.Forward(tokens.[pos % tokens.Length], pos, true) |> ignore
            let replays = t.Replays
            // Four consecutive windows of eight steps, each allocating nothing.
            let windows =
                [| for w in 0 .. 3 ->
                       let first = tokens.Length + 4 + 8 * w
                       let before = GC.GetAllocatedBytesForCurrentThread()
                       for pos in first .. first + 7 do t.Forward(tokens.[pos % tokens.Length], pos, true) |> ignore
                       GC.GetAllocatedBytesForCurrentThread() - before |]
            Assert.True(t.Replays >= replays + 64L, $"%d{t.Replays - replays} replays in 32 steps")
            Assert.True(windows |> Array.forall ((=) 0L), $"replayed steps allocated %A{windows} bytes per window of eight")
        // Streamed GPU layers: only the output stage records.
        let struct (streamed, streamedRegions, _) = run Streamed 8 (fun _ _ -> ())
        Assert.Equal<struct (int * int)[]>([| struct (6, 6) |], streamedRegions)
        same streamed

    /// The warm-up's sampled multi-row steps (Transformer.WarmStep): an engine on a split plan is
    /// created over a cache too small for them (two positions: the steps that do not fit are
    /// skipped) and answers there; WarmStep refuses no rows, rows past the step limit and rows
    /// past the cache; and a sequence fed after another WarmStep (which wrote its slots) gives,
    /// bit for bit, the logits it gave before.
    [<Fact>]
    member _.``warm-up steps fit the cache and leave nothing a sequence reads``() =
        let gpu = requireGpu fixture
        let model = ReferenceModel.synthetic 37 Llama3.Core.GgmlType.Q6_K false
        let plan =
            { Mode = Llama3.Hybrid
              Gpus = []
              Capacity = 64
              PoolTokens = 64
              Layers = Array.init model.Config.NumLayers (fun i ->
                  let at = if i % 2 = 0 then OnGpu 0 else OnCpu
                  { Layer = i; Attention = at; Ffn = at; Weights = Resident; KvCache = at })
              Output = OnGpu 0
              GpuBudgets = Array.empty
              GpuBytes = Array.empty
              StagingBytes = 0L
              Notes = [] }
        let limits = { MaxRows = 8; MaxTableEntries = 8; MaxSamples = 4 }
        do
            use tiny = ExecutionEngine.Create(model, { plan with Capacity = 2; PoolTokens = 2 }, cpu, [| Some gpu |], { Blocks = 2; BlockSize = 1; KeySummaries = false }, limits)
            Assert.Equal(2, tiny.Transformer.CacheCapacity)
            Assert.True(tiny.Forward(3, 1, true).IsSome)
            Assert.Throws<ArgumentOutOfRangeException>(fun () -> tiny.Transformer.WarmStep 3) |> ignore
        use engine = ExecutionEngine.Create(model, plan, cpu, [| Some gpu |], { Blocks = 4; BlockSize = 16; KeySummaries = true }, limits)
        let t = engine.Transformer
        Assert.Throws<ArgumentOutOfRangeException>(fun () -> t.WarmStep 0) |> ignore
        Assert.Throws<ArgumentOutOfRangeException>(fun () -> t.WarmStep(limits.MaxRows + 1)) |> ignore
        let tokens = [| 5; 9; 2; 11; 7; 3 |]
        let logits () = (t.Prefill(tokens, 0, tokens.Length, 0, true)).Value |> Array.copy
        let before = logits ()
        t.WarmStep 4
        t.WarmStep 2
        TestSupport.assertSameBits "after warm-up steps" before (logits ())

    /// A session saved from a plan whose KV is split between the GPU and the CPU (model layers 0
    /// and 2 on the GPU as its pool layers 0 and 1, layer 1 on the CPU) restores into a CPU-only plan
    /// of another block size, which saves the same bytes, and back into the split plan, which then
    /// holds the blocks and key summaries the uninterrupted engine holds and continues with its
    /// logits.
    [<Fact>]
    member _.``KV sessions move between split and CPU-only plans exactly``() =
        let gpu = requireGpu fixture
        let model = ReferenceModel.synthetic 31 Llama3.Core.GgmlType.Q8_0 false
        let fp = Fingerprint.ofBytes "kv-session-test" (ReadOnlySpan "synthetic 31"B)
        let placements = [| OnGpu 0; OnCpu; OnGpu 0 |]
        Assert.Equal(placements.Length, model.Config.NumLayers)
        let planOf (split: bool) =
            { Mode = (if split then Llama3.Hybrid else Llama3.CpuOnly)
              Gpus = []
              Capacity = 64
              PoolTokens = 64
              Layers = Array.init placements.Length (fun i ->
                  let at = if split then placements.[i] else OnCpu
                  { Layer = i; Attention = at; Ffn = at; Weights = Resident; KvCache = at })
              Output = OnCpu
              GpuBudgets = Array.empty
              GpuBytes = Array.empty
              StagingBytes = 0L
              Notes = [] }
        /// A sequence engine over a plan (split between the GPU and the CPU, or CPU-only).
        let served split blockSize =
            let execution = ExecutionEngine.Create(model, planOf split, cpu, [| Some gpu |], { Blocks = 64 / blockSize; BlockSize = blockSize; KeySummaries = true })
            struct (execution, new SequenceEngine(execution, Array.empty))
        let close (struct (execution: ExecutionEngine, engine: SequenceEngine)) =
            (engine :> IDisposable).Dispose()
            (execution :> IDisposable).Dispose()
        /// What each pool holds for positions 0 .. n-1 of session "s", in its table's order: each
        /// block's rows below n (device pools are not cleared, so rows past n hold whatever the
        /// memory held), then the blocks' key summaries.
        let blocksOf (engine: SequenceEngine) (n: int) =
            engine.Invoke(fun () ->
                let ids = (engine.Manager.TryGetSession "s").Value.Blocks.ToArray()
                [| for struct (backend, pool, _) in engine.Execution.KvLayers |> Array.distinctBy (fun (struct (_, p, _)) -> LanguagePrimitives.PhysicalHash p) ->
                       let bs, hd, heads = pool.BlockSize, pool.HeadDim, pool.KvHeads
                       let used = (n + bs - 1) / bs
                       let blockFloats = pool.Layers * 2 * heads * bs * hd
                       let all = Array.zeroCreate<float32> (used * (blockFloats + pool.Layers * heads * 2 * hd))
                       backend.ReadBlocks(pool, ids.[.. used - 1], used, all)
                       [| for b in 0 .. used - 1 do
                              let rows = min bs (n - b * bs)
                              for run in 0 .. pool.Layers * 2 * heads - 1 do
                                  yield! all.[b * blockFloats + run * bs * hd .. b * blockFloats + run * bs * hd + rows * hd - 1]
                          yield! all.[used * blockFloats ..] |] |])
        let rng = Random 5
        let tokens = Array.init 30 (fun _ -> rng.Next(1, model.Config.VocabSize))
        let n = 13
        let greedy k = { Llama3.GenerationSettings.Default with MaxNewTokens = k; Sampling = SamplingSettings.Greedy }
        let job (prompt: int[]) k =
            { Tokens = prompt; SharedTokens = 0; Salt = 1UL; Session = ValueSome "s"; Settings = greedy k
              Priority = CpuPriority.Normal; Hook = ValueNone; Cancellation = Threading.CancellationToken.None }
        let run (engine: SequenceEngine) (prompt: int[]) k =
            let r = engine.Submit(job prompt k)
            Llama3.Tests.TestWaits.within "the run" (fun () -> r.WaitBeyond(Int32.MaxValue, Int32.MaxValue))
            r.Outcome |> ignore
        /// The logits of every step continuing session "s" with all the tokens.
        let continuation (struct (execution: ExecutionEngine, engine: SequenceEngine)) =
            let rows = Collections.Generic.List<float32[]>()
            let recorder =
                { new IForwardObserver with
                    member _.CaptureHiddenStates = false
                    member _.OnHiddenState(_, _, _) = ()
                    member _.OnExpertRouting(_, _, _, _) = ()
                    member _.OnLogits(_, logits) = rows.Add(Array.copy logits) }
            engine.Invoke(fun () -> execution.Transformer.AddObserver recorder)
            run engine tokens 3
            engine.Invoke(fun () -> execution.Transformer.RemoveObserver recorder)
            rows.ToArray()
        let target = { Session = "s"; Salt = 1UL; SharedOf = (fun _ -> 0); Priority = CpuPriority.Normal }
        let restore (struct (_, engine: SequenceEngine)) (path: string) =
            use log = new KvSessionLog(path, fp)
            match log.Restore(engine, target) with
            | Ok r -> Assert.Equal(n, r.Tokens)
            | Error e -> failwith $"%A{e}"
        let save (struct (_, engine: SequenceEngine)) (path: string) =
            use log = new KvSessionLog(path, fp)
            log.Sync(engine, "s") |> ignore
        let dir = IO.Directory.CreateTempSubdirectory("llama3-kvsession-cuda-").FullName
        try
            let fromSplit = IO.Path.Combine(dir, "split.kvs")
            let fromCpu = IO.Path.Combine(dir, "cpu.kvs")
            let uninterrupted = served true 4
            try
                let struct (_, engine) = uninterrupted
                run engine tokens.[.. n - 1] 1
                save uninterrupted fromSplit
                do
                    let cpuOnly = served false 8
                    try
                        restore cpuOnly fromSplit
                        save cpuOnly fromCpu
                    finally close cpuOnly
                Assert.True(ReadOnlySpan(IO.File.ReadAllBytes fromSplit).SequenceEqual(ReadOnlySpan(IO.File.ReadAllBytes fromCpu)))
                let restored = served true 4
                try
                    restore restored fromCpu
                    let struct (_, back) = restored
                    let expected = blocksOf engine n
                    let actual = blocksOf back n
                    Assert.Equal(2, expected.Length)
                    for p in 0 .. expected.Length - 1 do
                        TestSupport.assertSameBits $"pool %d{p}" expected.[p] actual.[p]
                    let a = continuation uninterrupted
                    let b = continuation restored
                    Assert.Equal(a.Length, b.Length)
                    for p in 0 .. a.Length - 1 do
                        TestSupport.assertSameBits $"step %d{p}" a.[p] b.[p]
                finally close restored
            finally close uninterrupted
        finally
            IO.Directory.Delete(dir, true)

    interface IClassFixture<GpuFixture>
