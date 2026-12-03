module Llama3.Tests.CudaKernelTests

open System
open Xunit
open Llama3.Core
open Llama3.Backend.Cpu
open Llama3.Backend.Cuda
open ILGPU.Runtime
open Llama3.Tests.TestSupport
open Llama3.Runtime

/// One CUDA backend for the whole test class (kernel JIT is expensive).
type GpuFixture() =
    let platform = CudaPlatform.TryCreate() |> Result.toOption
    let backend = platform |> Option.map (fun p -> p.CreateBackend 0 :> IComputeBackend)
    member _.Backend = backend
    interface IDisposable with
        member _.Dispose() =
            backend |> Option.iter (fun b -> b.Dispose())
            platform |> Option.iter (fun p -> (p :> IDisposable).Dispose())

let private requireGpu (f: GpuFixture) =
    match f.Backend with
    | Some b -> b
    | None ->
        skipUnavailable "No CUDA device available"
        Unchecked.defaultof<_>

let private cpu = new CpuBackend({ CpuOptions.Default with Threads = 1; QuantizedActivations = false }) :> IComputeBackend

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
        // Q8_0 rows of 9 blocks: not a multiple of the 4 blocks a warp covers per step.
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
        // The relative attention: 4 heads over 2 KV heads of 32, blocks of 4, relative queries of
        // 6 against a bias of 5 distances; rows at positions 47 (A: two tiles of the online
        // softmax) and 7 (B).
        let kvHeads, headDim, attHeads, relative, extent, blockSize = 2, 32, 4, 6, 5, 4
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
                [| for window in [ 0; 6; 40 ] do
                       ops.RelativeAttention(out, qb, rb, sb, 2, pool, 0, rowsOf, pIdx, attHeads, biasWeight, window)
                       yield! download b out |])
        close "relative attention" 1e-5f results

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
    /// head sizes that fill whole warps of lanes or leave lanes idle, short contexts and one longer
    /// than any GPU's shared memory per group.
    [<Theory>]
    [<InlineData(0, 64); InlineData(1, 64); InlineData(77, 64); InlineData(300, 64); InlineData(13000, 64)>]
    [<InlineData(300, 48); InlineData(300, 96); InlineData(300, 128); InlineData(300, 256); InlineData(40, 80)>]
    member _.``paged attention, KV writes, summaries and block copies match the CPU backend`` (position: int, headDim: int) =
        let gpu = requireGpu fixture
        let rng = Random(position * 7 + headDim)
        let spec = { NumHeads = 8; NumKvHeads = 2; HeadDim = headDim }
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
            attended, alone, download b out1, summaries
        let gpuOut, gpuAlone, gpuCopy, gpuSummaries = run gpu (fun p -> (p :?> CudaKvPool).Summaries.GetAsArray())
        let cpuOut, cpuAlone, cpuCopy, cpuSummaries = run cpu (fun p -> Array.concat (p :?> CpuKvPool).Summaries)
        let err = relativeError gpuOut cpuOut
        Assert.True(err < 1e-5f, $"attention @%d{position} head %d{headDim}: %g{err}")
        // A row computes the same bits alone or in a batch, and over a copied block.
        TestSupport.assertSameBits "CPU: B alone" (cpuOut.[2 * width .. 3 * width - 1]) cpuAlone
        TestSupport.assertSameBits "GPU: B alone" (gpuOut.[2 * width .. 3 * width - 1]) gpuAlone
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
