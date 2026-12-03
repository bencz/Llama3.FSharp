module Llama3.Tests.KernelTests

open System
open Xunit
open Llama3.Core
open Llama3.Backend.Cpu
open Llama3.Simd
open Llama3.Tests.TestSupport

/// Every ISA implementation runnable on this machine (Portable always; AVX2 / NEON when present).
let isas () =
    let data = TheoryData<string>()
    for k in SimdKernels.availableWeights () do data.Add(sprintf "%A" k.Isa)
    data

let private kernelsFor (name: string) =
    SimdKernels.availableWeights () |> List.find (fun k -> sprintf "%A" k.Isa = name)

let quantCases () =
    let data = TheoryData<string, GgmlType, int>()
    for k in SimdKernels.availableWeights () do
        for t in [ GgmlType.Q8_0; GgmlType.Q4_K; GgmlType.Q6_K ] do
            for cols in [ 256; 768; 2560 ] do
                data.Add(sprintf "%A" k.Isa, t, cols)
    data

/// SplitMix64 gives the reference sequence (seed 0), draws within their bounds and covers them,
/// and refuses an empty bound.
[<Fact>]
let ``SplitMix64 gives the reference sequence and draws within bounds`` () =
  // Bounded: a wrong rejection limit can reject every draw and never return.
  Llama3.Tests.TestWaits.within "the draws" (fun () ->
    let rng = SplitMix64 0UL
    Assert.Equal<uint64[]>([| 0xE220A8397B1DCDAFUL; 0x6E789E6AA1B965F4UL; 0x06C45D188009454FUL |], Array.init 3 (fun _ -> rng.Next()))
    let draws = SplitMix64 42UL
    let seen = Array.zeroCreate<int> 7
    for _ in 1 .. 7000 do
        let v = draws.Between(3, 9)
        Assert.InRange(v, 3, 9)
        seen.[v - 3] <- seen.[v - 3] + 1
    Assert.All(seen, fun n -> Assert.InRange(n, 800, 1200))
    let items = [| 0 .. 9 |]
    draws.Shuffle items
    Assert.Equal<int[]>([| 0 .. 9 |], Array.sort items)
    Assert.Equal(0, draws.Below 1)
    Assert.InRange(draws.Below Int32.MaxValue, 0, Int32.MaxValue - 1)
    for bad in [ 0; -1; Int32.MinValue ] do
        Assert.Throws<ArgumentOutOfRangeException>(fun () -> draws.Below bad |> ignore) |> ignore
    for lo, hi in [ 5, 4; 0, Int32.MaxValue; Int32.MinValue, 0 ] do
        Assert.Throws<ArgumentOutOfRangeException>(fun () -> draws.Between(lo, hi) |> ignore) |> ignore
    // The rejection: a seed whose first output is 2^64 - 1 (the output function inverted), a draw
    // every bound rejects, so Below takes the second output.
    let inverse (a: uint64) =
        let mutable x = a
        for _ in 1 .. 6 do x <- x * (2UL - a * x)
        x
    let unshift (y: uint64) (s: int) =
        let mutable x = y
        for _ in 1 .. 64 / s + 1 do x <- y ^^^ (x >>> s)
        x
    let z1 = unshift (unshift UInt64.MaxValue 31 * inverse 0x94D049BB133111EBUL) 27
    let seed = unshift (z1 * inverse 0xBF58476D1CE4E5B9UL) 30 - 0x9E3779B97F4A7C15UL
    Assert.Equal(UInt64.MaxValue, (SplitMix64 seed).Next())
    for bound in [ 1; 3; 7; 1 <<< 20; Int32.MaxValue ] do
        let reference = SplitMix64 seed
        reference.Next() |> ignore
        Assert.Equal(int (reference.Next() % uint64 bound), (SplitMix64 seed).Below bound))

[<Fact>]
let ``binary16 decoding is bit-exact for every encoding`` () =
    for bits in 0 .. 65535 do
        let expected = float32 (BitConverter.UInt16BitsToHalf(uint16 bits))
        let actual = Numerics.halfToSingle (uint16 bits)
        if Single.IsNaN expected then Assert.True(Single.IsNaN actual)
        else Assert.Equal(BitConverter.SingleToInt32Bits expected, BitConverter.SingleToInt32Bits actual)

[<Fact>]
let ``Q8_0 block decoding follows the ggml definition`` () =
    let block = Array.zeroCreate<byte> 34
    let d = Numerics.singleToHalfBits 0.5f
    block.[0] <- byte d
    block.[1] <- byte (d >>> 8)
    for i in 0 .. 31 do block.[2 + i] <- byte (sbyte (i - 16))
    let out = Array.zeroCreate<float32> 32
    Dequantize.blockQ8_0 (ReadOnlySpan block) (Span out)
    Assert.Equal<float32>(Array.init 32 (fun i -> 0.5f * float32 (i - 16)), out)

[<Fact>]
let ``activation quantization error is bounded by half a step`` () =
    let rng = Random 5
    let x = randomVector rng 4096
    let q = QuantizedActivations(4096)
    q.Quantize(ReadOnlySpan x)
    for i in 0 .. x.Length - 1 do
        let d = q.Scales.[i / 32]
        Assert.True(abs (float32 q.Quants.[i] * d - x.[i]) <= d * 0.5f + 1e-7f)
    for g in 0 .. 4096 / 16 - 1 do
        let expected = Seq.sum (seq { for i in g * 16 .. g * 16 + 15 -> int q.Quants.[i] })
        Assert.Equal(expected, q.Sums16.[g])

[<Theory; MemberData(nameof isas)>]
let ``float dot product matches float64 for awkward lengths`` (isa: string) =
    let k = kernelsFor isa
    let rng = Random 3
    for n in [ 1; 3; 8; 31; 64; 100; 1023; 4096 ] do
        let a = randomVector rng n
        let b = randomVector rng n
        let expected = Array.fold2 (fun acc x y -> acc + float x * float y) 0.0 a b
        let actual = k.Vector.DotF32(ReadOnlySpan a, ReadOnlySpan b)
        Assert.True(abs (float actual - expected) < 1e-4 * (1.0 + abs expected), $"%s{isa} n=%d{n}: %g{actual} vs %g{expected}")

[<Theory; MemberData(nameof quantCases)>]
let ``integer dot products equal the exact dot of the decoded operands`` (isa: string, dtype: GgmlType, cols: int) =
    let k = kernelsFor isa
    let rng = Random(cols + int dtype)
    let rows = 7
    let w = randomTensor rng dtype rows cols
    let x = randomVector rng cols
    let xq = QuantizedActivations(cols)
    xq.Quantize(ReadOnlySpan x)
    // The integer path is exact on (decoded weights) * (dequantized activations).
    let xDecoded = Array.init cols (fun i -> float32 xq.Quants.[i] * xq.Scales.[i / 32])
    let expected = referenceMatVec w xDecoded
    let scratch = Array.zeroCreate<float32> 256
    let actual = Array.init rows (fun r -> CpuKernels.dotRow k w r (ReadOnlySpan x) (ValueSome xq) (Span scratch))
    let err = relativeError actual expected
    Assert.True(err < 2e-5f, $"%s{isa} %A{dtype} cols=%d{cols}: relative error %g{err}")

[<Theory; MemberData(nameof quantCases)>]
let ``float reference path matches the float64 matvec`` (isa: string, dtype: GgmlType, cols: int) =
    let k = kernelsFor isa
    let rng = Random(cols * 3 + int dtype)
    let w = randomTensor rng dtype 5 cols
    let x = randomVector rng cols
    let expected = referenceMatVec w x
    let scratch = Array.zeroCreate<float32> 256
    let actual = Array.init 5 (fun r -> CpuKernels.dotRow k w r (ReadOnlySpan x) ValueNone (Span scratch))
    Assert.True(relativeError actual expected < 2e-5f)

[<Theory; InlineData(true); InlineData(false)>]
let ``rope pairs dimensions according to the mode`` (neox: bool) =
    let headDim = 8
    let v = Array.init headDim float32
    let cos = Array.init 4 (fun j -> MathF.Cos(float32 (j + 1)))
    let sin = Array.init 4 (fun j -> MathF.Sin(float32 (j + 1)))
    let rotated = Array.copy v
    (SimdKernels.forIsa Portable).Rope(Span rotated, 1, headDim, neox, ReadOnlySpan cos, ReadOnlySpan sin)
    for j in 0 .. 3 do
        let i0, i1 = if neox then j, j + 4 else 2 * j, 2 * j + 1
        Assert.Equal(v.[i0] * cos.[j] - v.[i1] * sin.[j], rotated.[i0], 5)
        Assert.Equal(v.[i0] * sin.[j] + v.[i1] * cos.[j], rotated.[i1], 5)

// ------------------------------------------------------------------------------------------------
// bfloat16, worker pool, routing robustness
// ------------------------------------------------------------------------------------------------

[<Theory; InlineData(256); InlineData(270); InlineData(4096)>]
let ``bf16 rows match the float64 reference (vector body and scalar tail)`` (cols: int) =
    let rng = Random(cols)
    let w = randomTensor rng GgmlType.BF16 7 cols
    let x = randomVector rng cols
    let expected = referenceMatVec w x
    let k = SimdKernels.availableWeights () |> List.head
    let scratch = Array.zeroCreate<float32> 256
    let actual = Array.init 7 (fun r -> CpuKernels.dotRow k w r (ReadOnlySpan x) ValueNone (Span scratch))
    Assert.True(relativeError actual expected < 2e-5f)

/// Counts executions per chunk; optionally throws on one chunk.
type private CountingJob(chunks: int, failOn: int) =
    let hits = Array.zeroCreate<int> chunks
    member _.Hits = hits
    interface IChunkJob with
        member _.Execute chunk =
            Threading.Interlocked.Increment(&hits.[chunk]) |> ignore
            if chunk = failOn then invalidOp "boom"

[<Fact>]
let ``worker pool runs every chunk exactly once across thousands of back-to-back jobs`` () =
    use pool = new CpuWorkerPool(max 2 (min 8 Environment.ProcessorCount))
    let rng = Random 5
    for _ in 1 .. 3000 do
        let n = rng.Next(1, 97)
        let job = CountingJob(n, -1)
        pool.Run(job, n)
        Assert.All(job.Hits, fun h -> Assert.Equal(1, h))

[<Fact>]
let ``worker pool surfaces chunk failures and stays usable`` () =
    use pool = new CpuWorkerPool(4)
    let failing = CountingJob(64, 17)
    let e = Assert.Throws<AggregateException>(fun () -> pool.Run(failing, 64))
    Assert.IsType<InvalidOperationException>(e.InnerException) |> ignore
    Assert.All(failing.Hits, fun h -> Assert.Equal(1, h))
    let next = CountingJob(64, -1)
    pool.Run(next, 64)
    Assert.All(next.Hits, fun h -> Assert.Equal(1, h))

/// A job whose chunks wait until it is released, recording when its first chunk ran.
type private HeldJob(name: string, order: Collections.Concurrent.ConcurrentQueue<string>) =
    let release = new Threading.ManualResetEventSlim(false)
    let mutable started = 0
    member _.Release() = release.Set()
    member _.Started = Threading.Volatile.Read(&started) = 1
    interface IChunkJob with
        member _.Execute _ =
            if Threading.Interlocked.Exchange(&started, 1) = 0 then order.Enqueue name
            release.Wait()

/// A broken admission or pool protocol deadlocks: each of these tests runs within a bounded wait.
let private within = Llama3.Tests.TestWaits.within

let private waitUntil (what: string) (condition: unit -> bool) =
    let sw = Diagnostics.Stopwatch.StartNew()
    while not (condition ()) do
        if sw.Elapsed > TimeSpan.FromSeconds 20.0 then failwith $"timed out waiting for %s{what}"
        Threading.Thread.Sleep 1

[<Fact>]
let ``callers sharing a pool are admitted one job at a time, the highest priority first`` () =
  within "admission" (fun () ->
    use pool = new CpuWorkerPool(4)
    let order = Collections.Concurrent.ConcurrentQueue<string>()
    let holder = HeldJob("holder", order)
    let background = HeldJob("background", order)
    let normal = HeldJob("normal", order)
    let interactive = HeldJob("interactive", order)
    let run (job: HeldJob) (priority: CpuPriority) =
        Threading.Tasks.Task.Run(fun () ->
            use _ = CpuPriorityScope.Enter priority
            pool.Run(job, 8))
    let h = run holder CpuPriority.Normal
    waitUntil "the holder" (fun () -> holder.Started)
    // Queued lowest first: admission must still go highest first.
    let b = run background CpuPriority.Background
    waitUntil "the background waiter" (fun () -> pool.Waiting CpuPriority.Background = 1)
    let n = run normal CpuPriority.Normal
    waitUntil "the normal waiter" (fun () -> pool.Waiting CpuPriority.Normal = 1)
    let i = run interactive CpuPriority.Interactive
    waitUntil "the interactive waiter" (fun () -> pool.Waiting CpuPriority.Interactive = 1)
    for job in [ holder; interactive; normal; background ] do job.Release()
    // Within the test's own bound, so that this wait names what hung.
    Llama3.Tests.TestWaits.forTasksWithin (TimeSpan.FromSeconds 30.0) "the queued jobs" [| h; b; n; i |]
    Assert.Equal<string[]>([| "holder"; "interactive"; "normal"; "background" |], order.ToArray())
    for p in [ CpuPriority.Interactive; CpuPriority.Normal; CpuPriority.Background ] do Assert.Equal(0, pool.Waiting p))

[<Fact>]
let ``many callers share one pool: every chunk runs once, failures release the pool, nesting is refused`` () =
  within "sharing" (fun () ->
    use pool = new CpuWorkerPool(max 2 (min 8 Environment.ProcessorCount))
    // At most one job runs at a time: a job that finds another running records it.
    let mutable inside = 0
    let mutable overlaps = 0
    let callers =
        [| for c in 0 .. 5 ->
            Threading.Tasks.Task.Run(fun () ->
                use _ = CpuPriorityScope.Enter(enum<CpuPriority> (c % 3))
                let rng = Random c
                for k in 1 .. 400 do
                    let n = rng.Next(2, 64)
                    if k % 97 = 0 then
                        let failing = CountingJob(n, n / 2)
                        Assert.Throws<AggregateException>(fun () -> pool.Run(failing, n)) |> ignore
                    else
                        let job = CountingJob(n, -1)
                        let probe =
                            { new IChunkJob with
                                member _.Execute c =
                                    if c = 0 then
                                        if Threading.Interlocked.Increment(&inside) > 1 then Threading.Interlocked.Increment(&overlaps) |> ignore
                                        Threading.Thread.SpinWait 2000
                                        Threading.Interlocked.Decrement(&inside) |> ignore
                                    (job :> IChunkJob).Execute c }
                        pool.Run(probe, n)
                        Assert.All(job.Hits, fun hit -> Assert.Equal(1, hit))) |]
    Threading.Tasks.Task.WaitAll callers
    Assert.Equal(0, overlaps)
    // A chunk that runs a job on its own pool is refused, and the pool stays usable.
    let nested = { new IChunkJob with member _.Execute _ = pool.Run(CountingJob(4, -1), 4) }
    let e = Assert.Throws<AggregateException>(fun () -> pool.Run(nested, 4))
    Assert.IsType<InvalidOperationException>(e.InnerException) |> ignore
    let after = CountingJob(16, -1)
    pool.Run(after, 16)
    Assert.All(after.Hits, fun hit -> Assert.Equal(1, hit)))

[<Fact>]
let ``priority scopes nest and restore, loans are counted, and the host pool grows on demand`` () =
    Assert.Equal(CpuPriority.Normal, CpuPriorityScope.Current)
    do
        use _ = CpuPriorityScope.Enter CpuPriority.Background
        Assert.Equal(CpuPriority.Background, CpuPriorityScope.Current)
        do
            use _ = CpuPriorityScope.Enter CpuPriority.Interactive
            Assert.Equal(CpuPriority.Interactive, CpuPriorityScope.Current)
        Assert.Equal(CpuPriority.Background, CpuPriorityScope.Current)
    Assert.Equal(CpuPriority.Normal, CpuPriorityScope.Current)
    Assert.Same(CpuWorkerPool.Host, CpuWorkerPool.Host)
    CpuWorkerPool.Host.Reserve 3
    Assert.True(CpuWorkerPool.Host.Threads >= 3)
    // Priorities that are not CpuPriority values are refused.
    Assert.Throws<ArgumentException>(fun () -> CpuPriorityScope.Enter(enum<CpuPriority> 7) |> ignore) |> ignore
    Assert.Throws<ArgumentException>(fun () -> PriorityCell(CpuPriority.Normal).Lend(enum<CpuPriority> -1)) |> ignore
    // Loans are counted: returning one keeps the others; a loan never made cannot be returned.
    let cell = PriorityCell CpuPriority.Background
    cell.Lend CpuPriority.Normal
    cell.Lend CpuPriority.Interactive
    cell.Lend CpuPriority.Interactive
    Assert.Equal(CpuPriority.Interactive, cell.Priority)
    cell.Return CpuPriority.Interactive
    Assert.Equal(CpuPriority.Interactive, cell.Priority)
    cell.Return CpuPriority.Interactive
    Assert.Equal(CpuPriority.Normal, cell.Priority)
    cell.Return CpuPriority.Normal
    Assert.Equal(CpuPriority.Background, cell.Priority)
    Assert.Throws<InvalidOperationException>(fun () -> cell.Return CpuPriority.Normal) |> ignore
    Assert.Equal(CpuPriority.Background, cell.Priority)
    // A lock refuses reentry.
    let reentrant = PriorityLock()
    Assert.Throws<InvalidOperationException>(fun () -> reentrant.Run(fun () -> reentrant.Run(fun () -> ()))) |> ignore
    reentrant.Run(fun () -> ())

/// Runs a held job at a priority on a thread of its own, recording the order of admission.
let private runHeld (pool: CpuWorkerPool) (job: HeldJob) (cell: PriorityCell) =
    let t = Threading.Thread(fun () ->
        try
            use _ = CpuPriorityScope.Enter cell
            pool.Run(job, 8)
        with :? Threading.ThreadInterruptedException -> ())
    t.IsBackground <- true
    t.Start()
    t

[<Fact>]
let ``callers of one priority are admitted in arrival order, and a returning caller does not jump the queue`` () =
  within "fifo" (fun () ->
    use pool = new CpuWorkerPool(4, TimeSpan.Zero)
    let order = Collections.Concurrent.ConcurrentQueue<string>()
    let holder = HeldJob("holder", order)
    let again = HeldJob("holder again", order)
    let jobs = [| for n in [ "a"; "b"; "c" ] -> HeldJob(n, order) |]
    let holderThread =
        Threading.Thread(fun () ->
            pool.Run(holder, 8)
            pool.Run(again, 8))
    holderThread.IsBackground <- true
    holderThread.Start()
    waitUntil "the holder" (fun () -> holder.Started)
    let threads =
        [| for k in 0 .. 2 ->
            let t = runHeld pool jobs.[k] (PriorityCell CpuPriority.Normal)
            waitUntil $"waiter %d{k}" (fun () -> pool.Waiting CpuPriority.Normal = k + 1)
            t |]
    holder.Release()
    for j in jobs do j.Release()
    again.Release()
    holderThread.Join()
    for t in threads do t.Join()
    Assert.Equal<string[]>([| "holder"; "a"; "b"; "c"; "holder again" |], order.ToArray()))

[<Fact>]
let ``a waiter whose priority is raised moves ahead, and an interrupted waiter lets the next one go`` () =
  within "raise" (fun () ->
    use pool = new CpuWorkerPool(4, TimeSpan.Zero)
    let order = Collections.Concurrent.ConcurrentQueue<string>()
    let holder = HeldJob("holder", order)
    let background = HeldJob("background", order)
    let normal = HeldJob("normal", order)
    let doomed = HeldJob("doomed", order)
    let h = runHeld pool holder (PriorityCell CpuPriority.Normal)
    waitUntil "the holder" (fun () -> holder.Started)
    let lifted = PriorityCell CpuPriority.Background
    let b = runHeld pool background lifted
    waitUntil "the background waiter" (fun () -> pool.Waiting CpuPriority.Background = 1)
    let d = runHeld pool doomed (PriorityCell CpuPriority.Normal)
    waitUntil "the doomed waiter" (fun () -> pool.Waiting CpuPriority.Normal = 1)
    let n = runHeld pool normal (PriorityCell CpuPriority.Normal)
    waitUntil "the normal waiter" (fun () -> pool.Waiting CpuPriority.Normal = 2)
    // A turn waiting for the background job lends it its priority.
    lifted.Lend CpuPriority.Interactive
    Assert.Equal(CpuPriority.Interactive, lifted.Priority)
    waitUntil "the move" (fun () -> pool.Waiting CpuPriority.Interactive = 1 && pool.Waiting CpuPriority.Background = 0)
    // The doomed waiter is interrupted while it waits: it leaves its queue.
    d.Interrupt()
    waitUntil "the interrupted waiter to leave" (fun () -> pool.Waiting CpuPriority.Normal = 1)
    for j in [ holder; background; normal; doomed ] do j.Release()
    for t in [ h; b; d; n ] do t.Join()
    Assert.Equal<string[]>([| "holder"; "background"; "normal" |], order.ToArray())
    lifted.Return CpuPriority.Interactive
    Assert.Equal(CpuPriority.Background, lifted.Priority))

[<Fact>]
let ``after a job, lower priorities wait for the reservation unless the caller returns`` () =
  within "reservation" (fun () ->
    use pool = new CpuWorkerPool(4, TimeSpan.FromSeconds 2.0)
    let order = Collections.Concurrent.ConcurrentQueue<string>()
    let first = HeldJob("interactive", order)
    let again = HeldJob("interactive again", order)
    let background = HeldJob("background", order)
    let mutable backgroundAdmitted = 0L
    let turn =
        Threading.Thread(fun () ->
            use _ = CpuPriorityScope.Enter CpuPriority.Interactive
            pool.Run(first, 8)
            pool.Run(again, 8))
    turn.IsBackground <- true
    turn.Start()
    waitUntil "the turn" (fun () -> first.Started)
    let b = runHeld pool background (PriorityCell CpuPriority.Background)
    waitUntil "the background waiter" (fun () -> pool.Waiting CpuPriority.Background = 1)
    first.Release()
    // The turn's next kernel goes before the background one, inside the reservation.
    waitUntil "the turn's next kernel" (fun () -> again.Started)
    let lapse = Diagnostics.Stopwatch.StartNew()
    again.Release()
    waitUntil "the background job" (fun () -> background.Started)
    backgroundAdmitted <- lapse.ElapsedMilliseconds
    background.Release()
    turn.Join()
    b.Join()
    Assert.Equal<string[]>([| "interactive"; "interactive again"; "background" |], order.ToArray())
    // With nobody of a higher priority left, the background waited out the reservation.
    Assert.True(backgroundAdmitted >= 1500L, $"admitted after %d{backgroundAdmitted} ms"))

[<Fact>]
let ``a turn waiting for a lock that background work holds lends it its priority`` () =
  within "inheritance" (fun () ->
    use pool = new CpuWorkerPool(4, TimeSpan.Zero)
    let order = Collections.Concurrent.ConcurrentQueue<string>()
    let shared = PriorityLock()
    let holder = HeldJob("holder", order)
    let background = HeldJob("background", order)
    let normal = HeldJob("normal", order)
    let h = runHeld pool holder (PriorityCell CpuPriority.Normal)
    waitUntil "the holder" (fun () -> holder.Started)
    let backgroundCell = PriorityCell CpuPriority.Background
    let b =
        Threading.Thread(fun () ->
            use _ = CpuPriorityScope.Enter backgroundCell
            shared.Run(fun () -> pool.Run(background, 8)))
    b.IsBackground <- true
    b.Start()
    waitUntil "the background waiter" (fun () -> pool.Waiting CpuPriority.Background = 1)
    let n = runHeld pool normal (PriorityCell CpuPriority.Normal)
    waitUntil "the normal waiter" (fun () -> pool.Waiting CpuPriority.Normal = 1)
    let turnGotLock = new Threading.ManualResetEventSlim(false)
    let turn =
        Threading.Thread(fun () ->
            use _ = CpuPriorityScope.Enter CpuPriority.Interactive
            shared.Run(fun () -> turnGotLock.Set()))
    turn.IsBackground <- true
    turn.Start()
    // The turn waits for the lock: the holder now waits for the pool at the turn's priority.
    waitUntil "the raise" (fun () -> pool.Waiting CpuPriority.Interactive = 1)
    Assert.Equal(CpuPriority.Interactive, backgroundCell.Priority)
    for j in [ holder; background; normal ] do j.Release()
    for t in [ h; b; n; turn ] do t.Join()
    Assert.True(turnGotLock.IsSet)
    Assert.Equal<string[]>([| "holder"; "background"; "normal" |], order.ToArray())
    // Leaving the lock drops the lent priority.
    Assert.Equal(CpuPriority.Background, backgroundCell.Priority))

[<Fact>]
let ``a loan to a thread waiting for a lock passes on to the lock's holder`` () =
  within "transitive" (fun () ->
    use pool = new CpuWorkerPool(4, TimeSpan.Zero)
    let order = Collections.Concurrent.ConcurrentQueue<string>()
    let shared = PriorityLock()
    let holder = HeldJob("holder", order)
    let deep = HeldJob("deep", order)
    let normal = HeldJob("normal", order)
    let h = runHeld pool holder (PriorityCell CpuPriority.Normal)
    waitUntil "the holder" (fun () -> holder.Started)
    // C2 holds the lock and waits for the pool at Background.
    let c2 = PriorityCell CpuPriority.Background
    let t2 = Threading.Thread(fun () -> (use _ = CpuPriorityScope.Enter c2 in shared.Run(fun () -> pool.Run(deep, 8))))
    t2.IsBackground <- true
    t2.Start()
    waitUntil "C2 queued" (fun () -> pool.Waiting CpuPriority.Background = 1)
    let n = runHeld pool normal (PriorityCell CpuPriority.Normal)
    waitUntil "the normal waiter" (fun () -> pool.Waiting CpuPriority.Normal = 1)
    // C1 waits for the lock at Background, then a turn lends C1 its priority: C2 gets it too.
    let c1 = PriorityCell CpuPriority.Background
    let t1 = Threading.Thread(fun () -> (use _ = CpuPriorityScope.Enter c1 in shared.Run(fun () -> ())))
    t1.IsBackground <- true
    t1.Start()
    waitUntil "C1 blocked" (fun () -> not (isNull (box c1)) && t1.ThreadState.HasFlag Threading.ThreadState.WaitSleepJoin)
    Threading.Thread.Sleep 20
    c1.Lend CpuPriority.Interactive
    waitUntil "C2 raised" (fun () -> pool.Waiting CpuPriority.Interactive = 1)
    for j in [ holder; deep; normal ] do j.Release()
    for t in [ h; t2; n; t1 ] do t.Join()
    c1.Return CpuPriority.Interactive
    Assert.Equal<string[]>([| "holder"; "deep"; "normal" |], order.ToArray())
    Assert.Equal(CpuPriority.Background, c2.Priority)
    Assert.Equal(CpuPriority.Background, c1.Priority))

[<Fact>]
let ``turns and background work alternating across short reservations never stall`` () =
  within "alternation" (fun () ->
    // Reservations of 30 us: background waiters keep landing at the edge of the window, where a
    // wait decided in two steps could sleep with nothing admitted.
    use pool = new CpuWorkerPool(4, TimeSpan.FromTicks 300L)
    let mutable finished = 0
    let caller (priority: CpuPriority) (jobs: int) =
        Threading.Tasks.Task.Run(fun () ->
            use _ = CpuPriorityScope.Enter priority
            for _ in 1 .. jobs do
                let job = CountingJob(6, -1)
                pool.Run(job, 6)
                Assert.All(job.Hits, fun hit -> Assert.Equal(1, hit))
            Threading.Interlocked.Increment(&finished) |> ignore)
    let callers =
        [| caller CpuPriority.Interactive 3000
           caller CpuPriority.Background 3000
           caller CpuPriority.Background 3000
           caller CpuPriority.Normal 2000 |]
    Threading.Tasks.Task.WaitAll callers
    Assert.Equal(4, finished)
    for p in [ CpuPriority.Interactive; CpuPriority.Normal; CpuPriority.Background ] do Assert.Equal(0, pool.Waiting p))

[<Fact>]
let ``a holder that leaves and comes back while a turn waits gets the turn's loan again`` () =
  within "tenure" (fun () ->
    // Monitor does not promise who gets the lock after the first hold; whenever the holder comes
    // back first, the still waiting turn must lend it its priority again.
    let mutable returnedFirst = 0
    for _ in 1 .. 40 do
        let shared = PriorityLock()
        let holderCell = PriorityCell CpuPriority.Background
        let firstHold = new Threading.ManualResetEventSlim(false)
        let leaveFirst = new Threading.ManualResetEventSlim(false)
        let mutable turnDone = 0
        let mutable lentInSecond = true
        let holder =
            Threading.Thread(fun () ->
                use _ = CpuPriorityScope.Enter holderCell
                shared.Run(fun () ->
                    firstHold.Set()
                    leaveFirst.Wait())
                shared.Run(fun () ->
                    if Threading.Volatile.Read(&turnDone) = 0 then
                        Threading.Interlocked.Increment(&returnedFirst) |> ignore
                        let sw = Diagnostics.Stopwatch.StartNew()
                        while holderCell.Priority <> CpuPriority.Interactive && sw.ElapsedMilliseconds < 2000L do
                            Threading.Thread.Sleep 1
                        lentInSecond <- holderCell.Priority = CpuPriority.Interactive))
        holder.IsBackground <- true
        holder.Start()
        firstHold.Wait()
        let turn =
            Threading.Thread(fun () ->
                use _ = CpuPriorityScope.Enter CpuPriority.Interactive
                shared.Run(fun () -> Threading.Volatile.Write(&turnDone, 1)))
        turn.IsBackground <- true
        turn.Start()
        waitUntil "the first loan" (fun () -> holderCell.Priority = CpuPriority.Interactive)
        leaveFirst.Set()
        holder.Join()
        turn.Join()
        Assert.True(lentInSecond, "the returning holder ran without the waiting turn's loan")
        Assert.Equal(CpuPriority.Background, holderCell.Priority)
    Assert.True(returnedFirst > 0, "the holder never came back before the turn"))

[<Fact>]
let ``chunk claims split by node, prefer the node's own range, steal the rest, each chunk once`` () =
    let claims = ChunkClaims(2)
    claims.Reset(100, [| 3; 1 |])
    // Node 1 owns 75 .. 99, then steals node 0's range from its start.
    Assert.Equal<int[]>([| 75 .. 99 |], Array.init 25 (fun _ -> claims.Claim 1))
    Assert.Equal(0, claims.Claim 1)
    Assert.Equal(1, claims.Claim 0)
    let rest = [| for _ in 1 .. 98 -> claims.Claim 0 |]
    Assert.Equal<int[]>(Array.append [| 2 .. 74 |] (Array.create 25 -1), rest)
    // All-zero weights share equally; fewer chunks than nodes; none at all; an unknown node.
    let three = ChunkClaims(3)
    three.Reset(9, [| 0; 0; 0 |])
    Assert.Equal<int[]>([| 3; 4; 5 |], Array.init 3 (fun _ -> three.Claim 1))
    // Two chunks over three nodes: node 0 gets none, node 1 chunk 0, node 2 chunk 1; node 2 takes
    // its own, then steals node 1's.
    three.Reset(2, [| 1; 1; 1 |])
    Assert.Equal<int[]>([| 1; 0; -1 |], Array.init 3 (fun _ -> three.Claim 2))
    three.Reset(0, [| 1; 1; 1 |])
    Assert.Equal(-1, three.Claim 0)
    three.Reset(4, [| 1; 1; 2 |])
    Assert.Equal(0, three.Claim 7)
    Assert.Throws<ArgumentException>(fun () -> three.Reset(4, [| 1; 1 |])) |> ignore
    Assert.Throws<ArgumentException>(fun () -> three.Reset(4, [| 1; -1; 1 |])) |> ignore
    // Concurrent claimers of every node: every chunk exactly once.
    let racing = ChunkClaims(4)
    for round in 1 .. 50 do
        let count = 1000 + round
        racing.Reset(count, [| 1; 2; 3; 4 |])
        let hits = Array.zeroCreate<int> count
        let workers =
            [| for t in 0 .. 7 ->
                Threading.Tasks.Task.Run(fun () ->
                    let mutable c = racing.Claim(t % 4)
                    while c >= 0 do
                        Threading.Interlocked.Increment(&hits.[c]) |> ignore
                        c <- racing.Claim(t % 4)) |]
        Llama3.Tests.TestWaits.forTasks "the racing claims" workers
        Assert.All(hits, fun h -> Assert.Equal(1, h))

[<Fact>]
let ``a pool of several nodes runs every chunk once across thousands of jobs`` () =
  within "nodes" (fun () ->
    for nodes in [ 2; 3 ] do
        use pool = new CpuWorkerPool(6, TimeSpan.Zero, nodes, (fun i -> struct (i % nodes, Array.empty)), (fun _ -> nodes - 1))
        let rng = Random nodes
        for k in 1 .. 2000 do
            let n = rng.Next(1, 97)
            if k % 211 = 0 then
                let failing = CountingJob(n, n / 2)
                if n > 1 then Assert.Throws<AggregateException>(fun () -> pool.Run(failing, n)) |> ignore
            else
                let job = CountingJob(n, -1)
                pool.Run(job, n, rng.Next(1, 8))
                Assert.All(job.Hits, fun h -> Assert.Equal(1, h)))

[<Fact>]
let ``workers spread over nodes in proportion to their cores`` () =
    let spread = CpuTopology.NodeSpread([| 16; 1 |])
    let nodes = Array.init 34 spread.NodeOf
    // 32 workers on the node of 16 cores, 2 on the node of one: two per core on each.
    Assert.Equal(32, nodes |> Array.filter ((=) 0) |> Array.length)
    Assert.Equal(2, nodes |> Array.filter ((=) 1) |> Array.length)
    let even = CpuTopology.NodeSpread([| 4; 4; 4 |])
    Assert.Equal<int[]>([| 0; 1; 2; 0; 1; 2 |], Array.init 6 even.NodeOf)
    // Asking again, or out of order, gives the same node.
    Assert.Equal(nodes.[5], spread.NodeOf 5)
    let uneven = CpuTopology.NodeSpread([| 2; 6 |])
    let counts = Array.init 8 uneven.NodeOf |> Array.countBy id |> Map.ofArray
    Assert.Equal(2, counts.[0])
    Assert.Equal(6, counts.[1])
    Assert.Throws<ArgumentException>(fun () -> CpuTopology.NodeSpread([| 2; 0 |]) |> ignore) |> ignore
    Assert.Throws<ArgumentException>(fun () -> CpuTopology.NodeSpread([||]) |> ignore) |> ignore

[<Fact>]
let ``NUMA nodes are read from sysfs as one CPU per allowed physical core`` () =
    let root = IO.Directory.CreateTempSubdirectory("llama3-sysfs-").FullName
    try
        let write (path: string) (text: string) =
            let full = IO.Path.Combine(root, path)
            IO.Directory.CreateDirectory(IO.Path.GetDirectoryName full) |> ignore
            IO.File.WriteAllText(full, text)
        write "devices/system/node/node0/cpulist" "0-3\n"
        write "devices/system/node/node1/cpulist" "4-7\n"
        write "devices/system/node/node2/cpulist" "\n"
        write "devices/system/node/online" "0-2\n"
        for cpu in 0 .. 7 do
            let first = cpu &&& ~~~1
            write $"devices/system/cpu/cpu%d{cpu}/topology/core_cpus_list" $"%d{first}-%d{first + 1}\n"
        let all = CpuTopology.readNodes root None
        Assert.Equal<int[]>([| 0; 1 |], all |> Array.map _.Id)
        Assert.Equal<int[]>([| 0; 2 |], all.[0].Cores)
        Assert.Equal<int[]>([| 4; 6 |], all.[1].Cores)
        Assert.Equal<int[]>([| 0 .. 3 |], all.[0].Cpus)
        // Only CPUs the process may use count; a core whose first sibling is not allowed is kept
        // through its allowed sibling.
        let some = CpuTopology.readNodes root (Some(set [ 0; 1; 2; 5 ]))
        Assert.Equal<int[]>([| 0; 2 |], some.[0].Cores)
        Assert.Equal<int[]>([| 5 |], some.[1].Cores)
        Assert.Equal<int[]>([| 5 |], some.[1].Cpus)
        let seconds = CpuTopology.readNodes root (Some(set [ 1; 3; 5; 7 ]))
        Assert.Equal<int[]>([| 1; 3 |], seconds.[0].Cores)
        Assert.Equal<int[]>([| 5; 7 |], seconds.[1].Cores)
        Assert.Empty(CpuTopology.readNodes (IO.Path.Combine(root, "missing")) None)
        Assert.True(CpuTopology.nodes.Value.Length >= 1)
    finally
        IO.Directory.Delete(root, true)

[<Fact>]
let ``an affinity mask selects one CPU, and pinning moves the thread there`` () =
    Assert.Equal<byte[]>([| 1uy; 0uy; 0uy; 0uy; 0uy; 0uy; 0uy; 0uy |], CpuAffinity.mask [| 0 |])
    Assert.Equal<byte[]>([| 0uy; 2uy; 0uy; 0uy; 0uy; 0uy; 0uy; 0uy |], CpuAffinity.mask [| 9 |])
    Assert.Equal<byte[]>([| 0b1001_0001uy; 2uy; 0uy; 0uy; 0uy; 0uy; 0uy; 0uy |], CpuAffinity.mask [| 0; 4; 7; 9 |])
    let wide = CpuAffinity.mask [| 64 |]
    Assert.Equal(16, wide.Length)
    Assert.Equal(1uy, wide.[8])
    Assert.Throws<ArgumentException>(fun () -> CpuAffinity.mask [| -1 |] |> ignore) |> ignore
    Assert.Throws<ArgumentException>(fun () -> CpuAffinity.mask [||] |> ignore) |> ignore
    if OperatingSystem.IsLinux() then
        let target = CpuTopology.nodes.Value.[0].Cores |> Array.tryLast
        match target with
        | Some cpu ->
            let mutable landed = -1
            let mutable pinned = false
            let t =
                Threading.Thread(fun () ->
                    pinned <- CpuAffinity.pin [| cpu |]
                    if pinned then
                        Threading.Thread.Sleep 5
                        landed <- Threading.Thread.GetCurrentProcessorId())
            t.IsBackground <- true
            t.Start()
            Llama3.Tests.TestWaits.forThread "the pinned thread" t
            // Where the system refuses pinning (a seccomp profile), there is nothing to check.
            if pinned then Assert.Equal(cpu, landed)
        | None -> ()

[<Fact>]
let ``a job uses at most its participants`` () =
  within "participants" (fun () ->
    use pool = new CpuWorkerPool(6)
    for participants in [ 2; 3; 6; 9 ] do
        let threadsSeen = Collections.Concurrent.ConcurrentDictionary<int, bool>()
        let job =
            { new IChunkJob with
                member _.Execute _ =
                    threadsSeen.[Environment.CurrentManagedThreadId] <- true
                    Threading.Thread.SpinWait 20000 }
        pool.Run(job, 64, participants)
        Assert.True(threadsSeen.Count <= min participants 6, $"%d{threadsSeen.Count} threads for %d{participants} participants"))

[<Fact>]
let ``MoE routing ignores NaN logits and never yields NaN weights`` () =
    let experts = Array.zeroCreate<int> 2
    let weights = Array.zeroCreate<float32> 2
    MoeRouting.select (ReadOnlySpan<float32>([| nanf; 1.0f; 2.0f; nanf |])) true (Span experts) (Span weights)
    Assert.Equal<int[]>([| 2; 1 |], experts)
    Assert.True(weights |> Array.forall Single.IsFinite)
    Assert.Equal(1.0f, Array.sum weights, 5)
    MoeRouting.select (ReadOnlySpan<float32>([| nanf; nanf; nanf |])) true (Span experts) (Span weights)
    Assert.Equal<int[]>([| 0; 1 |], experts)
    TestSupport.assertSameBits "uniform weights" [| 0.5f; 0.5f |] weights
    // Infinite logits take the softmax's limit: they share the probability, the rest get none.
    let infinite = [| infinityf; 0.0f; infinityf; 1.0f |]
    let three = Array.zeroCreate<int> 3
    let threeWeights = Array.zeroCreate<float32> 3
    MoeRouting.select (ReadOnlySpan<float32> infinite) false (Span three) (Span threeWeights)
    Assert.Equal<int[]>([| 0; 2; 3 |], three)
    TestSupport.assertSameBits "infinite logits" [| 0.5f; 0.5f; 0.0f |] threeWeights
    let one = Array.zeroCreate<int> 1
    let oneWeight = Array.zeroCreate<float32> 1
    MoeRouting.select (ReadOnlySpan<float32> infinite) false (Span one) (Span oneWeight)
    TestSupport.assertSameBits "one of two infinite logits holds half" [| 0.5f |] oneWeight
    MoeRouting.select (ReadOnlySpan<float32> infinite) true (Span one) (Span oneWeight)
    TestSupport.assertSameBits "normalized" [| 1.0f |] oneWeight


/// Records, in order, what a dispatch hands to the device: each slot's expert with its gather and
/// scatter entries, and each run.
type private RecordingChunk(dispatch: ExpertDispatch) =
    member val Events = Collections.Generic.List<string>()
    interface IExpertChunk with
        member this.Assign(slot, expert, n) =
            this.Events.Add $"assign %d{slot} %d{expert} %A{Array.sub dispatch.Gather.[slot] 0 n} %A{Array.sub dispatch.Scatter.[slot] 0 n}"
        member this.Run used = this.Events.Add $"run %d{used}"

/// The events a dispatch must give: experts with entries in expert order, each the next slot with
/// its entries (rows in order) and its rows, a run after every `ranks` slots and after the last.
let private expectedEvents (chosen: int[]) (rows: int) (ranks: int) (experts: int) =
    [ let mutable slot = 0
      for e in 0 .. experts - 1 do
          let entries = [| for i in 0 .. rows * ranks - 1 do if chosen.[i] = e then yield i |]
          if entries.Length > 0 then
              yield $"assign %d{slot} %d{e} %A{entries |> Array.map (fun i -> i / ranks)} %A{entries}"
              slot <- slot + 1
              if slot = ranks then
                  yield $"run %d{ranks}"
                  slot <- 0
      if slot > 0 then yield $"run %d{slot}" ]

/// The dispatch groups every (row, rank) entry by expert, rows in order within an expert, gives
/// the experts with entries their slots in expert order, runs each chunk of `ranks` slots before
/// the next is assigned and the last partial one (none after a whole last chunk), runs nothing for
/// no rows, takes its full row count, resets its counts between steps, and refuses an expert
/// outside the count, too many rows and too few chosen experts.
[<Fact>]
let ``expert dispatch groups entries by expert in chunks of slots`` () =
    let rng = Random 21
    let ranks, experts = 3, 11
    let dispatch = ExpertDispatch(64, ranks, experts)
    let check (chosen: int[]) (rows: int) =
        let chunk = RecordingChunk dispatch
        dispatch.Run(chosen, rows, chunk)
        Assert.Equal<string list>(expectedEvents chosen rows ranks experts, List.ofSeq chunk.Events)
    // Distinct experts per row, all 11 used (a partial last chunk).
    let distinct rows (pool: int[]) = Array.init rows (fun _ -> pool |> Array.sortBy (fun _ -> rng.Next()) |> Array.take ranks) |> Array.concat
    check (distinct 40 [| 0 .. experts - 1 |]) 40
    // Six experts used: two whole chunks, no partial one; then a full step of 64 rows.
    check (distinct 30 [| 1; 2; 4; 5; 7; 9 |]) 30
    check (distinct 64 [| 0 .. experts - 1 |]) 64
    check [||] 0
    Assert.Throws<ArgumentOutOfRangeException>(fun () -> dispatch.Run([| 0; 1; experts |], 1, RecordingChunk dispatch)) |> ignore
    Assert.Throws<ArgumentOutOfRangeException>(fun () -> dispatch.Run(Array.zeroCreate (65 * ranks), 65, RecordingChunk dispatch)) |> ignore
    Assert.Throws<ArgumentException>(fun () -> dispatch.Run([| 0; 1 |], 1, RecordingChunk dispatch)) |> ignore

/// Sigmoid routing with a selection bias: probabilities in place, the bias deciding the order
/// (not the weights), ties to the lower index, NaN below every number, weights normalized over
/// the chosen and scaled.
[<Fact>]
let ``biased sigmoid routing chooses by probability plus bias and weighs by probability`` () =
    let logits = [| 0.0f; 2.0f; nanf; -1.0f; 2.0f |]
    let bias = [| 3.0f; 0.0f; 9.0f; 0.0f; 0.0f |]
    let experts = Array.zeroCreate<int> 3
    let weights = Array.zeroCreate<float32> 3
    // Scratch left as a previous row would leave it: every expert taken, stale selections.
    MoeRouting.selectBiased (Span logits) (ReadOnlySpan bias) 2.0f (Span(Array.create 5 99.0f)) (Span(Array.create 5 true)) (Span experts) (Span weights)
    Assert.Equal<int[]>([| 0; 1; 4 |], experts)
    let p x = 1.0f / (1.0f + MathF.Exp(-x))
    Assert.Equal(p 2.0f, logits.[1])
    let sum = p 0.0f + p 2.0f + p 2.0f
    TestSupport.assertSameBits "routing weights" [| p 0.0f / (sum + 1e-20f) * 2.0f; p 2.0f / (sum + 1e-20f) * 2.0f; p 2.0f / (sum + 1e-20f) * 2.0f |] weights

/// Matrix products split over weight rows and, for narrow weights, over activation rows too: every
/// output equals the single-row dot product, alone and next to a wide weight in one batch, with
/// the exact and the integer paths.
[<Theory; InlineData(false); InlineData(true)>]
let ``matrix products split over activation rows equal the single-row dots`` (quantized: bool) =
    let rng = Random 41
    use backend = new CpuBackend({ CpuOptions.Default with Threads = 4; QuantizedActivations = quantized })
    let b = backend :> IComputeBackend
    // 63 rows: groups of 1 to 3 rows at tile ends. The wide product (16384 columns) gets weight
    // tiles smaller than its chunks on any realistic L2, so the tile loops run too.
    let rows = 63
    let cols = 16384
    let narrow = randomTensor rng GgmlType.Q8_0 8 cols
    let wide = randomTensor rng GgmlType.Q8_0 256 cols
    let x = randomVector rng (rows * cols)
    // Dominant outliers in some rows (the same channels, as an attention sink), so the outlier
    // correction runs through the single-row and the multi-row paths alike.
    for t in 0 .. rows - 1 do
        if t % 3 = 0 then
            x.[t * cols + 100] <- 500.0f
            x.[t * cols + 7000] <- -350.0f
    use xb = b.Allocate(rows, cols)
    b.Upload(x, xb, rows)
    use narrowW = b.LoadWeight narrow
    use wideW = b.LoadWeight wide
    let expected (w: HostTensor) =
        let k = backend.Kernels
        let scratch = Array.zeroCreate<float32> 512
        Array.init (rows * w.Rows) (fun i ->
            let t = i / w.Rows
            let r = i % w.Rows
            let row = ReadOnlySpan<float32>(x, t * cols, cols)
            let xq =
                if quantized then
                    let q = QuantizedActivations(cols)
                    q.Quantize(row, OutlierPolicy.Default)
                    ValueSome q
                else ValueNone
            CpuKernels.dotRow k w r row xq (Span scratch))
    use alone = b.Allocate(rows, 8)
    b.MatMul(alone, xb, rows, narrowW)
    let aloneOut = Array.zeroCreate<float32> (rows * 8)
    b.Download(alone, aloneOut, rows)
    TestSupport.assertSameBits "narrow product alone" (expected narrow) aloneOut
    use n2 = b.Allocate(rows, 8)
    use w2 = b.Allocate(rows, 256)
    b.MatMulBatch([| xb; xb |], [| n2; w2 |], [| rows; rows |], [| narrowW; wideW |])
    let narrowOut = Array.zeroCreate<float32> (rows * 8)
    let wideOut = Array.zeroCreate<float32> (rows * 256)
    b.Download(n2, narrowOut, rows)
    b.Download(w2, wideOut, rows)
    TestSupport.assertSameBits "narrow product in a batch" (expected narrow) narrowOut
    TestSupport.assertSameBits "wide product in a batch" (expected wide) wideOut

/// The autotuned kernels give the bits of the preferred family (widest vectors available) for the
/// formats whose families sum in different orders (F32, Q4_K, Q6_K), whatever the thread count:
/// no measurement can change a value.
[<Fact>]
let ``autotuning never changes a value`` () =
    let rng = Random 47
    let preferred =
        [ X86Avx512Vnni; X86Avx2; ArmNeon; Portable ]
        |> List.find (fun isa -> SimdKernels.availableWeights () |> List.exists (fun k -> k.Isa = isa))
    let x = randomVector rng (3 * 512)
    let products (options: CpuOptions) =
        use backend = new CpuBackend(options)
        let b = backend :> IComputeBackend
        use xb = b.Allocate(3, 512)
        b.Upload(x, xb, 3)
        [ for t in [ GgmlType.F32; GgmlType.Q4_K; GgmlType.Q6_K; GgmlType.Q8_0; GgmlType.Q5_K ] ->
              use w = b.LoadWeight(randomTensor (Random(int t)) t 40 512)
              use o = b.Allocate(3, 40)
              b.MatMul(o, xb, 3, w)
              let r = Array.zeroCreate<float32> 120
              b.Download(o, r, 3)
              t, r ]
    let reference = products { CpuOptions.Default with Threads = 1; Isa = Some preferred }
    for threads in [ 1; 3; 4 ] do
        let tuned = products { CpuOptions.Default with Threads = threads }
        for (t, expected), (_, actual) in List.zip reference tuned do
            TestSupport.assertSameBits $"%A{t} with %d{threads} threads" expected actual

/// Int8 activations are quantized from the columns the weight consumes only: a row in a wider buffer
/// whose other columns hold stale data (huge values, NaN) gives the bits of the same row in a
/// buffer of the weight's width, alone and in one batch with a product over the whole width.
[<Fact>]
let ``activations are quantized from the columns the weight consumes`` () =
    let rng = Random 43
    use backend = new CpuBackend({ CpuOptions.Default with Threads = 4; QuantizedActivations = true })
    let b = backend :> IComputeBackend
    let rows, cols, wide = 5, 512, 1024
    let narrow = randomTensor rng GgmlType.Q8_0 64 cols
    let full = randomTensor rng GgmlType.Q4_K 32 wide
    let x = randomVector rng (rows * cols)
    // An outlier in every row's consumed columns: stale data past them, if it moved the threshold,
    // would turn its correction off.
    for t in 0 .. rows - 1 do x.[t * cols + 7 + 31 * t] <- 80.0f
    let stale =
        Array.init (rows * wide) (fun i ->
            let t, c = i / wide, i % wide
            if c < cols then x.[t * cols + c] elif c % 7 = 0 then Single.NaN else 1e30f)
    use tight = b.Allocate(rows, cols)
    use wider = b.Allocate(rows, wide)
    b.Upload(x, tight, rows)
    b.Upload(stale, wider, rows)
    use nw = b.LoadWeight narrow
    use fw = b.LoadWeight full
    let product (input: IBuffer) =
        use o = b.Allocate(rows, 64)
        b.MatMul(o, input, rows, nw)
        let r = Array.zeroCreate<float32> (rows * 64)
        b.Download(o, r, rows)
        r
    let expected = product tight
    Assert.True(expected |> Array.forall Single.IsFinite)
    TestSupport.assertSameBits "narrow product over a wider buffer" expected (product wider)
    // Both orders: the full-width product's rows are quantized from its own columns, never shared.
    for narrowFirst in [ true; false ] do
        use o1 = b.Allocate(rows, 64)
        use o2 = b.Allocate(rows, 32)
        if narrowFirst then b.MatMulBatch([| wider; wider |], [| o1; o2 |], [| rows; rows |], [| nw; fw |])
        else b.MatMulBatch([| wider; wider |], [| o2; o1 |], [| rows; rows |], [| fw; nw |])
        let batched = Array.zeroCreate<float32> (rows * 64)
        b.Download(o1, batched, rows)
        TestSupport.assertSameBits $"narrow product next to a full-width one (narrow first: %b{narrowFirst})" expected batched

/// One batch of products over distinct inputs (two quantized formats and a float one), above the
/// parallel threshold so the rows are quantized on the pool, then a larger batch that grows the
/// backend's quantized rows: every output equals the single-row dot of its own input row.
[<Fact>]
let ``a batch over distinct inputs quantizes each input's own rows, also as it grows`` () =
    let rng = Random 47
    use backend = new CpuBackend({ CpuOptions.Default with Threads = 4 })
    let b = backend :> IComputeBackend
    let cols = 4096
    let weights = [| randomTensor rng GgmlType.Q8_0 24 cols; randomTensor rng GgmlType.Q4_K 20 cols; randomTensor rng GgmlType.F32 9 cols |]
    let loaded = weights |> Array.map b.LoadWeight
    let scratch = Array.zeroCreate<float32> 512
    let run (rows: int[]) =
        let xs = rows |> Array.map (fun n -> randomVector rng (n * cols))
        let inputs = Array.init 3 (fun i -> b.Allocate(rows.[i], cols))
        let outputs = Array.init 3 (fun i -> b.Allocate(rows.[i], weights.[i].Rows))
        try
            for i in 0 .. 2 do b.Upload(xs.[i], inputs.[i], rows.[i])
            b.MatMulBatch(inputs, outputs, rows, loaded)
            for i in 0 .. 2 do
                let w = weights.[i]
                let got = Array.zeroCreate<float32> (rows.[i] * w.Rows)
                b.Download(outputs.[i], got, rows.[i])
                for t in 0 .. rows.[i] - 1 do
                    let row = ReadOnlySpan<float32>(xs.[i], t * cols, cols)
                    let xq =
                        if w.Type = GgmlType.F32 then ValueNone
                        else
                            let q = QuantizedActivations(cols)
                            q.Quantize(row, OutlierPolicy.Default)
                            ValueSome q
                    for r in 0 .. w.Rows - 1 do
                        let expected = CpuKernels.dotRow backend.Kernels w r row xq (Span scratch)
                        Assert.True(BitConverter.SingleToInt32Bits expected = BitConverter.SingleToInt32Bits got.[t * w.Rows + r],
                                    $"%A{w.Type} input %d{i}, row %d{t}, output %d{r}: %g{got.[t * w.Rows + r]} vs %g{expected}")
        finally
            for x in inputs do x.Dispose()
            for o in outputs do o.Dispose()
    try
        run [| 40; 23; 7 |]
        run [| 90; 57; 11 |]
    finally
        for w in loaded do w.Dispose()

/// Every ISA, K-quant format and row count: a multi-row integer dot equals the single-row dot of
/// each of its rows bit for bit, over rows of several super-blocks.
[<Fact>]
let ``multi-row integer dots equal the single-row dots on every ISA`` () =
    let rng = Random 77
    for k in SimdKernels.availableWeights () do
        for dtype in [ GgmlType.Q4_K; GgmlType.Q6_K ] do
            let cols = 1024
            let xs =
                Array.init KernelGuards.RowsPerDot (fun _ ->
                    let q = QuantizedActivations(cols)
                    q.Quantize(ReadOnlySpan(randomVector rng cols))
                    q)
            let w = randomTensor rng dtype 3 cols
            for r in 0 .. w.Rows - 1 do
                let row = w.RowSpan r
                let expected = Array.zeroCreate<float32> xs.Length
                for i in 0 .. xs.Length - 1 do
                    expected.[i] <-
                        match dtype with
                        | GgmlType.Q4_K -> k.DotQ4_K(row, cols / 256, xs.[i])
                        | _ -> k.DotQ6_K(row, cols / 256, xs.[i])
                for count in 1 .. KernelGuards.RowsPerDot do
                    for first in 0 .. KernelGuards.RowsPerDot - count do
                        let results = Array.zeroCreate<float32> count
                        match dtype with
                        | GgmlType.Q4_K -> k.DotQ4_KRows(row, cols / 256, xs, first, count, Span results)
                        | _ -> k.DotQ6_KRows(row, cols / 256, xs, first, count, Span results)
                        TestSupport.assertSameBits $"%A{k.Isa} %A{dtype} row %d{r}: %d{count} rows from %d{first}" expected.[first .. first + count - 1] results

/// The Q8_0 panel's definition, computed here from the bytes: from 0, for every block in order,
/// fma(float(the exact integer sum of the block's 32 products), d_w * d_x, acc).
let private q8Definition (weights: byte[]) (offset: int) (blocks: int) (x: QuantizedActivations) =
    let mutable acc = 0.0f
    for b in 0 .. blocks - 1 do
        let o = offset + b * 34
        let d = Numerics.halfToSingle (uint16 weights.[o] ||| (uint16 weights.[o + 1] <<< 8))
        let mutable sum = 0
        for i in 0 .. 31 do sum <- sum + int (sbyte weights.[o + 2 + i]) * int x.Quants.[b * 32 + i]
        acc <- MathF.FusedMultiplyAdd(float32 sum, d * x.Scales.[b], acc)
    acc

/// Q8_0 weight rows of <paramref name="blocks"/> blocks, <paramref name="stride"/> bytes apart:
/// random bytes over the whole int8 range, and rows built against the integer paths' limits
/// (every weight -128, every weight 127, -128 and 127 alternating), with scales of both signs
/// and zero.
let private q8Rows (rng: Random) (rows: int) (blocks: int) (stride: int) =
    let bytes = Array.zeroCreate<byte> (rows * stride)
    rng.NextBytes bytes
    for r in 0 .. rows - 1 do
        for b in 0 .. blocks - 1 do
            let o = r * stride + b * 34
            let scale = if (r + b) % 7 = 6 then 0.0f else float32 (rng.NextDouble() * 0.02 - 0.01)
            let h = Numerics.singleToHalfBits scale
            bytes.[o] <- byte h
            bytes.[o + 1] <- byte (h >>> 8)
            for i in 0 .. 31 do
                match r % 5 with
                | 1 -> bytes.[o + 2 + i] <- 0x80uy
                | 2 -> bytes.[o + 2 + i] <- 0x7Fuy
                | 3 -> bytes.[o + 2 + i] <- (if i % 2 = 0 then 0x80uy else 0x7Fuy)
                | _ -> ()
    bytes

/// Activation rows of <paramref name="cols"/> values: random rows, and rows that quantize to
/// +-127 everywhere (constant magnitude, alternating sign), the extremes the integer paths meet.
let private q8Activations (rng: Random) (count: int) (cols: int) =
    Array.init count (fun i ->
        let x =
            match i % 4 with
            | 1 -> Array.init cols (fun j -> if j % 2 = 0 then -3.0f else 3.0f)
            | 2 -> Array.create cols -1.5f
            | _ -> randomVector rng cols
        let q = QuantizedActivations(cols)
        q.Quantize(ReadOnlySpan x)
        q)

/// Every family's Q8_0 panel gives the definition's bits for every panel height (1 to 16 weight
/// rows), every activation row count (0 to 9, so the AVX-512 groups of four and their remainders,
/// and one row, which takes the decoding chains), activation rows taken from an offset, block
/// counts around the chunks of 16 blocks, rows packed or a stride apart, and the int8 extremes;
/// nothing past count * PanelRows results is written, and the single-row dot is the same value.
[<Fact>]
let ``Q8_0 panels give the definition's bits on every family, height, row count and block count`` () =
    let rng = Random 61
    let families = SimdKernels.availableWeights ()
    for blocks in [ 0; 1; 2; 15; 16; 17; 31; 33; 50 ] do
        let cols = blocks * 32
        let xs = q8Activations rng 12 cols
        for padding in [ 0; 6 ] do
            let stride = blocks * 34 + padding
            let weights = q8Rows rng KernelGuards.PanelRows blocks stride
            let definition = Array.init xs.Length (fun i -> Array.init KernelGuards.PanelRows (fun j -> q8Definition weights (j * stride) blocks xs.[i]))
            for k in families do
                for j in 0 .. KernelGuards.PanelRows - 1 do
                    for i in 0 .. xs.Length - 1 do
                        let single = k.DotQ8_0(ReadOnlySpan(weights, j * stride, blocks * 34), blocks, xs.[i])
                        Assert.True(BitConverter.SingleToInt32Bits single = BitConverter.SingleToInt32Bits definition.[i].[j],
                                    $"%A{k.Isa} single dot, %d{blocks} blocks, row %d{j}, activation %d{i}: %g{single} vs %g{definition.[i].[j]}")
                for wRows in 1 .. KernelGuards.PanelRows do
                    let length = (wRows - 1) * stride + blocks * 34
                    for count in 0 .. 9 do
                        let first = (wRows + count) % 3
                        let results = Array.create ((count + 1) * KernelGuards.PanelRows) Single.NaN
                        k.DotQ8_0Panel(ReadOnlySpan(weights, 0, length), stride, wRows, blocks, xs, first, count, Span results)
                        for i in 0 .. count - 1 do
                            for j in 0 .. wRows - 1 do
                                let got = results.[i * KernelGuards.PanelRows + j]
                                let expected = definition.[first + i].[j]
                                Assert.True(BitConverter.SingleToInt32Bits got = BitConverter.SingleToInt32Bits expected,
                                            $"%A{k.Isa} panel of %d{wRows} rows, %d{count} activation rows from %d{first}, %d{blocks} blocks, stride %d{stride}: [%d{i}, %d{j}] %g{got} vs %g{expected}")
                        for t in count * KernelGuards.PanelRows .. results.Length - 1 do
                            Assert.True(Single.IsNaN results.[t], $"%A{k.Isa} panel wrote result %d{t} past %d{count} rows")

/// Every family refuses a panel or a dot whose arguments do not hold what they claim, before it
/// writes a result: heights outside 1 to 16, short weights, strides shorter than a row, rows
/// outside the activation array, short activation rows, short results, negative and wrapping
/// block counts (whose byte counts overflow 32 bits).
[<Fact>]
let ``Q8_0 panels and dots refuse arguments that do not hold their rows`` () =
    let rng = Random 62
    let blocks = 4
    let stride = blocks * 34
    let weights = q8Rows rng KernelGuards.PanelRows blocks stride
    let xs = q8Activations rng 3 (blocks * 32)
    let short = q8Activations rng 1 ((blocks - 1) * 32)
    // 126322568 * 34 wraps to 16 in 32 bits, and * 32 to a negative count.
    let wrapping = 126322568
    for k in SimdKernels.availableWeights () do
        let refused (what: string) (call: float32[] -> unit) =
            let results = Array.create (4 * KernelGuards.PanelRows) Single.NaN
            let e = Record.Exception(fun () -> call results)
            Assert.True(e :? ArgumentException, $"%A{k.Isa}: %s{what} was accepted")
            Assert.True(results |> Array.forall Single.IsNaN, $"%A{k.Isa}: %s{what} wrote results before refusing")
        let panel (w: byte[]) length rowBytes wRows blocks (x: QuantizedActivations[]) first count (results: float32[]) =
            k.DotQ8_0Panel(ReadOnlySpan(w, 0, length), rowBytes, wRows, blocks, x, first, count, Span results)
        let all = weights.Length
        refused "a panel of 0 rows" (fun r -> panel weights all stride 0 blocks xs 0 1 r)
        refused "a panel of 17 rows" (fun r -> panel weights all stride 17 blocks xs 0 1 r)
        refused "weights one byte short" (fun r -> panel weights (3 * stride + blocks * 34 - 1) stride 4 blocks xs 0 1 r)
        refused "a stride shorter than a row" (fun r -> panel weights all (stride - 1) 2 blocks xs 0 1 r)
        refused "a negative block count" (fun r -> panel weights all stride 2 -1 xs 0 1 r)
        refused "a wrapping block count" (fun r -> panel weights all 16 1 wrapping xs 0 1 r)
        refused "rows past the activation array" (fun r -> panel weights all stride 2 blocks xs 2 2 r)
        refused "a negative first row" (fun r -> panel weights all stride 2 blocks xs -1 1 r)
        refused "a negative row count" (fun r -> panel weights all stride 2 blocks xs 0 -1 r)
        refused "a short activation row" (fun r -> panel weights all stride 2 blocks short 0 1 r)
        refused "results for fewer rows" (fun r -> k.DotQ8_0Panel(ReadOnlySpan weights, stride, 2, blocks, xs, 0, 3, Span(r, 0, 3 * KernelGuards.PanelRows - 1)))
        refused "a single dot over a wrapping block count" (fun _ -> k.DotQ8_0(ReadOnlySpan(weights, 0, 16), wrapping, xs.[0]) |> ignore)
        refused "a single dot over a short row" (fun _ -> k.DotQ8_0(ReadOnlySpan(weights, 0, stride - 1), blocks, xs.[0]) |> ignore)
        refused "a single dot over short activations" (fun _ -> k.DotQ8_0(ReadOnlySpan(weights, 0, stride), blocks, short.[0]) |> ignore)
        // The K-quant dots share the check: 29826162 super-blocks wrap to 32 bytes in 32 bits.
        refused "a Q4_K dot over a wrapping count" (fun _ -> k.DotQ4_K(ReadOnlySpan(weights, 0, 144), 29826162, xs.[0]) |> ignore)

/// Activation quantization against its definition: each element is x * (127 / max|block|)
/// rounded half away from zero (exact ties included), the scale is max|block| / 127, and every
/// sum (16 and 32 elements, plain and scaled) is the recount of the quants; rows with outliers
/// recount over the block that remains, and a block holding NaN or infinity quantizes to zero.
[<Fact>]
let ``activation quantization follows its definition, ties and sums included`` () =
    let rng = Random 63
    let check (x: float32[]) (policy: OutlierPolicy) (what: string) =
        let q = QuantizedActivations(x.Length)
        q.Quantize(ReadOnlySpan x, policy)
        let kept = Array.copy x
        for o in 0 .. q.OutlierCount - 1 do
            Assert.Equal(x.[q.OutlierIndices.[o]], q.OutlierValues.[o])
            kept.[q.OutlierIndices.[o]] <- 0.0f
        for b in 0 .. x.Length / 32 - 1 do
            let mutable amax = 0.0f
            for i in 0 .. 31 do amax <- MathF.Max(amax, MathF.Abs kept.[b * 32 + i])
            let d = amax / 127.0f
            let inv = if d > 0.0f && Single.IsFinite(1.0f / d) then 1.0f / d else 0.0f
            Assert.True(BitConverter.SingleToInt32Bits d = BitConverter.SingleToInt32Bits q.Scales.[b] || (Single.IsNaN d && Single.IsNaN q.Scales.[b]), $"%s{what}: scale of block %d{b}")
            let mutable s0 = 0
            let mutable s1 = 0
            for i in 0 .. 31 do
                let expected = int (MathF.Round(kept.[b * 32 + i] * inv, MidpointRounding.AwayFromZero))
                Assert.True((expected = int q.Quants.[b * 32 + i]), $"%s{what}: element %d{b * 32 + i} (%g{kept.[b * 32 + i]}) gave %d{q.Quants.[b * 32 + i]}, %d{expected} expected")
                if i < 16 then s0 <- s0 + expected else s1 <- s1 + expected
            Assert.Equal(s0, q.Sums16.[2 * b])
            Assert.Equal(s1, q.Sums16.[2 * b + 1])
            Assert.Equal(s0 + s1, q.Sums32.[b])
            Assert.Equal(q.Scales.[b] * float32 s0, q.ScaledSums16.[2 * b])
            Assert.Equal(q.Scales.[b] * float32 s1, q.ScaledSums16.[2 * b + 1])
            Assert.Equal(q.Scales.[b] * float32 (s0 + s1), q.ScaledSums32.[b])
    for n in [ 32; 64; 96; 4096 ] do
        check (randomVector rng n) OutlierPolicy.Off $"random %d{n}"
        check (randomVector rng n) OutlierPolicy.Default $"random %d{n} with outliers"
        // Halves times a block maximum of 127: every element lands on an exact tie or an integer.
        let ties = Array.init n (fun i -> if i % 32 = 0 then 127.0f else float32 (rng.Next(-253, 254)) * 0.5f)
        check ties OutlierPolicy.Off $"ties %d{n}"
        let sink = randomVector rng n
        sink.[n / 2] <- 400.0f
        check sink OutlierPolicy.Default $"sink %d{n}"
    // A block whose maximum is too small for a finite inverse scale, and one just above it (a
    // subnormal scale with a finite inverse).
    let tiny = Array.init 64 (fun i -> if i < 32 then float32 (i - 16) * 1e-39f else float32 (i - 48) * 2.5e-38f)
    check tiny OutlierPolicy.Off "tiny blocks"
    let special = Array.init 64 (fun i -> if i = 3 then Single.NaN elif i = 40 then Single.PositiveInfinity else float32 i)
    let q = QuantizedActivations(64)
    q.Quantize(ReadOnlySpan special)
    for i in 0 .. 63 do Assert.Equal(0y, q.Quants.[i])

/// The exact path of every decoded format, over more activation rows than one tile holds (one
/// thread: a chunk of every row, so several tiles; four threads: rows split over chunks): each
/// weight row is decoded once per tile, and every output equals the single-row float dot bit for
/// bit.
[<Theory; InlineData(1); InlineData(4)>]
let ``the exact path gives the single-row dots for every decoded format`` (threads: int) =
    let rng = Random 43
    use backend = new CpuBackend({ CpuOptions.Default with Threads = threads; QuantizedActivations = false })
    let b = backend :> IComputeBackend
    let cols = 16384
    // Tiles hold half the L2 of float rows: more rows than that, and a partial last tile.
    let rows = int (CpuTopology.dataCaches.Value.L2 / 2L / (4L * int64 cols)) * 2 + 3
    let x = randomVector rng (rows * cols)
    use xb = b.Allocate(rows, cols)
    b.Upload(x, xb, rows)
    let scratch = Array.zeroCreate<float32> 512
    for dtype in [ GgmlType.Q8_0; GgmlType.Q4_K; GgmlType.Q6_K; GgmlType.F16 ] do
        let w = randomTensor rng dtype 24 cols
        use weight = b.LoadWeight w
        use out = b.Allocate(rows, 24)
        b.MatMul(out, xb, rows, weight)
        let got = Array.zeroCreate<float32> (rows * 24)
        b.Download(out, got, rows)
        for t in 0 .. rows - 1 do
            for r in 0 .. 23 do
                let expected = CpuKernels.dotRow backend.Kernels w r (ReadOnlySpan<float32>(x, t * cols, cols)) ValueNone (Span scratch)
                Assert.True(BitConverter.SingleToUInt32Bits expected = BitConverter.SingleToUInt32Bits got.[t * 24 + r], $"%A{dtype} row %d{t}, output %d{r}: %g{got.[t * 24 + r]} vs %g{expected}")

[<Fact>]
let ``CPU lists and cache sizes from sysfs parse, and the machine reports usable sizes`` () =
    Assert.Equal<Set<int>>(set [ 0; 1; 2; 3; 8; 10; 11 ], CpuTopology.parseCpuList "0-3,8,10-11\n")
    Assert.Equal(48L * 1024L, CpuTopology.parseCacheSize "48K\n")
    Assert.Equal(2L * 1024L * 1024L, CpuTopology.parseCacheSize "2M")
    Assert.Equal(4096L, CpuTopology.parseCacheSize "4096")
    let caches = CpuTopology.dataCaches.Value
    Assert.True(caches.L1 > 0L && caches.L2 >= caches.L1, $"L1 %d{caches.L1}, L2 %d{caches.L2}")

/// Element decoding equals the full decoder at every index of random Q8_0, Q4_K and Q6_K rows.
[<Fact>]
let ``single elements decode like whole rows`` () =
    let rng = Random 3
    for dtype in [ GgmlType.Q8_0; GgmlType.Q4_K; GgmlType.Q6_K ] do
        let w = randomTensor rng dtype 2 512
        for r in 0 .. 1 do
            let full = Array.zeroCreate<float32> 512
            Dequantize.row w r (Span full)
            for i in 0 .. 511 do
                Assert.Equal(full.[i], Dequantize.element dtype (w.RowSpan r) i)

/// The quantizer takes out only elements that exceed the row's RMS ratio and dominate their
/// block; the integer dot plus the outlier correction then follows the float dot closely on every
/// ISA, where the plain integer dot loses the rest of the outlier's block.
[<Fact>]
let ``dominant outliers leave their block and are added back in float`` () =
    let rng = Random 9
    let cols = 512
    let x = Array.init cols (fun _ -> float32 (rng.NextDouble() * 0.2 - 0.1))
    x.[37] <- 900.0f
    x.[300] <- -0.35f
    let xq = QuantizedActivations(cols)
    xq.Quantize(ReadOnlySpan x, OutlierPolicy.Default)
    Assert.Equal(1, xq.OutlierCount)
    Assert.Equal(37, xq.OutlierIndices.[0])
    Assert.Equal(900.0f, xq.OutlierValues.[0])
    Assert.Equal(0y, xq.Quants.[37])
    let plain = QuantizedActivations(cols)
    plain.Quantize(ReadOnlySpan x, OutlierPolicy.Off)
    Assert.Equal(0, plain.OutlierCount)
    // Two comparable outliers in one block both leave it (each dominates the rest).
    let pair = Array.init cols (fun _ -> float32 (rng.NextDouble() * 0.2 - 0.1))
    pair.[3] <- 1000.0f
    pair.[7] <- 900.0f
    let pq = QuantizedActivations(cols)
    pq.Quantize(ReadOnlySpan pair, OutlierPolicy.Default)
    Assert.Equal<int[]>([| 3; 7 |], pq.OutlierIndices.[.. pq.OutlierCount - 1])
    Assert.True(pq.Scales.[0] < 0.001f, $"the rest of the block keeps a fine scale, got %g{pq.Scales.[0]}")
    // A moderate maximum that does not dominate its block stays in it.
    let mild = Array.init cols (fun i -> if i % 32 = 5 then 0.3f else float32 (rng.NextDouble() * 0.2 - 0.1))
    let mq = QuantizedActivations(cols)
    mq.Quantize(ReadOnlySpan mild, OutlierPolicy.Default)
    Assert.Equal(0, mq.OutlierCount)
    // The outlier dominates each dot; compare the rest of its block, which plain int8 rounds away.
    // With the policy each row is off by the ordinary int8 noise only, and in total the error is
    // a small fraction of the plain path's.
    for k in SimdKernels.availableWeights () do
        for dtype in [ GgmlType.Q8_0; GgmlType.Q4_K; GgmlType.Q6_K ] do
            let w = randomTensor rng dtype 8 cols
            let scratch = Array.zeroCreate<float32> 256
            let mutable policyError = 0.0
            let mutable plainError = 0.0
            for r in 0 .. 7 do
                let weights = Array.zeroCreate<float32> cols
                Dequantize.row w r (Span weights)
                let mutable exact = 0.0
                for i in 0 .. cols - 1 do exact <- exact + float weights.[i] * float x.[i]
                let rest = exact - float weights.[37] * 900.0
                let withPolicy = float (CpuKernels.dotRow k w r (ReadOnlySpan x) (ValueSome xq) (Span scratch)) - float weights.[37] * 900.0
                let withoutPolicy = float (CpuKernels.dotRow k w r (ReadOnlySpan x) (ValueSome plain) (Span scratch)) - float weights.[37] * 900.0
                Assert.True(abs (withPolicy - rest) < 0.03, $"%A{k.Isa} %A{dtype} row %d{r}: %g{withPolicy} vs %g{rest}")
                policyError <- policyError + abs (withPolicy - rest)
                plainError <- plainError + abs (withoutPolicy - rest)
            Assert.True(policyError < 0.25 * plainError, $"%A{k.Isa} %A{dtype}: error %g{policyError} with the policy, %g{plainError} without")

/// Runs each call of <paramref name="calls"/> on a thread of its own, over and over, until two
/// overlap (at most 30 s): an overlap must be refused as reentrancy, every call that runs must give
/// the bits it gives alone (its own inputs and outputs, poisoned before each call, so state mixed
/// between them shows), and the job state must be free afterwards.
let private refusesOverlap (what: string) (guard: string) (calls: (unit -> float32[])[]) =
    let alone = calls |> Array.map (fun call -> call ())
    let deadline = Diagnostics.Stopwatch.StartNew()
    let mutable refused = 0
    let failures = Collections.Concurrent.ConcurrentQueue<string>()
    let worker (i: int) () =
        while Threading.Volatile.Read(&refused) = 0 && deadline.Elapsed < TimeSpan.FromSeconds 30.0 && failures.IsEmpty do
            try
                let result = calls.[i] ()
                if not (sameBits alone.[i] result) then failures.Enqueue $"%s{what}, call %d{i}: another result than alone"
            with
            | :? InvalidOperationException as e when e.Message.StartsWith(guard + " is not reentrant") -> Threading.Interlocked.Exchange(&refused, 1) |> ignore
            | e -> failures.Enqueue $"%s{what}, call %d{i}: %O{e}"
    Llama3.Tests.TestWaits.forTasks what [| for i in 0 .. calls.Length - 1 -> Threading.Tasks.Task.Run(worker i) |]
    Assert.Empty failures
    Assert.True((refused = 1), $"%s{what}: two calls never overlapped")
    // The state was released: a call alone runs and still gives its bits.
    assertSameBits $"%s{what} after the overlap" alone.[0] (calls.[0] ())
    alone.[0]

/// The backend and the Inkling 2 operations keep their job state per call: two steps at once on
/// one instance are refused as reentrancy, a call that runs is never mixed with another, a refused
/// or failed call leaves the state free, and the Inkling operations refuse rows without positions
/// or table offsets.
[<Fact>]
let ``two steps at once on one backend are refused, never mixed`` () =
    use backend = new CpuBackend({ CpuOptions.Default with Threads = 2; QuantizedActivations = false })
    let b = backend :> IComputeBackend
    let rng = Random 5
    let random (n: int) = Array.init n (fun _ -> float32 (rng.NextDouble() - 0.5))
    let upload (rows: int) (columns: int) =
        let buffer = b.Allocate(rows, columns)
        b.Upload(random (rows * columns), buffer, rows)
        buffer
    /// Every value of <paramref name="buffer"/> NaN, so a row an operation leaves unwritten shows.
    let poison (buffer: IBuffer) = b.Upload(Array.create (buffer.Rows * buffer.Columns) Single.NaN, buffer, buffer.Rows)
    let download (buffer: IBuffer) =
        let values = Array.zeroCreate<float32> (buffer.Rows * buffer.Columns)
        b.Download(buffer, values, buffer.Rows)
        values
    let indices (values: int[]) =
        let i = b.AllocateIndices values.Length
        b.UploadIndices(values, i, values.Length)
        i
    use ops = new InklingOperations(backend)
    // Inkling 2's mixture over the depth: 64 rows, 8 states of 256, its own inputs per call.
    let rows, dim, count = 64, 256, 8
    use queries = b.LoadWeight(HostTensor.OfSingles("q", [| int64 dim; 2L |], ReadOnlySpan(random (2 * dim))))
    let mix () =
        let outputs = Array.init 2 (fun _ -> upload rows dim)
        let states = upload (count * rows) dim
        let current = upload rows dim
        fun () ->
            for o in outputs do poison o
            ops.MixDepth(outputs, states, rows, count, current, queries, rows)
            Array.concat (outputs |> Array.map download)
    let mixes = [| mix (); mix () |]
    let mixAlone = refusesOverlap "MixDepth" "InklingOperations" mixes
    // A pool of one block of 16 per row, filled, read by the attentions.
    let kvHeads, headDim, heads = 2, 64, 4
    use pool = b.CreateKvPool(rows, 16, 1, kvHeads, headDim, false)
    let blockFloats = 2 * kvHeads * 16 * headDim
    b.WriteBlocks(pool, Array.init rows id, rows, random (rows * blockFloats))
    let tables = { TableOffsets = indices (Array.init rows id); Lengths = indices (Array.create rows 16); Tables = indices (Array.init rows id) }
    let attention () =
        let q, output = upload rows (heads * headDim), upload rows (heads * headDim)
        fun () ->
            poison output
            b.Attention(output, q, rows, pool, 0, tables, { NumHeads = heads; NumKvHeads = kvHeads; HeadDim = headDim })
            download output
    refusesOverlap "Attention" "CpuBackend" [| attention (); attention () |] |> ignore
    // RoPE in place: each call starts again from its own q and k at its own positions.
    let rope (first: int) =
        let q, k = b.Allocate(rows, heads * headDim), b.Allocate(rows, kvHeads * headDim)
        let q0, k0 = random (rows * heads * headDim), random (rows * kvHeads * headDim)
        let positions = indices (Array.init rows (fun t -> first + t))
        let spec =
            { Mode = NeoX
              HeadDim = headDim
              NumHeads = heads
              NumKvHeads = kvHeads
              Frequencies = RopeFrequencies.compute headDim 10000.0f 4096 RopeScaling.None ReadOnlySpan.Empty
              Magnitude = 1.0f }
        fun () ->
            b.Upload(q0, q, rows)
            b.Upload(k0, k, rows)
            b.Rope(q, k, rows, positions, spec)
            Array.append (download q) (download k)
    refusesOverlap "Rope" "CpuBackend" [| rope 0; rope 1000 |] |> ignore
    // Inkling 2's relative attention: 4 heads, a relative bias of 8 distances by 4.
    let relative, extent = 4, 8
    use bias = b.LoadWeight(HostTensor.OfSingles("bias", [| int64 relative; int64 extent |], ReadOnlySpan(random (relative * extent))))
    let relativeCall () =
        let q, output = upload rows (heads * headDim), upload rows (heads * headDim)
        let r, sink = upload rows (heads * relative), upload rows heads
        let positions = indices (Array.create rows 15)
        fun () ->
            poison output
            ops.RelativeAttention(output, q, r, sink, rows, pool, 0, tables, positions, heads, bias, 0)
            download output
    let calls = [| relativeCall (); relativeCall () |]
    let relativeAlone = refusesOverlap "RelativeAttention" "InklingOperations" calls
    // Rows without positions or table offsets are refused before any state is claimed.
    let q, output = upload rows (heads * headDim), upload rows (heads * headDim)
    let r, sink = upload rows (heads * relative), upload rows heads
    Assert.Throws<ArgumentException>(fun () ->
        ops.RelativeAttention(output, q, r, sink, rows, pool, 0, tables, indices (Array.create (rows - 1) 15), heads, bias, 0)) |> ignore
    Assert.Throws<ArgumentException>(fun () ->
        ops.RelativeAttention(output, q, r, sink, rows, pool, 0, { tables with TableOffsets = indices [| 0 |] }, indices (Array.create rows 15), heads, bias, 0))
    |> ignore
    // A buffer of no CPU backend fails after the claim: the state is released all the same.
    let foreign rows columns =
        { new IBuffer with
            member _.Rows = rows
            member _.Columns = columns
            member _.Dispose() = () }
    Assert.Throws<ArgumentException>(fun () ->
        ops.RelativeAttention(foreign rows (heads * headDim), q, r, sink, rows, pool, 0, tables, indices (Array.create rows 15), heads, bias, 0)) |> ignore
    Assert.Throws<ArgumentException>(fun () ->
        ops.MixDepth([| foreign rows dim; upload rows dim |], upload rows dim, rows, 1, upload rows dim, queries, rows)) |> ignore
    assertSameBits "the relative attention after a failed call" relativeAlone (calls.[0] ())
    assertSameBits "the mixture after a failed call" mixAlone (mixes.[0] ())
    Assert.Throws<ArgumentException>(fun () -> ops.MixDepth([| upload rows dim |], upload rows dim, rows, -1, upload rows dim, queries, rows)) |> ignore
    // States past the stack, or closer than a state's rows, are refused.
    Assert.Throws<ArgumentException>(fun () -> ops.MixDepth([| upload rows dim |], upload rows dim, rows, 2, upload rows dim, queries, rows)) |> ignore
    Assert.Throws<ArgumentException>(fun () -> ops.MixDepth([| upload rows dim |], upload (2 * rows) dim, rows - 1, 2, upload rows dim, queries, rows)) |> ignore
