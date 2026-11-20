namespace Llama3.Backend.Cpu

open System
open System.Collections.Generic
open System.Diagnostics
open System.Threading

/// A unit of parallel work split into independent, indexed chunks.
type IChunkJob =
    abstract Execute: chunk: int -> unit

/// How urgently work runs when several callers share the host's pool: a waiting caller is
/// admitted before every waiter of a lower priority (a larger value).
type CpuPriority =
    /// A live turn: what a user is waiting for.
    | Interactive = 0
    /// The default.
    | Normal = 1
    /// Work nobody waits for (catch-ups, studies).
    | Background = 2

/// A thread waiting for admission to a pool: one per thread, reused (a thread waits for one
/// admission at a time), linked into its level's FIFO queue.
[<Sealed; AllowNullLiteral>]
type internal AdmissionWaiter() =
    member val Event = new ManualResetEventSlim(false)
    member val Next: AdmissionWaiter = null with get, set
    member val Prev: AdmissionWaiter = null with get, set
    member val Level = 0 with get, set
    member val Queued = false with get, set
    /// Set by the thread that admits this waiter (admission handed over).
    member val Granted = false with get, set
    /// Sleeping on a timer until the reservation that holds it back lapses (a dispatch that still
    /// holds it back does not wake it).
    member val HeldBack = false with get, set
    member val ThreadId = 0 with get, set

/// Where a waiting cell is queued; told when the cell's priority rises.
[<AllowNullLiteral>]
type internal IAdmissionQueue =
    abstract Raised: cell: PriorityCell -> unit

/// A lock a cell's thread waits for; a raise of the waiting cell passes on to its holder.
and [<AllowNullLiteral>] internal IPriorityBlocker =
    abstract Lend: level: int -> unit

/// The priority of a piece of work (a turn, a catch-up), shared by the code that runs it and by
/// whoever must wait for it. Others can lend it a higher priority for a while (priority
/// inheritance): each loan is counted per level and returned by whoever made it, so a returned
/// loan never takes back another's, and its effective level is the highest of its base and its
/// outstanding loans. A raise of a cell whose thread waits for a PriorityLock passes on to that
/// lock's holder. A cell is entered (CpuPriorityScope) by one thread at a time.
and [<Sealed; AllowNullLiteral>] PriorityCell(priority: CpuPriority) =
    do
        if not (Enum.IsDefined priority) then invalidArg (nameof priority) $"Not a CPU priority: %A{priority}"
    /// Outstanding loans per level.
    let loans = Array.zeroCreate<int> 3

    /// The priority it was created with.
    member _.Base = priority

    /// The effective level: the base or the highest outstanding loan, whichever is higher (a
    /// smaller value).
    member _.Level =
        if Volatile.Read(&loans.[0]) > 0 then 0
        elif Volatile.Read(&loans.[1]) > 0 then min 1 (int priority)
        else int priority

    member this.Priority = enum<CpuPriority> this.Level

    /// Where the cell's thread waits for admission now (null when it does not wait).
    member val internal Queue: IAdmissionQueue = null with get, set
    member val internal Waiter: AdmissionWaiter = null with get, set
    /// The PriorityLock the cell's thread waits for (null when it does not wait for one).
    member val internal BlockedOn: IPriorityBlocker = null with get, set

    /// Lends the cell <paramref name="target"/> until Return target is called: its waiting thread
    /// moves up its pool's queues, and a lock it waits for lends its holder the same.
    member this.Lend(target: CpuPriority) =
        if not (Enum.IsDefined target) then invalidArg (nameof target) $"Not a CPU priority: %A{target}"
        // A full fence: a thread that publishes Queue and then reads Level either sees the loan
        // or is seen here.
        let outstanding = Interlocked.Increment(&loans.[int target])
        // Passed on when this level's first loan above the base appears (decided on the counter,
        // so a Return racing it cannot hide the raise; a second visit along a cycle of locks finds
        // the level already lent and stops).
        if outstanding = 1 && int target < int priority then
            match this.Queue with
            | null -> ()
            | queue -> queue.Raised this
            match this.BlockedOn with
            | null -> ()
            | blocker -> blocker.Lend(int target)

    /// Returns a loan of <paramref name="target"/> made by Lend. A thread queued at a level a loan
    /// raised it to stays there until it is admitted (one admission at most).
    member _.Return(target: CpuPriority) =
        if not (Enum.IsDefined target) then invalidArg (nameof target) $"Not a CPU priority: %A{target}"
        if Interlocked.Decrement(&loans.[int target]) < 0 then
            Interlocked.Increment(&loans.[int target]) |> ignore
            invalidOp "A loan returned that was never made"

/// The CPU priority of the calling thread, set for a scope. A scope belongs to one thread: it must
/// not span an await (its restore would run on another thread).
[<AbstractClass; Sealed>]
type CpuPriorityScope private () =
    [<ThreadStatic; DefaultValue>]
    static val mutable private current: PriorityCell

    /// The thread's own Normal cell, used outside every scope (each thread its own, so raising one
    /// thread's never raises another's).
    [<ThreadStatic; DefaultValue>]
    static val mutable private normal: PriorityCell

    /// The calling thread's cell (its own Normal cell unless a scope set another).
    static member Cell =
        match CpuPriorityScope.current with
        | null ->
            match CpuPriorityScope.normal with
            | null ->
                let cell = PriorityCell CpuPriority.Normal
                CpuPriorityScope.normal <- cell
                cell
            | cell -> cell
        | cell -> cell

    /// The calling thread's effective priority.
    static member Current = CpuPriorityScope.Cell.Priority

    static member internal Restore(previous: PriorityCell) = CpuPriorityScope.current <- previous

    /// Runs the calling thread under <paramref name="cell"/> until the result is disposed, which
    /// restores the previous cell. Entering allocates nothing.
    static member Enter(cell: PriorityCell) : CpuPriorityRestore =
        if isNull cell then nullArg (nameof cell)
        let previous = CpuPriorityScope.current
        CpuPriorityScope.current <- cell
        new CpuPriorityRestore(previous)

    /// Runs the calling thread at <paramref name="priority"/> (a new cell) until disposed.
    static member Enter(priority: CpuPriority) : CpuPriorityRestore = CpuPriorityScope.Enter(PriorityCell priority)

/// Disposing it restores the cell a CpuPriorityScope replaced.
and [<Struct>] CpuPriorityRestore internal (previous: PriorityCell) =
    interface IDisposable with
        member _.Dispose() = CpuPriorityScope.Restore previous

/// The claims of one job's chunks by node: one contiguous range per node, sized in proportion to
/// the node's workers (so, when every worker takes part, each node works on the same rows of a
/// weight every token, from its own caches); a thread claims from its node's range first, then
/// steals from the others in node order. Each chunk is claimed exactly once. Each counter has 128
/// bytes of its own, away from the array header (cores with 128-byte lines and adjacent-line
/// prefetch included).
[<Sealed>]
type ChunkClaims(nodes: int) =
    do if nodes < 1 then invalidArg (nameof nodes) "At least one node"
    /// Ints per counter slot (128 bytes); slot 0 is left empty, next to the array header.
    [<Literal>]
    let Stride = 32
    let next = Array.zeroCreate<int> ((nodes + 1) * Stride)
    let ends = Array.zeroCreate<int> nodes

    member _.Nodes = nodes

    /// Splits chunks 0 .. count-1 over the nodes in proportion to <paramref name="weights"/> (one
    /// per node, not negative; all zero means equal shares). Not concurrent with Claim.
    member _.Reset(count: int, weights: int[]) =
        if weights.Length <> nodes then invalidArg (nameof weights) $"%d{nodes} weights expected"
        let mutable total = 0L
        for w in weights do
            if w < 0 then invalidArg (nameof weights) "Weights are not negative"
            total <- total + int64 w
        let mutable start = 0
        let mutable acc = 0L
        for k in 0 .. nodes - 1 do
            acc <- acc + (if total = 0L then 1L else int64 weights.[k])
            let finish = if k = nodes - 1 then count else int (int64 count * acc / (if total = 0L then int64 nodes else total))
            next.[(k + 1) * Stride] <- start
            ends.[k] <- max start finish
            start <- max start finish

    /// The next chunk for a thread of <paramref name="node"/>, or -1 when every chunk is claimed.
    member _.Claim(node: int) : int =
        let mutable k = if node >= 0 && node < nodes then node else 0
        let mutable tried = 0
        let mutable result = -1
        while result < 0 && tried < nodes do
            if Volatile.Read(&next.[(k + 1) * Stride]) < ends.[k] then
                let c = Interlocked.Increment(&next.[(k + 1) * Stride]) - 1
                if c < ends.[k] then result <- c
            if result < 0 then
                k <- if k + 1 = nodes then 0 else k + 1
                tried <- tried + 1
        result

/// Persistent fork-join pool for the per-token kernels (hundreds of jobs per token, each a few
/// microseconds to a few milliseconds). Compared with Parallel.For it has no task allocation or
/// thread-pool wake-up per job: dedicated workers plus the calling thread claim chunk indices from
/// atomic counters, one range per NUMA node with stealing (ChunkClaims: dynamic load balancing, so
/// a preempted worker delays at most one chunk).
/// Idle workers spin briefly, then sleep on a monitor until the next job.
///
/// Protocol (safe on weakly ordered CPUs such as ARM64): <c>generation</c> is odd while a job is
/// open and even once it is closed. The job fields are written before the odd generation is
/// published (release) and read only after observing it (acquire). A worker joins a job by
/// incrementing <c>active</c> and then re-checking that the same odd generation is still current;
/// the caller closes the job (even generation) and then waits for <c>active</c> = 0. Both sides
/// use full fences between their write and their read (Dekker), so either the worker sees the
/// job closed and backs off, or the caller sees the worker and waits for it. A straggler can
/// therefore never claim chunks of the next job with the previous job's delegate. A job states
/// how many threads take part (the caller and at most participants - 1 workers, by a slot count
/// each joining worker takes), so callers of any thread count share one pool.
///
/// Admission (several callers on one pool, Host being the process's): one job runs at a time. A
/// caller is admitted at once when nothing runs and nobody of its priority or a higher one waits;
/// otherwise it joins the FIFO queue of its priority and sleeps on its own event. A finishing job
/// hands the pool directly to the head of the highest non-empty queue (only that thread wakes).
/// After a job of priority p, lower priorities are held back for a short reservation, so the same
/// caller's next kernel (a turn runs kernels microseconds apart) is not delayed by a background
/// one; a held-back waiter admits itself when the reservation lapses. A waiter's priority can rise
/// while it waits (PriorityCell.Lend), moving it up the queues. Admission allocates nothing in
/// steady state. A chunk must not run a job on another pool whose chunks may run a job on this
/// one (only same-pool nesting is detected; the process has one pool, Host).
[<Sealed>]
type CpuWorkerPool(threads: int, reservation: TimeSpan, nodeCount: int, placement: int -> struct (int * int[]), nodeOfCpu: int -> int) =
    /// The host: one node per NUMA node of the machine. On a machine of several nodes, workers are
    /// spread over the nodes in proportion to their cores (CpuTopology.NodeSpread) and each is
    /// restricted to its node's CPUs (the kernel balances it within the node, and several
    /// processes are not stacked on the same cores); on one node nothing is restricted.
    static let host =
        lazy
            (let nodes = CpuTopology.nodes.Value
             let cpuNode = Collections.Generic.Dictionary<int, int>()
             nodes |> Array.iteri (fun k n -> for c in n.Cpus do cpuNode.[c] <- k)
             if nodes.Length > 1 then
                 let spread = CpuTopology.NodeSpread(nodes |> Array.map _.Cores.Length)
                 new CpuWorkerPool(1, TimeSpan.FromTicks(TimeSpan.TicksPerMillisecond / 20L), nodes.Length,
                                   (fun i -> let k = spread.NodeOf i in struct (k, nodes.[k].Cpus)),
                                   (fun cpu -> match cpuNode.TryGetValue cpu with | true, k -> k | _ -> 0))
             else new CpuWorkerPool(1))
    /// After a job of priority p, lower priorities wait this long (one token's kernels follow each
    /// other within it).
    let reservationTicks = int64 (reservation.TotalSeconds * float Stopwatch.Frequency)
    [<ThreadStatic; DefaultValue>]
    static val mutable private waiter: AdmissionWaiter
    /// The pools whose chunks the calling thread is running, innermost last.
    [<ThreadStatic; DefaultValue>]
    static val mutable private executing: List<obj>

    do if nodeCount < 1 then invalidArg (nameof nodeCount) "At least one node"
    let gate = obj ()
    /// Spin this long for the next job before sleeping (jobs of one token arrive back to back).
    let spinTicks = Stopwatch.Frequency / 20_000L // 50 us
    let workers = List<Thread>()
    let mutable workerCount = 0
    let mutable job = ValueNone: IChunkJob voption
    let claims = ChunkClaims(nodeCount)
    /// Workers per node, the weights of a job's split.
    let workersOn = Array.zeroCreate<int> nodeCount
    let weights = Array.zeroCreate<int> nodeCount
    let mutable pending = 0
    let mutable active = 0
    let mutable slots = 0
    let mutable generation = 0L
    /// Workers spinning for the next job (they take slots without a pulse).
    let mutable spinning = 0
    let mutable stopping = false
    let mutable disposed = 0
    let mutable failure = ValueNone: exn voption

    /// Marks the threads running this pool's chunks, so a chunk that runs a job on a pool whose
    /// job it is part of is refused instead of waiting for an admission that job holds.
    let identity = obj ()

    // Admission state, under the admission lock.
    let admission = obj ()
    let mutable admitted = false
    let mutable owner = 0
    let mutable admittedLevel = 0
    let heads = Array.zeroCreate<AdmissionWaiter> 3
    let tails = Array.zeroCreate<AdmissionWaiter> 3
    let counts = Array.zeroCreate<int> 3
    let mutable reservedLevel = 0
    let mutable reservedUntil = 0L

    let runChunks (work: IChunkJob) (node: int) =
        let mutable chunk = claims.Claim node
        if chunk >= 0 then
            let running =
                match CpuWorkerPool.executing with
                | null ->
                    let l = List<obj>(4)
                    CpuWorkerPool.executing <- l
                    l
                | l -> l
            running.Add identity
            try
                while chunk >= 0 do
                    try work.Execute chunk
                    with e -> lock gate (fun () -> if failure.IsNone then failure <- ValueSome e)
                    Interlocked.Decrement(&pending) |> ignore
                    chunk <- claims.Claim node
            finally
                running.RemoveAt(running.Count - 1)

    /// True when an open job other than <paramref name="seen"/> is published.
    let hasNewJob (seen: int64) =
        let g = Volatile.Read(&generation)
        g <> seen && (g &&& 1L) = 1L

    let workerLoop (node: int) (cpus: int[]) () =
        if cpus.Length > 0 then CpuAffinity.pin cpus |> ignore
        let mutable seen = 0L
        let mutable tookPart = false
        while not (Volatile.Read(&stopping)) do
            // Short spin, only for a worker that took part in the last job: the next job of the
            // same caller usually follows within microseconds. The others sleep until a job pulses
            // as many of them as it has slots.
            let start = Stopwatch.GetTimestamp()
            if tookPart then
                Interlocked.Increment(&spinning) |> ignore
                while not (hasNewJob seen) && not (Volatile.Read(&stopping)) && Stopwatch.GetTimestamp() - start < spinTicks do
                    Thread.SpinWait 64
                Interlocked.Decrement(&spinning) |> ignore
            if not (hasNewJob seen) && not (Volatile.Read(&stopping)) then
                lock gate (fun () ->
                    while not (hasNewJob seen) && not stopping do
                        Monitor.Wait gate |> ignore)
            let g = Volatile.Read(&generation)
            if not (Volatile.Read(&stopping)) && g <> seen && (g &&& 1L) = 1L then
                seen <- g
                tookPart <- false
                Interlocked.Increment(&active) |> ignore // full fence
                // Still the same open job? Then the caller cannot close it without seeing us.
                // Only as many workers as the job's participants take part.
                if Volatile.Read(&generation) = g && Interlocked.Decrement(&slots) >= 0 then
                    tookPart <- true
                    match job with
                    | ValueSome work -> runChunks work node
                    | ValueNone -> ()
                Interlocked.Decrement(&active) |> ignore

    /// Starts workers until there are <paramref name="count"/>.
    let grow (count: int) =
        lock gate (fun () ->
            while workers.Count < count do
                let struct (node, cpus) = placement workers.Count
                let node = if node >= 0 && node < nodeCount then node else 0
                let t = Thread(workerLoop node cpus, IsBackground = true, Name = $"llama3-cpu-%d{workers.Count}")
                workersOn.[node] <- workersOn.[node] + 1
                workers.Add t
                t.Start()
            Volatile.Write(&workerCount, workers.Count))

    do grow (max 0 (threads - 1))

    // ---- admission (all under the admission lock) ----

    let append (w: AdmissionWaiter) =
        let level = w.Level
        w.Next <- null
        w.Prev <- tails.[level]
        match tails.[level] with
        | null -> heads.[level] <- w
        | tail -> tail.Next <- w
        tails.[level] <- w
        counts.[level] <- counts.[level] + 1
        w.Queued <- true

    let unlink (w: AdmissionWaiter) =
        let level = w.Level
        match w.Prev with
        | null -> heads.[level] <- w.Next
        | prev -> prev.Next <- w.Next
        match w.Next with
        | null -> tails.[level] <- w.Prev
        | next -> next.Prev <- w.Prev
        w.Next <- null
        w.Prev <- null
        counts.[level] <- counts.[level] - 1
        w.Queued <- false

    /// Whether a caller of <paramref name="level"/> is held back by the reservation.
    let reservedAgainst (level: int) = level > reservedLevel && Stopwatch.GetTimestamp() < reservedUntil

    /// The highest level with a waiter, or -1.
    let highestWaiting () =
        if counts.[0] > 0 then 0
        elif counts.[1] > 0 then 1
        elif counts.[2] > 0 then 2
        else -1

    let admit (w: AdmissionWaiter) (level: int) (thread: int) =
        if w.Queued then unlink w
        admitted <- true
        owner <- thread
        admittedLevel <- level

    /// With nothing admitted: hands the pool to the head of the highest queue, or, when the
    /// reservation holds that head back, wakes it to wait out the reservation.
    let dispatch () =
        if not admitted then
            let level = highestWaiting ()
            if level >= 0 then
                let head = heads.[level]
                if not (reservedAgainst level) then
                    admit head level head.ThreadId
                    head.Granted <- true
                    head.Event.Set()
                // Held back: a head already sleeping on its timer is left alone (no wake per job
                // of the caller holding the reservation); an untimed sleeper wakes to set one.
                elif not head.HeldBack then head.Event.Set()

    let queue =
        { new IAdmissionQueue with
            member _.Raised(cell: PriorityCell) =
                lock admission (fun () ->
                    match cell.Waiter with
                    | null -> ()
                    | w when w.Queued && cell.Level < w.Level ->
                        unlink w
                        w.Level <- cell.Level
                        append w
                        dispatch ()
                    | _ -> ()) }

    let acquire () =
        let thread = Environment.CurrentManagedThreadId
        match CpuWorkerPool.executing with
        | null -> ()
        | running ->
            if running.Contains identity then invalidOp "CpuWorkerPool.Run is not reentrant: a chunk ran a job on a pool its own job runs on"
        let cell = CpuPriorityScope.Cell
        let w =
            match CpuWorkerPool.waiter with
            | null ->
                let w = AdmissionWaiter()
                CpuWorkerPool.waiter <- w
                w
            | w -> w
        let mutable granted = false
        Monitor.Enter admission
        try
            if admitted && owner = thread then invalidOp "CpuWorkerPool.Run is not reentrant"
            // Publish where the cell waits, then read its level (a full fence between, against Raise).
            cell.Queue <- queue
            cell.Waiter <- w
            Interlocked.MemoryBarrier()
            let level = cell.Level
            let mutable ahead = false
            for l in 0 .. level do
                if counts.[l] > 0 then ahead <- true
            if not admitted && not ahead && not (reservedAgainst level) then
                admit w level thread
                granted <- true
                cell.Queue <- null
                cell.Waiter <- null
            else
                w.Level <- level
                w.ThreadId <- thread
                w.Granted <- false
                w.Event.Reset()
                append w
        finally
            Monitor.Exit admission
        if not granted then
            try
                while not granted do
                    // One critical section decides: granted (handed over), eligible and free (admit
                    // itself), eligible but held back (wait out the reservation), or not eligible
                    // (sleep until a dispatch sets the event: the reset happens here, under the same
                    // lock every Set happens under, so no Set is lost).
                    let mutable wait = -1L
                    Monitor.Enter admission
                    try
                        w.HeldBack <- false
                        if w.Granted then
                            granted <- true
                            w.Granted <- false
                            cell.Queue <- null
                            cell.Waiter <- null
                        elif not admitted && w.Queued && Object.ReferenceEquals(heads.[w.Level], w) && highestWaiting () = w.Level then
                            if reservedAgainst w.Level then
                                w.Event.Reset()
                                w.HeldBack <- true
                                wait <- max 1L (reservedUntil - Stopwatch.GetTimestamp())
                            else
                                admit w w.Level thread
                                granted <- true
                                cell.Queue <- null
                                cell.Waiter <- null
                        else
                            w.Event.Reset()
                    finally
                        Monitor.Exit admission
                    if not granted then
                        if wait < 0L then w.Event.Wait() |> ignore
                        else
                            // Held back: sleep past the reservation, at least a millisecond, so a
                            // turn's next kernels run without this thread waking or spinning.
                            w.Event.Wait(int ((wait * 1000L + Stopwatch.Frequency - 1L) / Stopwatch.Frequency)) |> ignore
            with _ ->
                // Leaving by exception: give back what was handed over (or taken), or leave the
                // queue, and let the next waiter go.
                lock admission (fun () ->
                    if granted || w.Granted || (admitted && owner = thread) then
                        admitted <- false
                        owner <- 0
                    elif w.Queued then unlink w
                    w.Granted <- false
                    cell.Queue <- null
                    cell.Waiter <- null
                    dispatch ())
                reraise ()

    let release () =
        lock admission (fun () ->
            admitted <- false
            owner <- 0
            reservedLevel <- admittedLevel
            reservedUntil <- Stopwatch.GetTimestamp() + reservationTicks
            dispatch ())

    /// A pool of one node, nothing pinned, with the given reservation after a job.
    new(threads: int, reservation: TimeSpan) = new CpuWorkerPool(threads, reservation, 1, (fun _ -> struct (0, Array.empty)), (fun _ -> 0))

    /// A pool of one node, nothing pinned, whose reservation after a job is 50 us.
    new(threads: int) = new CpuWorkerPool(threads, TimeSpan.FromTicks(TimeSpan.TicksPerMillisecond / 20L))

    /// The process's pool, shared by every backend of the host (created with no worker, grown by
    /// Reserve, never disposed: its workers are background threads).
    static member Host = host.Value

    /// Workers plus the calling thread.
    member _.Threads = Volatile.Read(&workerCount) + 1

    /// Grows the pool to at least <paramref name="threads"/> threads (workers plus the caller).
    member _.Reserve(threads: int) = if threads - 1 > Volatile.Read(&workerCount) then grow (threads - 1)

    /// Callers waiting for admission at <paramref name="priority"/> (for schedulers and logs).
    member _.Waiting(priority: CpuPriority) = lock admission (fun () -> counts.[int priority])

    /// Runs chunks 0 .. count-1 of <paramref name="work"/> on every thread of the pool; see the
    /// three-argument form.
    member this.Run(work: IChunkJob, count: int) = this.Run(work, count, Int32.MaxValue)

    /// Runs chunks 0 .. count-1 of <paramref name="work"/> on the calling thread and at most
    /// <paramref name="participants"/> - 1 workers; returns when every chunk has finished. The
    /// first exception thrown by a chunk is rethrown. Jobs of several callers run one at a time,
    /// admitted by the callers' priorities (see the type); a job of one chunk, or one participant,
    /// runs on the calling thread without admission. A chunk that runs a job on a pool whose job
    /// it is part of is refused (InvalidOperationException).
    member _.Run(work: IChunkJob, count: int, participants: int) =
        if count <= 0 then ()
        elif Volatile.Read(&workerCount) = 0 || count = 1 || participants <= 1 then
            for c in 0 .. count - 1 do work.Execute c
        else
            acquire ()
            try
                job <- ValueSome work
                pending <- count
                failure <- ValueNone
                let wanted = min (Volatile.Read(&workerCount)) (participants - 1)
                // The caller claims from the node it runs on; the ranges follow the workers alone,
                // so their bounds stay the same from job to job.
                let callerNode =
                    if nodeCount = 1 then 0
                    else
                        let k = nodeOfCpu (Thread.GetCurrentProcessorId())
                        if k >= 0 && k < nodeCount then k else 0
                slots <- wanted
                lock gate (fun () ->
                    for k in 0 .. nodeCount - 1 do weights.[k] <- workersOn.[k]
                    claims.Reset(count, weights)
                    // Odd generation = open job; the volatile write releases the fields above.
                    // Wake as many sleeping workers as the slots the spinning ones leave (a racy
                    // count: a job with fewer workers than slots still completes, the caller runs
                    // chunks too; a woken worker without a slot goes back to sleep).
                    Volatile.Write(&generation, generation + 1L)
                    for _ in 1 .. wanted - Volatile.Read(&spinning) do Monitor.Pulse gate)
                runChunks work callerNode
                let mutable spin = SpinWait()
                while Volatile.Read(&pending) > 0 do
                    spin.SpinOnce(-1)
                // Close (even generation, full fence), then wait for workers that joined.
                Interlocked.Increment(&generation) |> ignore
                spin.Reset()
                while Volatile.Read(&active) > 0 do
                    spin.SpinOnce(-1)
                job <- ValueNone
                match failure with
                | ValueSome e -> raise (AggregateException("A parallel CPU kernel failed", e))
                | ValueNone -> ()
            finally
                release ()

    interface IDisposable with
        member _.Dispose() =
            if Interlocked.Exchange(&disposed, 1) = 0 then
                lock gate (fun () ->
                    Volatile.Write(&stopping, true)
                    Monitor.PulseAll gate)
                for w in lock gate (fun () -> workers.ToArray()) do w.Join()
