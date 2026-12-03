namespace Llama3.Backend.Cpu

open System
open System.Threading

/// How urgently work runs when several callers share the host's pool: a waiting caller is
/// admitted before every waiter of a lower priority (a larger value).
type CpuPriority =
    /// A live turn: what a user is waiting for.
    | Interactive = 0
    /// The default.
    | Normal = 1
    /// Work nobody waits for (catch-ups, studies).
    | Background = 2

/// A manual-reset event that never allocates: a flag and Monitor waits on the signal itself, after
/// a short spin. (ManualResetEventSlim creates its lock the first time a thread blocks on it: an
/// allocation in the middle of a run when the pool first becomes contended.)
[<Sealed; AllowNullLiteral>]
type internal AdmissionSignal() =
    let mutable signaled = false

    member this.Set() =
        Monitor.Enter this
        try
            signaled <- true
            Monitor.PulseAll this
        finally Monitor.Exit this

    member this.Reset() =
        Monitor.Enter this
        try signaled <- false
        finally Monitor.Exit this

    /// Waits until set, or until <paramref name="milliseconds"/> pass (-1: no limit); whether set.
    member this.Wait(milliseconds: int) =
        let mutable spin = SpinWait()
        while not (Volatile.Read &signaled) && not spin.NextSpinWillYield do spin.SpinOnce()
        if Volatile.Read &signaled then true
        else
            Monitor.Enter this
            try
                if milliseconds < 0 then
                    while not signaled do Monitor.Wait this |> ignore
                elif not signaled then Monitor.Wait(this, milliseconds) |> ignore
                signaled
            finally Monitor.Exit this

    member this.Wait() = this.Wait -1

/// A thread waiting for admission to a pool: one per thread, reused (a thread waits for one
/// admission at a time), linked into its level's FIFO queue.
[<Sealed; AllowNullLiteral>]
type internal AdmissionWaiter() =
    member val Event = AdmissionSignal()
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
