namespace Llama3.Backend.Cpu

open System.Collections.Generic
open System.Threading

/// A lock with priority inheritance: a thread that has to wait lends the holder's PriorityCell its
/// own priority until the holder leaves (each hold, also a holder that leaves and comes back), so a
/// live turn waiting for a lock that background work holds does not wait behind every other
/// caller of the host's pool. Loans are recorded per
/// holder and returned when that holder leaves, so a holder never loses a loan someone else (a
/// waiting turn, another lock) made. A raise of a waiting thread's cell passes on to the holder
/// (its loans are transitive along a chain of locks). Not reentrant.
[<Sealed>]
type PriorityLock() =
    let gate = obj ()
    /// Guards holder and loans.
    let state = obj ()
    let mutable holder: PriorityCell = null
    /// Counts the holds: a waiter lends once per tenure, so a holder that leaves and comes back
    /// gets the loan again.
    let mutable tenure = 0L
    /// The levels lent to the current holder through this lock.
    let loans = List<int>(4)

    /// Lends the current holder <paramref name="level"/> (under state). Every loan is counted,
    /// even one that does not raise the holder now: another loan may end during the hold.
    let lendLocked (level: int) =
        match holder with
        | null -> ()
        | h ->
            h.Lend(enum<CpuPriority> level)
            loans.Add level

    let blocker = { new IPriorityBlocker with member _.Lend(level) = lock state (fun () -> lendLocked level) }

    member _.Enter() =
        if Monitor.IsEntered gate then invalidOp "PriorityLock is not reentrant"
        let mine = CpuPriorityScope.Cell
        if not (Monitor.TryEnter gate) then
            mine.BlockedOn <- blocker
            try
                // Lend to every holder met while waiting (each once), looking again every
                // millisecond: a lock between two holders, or a new holder, gets the loan too.
                let mutable lentTo = -1L
                let mutable acquired = false
                while not acquired do
                    lock state (fun () ->
                        if tenure <> lentTo && not (isNull holder) then
                            lendLocked mine.Level
                            lentTo <- tenure)
                    acquired <- Monitor.TryEnter(gate, 1)
            finally
                mine.BlockedOn <- null
        lock state (fun () ->
            holder <- mine
            tenure <- tenure + 1L)

    /// Leaves the lock, returning what was lent to this holder through it.
    member _.Exit() =
        lock state (fun () ->
            let h = holder
            holder <- null
            for level in loans do h.Return(enum<CpuPriority> level)
            loans.Clear())
        Monitor.Exit gate

    /// Runs <paramref name="body"/> holding the lock.
    member this.Run(body: unit -> 'T) : 'T =
        this.Enter()
        try body ()
        finally this.Exit()
