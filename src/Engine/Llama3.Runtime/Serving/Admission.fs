namespace Llama3.Runtime

open System.Threading

/// Work handed to a <see cref="SequenceEngine"/> through its admission queue: the node is the work
/// itself, so admitting allocates nothing beyond the work.
[<AbstractClass; AllowNullLiteral>]
type EngineWork internal () =
    /// The next node of the admission queue (written by the producer that links it, read by the
    /// engine's thread).
    [<DefaultValue>]
    val mutable internal Next: EngineWork

/// The admission stub: the queue's empty node.
[<Sealed; AllowNullLiteral>]
type internal AdmissionStub() =
    inherit EngineWork()

/// A lock-free queue of work from any number of threads to the engine's one thread (an intrusive
/// multi-producer, single-consumer queue): a producer swaps itself in as the head with one atomic
/// exchange and then links its predecessor to itself, so admitting never waits for the engine or
/// for another producer; the engine takes nodes from the tail in admission order. Between a
/// producer's exchange and its link the queue holds work the engine cannot reach yet: TryTake then
/// returns null while IsEmpty is false, and the engine tries again.
[<Sealed>]
type internal AdmissionQueue() =
    let stub = AdmissionStub()
    /// The last node admitted (producers exchange it).
    let mutable head: EngineWork = stub
    /// The next node to take (the engine's thread only).
    let mutable tail: EngineWork = stub

    let push (node: EngineWork) =
        node.Next <- null
        let previous = Interlocked.Exchange(&head, node)
        Volatile.Write(&previous.Next, node)

    /// Admits <paramref name="work"/> (any thread).
    member _.Add(work: EngineWork) = push work

    /// Whether nothing was admitted that the engine has not taken (a node being linked counts),
    /// once TryTake returned null after taking everything it could (the engine's thread only).
    member _.IsEmpty = obj.ReferenceEquals(Volatile.Read(&head), tail) && isNull (Volatile.Read(&tail.Next))

    /// The oldest admitted work, or null when none can be taken now (the engine's thread only).
    member _.TryTake() : EngineWork =
        let mutable t = tail
        let mutable next = Volatile.Read(&t.Next)
        let mutable empty = false
        if obj.ReferenceEquals(t, stub) then
            // The stub is never handed out: step over it.
            if isNull next then empty <- true
            else
                tail <- next
                t <- next
                next <- Volatile.Read(&next.Next)
        if empty then null
        elif not (isNull next) then
            tail <- next
            t
        elif not (obj.ReferenceEquals(Volatile.Read(&head), t)) then
            // A producer exchanged the head but has not linked it yet.
            null
        else
            // t is the last node: the stub goes behind it so t can be taken.
            push stub
            next <- Volatile.Read(&t.Next)
            if isNull next then null
            else
                tail <- next
                t
