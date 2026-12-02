namespace Llama3.Kv

open System
open System.Collections.Generic

/// Slots of recurrent state (a convolution history, a linear-attention or SSM state). Unlike attention KV a
/// state is overwritten in place by every token, so a sequence owns one live slot and keeps copies
/// (checkpoints) taken at block boundaries; continuing or forking from a boundary restores a copy.
///
/// Slots are refcounted. A checkpoint taken after a registered block can also be registered under
/// that block's registration (<see cref="BlockIdentity"/>), which
/// holds one reference: another sequence that matched the same block starts from it instead of
/// recomputing. Registered slots nobody else references are reclaimable, oldest first, when the
/// pool runs out. Mutators are internal to the manager. Not thread-safe: the engine thread owns it.
[<Sealed>]
type StatePool(capacity: int) =
    do if capacity < 0 then invalidArg (nameof capacity) "Slot count cannot be negative"

    let refs = Array.zeroCreate<int> capacity
    let free = Array.init capacity (fun i -> capacity - 1 - i)
    let mutable freeCount = capacity
    let cachedUnder = Array.zeroCreate<int64> capacity
    let cached = Array.zeroCreate<bool> capacity
    let cache = Dictionary<int64, int>()
    // Reclaimable registered slots (only the cache references them): intrusive LRU list.
    let prev = Array.create capacity -1
    let next = Array.create capacity -1
    let inLru = Array.zeroCreate<bool> capacity
    let mutable head = -1
    let mutable tail = -1
    let mutable lruCount = 0

    let check (s: int) =
        if uint s >= uint capacity then raise (ArgumentOutOfRangeException(nameof s, s, $"State slot outside the pool of %d{capacity}"))

    let unlink (s: int) =
        let p = prev.[s]
        let n = next.[s]
        if p >= 0 then next.[p] <- n else head <- n
        if n >= 0 then prev.[n] <- p else tail <- p
        prev.[s] <- -1
        next.[s] <- -1
        inLru.[s] <- false
        lruCount <- lruCount - 1

    let append (s: int) =
        prev.[s] <- tail
        next.[s] <- -1
        if tail >= 0 then next.[tail] <- s else head <- s
        tail <- s
        inLru.[s] <- true
        lruCount <- lruCount + 1

    let releaseRef (s: int) =
        refs.[s] <- refs.[s] - 1
        if refs.[s] = 0 then
            free.[freeCount] <- s
            freeCount <- freeCount + 1
        elif refs.[s] = 1 && cached.[s] then append s

    member _.Capacity = capacity
    /// Slots available to allocation (free plus reclaimable registered checkpoints).
    member _.AvailableCount = freeCount + lruCount
    member _.CachedCount = cache.Count
    member _.RefCount(s: int) = check s; refs.[s]
    member _.IsCached(s: int) = check s; cached.[s]
    /// Releasing one reference to slot <paramref name="s"/> makes a slot available (the last owner,
    /// or the last owner besides the checkpoint cache).
    member _.FreesOnRelease(s: int) = check s; refs.[s] = 1 || (refs.[s] = 2 && cached.[s])

    /// A slot with one reference, or -1 when none is free and no registered checkpoint can be dropped.
    member internal _.TryAllocate() : int =
        if freeCount = 0 && head >= 0 then
            // Drop the oldest registered checkpoint nobody else uses.
            let s = head
            unlink s
            cache.Remove cachedUnder.[s] |> ignore
            cached.[s] <- false
            releaseRef s
        if freeCount = 0 then -1
        else
            freeCount <- freeCount - 1
            let s = free.[freeCount]
            refs.[s] <- 1
            s

    member internal _.Retain(s: int) =
        check s
        if refs.[s] <= 0 then invalidOp $"State slot %d{s} is not allocated"
        if inLru.[s] then unlink s
        refs.[s] <- refs.[s] + 1

    member internal _.Release(s: int) =
        check s
        if refs.[s] <= 0 then invalidOp $"State slot %d{s} is not allocated"
        if inLru.[s] then invalidOp $"State slot %d{s} is only referenced by the checkpoint cache"
        releaseRef s

    /// Registers checkpoint <paramref name="s"/> as the state after block registration <paramref name="block"/>.
    member internal _.Register(block: BlockIdentity, s: int) =
        check s
        let key = block.Key
        if refs.[s] <= 0 then invalidOp $"State slot %d{s} is not allocated"
        if not cached.[s] && not (cache.ContainsKey key) then
            cache.[key] <- s
            cachedUnder.[s] <- key
            cached.[s] <- true
            refs.[s] <- refs.[s] + 1

    /// The checkpoint registered after block registration <paramref name="block"/>, or -1. Takes no reference.
    member _.TryLookup(block: BlockIdentity) : int =
        match cache.TryGetValue block.Key with
        | true, s -> s
        | _ -> -1
