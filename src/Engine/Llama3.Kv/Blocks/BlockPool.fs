namespace Llama3.Kv

open System
open System.Collections.Generic

/// One registration of a block: its id and the generation of that registration. A block id is
/// reused once its registration ends (eviction bumps the generation), so the pair, not the id,
/// names registered content. Packed into one 64-bit word.
[<Struct; CustomEquality; NoComparison>]
type BlockIdentity =
    val Block: int
    val Generation: int

    new(block, generation) = { Block = block; Generation = generation }

    /// No block: the parent of the first block of a sequence, or a failed lookup.
    static member None = BlockIdentity(-1, 0)

    member i.IsNone = i.Block < 0
    /// The identity as one 64-bit key (generation in the high word).
    member i.Key = (int64 i.Generation <<< 32) ||| int64 (uint32 i.Block)
    member i.Same(o: BlockIdentity) = i.Block = o.Block && i.Generation = o.Generation

    override i.Equals(other: obj) =
        match other with
        | :? BlockIdentity as o -> i.Same o
        | _ -> false

    override i.GetHashCode() = i.Block ^^^ (i.Generation * -1640531535)
    override i.ToString() = if i.IsNone then "none" else $"%d{i.Block}@%d{i.Generation}"

    interface IEquatable<BlockIdentity> with
        member i.Equals(o: BlockIdentity) = i.Same o

/// Host-side metadata of the device KV blocks, as struct-of-arrays indexed by block id.
///
/// A block is referenced by live sequences (running requests) and by parked sequences (sessions
/// between their requests); the two counts are kept apart. A block nobody references is free in
/// one of two lists:
/// - clean: not registered, reused first;
/// - reclaimable (LRU): still registered, so an identical prefix can revive it; evicted oldest
///   first when no clean block is left, which ends its registration.
///
/// Registration (sealing) makes a full block of exact KV findable by its chained hash. A lookup
/// accepts a block only if its tokens, namespace and extra key are equal AND it was registered under
/// the very parent registration the caller matched one level up (<see cref="BlockIdentity"/>), which
/// must still be current. A walk from the root therefore only crosses current registrations, each
/// verified by content and by its parent's identity: the hash is only the index, and a collision is
/// a miss. A registration whose parent's registration ended (an orphan) can never be reached again;
/// it keeps its hash slot only until a block with the same hash is sealed, which evicts it.
/// Mutators are internal to the manager. Not thread-safe: the engine thread owns it.
[<Sealed>]
type BlockPool(capacity: int, blockSize: int) =
    do
        if capacity <= 0 then invalidArg (nameof capacity) "The pool needs at least one block"
        if blockSize <= 0 || blockSize &&& (blockSize - 1) <> 0 then
            invalidArg (nameof blockSize) $"Block size must be a positive power of two, got %d{blockSize}"
        if int64 capacity * int64 blockSize > int64 Array.MaxLength then
            invalidArg (nameof capacity) $"%d{capacity} blocks of %d{blockSize} tokens exceed the largest array"

    let liveRefs = Array.zeroCreate<int> capacity
    let parkedRefs = Array.zeroCreate<int> capacity
    let hashed = Array.zeroCreate<bool> capacity
    let hashes = Array.zeroCreate<BlockHash> capacity
    /// Registration generation: bumped whenever a registration ends, so a child registered under
    /// an earlier registration of the same block id never matches the new one.
    let generations = Array.zeroCreate<int> capacity
    let parentBlocks = Array.create capacity -1
    let parentGenerations = Array.zeroCreate<int> capacity
    let namespaces = Array.zeroCreate<uint64> capacity
    let extras = Array.zeroCreate<uint64> capacity
    let contents = Array.zeroCreate<int> (capacity * blockSize)
    let table = Dictionary<BlockHash, int>()

    // Clean blocks: a stack (most recently freed first keeps the working set warm).
    let clean = Array.init capacity (fun i -> capacity - 1 - i)
    let mutable cleanCount = capacity

    // Reclaimable blocks: an intrusive doubly linked list, head = least recently freed.
    let prev = Array.create capacity -1
    let next = Array.create capacity -1
    let inLru = Array.zeroCreate<bool> capacity
    let mutable head = -1
    let mutable tail = -1
    let mutable lruCount = 0

    /// Blocks referenced by at least one parked sequence (what sessions pin).
    let mutable parkedAny = 0
    /// Blocks referenced by parked sequences and by nothing live (all a session trim could free).
    let mutable parkedOnly = 0

    let check (b: int) =
        if uint b >= uint capacity then raise (ArgumentOutOfRangeException(nameof b, b, $"Block id outside the pool of %d{capacity}"))

    let unlink (b: int) =
        let p = prev.[b]
        let n = next.[b]
        if p >= 0 then next.[p] <- n else head <- n
        if n >= 0 then prev.[n] <- p else tail <- p
        prev.[b] <- -1
        next.[b] <- -1
        inLru.[b] <- false
        lruCount <- lruCount - 1

    let append (b: int) =
        prev.[b] <- tail
        next.[b] <- -1
        if tail >= 0 then next.[tail] <- b else head <- b
        tail <- b
        inLru.[b] <- true
        lruCount <- lruCount + 1

    /// Registrations ended so far: a chain checked at this count is still current.
    let mutable ended = 0L

    let unregister (b: int) =
        if hashed.[b] then
            table.Remove hashes.[b] |> ignore
            hashed.[b] <- false
            generations.[b] <- generations.[b] + 1
            ended <- ended + 1L

    /// A block whose last reference went away joins the free lists.
    let freed (b: int) =
        if hashed.[b] then append b
        else
            clean.[cleanCount] <- b
            cleanCount <- cleanCount + 1

    let refCount (b: int) = liveRefs.[b] + parkedRefs.[b]

    /// Ends the registration of an orphan; a free one moves from the reclaimable list to the clean stack.
    let evictOrphan (b: int) =
        unregister b
        if inLru.[b] then
            unlink b
            clean.[cleanCount] <- b
            cleanCount <- cleanCount + 1

    let requireHeld (b: int) =
        if refCount b = 0 && not inLru.[b] then invalidOp $"Block %d{b} is free; allocate it before referencing it"

    /// The registration <paramref name="id"/> still holds (none counts as current).
    let isCurrent (id: BlockIdentity) =
        id.Block < 0 || (hashed.[id.Block] && generations.[id.Block] = id.Generation)

    /// Registered block <paramref name="b"/> was registered under <paramref name="parent"/>, and that
    /// registration still holds.
    let parentMatches (b: int) (parent: BlockIdentity) =
        parentBlocks.[b] = parent.Block && parentGenerations.[b] = parent.Generation && isCurrent parent

    /// Registered block <paramref name="b"/> lost its parent's registration: no walk reaches it.
    let orphaned (b: int) =
        parentBlocks.[b] >= 0
        && not (hashed.[parentBlocks.[b]] && generations.[parentBlocks.[b]] = parentGenerations.[b])

    let contentMatches (b: int) (parent: BlockIdentity) (ns: uint64) (extra: uint64) (tokens: ReadOnlySpan<int>) =
        parentMatches b parent
        && namespaces.[b] = ns
        && extras.[b] = extra
        && tokens.Length = blockSize
        && tokens.SequenceEqual(ReadOnlySpan<int>(contents, b * blockSize, blockSize))

    let updateParked (b: int) (wasAny: bool) (wasOnly: bool) =
        let isAny = parkedRefs.[b] > 0
        let isOnly = isAny && liveRefs.[b] = 0
        if isAny <> wasAny then parkedAny <- parkedAny + (if isAny then 1 else -1)
        if isOnly <> wasOnly then parkedOnly <- parkedOnly + (if isOnly then 1 else -1)

    member _.Capacity = capacity
    member _.BlockSize = blockSize

    /// Blocks available to allocation (clean plus reclaimable).
    member _.FreeCount = cleanCount + lruCount
    member _.CleanCount = cleanCount
    member _.ReclaimableCount = lruCount
    /// Blocks pinned by sessions (referenced by at least one parked sequence).
    member _.ParkedBlocks = parkedAny
    /// Blocks referenced only by parked sequences: an upper bound of what trimming sessions frees.
    member _.ParkedOnlyBlocks = parkedOnly
    member _.HashedCount = table.Count
    /// Registrations ended so far (eviction of reclaimable blocks and of orphans); monotonic.
    member _.EndedRegistrations = ended

    member _.LiveRefs(b: int) = check b; liveRefs.[b]
    member _.ParkedRefs(b: int) = check b; parkedRefs.[b]
    member _.RefCount(b: int) = check b; refCount b
    member _.IsHashed(b: int) = check b; hashed.[b]
    member _.IsReclaimable(b: int) = check b; inLru.[b]
    member _.Hash(b: int) = check b; hashes.[b]
    member _.Generation(b: int) = check b; generations.[b]
    /// The current registration of block <paramref name="b"/> (meaningful while it is hashed).
    member _.Identity(b: int) = check b; BlockIdentity(b, generations.[b])
    /// Whether registration <paramref name="id"/> still holds.
    member _.IsCurrent(id: BlockIdentity) =
        if not id.IsNone then check id.Block
        isCurrent id

    /// The registration with exactly this content made under registration <paramref name="parent"/>
    /// (<see cref="BlockIdentity.None"/> for the first block of a sequence), or none. Takes no reference.
    member _.TryLookup(hash: BlockHash, parent: BlockIdentity, ns: uint64, extra: uint64, tokens: ReadOnlySpan<int>) : BlockIdentity =
        match table.TryGetValue hash with
        | true, b when contentMatches b parent ns extra tokens -> BlockIdentity(b, generations.[b])
        | _ -> BlockIdentity.None

    /// Takes a free block with one live reference: a clean one, else the oldest reclaimable one
    /// (its registration ends). Returns -1 when the pool is exhausted.
    member internal _.TryAllocate() : int =
        let b =
            if cleanCount > 0 then
                cleanCount <- cleanCount - 1
                clean.[cleanCount]
            elif head >= 0 then
                let b = head
                unlink b
                unregister b
                b
            else -1
        if b >= 0 then liveRefs.[b] <- 1
        b

    /// One more live reference (a fork, a prefix hit, a resumed session). Revives a reclaimable block.
    member internal _.AddLive(b: int) =
        check b
        requireHeld b
        if inLru.[b] then unlink b
        let wasAny, wasOnly = parkedRefs.[b] > 0, parkedRefs.[b] > 0 && liveRefs.[b] = 0
        liveRefs.[b] <- liveRefs.[b] + 1
        updateParked b wasAny wasOnly

    member internal _.RemoveLive(b: int) =
        check b
        if liveRefs.[b] <= 0 then invalidOp $"Block %d{b} has no live reference to remove"
        let wasAny, wasOnly = parkedRefs.[b] > 0, parkedRefs.[b] > 0 && liveRefs.[b] = 0
        liveRefs.[b] <- liveRefs.[b] - 1
        updateParked b wasAny wasOnly
        if refCount b = 0 then freed b

    member internal _.AddParked(b: int) =
        check b
        requireHeld b
        if inLru.[b] then unlink b
        let wasAny, wasOnly = parkedRefs.[b] > 0, parkedRefs.[b] > 0 && liveRefs.[b] = 0
        parkedRefs.[b] <- parkedRefs.[b] + 1
        updateParked b wasAny wasOnly

    member internal _.RemoveParked(b: int) =
        check b
        if parkedRefs.[b] <= 0 then invalidOp $"Block %d{b} has no parked reference to remove"
        let wasAny, wasOnly = parkedRefs.[b] > 0, parkedRefs.[b] > 0 && liveRefs.[b] = 0
        parkedRefs.[b] <- parkedRefs.[b] - 1
        updateParked b wasAny wasOnly
        if refCount b = 0 then freed b

    /// Registers block <paramref name="b"/> (full, exact KV) under the current registration
    /// <paramref name="parent"/> (none for the first block) and returns the registration that now
    /// stands for this content: b's own, an identical one made earlier under the same parent (b stays
    /// private), or none when the parent's registration ended, when b is already registered under
    /// another hash, or when the hash indexes other content whose parent registration is current (a
    /// collision: the chain stops there). An orphan holding the hash is evicted first.
    member internal _.Seal(b: int, hash: BlockHash, parent: BlockIdentity, ns: uint64, extra: uint64, tokens: ReadOnlySpan<int>) : BlockIdentity =
        check b
        if refCount b = 0 then invalidOp $"Block %d{b} is free; only a held block can be sealed"
        if tokens.Length <> blockSize then invalidArg (nameof tokens) $"A sealed block holds %d{blockSize} tokens, got %d{tokens.Length}"
        if not parent.IsNone then check parent.Block
        if not (isCurrent parent) then BlockIdentity.None
        else
            // -1: register b; otherwise the decided result (a block id, or -2 for none).
            let decision =
                match table.TryGetValue hash with
                | true, r when contentMatches r parent ns extra tokens -> r
                | true, r when orphaned r ->
                    evictOrphan r
                    if hashed.[b] then -2 else -1
                | true, _ -> -2
                | _ when hashed.[b] -> -2
                | _ -> -1
            if decision >= 0 then BlockIdentity(decision, generations.[decision])
            elif decision = -2 then BlockIdentity.None
            else
                table.[hash] <- b
                hashed.[b] <- true
                hashes.[b] <- hash
                parentBlocks.[b] <- parent.Block
                parentGenerations.[b] <- parent.Generation
                namespaces.[b] <- ns
                extras.[b] <- extra
                tokens.CopyTo(Span<int>(contents, b * blockSize, blockSize))
                BlockIdentity(b, generations.[b])
