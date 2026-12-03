namespace Llama3.Kv

open System
open System.Collections.Generic

type internal SessionEntry(sequence: Sequence, node: LinkedListNode<string>) =
    member val Sequence = sequence with get, set
    member _.Node = node

/// What a round of session trimming must reach.
[<Struct>]
type internal TrimGoal =
    /// Blocks for the next <c>count</c> tokens of <c>requester</c> (free blocks, or blocks of its
    /// write range that become writable once sessions stop sharing them).
    | Writable of requester: Sequence * count: int
    /// The blocks pinned by sessions back within the session budget.
    | WithinBudget

/// Paged KV bookkeeping for the engine: which device blocks each sequence owns, which full blocks
/// can be shared by prefix, which copies the device must replay, and what sessions keep between
/// their requests. It never touches KV data: the backends do, following the block tables and the
/// copy lists.
///
/// Guarantees (covered by tests):
/// - a sequence only reads KV it computed or KV registered for identical tokens, namespace and extra
///   key after the identical registered parent (content and identity verified at every depth);
///   registered or shared blocks are copied before any write;
/// - Open never leaves the last prompt token computed (its logits are needed);
/// - a recurrent sequence keeps the checkpoints of the geometric retention (at most log2 of its
///   blocks + 1), written by the device during the step that computes their boundary;
/// - sessions give blocks and state slots to work at least as urgent as the work that parked them
///   (any work, through Reserve's last resort), least recently used first, trimmed from their end,
///   and only when that covers the shortfall;
/// - the blocks pinned by sessions never exceed the session budget;
/// - Reserve is all or nothing; copies are safe to replay in issue order before the next step.
///
/// Not thread-safe: the engine thread owns it.
[<Sealed>]
type KvManager(config: KvConfig) =
    let config = config.Validate()
    let identity = obj ()
    let bs = config.BlockSize
    let pool = BlockPool(config.Blocks, bs)
    let states = StatePool(config.StateSlots)
    let recurrent = config.StateSlots > 0
    let blockCopies = List<BlockCopy>()
    let stateCopies = List<StateCopy>()
    let sessions = Dictionary<string, SessionEntry>(StringComparer.Ordinal)
    /// Session names, least recently parked first.
    let sessionOrder = LinkedList<string>()
    /// Parked sessions per priority (few distinct levels): whether some session may yield a state
    /// slot to a request is answered without scanning the sessions.
    let sessionsAt = Dictionary<int, int>()
    let mutable nextId = 0L
    /// Bumped by every change that can alter what reclaiming could free.
    let mutable version = 0L
    // Last failed reclaim: a request no more urgent, needing no fewer blocks, fails again until something changes.
    let mutable failedVersion = -1L
    let mutable failedPriority = 0
    let mutable failedNeeded = 0
    // Scratch for reclaim planning, reused across calls.
    let candidateRefs = Dictionary<int, int>()
    let dropRefs = Dictionary<int, int>()
    /// Blocks of the requester's write range that only parked sequences keep from being writable.
    let credited = HashSet<int>()
    /// The sessions of an exclusive-tail plan and how far each is trimmed (reused).
    let exclusivePlan = List<struct (string * Sequence * int)>()
    /// Blocks every reclaim plan visited so far (a measure of planning work, for tests).
    let mutable planVisits = 0L
    /// Chain entries found current by every repairChain so far (its scanning work, for tests).
    let mutable chainChecks = 0L

    let changed () = version <- version + 1L

    let blocksFor (tokens: int) = (tokens + bs - 1) / bs

    let isParked (s: Sequence) =
        match s.Owner with
        | Parked _ -> true
        | _ -> false

    let requireOwn (s: Sequence) =
        if not (obj.ReferenceEquals(s.Manager, identity)) then invalidArg (nameof s) $"Sequence %d{s.Id} belongs to another KV manager"

    let requireLive (s: Sequence) =
        requireOwn s
        match s.Owner with
        | Live -> ()
        | other -> invalidOp $"Sequence %d{s.Id} is %A{other}, not live"

    let removeRef (s: Sequence) (b: int) = if isParked s then pool.RemoveParked b else pool.RemoveLive b

    let writable (b: int) = pool.RefCount b = 1 && not (pool.IsHashed b)

    let dropBlocks (s: Sequence) (keep: int) =
        while s.BlockCount > keep do
            removeRef s (s.PopBlock())

    let hasSpliced (s: Sequence) (first: int) (count: int) =
        s.Provenance.Slice(first, count).IndexOf Provenance.Spliced >= 0

    /// Gives back the slots of the checkpoints planned for a step that did not commit them.
    let releasePlanned (s: Sequence) =
        for struct (_, slot) in s.Planned do states.Release slot
        s.ClearPlanned()

    /// The geometric retention: with <paramref name="computed"/> tokens computed (n whole blocks),
    /// the checkpoint at the end of block i is kept while n - i < 2^(tz(i) + 1), tz the trailing
    /// zeros of i. One i per power of two qualifies (at most log2 n + 1 kept), and as n grows the
    /// rule only ever turns false, so for a sequence computed forward since its last rollback a
    /// rollback by d blocks restarts at most about 2d blocks back (after a rollback the checkpoints
    /// dropped before it are gone).
    let keeps (boundary: int) (computed: int) =
        let i = boundary / bs
        i > 0 && boundary <= computed
        && int64 (computed / bs - i) < (2L <<< Numerics.BitOperations.TrailingZeroCount i)

    /// The checkpoints registered for other sequences: the one at the end of the last block of the
    /// shared namespace (a system prompt) and the one at the request's prompt boundary.
    let registers (s: Sequence) (boundary: int) =
        boundary > 0
        && (boundary = s.PromptBoundary
            || (s.Salt <> 0UL && boundary = min s.PromptBoundary ((s.SaltOffset / bs) * bs)))

    /// Applies the retention to the checkpoints of <paramref name="s"/> with
    /// <paramref name="computed"/> tokens computed, then the cap (oldest first).
    let retain (s: Sequence) (computed: int) =
        let mutable i = 0
        while i < s.Checkpoints.Length do
            let struct (boundary, slot) = s.Checkpoints.[i]
            if keeps boundary computed then i <- i + 1
            else
                s.RemoveCheckpointAt i |> ignore
                states.Release slot
        while s.Checkpoints.Length > config.CheckpointsPerSequence do
            let struct (_, oldest) = s.ShiftCheckpoint()
            states.Release oldest

    /// Rolls <paramref name="s"/> back to its first <paramref name="n"/> tokens. Recurrent state is
    /// only valid where it was computed or checkpointed, so Computed may fall to the newest
    /// checkpoint at or before it (the tokens after it are recomputed).
    let truncate (s: Sequence) (n: int) =
        if n < 0 || n > s.Length then raise (ArgumentOutOfRangeException(nameof n, n, $"Sequence %d{s.Id} has %d{s.Length} tokens"))
        if recurrent then releasePlanned s
        let mutable computed = min s.Computed n
        if recurrent && computed < s.Computed then
            while s.Checkpoints.Length > 0 && (let struct (boundary, _) = s.Checkpoints.[s.Checkpoints.Length - 1] in boundary > computed) do
                let struct (_, slot) = s.PopCheckpoint()
                states.Release slot
            if s.Checkpoints.Length > 0 then
                let struct (boundary, slot) = s.Checkpoints.[s.Checkpoints.Length - 1]
                computed <- boundary
                stateCopies.Add { Source = slot; Destination = s.StateSlot }
            else
                computed <- 0
                stateCopies.Add { Source = -1; Destination = s.StateSlot }
        s.SetLength n
        s.SetComputed computed
        s.TruncateSealed(computed / bs)
        dropBlocks s (blocksFor computed)

    let releaseState (s: Sequence) =
        releasePlanned s
        while s.Checkpoints.Length > 0 do
            let struct (_, slot) = s.PopCheckpoint()
            states.Release slot
        if s.StateSlot >= 0 then
            states.Release s.StateSlot
            s.SetState -1

    /// Frees everything a sequence holds (live or parked).
    let releaseAll (s: Sequence) =
        dropBlocks s 0
        releaseState s
        s.SetOwner Released

    let removeSession (name: string) =
        match sessions.TryGetValue name with
        | true, entry ->
            sessions.Remove name |> ignore
            sessionOrder.Remove entry.Node
            let p = entry.Sequence.Priority
            if sessionsAt.[p] = 1 then sessionsAt.Remove p |> ignore else sessionsAt.[p] <- sessionsAt.[p] - 1
            entry
        | _ -> invalidOp $"No session named '%s{name}'"

    /// Drops the last block of a parked session (more when recurrent state must roll back further).
    /// Removes the session when nothing is left.
    let trimTail (name: string) (s: Sequence) =
        truncate s ((s.BlockCount - 1) * bs)
        if s.BlockCount = 0 then
            removeSession name |> ignore
            releaseAll s
        changed ()

    /// Blocks <see cref="KvManager.Reserve"/> needs for the next <paramref name="count"/> tokens (validated by the caller).
    let blocksNeeded (s: Sequence) (count: int) =
        if count = 0 then 0
        else
            let first = s.Computed / bs
            let last = (s.Computed + count - 1) / bs
            let mutable needed = 0
            for index in first .. last do
                if index >= s.BlockCount || not (writable s.Blocks.[index]) then needed <- needed + 1
            needed

    /// Fills <c>credited</c> with the blocks of the write range of <paramref name="s"/> that are
    /// unregistered, held live by s alone and kept from being writable only by parked sequences.
    let creditFor (s: Sequence) (count: int) =
        credited.Clear()
        if count > 0 then
            let last = min ((s.Computed + count - 1) / bs) (s.BlockCount - 1)
            for index in s.Computed / bs .. last do
                let b = s.Blocks.[index]
                if not (pool.IsHashed b) && pool.LiveRefs b = 1 && pool.ParkedRefs b > 0 then credited.Add b |> ignore

    let pending (goal: TrimGoal) =
        match goal with
        | Writable(s, count) -> pool.FreeCount < blocksNeeded s count
        | WithinBudget -> pool.ParkedBlocks > config.SessionBudgetBlocks

    /// Sessions that may give way to work of <paramref name="priority"/>, least recently used first.
    let candidates (priority: int) =
        let result = List<struct (string * Sequence)>()
        let mutable node = sessionOrder.First
        while not (isNull node) do
            let entry = sessions.[node.Value]
            if entry.Sequence.Priority >= priority then result.Add(struct (node.Value, entry.Sequence))
            node <- node.Next
        result

    /// Plans what the candidates may drop. A block is releasable when only candidates park it and
    /// dropping it gains something: nothing live holds it, or (<paramref name="unpinOnly"/>) live
    /// holders are allowed, or it is a credited block of the requester. A block a live sequence
    /// holds is passed over: dropping a session's reference to it loses nothing (the live holder
    /// keeps it, and its registration, which the session matches again when it resumes) and reaches
    /// the blocks under it. For each candidate: the tail it may drop (down to its deepest releasable
    /// block reached that way), and the tail that gains at once whatever the others do (down to the
    /// deepest block it holds alone, passing only live-held blocks). Also returns the distinct blocks
    /// that dropping every such tail gains. Dropping a block only a protected session also holds
    /// would destroy a session for nothing, so tails stop at the first block that is neither
    /// releasable nor live-held.
    let planTrim (list: List<struct (string * Sequence)>) (unpinOnly: bool) =
        candidateRefs.Clear()
        for struct (_, s) in list do
            planVisits <- planVisits + int64 s.BlockCount
            for b in s.Blocks do
                candidateRefs.[b] <- (match candidateRefs.TryGetValue b with | true, n -> n + 1 | _ -> 1)
        let gains (b: int) = unpinOnly || pool.LiveRefs b = 0 || credited.Contains b
        let releasable (b: int) = gains b && candidateRefs.[b] = pool.ParkedRefs b
        dropRefs.Clear()
        let suffixes = Array.zeroCreate<int> list.Count
        let exclusive = Array.zeroCreate<int> list.Count
        for i in 0 .. list.Count - 1 do
            let struct (_, s) = list.[i]
            let mutable k = s.BlockCount - 1
            let mutable alone = true
            while k >= 0 && (releasable s.Blocks.[k] || pool.LiveRefs s.Blocks.[k] > 0) do
                let b = s.Blocks.[k]
                if releasable b then
                    dropRefs.[b] <- (match dropRefs.TryGetValue b with | true, n -> n + 1 | _ -> 1)
                    suffixes.[i] <- s.BlockCount - k
                    if alone && pool.ParkedRefs b = 1 then exclusive.[i] <- s.BlockCount - k else alone <- false
                k <- k - 1
        let mutable gained = 0
        for KeyValue(b, n) in dropRefs do
            if n = pool.ParkedRefs b then gained <- gained + 1
        suffixes, exclusive, gained

    /// Trims candidates until <paramref name="goal"/> is reached, least recently used first, from
    /// their end: first the tails each holds alone (every dropped block gains at once), then, if
    /// still short, the shared tails the plan allows.
    let trimSessions (list: List<struct (string * Sequence)>) (suffixes: int[]) (exclusive: int[]) (goal: TrimGoal) =
        let trimmed = Array.zeroCreate<int> list.Count
        let pass (allowed: int -> int) =
            let mutable i = 0
            while pending goal && i < list.Count do
                let struct (name, s) = list.[i]
                let mutable allowance = allowed i - trimmed.[i]
                while pending goal && allowance > 0 && s.Owner <> Released do
                    let before = s.BlockCount
                    trimTail name s
                    let dropped = before - s.BlockCount
                    trimmed.[i] <- trimmed.[i] + dropped
                    allowance <- allowance - dropped
                i <- i + 1
        pass (fun i -> exclusive.[i])
        pass (fun i -> suffixes.[i])

    /// The tail of <paramref name="s"/> it parks alone, as the full plan (planTrim) computes its
    /// exclusive tail: from its end, blocks only s parks that gain when dropped (counted), blocks a
    /// live sequence holds that would gain nothing (passed over), down to the first other block.
    /// Returns the blocks to drop, those gained, and whether the plan could tell: a live block that
    /// would gain but that other sessions park too ends the exclusive tail or is passed over
    /// depending on whether they all yield, which only the full plan knows. The walk stops once
    /// <paramref name="enough"/> blocks are gained, so it costs what it gives.
    let exclusiveTail (s: Sequence) (gains: int -> bool) (enough: int) =
        let mutable k = s.BlockCount - 1
        let mutable extent = 0
        let mutable gained = 0
        let mutable go = true
        let mutable decided = true
        while go && k >= 0 && gained < enough do
            let b = s.Blocks.[k]
            planVisits <- planVisits + 1L
            if gains b then
                if pool.ParkedRefs b = 1 then
                    gained <- gained + 1
                    extent <- s.BlockCount - k
                else
                    go <- false
                    if pool.LiveRefs b > 0 then decided <- false
            elif pool.LiveRefs b = 0 then go <- false
            k <- k - 1
        struct (extent, gained, decided)

    /// Reaches <paramref name="goal"/> by trimming only the tails sessions park alone, least
    /// recently used first, when those cover it: the first pass of the full plan, found by walking
    /// the sessions in order and from each end only down to what it trims (the blocks freed, plus
    /// the blocks live sequences hold at the end of the sessions passed: a session trimmed down to a
    /// prefix running requests hold is walked again), with no allocation in steady state.
    /// False, with nothing trimmed, when they do not cover it or the full plan must decide.
    let trimExclusive (priority: int) (gains: int -> bool) (short: int) (skip: string) (goal: TrimGoal) =
        exclusivePlan.Clear()
        let mutable covered = 0
        let mutable decided = true
        let mutable node = sessionOrder.First
        while decided && covered < short && not (isNull node) do
            let entry = sessions.[node.Value]
            if entry.Sequence.Priority >= priority && not (String.Equals(node.Value, skip, StringComparison.Ordinal)) then
                let struct (extent, gained, sure) = exclusiveTail entry.Sequence gains (short - covered)
                decided <- sure
                if extent > 0 then
                    exclusivePlan.Add(struct (node.Value, entry.Sequence, extent))
                    covered <- covered + gained
            node <- node.Next
        if not decided || covered < short then
            exclusivePlan.Clear()
            false
        else
            for struct (name, seq, extent) in exclusivePlan do
                let mutable allowance = extent
                while pending goal && allowance > 0 && seq.Owner <> Released do
                    let before = seq.BlockCount
                    trimTail name seq
                    allowance <- allowance - (before - seq.BlockCount)
            exclusivePlan.Clear()
            true

    /// Makes the next <paramref name="count"/> tokens of <paramref name="s"/> reservable by
    /// trimming sessions that may yield to <paramref name="priority"/>. Trims nothing unless the
    /// plan covers the whole shortfall.
    let reclaim (s: Sequence) (count: int) (priority: int) =
        let needed = blocksNeeded s count
        if pool.FreeCount >= needed then true
        else
            creditFor s count
            if pool.FreeCount + pool.ParkedOnlyBlocks + credited.Count < needed then false
            // A failed plan stays failed for a request no more urgent, needing no fewer blocks and
            // with nothing to credit, until something changes (its candidates and gains are a subset).
            elif credited.Count = 0 && failedVersion = version && priority >= failedPriority && needed >= failedNeeded then false
            elif trimExclusive priority (fun b -> pool.LiveRefs b = 0 || credited.Contains b) (needed - pool.FreeCount) null (Writable(s, count)) then
                not (pending (Writable(s, count)))
            else
                let list = candidates priority
                let suffixes, exclusive, gained = planTrim list false
                if pool.FreeCount + gained < needed then
                    failedVersion <- version
                    failedPriority <- priority
                    failedNeeded <- needed
                    false
                else
                    trimSessions list suffixes exclusive (Writable(s, count))
                    not (pending (Writable(s, count)))

    /// Frees a recurrent state slot from sessions that may yield to <paramref name="priority"/>,
    /// least recently used first: checkpoints whose release makes a slot available (oldest first),
    /// then whole sessions (their live slot is theirs alone).
    let reclaimState (priority: int) =
        if states.AvailableCount > 0 then true
        else
            let list = candidates priority
            let mutable i = 0
            while states.AvailableCount = 0 && i < list.Count do
                let struct (_, s) = list.[i]
                let mutable c = 0
                while states.AvailableCount = 0 && c < s.Checkpoints.Length do
                    let struct (_, slot) = s.Checkpoints.[c]
                    if states.FreesOnRelease slot then
                        s.RemoveCheckpointAt c |> ignore
                        states.Release slot
                        changed ()
                    else c <- c + 1
                i <- i + 1
            i <- 0
            while states.AvailableCount = 0 && i < list.Count do
                let struct (name, s) = list.[i]
                removeSession name |> ignore
                releaseAll s
                changed ()
                i <- i + 1
            states.AvailableCount > 0

    let allocateState (priority: int) =
        let slot = states.TryAllocate()
        if slot >= 0 then slot
        elif reclaimState priority then states.TryAllocate()
        else -1

    /// Keeps the blocks pinned by sessions within budget after <paramref name="parked"/> was parked
    /// at <paramref name="priority"/>. Other sessions that may yield give their tails first (those
    /// they pin alone, then shared ones); the newly parked session is trimmed last and as far as
    /// needed. Only Park raises the pinned count, and removing the new session entirely restores the
    /// count before it, so the budget holds at all times.
    let enforceBudget (parked: Sequence) (name: string) (priority: int) =
        if pool.ParkedBlocks > config.SessionBudgetBlocks
           && not (trimExclusive priority (fun _ -> true) (pool.ParkedBlocks - config.SessionBudgetBlocks) name WithinBudget) then
            let list = candidates priority
            list.RemoveAll(fun (struct (n, _)) -> n = name) |> ignore
            credited.Clear()
            let suffixes, exclusive, _ = planTrim list true
            trimSessions list suffixes exclusive WithinBudget
            while pool.ParkedBlocks > config.SessionBudgetBlocks && parked.Owner <> Released do
                trimTail name parked

    let newSequence (salt: uint64) (saltOffset: int) (extraKey: uint64) (priority: int) =
        nextId <- nextId + 1L
        let s = Sequence(identity, nextId, bs, salt, saltOffset, extraKey)
        s.SetPriority priority
        s

    let parentOf (s: Sequence) (index: int) = if index = 0 then BlockIdentity.None else s.Chain.[index - 1]

    /// Makes the chain of <paramref name="s"/> extendable and reachable: from the first entry whose
    /// registration has ended (evicted while only cached, or as an orphan), every entry is registered
    /// again from the sequence's own blocks, which hold the same exact KV. The chain is only scanned
    /// when registrations ended since it was last found current, and only up to its last entry
    /// standing for another sequence's block (Sequence.LastForeign): past it every entry is the
    /// sequence's own held block, current whenever the entries before it are, so a conversation
    /// pays for its shared prefix, not for its length. False when re-registering fails (the chain is
    /// cut where it failed and stops).
    let repairChain (s: Sequence) =
        let top = s.SealedBlocks
        if top = 0 || s.ChainCheckedAt = pool.EndedRegistrations then true
        else
            let scanEnd = min top (s.LastForeign + 1)
            let mutable from = 0
            while from < scanEnd && pool.IsCurrent s.Chain.[from] do
                from <- from + 1
            chainChecks <- chainChecks + int64 from
            if from = scanEnd then from <- top
            let mutable index = from
            let mutable ok = true
            while ok && index < top do
                let ns = s.NamespaceOf index
                let canonical =
                    pool.Seal(s.Blocks.[index], s.BlockHashes.[index], parentOf s index, ns, s.ExtraKey, s.Tokens.Slice(index * bs, bs))
                if canonical.IsNone then
                    s.TruncateSealed index
                    s.BreakChain()
                    ok <- false
                else
                    s.SetChain(index, canonical)
                    index <- index + 1
            if ok then s.ChainCheckedAt <- pool.EndedRegistrations
            ok

    /// Extends a sequence whose KV ends on a sealed block boundary with registered blocks of the
    /// same prefix, never covering its last token. Recurrent models stop at the deepest block with
    /// a registered state checkpoint (and restore it).
    let matchPrefix (s: Sequence) =
        let start = s.SealedBlocks
        if not s.ChainBroken && s.Computed = start * bs && s.BlockCount = start && repairChain s then
            let maxBlocks = (s.Length - 1) / bs
            let mutable searching = true
            let mutable b = start
            while searching && b < maxBlocks do
                if hasSpliced s (b * bs) bs then searching <- false
                else
                    let span = s.Tokens.Slice(b * bs, bs)
                    let parentHash = if b = 0 then BlockHash.Root else s.BlockHashes.[b - 1]
                    let ns = s.NamespaceOf b
                    let h = BlockHashing.compute parentHash ns s.ExtraKey span
                    let found = pool.TryLookup(h, parentOf s b, ns, s.ExtraKey, span)
                    if found.IsNone then searching <- false
                    else
                        pool.AddLive found.Block
                        s.PushBlock found.Block
                        s.PushSealed(h, found)
                        b <- b + 1
            if recurrent && s.BlockCount > start then
                let mutable depth = s.BlockCount
                while depth > start && states.TryLookup s.Chain.[depth - 1] < 0 do
                    depth <- depth - 1
                dropBlocks s depth
                s.TruncateSealed depth
                if depth > start then
                    let checkpoint = states.TryLookup s.Chain.[depth - 1]
                    states.Retain checkpoint
                    s.PushCheckpoint(depth * bs, checkpoint)
                    while s.Checkpoints.Length > config.CheckpointsPerSequence do
                        let struct (_, oldest) = s.ShiftCheckpoint()
                        states.Release oldest
                    stateCopies.Add { Source = checkpoint; Destination = s.StateSlot }
            s.SetComputed(s.BlockCount * bs)
            // The checkpoints a resumed sequence kept, under its new length.
            if recurrent then retain s s.Computed

    let validate (request: OpenRequest) =
        if isNull request.Tokens || request.Tokens.Length = 0 then invalidArg (nameof request) "A request needs at least one token"
        if isNull request.Provenance || request.Provenance.Length <> request.Tokens.Length then
            invalidArg (nameof request) "Provenance needs one entry per token"
        if request.SaltOffset < 0 then invalidArg (nameof request) "Salt offset cannot be negative"

    member _.Config = config
    /// Read-only view of the block pool (mutators are internal).
    member _.Pool = pool
    /// Read-only view of the recurrent state slots (mutators are internal).
    member _.States = states

    member _.Stats =
        { FreeBlocks = pool.FreeCount
          ReclaimableBlocks = pool.ReclaimableCount
          ParkedBlocks = pool.ParkedBlocks
          HashedBlocks = pool.HashedCount
          Sessions = sessions.Count
          AvailableStateSlots = states.AvailableCount }

    /// Names of the sessions with a parked sequence, least recently parked first.
    member _.SessionNames = Array.ofSeq sessionOrder

    /// The parked sequence of a session, if any (read-only view).
    member _.TryGetSession(name: string) : Sequence voption =
        match sessions.TryGetValue name with
        | true, e -> ValueSome e.Sequence
        | _ -> ValueNone

    /// Starts the sequence of a request. A session with a parked sequence continues from it under a
    /// new handle: the common token prefix keeps its KV (to the token, partial block included), the
    /// rest is appended, and when the kept part ends on a block boundary registered blocks extend
    /// it. Otherwise a fresh sequence reuses registered blocks of its longest prefix. Allocates no
    /// block (see Reserve); fails (ValueNone) only when a recurrent model has no state slot that
    /// sessions no more urgent than the request could give. Resuming requires the session's salt and
    /// extra key and a salt offset no larger than the request's (the session continues under its own
    /// offset, as private as it was); otherwise its parked sequence is released and a fresh one starts.
    member _.Open(request: OpenRequest) : Sequence voption =
        validate request
        changed ()
        let resumable =
            match request.Session with
            | ValueSome name ->
                match sessions.TryGetValue name with
                | true, entry ->
                    let old = entry.Sequence
                    removeSession name |> ignore
                    // The same salt and key, and no more shared than the request allows (a sequence
                    // whose blocks are private further, such as one restored from a file, continues
                    // under its own offset).
                    if old.Salt = request.Salt && old.SaltOffset <= request.SaltOffset && old.ExtraKey = request.ExtraKey then
                        ValueSome old
                    else
                        releaseAll old
                        ValueNone
                | _ -> ValueNone
            | ValueNone -> ValueNone
        match resumable with
        | ValueSome old ->
            let s = newSequence old.Salt old.SaltOffset old.ExtraKey request.Priority
            old.MoveInto s
            for b in s.Blocks do
                pool.AddLive b
                pool.RemoveParked b
            let kept = s.Tokens.CommonPrefixLength(ReadOnlySpan request.Tokens)
            truncate s (min kept (request.Tokens.Length - 1))
            let from = s.Length
            s.AppendTokens(ReadOnlySpan(request.Tokens, from, request.Tokens.Length - from), ReadOnlySpan(request.Provenance, from, request.Tokens.Length - from))
            s.SetPromptBoundary(((request.Tokens.Length - 1) / bs) * bs)
            matchPrefix s
            ValueSome s
        | ValueNone ->
            let slot = if recurrent then allocateState request.Priority else -1
            if recurrent && slot < 0 then ValueNone
            else
                let s = newSequence request.Salt request.SaltOffset request.ExtraKey request.Priority
                s.SetState slot
                if recurrent then stateCopies.Add { Source = -1; Destination = slot }
                s.AppendTokens(ReadOnlySpan request.Tokens, ReadOnlySpan request.Provenance)
                s.SetPromptBoundary(((request.Tokens.Length - 1) / bs) * bs)
                matchPrefix s
                ValueSome s

    /// Appends tokens to a live sequence (sampled, injected, or a continued prompt).
    member _.Append(s: Sequence, tokens: ReadOnlySpan<int>, provenance: ReadOnlySpan<Provenance>) =
        requireLive s
        if tokens.Length <> provenance.Length then invalidArg (nameof provenance) "Provenance needs one entry per token"
        s.AppendTokens(tokens, provenance)

    /// Blocks <see cref="Reserve"/> would need for the next <paramref name="count"/> tokens.
    member _.BlocksNeeded(s: Sequence, count: int) =
        requireOwn s
        if s.Owner = Released then invalidOp $"Sequence %d{s.Id} is released"
        if count < 0 || count > s.Length - s.Computed then
            raise (ArgumentOutOfRangeException(nameof count, count, $"Sequence %d{s.Id}: %d{s.Computed} computed of %d{s.Length}"))
        blocksNeeded s count

    /// Makes the next <paramref name="count"/> tokens after Computed writable: missing blocks are
    /// allocated, shared or registered blocks in the range are replaced by private ones (a copy is
    /// listed when the block holds earlier tokens of this sequence). Under pressure, sessions that
    /// may yield to this sequence's priority give blocks first, including references that keep a
    /// block of its write range from being writable. All or nothing: false leaves
    /// everything unchanged (the scheduler then preempts or waits).
    member this.Reserve(s: Sequence, count: int) : bool = this.Reserve(s, count, false)

    /// Reserve, where with <paramref name="fromAnySession"/> every parked session may give blocks,
    /// whatever its priority: the last resort of a request that nothing else can serve (sessions are
    /// caches of computed KV, recomputed or restored when they resume), so it never fails while
    /// idle sessions hold the pool.
    member _.Reserve(s: Sequence, count: int, fromAnySession: bool) : bool =
        requireLive s
        if count < 0 || count > s.Length - s.Computed then
            raise (ArgumentOutOfRangeException(nameof count, count, $"Sequence %d{s.Id}: %d{s.Computed} computed of %d{s.Length}"))
        if blocksNeeded s count = 0 then true
        elif not (reclaim s count (if fromAnySession then Int32.MinValue else s.Priority)) then false
        else
            changed ()
            let first = s.Computed / bs
            let last = (s.Computed + count - 1) / bs
            for index in first .. last do
                if index >= s.BlockCount then
                    let b = pool.TryAllocate()
                    if b < 0 then invalidOp "Block pool exhausted after a successful reservation check"
                    s.PushBlock b
                else
                    let old = s.Blocks.[index]
                    if not (writable old) then
                        let b = pool.TryAllocate()
                        if b < 0 then invalidOp "Block pool exhausted after a successful reservation check"
                        // Only the block that already holds this sequence's earlier tokens needs its content.
                        if index = first && s.Computed % bs <> 0 then blockCopies.Add { Source = old; Destination = b }
                        s.SetBlock(index, b)
                        pool.RemoveLive old
            true

    /// Records that the KV of the next <paramref name="count"/> tokens was written. Full blocks of
    /// exact KV are sealed (registered for prefix sharing, or matched to an identical registered
    /// block); a block holding Spliced tokens, or a hash already used by other content, stops
    /// sealing for the rest of the sequence. Recurrent models record the checkpoints PlanCheckpoints
    /// planned for these tokens (the device wrote them during the step), register the ones other
    /// sequences start from (the end of the shared namespace, the prompt boundary) when their block
    /// is sealed, and apply the geometric retention.
    member _.Commit(s: Sequence, count: int) =
        requireLive s
        if count < 0 || count > s.Length - s.Computed then
            raise (ArgumentOutOfRangeException(nameof count, count, $"Sequence %d{s.Id}: %d{s.Computed} computed of %d{s.Length}"))
        if count > s.BlockCount * bs - s.Computed then invalidOp $"Sequence %d{s.Id}: reserve blocks before committing"
        if count > 0 then
            for index in s.Computed / bs .. (s.Computed + count - 1) / bs do
                if not (writable s.Blocks.[index]) then invalidOp $"Sequence %d{s.Id}: block %d{s.Blocks.[index]} is shared or sealed; reserve before writing"
            let computed = s.Computed + count
            s.SetComputed computed
            if not s.ChainBroken && s.SealedBlocks < computed / bs && repairChain s then
                while not s.ChainBroken && s.SealedBlocks < computed / bs do
                    let index = s.SealedBlocks
                    if hasSpliced s (index * bs) bs then s.BreakChain()
                    else
                        let parentHash = if index = 0 then BlockHash.Root else s.BlockHashes.[index - 1]
                        let ns = s.NamespaceOf index
                        let span = s.Tokens.Slice(index * bs, bs)
                        let h = BlockHashing.compute parentHash ns s.ExtraKey span
                        let canonical = pool.Seal(s.Blocks.[index], h, parentOf s index, ns, s.ExtraKey, span)
                        if canonical.IsNone then s.BreakChain() else s.PushSealed(h, canonical)
            if recurrent then
                // The device wrote the planned checkpoints during the step.
                for struct (boundary, slot) in s.Planned do
                    if boundary <= computed then
                        s.PushCheckpoint(boundary, slot)
                        if registers s boundary && s.SealedBlocks >= boundary / bs then states.Register(s.Chain.[boundary / bs - 1], slot)
                    else states.Release slot
                s.ClearPlanned()
                retain s computed

    /// Plans the recurrent-state checkpoints of the next <paramref name="count"/> tokens of
    /// <paramref name="s"/> (reserved, not yet computed): for each block boundary b they reach that
    /// the retention keeps once they are computed, or that is registered for other sequences, a slot
    /// is taken (none when no slot is available: that checkpoint is not taken). Writes, in order,
    /// the row of the chunk after which the state is the one at b (b - Computed - 1) into
    /// <paramref name="rows"/> and the slot into <paramref name="slots"/>; returns how many (at most
    /// min(count, count / BlockSize + 1), the room both spans need). The device writes each checkpoint during the step; Commit records
    /// them. Checkpoints the retention will drop at that point are given back first. Without
    /// recurrent state: 0.
    member _.PlanCheckpoints(s: Sequence, count: int, rows: Span<int>, slots: Span<int>) : int =
        requireLive s
        if count < 0 || count > s.Length - s.Computed then
            raise (ArgumentOutOfRangeException(nameof count, count, $"Sequence %d{s.Id}: %d{s.Computed} computed of %d{s.Length}"))
        if count > s.BlockCount * bs - s.Computed then invalidOp $"Sequence %d{s.Id}: reserve blocks before planning"
        if not recurrent || count = 0 then 0
        else
            releasePlanned s
            let first = s.Computed
            let last = first + count
            // The boundaries in (first, last]: at most min(count, count / bs + 1).
            let room = min count (count / bs + 1)
            if rows.Length < room || slots.Length < room then invalidArg (nameof rows) $"Room for %d{room} checkpoints is needed"
            retain s last
            let mutable n = 0
            let mutable boundary = (first / bs + 1) * bs
            while boundary <= last && n < config.CheckpointsPerSequence do
                // A registered-only checkpoint is planned only when its block can be sealed.
                if keeps boundary last
                   || (registers s boundary && not s.ChainBroken && not (hasSpliced s first (boundary - first))) then
                    let slot = states.TryAllocate()
                    if slot >= 0 then
                        s.PushPlanned(boundary, slot)
                        rows.[n] <- boundary - first - 1
                        slots.[n] <- slot
                        n <- n + 1
                boundary <- boundary + bs
            n

    /// Rolls a live sequence back to its first <paramref name="length"/> tokens (a cancelled turn,
    /// dropped thinking). Computed may fall further on recurrent models (to the newest checkpoint).
    member _.Truncate(s: Sequence, length: int) =
        requireLive s
        changed ()
        truncate s length

    /// A live copy of <paramref name="s"/> sharing every block that holds computed KV (copy-on-write
    /// on the first write). Blocks reserved beyond Computed stay with <paramref name="s"/>, but a
    /// partly computed last block is shared, so a reservation of s covering it must be made again.
    /// ValueNone when a recurrent model has no state slot that sessions could give.
    member _.Fork(s: Sequence) : Sequence voption =
        requireLive s
        changed ()
        let slot = if recurrent then allocateState s.Priority else -1
        if recurrent && slot < 0 then ValueNone
        else
            let child = newSequence s.Salt s.SaltOffset s.ExtraKey s.Priority
            child.AppendTokens(s.Tokens, s.Provenance)
            for b in s.Blocks.Slice(0, blocksFor s.Computed) do
                pool.AddLive b
                child.PushBlock b
            for i in 0 .. s.SealedBlocks - 1 do child.PushSealed(s.BlockHashes.[i], s.Chain.[i])
            if s.ChainBroken then child.BreakChain()
            child.SetComputed s.Computed
            if recurrent then
                child.SetState slot
                stateCopies.Add { Source = s.StateSlot; Destination = slot }
                for struct (boundary, checkpoint) in s.Checkpoints do
                    states.Retain checkpoint
                    child.PushCheckpoint(boundary, checkpoint)
            ValueSome child

    /// Ends a live sequence without keeping anything.
    member _.Release(s: Sequence) =
        requireLive s
        changed ()
        releaseAll s

    /// Hands a live sequence to session <paramref name="name"/> (replacing what it held): its
    /// computed blocks stay pinned for the next request of the session, within the session budget.
    member _.Park(s: Sequence, name: string) =
        requireLive s
        if String.IsNullOrEmpty name then invalidArg (nameof name) "A session needs a name"
        changed ()
        // A plan never outlives its step: a sequence parked before committing gives it back.
        if recurrent then releasePlanned s
        if sessions.ContainsKey name then
            let previous = removeSession name
            releaseAll previous.Sequence
        // Blocks reserved beyond Computed hold nothing worth keeping.
        dropBlocks s (blocksFor s.Computed)
        for b in s.Blocks do
            pool.AddParked b
            pool.RemoveLive b
        s.SetOwner(Parked name)
        sessions.[name] <- SessionEntry(s, sessionOrder.AddLast name)
        sessionsAt.[s.Priority] <- (match sessionsAt.TryGetValue s.Priority with | true, n -> n + 1 | _ -> 1)
        enforceBudget s name s.Priority

    /// Blocks the reclaim plans visited so far: the planning work, which follows the blocks freed
    /// rather than the blocks sessions hold whenever the tails they hold alone suffice.
    member internal _.PlanVisits = planVisits

    /// Chain entries the chain checks found current so far: what keeping chains extendable costs,
    /// which follows the shared prefixes, not the conversations' lengths.
    member internal _.ChainChecks = chainChecks

    /// Drops what a session keeps (an idle conversation, a closed chat).
    member _.ReleaseSession(name: string) =
        if sessions.ContainsKey name then
            changed ()
            let entry = removeSession name
            releaseAll entry.Sequence

    /// Copies the device must run, in order, before the next step's writes (cleared on read).
    member _.TakeBlockCopies() : BlockCopy[] =
        let copies = blockCopies.ToArray()
        blockCopies.Clear()
        copies

    /// Whether a new sequence at <paramref name="priority"/> would get a state slot (one is free,
    /// or a parked session that may yield to it holds one); always true without recurrent state.
    /// Cost independent of the sessions held.
    member _.CanAllocateState(priority: int) =
        if not recurrent || states.AvailableCount > 0 then true
        else
            let mutable any = false
            for KeyValue(p, _) in sessionsAt do
                if p >= priority then any <- true
            any

    /// State copies listed and not yet taken.
    member _.StateCopyCount = stateCopies.Count

    /// Moves the listed state copies, in order, into the first StateCopyCount entries of
    /// <paramref name="sources"/> and <paramref name="destinations"/> (allocates nothing); returns
    /// how many.
    member _.DrainStateCopies(sources: int[], destinations: int[]) =
        let n = stateCopies.Count
        if sources.Length < n || destinations.Length < n then invalidArg (nameof sources) $"%d{n} state copies do not fit"
        for i in 0 .. n - 1 do
            sources.[i] <- stateCopies.[i].Source
            destinations.[i] <- stateCopies.[i].Destination
        stateCopies.Clear()
        n

    member _.TakeStateCopies() : StateCopy[] =
        let copies = stateCopies.ToArray()
        stateCopies.Clear()
        copies
