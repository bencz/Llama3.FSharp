/// Model-based tests: thousands of random operations against a small pool (constant pressure),
/// checking after every operation that each sequence reads exactly its own KV and state, and that
/// the pool's bookkeeping and the manager's policies match an independent recount.
module Llama3.Tests.KvModelTests

open System
open System.Collections.Generic
open Xunit
open Llama3.Kv
open Llama3.Tests.DeviceModel

/// Independent recount of every invariant the manager promises.
let private checkInvariants (m: KvManager) (d: SimulatedDevice) (live: List<Sequence>) (sealedContent: Dictionary<int, struct (BlockHash * uint64[])>) =
    let pool = m.Pool
    let bs = m.Config.BlockSize
    let liveCount = Array.zeroCreate<int> pool.Capacity
    let parkedCount = Array.zeroCreate<int> pool.Capacity
    let parked = m.SessionNames |> Array.map (fun n -> (m.TryGetSession n).Value)
    let count (counts: int[]) (s: Sequence) =
        let seen = HashSet<int>()
        for b in s.Blocks do
            if not (seen.Add b) then failwith $"Sequence %d{s.Id} holds block %d{b} twice"
            counts.[b] <- counts.[b] + 1
        if s.BlockCount < (s.Computed + bs - 1) / bs then failwith $"Sequence %d{s.Id}: computed tokens without blocks"
        if s.SealedBlocks > s.Computed / bs then failwith $"Sequence %d{s.Id}: sealed beyond computed"
        if s.SealedBlocks > 0 && s.Provenance.Slice(0, s.SealedBlocks * bs).IndexOf Provenance.Spliced >= 0 then
            failwith $"Sequence %d{s.Id}: a sealed block holds spliced tokens"
    for s in live do count liveCount s
    for s in parked do count parkedCount s
    // Isolation: a block is only ever shared at a position with the same namespace and extra key.
    let owners = Dictionary<int, struct (uint64 * uint64)>()
    for s in Seq.append live parked do
        for i in 0 .. s.BlockCount - 1 do
            let b = s.Blocks.[i]
            let key = struct (s.NamespaceOf i, s.ExtraKey)
            match owners.TryGetValue b with
            | true, other when other <> key -> failwith $"Block %d{b} shared across namespaces or extra keys"
            | _ -> owners.[b] <- key
    let mutable pinned = 0
    let mutable free = 0
    for b in 0 .. pool.Capacity - 1 do
        if pool.LiveRefs b <> liveCount.[b] then failwith $"Block %d{b}: %d{pool.LiveRefs b} live refs, recount %d{liveCount.[b]}"
        if pool.ParkedRefs b <> parkedCount.[b] then failwith $"Block %d{b}: %d{pool.ParkedRefs b} parked refs, recount %d{parkedCount.[b]}"
        if parkedCount.[b] > 0 then pinned <- pinned + 1
        if liveCount.[b] + parkedCount.[b] = 0 then
            free <- free + 1
            if pool.IsReclaimable b <> pool.IsHashed b then failwith $"Free block %d{b}: reclaimable must equal hashed"
        elif pool.IsReclaimable b then failwith $"Referenced block %d{b} is in the reclaimable list"
    if pinned <> pool.ParkedBlocks then failwith $"Pinned blocks %d{pool.ParkedBlocks}, recount %d{pinned}"
    if pinned > m.Config.SessionBudgetBlocks then failwith $"Sessions pin %d{pinned} blocks, budget %d{m.Config.SessionBudgetBlocks}"
    if free <> pool.FreeCount then failwith $"Free blocks %d{pool.FreeCount}, recount %d{free}"
    // A registration is never written after sealing. A block may be evicted, reused and sealed
    // again within one operation; that is a new registration (another hash), not an overwrite.
    let stale = List<int>()
    for KeyValue(b, struct (hash, snapshot)) in sealedContent do
        if not (pool.IsHashed b) || not (pool.Hash(b).Same hash) then stale.Add b
        elif not (ReadOnlySpan(d.Kv, b * bs, bs).SequenceEqual(ReadOnlySpan snapshot)) then
            failwith $"Registered block %d{b} was overwritten"
    for b in stale do sealedContent.Remove b |> ignore
    for b in 0 .. pool.Capacity - 1 do
        if pool.IsHashed b && not (sealedContent.ContainsKey b) then
            sealedContent.[b] <- struct (pool.Hash b, Array.sub d.Kv (b * bs) bs)
    for s in live do d.Verify s
    for s in parked do d.Verify s
    // Checkpoints follow the geometric retention: in order, each one's block i kept while
    // n - i < 2^(tz(i) + 1) for the n computed blocks, so at most log2 n + 1 of them and never more
    // than the cap; none is left planned between two operations.
    for s in Seq.append live parked do
        if s.Planned.Length <> 0 then failwith $"Sequence %d{s.Id}: %d{s.Planned.Length} checkpoints left planned"
        let n = s.Computed / bs
        let mutable previous = 0
        for struct (boundary, _) in s.Checkpoints do
            let i = boundary / bs
            if boundary % bs <> 0 || boundary <= previous || boundary > s.Computed then
                failwith $"Sequence %d{s.Id}: checkpoint at %d{boundary} out of order or place"
            let tz = Numerics.BitOperations.TrailingZeroCount i
            if int64 (n - i) >= (2L <<< tz) then failwith $"Sequence %d{s.Id}: checkpoint at %d{boundary} kept %d{n - i} blocks back"
            previous <- boundary
        let bound = if n = 0 then 0 else Numerics.BitOperations.Log2(uint n) + 1
        if s.Checkpoints.Length > min bound m.Config.CheckpointsPerSequence then
            failwith $"Sequence %d{s.Id}: %d{s.Checkpoints.Length} checkpoints for %d{n} blocks"

/// Session lengths and priorities, to check what a Reserve may and may not touch.
let private snapshot (m: KvManager) =
    m.SessionNames |> Array.map (fun n -> let s = (m.TryGetSession n).Value in n, s.Priority, s.BlockCount)

/// Independent re-plan of a reservation: whether trimming the tails of the sessions that may yield
/// (priority number at least the requester's) can cover the shortfall. A block counts when every
/// parked reference to it is dropped and nothing live other than a credited requester block holds it.
let private feasible (m: KvManager) (s: Sequence) (count: int) =
    let pool = m.Pool
    let bs = m.Config.BlockSize
    let needed = m.BlocksNeeded(s, count)
    if pool.FreeCount >= needed then true
    else
        let yielding =
            m.SessionNames |> Array.map (fun n -> (m.TryGetSession n).Value) |> Array.filter (fun x -> x.Priority >= s.Priority)
        let held = Dictionary<int, int>()
        for x in yielding do
            for b in x.Blocks do held.[b] <- held.GetValueOrDefault b + 1
        let credit = HashSet<int>()
        if count > 0 then
            for i in s.Computed / bs .. min ((s.Computed + count - 1) / bs) (s.BlockCount - 1) do
                let b = s.Blocks.[i]
                if not (pool.IsHashed b) && pool.LiveRefs b = 1 && pool.ParkedRefs b > 0 then credit.Add b |> ignore
        let releasable b = (pool.LiveRefs b = 0 || credit.Contains b) && held.[b] = pool.ParkedRefs b
        let dropped = Dictionary<int, int>()
        for x in yielding do
            let mutable k = x.BlockCount - 1
            while k >= 0 && releasable x.Blocks.[k] do
                dropped.[x.Blocks.[k]] <- dropped.GetValueOrDefault x.Blocks.[k] + 1
                k <- k - 1
        let gained = dropped |> Seq.filter (fun (KeyValue(b, n)) -> n = pool.ParkedRefs b) |> Seq.length
        pool.FreeCount + gained >= needed

let private run (seed: int) (config: KvConfig) (operations: int) =
    let rng = Random seed
    let m = KvManager config
    let d = SimulatedDevice m
    let live = List<Sequence>()
    let sealedContent = Dictionary<int, struct (BlockHash * uint64[])>()
    let sessionNames = [| "ana"; "bia"; "caio"; "davi"; "eva" |]
    let openings = Array.init 4 (fun i -> Array.init (rng.Next(3, 14)) (fun j -> 1000 * (i + 1) + j))
    let randomTokens () =
        let head = openings.[rng.Next openings.Length]
        let tail = Array.init (rng.Next(1, 12)) (fun _ -> rng.Next(1, 40))
        Array.append (if rng.Next 4 = 0 then [||] else head) tail
    let provenanceOf (n: int) =
        Array.init n (fun _ -> if rng.Next 25 = 0 then Provenance.Spliced else Provenance.Prompt)
    let request tokens session =
        { Tokens = tokens
          Provenance = provenanceOf tokens.Length
          Salt = (match rng.Next 3 with 0 -> 0UL | 1 -> 11UL | _ -> 22UL)
          SaltOffset = rng.Next(0, 9)
          ExtraKey = (if rng.Next 4 = 0 then 5UL else 0UL)
          Session = session
          Priority = (match rng.Next 3 with 0 -> 0 | 1 -> 10 | _ -> 30) }
    let pick () = live.[rng.Next live.Count]
    /// Opening may only fail when no session that could yield a state slot is left.
    let opened (r: OpenRequest) (result: Sequence voption) =
        match result with
        | ValueSome s ->
            if s.Computed >= s.Length then failwith "Open left the last prompt token computed"
            live.Add s
        | ValueNone ->
            if snapshot m |> Array.exists (fun (_, p, _) -> p >= r.Priority) then
                failwith "Open failed while a session that may yield still holds state slots"
    /// A Reserve succeeds exactly when the independent re-plan says it can, never trims more
    /// urgent sessions, and a failed one changes nothing.
    let reserve (s: Sequence) (count: int) =
        let before = snapshot m
        let freeBefore = m.Stats.FreeBlocks
        let blocksBefore = s.Blocks.ToArray()
        let expected = feasible m s count
        let ok = m.Reserve(s, count)
        if ok <> expected then failwith $"Reserve returned %b{ok}; the independent re-plan says %b{expected}"
        let after = snapshot m |> Array.map (fun (n, _, c) -> n, c) |> dict
        for (n, p, c) in before do
            let now = match after.TryGetValue n with | true, c2 -> c2 | _ -> 0
            if p < s.Priority && now <> c then failwith $"Reserve at priority %d{s.Priority} trimmed session %s{n} at %d{p}"
            if not ok && now <> c then failwith "A failed Reserve trimmed a session"
        if not ok && (m.Stats.FreeBlocks <> freeBefore || not (s.Blocks.SequenceEqual(ReadOnlySpan blocksBefore))) then
            failwith "A failed Reserve changed the pool"
        ok
    for _ in 1 .. operations do
        match rng.Next 11 with
        | 0 | 1 when live.Count < 12 ->
            // Often the exact block-aligned prefix of another sequence (the same system prompt
            // reaching the server twice), so full-length prefix hits happen.
            let donors = live |> Seq.filter (fun x -> x.Computed >= config.BlockSize) |> Array.ofSeq
            let r =
                if donors.Length > 0 && rng.Next 3 = 0 then
                    let donor = donors.[rng.Next donors.Length]
                    let tokens = donor.Tokens.Slice(0, donor.Computed / config.BlockSize * config.BlockSize).ToArray()
                    { request tokens ValueNone with
                        Provenance = Array.create tokens.Length Provenance.Prompt
                        Salt = donor.Salt
                        SaltOffset = donor.SaltOffset
                        ExtraKey = donor.ExtraKey }
                else request (randomTokens ()) ValueNone
            opened r (m.Open r)
        | 2 when m.SessionNames.Length > 0 ->
            let name = m.SessionNames.[rng.Next m.SessionNames.Length]
            let parked = (m.TryGetSession name).Value
            let tokens =
                if rng.Next 3 = 0 then randomTokens ()
                else Array.append (parked.Tokens.ToArray()) (Array.init (rng.Next(1, 6)) (fun _ -> rng.Next(1, 40)))
            let r = { request tokens (ValueSome name) with Salt = parked.Salt; SaltOffset = parked.SaltOffset; ExtraKey = parked.ExtraKey }
            opened r (m.Open r)
        | 3 when live.Count > 0 ->
            let s = pick ()
            if s.Computed < s.Length then
                let chunk = rng.Next(1, s.Length - s.Computed + 1)
                if reserve s chunk then
                    let plan = d.Plan(s, chunk)
                    d.ApplyCopies()
                    d.Write(s, chunk, plan)
                    m.Commit(s, chunk)
        | 4 when live.Count > 0 ->
            // A batched step: several sequences reserve, the copies are replayed once, then every
            // sequence writes and commits (blocks freed by one copy-on-write may be reallocated
            // to another sequence within the same step).
            let batch = live |> Seq.filter (fun x -> x.Computed < x.Length) |> Seq.truncate 4 |> Array.ofSeq
            let planned =
                batch
                |> Array.choose (fun s ->
                    let chunk = rng.Next(1, s.Length - s.Computed + 1)
                    if reserve s chunk then Some(s, chunk) else None)
            // Every sequence of the step plans after its reservation, before the copies run.
            let plans = planned |> Array.map (fun (s, chunk) -> d.Plan(s, chunk))
            d.ApplyCopies()
            planned |> Array.iteri (fun i (s, chunk) -> d.Write(s, chunk, plans.[i]))
            for s, chunk in planned do m.Commit(s, chunk)
        | 5 when live.Count > 0 ->
            let s = pick ()
            if s.Computed = s.Length then
                let n = rng.Next(1, 4)
                m.Append(s, ReadOnlySpan(Array.init n (fun _ -> rng.Next(1, 40))), ReadOnlySpan(Array.create n Provenance.Sampled))
        | 6 when live.Count > 0 && live.Count < 12 ->
            let s = pick ()
            match m.Fork s with
            | ValueSome c -> live.Add c
            | ValueNone ->
                if snapshot m |> Array.exists (fun (_, p, _) -> p >= s.Priority) then
                    failwith "Fork failed while a session that may yield still holds state slots"
        | 7 when live.Count > 0 ->
            let s = pick ()
            m.Truncate(s, rng.Next(0, s.Length + 1))
        | 8 when live.Count > 0 ->
            let s = pick ()
            live.Remove s |> ignore
            if rng.Next 2 = 0 then m.Park(s, sessionNames.[rng.Next sessionNames.Length]) else m.Release s
        | 9 when m.SessionNames.Length > 0 && rng.Next 4 = 0 ->
            m.ReleaseSession(m.SessionNames.[rng.Next m.SessionNames.Length])
        | _ -> ()
        // Resuming a session hands back a new handle; the old one is dead.
        live.RemoveAll(fun s -> s.Owner = Released) |> ignore
        // A backend replays pending copies before its next step; verify the state it would see.
        d.ApplyCopies()
        checkInvariants m d live sealedContent

let seeds () =
    let data = TheoryData<int>()
    for s in 1 .. 12 do data.Add s
    data

[<Theory; MemberData(nameof seeds)>]
let ``random operations keep every sequence on its own KV (attention)`` (seed: int) =
    run seed { BlockSize = 4; Blocks = 48; SessionBudgetBlocks = 16; StateSlots = 0; CheckpointsPerSequence = 1 } 3000

[<Theory; MemberData(nameof seeds)>]
let ``random operations keep every sequence on its own KV and state (hybrid)`` (seed: int) =
    run (seed + 1000) { BlockSize = 4; Blocks = 48; SessionBudgetBlocks = 16; StateSlots = 14; CheckpointsPerSequence = 3 } 3000

[<Fact>]
let ``a tiny pool under constant pressure stays consistent`` () =
    run 77 { BlockSize = 2; Blocks = 10; SessionBudgetBlocks = 4; StateSlots = 0; CheckpointsPerSequence = 1 } 6000
