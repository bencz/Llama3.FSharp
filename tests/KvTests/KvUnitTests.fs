module Llama3.Tests.KvUnitTests

open System
open Xunit
open Llama3.Kv
open Llama3.Tests.DeviceModel

let private config blocks bs budget =
    { BlockSize = bs; Blocks = blocks; SessionBudgetBlocks = budget; StateSlots = 0; CheckpointsPerSequence = 1 }

let private request (tokens: int[]) =
    { Tokens = tokens
      Provenance = Array.create tokens.Length Provenance.Prompt
      Salt = 0UL
      SaltOffset = 0
      ExtraKey = 0UL
      Session = ValueNone
      Priority = 0 }

let private openSeq (m: KvManager) r =
    match m.Open r with
    | ValueSome s -> s
    | ValueNone -> failwith "Open failed"

let private fork (m: KvManager) s =
    match m.Fork s with
    | ValueSome c -> c
    | ValueNone -> failwith "Fork failed"

let private computeAll (d: SimulatedDevice) (s: Sequence) =
    Assert.True(d.Compute(s, s.Length - s.Computed), "reservation failed")

/// Opens, computes everything and parks under <paramref name="name"/>.
let private parkNew (m: KvManager) (d: SimulatedDevice) name priority (tokens: int[]) =
    let s = openSeq m { request tokens with Session = ValueSome name; Priority = priority }
    computeAll d s
    m.Park(s, name)

// ------------------------------------------------------------------------------------------------
// Hashing and pool
// ------------------------------------------------------------------------------------------------

[<Fact>]
let ``block hashes change with every input and are deterministic`` () =
    let t = [| 1; 2; 3; 4 |]
    let h = BlockHashing.compute BlockHash.Root 0UL 0UL (ReadOnlySpan t)
    Assert.Equal(h, BlockHashing.compute BlockHash.Root 0UL 0UL (ReadOnlySpan [| 1; 2; 3; 4 |]))
    let variants =
        [ BlockHashing.compute h 0UL 0UL (ReadOnlySpan t)
          BlockHashing.compute BlockHash.Root 1UL 0UL (ReadOnlySpan t)
          BlockHashing.compute BlockHash.Root 0UL 1UL (ReadOnlySpan t)
          BlockHashing.compute BlockHash.Root 0UL 0UL (ReadOnlySpan [| 1; 2; 4; 3 |])
          BlockHashing.compute BlockHash.Root 0UL 0UL (ReadOnlySpan [| 1; 2; 3; 5 |]) ]
    for v in variants do Assert.NotEqual(h, v)
    Assert.Equal(5, variants |> List.distinct |> List.length)

let private none = BlockIdentity.None
let private span (t: int[]) = ReadOnlySpan t

[<Fact>]
let ``lookups verify content and the parent's registration, not just the hash`` () =
    let pool = BlockPool(8, 4)
    let a = pool.TryAllocate()
    let b = pool.TryAllocate()
    let child = pool.TryAllocate()
    let ha = BlockHash(1UL, 1UL)
    let hb = BlockHash(2UL, 2UL)
    let ia = pool.Seal(a, ha, none, 0UL, 0UL, span [| 1; 2; 3; 4 |])
    let ib = pool.Seal(b, hb, none, 0UL, 0UL, span [| 9; 9; 9; 9 |])
    Assert.Equal(pool.Identity a, ia)
    Assert.Equal(pool.Identity b, ib)
    let hc = BlockHash(3UL, 3UL)
    Assert.Equal(pool.Identity child, pool.Seal(child, hc, ia, 0UL, 0UL, span [| 5; 6; 7; 8 |]))
    Assert.Equal(pool.Identity child, pool.TryLookup(hc, ia, 0UL, 0UL, span [| 5; 6; 7; 8 |]))
    // Same hash and tokens after another parent (a collision one level up): a miss.
    Assert.True(pool.TryLookup(hc, ib, 0UL, 0UL, span [| 5; 6; 7; 8 |]).IsNone)
    Assert.True(pool.TryLookup(hc, ia, 0UL, 0UL, span [| 5; 6; 7; 9 |]).IsNone)
    Assert.True(pool.TryLookup(hc, ia, 7UL, 0UL, span [| 5; 6; 7; 8 |]).IsNone)
    // The parent's block id with another generation is another registration: a miss.
    Assert.True(pool.TryLookup(hc, BlockIdentity(a, ia.Generation + 1), 0UL, 0UL, span [| 5; 6; 7; 8 |]).IsNone)
    // A different content under an indexed, reachable hash is refused (the chain stops there).
    let d = pool.TryAllocate()
    Assert.True(pool.Seal(d, hc, ia, 0UL, 0UL, span [| 0; 0; 0; 0 |]).IsNone)

[<Fact>]
let ``a child registered under an evicted parent never matches the parent's new registration`` () =
    let pool = BlockPool(2, 4)
    let parent = pool.TryAllocate()
    let child = pool.TryAllocate()
    let hp = BlockHash(1UL, 1UL)
    let hc = BlockHash(2UL, 2UL)
    let ip = pool.Seal(parent, hp, none, 0UL, 0UL, span [| 1; 1; 1; 1 |])
    pool.Seal(child, hc, ip, 0UL, 0UL, span [| 2; 2; 2; 2 |]) |> ignore
    pool.RemoveLive parent
    // The parent is evicted and its id registered again with the same content.
    let again = pool.TryAllocate()
    Assert.Equal(parent, again)
    let ip2 = pool.Seal(again, hp, none, 0UL, 0UL, span [| 1; 1; 1; 1 |])
    Assert.False(pool.IsCurrent ip)
    Assert.True(pool.TryLookup(hc, ip2, 0UL, 0UL, span [| 2; 2; 2; 2 |]).IsNone)
    // Sealing an unregistered block under the ended registration is refused.
    pool.RemoveLive child
    let fresh = pool.TryAllocate()
    Assert.False(pool.IsHashed fresh)
    Assert.True(pool.Seal(fresh, BlockHash(3UL, 3UL), ip, 0UL, 0UL, span [| 3; 3; 3; 3 |]).IsNone)
    Assert.False(pool.IsHashed fresh)

[<Fact>]
let ``an orphan gives its hash slot to the next block sealed with that hash`` () =
    let pool = BlockPool(4, 4)
    let parent = pool.TryAllocate()
    let orphan = pool.TryAllocate()
    let hp = BlockHash(1UL, 1UL)
    let hc = BlockHash(2UL, 2UL)
    let ip = pool.Seal(parent, hp, none, 0UL, 0UL, span [| 1; 1; 1; 1 |])
    pool.Seal(orphan, hc, ip, 0UL, 0UL, span [| 2; 2; 2; 2 |]) |> ignore
    pool.RemoveLive parent
    pool.RemoveLive orphan
    // Two clean blocks, then the parent (oldest reclaimable) is evicted: the child is an orphan.
    let x1 = pool.TryAllocate()
    pool.TryAllocate() |> ignore
    let x3 = pool.TryAllocate()
    Assert.Equal(parent, x3)
    Assert.True(pool.IsReclaimable orphan)
    let ip2 = pool.Seal(x3, hp, none, 0UL, 0UL, span [| 1; 1; 1; 1 |])
    // The same content under the new parent registration takes the hash slot from the orphan.
    let ic = pool.Seal(x1, hc, ip2, 0UL, 0UL, span [| 2; 2; 2; 2 |])
    Assert.Equal(pool.Identity x1, ic)
    Assert.Equal(ic, pool.TryLookup(hc, ip2, 0UL, 0UL, span [| 2; 2; 2; 2 |]))
    Assert.False(pool.IsHashed orphan)
    Assert.False(pool.IsReclaimable orphan)
    Assert.Equal(1, pool.CleanCount)
    Assert.Equal(orphan, pool.TryAllocate())

[<Fact>]
let ``freed registered blocks are reclaimable, revive on a hit and are evicted oldest first`` () =
    let pool = BlockPool(3, 4)
    let a = pool.TryAllocate()
    let b = pool.TryAllocate()
    let c = pool.TryAllocate()
    Assert.Equal(-1, pool.TryAllocate())
    pool.Seal(a, BlockHash(1UL, 1UL), none, 0UL, 0UL, span [| 1; 1; 1; 1 |]) |> ignore
    pool.Seal(b, BlockHash(2UL, 2UL), none, 0UL, 0UL, span [| 2; 2; 2; 2 |]) |> ignore
    pool.RemoveLive a
    pool.RemoveLive b
    pool.RemoveLive c
    Assert.Equal(3, pool.FreeCount)
    Assert.Equal(2, pool.ReclaimableCount)
    Assert.Equal(c, pool.TryAllocate())
    pool.AddLive b
    Assert.Equal(a, pool.TryAllocate())
    Assert.False(pool.IsHashed a)
    Assert.True(pool.IsHashed b)

[<Fact>]
let ``referencing or sealing a free block is refused`` () =
    let pool = BlockPool(2, 4)
    Assert.Throws<InvalidOperationException>(fun () -> pool.AddLive 0) |> ignore
    Assert.Throws<InvalidOperationException>(fun () -> pool.AddParked 1) |> ignore
    Assert.Throws<InvalidOperationException>(fun () -> pool.Seal(0, BlockHash(1UL, 1UL), none, 0UL, 0UL, span [| 1; 2; 3; 4 |]) |> ignore) |> ignore

[<Fact>]
let ``a pool larger than the largest array is refused`` () =
    Assert.Throws<ArgumentException>(fun () -> BlockPool(Int32.MaxValue / 2, 1 <<< 10) |> ignore) |> ignore

// ------------------------------------------------------------------------------------------------
// Prefix sharing, namespaces, copy-on-write, misuse
// ------------------------------------------------------------------------------------------------

[<Fact>]
let ``a shared prefix reuses blocks but never covers the last token`` () =
    let m = KvManager(config 32 4 0)
    let d = SimulatedDevice m
    let first = openSeq m (request [| 1 .. 12 |])
    computeAll d first
    m.Release first
    let again = openSeq m (request [| 1 .. 12 |])
    Assert.Equal(8, again.Computed)
    let longer = openSeq m (request [| 1 .. 14 |])
    Assert.Equal(12, longer.Computed)
    computeAll d again
    computeAll d longer
    d.Verify again
    d.Verify longer

[<Fact>]
let ``salted blocks are shared only before the salt offset`` () =
    let m = KvManager(config 32 4 0)
    let d = SimulatedDevice m
    let salted salt = { request [| 1 .. 17 |] with Salt = salt; SaltOffset = 8 }
    let a = openSeq m (salted 11UL)
    computeAll d a
    let b = openSeq m (salted 22UL)
    Assert.Equal(8, b.Computed)
    Assert.Equal(a.Blocks.[0], b.Blocks.[0])
    Assert.Equal(a.Blocks.[1], b.Blocks.[1])
    computeAll d b
    Assert.NotEqual(a.Blocks.[2], b.Blocks.[2])
    let sameSalt = openSeq m (salted 11UL)
    Assert.Equal(16, sameSalt.Computed)
    d.Verify a
    d.Verify b

[<Fact>]
let ``an extra key (adapter) separates otherwise identical prefixes`` () =
    let m = KvManager(config 32 4 0)
    let d = SimulatedDevice m
    let a = openSeq m { request [| 1 .. 9 |] with ExtraKey = 1UL }
    computeAll d a
    let b = openSeq m { request [| 1 .. 9 |] with ExtraKey = 2UL }
    Assert.Equal(0, b.Computed)
    let c = openSeq m { request [| 1 .. 9 |] with ExtraKey = 1UL }
    Assert.Equal(8, c.Computed)

[<Fact>]
let ``a fork shares blocks and copies the partial block on its first write`` () =
    let m = KvManager(config 32 4 0)
    let d = SimulatedDevice m
    let s = openSeq m (request [| 1 .. 6 |])
    computeAll d s
    let child = fork m s
    Assert.Equal(s.Blocks.[1], child.Blocks.[1])
    m.Append(child, ReadOnlySpan [| 99 |], ReadOnlySpan [| Provenance.Sampled |])
    m.Append(s, ReadOnlySpan [| 77 |], ReadOnlySpan [| Provenance.Sampled |])
    Assert.True(d.Compute(child, 1))
    Assert.True(d.Compute(s, 1))
    Assert.NotEqual(s.Blocks.[1], child.Blocks.[1])
    Assert.Equal(s.Blocks.[0], child.Blocks.[0])
    d.Verify s
    d.Verify child

[<Fact>]
let ``spliced tokens are never sealed for sharing`` () =
    let m = KvManager(config 32 4 0)
    let d = SimulatedDevice m
    let r = request [| 1 .. 9 |]
    r.Provenance.[5] <- Provenance.Spliced
    let s = openSeq m r
    computeAll d s
    Assert.Equal(1, s.SealedBlocks)
    m.Release s
    let again = openSeq m (request [| 1 .. 9 |])
    Assert.Equal(4, again.Computed)

[<Fact>]
let ``misuse fails loudly instead of corrupting state`` () =
    let m = KvManager(config 16 4 8)
    let other = KvManager(config 16 4 8)
    let d = SimulatedDevice m
    let s = openSeq m (request [| 1 .. 6 |])
    Assert.Throws<ArgumentException>(fun () -> other.Release s) |> ignore
    Assert.Throws<ArgumentOutOfRangeException>(fun () -> m.Reserve(s, Int32.MaxValue) |> ignore) |> ignore
    Assert.Throws<InvalidOperationException>(fun () -> m.Commit(s, 2)) |> ignore
    computeAll d s
    m.Park(s, "chat")
    Assert.Throws<InvalidOperationException>(fun () -> m.Release s) |> ignore
    let resumed = openSeq m { request [| 1 .. 8 |] with Session = ValueSome "chat" }
    // The old handle is dead: it cannot act on the new request.
    Assert.Equal(Released, s.Owner)
    Assert.Throws<InvalidOperationException>(fun () -> m.Release s) |> ignore
    Assert.Equal(Live, resumed.Owner)

// ------------------------------------------------------------------------------------------------
// Sessions
// ------------------------------------------------------------------------------------------------

[<Fact>]
let ``a session continues to the token, partial block included`` () =
    let m = KvManager(config 32 16 32)
    let d = SimulatedDevice m
    let turn1 = [| 1 .. 20 |]
    let s = openSeq m { request turn1 with Session = ValueSome "chat" }
    computeAll d s
    m.Park(s, "chat")
    let resumed = openSeq m { request (Array.append turn1 [| 101 .. 105 |]) with Session = ValueSome "chat" }
    Assert.Equal(20, resumed.Computed)
    computeAll d resumed
    d.Verify resumed

[<Fact>]
let ``a session that diverges keeps only the common prefix`` () =
    let m = KvManager(config 32 4 32)
    let d = SimulatedDevice m
    parkNew m d "chat" 0 [| 1 .. 10 |]
    let resumed = openSeq m { request (Array.append [| 1 .. 6 |] [| 50; 51; 52 |]) with Session = ValueSome "chat" }
    Assert.Equal(6, resumed.Computed)
    computeAll d resumed
    d.Verify resumed

[<Fact>]
let ``a resumed session also uses the shared prefix cache`` () =
    let m = KvManager(config 32 4 32)
    let d = SimulatedDevice m
    let system = [| 1 .. 16 |]
    let other = openSeq m (request (Array.append system [| 90 |]))
    computeAll d other
    parkNew m d "u" 0 [| 200 .. 203 |]
    let resumed = openSeq m { request (Array.append system [| 7 |]) with Session = ValueSome "u" }
    Assert.Equal(16, resumed.Computed)
    computeAll d resumed
    d.Verify resumed

[<Fact>]
let ``sessions yield blocks only to work at least as urgent`` () =
    let m = KvManager(config 8 4 8)
    let d = SimulatedDevice m
    parkNew m d "turn" 0 [| 100 .. 115 |]
    parkNew m d "job" 30 [| 200 .. 215 |]
    Assert.Equal(0, m.Stats.FreeBlocks)
    let job = openSeq m { request [| 300 .. 311 |] with Priority = 30 }
    Assert.True(d.Compute(job, 12))
    Assert.Equal(16, (m.TryGetSession "turn").Value.Computed)
    m.Release job
    let greedy = openSeq m { request [| 400 .. 431 |] with Priority = 30 }
    Assert.False(m.Reserve(greedy, 32))
    Assert.Equal(16, (m.TryGetSession "turn").Value.Computed)
    m.Release greedy
    let urgent = openSeq m { request [| 500 .. 531 |] with Priority = 0 }
    Assert.True(d.Compute(urgent, 32))

/// Reclaiming from sessions that hold their tails alone visits only what it frees: 64 sessions of
/// 8 blocks fill a pool, then 64 sequences of one block each take it back, one reservation at a
/// time, and the planning visits a few blocks per block freed, not the pool's.
[<Fact>]
let ``reclaiming from exclusive tails costs what it frees, whatever the sessions hold`` () =
    let sessions, blocksEach = 64, 8
    let m = KvManager(config (sessions * blocksEach) 4 (sessions * blocksEach))
    let d = SimulatedDevice m
    for i in 0 .. sessions - 1 do
        parkNew m d $"s%d{i}" 0 [| 1000 * (i + 1) .. 1000 * (i + 1) + 4 * blocksEach - 1 |]
    Assert.Equal(0, m.Stats.FreeBlocks)
    let before = m.PlanVisits
    // Kept live: every reservation must take a block back from the sessions.
    let live =
        [ for i in 0 .. sessions - 1 ->
              let s = openSeq m (request [| 900000 + 4 * i .. 900000 + 4 * i + 3 |])
              Assert.True(d.Compute(s, 4))
              Assert.Equal(0, m.Stats.FreeBlocks)
              s ]
    let visits = m.PlanVisits - before
    for s in live do d.Verify s
    // One block freed per reservation; a full plan would visit every parked block each time.
    Assert.True(visits <= 4L * int64 sessions, $"%d{visits} blocks visited for %d{sessions} blocks freed")
    // The least recently parked gave first, from its end.
    Assert.True((m.TryGetSession "s0").IsNone || (m.TryGetSession "s0").Value.Computed < 4 * blocksEach)

/// A long conversation keeps growing while other work evicts registrations at every step: checking
/// that its chain is still current costs nothing past its last entry that stands for another
/// sequence's block, so the checks do not grow with its length.
[<Fact>]
let ``chain checks do not grow with a conversation's length`` () =
    let m = KvManager(config 220 4 0)
    let d = SimulatedDevice m
    let rng = Random 3
    // 150 blocks of its own (no foreign entry).
    let long = openSeq m (request (Array.init 600 (fun i -> 50000 + i)))
    Assert.True(d.Compute(long, long.Length - 1))
    let before = m.ChainChecks
    for step in 0 .. 59 do
        // A filler of 12 blocks, registered, then released into the LRU: the next one evicts it.
        let filler = openSeq m (request (Array.init 48 (fun _ -> rng.Next(1, 40000))))
        Assert.True(d.Compute(filler, 47))
        m.Release filler
        m.Append(long, ReadOnlySpan [| 70000 + step |], ReadOnlySpan [| Provenance.Sampled |])
        Assert.True(d.Compute(long, long.Length - long.Computed))
    d.Verify long
    // A full rescan would check about 150 entries per sealed block (15 seals): over 2000.
    Assert.True(m.ChainChecks - before < 60L, $"%d{m.ChainChecks - before} chain entries checked")

[<Fact>]
let ``nothing is trimmed when sessions cannot cover the shortfall`` () =
    let m = KvManager(config 6 4 6)
    let d = SimulatedDevice m
    parkNew m d "a" 0 [| 1 .. 8 |]
    let big = openSeq m (request [| 50 .. 89 |])
    Assert.False(m.Reserve(big, 40))
    Assert.Equal(8, (m.TryGetSession "a").Value.Computed)

[<Fact>]
let ``sessions whose blocks are all in use are not destroyed for nothing`` () =
    let m = KvManager(config 6 4 6)
    let d = SimulatedDevice m
    let a = openSeq m { request [| 1 .. 12 |] with Priority = 30; Session = ValueSome "A" }
    computeAll d a
    let keepAlive = fork m a
    m.Park(a, "A")
    parkNew m d "B" 30 [| 50 .. 53 |]
    let x = openSeq m (request [| 70 .. 81 |])
    // 2 free + B's block covers 3 blocks; A's blocks are all shared with a live fork.
    Assert.True(m.Reserve(x, 12))
    Assert.Equal(12, (m.TryGetSession "A").Value.Computed)
    Assert.Equal(ValueNone, m.TryGetSession "B" |> ValueOption.map (fun s -> s.Id))
    d.Verify keepAlive

[<Fact>]
let ``a session whose last block a live sequence holds gives the private blocks under it`` () =
    let m = KvManager(config 18 4 18)
    let d = SimulatedDevice m
    let tokens = [| 1 .. 37 |]
    // Opened before anything is registered: each computes its own blocks.
    let live = openSeq m { request tokens with Priority = 30 }
    let s = openSeq m { request tokens with Priority = 30; Session = ValueSome "S" }
    Assert.True(d.Compute(live, 36))
    Assert.True(d.Compute(s, 32))
    m.Park(s, "S")
    // Resumed on a block boundary, the session matches the live sequence's registered block 8.
    let s = openSeq m { request tokens with Priority = 30; Session = ValueSome "S" }
    Assert.Equal(36, s.Computed)
    Assert.Equal(live.Blocks.[8], s.Blocks.[8])
    Assert.NotEqual(live.Blocks.[7], s.Blocks.[7])
    m.Park(s, "S")
    Assert.Equal(1, m.Stats.FreeBlocks)
    // Dropping the session's reference to block 8 loses nothing; the three blocks under it that
    // the request still lacks are freed, and no more.
    let x = openSeq m (request [| 100 .. 115 |])
    Assert.True(d.Compute(x, 16))
    Assert.Equal(20, (m.TryGetSession "S").Value.Computed)
    d.Verify live
    d.Verify x

[<Fact>]
let ``blocks shared by two yielding sessions count as freeable`` () =
    let m = KvManager(config 4 4 4)
    let d = SimulatedDevice m
    let a = openSeq m { request [| 1 .. 9 |] with Priority = 30 }
    computeAll d a
    let a2 = fork m a
    m.Park(a, "A")
    m.Park(a2, "A2")
    let x = openSeq m (request [| 70 .. 81 |])
    Assert.True(m.Reserve(x, 12))

[<Fact>]
let ``the session budget trims sessions from their end`` () =
    let m = KvManager(config 32 4 3)
    let d = SimulatedDevice m
    parkNew m d "a" 0 [| 1 .. 20 |]
    Assert.True(m.Stats.ParkedBlocks <= 3)
    let kept = (m.TryGetSession "a").Value
    Assert.Equal(12, kept.Computed)
    Assert.Equal(12, kept.Length)
    d.Verify kept

[<Fact>]
let ``the session budget holds when a live sequence lets go of shared blocks`` () =
    let m = KvManager(config 16 4 1)
    let d = SimulatedDevice m
    let p = openSeq m { request [| 1 .. 8 |] with Session = ValueSome "urgent" }
    computeAll d p
    let l = openSeq m { request [| 1 .. 9 |] with Priority = 30 }
    Assert.Equal(8, l.Computed)
    m.Park(p, "urgent")
    Assert.True(m.Stats.ParkedBlocks <= 1)
    m.Release l
    Assert.True(m.Stats.ParkedBlocks <= 1)
    // And when the background request parks too.
    let l2 = openSeq m { request [| 1 .. 9 |] with Priority = 30 }
    computeAll d l2
    m.Park(l2, "job")
    Assert.True(m.Stats.ParkedBlocks <= 1)

[<Fact>]
let ``parking drops blocks reserved beyond what was computed`` () =
    let m = KvManager(config 16 4 16)
    let d = SimulatedDevice m
    let s = openSeq m (request [| 1 .. 12 |])
    Assert.True(m.Reserve(s, 12))
    let plan = d.Plan(s, 4)
    d.ApplyCopies()
    d.Write(s, 4, plan)
    m.Commit(s, 4)
    m.Park(s, "chat")
    Assert.Equal(1, (m.TryGetSession "chat").Value.BlockCount)

// ------------------------------------------------------------------------------------------------
// Recurrent state
// ------------------------------------------------------------------------------------------------

let private recurrent slots = { BlockSize = 4; Blocks = 32; SessionBudgetBlocks = 16; StateSlots = slots; CheckpointsPerSequence = 4 }

[<Fact>]
let ``truncating a recurrent sequence rolls back to the newest checkpoint`` () =
    let m = KvManager(recurrent 16)
    let d = SimulatedDevice m
    let s = openSeq m (request [| 1 .. 14 |])
    d.ApplyCopies()
    for chunk in [ 4; 4; 4; 2 ] do Assert.True(d.Compute(s, chunk))
    m.Truncate(s, 10)
    Assert.Equal(8, s.Computed)
    d.ApplyCopies()
    d.Verify s
    Assert.True(d.Compute(s, 2))
    d.Verify s

[<Fact>]
let ``a recurrent prefix hit starts from the registered checkpoint`` () =
    let m = KvManager(recurrent 16)
    let d = SimulatedDevice m
    let a = openSeq m (request [| 1 .. 9 |])
    d.ApplyCopies()
    for chunk in [ 4; 4; 1 ] do Assert.True(d.Compute(a, chunk))
    let b = openSeq m (request [| 1 .. 11 |])
    Assert.Equal(8, b.Computed)
    d.ApplyCopies()
    d.Verify b
    computeAll d b
    d.Verify b

[<Fact>]
let ``sessions give recurrent state slots to more urgent work`` () =
    let m = KvManager { recurrent 2 with CheckpointsPerSequence = 1 }
    let d = SimulatedDevice m
    let a = openSeq m { request [| 1 .. 5 |] with Priority = 30; Session = ValueSome "a" }
    d.ApplyCopies()
    Assert.True(d.Compute(a, 4))
    m.Park(a, "a")
    Assert.Equal(0, m.Stats.AvailableStateSlots)
    let urgent = m.Open { request [| 50 .. 54 |] with Priority = 0 }
    Assert.True(urgent.IsSome)
    // A more urgent session is not raided by background work.
    let b = openSeq m { request [| 60 .. 64 |] with Priority = 0; Session = ValueSome "b" }
    d.ApplyCopies()
    Assert.True(d.Compute(b, 4))
    m.Park(b, "b")
    Assert.Equal(0, m.Stats.AvailableStateSlots)
    let job = m.Open { request [| 70 .. 74 |] with Priority = 30 }
    Assert.True(job.IsNone)
    Assert.True((m.TryGetSession "b").IsSome)

// ------------------------------------------------------------------------------------------------
// Chains whose registrations ended, trimming order, checkpoints under pressure
// ------------------------------------------------------------------------------------------------

[<Fact>]
let ``a chain whose canonical block was evicted is registered again from its own blocks`` () =
    let m = KvManager(config 12 4 0)
    let d = SimulatedDevice m
    let s = openSeq m (request [| 1 .. 9 |])
    let t = openSeq m (request [| 1 .. 9 |])
    computeAll d s
    Assert.True(d.Compute(t, 4))
    // t's first block is private, but its chain names s's identical, earlier registration.
    Assert.NotEqual(t.Blocks.[0], t.Chain.[0].Block)
    m.Release s
    let y = openSeq m (request [| 200 .. 235 |])
    computeAll d y
    // x evicts s's registered blocks and registers other content under the same ids.
    let x = openSeq m (request [| 100 .. 108 |])
    Assert.True(d.Compute(x, 8))
    Assert.False(m.Pool.IsCurrent t.Chain.[0])
    m.Release y
    Assert.True(d.Compute(t, 5))
    Assert.Equal(2, t.SealedBlocks)
    for i in 0 .. 1 do Assert.True(m.Pool.IsCurrent t.Chain.[i])
    Assert.Equal(t.Blocks.[0], t.Chain.[0].Block)
    let v = openSeq m (request [| 1 .. 13 |])
    Assert.Equal(8, v.Computed)
    d.Verify v
    d.Verify t
    d.Verify x

[<Fact>]
let ``an orphaned registration does not cut later identical prefixes`` () =
    let m = KvManager(config 12 4 0)
    let d = SimulatedDevice m
    let t = openSeq m (request [| 1 .. 9 |])
    let s = openSeq m (request [| 1 .. 5 |])
    computeAll d s
    computeAll d t
    // t's second block is registered under s's first block, which only s holds.
    Assert.Equal(s.Blocks.[0], t.Chain.[0].Block)
    m.Release s
    let y = openSeq m (request [| 200 .. 235 |])
    computeAll d y
    m.Release y
    let u = openSeq m (request [| 1 .. 13 |])
    Assert.Equal(0, u.Computed)
    computeAll d u
    Assert.Equal(3, u.SealedBlocks)
    let w = openSeq m (request [| 1 .. 13 |])
    Assert.Equal(12, w.Computed)
    d.Verify w
    // t's chain names ended registrations; extending it re-registers (here: matches u's blocks).
    m.Append(t, ReadOnlySpan [| 10; 11; 12; 13; 14; 15; 16 |], ReadOnlySpan(Array.create 7 Provenance.Sampled))
    computeAll d t
    Assert.Equal(4, t.SealedBlocks)
    Assert.Equal(u.Chain.[1], t.Chain.[1])
    d.Verify t

[<Fact>]
let ``a reservation trims the sessions whose own tails free blocks before shared ones`` () =
    let m = KvManager(config 6 4 6)
    let d = SimulatedDevice m
    let a = openSeq m { request [| 1 .. 8 |] with Priority = 30 }
    computeAll d a
    let a2 = fork m a
    m.Park(a, "A")
    parkNew m d "C" 30 [| 50 .. 53 |]
    m.Park(a2, "B")
    let z = openSeq m (request [| 60 .. 71 |])
    computeAll d z
    let r = openSeq m (request [| 80 |])
    Assert.True(m.Reserve(r, 1))
    Assert.Equal<string[]>([| "A"; "B" |], m.SessionNames)
    Assert.Equal(2, (m.TryGetSession "A").Value.BlockCount)

[<Fact>]
let ``a reservation takes back a yielding session's share of the block it writes into`` () =
    let m = KvManager(config 3 4 3)
    let d = SimulatedDevice m
    let a = openSeq m { request [| 1 .. 6 |] with Priority = 30 }
    computeAll d a
    let child = fork m a
    m.Park(a, "P")
    let z = openSeq m (request [| 70 .. 73 |])
    computeAll d z
    m.Append(child, ReadOnlySpan [| 7 |], ReadOnlySpan [| Provenance.Sampled |])
    Assert.Equal(1, m.BlocksNeeded(child, 1))
    Assert.True(m.Reserve(child, 1))
    Assert.Empty(m.TakeBlockCopies())
    Assert.Equal(1, (m.TryGetSession "P").Value.BlockCount)
    d.Write(child, 1, d.Plan(child, 1))
    m.Commit(child, 1)
    d.Verify child
    d.Verify((m.TryGetSession "P").Value)

[<Fact>]
let ``blocks needed rejects counts beyond the uncomputed tokens`` () =
    let m = KvManager(config 8 4 0)
    let s = openSeq m (request [| 1 .. 6 |])
    Assert.Equal(2, m.BlocksNeeded(s, 6))
    Assert.Throws<ArgumentOutOfRangeException>(fun () -> m.BlocksNeeded(s, 7) |> ignore) |> ignore
    Assert.Throws<ArgumentOutOfRangeException>(fun () -> m.BlocksNeeded(s, -1) |> ignore) |> ignore
    Assert.Throws<ArgumentOutOfRangeException>(fun () -> m.BlocksNeeded(s, Int32.MaxValue) |> ignore) |> ignore
    m.Release s
    Assert.Throws<InvalidOperationException>(fun () -> m.BlocksNeeded(s, 0) |> ignore) |> ignore

[<Fact>]
let ``resuming with another salt or extra key starts fresh and drops the session`` () =
    let m = KvManager(config 16 4 16)
    let d = SimulatedDevice m
    let s = openSeq m { request [| 1 .. 9 |] with Session = ValueSome "chat"; Salt = 1UL; SaltOffset = 4 }
    computeAll d s
    m.Park(s, "chat")
    // Less shared than the session (its first block is in namespace 0, which this request does not
    // share), another salt, another key.
    for change in [ (fun r -> { r with Salt = 2UL }); (fun r -> { r with SaltOffset = 0 }); (fun r -> { r with ExtraKey = 3UL }) ] do
        let r = change { request [| 1 .. 12 |] with Session = ValueSome "chat"; Salt = 1UL; SaltOffset = 4 }
        let fresh = openSeq m r
        Assert.True((m.TryGetSession "chat").IsNone)
        Assert.Equal(0, m.Stats.ParkedBlocks)
        Assert.Equal(r.Salt, fresh.Salt)
        Assert.Equal(r.ExtraKey, fresh.ExtraKey)
        // The salted blocks of the old sequence are not reused under another namespace or key;
        // its first block lies in namespace 0, shared whatever the salt, under the same key.
        Assert.Equal((if r.ExtraKey = 0UL && r.SaltOffset = 4 then 4 else 0), fresh.Computed)
        computeAll d fresh
        d.Verify fresh
        m.Park(fresh, "chat")
        // Back to the original identity for the next round.
        let again = openSeq m { request [| 1 .. 9 |] with Session = ValueSome "chat"; Salt = 1UL; SaltOffset = 4 }
        computeAll d again
        m.Park(again, "chat")
    // A request that would share more than the session continues it, under the session's offset
    // (its blocks stay as private as they were).
    let resumed = openSeq m { request [| 1 .. 12 |] with Session = ValueSome "chat"; Salt = 1UL; SaltOffset = 8 }
    Assert.Equal(9, resumed.Computed)
    Assert.Equal(4, resumed.SaltOffset)
    computeAll d resumed
    d.Verify resumed

[<Fact>]
let ``state reclaim keeps checkpoints whose release frees nothing`` () =
    let m = KvManager({ recurrent 8 with CheckpointsPerSequence = 4 })
    let d = SimulatedDevice m
    for name, first in [ "A", 1; "B", 100 ] do
        let s = openSeq m { request [| first .. first + 8 |] with Priority = 30; Session = ValueSome name }
        d.ApplyCopies()
        Assert.True(d.Compute(s, 4))
        Assert.True(d.Compute(s, 4))
        Assert.Equal(2, s.Checkpoints.Length)
        // A live fork shares the checkpoints: releasing them alone frees no slot.
        fork m s |> ignore
        d.ApplyCopies()
        m.Park(s, name)
    Assert.Equal(0, m.States.AvailableCount)
    let r = openSeq m (request [| 500 .. 503 |])
    Assert.True(r.StateSlot >= 0)
    Assert.Equal<string[]>([| "B" |], m.SessionNames)
    Assert.Equal(2, (m.TryGetSession "B").Value.Checkpoints.Length)

[<Fact>]
let ``a checkpoint at the cap is only given up when that makes a slot available`` () =
    let m = KvManager({ recurrent 3 with CheckpointsPerSequence = 1 })
    let d = SimulatedDevice m
    let a = openSeq m (request [| 1 .. 9 |])
    d.ApplyCopies()
    Assert.True(d.Compute(a, 4))
    let child = fork m a
    d.ApplyCopies()
    Assert.Equal(0, m.States.AvailableCount)
    Assert.True(d.Compute(a, 4))
    Assert.Equal(1, a.Checkpoints.Length)
    let struct (boundary, _) = a.Checkpoints.[0]
    Assert.Equal(4, boundary)
    d.Verify a
    d.Verify child

[<Fact>]
let ``a remembered failure does not refuse a request with blocks to take back`` () =
    let m = KvManager(config 4 4 4)
    let d = SimulatedDevice m
    let a = openSeq m { request [| 1 .. 6 |] with Priority = 30 }
    computeAll d a
    let child = fork m a
    m.Park(a, "P")
    // A more urgent session pins a block nothing live holds: the quick bound passes, the plan fails.
    parkNew m d "U" 0 [| 40 .. 43 |]
    let z = openSeq m (request [| 70 .. 73 |])
    computeAll d z
    let q = openSeq m { request [| 90 |] with Priority = 30 }
    m.Append(child, ReadOnlySpan [| 7 |], ReadOnlySpan [| Provenance.Sampled |])
    Assert.False(m.Reserve(q, 1))
    // Nothing changed since, but child can take back its share of the block it writes into.
    Assert.True(m.Reserve(child, 1))
    Assert.Equal<string[]>([| "P"; "U" |], m.SessionNames)

/// A repair can make later entries name another sequence's blocks: s names t's first block and its
/// own after it; t's block is evicted, q registers the same three blocks of its own, and s's repair
/// names q's three. When q's second and third blocks are evicted (its first is held), s's chain must
/// be found ended past its first entry and registered again from its own blocks, so a later
/// request still shares all of s's prefix.
[<Fact>]
let ``entries a repair points at another sequence's blocks are checked when those end`` () =
    let m = KvManager(config 16 4 0)
    let d = SimulatedDevice m
    /// Allocates and computes every free block (reclaimable ones included), then lets them go: every
    /// registration nothing holds is evicted.
    let flush (seed: int) =
        let n = m.Stats.FreeBlocks
        let y = openSeq m (request (Array.init (4 * n) (fun i -> seed + i)))
        computeAll d y
        m.Release y
    let t = openSeq m (request [| 1 .. 5 |])
    let s = openSeq m (request [| 1 .. 13 |])
    computeAll d t
    computeAll d s
    Assert.Equal(t.Blocks.[0], s.Chain.[0].Block)
    Assert.Equal(s.Blocks.[1], s.Chain.[1].Block)
    m.Release t
    flush 1000
    Assert.False(m.Pool.IsCurrent s.Chain.[0])
    // q computes the same twelve tokens in blocks of its own; r holds q's first block.
    let q = openSeq m (request [| 1 .. 13 |])
    Assert.Equal(0, q.Computed)
    computeAll d q
    let r = openSeq m (request [| 1 .. 5 |])
    Assert.Equal(4, r.Computed)
    // s grows: its repair names q's blocks for its first three entries.
    m.Append(s, ReadOnlySpan [| 14; 15; 16; 17 |], ReadOnlySpan(Array.create 4 Provenance.Sampled))
    computeAll d s
    for i in 0 .. 2 do Assert.Equal(q.Blocks.[i], s.Chain.[i].Block)
    // q's second and third blocks are evicted; its first stays (r holds it).
    m.Release q
    flush 2000
    Assert.True(m.Pool.IsCurrent s.Chain.[0])
    Assert.False(m.Pool.IsCurrent s.Chain.[1])
    m.Append(s, ReadOnlySpan [| 18; 19; 20; 21 |], ReadOnlySpan(Array.create 4 Provenance.Sampled))
    computeAll d s
    for i in 0 .. s.SealedBlocks - 1 do Assert.True(m.Pool.IsCurrent s.Chain.[i], $"entry %d{i}")
    let u = openSeq m (request [| 1 .. 22 |])
    Assert.Equal(20, u.Computed)
    d.Verify u
    d.Verify s
    d.Verify r

[<Fact>]
let ``a chain whose earlier entry ended is registered again from there`` () =
    let m = KvManager(config 8 4 0)
    let d = SimulatedDevice m
    let t = openSeq m (request [| 1 .. 5 |])
    let s = openSeq m (request [| 1 .. 9 |])
    computeAll d t
    computeAll d s
    // s names t's first block, then its own second block.
    Assert.Equal(t.Blocks.[0], s.Chain.[0].Block)
    m.Release t
    // Five free blocks: four clean, then t's registered first block is evicted.
    let y = openSeq m (request [| 200 .. 219 |])
    computeAll d y
    m.Release y
    // The first entry ended; the second is current but unreachable.
    Assert.False(m.Pool.IsCurrent s.Chain.[0])
    Assert.True(m.Pool.IsCurrent s.Chain.[1])
    m.Append(s, ReadOnlySpan [| 10; 11; 12; 13 |], ReadOnlySpan(Array.create 4 Provenance.Sampled))
    computeAll d s
    Assert.Equal(3, s.SealedBlocks)
    for i in 0 .. 2 do Assert.True(m.Pool.IsCurrent s.Chain.[i])
    let u = openSeq m (request [| 1 .. 14 |])
    Assert.Equal(12, u.Computed)
    d.Verify u
    d.Verify s

[<Fact>]
let ``a fork shares only computed blocks and the partial one needs a new reservation`` () =
    let m = KvManager(config 8 4 0)
    let d = SimulatedDevice m
    let s = openSeq m (request [| 1 .. 10 |])
    Assert.True(d.Compute(s, 6))
    Assert.True(m.Reserve(s, 4))
    Assert.Equal(3, s.BlockCount)
    let child = fork m s
    Assert.Equal(2, child.BlockCount)
    // The reserved third block stays with s alone; the partial second one is shared again.
    Assert.Equal(1, m.Pool.RefCount s.Blocks.[2])
    Assert.Equal(1, m.BlocksNeeded(s, 4))
    Assert.True(d.Compute(s, 4))
    Assert.True(d.Compute(child, 4))
    d.Verify s
    d.Verify child

// ------------------------------------------------------------------------------------------------
// Planned checkpoints, geometric retention, registration
// ------------------------------------------------------------------------------------------------

[<Fact>]
let ``one chunk over many blocks leaves the checkpoints the retention keeps, written during the step`` () =
    let m = KvManager { recurrent 64 with CheckpointsPerSequence = 64 }
    let d = SimulatedDevice m
    let s = openSeq m (request [| 1 .. 101 |])
    d.ApplyCopies()
    // 100 tokens in one chunk: 25 blocks; kept: 16, 20, 22, 24, 25 (n - i < 2^(tz(i) + 1)).
    Assert.True(d.Compute(s, 100))
    Assert.Equal<int[]>([| 64; 80; 88; 96; 100 |], s.Checkpoints.ToArray() |> Array.map (fun (struct (b, _)) -> b))
    d.Verify s
    // A rollback anywhere restarts from the newest checkpoint at or before it.
    m.Truncate(s, 90)
    Assert.Equal(88, s.Computed)
    d.ApplyCopies()
    d.Verify s
    computeAll d s
    d.Verify s

[<Fact>]
let ``the retention keeps one checkpoint per power of two and a rollback recomputes at most twice its distance`` () =
    let m = KvManager { recurrent 64 with Blocks = 300; CheckpointsPerSequence = 64 }
    let d = SimulatedDevice m
    let s = openSeq m (request (Array.init 1025 id))
    d.ApplyCopies()
    let rng = Random 3
    while s.Computed < 1024 do
        Assert.True(d.Compute(s, min (1024 - s.Computed) (rng.Next(1, 40))))
        let n = s.Computed / 4
        let bound = if n = 0 then 0 else Numerics.BitOperations.Log2(uint n) + 1
        Assert.InRange(s.Checkpoints.Length, 0, bound)
        // For every rollback target, the newest checkpoint at or before it is at most
        // 2 * (distance + 1) blocks behind the target.
        for target in 0 .. n do
            let newest = s.Checkpoints.ToArray() |> Array.map (fun (struct (b, _)) -> b / 4) |> Array.filter (fun b -> b <= target) |> Array.fold max 0
            Assert.True(target - newest <= 2 * (n - target + 1), $"n %d{n}, target %d{target}, checkpoint %d{newest}")
    d.Verify s

[<Fact>]
let ``only the end of the shared namespace and the prompt boundary are registered`` () =
    let m = KvManager { recurrent 64 with CheckpointsPerSequence = 64 }
    let d = SimulatedDevice m
    // 12 shared tokens (a system prompt), then this sequence's own: 30 tokens in one chunk.
    let tokens = Array.init 31 (fun i -> 1 + i)
    let a = openSeq m { request tokens with Salt = 9UL; SaltOffset = 12 }
    d.ApplyCopies()
    Assert.True(d.Compute(a, 30))
    // Registered: 12 (the shared namespace's end) and 28 (the prompt boundary); not 16, 20, 24.
    Assert.Equal(2, m.States.CachedCount)
    // Another salt shares the system prompt: it starts from 12, state included.
    let b = openSeq m { request (Array.append tokens.[0..11] [| 500 .. 520 |]) with Salt = 10UL; SaltOffset = 12 }
    Assert.Equal(12, b.Computed)
    d.ApplyCopies()
    d.Verify b
    // The same salt and tokens start from the prompt boundary.
    let c = openSeq m { request tokens with Salt = 9UL; SaltOffset = 12 }
    Assert.Equal(28, c.Computed)
    d.ApplyCopies()
    d.Verify c

[<Fact>]
let ``planned checkpoints not committed give their slots back`` () =
    let m = KvManager { recurrent 6 with CheckpointsPerSequence = 8 }
    let d = SimulatedDevice m
    let s = openSeq m (request [| 1 .. 41 |])
    d.ApplyCopies()
    let available = m.States.AvailableCount
    let rows = Array.zeroCreate<int> 11
    let slots = Array.zeroCreate<int> 11
    // Blocks are reserved first, and a count is within the uncomputed tokens.
    Assert.Throws<InvalidOperationException>(fun () -> m.PlanCheckpoints(s, 40, Span rows, Span slots) |> ignore) |> ignore
    Assert.Throws<ArgumentOutOfRangeException>(fun () -> m.PlanCheckpoints(s, 42, Span rows, Span slots) |> ignore) |> ignore
    Assert.True(m.Reserve(s, 40))
    // Room for the plan is checked.
    Assert.ThrowsAny<ArgumentException>(fun () -> m.PlanCheckpoints(s, 40, Span(rows, 0, 3), Span(slots, 0, 3)) |> ignore) |> ignore
    let planned = m.PlanCheckpoints(s, 40, Span rows, Span slots)
    Assert.True(planned > 0)
    Assert.Equal(available - planned, m.States.AvailableCount)
    // Planning again replaces the plan; a truncate (a cancelled step) drops it.
    m.PlanCheckpoints(s, 40, Span rows, Span slots) |> ignore
    Assert.Equal(available - planned, m.States.AvailableCount)
    m.Truncate(s, s.Length)
    Assert.Equal(0, s.Planned.Length)
    Assert.Equal(available, m.States.AvailableCount)
    // Planned, then parked before committing (a run failed after its step was composed): the plan
    // goes back, the session keeps the live slot, and resuming it moves no plan along.
    Assert.True(m.Reserve(s, 40))
    m.PlanCheckpoints(s, 40, Span rows, Span slots) |> ignore
    m.Park(s, "kept")
    Assert.Equal(available, m.States.AvailableCount)
    let s = openSeq m { request [| 1 .. 41 |] with Session = ValueSome "kept" }
    Assert.Equal(0, s.Planned.Length)
    // Planned, then released (a failed step): every slot is back.
    Assert.True(m.Reserve(s, 40))
    m.PlanCheckpoints(s, 40, Span rows, Span slots) |> ignore
    m.Release s
    Assert.Equal(6, m.States.AvailableCount)
    // With no slot left, a checkpoint is not taken and the sequence still computes exactly.
    let t = openSeq m (request [| 1 .. 41 |])
    let others = [ for _ in 1 .. 5 -> openSeq m (request [| 900 .. 905 |]) ]
    Assert.Equal(0, m.States.AvailableCount)
    d.ApplyCopies()
    Assert.True(d.Compute(t, 40))
    Assert.Equal(0, t.Checkpoints.Length)
    d.Verify t
    for o in others do m.Release o
