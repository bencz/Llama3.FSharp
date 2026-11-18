/// A simulated device for the KV manager: every KV slot and recurrent state slot holds the identity
/// of exactly what produced it (the whole token prefix, plus the namespace and extra key the block
/// was computed under), so a test can check that every sequence reads precisely its own KV,
/// whatever sharing, copying, eviction and rollback happened in between.
module Llama3.Tests.DeviceModel

open System
open Llama3.Kv

let private mix (h: uint64) (v: uint64) =
    let x = (h ^^^ v) * 1099511628211UL
    x ^^^ (x >>> 29)

/// Identity of the KV at <paramref name="position"/> of <paramref name="s"/>.
let kvIdentity (s: Sequence) (position: int) =
    let tokens = s.Tokens
    let mutable h = 1469598103934665603UL
    for i in 0 .. position do
        h <- mix h (uint64 (uint32 tokens.[i]))
    let ns = s.NamespaceOf(position / s.BlockSize)
    mix (mix (h ^^^ uint64 position) ns) s.ExtraKey

/// Identity of a recurrent state after the first n tokens of <paramref name="s"/> (0 = initial).
let stateIdentity (s: Sequence) (n: int) =
    if n = 0 then 0UL
    else
        let tokens = s.Tokens
        let mutable h = 7UL
        for i in 0 .. n - 1 do
            h <- mix h (uint64 (uint32 tokens.[i]))
        h

[<Sealed>]
type SimulatedDevice(manager: KvManager) =
    let bs = manager.Config.BlockSize
    let kv = Array.zeroCreate<uint64> (manager.Config.Blocks * bs)
    let states = Array.zeroCreate<uint64> (max 1 manager.Config.StateSlots)

    member _.Kv = kv
    member _.States = states

    /// Replays the copies the manager listed, in order.
    member _.ApplyCopies() =
        for c in manager.TakeBlockCopies() do
            Array.blit kv (c.Source * bs) kv (c.Destination * bs) bs
        for c in manager.TakeStateCopies() do
            states.[c.Destination] <- if c.Source < 0 then 0UL else states.[c.Source]

    /// What the backend does for <paramref name="count"/> reserved tokens of <paramref name="s"/>:
    /// write their KV and the recurrent state after them.
    member _.Write(s: Sequence, count: int) =
        let start = s.Computed
        for p in start .. start + count - 1 do
            kv.[s.SlotOf p] <- kvIdentity s p
        if s.StateSlot >= 0 then states.[s.StateSlot] <- stateIdentity s (start + count)

    /// One single-sequence step: reserve, replay copies, write, commit, replay checkpoint copies.
    member this.Compute(s: Sequence, count: int) : bool =
        if not (manager.Reserve(s, count)) then false
        else
            this.ApplyCopies()
            this.Write(s, count)
            manager.Commit(s, count)
            this.ApplyCopies()
            true

    /// Every computed position of <paramref name="s"/> reads its own KV, and its live recurrent
    /// state and checkpoints match what it computed.
    member _.Verify(s: Sequence) =
        for p in 0 .. s.Computed - 1 do
            if kv.[s.SlotOf p] <> kvIdentity s p then
                failwith $"Sequence %d{s.Id} reads foreign KV at position %d{p} (block %d{s.Blocks.[p / bs]})"
        if s.StateSlot >= 0 && states.[s.StateSlot] <> stateIdentity s s.Computed then
            failwith $"Sequence %d{s.Id}: live state does not match %d{s.Computed} computed tokens"
        for struct (boundary, slot) in s.Checkpoints do
            if boundary > s.Computed then failwith $"Sequence %d{s.Id}: checkpoint at %d{boundary} beyond %d{s.Computed} computed"
            if states.[slot] <> stateIdentity s boundary then
                failwith $"Sequence %d{s.Id}: checkpoint at %d{boundary} holds another state"
