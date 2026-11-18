namespace Llama3.Kv

open System

/// Where a token of a sequence came from. Kept per token on the host (one byte), it makes exact
/// what would otherwise be guessed from text: a tool call is only recognized in Sampled tokens,
/// and KV of Spliced tokens (reused from another position) never enters shared prefix matching.
type Provenance =
    | System = 0uy
    | Prompt = 1uy
    | Memory = 2uy
    | Sampled = 3uy
    | Injected = 4uy
    | Spliced = 5uy

/// Who owns a sequence right now.
type SequenceOwner =
    /// A running request.
    | Live
    /// A session between two requests (its blocks are parked).
    | Parked of session: string
    /// Ended, or handed over to a new handle when its session was resumed.
    | Released

module internal Growth =
    let ensure (array: 'T[]) (needed: int) : 'T[] =
        if array.Length >= needed then array
        else
            let grown = Array.zeroCreate<'T> (max needed (array.Length * 2))
            Array.blit array 0 grown 0 array.Length
            grown

/// A token stream and the KV it owns: tokens with their provenance, the block table, the chain of
/// its sealed blocks (hash and the registration standing for each), and the number of tokens
/// whose KV is written (Computed). Recurrent models add a live state slot and checkpoints taken at
/// block boundaries.
///
/// Created and mutated only by the <see cref="KvManager"/> that owns it; everything public is a
/// read-only view, valid until the next manager call on this sequence. A handle is dead once
/// Released: resuming a session returns a new handle, so a stale one can never act on the new request.
[<Sealed>]
type Sequence internal (manager: obj, id: int64, blockSize: int, salt: uint64, saltOffset: int, extraKey: uint64) =
    let mutable tokens = Array.zeroCreate<int> 64
    let mutable provenance = Array.zeroCreate<Provenance> 64
    let mutable length = 0
    let mutable blocks = Array.zeroCreate<int> 8
    let mutable blockCount = 0
    let mutable hashes = Array.zeroCreate<BlockHash> 8
    let mutable chain = Array.zeroCreate<BlockIdentity> 8
    let mutable sealedCount = 0
    let mutable chainBroken = false
    let mutable computed = 0
    let mutable state = -1
    let mutable checkpoints = Array.zeroCreate<struct (int * int)> 4
    let mutable checkpointCount = 0
    let mutable owner = Live
    let mutable priority = 0

    member internal _.Manager = manager
    member _.Id = id
    member _.BlockSize = blockSize
    /// Prefix-cache namespace: blocks ending at or before <see cref="SaltOffset"/> are shared (0);
    /// the block containing the offset and every later one belong to this salt.
    member _.Salt = salt
    member _.SaltOffset = saltOffset
    /// Anything else that changes the KV (an adapter id); part of every block hash.
    member _.ExtraKey = extraKey
    member _.Length = length
    /// Tokens whose KV is written and valid.
    member _.Computed = computed
    member _.Tokens = ReadOnlySpan<int>(tokens, 0, length)
    member _.Provenance = ReadOnlySpan<Provenance>(provenance, 0, length)
    member _.Blocks = ReadOnlySpan<int>(blocks, 0, blockCount)
    member _.BlockCount = blockCount
    /// Leading blocks whose chain is known (full, computed, exact KV).
    member _.SealedBlocks = sealedCount
    member _.BlockHashes = ReadOnlySpan<BlockHash>(hashes, 0, sealedCount)
    /// For each sealed block, the registration that stands for its content: this sequence's own
    /// block, or an identical block registered earlier under the same parent. Before the chain is
    /// extended, every entry from the first one whose registration has since ended is registered
    /// again from this sequence's own blocks.
    member _.Chain = ReadOnlySpan<BlockIdentity>(chain, 0, sealedCount)
    /// Live recurrent state slot (-1 for attention-only models).
    member _.StateSlot = state
    /// Checkpoints as (token boundary, state slot), oldest first.
    member _.Checkpoints = ReadOnlySpan<struct (int * int)>(checkpoints, 0, checkpointCount)
    member _.Owner = owner
    /// Urgency of the work using this sequence (lower is more urgent).
    member _.Priority = priority

    /// Namespace of block <paramref name="index"/>.
    member _.NamespaceOf(index: int) = if (index + 1) * blockSize <= saltOffset then 0UL else salt

    /// Physical KV slot (block * BlockSize + offset) of the token at <paramref name="position"/>.
    member _.SlotOf(position: int) =
        if position < 0 || position >= blockCount * blockSize then
            raise (ArgumentOutOfRangeException(nameof position, position, $"No block holds position %d{position}"))
        blocks.[position / blockSize] * blockSize + (position &&& (blockSize - 1))

    // ---- internal mutation, used by KvManager ----

    member internal _.AppendTokens(source: ReadOnlySpan<int>, origin: ReadOnlySpan<Provenance>) =
        tokens <- Growth.ensure tokens (length + source.Length)
        provenance <- Growth.ensure provenance (length + source.Length)
        source.CopyTo(Span<int>(tokens, length, source.Length))
        origin.CopyTo(Span<Provenance>(provenance, length, origin.Length))
        length <- length + source.Length

    member internal _.SetLength(n: int) = length <- n
    member internal _.SetComputed(n: int) = computed <- n
    member internal _.SetOwner(o: SequenceOwner) = owner <- o
    member internal _.SetPriority(p: int) = priority <- p

    member internal _.PushBlock(b: int) =
        blocks <- Growth.ensure blocks (blockCount + 1)
        blocks.[blockCount] <- b
        blockCount <- blockCount + 1

    member internal _.SetBlock(index: int, b: int) = blocks.[index] <- b

    member internal _.PopBlock() =
        blockCount <- blockCount - 1
        blocks.[blockCount]

    /// <see cref="BlockPool.EndedRegistrations"/> when the whole chain was last found current (-1: never).
    member val internal ChainCheckedAt = -1L with get, set

    member internal _.ChainBroken = chainBroken
    member internal _.BreakChain() = chainBroken <- true

    member internal _.PushSealed(h: BlockHash, canonical: BlockIdentity) =
        hashes <- Growth.ensure hashes (sealedCount + 1)
        chain <- Growth.ensure chain (sealedCount + 1)
        hashes.[sealedCount] <- h
        chain.[sealedCount] <- canonical
        sealedCount <- sealedCount + 1

    member internal _.SetChain(index: int, canonical: BlockIdentity) = chain.[index] <- canonical

    /// Keeps the first <paramref name="n"/> sealed blocks; sealing may resume after them.
    member internal _.TruncateSealed(n: int) =
        sealedCount <- min sealedCount n
        chainBroken <- false

    member internal _.SetState(s: int) = state <- s

    member internal _.PushCheckpoint(boundary: int, slot: int) =
        checkpoints <- Growth.ensure checkpoints (checkpointCount + 1)
        checkpoints.[checkpointCount] <- struct (boundary, slot)
        checkpointCount <- checkpointCount + 1

    /// Removes and returns the oldest checkpoint.
    member internal _.ShiftCheckpoint() =
        let first = checkpoints.[0]
        Array.blit checkpoints 1 checkpoints 0 (checkpointCount - 1)
        checkpointCount <- checkpointCount - 1
        first

    /// Removes and returns the checkpoint at <paramref name="index"/> (oldest first).
    member internal _.RemoveCheckpointAt(index: int) =
        let removed = checkpoints.[index]
        Array.blit checkpoints (index + 1) checkpoints index (checkpointCount - index - 1)
        checkpointCount <- checkpointCount - 1
        removed

    /// Removes and returns the newest checkpoint.
    member internal _.PopCheckpoint() =
        checkpointCount <- checkpointCount - 1
        checkpoints.[checkpointCount]

    member internal _.Adopt
        (t: int[], p: Provenance[], len: int, b: int[], bc: int, h: BlockHash[], c: BlockIdentity[], sc: int, broken: bool,
         comp: int, st: int, cp: struct (int * int)[], cpc: int) =
        tokens <- t
        provenance <- p
        length <- len
        blocks <- b
        blockCount <- bc
        hashes <- h
        chain <- c
        sealedCount <- sc
        chainBroken <- broken
        computed <- comp
        state <- st
        checkpoints <- cp
        checkpointCount <- cpc

    /// Moves everything this sequence holds into <paramref name="target"/> (references included,
    /// no reference count changes) and leaves this handle empty and Released.
    member internal _.MoveInto(target: Sequence) =
        target.Adopt(tokens, provenance, length, blocks, blockCount, hashes, chain, sealedCount, chainBroken, computed, state, checkpoints, checkpointCount)
        tokens <- Array.empty
        provenance <- Array.empty
        length <- 0
        blocks <- Array.empty
        blockCount <- 0
        hashes <- Array.empty
        chain <- Array.empty
        sealedCount <- 0
        computed <- 0
        state <- -1
        checkpoints <- Array.empty
        checkpointCount <- 0
        owner <- Released
