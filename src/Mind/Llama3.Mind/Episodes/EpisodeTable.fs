namespace Llama3.Mind

open System
open System.Buffers
open System.Buffers.Binary
open System.IO
open System.IO.Hashing
open System.Numerics
open System.Runtime.InteropServices
open System.Threading
open NodaTime

/// What the mind has decided about an episode, as bits of its flags column.
[<Flags>]
type EpisodeFlags =
    | None = 0UL
    /// Said by the assistant (else by the user).
    | Assistant = 1UL
    /// Must not enter the cortex's state any more.
    | Suppressed = 2UL
    /// Replaced by another episode (its Parent).
    | Superseded = 4UL
    /// In what the last Shown record says the conversation shows before its turn (the episodes the
    /// records since the last rebase added and did not remove).
    | Shown = 8UL

/// One episode's state as the table holds it.
[<Struct>]
type EpisodeState =
    { Lsn: uint64
      /// When it was said, in Unix seconds (floored; the episode holds the exact instant).
      SaidSeconds: int64
      Flags: EpisodeFlags
      /// The pheromone, as log2(sum(amount_i * 2^((t_i - origin) / halfLife))): the current
      /// strength at t is 2^(this - (t - origin) / halfLife); negative infinity when never touched.
      Pheromone: float
      /// The episode that replaced it, or 0.
      Parent: uint64 }

/// The pheromone model: deposits decay with a half-life, in the log domain.
///
/// A strength is a sum of deposits that halve every halfLife: s(t) = sum(a_i * 2^-((t - t_i) / H)).
/// The table keeps L = log2(sum(a_i * 2^((t_i - origin) / H))), so s(t) = 2^(L - (t - origin) / H):
/// ranking episodes by current strength is ranking them by L, whatever the time (no exponential per
/// row), deposits commute (dated in any order they give the same state, up to rounding), and
/// nothing overflows for millennia. A deposit is a log-sum-exp. The relative error of a strength is
/// about |t - origin| / halfLife * 2^-52: negligible for half-lives of hours or more at any date.
module Pheromone =

    /// 2000-01-01T00:00:00Z: times enter as seconds since it, keeping L small.
    let Origin = Instant.FromUtc(2000, 1, 1, 0, 0)

    let private seconds (t: Instant) = (t - Origin).TotalSeconds

    /// L after depositing <paramref name="amount"/> at <paramref name="at"/> on L.
    let deposit (halfLife: Duration) (l: float) (at: Instant) (amount: float32) =
        let added = Math.Log2(float amount) + seconds at / halfLife.TotalSeconds
        if Double.IsNegativeInfinity l then added
        else
            let high = max l added
            high + Math.Log2(1.0 + Math.Pow(2.0, min l added - high))

    /// The strength L stands for at <paramref name="at"/> (+infinity when read long before a
    /// deposit dated far in the future, whose strength then would exceed a double).
    let strength (halfLife: Duration) (l: float) (at: Instant) =
        if Double.IsNegativeInfinity l then 0.0 else Math.Pow(2.0, l - seconds at / halfLife.TotalSeconds)

/// One chunk of rows, struct of arrays: each column a contiguous array, scanned with SIMD.
[<Sealed>]
type internal EpisodeChunk() =
    member val Lsn = Array.zeroCreate<uint64> EpisodeChunk.Rows
    member val Said = Array.zeroCreate<int64> EpisodeChunk.Rows
    member val Flags = Array.zeroCreate<uint64> EpisodeChunk.Rows
    member val Pheromone = Array.create<float> EpisodeChunk.Rows Double.NegativeInfinity
    member val Parent = Array.zeroCreate<uint64> EpisodeChunk.Rows
    /// A row the episode's replacement chain reaches (-1: it is not replaced): a union-find link,
    /// shortened by every walk, never part of the snapshot.
    member val Jump = Array.create<int> EpisodeChunk.Rows -1

    /// Rows per chunk (a power of two: row -> chunk is a shift).
    static member Bits = 14
    static member Rows = 1 <<< EpisodeChunk.Bits

/// The best k (pheromone, row) pairs offered so far: a min-heap whose root is the bar to beat.
/// Higher pheromone is better; on equal pheromone the earlier row is.
[<Sealed>]
type internal TopK(k: int) =
    let pheromone = Array.zeroCreate<float> (max 1 k)
    let rows = Array.zeroCreate<int> (max 1 k)
    let mutable size = 0

    let worse (i: int) (j: int) = pheromone.[i] < pheromone.[j] || (pheromone.[i] = pheromone.[j] && rows.[i] > rows.[j])

    let swap (i: int) (j: int) =
        let l = pheromone.[i]
        let r = rows.[i]
        pheromone.[i] <- pheromone.[j]
        rows.[i] <- rows.[j]
        pheromone.[j] <- l
        rows.[j] <- r

    let siftDown () =
        let mutable i = 0
        let mutable go = true
        while go do
            let l = 2 * i + 1
            if l >= size then go <- false
            else
                let c = if l + 1 < size && worse (l + 1) l then l + 1 else l
                if worse c i then
                    swap c i
                    i <- c
                else go <- false

    /// The pheromone a candidate must exceed (negative infinity until k are held).
    member _.Bar = if size < k then Double.NegativeInfinity else pheromone.[0]

    member _.Offer(l: float, row: int) =
        if size < k then
            pheromone.[size] <- l
            rows.[size] <- row
            let mutable i = size
            size <- size + 1
            while i > 0 && worse i ((i - 1) >>> 1) do
                swap i ((i - 1) >>> 1)
                i <- (i - 1) >>> 1
        elif k > 0 && (l > pheromone.[0] || (l = pheromone.[0] && row < rows.[0])) then
            pheromone.[0] <- l
            rows.[0] <- row
            siftDown ()

    /// The rows held, best first (empties the heap).
    member _.Drain() =
        let result = Array.zeroCreate<int> size
        for j in size - 1 .. -1 .. 0 do
            result.[j] <- rows.[0]
            size <- size - 1
            if size > 0 then
                pheromone.[0] <- pheromone.[size]
                rows.[0] <- rows.[size]
                siftDown ()
        result

/// A copy of an episode table taken for its snapshot (EpisodeTable.Capture), written without
/// holding the table. Its buffers are rented per chunk and column (no array as large as the
/// table); disposing it returns them.
[<Sealed>]
type EpisodeTableImage internal (rows: int, columns: struct (byte[] * int)[][], halfLife: Duration, lastShown: uint64, shownBroken: bool) =
    let mutable returned = false

    /// The rows copied.
    member _.Rows = rows

    /// Writes the snapshot: a 64-byte header (magic "LLEPTAB1", version 3 as u16 at 8, whether the
    /// Shown chain is broken at 10 (1 or 0), a zero byte at 11, the row count as u32 at 12, the LSN
    /// <paramref name="verified"/> through which every record was verified at 16, the LSN of the
    /// last record applied at 24, <paramref name="tie"/> at 32 (a hash of that record, so a snapshot
    /// is only used over the journal it was made from), the half-life in seconds as a double at 40,
    /// CRC-32 of the data at 48, the LSN of the last Shown record applied at 52, CRC-32 of bytes
    /// 0..59 at 60), then each column whole (LSN, said, flags, pheromone, parent), little-endian
    /// 8-byte values. Raises OperationCanceledException when <paramref name="cancellation"/> stops
    /// it between two chunks.
    member _.Write(stream: Stream, applied: uint64, tie: uint64, verified: uint64, ?cancellation: CancellationToken) =
        if returned then raise (ObjectDisposedException "EpisodeTableImage")
        let cancellation = defaultArg cancellation CancellationToken.None
        let crc = Crc32()
        let header = Array.zeroCreate<byte> 64
        stream.Write(header, 0, header.Length)
        for column in columns do
            for struct (buffer, length) in column do
                cancellation.ThrowIfCancellationRequested()
                crc.Append(ReadOnlySpan(buffer, 0, length))
                stream.Write(buffer, 0, length)
        BinaryPrimitives.WriteUInt64LittleEndian(Span header, BinaryPrimitives.ReadUInt64LittleEndian("LLEPTAB1"B))
        BinaryPrimitives.WriteUInt16LittleEndian(Span(header, 8, 2), 3us)
        header.[10] <- (if shownBroken then 1uy else 0uy)
        BinaryPrimitives.WriteUInt32LittleEndian(Span(header, 12, 4), uint32 rows)
        BinaryPrimitives.WriteUInt64LittleEndian(Span(header, 16, 8), verified)
        BinaryPrimitives.WriteUInt64LittleEndian(Span(header, 24, 8), applied)
        BinaryPrimitives.WriteUInt64LittleEndian(Span(header, 32, 8), tie)
        BinaryPrimitives.WriteDoubleLittleEndian(Span(header, 40, 8), halfLife.TotalSeconds)
        BinaryPrimitives.WriteUInt32LittleEndian(Span(header, 48, 4), crc.GetCurrentHashAsUInt32())
        BinaryPrimitives.WriteUInt64LittleEndian(Span(header, 52, 8), lastShown)
        BinaryPrimitives.WriteUInt32LittleEndian(Span(header, 60, 4), Crc32.HashToUInt32(ReadOnlySpan(header, 0, 60)))
        stream.Position <- 0L
        stream.Write(header, 0, header.Length)

    interface IDisposable with
        member _.Dispose() =
            if not returned then
                returned <- true
                for column in columns do
                    for struct (buffer, _) in column do ArrayPool<byte>.Shared.Return buffer

/// The state of every episode of a mind, in episode (LSN) order: when each was said, its flags,
/// its pheromone and what replaced it. Rows live in chunks of 16384 that never move; readers on any
/// thread need no lock (the chunk table and the row count are published with release writes, and
/// every column field is one aligned 8-byte word, never torn). Writers are serialized by the mind;
/// readers also write one thing, the union-find links of replacement chains (aligned int32 words,
/// only ever moved further along their chain, so racing walks stay correct).
///
/// Costs: adding a row O(1); finding an episode's row O(log n); applying a decision O(log n)
/// amortized (a replacement links to the end of its chain); a top-k scan reads three 8-byte
/// columns of every row once, with SIMD, and keeps a k-heap: O(n log k).
[<Sealed>]
type EpisodeTable(halfLife: Duration) =
    let mutable chunks: EpisodeChunk[] = Array.Empty<EpisodeChunk>()
    let mutable count = 0
    /// The LSN of the last Shown record applied (0: none).
    let mutable lastShown = 0UL
    /// A Shown record since the last rebase could not be applied: the Shown flags are not a
    /// chain the conversation can trust.
    let mutable shownBroken = false

    let chunkOf (row: int) = (Volatile.Read &chunks).[row >>> EpisodeChunk.Bits]

    do
        if halfLife <= Duration.Zero then raise (ArgumentOutOfRangeException(nameof halfLife, halfLife, "A half-life is positive"))

    member _.HalfLife = halfLife
    /// Episodes in the table.
    member _.Count = Volatile.Read &count

    /// Adds an episode (LSNs strictly increasing; writer only); returns its row.
    member _.Add(lsn: uint64, said: Instant, speaker: Speaker) =
        let row = count
        if row > 0 then
            let previous = (chunkOf (row - 1)).Lsn.[(row - 1) &&& (EpisodeChunk.Rows - 1)]
            if lsn <= previous then raise (ArgumentException($"Episode %d{lsn} does not follow episode %d{previous}", nameof lsn))
        let c = row >>> EpisodeChunk.Bits
        if c = chunks.Length then
            let grown = Array.zeroCreate<EpisodeChunk> (max 4 (2 * chunks.Length))
            Array.blit chunks 0 grown 0 chunks.Length
            grown.[c] <- EpisodeChunk()
            Volatile.Write(&chunks, grown)
        elif isNull (box chunks.[c]) then chunks.[c] <- EpisodeChunk()
        let chunk = chunks.[c]
        let i = row &&& (EpisodeChunk.Rows - 1)
        chunk.Lsn.[i] <- lsn
        chunk.Said.[i] <- said.ToUnixTimeSeconds()
        chunk.Flags.[i] <- (match speaker with Speaker.Assistant -> uint64 EpisodeFlags.Assistant | Speaker.User -> 0UL)
        chunk.Pheromone.[i] <- Double.NegativeInfinity
        chunk.Parent.[i] <- 0UL
        chunk.Jump.[i] <- -1
        Volatile.Write(&count, row + 1)
        row

    /// The row of episode <paramref name="lsn"/>, or -1 when it is not an episode of the table.
    member _.RowOf(lsn: uint64) =
        let n = Volatile.Read &count
        let table = Volatile.Read &chunks
        let at (row: int) = table.[row >>> EpisodeChunk.Bits].Lsn.[row &&& (EpisodeChunk.Rows - 1)]
        let mutable lo = 0
        let mutable hi = n - 1
        let mutable found = -1
        while found < 0 && lo <= hi do
            let mid = (lo + hi) >>> 1
            let v = at mid
            if v = lsn then found <- mid
            elif v < lsn then lo <- mid + 1
            else hi <- mid - 1
        found

    /// The state of row <paramref name="row"/> (below Count).
    member _.State(row: int) =
        let chunk = chunkOf row
        let i = row &&& (EpisodeChunk.Rows - 1)
        { Lsn = chunk.Lsn.[i]
          SaidSeconds = chunk.Said.[i]
          Flags = LanguagePrimitives.EnumOfValue(Volatile.Read &chunk.Flags.[i])
          Pheromone = Volatile.Read &chunk.Pheromone.[i]
          Parent = Volatile.Read &chunk.Parent.[i] }

    /// The current strength of row <paramref name="row"/> at <paramref name="at"/>.
    member this.Strength(row: int, at: Instant) = Pheromone.strength halfLife (this.State row).Pheromone at

    /// Applies a decision whose target (and replacing episode) are rows of the table (writer only).
    member this.Apply(decision: Decision, at: Instant) =
        let rowOf (lsn: uint64) =
            let row = this.RowOf lsn
            if row < 0 then raise (InvalidDataException $"Decision about LSN %d{lsn}, which is no episode")
            row
        let target = rowOf decision.Target
        let chunk = chunkOf target
        let i = target &&& (EpisodeChunk.Rows - 1)
        match decision with
        | Decision.Touch(_, amount) ->
            Volatile.Write(&chunk.Pheromone.[i], Pheromone.deposit halfLife chunk.Pheromone.[i] at amount)
        | Decision.Suppress _ ->
            Volatile.Write(&chunk.Flags.[i], chunk.Flags.[i] ||| uint64 EpisodeFlags.Suppressed)
        | Decision.Supersede(_, by) ->
            let byRow = rowOf by
            // An episode is replaced once (its replacement is replaced in turn): its chain then never
            // changes, which keeps the union-find links valid.
            if chunk.Flags.[i] &&& uint64 EpisodeFlags.Superseded <> 0UL then
                raise (InvalidDataException $"Episode %d{decision.Target} is already replaced")
            Volatile.Write(&chunk.Parent.[i], by)
            // Linked to the end of by's chain: every union joins two chain ends (union-find's
            // amortized bound).
            Volatile.Write(&chunk.Jump.[i], this.End byRow)
            Volatile.Write(&chunk.Flags.[i], chunk.Flags.[i] ||| uint64 EpisodeFlags.Superseded)

    /// The LSN of the last Shown record applied (0: none).
    member _.LastShown = Volatile.Read &lastShown

    /// Whether a Shown record since the last rebase could not be applied, so the Shown flags are
    /// not a chain to trust (the next record must be a rebase).
    member _.ShownBroken = Volatile.Read &shownBroken

    /// Applies Shown record <paramref name="lsn"/>, whose LSNs are rows of the table (writer only):
    /// a rebase clears every row's Shown flag first (O(rows); a rebase is rare), then the added
    /// episodes are flagged and the removed ones cleared (O(changes log rows)).
    member this.ApplyShown(lsn: uint64, shown: Shown) =
        // Every LSN is checked before anything changes: a refusal leaves the table as it was.
        for e in Seq.append shown.Added shown.Removed do
            if this.RowOf e < 0 then raise (InvalidDataException $"Shown record %d{lsn} names LSN %d{e}, which is no episode")
        let set (e: uint64) (on: bool) =
            let row = this.RowOf e
            let chunk = chunkOf row
            let i = row &&& (EpisodeChunk.Rows - 1)
            let bit = uint64 EpisodeFlags.Shown
            Volatile.Write(&chunk.Flags.[i], (if on then chunk.Flags.[i] ||| bit else chunk.Flags.[i] &&& ~~~bit))
        if shown.Rebase then
            let n = count
            let bit = ~~~(uint64 EpisodeFlags.Shown)
            for row in 0 .. n - 1 do
                let chunk = chunkOf row
                let i = row &&& (EpisodeChunk.Rows - 1)
                if chunk.Flags.[i] &&& ~~~bit <> 0UL then Volatile.Write(&chunk.Flags.[i], chunk.Flags.[i] &&& bit)
            Volatile.Write(&shownBroken, false)
        for e in shown.Added do set e true
        for e in shown.Removed do set e false
        Volatile.Write(&lastShown, lsn)

    /// Records that a Shown record could not be applied (writer only): until a rebase, the Shown
    /// flags are not to be trusted. LastShown stays the last record applied.
    member _.BreakShown() = Volatile.Write(&shownBroken, true)

    /// Whether superseding <paramref name="target"/>, an episode not replaced yet (ArgumentException
    /// otherwise), by <paramref name="by"/> would close a loop: by is target, or the end of by's
    /// chain is target.
    /// O(log n): the rows by binary search, then nearly O(1) through the union-find links.
    member this.WouldLoop(target: uint64, by: uint64) =
        let t = this.RowOf target
        let b = this.RowOf by
        if t >= 0 && (this.State t).Flags.HasFlag EpisodeFlags.Superseded then
            invalidArg (nameof target) $"Episode %d{target} is already replaced"
        t >= 0 && b >= 0 && (b = t || this.End b = t)

    /// Whether <paramref name="lsn"/> is an episode already replaced (an episode is replaced once).
    member this.IsReplaced(lsn: uint64) =
        let row = this.RowOf lsn
        row >= 0 && (this.State row).Flags.HasFlag EpisodeFlags.Superseded

    /// The row at the end of <paramref name="row"/>'s replacement chain, by the union-find links
    /// with path halving (any thread: a link is only ever moved to a row further along the same
    /// chain, so racing walks stay correct). Amortized O(log n) at worst, nearly O(1) in practice;
    /// a loop (only in forged state) raises.
    member private _.End(row: int) =
        let jump (r: int) = Volatile.Read &(chunkOf r).Jump.[r &&& (EpisodeChunk.Rows - 1)]
        let mutable r = row
        let mutable p = jump r
        let mutable steps = 0
        let limit = Volatile.Read &count
        while p >= 0 && steps <= limit do
            let g = jump p
            if g >= 0 then
                Volatile.Write(&(chunkOf r).Jump.[r &&& (EpisodeChunk.Rows - 1)], g)
                r <- g
            else r <- p
            p <- jump r
            steps <- steps + 1
        if p >= 0 then raise (InvalidDataException "The replacements form a loop")
        r

    /// The episode that holds the current value of <paramref name="lsn"/>: itself, or the end of the
    /// chain of episodes that replaced it. O(log n): the row by binary search, then nearly O(1)
    /// through the union-find links (path halving).
    member this.Current(lsn: uint64) =
        let row = this.RowOf lsn
        if row < 0 then lsn else (this.State(this.End row)).Lsn

    /// The <paramref name="k"/> strongest episodes (touched at least once) whose flags have none of
    /// <paramref name="exclude"/> and that were said between <paramref name="fromSeconds"/> and
    /// <paramref name="toSeconds"/> (Unix seconds, inclusive), strongest first (ties: earlier row
    /// first). One SIMD pass over the pheromone, flags and said columns; O(n log k).
    member _.Strongest(k: int, exclude: EpisodeFlags, fromSeconds: int64, toSeconds: int64) : int[] =
        if k < 0 then raise (ArgumentOutOfRangeException(nameof k, k, "Not negative"))
        let n = Volatile.Read &count
        let table = Volatile.Read &chunks
        let best = TopK(min k n)
        let excludeBits = uint64 exclude
        if k > 0 && n > 0 then
            let width = Vector<float>.Count
            let excludeV = Vector<uint64> excludeBits
            let fromV = Vector<int64> fromSeconds
            let toV = Vector<int64> toSeconds
            for c in 0 .. ((n + EpisodeChunk.Rows - 1) >>> EpisodeChunk.Bits) - 1 do
                let chunk = table.[c]
                let baseRow = c <<< EpisodeChunk.Bits
                let rows = min EpisodeChunk.Rows (n - baseRow)
                let pheromone = chunk.Pheromone
                let flags = chunk.Flags
                let said = chunk.Said
                let mutable i = 0
                if Vector.IsHardwareAccelerated then
                    while i + width <= rows do
                        // Lanes that pass every filter and beat the current bar.
                        let candidates =
                            Vector.GreaterThan(Vector<float>(ReadOnlySpan(pheromone, i, width)), Vector<float> best.Bar)
                            &&& Vector.AsVectorInt64(Vector.Equals(Vector<uint64>(ReadOnlySpan(flags, i, width)) &&& excludeV, Vector<uint64>.Zero))
                            &&& Vector.GreaterThanOrEqual(Vector<int64>(ReadOnlySpan(said, i, width)), fromV)
                            &&& Vector.LessThanOrEqual(Vector<int64>(ReadOnlySpan(said, i, width)), toV)
                        if candidates <> Vector<int64>.Zero then
                            for lane in 0 .. width - 1 do
                                if candidates.[lane] <> 0L then best.Offer(pheromone.[i + lane], baseRow + i + lane)
                        i <- i + width
                while i < rows do
                    let l = pheromone.[i]
                    if not (Double.IsNegativeInfinity l) && flags.[i] &&& excludeBits = 0UL
                       && said.[i] >= fromSeconds && said.[i] <= toSeconds then
                        best.Offer(l, baseRow + i)
                    i <- i + 1
        best.Drain()

    /// A copy of the table for a snapshot (writer only): O(rows) memory copied into rented buffers,
    /// so the file is written later (EpisodeTableImage.Write) while the table goes on changing; the
    /// caller disposes it.
    member _.Capture() : EpisodeTableImage =
        let n = count
        let chunkCount = (n + EpisodeChunk.Rows - 1) >>> EpisodeChunk.Bits
        let columns =
            Array.init 5 (fun column ->
                Array.init chunkCount (fun c ->
                    let rows = min EpisodeChunk.Rows (n - (c <<< EpisodeChunk.Bits))
                    let buffer = ArrayPool<byte>.Shared.Rent(8 * rows)
                    EpisodeTable.ColumnBytes(chunks.[c], column, rows).CopyTo(Span(buffer, 0, 8 * rows))
                    struct (buffer, 8 * rows)))
        new EpisodeTableImage(n, columns, halfLife, lastShown, shownBroken)

    /// The table a snapshot holds (EpisodeTableImage.Write), with the LSN of the last record
    /// applied, the tie and the LSN verified through, when the snapshot is intact (both checksums),
    /// of this half-life and well-formed (LSNs strictly increasing, flags known, parents among the
    /// episodes, neither the last Shown record nor the LSN verified through after the last record
    /// applied); else nothing. Reads it once.
    static member TryLoad(stream: Stream, halfLife: Duration) : struct (EpisodeTable * uint64 * uint64 * uint64) voption =
        let header = Array.zeroCreate<byte> EpisodeTable.SnapshotHeaderSize
        let u64 (at: int) = BinaryPrimitives.ReadUInt64LittleEndian(ReadOnlySpan(header, at, 8))
        if stream.ReadAtLeast(Span header, header.Length, false) < header.Length then ValueNone
        elif BinaryPrimitives.ReadUInt64LittleEndian(ReadOnlySpan header) <> EpisodeTable.SnapshotMagic
             || BinaryPrimitives.ReadUInt16LittleEndian(ReadOnlySpan(header, 8, 2)) <> 3us
             || header.[10] > 1uy || header.[11] <> 0uy
             || BinaryPrimitives.ReadUInt32LittleEndian(ReadOnlySpan(header, 60, 4)) <> Crc32.HashToUInt32(ReadOnlySpan(header, 0, 60))
             || BinaryPrimitives.ReadDoubleLittleEndian(ReadOnlySpan(header, 40, 8)) <> halfLife.TotalSeconds then ValueNone
        elif u64 52 > u64 24 || u64 16 > u64 24 then ValueNone
        else
            let rows = BinaryPrimitives.ReadUInt32LittleEndian(ReadOnlySpan(header, 12, 4))
            if rows > uint32 Int32.MaxValue || stream.Length <> int64 EpisodeTable.SnapshotHeaderSize + 40L * int64 rows then ValueNone
            else
                let n = int rows
                let table = EpisodeTable halfLife
                let chunkCount = (n + EpisodeChunk.Rows - 1) >>> EpisodeChunk.Bits
                let loaded = Array.init (max 4 chunkCount) (fun c -> if c < chunkCount then EpisodeChunk() else Unchecked.defaultof<_>)
                let crc = Crc32()
                let mutable complete = true
                for column in 0 .. 4 do
                    for c in 0 .. chunkCount - 1 do
                        let rows = min EpisodeChunk.Rows (n - (c <<< EpisodeChunk.Bits))
                        let bytes = EpisodeTable.ColumnBytes(loaded.[c], column, rows)
                        if stream.ReadAtLeast(bytes, bytes.Length, false) < bytes.Length then complete <- false
                        crc.Append(Span<byte>.op_Implicit bytes)
                if not complete || crc.GetCurrentHashAsUInt32() <> BinaryPrimitives.ReadUInt32LittleEndian(ReadOnlySpan(header, 48, 4)) then ValueNone
                else
                    table.Adopt(loaded, n, u64 52, header.[10] = 1uy)
                    if table.WellFormed() then
                        table.LinkChains()
                        ValueSome(struct (table, u64 24, u64 32, u64 16))
                    else ValueNone

    /// Sets every row's union-find link to its parent's row (a loaded table: O(n log n)).
    member private this.LinkChains() =
        for row in 0 .. count - 1 do
            let parent = (this.State row).Parent
            (chunkOf row).Jump.[row &&& (EpisodeChunk.Rows - 1)] <- (if parent = 0UL then -1 else this.RowOf parent)

    /// Takes over loaded chunks (a fresh table only).
    member private _.Adopt(loaded: EpisodeChunk[], n: int, shownAt: uint64, broken: bool) =
        Volatile.Write(&chunks, loaded)
        Volatile.Write(&count, n)
        lastShown <- shownAt
        shownBroken <- broken

    /// Whether the rows are a valid table: LSNs strictly increasing, only known flags, a pheromone
    /// that is finite or never set, parents that are episodes of the table and no loop of
    /// replacements (each chain walked once: O(n log n)).
    member private this.WellFormed() =
        let n = count
        let known = uint64 (EpisodeFlags.Assistant ||| EpisodeFlags.Suppressed ||| EpisodeFlags.Superseded ||| EpisodeFlags.Shown)
        let mutable ok = true
        let mutable previous = 0UL
        let mutable row = 0
        while ok && row < n do
            let s = this.State row
            let flags = uint64 s.Flags
            ok <- s.Lsn > previous
                  && flags &&& ~~~known = 0UL
                  && (Double.IsNegativeInfinity s.Pheromone || Double.IsFinite s.Pheromone)
                  && ((s.Parent = 0UL) = (flags &&& uint64 EpisodeFlags.Superseded = 0UL))
                  && (s.Parent = 0UL || this.RowOf s.Parent >= 0)
            previous <- s.Lsn
            row <- row + 1
        // Loops: walk each chain, marking rows of the walk 1 and finished rows 2.
        let marks = Array.zeroCreate<byte> n
        let mutable start = 0
        while ok && start < n do
            if marks.[start] = 0uy then
                let mutable at = start
                let mutable walking = true
                while walking do
                    if marks.[at] = 1uy then
                        ok <- false
                        walking <- false
                    elif marks.[at] = 2uy then walking <- false
                    else
                        marks.[at] <- 1uy
                        let parent = (this.State at).Parent
                        if parent = 0UL then walking <- false else at <- this.RowOf parent
                // Close the walk.
                let mutable at = start
                while at >= 0 && marks.[at] = 1uy do
                    marks.[at] <- 2uy
                    let parent = (this.State at).Parent
                    at <- if parent = 0UL then -1 else this.RowOf parent
            start <- start + 1
        ok

    /// The bytes of the first <paramref name="rows"/> values of column <paramref name="column"/>
    /// (0 LSN, 1 said, 2 flags, 3 pheromone, 4 parent) of a chunk, little-endian (every platform
    /// .NET runs on).
    static member internal ColumnBytes(chunk: EpisodeChunk, column: int, rows: int) : Span<byte> =
        match column with
        | 0 -> MemoryMarshal.AsBytes(Span(chunk.Lsn, 0, rows))
        | 1 -> MemoryMarshal.AsBytes(Span(chunk.Said, 0, rows))
        | 2 -> MemoryMarshal.AsBytes(Span(chunk.Flags, 0, rows))
        | 3 -> MemoryMarshal.AsBytes(Span(chunk.Pheromone, 0, rows))
        | _ -> MemoryMarshal.AsBytes(Span(chunk.Parent, 0, rows))

    static member SnapshotMagic = BinaryPrimitives.ReadUInt64LittleEndian("LLEPTAB1"B)
    static member SnapshotHeaderSize = 64

