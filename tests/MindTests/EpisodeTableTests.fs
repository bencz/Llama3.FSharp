/// The episode table: the salience model, decisions applied in place, replacement chains, the SIMD
/// top-k scan against a brute-force reference, readers beside a writer, snapshots, and the table as
/// a mind keeps it (decisions in the journal, replay, snapshot ties, upgrades from format 1).
module Llama3.Tests.EpisodeTableTests

open System
open System.Collections.Generic
open System.IO
open System.Threading.Tasks
open NodaTime
open Xunit
open Llama3.Storage
open Llama3.Mind

let private day = Duration.FromDays 1
let private halfLife = Duration.FromDays 14
let private t0 = Instant.FromUtc(2026, 1, 1, 0, 0)

let private close (d: IDisposable) = d.Dispose()

[<Fact>]
let ``salience deposits commute, halve every half-life and never overflow`` () =
    let rng = Random 3
    for _ in 1 .. 200 do
        let deposits = [| for _ in 1 .. rng.Next(1, 30) -> struct (t0.Plus(Duration.FromHours(rng.NextDouble() * 2000.0)), float32 (rng.NextDouble() * 5.0 + 0.01)) |]
        let apply (order: struct (Instant * float32)[]) =
            order |> Array.fold (fun l (struct (at, a)) -> Salience.deposit halfLife l at a) Double.NegativeInfinity
        let forward = apply deposits
        let shuffled = apply (deposits |> Array.sortBy (fun _ -> rng.Next()))
        Assert.Equal(forward, shuffled, 9)
        // The direct sum of decayed deposits.
        let now = t0.Plus(Duration.FromDays 200)
        let direct = deposits |> Array.sumBy (fun (struct (at, a)) -> float a * Math.Pow(2.0, -((now - at).TotalSeconds / halfLife.TotalSeconds)))
        Assert.Equal(1.0, Salience.strength halfLife forward now / direct, 9)
    let l = Salience.deposit halfLife Double.NegativeInfinity t0 8.0f
    Assert.Equal(8.0, Salience.strength halfLife l t0, 9)
    Assert.Equal(4.0, Salience.strength halfLife l (t0 + halfLife), 9)
    Assert.Equal(2.0, Salience.strength halfLife l (t0 + halfLife + halfLife), 9)
    Assert.Equal(0.0, Salience.strength halfLife Double.NegativeInfinity t0)
    // The ends of the calendar, and a tiny half-life.
    for at in [ Instant.FromUtc(1, 1, 1, 0, 0); Instant.FromUtc(9999, 12, 31, 0, 0) ] do
        let edge = Salience.deposit (Duration.FromSeconds 1L) (Salience.deposit halfLife Double.NegativeInfinity at 1.0f) at 1.0f
        Assert.True(Double.IsFinite edge)
        let tiny = Salience.deposit (Duration.FromSeconds 1L) Double.NegativeInfinity at 3.0f
        Assert.True(Double.IsFinite tiny)
        // The relative error grows with |t - origin| / halfLife: about that times 2^-52.
        let bound = abs (at - Salience.Origin).TotalSeconds * Math.Pow(2.0, -50.0)
        Assert.True(abs (Salience.strength (Duration.FromSeconds 1L) tiny at / 3.0 - 1.0) <= bound)

let private filled (n: int) (seed: int) =
    let rng = Random seed
    let table = EpisodeTable halfLife
    for i in 0 .. n - 1 do
        table.Add(uint64 (2 * i + 1), t0.Plus(Duration.FromMinutes(float (rng.Next(0, 500000)))), (if rng.Next 2 = 0 then Speaker.User else Speaker.Assistant)) |> ignore
    table, rng

[<Fact>]
let ``decisions change state in place and replacement chains end at the current value`` () =
    let table, _ = filled 10 1
    Assert.Equal(10, table.Count)
    Assert.Equal(3, table.RowOf 7UL)
    Assert.Equal(-1, table.RowOf 8UL)
    Assert.Equal(-1, table.RowOf 0UL)
    Assert.Equal(-1, table.RowOf 99UL)
    Assert.Throws<ArgumentException>(fun () -> table.Add(19UL, t0, Speaker.User) |> ignore) |> ignore
    table.Apply(Decision.Touch(5UL, 2.0f), t0)
    table.Apply(Decision.Touch(5UL, 2.0f), t0)
    Assert.Equal(4.0, table.Strength(2, t0), 9)
    table.Apply(Decision.Suppress 7UL, t0)
    Assert.True((table.State 3).Flags.HasFlag EpisodeFlags.Suppressed)
    // 1 -> 9 -> 15: the current value of 1 is 15.
    table.Apply(Decision.Supersede(1UL, 9UL), t0)
    table.Apply(Decision.Supersede(9UL, 15UL), t0)
    Assert.Equal(15UL, table.Current 1UL)
    Assert.Equal(15UL, table.Current 9UL)
    Assert.Equal(15UL, table.Current 15UL)
    Assert.Equal(9UL, (table.State 0).Parent)
    Assert.True(table.WouldLoop(15UL, 1UL))
    Assert.True(table.WouldLoop(17UL, 17UL))
    // The target of a check is an episode not replaced yet.
    Assert.Throws<ArgumentException>(fun () -> table.WouldLoop(9UL, 1UL) |> ignore) |> ignore
    Assert.False(table.WouldLoop(17UL, 1UL))
    Assert.Throws<InvalidDataException>(fun () -> table.Apply(Decision.Touch(4UL, 1.0f), t0)) |> ignore
    Assert.Throws<InvalidDataException>(fun () -> table.Apply(Decision.Supersede(3UL, 4UL), t0)) |> ignore
    // An episode is replaced once: replacing it again is refused, its current value is replaced.
    Assert.True(table.IsReplaced 1UL)
    Assert.False(table.IsReplaced 15UL)
    Assert.Throws<InvalidDataException>(fun () -> table.Apply(Decision.Supersede(1UL, 17UL), t0)) |> ignore
    Assert.Equal(9UL, (table.State 0).Parent)
    table.Apply(Decision.Supersede(15UL, 17UL), t0)
    Assert.Equal(17UL, table.Current 1UL)

/// Replacement chains stay nearly O(1) per check and per current value however they were built:
/// a chain of 100000 episodes built backwards (each new replacement in front of the chain, the
/// worst case for walking it) gives the end of the chain to every episode, refuses the loop back
/// to the start, and the same over a table loaded from its snapshot.
[<Fact>]
let ``a long chain built backwards is checked and followed in nearly constant time`` () =
    let n = 100000
    let table = EpisodeTable halfLife
    for i in 1 .. n do table.Add(uint64 i, t0, Speaker.User) |> ignore
    // n-1 -> n, then n-2 -> n-1, ...: every Supersede puts a new episode in front of the chain.
    let watch = Diagnostics.Stopwatch.StartNew()
    for i in n - 1 .. -1 .. 1 do
        Assert.False(table.WouldLoop(uint64 i, uint64 (i + 1)))
        table.Apply(Decision.Supersede(uint64 i, uint64 (i + 1)), t0)
    for i in 1 .. n do Assert.Equal(uint64 n, table.Current(uint64 i))
    Assert.True(table.WouldLoop(uint64 n, 1UL))
    // A quadratic walk would take minutes here; nearly O(1) per step takes well under one.
    Assert.True(watch.Elapsed < TimeSpan.FromSeconds 20.0, $"%A{watch.Elapsed}")
    let bytes =
        use stream = new MemoryStream()
        (use image = table.Capture() in image.Write(stream, uint64 n, 0UL, 0UL))
        stream.ToArray()
    match EpisodeTable.TryLoad(new MemoryStream(bytes), halfLife) with
    | ValueSome(struct (loaded, _, _, _)) ->
        Assert.Equal(uint64 n, loaded.Current 1UL)
        Assert.Equal(uint64 n, loaded.Current(uint64 (n / 2)))
        Assert.True(loaded.WouldLoop(uint64 n, 1UL))
    | ValueNone -> failwith "refused"

/// The reference top-k: every row, filtered and sorted.
let private reference (table: EpisodeTable) (k: int) (exclude: EpisodeFlags) (from: int64) (until: int64) =
    [| for row in 0 .. table.Count - 1 do
           let s = table.State row
           if not (Double.IsNegativeInfinity s.Salience) && s.Flags &&& exclude = EpisodeFlags.None && s.SaidSeconds >= from && s.SaidSeconds <= until then
               yield struct (s.Salience, row) |]
    |> Array.sortWith (fun (struct (l1, r1)) (struct (l2, r2)) -> if l1 <> l2 then compare l2 l1 else compare r1 r2)
    |> Array.truncate k
    |> Array.map (fun (struct (_, r)) -> r)

[<Fact>]
let ``the top-k scan equals a brute-force reference under every filter`` () =
    let table, rng = filled 70000 7
    // Salience on most rows, many exact ties, some suppressed and superseded rows.
    let amounts = [| 1.0f; 1.0f; 2.0f; 0.5f; 3.0f |]
    for row in 0 .. table.Count - 1 do
        let lsn = (table.State row).Lsn
        if rng.Next 5 > 0 then table.Apply(Decision.Touch(lsn, amounts.[rng.Next amounts.Length]), t0.Plus(Duration.FromDays(float (rng.Next(0, 3)))))
        if rng.Next 13 = 0 then table.Apply(Decision.Suppress lsn, t0)
        if row > 0 && rng.Next 17 = 0 then table.Apply(Decision.Supersede((table.State(row - 1)).Lsn, lsn), t0)
    let saidOf row = (table.State row).SaidSeconds
    let lo = saidOf 100 |> min (saidOf 200)
    let hi = saidOf 100 |> max (saidOf 200)
    for k in [ 0; 1; 6; 64; 1000; 100000 ] do
        for exclude in [ EpisodeFlags.None; EpisodeFlags.Suppressed; EpisodeFlags.Suppressed ||| EpisodeFlags.Superseded; EpisodeFlags.Assistant ] do
            for struct (from, until) in [ struct (Int64.MinValue, Int64.MaxValue); struct (lo, hi); struct (hi, lo) ] do
                Assert.Equal<int[]>(reference table k exclude from until, table.Strongest(k, exclude, from, until))
    Assert.Throws<ArgumentOutOfRangeException>(fun () -> table.Strongest(-1, EpisodeFlags.None, 0L, 0L) |> ignore) |> ignore
    Assert.Empty(EpisodeTable(halfLife).Strongest(5, EpisodeFlags.None, Int64.MinValue, Int64.MaxValue))

[<Fact>]
let ``readers beside a writer always see consistent rows`` () =
    let table = EpisodeTable halfLife
    use stop = new Threading.CancellationTokenSource()
    let writer =
        Task.Run(fun () ->
            for i in 1 .. 60000 do
                table.Add(uint64 i, t0.Plus(Duration.FromSeconds(int64 i)), Speaker.User) |> ignore
                table.Apply(Decision.Touch(uint64 i, float32 (i % 7 + 1)), t0)
                if i > 1 && i % 3 = 0 then table.Apply(Decision.Supersede(uint64 (i - 1), uint64 i), t0)
            stop.Cancel())
    let readers =
        [| for r in 0 .. 3 ->
               Task.Run(fun () ->
                   let rng = Random r
                   while not stop.IsCancellationRequested do
                       let n = table.Count
                       if n > 0 then
                           let row = rng.Next n
                           let s = table.State row
                           if s.Lsn <> uint64 (row + 1) then failwith $"row %d{row} holds LSN %d{s.Lsn}"
                           if table.RowOf s.Lsn <> row then failwith "RowOf disagrees"
                           for found in table.Strongest(8, EpisodeFlags.Superseded, Int64.MinValue, Int64.MaxValue) do
                               if found >= table.Count then failwith "a row past the count") |]
    writer.Wait()
    Task.WaitAll readers

[<Fact>]
let ``snapshots round-trip, and damaged, foreign or forged ones are refused`` () =
    let table, rng = filled 40000 9
    for row in 0 .. table.Count - 1 do
        let lsn = (table.State row).Lsn
        if rng.Next 2 = 0 then table.Apply(Decision.Touch(lsn, 1.5f), t0)
        if row > 0 && rng.Next 9 = 0 then table.Apply(Decision.Supersede((table.State(row - 1)).Lsn, lsn), t0)
    // What turns showed: some rows flagged, a broken chain after the last record applied.
    let shownRows = [| for row in 0 .. table.Count - 1 do if rng.Next 3 = 0 then yield (table.State row).Lsn |]
    table.ApplyShown(100000UL, { Turn = 1UL; Reply = 2UL; Clock = DateTime(2026, 1, 1); Rebase = true; Added = shownRows; Removed = [||] })
    table.BreakShown()
    let bytes =
        use stream = new MemoryStream()
        (use image = table.Capture() in image.Write(stream, 123456UL, 0xABCDEFUL, 120000UL))
        stream.ToArray()
    match EpisodeTable.TryLoad(new MemoryStream(bytes), halfLife) with
    | ValueSome(struct (loaded, applied, tie, verified)) ->
        Assert.Equal(123456UL, applied)
        Assert.Equal(0xABCDEFUL, tie)
        Assert.Equal(120000UL, verified)
        Assert.Equal(100000UL, loaded.LastShown)
        Assert.True(loaded.ShownBroken)
        Assert.Equal(table.Count, loaded.Count)
        for row in 0 .. table.Count - 1 do Assert.Equal(table.State row, loaded.State row)
    | ValueNone -> failwith "a good snapshot was refused"
    let refused (name: string) (b: byte[]) (h: Duration) =
        match EpisodeTable.TryLoad(new MemoryStream(b), h) with
        | ValueSome _ -> failwith $"%s{name}: accepted"
        | ValueNone -> ()
    refused "another half-life" bytes (Duration.FromDays 7)
    refused "cut" bytes.[.. bytes.Length - 9] halfLife
    refused "empty" [||] halfLife
    refused "grown" (Array.append bytes [| 0uy |]) halfLife
    for at in [ 0; 9; 12; 17; 25; 33; 41; 49; 53; 61; 64; 70000; bytes.Length / 2; bytes.Length - 1 ] do
        let b = Array.copy bytes
        b.[at] <- b.[at] ^^^ 0x10uy
        refused $"byte %d{at}" b halfLife
    // Forged: a parent that is no episode, with both checksums made right.
    let forged =
        let t = EpisodeTable halfLife
        t.Add(1UL, t0, Speaker.User) |> ignore
        t.Add(2UL, t0, Speaker.User) |> ignore
        t.Apply(Decision.Supersede(1UL, 2UL), t0)
        use stream = new MemoryStream()
        (use image = t.Capture() in image.Write(stream, 2UL, 0UL, 0UL))
        let b = stream.ToArray()
        // The parent column starts after four columns of two rows; row 0's parent becomes 7.
        let parentAt = 64 + 4 * 16
        Buffers.Binary.BinaryPrimitives.WriteUInt64LittleEndian(Span(b, parentAt, 8), 7UL)
        let data = ReadOnlySpan(b, 64, b.Length - 64)
        Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(Span(b, 48, 4), IO.Hashing.Crc32.HashToUInt32 data)
        Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(Span(b, 60, 4), IO.Hashing.Crc32.HashToUInt32(ReadOnlySpan(b, 0, 60)))
        b
    refused "forged parent" forged halfLife
    // Forged: a last Shown record after the last record applied, with both checksums made right.
    let late =
        let b = Array.copy bytes
        Buffers.Binary.BinaryPrimitives.WriteUInt64LittleEndian(Span(b, 52, 8), 123457UL)
        Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(Span(b, 60, 4), IO.Hashing.Crc32.HashToUInt32(ReadOnlySpan(b, 0, 60)))
        b
    refused "a Shown record after the last record applied" late halfLife
    // Forged: verified past the last record applied.
    let ahead =
        let b = Array.copy bytes
        Buffers.Binary.BinaryPrimitives.WriteUInt64LittleEndian(Span(b, 16, 8), 123457UL)
        Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(Span(b, 60, 4), IO.Hashing.Crc32.HashToUInt32(ReadOnlySpan(b, 0, 60)))
        b
    refused "verified past the last record applied" ahead halfLife

/// Shown records set the rows' Shown flags: added ones are flagged, removed ones cleared, a rebase
/// clears every row first; the last record applied is kept, and a broken chain is broken until a
/// rebase. The other flags of a row never change.
/// A captured table is a copy: changes made after the capture are not in its snapshot.
[<Fact>]
let ``a capture is not changed by what the table does after it`` () =
    let table = EpisodeTable halfLife
    for i in 1 .. 5 do table.Add(uint64 i, t0, Speaker.User) |> ignore
    use image = table.Capture()
    table.Apply(Decision.Suppress 2UL, t0)
    table.Add(6UL, t0, Speaker.User) |> ignore
    let bytes =
        use stream = new MemoryStream()
        image.Write(stream, 5UL, 0UL, 5UL)
        stream.ToArray()
    match EpisodeTable.TryLoad(new MemoryStream(bytes), halfLife) with
    | ValueSome(struct (loaded, _, _, _)) ->
        Assert.Equal(5, loaded.Count)
        Assert.False((loaded.State 1).Flags.HasFlag EpisodeFlags.Suppressed)
    | ValueNone -> failwith "refused"

[<Fact>]
let ``Shown records set the Shown flags and a rebase starts them again`` () =
    let table = EpisodeTable halfLife
    for i in 1 .. 10 do table.Add(uint64 i, t0, (if i % 2 = 0 then Speaker.Assistant else Speaker.User)) |> ignore
    table.Apply(Decision.Suppress 3UL, t0)
    let shown () = [| for row in 0 .. table.Count - 1 do if (table.State row).Flags.HasFlag EpisodeFlags.Shown then yield (table.State row).Lsn |]
    let record (rebase: bool) (added: uint64[]) (removed: uint64[]) =
        { Turn = 9UL; Reply = 10UL; Clock = DateTime(2026, 1, 1); Rebase = rebase; Added = added; Removed = removed }
    Assert.Equal(0UL, table.LastShown)
    table.ApplyShown(11UL, record false [| 1UL; 2UL; 3UL; 4UL |] [||])
    Assert.Equal<uint64[]>([| 1UL; 2UL; 3UL; 4UL |], shown ())
    table.ApplyShown(12UL, record false [| 5UL; 6UL |] [| 2UL; 3UL |])
    Assert.Equal<uint64[]>([| 1UL; 4UL; 5UL; 6UL |], shown ())
    Assert.Equal(12UL, table.LastShown)
    Assert.True((table.State 2).Flags.HasFlag EpisodeFlags.Suppressed)
    Assert.True((table.State 3).Flags.HasFlag EpisodeFlags.Assistant)
    table.BreakShown()
    Assert.True(table.ShownBroken)
    Assert.Equal(12UL, table.LastShown)
    // A record that is not a rebase keeps the chain broken; a rebase starts again.
    table.ApplyShown(13UL, record false [| 7UL |] [||])
    Assert.True(table.ShownBroken)
    table.ApplyShown(14UL, record true [| 2UL; 8UL |] [||])
    Assert.False(table.ShownBroken)
    Assert.Equal<uint64[]>([| 2UL; 8UL |], shown ())
    Assert.Equal(14UL, table.LastShown)
    Assert.True((table.State 2).Flags.HasFlag EpisodeFlags.Suppressed)
    Assert.True((table.State 7).Flags.HasFlag EpisodeFlags.Assistant)
    // A record naming no episode is refused before anything changes, a rebase's clearing included.
    let before = [| for row in 0 .. table.Count - 1 -> table.State row |]
    Assert.ThrowsAny<IO.InvalidDataException>(fun () -> table.ApplyShown(15UL, record true [| 1UL; 3UL; 99UL |] [||])) |> ignore
    Assert.ThrowsAny<IO.InvalidDataException>(fun () -> table.ApplyShown(15UL, record false [| 4UL |] [| 98UL |])) |> ignore
    Assert.Equal<EpisodeState[]>(before, [| for row in 0 .. table.Count - 1 -> table.State row |])
    Assert.Equal(14UL, table.LastShown)
    table.BreakShown()
    Assert.ThrowsAny<IO.InvalidDataException>(fun () -> table.ApplyShown(16UL, record true [| 99UL |] [||])) |> ignore
    Assert.True(table.ShownBroken)

let private tempRoot () = Directory.CreateTempSubdirectory("llama3-episodes-").FullName

let private openMind (root: string) =
    match Mind.Open(root, "nina", "chat", { MindOptions.Default with Journal = { SegmentBytes = 1L <<< 16 } }) with
    | Ok m -> m
    | Error e -> failwith $"%A{e}"

let private say (m: Mind) (i: int) =
    m.Say((if i % 2 = 0 then EpisodeTests.person else EpisodeTests.model), $"episodio %d{i}", t0.Plus(Duration.FromHours(float i)).InUtc())

[<Fact>]
let ``a mind decides about its episodes, refuses what is not valid and keeps it all across reopenings`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-episodes-" (fun root ->
        let snapshotOf (m: Mind) = [| for row in 0 .. m.Table.Count - 1 -> m.Table.State row |]
        let expected =
            let m = openMind root
            let lsns = [| for i in 0 .. 9 -> say m i |]
            m.Decide(Decision.Touch(lsns.[2], 3.0f), t0) |> ignore
            m.Decide(Decision.Suppress lsns.[4], t0) |> ignore
            m.Decide(Decision.Supersede(lsns.[1], lsns.[7]), t0) |> ignore
            let before = m.LastLsn
            // Not valid: nothing is appended.
            for bad in [ Decision.Touch(999UL, 1.0f); Decision.Touch(lsns.[0], Single.NaN); Decision.Touch(lsns.[0], 0.0f); Decision.Touch(lsns.[0], -1.0f)
                         Decision.Supersede(lsns.[3], lsns.[3]); Decision.Supersede(lsns.[7], lsns.[1]); Decision.Suppress 0UL
                         // The new value is no episode.
                         Decision.Supersede(lsns.[0], 999UL)
                         // Replaced already: its current value (7) is what a new value replaces.
                         Decision.Supersede(lsns.[1], lsns.[9])
                         Decision.Touch(lsns.[0] + 10UL, 1.0f) ] do
                Assert.Throws<ArgumentException>(fun () -> m.Decide(bad, t0) |> ignore) |> ignore
            Assert.Equal(before, m.LastLsn)
            // A decision is a record but not an episode.
            m.Commit() |> ignore
            Assert.Throws<ArgumentException>(fun () -> m.Episode(before) |> ignore) |> ignore
            Assert.Equal(10, m.Table.Count)
            Assert.Equal(Ok(), m.Verify())
            let s = snapshotOf m
            close m
            s
        // Reopened from the snapshot written at closing: nothing to replay.
        let m = openMind root
        Assert.Equal(0UL, m.Replayed)
        Assert.Equal<EpisodeState[]>(expected, snapshotOf m)
        say m 10 |> ignore
        m.Commit() |> ignore
        // A crash (no close): the next opening replays the tail.
        let path = m.Path
        let snapshot = Path.Combine(path, Mind.SnapshotDirectory, "episodes.snap")
        let snapBytes = File.ReadAllBytes snapshot
        close m
        File.WriteAllBytes(snapshot, snapBytes)
        let m = openMind root
        Assert.Equal(1UL, m.Replayed)
        Assert.Equal(11, m.Table.Count)
        close m
        // No snapshot at all: everything is replayed, to the same state.
        File.Delete snapshot
        let m = openMind root
        Assert.Equal(m.LastLsn, m.Replayed)
        Assert.Equal<EpisodeState[]>(expected, (snapshotOf m).[.. 9])
        close m)

[<Fact>]
let ``a snapshot is used only over the journal it was made from`` () =
    let root = tempRoot ()
    let other = tempRoot ()
    try
        let path =
            let m = openMind root
            for i in 0 .. 19 do say m i |> ignore
            m.Decide(Decision.Touch(3UL, 1.0f), t0) |> ignore
            m.Commit() |> ignore
            let p = m.Path
            close m
            p
        let snapshot = Path.Combine(path, Mind.SnapshotDirectory, "episodes.snap")
        // Another mind with as many records but other text: the tie fails, the table is rebuilt.
        let otherPath =
            let m =
                match Mind.Open(other, "nina", "chat") with
                | Ok m -> m
                | Error e -> failwith $"%A{e}"
            for i in 0 .. 19 do m.Say(EpisodeTests.person, $"outro %d{i}", t0.InUtc()) |> ignore
            m.Decide(Decision.Touch(5UL, 1.0f), t0) |> ignore
            m.Commit() |> ignore
            let p = m.Path
            close m
            p
        File.Copy(snapshot, Path.Combine(otherPath, Mind.SnapshotDirectory, "episodes.snap"), true)
        match Mind.Open(other, "nina", "chat") with
        | Ok m ->
            Assert.Equal(m.LastLsn, m.Replayed)
            Assert.True(m.Table.Strength(m.Table.RowOf 5UL, t0) > 0.0)
            Assert.Equal(0.0, m.Table.Strength(m.Table.RowOf 3UL, t0))
            close m
        | Error e -> failwith $"%A{e}"
        // A snapshot ahead of its journal (a mind restored to fewer records under a newer snapshot).
        let ahead = File.ReadAllBytes snapshot
        Llama3.Tests.TestFiles.inTempDirectory "llama3-episodes-" (fun fewer ->
            let m =
                match Mind.Open(fewer, "nina", "chat") with
                | Ok m -> m
                | Error e -> failwith $"%A{e}"
            for i in 0 .. 4 do say m i |> ignore
            m.Commit() |> ignore
            let p = m.Path
            close m
            File.WriteAllBytes(Path.Combine(p, Mind.SnapshotDirectory, "episodes.snap"), ahead)
            match Mind.Open(fewer, "nina", "chat") with
            | Ok m ->
                Assert.Equal(5, m.Table.Count)
                Assert.Equal(5UL, m.Replayed)
                close m
            | Error e -> failwith $"%A{e}")
    finally
        Directory.Delete(root, true)
        Directory.Delete(other, true)

/// A mind of an older format (a marker an older build wrote, whatever its records) is refused at
/// opening, nothing changed; pending records are never committed by closing.
[<Fact>]
let ``older minds are refused, and closing never commits`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-episodes-" (fun root ->
        let path =
            let m = openMind root
            say m 0 |> ignore
            m.Commit() |> ignore
            let p = m.Path
            close m
            p
        let format = Path.Combine(path, MindFormat.FileName)
        let current = File.ReadAllBytes format
        for older in [ 1u; 2u; 3u ] do
            File.WriteAllBytes(format, MindFormat.encode older)
            match Mind.Open(root, "nina", "chat") with
            | Error(OlderFormat(_, v)) -> Assert.Equal(older, v)
            | other -> failwith $"format %d{older}: %A{other}"
            Assert.Equal(Ok older, MindFormat.decode (ReadOnlySpan(File.ReadAllBytes format)))
        File.WriteAllBytes(format, current)
        let m = openMind root
        Assert.Equal(MindFormat.Version, m.Format)
        // Pending when closed: neither committed nor in the snapshot.
        say m 1 |> ignore
        let pending = m.LastLsn
        close m
        let m = openMind root
        Assert.True(m.DurableLsn < pending)
        Assert.Equal(1, m.Table.Count)
        Assert.Equal(Ok(), m.Verify())
        close m)

/// A snapshot made at any point of a chain of Shown records (rebases, additions, removals) and the
/// records after it replayed give the state the whole journal gives: the
/// Shown flags, the last Shown record and whether the chain is broken.
[<Fact>]
let ``Shown state replayed over a snapshot from any point equals the whole journal's`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-episodes-" (fun root ->
        let snapshots = Collections.Generic.List<byte[]>()
        let final, path =
            let m = openMind root
            for i in 0 .. 11 do say m i |> ignore
            m.Commit() |> ignore
            let snap () =
                m.Snapshot() |> ignore
                snapshots.Add(File.ReadAllBytes(Path.Combine(m.Path, Mind.SnapshotDirectory, "episodes.snap")))
            let record (turn: uint64) (rebase: bool) (added: uint64[]) (removed: uint64[]) =
                m.RecordShown { Turn = turn; Reply = turn + 1UL; Clock = DateTime(2026, 1, 1); Rebase = rebase; Added = added; Removed = removed } |> ignore
                m.Commit() |> ignore
                snap ()
            snap ()
            record 3UL true [| 1UL; 2UL |] [||]
            record 5UL false [| 3UL; 4UL |] [| 1UL |]
            say m 12 |> ignore
            say m 13 |> ignore
            m.Commit() |> ignore
            record 7UL false [| 5UL; 6UL |] [| 2UL; 4UL |]
            record 9UL true [| 1UL; 8UL |] [||]
            record 11UL false [| 9UL; 10UL |] [| 8UL |]
            let state = [| for row in 0 .. m.Table.Count - 1 -> m.Table.State row |], m.Table.LastShown, m.Table.ShownBroken
            let p = m.Path
            close m
            state, p
        let snapPath = Path.Combine(path, Mind.SnapshotDirectory, "episodes.snap")
        for i, snapshot in Array.indexed (snapshots.ToArray()) do
            File.WriteAllBytes(snapPath, snapshot)
            let m = openMind root
            try
                if i < snapshots.Count - 1 then Assert.True(m.Replayed > 0UL, $"snapshot %d{i}")
                let state = [| for row in 0 .. m.Table.Count - 1 -> m.Table.State row |], m.Table.LastShown, m.Table.ShownBroken
                Assert.Equal(final, state)
            finally
                close m
        // Without a snapshot: the whole journal replayed gives the same.
        File.Delete snapPath
        let m = openMind root
        try
            let state = [| for row in 0 .. m.Table.Count - 1 -> m.Table.State row |], m.Table.LastShown, m.Table.ShownBroken
            Assert.Equal(final, state)
        finally
            close m)

[<Fact>]
let ``records the table cannot apply are skipped at opening and reported by verification`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-episodes-" (fun root ->
        let path =
            let m = openMind root
            for i in 0 .. 4 do say m i |> ignore
            m.Commit() |> ignore
            let p = m.Path
            close m
            File.Delete(Path.Combine(p, Mind.SnapshotDirectory, "episodes.snap"))
            p
        // Forged behind the mind's back: a decision about LSN 3 (an episode), one about LSN 2000
        // (none), and one replacing 1 by a later LSN that is not an episode.
        let forge (kind: uint32) (decision: Decision) =
            match Journal.Open(Path.Combine(path, Mind.JournalDirectory), { SegmentBytes = 1L <<< 16 }) with
            | Ok j ->
                let b = Array.zeroCreate<byte> DecisionCodec.Size
                DecisionCodec.encode (Span b) decision t0
                j.Append(kind, ReadOnlySpan b) |> ignore
                j.Commit() |> ignore
                (j :> IDisposable).Dispose()
            | Error e -> failwith $"%A{e}"
        forge MindRecord.Touch (Decision.Touch(3UL, 2.0f))
        forge MindRecord.Touch (Decision.Touch(2000UL, 2.0f))
        forge MindRecord.Supersede (Decision.Supersede(1UL, 7UL))
        let m = openMind root
        try
            Assert.Equal<uint64[]>([| 7UL; 8UL |], m.Skipped)
            Assert.True(m.Table.Strength(m.Table.RowOf 3UL, t0) > 0.0)
            match m.Verify() with
            | Error(InvalidRecord(7UL, _)) -> ()
            | other -> failwith $"%A{other}"
        finally
            close m)

/// A snapshot's bytes with both checksums made right after <paramref name="edit"/>.
let private reseal (bytes: byte[]) (edit: byte[] -> unit) =
    let b = Array.copy bytes
    edit b
    Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(Span(b, 48, 4), IO.Hashing.Crc32.HashToUInt32(ReadOnlySpan(b, 64, b.Length - 64)))
    Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(Span(b, 60, 4), IO.Hashing.Crc32.HashToUInt32(ReadOnlySpan(b, 0, 60)))
    b

[<Fact>]
let ``forged loops, rows without records and huge k are handled`` () =
    // A loop of replacements, 1 -> 2 -> 1, sealed with valid checksums: refused on loading.
    let looped =
        let t = EpisodeTable halfLife
        t.Add(1UL, t0, Speaker.User) |> ignore
        t.Add(2UL, t0, Speaker.User) |> ignore
        t.Apply(Decision.Supersede(1UL, 2UL), t0)
        use stream = new MemoryStream()
        (use image = t.Capture() in image.Write(stream, 3UL, 0UL, 0UL))
        // Row 1's parent becomes 1 (the parent column starts after four columns of two rows), and
        // its flags gain Superseded.
        reseal (stream.ToArray()) (fun b ->
            Buffers.Binary.BinaryPrimitives.WriteUInt64LittleEndian(Span(b, 64 + 4 * 16 + 8, 8), 1UL)
            Buffers.Binary.BinaryPrimitives.WriteUInt64LittleEndian(Span(b, 64 + 2 * 16 + 8, 8), uint64 EpisodeFlags.Superseded))
    Assert.True((EpisodeTable.TryLoad(new MemoryStream(looped), halfLife)).IsNone)
    // A table whose chain loops (only reachable by forging: Apply does not check loops) makes
    // Current raise, never spin.
    let table, _ = filled 3 2
    table.Apply(Decision.Supersede(1UL, 3UL), t0)
    Assert.Equal(3UL, table.Current 1UL)
    let looped, _ = filled 3 2
    looped.Apply(Decision.Supersede(1UL, 3UL), t0)
    looped.Apply(Decision.Supersede(3UL, 1UL), t0)
    Assert.Throws<InvalidDataException>(fun () -> looped.Current 1UL |> ignore) |> ignore
    // k far beyond the rows.
    table.Apply(Decision.Touch(5UL, 1.0f), t0)
    Assert.Equal<int[]>([| 2 |], table.Strongest(Int32.MaxValue, EpisodeFlags.None, Int64.MinValue, Int64.MaxValue))

[<Fact>]
let ``a snapshot of rows that names no record falls back to replaying everything`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-episodes-" (fun root ->
        let path =
            let m = openMind root
            for i in 0 .. 2 do say m i |> ignore
            m.Commit() |> ignore
            let p = m.Path
            close m
            p
        let file = Path.Combine(path, Mind.SnapshotDirectory, "episodes.snap")
        // The same rows, claiming to have applied nothing (LSN 0, no tie).
        File.WriteAllBytes(file, reseal (File.ReadAllBytes file) (fun b ->
            Buffers.Binary.BinaryPrimitives.WriteUInt64LittleEndian(Span(b, 24, 8), 0UL)
            Buffers.Binary.BinaryPrimitives.WriteUInt64LittleEndian(Span(b, 32, 8), 0UL)))
        let m = openMind root
        try
            Assert.Equal(3UL, m.Replayed)
            Assert.Equal(3, m.Table.Count)
        finally
            close m)

[<Fact>]
let ``a replacement that closes a loop is skipped at opening and reported by verification`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-episodes-" (fun root ->
        let path =
            let m = openMind root
            for i in 0 .. 3 do say m i |> ignore
            m.Decide(Decision.Supersede(1UL, 2UL), t0) |> ignore
            m.Commit() |> ignore
            let p = m.Path
            close m
            File.Delete(Path.Combine(p, Mind.SnapshotDirectory, "episodes.snap"))
            p
        // 2 -> 1 behind the mind's back: with 1 -> 2 already there, a loop.
        match Journal.Open(Path.Combine(path, Mind.JournalDirectory), { SegmentBytes = 1L <<< 16 }) with
        | Ok j ->
            let b = Array.zeroCreate<byte> DecisionCodec.Size
            DecisionCodec.encode (Span b) (Decision.Supersede(2UL, 1UL)) t0
            j.Append(MindRecord.Supersede, ReadOnlySpan b) |> ignore
            j.Commit() |> ignore
            (j :> IDisposable).Dispose()
        | Error e -> failwith $"%A{e}"
        let m = openMind root
        try
            Assert.Equal<uint64[]>([| 6UL |], m.Skipped)
            Assert.Equal(2UL, m.Table.Current 1UL)
            match m.Verify() with
            | Error(InvalidRecord(6UL, _)) -> ()
            | other -> failwith $"%A{other}"
        finally
            close m)

[<Fact>]
let ``closing a mind whose last record went bad still releases it`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-episodes-" (fun root ->
        let m = openMind root
        for i in 0 .. 2 do say m i |> ignore
        m.Commit() |> ignore
        // Damage the last record's payload on disk while the mind is open: the closing snapshot
        // cannot read the record it would tie to.
        let segment = Directory.GetFiles(Path.Combine(m.Path, Mind.JournalDirectory), "*.seg") |> Array.exactlyOne
        let b = File.ReadAllBytes segment
        b.[b.Length - 4] <- b.[b.Length - 4] ^^^ 0x01uy
        do
            use s = new FileStream(segment, FileMode.Open, FileAccess.Write, FileShare.ReadWrite)
            s.Write(b, 0, b.Length)
        let path = m.Path
        close m
        match DirectoryClaim.Acquire path with
        | Ok c -> (c :> IDisposable).Dispose()
        | Error e -> failwith $"the claim leaked: %A{e}")

[<Fact>]
let ``recall queries select what direct calls select, and allocate the same`` () =
    let table, rng = filled 50_000 17
    for row in 0 .. table.Count - 1 do
        let lsn = (table.State row).Lsn
        if rng.Next 4 > 0 then table.Apply(Decision.Touch(lsn, float32 (rng.Next(1, 4))), t0.Plus(Duration.FromDays(float (rng.Next(0, 3)))))
        if rng.Next 11 = 0 then table.Apply(Decision.Suppress lsn, t0)
        if row > 0 && rng.Next 13 = 0 then table.Apply(Decision.Supersede((table.State(row - 1)).Lsn, lsn), t0)
    let instantOf (seconds: int64) = Instant.FromUnixTimeSeconds seconds
    let saids = Array.init table.Count (fun row -> (table.State row).SaidSeconds)
    let start = Array.min saids
    let span = Array.max saids - start
    for _ in 0 .. 200 do
        let k = rng.Next(0, 40)
        let a = start + rng.NextInt64(-10L, span + 10L)
        let b = start + rng.NextInt64(-10L, span + 10L)
        let c = start + rng.NextInt64(-10L, span + 10L)
        // Clauses in another order, repeated: exclusions add up, time clauses intersect.
        let viaDsl =
            recall table {
                saidSince (instantOf a)
                excluding EpisodeFlags.Suppressed
                strongest k
                saidUntil (instantOf b)
                excluding EpisodeFlags.Superseded
                saidBetween (instantOf (min a c)) (instantOf (max b c))
            }
        let direct = table.Strongest(k, EpisodeFlags.Suppressed ||| EpisodeFlags.Superseded, max a (min a c), min b (max b c))
        Assert.Equal<int[]>(direct, viaDsl)
    Assert.Equal<int[]>(table.Strongest(0, EpisodeFlags.None, Int64.MinValue, Int64.MaxValue), recall table { excluding EpisodeFlags.None })
    // The query costs nothing beyond the call it makes.
    let measure (f: unit -> int[]) =
        f () |> ignore
        let before = GC.GetAllocatedBytesForCurrentThread()
        for _ in 1 .. 100 do f () |> ignore
        GC.GetAllocatedBytesForCurrentThread() - before
    let since = instantOf start
    Assert.Equal(
        measure (fun () -> table.Strongest(8, EpisodeFlags.Suppressed, start, Int64.MaxValue)),
        measure (fun () -> recall table { strongest 8; excluding EpisodeFlags.Suppressed; saidSince since }))

/// VerifyTail verifies each committed record once, after the last one verified: a second call
/// finds nothing (and records nothing), later records are verified by the next call, a cancelled
/// call raises and records nothing (as does a cancelled snapshot), two forged records are reported
/// once each, in order, one per call, and passed, and the LSN verified through survives closing in
/// the snapshot, also when nothing new was committed since the last one.
[<Fact>]
let ``the tail of the journal is verified once, incrementally`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-episodes-" (fun root ->
        let path =
            let m = openMind root
            try
                for i in 0 .. 9 do say m i |> ignore
                m.Commit() |> ignore
                Assert.Equal(0UL, m.VerifiedLsn)
                let eventsBefore = m.Events.Recent 1024 |> Array.filter (fun e -> e.Kind = EventKind.Verified) |> Array.length
                use cancelled = new Threading.CancellationTokenSource()
                cancelled.Cancel()
                Assert.Throws<OperationCanceledException>(fun () -> m.VerifyTail cancelled.Token |> ignore) |> ignore
                Assert.Throws<OperationCanceledException>(fun () -> m.Snapshot cancelled.Token |> ignore) |> ignore
                Assert.Equal(0UL, m.VerifiedLsn)
                Assert.Equal(eventsBefore, m.Events.Recent 1024 |> Array.filter (fun e -> e.Kind = EventKind.Verified) |> Array.length)
                Assert.Equal(Ok(), m.VerifyTail())
                Assert.Equal(m.DurableLsn, m.VerifiedLsn)
                let verified = m.Events.Recent 1024 |> Array.filter (fun e -> e.Kind = EventKind.Verified)
                Assert.Equal(eventsBefore + 1, verified.Length)
                Assert.Equal(1L, verified.[verified.Length - 1].A)
                Assert.True(verified.[verified.Length - 1].C >= 9L)
                // Nothing new: nothing verified, nothing recorded.
                Assert.Equal(Ok(), m.VerifyTail())
                Assert.Equal(verified.Length, m.Events.Recent 1024 |> Array.filter (fun e -> e.Kind = EventKind.Verified) |> Array.length)
                say m 10 |> ignore
                m.Commit() |> ignore
                Assert.Equal(Ok(), m.VerifyTail())
                let last = m.Events.Recent 1024 |> Array.findBack (fun e -> e.Kind = EventKind.Verified)
                Assert.Equal(1L, last.C)
                m.Path
            finally
                close m
        // Two decisions about no episode, forged with valid checksums: each reported once, in
        // order, then passed.
        match Llama3.Storage.Journal.Open(Path.Combine(path, Mind.JournalDirectory)) with
        | Ok j ->
            let payload = Array.zeroCreate<byte> DecisionCodec.Size
            for missing in [ 999UL; 998UL ] do
                DecisionCodec.encode (Span payload) (Decision.Suppress missing) t0
                j.Append(MindRecord.Suppress, ReadOnlySpan payload) |> ignore
            j.Commit() |> ignore
            (j :> IDisposable).Dispose()
        | Error e -> failwith $"%A{e}"
        let m = openMind root
        try
            // The snapshot written at closing says what was verified; only the forged records are new.
            Assert.Equal(m.DurableLsn - 2UL, m.VerifiedLsn)
            match m.VerifyTail() with
            | Error(InvalidRecord(lsn, _)) -> Assert.Equal(m.DurableLsn - 1UL, lsn)
            | other -> failwith $"%A{other}"
            Assert.Equal(m.DurableLsn - 1UL, m.VerifiedLsn)
            match m.VerifyTail() with
            | Error(InvalidRecord(lsn, _)) -> Assert.Equal(m.DurableLsn, lsn)
            | other -> failwith $"%A{other}"
            Assert.Equal(m.DurableLsn, m.VerifiedLsn)
            Assert.Equal(Ok(), m.VerifyTail())
        finally
            close m
        // Reopened with nothing new: the snapshot written at closing holds the verification.
        let m = openMind root
        try
            Assert.Equal(m.DurableLsn, m.VerifiedLsn)
        finally
            close m)
    // A mind closed before verifying, then reopened, verified and closed with nothing new: the
    // snapshot is written again for the verification alone.
    Llama3.Tests.TestFiles.inTempDirectory "llama3-episodes-" (fun root ->
        do
            let m = openMind root
            for i in 0 .. 4 do say m i |> ignore
            m.Commit() |> ignore
            close m
        do
            let m = openMind root
            Assert.Equal(0UL, m.VerifiedLsn)
            Assert.Equal(0UL, m.Replayed)
            Assert.Equal(Ok(), m.VerifyTail())
            close m
        let m = openMind root
        try
            Assert.Equal(m.DurableLsn, m.VerifiedLsn)
            Assert.Equal(0UL, m.Replayed)
        finally
            close m)

/// A second replacement of an episode, forged into the journal: replay leaves it out (Skipped) and
/// the episode keeps its first replacement, the full verification reports it, and so does the
/// verification of the tail.
[<Fact>]
let ``a second replacement forged into the journal is skipped and reported`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-episodes-" (fun root ->
        let path =
            let m = openMind root
            for i in 0 .. 3 do say m i |> ignore
            m.Decide(Decision.Supersede(1UL, 2UL), t0) |> ignore
            m.Commit() |> ignore
            let p = m.Path
            close m
            p
        let forged =
            match Llama3.Storage.Journal.Open(Path.Combine(path, Mind.JournalDirectory)) with
            | Ok j ->
                let b = Array.zeroCreate<byte> DecisionCodec.Size
                DecisionCodec.encode (Span b) (Decision.Supersede(1UL, 3UL)) t0
                let lsn = j.Append(MindRecord.Supersede, ReadOnlySpan b)
                j.Commit() |> ignore
                (j :> IDisposable).Dispose()
                lsn
            | Error e -> failwith $"%A{e}"
        File.Delete(Path.Combine(path, Mind.SnapshotDirectory, "episodes.snap"))
        let m = openMind root
        try
            Assert.Equal<uint64[]>([| forged |], m.Skipped)
            Assert.Equal(2UL, m.Table.Current 1UL)
            match m.Verify() with
            | Error(InvalidRecord(lsn, _)) -> Assert.Equal(forged, lsn)
            | other -> failwith $"%A{other}"
            match m.VerifyTail() with
            | Error(InvalidRecord(lsn, _)) -> Assert.Equal(forged, lsn)
            | other -> failwith $"%A{other}"
        finally
            close m)

/// Readers following replacement chains beside the writer that builds them (and the walks
/// shortening the links on every thread): every current value a reader gets is on the episode's
/// chain at or after it (by the Parent column), and once the writer is done every reader gets the
/// chain's end.
[<Fact>]
let ``readers follow replacement chains beside the writer that builds them`` () =
    let n = 40000
    let table = EpisodeTable halfLife
    for i in 1 .. n do table.Add(uint64 i, t0, Speaker.User) |> ignore
    let onChain (from: uint64) (target: uint64) =
        let mutable at = from
        let mutable found = at = target
        while not found && at <> 0UL do
            at <- (table.State(table.RowOf at)).Parent
            found <- at = target
        found
    let mutable writing = true
    let failures = Collections.Concurrent.ConcurrentBag<string>()
    let readers =
        [| for seed in 1 .. 3 ->
               Threading.Tasks.Task.Run(fun () ->
                   let rng = Random seed
                   while Threading.Volatile.Read &writing do
                       let lsn = uint64 (rng.Next(1, n + 1))
                       let current = table.Current lsn
                       if not (onChain lsn current) then failures.Add $"%d{lsn} -> %d{current}") |]
    // Two chains growing at once, one forwards and one backwards.
    for i in 1 .. n / 2 - 1 do table.Apply(Decision.Supersede(uint64 i, uint64 (i + 1)), t0)
    for i in n - 1 .. -1 .. n / 2 + 1 do table.Apply(Decision.Supersede(uint64 i, uint64 (i + 1)), t0)
    Threading.Volatile.Write(&writing, false)
    Threading.Tasks.Task.WaitAll readers
    Assert.Empty failures
    for i in 1 .. n / 2 do Assert.Equal(uint64 (n / 2), table.Current(uint64 i))
    for i in n / 2 + 1 .. n do Assert.Equal(uint64 n, table.Current(uint64 i))
