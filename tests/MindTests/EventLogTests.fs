/// A mind's event log: events round-trip through the file and the RAM ring; a torn tail is cut at
/// the last intact record whatever was torn; a damaged record in the middle is skipped by reads and
/// left out of the ring; a file that is not an event log is never written; concurrent writers
/// leave whole records.
module Llama3.Tests.EventLogTests

open System
open System.IO
open System.Threading.Tasks
open NodaTime
open Xunit
open Llama3.Mind

let private inDirectory (f: string -> unit) =
    let dir = Directory.CreateTempSubdirectory("llama3-events-").FullName
    try f dir
    finally Directory.Delete(dir, true)

let private event (i: int) =
    { Kind = (if i % 2 = 0 then EventKind.TurnBegan else EventKind.Ended)
      At = Instant.FromUtc(2026, 11, 19, 0, 0).PlusNanoseconds(int64 i * 1_000_000_007L)
      Turn = uint64 i
      Duration = Duration.FromNanoseconds(int64 i * 13L)
      A = int64 i
      B = -int64 i
      C = Int64.MaxValue - int64 i }

let private fileOf (dir: string) = Path.Combine(dir, EventLog.FileName)

[<Fact>]
let ``events round-trip through the file and the ring`` () =
    inDirectory (fun dir ->
        do
            use log = EventLog.Open(dir, 4)
            Assert.True log.Persistent
            for i in 0 .. 9 do log.Record(event i)
            Assert.Equal(10L, log.Count)
            // The ring holds the last four, oldest first.
            Assert.Equal<MindEvent[]>([| for i in 6 .. 9 -> event i |], log.Recent 100)
            Assert.Equal<MindEvent[]>([| event 8; event 9 |], log.Recent 2)
            Assert.Equal<MindEvent[]>([| for i in 0 .. 9 -> event i |], log.ReadAll())
        use log = EventLog.Open(dir, 3)
        Assert.Equal(10L, log.Count)
        Assert.Equal<MindEvent[]>([| for i in 7 .. 9 -> event i |], log.Recent 3)
        log.Record(event 10)
        Assert.Equal<MindEvent[]>([| for i in 0 .. 10 -> event i |], log.ReadAll())
        Assert.Equal(64L * 12L, FileInfo(fileOf dir).Length))

/// Instants and durations past what int64 nanoseconds hold (about 292 years each way) are
/// recorded clamped to the nearest end instead of failing the record; the ends themselves are
/// exact, and the ring holds what the file holds.
[<Fact>]
let ``instants and durations past the nanosecond range are clamped, never raised`` () =
    inDirectory (fun dir ->
        use log = EventLog.Open(dir, 8)
        let epoch = Instant.FromUnixTimeTicks 0L
        let at (ns: int64) = epoch.PlusNanoseconds ns
        let cases =
            [| { event 1 with At = Instant.FromUtc(2500, 1, 1, 0, 0) }, at Int64.MaxValue
               { event 2 with At = Instant.FromUtc(1600, 1, 1, 0, 0) }, at Int64.MinValue
               { event 3 with At = at Int64.MaxValue }, at Int64.MaxValue
               { event 4 with At = (at Int64.MaxValue).PlusNanoseconds 1L }, at Int64.MaxValue
               { event 5 with At = at Int64.MinValue }, at Int64.MinValue
               { event 6 with At = (at Int64.MinValue).PlusNanoseconds -1L }, at Int64.MinValue
               { event 7 with At = at (Int64.MaxValue - 1L) }, at (Int64.MaxValue - 1L) |]
        for e, _ in cases do log.Record e
        let long = { event 8 with Duration = Duration.FromDays 200000 }
        log.Record long
        let read = log.ReadAll()
        Assert.Equal(cases.Length + 1, read.Length)
        for k in 0 .. cases.Length - 1 do
            Assert.Equal(snd cases.[k], read.[k].At)
        Assert.Equal(Duration.FromNanoseconds Int64.MaxValue, read.[cases.Length].Duration)
        Assert.Equal<MindEvent[]>(read.[read.Length - 8 ..], log.Recent 8))

[<Fact>]
let ``a torn tail is cut at the last intact record, whatever was torn`` () =
    inDirectory (fun dir ->
        do
            use log = EventLog.Open(dir, 8)
            for i in 0 .. 5 do log.Record(event i)
        let whole = File.ReadAllBytes(fileOf dir)
        // A record cut anywhere, a garbage tail, the last records zeroed (a power cut on some
        // file systems), a flipped bit in the last record.
        let tears =
            [ for cut in [ 1; 17; 63 ] do
                  yield whole.[.. whole.Length - 1 - cut], 5
              yield Array.append whole (Array.create 40 0xABuy), 6
              yield Array.append whole.[.. whole.Length - 129] (Array.zeroCreate 128), 4
              yield (let b = Array.copy whole in b.[b.Length - 30] <- b.[b.Length - 30] ^^^ 0x20uy; b), 5 ]
        for bytes, intact in tears do
            File.WriteAllBytes(fileOf dir, bytes)
            use log = EventLog.Open(dir, 8)
            Assert.Equal(int64 intact, log.Count)
            Assert.Equal<MindEvent[]>([| for i in 0 .. intact - 1 -> event i |], log.Recent 8)
            Assert.Equal(64L * int64 (intact + 1), FileInfo(fileOf dir).Length)
            // Appends continue right after the last intact record.
            log.Record(event 99)
            Assert.Equal<MindEvent[]>(Array.append [| for i in 0 .. intact - 1 -> event i |] [| event 99 |], log.ReadAll())
        // A header torn while the log was created: begun again.
        File.WriteAllBytes(fileOf dir, whole.[.. 20])
        do
            use log = EventLog.Open(dir, 8)
            Assert.True log.Persistent
            Assert.Equal(0L, log.Count)
            log.Record(event 1)
        Assert.Equal<MindEvent[]>([| event 1 |], (EventLog.Open(dir, 8) |> fun l -> try l.ReadAll() finally (l :> IDisposable).Dispose())))

[<Fact>]
let ``a damaged record in the middle is skipped by reads and left out of the ring`` () =
    inDirectory (fun dir ->
        do
            use log = EventLog.Open(dir, 8)
            for i in 0 .. 5 do log.Record(event i)
        let bytes = File.ReadAllBytes(fileOf dir)
        // Record 2 (file offset 64 * 3).
        bytes.[64 * 3 + 40] <- bytes.[64 * 3 + 40] ^^^ 1uy
        File.WriteAllBytes(fileOf dir, bytes)
        use log = EventLog.Open(dir, 8)
        Assert.Equal(6L, log.Count)
        let expected = [| for i in [ 0; 1; 3; 4; 5 ] -> event i |]
        Assert.Equal<MindEvent[]>(expected, log.ReadAll())
        Assert.Equal<MindEvent[]>(expected, log.Recent 8))

[<Fact>]
let ``a file that is not an event log is never written`` () =
    inDirectory (fun dir ->
        let foreign = Text.Encoding.ASCII.GetBytes("not an event log, but someone's file of 64+ bytes .........")
        for bytes in [ foreign; foreign.[.. 10]; Array.append (Array.zeroCreate 64) (Array.zeroCreate 64) ] do
            File.WriteAllBytes(fileOf dir, bytes)
            do
                use log = EventLog.Open(dir, 4)
                Assert.False log.Persistent
                for i in 0 .. 5 do log.Record(event i)
                Assert.Equal<MindEvent[]>([| for i in 2 .. 5 -> event i |], log.Recent 4)
                Assert.Equal<MindEvent[]>([| for i in 2 .. 5 -> event i |], log.ReadAll())
            Assert.Equal<byte[]>(bytes, File.ReadAllBytes(fileOf dir))
        Assert.Throws<ArgumentOutOfRangeException>(fun () -> EventLog.Open(dir, 0) |> ignore) |> ignore)

[<Fact>]
let ``concurrent writers leave whole records`` () =
    inDirectory (fun dir ->
        let writers, each = 8, 2000
        do
            use log = EventLog.Open(dir, 16)
            Parallel.For(0, writers, fun w -> for i in 0 .. each - 1 do log.Record(event (w * each + i))) |> ignore
            Assert.Equal(int64 (writers * each), log.Count)
        use log = EventLog.Open(dir, 16)
        let all = log.ReadAll()
        Assert.Equal(writers * each, all.Length)
        Assert.Equal<int64[]>([| for i in 0 .. writers * each - 1 -> int64 i |], all |> Array.map _.A |> Array.sort)
        // Each writer's events stay in its own order.
        for w in 0 .. writers - 1 do
            let mine = all |> Array.filter (fun e -> e.A / int64 each = int64 w) |> Array.map _.A
            Assert.Equal<int64[]>(Array.sort mine, mine))

[<Fact>]
let ``ranges read what the whole read gives, and records are visible to other readers at once`` () =
    inDirectory (fun dir ->
        use log = EventLog.Open(dir, 4)
        for i in 0 .. 9999 do log.Record(event i)
        let all = log.ReadAll()
        Assert.Equal(10000, all.Length)
        for first, count in [ 0L, 0; 0L, 1; 4095L, 3; 4096L, 4096; 9990L, 50; 10000L, 5; 20000L, 5 ] do
            let expected = all.[int (min first 10000L) .. int (min 9999L (first + int64 count - 1L))]
            Assert.Equal<MindEvent[]>(expected, log.Read(first, count))
        Assert.Throws<ArgumentOutOfRangeException>(fun () -> log.Read(-1L, 1) |> ignore) |> ignore
        // Without a process buffer, another reader sees each record as soon as Record returns.
        log.Record(event 77)
        let bytes =
            use other = new FileStream(fileOf dir, FileMode.Open, FileAccess.Read, FileShare.ReadWrite)
            let b = Array.zeroCreate<byte> (int other.Length)
            other.ReadExactly(b, 0, b.Length)
            b
        Assert.Equal(64 * 10002, bytes.Length)
        Assert.Equal(ValueSome(event 77), EventCodec.tryDecode (ReadOnlySpan(bytes, bytes.Length - 64, 64))))

[<Fact>]
let ``a log that cannot be written stays in RAM and never fails its caller`` () =
    inDirectory (fun dir ->
        // A device that is always full (Linux): the header cannot be written.
        if File.Exists "/dev/full" then
            File.CreateSymbolicLink(fileOf dir, "/dev/full") |> ignore
            use log = EventLog.Open(dir, 4)
            Assert.False log.Persistent
            for i in 0 .. 5 do log.Record(event i)
            Assert.Equal<MindEvent[]>([| for i in 2 .. 5 -> event i |], log.ReadAll())
            File.Delete(fileOf dir)
        // Recording after the log closed: kept in RAM, nothing raised.
        let log = EventLog.Open(dir, 4)
        log.Record(event 1)
        (log :> IDisposable).Dispose()
        log.Record(event 2)
        Assert.False log.Persistent
        Assert.Equal<MindEvent[]>([| event 1; event 2 |], log.Recent 4))
