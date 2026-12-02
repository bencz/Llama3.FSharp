/// The journal: round trips (small, huge, many), crash recovery at every byte of every segment with
/// the commit file of several points of the history and with later segments left behind, refusal
/// (with nothing changed on disk) when committed data is damaged, damage that appears after opening,
/// torn commit slots, group commit, concurrent readers and writers, and disposal during commits.
module Llama3.Tests.JournalTests

open System
open System.Collections.Generic
open System.IO
open System.Security.Cryptography
open System.Threading
open System.Threading.Tasks
open System.Buffers.Binary
open Xunit
open Llama3.Storage

let private tempDir () = Directory.CreateTempSubdirectory("llama3-journal-").FullName

let private openOk (dir: string) (options: JournalOptions) =
    match Journal.Open(dir, options) with
    | Ok j -> j
    | Error e -> failwith $"open failed: %A{e}"

let private close (j: Journal) = (j :> IDisposable).Dispose()

/// Deterministic bytes of a given size, different for every seed.
let private payloadFor (seed: int) (size: int) =
    let bytes = Array.zeroCreate<byte> size
    let mutable x = uint32 seed * 2654435761u + 1u
    for i in 0 .. size - 1 do
        x <- x ^^^ (x <<< 13)
        x <- x ^^^ (x >>> 17)
        x <- x ^^^ (x <<< 5)
        bytes.[i] <- byte x
    bytes

type private Collect() =
    inherit RecordVisitor()
    member val Items = List<struct (uint64 * uint32 * byte[])>()
    override this.Visit(lsn, kind, payload) =
        this.Items.Add(struct (lsn, kind, payload.ToArray()))
        true

let private all (j: Journal) =
    let c = Collect()
    j.Scan(1UL, c)
    c.Items |> Seq.toArray

/// The bytes of every file in a directory, to prove a refused open changed nothing.
let private snapshot (dir: string) =
    Directory.GetFiles dir
    |> Array.sort
    |> Array.map (fun p -> Path.GetFileName p, Convert.ToHexString(SHA256.HashData(File.ReadAllBytes p)))

let private copyDir (source: string) (dest: string) =
    Directory.CreateDirectory dest |> ignore
    for f in Directory.GetFiles source do
        File.Copy(f, Path.Combine(dest, Path.GetFileName f), true)

let private segmentFiles (dir: string) = Directory.GetFiles(dir, "*.seg") |> Array.sort

[<Fact>]
let ``records round-trip across sizes, kinds and segments`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-journal-" (fun dir ->
        // Sizes around every alignment boundary, empty ones, and ones larger than a whole segment.
        let options = { SegmentBytes = 4096L }
        let sizes = [| yield! [ 0 .. 40 ]; 1000; 4040; 4041; 4096; 9000; 0; 17 |]
        let expected = sizes |> Array.mapi (fun i size -> struct (uint32 (i % 7), payloadFor i size))
        do
            let j = openOk dir options
            expected |> Array.iteri (fun i (struct (kind, payload)) ->
                Assert.Equal(uint64 (i + 1), j.Append(kind, ReadOnlySpan payload))
                if i % 5 = 4 then j.Commit() |> ignore)
            Assert.Equal(uint64 expected.Length, j.Commit())
            close j
        Assert.True(segmentFiles dir |> Array.length > 3, "the journal never rolled to a new segment")
        let j = openOk dir options
        try
            Assert.Equal(0L, j.Recovery.DiscardedBytes)
            let read = all j
            Assert.Equal(expected.Length, read.Length)
            read |> Array.iteri (fun i (struct (lsn, kind, payload)) ->
                let struct (k, p) = expected.[i]
                Assert.Equal(uint64 (i + 1), lsn)
                Assert.Equal(k, kind)
                Assert.Equal<byte[]>(p, payload)
                let struct (k2, p2) = j.Read lsn
                Assert.Equal(k, k2)
                Assert.Equal<byte[]>(p, p2))
            let c = Collect()
            j.Scan(10UL, c)
            Assert.Equal(expected.Length - 9, c.Items.Count)
            let mutable seen = 0
            j.Scan(1UL, { new RecordVisitor() with member _.Visit(_, _, _) = seen <- seen + 1; seen < 3 })
            Assert.Equal(3, seen)
        finally
            close j)

/// Payload of record <paramref name="lsn"/> in the scan test: large ones first, then small ones.
let private scanPayload (sizes: int[]) (lsn: uint64) =
    let i = int lsn - 1
    let size = sizes.[i]
    payloadFor i (if size > 1000 then size else size + i % 7)

[<Fact>]
let ``scans cross read blocks, records larger than a block and tens of thousands of records`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-journal-" (fun dir ->
        let options = { SegmentBytes = 8L <<< 20 }
        // Records that straddle the 1 MiB read block, two larger than it, then 70000 small ones
        // (past several chunks of a segment's offsets).
        let sizes = [| yield! Array.replicate 9 300000; 3 <<< 20; 1500000; yield! Array.replicate 70000 13 |]
        do
            let j = openOk dir options
            for lsn in 1UL .. uint64 sizes.Length do
                j.Append(1u, ReadOnlySpan(scanPayload sizes lsn)) |> ignore
            j.Commit() |> ignore
            close j
        let j = openOk dir options
        try
            let mutable n = 0
            j.Scan(1UL, { new RecordVisitor() with
                            member _.Visit(lsn, _, payload) =
                                if not (payload.SequenceEqual(ReadOnlySpan(scanPayload sizes lsn))) then failwith $"record %d{lsn} differs"
                                n <- n + 1
                                true })
            Assert.Equal(sizes.Length, n)
            for lsn in [ 1UL; 10UL; 11UL; 12UL; 70000UL; uint64 sizes.Length ] do
                let struct (_, p) = j.Read lsn
                Assert.Equal<byte[]>(scanPayload sizes lsn, p)
        finally
            close j)

[<Fact>]
let ``uncommitted records are invisible and reads past the durable end are refused`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-journal-" (fun dir ->
        let j = openOk dir JournalOptions.Default
        try
            j.Append(1u, ReadOnlySpan(payloadFor 1 10)) |> ignore
            j.Commit() |> ignore
            j.Append(1u, ReadOnlySpan(payloadFor 2 10)) |> ignore
            Assert.Equal(2UL, j.LastLsn)
            Assert.Equal(1UL, j.DurableLsn)
            Assert.Equal(1, all j |> Array.length)
            Assert.Throws<ArgumentOutOfRangeException>(fun () -> j.Read 2UL |> ignore) |> ignore
            Assert.Throws<ArgumentOutOfRangeException>(fun () -> j.Read 0UL |> ignore) |> ignore
        finally
            close j
        // Never committed: gone after reopening.
        let j = openOk dir JournalOptions.Default
        Assert.Equal(1UL, j.DurableLsn)
        close j)

[<Fact>]
let ``segment sizes outside the limits are refused`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-journal-" (fun dir ->
        for bytes in [ 0L; 87L; JournalFormat.MaxSegmentBytes + 1L; 8L <<< 30 ] do
            Assert.Throws<ArgumentOutOfRangeException>(fun () -> Journal.Open(dir, { SegmentBytes = bytes }) |> ignore) |> ignore
        close (openOk dir { SegmentBytes = 88L }))

/// A journal of many small commits over small segments, keeping the commit file as it was after
/// each commit: the state a crash during the next commit leaves it in.
let private history (dir: string) (options: JournalOptions) =
    let records = List<byte[]>()
    let commitFiles = List<struct (uint64 * byte[])>()
    let j = openOk dir options
    let rng = Random 11
    for _ in 0 .. 29 do
        for _ in 0 .. rng.Next(1, 5) do
            let p = payloadFor records.Count (rng.Next(0, 90))
            records.Add p
            j.Append(uint32 (records.Count % 3), ReadOnlySpan p) |> ignore
        let lsn = j.Commit()
        commitFiles.Add(struct (lsn, File.ReadAllBytes(Path.Combine(dir, "commit"))))
    close j
    records.ToArray(), commitFiles.ToArray()

/// The last LSN whose record lies whole when segment <paramref name="segment"/> is cut to
/// <paramref name="cut"/> bytes (records of earlier segments are whole).
let private wholeBefore (files: string[]) (records: byte[][]) (segment: int) (cut: int64) =
    let first = Convert.ToUInt64(Path.GetFileNameWithoutExtension files.[segment], 16)
    let length = FileInfo(files.[segment]).Length
    let mutable whole = first - 1UL
    if cut >= 64L then
        let mutable offset = 64L
        let mutable lsn = first
        let mutable go = true
        while go && lsn <= uint64 records.Length && offset < length do
            let size = int64 ((24 + records.[int lsn - 1].Length + 7) &&& ~~~7)
            if offset + size <= cut then
                whole <- lsn
                offset <- offset + size
                lsn <- lsn + 1UL
            else go <- false
    whole

[<Fact>]
let ``a crash at any byte of any segment keeps exactly the committed records`` () =
    let reference = tempDir ()
    let work = tempDir ()
    try
        let options = { SegmentBytes = 512L }
        let records, commits = history reference options
        let files = segmentFiles reference
        Assert.True(files.Length >= 4, "the history should span several segments")
        let rng = Random 3
        let mutable cases = 0
        // Each case: the commit file of commit k (later commits never got to write theirs), a
        // segment cut at a byte (headers included), and the segments after it either removed or,
        // some of them, left behind, as a crash during a commit or during recovery leaves them.
        for k in [ 3; 15; commits.Length - 2; commits.Length - 1 ] do
            let struct (committed, commitBytes) = commits.[k]
            for s in 0 .. files.Length - 1 do
                let length = FileInfo(files.[s]).Length
                for cut in 0L .. length do
                    Directory.Delete(work, true)
                    Directory.CreateDirectory work |> ignore
                    let kept = Array.init files.Length (fun t -> t <= s || (cut % 3L = 0L && rng.Next 3 > 0))
                    for t in 0 .. files.Length - 1 do
                        if kept.[t] then
                            File.Copy(files.[t], Path.Combine(work, Path.GetFileName files.[t]))
                            // Indexes are caches: with or without them every outcome is the same.
                            let index = Path.ChangeExtension(files.[t], ".idx")
                            if cut % 2L = 1L && File.Exists index then File.Copy(index, Path.Combine(work, Path.GetFileName index))
                    File.WriteAllBytes(Path.Combine(work, "commit"), commitBytes)
                    do
                        use stream = new FileStream(Path.Combine(work, Path.GetFileName files.[s]), FileMode.Open)
                        stream.SetLength cut
                    // Whole records: those before the cut, and, when the cut segment is intact, those
                    // of the uncut segments that follow it without a gap.
                    let mutable whole = wholeBefore files records s cut
                    let mutable t = s + 1
                    while cut = length && t < files.Length && kept.[t] do
                        whole <- (if t + 1 < files.Length then Convert.ToUInt64(Path.GetFileNameWithoutExtension files.[t + 1], 16) - 1UL else uint64 records.Length)
                        t <- t + 1
                    cases <- cases + 1
                    match Journal.Open(work, options) with
                    | Ok j ->
                        try
                            Assert.True(whole >= committed, $"k %d{k} segment %d{s} cut %d{cut}: opened although only %d{whole} records are whole and %d{committed} are committed")
                            Assert.Equal(committed, j.DurableLsn)
                            let read = all j
                            Assert.Equal(int committed, read.Length)
                            read |> Array.iteri (fun i (struct (_, _, p)) -> Assert.Equal<byte[]>(records.[i], p))
                            // The journal goes on from there.
                            j.Append(9u, ReadOnlySpan(payloadFor 999 13)) |> ignore
                            Assert.Equal(committed + 1UL, j.Commit())
                        finally
                            close j
                        // It opens again, with the new record, and no segment past it is left.
                        let again = openOk work options
                        Assert.Equal(committed + 1UL, again.DurableLsn)
                        Assert.Equal(0, again.Recovery.DiscardedSegments)
                        close again
                    | Error(Corrupt _) ->
                        Assert.True(whole < committed, $"k %d{k} segment %d{s} cut %d{cut}: refused although every committed record (%d{committed}) is whole")
                    | Error e -> failwith $"%A{e}"
        Assert.True(cases > 2000, $"only %d{cases} crash cases")
    finally
        Directory.Delete(reference, true)
        Directory.Delete(work, true)

[<Fact>]
let ``damaged committed data is refused and nothing on disk is changed`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-journal-" (fun reference ->
        let options = { SegmentBytes = 512L }
        history reference options |> ignore
        let files = segmentFiles reference
        let damage (name: string) (mutate: string -> unit) =
            let work = tempDir ()
            try
                copyDir reference work
                mutate work
                let before = snapshot work
                match Journal.Open(work, options) with
                | Ok j ->
                    close j
                    failwith $"%s{name}: opened a journal with damaged committed data"
                | Error(Corrupt _) -> ()
                | Error e -> failwith $"%s{name}: %A{e}"
                Assert.Equal<(string * string)[]>(before, snapshot work)
            finally
                Directory.Delete(work, true)
        let flip (file: string) (offset: int64) (work: string) =
            let path = Path.Combine(work, Path.GetFileName file)
            let bytes = File.ReadAllBytes path
            let at = if offset < 0L then int64 bytes.Length + offset else offset
            bytes.[int at] <- bytes.[int at] ^^^ 0x40uy
            File.WriteAllBytes(path, bytes)
        // Without its index a sealed segment is walked at opening, and its damage found there.
        damage "sealed record without index" (fun w ->
            flip files.[1] 100L w
            File.Delete(Path.Combine(w, Path.GetFileName(Path.ChangeExtension(files.[1], ".idx")))))
        damage "sealed record past its index" (fun w ->
            use s = new FileStream(Path.Combine(w, Path.GetFileName files.[1]), FileMode.Open)
            s.SetLength(s.Length - 8L))
        damage "sealed header" (flip files.[1] 20L)
        damage "last segment record" (flip files.[files.Length - 1] 80L)
        damage "last committed byte" (flip files.[files.Length - 1] -30L)
        damage "missing middle segment" (fun w -> File.Delete(Path.Combine(w, Path.GetFileName files.[2])))
        damage "missing last segment" (fun w -> File.Delete(Path.Combine(w, Path.GetFileName files.[files.Length - 1])))
        damage "missing commit file" (fun w -> File.Delete(Path.Combine(w, "commit")))
        // The commit file vouches for records no segment holds any more.
        damage "every segment missing" (fun w ->
            for f in Directory.GetFiles w do
                if Path.GetFileName f <> "commit" then File.Delete f)
        damage "both commit slots" (fun w ->
            let path = Path.Combine(w, "commit")
            let bytes = File.ReadAllBytes path
            bytes.[3] <- bytes.[3] ^^^ 1uy
            bytes.[4096 + 3] <- bytes.[4096 + 3] ^^^ 1uy
            File.WriteAllBytes(path, bytes))
        damage "cut committed segment" (fun w ->
            use s = new FileStream(Path.Combine(w, Path.GetFileName files.[1]), FileMode.Open)
            s.SetLength(s.Length - 9L)))

[<Fact>]
let ``damage that appears on disk after opening is reported by reads, never returned`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-journal-" (fun dir ->
        let j = openOk dir { SegmentBytes = 1L <<< 20 }
        try
            for i in 0 .. 99 do j.Append(1u, ReadOnlySpan(payloadFor i 50)) |> ignore
            j.Commit() |> ignore
            // Rot one payload byte of record 40 behind the journal's back.
            let segment = segmentFiles dir |> Array.exactlyOne
            let bytes = File.ReadAllBytes segment
            let offset = 64 + 39 * JournalFormat.paddedSize 50 + 30
            bytes.[offset] <- bytes.[offset] ^^^ 0x10uy
            do
                use s = new FileStream(segment, FileMode.Open, FileAccess.Write, FileShare.ReadWrite)
                s.Write(bytes, 0, bytes.Length)
            Assert.Throws<InvalidDataException>(fun () -> j.Read 40UL |> ignore) |> ignore
            Assert.Throws<InvalidDataException>(fun () -> all j |> ignore) |> ignore
            let struct (_, p) = j.Read 41UL
            Assert.Equal<byte[]>(payloadFor 40 50, p)
        finally
            close j)

[<Fact>]
let ``a torn newest commit slot falls back to the older one`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-journal-" (fun dir ->
        let options = { SegmentBytes = 512L }
        let records, commits = history dir options
        let path = Path.Combine(dir, "commit")
        let bytes = File.ReadAllBytes path
        let gen (i: int) = BitConverter.ToUInt64(bytes, i * 4096 + 8)
        let newest = if gen 1 > gen 0 then 1 else 0
        bytes.[newest * 4096 + 16] <- bytes.[newest * 4096 + 16] ^^^ 0xFFuy
        File.WriteAllBytes(path, bytes)
        let j = openOk dir options
        try
            // The older slot is the commit before the last one: the last commit never completed.
            let struct (previous, _) = commits.[commits.Length - 2]
            Assert.Equal(previous, j.DurableLsn)
            Assert.True(previous < uint64 records.Length)
            Assert.Equal(int previous, all j |> Array.length)
        finally
            close j)

[<Fact>]
let ``garbage and zeros after the last commit are discarded`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-journal-" (fun dir ->
        let options = { SegmentBytes = 1L <<< 20 }
        let records, _ = history dir options
        let last = segmentFiles dir |> Array.last
        for tail in [ Array.zeroCreate<byte> 4096; RandomNumberGenerator.GetBytes 333 ] do
            do
                use s = new FileStream(last, FileMode.Append)
                s.Write(tail, 0, tail.Length)
            let j = openOk dir options
            Assert.Equal(uint64 records.Length, j.DurableLsn)
            Assert.Equal(int64 tail.Length, j.Recovery.DiscardedBytes)
            close j)

[<Fact>]
let ``concurrent writers share flushes and every record survives in order`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-journal-" (fun dir ->
        let options = { SegmentBytes = 1L <<< 16 }
        let threads = 8
        let perThread = 1500
        let flushes, commits =
            let j = openOk dir options
            let tasks =
                [| for t in 0 .. threads - 1 ->
                       Task.Run(fun () ->
                           for i in 0 .. perThread - 1 do
                               let payload = Array.zeroCreate<byte> (8 + (i % 50))
                               BitConverter.TryWriteBytes(Span(payload, 0, 4), t) |> ignore
                               BitConverter.TryWriteBytes(Span(payload, 4, 4), i) |> ignore
                               j.Append(uint32 t, ReadOnlySpan payload) |> ignore
                               if i % 3 = 0 then j.Commit() |> ignore
                           j.Commit() |> ignore) |]
            Llama3.Tests.TestWaits.forTasks "the tasks" tasks
            let result = j.Flushes, j.Commits
            close j
            result
        Assert.True(flushes < commits, $"group commit never shared a flush (%d{flushes} flushes for %d{commits} commits)")
        let j = openOk dir options
        try
            let read = all j
            Assert.Equal(threads * perThread, read.Length)
            let next = Array.zeroCreate<int> threads
            for struct (_, kind, payload) in read do
                let t = BitConverter.ToInt32(payload, 0)
                let i = BitConverter.ToInt32(payload, 4)
                Assert.Equal(uint32 t, kind)
                Assert.Equal(next.[t], i)
                Assert.Equal(8 + (i % 50), payload.Length)
                next.[t] <- i + 1
        finally
            close j)

[<Fact>]
let ``readers running beside writers always see whole committed records`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-journal-" (fun dir ->
        let j = openOk dir { SegmentBytes = 1L <<< 14 }
        try
            let payloadOf (lsn: uint64) = payloadFor (int lsn) (int (lsn % 97UL))
            use stop = new CancellationTokenSource()
            let writer =
                Task.Run(fun () ->
                    for lsn in 1UL .. 20000UL do
                        j.Append(2u, ReadOnlySpan(payloadOf lsn)) |> ignore
                        if lsn % 7UL = 0UL then j.Commit() |> ignore
                    j.Commit() |> ignore
                    stop.Cancel())
            let readers =
                [| for r in 0 .. 3 ->
                       Task.Run(fun () ->
                           let rng = Random r
                           let mutable checks = 0
                           while not stop.IsCancellationRequested || checks < 50 do
                               let durable = j.DurableLsn
                               if durable > 0UL then
                                   let lsn = uint64 (rng.NextInt64(1L, int64 durable + 1L))
                                   let struct (_, p) = j.Read lsn
                                   if not (p.AsSpan().SequenceEqual(ReadOnlySpan(payloadOf lsn))) then failwith $"record %d{lsn} read wrong"
                                   let from = uint64 (rng.NextInt64(1L, int64 durable + 1L))
                                   let mutable expect = from
                                   j.Scan(from, { new RecordVisitor() with
                                                    member _.Visit(lsn, _, payload) =
                                                        if lsn <> expect || not (payload.SequenceEqual(ReadOnlySpan(payloadOf lsn))) then failwith $"scan saw a wrong record %d{lsn}"
                                                        expect <- expect + 1UL
                                                        expect - from < 500UL })
                                   checks <- checks + 1
                           checks) |]
            Llama3.Tests.TestWaits.forTask "the writer" writer
            let all = Task.WhenAll readers
            Llama3.Tests.TestWaits.forTask "the readers" all
            for n in all.Result do
                Assert.True(n >= 50)
        finally
            close j)

[<Fact>]
let ``disposing during commits leaves a journal that reopens consistent`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-journal-" (fun dir ->
        let j = openOk dir { SegmentBytes = 1L <<< 12 }
        let best = ref 0UL
        let tasks =
            [| for t in 0 .. 5 ->
                   Task.Run(fun () ->
                       try
                           for i in 0 .. 10000 do
                               j.Append(uint32 t, ReadOnlySpan(payloadFor (t * 100000 + i) 20)) |> ignore
                               let d = j.Commit()
                               let mutable seen = Volatile.Read &best.contents
                               while d > seen && Interlocked.CompareExchange(&best.contents, d, seen) <> seen do
                                   seen <- Volatile.Read &best.contents
                       with :? ObjectDisposedException -> ()) |]
        Thread.Sleep 50
        close j
        Llama3.Tests.TestWaits.forTasks "the tasks" tasks
        let again = openOk dir { SegmentBytes = 1L <<< 12 }
        try
            Assert.True(again.DurableLsn >= best.Value, $"a returned commit (%d{best.Value}) was lost (%d{again.DurableLsn})")
            Assert.Equal(int again.DurableLsn, all again |> Array.length)
        finally
            close again)

[<Fact>]
let ``sessions with crashes between them keep exactly what was committed`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-journal-" (fun dir ->
        let options = { SegmentBytes = 700L }
        let rng = Random 5
        let truth = List<byte[]>()
        for session in 0 .. 14 do
            let j = openOk dir options
            Assert.Equal(uint64 truth.Count, j.DurableLsn)
            let read = all j
            Assert.Equal(truth.Count, read.Length)
            read |> Array.iteri (fun i (struct (_, _, p)) -> Assert.Equal<byte[]>(truth.[i], p))
            for _ in 0 .. rng.Next(1, 30) do
                let p = payloadFor (truth.Count + 7 * session) (rng.Next(0, 200))
                j.Append(5u, ReadOnlySpan p) |> ignore
                truth.Add p
                if rng.Next 4 = 0 then j.Commit() |> ignore
            j.Commit() |> ignore
            if session % 3 = 1 then
                // A crash between writing a commit's records and its commit slot: the records reach
                // the segments, the commit file stays as before, and the records must vanish.
                let before = File.ReadAllBytes(Path.Combine(dir, "commit"))
                for e in 0 .. rng.Next(1, 12) - 1 do
                    j.Append(5u, ReadOnlySpan(payloadFor (-1 - e) (rng.Next(0, 300)))) |> ignore
                j.Commit() |> ignore
                close j
                File.WriteAllBytes(Path.Combine(dir, "commit"), before)
            else close j
        let j = openOk dir options
        Assert.Equal(uint64 truth.Count, j.DurableLsn)
        close j)

[<Fact>]
let ``record format detects every single-bit change and every cut`` () =
    for size in [ 0; 1; 7; 8; 9; 63; 200 ] do
        let payload = payloadFor size size
        let padded = JournalFormat.paddedSize size
        let buffer = Array.zeroCreate<byte> padded
        JournalFormat.writeRecord (Span buffer) 42UL 3u (ReadOnlySpan payload) |> ignore
        match JournalFormat.probeRecord (ReadOnlySpan buffer) 42UL with
        | JournalFormat.Intact(kind, length, p) ->
            Assert.Equal(3u, kind)
            Assert.Equal(size, length)
            Assert.Equal(padded, p)
        | other -> failwith $"%A{other}"
        Assert.Equal(JournalFormat.Damaged, JournalFormat.probeRecord (ReadOnlySpan buffer) 43UL)
        for bit in 0 .. (24 + size) * 8 - 1 do
            let copy = Array.copy buffer
            copy.[bit / 8] <- copy.[bit / 8] ^^^ (1uy <<< (bit % 8))
            match JournalFormat.probeRecord (ReadOnlySpan copy) 42UL with
            | JournalFormat.Intact _ -> failwith $"bit %d{bit} of a %d{size}-byte record went unnoticed"
            | _ -> ()
        for cut in 0 .. 24 + size - 1 do
            match JournalFormat.probeRecord (ReadOnlySpan(buffer, 0, cut)) 42UL with
            | JournalFormat.Intact _ -> failwith $"a record cut at %d{cut} was taken as whole"
            | _ -> ()

[<Fact>]
let ``a record forged with a valid checksum but a wrong length is refused by reads`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-journal-" (fun dir ->
        let j = openOk dir { SegmentBytes = 1L <<< 20 }
        try
            for i in 0 .. 19 do j.Append(1u, ReadOnlySpan(payloadFor i 40)) |> ignore
            j.Commit() |> ignore
            let segment = segmentFiles dir |> Array.exactlyOne
            let stride = JournalFormat.paddedSize 40
            let forge (index: int) (payloadLength: int) =
                // A well-formed record (correct checksum and LSN) whose length swallows what follows.
                let bytes = File.ReadAllBytes segment
                let at = 64 + index * stride
                let payload = Array.zeroCreate<byte> payloadLength
                Array.blit bytes (at + 24) payload 0 (min payloadLength (bytes.Length - at - 24))
                let record = Array.zeroCreate<byte> (JournalFormat.paddedSize payloadLength)
                JournalFormat.writeRecord (Span record) (uint64 index + 1UL) 1u (ReadOnlySpan payload) |> ignore
                let length = min record.Length (bytes.Length - at)
                use s = new FileStream(segment, FileMode.Open, FileAccess.Write, FileShare.ReadWrite)
                s.Position <- int64 at
                s.Write(record, 0, length)
            // Record 5 now claims part of record 6; the last record claims bytes past the end.
            forge 4 (40 + 8)
            Assert.Throws<InvalidDataException>(fun () -> j.Read 5UL |> ignore) |> ignore
            Assert.Throws<InvalidDataException>(fun () -> all j |> ignore) |> ignore
            forge 19 (40 + 64)
            Assert.Throws<InvalidDataException>(fun () -> j.Read 20UL |> ignore) |> ignore
        finally
            close j)

[<Fact>]
let ``a forged shorter last record of a closed segment is refused by reads`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-journal-" (fun dir ->
        let j = openOk dir { SegmentBytes = 512L }
        try
            for i in 0 .. 29 do j.Append(1u, ReadOnlySpan(payloadFor i 40)) |> ignore
            j.Commit() |> ignore
            let first = segmentFiles dir |> Array.head
            let stride = JournalFormat.paddedSize 40
            let records = int ((FileInfo(first).Length - 64L) / int64 stride)
            Assert.True(records < 30, "the first segment should be closed")
            // Its last record rewritten well-formed (valid checksum and LSN) but 16 bytes shorter.
            let at = 64 + (records - 1) * stride
            let record = Array.zeroCreate<byte> (JournalFormat.paddedSize 24)
            JournalFormat.writeRecord (Span record) (uint64 records) 1u (ReadOnlySpan(payloadFor (records - 1) 24)) |> ignore
            do
                use s = new FileStream(first, FileMode.Open, FileAccess.Write, FileShare.ReadWrite)
                s.Position <- int64 at
                s.Write(record, 0, record.Length)
            Assert.Throws<InvalidDataException>(fun () -> j.Read(uint64 records) |> ignore) |> ignore
            Assert.Throws<InvalidDataException>(fun () -> all j |> ignore) |> ignore
            let struct (_, p) = j.Read(uint64 records + 1UL)
            Assert.Equal<byte[]>(payloadFor records 40, p)
        finally
            close j)

[<Fact>]
let ``records larger than the recovery block reopen, and a cut one is corruption`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-journal-" (fun dir ->
        let options = { SegmentBytes = 16L <<< 20 }
        let sizes = [| 100; 6 <<< 20; 5 <<< 20; 9 <<< 20; 77 |]
        do
            let j = openOk dir options
            sizes |> Array.iteri (fun i size -> j.Append(1u, ReadOnlySpan(payloadFor i size)) |> ignore)
            j.Commit() |> ignore
            close j
        do
            let j = openOk dir options
            try
                Assert.Equal(uint64 sizes.Length, j.DurableLsn)
                all j |> Array.iteri (fun i (struct (_, _, p)) -> Assert.Equal<byte[]>(payloadFor i sizes.[i], p))
            finally
                close j
        // Cut inside the 9 MiB record: a committed record is no longer whole.
        let last = segmentFiles dir |> Array.last
        do
            use s = new FileStream(last, FileMode.Open)
            s.SetLength(s.Length - 3000000L)
        match Journal.Open(dir, options) with
        | Error(Corrupt _) -> ()
        | other -> failwith $"a cut committed record was not refused: %A{other}")

[<Fact>]
let ``a journal whose every segment is past the commit starts over cleanly`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-journal-" (fun dir ->
        let options = { SegmentBytes = 300L }
        let empty = Path.Combine(dir, "empty-commit")
        do
            let j = openOk dir options
            // The commit file as it is before any commit.
            File.Copy(Path.Combine(dir, "commit"), empty)
            for i in 0 .. 30 do j.Append(1u, ReadOnlySpan(payloadFor i 40)) |> ignore
            j.Commit() |> ignore
            close j
        Assert.True(segmentFiles dir |> Array.length > 2)
        // A crash before the first commit's slot: nothing is committed.
        File.Copy(empty, Path.Combine(dir, "commit"), true)
        File.Delete empty
        let j = openOk dir options
        try
            Assert.Equal(0UL, j.DurableLsn)
            Assert.True(j.Recovery.DiscardedSegments > 2)
            Assert.Empty(all j)
            Assert.Equal(1UL, j.Append(1u, ReadOnlySpan(payloadFor 7 9)))
            Assert.Equal(1UL, j.Commit())
        finally
            close j
        let again = openOk dir options
        Assert.Equal(1UL, again.DurableLsn)
        Assert.Single(segmentFiles dir) |> ignore
        close again)

[<Fact>]
let ``a damaged committed length is corruption, found without allocating for it`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-journal-" (fun dir ->
        let options = { SegmentBytes = 16L <<< 20 }
        do
            let j = openOk dir options
            j.Append(1u, ReadOnlySpan(payloadFor 1 100)) |> ignore
            j.Append(1u, ReadOnlySpan(payloadFor 2 (5 <<< 20))) |> ignore
            j.Commit() |> ignore
            close j
        // Record 1 now states 900 MB: more than the file holds after it, less than the record limit.
        let segment = segmentFiles dir |> Array.exactlyOne
        do
            use s = new FileStream(segment, FileMode.Open, FileAccess.Write)
            s.Position <- 64L + 4L
            s.Write(BitConverter.GetBytes(900_000_000u), 0, 4)
        let before = GC.GetAllocatedBytesForCurrentThread()
        match Journal.Open(dir, options) with
        | Error(Corrupt _) -> ()
        | other -> failwith $"a damaged length was not refused: %A{other}"
        let allocated = GC.GetAllocatedBytesForCurrentThread() - before
        Assert.True(allocated < (64L <<< 20), $"opening allocated %d{allocated} bytes for a damaged length"))

[<Fact>]
let ``damage in an indexed sealed segment is found by verification and reads, never returned`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-journal-" (fun dir ->
        let options = { SegmentBytes = 512L }
        let records, _ = history dir options
        let files = segmentFiles dir
        Assert.True(File.Exists(Path.ChangeExtension(files.[1], ".idx")), "a sealed segment has no index")
        // A payload byte of the first record of the second segment.
        let firstLsn = Convert.ToUInt64(Path.GetFileNameWithoutExtension files.[1], 16)
        let bytes = File.ReadAllBytes files.[1]
        bytes.[64 + 24] <- bytes.[64 + 24] ^^^ 0x20uy
        File.WriteAllBytes(files.[1], bytes)
        let j = openOk dir options
        try
            Assert.Equal(uint64 records.Length, j.DurableLsn)
            match j.Verify() with
            | Error(Corrupt(file, offset, _)) ->
                Assert.Equal(files.[1], file)
                Assert.Equal(64L, offset)
            | other -> failwith $"verification missed the damage: %A{other}"
            Assert.Throws<InvalidDataException>(fun () -> j.Read firstLsn |> ignore) |> ignore
            let struct (_, p) = j.Read(firstLsn + 1UL)
            Assert.Equal<byte[]>(records.[int firstLsn], p)
            let struct (_, p0) = j.Read 1UL
            Assert.Equal<byte[]>(records.[0], p0)
        finally
            close j)

[<Fact>]
let ``opening reads only indexes and the last segment, and bad indexes are rebuilt`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-journal-" (fun dir ->
        let options = { SegmentBytes = 64L <<< 10 }
        let count = 60000
        let payloadOf (lsn: uint64) = payloadFor (int lsn) (int (lsn % 61UL))
        do
            let j = openOk dir options
            for lsn in 1UL .. uint64 count do
                j.Append(3u, ReadOnlySpan(payloadOf lsn)) |> ignore
                if lsn % 1000UL = 0UL then j.Commit() |> ignore
            j.Commit() |> ignore
            close j
        let files = segmentFiles dir
        Assert.True(files.Length > 40, $"%d{files.Length} segments")
        let check (expectIndexed: int) (maxWalked: int64) =
            let j = openOk dir options
            try
                Assert.Equal(uint64 count, j.DurableLsn)
                Assert.Equal(files.Length, j.Recovery.Segments)
                Assert.Equal(expectIndexed, j.Recovery.IndexedSegments)
                Assert.True(j.Recovery.WalkedBytes <= maxWalked, $"walked %d{j.Recovery.WalkedBytes} bytes")
                // Random reads in every segment, then everything in order.
                let rng = Random 4
                for _ in 1 .. 3000 do
                    let lsn = uint64 (rng.Next(1, count + 1))
                    let struct (_, p) = j.Read lsn
                    Assert.Equal<byte[]>(payloadOf lsn, p)
                let mutable n = 0UL
                j.Scan(1UL, { new RecordVisitor() with
                                member _.Visit(lsn, _, p) =
                                    n <- n + 1UL
                                    if lsn <> n || not (p.SequenceEqual(ReadOnlySpan(payloadOf lsn))) then failwith $"record %d{lsn}"
                                    true })
                Assert.Equal(uint64 count, n)
                Assert.Equal(Ok(), j.Verify())
            finally
                close j
        // Every sealed segment through its index; only the last one is read.
        check (files.Length - 1) options.SegmentBytes
        // Indexes deleted, damaged in the header, damaged in the offsets, forged with valid
        // checksums but offsets that do not match the records, and left from another length.
        let indexOf (i: int) = Path.ChangeExtension(files.[i], ".idx")
        File.Delete(indexOf 0)
        do
            let b = File.ReadAllBytes(indexOf 3)
            b.[24] <- b.[24] ^^^ 1uy
            File.WriteAllBytes(indexOf 3, b)
        do
            let b = File.ReadAllBytes(indexOf 5)
            b.[b.Length - 3] <- b.[b.Length - 3] ^^^ 1uy
            File.WriteAllBytes(indexOf 5, b)
        let forged7 =
            let b = File.ReadAllBytes(indexOf 7)
            let body = b.AsSpan(JournalFormat.IndexHeaderSize)
            // Shift the second offset by 8 and fix both checksums: a well-formed lie.
            BinaryPrimitives.WriteUInt32LittleEndian(body.Slice 4, BinaryPrimitives.ReadUInt32LittleEndian(body.Slice 4) + 8u)
            let bodyCrc = System.IO.Hashing.Crc32.HashToUInt32(ReadOnlySpan(b, JournalFormat.IndexHeaderSize, b.Length - JournalFormat.IndexHeaderSize))
            let struct (first, n, covered, _, lastOffset, lastHead) = (JournalFormat.tryReadIndexHeader (ReadOnlySpan b)).Value
            JournalFormat.writeIndexHeader (Span b) first n covered bodyCrc lastOffset lastHead
            File.WriteAllBytes(indexOf 7, b)
            b
        // Forged with valid checksums, offsets that are no valid chain (the first one past the
        // header): refused when loaded, and the segment walked instead.
        do
            let b = File.ReadAllBytes(indexOf 11)
            let body = b.AsSpan(JournalFormat.IndexHeaderSize)
            BinaryPrimitives.WriteUInt32LittleEndian(body, 72u)
            let bodyCrc = System.IO.Hashing.Crc32.HashToUInt32(ReadOnlySpan(b, JournalFormat.IndexHeaderSize, b.Length - JournalFormat.IndexHeaderSize))
            let struct (first, n, covered, _, lastOffset, lastHead) = (JournalFormat.tryReadIndexHeader (ReadOnlySpan b)).Value
            JournalFormat.writeIndexHeader (Span b) first n covered bodyCrc lastOffset lastHead
            File.WriteAllBytes(indexOf 11, b)
        do
            let b = File.ReadAllBytes(indexOf 9)
            let struct (first, n, covered, bodyCrc, lastOffset, lastHead) = (JournalFormat.tryReadIndexHeader (ReadOnlySpan b)).Value
            JournalFormat.writeIndexHeader (Span b) first n (covered + 8L) bodyCrc lastOffset lastHead
            File.WriteAllBytes(indexOf 9, b)
        // Forged with valid checksums for one record less (its last offset and head still the
        // segment's): its count does not chain to the next segment, so the segment is walked.
        do
            let b = File.ReadAllBytes(indexOf 13)
            let struct (first, n, covered, _, lastOffset, lastHead) = (JournalFormat.tryReadIndexHeader (ReadOnlySpan b)).Value
            let cut = b.[.. b.Length - 5]
            let bodyCrc = System.IO.Hashing.Crc32.HashToUInt32(ReadOnlySpan(cut, JournalFormat.IndexHeaderSize, cut.Length - JournalFormat.IndexHeaderSize))
            JournalFormat.writeIndexHeader (Span cut) first (n - 1UL) covered bodyCrc lastOffset lastHead
            File.WriteAllBytes(indexOf 13, cut)
        // Deleted, header-damaged, other-length and unchained indexes are walked at opening (4
        // segments) and rewritten; the body-damaged one is rebuilt when first read; the one whose
        // chain is no valid chain is refused when loaded; the well-formed lie passes its checks, so
        // the first read through it finds damage, walks the segment, finds other offsets and heals:
        // every record still reads right.
        do
            let j = openOk dir options
            try
                Assert.Equal(files.Length - 5, j.Recovery.IndexedSegments)
                Assert.True(j.Recovery.WalkedBytes <= 5L * options.SegmentBytes)
                let firstOf7 = Convert.ToUInt64(Path.GetFileNameWithoutExtension files.[7], 16)
                for lsn in [ firstOf7 + 1UL; firstOf7 ] do
                    let struct (_, p) = j.Read lsn
                    Assert.Equal<byte[]>(payloadOf lsn, p)
                let firstOf11 = Convert.ToUInt64(Path.GetFileNameWithoutExtension files.[11], 16)
                let struct (_, p11) = j.Read firstOf11
                Assert.Equal<byte[]>(payloadOf firstOf11, p11)
            finally
                close j
        // Everything was rebuilt: back to reading indexes only, and right.
        check (files.Length - 1) options.SegmentBytes
        // A scan that meets the lie heals the same way.
        do
            File.WriteAllBytes(indexOf 7, forged7)
            let j = openOk dir options
            try
                let mutable n = 0UL
                j.Scan(1UL, { new RecordVisitor() with
                                member _.Visit(lsn, _, p) =
                                    n <- n + 1UL
                                    if lsn <> n || not (p.SequenceEqual(ReadOnlySpan(payloadOf lsn))) then failwith $"record %d{lsn}"
                                    true })
                Assert.Equal(uint64 count, n)
            finally
                close j
        check (files.Length - 1) options.SegmentBytes)

/// A segment that is the last one again at opening (the segments after it, and its own last
/// records, hold only records of commits that never returned) is cut and loses its index: it is
/// active again, and what is appended to it later reads back after another opening.
[<Fact>]
let ``a segment active again after recovery keeps no index`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-journal-" (fun dir ->
        let options = { SegmentBytes = 512L }
        do
            let j = openOk dir options
            for i in 1 .. 40 do j.Append(1u, ReadOnlySpan(payloadFor i 40)) |> ignore
            j.Commit() |> ignore
            close j
        let files = segmentFiles dir
        Assert.True(files.Length >= 3, $"%d{files.Length} segments")
        let index0 = Path.ChangeExtension(files.[0], ".idx")
        Assert.True(File.Exists index0)
        // A newer commit generation vouching only for the first segment's records but its last two.
        let committed = Convert.ToUInt64(Path.GetFileNameWithoutExtension files.[1], 16) - 3UL
        let later = files.[1 ..] |> Array.sumBy (fun f -> FileInfo(f).Length)
        do
            let commit = Path.Combine(dir, JournalFormat.CommitFileName)
            let b = File.ReadAllBytes commit
            JournalFormat.writeCommitSlot (Span(b, 0, JournalFormat.CommitSlotSize)) 1000UL committed
            JournalFormat.writeCommitSlot (Span(b, JournalFormat.CommitSlotStride, JournalFormat.CommitSlotSize)) 1001UL committed
            File.WriteAllBytes(commit, b)
        do
            let j = openOk dir options
            Assert.Equal(committed, j.DurableLsn)
            Assert.Equal(1, j.Recovery.Segments)
            Assert.Equal(files.Length - 1, j.Recovery.DiscardedSegments)
            // Two records of 24 + 40 bytes cut from the first segment, and every later segment.
            Assert.Equal(2L * 64L + later, j.Recovery.DiscardedBytes)
            Assert.False(File.Exists index0, "the active segment kept its index")
            for i in int committed + 1 .. 60 do j.Append(2u, ReadOnlySpan(payloadFor (1000 + i) 40)) |> ignore
            j.Commit() |> ignore
            close j
        let j = openOk dir options
        try
            Assert.Equal(60UL, j.DurableLsn)
            for lsn in 1UL .. 60UL do
                let struct (kind, p) = j.Read lsn
                let expected = if lsn <= committed then payloadFor (int lsn) 40 else payloadFor (1000 + int lsn) 40
                Assert.Equal((if lsn <= committed then 1u else 2u), kind)
                Assert.Equal<byte[]>(expected, p)
            Assert.Equal(Ok(), j.Verify())
        finally
            close j)

[<Fact>]
let ``an index left from an earlier content of the same length is not trusted`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-journal-" (fun dir ->
        let options = { SegmentBytes = 512L }
        let first = Path.Combine(dir, JournalFormat.segmentName 1UL)
        let index = Path.ChangeExtension(first, ".idx")
        let commit = Path.Combine(dir, JournalFormat.CommitFileName)
        // Seven records of 64 bytes fill the first segment to 512 bytes; the eighth seals it.
        let before =
            let j = openOk dir options
            for i in 0 .. 2 do j.Append(1u, ReadOnlySpan(payloadFor i 40)) |> ignore
            j.Commit() |> ignore
            let before = File.ReadAllBytes commit
            for i in 3 .. 7 do j.Append(1u, ReadOnlySpan(payloadFor i 40)) |> ignore
            j.Commit() |> ignore
            close j
            before
        Assert.True(File.Exists index)
        let stale = File.ReadAllBytes index
        // A crash had kept only the first three records: the first segment is cut and active again.
        File.WriteAllBytes(commit, before)
        do
            let j = openOk dir options
            Assert.Equal(3UL, j.DurableLsn)
            // Two records of 128 bytes take it back to 512 bytes with another content; a third seals it.
            for i in 10 .. 12 do j.Append(2u, ReadOnlySpan(payloadFor i 104)) |> ignore
            j.Commit() |> ignore
            close j
        Assert.Equal(512L, FileInfo(first).Length)
        // The old index is back, as a crash before the new one was written would leave it.
        File.WriteAllBytes(index, stale)
        let j = openOk dir options
        try
            Assert.Equal(0, j.Recovery.IndexedSegments)
            Assert.Equal(6UL, j.DurableLsn)
            let read = all j
            let expected = Array.append [| for i in 0 .. 2 -> payloadFor i 40 |] [| for i in 10 .. 12 -> payloadFor i 104 |]
            Assert.Equal<byte[][]>(expected, read |> Array.map (fun (struct (_, _, p)) -> p))
        finally
            close j)

[<Fact>]
let ``indexes that cannot be written never fail a commit, and leftovers are cleaned`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-journal-" (fun dir ->
        let options = { SegmentBytes = 512L }
        // Seven 64-byte records per segment: segments start at LSN 1, 8, 15, ... Directories in
        // place of their index files make every index write fail.
        let blocked = [ for k in 0 .. 9 -> Path.Combine(dir, JournalFormat.indexName (uint64 (1 + 7 * k))) ]
        for b in blocked do Directory.CreateDirectory b |> ignore
        do
            let j = openOk dir options
            for i in 0 .. 59 do
                j.Append(1u, ReadOnlySpan(payloadFor i 40)) |> ignore
                Assert.Equal(uint64 (i + 1), j.Commit())
            close j
        for b in blocked do Assert.True(Directory.Exists b)
        Assert.Empty(Directory.GetFiles(dir, "*.tmp"))
        // Leftovers of a crash in the middle of writes.
        File.WriteAllBytes(Path.Combine(dir, JournalFormat.indexName 8UL + ".0123456789abcdef0123456789abcdef.tmp"), [| 1uy; 2uy |])
        File.WriteAllBytes(Path.Combine(dir, JournalFormat.CommitFileName + ".0123456789abcdef0123456789abcdef.tmp"), [| 3uy |])
        do
            let j = openOk dir options
            Assert.Equal(0, j.Recovery.IndexedSegments)
            Assert.Equal(60UL, j.DurableLsn)
            all j |> Array.iteri (fun i (struct (_, _, p)) -> Assert.Equal<byte[]>(payloadFor i 40, p))
            close j
        Assert.Empty(Directory.GetFiles(dir, "*.tmp"))
        // Unblocked: the next opening writes the indexes, and the one after uses them.
        for b in blocked do Directory.Delete b
        close (openOk dir options)
        let j = openOk dir options
        Assert.Equal((segmentFiles dir).Length - 1, j.Recovery.IndexedSegments)
        close j)

[<Fact>]
let ``damage a visitor meets elsewhere never heals the scanned segment or repeats a visit`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-journal-" (fun dir ->
        let options = { SegmentBytes = 512L }
        // Seven 64-byte records per segment: segment 2 holds LSN 8 to 14, segment 6 holds 36 to 42.
        do
            let j = openOk dir options
            for i in 0 .. 59 do j.Append(1u, ReadOnlySpan(payloadFor i 40)) |> ignore
            j.Commit() |> ignore
            close j
        let segment2 = Path.Combine(dir, JournalFormat.segmentName 8UL)
        let index2 = Path.ChangeExtension(segment2, ".idx")
        // A well-formed lie in segment 2's index: the fourth offset moved by 8, checksums fixed.
        do
            let b = File.ReadAllBytes index2
            let body = b.AsSpan(JournalFormat.IndexHeaderSize)
            BinaryPrimitives.WriteUInt32LittleEndian(body.Slice 12, BinaryPrimitives.ReadUInt32LittleEndian(body.Slice 12) + 8u)
            let bodyCrc = System.IO.Hashing.Crc32.HashToUInt32(ReadOnlySpan(b, JournalFormat.IndexHeaderSize, b.Length - JournalFormat.IndexHeaderSize))
            let struct (first, n, covered, _, lastOffset, lastHead) = (JournalFormat.tryReadIndexHeader (ReadOnlySpan b)).Value
            JournalFormat.writeIndexHeader (Span b) first n covered bodyCrc lastOffset lastHead
            File.WriteAllBytes(index2, b)
        // Record 40 damaged in its payload.
        do
            let segment6 = Path.Combine(dir, JournalFormat.segmentName 36UL)
            let b = File.ReadAllBytes segment6
            let at = 64 + 4 * 64 + 30
            b.[at] <- b.[at] ^^^ 0x10uy
            File.WriteAllBytes(segment6, b)
        let j = openOk dir options
        try
            let visits = List<uint64>()
            let scan () =
                j.Scan(1UL, { new RecordVisitor() with
                                member _.Visit(lsn, _, _) =
                                    visits.Add lsn
                                    if lsn = 9UL then j.Read 40UL |> ignore
                                    true })
            Assert.Throws<InvalidDataException>(fun () -> scan ()) |> ignore
            Assert.Equal<uint64[]>([| 1UL .. 9UL |], visits.ToArray())
            // The lie is still there to be healed by the scan's own reads: every record but 40 reads.
            visits.Clear()
            Assert.Throws<InvalidDataException>(fun () ->
                j.Scan(1UL, { new RecordVisitor() with member _.Visit(lsn, _, _) = visits.Add lsn; true })) |> ignore
            Assert.Equal<uint64[]>([| 1UL .. 39UL |], visits.ToArray())
            for lsn in 8UL .. 14UL do
                let struct (_, p) = j.Read lsn
                Assert.Equal<byte[]>(payloadFor (int lsn - 1) 40, p)
            match j.Verify() with
            | Error(Corrupt(file, _, _)) -> Assert.EndsWith(JournalFormat.segmentName 36UL, file)
            | other -> failwith $"%A{other}"
        finally
            close j)
