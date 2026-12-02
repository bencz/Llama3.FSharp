/// Minds on disk: layout and claim (in this process and across processes), episodes dated on the
/// speaker's clock across years and zones, turns that are durable whole or not at all, damaged and
/// unknown records refused with nothing changed, concurrent speakers, and large conversations.
module Llama3.Tests.MindTests

open System
open System.Collections.Generic
open System.Diagnostics
open System.IO
open System.Security.Cryptography
open System.Threading.Tasks
open System.Buffers.Binary
open NodaTime
open NodaTime.TimeZones
open Xunit
open Llama3.Storage
open Llama3.Mind

let private tempRoot () = Directory.CreateTempSubdirectory("llama3-mind-").FullName

let private openOk (root: string) (user: string) (chat: string) =
    match Mind.Open(root, user, chat) with
    | Ok m -> m
    | Error e -> failwith $"open failed: %A{e}"

let private close (m: Mind) = (m :> IDisposable).Dispose()

type private Collect() =
    inherit EpisodeVisitor()
    member val Items = List<Episode>()
    override this.Visit e =
        this.Items.Add e
        true

let private episodes (m: Mind) =
    let c = Collect()
    m.Episodes(1UL, c)
    c.Items |> Seq.toArray

let private tz (id: string) = DateTimeZoneProviders.Tzdb.[id]

let private at (zone: string) (y: int) (mo: int) (d: int) (h: int) (mi: int) =
    LocalDateTime(y, mo, d, h, mi).InZoneLeniently(tz zone)

/// A zone from a provider other than tzdb, with any id, at UTC: a test double for the outside
/// boundary where zones come from.
type private OddZone(id: string) =
    inherit DateTimeZone(id, true, Offset.Zero, Offset.Zero)
    override _.GetZoneInterval(_: Instant) = ZoneInterval(id, Nullable(), Nullable(), Offset.Zero, Offset.Zero)

let private snapshot (dir: string) =
    Directory.GetFiles(dir, "*", SearchOption.AllDirectories)
    |> Array.filter (fun p -> Path.GetFileName p <> ".lock")
    |> Array.sort
    |> Array.map (fun p -> p, Convert.ToHexString(SHA256.HashData(File.ReadAllBytes p)))

[<Fact>]
let ``a conversation over years keeps every episode dated on the speaker's clock`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-mind-" (fun root ->
        let said =
            [ Speaker.User, "eu moro em Curitiba", at "America/Sao_Paulo" 2021 3 14 9 30
              Speaker.Assistant, "Anotado: voc\u00ea mora em Curitiba.", at "America/Sao_Paulo" 2021 3 14 9 30
              // Five years later, from another zone (a trip), and across a daylight-saving change.
              Speaker.User, "agora estou morando em S\u00e3o Paulo", at "Europe/Lisbon" 2026 3 29 0 30
              Speaker.Assistant, "Entendi.", at "Europe/Lisbon" 2026 3 29 3 1
              Speaker.User, "em quais cidades eu j\u00e1 morei?", at "Asia/Kathmandu" 2026 11 19 23 59 ]
        do
            let m = openOk root "alice" "casa"
            for speaker, text, time in said do m.Say(EpisodeTests.originOf speaker, text, time) |> ignore
            Assert.Equal(5UL, m.Commit())
            close m
        let m = openOk root "alice" "casa"
        try
            let read = episodes m
            Assert.Equal(said.Length, read.Length)
            List.iteri (fun i (speaker, text, time: ZonedDateTime) ->
                let e = read.[i]
                Assert.Equal(uint64 (i + 1), e.Lsn)
                Assert.Equal(speaker, e.Speaker)
                Assert.Equal(text, e.Text)
                Assert.Equal(time.ToInstant(), e.Said)
                Assert.Equal(time.Zone.Id, e.ZoneId)
                Assert.Equal(time.Offset, e.Offset)
                Assert.Equal(time.ToOffsetDateTime(), e.Local)
                Assert.Equal(e, m.Episode e.Lsn)) said
            // The Lisbon clock moved from +00 to +01 between the two episodes of that night.
            Assert.Equal(Offset.Zero, read.[2].Offset)
            Assert.Equal(Offset.FromHours 1, read.[3].Offset)
            Assert.Equal(Offset.FromHoursAndMinutes(5, 45), read.[4].Offset)
            Assert.True(Directory.Exists(Path.Combine(root, "alice", "casa", MindLayout.JournalDirectory)))
            Assert.Equal(Path.Combine(root, "alice", "casa"), m.Path)
        finally
            close m)

[<Fact>]
let ``a turn is durable whole or not at all`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-mind-" (fun root ->
        let commitFile = Path.Combine(root, "bob", "chat", MindLayout.JournalDirectory, JournalFormat.CommitFileName)
        do
            let m = openOk root "bob" "chat"
            m.Say(EpisodeTests.person, "primeiro", at "UTC" 2026 1 1 0 0) |> ignore
            m.Say(EpisodeTests.model, "ok", at "UTC" 2026 1 1 0 1) |> ignore
            m.Commit() |> ignore
            let before = File.ReadAllBytes commitFile
            // A second turn whose commit never returned: its records reach the disk, its commit
            // slot does not (the commit file is put back as it was).
            m.Say(EpisodeTests.person, "segundo", at "UTC" 2026 1 2 0 0) |> ignore
            m.Say(EpisodeTests.model, "ok de novo", at "UTC" 2026 1 2 0 1) |> ignore
            m.Commit() |> ignore
            close m
            File.WriteAllBytes(commitFile, before)
        do
            let m = openOk root "bob" "chat"
            Assert.Equal<string[]>([| "primeiro"; "ok" |], episodes m |> Array.map _.Text)
            // Never committed at all: gone too.
            m.Say(EpisodeTests.person, "terceiro", at "UTC" 2026 1 3 0 0) |> ignore
            Assert.Equal(3UL, m.LastLsn)
            Assert.Equal(2UL, m.DurableLsn)
            Assert.Throws<ArgumentOutOfRangeException>(fun () -> m.Episode 3UL |> ignore) |> ignore
            close m
        let m = openOk root "bob" "chat"
        Assert.Equal(2UL, m.DurableLsn)
        close m)

[<Fact>]
let ``a mind has one owner at a time and minds are independent`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-mind-" (fun root ->
        let a = openOk root "alice" "chat"
        match Mind.Open(root, "alice", "chat") with
        | Error(Busy _) -> ()
        | other -> failwith $"a second open was not refused: %A{other}"
        // Same user, other chat; same chat name, other user; a name that differs only in case.
        let others = [ openOk root "alice" "other"; openOk root "carol" "chat"; openOk root "Alice" "chat" ]
        for m in others do
            m.Say(EpisodeTests.person, m.User + "/" + m.Chat, at "UTC" 2026 5 5 5 5) |> ignore
            m.Commit() |> ignore
        a.Say(EpisodeTests.person, "alice/chat", at "UTC" 2026 5 5 5 5) |> ignore
        a.Commit() |> ignore
        Assert.Equal(4, (a :: others) |> List.map _.Path |> List.distinct |> List.length)
        for m in a :: others do close m
        for user, chat in [ "alice", "chat"; "alice", "other"; "carol", "chat"; "Alice", "chat" ] do
            let m = openOk root user chat
            Assert.Equal<string[]>([| user + "/" + chat |], episodes m |> Array.map _.Text)
            close m)

[<Fact>]
let ``another process cannot open a mind that is open`` () =
    if not (OperatingSystem.IsLinux()) || not (File.Exists "/usr/bin/flock") then
        Assert.Skip "needs Linux and flock(1)"
    Llama3.Tests.TestFiles.inTempDirectory "llama3-mind-" (fun root ->
        let m = openOk root "dave" "chat"
        let lockFile = Path.Combine(m.Path, DirectoryClaim.LockFileName)
        let tryLock () =
            use p = Process.Start(ProcessStartInfo("/usr/bin/flock", [| "-n"; lockFile; "true" |]))
            p.WaitForExit()
            p.ExitCode
        Assert.NotEqual(0, tryLock ())
        close m
        Assert.Equal(0, tryLock ()))

/// The places of a mind's files are its on-disk format: a change would orphan every mind already
/// written, so they are pinned here as written out, and a mind opened, written and closed puts the
/// files it writes at open (format, journal, events) at those literal places.
[<Fact>]
let ``a mind's files are where the layout says`` () =
    let sep = string Path.DirectorySeparatorChar
    let root = Path.GetFullPath "root"
    let m = root + sep + "u" + sep + "c"
    let key: Llama3.Core.Fingerprint = { High = 0x0123456789abcdefUL; Low = 0xfedcba9876543210UL }
    let hex = "0123456789abcdeffedcba9876543210"
    Assert.Equal(m, MindLayout.mind "root" "u" "c")
    Assert.Equal(m + sep + "format", MindLayout.format m)
    Assert.Equal(m + sep + "journal", MindLayout.journal m)
    Assert.Equal(m + sep + "snap", MindLayout.snapshotDirectory m)
    Assert.Equal(m + sep + "snap" + sep + "episodes.snap", MindLayout.snapshot m)
    Assert.Equal(m + sep + "views" + sep + "tokens-" + hex, MindLayout.tokenView m key)
    Assert.Equal(m + sep + "views" + sep + "embeddings-" + hex, MindLayout.embeddingView m key)
    Assert.Equal(m + sep + "kv" + sep + hex + ".kvs", MindLayout.session m key)
    Assert.Equal(m + sep + "events.bin", MindLayout.events m)
    Assert.Equal(root + sep + "%models", MindLayout.models "root")
    Assert.Equal(root + sep + "%models" + sep + "abc.fp", MindLayout.modelFingerprint "root" "abc")
    Llama3.Tests.TestFiles.inTempDirectory "llama3-mind-" (fun dir ->
        let mind = openOk dir "alice" "casa"
        let place = Path.Combine(dir, "alice", "casa")
        Assert.Equal(place, mind.Path)
        mind.Commit() |> ignore
        close mind
        Assert.True(File.Exists(Path.Combine(place, "format")))
        Assert.True(File.Exists(Path.Combine(place, "events.bin")))
        Assert.True(Directory.Exists(Path.Combine(place, "journal"))))

[<Fact>]
let ``hostile names stay inside the root and invalid ones are refused`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-mind-" (fun root ->
        for user in [ ".."; "../../etc"; "/abs"; "C:\\x"; "con"; "a\u0000b"; "\u202etxt.exe"; String('\u00e9', 300) ] do
            let m = openOk root user ".."
            Assert.Equal(root, Path.GetDirectoryName(Path.GetDirectoryName m.Path))
            close m
        // Every directory made is a user or a chat (and its journal) below the root, nothing else.
        for d in Directory.GetDirectories(root, "*", SearchOption.AllDirectories) do
            let relative = Path.GetRelativePath(root, d).Split(Path.DirectorySeparatorChar)
            Assert.True(relative.Length <= 3 && (relative.Length < 3 || relative.[2] = MindLayout.JournalDirectory), d)
            for part in relative.[.. min 1 (relative.Length - 1)] do
                Assert.True(MindNames.isPlain part || (part.StartsWith '%' && part.Length = MindNames.HashedLength), part)
        let lone (code: int) = string (char code)
        for user, chat in [ "", "chat"; "user", ""; lone 0xD800, "chat"; "user", "x" + lone 0xDC00 ] do
            match Mind.Open(root, user, chat) with
            | Error(InvalidName _) -> ()
            | other -> failwith $"%A{user}/%A{chat}: %A{other}")

[<Fact>]
let ``text, zones or clients that cannot be stored are refused and nothing is appended`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-mind-" (fun root ->
        let m = openOk root "erin" "chat"
        try
            m.Say(EpisodeTests.person, "antes", at "UTC" 2026 1 1 0 0) |> ignore
            // Built at run time: the compiler turns a lone surrogate in a literal into U+FFFD.
            let lone (code: int) = string (char code)
            for text in [ lone 0xD800; "abc" + lone 0xDC00; lone 0xDBFF ] do
                Assert.Throws<ArgumentException>(fun () -> m.Say(EpisodeTests.person, text, at "UTC" 2026 1 1 0 0) |> ignore) |> ignore
            Assert.Throws<ArgumentNullException>(fun () -> m.Say(EpisodeTests.person, null, at "UTC" 2026 1 1 0 0) |> ignore) |> ignore
            // A zone whose id cannot be stored (a custom provider's).
            for id in [ "Zona/S\u00e3o"; "a\tb" ] do
                let when' = Instant.FromUnixTimeSeconds(1_800_000_000L).InZone(OddZone id)
                Assert.Throws<ArgumentException>(fun () -> m.Say(EpisodeTests.person, "x", when') |> ignore) |> ignore
            // A client whose name cannot be stored, and no origin at all.
            for client in [ ""; String('a', 256); "caf\u00e9" ] do
                Assert.Throws<ArgumentException>(fun () -> m.Say(EpisodeOrigin.Person client, "x", at "UTC" 2026 1 1 0 0) |> ignore) |> ignore
            Assert.Throws<ArgumentNullException>(fun () -> m.Say(Unchecked.defaultof<EpisodeOrigin>, "x", at "UTC" 2026 1 1 0 0) |> ignore) |> ignore
            Assert.Equal(1UL, m.LastLsn)
            m.Say(EpisodeTests.model, "depois", at "UTC" 2026 1 1 0 1) |> ignore
            // A Windows-style id with spaces is stored as it is.
            let windows = Instant.FromUnixTimeSeconds(1_800_000_000L).InZone(OddZone "E. South America Standard Time")
            m.Say(EpisodeTests.person, "fuso do Windows", windows) |> ignore
            m.Commit() |> ignore
            Assert.Equal<string[]>([| "antes"; "depois"; "fuso do Windows" |], episodes m |> Array.map _.Text)
            Assert.Equal("E. South America Standard Time", (m.Episode 3UL).ZoneId)
        finally
            close m)

/// Appends a raw record to a closed mind's journal, as a damaged or newer writer would.
let private forge (mindPath: string) (kind: uint32) (payload: byte[]) =
    match Journal.Open(MindLayout.journal mindPath) with
    | Ok j ->
        j.Append(kind, ReadOnlySpan payload) |> ignore
        j.Commit() |> ignore
        (j :> IDisposable).Dispose()
    | Error e -> failwith $"%A{e}"

[<Fact>]
let ``invalid records are found by verification and reads, never returned`` () =
    let make (name: string) =
        let root = tempRoot ()
        let m = openOk root "frank" name
        m.Say(EpisodeTests.person, "verdade", at "UTC" 2026 1 1 0 0) |> ignore
        m.Commit() |> ignore
        let path = m.Path
        close m
        root, path
    let good = EpisodeTests.encodeOf EpisodeTests.person (Instant.FromUnixTimeSeconds 0L) "UTC" Offset.Zero "x"
    let shown (turn: uint64) (reply: uint64) (added: uint64[]) =
        let s = { Turn = turn; Reply = reply; Clock = DateTime(2026, 1, 1); Rebase = false; Added = added; Removed = [||] }
        let b = Array.zeroCreate<byte> (ShownCodec.encodedSize s)
        ShownCodec.encode (Span b) s
        b
    // Intact on disk (valid checksums), invalid in the mind's format.
    let cases =
        [ "unknown kind", 99u, good
          "episode version 9", MindRecord.Episode, (let b = Array.copy good in b.[0] <- 9uy; b)
          "episode version 0", MindRecord.Episode, (let b = Array.copy good in b.[0] <- 0uy; b)
          "bad text", MindRecord.Episode, Array.append good [| 0xFFuy |]
          "empty payload", MindRecord.Episode, [||]
          // A Shown record whose turn is the user episode 1 but whose reply is no episode, one that
          // names itself as the reply, and one whose payload is cut.
          "shown without a reply", MindRecord.Shown, shown 1UL 5UL [||]
          "shown naming itself", MindRecord.Shown, shown 1UL 2UL [||]
          "shown cut", MindRecord.Shown, (shown 1UL 5UL [||]).[.. 40] ]
    for name, kind, payload in cases do
        let chat = name.Replace(' ', '-')
        let root, path = make chat
        try
            forge path kind payload
            // A third, valid episode after the invalid one.
            do
                let m = openOk root "frank" chat
                // Replayed after the snapshot: the record the table cannot apply is skipped.
                Assert.Equal<uint64[]>([| 2UL |], m.Skipped)
                m.Say(EpisodeTests.model, "depois", at "UTC" 2026 1 1 0 2) |> ignore
                m.Commit() |> ignore
                close m
            let m = openOk root "frank" chat
            try
                match m.Verify() with
                | Error(InvalidRecord(2UL, _)) -> ()
                | other -> failwith $"%s{name}: verification found %A{other}"
                if kind = MindRecord.Shown then
                    // Not an episode: reads of episodes pass over it; the table left it out.
                    Assert.Throws<ArgumentException>(fun () -> m.Episode 2UL |> ignore) |> ignore
                    Assert.Equal<string[]>([| "verdade"; "depois" |], episodes m |> Array.map _.Text)
                else
                    Assert.ThrowsAny<InvalidDataException>(fun () -> m.Episode 2UL |> ignore) |> ignore
                    Assert.ThrowsAny<InvalidDataException>(fun () -> episodes m |> ignore) |> ignore
                Assert.Equal("verdade", (m.Episode 1UL).Text)
                Assert.Equal("depois", (m.Episode 3UL).Text)
                let from3 = Collect()
                m.Episodes(3UL, from3)
                Assert.Equal<string[]>([| "depois" |], from3.Items |> Seq.map _.Text |> Seq.toArray)
            finally
                close m
        finally
            Directory.Delete(root, true)

[<Fact>]
let ``a mind of a newer format, or with a damaged or missing marker, is refused unchanged`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-mind-" (fun root ->
        let path =
            let m = openOk root "kate" "chat"
            m.Say(EpisodeTests.person, "ola", at "UTC" 2026 3 3 3 3) |> ignore
            m.Commit() |> ignore
            let p = m.Path
            close m
            p
        let format = MindLayout.format path
        let original = File.ReadAllBytes format
        Assert.Equal(Ok MindFormat.Version, MindFormat.decode (ReadOnlySpan original))
        let refused (name: string) (prepare: unit -> unit) (expected: MindError -> bool) =
            prepare ()
            let before = snapshot path
            match Mind.Open(root, "kate", "chat") with
            | Ok m ->
                close m
                failwith $"%s{name}: opened"
            | Error e -> Assert.True(expected e, $"%s{name}: %A{e}")
            Assert.Equal<(string * string)[]>(before, snapshot path)
            match DirectoryClaim.Acquire path with
            | Ok c -> (c :> IDisposable).Dispose()
            | Error e -> failwith $"%s{name}: the claim leaked (%A{e})"
            File.WriteAllBytes(format, original)
        refused "newer format" (fun () -> File.WriteAllBytes(format, MindFormat.encode (MindFormat.Version + 1u))) (function NewerFormat(_, v) -> v = MindFormat.Version + 1u | _ -> false)
        refused "damaged marker" (fun () -> let b = Array.copy original in b.[9] <- b.[9] ^^^ 1uy; File.WriteAllBytes(format, b)) (function Corrupt _ -> true | _ -> false)
        refused "cut marker" (fun () -> File.WriteAllBytes(format, original.[.. 30])) (function Corrupt _ -> true | _ -> false)
        refused "empty marker" (fun () -> File.WriteAllBytes(format, [||])) (function Corrupt _ -> true | _ -> false)
        refused "reserved bytes set" (fun () ->
            let b = Array.copy original
            b.[20] <- 1uy
            BinaryPrimitives.WriteUInt32LittleEndian(Span(b, 28, 4), System.IO.Hashing.Crc32.HashToUInt32(ReadOnlySpan(b, 0, 28)))
            File.WriteAllBytes(format, b)) (function Corrupt _ -> true | _ -> false)
        refused "missing marker" (fun () -> File.Delete format) (function Corrupt _ -> true | _ -> false)
        refused "version zero" (fun () -> File.WriteAllBytes(format, MindFormat.encode 0u)) (function Corrupt _ -> true | _ -> false)
        // An older version is read (there is none before 1 yet; 1 itself reopens).
        let m = openOk root "kate" "chat"
        Assert.Equal("ola", (m.Episode 1UL).Text)
        Assert.Equal(Ok(), m.Verify())
        close m)

[<Fact>]
let ``opening a long conversation reads only its last segment`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-mind-" (fun root ->
        let options = { SegmentBytes = 32L <<< 10 }
        let count = 20000
        do
            match Mind.Open(root, "leo", "years", { MindOptions.Default with Journal = options }) with
            | Error e -> failwith $"%A{e}"
            | Ok m ->
                let start = Instant.FromUtc(2020, 1, 1, 0, 0)
                for i in 0 .. count - 1 do
                    m.Say((if i % 2 = 0 then EpisodeTests.person else EpisodeTests.model), $"mensagem %d{i}", start.Plus(Duration.FromHours(float i)).InZone(tz "America/Sao_Paulo")) |> ignore
                    if i % 2 = 1 then m.Commit() |> ignore
                m.Commit() |> ignore
                close m
        match Mind.Open(root, "leo", "years", { MindOptions.Default with Journal = options }) with
        | Error e -> failwith $"%A{e}"
        | Ok m ->
            try
                Assert.True(m.Recovery.Segments > 20, $"%d{m.Recovery.Segments} segments")
                Assert.Equal(m.Recovery.Segments - 1, m.Recovery.IndexedSegments)
                Assert.True(m.Recovery.WalkedBytes <= options.SegmentBytes)
                Assert.Equal("mensagem 0", (m.Episode 1UL).Text)
                Assert.Equal($"mensagem %d{count - 1}", (m.Episode(uint64 count)).Text)
                Assert.Equal(Ok(), m.Verify())
            finally
                close m)

[<Fact>]
let ``concurrent speakers keep their own order and large conversations reopen whole`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-mind-" (fun root ->
        let threads = 8
        let perThread = 2500
        do
            match Mind.Open(root, "grace", "busy", { MindOptions.Default with Journal = { SegmentBytes = 1L <<< 16 } }) with
            | Error e -> failwith $"%A{e}"
            | Ok m ->
                let tasks =
                    [| for t in 0 .. threads - 1 ->
                           Task.Run(fun () ->
                               for i in 0 .. perThread - 1 do
                                   let when' = Instant.FromUnixTimeSeconds(1_700_000_000L + int64 i).InZone(DateTimeZone.ForOffset(Offset.FromHours(t - 4)))
                                   m.Say((if i % 2 = 0 then EpisodeTests.person else EpisodeTests.model), $"%d{t}:%d{i}:" + String('\u00e7', i % 40), when') |> ignore
                                   if i % 5 = 0 then m.Commit() |> ignore
                               m.Commit() |> ignore) |]
                Llama3.Tests.TestWaits.forTasks "the tasks" tasks
                // One huge episode at the end: a 2 MB paste in four scripts.
                m.Say(EpisodeTests.person, String.replicate 200000 "a\u00e9\u4e2d\ud83d\ude00", at "UTC" 2026 1 1 0 0) |> ignore
                m.Commit() |> ignore
                close m
        match Mind.Open(root, "grace", "busy", { MindOptions.Default with Journal = { SegmentBytes = 1L <<< 16 } }) with
        | Error e -> failwith $"%A{e}"
        | Ok m ->
            try
                let read = episodes m
                Assert.Equal(threads * perThread + 1, read.Length)
                let next = Array.zeroCreate<int> threads
                for e in read.[.. read.Length - 2] do
                    let parts = e.Text.Split ':'
                    let t, i = int parts.[0], int parts.[1]
                    Assert.Equal(next.[t], i)
                    next.[t] <- i + 1
                    Assert.Equal(String('\u00e7', i % 40), parts.[2])
                    Assert.Equal(Offset.FromHours(t - 4), e.Offset)
                    Assert.Equal(Instant.FromUnixTimeSeconds(1_700_000_000L + int64 i), e.Said)
                    Assert.Equal((if i % 2 = 0 then Speaker.User else Speaker.Assistant), e.Speaker)
                Assert.Equal(String.replicate 200000 "a\u00e9\u4e2d\ud83d\ude00", (Array.last read).Text)
            finally
                close m)

[<Fact>]
let ``a damaged journal byte, an unusable root and damage after opening are reported`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-mind-" (fun root ->
        let path =
            let m = openOk root "henry" "chat"
            for i in 1 .. 10 do m.Say(EpisodeTests.person, $"episodio %d{i}", at "UTC" 2026 2 2 2 i) |> ignore
            m.Commit() |> ignore
            let p = m.Path
            close m
            p
        let segment = Directory.GetFiles(MindLayout.journal path, "*.seg") |> Array.exactlyOne
        let original = File.ReadAllBytes segment
        let flipped = Array.copy original
        flipped.[200] <- flipped.[200] ^^^ 0x08uy
        File.WriteAllBytes(segment, flipped)
        let before = snapshot path
        match Mind.Open(root, "henry", "chat") with
        | Error(Corrupt _) -> ()
        | other -> failwith $"a flipped byte was not refused: %A{other}"
        Assert.Equal<(string * string)[]>(before, snapshot path)
        match DirectoryClaim.Acquire path with
        | Ok c -> (c :> IDisposable).Dispose()
        | Error e -> failwith $"the claim leaked (%A{e})"
        // Repaired, it opens; damage made while it is open is reported by reads, never returned.
        File.WriteAllBytes(segment, original)
        let m = openOk root "henry" "chat"
        try
            Assert.Equal("episodio 5", (m.Episode 5UL).Text)
            do
                use s = new FileStream(segment, FileMode.Open, FileAccess.Write, FileShare.ReadWrite)
                s.Write(flipped, 0, flipped.Length)
            Assert.ThrowsAny<InvalidDataException>(fun () -> episodes m |> ignore) |> ignore
            let damagedLsn =
                [ 1UL .. 10UL ] |> List.filter (fun lsn -> try m.Episode lsn |> ignore; false with :? InvalidDataException -> true)
            Assert.Single damagedLsn |> ignore
        finally
            close m
        // A root that is a file cannot hold minds.
        let file = Path.Combine(root, "not-a-directory")
        File.WriteAllText(file, "x")
        match Mind.Open(file, "u", "c") with
        | Error(Unavailable _) -> ()
        | other -> failwith $"a file root was not refused: %A{other}")

[<Fact>]
let ``episodes can be read from any point and a visitor can stop`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-mind-" (fun root ->
        let m = openOk root "iris" "chat"
        try
            for i in 1 .. 50 do m.Say((if i % 2 = 1 then EpisodeTests.person else EpisodeTests.model), string i, at "America/Sao_Paulo" 2026 6 1 12 i) |> ignore
            m.Commit() |> ignore
            let from = Collect()
            m.Episodes(37UL, from)
            Assert.Equal<string[]>([| for i in 37 .. 50 -> string i |], from.Items |> Seq.map _.Text |> Seq.toArray)
            let seen = List<uint64>()
            m.Episodes(10UL, { new EpisodeVisitor() with member _.Visit e = seen.Add e.Lsn; seen.Count < 3 })
            Assert.Equal<uint64[]>([| 10UL; 11UL; 12UL |], seen.ToArray())
            let past = Collect()
            m.Episodes(51UL, past)
            Assert.Empty past.Items
        finally
            close m)

[<Fact>]
let ``a crash at any step of creating a mind leaves a mind that opens`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-mind-" (fun root ->
        // Each state a crash can leave while a mind is created: the directory and its lock only;
        // the marker with its temporary file left; the marker without a journal; the marker and an
        // empty journal.
        let prepare (chat: string) (step: int) =
            let m = openOk root "mia" chat
            let path = m.Path
            close m
            Directory.Delete(MindLayout.journal path, true)
            let format = MindLayout.format path
            match step with
            | 0 -> File.Delete format
            | 1 ->
                // The marker replaced, its temporary file not yet gone.
                File.WriteAllBytes(format + ".0123456789abcdef0123456789abcdef.tmp", MindFormat.encode MindFormat.Version)
            | 2 -> ()
            | _ -> Directory.CreateDirectory(MindLayout.journal path) |> ignore
            path
        for step in 0 .. 3 do
            let chat = $"passo-%d{step}"
            let path = prepare chat step
            let m = openOk root "mia" chat
            try
                Assert.Equal(0UL, m.DurableLsn)
                m.Say(EpisodeTests.person, "primeira", at "UTC" 2026 4 4 4 4) |> ignore
                m.Commit() |> ignore
            finally
                close m
            Assert.Empty(Directory.GetFiles(path, "*.tmp"))
            let again = openOk root "mia" chat
            Assert.Equal("primeira", (again.Episode 1UL).Text)
            Assert.Equal(Ok(), again.Verify())
            close again)
