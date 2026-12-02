/// Sealed headers, directory claims and atomic file replacement.
module Llama3.Tests.FileTests

open System
open System.Diagnostics
open System.Buffers.Binary
open System.IO
open System.IO.Hashing
open Xunit
open Llama3.Storage

[<Fact>]
let ``a claimed directory cannot be claimed again until released`` () =
    let root = Directory.CreateTempSubdirectory("llama3-claim-").FullName
    try
        // Created on the way, nested.
        let dir = Path.Combine(root, "user", "chat")
        let first =
            match DirectoryClaim.Acquire dir with
            | Ok c -> c
            | Error e -> failwith $"%A{e}"
        Assert.True(Directory.Exists dir)
        match DirectoryClaim.Acquire dir with
        | Error(Held _) -> ()
        | other -> failwith $"a second claim was not refused: %A{other}"
        // A different directory is independent.
        match DirectoryClaim.Acquire(Path.Combine(root, "user", "other")) with
        | Ok c -> (c :> IDisposable).Dispose()
        | Error e -> failwith $"%A{e}"
        (first :> IDisposable).Dispose()
        match DirectoryClaim.Acquire dir with
        | Ok c -> (c :> IDisposable).Dispose()
        | Error e -> failwith $"the released directory could not be claimed again: %A{e}"
    finally
        Directory.Delete(root, true)

[<Fact>]
let ``replacing a file leaves either the old or the new contents`` () =
    let root = Directory.CreateTempSubdirectory("llama3-replace-").FullName
    try
        let path = Path.Combine(root, "state.bin")
        Durable.replaceFile path (ReadOnlySpan "first"B)
        Assert.Equal<byte[]>("first"B, File.ReadAllBytes path)
        Durable.replaceFile path (ReadOnlySpan(Array.create 100000 7uy))
        Assert.Equal(100000L, FileInfo(path).Length)
        Durable.replaceFile path ReadOnlySpan.Empty
        Assert.Equal(0L, FileInfo(path).Length)
        Assert.Empty(Directory.GetFiles(root, "*.tmp"))
    finally
        Directory.Delete(root, true)

[<Fact>]
let ``another process cannot take a claimed directory`` () =
    // flock(1) takes the same kind of lock the runtime takes: run it while the claim is held and
    // after it is released.
    if not (OperatingSystem.IsLinux()) || not (File.Exists "/usr/bin/flock") then
        Assert.Skip "needs Linux and flock(1)"
    let dir = Directory.CreateTempSubdirectory("llama3-claim-proc-").FullName
    try
        let lockFile = Path.Combine(dir, DirectoryClaim.LockFileName)
        let tryLock () =
            use p = Process.Start(ProcessStartInfo("/usr/bin/flock", [| "-n"; lockFile; "true" |]))
            p.WaitForExit()
            p.ExitCode
        let claim =
            match DirectoryClaim.Acquire dir with
            | Ok c -> c
            | Error e -> failwith $"%A{e}"
        Assert.NotEqual(0, tryLock ())
        (claim :> IDisposable).Dispose()
        Assert.Equal(0, tryLock ())
    finally
        Directory.Delete(dir, true)

/// A sealed header is recognized only whole: its magic, then the CRC-32 of bytes 0..59 at 60;
/// any changed byte of the first 60 or of the CRC, another magic or fewer than 64 bytes is not one.
[<Fact>]
let ``a sealed header is recognized only whole`` () =
    let magic = BinaryPrimitives.ReadUInt64LittleEndian("LLTEST01"B)
    let header = Array.zeroCreate<byte> 64
    BinaryPrimitives.WriteUInt64LittleEndian(Span(header, 0, 8), magic)
    for i in 8 .. 59 do header.[i] <- byte (i * 7)
    let fields = header.[.. 59]
    SealedHeader.seal (Span header)
    // The on-disk layout: the fields untouched, the CRC-32 of bytes 0..59 little-endian at 60.
    Assert.Equal<byte[]>(fields, header.[.. 59])
    Assert.Equal(Crc32.HashToUInt32(ReadOnlySpan fields), BinaryPrimitives.ReadUInt32LittleEndian(ReadOnlySpan(header, 60, 4)))
    Assert.True(SealedHeader.isSealed (ReadOnlySpan header) magic)
    Assert.False(SealedHeader.isSealed (ReadOnlySpan header) (magic + 1UL))
    Assert.False(SealedHeader.isSealed (ReadOnlySpan(header, 0, 63)) magic)
    for i in 0 .. 63 do
        let damaged = Array.copy header
        damaged.[i] <- damaged.[i] ^^^ 0x10uy
        Assert.False(SealedHeader.isSealed (ReadOnlySpan damaged) magic, $"byte %d{i} flipped")

/// A file written through a temporary one: the target holds the new bytes, a write that fails
/// leaves the old file and no temporary, and the temporaries a crash left are swept (only them).
[<Fact>]
let ``files written through a temporary one are whole or untouched`` () =
    Llama3.Tests.TestFiles.inTempDirectory "llama3-write-" (fun dir ->
        let path = Path.Combine(dir, "data.bin")
        Durable.writeThrough path 1 true (fun s -> s.Write("first"B, 0, 5))
        Assert.Equal<byte[]>("first"B, File.ReadAllBytes path)
        let e = Assert.Throws<InvalidOperationException>(fun () -> Durable.writeThrough path 1 false (fun s -> s.Write("x"B, 0, 1); invalidOp "stop"))
        Assert.Equal("stop", e.Message)
        Assert.Equal<byte[]>("first"B, File.ReadAllBytes path)
        Assert.Empty(Directory.GetFiles(dir, "*.tmp"))
        File.WriteAllBytes(Path.Combine(dir, "data.bin.0a1b.tmp"), [| 1uy |])
        File.WriteAllBytes(Path.Combine(dir, "keep.bin"), [| 2uy |])
        Durable.removeTemporaries dir
        Assert.Empty(Directory.GetFiles(dir, "*.tmp"))
        Assert.True(File.Exists(Path.Combine(dir, "keep.bin")))
        Durable.removeTemporaries (Path.Combine(dir, "missing"))
        // Only one file's temporaries: another file's stay.
        File.WriteAllBytes(Path.Combine(dir, "data.bin.0a1b.tmp"), [| 1uy |])
        File.WriteAllBytes(Path.Combine(dir, "other.bin.0a1b.tmp"), [| 1uy |])
        Durable.removeTemporariesOf path
        Assert.Equal<string[]>([| Path.Combine(dir, "other.bin.0a1b.tmp") |], Directory.GetFiles(dir, "*.tmp")))

/// The bounded waits every test uses fail on work that never finishes instead of hanging, let a
/// finished thread or task pass, and propagate a task's failure.
[<Fact>]
let ``bounded waits fail on a hang and pass what finished`` () =
    let short = TimeSpan.FromMilliseconds 50.0
    let never = Threading.Tasks.TaskCompletionSource().Task
    let e = Assert.ThrowsAny<Exception>(fun () -> Llama3.Tests.TestWaits.forTaskWithin short "the never task" never)
    Assert.Contains("the never task", e.Message)
    Llama3.Tests.TestWaits.forTaskWithin short "a done task" Threading.Tasks.Task.CompletedTask
    let failed = Threading.Tasks.Task.FromException(InvalidOperationException "inner")
    let f = Assert.Throws<AggregateException>(fun () -> Llama3.Tests.TestWaits.forTaskWithin short "a failed task" failed)
    Assert.IsType<InvalidOperationException>(f.InnerException) |> ignore
    use release = new Threading.ManualResetEventSlim(false)
    let stuck = Threading.Thread(fun () -> release.Wait())
    stuck.IsBackground <- true
    stuck.Start()
    let t = Assert.ThrowsAny<Exception>(fun () -> Llama3.Tests.TestWaits.forThreadWithin short "the stuck thread" stuck)
    Assert.Contains("the stuck thread", t.Message)
    release.Set()
    Llama3.Tests.TestWaits.forThread "the released thread" stuck
    // Several tasks: one that never ends fails the wait; one that failed propagates.
    let many = Assert.ThrowsAny<Exception>(fun () -> Llama3.Tests.TestWaits.forTasksWithin short "the batch" [| Threading.Tasks.Task.CompletedTask; never |])
    Assert.Contains("the batch", many.Message)
    let g = Assert.Throws<AggregateException>(fun () -> Llama3.Tests.TestWaits.forTasks "a failed batch" [| Threading.Tasks.Task.CompletedTask; failed |])
    Assert.IsType<InvalidOperationException>(g.InnerExceptions |> Seq.exactlyOne) |> ignore
    Assert.Equal<int[]>([| 1; 2 |], Llama3.Tests.TestWaits.results "the results" [| Threading.Tasks.Task.FromResult 1; Threading.Tasks.Task.FromResult 2 |])
    Assert.Equal(3, Llama3.Tests.TestWaits.result "a result" (Threading.Tasks.Task.FromResult 3))
    // A body run within the bound: its failure propagates.
    let w = Assert.Throws<AggregateException>(fun () -> Llama3.Tests.TestWaits.within "a failing body" (fun () -> invalidOp "body"))
    Assert.IsType<InvalidOperationException>(w.InnerException) |> ignore
