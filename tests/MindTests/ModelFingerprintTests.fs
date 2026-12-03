/// The cache of model fingerprints under the host root: computed once, recomputed when a file's
/// path, size, modification time or sampled content changes, robust to damaged or unwritable
/// cache files.
module Llama3.Tests.ModelFingerprintTests

open System
open System.IO
open Xunit
open Llama3.Core
open Llama3.Mind

let private inTempDirectory f = Llama3.Tests.TestFiles.inTempDirectory "llama3-modelfp-" f

/// The fingerprint of files as they are now (stamped now, as a load would).
let private get (root: string) (files: string[]) (parallelism: int) =
    ModelFingerprints.get root files (files |> Array.map FileStamp.Of) parallelism

/// The sampled content the synthetic cache records below claim.
let private sampled: Fingerprint = { High = 7UL; Low = 9UL }

let private bytesOf (seed: int) (size: int) =
    let b = Array.zeroCreate<byte> size
    Random(seed).NextBytes b
    b

[<Fact>]
let ``a model's fingerprint is computed once and recomputed when its files change`` () =
    inTempDirectory (fun dir ->
        let root = Path.Combine(dir, "root")
        let models = Path.Combine(dir, "models")
        Directory.CreateDirectory models |> ignore
        let a = Path.Combine(models, "m-00001-of-00002.gguf")
        let b = Path.Combine(models, "m-00002-of-00002.gguf")
        File.WriteAllBytes(a, bytesOf 1 70000)
        File.WriteAllBytes(b, bytesOf 2 30000)
        let files = [| a; b |]
        let expected = Fingerprint.ofFiles files 1
        // A temporary file a crash left for this cache is swept by its next write; another
        // cache's is not touched.
        let cache = ModelFingerprints.cachePath root files
        let leftover = cache + ".0123abcd.tmp"
        let others = Path.Combine(root, MindLayout.ModelsDirectory, "other.fp.0123abcd.tmp")
        Directory.CreateDirectory(Path.GetDirectoryName leftover) |> ignore
        File.WriteAllBytes(leftover, [| 1uy |])
        File.WriteAllBytes(others, [| 1uy |])
        Assert.Equal(expected, get root files 4)
        Assert.False(File.Exists leftover)
        Assert.True(File.Exists others)
        File.Delete others
        Assert.True(File.Exists cache)
        Assert.Equal(Path.Combine(root, MindLayout.ModelsDirectory), Path.GetDirectoryName cache)
        // From the cache: a forged cached value proves the files were not read again.
        let stamp (p: string) = struct (Path.GetFullPath p, FileInfo(p).Length, FileInfo(p).LastWriteTimeUtc.Ticks)
        let forged = { High = 1UL; Low = 2UL }
        File.WriteAllBytes(cache, ModelFingerprints.encode [| stamp a; stamp b |] (ModelFingerprints.sample (files |> Array.map FileStamp.Of)) forged)
        Assert.Equal(forged, get root files 4)
        // Same size and time, other bytes (weights quantized again in place, a copy that kept its
        // time): the sampled content differs, the files are fingerprinted again.
        let time = File.GetLastWriteTimeUtc b
        File.WriteAllBytes(b, bytesOf 3 30000)
        File.SetLastWriteTimeUtc(b, time)
        Assert.Equal(Fingerprint.ofFiles files 1, get root files 4)
        Assert.NotEqual(expected, get root files 4)
        // Another modification time, another size, another order, another path: recomputed.
        File.SetLastWriteTimeUtc(b, time.AddSeconds 1.0)
        let changed = Fingerprint.ofFiles files 1
        Assert.NotEqual(expected, changed)
        Assert.Equal(changed, get root files 2)
        File.WriteAllBytes(a, bytesOf 1 70001)
        Assert.Equal(Fingerprint.ofFiles files 1, get root files 2)
        Assert.Equal(Fingerprint.ofFiles [| b; a |] 1, get root [| b; a |] 2)
        Assert.NotEqual<string>(cache, ModelFingerprints.cachePath root [| b; a |])
        let copy = Path.Combine(dir, "copy.gguf")
        File.Copy(a, copy)
        Assert.Equal(Fingerprint.ofFiles [| copy; b |] 1, get root [| copy; b |] 2)
        Assert.Equal(get root [| a; b |] 2, get root [| copy; b |] 2)
        Assert.Empty(Directory.GetFiles(Path.GetDirectoryName cache, "*.tmp")))

/// A file's stamp samples a bounded part of it: its size, each end and sixteen regions spread over
/// the rest. A byte changed in any of them changes the sample, a byte outside all of them does not
/// (the documented limit), and files up to 3 MiB are read whole.
[<Fact>]
let ``the sampled content sees the ends and regions spread over a file`` () =
    inTempDirectory (fun dir ->
        let path = Path.Combine(dir, "big.gguf")
        let mib = 1 <<< 20
        let size = 8 * mib
        let content = bytesOf 5 size
        File.WriteAllBytes(path, content)
        let before = FileStamp.SampleOf path
        Assert.Equal(before, FileStamp.SampleOf path)
        let spread = 64 <<< 10
        let regionAt (k: int) = int (int64 (size - spread) * int64 k / 15L)
        let flipped (at: int) =
            let edited = Array.copy content
            edited.[at] <- edited.[at] ^^^ 1uy
            File.WriteAllBytes(path, edited)
            FileStamp.SampleOf path
        // The first MiB, the last MiB outside the last spread region, a spread region.
        for at in [ 100; size - spread - 1000; regionAt 7 + 5 ] do
            Assert.NotEqual(before, flipped at)
        // Between two spread regions, past the first MiB: not sampled.
        Assert.Equal(before, flipped (regionAt 7 + spread + 1000))
        // Read whole up to 3 MiB (the ends and the regions together); sampled past it.
        for length, expectWhole in [ 0, true; 3 * mib, true; 3 * mib + 1, false ] do
            let file = Path.Combine(dir, $"f%d{length}.gguf")
            let bytes = bytesOf length length
            File.WriteAllBytes(file, bytes)
            let s0 = FileStamp.SampleOf file
            if length > 0 then
                // The middle byte lies between the spread regions of a sampled file.
                let at = length / 2 + spread / 2
                bytes.[at] <- bytes.[at] ^^^ 1uy
                File.WriteAllBytes(file, bytes)
                Assert.Equal(expectWhole, s0 <> FileStamp.SampleOf file)
            else Assert.Equal(s0, FileStamp.SampleOf file))

/// The cache keeps paths exactly, as UTF-16 code units: a path with a lone surrogate or any script
/// reads back as itself, and a path that differs in one unit, a size or a time does not match.
[<Fact>]
let ``cached paths are kept exactly, lone surrogates and every script included`` () =
    let fp: Fingerprint = { High = 0x0123456789abcdefUL; Low = 0xfedcba9876543210UL }
    // Built at run time: the compiler turns a lone surrogate in a literal into U+FFFD.
    let unit (code: int) = string (char code)
    for path in [ "/m/model.gguf"; "/m/" + unit 0xD800 + "lone.gguf"; "/m/lone" + unit 0xDFFF; "/m/\u4f60\u597d\u00e9\U0001F600.gguf"; "" ] do
        let stamps = [| struct (path, 123L, 456L); struct ("/m/other", 0L, -1L) |]
        let bytes = ModelFingerprints.encode stamps sampled fp
        Assert.Equal(ValueSome fp, ModelFingerprints.tryDecode bytes stamps sampled)
        for other in [ path + "x"; (if path.Length > 0 then path.Substring(0, path.Length - 1) else "y") ] do
            Assert.Equal(ValueNone, ModelFingerprints.tryDecode bytes [| struct (other, 123L, 456L); struct ("/m/other", 0L, -1L) |] sampled)
        Assert.Equal(ValueNone, ModelFingerprints.tryDecode bytes [| struct (path, 124L, 456L); struct ("/m/other", 0L, -1L) |] sampled)
        Assert.Equal(ValueNone, ModelFingerprints.tryDecode bytes [| struct (path, 123L, 456L) |] sampled)
    // Two lone surrogates that a lenient UTF-8 would both turn into U+FFFD stay apart, in the
    // record and in the cache file's name.
    let a, b = "/m/" + unit 0xD800, "/m/" + unit 0xD801
    Assert.NotEqual<string>(a, b)
    let bytes = ModelFingerprints.encode [| struct (a, 1L, 1L) |] sampled fp
    Assert.Equal(ValueSome fp, ModelFingerprints.tryDecode bytes [| struct (a, 1L, 1L) |] sampled)
    Assert.Equal(ValueNone, ModelFingerprints.tryDecode bytes [| struct (b, 1L, 1L) |] sampled)
    Assert.NotEqual<string>(ModelFingerprints.cachePath "root" [| a |], ModelFingerprints.cachePath "root" [| b |])

/// Cache files forged with a valid CRC-32 (damage the checksum cannot see): counts that overrun,
/// fall short or are huge, another file count, a byte too many or too few, and a body too short
/// for any field are misses, never an exception or a fingerprint.
[<Fact>]
let ``forged cache files with a valid checksum are misses`` () =
    let fp: Fingerprint = { High = 1UL; Low = 2UL }
    let path = "/m/model.gguf"
    let stamps = [| struct (path, 10L, 20L) |]
    let good = ModelFingerprints.encode stamps sampled fp
    Assert.Equal(ValueSome fp, ModelFingerprints.tryDecode good stamps sampled)
    // Another sampled content is a miss.
    Assert.Equal(ValueNone, ModelFingerprints.tryDecode good stamps { sampled with Low = 10UL })
    /// The body edited, then sealed again with its CRC-32.
    let reseal (edit: ResizeArray<byte> -> unit) =
        let body = ResizeArray<byte>(good.[.. good.Length - 5])
        edit body
        let bytes = Array.append (body.ToArray()) (Array.zeroCreate 4)
        Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(
            Span(bytes, bytes.Length - 4, 4), IO.Hashing.Crc32.HashToUInt32(ReadOnlySpan(bytes, 0, bytes.Length - 4)))
        bytes
    let setU32 (at: int) (value: uint32) (body: ResizeArray<byte>) =
        let b = BitConverter.GetBytes value
        if not BitConverter.IsLittleEndian then Array.Reverse b
        for k in 0 .. 3 do body.[at + k] <- b.[k]
    let cases =
        [ "a huge unit count", reseal (setU32 12 UInt32.MaxValue)
          "one unit more", reseal (setU32 12 (uint32 path.Length + 1u))
          "one unit fewer", reseal (setU32 12 (uint32 path.Length - 1u))
          "another file count", reseal (setU32 8 2u)
          "a byte too many", reseal (fun b -> b.Insert(b.Count - 16, 0uy))
          "a byte too few", reseal (fun b -> b.RemoveAt(b.Count - 17))
          "a body too short", reseal (fun b -> b.RemoveRange(12, b.Count - 12)) ]
    for name, bytes in cases do
        let decoded = Record.Exception(fun () -> Assert.Equal(ValueNone, ModelFingerprints.tryDecode bytes stamps sampled))
        Assert.True(isNull decoded, $"%s{name}: %A{decoded}")
    // The stamps' own count matched to the forged one: the bounds, not the count, refuse it.
    let longer = [| struct (path + "x", 10L, 20L) |]
    Assert.Equal(ValueNone, ModelFingerprints.tryDecode (reseal (setU32 12 (uint32 path.Length + 1u))) longer sampled)
    // A path forged to match every byte up to the end of the file and one unit past it: only the
    // bounds stop the comparison from reading past the array.
    let units = (good.Length - 16) / 2 + 1
    let forged = reseal (setU32 12 (uint32 units))
    let chars = Array.init units (fun k -> if 16 + 2 * k + 1 < forged.Length then char (int forged.[16 + 2 * k] ||| (int forged.[17 + 2 * k] <<< 8)) else 'x')
    let overrun = Record.Exception(fun () -> Assert.Equal(ValueNone, ModelFingerprints.tryDecode forged [| struct (String chars, 10L, 20L) |] sampled))
    Assert.True(isNull overrun, $"%A{overrun}")
    // Units that differ only in their high byte are other paths.
    let wide = ModelFingerprints.encode [| struct ("/m/\u0141", 1L, 1L) |] sampled fp
    Assert.Equal(ValueNone, ModelFingerprints.tryDecode wide [| struct ("/m/A", 1L, 1L) |] sampled)

[<Fact>]
let ``damaged or unwritable cache files never give a wrong fingerprint`` () =
    inTempDirectory (fun dir ->
        let root = Path.Combine(dir, "root")
        let f = Path.Combine(dir, "model.gguf")
        File.WriteAllBytes(f, bytesOf 7 5000)
        let expected = Fingerprint.ofFiles [| f |] 1
        let cache = ModelFingerprints.cachePath root [| f |]
        Assert.Equal(expected, get root [| f |] 1)
        let good = File.ReadAllBytes cache
        // Every single-bit change of the cache file, every cut, and garbage: recomputed right.
        for i in 0 .. good.Length * 8 - 1 do
            let b = Array.copy good
            b.[i / 8] <- b.[i / 8] ^^^ (1uy <<< (i % 8))
            File.WriteAllBytes(cache, b)
            Assert.Equal(expected, get root [| f |] 1)
        for cut in 0 .. good.Length - 1 do
            File.WriteAllBytes(cache, good.[.. cut - 1])
            Assert.Equal(expected, get root [| f |] 1)
        // A directory where the cache file goes: computed every time, never an error.
        File.Delete cache
        Directory.CreateDirectory cache |> ignore
        Assert.Equal(expected, get root [| f |] 1)
        Assert.Empty(Directory.GetFiles(Path.GetDirectoryName cache, "*.tmp"))
        // A missing model file is an error, not a cached answer.
        Assert.ThrowsAny<IOException>(fun () -> get root [| Path.Combine(dir, "absent.gguf") |] 1 |> ignore) |> ignore)

[<Fact>]
let ``files changed since loading are refused, never fingerprinted as the loaded content`` () =
    inTempDirectory (fun dir ->
        let root = Path.Combine(dir, "root")
        let f = Path.Combine(dir, "model.gguf")
        File.WriteAllBytes(f, bytesOf 9 4000)
        let loaded = [| FileStamp.Of f |]
        let expected = ModelFingerprints.get root [| f |] loaded 2
        Assert.Equal(Fingerprint.ofFiles [| f |] 1, expected)
        // Replaced after loading (another size, then the same size with another time).
        File.WriteAllBytes(f, bytesOf 10 4001)
        Assert.Throws<IOException>(fun () -> ModelFingerprints.get root [| f |] loaded 2 |> ignore) |> ignore
        File.WriteAllBytes(f, bytesOf 10 4000)
        File.SetLastWriteTimeUtc(f, DateTime(2030, 1, 1, 0, 0, 0, DateTimeKind.Utc))
        Assert.Throws<IOException>(fun () -> ModelFingerprints.get root [| f |] loaded 2 |> ignore) |> ignore
        // The same size and the loaded time, other bytes (weights quantized again in place, the
        // time kept): refused too, the cache entry of the loaded content notwithstanding.
        File.SetLastWriteTimeUtc(f, DateTime(loaded.[0].WriteTicks, DateTimeKind.Utc))
        Assert.Equal(loaded.[0].Size, FileInfo(f).Length)
        Assert.Throws<IOException>(fun () -> ModelFingerprints.get root [| f |] loaded 2 |> ignore) |> ignore
        Assert.Throws<ArgumentException>(fun () -> ModelFingerprints.get root [| f; f |] loaded 2 |> ignore) |> ignore)
