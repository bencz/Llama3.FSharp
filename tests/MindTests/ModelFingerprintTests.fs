/// The cache of model fingerprints under the host root: computed once, recomputed when a file's
/// path, size or modification time changes, robust to damaged or unwritable cache files.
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
        let others = Path.Combine(root, ModelFingerprints.DirectoryName, "other.fp.0123abcd.tmp")
        Directory.CreateDirectory(Path.GetDirectoryName leftover) |> ignore
        File.WriteAllBytes(leftover, [| 1uy |])
        File.WriteAllBytes(others, [| 1uy |])
        Assert.Equal(expected, get root files 4)
        Assert.False(File.Exists leftover)
        Assert.True(File.Exists others)
        File.Delete others
        Assert.True(File.Exists cache)
        Assert.Equal(Path.Combine(root, ModelFingerprints.DirectoryName), Path.GetDirectoryName cache)
        // From the cache: a forged cached value proves the files were not read again.
        let stamp (p: string) = struct (Path.GetFullPath p, FileInfo(p).Length, FileInfo(p).LastWriteTimeUtc.Ticks)
        let forged = { High = 1UL; Low = 2UL }
        File.WriteAllBytes(cache, ModelFingerprints.encode [| stamp a; stamp b |] forged)
        Assert.Equal(forged, get root files 4)
        // Same size and time, other bytes: the cache trusts the file system (documented).
        let time = File.GetLastWriteTimeUtc b
        File.WriteAllBytes(b, bytesOf 3 30000)
        File.SetLastWriteTimeUtc(b, time)
        Assert.Equal(forged, get root files 4)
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
        Assert.Throws<ArgumentException>(fun () -> ModelFingerprints.get root [| f; f |] loaded 2 |> ignore) |> ignore)
