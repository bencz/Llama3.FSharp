/// Fingerprints: file contents (tree hash over leaves, order, framing, every byte), GGUF tokenizer
/// metadata (what counts and what does not), models as loaded, and the pinned definition.
module Llama3.Tests.FingerprintTests

open System
open System.Collections.Generic
open System.IO
open Xunit
open Llama3.Core
open Llama3.Tests.TestSupport
open Llama3.Tests.GgufWriter

let private inTempDirectory (f: string -> unit) =
    let dir = Directory.CreateTempSubdirectory("llama3-fingerprint-").FullName
    try f dir
    finally Directory.Delete(dir, true)

let private bytesOf (seed: int) (size: int) =
    let rng = Random seed
    let b = Array.zeroCreate<byte> size
    rng.NextBytes b
    b

[<Fact>]
let ``file fingerprints depend on contents and order only, at every byte and leaf boundary`` () =
    inTempDirectory (fun dir ->
        let write (name: string) (bytes: byte[]) =
            let p = Path.Combine(dir, name)
            File.WriteAllBytes(p, bytes)
            p
        let a = write "a" (bytesOf 1 1000)
        let empty = write "empty" [||]
        let c = write "c" (bytesOf 3 5000)
        let a2 = write "other-name-for-a" (File.ReadAllBytes a)
        let leaf = 64L
        let fp (paths: string[]) = Fingerprint.ofFilesWith leaf paths 4
        Assert.Equal(fp [| a; c |], fp [| a2; c |])
        // Parallelism and leaf scheduling do not change the result.
        for p in [ 1; 2; 3; 16 ] do
            Assert.Equal(fp [| a; empty; c |], Fingerprint.ofFilesWith leaf [| a; empty; c |] p)
        // Order, framing and emptiness count.
        let joined = write "joined" (Array.append (File.ReadAllBytes a) (File.ReadAllBytes c))
        let distinct =
            [ fp [| a; c |]; fp [| c; a |]; fp [| joined |]; fp [| a |]; fp [| a; empty |]; fp [| empty; a |]; fp [||]; fp [| empty |] ]
        Assert.Equal(distinct.Length, distinct |> List.distinct |> List.length)
        // Every byte of every leaf, the first and last of each leaf included.
        let original = File.ReadAllBytes c
        let baseline = fp [| c |]
        let seen = HashSet<Fingerprint>([ baseline ])
        for i in 0 .. original.Length - 1 do
            let changed = Array.copy original
            changed.[i] <- changed.[i] ^^^ 0x01uy
            File.WriteAllBytes(c, changed)
            Assert.True(seen.Add(fp [| c |]), $"byte %d{i}")
        File.WriteAllBytes(c, original)
        Assert.Equal(baseline, fp [| c |])
        // Cut by one byte, or one zero added; exact multiples of the leaf, and one byte past them.
        File.WriteAllBytes(c, original.[.. original.Length - 2])
        Assert.True(seen.Add(fp [| c |]))
        File.WriteAllBytes(c, Array.append original [| 0uy |])
        Assert.True(seen.Add(fp [| c |]))
        for size in [ 1; 63; 64; 65; 128; 129; 4096 ] do
            let f = write $"s%d{size}" (bytesOf size size)
            Assert.True(seen.Add(fp [| f |]), $"size %d{size}")
            Assert.Equal(fp [| f |], Fingerprint.ofFilesWith leaf [| f |] 1)
        // Leaves of another size give another tree over the same bytes.
        Assert.NotEqual(fp [| a |], Fingerprint.ofFilesWith 128L [| a |] 1)
        Assert.Throws<ArgumentOutOfRangeException>(fun () -> Fingerprint.ofFilesWith 0L [| a |] 1 |> ignore) |> ignore
        Assert.Throws<ArgumentOutOfRangeException>(fun () -> Fingerprint.ofFiles [| a |] 0 |> ignore) |> ignore)

let private tokenizerMetadata () =
    let d = Dictionary<string, GgufValue>()
    d.["general.name"] <- GString "modelo"
    d.["general.architecture"] <- GString "qwen3"
    d.["tokenizer.ggml.model"] <- GString "gpt2"
    d.["tokenizer.ggml.pre"] <- GString "qwen2"
    d.["tokenizer.ggml.tokens"] <- GStringArray [| "a"; "b"; "ab"; "\u00e7\u00e3o"; "\u4f60\u597d" |]
    d.["tokenizer.ggml.token_type"] <- GIntArray [| 1L; 1L; 1L; 1L; 3L |]
    d.["tokenizer.ggml.merges"] <- GStringArray [| "a b" |]
    d.["tokenizer.ggml.eos_token_id"] <- GUInt 4UL
    d.["tokenizer.ggml.add_bos_token"] <- GBool false
    d.["tokenizer.chat_template"] <- GString "{{ messages }}"
    d

[<Fact>]
let ``the definition is pinned`` () =
    // Caches on disk are named by these values: a change here orphans every cache.
    Assert.Equal("60ce7360bed29c3aa49ab51583889c56", string (Fingerprint.ofBytes "llama3.test" (ReadOnlySpan "abc"B)))
    inTempDirectory (fun dir ->
        let a = Path.Combine(dir, "a")
        File.WriteAllBytes(a, Array.init 1000 byte)
        Assert.Equal("99b8e42ce7f17e744df44f728dd1292a", string (Fingerprint.ofFiles [| a |] 1)))
    Assert.Equal("8cdabc4ff5d5b158eff57cd22034e731", string (Fingerprint.ofGgufTokenizer (tokenizerMetadata ())))
    inTempDirectory (fun dir ->
        // Several files and several leaves each.
        let paths = [| for i in 0 .. 2 -> Path.Combine(dir, $"p%d{i}") |]
        paths |> Array.iteri (fun i p -> File.WriteAllBytes(p, Array.init (300 + 77 * i) (fun k -> byte (k * 7 + i))))
        Assert.Equal("b67102e7a5e18f07d28e930408e055db", string (Fingerprint.ofFilesWith 64L paths 3)))
    Assert.Equal("c554ec06d7968e4ddda11880a0486185", string (Fingerprint.ofLlama2cTokenizer (ReadOnlySpan "tok"B) 7))

[<Fact>]
let ``a tokenizer fingerprint covers every tokenizer key and nothing else`` () =
    let fp (d: Dictionary<string, GgufValue>) = Fingerprint.ofGgufTokenizer d
    let baseline = fp (tokenizerMetadata ())
    let same (name: string) (change: Dictionary<string, GgufValue> -> unit) =
        let d = tokenizerMetadata ()
        change d
        Assert.True((baseline = fp d), name)
    let different (name: string) (change: Dictionary<string, GgufValue> -> unit) =
        let d = tokenizerMetadata ()
        change d
        Assert.False((baseline = fp d), name)
    same "chat template" (fun d -> d.["tokenizer.chat_template"] <- GString "{{ other }}")
    same "named chat template" (fun d -> d.["tokenizer.chat_template.tool_use"] <- GString "x")
    same "no chat template" (fun d -> d.Remove "tokenizer.chat_template" |> ignore)
    same "model name" (fun d -> d.["general.name"] <- GString "outro")
    same "weights key" (fun d -> d.["qwen3.block_count"] <- GUInt 28UL)
    same "insertion order" (fun d ->
        let pairs = d |> Seq.toArray |> Array.rev
        d.Clear()
        for KeyValue(k, v) in pairs do d.[k] <- v)
    different "a token's text" (fun d -> d.["tokenizer.ggml.tokens"] <- GStringArray [| "a"; "b"; "ab"; "\u00e7ao"; "\u4f60\u597d" |])
    different "token boundaries" (fun d -> d.["tokenizer.ggml.tokens"] <- GStringArray [| "a"; "bab"; ""; "\u00e7\u00e3o"; "\u4f60\u597d" |])
    different "a token type" (fun d -> d.["tokenizer.ggml.token_type"] <- GIntArray [| 1L; 1L; 1L; 1L; 4L |])
    different "merges" (fun d -> d.["tokenizer.ggml.merges"] <- GStringArray [| "a b"; "ab ab" |])
    different "pre-tokenizer" (fun d -> d.["tokenizer.ggml.pre"] <- GString "llama-bpe")
    different "a special id" (fun d -> d.["tokenizer.ggml.eos_token_id"] <- GUInt 3UL)
    different "a value's type" (fun d -> d.["tokenizer.ggml.eos_token_id"] <- GInt 4L)
    different "a flag" (fun d -> d.["tokenizer.ggml.add_bos_token"] <- GBool true)
    different "a new key" (fun d -> d.["tokenizer.ggml.padding_token_id"] <- GUInt 0UL)
    different "a removed key" (fun d -> d.Remove "tokenizer.ggml.merges" |> ignore)
    different "a key near the template" (fun d -> d.["tokenizer.chat_templates"] <- GString "x")

[<Fact>]
let ``loaded models carry their files and a tokenizer fingerprint shared by models that tokenize alike`` () =
    inTempDirectory (fun dir ->
        let load (path: string) = ModelLoader.load path None { LoadOptions.Default with UseMmap = false; Populate = false }
        let first = writeModel dir "one" (ReferenceModel.synthetic 3 GgmlType.Q8_0 false) 1
        let other = writeModel dir "other" (ReferenceModel.synthetic 9 GgmlType.Q8_0 false) 3
        let a = load first
        let b = load other
        Assert.Equal<string[]>([| Path.GetFullPath first |], a.SourceFiles)
        Assert.Equal(3, b.SourceFiles.Length)
        Assert.All(b.SourceFiles, fun f -> Assert.True(Path.IsPathRooted f && File.Exists f))
        // Same vocabulary, different weights: one tokenizer fingerprint, two model fingerprints.
        Assert.Equal(a.TokenizerFingerprint, b.TokenizerFingerprint)
        Assert.NotEqual(Fingerprint.ofFiles a.SourceFiles 2, Fingerprint.ofFiles b.SourceFiles 2)
        let gguf = GgufFile.Open first
        Assert.Equal(Fingerprint.ofGgufTokenizer gguf.Metadata, a.TokenizerFingerprint)
        // The llama2.c checkpoint: its two files, and its tokenizer file's bytes.
        let stories = ModelLoader.load storiesModel (Some storiesTokenizer) LoadOptions.Default
        Assert.Equal<string[]>([| Path.GetFullPath storiesModel; Path.GetFullPath storiesTokenizer |], stories.SourceFiles)
        Assert.Equal(Fingerprint.ofLlama2cTokenizer (ReadOnlySpan(File.ReadAllBytes storiesTokenizer)) 32000, stories.TokenizerFingerprint)
        Assert.Equal(2, stories.SourceStamps.Length)
        Assert.Equal(FileStamp.Of storiesModel, stories.SourceStamps.[0])
        Assert.Equal<FileStamp[]>(b.SourceFiles |> Array.map FileStamp.Of, b.SourceStamps)
        // The same tokenizer file read for another vocabulary size tokenizes differently.
        let bytes = File.ReadAllBytes storiesTokenizer
        Assert.NotEqual(Fingerprint.ofLlama2cTokenizer (ReadOnlySpan bytes) 32000, Fingerprint.ofLlama2cTokenizer (ReadOnlySpan bytes) 31999)
        let small = SentencePieceTokenizer.Parse(bytes, 300) :> ITokenizer
        let full = SentencePieceTokenizer.Parse(bytes, 32000) :> ITokenizer
        Assert.NotEqual<int[]>(full.Encode "hello world", small.Encode "hello world")
        Assert.NotEqual(stories.TokenizerFingerprint, a.TokenizerFingerprint)
        for r in stories.Resources do r.Dispose())

[<Fact>]
let ``fingerprints print and parse as 32 hex digits`` () =
    let rng = Random 8
    for _ in 1 .. 1000 do
        let f = { High = uint64 (rng.NextInt64()) ^^^ (uint64 (rng.Next()) <<< 63); Low = uint64 (rng.NextInt64()) }
        let text = string f
        Assert.Equal(32, text.Length)
        Assert.Equal(ValueSome f, Fingerprint.TryParse text)
        let bytes = Array.zeroCreate<byte> 16
        f.WriteTo(Span bytes)
        Assert.Equal(f, Fingerprint.Read(ReadOnlySpan bytes))
    for bad in [ null; ""; "0"; String('0', 31); String('0', 33); String('g', 32); "+" + String('0', 31) ] do
        Assert.Equal(ValueNone, Fingerprint.TryParse bad)

[<Fact>]
let ``a file that shrinks while it is fingerprinted raises IOException, never a wrapper`` () =
    inTempDirectory (fun dir ->
        let f = Path.Combine(dir, "shrinking")
        let bytes = bytesOf 5 (8 <<< 20)
        // Either the hash finishes before the cut, or it sees the cut: as an IOException.
        for round in 1 .. 20 do
            File.WriteAllBytes(f, bytes)
            use cut = new System.Threading.Tasks.Task(fun () ->
                System.Threading.Thread.Sleep(round % 4)
                use s = new FileStream(f, FileMode.Open, FileAccess.Write, FileShare.ReadWrite)
                s.SetLength 4096L)
            cut.Start()
            try
                Fingerprint.ofFilesWith 4096L [| f |] 4 |> ignore
            with
            | :? IOException -> ()
            | ex -> failwith $"round %d{round}: %s{ex.GetType().Name}"
            cut.Wait())
