/// The encoder path: the CPU backend's LayerNorm, GELU and dense attention (row-wise jobs on the
/// worker pool, equal for every thread count, blind to rows past the step); the unigram tokenizer
/// (llama.cpp's space rules, the best segmentation as an exhaustive search finds it, user-defined
/// pieces, a precompiled character map built here, damaged maps and unreadable vocabularies); and
/// the encoder against the float64 reference, with truncation, buffer reuse, concurrency, disposal
/// and the files it refuses.
module Llama3.Tests.EncoderTests

open System
open System.Collections.Generic
open System.IO
open System.Text
open System.Threading.Tasks
open Xunit
open Llama3
open Llama3.Core
open Llama3.Backend.Cpu
open Llama3.Simd
open Llama3.Tests.GgufWriter
open Llama3.Tests.SyntheticEncoder

let private inTemp f = Llama3.Tests.TestFiles.inTempDirectory "llama3-encoder-" f

let private isa = CpuIsa.Portable

// ------------------------------------------------------------------------------------------------
// Backend kernels
// ------------------------------------------------------------------------------------------------

let private cpu (threads: int) = new CpuBackend({ CpuOptions.Default with Threads = threads; QuantizedActivations = false; Isa = Some isa })

let private upload (compute: IComputeBackend) (rows: int) (cols: int) (data: float32[]) =
    let b = compute.Allocate(rows, cols)
    compute.Upload(data, b, rows)
    b

let private download (compute: IComputeBackend) (b: IBuffer) (rows: int) =
    let a = Array.zeroCreate<float32> (rows * b.Columns)
    compute.Download(b, a, rows)
    a

let private vectorWeight (compute: IComputeBackend) (values: float32[]) =
    compute.LoadWeight(HostTensor.OfSingles("v", [| int64 values.Length |], ReadOnlySpan values))

[<Fact>]
let ``LayerNorm and GELU on the pool are the row kernels, for every thread count, and leave later rows alone`` () =
    let rng = Random 21
    let cols = 1031
    for rows in [ 1; 2; 37; 300 ] do
        let x = Array.init ((rows + 3) * cols) (fun _ -> float32 (rng.NextDouble() * 8.0 - 4.0))
        let w = Array.init cols (fun _ -> float32 (rng.NextDouble() + 0.5))
        let b = Array.init cols (fun _ -> float32 (rng.NextDouble() - 0.5))
        let results =
            [ for threads in [ 1; 4 ] ->
                use backend = cpu threads
                let compute = backend :> IComputeBackend
                let input = upload compute (rows + 3) cols x
                let output = upload compute (rows + 3) cols (Array.create ((rows + 3) * cols) 7.0f)
                backend.LayerNorm(output, input, rows, vectorWeight compute w, vectorWeight compute b, 1e-5f)
                let normalized = download compute output (rows + 3)
                backend.Gelu(input, rows)
                normalized, download compute input (rows + 3) ]
        let normalized, activated = results.[0]
        for threads, (n, a) in List.zip [ 1; 4 ] results do
            TestSupport.assertSameBits $"%d{rows} rows, layer norm: %d{threads} threads against one" normalized n
            TestSupport.assertSameBits $"%d{rows} rows, gelu: %d{threads} threads against one" activated a
        for t in 0 .. rows - 1 do
            let expected = Array.zeroCreate<float32> cols
            (SimdKernels.forIsa isa).LayerNorm(Span expected, ReadOnlySpan(x, t * cols, cols), ReadOnlySpan w, ReadOnlySpan b, 1e-5f)
            TestSupport.assertSameBits $"layer norm row %d{t}" expected (Array.sub normalized (t * cols) cols)
            let gelu = Array.sub x (t * cols) cols
            (SimdKernels.forIsa isa).Gelu(Span gelu)
            TestSupport.assertSameBits $"gelu row %d{t}" gelu (Array.sub activated (t * cols) cols)
        for t in rows .. rows + 2 do
            Assert.True(Array.sub normalized (t * cols) cols |> Array.forall ((=) 7.0f))
            TestSupport.assertSameBits $"row %d{t} past the rows" (Array.sub x (t * cols) cols) (Array.sub activated (t * cols) cols)

let private referenceAttention (q: float32[]) (k: float32[]) (v: float32[]) (cols: int) (rows: int) (heads: int) (headDim: int) =
    Array.init rows (fun t ->
        Array.init (heads * headDim) (fun hd ->
            let h = hd / headDim
            let d = hd % headDim
            let scores =
                Array.init rows (fun j ->
                    let mutable s = 0.0
                    for e in 0 .. headDim - 1 do s <- s + float q.[t * cols + h * headDim + e] * float k.[j * cols + h * headDim + e]
                    s / sqrt (float headDim))
            let top = Array.max scores
            let ex = scores |> Array.map (fun s -> exp (s - top))
            let total = Array.sum ex
            Array.fold2 (fun acc e j -> acc + e / total * float v.[j * cols + h * headDim + d]) 0.0 ex [| 0 .. rows - 1 |]))

[<Fact>]
let ``dense attention matches float64, ignores rows past the step and is equal for every thread count`` () =
    let rng = Random 8
    let heads, headDim = 3, 8
    let cols = heads * headDim + 5
    // 97 rows pass the parallel threshold of one and three threads (97^2 * 24 multiply-adds), so
    // the pool runs the transposing and the block jobs.
    for rows in [ 1; 5; 33; 97 ] do
        for sharp in [ 1.0; 60.0 ] do
            let fill () =
                Array.init ((rows + 4) * cols) (fun i ->
                    // Rows past the step hold values that would poison any read of them.
                    if i >= rows * cols then (if i % 2 = 0 then nanf else 1e30f) else float32 ((rng.NextDouble() - 0.5) * sharp))
            let q, k, v = fill (), fill (), fill ()
            let outputs =
                [ for threads in [ 1; 3 ] ->
                    use backend = cpu threads
                    let compute = backend :> IComputeBackend
                    let output = upload compute (rows + 4) cols (Array.create ((rows + 4) * cols) 5.0f)
                    backend.DenseAttention(output, upload compute (rows + 4) cols q, upload compute (rows + 4) cols k, upload compute (rows + 4) cols v, rows, heads, headDim)
                    download compute output (rows + 4) ]
            Assert.True((outputs.[0] = outputs.[1]), "thread counts differ")
            let expected = referenceAttention q k v cols rows heads headDim
            let out = outputs.[0]
            // A score summed in single precision is off by up to headDim ulps of the sum of its
            // |q k| terms; the softmax turns a score error d into a weight error of about 2d.
            let scoreError =
                [ for t in 0 .. rows - 1 do
                    for j in 0 .. rows - 1 do
                        for h in 0 .. heads - 1 do
                            let mutable s = 0.0
                            for e in h * headDim .. (h + 1) * headDim - 1 do s <- s + abs (float q.[t * cols + e] * float k.[j * cols + e])
                            yield float headDim * 6e-8 * s / sqrt (float headDim) ] |> List.max
            let largestValue = [ for i in 0 .. rows * cols - 1 -> abs (float v.[i]) ] |> List.max
            for t in 0 .. rows - 1 do
                for i in 0 .. heads * headDim - 1 do
                    let e = expected.[t].[i]
                    let bound = 2e-6 * (abs e + 1.0) + 2.0 * scoreError * largestValue
                    Assert.True(abs (float out.[t * cols + i] - e) <= bound, $"rows %d{rows} sharp %g{sharp} [%d{t},%d{i}]: %g{out.[t * cols + i]} vs %g{e} (bound %g{bound})")
                // Columns past the heads are not written.
                for i in heads * headDim .. cols - 1 do Assert.Equal(5.0f, out.[t * cols + i])
            for i in rows * cols .. out.Length - 1 do Assert.Equal(5.0f, out.[i])

[<Fact>]
let ``dense attention reuses its key buffer across longer and shorter steps`` () =
    let rng = Random 9
    let heads, headDim = 2, 16
    let cols = heads * headDim
    use backend = cpu 3
    let compute = backend :> IComputeBackend
    let run (rows: int) (q: float32[]) (k: float32[]) (v: float32[]) =
        let output = compute.Allocate(rows, cols)
        backend.DenseAttention(output, upload compute rows cols q, upload compute rows cols k, upload compute rows cols v, rows, heads, headDim)
        download compute output rows
    let data rows = Array.init (rows * cols) (fun _ -> float32 (rng.NextDouble() - 0.5))
    let q1, k1, v1 = data 120, data 120, data 120
    let q2, k2, v2 = data 5, data 5, data 5
    let first = run 120 q1 k1 v1
    let short = run 5 q2 k2 v2
    let again = run 120 q1 k1 v1
    TestSupport.assertSameBits "again" first again
    use fresh = cpu 3
    let freshCompute = fresh :> IComputeBackend
    let output = freshCompute.Allocate(5, cols)
    fresh.DenseAttention(output, upload freshCompute 5 cols q2, upload freshCompute 5 cols k2, upload freshCompute 5 cols v2, 5, heads, headDim)
    TestSupport.assertSameBits "short" (download freshCompute output 5) short

[<Fact>]
let ``the encoder kernels check their shapes`` () =
    use backend = cpu 2
    let compute = backend :> IComputeBackend
    let a = compute.Allocate(4, 16)
    let narrow = compute.Allocate(4, 8)
    let w = vectorWeight compute (Array.create 16 1.0f)
    Assert.Throws<ArgumentOutOfRangeException>(fun () -> backend.LayerNorm(a, a, 5, w, w, 1e-5f)) |> ignore
    Assert.Throws<ArgumentException>(fun () -> backend.LayerNorm(narrow, a, 2, w, w, 1e-5f)) |> ignore
    Assert.Throws<ArgumentException>(fun () -> backend.LayerNorm(a, a, 2, vectorWeight compute (Array.create 8 1.0f), w, 1e-5f)) |> ignore
    Assert.Throws<ArgumentOutOfRangeException>(fun () -> backend.Gelu(a, -1)) |> ignore
    Assert.Throws<ArgumentException>(fun () -> backend.DenseAttention(a, a, narrow, a, 2, 2, 8)) |> ignore
    Assert.Throws<ArgumentOutOfRangeException>(fun () -> backend.DenseAttention(a, a, a, a, 6, 2, 8)) |> ignore
    // Zero rows do nothing.
    backend.LayerNorm(a, a, 0, w, w, 1e-5f)
    backend.Gelu(a, 0)

/// Element-wise weights are F32 values of the weight's own rows: a weight of another type is
/// refused, and a weight sliced from a larger tensor reads only its rows.
[<Fact>]
let ``element-wise weights are the F32 rows of the weight`` () =
    use backend = cpu 1
    let compute = backend :> IComputeBackend
    let x = compute.Allocate(1, 32)
    let out = compute.Allocate(1, 32)
    compute.Upload(Array.init 32 (fun i -> float32 (i + 1)), x, 1)
    use quantized = compute.LoadWeight(Llama3.Tests.TestSupport.randomTensor (Random 3) GgmlType.Q8_0 1 32)
    Assert.Throws<ArgumentException>(fun () -> compute.RmsNorm(out, x, 1, quantized, 1e-6f)) |> ignore
    // Two rows of 32: the slice of the second row scales by 2, the first by 1.
    use both = compute.LoadWeight(HostTensor.OfSingles("w", [| 32L; 2L |], ReadOnlySpan(Array.init 64 (fun i -> if i < 32 then 1.0f else 2.0f))))
    use second = compute.SliceRows(both, 1, 1)
    use first = compute.SliceRows(both, 0, 1)
    let read (w: IWeight) =
        compute.RmsNorm(out, x, 1, w, 1e-6f)
        let host = Array.zeroCreate<float32> 32
        compute.Download(out, host, 1)
        host
    let one = read first
    let two = read second
    Assert.True(Array.forall2 (fun (a: float32) b -> b = 2.0f * a) one two, $"%A{one} vs %A{two}")

// ------------------------------------------------------------------------------------------------
// Unigram tokenizer
// ------------------------------------------------------------------------------------------------

let private tokenizerIn (dir: string) (name: string) (metadata: (string * MetaValue) list) =
    let path = Path.Combine(dir, $"%s{name}.gguf")
    writeFile path metadata []
    UnigramTokenizer.FromGguf(GgufFile.Open path)

let private small =
    [| piece "<unk>" 0.0f TokenKind.Unknown
       piece "\u2581" -2.0f TokenKind.Normal
       piece "a" -1.0f TokenKind.Normal
       piece "b" -1.0f TokenKind.Normal |]

let private text (bytes: byte[]) = Encoding.UTF8.GetString bytes

[<Fact>]
let ``spaces follow llama.cpp's normalizer: the prefix once, every space escaped unless merged`` () =
    inTemp (fun dir ->
        let cases =
            [ true, false, "  a  b ", "\u2581\u2581\u2581a\u2581\u2581b\u2581"
              true, true, "  a  b ", "\u2581a\u2581b"
              false, false, "  a  b ", "\u2581\u2581a\u2581\u2581b\u2581"
              false, true, "  a  b ", "\u2581a\u2581b"
              true, false, "ab", "\u2581ab"
              false, false, "ab", "ab"
              true, false, "   ", "\u2581\u2581\u2581"
              true, true, "   ", ""
              true, true, "", "" ]
        for prefix, merge, input, expected in cases do
            let t = tokenizerIn dir $"s%b{prefix}%b{merge}" (unigramMetadata small 0 None None prefix merge None)
            Assert.Equal(expected, text (t.Normalize input)))

/// Every segmentation of the normalized bytes into pieces (or the unknown token for a code point
/// no piece equals), its score summed left to right as the Viterbi pass sums it.
let private bestByExhaustion (pieces: Piece[]) (unknown: int) (normalized: byte[]) =
    let utf8Length (b: byte) = if b < 0x80uy then 1 elif b >= 0xF0uy then 4 elif b >= 0xE0uy then 3 elif b >= 0xC0uy then 2 else 1
    let bytesOf = pieces |> Array.map (fun p -> utf8 p.Text)
    let lowest = pieces |> Array.filter (fun p -> p.Kind = TokenKind.Normal) |> Array.map _.Score |> Array.min
    let unknownScore = float (lowest - 10.0f)
    let results = List<struct (float * int list)>()
    let rec walk (at: int) (score: float) (path: int list) =
        if at = normalized.Length then results.Add(struct (score, List.rev path))
        else
            let width = min (utf8Length normalized.[at]) (normalized.Length - at)
            let mutable whole = false
            for id in 0 .. pieces.Length - 1 do
                let p = pieces.[id]
                let b = bytesOf.[id]
                if (p.Kind = TokenKind.Normal || p.Kind = TokenKind.UserDefined || p.Kind = TokenKind.Unused)
                   && b.Length > 0 && at + b.Length <= normalized.Length
                   && ReadOnlySpan(normalized, at, b.Length).SequenceEqual(ReadOnlySpan b) then
                    if b.Length = width then whole <- true
                    walk (at + b.Length) (score + (if p.Kind = TokenKind.UserDefined then 0.0 else float p.Score)) (id :: path)
            if not whole then walk (at + width) (score + unknownScore) (unknown :: path)
    walk 0 0.0 []
    let best = results |> Seq.map (fun struct (s, _) -> s) |> Seq.max
    let winners = results |> Seq.filter (fun struct (s, _) -> s = best) |> Seq.map (fun struct (_, p) -> p) |> Seq.distinct |> List.ofSeq
    match winners with
    | [ path ] ->
        // Unknown tokens in a row become one.
        let merged = path |> List.fold (fun acc id -> match acc with | last :: _ when last = unknown && id = unknown -> acc | _ -> id :: acc) [] |> List.rev
        Some(List.toArray merged)
    | _ -> None

[<Fact>]
let ``the segmentation is the best one an exhaustive search finds`` () =
    inTemp (fun dir ->
        let rng = Random 99
        let alphabet = [| "a"; "b"; "c"; "\u00e9"; "\u2581" |]
        let mutable compared = 0
        for vocabulary in 0 .. 24 do
            let texts = HashSet<string>()
            let pieces =
                [| yield piece "<unk>" 0.0f TokenKind.Unknown
                   for _ in 1 .. 14 do
                       let length = rng.Next(1, 4)
                       let t = String.Join("", Array.init length (fun _ -> alphabet.[rng.Next alphabet.Length]))
                       if texts.Add t then
                           let kind = match rng.Next 12 with | 0 -> TokenKind.UserDefined | 1 -> TokenKind.Unused | 2 -> TokenKind.Control | _ -> TokenKind.Normal
                           yield piece t (float32 (-0.5 - rng.NextDouble() * 8.0)) kind
                   yield piece "zq" -1.0f TokenKind.Normal |]
            let t = tokenizerIn dir $"v%d{vocabulary}" (unigramMetadata pieces 0 None None (rng.Next 2 = 0) (rng.Next 2 = 0) None)
            // The text is split at the user-defined pieces first (longest first, equal lengths
            // by id, leftmost occurrences), each fragment normalized and segmented on its own.
            let splitters =
                pieces
                |> Array.mapi (fun id p -> id, p)
                |> Array.filter (fun (_, p) -> p.Kind = TokenKind.UserDefined)
                |> Array.sortBy (fun (id, p) -> -(utf8 p.Text).Length, id)
            let split (text: string) =
                let mutable parts = [ Choice1Of2 text ]
                for id, p in splitters do
                    parts <-
                        parts
                        |> List.collect (fun part ->
                            match part with
                            | Choice2Of2 _ -> [ part ]
                            | Choice1Of2 raw ->
                                let pieces = raw.Split(p.Text)
                                [ for k in 0 .. pieces.Length - 1 do
                                      if k > 0 then yield Choice2Of2 id
                                      if pieces.[k].Length > 0 then yield Choice1Of2 pieces.[k] ])
                parts
            for _ in 1 .. 40 do
                let input = String.Join("", Array.init (rng.Next(0, 8)) (fun _ -> [| "a"; "b"; "c"; "d"; "\u00e9"; " " |].[rng.Next 6]))
                let fragments = split input
                let expected =
                    fragments
                    |> List.map (fun f ->
                        match f with
                        | Choice2Of2 id -> Some [| id |]
                        | Choice1Of2 raw ->
                            let normalized = t.Normalize raw
                            if normalized.Length <= 24 then bestByExhaustion pieces 0 normalized else None)
                if expected |> List.forall Option.isSome then
                    let expected = expected |> List.choose id |> Array.concat
                    let ids = t.EncodeIds input
                    Assert.True((expected = ids), $"'%s{input}' -> %A{ids}, best %A{expected}")
                    compared <- compared + 1
        Assert.True(compared > 500, $"%d{compared} texts compared"))

[<Fact>]
let ``the unknown token scores the lowest normal score minus ten`` () =
    inTemp (fun dir ->
        // "a" has no piece of its own. "ab" "c" "d" "e" (4 x -5 = -20) competes with the unknown
        // "a" and "bcde" (lowest - 10 + s): with s = -4.75 the lowest is -5 and the unknown path
        // scores -19.75; with s = -5.25 the lowest is s and it scores -20.5.
        for s, expected in [ -4.75f, [| 0; 5 |]; -5.25f, [| 1; 2; 3; 4 |] ] do
            let pieces =
                [| piece "<unk>" 0.0f TokenKind.Unknown
                   piece "ab" -5.0f TokenKind.Normal
                   piece "c" -5.0f TokenKind.Normal
                   piece "d" -5.0f TokenKind.Normal
                   piece "e" -5.0f TokenKind.Normal
                   piece "bcde" s TokenKind.Normal |]
            let t = tokenizerIn dir $"penalty%g{s}" (unigramMetadata pieces 0 None None false false None)
            Assert.Equal<int[]>(expected, t.EncodeIds "abcde"))

[<Fact>]
let ``user-defined pieces stay whole, outside the character map, and unknown code points merge`` () =
    inTemp (fun dir ->
        let pieces = Array.append encoderVocabulary [| piece "[" -1.0f TokenKind.Normal |]
        let map = charsmap [ utf8 "<", utf8 "[" ]
        let t = tokenizerIn dir "user" (unigramMetadata pieces 3 (Some 0) (Some 2) true true (Some map))
        // As one fragment, "<" starts a user-defined piece, so it is kept as it is (llama.cpp's
        // rule), not mapped to "[".
        Assert.Equal("\u2581a<sep>b<x", text (t.Normalize "a<sep>b<x"))
        // Without user-defined pieces, the map turns "<" into "[".
        let plain = tokenizerIn dir "nouser" (unigramMetadata (pieces |> Array.map (fun p -> if p.Kind = TokenKind.UserDefined then { p with Kind = TokenKind.Normal } else p)) 3 (Some 0) (Some 2) false true (Some map))
        Assert.Equal("\u2581[x", text (plain.Normalize "<x"))
        // Split at the piece: "a", the piece, "b<x", each fragment with its own space prefix.
        let ids = t.EncodeIds "a<sep>b<x"
        Assert.Equal<int[]>([| 5; 22 |], Array.truncate 2 ids)
        Assert.Equal<int[]>(t.EncodeIds "b<x", Array.skip 2 ids)
        // d, q and a lone surrogate (U+FFFD) are unknown; in a row they are one token.
        let unknownRun = t.EncodeIds "dq\uD800 x"
        Assert.Equal<int[]>([| 4; 3; 15 |], unknownRun))

[<Fact>]
let ``the character map replaces the longest key, deletes, folds and feeds the space rules`` () =
    inTemp (fun dir ->
        let map =
            charsmap
                [ utf8 "A", utf8 "a"
                  utf8 "AB", utf8 "Z"
                  utf8 "\uff21", utf8 "A"
                  utf8 "\t", utf8 " "
                  utf8 "\u200b", [||]
                  utf8 "\ufb01", utf8 "fi" ]
        let t = tokenizerIn dir "map" (unigramMetadata small 0 None None true true (Some map))
        Assert.Equal("\u2581Z\u2581a\u2581Afi", text (t.Normalize "AB A\t\uff21\u200b\ufb01"))
        Assert.Equal("\u2581ABC", text (t.Normalize "\uff21BC") |> fun s -> s.Replace("AB", "AB"))
        // A key that is part of a UTF-8 sequence leaves an orphan byte: it becomes U+FFFD.
        let partial = tokenizerIn dir "partial" (unigramMetadata small 0 None None true true (Some(charsmap [ [| 0xC3uy |], utf8 "?" ])))
        Assert.Equal("\u2581?\ufffd", text (partial.Normalize "\u00e9"))
        // The last replacement may end at the end of the strings, without its NUL.
        let trimmed = Array.sub map 0 (map.Length - 1)
        let t2 = tokenizerIn dir "trimmed" (unigramMetadata small 0 None None true true (Some trimmed))
        Assert.Equal("\u2581Afi", text (t2.Normalize "\uff21\ufb01")))

[<Fact>]
let ``a damaged character map is refused`` () =
    inTemp (fun dir ->
        let map = charsmap [ utf8 "A", utf8 "a"; utf8 "B", utf8 "b" ]
        let open' name (m: byte[]) = tokenizerIn dir name (unigramMetadata small 0 None None true true (Some m))
        // A size that is not whole units, or past the map.
        let odd = Array.copy map
        BitConverter.TryWriteBytes(Span(odd, 0, 4), BitConverter.ToUInt32(map, 0) + 2u) |> ignore
        Assert.Throws<InvalidDataException>(fun () -> open' "odd" odd |> ignore) |> ignore
        let long = Array.copy map
        BitConverter.TryWriteBytes(Span(long, 0, 4), uint32 map.Length) |> ignore
        Assert.Throws<InvalidDataException>(fun () -> open' "long" long |> ignore) |> ignore
        // A root that points outside the units.
        let wild = Array.copy map
        BitConverter.TryWriteBytes(Span(wild, 4, 4), 0x1FFFFFu <<< 10) |> ignore
        Assert.Throws<InvalidDataException>(fun () -> (open' "wild" wild).Normalize "A" |> ignore) |> ignore
        // A value that points past the replacements.
        let units = int (BitConverter.ToUInt32(map, 0)) / 4
        let far = Array.copy map
        for u in 0 .. units - 1 do
            let unit = BitConverter.ToUInt32(far, 4 + 4 * u)
            if unit &&& 0x80000000u <> 0u then BitConverter.TryWriteBytes(Span(far, 4 + 4 * u, 4), 0x80000000u ||| 100000u) |> ignore
        Assert.Throws<InvalidDataException>(fun () -> (open' "far" far).Normalize "A" |> ignore) |> ignore)

[<Fact>]
let ``vocabularies that cannot be read are refused`` () =
    inTemp (fun dir ->
        let good = unigramMetadata encoderVocabulary 3 (Some 0) (Some 2) true true None
        let refused (name: string) (edits: (string * MetaValue option) list) : Type =
            let e = Assert.ThrowsAny<exn>(fun () -> tokenizerIn dir name (edit good edits) |> ignore)
            e.GetType()
        Assert.Equal(typeof<NotSupportedException>, refused "llama" [ "tokenizer.ggml.model", Some(Str "llama") ])
        Assert.Equal(typeof<InvalidDataException>, refused "scores" [ "tokenizer.ggml.scores", Some(F32s [| 0.0f |]) ])
        Assert.Equal(typeof<InvalidDataException>, refused "tokens" [ "tokenizer.ggml.tokens", None ])
        Assert.Equal(typeof<InvalidDataException>, refused "nounk" [ "tokenizer.ggml.unknown_token_id", None ])
        Assert.Equal(typeof<InvalidDataException>, refused "farunk" [ "tokenizer.ggml.unknown_token_id", Some(U32 999u) ])
        Assert.Equal(typeof<InvalidDataException>, refused "farbos" [ "tokenizer.ggml.bos_token_id", Some(U32 23u) ])
        // The 0xFFFFFFFF sentinel is no token: an unknown that is none is missing, a BOS or EOS
        // that is none is absent.
        Assert.Equal(typeof<InvalidDataException>, refused "noneunk" [ "tokenizer.ggml.unknown_token_id", Some(U32 0xFFFFFFFFu) ])
        let none = tokenizerIn dir "nonebos" (edit good [ "tokenizer.ggml.bos_token_id", Some(U32 0xFFFFFFFFu); "tokenizer.ggml.eos_token_id", Some(U32 0xFFFFFFFFu) ])
        Assert.Equal(None, (none :> ITokenizer).BosId)
        Assert.Equal(None, (none :> ITokenizer).EosId)
        let kinds = encoderVocabulary |> Array.map (fun p -> if p.Kind = TokenKind.Normal then int TokenKind.Unused else int p.Kind)
        Assert.Equal(typeof<InvalidDataException>, refused "nonormal" [ "tokenizer.ggml.token_type", Some(I32s kinds) ]))

[<Fact>]
let ``decoding gives the pieces' text with spaces, and specials are found by text`` () =
    inTemp (fun dir ->
        let t = tokenizerIn dir "decode" (unigramMetadata encoderVocabulary 3 (Some 0) (Some 2) true true None) :> ITokenizer
        Assert.Equal(" ab", Encoding.UTF8.GetString(t.Decode(0, 9)))
        Assert.Equal("ab", Encoding.UTF8.GetString(t.Decode(0, 10)))
        Assert.Empty(t.Decode(0, 0))
        Assert.Empty(t.Decode(0, 3))
        Assert.Equal("<sep>", Encoding.UTF8.GetString(t.Decode(0, 22)))
        Assert.Equal(Some 22, t.TryGetSpecial "<sep>")
        Assert.Equal(Some 2, t.TryGetSpecial "</s>")
        Assert.Equal(None, t.TryGetSpecial "a")
        Assert.Equal(" the ab", String.Join("", t.Encode "the ab" |> Array.map (fun id -> Encoding.UTF8.GetString(t.Decode(0, id)))))
        // A user-defined piece decodes as it is, U+2581 included.
        let marked = tokenizerIn dir "marked" (unigramMetadata (Array.append small [| piece "x\u2581y" 0.0f TokenKind.UserDefined |]) 0 None None false false None) :> ITokenizer
        Assert.Equal("x\u2581y", Encoding.UTF8.GetString(marked.Decode(0, 4))))

/// The ids llama.cpp's llama-tokenize gives (--no-parse-special) for 300 texts over the oracle
/// vocabulary, in the four combinations of the space flags: user-defined pieces split out (one a
/// prefix of another), prefixes of them kept, the character map, unknown code points and emoji.
[<Fact>]
let ``the tokenizer gives llama.cpp's ids for a vocabulary with user-defined pieces and a character map`` () =
    inTemp (fun dir ->
        let file = Path.Combine(TestSupport.repoRoot, "tests", "CpuTests", "data", "unigram-llama-ids.json")
        use doc = System.Text.Json.JsonDocument.Parse(File.ReadAllText file)
        let tokenizers = Dictionary<struct (bool * bool), UnigramTokenizer>()
        let mutable cases = 0
        for c in doc.RootElement.GetProperty("cases").EnumerateArray() do
            let prefix = c.GetProperty("prefix").GetBoolean()
            let merge = c.GetProperty("merge").GetBoolean()
            let t =
                match tokenizers.TryGetValue(struct (prefix, merge)) with
                | true, t -> t
                | _ ->
                    let t = UnigramTokenizer.FromGguf(GgufFile.Open(writeOracleVocabulary dir prefix merge))
                    tokenizers.[struct (prefix, merge)] <- t
                    t
            let input = c.GetProperty("text").GetString()
            let expected = [| for i in c.GetProperty("ids").EnumerateArray() -> i.GetInt32() |]
            let actual = Array.concat [ [| 0 |]; t.EncodeIds input; [| 2 |] ]
            Assert.True((expected = actual), $"prefix %b{prefix} merge %b{merge} '%s{input}': %A{actual}, llama.cpp %A{expected}")
            cases <- cases + 1
        Assert.Equal(300, cases))

[<Fact>]
let ``missing space flags default as llama.cpp's: no prefix, no merging; the last of two equal pieces wins`` () =
    inTemp (fun dir ->
        let metadata = edit (unigramMetadata small 0 None None true true None) [ "tokenizer.ggml.add_space_prefix", None; "tokenizer.ggml.remove_extra_whitespaces", None ]
        let t = tokenizerIn dir "defaults" metadata
        Assert.Equal("a\u2581\u2581b", text (t.Normalize "a  b"))
        let twice = Array.append small [| piece "a" -0.5f TokenKind.Normal |]
        let t2 = tokenizerIn dir "twice" (unigramMetadata twice 0 None None false false None)
        Assert.Equal<int[]>([| 4 |], t2.EncodeIds "a"))

// ------------------------------------------------------------------------------------------------
// The encoder
// ------------------------------------------------------------------------------------------------

let private texts = [ "a"; "the ab"; "\u4f60\u597d x"; "ab<sep>c"; ""; "  x  x  " ]

let private load (path: string) (quantized: bool) (threads: int) =
    EncoderEmbedder.Load(path, { EncoderOptions.Default with QuantizedActivations = quantized; CpuThreads = threads; CpuIsa = Some isa })

[<Theory>]
[<InlineData(GgmlType.F32, 2u, 2, false, 3e-6)>]
[<InlineData(GgmlType.F32, 1u, 2, false, 3e-6)>]
[<InlineData(GgmlType.F32, 3u, 0, false, 3e-6)>]
[<InlineData(GgmlType.Q8_0, 2u, 1, false, 3e-6)>]
[<InlineData(GgmlType.Q8_0, 2u, -1, false, 3e-6)>]
[<InlineData(GgmlType.Q8_0, 1u, 2, true, 2e-2)>]
let ``the encoder matches the float64 reference`` (dtype: GgmlType, pooling: uint32, types: int, quantized: bool, tolerance: float) =
    inTemp (fun dir ->
        let spec = { EncoderSpec.Default with DType = dtype; Pooling = pooling; Types = types }
        let path, tensors = writeEncoder dir "enc" spec
        use encoder = load path quantized 3
        let e = encoder :> IEmbedder
        Assert.Equal(spec.Dim, e.Dimensions)
        Assert.Equal(spec.Positions, e.EmbeddingCapacity)
        Assert.Equal(Pooling.OfGguf(int64 pooling), e.Pooling)
        Assert.Equal("enc", e.Name)
        for t in texts do
            let tokens = encoder.EmbeddingTokens t
            Assert.Equal(0, tokens.[0])
            Assert.Equal(2, tokens.[tokens.Length - 1])
            let expected = referenceEmbedding spec tensors tokens
            let actual = e.Embed(t, false)
            Assert.True(abs ((actual |> Array.sumBy (fun v -> float v * float v)) - 1.0) < 1e-5)
            let worst = Array.fold2 (fun acc (a: float32) r -> max acc (abs (float a - r))) 0.0 actual expected
            Assert.True(worst <= tolerance, $"'%s{t}': max difference %g{worst}"))

[<Fact>]
let ``an embedding does not depend on earlier texts, thread counts or concurrent callers`` () =
    inTemp (fun dir ->
        let path, _ = writeEncoder dir "reuse" { EncoderSpec.Default with DType = GgmlType.Q8_0 }
        let fresh = Dictionary<string, float32[]>()
        let order = [ "a a a a a a a a a a a a a"; "a"; "the ab the"; "x" ]
        for t in order do
            use encoder = load path true 1
            fresh.[t] <- encoder.Embed t
        // Longest first, then shorter ones: rows left from a longer text must not be read.
        use shared = load path true 4
        for t in order @ List.rev order do
            TestSupport.assertSameBits $"'%s{t}' after other texts" fresh.[t] (shared.Embed t)
        let jobs =
            [| for i in 0 .. 31 -> Task.Run(fun () -> let t = order.[i % order.Length] in t, shared.Embed t) |]
        Llama3.Tests.TestWaits.forTasks "the embeddings" jobs
        for j in jobs do
            let t, v = j.Result
            TestSupport.assertSameBits $"'%s{t}' concurrently" fresh.[t] v)

[<Fact>]
let ``a text past the positions is refused, or cut to its first tokens and its last`` () =
    inTemp (fun dir ->
        let path, _ = writeEncoder dir "cap" EncoderSpec.Default
        use encoder = load path false 2
        let long = String.replicate 20 "a "
        let tokens = encoder.EmbeddingTokens long
        Assert.Equal(22, tokens.Length)
        Assert.Throws<ContextOverflowException>(fun () -> encoder.Embed long |> ignore) |> ignore
        Assert.Throws<ContextOverflowException>(fun () -> encoder.EmbedTokens tokens |> ignore) |> ignore
        let cut = Array.append (Array.sub tokens 0 15) [| tokens.[21] |]
        TestSupport.assertSameBits "truncated" (encoder.EmbedTokens cut) (encoder.Embed(long, true))
        // Exactly the capacity is not cut.
        let exact = Array.sub tokens 0 16
        TestSupport.assertSameBits "exact" (encoder.EmbedTokens exact) (encoder.EmbedTokens(Array.copy exact))
        Assert.Throws<ArgumentException>(fun () -> encoder.EmbedTokens [||] |> ignore) |> ignore
        Assert.Throws<ArgumentOutOfRangeException>(fun () -> encoder.EmbedTokens [| 0; 99 |] |> ignore) |> ignore
        Assert.Throws<ArgumentOutOfRangeException>(fun () -> encoder.EmbedTokens [| -1 |] |> ignore) |> ignore
        use small = EncoderEmbedder.Load(path, { EncoderOptions.Default with ContextLength = Some 5; CpuIsa = Some isa })
        Assert.Equal(5, small.EmbeddingCapacity)
        TestSupport.assertSameBits "small capacity" (small.EmbedTokens(Array.append (Array.sub tokens 0 4) [| 2 |])) (small.Embed(long, true))
        Assert.ThrowsAny<ArgumentException>(fun () -> EncoderEmbedder.Load(path, { EncoderOptions.Default with ContextLength = Some 0 }) |> ignore) |> ignore)

[<Fact>]
let ``a disposed encoder refuses to embed, and disposing twice is harmless`` () =
    inTemp (fun dir ->
        let path, _ = writeEncoder dir "dispose" EncoderSpec.Default
        let encoder = load path false 2
        encoder.Embed "a" |> ignore
        (encoder :> IDisposable).Dispose()
        (encoder :> IDisposable).Dispose()
        Assert.Throws<ObjectDisposedException>(fun () -> encoder.Embed "a" |> ignore) |> ignore)

[<Fact>]
let ``CLS and SEP come from the vocabulary's flags`` () =
    inTemp (fun dir ->
        let path, _ = writeEncoderWith dir "flags" EncoderSpec.Default [ "tokenizer.ggml.add_bos_token", Some(Bool false) ] []
        use encoder = load path false 2
        let tokens = encoder.EmbeddingTokens "a"
        Assert.Equal<int[]>([| 5; 2 |], tokens)
        // Without the keys, llama.cpp's defaults for unigram vocabularies: no CLS, a SEP.
        let path2, _ = writeEncoderWith dir "noflags" EncoderSpec.Default [ "tokenizer.ggml.add_eos_token", None; "tokenizer.ggml.add_bos_token", None ] []
        use encoder2 = load path2 false 2
        Assert.Equal<int[]>([| 5; 2 |], encoder2.EmbeddingTokens "a")
        let path3, _ = writeEncoderWith dir "noeos" EncoderSpec.Default [ "tokenizer.ggml.add_eos_token", Some(Bool false); "tokenizer.ggml.add_bos_token", Some(Bool true) ] []
        use encoder3 = load path3 false 2
        Assert.Equal<int[]>([| 0; 5 |], encoder3.EmbeddingTokens "a"))

[<Fact>]
let ``encoders that cannot be read are refused`` () =
    inTemp (fun dir ->
        let refused (name: string) (spec: EncoderSpec) (edits: (string * MetaValue option) list) (omit: string list) : Type =
            let path, _ = writeEncoderWith dir name spec edits omit
            let e = Assert.ThrowsAny<exn>(fun () -> EncoderEmbedder.Load(path, { EncoderOptions.Default with CpuIsa = Some isa }) |> ignore)
            e.GetType()
        let spec = EncoderSpec.Default
        Assert.Equal(typeof<NotSupportedException>, refused "causal" spec [ "bert.attention.causal", Some(Bool true) ] [])
        Assert.Equal(typeof<NotSupportedException>, refused "arch" spec [ "general.architecture", Some(Str "llama") ] [])
        Assert.Equal(typeof<InvalidOperationException>, refused "nopool" { spec with Pooling = 0u } [] [])
        Assert.Equal(typeof<InvalidOperationException>, refused "rank" { spec with Pooling = 4u } [] [])
        Assert.Equal(typeof<InvalidOperationException>, refused "heads" { spec with Heads = 5 } [] [])
        Assert.Equal(typeof<InvalidDataException>, refused "tensor" spec [] [ "blk.1.ffn_up.bias" ])
        Assert.Equal(typeof<InvalidDataException>, refused "dim" spec [ "bert.embedding_length", None ] [])
        Assert.Equal(typeof<InvalidDataException>, refused "nopooling" spec [ "bert.pooling_type", None ] [])
        Assert.Equal(typeof<InvalidDataException>, refused "noeps" spec [ "bert.attention.layer_norm_epsilon", None ] [])
        Assert.Equal(typeof<InvalidDataException>, refused "noheads" spec [ "bert.attention.head_count", Some(U32 0u) ] [])
        Assert.Equal(typeof<InvalidDataException>, refused "wideheads" spec [ "bert.attention.head_count", Some(U64((1UL <<< 32) + 4UL)) ] [])
        let fewer = Array.truncate 20 encoderVocabulary
        Assert.Equal(
            typeof<InvalidDataException>,
            refused "vocab" spec
                [ "tokenizer.ggml.tokens", Some(Strs(fewer |> Array.map _.Text))
                  "tokenizer.ggml.scores", Some(F32s(fewer |> Array.map _.Score))
                  "tokenizer.ggml.token_type", Some(I32s(fewer |> Array.map (fun p -> int p.Kind))) ] []))

[<Fact>]
let ``an encoder in split files is read whole, and only bert files are encoders`` () =
    inTemp (fun dir ->
        let spec = { EncoderSpec.Default with DType = GgmlType.Q8_0 }
        let single, tensors = writeEncoder dir "whole" spec
        let split, _ = writeEncoderParts dir "parts" spec [] [] 3
        Assert.True(EncoderLoader.isEncoder single)
        Assert.True(EncoderLoader.isEncoder split)
        Assert.False(EncoderLoader.isEncoder (writeModel dir "decoder" (ReferenceModel.synthetic 3 GgmlType.Q8_0 false) 1))
        Assert.False(EncoderLoader.isEncoder TestSupport.storiesModel)
        // A file that starts like GGUF but is cut short is no encoder.
        let cut = Path.Combine(dir, "cut.gguf")
        File.WriteAllBytes(cut, Array.sub (File.ReadAllBytes single) 0 40)
        Assert.False(EncoderLoader.isEncoder cut)
        use a = load single false 2
        use b = load split false 2
        Assert.Equal(3, (EncoderLoader.load split).SourceFiles.Length)
        for t in texts do
            TestSupport.assertSameBits t (a.Embed t) (b.Embed t)
            let expected = referenceEmbedding spec tensors (b.EmbeddingTokens t)
            Assert.True(Array.forall2 (fun (x: float32) e -> abs (float x - e) <= 3e-6) (b.Embed t) expected))

/// A tensor named in two files of a split encoder is damage: the load is refused, not resolved by
/// keeping one of them.
[<Fact>]
let ``an encoder whose split files repeat a tensor is refused`` () =
    inTemp (fun dir ->
        let first, tensors = writeEncoderParts dir "twice" EncoderSpec.Default [] [] 2
        let second = first.Replace("-00001-of-", "-00002-of-")
        let inFirst = (GgufFile.Open first).Tensors |> Array.map _.Name
        let ownNames = (GgufFile.Open second).Tensors |> Array.map _.Name
        let own = [ for n in ownNames -> n, tensors.[n] ]
        let repeated = inFirst.[0], tensors.[inFirst.[0]]
        let split = [ "split.no", U32 1u; "split.count", U32 2u; "split.tensors.count", U32(uint32 tensors.Count) ]
        writeFile second split (own @ [ repeated ])
        let e = Assert.Throws<InvalidDataException>(fun () -> EncoderLoader.load first |> ignore)
        Assert.Contains(inFirst.[0], e.Message)
        Assert.Contains("more than one split file", e.Message))

[<Fact>]
let ``tensors whose shapes disagree with the metadata are refused`` () =
    inTemp (fun dir ->
        let refused (name: string) (edits: (string * MetaValue option) list) : Type =
            let path, _ = writeEncoderWith dir name EncoderSpec.Default edits []
            (Assert.ThrowsAny<exn>(fun () -> EncoderLoader.load path |> ignore)).GetType()
        Assert.Equal(typeof<InvalidDataException>, refused "hidden" [ "bert.feed_forward_length", Some(U32 160u) ])
        Assert.Equal(typeof<InvalidDataException>, refused "width" [ "bert.embedding_length", Some(U32 32u); "bert.attention.head_count", Some(U32 4u) ])
        Assert.Equal(typeof<InvalidDataException>, refused "layers" [ "bert.block_count", Some(U32 3u) ]))

let encoderIsas () =
    let data = TheoryData<string>()
    for k in Llama3.Simd.SimdKernels.available () do data.Add(sprintf "%A" k.Isa)
    data

/// The exact path on every family: its kernels inside the whole encoder still give the reference.
[<Theory; MemberData(nameof encoderIsas)>]
let ``the encoder matches the float64 reference on every instruction-set family`` (family: string) =
    inTemp (fun dir ->
        let isa = (Llama3.Simd.SimdKernels.available () |> List.find (fun k -> sprintf "%A" k.Isa = family)).Isa
        let spec = { EncoderSpec.Default with DType = GgmlType.Q8_0 }
        let path, tensors = writeEncoder dir "family" spec
        use encoder = EncoderEmbedder.Load(path, { EncoderOptions.Default with QuantizedActivations = false; CpuThreads = 3; CpuIsa = Some isa })
        for t in texts do
            let expected = referenceEmbedding spec tensors (encoder.EmbeddingTokens t)
            let worst = Array.fold2 (fun acc (a: float32) r -> max acc (abs (float a - r))) 0.0 (encoder.Embed t) expected
            Assert.True(worst <= 3e-6, $"%s{family} '%s{t}': %g{worst}"))

/// An encoder's numerics: its activation mode counts when its weights take int8 activations (Q8_0:
/// int8 and float differ, the same options agree) and not otherwise (F32: both modes agree).
[<Fact>]
let ``an encoder's numerics follow its activation mode only where it applies`` () =
    inTemp (fun dir ->
        let numerics path quantized =
            use e = load path quantized 1
            (e :> IEmbedder).Numerics
        let q8, _ = writeEncoder dir "q8" { EncoderSpec.Default with DType = GgmlType.Q8_0 }
        Assert.NotEqual(numerics q8 false, numerics q8 true)
        Assert.Equal(numerics q8 true, numerics q8 true)
        let f32, _ = writeEncoder dir "f32" { EncoderSpec.Default with DType = GgmlType.F32 }
        Assert.Equal(numerics f32 false, numerics f32 true))
