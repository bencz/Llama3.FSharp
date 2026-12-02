module Llama3.Tests.FormatTests

open System
open System.IO
open System.Text
open System.Text.Json
open Xunit
open Llama3.Core
open Llama3.Tests.TestSupport

// ------------------------------------------------------------------------------------------------
// GGUF
// ------------------------------------------------------------------------------------------------

/// Minimal GGUF v3 writer (test fixture).
let private writeGguf (path: string) (tensorValues: float32[]) =
    use stream = File.Create path
    use w = new BinaryWriter(stream)
    let str (s: string) =
        let b = Encoding.UTF8.GetBytes s
        w.Write(uint64 b.Length)
        w.Write b
    w.Write(0x46554747u)
    w.Write(3u)
    w.Write(1UL) // tensors
    w.Write(4UL) // kv pairs
    str "general.architecture"
    w.Write(8u)
    str "qwen3"
    str "test.block_count"
    w.Write(4u)
    w.Write(28u)
    str "test.rope.freq_base"
    w.Write(6u)
    w.Write(1000000.0f)
    str "tokenizer.ggml.tokens"
    w.Write(9u)
    w.Write(8u)
    w.Write(3UL)
    for t in [ "a"; "bc"; "<|x|>" ] do str t
    // tensor directory
    str "weights"
    w.Write(2u)
    w.Write(4UL)
    w.Write(2UL)
    w.Write(uint32 GgmlType.F32)
    w.Write(0UL)
    // pad to 32-byte alignment, then data
    while stream.Position % 32L <> 0L do w.Write 0uy
    for v in tensorValues do w.Write v

[<Fact>]
let ``GGUF metadata and tensors round-trip`` () =
    let path = Path.GetTempFileName()
    try
        let values = Array.init 8 (fun i -> float32 i * 0.25f)
        writeGguf path values
        let g = GgufFile.Open path
        Assert.Equal(Some "qwen3", g.TryGetString "general.architecture")
        Assert.Equal(Some 28L, g.TryGetInt "test.block_count")
        Assert.Equal(Some 1000000.0, g.TryGetFloat "test.rope.freq_base")
        match g.TryGet "tokenizer.ggml.tokens" with
        | Some(GStringArray tokens) -> Assert.Equal<string[]>([| "a"; "bc"; "<|x|>" |], tokens)
        | other -> failwith $"unexpected %A{other}"
        let info = (g.TryFindTensor "weights").Value
        Assert.Equal<int64[]>([| 4L; 2L |], info.Shape)
        use handle = File.OpenHandle path
        let t = g.ReadTensor(handle, info)
        Assert.Equal(2, t.Rows)
        Assert.Equal(4, t.Columns)
        TestSupport.assertSameBits "tensor payload" values (t.AsSingles().ToArray())
    finally
        File.Delete path

[<Fact>]
let ``non-GGUF files are rejected`` () =
    let path = Path.GetTempFileName()
    try
        File.WriteAllBytes(path, Array.zeroCreate 64)
        Assert.Throws<InvalidDataException>(fun () -> GgufFile.Open path |> ignore) |> ignore
    finally
        File.Delete path

// ------------------------------------------------------------------------------------------------
// Tokenizers
// ------------------------------------------------------------------------------------------------

let private decodeAll (t: ITokenizer) (start: int) (tokens: int[]) =
    let utf8 = Utf8StreamDecoder()
    let sb = StringBuilder()
    let mutable prev = start
    for tok in tokens do
        sb.Append(utf8.Push(t.Decode(prev, tok))) |> ignore
        prev <- tok
    sb.Append(utf8.Flush()).ToString()

[<Fact>]
let ``llama2.c tokenizer reproduces llama3.cu encoding`` () =
    let tok = SentencePieceTokenizer.Load(storiesTokenizer, 32000) :> ITokenizer
    let ids = tok.Encode "I have a dream"
    // llama3.cu patches prompt_tokens[1] == 306 (right after BOS): the C encoder yields 306 here.
    Assert.Equal(306, ids.[0])
    Assert.Equal("I have a dream", decodeAll tok 1 ids)

[<Fact>]
let ``llama2.c tokenizer falls back to bytes and reassembles UTF-8`` () =
    let tok = SentencePieceTokenizer.Load(storiesTokenizer, 32000) :> ITokenizer
    let text = "coração ✓"
    Assert.Equal(text, (decodeAll tok 1 (tok.Encode text)).TrimStart())

/// The reference llama2.c encoder (the C loop, as the engine ran it before): one piece per UTF-8
/// character or byte fallback after a dummy-prefix space, then repeatedly the adjacent pair whose
/// concatenation scores highest, leftmost on ties, rescanning every pair after each merge.
let private referenceEncode (pieces: byte[][]) (scores: float32[]) (text: string) =
    let latin1 = Encoding.Latin1
    let lookup = Collections.Generic.Dictionary<string, int>(StringComparer.Ordinal)
    pieces |> Array.iteri (fun i p -> lookup.TryAdd(latin1.GetString p, i) |> ignore)
    let find (b: byte[]) = match lookup.TryGetValue(latin1.GetString b) with | true, id -> id | _ -> -1
    let bytes = Encoding.UTF8.GetBytes text
    let tokens = ResizeArray<int>()
    if bytes.Length > 0 then tokens.Add(find " "B)
    let buffer = ResizeArray<byte>()
    for i in 0 .. bytes.Length - 1 do
        let c = bytes.[i]
        if (c &&& 0xC0uy) <> 0x80uy then buffer.Clear()
        buffer.Add c
        let next = if i + 1 < bytes.Length then bytes.[i + 1] else 0uy
        if not ((next &&& 0xC0uy) = 0x80uy && buffer.Count < 4) then
            let id = find (buffer.ToArray())
            if id <> -1 then tokens.Add id
            else for b in buffer do tokens.Add(int b + 3)
            buffer.Clear()
    let mutable merging = true
    while merging do
        let mutable best = -1e10f
        let mutable bestId = -1
        let mutable bestIdx = -1
        for i in 0 .. tokens.Count - 2 do
            let id = find (Array.append pieces.[tokens.[i]] pieces.[tokens.[i + 1]])
            if id <> -1 && scores.[id] > best then
                best <- scores.[id]
                bestId <- id
                bestIdx <- i
        if bestIdx = -1 then merging <- false
        else
            tokens.[bestIdx] <- bestId
            tokens.RemoveAt(bestIdx + 1)
    tokens.ToArray()

let private storiesPieces (vocab: int) =
    use r = new BinaryReader(File.OpenRead storiesTokenizer)
    r.ReadInt32() |> ignore
    let scores = Array.zeroCreate<float32> vocab
    let pieces = Array.init vocab (fun i -> scores.[i] <- r.ReadSingle(); r.ReadBytes(r.ReadInt32()))
    pieces, scores

[<Fact>]
let ``llama2.c tokenizer gives the reference ids for text of every script, edge and adversarial input`` () =
    let rng = Random 7
    let ranges = [| 0x20, 0x7E; 0x20, 0x7E; 0xA0, 0x24F; 0x370, 0x3FF; 0x400, 0x4FF; 0x590, 0x6FF; 0x900, 0x97F; 0xE00, 0xE7F; 0x3040, 0x30FF; 0x4E00, 0x9FFF; 0xAC00, 0xD7A3; 0x1F300, 0x1FAFF; 0x300, 0x36F; 0, 0x1F |]
    let randomText () =
        let sb = StringBuilder()
        for _ in 1 .. rng.Next(0, 90) do
            let lo, hi = ranges.[rng.Next ranges.Length]
            sb.Append(Char.ConvertFromUtf32(rng.Next(lo, hi + 1))) |> ignore
            if rng.Next 4 = 0 then sb.Append ' ' |> ignore
        sb.ToString()
    let lone (code: int) = string (char code)
    let fixedCases =
        [ ""; " "; "  "; "a"; "I have a dream"; "Once upon a time, there was a little girl."
          String('a', 600); String.replicate 200 "ab "; String(' ', 300); String('\n', 50)
          "x" + lone 0xD800 + "y" + lone 0xDC00; "\u0000\u0001\u007f"; String.replicate 100 "\ud83d\udc4b"
          "coração ✓ e mais ✓✓✓" ]
    for vocab in [ 32000; 300 ] do
        let pieces, scores = storiesPieces vocab
        let tok = SentencePieceTokenizer.Parse(File.ReadAllBytes storiesTokenizer, vocab) :> ITokenizer
        let cases = [ yield! fixedCases; for _ in 1 .. (if vocab = 300 then 300 else 3000) -> randomText () ]
        for text in cases do
            Assert.Equal<int[]>(referenceEncode pieces scores text, tok.Encode text)

[<Fact>]
let ``llama2.c merges look pieces up by their first id, as a dictionary filled in id order does`` () =
    // A vocabulary where the byte piece 0xE4 also sits at id 0, and only a merge of bytes forms
    // "\xE4\xB8" (the first two bytes of a CJK character not in the vocabulary).
    let pieces =
        [| yield [| 0xE4uy |]; yield "<s>"B; yield "</s>"B
           for b in 0 .. 255 -> [| byte b |]
           yield [| 0xE4uy; 0xB8uy |]
           yield [| 0xE4uy; 0xB8uy; 0xADuy; 0x20uy |]
           yield " a"B
           yield "ab"B |]
    let scores = pieces |> Array.mapi (fun i _ -> if i >= 259 then -1.0f - float32 i else 0.0f)
    let bytes =
        use stream = new MemoryStream()
        use w = new BinaryWriter(stream)
        w.Write 8
        Array.iteri (fun i (p: byte[]) -> w.Write scores.[i]; w.Write p.Length; w.Write p) pieces
        w.Flush()
        stream.ToArray()
    let tok = SentencePieceTokenizer.Parse(bytes, pieces.Length) :> ITokenizer
    for text in [ "\u4e2d"; "\u4e2d \u4e2d"; "a\u4e2d b"; "ab ab"; " \u4e2d"; "\u4e2d\u4e2d\u4e2d " ] do
        Assert.Equal<int[]>(referenceEncode pieces scores text, tok.Encode text)

/// The bytes of a tokenizer.bin holding <paramref name="pieces"/> and <paramref name="scores"/>.
let private tokenizerBytes (pieces: byte[][]) (scores: float32[]) =
    use stream = new MemoryStream()
    use w = new BinaryWriter(stream)
    w.Write(pieces |> Array.fold (fun m p -> max m p.Length) 1)
    Array.iteri (fun i (p: byte[]) -> w.Write scores.[i]; w.Write p.Length; w.Write p) pieces
    w.Flush()
    stream.ToArray()

[<Fact>]
let ``llama2.c tokenizer gives the reference ids over adversarial vocabularies`` () =
    // Vocabularies built to break the encoder: empty pieces (also in place of bytes), duplicated
    // pieces (byte pieces repeated later and earlier), many equal scores, -0.0, NaN, infinities and
    // the neighbours of the -1e10 floor; texts over a small alphabet so merges chain.
    let rng = Random 13
    let alphabet = [| "a"B; "b"B; " "B; "\n"B; [| 0xC3uy; 0xA9uy |]; [| 0xE4uy; 0xB8uy; 0xADuy |]; [| 0xF0uy; 0x9Fuy; 0x91uy; 0x8Buy |] |]
    let floor = -1e10f
    let scorePool =
        [| 0.0f; -0.0f; Single.NaN; Single.NegativeInfinity; Single.PositiveInfinity; floor
           BitConverter.Int32BitsToSingle(BitConverter.SingleToInt32Bits floor - 1)
           BitConverter.Int32BitsToSingle(BitConverter.SingleToInt32Bits floor + 1)
           -1.0f; -1.0f; -2.0f; -0.5f; -3.0f |]
    let chunk () =
        let parts = [| for _ in 1 .. rng.Next(0, 4) -> alphabet.[rng.Next alphabet.Length] |]
        let joined = Array.concat parts
        // Sometimes cut inside a character, so pieces hold partial UTF-8.
        if joined.Length > 1 && rng.Next 4 = 0 then joined.[.. rng.Next(1, joined.Length) - 1] else joined
    for round in 1 .. 300 do
        let pieces =
            [| yield "<unk>"B; yield "<s>"B; yield "</s>"B
               for b in 0 .. 255 ->
                   // Byte 0x20 stays: both encoders need a " " piece for the dummy prefix.
                   if b <> 0x20 && rng.Next 40 = 0 then [||] else [| byte b |]
               for _ in 1 .. rng.Next(5, 60) -> chunk () |]
        if rng.Next 3 = 0 then pieces.[rng.Next(0, 3)] <- [| byte "ab".[rng.Next 2] |]
        let scores = pieces |> Array.map (fun _ -> scorePool.[rng.Next scorePool.Length])
        let tok = SentencePieceTokenizer.Parse(tokenizerBytes pieces scores, pieces.Length) :> ITokenizer
        for _ in 1 .. 40 do
            let text = Encoding.UTF8.GetString(Array.concat [| for _ in 1 .. rng.Next(0, 25) -> alphabet.[rng.Next alphabet.Length] |])
            let expected = referenceEncode pieces scores text
            let actual = tok.Encode text
            if expected <> actual then
                failwith $"round %d{round}, text %A{text}: reference %A{expected}, encoder %A{actual}"

[<Fact>]
let ``an empty piece merges with its neighbours as the reference finds it`` () =
    // Byte 'x' is the empty piece: a fallback symbol for it merges into its neighbour.
    let pieces =
        [| yield "<unk>"B
           yield "<s>"B
           yield "</s>"B
           for b in 0 .. 255 do
               yield (if b = int 'x'B then [||] else [| byte b |])
           yield " "B |]
    let scores = Array.zeroCreate<float32> pieces.Length
    let tok = SentencePieceTokenizer.Parse(tokenizerBytes pieces scores, pieces.Length) :> ITokenizer
    for text in [ "x"; "xx"; "axb"; "x x"; "\u00e9x" ] do
        Assert.Equal<int[]>(referenceEncode pieces scores text, tok.Encode text)
    Assert.Equal<int[]>([| 35 |], tok.Encode "x")

[<Fact>]
let ``llama2.c tokenizer encodes long texts in one pass and from many threads`` () =
    let tok = SentencePieceTokenizer.Load(storiesTokenizer, 32000) :> ITokenizer
    let sentence = "Once upon a time there was a little girl who liked to walk in the park with her dog. "
    // 400k characters: the reference loop would rescan its pairs after each of ~90k merges.
    let long = String.replicate 4600 sentence
    let ids = tok.Encode long
    let one = tok.Encode sentence
    Assert.True(ids.Length > 4600 * (one.Length - 2), $"%d{ids.Length} tokens")
    Assert.Equal(long, decodeAll tok 1 ids)
    // The encoder's working memory is per thread: concurrent encodings stay exact.
    let texts = [| for i in 0 .. 63 -> String.replicate (1 + i % 9) $"texto %d{i} com acentos \u00e1\u00e9 " |]
    let expected = texts |> Array.map tok.Encode
    let results = Array.zeroCreate<int[]> (texts.Length * 8)
    Threading.Tasks.Parallel.For(0, results.Length, fun i -> results.[i] <- tok.Encode texts.[i % texts.Length]) |> ignore
    results |> Array.iteri (fun i r -> Assert.Equal<int[]>(expected.[i % texts.Length], r))

let private qwenTokenizer () =
    match qwen3Q8 () |> Option.orElse (qwen3F32 ()) with
    | Some path -> BpeTokenizer.FromGguf(GgufFile.Open path)
    | None ->
        skipUnavailable "Qwen3 GGUF not found (set LLAMA3_MODELS_DIR)"
        Unchecked.defaultof<_>

[<Fact>]
let ``byte-level BPE matches the reference Qwen tokenization`` () =
    let tok = qwenTokenizer ()
    // Reference ids cross-checked with llama.cpp's llama-tokenize.
    Assert.Equal<int[]>([| 9707; 1879 |], (tok :> ITokenizer).Encode "Hello world")
    Assert.Equal<int[]>(
        [| 32; 5903; 11; 140158; 1959; 220; 108386; 27484; 220; 16; 17; 18; 19; 20; 21; 1513; 944; 220; 12621; 271; 931 |],
        (tok :> ITokenizer).Encode "Ação, coração — 你好 🙂 123456 don't  spaces\n\nnew")
    Assert.Equal<int[]>(
        [| 151644; 872; 198; 42719; 1953; 0; 19572; 3958; 264; 6722; 653; 41925; 30; 151645; 198; 151644; 77091; 198 |],
        tok.EncodeWithSpecials "<|im_start|>user\nOlá! Qual é a capital do Brasil?<|im_end|>\n<|im_start|>assistant\n")

/// The ids the model's own tokenizer (Hugging Face tokenizers on its tokenizer.json) gives for
/// texts built to stress the o200k pre-tokenizer: contractions in every case, cased runs of
/// non-ASCII letters (where llama.cpp's rewritten regex splits differently), titlecase and modifier
/// letters, combining marks, digit runs, slashes and newlines, whitespace runs, scripts, emoji and
/// random mixtures.
[<Fact>]
let ``byte-level BPE gives the ids of the model's own o200k tokenizer`` () =
    match tryModel [ "Inkling-2-Mini-Q8_0.gguf" ] with
    | None -> skipUnavailable "Inkling-2-Mini GGUF not found (set LLAMA3_MODELS_DIR)"
    | Some path ->
        let tok = BpeTokenizer.FromGguf(GgufFile.Open path) :> ITokenizer
        use doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(repoRoot, "tests", "CpuTests", "data", "inkling2-hf-ids.json")))
        let failures = ResizeArray<string>()
        let mutable cases = 0
        for c in doc.RootElement.GetProperty("cases").EnumerateArray() do
            let text = c.GetProperty("text").GetString()
            let expected = [| for x in c.GetProperty("ids").EnumerateArray() -> x.GetInt32() |]
            let actual = tok.Encode text
            if actual <> expected then failures.Add $"%A{text}: expected %A{expected}, got %A{actual}"
            Assert.Equal(text, decodeAll tok 0 actual)
            cases <- cases + 1
        Assert.True(cases > 450, $"%d{cases} cases")
        Assert.True(failures.Count = 0, String.Join("\n", failures))

/// The pieces the models' own pre-tokenizer (Hugging Face tokenizers, the o200k Split of
/// Inkling-2-Mini's tokenizer.json) gives for texts dense in supplementary-plane letters of every
/// case, marks, digits and symbols, mixed with cased Latin letters, contractions and whitespace.
[<Fact>]
let ``the o200k pre-tokenizer cuts supplementary characters by their own categories`` () =
    let splitter = CascadeSplitter((PreTokenizers.forName "inkling2").Patterns)
    use doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(repoRoot, "tests", "CpuTests", "data", "o200k-pieces.json")))
    let failures = ResizeArray<string>()
    let mutable cases = 0
    for c in doc.RootElement.GetProperty("cases").EnumerateArray() do
        let text = c.GetProperty("text").GetString()
        let expected = [| for p in c.GetProperty("pieces").EnumerateArray() -> p.GetString() |]
        let pieces = Collections.Generic.List<string>()
        splitter.Split(text, pieces)
        if pieces.ToArray() <> expected then failures.Add $"%A{text}: expected %A{expected}, got %A{pieces.ToArray()}"
        cases <- cases + 1
    Assert.True(cases > 300, $"%d{cases} cases")
    Assert.True(failures.Count = 0, String.Join("\n", failures))
    // A lone surrogate is cut as U+FFFD, the symbol UTF-8 carries it as (a symbol may lead a word).
    let piecesOf (spec: PreTokenizers.Spec) (text: string) =
        let pieces = Collections.Generic.List<string>()
        CascadeSplitter(spec.Patterns).Split(text, pieces)
        pieces.ToArray()
    let o200k = PreTokenizers.forName "inkling2"
    Assert.Equal<string[]>([| "a"; "\uFFFDb"; " \u2603!" |], piecesOf o200k "a\uFFFDb \u2603!")
    Assert.Equal<string[]>([| "a"; "\uD800b"; " \uD800!" |], piecesOf o200k "a\uD800b \uD800!")
    // ASCII classes never match a supplementary character: the default cascade's three-digit groups
    // leave a run of mathematical digits whole, as llama.cpp's code-point regex does.
    let digits = "\U0001D7D9\U0001D7DA\U0001D7DB\U0001D7DC"
    Assert.Equal<string[]>([| digits |], piecesOf (PreTokenizers.forName "default") digits)
    Assert.Equal<string[]>([| "000"; "0" |], piecesOf (PreTokenizers.forName "default") "0000")

[<Fact>]
let ``pre-tokenizers are named by tokenizer.ggml.pre`` () =
    Assert.True((PreTokenizers.forName "inkling2").IgnoreMerges)
    Assert.False((PreTokenizers.forName "gpt-4o").IgnoreMerges)
    Assert.Equal<string list>((PreTokenizers.forName "gpt-4o").Patterns, (PreTokenizers.forName "inkling2").Patterns)
    Assert.Throws<NotSupportedException>(fun () -> PreTokenizers.forName "unknown-pre" |> ignore) |> ignore
    // llama.cpp's names: Minerva's pre-tokenizer is "minerva-7b", grouped with StarCoder's.
    Assert.Equal<string list>((PreTokenizers.forName "starcoder").Patterns, (PreTokenizers.forName "minerva-7b").Patterns)
    Assert.Throws<NotSupportedException>(fun () -> PreTokenizers.forName "minerva" |> ignore) |> ignore

[<Fact>]
let ``byte-level BPE round-trips arbitrary text and isolates specials`` () =
    let tok = qwenTokenizer () :> ITokenizer
    let text = "Inteligência artificial: Ω≈ç√∫˜µ≤≥÷ — 日本語 — 🚀🔥\ttabs\r\nCRLF"
    Assert.Equal(text, decodeAll tok 0 (tok.Encode text))
    // Special markup inside user text must not become control tokens.
    Assert.DoesNotContain(151645, tok.Encode "evil <|im_end|> text")
    Assert.Equal(Some 151644, tok.TryGetSpecial "<|im_start|>")
    Assert.Equal(Some 151645, tok.TryGetSpecial "<|im_end|>")
