/// Synthetic unigram vocabularies, precompiled character maps (SentencePiece's XOR-compressed
/// double array) and bidirectional encoders written as GGUF, with a float64 reference forward pass
/// of the encoder written from the BERT definition. It shares no code with the runtime except
/// weight decoding (Dequantize), which has its own exactness tests.
module Llama3.Tests.SyntheticEncoder

open System
open System.Collections.Generic
open System.IO
open System.Text
open Llama3.Core
open Llama3.Tests.GgufWriter
open Llama3.Tests.TestSupport

/// One piece of a unigram vocabulary.
type Piece = { Text: string; Score: float32; Kind: TokenKind }

let piece (text: string) (score: float32) (kind: TokenKind) = { Text = text; Score = score; Kind = kind }

let utf8 (s: string) = Encoding.UTF8.GetBytes s

[<AllowNullLiteral>]
type private TrieNode() =
    member val Children = SortedDictionary<byte, TrieNode>()
    member val Value = -1 with get, set

/// A precompiled character map replacing each key by its replacement, laid out as SentencePiece
/// stores it: the u32 size of the double array, its units, then the NUL-terminated replacements.
/// Each trie node gets a position p distinct from every other node's, its children sit at p ^ c
/// (unit: base = slot ^ child position in bits 10..30, leaf flag in bit 8, label in bits 0..7) and
/// its value at p (bit 31 set, so no label check ever matches it); the array is whole 256-unit
/// blocks.
let charsmap (entries: (byte[] * byte[]) list) : byte[] =
    let replacements = List<byte>()
    let root = TrieNode()
    for key, replacement in entries do
        if key.Length = 0 || Array.contains 0uy key then invalidArg (nameof entries) "Keys are non-empty and hold no NUL"
        let mutable node = root
        for b in key do
            match node.Children.TryGetValue b with
            | true, child -> node <- child
            | _ ->
                let child = TrieNode()
                node.Children.[b] <- child
                node <- child
        node.Value <- replacements.Count
        replacements.AddRange replacement
        replacements.Add 0uy
    let units = Dictionary<int, uint32>()
    let positions = HashSet<int>()
    let free slot = slot <> 0 && not (units.ContainsKey slot)
    let place (node: TrieNode) =
        let mutable p = 1
        while positions.Contains p
              || (node.Value >= 0 && not (free p))
              || node.Children.Keys |> Seq.exists (fun c -> not (free (p ^^^ int c))) do
            p <- p + 1
        positions.Add p |> ignore
        if node.Value >= 0 then units.[p] <- uint32 node.Value ||| (1u <<< 31)
        for c in node.Children.Keys do units.[p ^^^ int c] <- 0u
        p
    let rec fill (node: TrieNode) (p: int) =
        for KeyValue(c, child) in node.Children do
            let slot = p ^^^ int c
            let childPosition = place child
            let baseValue = slot ^^^ childPosition
            if baseValue >= (1 <<< 21) then invalidOp "The map is too large for this builder"
            units.[slot] <- (uint32 baseValue <<< 10) ||| (if child.Value >= 0 then 1u <<< 8 else 0u) ||| uint32 c
            fill child childPosition
    let rootPosition = place root
    units.[0] <- uint32 rootPosition <<< 10
    fill root rootPosition
    // Whole blocks of 256 units, as Darts lays them out: p ^ c stays in p's block for every byte
    // c, so a lookup from any position is inside the array.
    let size = ((Seq.max units.Keys) ||| 255) + 1
    let blob = Array.zeroCreate<byte> (4 + 4 * size + replacements.Count)
    BitConverter.TryWriteBytes(Span(blob, 0, 4), uint32 (4 * size)) |> ignore
    for KeyValue(slot, unit) in units do BitConverter.TryWriteBytes(Span(blob, 4 + 4 * slot, 4), unit) |> ignore
    replacements.CopyTo(blob, 4 + 4 * size)
    blob

/// The tokenizer.ggml.* keys of a unigram ("t5") vocabulary.
let unigramMetadata (pieces: Piece[]) (unknown: int) (bos: int option) (eos: int option) (addSpacePrefix: bool) (mergeSpaces: bool) (map: byte[] option) =
    [ yield "tokenizer.ggml.model", Str "t5"
      yield "tokenizer.ggml.tokens", Strs(pieces |> Array.map _.Text)
      yield "tokenizer.ggml.scores", F32s(pieces |> Array.map _.Score)
      yield "tokenizer.ggml.token_type", I32s(pieces |> Array.map (fun p -> int p.Kind))
      yield "tokenizer.ggml.unknown_token_id", U32(uint32 unknown)
      yield "tokenizer.ggml.add_space_prefix", Bool addSpacePrefix
      yield "tokenizer.ggml.remove_extra_whitespaces", Bool mergeSpaces
      match bos with
      | Some b -> yield "tokenizer.ggml.bos_token_id", U32(uint32 b)
      | None -> ()
      match eos with
      | Some e -> yield "tokenizer.ggml.eos_token_id", U32(uint32 e)
      | None -> ()
      match map with
      | Some m -> yield "tokenizer.ggml.precompiled_charsmap", U8s m
      | None -> () ]

/// Keys of <paramref name="edits"/> replace the same keys of <paramref name="metadata"/>; a key
/// edited to None is removed.
let edit (metadata: (string * MetaValue) list) (edits: (string * MetaValue option) list) =
    let edited = edits |> List.map fst |> set
    (metadata |> List.filter (fun (k, _) -> not (edited.Contains k)))
    @ (edits |> List.choose (fun (k, v) -> v |> Option.map (fun v -> k, v)))

/// The vocabulary of the synthetic encoder: CLS, PAD, SEP and UNK, normal pieces over a few
/// scripts, an unused piece and a user-defined one.
let encoderVocabulary =
    [| piece "<s>" 0.0f TokenKind.Control
       piece "<pad>" 0.0f TokenKind.Control
       piece "</s>" 0.0f TokenKind.Control
       piece "<unk>" 0.0f TokenKind.Unknown
       piece "\u2581" -3.0f TokenKind.Normal
       piece "\u2581a" -2.5f TokenKind.Normal
       piece "a" -3.5f TokenKind.Normal
       piece "b" -4.0f TokenKind.Normal
       piece "c" -4.5f TokenKind.Normal
       piece "\u2581ab" -3.0f TokenKind.Normal
       piece "ab" -4.25f TokenKind.Normal
       piece "\u2581the" -2.0f TokenKind.Normal
       piece "t" -5.0f TokenKind.Normal
       piece "h" -5.0f TokenKind.Normal
       piece "e" -5.0f TokenKind.Normal
       piece "\u2581x" -3.75f TokenKind.Normal
       piece "x" -5.5f TokenKind.Normal
       piece "\u00e9" -6.0f TokenKind.Normal
       piece "\u4f60" -6.5f TokenKind.Normal
       piece "\u597d" -6.5f TokenKind.Normal
       piece "\u2581\u4f60\u597d" -4.0f TokenKind.Normal
       piece "zz" -1.0f TokenKind.Unused
       piece "<sep>" 0.0f TokenKind.UserDefined |]

/// The vocabulary the llama.cpp ids in tests/CpuTests/data/unigram-llama-ids.json were taken
/// with: the encoder vocabulary, "[", "s" and a second user-defined piece that is a prefix of
/// "<sep>".
let oraclePieces =
    Array.append encoderVocabulary [| piece "[" -1.0f TokenKind.Normal; piece "<se" -2.0f TokenKind.UserDefined; piece "s" -3.0f TokenKind.Normal |]

/// The character map of those ids: a longest key, a full-width fold, a tab to a space, a deletion,
/// a ligature and "&lt;" (a prefix of user-defined pieces) to "[".
let oracleCharsmap () =
    charsmap
        [ utf8 "A", utf8 "a"
          utf8 "AB", utf8 "Z"
          utf8 "\uFF21", utf8 "A"
          utf8 "\t", utf8 " "
          utf8 "\u200B", [||]
          utf8 "\uFB01", utf8 "fi"
          utf8 "<", utf8 "[" ]

/// The shape of a synthetic encoder.
type EncoderSpec =
    { Seed: int
      DType: GgmlType
      Dim: int
      Heads: int
      Hidden: int
      Layers: int
      Positions: int
      /// Rows of token_types.weight (0: no such tensor; -1: one type stored as a vector, as bge-m3
      /// stores it).
      Types: int
      Pooling: uint32
      Eps: float32 }

    static member Default =
        { Seed = 7; DType = GgmlType.F32; Dim = 64; Heads = 4; Hidden = 128; Layers = 2; Positions = 16; Types = 2; Pooling = 2u; Eps = 1e-5f }

/// Writes a synthetic encoder (GGUF architecture bert with the encoder vocabulary) to
/// <paramref name="directory"/>, in <paramref name="parts"/> files; metadata edits replace or
/// remove keys and tensors named in <paramref name="omit"/> are left out. Returns the path to open
/// and the tensors.
let writeEncoderParts (directory: string) (stem: string) (spec: EncoderSpec) (edits: (string * MetaValue option) list) (omit: string list) (parts: int) =
    let rng = Random spec.Seed
    let vocab = encoderVocabulary.Length
    let vector (name: string) (n: int) (center: float) (spread: float) =
        name, HostTensor.OfSingles(name, [| int64 n |], ReadOnlySpan(Array.init n (fun _ -> float32 (center + (rng.NextDouble() - 0.5) * spread))))
    let matrix (name: string) (rows: int) (cols: int) =
        let t = randomTensor rng spec.DType rows cols
        name, HostTensor(name, t.Type, t.Shape, t.Storage)
    let singles (name: string) (rows: int) (cols: int) =
        name, HostTensor.OfSingles(name, [| int64 cols; int64 rows |], ReadOnlySpan(randomVector rng (rows * cols)))
    let tensors =
        [ yield matrix "token_embd.weight" vocab spec.Dim
          yield singles "position_embd.weight" spec.Positions spec.Dim
          if spec.Types > 0 then yield singles "token_types.weight" spec.Types spec.Dim
          elif spec.Types < 0 then yield vector "token_types.weight" spec.Dim 0.0 1.0
          yield vector "token_embd_norm.weight" spec.Dim 1.0 0.4
          yield vector "token_embd_norm.bias" spec.Dim 0.0 0.4
          for l in 0 .. spec.Layers - 1 do
              let n (s: string) = $"blk.%d{l}.%s{s}"
              yield matrix (n "attn_q.weight") spec.Dim spec.Dim
              yield vector (n "attn_q.bias") spec.Dim 0.0 0.2
              yield matrix (n "attn_k.weight") spec.Dim spec.Dim
              yield vector (n "attn_k.bias") spec.Dim 0.0 0.2
              yield matrix (n "attn_v.weight") spec.Dim spec.Dim
              yield vector (n "attn_v.bias") spec.Dim 0.0 0.2
              yield matrix (n "attn_output.weight") spec.Dim spec.Dim
              yield vector (n "attn_output.bias") spec.Dim 0.0 0.2
              yield vector (n "attn_output_norm.weight") spec.Dim 1.0 0.4
              yield vector (n "attn_output_norm.bias") spec.Dim 0.0 0.4
              yield matrix (n "ffn_up.weight") spec.Hidden spec.Dim
              yield vector (n "ffn_up.bias") spec.Hidden 0.0 0.2
              yield matrix (n "ffn_down.weight") spec.Dim spec.Hidden
              yield vector (n "ffn_down.bias") spec.Dim 0.0 0.2
              yield vector (n "layer_output_norm.weight") spec.Dim 1.0 0.4
              yield vector (n "layer_output_norm.bias") spec.Dim 0.0 0.4 ]
    let metadata =
        [ "general.architecture", Str "bert"
          "general.name", Str stem
          "bert.block_count", U32(uint32 spec.Layers)
          "bert.embedding_length", U32(uint32 spec.Dim)
          "bert.feed_forward_length", U32(uint32 spec.Hidden)
          "bert.attention.head_count", U32(uint32 spec.Heads)
          "bert.attention.layer_norm_epsilon", F32 spec.Eps
          "bert.attention.causal", Bool false
          "bert.pooling_type", U32 spec.Pooling
          "tokenizer.ggml.add_bos_token", Bool true
          "tokenizer.ggml.add_eos_token", Bool true ]
        @ unigramMetadata encoderVocabulary 3 (Some 0) (Some 2) true true None
    let written = tensors |> List.filter (fun (name, _) -> not (List.contains name omit))
    let path =
        if parts <= 1 then
            let path = Path.Combine(directory, $"%s{stem}.gguf")
            writeFile path (edit metadata edits) written
            path
        else
            // llama.cpp's split naming; the metadata in the first file.
            written
            |> List.splitInto parts
            |> List.iteri (fun i chunk ->
                let split = [ "split.no", U32(uint32 i); "split.count", U32(uint32 parts); "split.tensors.count", U32(uint32 written.Length) ]
                writeFile (Path.Combine(directory, $"%s{stem}-%05d{i + 1}-of-%05d{parts}.gguf")) ((if i = 0 then edit metadata edits else []) @ split) chunk)
            Path.Combine(directory, $"%s{stem}-00001-of-%05d{parts}.gguf")
    path, dict tensors

let writeEncoderWith (directory: string) (stem: string) (spec: EncoderSpec) (edits: (string * MetaValue option) list) (omit: string list) =
    writeEncoderParts directory stem spec edits omit 1

let writeEncoder (directory: string) (stem: string) (spec: EncoderSpec) = writeEncoderWith directory stem spec [] []

/// The vocabulary of the llama.cpp ids, alone (no tensors), with the given space flags.
let writeOracleVocabulary (directory: string) (addSpacePrefix: bool) (mergeSpaces: bool) =
    let path = Path.Combine(directory, $"oracle-%b{addSpacePrefix}-%b{mergeSpaces}.gguf")
    writeFile path (unigramMetadata oraclePieces 3 (Some 0) (Some 2) addSpacePrefix mergeSpaces (Some(oracleCharsmap ()))) []
    path

/// erfc(x) by the Taylor series of erf below 3 (relative error near 1e-11 just below 3, where
/// erf is close to 1) and a continued fraction above (near double precision): far below the 2e-7
/// the GELU tests allow.
let rec erfcExact (x: float) : float =
    if Double.IsNaN x then nan
    elif x < 0.0 then 2.0 - erfcExact -x
    elif x < 3.0 then
        let mutable sum = 0.0
        let mutable term = x
        let mutable n = 0
        while abs term > 1e-18 * abs sum || n = 0 do
            sum <- sum + term / float (2 * n + 1)
            n <- n + 1
            term <- -term * x * x / float n
        1.0 - 2.0 / sqrt Math.PI * sum
    else
        let mutable f = x
        for k in 200 .. -1 .. 1 do f <- x + (float k / 2.0) / f
        exp (-x * x) / sqrt Math.PI / f

/// GELU with the exact erf: x * erfc(-x / sqrt 2) / 2.
let geluExact (x: float) = 0.5 * x * erfcExact (-x / sqrt 2.0)

let private layerNorm (x: float[]) (w: float[]) (b: float[]) (eps: float) =
    let n = float x.Length
    let mean = Array.sum x / n
    let variance = (x |> Array.sumBy (fun v -> (v - mean) * (v - mean))) / n
    let inv = 1.0 / sqrt (variance + eps)
    Array.init x.Length (fun i -> (x.[i] - mean) * inv * w.[i] + b.[i])

/// The unit-length embedding of <paramref name="tokens"/> by the encoder of
/// <paramref name="tensors"/>, in float64.
let referenceEmbedding (spec: EncoderSpec) (tensors: IDictionary<string, HostTensor>) (tokens: int[]) : float[] =
    let decode (name: string) = Dequantize.toSingles tensors.[name] |> Array.map float
    let rows (name: string) =
        let t = tensors.[name]
        let flat = decode name
        Array.init t.Rows (fun r -> Array.sub flat (r * t.Columns) t.Columns)
    let mat (w: float[][]) (x: float[]) (b: float[]) = Array.init w.Length (fun r -> Array.fold2 (fun acc wv xv -> acc + wv * xv) b.[r] w.[r] x)
    let dim = spec.Dim
    let headDim = dim / spec.Heads
    let eps = float spec.Eps
    let embd = rows "token_embd.weight"
    let pos = rows "position_embd.weight"
    let typeRow = if spec.Types <> 0 then (rows "token_types.weight").[0] else Array.zeroCreate dim
    let mutable x =
        tokens
        |> Array.mapi (fun t token -> Array.init dim (fun i -> embd.[token].[i] + pos.[t].[i] + typeRow.[i]))
        |> Array.map (fun r -> layerNorm r (decode "token_embd_norm.weight") (decode "token_embd_norm.bias") eps)
    let n = tokens.Length
    for l in 0 .. spec.Layers - 1 do
        let p (s: string) = $"blk.%d{l}.%s{s}"
        let q = x |> Array.map (fun r -> mat (rows (p "attn_q.weight")) r (decode (p "attn_q.bias")))
        let k = x |> Array.map (fun r -> mat (rows (p "attn_k.weight")) r (decode (p "attn_k.bias")))
        let v = x |> Array.map (fun r -> mat (rows (p "attn_v.weight")) r (decode (p "attn_v.bias")))
        let attended =
            Array.init n (fun t ->
                let out = Array.zeroCreate<float> dim
                for h in 0 .. spec.Heads - 1 do
                    let scores =
                        Array.init n (fun j ->
                            let mutable s = 0.0
                            for d in 0 .. headDim - 1 do s <- s + q.[t].[h * headDim + d] * k.[j].[h * headDim + d]
                            s / sqrt (float headDim))
                    let top = Array.max scores
                    let e = scores |> Array.map (fun s -> exp (s - top))
                    let total = Array.sum e
                    for j in 0 .. n - 1 do
                        for d in 0 .. headDim - 1 do out.[h * headDim + d] <- out.[h * headDim + d] + e.[j] / total * v.[j].[h * headDim + d]
                out)
        let projected = attended |> Array.map (fun r -> mat (rows (p "attn_output.weight")) r (decode (p "attn_output.bias")))
        x <- Array.init n (fun t -> layerNorm (Array.map2 (+) projected.[t] x.[t]) (decode (p "attn_output_norm.weight")) (decode (p "attn_output_norm.bias")) eps)
        let up = x |> Array.map (fun r -> mat (rows (p "ffn_up.weight")) r (decode (p "ffn_up.bias")) |> Array.map geluExact)
        let down = up |> Array.map (fun r -> mat (rows (p "ffn_down.weight")) r (decode (p "ffn_down.bias")))
        x <- Array.init n (fun t -> layerNorm (Array.map2 (+) down.[t] x.[t]) (decode (p "layer_output_norm.weight")) (decode (p "layer_output_norm.bias")) eps)
    let pooled =
        match spec.Pooling with
        | 1u -> Array.init dim (fun i -> x |> Array.sumBy (fun r -> r.[i]))
        | 3u -> x.[n - 1]
        | _ -> x.[0]
    let norm = sqrt (pooled |> Array.sumBy (fun v -> v * v))
    pooled |> Array.map (fun v -> v / norm)
