/// Inkling 2 on the CPU: the loader reads llama.cpp's keys and tensors and refuses what it cannot
/// run; the decoder matches the float64 reference (tools/reference/inkling2_reference.py) on
/// synthetic models with and without the loop, whose sequences cross the sliding window, the
/// relative extent and the log-scale floor; rows compute bit for bit the same however they are
/// split into steps and whichever sequences share a step; recurrent state moves exactly through
/// resets and checkpoint copies; the sequence engine serves many conversations at once, shares
/// prefixes and preempts with exact recomputation; session files are refused.
module Llama3.Tests.InklingTests

open System
open System.IO
open System.Security.Cryptography
open System.Text.Json
open System.Threading
open System.Threading.Tasks
open Xunit
open Llama3
open Llama3.Backend.Cpu
open Llama3.Core
open Llama3.Runtime
open Llama3.Tests.TestSupport
open Llama3.Tests.GgufWriter

let private specOf looped : SyntheticInkling.InklingSpec = { Seed = 2026; Looped = looped; DType = GgmlType.Q8_0 }
let private stemOf looped = if looped then "looped" else "plain"

type private Golden = { Sha256: string; Tokens: int[]; Logits: float[][] }

/// tests/CpuTests/data/inkling2-synthetic.json: the reference's logits of every position.
let private goldens =
    lazy
        (let path = Path.Combine(repoRoot, "tests", "CpuTests", "data", "inkling2-synthetic.json")
         use doc = JsonDocument.Parse(File.ReadAllText path)
         let models = doc.RootElement.GetProperty "models"
         [ for looped in [ false; true ] ->
               let m = models.GetProperty(stemOf looped)
               looped,
               { Sha256 = m.GetProperty("sha256").GetString()
                 Tokens = [| for t in m.GetProperty("tokens").EnumerateArray() -> t.GetInt32() |]
                 Logits = [| for row in m.GetProperty("logits").EnumerateArray() -> [| for v in row.EnumerateArray() -> v.GetDouble() |] |] } ]
         |> Map.ofList)

let private inTemp f = Llama3.Tests.TestFiles.inTempDirectory "llama3-inkling-" f

/// The synthetic file of the golden: the same bytes the reference read.
let private written (dir: string) (looped: bool) =
    let path = SyntheticInkling.write dir (stemOf looped) (specOf looped)
    Assert.Equal(goldens.Value.[looped].Sha256, Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes path)))
    path

let private loadedOf (dir: string) (looped: bool) = ModelLoader.load (written dir looped) None LoadOptions.Default

/// A decoder over the synthetic model: blocks of <paramref name="blockSize"/> tokens, steps of
/// up to 64 rows, <paramref name="slots"/> state slots.
let private decoderOf (model: HostModel) (cpu: CpuBackend) (blockSize: int) (blocks: int) (slots: int) =
    let limits = { MaxRows = 64; MaxTableEntries = 256; MaxSamples = 64 }
    new InklingDecoder(model, cpu, new InklingOperations(cpu), { Blocks = blocks; BlockSize = blockSize; KeySummaries = false }, limits, slots, ValueNone) :> IStepDecoder

/// One sequence's part of a step: positions [first, first + count) of <paramref name="tokens"/>,
/// its KV in <paramref name="table"/> (blocks of <paramref name="blockSize"/>), its state in
/// <paramref name="slot"/>.
type private Part = { Tokens: int[]; First: int; Count: int; Table: int[]; Slot: int }

/// Runs one step of <paramref name="parts"/> (every row sampled); the logits of each part's rows.
let private step (decoder: IStepDecoder) (blockSize: int) (parts: Part list) : float32[][][] =
    let batch = StepBatch(decoder.Limits)
    let mutable row = 0
    let mutable tableAt = 0
    for p in parts do
        Array.blit p.Table 0 batch.Tables tableAt p.Table.Length
        for i in 0 .. p.Count - 1 do
            let position = p.First + i
            batch.Tokens.[row] <- p.Tokens.[position]
            batch.Positions.[row] <- position
            batch.Slots.[row] <- p.Table.[position / blockSize] * blockSize + position % blockSize
            batch.TableOffsets.[row] <- tableAt
            batch.Lengths.[row] <- position + 1
            batch.States.[row] <- p.Slot
            batch.SampleRows.[row] <- row
            row <- row + 1
        tableAt <- tableAt + p.Table.Length
    batch.Rows <- row
    batch.TableLength <- tableAt
    batch.SampleCount <- row
    decoder.Step batch |> ignore
    let mutable at = 0
    [| for p in parts ->
           let rows = Array.init p.Count (fun i -> Array.copy (decoder.Logits(at + i)))
           at <- at + p.Count
           rows |]

/// The logits of every position of <paramref name="tokens"/> fed in chunks of the given sizes
/// (a fresh state in <paramref name="slot"/>).
let private chunked (decoder: IStepDecoder) (blockSize: int) (table: int[]) (slot: int) (tokens: int[]) (chunks: int seq) =
    decoder.CopyStates([| -1 |], [| slot |], 1)
    let all = Collections.Generic.List<float32[]>()
    let mutable first = 0
    for c in chunks do
        let c = min c (tokens.Length - first)
        if c > 0 then
            all.AddRange((step decoder blockSize [ { Tokens = tokens; First = first; Count = c; Table = table; Slot = slot } ]).[0])
            first <- first + c
    Assert.Equal(tokens.Length, first)
    all.ToArray()

let private assertSame (expected: float32[][]) (actual: float32[][]) (what: string) =
    Assert.Equal(expected.Length, actual.Length)
    for i in 0 .. expected.Length - 1 do assertSameBits $"%s{what}: position %d{i}" expected.[i] actual.[i]

let private exactCpu () = new CpuBackend({ CpuOptions.Default with Threads = 3; QuantizedActivations = false })

let private randomTokens (seed: int) (n: int) =
    let rng = Random seed
    Array.init n (fun _ -> rng.Next(0, SyntheticInkling.vocab))

let loopVariants () =
    let data = TheoryData<bool>()
    data.Add false
    data.Add true
    data

let pathVariants () =
    let data = TheoryData<bool, bool>()
    for looped in [ false; true ] do
        for quantized in [ false; true ] do data.Add(looped, quantized)
    data

// ------------------------------------------------------------------------------------------------
// Loading
// ------------------------------------------------------------------------------------------------

[<Theory; MemberData(nameof loopVariants)>]
let ``the loader reads every hyper-parameter and tensor of the file`` (looped: bool) =
    inTemp (fun dir ->
        let loaded = loadedOf dir looped
        try
            let expected = SyntheticInkling.model (specOf looped)
            let c = loaded.Model.Config
            Assert.Equal(expected.Config, c)
            Assert.Equal(Inkling2, c.Architecture)
            // The logits stop at the unpadded vocabulary; the classifier keeps its padding rows.
            Assert.Equal(SyntheticInkling.vocab, c.VocabSize)
            Assert.Equal(SyntheticInkling.paddedVocab, loaded.Model.Output.Rows)
            // Layers 2 to 5 run three passes in the looped model.
            let visits = c.Inkling.Value.Visits SyntheticInkling.layers
            Assert.Equal<int[]>((if looped then [| 0; 1; 2; 3; 4; 5; 2; 3; 4; 5; 2; 3; 4; 5; 6; 7 |] else [| 0 .. 7 |]), visits)
            let actualLayers = loaded.Model.Inkling.Value.Layers
            for l in 0 .. SyntheticInkling.layers - 1 do
                let a = actualLayers.[l].Tensors |> List.map (fun t -> t.Name, t.Shape, t.Bytes.ToArray())
                let e = expected.Inkling.Value.Layers.[l].Tensors |> List.map (fun t -> t.Name, t.Shape, t.Bytes.ToArray())
                Assert.Equal<(string * int64[] * byte[]) list>(e, a)
            Assert.Empty loaded.Model.Layers
            // The tensors outside the layers, byte for byte.
            let bytesOf (t: HostTensor) = t.Name, t.Shape, t.Bytes.ToArray()
            let outer (m: HostModel) =
                [ bytesOf m.TokenEmbedding; bytesOf m.OutputNorm; bytesOf m.Output
                  bytesOf m.Inkling.Value.TokenNorm; bytesOf m.Inkling.Value.OutputQuery ]
            Assert.Equal<(string * int64[] * byte[]) list>(outer expected, outer loaded.Model)
        finally
            for r in loaded.Resources do r.Dispose())

let private refusalOf (looped: bool) edit : exn =
    inTemp (fun dir ->
        let path = SyntheticInkling.writeEdited dir "damaged" (specOf looped) edit
        Assert.ThrowsAny<exn>(fun () ->
            let loaded = ModelLoader.load path None LoadOptions.Default
            for r in loaded.Resources do r.Dispose()))

/// The key set to <paramref name="value"/> (replaced, or added when absent).
let private setKey (key: string) (value: MetaValue) (metadata: (string * MetaValue) list, tensors) =
    (if List.exists (fun (k, _) -> k = key) metadata then metadata |> List.map (fun (k, v) -> if k = key then k, value else k, v)
     else metadata @ [ key, value ]),
    tensors

let private dropKey (key: string) (metadata: (string * MetaValue) list, tensors) =
    metadata |> List.filter (fun (k, _) -> k <> key), tensors

let private dropTensor (name: string) (metadata, tensors: (string * HostTensor) list) =
    metadata, tensors |> List.filter (fun (n, _) -> n <> name)

/// Replaces a tensor by zeros of another shape.
let private reshapeTensor (name: string) (shape: int64[]) (metadata, tensors: (string * HostTensor) list) =
    let zeros = Array.zeroCreate<float32> (shape |> Array.fold (fun a d -> a * int d) 1)
    metadata,
    tensors |> List.map (fun (n, t) -> if n = name then n, HostTensor.OfSingles(t.Name, shape, ReadOnlySpan zeros) else n, t)

[<Fact>]
let ``the loader refuses what it cannot run exactly`` () =
    let refuses (looped: bool) (expectedType: Type) (fragment: string) edit =
        let e = refusalOf looped edit
        Assert.True(expectedType.IsInstanceOfType e, $"%s{fragment}: %s{e.GetType().Name}: %s{e.Message}")
        Assert.Contains(fragment, e.Message)
    // A single pass of a loop not trained for a varying number of passes.
    refuses true typeof<InvalidOperationException> "invalid loop core" (setKey "inkling2_loop.loop.count" (U32 1u))
    // Layers of different head counts, and a per-layer count of another depth.
    refuses false typeof<NotSupportedException> "differs between layers" (setKey "inkling2.attention.head_count_kv" (I32s [| 2; 2; 2; 1; 2; 2; 2; 2 |]))
    refuses false typeof<InvalidDataException> "7 values for 8 layers" (setKey "inkling2.attention.head_count_kv" (I32s [| 2; 2; 2; 2; 2; 2; 2 |]))
    // A count past 32 bits is damage, not a window.
    refuses false typeof<InvalidDataException> "does not fit" (setKey "inkling2.attention.sliding_window" (U64((1UL <<< 32) + 6UL)))
    // Window layers of another head size, and multi-token-prediction layers.
    refuses false typeof<NotSupportedException> "key_length_swa" (setKey "inkling2.attention.key_length_swa" (U32 8u))
    refuses false typeof<NotSupportedException> "multi-token" (setKey "inkling2.nextn_predict_layers" (U32 1u))
    // A SiTU whose linear cap divides by zero.
    refuses false typeof<InvalidOperationException> "SiTU" (setKey "inkling2.activation.situ_linear_beta" (F32 0.0f))
    // A tokenizer past the unpadded vocabulary.
    refuses false typeof<InvalidDataException> "unpadded vocabulary" (setKey "inkling2.vocab_size_unpadded" (U32(uint32 (SyntheticInkling.vocab - 1))))
    // A sliding-window pattern of another depth.
    refuses false typeof<InvalidDataException> "sliding-window pattern" (setKey "inkling2.attention.sliding_window_pattern" (Bools [| true; false |]))
    // A key llama.cpp requires.
    refuses false typeof<InvalidDataException> "relative_extent" (dropKey "inkling2.attention.relative_extent")
    refuses false typeof<InvalidDataException> "expert_used_count" (dropKey "inkling2.expert_used_count")
    // Keys llama.cpp requires of Inkling 2, and a padded vocabulary other than the embedding's rows.
    refuses false typeof<InvalidDataException> "layer_norm_rms_epsilon" (dropKey "inkling2.attention.layer_norm_rms_epsilon")
    refuses false typeof<InvalidDataException> "expert_feed_forward_length" (dropKey "inkling2.expert_feed_forward_length")
    refuses false typeof<InvalidDataException> "vocab_size" (setKey "inkling2.vocab_size" (U32(uint32 (SyntheticInkling.paddedVocab + 1))))
    // A full-attention layer's relative bias sized by the window instead of the extent.
    refuses false typeof<InvalidDataException> "blk.2.attn_rel_bias.weight"
        (reshapeTensor "blk.2.attn_rel_bias.weight" [| int64 SyntheticInkling.relative; int64 SyntheticInkling.window |])
    // A missing tensor of the loop's gates.
    refuses true typeof<Exception> "blk.3.loop_v_ctrl_gain.weight" (dropTensor "blk.3.loop_v_ctrl_gain.weight")
    // A full-attention layer without its per-input norms.
    refuses false typeof<InvalidDataException> "Layer 5: its norms and taps" (dropTensor "blk.5.attn_k_inp_norm.weight")
    // Convolutions of one tap, a negative log-scale alpha.
    refuses false typeof<InvalidOperationException> "convolution of 1 taps" (setKey "inkling2.shortconv.l_cache" (U32 1u))
    refuses false typeof<InvalidOperationException> "logarithmic scale" (setKey "inkling2.attention.log_scale_alpha" (F32 -0.5f))
    // A loop core off the residual blocks, or past the layers.
    refuses true typeof<InvalidOperationException> "invalid loop core" (setKey "inkling2_loop.loop.start" (U32 3u))
    refuses true typeof<InvalidOperationException> "invalid loop core" (setKey "inkling2_loop.loop.end" (U32 10u))
    // The layer count and the width missing or past 32 bits, and a pooling type no file defines:
    // damage, not values.
    refuses false typeof<InvalidDataException> "inkling2.block_count" (dropKey "inkling2.block_count")
    refuses false typeof<InvalidDataException> "does not fit" (setKey "inkling2.block_count" (U64((1UL <<< 32) + 6UL)))
    refuses false typeof<InvalidDataException> "does not fit" (setKey "inkling2.embedding_length" (U64((1UL <<< 32) + 64UL)))
    refuses false typeof<InvalidDataException> "general.architecture" (dropKey "general.architecture")
    refuses false typeof<InvalidDataException> "pooling_type" (setKey "inkling2.pooling_type" (U32 9u))
    refuses false typeof<InvalidDataException> "does not fit" (setKey "inkling2.pooling_type" (U64((1UL <<< 32) + 1UL)))
    refuses false typeof<InvalidDataException> "does not fit" (setKey "general.sampling.top_k" (U64((1UL <<< 32) + 5UL)))
    refuses false typeof<InvalidDataException> "is not an integer" (setKey "inkling2.pooling_type" (Str "1"))
    refuses false typeof<InvalidDataException> "does not fit" (setKey "tokenizer.ggml.eos_token_id" (U64((1UL <<< 32) + 5UL)))
    refuses false typeof<InvalidDataException> "does not fit" (setKey "tokenizer.ggml.eot_token_id" (U64((1UL <<< 32) + 5UL)))
    // A sampling default of another type is no default: the built-in one stays.
    inTemp (fun dir ->
        let path = SyntheticInkling.writeEdited dir "sampling" (specOf false) (setKey "general.sampling.top_k" (Str "40"))
        let loaded = ModelLoader.load path None LoadOptions.Default
        try Assert.Equal(SamplingSettings.Default.TopK, loaded.Sampling.TopK)
        finally
            for r in loaded.Resources do r.Dispose())
    // A BOS or EOS id outside the vocabulary is no token, the 0xFFFFFFFF sentinel included.
    inTemp (fun dir ->
        let edit = setKey "tokenizer.ggml.bos_token_id" (U32 1000000u) >> setKey "tokenizer.ggml.eos_token_id" (U32 0xFFFFFFFFu)
        let loaded = ModelLoader.load (SyntheticInkling.writeEdited dir "ids" (specOf false) edit) None LoadOptions.Default
        try
            Assert.Equal(None, loaded.Tokenizer.BosId)
            Assert.Equal(None, loaded.Tokenizer.EosId)
        finally
            for r in loaded.Resources do r.Dispose())
    // A metadata key or a tensor written twice.
    refuses false typeof<InvalidDataException> "appears twice" (fun (metadata, tensors) -> metadata @ [ "inkling2.block_count", U32 6u ], tensors)
    refuses false typeof<InvalidDataException> "appears twice" (fun (metadata, tensors: (string * HostTensor) list) -> metadata, tensors @ [ List.head tensors ])
    // A full-attention layer with one depth query instead of three, and a loop gate of another rank.
    refuses false typeof<InvalidDataException> "blk.2.attn_res_query.weight" (reshapeTensor "blk.2.attn_res_query.weight" [| int64 SyntheticInkling.dim; 1L |])
    refuses true typeof<InvalidDataException> "blk.2.loop_q_ctrl_down.weight"
        (reshapeTensor "blk.2.loop_q_ctrl_down.weight" [| int64 (2 * SyntheticInkling.dim); int64 (SyntheticInkling.gateRank + 1) |])

/// Loads a damaged-but-valid variant of the synthetic file and returns its model (resources released).
let private loadEdited (looped: bool) edit (check: HostModel -> unit) =
    inTemp (fun dir ->
        let loaded = ModelLoader.load (SyntheticInkling.writeEdited dir "variant" (specOf looped) edit) None LoadOptions.Default
        try check loaded.Model
        finally
            for r in loaded.Resources do r.Dispose())

[<Fact>]
let ``the loader takes every encoding llama.cpp takes`` () =
    let expected = (SyntheticInkling.model (specOf false)).Config
    // The window pattern as 0/1 integers, per-layer head counts as uniform arrays, no dense FFN size.
    loadEdited false
        (setKey "inkling2.attention.sliding_window_pattern" (I32s(SyntheticInkling.pattern |> Array.map (fun b -> if b then 1 else 0)))
         >> setKey "inkling2.attention.head_count" (I32s(Array.create SyntheticInkling.layers SyntheticInkling.heads))
         >> setKey "inkling2.expert_used_count" (I32s(Array.create SyntheticInkling.layers SyntheticInkling.used))
         >> dropKey "inkling2.feed_forward_length"
         >> setKey "inkling2.attention.key_length_swa" (U32(uint32 SyntheticInkling.headDim)))
        (fun m -> Assert.Equal(expected, m.Config))
    // A loop trained for a varying number of passes may run one: every layer is then visited once,
    // and the decoder computes the same bits in one step and one token per step.
    loadEdited true
        (setKey "inkling2_loop.loop.varying" (Bool true) >> setKey "inkling2_loop.loop.count" (U32 1u))
        (fun m ->
            let loop = m.Config.Inkling.Value.Loop.Value
            Assert.True(loop.Varying)
            Assert.Equal(1, loop.Passes)
            Assert.Equal<int[]>([| 0 .. 7 |], m.Config.Inkling.Value.Visits SyntheticInkling.layers)
            use cpu = exactCpu ()
            use decoder = decoderOf m cpu 4 16 2
            let tokens = randomTokens 41 19
            let whole = chunked decoder 4 [| 0 .. 7 |] 0 tokens [ tokens.Length ]
            Assert.All(whole, fun row -> Assert.All(row, fun v -> Assert.True(Single.IsFinite v)))
            assertSame whole (chunked decoder 4 [| 0 .. 7 |] 1 tokens (Seq.replicate tokens.Length 1)) "one token per step"
            // The same tensors without the loop's gates, as a plain inkling2 file, compute the same bits.
            let plainOf (metadata: (string * MetaValue) list, tensors: (string * HostTensor) list) =
                [ for (k, v) in metadata do
                      if k = "general.architecture" then yield k, Str "inkling2"
                      elif k.StartsWith "inkling2_loop.loop." then ()
                      elif k.StartsWith "inkling2_loop." then yield "inkling2." + k.Substring "inkling2_loop.".Length, v
                      else yield k, v ],
                tensors |> List.filter (fun (n, _) -> not (n.Contains ".loop_"))
            loadEdited true plainOf (fun plain ->
                Assert.True(plain.Config.Inkling.Value.Loop.IsNone)
                use cpu2 = exactCpu ()
                use other = decoderOf plain cpu2 4 16 2
                assertSame whole (chunked other 4 [| 0 .. 7 |] 0 tokens [ tokens.Length ]) "the plain model"))

// ------------------------------------------------------------------------------------------------
// The forward against the float64 reference
// ------------------------------------------------------------------------------------------------

[<Theory; MemberData(nameof loopVariants)>]
let ``the decoder matches the float64 reference at every position`` (looped: bool) =
    inTemp (fun dir ->
        let loaded = loadedOf dir looped
        try
            use cpu = exactCpu ()
            use decoder = decoderOf loaded.Model cpu 4 16 2
            let g = goldens.Value.[looped]
            // The sequence crosses the window (6), the relative extent (5) and the log floor (4).
            Assert.True(g.Tokens.Length > SyntheticInkling.window + 4)
            let logits = chunked decoder 4 [| 0 .. 15 |] 0 g.Tokens [ g.Tokens.Length ]
            for p in 0 .. g.Tokens.Length - 1 do
                let expected = g.Logits.[p]
                Assert.Equal(expected.Length, logits.[p].Length)
                let worst = Array.map2 (fun (a: float32) b -> abs (float a - b)) logits.[p] expected |> Array.max
                Assert.True(worst < 1e-3, $"position %d{p}: %g{worst}")
                Assert.Equal(argmax (Array.map float32 expected), argmax logits.[p])
        finally
            for r in loaded.Resources do r.Dispose())

// ------------------------------------------------------------------------------------------------
// Steps, rows and recurrent state

[<Theory; MemberData(nameof pathVariants)>]
let ``steps allocate nothing in steady state`` (looped: bool, quantized: bool) =
    inTemp (fun dir ->
        let loaded = loadedOf dir looped
        try
            // One thread: every chunk runs on the calling thread, whose allocations are counted.
            use cpu = new CpuBackend({ CpuOptions.Default with Threads = 1; QuantizedActivations = quantized })
            use decoder = decoderOf loaded.Model cpu 4 64 8
            let batch = StepBatch(decoder.Limits)
            let tokens = randomTokens 51 200
            // Four sequences in slots 0..3 over blocks [16 s, 16 s + 16), decoded one row each per
            // step after a prompt of eight tokens, every row sampled.
            decoder.CopyStates([| -1; -1; -1; -1 |], [| 0; 1; 2; 3 |], 4)
            let fill (first: int) (count: int) =
                let mutable row = 0
                for sq in 0 .. 3 do
                    for b in 0 .. 15 do batch.Tables.[16 * sq + b] <- 16 * sq + b
                    for i in 0 .. count - 1 do
                        let position = first + i
                        batch.Tokens.[row] <- tokens.[(position + 37 * sq) % tokens.Length]
                        batch.Positions.[row] <- position
                        batch.Slots.[row] <- (16 * sq + (position >>> 2)) * 4 + (position &&& 3)
                        batch.TableOffsets.[row] <- 16 * sq
                        batch.Lengths.[row] <- position + 1
                        batch.States.[row] <- sq
                        batch.SampleRows.[row] <- row
                        row <- row + 1
                batch.Rows <- row
                batch.TableLength <- 64
                batch.SampleCount <- row
                decoder.Step batch |> ignore
            fill 0 8
            for position in 8 .. 23 do fill position 1
            let windows =
                [| for window in 0 .. 2 ->
                       let before = GC.GetAllocatedBytesForCurrentThread()
                       for position in 24 + 8 * window .. 31 + 8 * window do fill position 1
                       GC.GetAllocatedBytesForCurrentThread() - before |]
            Assert.True(Array.forall ((=) 0L) windows, $"bytes allocated per window of 8 steps: %A{windows}")
        finally
            for r in loaded.Resources do r.Dispose())
// ------------------------------------------------------------------------------------------------

[<Theory; MemberData(nameof loopVariants)>]
let ``rows compute bit for bit the same however the sequence is split into steps`` (looped: bool) =
    inTemp (fun dir ->
        let loaded = loadedOf dir looped
        try
            for quantized in [ false; true ] do
                use cpu = new CpuBackend({ CpuOptions.Default with Threads = 3; QuantizedActivations = quantized })
                use decoder = decoderOf loaded.Model cpu 4 32 4
                let tokens = randomTokens 7 61
                let table = [| 0 .. 15 |]
                let whole = chunked decoder 4 table 0 tokens [ tokens.Length ]
                assertSame whole (chunked decoder 4 table 1 tokens (Seq.replicate tokens.Length 1)) "one token per step"
                let rng = Random 11
                for trial in 1 .. 4 do
                    let sizes = Seq.initInfinite (fun _ -> rng.Next(1, 12)) |> Seq.truncate tokens.Length |> Array.ofSeq
                    assertSame whole (chunked decoder 4 table (trial % 4) tokens sizes) $"chunks %A{sizes}"
        finally
            for r in loaded.Resources do r.Dispose())

[<Theory; MemberData(nameof loopVariants)>]
let ``sequences sharing a step compute what each computes alone`` (looped: bool) =
    inTemp (fun dir ->
        let loaded = loadedOf dir looped
        try
            use cpu = exactCpu ()
            use decoder = decoderOf loaded.Model cpu 4 48 4
            let seqs = [| randomTokens 1 23; randomTokens 2 9; randomTokens 3 40 |]
            let tables = [| [| 0 .. 9 |]; [| 10 .. 19 |]; [| 20 .. 31 |] |]
            let alone = seqs |> Array.mapi (fun i t -> chunked decoder 4 tables.[i] i t [ t.Length ])
            // Together, in steps of uneven chunks: a decoding row next to prompt chunks.
            for i in 0 .. 2 do decoder.CopyStates([| -1 |], [| i |], 1)
            let together = Array.init 3 (fun _ -> Collections.Generic.List<float32[]>())
            let at = Array.zeroCreate<int> 3
            let rng = Random 5
            while Array.exists2 (fun (t: int[]) a -> a < t.Length) seqs at do
                let parts =
                    [ for i in 0 .. 2 do
                          if at.[i] < seqs.[i].Length then
                              let count = min (seqs.[i].Length - at.[i]) (if i = 1 then 1 else rng.Next(1, 9))
                              yield i, { Tokens = seqs.[i]; First = at.[i]; Count = count; Table = tables.[i]; Slot = i } ]
                let out = step decoder 4 (List.map snd parts)
                parts |> List.iteri (fun k (i, p) ->
                    together.[i].AddRange out.[k]
                    at.[i] <- at.[i] + p.Count)
            for i in 0 .. 2 do assertSame alone.[i] (together.[i].ToArray()) $"sequence %d{i}"
        finally
            for r in loaded.Resources do r.Dispose())

[<Theory; MemberData(nameof loopVariants)>]
let ``a checkpointed state continues exactly and a reset state forgets everything`` (looped: bool) =
    inTemp (fun dir ->
        let loaded = loadedOf dir looped
        try
            use cpu = exactCpu ()
            use decoder = decoderOf loaded.Model cpu 4 32 4
            let tokens = randomTokens 9 37
            let table = [| 0 .. 9 |]
            let whole = chunked decoder 4 table 0 tokens [ tokens.Length ]
            // Slot 0 runs to position 20, its state is checkpointed into slot 2, then runs on.
            decoder.CopyStates([| -1 |], [| 0 |], 1)
            let head = (step decoder 4 [ { Tokens = tokens; First = 0; Count = 20; Table = table; Slot = 0 } ]).[0]
            decoder.CopyStates([| 0 |], [| 2 |], 1)
            let tail = (step decoder 4 [ { Tokens = tokens; First = 20; Count = 17; Table = table; Slot = 0 } ]).[0]
            assertSame whole (Array.append head tail) "the original"
            // A fork: another sequence shares the first five blocks and resumes from the checkpoint
            // (slot 2 copied into slot 1, after slot 1 was filled with another sequence's state).
            chunked decoder 4 [| 20 .. 29 |] 1 (randomTokens 10 30) [ 30 ] |> ignore
            decoder.CopyStates([| 2 |], [| 1 |], 1)
            let forked = Array.append table.[0..4] [| 10 .. 14 |]
            let resumed = (step decoder 4 [ { Tokens = tokens; First = 20; Count = 17; Table = forked; Slot = 1 } ]).[0]
            assertSame whole.[20..] resumed "the fork"
            // A reset slot after another sequence ran in it computes what a fresh one does.
            assertSame whole (chunked decoder 4 [| 20 .. 29 |] 1 tokens [ 5; 32 ]) "after a reset"
            // Deliberate bug: resuming at position 20 from another sequence's state (no checkpoint
            // copy) changes what the next rows compute; the state is what carries the past.
            chunked decoder 4 [| 20 .. 29 |] 1 (randomTokens 12 20) [ 20 ] |> ignore
            let wrong = (step decoder 4 [ { Tokens = tokens; First = 20; Count = 17; Table = forked; Slot = 1 } ]).[0]
            Assert.NotEqual<float32[]>(whole.[20], wrong.[0])
            // A slot whose history ends at another position is refused before anything runs.
            let e = Assert.Throws<ArgumentOutOfRangeException>(fun () ->
                step decoder 4 [ { Tokens = tokens; First = 20; Count = 3; Table = forked; Slot = 1 } ] |> ignore)
            Assert.Contains("holds the history before position 37", e.Message)
            // Copies run in order in one call: 0 -> 3 then 3 -> 1 gives slot 1 the checkpoint of
            // slot 0's position (37), and 2 -> 3 then -1 -> 2 leaves 3 at 20 and 2 reset.
            decoder.CopyStates([| 0; 3; 2; -1 |], [| 3; 1; 3; 2 |], 4)
            let longer = Array.append tokens [| 5 |]
            let fromOriginal = (step decoder 4 [ { Tokens = longer; First = 37; Count = 1; Table = table; Slot = 0 } ]).[0]
            let fromCopy = (step decoder 4 [ { Tokens = longer; First = 37; Count = 1; Table = table; Slot = 1 } ]).[0]
            assertSame fromOriginal fromCopy "the live state copied through a chain"
            let resumedAt20 = (step decoder 4 [ { Tokens = tokens; First = 20; Count = 17; Table = forked; Slot = 3 } ]).[0]
            assertSame whole.[20..] resumedAt20 "the checkpoint copied through a chain"
            assertSame whole (chunked decoder 4 [| 20 .. 29 |] 2 tokens [ 37 ]) "the slot reset in the chain"
        finally
            for r in loaded.Resources do r.Dispose())

[<Fact>]
let ``state copies and slots out of range are refused`` () =
    inTemp (fun dir ->
        let loaded = loadedOf dir false
        try
            use cpu = exactCpu ()
            use decoder = decoderOf loaded.Model cpu 4 8 2
            let d = decoder
            Assert.Equal(2, d.StateSlots)
            Assert.ThrowsAny<ArgumentException>(fun () -> d.CopyStates([| 0 |], [| 2 |], 1)) |> ignore
            Assert.ThrowsAny<ArgumentException>(fun () -> d.CopyStates([| -2 |], [| 0 |], 1)) |> ignore
            Assert.ThrowsAny<ArgumentException>(fun () -> d.CopyStates([| 0 |], [| -1 |], 1)) |> ignore
            let tokens = randomTokens 1 4
            Assert.ThrowsAny<ArgumentException>(fun () ->
                step d 4 [ { Tokens = tokens; First = 0; Count = 4; Table = [| 0 |]; Slot = 2 } ] |> ignore) |> ignore
            Assert.ThrowsAny<ArgumentException>(fun () ->
                step d 4 [ { Tokens = tokens; First = 0; Count = 4; Table = [| 0 |]; Slot = -1 } ] |> ignore) |> ignore
            // Rows of one slot that switch block tables: two sequences sharing one history.
            let batch = StepBatch(d.Limits)
            for t in 0 .. 1 do
                batch.Tokens.[t] <- tokens.[t]
                batch.Positions.[t] <- t
                batch.Lengths.[t] <- t + 1
                batch.States.[t] <- 0
            batch.Tables.[0] <- 0
            batch.Tables.[1] <- 1
            batch.TableOffsets.[0] <- 0
            batch.TableOffsets.[1] <- 1
            batch.Slots.[0] <- 0
            batch.Slots.[1] <- 4 + 1
            batch.Rows <- 2
            batch.TableLength <- 2
            d.CopyStates([| -1 |], [| 0 |], 1)
            Assert.ThrowsAny<ArgumentException>(fun () -> d.Step batch |> ignore) |> ignore
            // Checkpoints: into the slot the step computes in, into one slot twice, after rows out of
            // order or outside the step, more than the rows.
            batch.TableOffsets.[1] <- 0
            batch.Slots.[1] <- 1
            batch.TableLength <- 1
            let refusesCheckpoints (rows: int[]) (slots: int[]) =
                Array.blit rows 0 batch.CheckpointRows 0 rows.Length
                Array.blit slots 0 batch.CheckpointSlots 0 slots.Length
                batch.CheckpointCount <- rows.Length
                Assert.ThrowsAny<ArgumentException>(fun () -> d.Step batch |> ignore) |> ignore
            refusesCheckpoints [| 1 |] [| 0 |]
            refusesCheckpoints [| 0; 1 |] [| 1; 1 |]
            refusesCheckpoints [| 1; 0 |] [| 1; 1 |]
            refusesCheckpoints [| 2 |] [| 1 |]
            refusesCheckpoints [| 0; 1; 1 |] [| 1; 1; 1 |]
            // A valid one runs: the checkpoint after row 0 holds the state before position 1, so
            // position 1 fed again from it gives the logits the step gave.
            batch.CheckpointRows.[0] <- 0
            batch.CheckpointSlots.[0] <- 1
            batch.CheckpointCount <- 1
            batch.SampleRows.[0] <- 0
            batch.SampleRows.[1] <- 1
            batch.SampleCount <- 2
            d.Step batch |> ignore
            let expected = Array.copy (d.Logits 1)
            let resumed = (step d 4 [ { Tokens = tokens; First = 1; Count = 1; Table = [| 0 |]; Slot = 1 } ]).[0]
            assertSame [| expected |] resumed "resumed from a checkpoint written in a step"
        finally
            for r in loaded.Resources do r.Dispose())

// ------------------------------------------------------------------------------------------------
// The engine
// ------------------------------------------------------------------------------------------------

let private modelOptions (steps: int) (pool: int option) =
    { ModelOptions.Default with
        ExecutionMode = CpuOnly
        ContextLength = Some 256
        KvPoolTokens = pool
        QuantizedCpuActivations = false
        CpuThreads = 2
        KvBlockSize = 4
        StepTokens = steps }

let private loadModel (dir: string) (looped: bool) (options: ModelOptions) =
    let path = Path.Combine(dir, stemOf looped + ".gguf")
    let path = if File.Exists path then path else written dir looped
    Llama3.fromLoaded options (ModelLoader.load path None LoadOptions.Default)

let private greedy n = { GenerationSettings.Default with MaxNewTokens = n; Sampling = SamplingSettings.Greedy }

[<Theory; MemberData(nameof pathVariants)>]
let ``the engine's chunks and checkpoints keep the logits and hidden states of one step`` (looped: bool, quantized: bool) =
    inTemp (fun dir ->
        let g = goldens.Value.[looped]
        let tokens = Array.append g.Tokens (randomTokens 3 30)
        let options steps = { modelOptions steps None with QuantizedCpuActivations = quantized }
        let wide, wideHidden =
            use model = loadModel dir looped (options 64)
            Assert.Equal(CpuOnly, model.Plan.Mode)
            Assert.Empty model.Plan.Layers
            model.Logits tokens, model.Engine.Embed(tokens, LastPooling, CpuPriority.Normal)
        // Steps of three rows: the checkpoints of each chunk are written in the middle of the step.
        use model = loadModel dir looped (options 3)
        let narrow = model.Logits tokens
        assertSame wide narrow "steps of three rows"
        let hidden = model.Engine.Embed(tokens, LastPooling, CpuPriority.Normal)
        assertSameBits "hidden states between splits" wideHidden hidden
        Assert.Equal(1.0, Math.Sqrt(hidden |> Array.sumBy (fun v -> float v * float v)), 5)
        // The exact path is the reference's; the integer path (6 to 10 logits away on these
        // random weights) only has to be the same bits in every split.
        if not quantized then
            for p in 0 .. g.Tokens.Length - 1 do
                let worst = Array.map2 (fun (a: float32) b -> abs (float a - b)) narrow.[p] g.Logits.[p] |> Array.max
                Assert.True(worst < 1e-3, $"position %d{p}: %g{worst}"))

let private conversations =
    [| for c in 0 .. 4 -> [ $"hello %d{c}"; String.replicate (c + 1) "more words "; $"the end of %d{c}" ] |]

let private alone (model: Llama3Model) (turns: string list) =
    use chat = model.CreateChat(systemPrompt = "a shared system prompt")
    turns |> List.map (fun t -> let r = chat.Send(t, greedy 5) in r.Text, r.PromptTokensFed, r.PromptTokens)

[<Theory; MemberData(nameof loopVariants)>]
let ``conversations at once compute what each computes alone, through prefixes and preemption`` (looped: bool) =
    inTemp (fun dir ->
        let expected =
            use model = loadModel dir looped (modelOptions 3 (Some 4096))
            alone model conversations.[0] |> ignore
            conversations |> Array.map (alone model)
        let texts (turns: (string * int * int) list) = turns |> List.map (fun (t, _, _) -> t)
        let firstFed (turns: (string * int * int) list) = let _, fed, prompt = List.head turns in fed, prompt
        // Steps wider than every prompt (the shared prefix's checkpoint is written in the middle of
        // a chunk) with room for all, and steps of three rows with one context.
        for steps, pool in [ 64, Some 4096; 3, None ] do
            use model = loadModel dir looped (modelOptions steps pool)
            // One conversation's first turn registers the system prompt's blocks and a state
            // checkpoint with them before the others start.
            alone model [ "a first word" ] |> ignore
            use together = new Barrier(conversations.Length)
            let actual =
                conversations
                |> Array.mapi (fun i turns ->
                    Task.Factory.StartNew((fun () ->
                        // Half of them background work: the live ones preempt them for blocks and slots.
                        use _ = CpuPriorityScope.Enter(if i % 2 = 0 then CpuPriority.Interactive else CpuPriority.Background)
                        together.SignalAndWait()
                        alone model turns), TaskCreationOptions.LongRunning))
                |> Llama3.Tests.TestWaits.results "the conversations"
            for i in 0 .. conversations.Length - 1 do
                Assert.Equal<string list>(texts expected.[i], texts actual.[i])
            Assert.Equal(0, model.Engine.Stats.Sessions)
            match pool with
            | Some _ ->
                // Room for all: every first turn resumes from the shared checkpoint.
                for turns in actual do
                    let fed, prompt = firstFed turns
                    Assert.True(fed < prompt, $"%d{fed} of %d{prompt} prompt tokens fed: %A{actual}")
            | None ->
                // One context for five: background conversations gave way and recomputed.
                Assert.True(model.Engine.Preemptions > 0, "no preemption"))

[<Fact>]
let ``session files, profiles and observers are refused for a recurrent decoder`` () =
    inTemp (fun dir ->
        use model = loadModel dir false (modelOptions 8 None)
        use chat = model.CreateChat()
        chat.Send("hello", greedy 2) |> ignore
        let fp = Fingerprint.ofBytes "inkling-test" (ReadOnlySpan "synthetic"B)
        let e = Assert.Throws<NotSupportedException>(fun () -> chat.SaveSession(Path.Combine(dir, "s.kv"), fp) |> ignore)
        Assert.Contains("recurrent state", e.Message)
        Assert.Throws<NotSupportedException>(fun () -> chat.RestoreSession(Path.Combine(dir, "s.kv"), fp) |> ignore) |> ignore
        Assert.Equal(None, model.Profile)
        model.Profile <- None
        Assert.Throws<NotSupportedException>(fun () -> model.Profile <- Some(ForwardProfile())) |> ignore
        Assert.Throws<NotSupportedException>(fun () -> model.AddObserver(Unchecked.defaultof<IForwardObserver>)) |> ignore
        // The model still serves after the refusals.
        Assert.InRange((chat.Send("again", greedy 2)).GeneratedTokens, 1, 2))

let private job (tokens: int[]) (n: int) (priority: CpuPriority) =
    { Tokens = tokens
      SharedTokens = 0
      Salt = SequenceEngine.NewSalt()
      Session = ValueNone
      Settings = { greedy n with MaxTotalTokens = None }
      Priority = priority
      Hook = ValueNone
      Cancellation = CancellationToken.None }

let private tokensOf (run: SequenceRun) =
    Llama3.Tests.TestWaits.within "the run" (fun () -> run.WaitBeyond(Int32.MaxValue, Int32.MaxValue))
    run.Outcome |> ignore
    Array.init run.Published run.Token

/// A sequence engine without stop tokens over the synthetic model on the exact CPU path: a
/// context of <paramref name="capacity"/> positions, a pool of <paramref name="blocks"/> blocks of
/// four, steps of <paramref name="steps"/> rows, <paramref name="slots"/> state slots.
type private Served(dir: string, looped: bool, capacity: int, blocks: int, steps: int, slots: int) =
    let loaded = loadedOf dir looped
    let cpu = new CpuBackend({ CpuOptions.Default with Threads = 2; QuantizedActivations = false })
    let plan =
        { Mode = CpuOnly
          Gpus = []
          Capacity = capacity
          PoolTokens = blocks * 4
          Layers = Array.empty
          Output = OnCpu
          GpuBudgets = Array.empty
          GpuBytes = Array.empty
          StagingBytes = 0L
          Notes = [] }
    let execution =
        ExecutionEngine.CreateInkling(loaded.Model, plan, cpu, new InklingOperations(cpu), { Blocks = blocks; BlockSize = 4; KeySummaries = false },
                                      { MaxRows = steps; MaxTableEntries = steps * (capacity / 4); MaxSamples = steps }, slots,
                                      Llama3.EngineNumerics.key (if cpu.Options.QuantizedActivations then ValueSome cpu.Options.Outliers else ValueNone) ValueNone, ValueNone)
    let engine = new SequenceEngine(execution, Array.empty)
    member _.Engine = engine
    interface IDisposable with
        member _.Dispose() =
            (engine :> IDisposable).Dispose()
            (execution :> IDisposable).Dispose()
            (cpu :> IDisposable).Dispose()
            for r in loaded.Resources do r.Dispose()

/// Records how many tokens <paramref name="other"/> had published each time this run samples.
type private Watch(other: SequenceRun) =
    member val Seen = -1 with get, set
    interface ITokenHook with
        member this.After(_, _) =
            this.Seen <- other.Published
            Proceed

let slotVariants () =
    let data = TheoryData<int>()
    data.Add 1
    data.Add 2
    data

/// The background sequence is held by its hook at its third token while the urgent one is
/// admitted, so the engine composes with both at once whatever the machine's speed.
[<Theory; MemberData(nameof slotVariants)>]
let ``an urgent sequence takes the state slot of a background one, which continues exactly`` (slots: int) =
    inTemp (fun dir ->
        let background = randomTokens 21 30
        let urgent = randomTokens 22 17
        let serve () = new Served(dir, true, 256, 1024, 8, slots)
        let expectedBackground, expectedUrgent =
            use model = serve ()
            tokensOf (model.Engine.Submit(job background 200 CpuPriority.Background)),
            tokensOf (model.Engine.Submit(job urgent 5 CpuPriority.Interactive))
        Assert.Equal(200, expectedBackground.Length)
        use model = serve ()
        let hold = SequenceEngineTests.HoldAt 3
        let slow = model.Engine.Submit { job background 200 CpuPriority.Background with Hook = ValueSome hold }
        let fast, watch =
            hold.While(fun () ->
                let placeholder = Watch slow
                model.Engine.Submit { job urgent 5 CpuPriority.Interactive with Hook = ValueSome placeholder }, placeholder)
        Assert.Equal<int[]>(expectedUrgent, tokensOf fast)
        // The urgent one ran while the background one was parked (it had published 3 tokens, and
        // with one slot it cannot resume before the urgent one ends).
        Assert.InRange(watch.Seen, 3, (if slots = 1 then 3 else 3 + expectedUrgent.Length))
        Assert.Equal<int[]>(expectedBackground, tokensOf slow)
        Assert.True(model.Engine.Preemptions > 0)
        // Two slots: the background run gave its checkpoint's slot and kept its live state, so it
        // fed its prompt once. One slot: its parked session gave the slot, and it fed its prompt
        // again from position 0.
        Assert.Equal((if slots = 1 then 2 else 1) * background.Length, slow.Outcome.Fed))

[<Fact>]
let ``a sequence that loses blocks to an urgent one continues exactly from its checkpoint`` () =
    inTemp (fun dir ->
        // One context (256 tokens, 64 blocks): the background sequence holds 58 of them when the
        // urgent one, which needs 12, arrives; the background one gives its tail and recomputes it
        // from its newest checkpoint before the cut.
        let background = randomTokens 23 30
        let urgent = randomTokens 24 40
        let serve () = new Served(dir, true, 256, 64, 8, 4)
        let expectedBackground, expectedUrgent =
            use model = serve ()
            tokensOf (model.Engine.Submit(job background 400 CpuPriority.Background)),
            tokensOf (model.Engine.Submit(job urgent 5 CpuPriority.Interactive))
        // The context ends it: it publishes up to position 255.
        Assert.Equal(256 - background.Length, expectedBackground.Length)
        use model = serve ()
        let hold = SequenceEngineTests.HoldAt 200
        let slow = model.Engine.Submit { job background 400 CpuPriority.Background with Hook = ValueSome hold }
        let fast = hold.While(fun () -> model.Engine.Submit(job urgent 5 CpuPriority.Interactive))
        Assert.Equal<int[]>(expectedUrgent, tokensOf fast)
        Assert.Equal<int[]>(expectedBackground, tokensOf slow)
        Assert.True(model.Engine.Preemptions > 0))

[<Fact>]
let ``a prompt leaves a checkpoint at its last block boundary wherever its chunks end`` () =
    inTemp (fun dir ->
        let resumesAt (steps: int) (length: int) (expectedBoundary: int) =
            use model = loadModel dir false (modelOptions steps (Some 4096))
            let tokens = randomTokens (31 + length) length
            let shared = { job tokens 16 CpuPriority.Normal with SharedTokens = tokens.Length }
            let first = model.Engine.Submit shared
            let firstTokens = tokensOf first
            Assert.Equal(tokens.Length, first.Outcome.Fed)
            let second = model.Engine.Submit { shared with Salt = SequenceEngine.NewSalt() }
            // Sixteen tokens from the resumed state: a state restored wrongly would show in them.
            Assert.Equal<int[]>(firstTokens, tokensOf second)
            Assert.Equal(tokens.Length - expectedBoundary, second.Outcome.Fed)
        // Steps of six rows over blocks of four: the chunks end at 6, 12, 18, 24 and 30, and the
        // checkpoint at 28 (the prompt boundary) is written during the last one.
        resumesAt 6 30 28
        // One step for the whole prompt: the checkpoint at 28 is written in the middle of it, also
        // when the prompt ends on a boundary (32: the prompt boundary is 28, before the last token).
        resumesAt 64 30 28
        resumesAt 64 32 28)

[<Fact>]
let ``the plan and the options of a recurrent model are checked`` () =
    inTemp (fun dir ->
        Assert.Throws<ArgumentOutOfRangeException>(fun () -> loadModel dir false { modelOptions 8 None with StateSlots = Some 0 } |> ignore) |> ignore
        Assert.Throws<ArgumentOutOfRangeException>(fun () -> loadModel dir false { modelOptions 8 None with KvBlockSize = 6 } |> ignore) |> ignore
        Assert.Throws<ArgumentOutOfRangeException>(fun () -> loadModel dir false { modelOptions 8 None with StepTokens = 0 } |> ignore) |> ignore
        // A GPU budget too small for the model (or no GPU): the CPU, with a note.
        use model = loadModel dir false { modelOptions 8 None with ExecutionMode = Hybrid; GpuMemoryLimitMB = Some 1 }
        Assert.Equal(CpuOnly, model.Plan.Mode)
        Assert.Contains(model.Plan.Notes, fun n -> n.Contains "runs on the CPU")
        Assert.Equal(256, model.Plan.PoolTokens))

[<Fact>]
let ``a sequence no slot can be found for fails instead of waiting forever`` () =
    inTemp (fun dir ->
        // One slot, held by a more urgent session that does not yield to background work, and no
        // sequence running that would give one back.
        use model = new Served(dir, false, 256, 64, 8, 1)
        let kept = model.Engine.Submit { job (randomTokens 61 9) 3 CpuPriority.Interactive with Session = ValueSome "kept" }
        Assert.Equal(3, (tokensOf kept).Length)
        let waiting = Task.Run(fun () -> tokensOf (model.Engine.Submit(job (randomTokens 62 9) 3 CpuPriority.Background)))
        let finished = try waiting.Wait(TimeSpan.FromSeconds 60.0) with :? AggregateException -> true
        Assert.True(finished, "the run is still waiting for a slot nothing can give back")
        let e = Assert.Throws<AggregateException>(fun () -> waiting.Result |> ignore)
        Assert.IsType<KvPoolExhaustedException>(e.InnerException) |> ignore
        // The session that holds the slot is untouched and continues.
        let again = model.Engine.Submit { job (randomTokens 61 9) 2 CpuPriority.Interactive with Session = ValueSome "kept" }
        Assert.Equal(2, (tokensOf again).Length))

/// The short convolution against its definition, computed here: two sequences (one starting at
/// position 0, one resuming at position 5 from its slot's history), a checkpoint after the first
/// sequence's second row into a third slot; then every slot's history. Also the row copies with
/// offsets, the row clears and the state slots' copies, with what each refuses.
[<Fact>]
let ``the Inkling operations convolve, copy, clear and keep state slots as their contract says`` () =
    use cpu = new CpuBackend({ CpuOptions.Default with Threads = 1 })
    let b = cpu :> IComputeBackend
    use ops = new InklingOperations(cpu) :> IInklingOperations
    let rng = Random 17
    let channels, taps = 4, 3
    let lags = taps - 1
    let stride = channels
    let rows = 5
    let positions = [| 0; 1; 2; 5; 6 |]
    let first = [| 0; 0; 0; 3; 3 |]
    let slots = [| 0; 0; 0; 1; 1 |]
    let indices (values: int[]) =
        let i = b.AllocateIndices(max 1 values.Length)
        b.UploadIndices(values, i, values.Length)
        i
    let input = Array.init (rows * channels) (fun _ -> float32 (rng.NextDouble() - 0.5))
    let w = Array.init (channels * taps) (fun _ -> float32 (rng.NextDouble() - 0.5))
    use weight = b.LoadWeight(HostTensor.OfSingles("w", [| int64 taps; int64 channels |], ReadOnlySpan w))
    use states = ops.CreateStates(3, lags * stride)
    let bank = states :?> CpuConvolutionStates
    // Sequence B's history: positions 3 and 4.
    let resumed = Array.init (lags * stride) (fun _ -> float32 (rng.NextDouble() - 0.5))
    resumed.CopyTo(bank.Slot 1, 0)
    use x = b.Allocate(rows, channels)
    b.Upload(input, x, rows)
    use output = b.Allocate(rows, channels)
    use slotIndex = indices slots
    use positionIndex = indices positions
    use firstIndex = indices first
    use checkpointRows = indices [| 1 |]
    use checkpointSlots = indices [| 2 |]
    ops.ShortConvolution(output, x, rows, channels, weight, ValueNone, 1, states, slotIndex, 0, stride, positionIndex, firstIndex,
                         checkpointRows, checkpointSlots, 1)
    let actual = Array.zeroCreate<float32> (rows * channels)
    b.Download(output, actual, rows)
    let norm = 1.0f / MathF.Sqrt(float32 (taps + 1))
    let u t c = input.[t * channels + c]
    let expected =
        Array.init (rows * channels) (fun i ->
            let t, c = i / channels, i % channels
            let f = first.[t]
            let mutable sum = 0.0f
            for l in 0 .. lags do
                let value =
                    if l <= t - f then u (t - l) c
                    elif positions.[t] - l < 0 then 0.0f
                    else resumed.[(positions.[t] - l - positions.[f] + lags) * stride + c]
                sum <- sum + w.[c * taps + lags - l] * value
            (u t c + sum) * norm)
    assertSameBits "convolution" expected actual
    // Histories: A's last two inputs (rows 1, 2), B's (rows 3, 4), the checkpoint's (rows 0, 1).
    let history (rowsOf: int[]) = Array.concat [ for r in rowsOf -> input.[r * channels .. r * channels + channels - 1] ]
    assertSameBits "slot 0" (history [| 1; 2 |]) (bank.Slot 0)
    assertSameBits "slot 1" (history [| 3; 4 |]) (bank.Slot 1)
    assertSameBits "checkpoint slot 2" (history [| 0; 1 |]) (bank.Slot 2)
    // A history past its slot is refused before anything is written.
    let before = Array.init 3 (fun i -> Array.copy (bank.Slot i))
    Assert.Throws<ArgumentException>(fun () ->
        ops.ShortConvolution(output, x, rows, channels, weight, ValueNone, 1, states, slotIndex, 1, stride, positionIndex, firstIndex,
                             checkpointRows, checkpointSlots, 1)) |> ignore
    for i in 0 .. 2 do assertSameBits $"slot %d{i} after a refusal" before.[i] (bank.Slot i)
    let after = Array.zeroCreate<float32> (rows * channels)
    b.Download(output, after, rows)
    assertSameBits "output after a refusal" actual after
    // State slots: a copy, a clear, a copy onto itself, slots outside refused.
    states.Copy(0, 2)
    assertSameBits "copied slot" (bank.Slot 0) (bank.Slot 2)
    states.Copy(-1, 0)
    assertSameBits "cleared slot" (Array.zeroCreate (lags * stride)) (bank.Slot 0)
    states.Copy(1, 1)
    assertSameBits "slot copied onto itself" (history [| 3; 4 |]) (bank.Slot 1)
    for source, destination in [ 3, 0; 0, 3; -2, 0; 0, -1 ] do
        Assert.Throws<ArgumentOutOfRangeException>(fun () -> states.Copy(source, destination)) |> ignore
    // Row copies with offsets and row clears.
    use target = b.Allocate(8, channels)
    let poison = Array.create (8 * channels) Single.NaN
    b.Upload(poison, target, 8)
    ops.CopyRows(x, 2, target, 5, 3)
    ops.ClearRows(target, 2)
    let copied = Array.zeroCreate<float32> (8 * channels)
    b.Download(target, copied, 8)
    assertSameBits "cleared rows" (Array.zeroCreate (2 * channels)) copied.[0 .. 2 * channels - 1]
    assertSameBits "untouched rows" (Array.create (3 * channels) Single.NaN) copied.[2 * channels .. 5 * channels - 1]
    assertSameBits "copied rows" input.[2 * channels .. 5 * channels - 1] copied.[5 * channels ..]
    use narrow = b.Allocate(8, channels - 1)
    Assert.Throws<ArgumentException>(fun () -> ops.CopyRows(x, 0, narrow, 0, 1)) |> ignore
    for sourceRow, destinationRow, count in [ 3, 0, 3; 0, 6, 3; -1, 0, 1; 0, 0, -1 ] do
        Assert.Throws<ArgumentOutOfRangeException>(fun () -> ops.CopyRows(x, sourceRow, target, destinationRow, count)) |> ignore

/// The decoder on the GPU (CudaInklingOperations) matches the float64 reference at every position,
/// computes the same bits however the sequence is split into steps, and the facade plans the model
/// whole on the GPU and gives the same logits as the decoder; with the default options its GPU
/// products take int8 activations, named by the engine's numerics key, and follow the CPU's integer
/// path (within 1e-5 on the plain model, 5e-2 on the looped one).
[<Theory; MemberData(nameof loopVariants)>]
let ``the decoder on the GPU matches the float64 reference`` (looped: bool) =
    match Llama3.Backend.Cuda.CudaPlatform.TryCreate() with
    | Error reason -> skipUnavailable $"No CUDA device: %s{reason}"
    | Ok platform ->
    use platform = platform
    inTemp (fun dir ->
        let loaded = loadedOf dir looped
        try
            use gpu = platform.CreateBackend 0
            let ops = new Llama3.Backend.Cuda.CudaInklingOperations(gpu)
            let limits = { MaxRows = 64; MaxTableEntries = 256; MaxSamples = 64 }
            use decoder = new InklingDecoder(loaded.Model, gpu, ops, { Blocks = 16; BlockSize = 4; KeySummaries = false }, limits, 2, ValueNone) :> IStepDecoder
            let g = goldens.Value.[looped]
            let whole = chunked decoder 4 [| 0 .. 15 |] 0 g.Tokens [ g.Tokens.Length ]
            for p in 0 .. g.Tokens.Length - 1 do
                let worst = Array.map2 (fun (a: float32) b -> abs (float a - b)) whole.[p] g.Logits.[p] |> Array.max
                Assert.True(worst < 1e-3, $"position %d{p}: %g{worst}")
                Assert.Equal(argmax (Array.map float32 g.Logits.[p]), argmax whole.[p])
            assertSame whole (chunked decoder 4 [| 0 .. 15 |] 1 g.Tokens [ 3; 1; 5; 64 ]) "split into steps"
        finally
            for r in loaded.Resources do r.Dispose())
    inTemp (fun dir ->
        let path = written dir looped
        use model = Llama3.load { ModelOptions.Default with ExecutionMode = GpuOnly; UseCpuFallback = false; ContextLength = Some 64; QuantizedGpuActivations = false } path
        Assert.Equal(GpuOnly, model.Plan.Mode)
        let g = goldens.Value.[looped]
        let logits = model.Logits g.Tokens
        for p in 0 .. g.Tokens.Length - 1 do
            let worst = Array.map2 (fun (a: float32) b -> abs (float a - b)) logits.[p] g.Logits.[p] |> Array.max
            Assert.True(worst < 1e-3, $"facade, position %d{p}: %g{worst}")
        // The default options: on a device with dp4a the GPU's products take int8 activations,
        // which its numerics key names (the CPU computes nothing, so its mode does not count).
        Assert.Equal(EngineNumerics.key ValueNone ValueNone, model.Numerics)
        use int8 = Llama3.load { ModelOptions.Default with ExecutionMode = GpuOnly; UseCpuFallback = false; ContextLength = Some 64 } path
        let dp4a = platform.Devices.[0].Dp4a
        Assert.Equal(EngineNumerics.key ValueNone (if dp4a then ValueSome Llama3.Simd.OutlierPolicy.Default else ValueNone), int8.Numerics)
        if dp4a then
            let quantized = int8.Logits g.Tokens
            let cpuQuantized =
                use cpuInt8 = Llama3.load { ModelOptions.Default with ExecutionMode = CpuOnly; ContextLength = Some 64 } path
                cpuInt8.Logits g.Tokens
            // The GPU's integer path follows the CPU's (the same quantizer and outlier rule, sums in
            // another order): on the plain model within float rounding at every position; on the
            // looped one, whose integer path is itself more than the logits away from the exact one,
            // within 5e-2.
            let bound = if looped then 5e-2f else 1e-5f
            for p in 0 .. g.Tokens.Length - 1 do
                let gpuToCpu = relativeError quantized.[p] cpuQuantized.[p]
                Assert.True(gpuToCpu < bound, $"int8, position %d{p}: %g{gpuToCpu} from the CPU's"))

/// The numerics key of Inkling 2 on a GPU: the host's activation mode counts only when the experts
/// it runs take int8 activations, the GPU's only when a product it computes does (every product but
/// the experts placed on the host), each under its own policy.
[<Fact>]
let ``the numerics key of Inkling on a GPU names each device that computes int8 products`` () =
    inTemp (fun dir ->
        let loaded = loadedOf dir false
        try
            let layers = loaded.Model.Inkling.Value.Layers
            Assert.True(layers |> Array.forall (fun l -> l.GateUp.Type = GgmlType.Q8_0 && l.Down.Type = GgmlType.Q8_0))
            let byDefault = Llama3.Simd.OutlierPolicy.Default
            let gpuPolicy = { byDefault with Ratio = 6.0f }
            let int8Cpu = { CpuOptions.Default with QuantizedActivations = true; Outliers = byDefault }
            let exactCpu = { CpuOptions.Default with QuantizedActivations = false }
            let q8 (t: HostTensor) = t.Type = GgmlType.Q8_0
            let none (_: HostTensor) = false
            let isExpert (t: HostTensor) = layers |> Array.exists (fun l -> obj.ReferenceEquals(t, l.GateUp) || obj.ReferenceEquals(t, l.Down))
            let all = Array.create layers.Length true
            let nothing = Array.create layers.Length false
            let alternate = Array.init layers.Length (fun i -> i % 2 = 1)
            let key cpu gpu = EngineNumerics.key cpu gpu
            let numerics onHost cpu uses policy = ExecutionEngine.InklingGpuNumerics(layers, onHost, cpu, uses, policy)
            // Nothing on the host: only the GPU's mode counts.
            Assert.Equal(key ValueNone (ValueSome gpuPolicy), numerics nothing int8Cpu q8 (ValueSome gpuPolicy))
            // Experts on the host: both devices, each under its own policy.
            Assert.Equal(key (ValueSome byDefault) (ValueSome gpuPolicy), numerics all int8Cpu q8 (ValueSome gpuPolicy))
            Assert.Equal(key (ValueSome byDefault) (ValueSome gpuPolicy), numerics alternate int8Cpu q8 (ValueSome gpuPolicy))
            // An exact host, a GPU on the float path.
            Assert.Equal(key ValueNone ValueNone, numerics alternate exactCpu q8 ValueNone)
            Assert.Equal(key (ValueSome byDefault) ValueNone, numerics all int8Cpu none (ValueSome gpuPolicy))
            // Only the experts take int8 on the GPU: with every expert on the host the GPU computes
            // none of them; with half of them it computes the rest.
            Assert.Equal(key (ValueSome byDefault) ValueNone, numerics all int8Cpu isExpert (ValueSome gpuPolicy))
            Assert.Equal(key (ValueSome byDefault) (ValueSome gpuPolicy), numerics alternate int8Cpu isExpert (ValueSome gpuPolicy))
            Assert.Equal(key ValueNone (ValueSome gpuPolicy), numerics nothing exactCpu isExpert (ValueSome gpuPolicy))
            // No expert on the host: the host's mode does not count, even with int8 on.
            Assert.Equal(key ValueNone ValueNone, numerics nothing int8Cpu none (ValueSome gpuPolicy))
        finally
            for r in loaded.Resources do r.Dispose())

let hostPatterns () =
    let data = TheoryData<bool, bool>()
    for looped in [ false; true ] do
        for all in [ false; true ] do data.Add(looped, all)
    data

/// The hybrid split: the decoder on the GPU with the experts of every other layer (or of every
/// layer) on the host's CPU backend matches the float64 reference at every position and computes
/// the same bits however the sequence is split into steps.
[<Theory; MemberData(nameof hostPatterns)>]
let ``the decoder on the GPU with experts on the host matches the float64 reference`` (looped: bool, all: bool) =
    match Llama3.Backend.Cuda.CudaPlatform.TryCreate() with
    | Error reason -> skipUnavailable $"No CUDA device: %s{reason}"
    | Ok platform ->
    use platform = platform
    inTemp (fun dir ->
        let loaded = loadedOf dir looped
        try
            use gpu = platform.CreateBackend 0
            use cpu = exactCpu ()
            let hostExperts = { Backend = cpu; Ops = new InklingOperations(cpu); Layers = Array.init SyntheticInkling.layers (fun l -> all || l % 2 = 1) }
            let limits = { MaxRows = 64; MaxTableEntries = 256; MaxSamples = 64 }
            use decoder =
                new InklingDecoder(loaded.Model, gpu, new Llama3.Backend.Cuda.CudaInklingOperations(gpu), { Blocks = 16; BlockSize = 4; KeySummaries = false },
                                   limits, 2, ValueSome hostExperts) :> IStepDecoder
            let g = goldens.Value.[looped]
            let whole = chunked decoder 4 [| 0 .. 15 |] 0 g.Tokens [ g.Tokens.Length ]
            for p in 0 .. g.Tokens.Length - 1 do
                let worst = Array.map2 (fun (a: float32) b -> abs (float a - b)) whole.[p] g.Logits.[p] |> Array.max
                Assert.True(worst < 1e-3, $"position %d{p}: %g{worst}")
                Assert.Equal(argmax (Array.map float32 g.Logits.[p]), argmax whole.[p])
            assertSame whole (chunked decoder 4 [| 0 .. 15 |] 1 g.Tokens [ 2; 7; 64 ]) "split into steps"
        finally
            for r in loaded.Resources do r.Dispose())
