/// Embeddings: an embedding model (pooling_type in its metadata) pools the final normalized hidden
/// states exactly as the float64 reference does, by the last token or the mean, scaled to unit
/// length; the result does not depend on how the text is split into steps; the tokenizer's EOS is
/// appended when the model asks for it; models that cannot embed refuse; a conversation on the
/// same model stays exact, feeding what it fed alone, with embeddings between its turns.
module Llama3.Tests.EmbeddingTests

open System
open System.IO
open Xunit
open Llama3
open Llama3.Core
open Llama3.Runtime
open Llama3.Tests.GgufWriter

let private inTemp (f: string -> unit) =
    let dir = Directory.CreateTempSubdirectory("llama3-embedding-").FullName
    try f dir
    finally Directory.Delete(dir, true)

let private options steps =
    { ModelOptions.Default with
        ExecutionMode = CpuOnly
        ContextLength = Some 128
        QuantizedCpuActivations = false
        CpuThreads = 2
        StepTokens = steps }

/// A synthetic model written with an embedding model's metadata.
let private embeddingModel (dir: string) (pooling: uint32) =
    let model = ReferenceModel.synthetic 19 GgmlType.Q8_0 false
    let path = writeModelWith dir $"embed%d{pooling}" model 1 [ "qwen3.pooling_type", U32 pooling; "tokenizer.ggml.add_eos_token", Bool true ]
    model, path

let private unit (v: float[]) =
    let n = sqrt (Array.sumBy (fun x -> x * x) v)
    v |> Array.map (fun x -> x / n)

let private texts = [ "hello there"; "a"; "\u00e9t\u00e9 \u4f60\u597d 42"; String.replicate 15 "word " ]

[<Fact>]
let ``last-token and mean pooling equal the float64 reference`` () =
    inTemp (fun dir ->
        for pooling in [ 3u; 1u ] do
            let host, path = embeddingModel dir pooling
            use model = Llama3.load (options 8) path
            Assert.Equal((if pooling = 3u then LastPooling else MeanPooling), model.Info.Pooling)
            for text in texts do
                let tokens = model.EmbeddingTokens text
                // The tokenizer's EOS closes the text (no BOS: the model does not add one).
                Assert.Equal(model.Info.Tokenizer.EosId.Value, Array.last tokens)
                Assert.Equal<int[]>(model.Info.Tokenizer.Encode text, tokens.[.. tokens.Length - 2])
                let hidden = ReferenceModel.hiddenStates host tokens
                let expected =
                    if pooling = 3u then unit (Array.last hidden)
                    else unit (Array.init hidden.[0].Length (fun d -> (hidden |> Array.sumBy (fun h -> h.[d])) / float hidden.Length))
                let actual = model.Embed text
                Assert.Equal(expected.Length, actual.Length)
                let worst = Array.fold2 (fun acc (a: float32) e -> max acc (abs (float a - e))) 0.0 actual expected
                Assert.True(worst < 2e-5, $"pooling %d{pooling}, '%s{text}': %g{worst}")
                let norm = actual |> Array.sumBy (fun x -> float x * float x)
                Assert.True(abs (norm - 1.0) < 1e-5))

[<Fact>]
let ``an embedding does not depend on the steps it is fed in`` () =
    inTemp (fun dir ->
        for pooling in [ 3u; 1u ] do
            let _, path = embeddingModel dir pooling
            let embedAll steps =
                use model = Llama3.load (options steps) path
                texts |> List.map model.Embed
            let one = embedAll 1
            for steps in [ 3; 8; 64 ] do
                List.iter2 (fun (a: float32[]) (b: float32[]) -> Assert.True(ReadOnlySpan(a).SequenceEqual(ReadOnlySpan b), $"steps %d{steps}")) one (embedAll steps))

[<Fact>]
let ``models that cannot embed refuse, and a conversation stays exact after an embedding`` () =
    inTemp (fun dir ->
        // Not an embedding model.
        let generative = writeModel dir "plain" (ReferenceModel.synthetic 19 GgmlType.Q8_0 false) 1
        do
            use model = Llama3.load (options 8) generative
            Assert.Equal(NoPooling, model.Info.Pooling)
            Assert.Throws<InvalidOperationException>(fun () -> model.Embed "x" |> ignore) |> ignore
        // CLS pooling needs an encoder.
        let _, cls = embeddingModel dir 2u
        do
            use model = Llama3.load (options 8) cls
            Assert.Equal(ClsPooling, model.Info.Pooling)
            Assert.Throws<InvalidOperationException>(fun () -> model.Embed "x" |> ignore) |> ignore
        // Too long for the cache: refused, or cut to its first tokens and its EOS.
        let host, last = embeddingModel dir 3u
        use model = Llama3.load (options 8) last
        let long = String.replicate 400 "word "
        Assert.Throws<ContextOverflowException>(fun () -> model.Embed long |> ignore) |> ignore
        let all = model.EmbeddingTokens long
        let capacity = model.EmbeddingCapacity
        let cut = Array.append all.[.. capacity - 2] [| Array.last all |]
        Assert.Equal(model.Info.Tokenizer.EosId.Value, Array.last cut)
        let expected = unit (Array.last (ReferenceModel.hiddenStates host cut))
        let actual = model.Embed(long, truncate = true)
        Assert.True(Array.forall2 (fun (a: float32) e -> abs (float a - e) < 2e-5) actual expected)
        // Embeddings from several threads, batched by the engine.
        let parallel' = Array.init 8 (fun i -> Threading.Tasks.Task.Run(fun () -> model.Embed(texts.[i % texts.Length]))) |> Array.map _.Result
        for i in 0 .. 7 do Assert.True(ReadOnlySpan(parallel'.[i]).SequenceEqual(ReadOnlySpan(model.Embed texts.[i % texts.Length])))
        // The empty text is its EOS alone.
        Assert.Equal<int[]>([| model.Info.Tokenizer.EosId.Value |], model.EmbeddingTokens "")
        Assert.Equal(model.Config.Dim, (model.Embed "").Length)
        // A chat on the same model: an embedding between its turns runs as a sequence of its own,
        // and the chat's replies and fed tokens are those of a chat that never shared the model.
        let greedy = { GenerationSettings.Default with MaxNewTokens = 5; Sampling = SamplingSettings.Greedy }
        let replies (interleave: bool) =
            use m = Llama3.load (options 8) last
            use chat = m.CreateChat()
            [ for t in [ "one"; "two"; "three" ] do
                  if interleave then m.Embed "something else entirely" |> ignore
                  let r = chat.Send(t, greedy)
                  yield r.Text, r.PromptTokensFed ]
        Assert.Equal<(string * int) list>(replies false, replies true))

[<Fact>]
let ``a step that fails inside an embedding leaves the engine giving logits`` () =
    let model = ReferenceModel.synthetic 19 GgmlType.Q8_0 false
    let n = model.Config.NumLayers
    let plan =
        { Mode = CpuOnly
          Gpus = []
          Capacity = 64
          PoolTokens = 64
          Layers = Array.init n (fun i -> { Layer = i; Attention = OnCpu; Ffn = OnCpu; Weights = Resident; KvCache = OnCpu })
          Output = OnCpu
          GpuBudgets = Array.empty
          GpuBytes = Array.empty
          StagingBytes = 0L
          Notes = [] }
    use cpu = new Llama3.Backend.Cpu.CpuBackend({ Llama3.Backend.Cpu.CpuOptions.Default with Threads = 1; QuantizedActivations = false })
    use engine = ExecutionEngine.Create(model, plan, cpu, Array.empty)
    // A token outside the vocabulary fails the step after the hidden-state mode was set.
    Assert.ThrowsAny<Exception>(fun () -> engine.Transformer.Embed([| 1; model.Config.VocabSize + 7 |], LastPooling) |> ignore) |> ignore
    match engine.Forward(1, 0, true) with
    | ValueSome logits -> Assert.Equal(model.Config.VocabSize, logits.Length)
    | ValueNone -> failwith "no logits after a failed embedding"
    // Rank and CLS pooling are refused before anything runs.
    Assert.Throws<InvalidOperationException>(fun () -> engine.Transformer.Embed([| 1 |], RankPooling) |> ignore) |> ignore
    Assert.Throws<InvalidOperationException>(fun () -> engine.Transformer.Embed([| 1 |], ClsPooling) |> ignore) |> ignore
    Assert.Throws<ArgumentException>(fun () -> engine.Transformer.Embed([||], LastPooling) |> ignore) |> ignore
