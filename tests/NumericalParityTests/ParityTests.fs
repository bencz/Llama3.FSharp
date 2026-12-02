module Llama3.Tests.ParityTests

open System
open System.IO
open System.Text.Json
open Xunit
open Llama3
open Llama3.Backend.Cpu
open Llama3.Simd
open Llama3.Core
open Llama3.Tests.TestSupport

// Models are large and the GPU has limited memory: run these tests one at a time.
[<assembly: CollectionBehavior(DisableTestParallelization = true)>]
do ()

let private gpuAvailable = lazy (not (Llama3.devices ()).IsEmpty)

let private requireGpu () =
    if not gpuAvailable.Value then skipUnavailable "No CUDA device available"

let private requireModel (path: string option) =
    match path with
    | Some p -> p
    | None ->
        skipUnavailable "Model not found (set LLAMA3_MODELS_DIR)"
        ""

/// Loads a model with a KV pool of one context: a GPU's pool would otherwise take what the plan
/// leaves of its memory, and the test processes run beside each other on the same GPU.
let private load (options: ModelOptions) (path: string) =
    let capacity = (Llama3.plan options path).Capacity
    Llama3.load { options with KvPoolTokens = Some capacity } path

let private cpuExact = { ModelOptions.Default with ExecutionMode = CpuOnly; QuantizedCpuActivations = false }

/// Execution configurations exercised against llama3.cu's output.
let storiesConfigurations () =
    let data = TheoryData<string>()
    for name in [ "cpu"; "cpu-portable"; "gpu"; "hybrid-3-layers"; "gpu-kv-host"; "gpu-streamed"; "hybrid-streamed" ] do
        data.Add name
    data

let private storiesOptions (name: string) =
    let o = ModelOptions.Default
    match name with
    | "cpu" -> { o with ExecutionMode = CpuOnly }
    | "cpu-portable" -> { o with ExecutionMode = CpuOnly; CpuIsa = Some Portable }
    | "gpu" -> { o with ExecutionMode = GpuOnly; UseCpuFallback = false }
    | "hybrid-3-layers" -> { o with ExecutionMode = Hybrid; GpuLayers = Some 3; UseCpuFallback = false }
    | "gpu-kv-host" -> { o with ExecutionMode = GpuOnly; KvCache = HostMemory; UseCpuFallback = false }
    // 66 MiB: classifier, the workspace (logits of a step's sampled rows included) and KV fit,
    // layers do not -> all six layers stream through two slots.
    | "gpu-streamed" -> { o with ExecutionMode = GpuOnly; GpuMemoryLimitMB = Some 66; UseCpuFallback = false }
    | "hybrid-streamed" -> { o with ExecutionMode = Hybrid; Offload = StreamWeights; GpuMemoryLimitMB = Some 69; UseCpuFallback = false }
    | other -> failwith other

[<Theory; MemberData(nameof storiesConfigurations)>]
let ``stories15M reproduces llama3.cu output`` (configuration: string) =
    if configuration <> "cpu" && configuration <> "cpu-portable" then requireGpu ()
    use model = load (storiesOptions configuration) storiesModel
    // llama3.cu prints the echoed prompt and then the continuation: compare the stream.
    let printed = Text.StringBuilder()
    model.GenerateStream("I have a dream", GenerationSettings.Legacy, fun t -> printed.Append(t.Text) |> ignore) |> ignore
    Assert.Equal(storiesGolden, printed.ToString())
    if configuration.EndsWith "streamed" then
        Assert.Contains(model.Plan.Layers, fun l -> l.Weights = Llama3.Runtime.Streamed)

[<Fact>]
let ``stories15M logits agree between CPU and GPU at every position`` () =
    requireGpu ()
    use cpu = load cpuExact storiesModel
    use gpu = load { ModelOptions.Default with ExecutionMode = GpuOnly; UseCpuFallback = false } storiesModel
    let tokens = [| 1; 306; 505; 263; 12561; 29889; 940; 12561 |]
    let cpuLogits = cpu.Logits tokens
    let gpuLogits = gpu.Logits tokens
    for pos in 0 .. tokens.Length - 1 do
        let a = cpuLogits.[pos]
        let b = gpuLogits.[pos]
        Assert.True(relativeError b a < 1e-4f, $"position %d{pos}: %g{relativeError b a}")
        Assert.Equal(argmax a, argmax b)

// ------------------------------------------------------------------------------------------------
// Qwen3 against the independent NumPy float64 reference (tools/reference/qwen3_reference.py)
// ------------------------------------------------------------------------------------------------

type private Reference = { Tokens: int[]; TopIds: int[][]; TopLogits: float[][] }

let private reference =
    lazy
        (let path = Path.Combine(repoRoot, "tests", "NumericalParityTests", "data", "qwen3-0.6b-f32.reference.json")
         use doc = JsonDocument.Parse(File.ReadAllText path)
         let root = doc.RootElement
         let positions = [| for p in root.GetProperty("positions").EnumerateArray() -> p |]
         { Tokens = [| for t in root.GetProperty("tokens").EnumerateArray() -> t.GetInt32() |]
           TopIds = positions |> Array.map (fun p -> [| for i in p.GetProperty("top_ids").EnumerateArray() -> i.GetInt32() |])
           TopLogits = positions |> Array.map (fun p -> [| for v in p.GetProperty("top_logits").EnumerateArray() -> v.GetDouble() |]) })

let qwenConfigurations () =
    let data = TheoryData<string>()
    for name in [ "cpu"; "gpu"; "hybrid" ] do data.Add name
    data

[<Theory; MemberData(nameof qwenConfigurations)>]
let ``Qwen3-0.6B F32 matches the NumPy float64 reference`` (configuration: string) =
    let path = requireModel (qwen3F32 ())
    let options =
        match configuration with
        | "cpu" -> cpuExact
        | "gpu" ->
            requireGpu ()
            { ModelOptions.Default with ExecutionMode = GpuOnly; UseCpuFallback = false; ContextLength = Some 64 }
        | _ ->
            requireGpu ()
            { ModelOptions.Default with GpuLayers = Some 14; UseCpuFallback = false; ContextLength = Some 64; QuantizedCpuActivations = false }
    use model = load options path
    let r = reference.Value
    let all = model.Logits r.Tokens
    for pos in 0 .. r.Tokens.Length - 1 do
        let logits = all.[pos]
        Assert.Equal(r.TopIds.[pos].[0], argmax logits)
        for k in 0 .. r.TopIds.[pos].Length - 1 do
            let expected = r.TopLogits.[pos].[k]
            let actual = float logits.[r.TopIds.[pos].[k]]
            Assert.True(abs (actual - expected) < 2e-3, $"%s{configuration} pos %d{pos} top%d{k}: %g{actual} vs %g{expected}")

[<Fact>]
let ``Qwen3 Q8_0: the GPU and the exact CPU path agree`` () =
    let path = requireModel (qwen3Q8 ())
    requireGpu ()
    let r = reference.Value
    let run options =
        use model = load { options with ContextLength = Some 64 } path
        model.Logits r.Tokens
    let exact = run cpuExact
    let gpu = run { ModelOptions.Default with ExecutionMode = GpuOnly; UseCpuFallback = false }
    for pos in 0 .. r.Tokens.Length - 1 do
        // Same weights, float activations: only summation order differs.
        Assert.True(relativeError gpu.[pos] exact.[pos] < 1e-3f, $"gpu vs exact @%d{pos}: %g{relativeError gpu.[pos] exact.[pos]}")

/// int8 activations are approximate by design (as llama.cpp's Q8 activation path). Qwen3's
/// attention sink drives a few residual dimensions to thousands at position 0; without outlier
/// handling they set block scales that round the rest of their blocks to zero, and position 0
/// deviates by tens of percent. With the default outlier policy every position stays close.
[<Fact>]
let ``Qwen3 Q8_0: the integer CPU path stays close to the exact path at every position`` () =
    let path = requireModel (qwen3Q8 ())
    let r = reference.Value
    let run options =
        use model = load { options with ContextLength = Some 64 } path
        model.Logits r.Tokens
    let exact = run cpuExact
    let quantized = run { ModelOptions.Default with ExecutionMode = CpuOnly }
    let plain = run { ModelOptions.Default with ExecutionMode = CpuOnly; CpuOutliers = OutlierPolicy.Off }
    let errors = Array.map2 relativeError quantized exact
    let plainErrors = Array.map2 relativeError plain exact
    let listing = String.Join(", ", Array.map2 (fun (a: float32) (b: float32) -> $"%.4f{a}/%.4f{b}") errors plainErrors)
    Assert.True(Array.forall (fun e -> e < 7e-2f) errors, $"int8 vs exact per position (policy/off): %s{listing}")
    let errPlain = relativeError plain.[0] exact.[0]
    let errPolicy = relativeError quantized.[0] exact.[0]
    Assert.True(errPlain > 4.0f * errPolicy, $"position 0: %g{errPlain} without outlier handling, %g{errPolicy} with it")
    let agreement = Array.map2 (fun a b -> if argmax a = argmax b then 1 else 0) quantized exact |> Array.sum
    Assert.True(agreement >= r.Tokens.Length - 1, $"int8 top-1 agreement %d{agreement}/%d{r.Tokens.Length}")

// ------------------------------------------------------------------------------------------------
// Chat sessions: a session's keys and values, kept between turns, equal a full replay's
// ------------------------------------------------------------------------------------------------

[<Fact>]
let ``a chat continued on its session equals one interrupted by another generation and one replayed from scratch`` () =
    let path = requireModel (qwen3Q8 ())
    let options = { ModelOptions.Default with ContextLength = Some 512 }
    use model = load options path
    let settings = { GenerationSettings.Default with Sampling = SamplingSettings.Greedy; MaxNewTokens = 24 }
    // Session A runs both turns back to back (second turn reuses the KV cache).
    use a = model.CreateChat()
    let a1 = a.Send("Diga um número entre 1 e 10.", settings)
    let a2 = a.Send("Agora some 5 a ele.", settings)
    // Session B is interrupted by another generation, which runs as a sequence of its own and
    // leaves B's session in place: turn 2 feeds only what A's turn 2 fed.
    use b = model.CreateChat()
    let b1 = b.Send("Diga um número entre 1 e 10.", settings)
    model.Generate("Unrelated prompt", settings) |> ignore
    let b2 = b.Send("Agora some 5 a ele.", settings)
    Assert.Equal(a1.Text, b1.Text)
    Assert.Equal(a2.Text, b2.Text)
    Assert.Equal(a2.PromptTokensFed, b2.PromptTokensFed)
    // Session C holds nothing: the conversation is loaded and fed whole at its second turn.
    use c = model.CreateChat()
    c.Load(a.Messages |> Seq.take 2, a.Started)
    let c2 = c.Send("Agora some 5 a ele.", settings)
    Assert.Equal(a2.Text, c2.Text)
    Assert.Equal(c2.PromptTokens, c2.PromptTokensFed)
    Assert.Equal<int seq>(a.History, b.History)

// ------------------------------------------------------------------------------------------------
// Large models (opt-in: LLAMA3_SLOW_TESTS=1, loads ~19 GB)
// ------------------------------------------------------------------------------------------------

[<Fact>]
let ``Qwen3-30B-A3B MoE answers a factual question with op-level hybrid placement`` () =
    if Environment.GetEnvironmentVariable "LLAMA3_SLOW_TESTS" <> "1" then Assert.Skip "Set LLAMA3_SLOW_TESTS=1 to run"
    let path = requireModel (tryModel [ "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf" ])
    use model = load { ModelOptions.Default with ContextLength = Some 512 } path
    let settings = { GenerationSettings.Default with Sampling = SamplingSettings.Greedy; MaxNewTokens = 40 }
    let answer = model.Generate("Qual é a capital do Brasil? Responda com uma palavra.", settings)
    Assert.Contains("Bras", answer)
    if gpuAvailable.Value then
        // Attention of every layer on a GPU; at least some experts on the CPU (4 GB card).
        Assert.All(model.Plan.Layers, fun l -> Assert.NotEqual(Llama3.Runtime.OnCpu, l.Attention))

// ------------------------------------------------------------------------------------------------
// Inkling-2-Mini against the NumPy float64 reference (tools/reference/inkling2_reference.py)
// ------------------------------------------------------------------------------------------------

let private inklingReference =
    lazy
        (let path = Path.Combine(repoRoot, "tests", "NumericalParityTests", "data", "inkling2-mini-reference.json")
         use doc = JsonDocument.Parse(File.ReadAllText path)
         let root = doc.RootElement
         let positions = [| for p in root.GetProperty("positions").EnumerateArray() -> p |]
         { Tokens = [| for t in root.GetProperty("tokens").EnumerateArray() -> t.GetInt32() |]
           TopIds = positions |> Array.map (fun p -> [| for i in p.GetProperty("top_ids").EnumerateArray() -> i.GetInt32() |])
           TopLogits = positions |> Array.map (fun p -> [| for v in p.GetProperty("top_logits").EnumerateArray() -> v.GetDouble() |]) })

/// The exact CPU path matches the reference to float32 rounding; the int8-activation path keeps
/// the top token and stays within its quantization error. Opt-in: 28 GB of weights.
[<Theory; InlineData(false); InlineData(true)>]
let ``Inkling-2-Mini matches the NumPy float64 reference`` (quantized: bool) =
    if Environment.GetEnvironmentVariable "LLAMA3_SLOW_TESTS" <> "1" then Assert.Skip "Set LLAMA3_SLOW_TESTS=1 to run"
    let path = requireModel (inkling2Mini ())
    use model = Llama3.load { ModelOptions.Default with ExecutionMode = CpuOnly; QuantizedCpuActivations = quantized; ContextLength = Some 1024 } path
    let r = inklingReference.Value
    let all = model.Logits r.Tokens
    let tolerance = if quantized then 0.1 else 5e-3
    for pos in 0 .. r.Tokens.Length - 1 do
        let logits = all.[pos]
        Assert.Equal(r.TopIds.[pos].[0], argmax logits)
        for k in 0 .. r.TopIds.[pos].Length - 1 do
            let expected = r.TopLogits.[pos].[k]
            let actual = float logits.[r.TopIds.[pos].[k]]
            Assert.True(abs (actual - expected) < tolerance, $"pos %d{pos} top%d{k}: %g{actual} vs %g{expected}")
    // The chat end to end (the int8 path only: the exact one decodes at a fraction of its speed):
    // reasoning, then the answer, then its own end of turn.
    if quantized then
        let settings = { GenerationSettings.Default with Sampling = SamplingSettings.Greedy; MaxNewTokens = 1000 }
        let result = model.GenerateStream("What is the capital of France? Answer in one word.", settings, ignore)
        Assert.Equal(EndOfTurn, result.StopReason)
        Assert.Contains("Paris", result.Text)

// ------------------------------------------------------------------------------------------------
// Qwen3-Embedding against the NumPy float64 reference (qwen3_reference.py --embed)
// ------------------------------------------------------------------------------------------------

type private EmbeddingReference = { Text: string; Tokens: int[]; Embedding: float[] }

let private embeddingReference =
    lazy
        (let path = Path.Combine(repoRoot, "tests", "NumericalParityTests", "data", "qwen3-embedding-0.6b-q8_0.reference.json")
         use doc = JsonDocument.Parse(File.ReadAllText path)
         [| for e in doc.RootElement.GetProperty("entries").EnumerateArray() ->
                { Text = e.GetProperty("text").GetString()
                  Tokens = [| for t in e.GetProperty("tokens").EnumerateArray() -> t.GetInt32() |]
                  Embedding = [| for v in e.GetProperty("embedding").EnumerateArray() -> v.GetDouble() |] } |])

let embeddingConfigurations () =
    let data = TheoryData<string>()
    for name in [ "cpu"; "cpu-int8"; "gpu"; "hybrid" ] do data.Add name
    data

/// The exact CPU path matches the reference to float32 rounding; the int8-activation path, the GPU
/// and a split plan stay within their summation and quantization error.
[<Theory; MemberData(nameof embeddingConfigurations)>]
let ``Qwen3-Embedding matches the NumPy float64 reference`` (configuration: string) =
    let path = requireModel (qwen3Embedding ())
    let options, tolerance =
        match configuration with
        | "cpu" -> cpuExact, 1e-6
        | "cpu-int8" -> { ModelOptions.Default with ExecutionMode = CpuOnly }, 5e-3
        | "gpu" ->
            requireGpu ()
            { ModelOptions.Default with ExecutionMode = GpuOnly; UseCpuFallback = false }, 1e-3
        | _ ->
            requireGpu ()
            { ModelOptions.Default with GpuLayers = Some 14; UseCpuFallback = false; QuantizedCpuActivations = false }, 1e-3
    use model = load { options with ContextLength = Some 64 } path
    for r in embeddingReference.Value do
        Assert.Equal<int[]>(r.Tokens, model.EmbeddingTokens r.Text)
        let actual = model.Embed r.Text
        let worst = Array.fold2 (fun acc (a: float32) e -> max acc (abs (float a - e))) 0.0 actual r.Embedding
        Assert.True(worst < tolerance, $"%s{configuration} '%s{r.Text}': max difference %g{worst}")

// ------------------------------------------------------------------------------------------------
// bge-m3: the unigram tokenizer against llama.cpp, the encoder against bert_reference.py
// ------------------------------------------------------------------------------------------------

/// Every text of the corpus (scripts, compatibility forms the character map folds, runs of spaces,
/// tabs and newlines, controls, emoji, rare characters, random mixtures) gets the ids llama.cpp's
/// llama-tokenize gives (CLS and SEP around them).
[<Fact>]
let ``the bge-m3 unigram tokenizer gives llama.cpp's ids`` () =
    let path = requireModel (bgeM3 ())
    let tokenizer = UnigramTokenizer.FromGguf(GgufFile.Open path)
    let file = Path.Combine(repoRoot, "tests", "NumericalParityTests", "data", "bge-m3-q8_0.tokens.json")
    use doc = JsonDocument.Parse(File.ReadAllText file)
    let mutable cases = 0
    for c in doc.RootElement.GetProperty("cases").EnumerateArray() do
        let text = c.GetProperty("text").GetString()
        let expected = [| for i in c.GetProperty("ids").EnumerateArray() -> i.GetInt32() |]
        Assert.Equal<int[]>(expected, Array.concat [ [| 0 |]; tokenizer.EncodeIds text; [| 2 |] ])
        cases <- cases + 1
    Assert.True(cases > 200)

/// The exact path matches the float64 reference to float32 rounding; int8 activations stay close.
[<Theory>]
[<InlineData(false, 1e-6)>]
[<InlineData(true, 3e-3)>]
let ``the bge-m3 encoder matches the NumPy float64 reference`` (quantized: bool, tolerance: float) =
    let path = requireModel (bgeM3 ())
    use encoder = EncoderEmbedder.Load(path, { EncoderOptions.Default with QuantizedActivations = quantized })
    let file = Path.Combine(repoRoot, "tests", "NumericalParityTests", "data", "bge-m3-q8_0.reference.json")
    use doc = JsonDocument.Parse(File.ReadAllText file)
    for e in doc.RootElement.GetProperty("entries").EnumerateArray() do
        let text = e.GetProperty("text").GetString()
        let tokens = [| for t in e.GetProperty("tokens").EnumerateArray() -> t.GetInt32() |]
        let reference = [| for v in e.GetProperty("embedding").EnumerateArray() -> v.GetDouble() |]
        Assert.Equal<int[]>(tokens, encoder.EmbeddingTokens text)
        let actual = encoder.Embed text
        let worst = Array.fold2 (fun acc (a: float32) r -> max acc (abs (float a - r))) 0.0 actual reference
        Assert.True(worst < tolerance, $"'%s{text}' (int8 %b{quantized}): max difference %g{worst}")
