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

/// Whether GPU 0 has dp4a, which its int8 activations need (without it the GPU keeps the float path).
let private gpuDp4a =
    lazy (match Llama3.Backend.Cuda.CudaPlatform.TryCreate() with
          | Ok p ->
              use p = p
              p.Devices.[0].Dp4a
          | Error _ -> false)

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

/// stories15M on the GPU alone with steps of 128 rows under a budget of mb MiB.
let private streamingOptions (mb: int) =
    { ModelOptions.Default with ExecutionMode = GpuOnly; UseCpuFallback = false; StepTokens = 128; GpuMemoryLimitMB = Some mb }

/// The smallest budget in MiB whose plan for stories15M satisfies <paramref name="wanted"/>
/// (monotone in the budget: a bisection, each step one plan), failing clearly when none up to
/// 4 GiB does.
let private smallestBudget (what: string) (wanted: Llama3.Runtime.ExecutionPlan -> bool) =
    let fits mb =
        try wanted (Llama3.plan (streamingOptions mb) storiesModel)
        with :? InvalidOperationException -> false
    if not (fits 4096) then failwith $"no budget up to 4 GiB gives stories15M %s{what}"
    let mutable low, high = 1, 4096
    while low < high do
        let middle = (low + high) / 2
        if fits middle then high <- middle else low <- middle + 1
    low

/// The smallest budget that keeps every layer on the GPU (classifier, workspace and KV fit, the
/// layers stream through two slots), and the smallest that keeps the first layer resident (layers
/// become resident in order as the budget grows, so the others still stream there; the test
/// checks it), whatever the device's allocation granularity.
let private streamingBudget = lazy (smallestBudget "a plan on the GPU" (fun _ -> true))
let private mixedBudget =
    lazy (smallestBudget "a resident first layer" (fun p -> p.Layers.[0].Weights = Llama3.Runtime.Resident))

let private storiesOptions (name: string) =
    let o = ModelOptions.Default
    match name with
    | "cpu" -> { o with ExecutionMode = CpuOnly }
    | "cpu-portable" -> { o with ExecutionMode = CpuOnly; CpuIsa = Some Portable }
    | "gpu" -> { o with ExecutionMode = GpuOnly; UseCpuFallback = false }
    | "hybrid-3-layers" -> { o with ExecutionMode = Hybrid; GpuLayers = Some 3; UseCpuFallback = false }
    | "gpu-kv-host" -> { o with ExecutionMode = GpuOnly; KvCache = HostMemory; UseCpuFallback = false }
    // The smallest budgets that keep every layer on the GPU (all streaming through two slots) and
    // the first one resident beside the streamed ones (streamingBudget, mixedBudget).
    | "gpu-streamed" -> streamingOptions streamingBudget.Value
    | "hybrid-streamed" ->
        { o with ExecutionMode = Hybrid; Offload = StreamWeights; GpuMemoryLimitMB = Some mixedBudget.Value; UseCpuFallback = false; StepTokens = 128 }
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
    if configuration = "hybrid-streamed" then
        Assert.Contains(model.Plan.Layers, fun l -> l.Weights = Llama3.Runtime.Resident)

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
    let gpu = run { ModelOptions.Default with ExecutionMode = GpuOnly; UseCpuFallback = false; QuantizedGpuActivations = false }
    for pos in 0 .. r.Tokens.Length - 1 do
        // Same weights, float activations: only summation order differs.
        Assert.True(relativeError gpu.[pos] exact.[pos] < 1e-3f, $"gpu vs exact @%d{pos}: %g{relativeError gpu.[pos] exact.[pos]}")
    // int8 activations on both: the same quantizer and outlier rule. At position 0 (no earlier
    // position to attend to) the inputs of each product differ only by the float rounding of norms
    // and sums, so few values cross a rounding step: the two int8 paths are closer to each other
    // than half the distance of the CPU's to the exact one. Later positions carry attention
    // differences that move more of them, so the GPU's int8 path is as far from the exact one as
    // the CPU's and picks the CPU's token.
    // Without dp4a the GPU keeps the float path: none of the int8 checks apply.
    if gpuDp4a.Value then
        let cpuInt8 = run { ModelOptions.Default with ExecutionMode = CpuOnly }
        let gpuInt8 = run { ModelOptions.Default with ExecutionMode = GpuOnly; UseCpuFallback = false }
        // The engines' numerics keys (session files, stored embeddings) tell the paths apart, a split
        // plan computing int8 on both devices included.
        let numerics options =
            use model = load { options with ContextLength = Some 64 } path
            model.Numerics
        let keys =
            [ numerics { ModelOptions.Default with ExecutionMode = GpuOnly; UseCpuFallback = false; QuantizedGpuActivations = false }
              numerics { ModelOptions.Default with ExecutionMode = GpuOnly; UseCpuFallback = false }
              numerics { ModelOptions.Default with ExecutionMode = CpuOnly }
              numerics { ModelOptions.Default with GpuLayers = Some 14; UseCpuFallback = false } ]
        Assert.Equal(keys.Length, (List.distinct keys).Length)
        Assert.Equal(numerics cpuExact, keys.[0])
        let apart = relativeError gpuInt8.[0] cpuInt8.[0]
        let quantization = relativeError cpuInt8.[0] exact.[0]
        Assert.True(apart < 0.5f * quantization, $"gpu int8 vs cpu int8 @0: %g{apart}, cpu int8 vs exact: %g{quantization}")
        let mean (f: int -> float32) = Seq.averageBy f (seq { 0 .. r.Tokens.Length - 1 })
        let gpuError = mean (fun p -> relativeError gpuInt8.[p] exact.[p])
        let cpuError = mean (fun p -> relativeError cpuInt8.[p] exact.[p])
        Assert.True(gpuError < 1.25f * cpuError, $"mean error against the exact path: gpu int8 %g{gpuError}, cpu int8 %g{cpuError}")
        for pos in 0 .. r.Tokens.Length - 1 do
            Assert.True(relativeError gpuInt8.[pos] exact.[pos] < 5e-2f, $"gpu int8 vs exact @%d{pos}: %g{relativeError gpuInt8.[pos] exact.[pos]}")
            Assert.Equal(argmax cpuInt8.[pos], argmax gpuInt8.[pos])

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
    let plain = run { ModelOptions.Default with ExecutionMode = CpuOnly; ActivationOutliers = OutlierPolicy.Off }
    let errors = Array.map2 relativeError quantized exact
    let plainErrors = Array.map2 relativeError plain exact
    let listing = String.Join(", ", Array.map2 (fun (a: float32) (b: float32) -> $"%.4f{a}/%.4f{b}") errors plainErrors)
    Assert.True(Array.forall (fun e -> e < 7e-2f) errors, $"int8 vs exact per position (policy/off): %s{listing}")
    let errPlain = relativeError plain.[0] exact.[0]
    let errPolicy = relativeError quantized.[0] exact.[0]
    Assert.True(errPlain > 4.0f * errPolicy, $"position 0: %g{errPlain} without outlier handling, %g{errPolicy} with it")
    let agreement = Array.map2 (fun a b -> if argmax a = argmax b then 1 else 0) quantized exact |> Array.sum
    Assert.True(agreement >= r.Tokens.Length - 1, $"int8 top-1 agreement %d{agreement}/%d{r.Tokens.Length}")

/// Qwen3-0.6B quantizations that together hold every group format (GroupFormat), each with the
/// share of positions whose exact-path top-1 must equal the F32 reference's, the largest relative
/// error of the int8 path against the exact one and the positions where their top-1 must agree.
/// Measured, less one position (Q8_0 itself agrees with F32 at 16 of 18): fewer bits, less
/// quality, and a model that poor (1-bit) amplifies the int8 rounding chaotically.
let groupQuantizations () =
    let data = TheoryData<string, float, float32, int>()
    for file, quality, int8Error, int8Agreement in
        [ "matrix/Qwen3-0.6B-Q5_K_M.gguf", 0.77, 0.05f, 17      // Q5_K
          "matrix/Qwen3-0.6B-IQ4_XS.gguf", 0.77, 0.05f, 16      // IQ4_XS
          "matrix/Qwen3-0.6B-IQ4_NL.gguf", 0.72, 0.05f, 17      // IQ4_NL
          "matrix/Qwen3-0.6B-Q3_K_M.gguf", 0.66, 0.05f, 17      // Q3_K, Q4_K, Q5_K
          "matrix/Qwen3-0.6B-Q2_K.gguf", 0.44, 0.08f, 17        // Q2_K, Q3_K
          "matrix2/Qwen3-0.6B-IQ3_XXS.gguf", 0.5, 0.07f, 16     // IQ3_XXS, IQ3_S, IQ2_S
          "matrix2/Qwen3-0.6B-IQ2_M.gguf", 0.38, 0.07f, 17      // IQ2_S, IQ3_S
          "matrix2/Qwen3-0.6B-IQ2_XS.gguf", 0.27, 0.1f, 16      // IQ2_XS, Q2_K
          "matrix/Qwen3-0.6B-UD-IQ1_S.gguf", 0.0, 0.6f, 9 ] do  // IQ1_S, IQ1_M, IQ2_XXS and five more
        data.Add(file, quality, int8Error, int8Agreement)
    data

/// A model in group formats on every path: the GPU and the exact CPU path agree (same weights,
/// float activations), the integer CPU path stays near the exact one, the GPU with its default
/// int8 activations (its Q4_K and Q8_0 tensors) within the integer path's bounds, and the exact
/// path's top-1 agrees with the F32 reference at the share of positions the quantization's bits
/// allow.
[<Theory; MemberData(nameof groupQuantizations)>]
let ``Qwen3 in group formats: GPU, integer and exact CPU paths agree`` (file: string, quality: float, int8Error: float32, int8Agreement: int) =
    let path = requireModel (tryModel [ file ])
    let r = reference.Value
    let run options =
        use model = load { options with ContextLength = Some 64 } path
        model.Logits r.Tokens
    let exact = run cpuExact
    let quantized = run { ModelOptions.Default with ExecutionMode = CpuOnly }
    let errors = Array.map2 relativeError quantized exact
    Assert.True(Array.forall (fun e -> e < int8Error) errors, $"%s{file}: int8 vs exact per position: %A{errors}")
    let matches = Array.map2 (fun a b -> if argmax a = argmax b then 1 else 0) quantized exact |> Array.sum
    Assert.True(matches >= int8Agreement, $"%s{file}: int8 top-1 agreement %d{matches}/%d{r.Tokens.Length}")
    let referenceTop = r.TopIds |> Array.map (fun ids -> ids.[0])
    let measured = Array.map2 (fun (l: float32[]) top -> if argmax l = top then 1.0 else 0.0) exact referenceTop |> Array.average
    Assert.True(measured >= quality, $"%s{file}: top-1 equal to F32's at %.2f{measured} of positions, %.2f{quality} expected")
    if gpuAvailable.Value then
        let gpu = run { ModelOptions.Default with ExecutionMode = GpuOnly; UseCpuFallback = false; QuantizedGpuActivations = false }
        for pos in 0 .. r.Tokens.Length - 1 do
            Assert.True(relativeError gpu.[pos] exact.[pos] < 1e-3f, $"%s{file}: gpu vs exact @%d{pos}: %g{relativeError gpu.[pos] exact.[pos]}")
        let gpuInt8 = run { ModelOptions.Default with ExecutionMode = GpuOnly; UseCpuFallback = false }
        let gpuErrors = Array.map2 relativeError gpuInt8 exact
        Assert.True(Array.forall (fun e -> e < int8Error) gpuErrors, $"%s{file}: gpu int8 vs exact per position: %A{gpuErrors}")
        let gpuMatches = Array.map2 (fun a b -> if argmax a = argmax b then 1 else 0) gpuInt8 exact |> Array.sum
        Assert.True(gpuMatches >= int8Agreement, $"%s{file}: gpu int8 top-1 agreement %d{gpuMatches}/%d{r.Tokens.Length}")

/// A GPU that holds no group-format weight of its own (every layer streamed through the two slots,
/// the classifier Q6_K) still computes group products: the smallest GPU budget the planner accepts
/// for Qwen3-0.6B Q2_K streams every layer, and the logits match the exact CPU path.
[<Fact>]
let ``Qwen3 in group formats streams every layer through the GPU slots`` () =
    let path = requireModel (tryModel [ "matrix/Qwen3-0.6B-Q2_K.gguf" ])
    requireGpu ()
    let options mb =
        { ModelOptions.Default with
            ExecutionMode = GpuOnly; UseCpuFallback = false; ContextLength = Some 64; GpuMemoryLimitMB = Some mb; QuantizedGpuActivations = false }
    let fits mb = try Some(Llama3.plan (options mb) path) with :? InvalidOperationException -> None
    let mb = Seq.initInfinite id |> Seq.skip 64 |> Seq.find (fun mb -> (fits mb).IsSome || mb > 4096)
    let plan = (fits mb).Value
    Assert.True(plan.Layers |> Array.forall (fun l -> l.Weights = Llama3.Runtime.WeightResidency.Streamed), $"%d{mb} MB: %s{plan.Describe()}")
    let r = reference.Value
    let run o =
        use model = load o path
        model.Logits r.Tokens
    let exact = run { cpuExact with ContextLength = Some 64 }
    let streamed = run (options mb)
    for pos in 0 .. r.Tokens.Length - 1 do
        Assert.True(relativeError streamed.[pos] exact.[pos] < 1e-3f, $"streamed vs exact @%d{pos}: %g{relativeError streamed.[pos] exact.[pos]}")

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
/// the top token and stays within its quantization error; on a GPU (whole, or with the experts
/// that do not fit on the exact CPU path) the model matches it as the exact path does. Opt-in: 28 GB
/// of weights.
[<Theory; InlineData("cpu-exact"); InlineData("cpu-int8"); InlineData("gpu")>]
let ``Inkling-2-Mini matches the NumPy float64 reference`` (configuration: string) =
    if Environment.GetEnvironmentVariable "LLAMA3_SLOW_TESTS" <> "1" then Assert.Skip "Set LLAMA3_SLOW_TESTS=1 to run"
    let path = requireModel (inkling2Mini ())
    let quantized = configuration = "cpu-int8"
    let options =
        if configuration = "gpu" then
            requireGpu ()
            { ModelOptions.Default with ExecutionMode = GpuOnly; QuantizedCpuActivations = false; QuantizedGpuActivations = false; ContextLength = Some 1024 }
        else { ModelOptions.Default with ExecutionMode = CpuOnly; QuantizedCpuActivations = quantized; ContextLength = Some 1024 }
    if configuration = "gpu" then
        // The hybrid split under a budget that holds the fixed part but not every expert (about
        // 2.4 GiB fixed and 1 GiB of experts per layer at this context): Hybrid, each layer's
        // experts on the GPU or the CPU, within the budget, with a note; refused without the
        // fallback in GpuOnly.
        let limited = { options with GpuMemoryLimitMB = Some 3000 }
        let plan = Llama3.plan limited path
        Assert.Equal(Hybrid, plan.Mode)
        Assert.True(plan.Layers |> Array.exists (fun l -> l.Ffn = Llama3.Runtime.OnCpu), plan.Describe())
        Assert.True(plan.GpuBytes.[0] <= plan.GpuBudgets.[0], plan.Describe())
        Assert.Contains(plan.Notes, fun n -> n.Contains "run on the CPU")
        Assert.Throws<InvalidOperationException>(fun () -> Llama3.plan { limited with UseCpuFallback = false } path |> ignore) |> ignore
    use model = Llama3.load options path
    if configuration = "gpu" then Assert.NotEqual(CpuOnly, model.Plan.Mode)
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
    for name in [ "cpu"; "cpu-int8"; "gpu"; "gpu-int8"; "hybrid" ] do data.Add name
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
            { ModelOptions.Default with ExecutionMode = GpuOnly; UseCpuFallback = false; QuantizedGpuActivations = false }, 1e-3
        | "gpu-int8" ->
            requireGpu ()
            { ModelOptions.Default with ExecutionMode = GpuOnly; UseCpuFallback = false }, 5e-3
        | _ ->
            requireGpu ()
            { ModelOptions.Default with GpuLayers = Some 14; UseCpuFallback = false; QuantizedCpuActivations = false; QuantizedGpuActivations = false }, 1e-3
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
