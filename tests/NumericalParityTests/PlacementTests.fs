/// Every placement the scheduler can produce must compute the same function: synthetic dense and
/// MoE models are run under CPU, GPU and mixed (op-level) placements and compared with the
/// independent float64 reference forward pass.
module Llama3.Tests.PlacementTests

open System
open Xunit
open Llama3
open Llama3.Core
open Llama3.Backend.Cpu
open Llama3.Backend.Cuda
open ILGPU.Runtime
open Llama3.Runtime
open Llama3.Tests.TestSupport

let private gpuPlatform = lazy (CudaPlatform.TryCreate() |> Result.toOption)

let private tokens = [| 5; 17; 200; 3; 99; 42 |]

let private references = Collections.Concurrent.ConcurrentDictionary<struct (GgmlType * bool), HostModel * float[][]>()

let private modelAndReference (dtype: GgmlType) (moe: bool) =
    references.GetOrAdd(struct (dtype, moe), fun _ ->
        let model = ReferenceModel.synthetic (int dtype * 7 + (if moe then 1 else 0)) dtype moe
        model, ReferenceModel.forward model tokens)

let private layer i attention ffn weights kv =
    { Layer = i; Attention = attention; Ffn = ffn; Weights = weights; KvCache = kv }

/// Named placements over the 3-layer synthetic model.
let private g0 = OnGpu 0
let private g1 = OnGpu 1

let private placements: (string * (bool -> LayerPlan[] * Placement)) list =
    [ "cpu", fun _ -> Array.init 3 (fun i -> layer i OnCpu OnCpu Resident OnCpu), OnCpu
      "gpu", fun _ -> Array.init 3 (fun i -> layer i g0 g0 Resident g0), g0
      "attention-gpu-ffn-cpu", fun _ -> Array.init 3 (fun i -> layer i g0 OnCpu Resident g0), g0
      "attention-cpu-ffn-gpu", fun _ -> Array.init 3 (fun i -> layer i OnCpu g0 Resident OnCpu), OnCpu
      "alternating-layers", fun _ -> Array.init 3 (fun i -> let p = (if i % 2 = 0 then g0 else OnCpu) in layer i p p Resident p), OnCpu
      "gpu-kv-host", fun _ -> Array.init 3 (fun i -> layer i g0 g0 Resident OnCpu), g0
      // Streaming applies to dense layers only (the scheduler never streams experts).
      "gpu-streamed", fun moe -> Array.init 3 (fun i -> layer i g0 g0 (if i = 0 || moe then Resident else Streamed) g0), g0
      // Two independent CUDA contexts (two GPUs, or two contexts on one GPU when only one exists):
      // CPU -> GPU0 -> GPU1 pipeline, activations crossing every device boundary.
      "two-gpus-pipeline", fun _ -> [| layer 0 OnCpu OnCpu Resident OnCpu; layer 1 g0 g0 Resident g0; layer 2 g1 g1 Resident g1 |], g1
      // Attention and FFN of one layer on different GPUs, KV on the attention GPU.
      "two-gpus-split-parts", fun _ -> Array.init 3 (fun i -> layer i g0 g1 Resident g0), g1 ]

let cases () =
    let data = TheoryData<string, GgmlType, bool>()
    for (name, _) in placements do
        for dtype in [ GgmlType.Q8_0; GgmlType.Q4_K ] do
            for moe in [ false; true ] do
                data.Add(name, dtype, moe)
    data

[<Theory; MemberData(nameof cases)>]
let ``every placement matches the float64 reference`` (placement: string, dtype: GgmlType, moe: bool) =
    let model, expected = modelAndReference dtype moe
    let layers, output = (placements |> List.find (fun (n, _) -> n = placement) |> snd) moe
    let plan =
        { Mode = Hybrid
          Gpus = []
          Capacity = 64
          PoolTokens = 64
          Layers = layers
          Output = output
          GpuBudgets = [| 0L; 0L |]
          GpuBytes = [| 0L; 0L |]
          StagingBytes = 0L
          Notes = [] }
    let gpus =
        if plan.UsesGpu then
            match gpuPlatform.Value with
            | Some p ->
                // Real GPU i when present, otherwise an extra context on device 0.
                [| for i in 0 .. 1 -> if List.contains i plan.UsedGpus then Some(p.CreateBackend(min i (p.Devices.Length - 1)) :> IComputeBackend) else None |]
            | None ->
                skipUnavailable "No CUDA device available"
                [||]
        else [| None; None |]
    use cpu = new CpuBackend({ CpuOptions.Default with Threads = 4; QuantizedActivations = false })
    try
        use engine = ExecutionEngine.Create(model, plan, cpu, gpus)
        for pos in 0 .. tokens.Length - 1 do
            let actual = (engine.Forward(tokens.[pos], pos, true)).Value
            let reference = expected.[pos] |> Array.map float32
            let err = relativeError actual reference
            Assert.True(err < 1e-3f, $"%s{placement} %A{dtype} moe=%b{moe} @%d{pos}: relative error %g{err}")
            Assert.Equal(argmax reference, argmax actual)
    finally
        for g in gpus do g |> Option.iter (fun b -> b.Dispose())

/// Architecture variants x placements that stress them: interleaved RoPE with rope_freqs (Llama
/// 3.1), QKV biases with a tied F32 classifier (Qwen2), and 5-layer models whose streamed layers
/// wrap around the two slots (odd count, >= 3 streamed, prefetch across tokens).
let variantCases () =
    let data = TheoryData<string, string>()
    for variant in [ "llama31"; "qwen2-tied"; "five-layers" ] do
        for placement in [ "cpu"; "gpu"; "split"; "stream-all"; "stream-tail" ] do
            data.Add(variant, placement)
    data

let private variantSpec (variant: string) =
    let baseSpec = { ReferenceModel.SyntheticSpec.Create(91, GgmlType.Q8_0, false) with Layers = 5 }
    match variant with
    | "llama31" -> { baseSpec with RopeMode = Interleaved; FreqFactors = true; QkNorm = false }
    | "qwen2-tied" -> { baseSpec with QkvBias = true; QkNorm = false; TiedClassifier = true; DType = GgmlType.Q4_K }
    | _ -> { baseSpec with DType = GgmlType.Q6_K }

let private variantModels = Collections.Concurrent.ConcurrentDictionary<string, HostModel * float[][]>()

[<Theory; MemberData(nameof variantCases)>]
let ``architecture variants match the float64 reference on every placement`` (variant: string, placement: string) =
    let model, expected =
        variantModels.GetOrAdd(variant, fun v ->
            let m = ReferenceModel.syntheticWith (variantSpec v)
            m, ReferenceModel.forward m tokens)
    let n = model.Config.NumLayers
    let layers, output =
        match placement with
        | "cpu" -> Array.init n (fun i -> layer i OnCpu OnCpu Resident OnCpu), OnCpu
        | "gpu" -> Array.init n (fun i -> layer i g0 g0 Resident g0), g0
        | "split" -> Array.init n (fun i -> if i < 2 then layer i OnCpu OnCpu Resident OnCpu else layer i g0 g0 Resident g0), g0
        | "stream-all" -> Array.init n (fun i -> layer i g0 g0 Streamed g0), g0
        | _ -> Array.init n (fun i -> layer i g0 g0 (if i < 2 then Resident else Streamed) g0), g0
    let plan =
        { Mode = Hybrid
          Gpus = []
          Capacity = 64
          PoolTokens = 64
          Layers = layers
          Output = output
          GpuBudgets = [| 0L |]
          GpuBytes = [| 0L |]
          StagingBytes = 0L
          Notes = [] }
    let gpus =
        if plan.UsesGpu then
            match gpuPlatform.Value with
            | Some p -> [| Some(p.CreateBackend 0 :> IComputeBackend) |]
            | None ->
                skipUnavailable "No CUDA device available"
                [||]
        else [| None |]
    use cpu = new CpuBackend({ CpuOptions.Default with Threads = 4; QuantizedActivations = false })
    try
        use engine = ExecutionEngine.Create(model, plan, cpu, gpus)
        for pos in 0 .. tokens.Length - 1 do
            let actual = (engine.Forward(tokens.[pos], pos, true)).Value
            let reference = expected.[pos] |> Array.map float32
            let err = relativeError actual reference
            Assert.True(err < 1e-3f, $"%s{variant}/%s{placement} @%d{pos}: relative error %g{err}")
            Assert.Equal(argmax reference, argmax actual)
    finally
        for g in gpus do g |> Option.iter (fun b -> b.Dispose())

[<Fact>]
let ``routing observer reports the experts each MoE layer selected`` () =
    let model, _ = modelAndReference GgmlType.Q8_0 true
    let plan =
        { Mode = CpuOnly; Gpus = []; Capacity = 64; PoolTokens = 64; Layers = Array.init 3 (fun i -> layer i OnCpu OnCpu Resident OnCpu)
          Output = OnCpu; GpuBudgets = [||]; GpuBytes = [||]; StagingBytes = 0L; Notes = [] }
    use cpu = new CpuBackend({ CpuOptions.Default with Threads = 2; QuantizedActivations = false })
    use engine = ExecutionEngine.Create(model, plan, cpu, [||])
    let seen = ResizeArray<int * int * int[] * float32[]>()
    engine.Transformer.AddObserver
        { new IForwardObserver with
            member _.CaptureHiddenStates = false
            member _.OnHiddenState(_, _, _) = ()
            member _.OnExpertRouting(layer, position, experts, weights) = seen.Add((layer, position, experts, weights))
            member _.OnLogits(_, _) = () }
    engine.Forward(7, 0, true) |> ignore
    Assert.Equal(3, seen.Count)
    for (_, position, experts, weights) in seen do
        Assert.Equal(0, position)
        Assert.Equal(2, experts.Length)
        Assert.Equal(1.0f, Array.sum weights, 5)
        Assert.NotEqual(experts.[0], experts.[1])

// ------------------------------------------------------------------------------------------------
// Batched steps
// ------------------------------------------------------------------------------------------------

/// Prompts of 5, 9 and 2 tokens followed by 4 decoded tokens each (fixed tokens: the comparison is
/// of logits, so it does not depend on sampling).
let private batchSequences =
    [| [| 5; 17; 200; 3; 99; 42; 7; 81; 9 |]
       [| 11; 23; 47; 150; 2; 64; 128; 31; 77; 6; 19; 233; 1 |]
       [| 90; 14; 55; 70; 101; 8 |] |]

let private promptLengths = [| 5; 9; 2 |]

let batchCases () =
    let data = TheoryData<string, bool, bool>()
    for placement in [ "cpu"; "gpu"; "attention-gpu-ffn-cpu"; "gpu-kv-host"; "two-gpus-pipeline" ] do
        for moe in [ false; true ] do
            for quantized in [ false; true ] do
                data.Add(placement, moe, quantized)
    data

/// A sequence computes the same logits alone (one token per step, its own block table) and in a
/// batch (one step with every prompt, then one row per sequence per decode step, over other,
/// shuffled blocks), bit for bit on every placement; and the key summaries of the blocks the
/// batch wrote match a recount of the pools' keys.
[<Theory; MemberData(nameof batchCases)>]
let ``a sequence computes the same logits alone and in a batch`` (placement: string, moe: bool, quantized: bool) =
    let model, _ = modelAndReference GgmlType.Q8_0 moe
    let layers, output = (placements |> List.find (fun (n, _) -> n = placement) |> snd) moe
    let plan =
        { Mode = Hybrid
          Gpus = []
          Capacity = 64
          PoolTokens = 64
          Layers = layers
          Output = output
          GpuBudgets = [| 0L; 0L |]
          GpuBytes = [| 0L; 0L |]
          StagingBytes = 0L
          Notes = [] }
    let gpus =
        if plan.UsesGpu then
            match gpuPlatform.Value with
            | Some p ->
                [| for i in 0 .. 1 -> if List.contains i plan.UsedGpus then Some(p.CreateBackend(min i (p.Devices.Length - 1)) :> IComputeBackend) else None |]
            | None ->
                skipUnavailable "No CUDA device available"
                [||]
        else [| None; None |]
    let blockSize = 4
    let kv = { Blocks = 16; BlockSize = blockSize; KeySummaries = true }
    let limits = { MaxRows = 16; MaxTableEntries = 12; MaxSamples = 16 }
    use cpu = new CpuBackend({ CpuOptions.Default with Threads = 4; QuantizedActivations = quantized })
    try
        use engine = ExecutionEngine.Create(model, plan, cpu, gpus, kv, limits)
        let batch = StepBatch(limits)
        let tablesAlone = [| [| 0; 1; 2; 3 |]; [| 4; 5; 6; 7 |]; [| 8; 9; 10; 11 |] |]
        let tablesBatch = [| [| 15; 9; 4; 2 |]; [| 0; 13; 6; 11 |]; [| 7; 1; 12; 3 |] |]
        /// Row r of the batch: token at position of sequence s, attending through table offset.
        let setRow (r: int) (s: int) (position: int) (table: int[]) (offset: int) =
            batch.Tokens.[r] <- batchSequences.[s].[position]
            batch.Positions.[r] <- position
            batch.Slots.[r] <- table.[position / blockSize] * blockSize + position % blockSize
            batch.TableOffsets.[r] <- offset
            batch.Lengths.[r] <- position + 1
        let setTables (tables: int[][]) =
            let mutable n = 0
            for t in tables do
                Array.blit t 0 batch.Tables n t.Length
                n <- n + t.Length
            batch.TableLength <- n
        // Alone: every token of every sequence in its own step.
        let alone =
            [| for s in 0 .. 2 ->
                   [| for position in 0 .. batchSequences.[s].Length - 1 ->
                          setTables [| tablesAlone.[s] |]
                          setRow 0 s position tablesAlone.[s] 0
                          batch.Rows <- 1
                          batch.SampleRows.[0] <- 0
                          batch.SampleCount <- 1
                          Assert.Equal(1, engine.Step batch)
                          Array.copy (engine.Transformer.Logits 0) |] |]
        // Batched: all prompts in one step, then one row per sequence per decode position.
        setTables tablesBatch
        let mutable row = 0
        for s in 0 .. 2 do
            for position in 0 .. promptLengths.[s] - 1 do
                setRow row s position tablesBatch.[s] (4 * s)
                batch.SampleRows.[row] <- row
                row <- row + 1
        batch.Rows <- row
        batch.SampleCount <- row
        Assert.Equal(row, engine.Step batch)
        let batched = Array.init 3 (fun s -> Array.zeroCreate<float32[]> batchSequences.[s].Length)
        row <- 0
        for s in 0 .. 2 do
            for position in 0 .. promptLengths.[s] - 1 do
                batched.[s].[position] <- Array.copy (engine.Transformer.Logits row)
                row <- row + 1
        for step in 0 .. 3 do
            for s in 0 .. 2 do
                setRow s s (promptLengths.[s] + step) tablesBatch.[s] (4 * s)
                batch.SampleRows.[s] <- s
            batch.Rows <- 3
            batch.SampleCount <- 3
            Assert.Equal(3, engine.Step batch)
            for s in 0 .. 2 do
                batched.[s].[promptLengths.[s] + step] <- Array.copy (engine.Transformer.Logits s)
        for s in 0 .. 2 do
            for position in 0 .. batchSequences.[s].Length - 1 do
                Assert.True(
                    (alone.[s].[position] = batched.[s].[position]),
                    $"%s{placement} moe=%b{moe} quantized=%b{quantized} seq %d{s} @%d{position}: batch differs from alone")
        // Key summaries of every block the batched run wrote: a recount over the block's filled
        // offsets, from the pool's own keys, in every pool and layer.
        let config = model.Config
        let headDim = config.HeadDim
        let kvHeads = config.NumKvHeads
        for pool in engine.Transformer.Stages |> Array.map (fun st -> st.Pool) |> Array.distinct do
            let data, summaries =
                match pool with
                | :? CpuKvPool as c -> Array.concat c.Data, Array.concat c.Summaries
                | :? CudaKvPool as c -> c.Data.GetAsArray(), c.Summaries.GetAsArray()
                | other -> failwith $"Unexpected pool %s{other.GetType().Name}"
            let blockFloats = pool.Layers * 2 * kvHeads * blockSize * headDim
            let summaryFloats = pool.Layers * kvHeads * 2 * headDim
            for s in 0 .. 2 do
                let total = batchSequences.[s].Length
                for j in 0 .. (total - 1) / blockSize do
                    let block = tablesBatch.[s].[j]
                    let filled = min blockSize (total - j * blockSize)
                    for layer in 0 .. pool.Layers - 1 do
                        for h in 0 .. kvHeads - 1 do
                            let keyTile = block * blockFloats + ((layer * 2) * kvHeads + h) * blockSize * headDim
                            let at = block * summaryFloats + (layer * kvHeads + h) * 2 * headDim
                            for d in 0 .. headDim - 1 do
                                let column = Array.init filled (fun o -> data.[keyTile + o * headDim + d])
                                Assert.Equal(Array.min column, summaries.[at + d])
                                Assert.Equal(Array.max column, summaries.[at + headDim + d])
    finally
        for g in gpus do g |> Option.iter (fun b -> b.Dispose())
