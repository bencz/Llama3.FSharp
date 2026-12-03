module Llama3.Tests.RuntimeTests

open System
open System.Collections.Generic
open Xunit
open Llama3
open Llama3.Core
open Llama3.Runtime
open Llama3.Backend.Cpu

// ------------------------------------------------------------------------------------------------
// Sampler
// ------------------------------------------------------------------------------------------------

[<Fact>]
let ``argmax resolves ties to the lowest index like llama3.cu`` () =
    Assert.Equal(1, Sampler.Argmax(ReadOnlySpan [| 0.0f; 3.0f; 3.0f; -1.0f |]))

[<Fact>]
let ``top-k 1 and top-p near 0 degenerate to argmax`` () =
    let rng = Random 9
    let empty = List<int>() :> IReadOnlyList<int>
    for _ in 1 .. 50 do
        let logits = Array.init 1000 (fun _ -> float32 (rng.NextDouble() * 10.0))
        let best = Sampler.Argmax(ReadOnlySpan logits)
        let s1 = Sampler({ SamplingSettings.Greedy with Temperature = 1.0f; TopK = 1; Seed = Some 1 })
        let s2 = Sampler({ SamplingSettings.Greedy with Temperature = 1.0f; TopP = 1e-6f; Seed = Some 1 })
        Assert.Equal(best, s1.Sample(Array.copy logits, empty))
        Assert.Equal(best, s2.Sample(Array.copy logits, empty))

/// Tied logits, more of them than an insertion sort handles (the sort's stability must not
/// matter), at the top and at the top-k boundary: every truncating path keeps the lower ids first.
[<Fact>]
let ``ties keep the lower id on every truncating path`` () =
    let empty = List<int>() :> IReadOnlyList<int>
    // Ties at the top after a lower logit the pre-filter admits too (so the sort has equal keys to
    // move past a smaller one).
    let tied = Array.init 300 (fun i -> match i % 3 with 0 -> 4.9f | 1 -> 5.0f | _ -> 0.0f)
    for settings in
        [ { SamplingSettings.Greedy with Temperature = 1.0f; TopK = 1 }
          { SamplingSettings.Greedy with Temperature = 1.0f; TopK = 40; TopP = 1e-6f }
          { SamplingSettings.Greedy with Temperature = 1.0f; TopP = 1e-6f }
          { SamplingSettings.Greedy with Temperature = 1.0f; TopK = 250; TopP = 1e-6f } ] do
        for seed in 1 .. 20 do
            let s = Sampler({ settings with Seed = Some seed })
            Assert.Equal(1, s.Sample(Array.copy tied, empty))
    // The top-k boundary among ties when a better logit arrives last: TopK = 3 keeps ids 0 and 1 of
    // the tied 2s and the 3, so the draws only ever give those (a heap evicting its arbitrary
    // root would keep 1 and 2).
    let draws =
        let s = Sampler({ SamplingSettings.Greedy with Temperature = 1.0f; TopK = 3; Seed = Some 3 })
        [ for _ in 1 .. 400 -> s.Sample([| 2.0f; 2.0f; 2.0f; 3.0f |], empty) ] |> List.distinct |> List.sort
    Assert.Equal<int list>([ 0; 1; 3 ], draws)
    // -0 is +0: the tie goes to the lower id, as in the argmax.
    let zeros = Sampler({ SamplingSettings.Greedy with Temperature = 1.0f; TopK = 1 })
    Assert.Equal(0, zeros.Sample([| -0.0f; 0.0f |], empty))
    Assert.Equal(0, Sampler.Argmax(ReadOnlySpan [| -0.0f; 0.0f |]))
    // NaN logits are never drawn, on every path; a row of NaN gives its argmax.
    for settings in
        [ { SamplingSettings.Greedy with Temperature = 1.0f }
          { SamplingSettings.Greedy with Temperature = 1.0f; TopK = 2 }
          { SamplingSettings.Greedy with Temperature = 1.0f; TopP = 0.9f }
          { SamplingSettings.Greedy with Temperature = 1.0f; MinP = 0.01f } ] do
        let s = Sampler({ settings with Seed = Some 5 })
        for _ in 1 .. 200 do
            let t = s.Sample([| Single.NaN; 1.0f; Single.NaN; 1.5f; 0.5f; Single.NaN |], empty)
            Assert.True(t = 1 || t = 3 || t = 4, $"%A{settings}: drew %d{t}")
        Assert.Equal(0, s.Sample(Array.create 4 Single.NaN, empty))
    // Infinite logits are equally likely and the rest never drawn.
    let s = Sampler({ SamplingSettings.Greedy with Temperature = 1.0f; TopK = 3; Seed = Some 6 })
    let infinite = [ for _ in 1 .. 400 -> s.Sample([| 1.0f; infinityf; 2.0f; infinityf |], empty) ] |> List.countBy id |> Map.ofList
    Assert.Equal<int list>([ 1; 3 ], Map.keys infinite |> List.ofSeq)
    Assert.True(infinite.[1] > 120 && infinite.[3] > 120, $"%A{infinite}")
    // A top-p of 0 on a flat row keeps the most likely token instead of nothing.
    let flat = Sampler({ SamplingSettings.Greedy with Temperature = 1.0f; TopP = 0.0f; Seed = Some 7 })
    Assert.Equal(2, flat.Sample(Array.init 1000 (fun i -> if i = 2 then 1.001f else 1.0f), empty))
    // NaN ranks below every number in the argmax, and an empty row is refused.
    Assert.Equal(2, Sampler.Argmax(ReadOnlySpan [| Single.NaN; 1.0f; 2.0f |]))
    Assert.Equal(0, Sampler.Argmax(ReadOnlySpan [| Single.NaN; Single.NaN |]))
    Assert.Throws<ArgumentException>(fun () -> Sampler.Argmax(ReadOnlySpan<float32>.Empty) |> ignore) |> ignore

[<Fact>]
let ``seeded sampling is reproducible`` () =
    let logits = Array.init 500 (fun i -> float32 (i % 17))
    let run () =
        let s = Sampler({ SamplingSettings.Default with Seed = Some 42 })
        [ for _ in 1 .. 20 -> s.Sample(Array.copy logits, List<int>()) ]
    Assert.Equal<int list>(run (), run ())

[<Fact>]
let ``repetition penalty demotes recent tokens`` () =
    let logits = [| 2.0f; 1.9f; 0.0f |]
    let s = Sampler({ SamplingSettings.Greedy with RepetitionPenalty = 1.5f })
    Assert.Equal(1, s.Sample(Array.copy logits, List<int>([ 0 ])))

[<Fact>]
let ``top-p without top-k keeps the nucleus of the whole distribution`` () =
    let empty = List<int>() :> IReadOnlyList<int>
    // A 0.50, B 0.30, C 0.12, D 0.04 and twenty tokens of 0.002 (each below the pre-filter's
    // cutoff 0.05 / 23): the nucleus of 0.95 is A to D (0.92 < 0.95 <= 0.96), measured against
    // the whole distribution, not against what the pre-filter kept (0.96).
    let probabilities = Array.append [| 0.5; 0.3; 0.12; 0.04 |] (Array.create 20 0.002)
    let logits () = probabilities |> Array.map (log >> float32)
    let s = Sampler({ SamplingSettings.Greedy with Temperature = 1.0f; TopP = 0.95f; Seed = Some 11 })
    let draws = [| for _ in 1 .. 20000 -> s.Sample(logits (), empty) |] |> Array.countBy id |> Map.ofArray
    Assert.Equal<int list>([ 0; 1; 2; 3 ], Map.keys draws |> List.ofSeq)
    // D is drawn with probability 0.04 / 0.96 (833 expected).
    Assert.True(draws.[3] > 600 && draws.[3] < 1100, $"%A{draws}")

[<Fact>]
let ``invalid sampling settings are refused and a tiny temperature is the argmax`` () =
    let empty = List<int>() :> IReadOnlyList<int>
    let g = SamplingSettings.Greedy
    for settings, field in
        [ { g with Temperature = Single.NaN }, "Temperature"
          { g with Temperature = -0.5f }, "Temperature"
          { g with Temperature = infinityf }, "Temperature"
          { g with TopK = -1 }, "TopK"
          { g with TopP = 1.5f }, "TopP"
          { g with TopP = Single.NaN }, "TopP"
          { g with MinP = -0.1f }, "MinP"
          { g with MinP = 2.0f }, "MinP"
          { g with RepetitionPenalty = 0.0f }, "RepetitionPenalty"
          { g with RepetitionPenalty = -1.0f }, "RepetitionPenalty"
          { g with RepetitionPenalty = Single.NaN }, "RepetitionPenalty"
          { g with RepetitionWindow = -1 }, "RepetitionWindow" ] do
        let e = Assert.Throws<ArgumentOutOfRangeException>(fun () -> Sampler settings |> ignore)
        Assert.Equal(field, e.ParamName)
        Assert.Equal<string list>([ field ], settings.Problems |> List.map fst)
    for valid in [ g; SamplingSettings.Default; { g with TopP = 0.0f; MinP = 1.0f; TopK = 0 } ] do
        Assert.Empty valid.Problems
    // 1 / T is infinite: the most likely token, never the last one by default.
    for settings in
        [ { g with Temperature = 1e-40f }
          { g with Temperature = 1e-40f; TopP = 0.9f }
          { g with Temperature = 1e-40f; TopK = 2 } ] do
        let s = Sampler({ settings with Seed = Some 3 })
        for _ in 1 .. 50 do
            Assert.Equal(1, s.Sample([| 1.0f; 3.0f; 2.0f; 0.5f |], empty))

[<Fact>]
let ``the repetition penalty follows a growing history like a fresh count of its window`` () =
    let rng = Random 17
    let vocab = 64
    /// Penalized logits as a count of the whole window would give them.
    let naive (logits: float32[]) (history: List<int>) (window: int) (penalty: float32) =
        let start = if window >= history.Count then 0 else history.Count - window
        for t in Seq.distinct (Seq.skip start history) do
            let l = logits.[t]
            logits.[t] <- if l > 0.0f then l / penalty else l * penalty
        logits
    for window in [ 1; 3; 17; 64; Int32.MaxValue ] do
        let settings = { SamplingSettings.Greedy with RepetitionPenalty = 1.3f; RepetitionWindow = window }
        let s = Sampler settings
        let mutable history = List<int>()
        for step in 1 .. 400 do
            // Mostly one token at a time, sometimes several (a prompt, an injection), and now and
            // then another history altogether (counted again).
            if step % 97 = 0 then history <- List<int>(Seq.init (rng.Next 50) (fun _ -> rng.Next vocab))
            // The same list cut short (a truncated sequence) and grown again, past its old length
            // with a different last token.
            if step % 61 = 0 && history.Count > 10 then
                let cut = history.[history.Count - 1]
                history.RemoveRange(history.Count - 7, 7)
                for _ in 1 .. 7 do history.Add((cut + 1 + rng.Next(vocab - 1)) % vocab)
            // Cut short and drawn from before it grows (a sequence truncated, then sampled).
            if step % 43 = 0 && history.Count > 10 then history.RemoveRange(history.Count - 5, 5)
            else
                for _ in 1 .. (if rng.Next 10 = 0 then rng.Next(1, 40) else 1) do history.Add(rng.Next vocab)
            let logits = Array.init vocab (fun _ -> float32 (rng.NextDouble() * 4.0 - 2.0))
            let expected = naive (Array.copy logits) history window settings.RepetitionPenalty
            // Greedy draws the argmax of the penalized logits, which Sample leaves in place.
            let actual = Array.copy logits
            Assert.Equal(Sampler.Argmax(ReadOnlySpan expected), s.Sample(actual, history))
            Assert.True((expected = actual), $"window %d{window}, step %d{step}")

// ------------------------------------------------------------------------------------------------
// Scheduler
// ------------------------------------------------------------------------------------------------

let private mib (n: int) = int64 n <<< 20

let private estimate =
    { AttentionWeights = Array.create 10 (mib 30)
      FfnWeights = Array.create 10 (mib 70)
      IsMoe = false
      KvPerLayer = mib 10
      KvPerToken = 10240L
      Output = mib 200
      Workspace = mib 10
      Embedding = mib 200 }

let private fakeGpu (index: int) =
    { Kind = Cuda; Index = index; Name = $"Fake GPU %d{index}"; TotalMemory = mib 8192; Architecture = "SM_00" }

/// Free memory such that the budget (free - reserve) is exactly <paramref name="budget"/>.
let private free (budget: int64) = budget + MemoryManager.gpuReserveBytes (mib 8192) None

let private staging (layers: int[]) = if layers.Length = 0 then 0L else mib 200

let private planWith options est (budgetsMiB: int list) =
    let gpus = budgetsMiB |> List.mapi (fun i b -> fakeGpu i, free (mib b))
    match Scheduler.plan options est 1024 gpus staging with
    | Ok p -> p
    | Error e -> failwith e

let private plan options gpuFree =
    match Scheduler.plan options estimate 1024 [ fakeGpu 0, gpuFree ] staging with
    | Ok p -> p
    | Error e -> failwith e

/// The KV pool: one context in whole blocks with keys and values in host memory; on GPUs, one
/// context plus the whole blocks the fewest-room GPU's budget still takes for its layers; the
/// given size in whole blocks, never less than a context; and the step limits of a plan.
[<Fact>]
let ``the KV pool takes what the GPUs that hold keys and values leave`` () =
    let bs = ModelOptions.Default.KvBlockSize
    // CPU-held keys and values: one context.
    let cpu = plan { ModelOptions.Default with ExecutionMode = CpuOnly } (free (mib 100000))
    Assert.Equal(1024, cpu.PoolTokens)
    // A small GPU holding the tail layers: the CPU holds the others' keys and values.
    Assert.Equal(1024, (plan ModelOptions.Default (free (mib 760))).PoolTokens)
    /// What the blocks a GPU takes beyond one context cost it (whole blocks; the rounding of the
    /// pool's allocation is in the estimate's workspace).
    let growth (p: ExecutionPlan) (g: int) (tokens: int) =
        let layers = p.Layers |> Array.filter (fun l -> l.KvCache = OnGpu g) |> Array.length |> int64
        if layers = 0L then 0L else layers * int64 (tokens - 1024) * estimate.KvPerToken
    /// The pool fits every GPU's budget, and one block more would not fit one of them.
    let fitsExactly (p: ExecutionPlan) =
        let gpus = [ 0 .. p.GpuBudgets.Length - 1 ]
        Assert.True(p.PoolTokens > 1024)
        for g in gpus do Assert.True(p.GpuBytes.[g] + growth p g p.PoolTokens <= p.GpuBudgets.[g], $"GPU%d{g}")
        Assert.Contains(gpus, fun g -> p.GpuBytes.[g] + growth p g (p.PoolTokens + bs) > p.GpuBudgets.[g])
    // Everything on one GPU: what its budget leaves, in whole blocks, for its ten layers.
    fitsExactly (plan ModelOptions.Default (free (mib 4000)))
    // Two GPUs: the fewest blocks over them (each holds the keys and values of its layers).
    let two = planWith ModelOptions.Default estimate [ 4000; 900 ]
    Assert.True(two.Layers |> Array.exists (fun l -> l.KvCache = OnGpu 0) && two.Layers |> Array.exists (fun l -> l.KvCache = OnGpu 1))
    fitsExactly two
    // A GPU with no room beyond the plan: one context.
    Assert.Equal(1024, (plan ModelOptions.Default (free (mib 760))).PoolTokens)
    // Given: in whole blocks, at least a context.
    let given = plan { ModelOptions.Default with KvPoolTokens = Some 5000 } (free (mib 4000))
    Assert.Equal(5008, given.PoolTokens)
    Assert.Throws<ArgumentOutOfRangeException>(fun () -> plan { ModelOptions.Default with KvPoolTokens = Some 1000 } (free (mib 4000)) |> ignore) |> ignore
    // A step: StepTokens rows, StepSequences of them sampled, the tables of as many whole contexts.
    let limits = Scheduler.stepLimits ModelOptions.Default 1000
    Assert.Equal(512, limits.MaxRows)
    Assert.Equal(128, limits.MaxSamples)
    Assert.Equal(256 * 63, limits.MaxTableEntries)
    // Never more samples than rows.
    let narrow = Scheduler.stepLimits { ModelOptions.Default with StepTokens = 16; StepSequences = 64 } 1000
    Assert.Equal(16, narrow.MaxSamples)
    Assert.Equal(16 * 63, narrow.MaxTableEntries)

[<Fact>]
let ``CpuOnly never touches the GPU`` () =
    let p = plan { ModelOptions.Default with ExecutionMode = CpuOnly } (free (mib 100000))
    Assert.False p.UsesGpu

[<Fact>]
let ``hybrid places everything on a large GPU`` () =
    let p = plan ModelOptions.Default (free (mib 100000))
    Assert.All(p.Layers, fun l -> Assert.Equal((OnGpu 0), l.Attention); Assert.Equal((OnGpu 0), l.Ffn))
    Assert.Equal((OnGpu 0), p.Output)

[<Fact>]
let ``hybrid puts the tail layers and the classifier on a small GPU`` () =
    // workspace 10 + output 200 + 5 x (100 + 10) = 760 MiB
    let p = plan ModelOptions.Default (free (mib 760))
    let onGpu = p.Layers |> Array.filter (fun l -> l.Attention = OnGpu 0 && l.Ffn = OnGpu 0) |> Array.map (fun l -> l.Layer)
    Assert.Equal<int[]>([| 5; 6; 7; 8; 9 |], onGpu)
    Assert.Equal((OnGpu 0), p.Output)
    Assert.True(p.GpuBytes.[0] <= p.GpuBudgets.[0])

[<Fact>]
let ``GpuOnly streams the layers that do not fit`` () =
    // fixed = 10 + 200 + 10x10 = 310; staging 200; 3 resident layers = 300 -> 810 MiB
    let p = plan { ModelOptions.Default with ExecutionMode = GpuOnly } (free (mib 810))
    Assert.All(p.Layers, fun l -> Assert.Equal((OnGpu 0), l.Attention); Assert.Equal((OnGpu 0), l.Ffn))
    Assert.Equal(3, p.Layers |> Array.filter (fun l -> l.Weights = Resident) |> Array.length)
    Assert.Equal(mib 200, p.StagingBytes)

[<Fact>]
let ``MoE keeps all attention on the GPU and places experts of the tail layers`` () =
    // attention: workspace 10 + output 200 + 10 x (30 + 10 KV) = 610; + 3 expert blocks x 70 = 820 MiB
    let moe = { estimate with IsMoe = true }
    let p =
        match Scheduler.plan ModelOptions.Default moe 1024 [ fakeGpu 0, free (mib 820) ] staging with
        | Ok p -> p
        | Error e -> failwith e
    Assert.All(p.Layers, fun l -> Assert.Equal((OnGpu 0), l.Attention); Assert.Equal((OnGpu 0), l.KvCache); Assert.Equal(Resident, l.Weights))
    let gpuExperts = p.Layers |> Array.filter (fun l -> l.Ffn = OnGpu 0) |> Array.map (fun l -> l.Layer)
    Assert.Equal<int[]>([| 7; 8; 9 |], gpuExperts)
    Assert.Equal((OnGpu 0), p.Output)

[<Fact>]
let ``MoE never streams experts, even in GpuOnly`` () =
    let moe = { estimate with IsMoe = true }
    let p =
        match Scheduler.plan { ModelOptions.Default with ExecutionMode = GpuOnly } moe 1024 [ fakeGpu 0, free (mib 820) ] staging with
        | Ok p -> p
        | Error e -> failwith e
    Assert.All(p.Layers, fun l -> Assert.Equal(Resident, l.Weights))
    Assert.Contains(p.Layers, fun l -> l.Ffn = OnCpu)

[<Fact>]
let ``several GPUs take contiguous segments, the last one holding the tail and the classifier`` () =
    // Per GPU usable = budget - workspace 10. GPU1: 10 + output 200 + 3 layers x 110 = 540.
    // GPU0: 10 + 4 layers x 110 = 450. Remaining 3 layers on the CPU.
    let p = planWith ModelOptions.Default estimate [ 450; 540 ]
    let placement = p.Layers |> Array.map (fun l -> l.Attention)
    Assert.Equal<Placement[]>([| OnCpu; OnCpu; OnCpu; OnGpu 0; OnGpu 0; OnGpu 0; OnGpu 0; OnGpu 1; OnGpu 1; OnGpu 1 |], placement)
    Assert.Equal(OnGpu 1, p.Output)
    Assert.Equal<int list>([ 0; 1 ], p.UsedGpus)
    for g in 0 .. 1 do Assert.True(p.GpuBytes.[g] <= p.GpuBudgets.[g])

[<Fact>]
let ``GpuOnly spreads a model that fits across GPUs without streaming`` () =
    let p = planWith { ModelOptions.Default with ExecutionMode = GpuOnly } estimate [ 700; 700 ]
    Assert.All(p.Layers, fun l -> Assert.Equal(Resident, l.Weights); Assert.NotEqual(OnCpu, l.Attention))
    Assert.Equal(0L, p.StagingBytes)

[<Fact>]
let ``MoE spreads attention over GPUs and keeps experts next to their attention`` () =
    let moe = { estimate with IsMoe = true }
    // Attention units are 40 MiB (30 + 10 KV); expert blocks 70 MiB.
    // Usable 290/490 MiB, classifier 200 MiB on GPU1 -> 290/290: attention splits 5/5 (H1: no
    // idle GPU), leaving 90 MiB per GPU = one expert block each, next to its attention.
    let p = planWith ModelOptions.Default moe [ 300; 500 ]
    Assert.All(p.Layers, fun l -> Assert.NotEqual(OnCpu, l.Attention); Assert.Equal(l.Attention, l.KvCache))
    Assert.Equal<Placement[]>(Array.init 10 (fun i -> OnGpu(i / 5)), p.Layers |> Array.map (fun l -> l.Attention))
    Assert.All(p.Layers |> Array.filter (fun l -> l.Ffn <> OnCpu), fun l -> Assert.Equal(l.Attention, l.Ffn))
    Assert.Equal<int list>([ 4; 9 ], p.Layers |> Array.filter (fun l -> l.Ffn <> OnCpu) |> Array.map (fun l -> l.Layer) |> List.ofArray)
    Assert.Equal(OnGpu 1, p.Output)
    for g in 0 .. 1 do Assert.True(p.GpuBytes.[g] <= p.GpuBudgets.[g], $"GPU%d{g} over budget")

[<Fact>]
let ``MoE experts that do not fit next to their attention use another GPU before the CPU`` () =
    let moe = { estimate with IsMoe = true; FfnWeights = Array.init 10 (fun i -> if i = 9 then mib 150 else mib 70) }
    // 290/290 after the classifier; attention 200/200 -> 90/90 left. Layer 9 (150 MiB) fits nowhere;
    // layer 8 goes to GPU1 (own), layer 4 to GPU0 (own); no GPU has 70 MiB left after that.
    let p = planWith ModelOptions.Default moe [ 300; 500 ]
    Assert.Equal(OnCpu, p.Layers.[9].Ffn)
    Assert.Equal(OnGpu 1, p.Layers.[8].Ffn)
    Assert.Equal(OnGpu 0, p.Layers.[4].Ffn)
    for g in 0 .. 1 do Assert.True(p.GpuBytes.[g] <= p.GpuBudgets.[g], $"GPU%d{g} over budget")

[<Fact>]
let ``MoE expert crosses to the other GPU when its own is full`` () =
    // Unequal budgets: GPU0 usable 190 (attention 5x40 does not fit -> proportional cut moves on).
    let moe = { estimate with IsMoe = true }
    let p = planWith ModelOptions.Default moe [ 400; 800 ]
    let onGpu = p.Layers |> Array.filter (fun l -> l.Ffn <> OnCpu)
    Assert.NotEmpty onGpu
    Assert.Contains(OnGpu 0, p.Layers |> Array.map (fun l -> l.Attention))
    Assert.Contains(OnGpu 1, p.Layers |> Array.map (fun l -> l.Attention))
    for g in 0 .. 1 do Assert.True(p.GpuBytes.[g] <= p.GpuBudgets.[g], $"GPU%d{g} over budget")

[<Fact>]
let ``forced zero GPU layers keeps every layer on the CPU`` () =
    let p = planWith { ModelOptions.Default with GpuLayers = Some 0 } estimate [ 4000 ]
    Assert.All(p.Layers, fun l -> Assert.Equal(OnCpu, l.Attention); Assert.Equal(OnCpu, l.Ffn))

[<Fact>]
let ``forced GPU layers beyond the budget are streamed with StreamWeights`` () =
    // 300 MiB usable - 200 classifier = 100: one 110 MiB layer does not fit; force 3.
    let p = planWith { ModelOptions.Default with GpuLayers = Some 3; Offload = StreamWeights } estimate [ 310 ]
    let gpuLayers = p.Layers |> Array.filter (fun l -> l.Attention <> OnCpu)
    Assert.Equal(3, gpuLayers.Length)
    Assert.All(gpuLayers, fun l -> Assert.Equal(Streamed, l.Weights))
    Assert.Equal(mib 200, p.StagingBytes)

[<Fact>]
let ``forced GPU layers beyond the budget are charged and reported`` () =
    let p = planWith { ModelOptions.Default with GpuLayers = Some 3 } estimate [ 310 ]
    Assert.Equal(3, p.Layers |> Array.filter (fun l -> l.Attention <> OnCpu) |> Array.length)
    Assert.True(p.GpuBytes.[0] > p.GpuBudgets.[0], "over-commit must be visible in GpuBytes")
    Assert.Contains(p.Notes, fun n -> n.Contains "exceeds")

[<Fact>]
let ``proportional partition gives every GPU a share`` () =
    let items = Array.create 12 10L
    let remaining = [| 100L; 200L; 100L |]
    let a = Scheduler.fillProportional items remaining
    Assert.Equal<int[]>([| 0; 0; 0; 1; 1; 1; 1; 1; 1; 2; 2; 2 |], a)
    Assert.Equal<int64[]>([| 70L; 140L; 70L |], remaining)

// ------------------------------------------------------------------------------------------------
// MoE routing
// ------------------------------------------------------------------------------------------------

[<Fact>]
let ``routing selects the top-k experts with renormalised softmax weights`` () =
    let logits = [| 0.5f; 2.0f; -1.0f; 3.0f; 2.0f; 0.0f |]
    let experts = Array.zeroCreate<int> 3
    let weights = Array.zeroCreate<float32> 3
    MoeRouting.select (ReadOnlySpan logits) true (Span experts) (Span weights)
    // 3.0 first, then the 2.0 tie resolved to the lower index (1 before 4).
    Assert.Equal<int[]>([| 3; 1; 4 |], experts)
    let e = logits |> Array.map (fun l -> exp (float l))
    let picked = [| e.[3]; e.[1]; e.[4] |]
    for i in 0 .. 2 do
        Assert.Equal(picked.[i] / Array.sum picked, float weights.[i], 6)

[<Fact>]
let ``routing without renormalisation keeps the full-softmax probabilities`` () =
    let rng = Random 4
    let logits = Array.init 128 (fun _ -> float32 (rng.NextDouble() * 6.0 - 3.0))
    let experts = Array.zeroCreate<int> 8
    let weights = Array.zeroCreate<float32> 8
    MoeRouting.select (ReadOnlySpan logits) false (Span experts) (Span weights)
    let z = logits |> Array.sumBy (fun l -> exp (float l))
    let expected = logits |> Array.mapi (fun i l -> i, exp (float l) / z) |> Array.sortBy (fun (i, p) -> -p, i) |> Array.take 8
    Assert.Equal<int[]>(expected |> Array.map fst, experts)
    for i in 0 .. 7 do Assert.Equal(snd expected.[i], float weights.[i], 6)

[<Fact>]
let ``host KV placement keeps caches in RAM`` () =
    let p = plan { ModelOptions.Default with KvCache = HostMemory } (free (mib 100000))
    Assert.All(p.Layers, fun l -> Assert.Equal(OnCpu, l.KvCache))

[<Fact>]
let ``missing GPU without fallback is an error`` () =
    let options = { ModelOptions.Default with ExecutionMode = GpuOnly; UseCpuFallback = false }
    match Scheduler.plan options estimate 1024 [] staging with
    | Error _ -> ()
    | Ok p -> failwith $"expected an error, got %A{p}"

// ------------------------------------------------------------------------------------------------
// Steady state
// ------------------------------------------------------------------------------------------------

let allocationCases () =
    let data = TheoryData<bool, bool>()
    for quantized in [ false; true ] do
        for moe in [ false; true ] do
            data.Add(quantized, moe)
    data

/// One thread runs every chunk of the worker pool on the calling thread, so the per-thread
/// allocation counter sees all the work of a forward pass and of sampling. The warm-up goes past
/// the repetition window and past the position where attention first takes the pool path; then
/// every window of 64 steps must allocate exactly nothing (growth that only reallocates when a
/// capacity doubles would show in some window).
[<Theory; MemberData(nameof allocationCases)>]
let ``forward passes and sampling allocate nothing in steady state`` (quantized: bool, moe: bool) =
    let model = ReferenceModel.synthetic 57 GgmlType.Q8_0 moe
    let n = model.Config.NumLayers
    let plan =
        { Mode = CpuOnly
          Gpus = []
          Capacity = 512
          PoolTokens = 512
          Layers = Array.init n (fun i -> { Layer = i; Attention = OnCpu; Ffn = OnCpu; Weights = Resident; KvCache = OnCpu })
          Output = OnCpu
          GpuBudgets = Array.empty
          GpuBytes = Array.empty
          StagingBytes = 0L
          Notes = [] }
    use cpu = new CpuBackend({ CpuOptions.Default with Threads = 1; QuantizedActivations = quantized })
    use engine = ExecutionEngine.Create(model, plan, cpu, Array.empty)
    let sampler = Sampler({ SamplingSettings.Default with Seed = Some 7; RepetitionPenalty = 1.1f })
    let history = ResizeArray<int>(plan.Capacity)
    let token = ref 1
    let step (position: int) =
        // Every fourth position is fed like a prompt token (no logits).
        if position % 4 = 3 then engine.Forward(token.Value, position, false) |> ignore
        else
            let logits = (engine.Forward(token.Value, position, true)).Value
            token.Value <- sampler.Sample(logits, history)
        history.Add token.Value
    for position in 0 .. 191 do step position
    let windows =
        [| for window in 0 .. 4 ->
               let before = GC.GetAllocatedBytesForCurrentThread()
               for position in 192 + 64 * window .. 255 + 64 * window do step position
               GC.GetAllocatedBytesForCurrentThread() - before |]
    Assert.True(Array.forall ((=) 0L) windows, $"bytes allocated per window of 64 steps: %A{windows}")

/// A step that could touch another sequence's KV is rejected before anything runs: a slot that is
/// not the one the row's table gives for its position, a length other than position + 1, a table
/// too short for the position, two rows writing one slot, a block outside the pool.
[<Fact>]
let ``steps that could touch another sequence's KV are rejected`` () =
    let model = ReferenceModel.synthetic 57 GgmlType.Q8_0 false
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
    use cpu = new CpuBackend({ CpuOptions.Default with Threads = 1; QuantizedActivations = false })
    let limits = { MaxRows = 4; MaxTableEntries = 8; MaxSamples = 2 }
    use engine = ExecutionEngine.Create(model, plan, cpu, Array.empty, { Blocks = 8; BlockSize = 4; KeySummaries = false }, limits)
    let batch = StepBatch(limits)
    /// Two rows of one sequence at positions 4 and 5 over the table [3; 6].
    let valid () =
        batch.Tables.[0] <- 3
        batch.Tables.[1] <- 6
        batch.TableLength <- 2
        for r, position in [ 0, 4; 1, 5 ] do
            batch.Tokens.[r] <- 7
            batch.Positions.[r] <- position
            batch.Slots.[r] <- 6 * 4 + (position - 4)
            batch.TableOffsets.[r] <- 0
            batch.Lengths.[r] <- position + 1
        batch.Rows <- 2
        batch.SampleRows.[0] <- 1
        batch.SampleCount <- 1
    valid ()
    Assert.Equal(1, engine.Step batch)
    let rejected (corrupt: unit -> unit) =
        valid ()
        corrupt ()
        Assert.Throws<ArgumentOutOfRangeException>(fun () -> engine.Step batch |> ignore) |> ignore
    rejected (fun () -> batch.Slots.[1] <- 3 * 4 + 1)
    rejected (fun () -> batch.Lengths.[0] <- 3)
    rejected (fun () -> batch.TableLength <- 1)
    rejected (fun () ->
        batch.Positions.[1] <- 4
        batch.Lengths.[1] <- 5
        batch.Slots.[1] <- 24)
    rejected (fun () -> batch.Tables.[1] <- 8)
    rejected (fun () -> batch.SampleRows.[0] <- 2)
    rejected (fun () -> batch.Rows <- 5)

/// Packed allocations: tensors at multiples of the alignment in order, the total covering the last;
/// nothing packs to nothing.
[<Fact>]
let ``weight packing aligns every tensor and covers the last`` () =
    let struct (none, empty) = WeightPacking.layout [||]
    Assert.Empty none
    Assert.Equal(0L, empty)
    let struct (single, one) = WeightPacking.layout [| 1L |]
    Assert.Equal<int64[]>([| 0L |], single)
    Assert.Equal(WeightPacking.Alignment, one)
    let struct (offsets, total) = WeightPacking.layout [| 256L; 1L; 300L; 0L; 257L |]
    Assert.Equal<int64[]>([| 0L; 256L; 512L; 1024L; 1024L |], offsets)
    Assert.Equal(1536L, total)
    Assert.Equal<int64[]>([| 24L; 4L; 8L |], WeightPacking.groupSizes [| struct (2, 3); struct (1, 1) |] [| 2 |])

/// The estimate under a device's accounting: every part, the workspace and the output padded to
/// the granularity (the packed part never less than its tensors, and less than one granularity
/// more than them aligned); the int8 rows and the tables only when the device has them, each one
/// padded allocation; the keys and values unpadded per layer; a granularity that is not positive
/// refused.
[<Fact>]
let ``the memory estimate pads each allocation to the device's granularity`` () =
    let model = ReferenceModel.synthetic 9 GgmlType.Q8_0 false
    let limits = { MaxRows = 64; MaxTableEntries = 256; MaxSamples = 8 }
    let g = 2L <<< 20
    let device = { TensorBytes = Llama3.Backend.Cuda.GpuLayout.deviceBytes; Granularity = g; TableBytes = (fun _ -> 0L); Int8Rows = false }
    let e = MemoryManager.estimate device model 1024 16 limits
    for layer in 0 .. e.LayerCount - 1 do
        for bytes, tensors in [ e.AttentionWeights.[layer], model.Layers.[layer].Attention.Tensors; e.FfnWeights.[layer], model.Layers.[layer].Ffn.Tensors ] do
            let aligned = tensors |> List.sumBy (fun t -> (Llama3.Backend.Cuda.GpuLayout.deviceBytes t + 255L) / 256L * 256L)
            Assert.Equal(0L, bytes % g)
            Assert.True(bytes >= aligned && bytes < aligned + g, $"layer %d{layer}: %d{bytes} for %d{aligned}")
    Assert.Equal(0L, e.Workspace % g)
    Assert.Equal(0L, e.Output % g)
    Assert.Equal(2L * 1024L * int64 model.Config.KvDim * 4L, e.KvPerLayer)
    // Each extra a padded allocation of its own.
    let withInt8 = MemoryManager.estimate { device with Int8Rows = true } model 1024 16 limits
    Assert.True(withInt8.Workspace - e.Workspace >= g && (withInt8.Workspace - e.Workspace) % g = 0L)
    let withTables = MemoryManager.estimate { device with TableBytes = (fun _ -> 4L) } model 1024 16 limits
    Assert.Equal(g, withTables.Workspace - e.Workspace)
    // A finer granularity never counts more.
    let fine = MemoryManager.estimate { device with Granularity = 4096L } model 1024 16 limits
    Assert.True(fine.Workspace <= e.Workspace && fine.TotalWeights <= e.TotalWeights)
    Assert.Throws<ArgumentException>(fun () -> MemoryManager.estimate { device with Granularity = 0L } model 1024 16 limits |> ignore) |> ignore
