namespace Llama3

open System
open Llama3.Core
open Llama3.Backend.Cpu
open Llama3.Simd

/// How an encoder runs.
type EncoderOptions =
    { /// CPU threads (0: the physical cores).
      CpuThreads: int
      /// int8 activations against quantized weights (false: float dot products, the exact path).
      QuantizedActivations: bool
      /// With int8 activations, the elements kept in float (OutlierPolicy).
      Outliers: OutlierPolicy
      /// Kernel implementation (None: measured per format on this machine, Autotune).
      CpuIsa: CpuIsa option
      /// The most tokens an embedding takes (None: the model's position table).
      ContextLength: int option }

    static member Default = { CpuThreads = 0; QuantizedActivations = true; Outliers = OutlierPolicy.Default; CpuIsa = None; ContextLength = None }

/// A bidirectional encoder (BERT, XLM-RoBERTa: bge-m3) that embeds texts on the CPU, where the
/// brain's other models run while the GPU serves the cortex. A text's tokens (CLS and SEP around
/// them when the model adds them) get their token, position and first token-type embeddings, a
/// LayerNorm, then each layer: attention over every token (no mask, every token sees every other),
/// LayerNorm(attention + input), GELU feed-forward, LayerNorm(feed-forward + its input); the
/// result is pooled as the model says (CLS: the first token) and scaled to unit length. The
/// projections use the CPU backend's kernels for the weights' formats; working buffers grow to the
/// longest text and are reused. Calls are serialized.
[<Sealed>]
type EncoderEmbedder private (loaded: LoadedEncoder, backend: CpuBackend, capacity: int) =
    let model = loaded.Model
    let config = model.Config
    let compute = backend :> IComputeBackend
    /// Serializes embeddings; a caller that waits lends its CPU priority to the one embedding.
    let gate = PriorityLock()
    let weight (t: HostTensor) = compute.LoadWeight t
    let layers =
        model.Layers
        |> Array.map (fun l ->
            struct (weight l.Wq, weight l.Bq, weight l.Wk, weight l.Bk, weight l.Wv, weight l.Bv, weight l.Wo, weight l.Bo,
                    struct (weight l.AttentionNorm.Weight, weight l.AttentionNorm.Bias),
                    weight l.Up, weight l.BUp, weight l.Down, weight l.BDown,
                    struct (weight l.OutputNorm.Weight, weight l.OutputNorm.Bias)))
    let embeddingNorm = struct (weight model.EmbeddingNorm.Weight, weight model.EmbeddingNorm.Bias)
    let typeRow =
        match model.TypeEmbedding with
        | Some t ->
            let row = Array.zeroCreate<float32> config.Dim
            Dequantize.row t 0 (Span row)
            ValueSome row
        | None -> ValueNone
    let positionRow = Array.zeroCreate<float32> config.Dim
    let mutable rowsHeld = 0
    let mutable buffers = Array.empty<IBuffer>
    let mutable host = Array.empty<float32>
    let mutable disposed = false

    /// Working buffers for <paramref name="n"/> rows: x, q, k, v, attention, scratch, hidden.
    let ensure (n: int) =
        if n > rowsHeld then
            for b in buffers do b.Dispose()
            let rows = min capacity (max n (2 * rowsHeld))
            buffers <-
                [| for _ in 1 .. 6 -> compute.Allocate(rows, config.Dim)
                   yield compute.Allocate(rows, config.HiddenDim) |]
            host <- Array.zeroCreate (rows * config.Dim)
            rowsHeld <- rows

    member _.Name = loaded.Name
    member _.Config = config
    member _.Tokenizer = loaded.Tokenizer
    member _.SourceFiles = loaded.SourceFiles
    member _.SourceStamps = loaded.SourceStamps
    member _.TokenizerFingerprint = loaded.TokenizerFingerprint
    member _.EmbeddingCapacity = capacity

    /// The tokens a text is embedded from: CLS and SEP around the encoded text when the model adds
    /// them.
    member _.EmbeddingTokens(text: string) : int[] =
        let tokenizer = loaded.Tokenizer
        [| match loaded.AddBos, tokenizer.BosId with
           | true, Some bos -> yield bos
           | _ -> ()
           yield! tokenizer.Encode text
           match loaded.AddEos, tokenizer.EosId with
           | true, Some eos -> yield eos
           | _ -> () |]

    /// The embedding of <paramref name="tokens"/> (at most EmbeddingCapacity of them).
    member _.EmbedTokens(tokens: int[]) : float32[] =
        gate.Run(fun () ->
            if disposed then raise (ObjectDisposedException "EncoderEmbedder")
            let n = tokens.Length
            if n = 0 then raise (ArgumentException("Nothing to embed", nameof tokens))
            if n > capacity then raise (ContextOverflowException $"%d{n} tokens do not fit in %d{capacity} positions")
            for t in tokens do
                if uint t >= uint config.VocabSize then raise (ArgumentOutOfRangeException(nameof tokens, t, "A token outside the vocabulary"))
            ensure n
            let x, q, k, v, att, scratch, hidden = buffers.[0], buffers.[1], buffers.[2], buffers.[3], buffers.[4], buffers.[5], buffers.[6]
            let dim = config.Dim
            // (Token + token type) + position, in the order of the BERT definition and llama.cpp,
            // then the embedding LayerNorm.
            for t in 0 .. n - 1 do
                let target = Span(host, t * dim, dim)
                Dequantize.row model.TokenEmbedding tokens.[t] target
                match typeRow with
                | ValueSome tr -> for i in 0 .. dim - 1 do target.[i] <- target.[i] + tr.[i]
                | ValueNone -> ()
                Dequantize.row model.PositionEmbedding t (Span positionRow)
                for i in 0 .. dim - 1 do target.[i] <- target.[i] + positionRow.[i]
            compute.Upload(host, scratch, n)
            let struct (nw, nb) = embeddingNorm
            backend.LayerNorm(x, scratch, n, nw, nb, config.NormEps)
            for struct (wq, bq, wk, bk, wv, bv, wo, bo, struct (aw, ab), up, bup, down, bdown, struct (ow, ob)) in layers do
                compute.MatMul(q, x, n, wq)
                compute.AddBias(q, n, bq)
                compute.MatMul(k, x, n, wk)
                compute.AddBias(k, n, bk)
                compute.MatMul(v, x, n, wv)
                compute.AddBias(v, n, bv)
                backend.DenseAttention(att, q, k, v, n, config.NumHeads, config.HeadDim)
                compute.MatMul(scratch, att, n, wo)
                compute.AddBias(scratch, n, bo)
                compute.Add(scratch, x, n)
                backend.LayerNorm(x, scratch, n, aw, ab, config.NormEps)
                compute.MatMul(hidden, x, n, up)
                compute.AddBias(hidden, n, bup)
                backend.Gelu(hidden, n)
                compute.MatMul(scratch, hidden, n, down)
                compute.AddBias(scratch, n, bdown)
                compute.Add(scratch, x, n)
                backend.LayerNorm(x, scratch, n, ow, ob, config.NormEps)
            compute.Download(x, host, n)
            let pooled = Array.zeroCreate<float> dim
            match config.Pooling with
            | ClsPooling -> for i in 0 .. dim - 1 do pooled.[i] <- float host.[i]
            | LastPooling -> for i in 0 .. dim - 1 do pooled.[i] <- float host.[(n - 1) * dim + i]
            | _ ->
                for t in 0 .. n - 1 do
                    for i in 0 .. dim - 1 do pooled.[i] <- pooled.[i] + float host.[t * dim + i]
            let mutable norm = 0.0
            for i in 0 .. dim - 1 do norm <- norm + pooled.[i] * pooled.[i]
            let scale = if norm > 0.0 then 1.0 / sqrt norm else 0.0
            Array.init dim (fun i -> float32 (pooled.[i] * scale)))

    /// The embedding of <paramref name="text"/>: see the type. With <paramref name="truncate"/>, a
    /// text longer than the capacity keeps its first EmbeddingCapacity - 1 tokens and its last one
    /// (its SEP); without it, ContextOverflowException.
    member this.Embed(text: string, ?truncate: bool) : float32[] =
        let tokens = this.EmbeddingTokens text
        if tokens.Length = 0 then invalidArg (nameof text) "Nothing to embed"
        let tokens =
            if tokens.Length <= capacity then tokens
            elif defaultArg truncate false then
                if capacity < 2 then raise (ContextOverflowException $"A context of %d{capacity} tokens cannot hold a cut text")
                let keep = Array.sub tokens 0 capacity
                keep.[capacity - 1] <- tokens.[tokens.Length - 1]
                keep
            else raise (ContextOverflowException $"%d{tokens.Length} tokens do not fit in %d{capacity} positions")
        this.EmbedTokens tokens

    /// Loads the encoder in <paramref name="path"/> (EncoderLoader) onto a CPU backend of its own.
    static member Load(path: string, ?options: EncoderOptions) =
        let options = defaultArg options EncoderOptions.Default
        match options.ContextLength with
        | Some c when c < 1 -> invalidArg (nameof options) "An encoder needs a context of at least one token"
        | _ -> ()
        let loaded = EncoderLoader.load path
        let mutable backend = None
        try
            let cpu =
                new CpuBackend(
                    { Threads = options.CpuThreads
                      QuantizedActivations = options.QuantizedActivations
                      Outliers = options.Outliers
                      Isa = options.CpuIsa })
            backend <- Some cpu
            let capacity = min loaded.Model.Config.ContextLength (defaultArg options.ContextLength Int32.MaxValue)
            new EncoderEmbedder(loaded, cpu, capacity)
        with _ ->
            backend |> Option.iter (fun b -> (b :> IDisposable).Dispose())
            for r in loaded.Resources do r.Dispose()
            reraise ()

    /// The identity of the values it computes (EngineNumerics.key): its activation mode counts when
    /// a layer's weight takes int8 activations (CpuKernels.usesQuantizedActivations).
    member _.Numerics =
        let int8 =
            loaded.Model.Layers
            |> Array.exists (fun l ->
                [ l.Wq; l.Wk; l.Wv; l.Wo; l.Up; l.Down ] |> List.exists (fun t -> CpuKernels.usesQuantizedActivations t.Type))
        if int8 then EngineNumerics.key backend.Options.QuantizedActivations backend.Options.Outliers
        else EngineNumerics.key false OutlierPolicy.Off

    interface IEmbedder with
        member _.Name = loaded.Name
        member _.Pooling = config.Pooling
        member _.Dimensions = config.Dim
        member this.Numerics = this.Numerics
        member _.EmbeddingCapacity = capacity
        member this.EmbeddingTokens text = this.EmbeddingTokens text
        member this.Embed(text, truncate) = this.Embed(text, truncate)

    interface IDisposable with
        member _.Dispose() =
            gate.Run(fun () ->
                if not disposed then
                    disposed <- true
                    for b in buffers do b.Dispose()
                    (backend :> IDisposable).Dispose()
                    for r in loaded.Resources do r.Dispose())
