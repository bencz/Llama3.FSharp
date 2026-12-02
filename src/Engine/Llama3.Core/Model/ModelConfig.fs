namespace Llama3.Core

open System

/// Transformer families understood by the runtime. All but Inkling 2 share one decoder block; the
/// differences are captured by <see cref="ModelConfig"/> flags and optional tensors.
type Architecture =
    /// Karpathy llama2.c checkpoint (the format used by the original llama3.cu).
    | Llama2C
    /// GGUF <c>llama</c> with a byte-level BPE vocabulary: Llama 3.x, SmolLM... (SentencePiece-vocabulary
    /// GGUFs such as Llama 2 / TinyLlama are not supported yet).
    | Llama
    /// GGUF <c>qwen2</c>: Q/K/V projections carry biases.
    | Qwen2
    /// GGUF <c>qwen3</c>: per-head RMSNorm on Q and K, decoupled head_dim.
    | Qwen3
    /// GGUF <c>qwen3moe</c>: Qwen3 attention with a sparse mixture-of-experts FFN.
    | Qwen3Moe
    /// GGUF <c>inkling2</c> and <c>inkling2_loop</c>: Inkling 2, a decoder of its own (see
    /// <see cref="InklingConfig"/>).
    | Inkling2

/// How an embedding model turns the hidden states of a text into one vector (GGUF
/// <c>&lt;arch&gt;.pooling_type</c>).
type Pooling =
    /// Not an embedding model.
    | NoPooling
    /// The mean of every token's hidden state.
    | MeanPooling
    /// The first token's hidden state (encoders).
    | ClsPooling
    /// The last token's hidden state (decoders, after the EOS the tokenizer adds).
    | LastPooling
    /// A reranker's score head (not an embedding).
    | RankPooling

    /// The pooling a GGUF pooling_type value names (llama.cpp's numbering).
    static member OfGguf(value: int64) =
        match value with
        | 0L -> NoPooling
        | 1L -> MeanPooling
        | 2L -> ClsPooling
        | 3L -> LastPooling
        | 4L -> RankPooling
        | other -> raise (System.IO.InvalidDataException $"Unknown pooling_type %d{other}")

/// How rotary embeddings pair the dimensions of a head.
type RopeMode =
    /// Adjacent pairs (2i, 2i+1): GPT-J / Meta layout (ggml ROPE_TYPE_NORM).
    | Interleaved
    /// Split halves (i, i + d/2): GPT-NeoX / HF <c>rotate_half</c> layout.
    | NeoX

/// Sparse mixture-of-experts hyper-parameters.
type MoeConfig =
    { ExpertCount: int
      /// Experts evaluated per token (top-k).
      ExpertsPerToken: int
      /// Hidden size of one expert's SwiGLU.
      ExpertHiddenDim: int
      /// Renormalise the top-k routing weights to sum to 1 (Qwen3 <c>norm_topk_prob</c>).
      NormalizeTopK: bool }

/// The loop of <c>inkling2_loop</c>: the core layers [Start, End) run <c>Passes</c> times; each
/// pass after the first starts again from the stream before the core, steered by messages mixed
/// from the previous pass (gates of rank <c>GateRank</c>). Every pass of a core layer is a layer
/// visit of its own, with its own keys, values and convolution history.
type InklingLoop =
    { Start: int
      End: int
      Passes: int
      GateRank: int
      /// Trained for a varying number of passes: a single pass is then allowed (else at least two).
      Varying: bool }

/// Inkling 2 hyper-parameters beyond the ones every decoder has: no RoPE (a learned bias by the
/// distance between query and key, positions scaled logarithmically on full-attention layers),
/// sliding-window layers, causal short convolutions, attention over the depth of earlier blocks,
/// and a sigmoid-routed mixture of experts with the SiTU activation.
type InklingConfig =
    { /// Per physical layer: attends through a sliding window (else to every earlier token).
      SlidingWindow: bool[]
      /// Tokens a sliding-window layer sees (the query's own included).
      Window: int
      /// Width of a head's relative query (the bias table's columns).
      RelativeLength: int
      /// Distances with a learned bias on full-attention layers (a sliding-window layer's extent
      /// is its window); farther keys get none.
      RelativeExtent: int
      /// L2 bound of each query and key head.
      QkClip: float32
      /// L2 bound of each relative query head.
      RelativeClip: float32
      /// Full-attention layers scale q and the relative query by 1 + alpha * ln(max(1, (p + 1) / floor)).
      LogScaleFloor: int
      LogScaleAlpha: float32
      /// Taps of the short convolutions (the current token's included).
      ConvLength: int
      /// Layers per residual block: the stream restarts at each block's first layer.
      ResidualBlock: int
      /// Final logits are capped as cap * tanh(x / cap) (0: not capped).
      LogitSoftcap: float32
      /// SiTU: beta * tanh(gate / beta) * sigmoid(gate) * linearBeta * tanh(up / linearBeta).
      SituBeta: float32
      SituLinearBeta: float32
      /// Scale of the normalized expert weights (0 or 1: none).
      ExpertWeightsScale: float32
      Loop: InklingLoop option }

    /// Layer visits in order: the physical layer each visit runs.
    member c.Visits(physical: int) =
        match c.Loop with
        | None -> Array.init physical id
        | Some l ->
            [| yield! [ 0 .. l.Start - 1 ]
               for _ in 1 .. l.Passes do yield! [ l.Start .. l.End - 1 ]
               yield! [ l.End .. physical - 1 ] |]

/// Hyper-parameters of a decoder-only transformer.
type ModelConfig =
    { Architecture: Architecture
      Dim: int
      HiddenDim: int
      NumLayers: int
      NumHeads: int
      NumKvHeads: int
      HeadDim: int
      VocabSize: int
      /// Context length the model was trained for.
      ContextLength: int
      RopeTheta: float32
      RopeMode: RopeMode
      NormEps: float32
      /// Present for sparse (MoE) models; HiddenDim then describes a dense FFN size from metadata only.
      Moe: MoeConfig option
      /// Present for Inkling 2 (Architecture Inkling2).
      Inkling: InklingConfig option }

    member c.QDim = c.NumHeads * c.HeadDim
    member c.KvDim = c.NumKvHeads * c.HeadDim
    /// Query heads sharing one KV head (grouped-query attention).
    member c.KvMul = c.NumHeads / c.NumKvHeads

    member c.Validate() =
        let fail msg = invalidOp $"Invalid model config: %s{msg}"
        if c.Dim <= 0 || c.HiddenDim <= 0 || c.NumLayers <= 0 || c.HeadDim <= 0 || c.VocabSize <= 0 || c.ContextLength <= 0 then
            fail "non-positive dimensions"
        if c.NumHeads <= 0 || c.NumKvHeads <= 0 || c.NumHeads % c.NumKvHeads <> 0 then
            fail $"n_heads=%d{c.NumHeads} must be a multiple of n_kv_heads=%d{c.NumKvHeads}"
        if c.HeadDim % 2 <> 0 && c.Architecture <> Inkling2 then fail $"head_dim=%d{c.HeadDim} must be even for RoPE"
        match c.Moe with
        | Some m when m.ExpertsPerToken <= 0 || m.ExpertsPerToken > m.ExpertCount ->
            fail $"experts per token (%d{m.ExpertsPerToken}) must be in 1..%d{m.ExpertCount}"
        | Some m when m.ExpertHiddenDim <= 0 -> fail "non-positive expert hidden size"
        | _ -> ()
        match c.Architecture, c.Inkling with
        | Inkling2, None -> fail "Inkling 2 without its hyper-parameters"
        | Inkling2, Some i ->
            let positive = [ i.Window; i.RelativeLength; i.RelativeExtent; i.LogScaleFloor; i.ResidualBlock ]
            if positive |> List.exists (fun v -> v <= 0) then fail "non-positive Inkling 2 sizes"
            if i.ConvLength < 2 || i.ConvLength > 64 then fail $"convolution of %d{i.ConvLength} taps"
            if i.SlidingWindow.Length <> c.NumLayers then fail $"sliding-window pattern of %d{i.SlidingWindow.Length} layers for %d{c.NumLayers}"
            for v in [ i.QkClip; i.RelativeClip; i.SituBeta; i.SituLinearBeta; c.NormEps ] do
                if not (Single.IsFinite v) || v <= 0.0f then fail "Inkling 2 clips, norms and SiTU must be finite and positive"
            if not (Single.IsFinite i.LogScaleAlpha) || i.LogScaleAlpha < 0.0f then fail "invalid logarithmic scale"
            if not (Single.IsFinite i.ExpertWeightsScale) || i.ExpertWeightsScale < 0.0f then fail "invalid expert weight scale"
            if not (Single.IsFinite i.LogitSoftcap) || i.LogitSoftcap < 0.0f then fail "invalid logit cap"
            if c.Moe.IsNone then fail "Inkling 2 without experts"
            match i.Loop with
            | Some l when l.Passes < (if l.Varying then 1 else 2) || l.GateRank <= 0 || l.Start <= 0 || l.Start >= l.End || l.End > c.NumLayers
                          || l.Start % i.ResidualBlock <> 0 || l.End % i.ResidualBlock <> 0 ->
                fail $"invalid loop core [%d{l.Start}, %d{l.End}) of %d{l.Passes} passes, gate rank %d{l.GateRank}"
            | _ -> ()
        | _, Some _ -> fail "Inkling 2 hyper-parameters on another architecture"
        | _, None -> ()
        c
