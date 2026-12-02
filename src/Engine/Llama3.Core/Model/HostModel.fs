namespace Llama3.Core

/// Attention half of a decoder block (pre-norm, projections and optional Qwen-style extras).
type HostAttention =
    { Norm: HostTensor
      Wq: HostTensor
      Wk: HostTensor
      Wv: HostTensor
      Wo: HostTensor
      Bq: HostTensor option
      Bk: HostTensor option
      Bv: HostTensor option
      /// Qwen3 per-head RMSNorm weights (length head_dim).
      QNorm: HostTensor option
      KNorm: HostTensor option }

    member a.Tensors: HostTensor list =
        [ yield a.Norm
          yield a.Wq
          yield a.Wk
          yield a.Wv
          yield a.Wo
          yield! Option.toList a.Bq
          yield! Option.toList a.Bk
          yield! Option.toList a.Bv
          yield! Option.toList a.QNorm
          yield! Option.toList a.KNorm ]

/// SwiGLU feed-forward: down(silu(gate(x)) * up(x)).
type HostDenseFfn =
    { Gate: HostTensor
      Up: HostTensor
      Down: HostTensor }

/// Sparse mixture of experts. Expert tensors are 3-D in ggml order
/// <c>[cols, rows, experts]</c>, i.e. a stack of per-expert matrices whose rows are contiguous:
/// expert <c>e</c> owns rows <c>[e*rows, (e+1)*rows)</c> of the tensor viewed as 2-D.
type HostMoe =
    { /// Router (gate_inp): one logit per expert.
      Router: HostTensor
      GateExperts: HostTensor
      UpExperts: HostTensor
      DownExperts: HostTensor }

    member m.ExpertCount = int m.GateExperts.Shape.[2]
    /// Rows of one expert's gate/up projection (expert hidden size).
    member m.ExpertHidden = int m.GateExperts.Shape.[1]

type HostFfnBlock =
    | Dense of HostDenseFfn
    | Moe of HostMoe

/// Feed-forward half of a decoder block.
type HostFfn =
    { Norm: HostTensor
      Block: HostFfnBlock }

    member f.Tensors: HostTensor list =
        [ yield f.Norm
          match f.Block with
          | Dense d -> yield! [ d.Gate; d.Up; d.Down ]
          | Moe m -> yield! [ m.Router; m.GateExperts; m.UpExperts; m.DownExperts ] ]

/// Weights of one decoder block, in host memory, already in a compute format.
type HostLayer =
    { Attention: HostAttention
      Ffn: HostFfn }

    /// Every tensor of the block, in a stable order (packing and memory accounting).
    member l.Tensors: HostTensor list = l.Attention.Tensors @ l.Ffn.Tensors

    member l.SizeInBytes = l.Tensors |> List.sumBy (fun t -> t.SizeInBytes)

/// The loop gates of an Inkling 2 core layer (passes after the first): four controllers (the
/// q, k and v inputs, then the FFN input), each a rank-r gate.
type HostInklingLoop =
    { /// The four message queries [4 x Dim].
      MessageQuery: HostTensor
      /// Per controller: down [rank x 2 Dim], gain and forget [Dim x rank].
      Down: HostTensor[]
      Gain: HostTensor[]
      Forget: HostTensor[] }

/// The weights of one physical Inkling 2 layer, in host memory, already in a compute format.
type HostInklingLayer =
    { /// Sliding-window layers: the one norm of the attention input.
      Norm: HostTensor option
      /// Full-attention layers: the norms of the q, k and v inputs.
      QNorm: HostTensor option
      KNorm: HostTensor option
      VNorm: HostTensor option
      Wq: HostTensor
      Wk: HostTensor
      Wv: HostTensor
      Wo: HostTensor
      /// The sigmoid gate of the attention output.
      Gate: HostTensor
      /// Per-channel scale of each query head before its clip [heads x head dim].
      QClip: HostTensor
      /// The projection of the attention input to one sink logit per head [heads x Dim].
      Sink: HostTensor
      /// The relative queries [heads * relative length x Dim].
      Relative: HostTensor
      /// The bias table: one row of relative-length weights per distance [extent x relative length].
      RelativeBias: HostTensor
      /// Per-channel scale of each relative query head before its clip [heads x relative length].
      RelativeClip: HostTensor
      /// Short convolutions [channels x taps] of K, V, the attention output and the FFN output.
      KConv: HostTensor
      VConv: HostTensor
      AttentionConv: HostTensor
      FfnConv: HostTensor
      /// Full-attention layers: input-dependent taps of the K and V convolutions [kv heads * taps x Dim].
      KTaps: HostTensor option
      VTaps: HostTensor option
      /// Queries over the depth for the attention input (none on the first layer; one on a
      /// sliding-window layer, three on a full-attention layer) [queries x Dim].
      AttentionQuery: HostTensor option
      FfnQuery: HostTensor
      FfnNorm: HostTensor
      /// The router [experts x Dim] and its selection bias.
      Router: HostTensor
      RouterBias: HostTensor option
      /// Stacked experts: gate and up in one [Dim; 2 * hidden; experts], down [hidden; Dim; experts].
      GateUp: HostTensor
      Down: HostTensor
      Loop: HostInklingLoop option }

    member l.Tensors: HostTensor list =
        [ yield! Option.toList l.Norm
          yield! Option.toList l.QNorm
          yield! Option.toList l.KNorm
          yield! Option.toList l.VNorm
          yield! [ l.Wq; l.Wk; l.Wv; l.Wo; l.Gate; l.QClip; l.Sink; l.Relative; l.RelativeBias; l.RelativeClip ]
          yield! [ l.KConv; l.VConv; l.AttentionConv; l.FfnConv ]
          yield! Option.toList l.KTaps
          yield! Option.toList l.VTaps
          yield! Option.toList l.AttentionQuery
          yield! [ l.FfnQuery; l.FfnNorm; l.Router ]
          yield! Option.toList l.RouterBias
          yield! [ l.GateUp; l.Down ]
          match l.Loop with
          | Some loop ->
              yield loop.MessageQuery
              yield! loop.Down
              yield! loop.Gain
              yield! loop.Forget
          | None -> () ]

/// The Inkling 2 part of a model: its layers and the tensors around them.
type HostInkling =
    { /// The norm of the embedding rows.
      TokenNorm: HostTensor
      /// The query over the depth that forms the output stream.
      OutputQuery: HostTensor
      Layers: HostInklingLayer[] }

/// A complete model in host memory.
type HostModel =
    { Config: ModelConfig
      /// Token embedding table; rows are looked up on the host every step.
      TokenEmbedding: HostTensor
      Layers: HostLayer[]
      OutputNorm: HostTensor
      /// Classifier; the same object as <c>TokenEmbedding</c> when embeddings are tied.
      Output: HostTensor
      /// Llama 3.1+ RoPE frequency correction factors (length head_dim/2).
      RopeFreqFactors: HostTensor option
      /// Inkling 2's layers (Layers is then empty).
      Inkling: HostInkling option }

    member m.TiedEmbeddings = obj.ReferenceEquals(m.TokenEmbedding, m.Output)
