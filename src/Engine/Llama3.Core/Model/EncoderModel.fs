namespace Llama3.Core

/// The hyper-parameters of a bidirectional encoder (BERT, XLM-RoBERTa): post-norm layers with
/// LayerNorm and biases, absolute positions and a GELU feed-forward.
type EncoderConfig =
    { Dim: int
      HiddenDim: int
      NumLayers: int
      NumHeads: int
      HeadDim: int
      VocabSize: int
      /// Positions the absolute position table covers.
      ContextLength: int
      NormEps: float32
      Pooling: Pooling }

    member c.Validate() =
        let fail msg = invalidOp $"Invalid encoder config: %s{msg}"
        if c.Dim <= 0 || c.HiddenDim <= 0 || c.NumLayers <= 0 || c.NumHeads <= 0 || c.VocabSize <= 0 || c.ContextLength <= 0 then
            fail "non-positive dimensions"
        if c.Dim % c.NumHeads <> 0 || c.HeadDim * c.NumHeads <> c.Dim then fail $"dim %d{c.Dim} is not %d{c.NumHeads} heads of %d{c.HeadDim}"
        match c.Pooling with
        | ClsPooling | MeanPooling | LastPooling -> ()
        | other -> fail $"an encoder embeds with CLS, mean or last-token pooling, not %A{other}"
        c

/// A LayerNorm's weight and bias (single-precision vectors).
type NormWeights = { Weight: HostTensor; Bias: HostTensor }

/// One post-norm encoder layer: attention with biased projections, LayerNorm over the attention's
/// output plus the layer's input, a GELU feed-forward with biases, LayerNorm over its output plus
/// its input.
type EncoderLayer =
    { Wq: HostTensor
      Bq: HostTensor
      Wk: HostTensor
      Bk: HostTensor
      Wv: HostTensor
      Bv: HostTensor
      Wo: HostTensor
      Bo: HostTensor
      AttentionNorm: NormWeights
      Up: HostTensor
      BUp: HostTensor
      Down: HostTensor
      BDown: HostTensor
      OutputNorm: NormWeights }

/// The weights of an encoder on the host: token, position and (first) token-type embeddings, the
/// LayerNorm over their sum, and the layers.
type EncoderModel =
    { Config: EncoderConfig
      TokenEmbedding: HostTensor
      PositionEmbedding: HostTensor
      /// The token-type embeddings, when the model has them (a table, or one type as a vector);
      /// texts are embedded as type 0 (sentence A).
      TypeEmbedding: HostTensor option
      EmbeddingNorm: NormWeights
      Layers: EncoderLayer[] }
