namespace Llama3.Core

open System
open System.Collections.Generic
open System.IO

/// An encoder as loaded from its GGUF file.
type LoadedEncoder =
    { Name: string
      SourcePath: string
      SourceFiles: string[]
      SourceStamps: FileStamp[]
      Model: EncoderModel
      Tokenizer: ITokenizer
      TokenizerFingerprint: Fingerprint
      /// Prepend BOS (CLS) and append EOS (SEP) to a text to embed (tokenizer.ggml.add_bos_token,
      /// default false, and add_eos_token, default true, as llama.cpp reads them).
      AddBos: bool
      AddEos: bool
      /// The file mappings that back the tensors.
      Resources: IDisposable list }

/// Loads the bidirectional encoders of GGUF architecture <c>bert</c> (BERT and XLM-RoBERTa
/// conversions, such as bge-m3) whose vocabulary is a unigram one (<c>tokenizer.ggml.model</c>
/// "t5"); its tensors are mapped from its file or files (llama.cpp's split naming).
[<RequireQualifiedAccess>]
module EncoderLoader =

    /// Whether the GGUF file at <paramref name="path"/> holds an encoder this loader reads.
    let isEncoder (path: string) =
        ModelLoader.isGguf path
        && (try (GgufFile.Open path).TryGetString "general.architecture" = Some "bert" with :? InvalidDataException | :? EndOfStreamException -> false)

    /// Every tensor's shape against the configuration (ModelValidation), so a malformed file is
    /// refused here instead of giving partial dot products later.
    let private validate (m: EncoderModel) =
        let c = m.Config
        let width (t: HostTensor) =
            if t.Columns <> c.Dim then raise (InvalidDataException $"Tensor '%s{t.Name}' has rows of %d{t.Columns}, expected %d{c.Dim}")
            if not (GgmlTypes.isDecodable t.Type) then raise (NotSupportedException $"Tensor '%s{t.Name}' uses %A{t.Type}, which cannot be decoded")
        width m.TokenEmbedding
        width m.PositionEmbedding
        m.TypeEmbedding |> Option.iter width
        let norm (n: NormWeights) =
            ModelValidation.vector n.Weight c.Dim
            ModelValidation.vector n.Bias c.Dim
        norm m.EmbeddingNorm
        for l in m.Layers do
            for w, b in [ l.Wq, l.Bq; l.Wk, l.Bk; l.Wv, l.Bv; l.Wo, l.Bo ] do
                ModelValidation.matrix w c.Dim c.Dim
                ModelValidation.vector b c.Dim
            norm l.AttentionNorm
            ModelValidation.matrix l.Up c.HiddenDim c.Dim
            ModelValidation.vector l.BUp c.HiddenDim
            ModelValidation.matrix l.Down c.Dim c.HiddenDim
            ModelValidation.vector l.BDown c.Dim
            norm l.OutputNorm

    /// Loads the encoder in <paramref name="path"/> (the first file of a split one).
    let load (path: string) : LoadedEncoder =
        let struct (files, stamps) = ModelLoader.splitFilesStamped path
        let gguf = files.[0]
        let arch = gguf.TryGetString "general.architecture" |> Option.defaultValue ""
        if arch <> "bert" then raise (NotSupportedException $"GGUF architecture '%s{arch}' is not an encoder this build reads (bert)")
        let tokenizer = UnigramTokenizer.FromGguf gguf :> ITokenizer
        let int' key = gguf.TryGet key |> Option.map (GgufConfig.narrow key) |> Option.defaultWith (fun () -> raise (InvalidDataException $"GGUF key '%s{key}' missing"))
        let dim = int' "bert.embedding_length"
        let heads = int' "bert.attention.head_count"
        if heads <= 0 then raise (InvalidDataException $"bert.attention.head_count is %d{heads}")
        if gguf.TryGetBool "bert.attention.causal" = Some true then raise (NotSupportedException "A causal bert model is not an encoder")
        let resources = List<IDisposable>()
        try
            // Every tensor of every file (each name once: splitFilesStamped), mapped and prefetched.
            let directory = files |> Array.mapi (fun i f -> f.Tensors |> Array.map (fun info -> info, i)) |> Array.concat
            let options = { LoadOptions.Default with UseMmap = true; Populate = false }
            let tensors = ModelLoader.readTensors files directory options Threading.CancellationToken.None resources
            let tensor name =
                match tensors.TryGetValue name with
                | true, t -> t
                | _ -> raise (InvalidDataException $"Tensor '%s{name}' missing")
            let matrix name = ModelLoader.converted resources TensorConversion.toComputeFormat (tensor name)
            let vector name = ModelLoader.converted resources TensorConversion.toSingleVector (tensor name)
            let norm (prefix: string) = { Weight = vector (prefix + ".weight"); Bias = vector (prefix + ".bias") }
            let tokenEmbedding = tensor "token_embd.weight"
            let positions = tensor "position_embd.weight"
            let config =
                { Dim = dim
                  HiddenDim = int' "bert.feed_forward_length"
                  NumLayers = int' "bert.block_count"
                  NumHeads = heads
                  HeadDim = dim / heads
                  VocabSize = tokenEmbedding.Rows
                  ContextLength = positions.Rows
                  // Both required, as llama.cpp requires them: an encoder embeds only with its pooling.
                  NormEps =
                    gguf.TryGetFloat "bert.attention.layer_norm_epsilon"
                    |> Option.map float32
                    |> Option.defaultWith (fun () -> raise (InvalidDataException "GGUF key 'bert.attention.layer_norm_epsilon' missing"))
                  Pooling = Pooling.OfGguf(int64 (int' "bert.pooling_type")) }
                    .Validate()
            if tokenizer.VocabSize <> config.VocabSize then
                raise (InvalidDataException $"The vocabulary has %d{tokenizer.VocabSize} tokens, the embeddings %d{config.VocabSize}")
            let model =
                { Config = config
                  TokenEmbedding = tokenEmbedding
                  PositionEmbedding = positions
                  TypeEmbedding = (match tensors.TryGetValue "token_types.weight" with | true, t -> Some t | _ -> None)
                  EmbeddingNorm = norm "token_embd_norm"
                  Layers =
                    Array.init config.NumLayers (fun l ->
                        let n (s: string) = $"blk.%d{l}.%s{s}"
                        { Wq = matrix (n "attn_q.weight")
                          Bq = vector (n "attn_q.bias")
                          Wk = matrix (n "attn_k.weight")
                          Bk = vector (n "attn_k.bias")
                          Wv = matrix (n "attn_v.weight")
                          Bv = vector (n "attn_v.bias")
                          Wo = matrix (n "attn_output.weight")
                          Bo = vector (n "attn_output.bias")
                          AttentionNorm = norm (n "attn_output_norm")
                          Up = matrix (n "ffn_up.weight")
                          BUp = vector (n "ffn_up.bias")
                          Down = matrix (n "ffn_down.weight")
                          BDown = vector (n "ffn_down.bias")
                          OutputNorm = norm (n "layer_output_norm") }) }
            validate model
            ModelLoader.ensureUnchanged (files |> Array.map _.Path) stamps
            { Name = gguf.TryGetString "general.name" |> Option.defaultValue (Path.GetFileNameWithoutExtension path)
              SourcePath = path
              SourceFiles = files |> Array.map (fun f -> Path.GetFullPath f.Path)
              SourceStamps = stamps
              Model = model
              Tokenizer = tokenizer
              TokenizerFingerprint = Fingerprint.ofGgufTokenizer gguf.Metadata
              // llama.cpp's defaults for unigram vocabularies: no BOS, an EOS.
              AddBos = (gguf.TryGetBool "tokenizer.ggml.add_bos_token" |> Option.defaultValue false) && tokenizer.BosId.IsSome
              AddEos = (gguf.TryGetBool "tokenizer.ggml.add_eos_token" |> Option.defaultValue true) && tokenizer.EosId.IsSome
              Resources = List.ofSeq resources }
        with _ ->
            for r in resources do r.Dispose()
            reraise ()
