namespace Llama3.Core

open System
open System.IO
open System.Collections.Generic
open System.Threading
open System.Threading.Tasks

/// Everything needed to run a model: weights, tokenizer and conversation conventions.
type LoadedModel =
    { Name: string
      SourcePath: string
      /// Every file the weights and the tokenizer come from, in order (the GGUF splits, or the
      /// llama2.c checkpoint and its tokenizer): what the model's content fingerprint covers.
      SourceFiles: string[]
      /// Size and modification time of each source file when the model was loaded: a fingerprint
      /// is taken of the files only while they still match (the loaded content is what it names).
      SourceStamps: FileStamp[]
      Model: HostModel
      Tokenizer: ITokenizer
      /// Names what is derived from how this model turns text into tokens (Fingerprint).
      TokenizerFingerprint: Fingerprint
      /// The conversation protocol from the model's chat template (None: no template).
      Protocol: ModelProtocol option
      /// Why the chat template could not be used, when it is present but unusable.
      ProtocolError: string option
      /// Prepend BOS when encoding a raw (non-chat) prompt.
      AddBos: bool
      /// Append EOS when encoding a text to embed (tokenizer.ggml.add_eos_token).
      AddEos: bool
      /// How an embedding model pools its hidden states (NoPooling for generative models).
      Pooling: Pooling
      /// Sampling any of these ends generation.
      StopTokens: Set<int>
      /// The model's recommended sampling (general.sampling.*), or the generic default.
      Sampling: SamplingSettings
      /// Memory mappings backing the tensors; dispose after every consumer of the weights.
      Resources: IDisposable list }

/// The token ids a GGUF file declares about the end of generation.
type StopMetadata =
    { EndOfTurn: int option
      EndOfMessage: int option
      Padding: int option }

    static member None = { EndOfTurn = None; EndOfMessage = None; Padding = None }

    static member Of(gguf: GgufFile) =
        let id key = gguf.TryGetTokenId key
        { EndOfTurn = id "tokenizer.ggml.eot_token_id"
          EndOfMessage = id "tokenizer.ggml.eom_token_id"
          Padding = id "tokenizer.ggml.padding_token_id" }

/// How tensor payloads are brought into memory.
type LoadOptions =
    { /// Map the files (llama.cpp default): zero-copy views, no 2 GiB tensor limit.
      UseMmap: bool
      /// With mmap: fault every page in at load time (llama.cpp MAP_POPULATE) instead of on first
      /// use. Disable only when the weights will not be used for inference (planning).
      Populate: bool
      /// Reads in flight (buffered loading, or populating a mapping).
      Concurrency: int }

    static member Default = { UseMmap = true; Populate = true; Concurrency = Environment.ProcessorCount }

/// Structural checks of a host model against its configuration: every mismatch is reported at
/// load time instead of surfacing later as an out-of-range access on some device.
module ModelValidation =

    let private fail (tensor: HostTensor) (expected: string) =
        raise (InvalidDataException $"Tensor '%s{tensor.Name}' has shape %A{tensor.Shape}, expected %s{expected}")

    /// A matrix with <paramref name="rows"/> outputs of <paramref name="cols"/> inputs.
    let matrix (t: HostTensor) (rows: int) (cols: int) =
        if t.Columns <> cols || t.Rows <> rows then fail t $"%d{rows}x%d{cols} (rows x columns)"

    let vector (t: HostTensor) (length: int) =
        if t.ElementCount <> int64 length then fail t $"a vector of %d{length}"

    /// Stacked experts: [cols; rows; experts].
    let experts (t: HostTensor) (rows: int) (cols: int) (count: int) =
        if t.Shape.Length <> 3 || t.Shape.[0] <> int64 cols || t.Shape.[1] <> int64 rows || t.Shape.[2] <> int64 count then
            fail t $"[%d{cols}; %d{rows}; %d{count}]"

    /// Inkling 2's tensors: shapes from the configuration, as llama.cpp creates them.
    let private inkling (m: HostModel) (i: HostInkling) =
        let c = m.Config
        let ic = c.Inkling.Value
        let mc = c.Moe.Value
        // Embedding and classifier rows past the vocabulary are padding.
        if m.TokenEmbedding.Columns <> c.Dim || m.TokenEmbedding.Rows < c.VocabSize then fail m.TokenEmbedding $"at least %d{c.VocabSize}x%d{c.Dim}"
        if m.Output.Columns <> c.Dim || m.Output.Rows < c.VocabSize then fail m.Output $"at least %d{c.VocabSize}x%d{c.Dim}"
        if not (GgmlTypes.isDecodable m.TokenEmbedding.Type) then
            raise (NotSupportedException $"Token embedding uses %A{m.TokenEmbedding.Type}, which cannot be decoded")
        vector m.OutputNorm c.Dim
        vector i.TokenNorm c.Dim
        vector i.OutputQuery c.Dim
        if i.Layers.Length <> c.NumLayers then raise (InvalidDataException $"Model has %d{i.Layers.Length} layers, metadata says %d{c.NumLayers}")
        let kv = c.KvDim
        let taps = ic.ConvLength
        let conv (t: HostTensor) (channels: int) = matrix t channels taps
        i.Layers
        |> Array.iteri (fun index l ->
            let swa = ic.SlidingWindow.[index]
            let extent = if swa then ic.Window else ic.RelativeExtent
            match swa, l.Norm, l.QNorm, l.KNorm, l.VNorm, l.KTaps, l.VTaps with
            | true, Some n, None, None, None, None, None -> vector n c.Dim
            | false, None, Some q, Some k, Some v, Some kt, Some vt ->
                for n in [ q; k; v ] do vector n c.Dim
                matrix kt (c.NumKvHeads * taps) c.Dim
                matrix vt (c.NumKvHeads * taps) c.Dim
            | _ ->
                let kind = if swa then "sliding-window" else "full-attention"
                raise (InvalidDataException $"Layer %d{index}: its norms and taps do not match a %s{kind} layer")
            matrix l.Wq c.QDim c.Dim
            matrix l.Wk kv c.Dim
            matrix l.Wv kv c.Dim
            matrix l.Wo c.Dim c.QDim
            matrix l.Gate c.QDim c.Dim
            matrix l.QClip c.NumHeads c.HeadDim
            matrix l.Sink c.NumHeads c.Dim
            matrix l.Relative (c.NumHeads * ic.RelativeLength) c.Dim
            matrix l.RelativeBias extent ic.RelativeLength
            matrix l.RelativeClip c.NumHeads ic.RelativeLength
            conv l.KConv kv
            conv l.VConv kv
            conv l.AttentionConv c.Dim
            conv l.FfnConv c.Dim
            match index, l.AttentionQuery with
            | 0, None -> ()
            | i, Some q when i > 0 -> matrix q (if swa then 1 else 3) c.Dim
            | _ -> raise (InvalidDataException $"Layer %d{index}: the attention input's depth queries do not match its place")
            vector l.FfnQuery c.Dim
            vector l.FfnNorm c.Dim
            matrix l.Router mc.ExpertCount c.Dim
            l.RouterBias |> Option.iter (fun b -> vector b mc.ExpertCount)
            experts l.GateUp (2 * mc.ExpertHiddenDim) c.Dim mc.ExpertCount
            experts l.Down c.Dim mc.ExpertHiddenDim mc.ExpertCount
            let inCore = match ic.Loop with Some lp -> index >= lp.Start && index < lp.End | None -> false
            match l.Loop, ic.Loop with
            | Some g, Some lp when inCore ->
                matrix g.MessageQuery 4 c.Dim
                if g.Down.Length <> 4 || g.Gain.Length <> 4 || g.Forget.Length <> 4 then raise (InvalidDataException $"Layer %d{index}: four loop controllers expected")
                for k in 0 .. 3 do
                    matrix g.Down.[k] lp.GateRank (2 * c.Dim)
                    matrix g.Gain.[k] c.Dim lp.GateRank
                    matrix g.Forget.[k] c.Dim lp.GateRank
            | None, _ when not inCore -> ()
            | _ ->
                let problem = if inCore then "missing" else "outside the loop's core"
                raise (InvalidDataException $"Layer %d{index}: loop gates %s{problem}"))
        m

    let model (m: HostModel) =
        match m.Inkling with
        | Some i -> inkling m i
        | None ->
        let c = m.Config
        matrix m.TokenEmbedding c.VocabSize c.Dim
        if not (GgmlTypes.isDecodable m.TokenEmbedding.Type) then
            raise (NotSupportedException $"Token embedding uses %A{m.TokenEmbedding.Type}, which cannot be decoded")
        matrix m.Output c.VocabSize c.Dim
        vector m.OutputNorm c.Dim
        m.RopeFreqFactors |> Option.iter (fun f -> vector f (c.HeadDim / 2))
        if m.Layers.Length <> c.NumLayers then
            raise (InvalidDataException $"Model has %d{m.Layers.Length} layers, metadata says %d{c.NumLayers}")
        for l in m.Layers do
            let a = l.Attention
            vector a.Norm c.Dim
            matrix a.Wq c.QDim c.Dim
            matrix a.Wk c.KvDim c.Dim
            matrix a.Wv c.KvDim c.Dim
            matrix a.Wo c.Dim c.QDim
            a.Bq |> Option.iter (fun b -> vector b c.QDim)
            a.Bk |> Option.iter (fun b -> vector b c.KvDim)
            a.Bv |> Option.iter (fun b -> vector b c.KvDim)
            a.QNorm |> Option.iter (fun n -> vector n c.HeadDim)
            a.KNorm |> Option.iter (fun n -> vector n c.HeadDim)
            vector l.Ffn.Norm c.Dim
            match l.Ffn.Block, c.Moe with
            | Dense d, None ->
                matrix d.Gate c.HiddenDim c.Dim
                matrix d.Up c.HiddenDim c.Dim
                matrix d.Down c.Dim c.HiddenDim
            | Moe e, Some mc ->
                matrix e.Router mc.ExpertCount c.Dim
                experts e.GateExperts mc.ExpertHiddenDim c.Dim mc.ExpertCount
                experts e.UpExperts mc.ExpertHiddenDim c.Dim mc.ExpertCount
                experts e.DownExperts c.Dim mc.ExpertHiddenDim mc.ExpertCount
            | _ -> raise (InvalidDataException "Feed-forward blocks do not match the MoE configuration")
        m

module ModelLoader =

    // ------------------------------------------------------------------------------------------
    // llama2.c checkpoint (stories15M.bin & co.), the format consumed by llama3.cu.
    // ------------------------------------------------------------------------------------------

    /// Raises IOException when a model file no longer has the stamp it had before it was read: the
    /// loaded content would not be what the file now holds.
    let ensureUnchanged (paths: string[]) (stamps: FileStamp[]) =
        Array.iter2 (fun (p: string) (s: FileStamp) ->
            if FileStamp.Of p <> s then raise (IOException $"'%s{p}' changed while the model was loaded")) paths stamps

    /// Reads a llama2.c checkpoint: 7 int32 header followed by float32 tensors grouped by kind.
    /// The expected file size is derived from the header and checked before any weight is read.
    let loadLlama2C (checkpointPath: string) (tokenizerPath: string) : LoadedModel =
        if not (File.Exists tokenizerPath) then
            raise (FileNotFoundException($"Tokenizer for llama2.c checkpoint not found: %s{tokenizerPath}", tokenizerPath))
        let stamps = [| FileStamp.Of checkpointPath; FileStamp.Of tokenizerPath |]
        let tokenizerBytes = File.ReadAllBytes tokenizerPath
        use stream = new FileStream(checkpointPath, FileMode.Open, FileAccess.Read, FileShare.Read, 1 <<< 20)
        use r = new BinaryReader(stream)
        if stream.Length < 28L then raise (InvalidDataException $"'%s{checkpointPath}' is too small to be a llama2.c checkpoint")
        let dim = r.ReadInt32()
        let hidden = r.ReadInt32()
        let nLayers = r.ReadInt32()
        let nHeads = r.ReadInt32()
        let nKvHeads = r.ReadInt32()
        let vocabRaw = r.ReadInt32()
        let seqLen = r.ReadInt32()
        if dim <= 0 || hidden <= 0 || nLayers <= 0 || nHeads <= 0 || nKvHeads <= 0 || vocabRaw = 0 || vocabRaw = Int32.MinValue || seqLen <= 0 || dim % nHeads <> 0
           || nKvHeads > nHeads || nHeads % nKvHeads <> 0 then
            raise (InvalidDataException $"'%s{checkpointPath}' is not a llama2.c checkpoint (implausible header)")
        // Negative vocab size signals an untied classifier.
        let shared = vocabRaw > 0
        let vocab = abs vocabRaw
        let headDim = dim / nHeads
        let kvDim = nKvHeads * headDim
        // In checked arithmetic: a header whose sizes overflow 64 bits is no checkpoint of a file.
        let floats =
            try
                let mul (a: int64) (b: int64) = Checked.(*) a b
                let add (a: int64) (b: int64) = Checked.(+) a b
                let d = int64 dim
                let perLayer = add (add (add (2L * d) (mul (2L * d) d)) (mul (2L * d) (int64 kvDim))) (mul (3L * d) (int64 hidden))
                let classifier = if shared then 0L else mul (int64 vocab) d
                let total = add (add (add (add (mul (int64 vocab) d) (mul (int64 nLayers) perLayer)) d) (mul (int64 seqLen) (int64 headDim))) classifier
                add 28L (mul total 4L) |> ignore
                total
            with :? OverflowException -> raise (InvalidDataException $"'%s{checkpointPath}' is not a llama2.c checkpoint (sizes overflow)")
        if 28L + floats * 4L <> stream.Length then
            raise (InvalidDataException $"'%s{checkpointPath}' has %d{stream.Length} bytes; its header implies %d{28L + floats * 4L}")
        let config =
            { Architecture = Llama2C
              Dim = dim
              HiddenDim = hidden
              NumLayers = nLayers
              NumHeads = nHeads
              NumKvHeads = nKvHeads
              HeadDim = headDim
              VocabSize = vocab
              ContextLength = seqLen
              RopeTheta = 10000.0f
              RopeMode = Interleaved
              NormEps = 1e-5f
              Moe = None
              Inkling = None }.Validate()

        let read (name: string) (cols: int) (rows: int) =
            let bytes = int64 cols * int64 rows * 4L
            if bytes > int64 Array.MaxLength then raise (NotSupportedException $"Tensor '%s{name}' exceeds the 2 GiB host tensor limit")
            let data = r.ReadBytes(int bytes)
            if int64 data.Length <> bytes then raise (EndOfStreamException $"Checkpoint truncated at '%s{name}'")
            let shape = if rows = 1 then [| int64 cols |] else [| int64 cols; int64 rows |]
            HostTensor(name, GgmlType.F32, shape, data)

        let perLayer (kind: string) (cols: int) (rows: int) =
            Array.init nLayers (fun l -> read $"blk.%d{l}.%s{kind}" cols rows)

        let embedding = read "token_embd.weight" dim vocab
        let attnNorm = perLayer "attn_norm.weight" dim 1
        let wq = perLayer "attn_q.weight" dim (nHeads * headDim)
        let wk = perLayer "attn_k.weight" dim kvDim
        let wv = perLayer "attn_v.weight" dim kvDim
        let wo = perLayer "attn_output.weight" (nHeads * headDim) dim
        let ffnNorm = perLayer "ffn_norm.weight" dim 1
        let w1 = perLayer "ffn_gate.weight" dim hidden
        let w2 = perLayer "ffn_down.weight" hidden dim
        let w3 = perLayer "ffn_up.weight" dim hidden
        let outputNorm = read "output_norm.weight" dim 1
        // Legacy freq_cis_real / freq_cis_imag tables (RoPE is computed on the fly).
        stream.Seek(int64 seqLen * int64 headDim * 4L, SeekOrigin.Current) |> ignore
        let output = if shared then embedding else read "output.weight" dim vocab

        let layers =
            Array.init nLayers (fun l ->
                { Attention =
                    { Norm = attnNorm.[l]
                      Wq = wq.[l]
                      Wk = wk.[l]
                      Wv = wv.[l]
                      Wo = wo.[l]
                      Bq = None
                      Bk = None
                      Bv = None
                      QNorm = None
                      KNorm = None }
                  Ffn = { Norm = ffnNorm.[l]; Block = Dense { Gate = w1.[l]; Up = w3.[l]; Down = w2.[l] } } })

        let model =
            ModelValidation.model
                { Config = config
                  TokenEmbedding = embedding
                  Layers = layers
                  OutputNorm = outputNorm
                  Output = output
                  RopeFreqFactors = None
                  Inkling = None }
        { Name = Path.GetFileNameWithoutExtension checkpointPath
          SourcePath = checkpointPath
          SourceFiles = [| Path.GetFullPath checkpointPath; Path.GetFullPath tokenizerPath |]
          SourceStamps = (ensureUnchanged [| checkpointPath; tokenizerPath |] stamps; stamps)
          Model = model
          Tokenizer = SentencePieceTokenizer.Parse(tokenizerBytes, vocab)
          TokenizerFingerprint = Fingerprint.ofLlama2cTokenizer (ReadOnlySpan tokenizerBytes) vocab
          Protocol = None
          ProtocolError = None
          AddBos = true
          AddEos = false
          Pooling = NoPooling
          // llama3.cu stops when the model emits BOS (=1), which delimits stories.
          StopTokens = Set.singleton 1
          Sampling = SamplingSettings.Default
          Resources = [] }

    // ------------------------------------------------------------------------------------------
    // GGUF (llama / qwen2 / qwen3 / qwen3moe)
    // ------------------------------------------------------------------------------------------

    let private architectureOf (name: string) =
        match name with
        | "llama" -> Llama
        | "qwen2" -> Qwen2
        | "qwen3" -> Qwen3
        | "qwen3moe" -> Qwen3Moe
        | "inkling2" | "inkling2_loop" -> Inkling2
        | other -> raise (NotSupportedException $"GGUF architecture '%s{other}' is not supported (llama, qwen2, qwen3, qwen3moe, inkling2, inkling2_loop)")

    /// An integer metadata value as an int32; one that does not fit is damage, not a value.
    let internal narrow (key: string) (value: GgufValue) : int =
        match value with
        | GInt v when v >= int64 Int32.MinValue && v <= int64 Int32.MaxValue -> int v
        | GUInt v when v <= uint64 Int32.MaxValue -> int v
        | GInt _ | GUInt _ -> raise (InvalidDataException $"'%s{key}' does not fit a 32-bit integer")
        | _ -> raise (InvalidDataException $"'%s{key}' is not an integer")

    /// Inkling 2's hyper-parameters beyond the common ones, validated as llama.cpp does.
    let private inklingOf (gguf: GgufFile) (archName: string) (layers: int) (headDim: int) : InklingConfig =
        let key (k: string) = $"%s{archName}.%s{k}"
        let need (k: string) = gguf.TryGet(key k) |> Option.defaultWith (fun () -> raise (InvalidDataException $"'%s{key k}' missing"))
        let int' k = narrow (key k) (need k)
        let float' k =
            match need k with
            | GFloat v -> float32 v
            | GInt v -> float32 v
            | _ -> raise (InvalidDataException $"'%s{key k}' is not a number")
        let optFloat k = gguf.TryGetFloat(key k) |> Option.map float32
        let pattern =
            match need "attention.sliding_window_pattern" with
            | GBoolArray b -> b
            | GIntArray b -> b |> Array.map (fun v -> v <> 0L)
            | _ -> raise (InvalidDataException "the sliding-window pattern is not a list of flags")
        // Head sizes of the window layers other than the full-attention layers', and the
        // multi-token-prediction layers past the decoder, are not implemented.
        for k in [ "attention.key_length_swa"; "attention.value_length_swa"; "attention.value_length" ] do
            match gguf.TryGet(key k) with
            | Some v when narrow (key k) v <> headDim -> raise (NotSupportedException $"'%s{key k}' differs from the head size %d{headDim}")
            | _ -> ()
        match gguf.TryGet(key "nextn_predict_layers") with
        | Some v when narrow (key "nextn_predict_layers") v > 0 -> raise (NotSupportedException "Inkling 2 multi-token-prediction layers are not supported")
        | _ -> ()
        let loop =
            if archName <> "inkling2_loop" then None
            else
                Some
                    { Start = int' "loop.start"
                      End = int' "loop.end"
                      Passes = int' "loop.count"
                      GateRank = int' "loop.gate_rank"
                      Varying = gguf.TryGetBool(key "loop.varying") |> Option.defaultValue false }
        if pattern.Length <> layers then raise (InvalidDataException $"sliding-window pattern of %d{pattern.Length} layers for %d{layers}")
        { SlidingWindow = pattern
          Window = int' "attention.sliding_window"
          RelativeLength = int' "attention.relative_length"
          RelativeExtent = int' "attention.relative_extent"
          QkClip = float' "attention.qk_clip"
          RelativeClip = float' "attention.relative_clip"
          LogScaleFloor = int' "attention.log_scale_floor"
          LogScaleAlpha = float' "attention.log_scale_alpha"
          ConvLength = int' "shortconv.l_cache"
          ResidualBlock = int' "attn_res.block_size"
          LogitSoftcap = optFloat "final_logit_softcapping" |> Option.defaultValue 0.0f
          SituBeta = float' "activation.situ_beta"
          SituLinearBeta = float' "activation.situ_linear_beta"
          ExpertWeightsScale = optFloat "expert_weights_scale" |> Option.defaultValue 0.0f
          Loop = loop }

    /// A per-layer count stored as one value or one per layer (<paramref name="layers"/> values);
    /// this runtime takes every layer alike.
    let private uniform (gguf: GgufFile) (key: string) (layers: int) : int option =
        match gguf.TryGet key with
        | Some(GIntArray a) ->
            if a.Length = 0 || a.Length <> layers then raise (InvalidDataException $"'%s{key}' has %d{a.Length} values for %d{layers} layers")
            if a |> Array.exists ((<>) a.[0]) then raise (NotSupportedException $"'%s{key}' differs between layers: %A{a}")
            Some(narrow key (GInt a.[0]))
        | Some v -> Some(narrow key v)
        | None -> None

    /// Hyper-parameters from GGUF metadata (no tensor payload is read).
    let configOf (gguf: GgufFile) : ModelConfig =
        let archName = gguf.GetString "general.architecture"
        let arch = architectureOf archName
        let key (k: string) = $"%s{archName}.%s{k}"
        let getInt k =
            gguf.TryGet(key k) |> Option.map (narrow (key k)) |> Option.defaultWith (fun () -> raise (InvalidDataException $"GGUF key '%s{key k}' missing"))
        let layers = getInt "block_count"
        let tryInt k = uniform gguf (key k) layers
        let required k = tryInt k |> Option.defaultWith (fun () -> raise (InvalidDataException $"'%s{key k}' missing"))
        let dim = getInt "embedding_length"
        let nHeads = tryInt "attention.head_count" |> Option.defaultValue 0
        if dim <= 0 || nHeads <= 0 then raise (InvalidDataException $"Invalid dimensions in '%s{gguf.Path}'")
        let nKvHeads = tryInt "attention.head_count_kv" |> Option.defaultValue nHeads
        let headDim = tryInt "attention.key_length" |> Option.defaultValue (dim / nHeads)
        // Inkling 2 has no dense FFN: the key is optional there (llama.cpp does not read it).
        let hidden =
            match tryInt "feed_forward_length" with
            | Some h -> h
            | None when arch = Inkling2 -> required "expert_feed_forward_length"
            | None -> required "feed_forward_length"
        let embeddingInfo =
            gguf.TryFindTensor "token_embd.weight" |> Option.defaultWith (fun () -> raise (InvalidDataException "token_embd.weight missing"))
        if embeddingInfo.Shape.Length <> 2 then raise (InvalidDataException "token_embd.weight must be 2-D")
        let inkling = if arch = Inkling2 then Some(inklingOf gguf archName layers headDim) else None
        // Keys llama.cpp requires of Inkling 2 that other families may leave to their defaults;
        // its padded vocabulary is the embedding's rows.
        if arch = Inkling2 then
            for k in [ "attention.layer_norm_rms_epsilon"; "expert_feed_forward_length" ] do
                if (gguf.TryGet(key k)).IsNone then raise (InvalidDataException $"'%s{key k}' missing")
            let padded = required "vocab_size"
            if int64 padded <> embeddingInfo.Shape.[1] || padded < required "vocab_size_unpadded" then
                let name = key "vocab_size"
                raise (InvalidDataException $"'%s{name}' = %d{padded} for an embedding of %d{embeddingInfo.Shape.[1]} rows")
        { Architecture = arch
          Dim = dim
          HiddenDim = hidden
          NumLayers = layers
          NumHeads = nHeads
          NumKvHeads = nKvHeads
          HeadDim = headDim
          // Inkling pads its embedding and classifier past the vocabulary: the logits it emits
          // stop at the unpadded size.
          VocabSize = (if arch = Inkling2 then required "vocab_size_unpadded" else int embeddingInfo.Shape.[1])
          ContextLength = tryInt "context_length" |> Option.defaultValue 4096
          RopeTheta = gguf.TryGetFloat(key "rope.freq_base") |> Option.map float32 |> Option.defaultValue 10000.0f
          RopeMode = (match arch with Llama | Llama2C -> Interleaved | Qwen2 | Qwen3 | Qwen3Moe | Inkling2 -> NeoX)
          NormEps = gguf.TryGetFloat(key "attention.layer_norm_rms_epsilon") |> Option.map float32 |> Option.defaultValue 1e-5f
          Moe =
            tryInt "expert_count"
            |> Option.filter (fun n -> n > 0)
            |> Option.map (fun experts ->
                { ExpertCount = experts
                  ExpertsPerToken = required "expert_used_count"
                  // Mixtral-style GGUFs omit it: experts then use the dense FFN size.
                  ExpertHiddenDim = tryInt "expert_feed_forward_length" |> Option.defaultValue hidden
                  // Qwen3-MoE / Mixtral renormalise the top-k weights; GGUF exposes it when it differs.
                  NormalizeTopK = gguf.TryGetBool(key "expert_weights_norm") |> Option.defaultValue true })
          Inkling = inkling }
            .Validate()

    /// Names of every tensor a model of this configuration may use, in load order.
    let private tensorNames (config: ModelConfig) =
        if config.Architecture = Inkling2 then
            [| yield "token_embd.weight"
               yield "token_embd_norm.weight"
               yield "output_norm.weight"
               yield "output_res_query.weight"
               yield "output.weight"
               for l in 0 .. config.NumLayers - 1 do
                   for t in [ "attn_norm.weight"; "attn_q_inp_norm.weight"; "attn_k_inp_norm.weight"; "attn_v_inp_norm.weight"
                              "attn_q.weight"; "attn_k.weight"; "attn_v.weight"; "attn_output.weight"; "attn_gate.weight"
                              "attn_q_clip.weight"; "attn_sink_proj.weight"; "attn_rel.weight"; "attn_rel_bias.weight"; "attn_rel_clip.weight"
                              "attn_k_conv.weight"; "attn_v_conv.weight"; "attn_post_conv.weight"; "ffn_post_conv.weight"
                              "attn_k_conv_proj.weight"; "attn_v_conv_proj.weight"; "attn_res_query.weight"; "ffn_res_query.weight"
                              "ffn_norm.weight"; "ffn_gate_inp.weight"; "exp_probs_b.bias"; "ffn_gate_up_exps.weight"; "ffn_down_exps.weight"
                              "loop_msg_query.weight" ] do
                       yield $"blk.%d{l}.%s{t}"
                   for c in [ "q"; "k"; "v"; "ffn" ] do
                       for g in [ "down"; "gain"; "forget" ] do
                           yield $"blk.%d{l}.loop_%s{c}_ctrl_%s{g}.weight" |]
        else
        [| yield "token_embd.weight"
           yield "output_norm.weight"
           yield "output.weight"
           yield "rope_freqs.weight"
           for l in 0 .. config.NumLayers - 1 do
               for t in [ "attn_norm.weight"; "attn_q.weight"; "attn_k.weight"; "attn_v.weight"; "attn_output.weight"
                          "attn_q.bias"; "attn_k.bias"; "attn_v.bias"; "attn_q_norm.weight"; "attn_k_norm.weight"
                          "ffn_norm.weight"; "ffn_gate.weight"; "ffn_up.weight"; "ffn_down.weight"
                          "ffn_gate_inp.weight"; "ffn_gate_exps.weight"; "ffn_up_exps.weight"; "ffn_down_exps.weight" ] do
                   yield $"blk.%d{l}.%s{t}" |]

    /// All files of a (possibly split) GGUF model, in split order, with each file's stamp taken
    /// before the file is opened.
    let splitFilesStamped (path: string) : struct (GgufFile[] * FileStamp[]) =
        let firstStamp = FileStamp.Of path
        let first = GgufFile.Open path
        match first.TryGetInt "split.count" with
        | Some count when count > 1L ->
            let m = Text.RegularExpressions.Regex.Match(Path.GetFileName path, @"^(.*)-(\d{5})-of-(\d{5})\.gguf$")
            if not m.Success || int m.Groups.[2].Value <> 1 then
                raise (InvalidDataException $"'%s{path}' is split in %d{count} files: open the first one (<prefix>-00001-of-%05d{count}.gguf)")
            let dir = Path.GetDirectoryName(Path.GetFullPath path)
            let stamps = Array.zeroCreate<FileStamp> (int count)
            stamps.[0] <- firstStamp
            let files =
                Array.init (int count) (fun i ->
                    if i = 0 then first
                    else
                        let part = Path.Combine(dir, $"%s{m.Groups.[1].Value}-%05d{i + 1}-of-%05d{count}.gguf")
                        if not (File.Exists part) then raise (FileNotFoundException($"Missing GGUF split %d{i + 1}/%d{count}: %s{part}", part))
                        stamps.[i] <- FileStamp.Of part
                        GgufFile.Open part)
            struct (files, stamps)
        | _ -> struct ([| first |], [| firstStamp |])

    /// Tensor directory of a model across its splits (types and shapes only; used for planning).
    let tensorDirectory (files: GgufFile[]) (config: ModelConfig) : (GgufTensorInfo * int)[] =
        tensorNames config
        |> Array.choose (fun name ->
            files |> Array.tryFindIndex (fun f -> (f.TryFindTensor name).IsSome)
            |> Option.map (fun i -> (files.[i].TryFindTensor name).Value, i))

    /// The conversation protocol of a GGUF model: its chat template with the special-token texts
    /// Hugging Face passes to every template (bos_token, eos_token, unk_token, pad_token). Returns
    /// the error instead when the template is present but cannot be parsed or probed.
    let chatProtocol (gguf: GgufFile) (tokenizer: ITokenizer) : ModelProtocol option * string option =
        let tokens = match gguf.TryGet "tokenizer.ggml.tokens" with Some(GStringArray t) -> t | _ -> Array.empty
        let constants =
            [ for name, key in
                  [ "bos_token", "tokenizer.ggml.bos_token_id"
                    "eos_token", "tokenizer.ggml.eos_token_id"
                    "unk_token", "tokenizer.ggml.unknown_token_id"
                    "pad_token", "tokenizer.ggml.padding_token_id" ] do
                  match gguf.TryGetTokenId key with
                  | Some id when id >= 0 && id < tokens.Length -> yield name, tokens.[id]
                  | _ -> () ]
        match gguf.TryGetString "tokenizer.chat_template" with
        | None -> None, None
        | Some source ->
            try Some(ModelProtocol.Create(source, tokenizer, constants)), None
            with :? Jinja.TemplateException as ex -> None, Some ex.Message

    /// Tokens that end generation, from metadata and the chat template only: EOS, the end-of-turn
    /// and end-of-message ids, the padding id when it is a control token, the token that closes
    /// an assistant turn, the tokens that structure turns (a model that opens a new turn has
    /// finished its own), and every control token the chat template never writes (end-of-text
    /// and other markers outside the conversation format). Control tokens the template writes
    /// that are not turn structure (tool-call and channel markers) are output, and so are the
    /// tokens of the reasoning and answer frames and the tool-call delimiters. EOS and the
    /// template's end of turn always stop; a metadata end of turn or of message that is a frame's
    /// token or a tool-call delimiter (an end of message that closes every span of a turn) stops
    /// only when the template has no end of turn of its own.
    let stopTokens (tokenizer: ITokenizer) (metadata: StopMetadata) (protocol: ModelProtocol option) : Set<int> =
        let delimiters =
            match protocol with
            | Some p ->
                [ for f in Option.toList p.Reasoning @ [ p.Answer ] do yield! f.Tokens
                  for d in Option.toList p.ToolCall do
                      yield d.Open
                      yield d.Close ]
            | None -> []
            |> Set.ofList
        let inVocabulary t = t >= 0 && t < tokenizer.VocabSize
        let isControl t = tokenizer.Kind t = TokenKind.Control
        let ownEnd = protocol |> Option.bind (fun p -> p.EndOfTurn)
        let metadataEnds = Option.toList metadata.EndOfTurn @ Option.toList metadata.EndOfMessage
        [ yield! Option.toList tokenizer.EosId
          yield! Option.toList ownEnd
          yield! metadataEnds |> List.filter (fun t -> ownEnd.IsNone || not (delimiters.Contains t))
          yield!
              [ yield! metadata.Padding |> Option.filter (fun t -> inVocabulary t && isControl t) |> Option.toList
                match protocol with
                | Some p ->
                    yield! p.Structural
                    for t in 0 .. tokenizer.VocabSize - 1 do
                        if isControl t && not (p.Mentioned.Contains t) then yield t
                | None ->
                    for t in 0 .. tokenizer.VocabSize - 1 do
                        if isControl t then yield t ]
              |> List.filter (fun t -> not (delimiters.Contains t)) ]
        |> List.filter (fun t -> t >= 0 && t < tokenizer.VocabSize)
        |> Set.ofList

    /// Loads a GGUF model (single or split). With mmap every tensor is a view of its file and the
    /// kernel prefetches the files asynchronously; otherwise payloads are read with bounded
    /// concurrency through asynchronous positional I/O.
    let loadGguf (path: string) (options: LoadOptions) (cancellation: CancellationToken) : LoadedModel =
        let struct (files, stamps) = splitFilesStamped path
        let gguf = files.[0]
        let config = configOf gguf
        // The tokenizer is validated before any weight is touched.
        let tokenizer = BpeTokenizer.FromGguf gguf
        let itok = tokenizer :> ITokenizer
        if itok.VocabSize < config.VocabSize then
            raise (InvalidDataException $"Tokenizer has %d{itok.VocabSize} tokens but the model emits %d{config.VocabSize} logits")
        // Inkling's logits are its unpadded vocabulary: a tokenizer of another size is not its own.
        if config.Architecture = Inkling2 && itok.VocabSize <> config.VocabSize then
            raise (InvalidDataException $"Tokenizer has %d{itok.VocabSize} tokens for an unpadded vocabulary of %d{config.VocabSize}")
        let directory = tensorDirectory files config
        let resources = List<IDisposable>()
        try
            let loaded =
                if options.UseMmap then
                    let mapped = files |> Array.map (fun f -> let m = new MappedFile(f.Path) in resources.Add m; m)
                    for m in mapped do
                        if options.Populate then m.Populate options.Concurrency else m.Prefetch(0L, m.Length)
                    directory
                    |> Array.map (fun (info, file) ->
                        KeyValuePair(info.Name, HostTensor(info.Name, info.Type, info.Shape, MappedStorage(mapped.[file], info.FileOffset, info.SizeInBytes))))
                    |> Dictionary
                else
                    let handles =
                        files |> Array.map (fun f ->
                            let h = File.OpenHandle(f.Path, FileMode.Open, FileAccess.Read, FileShare.Read, FileOptions.RandomAccess ||| FileOptions.Asynchronous)
                            resources.Add h
                            h)
                    // FSharp.Core 11 Task.parallelLimit: bounded reads in flight, no blocked threads,
                    // input order preserved, siblings cancelled on the first failure.
                    let tensors =
                        directory
                        |> Seq.map (fun (info, file) -> fun (token: CancellationToken) -> files.[file].ReadTensorAsync(handles.[file], info, token))
                        |> Task.parallelLimit (max 1 options.Concurrency) cancellation
                        |> fun t -> t.GetAwaiter().GetResult()
                    // Handles are only needed while reading.
                    for h in handles do
                        h.Dispose()
                        resources.Remove h |> ignore
                    tensors |> Array.map (fun t -> KeyValuePair(t.Name, t)) |> Dictionary

            /// Takes a tensor out of the loaded set, so converted originals become garbage immediately.
            let take name =
                match loaded.TryGetValue name with
                | true, t ->
                    loaded.Remove name |> ignore
                    Some t
                | _ -> None
            let tensor name = take name |> Option.defaultWith (fun () -> raise (InvalidDataException $"Tensor '%s{name}' missing"))
            let matrix name = TensorConversion.toComputeFormat (tensor name)
            let vector name = TensorConversion.toSingleVector (tensor name)
            let optVector name = take name |> Option.map TensorConversion.toSingleVector

            let inkling =
                if config.Architecture <> Inkling2 then None
                else
                    let opt name = take name |> Option.map TensorConversion.toSingleVector
                    Some
                        { TokenNorm = vector "token_embd_norm.weight"
                          OutputQuery = vector "output_res_query.weight"
                          Layers =
                            Array.init config.NumLayers (fun l ->
                                let n (s: string) = $"blk.%d{l}.%s{s}"
                                let loop =
                                    match take (n "loop_msg_query.weight") with
                                    | None -> None
                                    | Some q ->
                                        let gates (g: string) = [| for c in [ "q"; "k"; "v"; "ffn" ] -> matrix (n $"loop_%s{c}_ctrl_%s{g}.weight") |]
                                        Some
                                            { MessageQuery = TensorConversion.toSingleVector q
                                              Down = gates "down"
                                              Gain = gates "gain"
                                              Forget = gates "forget" }
                                { Norm = opt (n "attn_norm.weight")
                                  QNorm = opt (n "attn_q_inp_norm.weight")
                                  KNorm = opt (n "attn_k_inp_norm.weight")
                                  VNorm = opt (n "attn_v_inp_norm.weight")
                                  Wq = matrix (n "attn_q.weight")
                                  Wk = matrix (n "attn_k.weight")
                                  Wv = matrix (n "attn_v.weight")
                                  Wo = matrix (n "attn_output.weight")
                                  Gate = matrix (n "attn_gate.weight")
                                  QClip = vector (n "attn_q_clip.weight")
                                  Sink = matrix (n "attn_sink_proj.weight")
                                  Relative = matrix (n "attn_rel.weight")
                                  RelativeBias = vector (n "attn_rel_bias.weight")
                                  RelativeClip = vector (n "attn_rel_clip.weight")
                                  KConv = vector (n "attn_k_conv.weight")
                                  VConv = vector (n "attn_v_conv.weight")
                                  AttentionConv = vector (n "attn_post_conv.weight")
                                  FfnConv = vector (n "ffn_post_conv.weight")
                                  KTaps = take (n "attn_k_conv_proj.weight") |> Option.map TensorConversion.toComputeFormat
                                  VTaps = take (n "attn_v_conv_proj.weight") |> Option.map TensorConversion.toComputeFormat
                                  AttentionQuery = opt (n "attn_res_query.weight")
                                  FfnQuery = vector (n "ffn_res_query.weight")
                                  FfnNorm = vector (n "ffn_norm.weight")
                                  Router = matrix (n "ffn_gate_inp.weight")
                                  RouterBias = opt (n "exp_probs_b.bias")
                                  GateUp = matrix (n "ffn_gate_up_exps.weight")
                                  Down = matrix (n "ffn_down_exps.weight")
                                  Loop = loop }) }
            let layers =
                if inkling.IsSome then Array.empty
                else
                Array.init config.NumLayers (fun l ->
                    let n (s: string) = $"blk.%d{l}.%s{s}"
                    let block =
                        match config.Moe with
                        | Some _ ->
                            Moe
                                { Router = matrix (n "ffn_gate_inp.weight")
                                  GateExperts = matrix (n "ffn_gate_exps.weight")
                                  UpExperts = matrix (n "ffn_up_exps.weight")
                                  DownExperts = matrix (n "ffn_down_exps.weight") }
                        | None ->
                            Dense
                                { Gate = matrix (n "ffn_gate.weight")
                                  Up = matrix (n "ffn_up.weight")
                                  Down = matrix (n "ffn_down.weight") }
                    { Attention =
                        { Norm = vector (n "attn_norm.weight")
                          Wq = matrix (n "attn_q.weight")
                          Wk = matrix (n "attn_k.weight")
                          Wv = matrix (n "attn_v.weight")
                          Wo = matrix (n "attn_output.weight")
                          Bq = optVector (n "attn_q.bias")
                          Bk = optVector (n "attn_k.bias")
                          Bv = optVector (n "attn_v.bias")
                          QNorm = optVector (n "attn_q_norm.weight")
                          KNorm = optVector (n "attn_k_norm.weight") }
                      Ffn = { Norm = vector (n "ffn_norm.weight"); Block = block } })

            let rawEmbedding = tensor "token_embd.weight"
            let embedding, output =
                match take "output.weight" with
                | Some o -> rawEmbedding, TensorConversion.toComputeFormat o
                | None ->
                    // Tied classifier: the same tensor must be consumable by matvec kernels.
                    let e = TensorConversion.toComputeFormat rawEmbedding
                    e, e
            let model =
                ModelValidation.model
                    { Config = config
                      TokenEmbedding = embedding
                      Layers = layers
                      OutputNorm = vector "output_norm.weight"
                      Output = output
                      RopeFreqFactors = optVector "rope_freqs.weight"
                      Inkling = inkling }

            let protocol, protocolError = chatProtocol gguf itok
            let stopTokens = stopTokens itok (StopMetadata.Of gguf) protocol |> Set.filter (fun t -> t < config.VocabSize)
            let sampling =
                let d = SamplingSettings.Default
                let f key fallback = gguf.TryGetFloat key |> Option.map float32 |> Option.defaultValue fallback
                // Integers past 32 bits are damage; a value of another type is no default (the
                // built-in one stays).
                let i key fallback =
                    match gguf.TryGet key with
                    | Some(GInt _ | GUInt _ as v) -> narrow key v
                    | _ -> fallback
                { d with
                    Temperature = f "general.sampling.temp" d.Temperature
                    TopK = i "general.sampling.top_k" d.TopK
                    TopP = f "general.sampling.top_p" d.TopP
                    MinP = f "general.sampling.min_p" d.MinP
                    RepetitionPenalty = f "general.sampling.penalty_repeat" d.RepetitionPenalty
                    // llama.cpp's -1 is the whole context.
                    RepetitionWindow = (match i "general.sampling.penalty_last_n" d.RepetitionWindow with n when n < 0 -> Int32.MaxValue | n -> n) }
            let addBos =
                gguf.TryGetBool "tokenizer.ggml.add_bos_token"
                |> Option.defaultValue (config.Architecture = Llama)

            { Name = gguf.TryGetString "general.name" |> Option.defaultValue (Path.GetFileNameWithoutExtension path)
              SourcePath = path
              SourceFiles = files |> Array.map (fun f -> Path.GetFullPath f.Path)
              SourceStamps = (ensureUnchanged (files |> Array.map (fun f -> f.Path)) stamps; stamps)
              Model = model
              Tokenizer = tokenizer
              TokenizerFingerprint = Fingerprint.ofGgufTokenizer gguf.Metadata
              Protocol = protocol
              ProtocolError = protocolError
              AddBos = addBos && itok.BosId.IsSome
              AddEos = (gguf.TryGetBool "tokenizer.ggml.add_eos_token" |> Option.defaultValue false) && itok.EosId.IsSome
              Pooling =
                  let key = (gguf.TryGetString "general.architecture" |> Option.defaultValue "") + ".pooling_type"
                  match gguf.TryGet key with
                  | Some v -> Pooling.OfGguf(int64 (narrow key v))
                  | None -> NoPooling
              StopTokens = stopTokens
              Sampling = sampling
              Resources = List.ofSeq resources }
        with _ ->
            for r in resources do r.Dispose()
            reraise ()

    /// True when the file starts with the GGUF magic.
    let isGguf (path: string) =
        use s = File.OpenRead path
        let header = Array.zeroCreate<byte> 4
        s.Read(header, 0, 4) = 4 && header = "GGUF"B

    let private tokenizerFor (path: string) (tokenizerPath: string option) =
        tokenizerPath |> Option.defaultWith (fun () -> Path.Combine(Path.GetDirectoryName(Path.GetFullPath path), "tokenizer.bin"))

    /// Picks the loader from the file content (GGUF magic); anything else must be a llama2.c
    /// checkpoint, whose header and size are validated.
    let load (path: string) (tokenizerPath: string option) (options: LoadOptions) : LoadedModel =
        if not (File.Exists path) then raise (FileNotFoundException($"Model file not found: %s{path}", path))
        if isGguf path then loadGguf path options CancellationToken.None
        else loadLlama2C path (tokenizerFor path tokenizerPath)
