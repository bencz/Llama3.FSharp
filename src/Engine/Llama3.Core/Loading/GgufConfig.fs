namespace Llama3.Core

open System
open System.IO

/// The model configuration a GGUF file's metadata describes (llama, qwen2, qwen3, qwen3moe,
/// inkling2), validated, and the names of the tensors such a model may use.
module internal GgufConfig =

    let private architectureOf (name: string) =
        match name with
        | "llama" -> Llama
        | "qwen2" -> Qwen2
        | "qwen3" -> Qwen3
        | "qwen3moe" -> Qwen3Moe
        | "inkling2" | "inkling2_loop" -> Inkling2
        | other -> raise (NotSupportedException $"GGUF architecture '%s{other}' is not supported (llama, qwen2, qwen3, qwen3moe, inkling2, inkling2_loop)")

    /// An integer metadata value as an int32; one that does not fit is damage, not a value.
    let narrow (key: string) (value: GgufValue) : int =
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

    /// The rotary scaling of a transformer from its <c>rope.scaling.*</c> keys, as llama.cpp reads
    /// them (a type absent is linear, a factor absent or 0 is none); a scaling this runtime does
    /// not implement (longrope, an unknown type, YaRN's log multiplier, NTK alpha) is refused.
    let private ropeScalingOf (gguf: GgufFile) (key: string -> string) : RopeScaling =
        let float' k fallback = gguf.TryGetFloat(key k) |> Option.map float32 |> Option.defaultValue fallback
        let kind = gguf.TryGetString(key "rope.scaling.type") |> Option.defaultValue "linear"
        let yarn =
            match kind with
            | "none" | "linear" -> false
            | "yarn" -> true
            | other -> raise (NotSupportedException $"RoPE scaling '%s{other}' is not supported")
        for k in [ "rope.scaling.yarn_log_multiplier"; "rope.scaling.alpha" ] do
            if float' k 0.0f <> 0.0f then raise (NotSupportedException $"'%s{key k}' is not supported")
        let factor =
            if kind = "none" then 0.0f
            else
                match gguf.TryGetFloat(key "rope.scaling.factor") with
                | Some f -> float32 f
                | None -> float' "rope.scale_linear" 0.0f
        if not (Single.IsFinite factor) || factor < 0.0f then
            let name = key "rope.scaling.factor"
            raise (InvalidDataException $"'%s{name}' = %g{factor}")
        let extrapolation = gguf.TryGetFloat(key "rope.scaling.yarn_ext_factor") |> Option.map float32 |> Option.filter (fun e -> e >= 0.0f)
        let original =
            match gguf.TryGet(key "rope.scaling.original_context_length") with
            | Some v -> narrow (key "rope.scaling.original_context_length") v
            | None -> 0
        let scaling =
            RopeScaling.Create(
                factor, yarn, extrapolation, float' "rope.scaling.attn_factor" 1.0f, float' "rope.scaling.yarn_attn_factor" 1.0f,
                original, float' "rope.scaling.yarn_beta_fast" 32.0f, float' "rope.scaling.yarn_beta_slow" 1.0f)
        // YaRN's correction dimensions need the context the model was trained on (llama.cpp
        // requires context_length; this runtime otherwise assumes 4096).
        if scaling.ExtrapolationFactor <> 0.0f && original = 0 && (gguf.TryGet(key "context_length")).IsNone then
            raise (InvalidDataException $"""YaRN scaling without '%s{key "rope.scaling.original_context_length"}' or '%s{key "context_length"}'""")
        // The original context counts only for YaRN: without it, the scaling is the same.
        if scaling = { RopeScaling.None with OriginalContext = original } then RopeScaling.None else scaling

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
        // What the shared decoder block does not implement is refused, not approximated: a
        // partial rotation, values of another width than keys, another attention scale.
        if arch <> Inkling2 then
            match tryInt "rope.dimension_count" with
            | Some d when d <> headDim -> raise (NotSupportedException $"RoPE over %d{d} of %d{headDim} dimensions is not supported")
            | _ -> ()
            match tryInt "attention.value_length" with
            | Some v when v <> headDim -> raise (NotSupportedException $"values of %d{v} dimensions for keys of %d{headDim} are not supported")
            | _ -> ()
            // 0 is llama.cpp's unset (its saver writes it for every model).
            match gguf.TryGetFloat(key "attention.scale") with
            | Some scale when scale <> 0.0 && abs (scale - 1.0 / sqrt (float headDim)) > 1e-6 / sqrt (float headDim) ->
                raise (NotSupportedException $"attention scale %g{scale} (not 1 / sqrt(%d{headDim})) is not supported")
            | _ -> ()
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
          RopeScaling = (if arch = Inkling2 then RopeScaling.None else ropeScalingOf gguf key)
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

    /// Names of every tensor a model of this configuration may use, in load order. A file holding
    /// any other tensor is refused (ModelLoader): a weight the forward pass would silently skip.
    let tensorNames (config: ModelConfig) =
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
        // Per architecture, as llama.cpp creates them (those the forward pass applies): q/k/v biases
        // (optional) for all, Llama the rope_freqs correction, Qwen3 per-head q/k norms; a dense or
        // a mixture FFN.
        let arch = config.Architecture
        let llama = arch = Llama || arch = Llama2C
        [| yield "token_embd.weight"
           yield "output_norm.weight"
           yield "output.weight"
           if llama then yield "rope_freqs.weight"
           for l in 0 .. config.NumLayers - 1 do
               for t in [ "attn_norm.weight"; "attn_q.weight"; "attn_k.weight"; "attn_v.weight"; "attn_output.weight"; "ffn_norm.weight" ] do
                   yield $"blk.%d{l}.%s{t}"
               for t in [ "attn_q.bias"; "attn_k.bias"; "attn_v.bias" ] do
                   yield $"blk.%d{l}.%s{t}"
               if arch = Qwen3 || arch = Qwen3Moe then
                   for t in [ "attn_q_norm.weight"; "attn_k_norm.weight" ] do
                       yield $"blk.%d{l}.%s{t}"
               let ffn =
                   if config.Moe.IsSome then [ "ffn_gate_inp.weight"; "ffn_gate_exps.weight"; "ffn_up_exps.weight"; "ffn_down_exps.weight" ]
                   else [ "ffn_gate.weight"; "ffn_up.weight"; "ffn_down.weight" ]
               for t in ffn do
                   yield $"blk.%d{l}.%s{t}" |]
