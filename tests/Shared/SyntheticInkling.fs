/// Synthetic Inkling 2 models for tests: random weights (fixed by a seed) of every kind of layer
/// (sliding-window and full attention, the loop's core with its gates or no loop), small enough
/// that a sequence crosses the window, the relative extent and the log-scale floor, written as
/// GGUF with llama.cpp's keys and tensor names so the float64 reference reads the same file.
module Llama3.Tests.SyntheticInkling

open System
open System.IO
open Llama3.Core
open Llama3.Tests.TestSupport
open Llama3.Tests.GgufWriter

type InklingSpec =
    { Seed: int
      /// The loop variant (inkling2_loop): layers [2, 6), two residual blocks, run three passes.
      Looped: bool
      /// Type of the large matrices (projections, experts, embedding, classifier).
      DType: GgmlType }

let dim = 64
let heads = 4
let kvHeads = 2
let headDim = 16
let relative = 4
let window = 6
let relativeExtent = 5
let taps = 4
let block = 2
let layers = 8
/// Full-attention layers 2, 5 and 7, the others windowed.
let pattern = [| true; true; false; true; true; false; true; false |]
let experts = 8
let used = 2
let hidden = 32
let gateRank = 8
let logFloor = 4
/// Tokens of the vocabulary (the logits); the embedding and the classifier have padding rows.
let vocab = (vocabulary 300 |> fun (tokens, _, _) -> tokens.Length)
let paddedVocab = vocab + 20

let private config (spec: InklingSpec) =
    { Architecture = Inkling2
      Dim = dim
      HiddenDim = hidden
      NumLayers = layers
      NumHeads = heads
      NumKvHeads = kvHeads
      HeadDim = headDim
      VocabSize = vocab
      ContextLength = 256
      RopeTheta = 10000.0f
      RopeScaling = RopeScaling.None
      RopeMode = NeoX
      NormEps = 1e-6f
      Moe = Some { ExpertCount = experts; ExpertsPerToken = used; ExpertHiddenDim = hidden; NormalizeTopK = true }
      Inkling =
        Some
            { SlidingWindow = pattern
              Window = window
              RelativeLength = relative
              RelativeExtent = relativeExtent
              QkClip = 3.0f
              RelativeClip = 2.0f
              LogScaleFloor = logFloor
              LogScaleAlpha = 0.5f
              ConvLength = taps
              ResidualBlock = block
              LogitSoftcap = 8.0f
              SituBeta = 4.0f
              SituLinearBeta = 25.0f
              ExpertWeightsScale = 2.0f
              Loop = (if spec.Looped then Some { Start = 2; End = 6; Passes = 3; GateRank = gateRank; Varying = false } else None) } }
        .Validate()

/// The synthetic model in host memory.
let model (spec: InklingSpec) : HostModel =
    let rng = Random(spec.Seed)
    let c = config spec
    let floats (name: string) (shape: int64[]) (center: float) (spread: float) =
        let n = shape |> Array.fold (fun a d -> a * int d) 1
        HostTensor.OfSingles(name, shape, ReadOnlySpan(Array.init n (fun _ -> float32 (center + (rng.NextDouble() - 0.5) * spread))))
    /// rows x cols, ggml shape [cols; rows].
    let matrix (name: string) rows cols =
        let t = randomTensor rng spec.DType rows cols
        HostTensor(name, t.Type, [| int64 cols; int64 rows |], t.Storage)
    let stacked (name: string) rows cols count =
        let t = randomTensor rng spec.DType (rows * count) cols
        HostTensor(name, t.Type, [| int64 cols; int64 rows; int64 count |], t.Storage)
    let small (name: string) rows cols = floats name [| int64 cols; int64 rows |] 0.0 0.6
    let norm (name: string) = floats name [| int64 dim |] 1.0 0.2
    let layer (l: int) =
        let swa = pattern.[l]
        let n (s: string) = $"blk.%d{l}.%s{s}"
        let inCore = spec.Looped && l >= 2 && l < 6
        { Norm = (if swa then Some(norm (n "attn_norm.weight")) else None)
          QNorm = (if swa then None else Some(norm (n "attn_q_inp_norm.weight")))
          KNorm = (if swa then None else Some(norm (n "attn_k_inp_norm.weight")))
          VNorm = (if swa then None else Some(norm (n "attn_v_inp_norm.weight")))
          Wq = matrix (n "attn_q.weight") (heads * headDim) dim
          Wk = matrix (n "attn_k.weight") (kvHeads * headDim) dim
          Wv = matrix (n "attn_v.weight") (kvHeads * headDim) dim
          Wo = matrix (n "attn_output.weight") dim (heads * headDim)
          Gate = matrix (n "attn_gate.weight") (heads * headDim) dim
          QClip = floats (n "attn_q_clip.weight") [| int64 headDim; int64 heads |] 1.0 0.4
          Sink = matrix (n "attn_sink_proj.weight") heads dim
          Relative = matrix (n "attn_rel.weight") (heads * relative) dim
          RelativeBias = floats (n "attn_rel_bias.weight") [| int64 relative; int64 (if swa then window else relativeExtent) |] 0.0 1.0
          RelativeClip = floats (n "attn_rel_clip.weight") [| int64 relative; int64 heads |] 1.0 0.4
          KConv = small (n "attn_k_conv.weight") (kvHeads * headDim) taps
          VConv = small (n "attn_v_conv.weight") (kvHeads * headDim) taps
          AttentionConv = small (n "attn_post_conv.weight") dim taps
          FfnConv = small (n "ffn_post_conv.weight") dim taps
          KTaps = (if swa then None else Some(matrix (n "attn_k_conv_proj.weight") (kvHeads * taps) dim))
          VTaps = (if swa then None else Some(matrix (n "attn_v_conv_proj.weight") (kvHeads * taps) dim))
          AttentionQuery = (if l = 0 then None else Some(small (n "attn_res_query.weight") (if swa then 1 else 3) dim))
          FfnQuery = floats (n "ffn_res_query.weight") [| int64 dim |] 0.0 0.6
          FfnNorm = norm (n "ffn_norm.weight")
          Router = small (n "ffn_gate_inp.weight") experts dim
          RouterBias = Some(floats (n "exp_probs_b.bias") [| int64 experts |] 0.0 0.4)
          GateUp = stacked (n "ffn_gate_up_exps.weight") (2 * hidden) dim experts
          Down = stacked (n "ffn_down_exps.weight") dim hidden experts
          Loop =
            if not inCore then None
            else
                let gates (g: string) rows cols = [| for k in [ "q"; "k"; "v"; "ffn" ] -> small (n $"loop_%s{k}_ctrl_%s{g}.weight") rows cols |]
                Some
                    { MessageQuery = small (n "loop_msg_query.weight") 4 dim
                      Down = gates "down" gateRank (2 * dim)
                      Gain = gates "gain" dim gateRank
                      Forget = gates "forget" dim gateRank } }
    let embedding = matrix "token_embd.weight" paddedVocab dim
    let inkling =
        { TokenNorm = norm "token_embd_norm.weight"
          OutputQuery = floats "output_res_query.weight" [| int64 dim |] 0.0 0.6
          Layers = Array.init layers layer }
    { Config = c
      TokenEmbedding = embedding
      Layers = Array.empty
      OutputNorm = norm "output_norm.weight"
      Output = matrix "output.weight" paddedVocab dim
      RopeFreqFactors = None
      Inkling = Some inkling }

/// The metadata and tensors of the synthetic model's GGUF file, in file order.
let contents (spec: InklingSpec) : (string * MetaValue) list * (string * HostTensor) list =
    let m = model spec
    let c = m.Config
    let ic = c.Inkling.Value
    let arch = if spec.Looped then "inkling2_loop" else "inkling2"
    let k (s: string) = $"%s{arch}.%s{s}"
    let tokens, kinds, merges = vocabulary vocab
    let metadata =
        [ yield "general.architecture", Str arch
          yield "general.name", Str "synthetic inkling"
          yield k "block_count", U32(uint32 layers)
          yield k "context_length", U32(uint32 c.ContextLength)
          yield k "embedding_length", U32(uint32 dim)
          yield k "feed_forward_length", U32(uint32 hidden)
          yield k "attention.head_count", I32s(Array.create layers heads)
          yield k "attention.head_count_kv", I32s(Array.create layers kvHeads)
          yield k "attention.layer_norm_rms_epsilon", F32 c.NormEps
          yield k "expert_count", U32(uint32 experts)
          yield k "expert_used_count", U32(uint32 used)
          yield k "attention.key_length", U32(uint32 headDim)
          yield k "attention.value_length", U32(uint32 headDim)
          yield k "vocab_size", U32(uint32 paddedVocab)
          yield k "vocab_size_unpadded", U32(uint32 vocab)
          yield k "expert_feed_forward_length", U32(uint32 hidden)
          yield k "rope.dimension_count", U32 0u
          yield k "attention.sliding_window", U32(uint32 window)
          yield k "attention.sliding_window_pattern", Bools pattern
          yield k "shortconv.l_cache", U32(uint32 taps)
          yield k "expert_weights_scale", F32 ic.ExpertWeightsScale
          yield k "activation.situ_beta", F32 ic.SituBeta
          yield k "activation.situ_linear_beta", F32 ic.SituLinearBeta
          yield k "attn_res.block_size", U32(uint32 block)
          yield k "final_logit_softcapping", F32 ic.LogitSoftcap
          yield k "attention.relative_length", U32(uint32 relative)
          yield k "attention.relative_extent", U32(uint32 relativeExtent)
          yield k "attention.qk_clip", F32 ic.QkClip
          yield k "attention.relative_clip", F32 ic.RelativeClip
          yield k "attention.log_scale_floor", U32(uint32 logFloor)
          yield k "attention.log_scale_alpha", F32 ic.LogScaleAlpha
          match ic.Loop with
          | Some l ->
              yield k "loop.start", U32(uint32 l.Start)
              yield k "loop.end", U32(uint32 l.End)
              yield k "loop.count", U32(uint32 l.Passes)
              yield k "loop.gate_rank", U32(uint32 l.GateRank)
              yield k "loop.varying", Bool false
          | None -> ()
          yield "tokenizer.ggml.model", Str "gpt2"
          yield "tokenizer.ggml.pre", Str "inkling2"
          yield "tokenizer.ggml.tokens", Strs tokens
          yield "tokenizer.ggml.token_type", I32s kinds
          yield "tokenizer.ggml.merges", Strs merges
          yield "tokenizer.ggml.eos_token_id", U32(uint32 (vocab - specials.Length + 1))
          yield
              "tokenizer.chat_template",
              Str(
                  "{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
                  + "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
              ) ]
    let i = m.Inkling.Value
    let tensors =
        [ yield "token_embd.weight", m.TokenEmbedding
          yield "token_embd_norm.weight", i.TokenNorm
          yield "output_norm.weight", m.OutputNorm
          yield "output_res_query.weight", i.OutputQuery
          yield "output.weight", m.Output
          for l in i.Layers do
              for t in l.Tensors do yield t.Name, t ]
    metadata, tensors

/// Writes the synthetic model as GGUF in <paramref name="directory"/>, its metadata and tensors
/// passed through <paramref name="edit"/> (a damaged file); returns its path.
let writeEdited (directory: string) (stem: string) (spec: InklingSpec) edit : string =
    let metadata, tensors = edit (contents spec)
    let path = Path.Combine(directory, $"%s{stem}.gguf")
    writeFile path metadata tensors
    path

/// Writes the synthetic model as GGUF in <paramref name="directory"/>; returns its path.
let write (directory: string) (stem: string) (spec: InklingSpec) : string = writeEdited directory stem spec id
