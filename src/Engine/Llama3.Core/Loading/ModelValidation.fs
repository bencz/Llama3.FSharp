namespace Llama3.Core

open System
open System.IO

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
