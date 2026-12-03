namespace Llama3.Backend.Cpu

open System
open System.Numerics
open System.Runtime.CompilerServices
open System.Runtime.InteropServices
open Llama3.Core
open Llama3.Simd

/// A weight row's dot by its tensor format: the family's integer kernels with quantized
/// activations (plus the outliers' correction), its float and bf16 dots, decoding for the other
/// formats. Instruction-set code lives in Llama3.Simd (IWeightKernels, VectorKernels).
module CpuKernels =

    /// Whether a weight format is served by an integer kernel (and thus wants quantized activations).
    let usesQuantizedActivations (dtype: GgmlType) =
        match dtype with
        | GgmlType.Q8_0 | GgmlType.Q4_K | GgmlType.Q6_K -> true
        | _ -> (GgmlTypes.groupFormat dtype).IsSome

    /// Exact path: decode 256 elements at a time into scratch and dot with float activations.
    let dotDecoded (k: IWeightKernels) (dtype: GgmlType) (row: ReadOnlySpan<byte>) (x: ReadOnlySpan<float32>) (scratch: Span<float32>) =
        let bs = GgmlTypes.blockSize dtype
        let ts = GgmlTypes.typeSize dtype
        let chunk = max bs 256
        let mutable acc = 0.0f
        let mutable e = 0
        while e < x.Length do
            let n = min chunk (x.Length - e)
            Dequantize.decode dtype (row.Slice((e / bs) * ts, (n / bs) * ts)) (scratch.Slice(0, n))
            acc <- acc + k.Vector.DotF32(Span<float32>.op_Implicit (scratch.Slice(0, n)), x.Slice(e, n))
            e <- e + n
        acc

    /// A whole weight row decoded into <paramref name="destination"/> (its first Columns
    /// elements): each block decodes to the values dotDecoded decodes it to.
    let decodeRow (dtype: GgmlType) (row: ReadOnlySpan<byte>) (columns: int) (destination: Span<float32>) =
        let bs = GgmlTypes.blockSize dtype
        let ts = GgmlTypes.typeSize dtype
        Dequantize.decode dtype (row.Slice(0, (columns / bs) * ts)) (destination.Slice(0, columns))

    /// dotDecoded over a row decoded once (decodeRow): the same chunks of 256 elements (or one
    /// block), the same float dots added in the same order, so the same bits for every activation
    /// row the decoded row meets.
    let dotPredecoded (k: IWeightKernels) (dtype: GgmlType) (decoded: ReadOnlySpan<float32>) (x: ReadOnlySpan<float32>) =
        let chunk = max (GgmlTypes.blockSize dtype) 256
        let mutable acc = 0.0f
        let mutable e = 0
        while e < x.Length do
            let n = min chunk (x.Length - e)
            acc <- acc + k.Vector.DotF32(decoded.Slice(e, n), x.Slice(e, n))
            e <- e + n
        acc

    /// The outliers of <paramref name="xq"/> times their weights in row <paramref name="row"/>
    /// (each weight decoded alone), to be added to the integer dot, which counts them as zero. 0
    /// when the row has no outlier.
    let outlierCorrection (weight: HostTensor) (row: int) (xq: QuantizedActivations) =
        let mutable sum = 0.0f
        if xq.OutlierCount > 0 then
            let bytes = weight.RowSpan row
            let indices = xq.OutlierIndices
            let values = xq.OutlierValues
            // One format dispatch per row, then a tight loop over the outliers.
            match weight.Type with
            | GgmlType.Q8_0 ->
                for i in 0 .. xq.OutlierCount - 1 do sum <- sum + Dequantize.elementQ8_0 bytes indices.[i] * values.[i]
            | GgmlType.Q4_K ->
                for i in 0 .. xq.OutlierCount - 1 do sum <- sum + Dequantize.elementQ4_K bytes indices.[i] * values.[i]
            | _ ->
                for i in 0 .. xq.OutlierCount - 1 do sum <- sum + Dequantize.element weight.Type bytes indices.[i] * values.[i]
        sum

    /// One output row, dispatched on the storage format. <paramref name="xq"/> = ValueNone selects
    /// the exact float path for quantized formats.
    let dotRow (k: IWeightKernels) (weight: HostTensor) (row: int) (x: ReadOnlySpan<float32>) (xq: QuantizedActivations voption) (scratch: Span<float32>) : float32 =
        let bytes = weight.RowSpan row
        let cols = weight.Columns
        match weight.Type with
        | GgmlType.F32 -> k.Vector.DotF32(MemoryMarshal.Cast<byte, float32> bytes, x.Slice(0, cols))
        | GgmlType.BF16 -> k.Vector.DotBF16(bytes, x.Slice(0, cols))
        | dtype ->
            match xq, dtype with
            | ValueSome q, GgmlType.Q8_0 -> k.DotQ8_0(bytes, cols / 32, q) + outlierCorrection weight row q
            | ValueSome q, GgmlType.Q4_K -> k.DotQ4_K(bytes, cols / 256, q) + outlierCorrection weight row q
            | ValueSome q, GgmlType.Q6_K -> k.DotQ6_K(bytes, cols / 256, q) + outlierCorrection weight row q
            | ValueSome q, _ ->
                match GgmlTypes.groupFormat dtype with
                | ValueSome f -> GroupDots.dot k f bytes (cols / GroupFormats.unitElements f) q + outlierCorrection weight row q
                | ValueNone -> dotDecoded k dtype bytes (x.Slice(0, cols)) scratch
            | _ -> dotDecoded k dtype bytes (x.Slice(0, cols)) scratch

    /// Q4_K, Q6_K or group-format weight row <paramref name="row"/> against <paramref name="count"/>
    /// (1 .. RowsPerDot) quantized activation rows xq[first ..], into results[0 .. count - 1]: one
    /// multi-row integer dot (weights unpacked once), bit-identical to the single-row dots (Q8_0
    /// runs in panels, IWeightKernels.DotQ8_0Panel).
    let dotRowsQuantized (k: IWeightKernels) (weight: HostTensor) (row: int) (xq: QuantizedActivations[]) (first: int) (count: int) (results: Span<float32>) =
        let bytes = weight.RowSpan row
        let cols = weight.Columns
        match weight.Type with
        | GgmlType.Q4_K -> k.DotQ4_KRows(bytes, cols / 256, xq, first, count, results)
        | GgmlType.Q6_K -> k.DotQ6_KRows(bytes, cols / 256, xq, first, count, results)
        | other ->
            match GgmlTypes.groupFormat other with
            | ValueSome f -> GroupDots.dotRows k f bytes (cols / GroupFormats.unitElements f) xq first count results
            | ValueNone -> invalidArg (nameof weight) $"%A{other} has no integer multi-row dot"
        // Same addition as the single-row dot: integer dot + outlier correction.
        for i in 0 .. count - 1 do
            let x = xq.[first + i]
            if x.OutlierCount > 0 then results.[i] <- results.[i] + outlierCorrection weight row x
