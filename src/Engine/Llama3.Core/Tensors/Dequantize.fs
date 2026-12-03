namespace Llama3.Core

open System
open System.Runtime.InteropServices
open System.Buffers.Binary

/// Reference decoders (scalar, exact). They define the semantics every SIMD/GPU kernel must match.
module Dequantize =
    open Numerics

    /// Q4_K scale/min extraction (<c>get_scale_min_k4</c>, Llama3.Simd's Q4KScales.scaleMin).
    let inline scaleMinK4 (j: int) (scales: ReadOnlySpan<byte>) : struct (int * int) = Llama3.Simd.Q4KScales.scaleMin j scales

    let blockQ8_0 (src: ReadOnlySpan<byte>) (dst: Span<float32>) =
        let d = readHalf src 0
        for i in 0 .. 31 do
            dst.[i] <- d * float32 (sbyte src.[2 + i])

    let blockQ4_0 (src: ReadOnlySpan<byte>) (dst: Span<float32>) =
        let d = readHalf src 0
        for j in 0 .. 15 do
            let q = src.[2 + j]
            dst.[j] <- d * float32 (int (q &&& 0xFuy) - 8)
            dst.[j + 16] <- d * float32 (int (q >>> 4) - 8)

    /// dequantize_row_q5_0: ((qs nibble) | (fifth bit from qh) - 16) * d; the fifth bit of element
    /// j is bit j of qh, of j + 16 bit j + 16.
    let blockQ5_0 (src: ReadOnlySpan<byte>) (dst: Span<float32>) =
        let d = readHalf src 0
        let qh = BinaryPrimitives.ReadUInt32LittleEndian(src.Slice 2)
        for j in 0 .. 15 do
            let h0 = int ((qh >>> j) <<< 4) &&& 0x10
            let h1 = int (qh >>> (j + 12)) &&& 0x10
            dst.[j] <- d * float32 (((int src.[6 + j] &&& 0xF) ||| h0) - 16)
            dst.[j + 16] <- d * float32 (((int src.[6 + j] >>> 4) ||| h1) - 16)

    let blockQ4_K (src: ReadOnlySpan<byte>) (dst: Span<float32>) =
        let d = readHalf src 0
        let dmin = readHalf src 2
        let scales = src.Slice(4, 12)
        let qs = src.Slice(16, 128)
        for p in 0 .. 3 do
            let struct (sc0, m0) = scaleMinK4 (2 * p) scales
            let struct (sc1, m1) = scaleMinK4 (2 * p + 1) scales
            let d0 = d * float32 sc0
            let d1 = d * float32 sc1
            let mm0 = dmin * float32 m0
            let mm1 = dmin * float32 m1
            for l in 0 .. 31 do
                let q = qs.[p * 32 + l]
                dst.[p * 64 + l] <- d0 * float32 (q &&& 0xFuy) - mm0
                dst.[p * 64 + 32 + l] <- d1 * float32 (q >>> 4) - mm1

    let blockQ6_K (src: ReadOnlySpan<byte>) (dst: Span<float32>) =
        let d = readHalf src 208
        for n in 0 .. 1 do
            let ql = src.Slice(n * 64, 64)
            let qh = src.Slice(128 + n * 32, 32)
            let sc = src.Slice(192 + n * 8, 8)
            let y = dst.Slice(n * 128, 128)
            for l in 0 .. 31 do
                let is' = l / 16
                let h = int qh.[l]
                let q1 = (int (ql.[l] &&& 0xFuy) ||| ((h &&& 3) <<< 4)) - 32
                let q2 = (int (ql.[l + 32] &&& 0xFuy) ||| (((h >>> 2) &&& 3) <<< 4)) - 32
                let q3 = (int (ql.[l] >>> 4) ||| (((h >>> 4) &&& 3) <<< 4)) - 32
                let q4 = (int (ql.[l + 32] >>> 4) ||| (((h >>> 6) &&& 3) <<< 4)) - 32
                y.[l] <- d * float32 (sbyte sc.[is']) * float32 q1
                y.[l + 32] <- d * float32 (sbyte sc.[is' + 2]) * float32 q2
                y.[l + 64] <- d * float32 (sbyte sc.[is' + 4]) * float32 q3
                y.[l + 96] <- d * float32 (sbyte sc.[is' + 6]) * float32 q4

    /// Element <paramref name="index"/> of a Q8_0 row (the block decoder's arithmetic).
    let elementQ8_0 (row: ReadOnlySpan<byte>) (index: int) : float32 =
        let o = (index >>> 5) * 34
        readHalf row o * float32 (sbyte row.[o + 2 + (index &&& 31)])

    /// Element <paramref name="index"/> of a Q4_K row (the block decoder's arithmetic).
    let elementQ4_K (row: ReadOnlySpan<byte>) (index: int) : float32 =
        let o = (index >>> 8) * 144
        let e = index &&& 255
        let j = e >>> 5
        let struct (sc, m) = scaleMinK4 j (row.Slice(o + 4, 12))
        let q = row.[o + 16 + (j >>> 1) * 32 + (e &&& 31)]
        let nibble = if j &&& 1 = 0 then q &&& 0xFuy else q >>> 4
        readHalf row o * float32 sc * float32 nibble - readHalf row (o + 2) * float32 m

    /// Element <paramref name="index"/> of a Q6_K row (the block decoder's arithmetic).
    let elementQ6_K (row: ReadOnlySpan<byte>) (index: int) : float32 =
        let o = (index >>> 8) * 210
        let e = index &&& 255
        let n = e >>> 7
        let k = (e &&& 127) >>> 5
        let l = e &&& 31
        let ql = o + n * 64
        let h = int row.[o + 128 + n * 32 + l]
        let q =
            match k with
            | 0 -> (int (row.[ql + l] &&& 0xFuy) ||| ((h &&& 3) <<< 4)) - 32
            | 1 -> (int (row.[ql + l + 32] &&& 0xFuy) ||| (((h >>> 2) &&& 3) <<< 4)) - 32
            | 2 -> (int (row.[ql + l] >>> 4) ||| (((h >>> 4) &&& 3) <<< 4)) - 32
            | _ -> (int (row.[ql + l + 32] >>> 4) ||| (((h >>> 6) &&& 3) <<< 4)) - 32
        readHalf row (o + 208) * float32 (sbyte row.[o + 192 + n * 8 + (l >>> 4) + 2 * k]) * float32 q

    /// Decodes element <paramref name="index"/> of a quantized row (Q8_0, Q4_K, Q6_K or a group
    /// format) with the arithmetic of the block decoders, without decoding the rest of its block
    /// (a group format decodes the element's 32-element sub-block).
    let element (dtype: GgmlType) (row: ReadOnlySpan<byte>) (index: int) : float32 =
        match dtype with
        | GgmlType.Q8_0 -> elementQ8_0 row index
        | GgmlType.Q4_K -> elementQ4_K row index
        | GgmlType.Q6_K -> elementQ6_K row index
        | other ->
            match GgmlTypes.groupFormat other with
            | ValueSome f -> GroupDequantize.element f row index
            | ValueNone -> raise (NotSupportedException $"Element decoding of %A{other} is not implemented")

    /// Decodes <paramref name="count"/> consecutive elements starting at a block boundary.
    let decode (dtype: GgmlType) (src: ReadOnlySpan<byte>) (dst: Span<float32>) =
        let count = dst.Length
        match dtype with
        | GgmlType.F32 -> MemoryMarshal.Cast<byte, float32>(src.Slice(0, count * 4)).CopyTo(dst)
        | GgmlType.F16 ->
            let halves = MemoryMarshal.Cast<byte, uint16>(src.Slice(0, count * 2))
            for i in 0 .. count - 1 do dst.[i] <- halfToSingle halves.[i]
        | GgmlType.BF16 ->
            let halves = MemoryMarshal.Cast<byte, uint16>(src.Slice(0, count * 2))
            for i in 0 .. count - 1 do dst.[i] <- bfloat16ToSingle halves.[i]
        | _ ->
            let bs = GgmlTypes.blockSize dtype
            let ts = GgmlTypes.typeSize dtype
            if count % bs <> 0 then invalidArg (nameof dst) $"%d{count} is not a multiple of %d{bs}"
            for b in 0 .. count / bs - 1 do
                let block = src.Slice(b * ts, ts)
                let out = dst.Slice(b * bs, bs)
                match dtype with
                | GgmlType.Q8_0 -> blockQ8_0 block out
                | GgmlType.Q4_0 -> blockQ4_0 block out
                | GgmlType.Q5_0 -> blockQ5_0 block out
                | GgmlType.Q4_K -> blockQ4_K block out
                | GgmlType.Q6_K -> blockQ6_K block out
                | other ->
                    match GgmlTypes.groupFormat other with
                    | ValueSome f -> GroupDequantize.unit f block out
                    | ValueNone -> raise (NotSupportedException $"Decoding %A{other} is not implemented")

    /// Decodes one row of a 2-D tensor (embedding lookup, tests).
    let row (tensor: HostTensor) (rowIndex: int) (dst: Span<float32>) =
        decode tensor.Type (tensor.RowSpan rowIndex) (dst.Slice(0, tensor.Columns))

    /// Decodes a whole tensor.
    let toSingles (tensor: HostTensor) : float32[] =
        let result = Array.zeroCreate<float32> (int tensor.ElementCount)
        decode tensor.Type tensor.Bytes (Span<float32>(result))
        result

/// Load-time format normalisation. Formats without a native kernel are re-encoded losslessly
/// where possible (Q4_0 and Q5_0 -> Q8_0: the values (q - 8) * d and (q - 16) * d are exactly
/// representable with the same d), otherwise widened to F32.
module TensorConversion =

    /// Converts one source row into one output row.
    type private RowConversion = delegate of ReadOnlySpan<byte> * Span<byte> -> unit

    /// Builds a tensor of <paramref name="dtype"/> with <paramref name="tensor"/>'s shape, row by
    /// row (no span over the whole of either): a managed array when it fits one, else unmanaged
    /// memory (NativeStorage, which the caller owns).
    let private rowByRow (tensor: HostTensor) (dtype: GgmlType) (convertRow: RowConversion) =
        let rowBytes = GgmlTypes.rowBytes dtype (int64 tensor.Columns)
        if rowBytes > int64 Int32.MaxValue then
            raise (NotSupportedException $"Tensor '%s{tensor.Name}' would have rows of %d{rowBytes} bytes as %A{dtype}, beyond one span")
        let storage = TensorStorages.allocate (rowBytes * int64 tensor.Rows)
        try
            for r in 0 .. tensor.Rows - 1 do
                convertRow.Invoke(tensor.RowSpan r, TensorStorages.writable storage (int64 r * rowBytes) (int rowBytes))
            HostTensor(tensor.Name, dtype, tensor.Shape, storage)
        with _ ->
            TensorStorages.release storage
            reraise ()

    /// Exact Q4_0 -> Q8_0 re-encoding: 18-byte blocks become 34-byte blocks with the same scale.
    let q4_0ToQ8_0 (tensor: HostTensor) : HostTensor =
        rowByRow tensor GgmlType.Q8_0 (RowConversion(fun source output ->
            for b in 0 .. source.Length / 18 - 1 do
                let s = b * 18
                let d = b * 34
                output.[d] <- source.[s]
                output.[d + 1] <- source.[s + 1]
                for j in 0 .. 15 do
                    let q = source.[s + 2 + j]
                    output.[d + 2 + j] <- byte (sbyte (int (q &&& 0xFuy) - 8))
                    output.[d + 2 + 16 + j] <- byte (sbyte (int (q >>> 4) - 8))))

    /// Exact Q5_0 -> Q8_0 re-encoding: 22-byte blocks (d, qh, qs) become 34-byte blocks with the
    /// same scale, each value (nibble | fifth bit) - 16 in -16 .. 15.
    let q5_0ToQ8_0 (tensor: HostTensor) : HostTensor =
        rowByRow tensor GgmlType.Q8_0 (RowConversion(fun source output ->
            for b in 0 .. source.Length / 22 - 1 do
                let s = b * 22
                let d = b * 34
                output.[d] <- source.[s]
                output.[d + 1] <- source.[s + 1]
                let qh = BinaryPrimitives.ReadUInt32LittleEndian(source.Slice(s + 2))
                for j in 0 .. 15 do
                    let q = int source.[s + 6 + j]
                    let low = (q &&& 0xF) ||| (int ((qh >>> j) &&& 1u) <<< 4)
                    let high = (q >>> 4) ||| (int ((qh >>> (16 + j)) &&& 1u) <<< 4)
                    output.[d + 2 + j] <- byte (sbyte (low - 16))
                    output.[d + 2 + 16 + j] <- byte (sbyte (high - 16))))

    /// Widens to F32 row by row, decoding straight into the new storage.
    let private toF32 (tensor: HostTensor) : HostTensor =
        rowByRow tensor GgmlType.F32 (RowConversion(fun source output ->
            Dequantize.decode tensor.Type source (MemoryMarshal.Cast<byte, float32> output)))

    let toComputeFormat (tensor: HostTensor) : HostTensor =
        if GgmlTypes.isNativeComputeType tensor.Type then tensor
        elif tensor.Type = GgmlType.Q4_0 then q4_0ToQ8_0 tensor
        elif tensor.Type = GgmlType.Q5_0 then q5_0ToQ8_0 tensor
        elif GgmlTypes.isDecodable tensor.Type then toF32 tensor
        else raise (NotSupportedException $"Tensor '%s{tensor.Name}' uses %A{tensor.Type}, which this runtime cannot decode yet")

    /// Vectors consumed element-wise (norm weights, biases, RoPE factors) are always stored as F32.
    let toSingleVector (tensor: HostTensor) : HostTensor =
        if tensor.Type = GgmlType.F32 then tensor else toF32 tensor
