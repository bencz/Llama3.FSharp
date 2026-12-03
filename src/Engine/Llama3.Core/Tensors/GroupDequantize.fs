namespace Llama3.Core

open System
open System.Buffers.Binary
open Llama3.Simd

/// Reference decoders of the group formats (Llama3.Simd.GroupFormat), scalar and exact: each
/// follows the format's published dequantization step by step, with the same float operations in
/// the same order, independently of the engine's unpacking (GroupFormats.unpack), which the tests
/// hold to these bits. Also one element at a time, for the outliers' correction.
module GroupDequantize =

    let private half (src: ReadOnlySpan<byte>) (at: int) = Numerics.halfToSingle (BinaryPrimitives.ReadUInt16LittleEndian(src.Slice at))

    /// Byte j of grid entry e (the entries pack their bytes little-endian).
    let private gridByte (grid: uint64[]) (e: int) (j: int) = byte (grid.[e] >>> (8 * j))
    let private gridByte32 (grid: uint32[]) (e: int) (j: int) = byte (grid.[e] >>> (8 * j))

    /// ksigns_iq2xs: the 7-bit code with an eighth bit making the count of set bits even.
    let private ksigns (code: int) =
        let c = code &&& 127
        let mutable parity = 0
        for b in 0 .. 6 do parity <- parity ^^^ ((c >>> b) &&& 1)
        c ||| (parity <<< 7)

    let private sign (signs: int) (bit: int) = if signs &&& (1 <<< bit) <> 0 then -1.0f else 1.0f

    /// Q3_K scale i, as the 12 bytes are unpacked word by word (four words of four 6-bit scales).
    let private q3Scale (src: ReadOnlySpan<byte>) (i: int) =
        let a0 = BinaryPrimitives.ReadUInt32LittleEndian(src.Slice 96)
        let a1 = BinaryPrimitives.ReadUInt32LittleEndian(src.Slice 100)
        let tmp = BinaryPrimitives.ReadUInt32LittleEndian(src.Slice 104)
        let word =
            match i / 4 with
            | 0 -> (a0 &&& 0x0f0f0f0fu) ||| (((tmp >>> 0) &&& 0x03030303u) <<< 4)
            | 1 -> (a1 &&& 0x0f0f0f0fu) ||| (((tmp >>> 2) &&& 0x03030303u) <<< 4)
            | 2 -> ((a0 >>> 4) &&& 0x0f0f0f0fu) ||| (((tmp >>> 4) &&& 0x03030303u) <<< 4)
            | _ -> ((a1 >>> 4) &&& 0x0f0f0f0fu) ||| (((tmp >>> 6) &&& 0x03030303u) <<< 4)
        int (byte (word >>> (8 * (i % 4)))) - 32

    /// The IQ1_M super-block scale: an f16 spread over the top nibbles of the four scale words.
    let private iq1mScale (src: ReadOnlySpan<byte>) =
        let sc0 = int (BinaryPrimitives.ReadUInt16LittleEndian(src.Slice 48))
        let sc1 = int (BinaryPrimitives.ReadUInt16LittleEndian(src.Slice 50))
        let sc2 = int (BinaryPrimitives.ReadUInt16LittleEndian(src.Slice 52))
        let sc3 = int (BinaryPrimitives.ReadUInt16LittleEndian(src.Slice 54))
        Numerics.halfToSingle (uint16 ((sc0 >>> 12) ||| ((sc1 >>> 8) &&& 0x00F0) ||| ((sc2 >>> 4) &&& 0x0F00) ||| (sc3 &&& 0xF000)))

    /// The IQ1 grids' shift (IQ1S_DELTA and IQ1M_DELTA).
    let private iq1Delta = 0.125f

    /// Elements [32k, 32k + 32) of one unit of <paramref name="f"/> (k = 0 for IQ4_NL, Q4_1 and
    /// Q5_1, whose unit is 32 elements; 0 .. 7 otherwise) into dst[0 .. 31].
    let subBlock (f: GroupFormat) (src: ReadOnlySpan<byte>) (k: int) (dst: Span<float32>) =
        match f with
        | GroupFormat.Q2_K ->
            // Elements 128n + 32j + 16part + l: bits 2j of qs[32n + 16part + l], scale byte 8n + 2j + part.
            let d = half src 80
            let dmin = half src 82
            let n = k / 4
            let j = k % 4
            for part in 0 .. 1 do
                let sc = int src.[8 * n + 2 * j + part]
                let dl = d * float32 (sc &&& 0xF)
                let ml = dmin * float32 (sc >>> 4)
                for l in 0 .. 15 do
                    dst.[16 * part + l] <- dl * float32 ((int src.[16 + 32 * n + 16 * part + l] >>> (2 * j)) &&& 3) - ml
        | GroupFormat.Q3_K ->
            // As Q2_K, minus 4 where bit 4n + j of hmask[16part + l] is clear; signed 6-bit scales.
            let d = half src 108
            let n = k / 4
            let j = k % 4
            let m = 1 <<< (4 * n + j)
            for part in 0 .. 1 do
                let dl = d * float32 (q3Scale src (8 * n + 2 * j + part))
                for l in 0 .. 15 do
                    let low = (int src.[32 + 32 * n + 16 * part + l] >>> (2 * j)) &&& 3
                    let high = if int src.[16 * part + l] &&& m <> 0 then 0 else 4
                    dst.[16 * part + l] <- dl * float32 (low - high)
        | GroupFormat.Q5_K ->
            // Chunk k / 2 of 64: low nibbles then high nibbles, plus 16 for bit k of qh[l].
            let d = half src 0
            let dmin = half src 2
            // get_scale_min_k4, written out here so the reference shares no code with the engine.
            let scales = src.Slice(4, 12)
            let sc = if k < 4 then int scales.[k] &&& 63 else (int scales.[k + 4] &&& 0xF) ||| ((int scales.[k - 4] >>> 6) <<< 4)
            let m = if k < 4 then int scales.[k + 4] &&& 63 else (int scales.[k + 4] >>> 4) ||| ((int scales.[k] >>> 6) <<< 4)
            let dl = d * float32 sc
            let ml = dmin * float32 m
            let shift = if k % 2 = 0 then 0 else 4
            for l in 0 .. 31 do
                let ql = (int src.[48 + 32 * (k / 2) + l] >>> shift) &&& 0xF
                dst.[l] <- dl * float32 (ql + (if int src.[16 + l] &&& (1 <<< k) <> 0 then 16 else 0)) - ml
        | GroupFormat.IQ4_NL ->
            let d = half src 0
            for j in 0 .. 15 do
                dst.[j] <- d * float32 IqGridData.Iq4nl.[int src.[2 + j] &&& 0xF]
                dst.[j + 16] <- d * float32 IqGridData.Iq4nl.[int src.[2 + j] >>> 4]
        | GroupFormat.IQ4_XS ->
            let d = half src 0
            let scalesH = int (BinaryPrimitives.ReadUInt16LittleEndian(src.Slice 2))
            let ls = ((int src.[4 + k / 2] >>> (4 * (k % 2))) &&& 0xF) ||| (((scalesH >>> (2 * k)) &&& 3) <<< 4)
            let dl = d * float32 (ls - 32)
            for j in 0 .. 15 do
                let b = int src.[8 + 16 * k + j]
                dst.[j] <- dl * float32 IqGridData.Iq4nl.[b &&& 0xF]
                dst.[16 + j] <- dl * float32 IqGridData.Iq4nl.[b >>> 4]
        | GroupFormat.IQ2_XXS ->
            let d = half src 0
            let aux1 = BinaryPrimitives.ReadUInt32LittleEndian(src.Slice(2 + 8 * k + 4))
            let db = d * (0.5f + float32 (aux1 >>> 28)) * 0.25f
            for l in 0 .. 3 do
                let e = int src.[2 + 8 * k + l]
                let signs = ksigns (int (aux1 >>> (7 * l)))
                for j in 0 .. 7 do
                    dst.[8 * l + j] <- db * float32 (gridByte IqGridData.Iq2xxs e j) * sign signs j
        | GroupFormat.IQ2_XS ->
            let d = half src 0
            let sc = int src.[66 + k]
            let db0 = d * (0.5f + float32 (sc &&& 0xF)) * 0.25f
            let db1 = d * (0.5f + float32 (sc >>> 4)) * 0.25f
            for l in 0 .. 3 do
                let v = int (BinaryPrimitives.ReadUInt16LittleEndian(src.Slice(2 + 2 * (4 * k + l))))
                let signs = ksigns (v >>> 9)
                let db = if l < 2 then db0 else db1
                for j in 0 .. 7 do
                    dst.[8 * l + j] <- db * float32 (gridByte IqGridData.Iq2xs (v &&& 511) j) * sign signs j
        | GroupFormat.IQ2_S ->
            let d = half src 0
            let sc = int src.[74 + k]
            let db0 = d * (0.5f + float32 (sc &&& 0xF)) * 0.25f
            let db1 = d * (0.5f + float32 (sc >>> 4)) * 0.25f
            let qh = int src.[66 + k]
            for l in 0 .. 3 do
                let e = int src.[2 + 4 * k + l] ||| ((qh <<< (8 - 2 * l)) &&& 0x300)
                let signs = int src.[34 + 4 * k + l]
                let db = if l < 2 then db0 else db1
                for j in 0 .. 7 do
                    dst.[8 * l + j] <- db * float32 (gridByte IqGridData.Iq2s e j) * sign signs j
        | GroupFormat.IQ3_XXS ->
            let d = half src 0
            let aux = BinaryPrimitives.ReadUInt32LittleEndian(src.Slice(66 + 4 * k))
            let db = d * (0.5f + float32 (aux >>> 28)) * 0.5f
            for l in 0 .. 3 do
                let signs = ksigns (int (aux >>> (7 * l)))
                let g1 = int src.[2 + 8 * k + 2 * l]
                let g2 = int src.[2 + 8 * k + 2 * l + 1]
                for j in 0 .. 3 do
                    dst.[8 * l + j] <- db * float32 (gridByte32 IqGridData.Iq3xxs g1 j) * sign signs j
                    dst.[8 * l + 4 + j] <- db * float32 (gridByte32 IqGridData.Iq3xxs g2 j) * sign signs (j + 4)
        | GroupFormat.IQ3_S ->
            let d = half src 0
            let db = d * float32 (1 + 2 * ((int src.[106 + k / 2] >>> (4 * (k % 2))) &&& 0xF))
            let qh = int src.[66 + k]
            for l in 0 .. 3 do
                let signs = int src.[74 + 4 * k + l]
                let g1 = int src.[2 + 8 * k + 2 * l] ||| ((qh <<< (8 - 2 * l)) &&& 256)
                let g2 = int src.[2 + 8 * k + 2 * l + 1] ||| ((qh <<< (7 - 2 * l)) &&& 256)
                for j in 0 .. 3 do
                    dst.[8 * l + j] <- db * float32 (gridByte32 IqGridData.Iq3s g1 j) * sign signs j
                    dst.[8 * l + 4 + j] <- db * float32 (gridByte32 IqGridData.Iq3s g2 j) * sign signs (j + 4)
        | GroupFormat.IQ1_S ->
            let d = half src 0
            let h = int (BinaryPrimitives.ReadUInt16LittleEndian(src.Slice(34 + 2 * k)))
            let dl = d * float32 (2 * ((h >>> 12) &&& 7) + 1)
            let delta = if h &&& 0x8000 <> 0 then -iq1Delta else iq1Delta
            for l in 0 .. 3 do
                let e = int src.[2 + 4 * k + l] ||| (((h >>> (3 * l)) &&& 7) <<< 8)
                for j in 0 .. 7 do
                    dst.[8 * l + j] <- dl * (float32 (sbyte (gridByte IqGridData.Iq1s e j)) + delta)
        | GroupFormat.IQ1_M ->
            let d = iq1mScale src
            let s = int (BinaryPrimitives.ReadUInt16LittleEndian(src.Slice(48 + 2 * (k / 2))))
            let dl1 = d * float32 (2 * ((s >>> (6 * (k % 2))) &&& 7) + 1)
            let dl2 = d * float32 (2 * ((s >>> (6 * (k % 2) + 3)) &&& 7) + 1)
            for l in 0 .. 3 do
                // Entry l: qs[4k + l] and three bits of qh[2k + l / 2] (low nibble for even l, high
                // for odd), whose fourth bit picks the shift's sign.
                let qh = int src.[32 + 2 * k + l / 2] >>> (4 * (l % 2))
                let e = int src.[4 * k + l] ||| ((qh &&& 7) <<< 8)
                let delta = if qh &&& 8 <> 0 then -iq1Delta else iq1Delta
                let dl = if l < 2 then dl1 else dl2
                for j in 0 .. 7 do
                    dst.[8 * l + j] <- dl * (float32 (sbyte (gridByte IqGridData.Iq1s e j)) + delta)
        | GroupFormat.Q4_1 ->
            // dequantize_row_q4_1: x0 * d + m, x0 the low nibble of qs[j] for j and the high one
            // for j + 16.
            let d = half src 0
            let m = half src 2
            for j in 0 .. 15 do
                dst.[j] <- float32 (int src.[4 + j] &&& 0xF) * d + m
                dst.[j + 16] <- float32 (int src.[4 + j] >>> 4) * d + m
        | GroupFormat.Q5_1 ->
            // dequantize_row_q5_1: the fifth bit of element j is bit j of qh, of j + 16 bit j + 16.
            let d = half src 0
            let m = half src 2
            let qh = BinaryPrimitives.ReadUInt32LittleEndian(src.Slice 4)
            for j in 0 .. 15 do
                let h0 = int ((qh >>> j) <<< 4) &&& 0x10
                let h1 = int (qh >>> (j + 12)) &&& 0x10
                dst.[j] <- float32 ((int src.[8 + j] &&& 0xF) ||| h0) * d + m
                dst.[j + 16] <- float32 ((int src.[8 + j] >>> 4) ||| h1) * d + m
        | other -> raise (ArgumentOutOfRangeException(nameof f, other, "Not a group format"))

    /// Decodes one unit (GroupFormats.unitElements elements) of <paramref name="f"/>.
    let unit (f: GroupFormat) (src: ReadOnlySpan<byte>) (dst: Span<float32>) =
        for k in 0 .. GroupFormats.unitElements f / 32 - 1 do
            subBlock f src k (dst.Slice(32 * k, 32))

    /// Per-thread buffer of one sub-block (element decoding).
    [<AbstractClass; Sealed>]
    type private Scratch private () =
        [<ThreadStatic; DefaultValue>]
        static val mutable private values: float32[]

        static member Get() =
            if isNull Scratch.values then Scratch.values <- Array.zeroCreate 32
            Scratch.values

    /// Element <paramref name="index"/> of a row of <paramref name="f"/>: its sub-block of 32 is
    /// decoded with the block decoder's arithmetic.
    let element (f: GroupFormat) (row: ReadOnlySpan<byte>) (index: int) : float32 =
        let elements = GroupFormats.unitElements f
        let bytes = GroupFormats.unitBytes f
        let values = Scratch.Get()
        subBlock f (row.Slice((index / elements) * bytes, bytes)) ((index % elements) / 32) (Span values)
        values.[index &&& 31]
