namespace Llama3.Simd

open System
open System.Buffers.Binary
open System.Numerics
open System.Runtime.CompilerServices

/// The weight formats served by one shared engine: each decodes a unit (256 elements, 32 for
/// IQ4_NL, Q4_1 and Q5_1) into groups of 16 int8 values q with a float scale s and offset o per
/// group, the element being s * q + o with the bits of the format's reference decoder. Layouts
/// (little-endian, ggml-common.h):
///   Q2_K    : { u8 scales[16]; u8 qs[64]; f16 d; f16 dmin }                         84 B / 256
///   Q3_K    : { u8 hmask[32]; u8 qs[64]; u8 scales[12]; f16 d }                     110 B / 256
///   Q5_K    : { f16 d; f16 dmin; u8 scales[12]; u8 qh[32]; u8 qs[128] }             176 B / 256
///   IQ4_NL  : { f16 d; u8 qs[16] }                                                   18 B / 32
///   IQ4_XS  : { f16 d; u16 scales_h; u8 scales_l[4]; u8 qs[128] }                   136 B / 256
///   IQ2_XXS : { f16 d; u16 qs[32] }                                                  66 B / 256
///   IQ2_XS  : { f16 d; u16 qs[32]; u8 scales[8] }                                    74 B / 256
///   IQ2_S   : { f16 d; u8 qs[64]; u8 qh[8]; u8 scales[8] }                           82 B / 256
///   IQ3_XXS : { f16 d; u8 qs[96] }                                                   98 B / 256
///   IQ3_S   : { f16 d; u8 qs[64]; u8 qh[8]; u8 signs[32]; u8 scales[4] }            110 B / 256
///   IQ1_S   : { f16 d; u8 qs[32]; u16 qh[8] }                                        50 B / 256
///   IQ1_M   : { u8 qs[32]; u8 qh[16]; u8 scales[8] }                                 56 B / 256
///   Q4_1    : { f16 d; f16 m; u8 qs[16] }                                            20 B / 32
///   Q5_1    : { f16 d; f16 m; u32 qh; u8 qs[16] }                                    24 B / 32
type GroupFormat =
    | Q2_K = 0
    | Q3_K = 1
    | Q5_K = 2
    | IQ4_NL = 3
    | IQ4_XS = 4
    | IQ2_XXS = 5
    | IQ2_XS = 6
    | IQ2_S = 7
    | IQ3_XXS = 8
    | IQ3_S = 9
    | IQ1_S = 10
    | IQ1_M = 11
    | Q4_1 = 12
    | Q5_1 = 13

/// The decoding of the group formats (see <see cref="GroupFormat"/>). The values q fit int8 and
/// are integers: the IQ1 formats' shift of 1/8 is folded in (q = 8 * g +- 1, s = dl / 8, exact), so
/// every element is one product s * q (plus o for the formats with mins: Q2_K, Q5_K, Q4_1, Q5_1).
module GroupFormats =

    /// Elements per group: one scale and one offset each.
    [<Literal>]
    let GroupSize = 16

    /// Groups of the largest unit (256 elements).
    [<Literal>]
    let MaxGroups = 16

    /// Elements per unit (the format's block or super-block).
    let unitElements (f: GroupFormat) =
        match f with
        | GroupFormat.IQ4_NL | GroupFormat.Q4_1 | GroupFormat.Q5_1 -> 32
        | _ -> 256

    /// Bytes per unit.
    let unitBytes (f: GroupFormat) =
        match f with
        | GroupFormat.Q2_K -> 84
        | GroupFormat.Q3_K -> 110
        | GroupFormat.Q5_K -> 176
        | GroupFormat.IQ4_NL -> 18
        | GroupFormat.IQ4_XS -> 136
        | GroupFormat.IQ2_XXS -> 66
        | GroupFormat.IQ2_XS -> 74
        | GroupFormat.IQ2_S -> 82
        | GroupFormat.IQ3_XXS -> 98
        | GroupFormat.IQ3_S -> 110
        | GroupFormat.IQ1_S -> 50
        | GroupFormat.IQ1_M -> 56
        | GroupFormat.Q4_1 -> 20
        | GroupFormat.Q5_1 -> 24
        | other -> raise (ArgumentOutOfRangeException(nameof f, other, "Not a group format"))

    /// Whether the format's groups have offsets (mins): the dot then adds o * sum(x) per group.
    let hasOffsets (f: GroupFormat) =
        match f with
        | GroupFormat.Q2_K | GroupFormat.Q5_K | GroupFormat.Q4_1 | GroupFormat.Q5_1 -> true
        | _ -> false

    /// One grid point per entry, its bytes as elements (entry e at [e * width, e * width + width)).
    let private expand (width: int) (entries: uint64[]) =
        Array.init (entries.Length * width) (fun i -> sbyte (byte (entries.[i / width] >>> (8 * (i % width)))))

    let private iq2xxs = expand 8 IqGridData.Iq2xxs
    let private iq2xs = expand 8 IqGridData.Iq2xs
    let private iq2s = expand 8 IqGridData.Iq2s
    let private iq3xxs = expand 4 (Array.map uint64 IqGridData.Iq3xxs)
    let private iq3s = expand 4 (Array.map uint64 IqGridData.Iq3s)
    let private iq1s = expand 8 IqGridData.Iq1s

    /// The 8 signs of a 7-bit code: the code plus an eighth bit that makes the count of set bits
    /// even (ksigns_iq2xs; bit j set: element j is negative).
    let signsOf (code: int) = (code &&& 127) ||| ((BitOperations.PopCount(uint32 (code &&& 127)) &&& 1) <<< 7)

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let private half (unit: ReadOnlySpan<byte>) (at: int) = HalfLanes.scalar (BinaryPrimitives.ReadUInt16LittleEndian(unit.Slice at))

    /// v negated when bit <paramref name="bit"/> of <paramref name="signs"/> is set (branchless).
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let private signed (v: sbyte) (signs: int) (bit: int) =
        let m = -((signs >>> bit) &&& 1)
        sbyte ((int v ^^^ m) - m)

    /// Eight grid magnitudes from <paramref name="grid"/> entry <paramref name="index"/>, signed by
    /// the low byte of <paramref name="signs"/>, into q[at .. at + 7].
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let private grid8 (grid: sbyte[]) (index: int) (signs: int) (q: Span<sbyte>) (at: int) =
        let g = index * 8
        for j in 0 .. 7 do q.[at + j] <- signed grid.[g + j] signs j

    /// Four grid magnitudes (IQ3 entries are 4 wide), signed by bits first .. first + 3.
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let private grid4 (grid: sbyte[]) (index: int) (signs: int) (first: int) (q: Span<sbyte>) (at: int) =
        let g = index * 4
        for j in 0 .. 3 do q.[at + j] <- signed grid.[g + j] signs (first + j)

    /// Eight IQ1 points of entry <paramref name="index"/> shifted by +-1/8, times 8.
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let private iq1Points (index: int) (negativeShift: bool) (q: Span<sbyte>) (at: int) =
        let g = index * 8
        let shift = if negativeShift then -1 else 1
        for j in 0 .. 7 do q.[at + j] <- sbyte (8 * int iq1s.[g + j] + shift)

    /// The Q3_K scale of group g (6 bits, from 12 bytes), minus 32.
    let q3Scale (scales: ReadOnlySpan<byte>) (g: int) =
        let b = g &&& 3
        let part = g >>> 2
        let low =
            match part with
            | 0 -> int scales.[b] &&& 0xF
            | 1 -> int scales.[4 + b] &&& 0xF
            | 2 -> int scales.[b] >>> 4
            | _ -> int scales.[4 + b] >>> 4
        (low ||| (((int scales.[8 + b] >>> (2 * part)) &&& 3) <<< 4)) - 32

    /// Decodes one unit of <paramref name="f"/>: q[0 .. unitElements - 1], and per group g
    /// scale[g] and (for formats with offsets) offset[g].
    let unpack (f: GroupFormat) (unit: ReadOnlySpan<byte>) (q: Span<sbyte>) (scale: Span<float32>) (offset: Span<float32>) =
        if unit.Length < unitBytes f || q.Length < unitElements f || scale.Length < unitElements f / GroupSize
           || (hasOffsets f && offset.Length < unitElements f / GroupSize) then
            raise (ArgumentException $"A %A{f} unit needs %d{unitBytes f} bytes, %d{unitElements f} values and %d{unitElements f / GroupSize} scales")
        match f with
        | GroupFormat.Q2_K ->
            let d = half unit 80
            let dmin = half unit 82
            for n in 0 .. 1 do
                for j in 0 .. 3 do
                    for h in 0 .. 1 do
                        let g = 8 * n + 2 * j + h
                        let sc = int unit.[g]
                        scale.[g] <- d * float32 (sc &&& 0xF)
                        offset.[g] <- -(dmin * float32 (sc >>> 4))
                        let src = 16 + 32 * n + 16 * h
                        for l in 0 .. 15 do q.[16 * g + l] <- sbyte ((int unit.[src + l] >>> (2 * j)) &&& 3)
        | GroupFormat.Q3_K ->
            let d = half unit 108
            let scales = unit.Slice(96, 12)
            for n in 0 .. 1 do
                for j in 0 .. 3 do
                    let mask = 1 <<< (4 * n + j)
                    for h in 0 .. 1 do
                        let g = 8 * n + 2 * j + h
                        scale.[g] <- d * float32 (q3Scale scales g)
                        let src = 32 + 32 * n + 16 * h
                        for l in 0 .. 15 do
                            let low = (int unit.[src + l] >>> (2 * j)) &&& 3
                            // 4 subtracted when the high bit is clear: (bit - 1) &&& 4.
                            let high = (if int unit.[16 * h + l] &&& mask <> 0 then 1 else 0) - 1
                            q.[16 * g + l] <- sbyte (low - (high &&& 4))
        | GroupFormat.Q5_K ->
            let d = half unit 0
            let dmin = half unit 2
            let scales = unit.Slice(4, 12)
            for j in 0 .. 3 do
                let struct (sc0, m0) = Q4KScales.scaleMin (2 * j) scales
                let struct (sc1, m1) = Q4KScales.scaleMin (2 * j + 1) scales
                let s0 = d * float32 sc0
                let s1 = d * float32 sc1
                let o0 = -(dmin * float32 m0)
                let o1 = -(dmin * float32 m1)
                scale.[4 * j] <- s0
                scale.[4 * j + 1] <- s0
                scale.[4 * j + 2] <- s1
                scale.[4 * j + 3] <- s1
                offset.[4 * j] <- o0
                offset.[4 * j + 1] <- o0
                offset.[4 * j + 2] <- o1
                offset.[4 * j + 3] <- o1
                for l in 0 .. 31 do
                    let ql = int unit.[48 + 32 * j + l]
                    let qh = int unit.[16 + l]
                    q.[64 * j + l] <- sbyte ((ql &&& 0xF) ||| (((qh >>> (2 * j)) &&& 1) <<< 4))
                    q.[64 * j + 32 + l] <- sbyte ((ql >>> 4) ||| (((qh >>> (2 * j + 1)) &&& 1) <<< 4))
        | GroupFormat.IQ4_NL ->
            let d = half unit 0
            scale.[0] <- d
            scale.[1] <- d
            let kv = IqGridData.Iq4nl
            for l in 0 .. 15 do
                let b = int unit.[2 + l]
                q.[l] <- kv.[b &&& 0xF]
                q.[16 + l] <- kv.[b >>> 4]
        | GroupFormat.IQ4_XS ->
            let d = half unit 0
            let high = int (BinaryPrimitives.ReadUInt16LittleEndian(unit.Slice 2))
            let kv = IqGridData.Iq4nl
            for ib in 0 .. 7 do
                let ls = ((int unit.[4 + ib / 2] >>> (4 * (ib % 2))) &&& 0xF) ||| (((high >>> (2 * ib)) &&& 3) <<< 4)
                let dl = d * float32 (ls - 32)
                scale.[2 * ib] <- dl
                scale.[2 * ib + 1] <- dl
                for l in 0 .. 15 do
                    let b = int unit.[8 + 16 * ib + l]
                    q.[32 * ib + l] <- kv.[b &&& 0xF]
                    q.[32 * ib + 16 + l] <- kv.[b >>> 4]
        | GroupFormat.IQ2_XXS ->
            let d = half unit 0
            for ib in 0 .. 7 do
                let at = 2 + 8 * ib
                let aux1 = BinaryPrimitives.ReadUInt32LittleEndian(unit.Slice(at + 4))
                let db = d * (0.5f + float32 (aux1 >>> 28)) * 0.25f
                scale.[2 * ib] <- db
                scale.[2 * ib + 1] <- db
                for l in 0 .. 3 do
                    grid8 iq2xxs (int unit.[at + l]) (signsOf (int (aux1 >>> (7 * l)))) q (32 * ib + 8 * l)
        | GroupFormat.IQ2_XS ->
            let d = half unit 0
            for ib in 0 .. 7 do
                let sc = int unit.[66 + ib]
                scale.[2 * ib] <- d * (0.5f + float32 (sc &&& 0xF)) * 0.25f
                scale.[2 * ib + 1] <- d * (0.5f + float32 (sc >>> 4)) * 0.25f
                for l in 0 .. 3 do
                    let v = int (BinaryPrimitives.ReadUInt16LittleEndian(unit.Slice(2 + 2 * (4 * ib + l))))
                    grid8 iq2xs (v &&& 511) (signsOf (v >>> 9)) q (32 * ib + 8 * l)
        | GroupFormat.IQ2_S ->
            let d = half unit 0
            for ib in 0 .. 7 do
                let sc = int unit.[74 + ib]
                scale.[2 * ib] <- d * (0.5f + float32 (sc &&& 0xF)) * 0.25f
                scale.[2 * ib + 1] <- d * (0.5f + float32 (sc >>> 4)) * 0.25f
                let qh = int unit.[66 + ib]
                for l in 0 .. 3 do
                    let index = int unit.[2 + 4 * ib + l] ||| ((qh <<< (8 - 2 * l)) &&& 0x300)
                    grid8 iq2s index (int unit.[34 + 4 * ib + l]) q (32 * ib + 8 * l)
        | GroupFormat.IQ3_XXS ->
            let d = half unit 0
            for ib in 0 .. 7 do
                let aux = BinaryPrimitives.ReadUInt32LittleEndian(unit.Slice(66 + 4 * ib))
                let db = d * (0.5f + float32 (aux >>> 28)) * 0.5f
                scale.[2 * ib] <- db
                scale.[2 * ib + 1] <- db
                for l in 0 .. 3 do
                    let signs = signsOf (int (aux >>> (7 * l)))
                    let at = 32 * ib + 8 * l
                    grid4 iq3xxs (int unit.[2 + 8 * ib + 2 * l]) signs 0 q at
                    grid4 iq3xxs (int unit.[2 + 8 * ib + 2 * l + 1]) signs 4 q (at + 4)
        | GroupFormat.IQ3_S ->
            let d = half unit 0
            for ib in 0 .. 7 do
                let sc = int unit.[106 + ib / 2]
                let db = d * float32 (1 + 2 * ((sc >>> (4 * (ib % 2))) &&& 0xF))
                scale.[2 * ib] <- db
                scale.[2 * ib + 1] <- db
                let qh = int unit.[66 + ib]
                for l in 0 .. 3 do
                    let signs = int unit.[74 + 4 * ib + l]
                    let at = 32 * ib + 8 * l
                    let i1 = int unit.[2 + 8 * ib + 2 * l] ||| ((qh <<< (8 - 2 * l)) &&& 256)
                    let i2 = int unit.[2 + 8 * ib + 2 * l + 1] ||| ((qh <<< (7 - 2 * l)) &&& 256)
                    grid4 iq3s i1 signs 0 q at
                    grid4 iq3s i2 signs 4 q (at + 4)
        | GroupFormat.IQ1_S ->
            let d = half unit 0
            for ib in 0 .. 7 do
                let h = int (BinaryPrimitives.ReadUInt16LittleEndian(unit.Slice(34 + 2 * ib)))
                let s = d * float32 (2 * ((h >>> 12) &&& 7) + 1) * 0.125f
                scale.[2 * ib] <- s
                scale.[2 * ib + 1] <- s
                let negative = h &&& 0x8000 <> 0
                for l in 0 .. 3 do
                    iq1Points (int unit.[2 + 4 * ib + l] ||| (((h >>> (3 * l)) &&& 7) <<< 8)) negative q (32 * ib + 8 * l)
        | GroupFormat.IQ1_M ->
            let sc0 = int (BinaryPrimitives.ReadUInt16LittleEndian(unit.Slice 48))
            let sc1 = int (BinaryPrimitives.ReadUInt16LittleEndian(unit.Slice 50))
            let sc2 = int (BinaryPrimitives.ReadUInt16LittleEndian(unit.Slice 52))
            let sc3 = int (BinaryPrimitives.ReadUInt16LittleEndian(unit.Slice 54))
            // The super-block scale is an f16 spread over the top nibbles of the four scale words.
            let d = HalfLanes.scalar (uint16 ((sc0 >>> 12) ||| ((sc1 >>> 8) &&& 0x00F0) ||| ((sc2 >>> 4) &&& 0x0F00) ||| (sc3 &&& 0xF000)))
            for ib in 0 .. 7 do
                let s = int (BinaryPrimitives.ReadUInt16LittleEndian(unit.Slice(48 + 2 * (ib / 2))))
                scale.[2 * ib] <- d * float32 (2 * ((s >>> (6 * (ib % 2))) &&& 7) + 1) * 0.125f
                scale.[2 * ib + 1] <- d * float32 (2 * ((s >>> (6 * (ib % 2) + 3)) &&& 7) + 1) * 0.125f
                let qh0 = int unit.[32 + 2 * ib]
                let qh1 = int unit.[32 + 2 * ib + 1]
                let qs = 4 * ib
                iq1Points (int unit.[qs] ||| ((qh0 <<< 8) &&& 0x700)) (qh0 &&& 0x08 <> 0) q (32 * ib)
                iq1Points (int unit.[qs + 1] ||| ((qh0 <<< 4) &&& 0x700)) (qh0 &&& 0x80 <> 0) q (32 * ib + 8)
                iq1Points (int unit.[qs + 2] ||| ((qh1 <<< 8) &&& 0x700)) (qh1 &&& 0x08 <> 0) q (32 * ib + 16)
                iq1Points (int unit.[qs + 3] ||| ((qh1 <<< 4) &&& 0x700)) (qh1 &&& 0x80 <> 0) q (32 * ib + 24)
        | GroupFormat.Q4_1 ->
            // Low nibbles are elements 0 .. 15, high nibbles 16 .. 31; each is q * d + m.
            let d = half unit 0
            let m = half unit 2
            scale.[0] <- d
            scale.[1] <- d
            offset.[0] <- m
            offset.[1] <- m
            for l in 0 .. 15 do
                let b = int unit.[4 + l]
                q.[l] <- sbyte (b &&& 0xF)
                q.[16 + l] <- sbyte (b >>> 4)
        | GroupFormat.Q5_1 ->
            // As Q4_1, with a fifth bit per element: bit l of qh for element l, bit 16 + l for 16 + l.
            let d = half unit 0
            let m = half unit 2
            let qh = int (BinaryPrimitives.ReadUInt32LittleEndian(unit.Slice 4))
            scale.[0] <- d
            scale.[1] <- d
            offset.[0] <- m
            offset.[1] <- m
            for l in 0 .. 15 do
                let b = int unit.[8 + l]
                q.[l] <- sbyte ((b &&& 0xF) ||| (((qh >>> l) &&& 1) <<< 4))
                q.[16 + l] <- sbyte ((b >>> 4) ||| (((qh >>> (16 + l)) &&& 1) <<< 4))
        | other -> raise (ArgumentOutOfRangeException(nameof f, other, "Not a group format"))
