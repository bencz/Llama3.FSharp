namespace Llama3.Backend.Cuda

open ILGPU

/// Matrix-vector products of the group formats (Llama3.Simd.GroupFormat) in their device layouts
/// (GpuLayout): every lane decodes pieces of 8 elements (one per 32 lanes of a 256-element unit,
/// eight 32-element IQ4_NL, Q4_1 or Q5_1 blocks per 32 lanes) and adds scale * sum(q * x) plus, with offsets,
/// offset * sum(x); the warp reduces the lanes. The IQ lattices and the IQ4 values are one table
/// of words (<see cref="GroupKernels.GridWords"/>) uploaded once per device. Launch shape and x
/// staging are the word kernels' (MatVecKernels).
[<RequireQualifiedAccess>]
module GroupKernels =

    // Word offsets of the tables in the grid buffer (entries packed little-endian, as in
    // IqGridData: eight bytes for IQ2 and IQ1 points, four for IQ3, sixteen IQ4 values).
    [<Literal>]
    let GridKValues = 0
    [<Literal>]
    let GridIq2xxs = 4
    [<Literal>]
    let GridIq2xs = 516
    [<Literal>]
    let GridIq2s = 1540
    [<Literal>]
    let GridIq3xxs = 3588
    [<Literal>]
    let GridIq3s = 3844
    [<Literal>]
    let GridIq1s = 4356
    /// Words of the grid buffer.
    [<Literal>]
    let GridWords = 8452

    /// Byte b of the unit at word o.
    let byteAt (r: ArrayView<uint32>) (o: int) (b: int) = int ((r.[o + (b >>> 2)] >>> (8 * (b &&& 3))) &&& 0xFFu)

    /// The little-endian u16 at an even byte b of the unit at word o.
    let u16At (r: ArrayView<uint32>) (o: int) (b: int) = int ((r.[o + (b >>> 2)] >>> (8 * (b &&& 3))) &&& 0xFFFFu)

    /// v negated when bit <paramref name="bit"/> of <paramref name="signs"/> is set (branchless).
    let signed (v: int) (signs: int) (bit: int) =
        let m = -((signs >>> bit) &&& 1)
        (v ^^^ m) - m

    /// ksigns_iq2xs: the 7-bit code plus an eighth bit making the count of set bits even.
    let ksigns (code: int) =
        let c = code &&& 127
        let mutable p = c ^^^ (c >>> 4)
        p <- p ^^^ (p >>> 2)
        p <- p ^^^ (p >>> 1)
        c ||| ((p &&& 1) <<< 7)

    /// Byte j (0 .. 7) of the 8-byte grid entry e of the table at word t.
    let grid8 (grids: ArrayView<uint32>) (t: int) (e: int) (j: int) = int ((grids.[t + 2 * e + (j >>> 2)] >>> (8 * (j &&& 3))) &&& 0xFFu)

    /// The IQ4 value of a 4-bit code (signed).
    let kvalue (grids: ArrayView<uint32>) (code: int) = (int (grids.[GridKValues + (code >>> 2)] <<< (24 - 8 * (code &&& 3)))) >>> 24

    /// sum over j of signed(grid8 e j) * x[e0 + j].
    let gridDot8 (grids: ArrayView<uint32>) (t: int) (e: int) (signs: int) (x: ArrayView<float32>) (e0: int) =
        let mutable s = 0.0f
        for j in 0 .. 7 do
            s <- s + float32 (signed (grid8 grids t e j) signs j) * x.[e0 + j]
        s

    /// Four signed IQ3 magnitudes of entry e (one word), signs from bit <paramref name="first"/>.
    let gridDot4 (grids: ArrayView<uint32>) (t: int) (e: int) (signs: int) (first: int) (x: ArrayView<float32>) (e0: int) =
        let w = grids.[t + e]
        let mutable s = 0.0f
        for j in 0 .. 3 do
            s <- s + float32 (signed (int ((w >>> (8 * j)) &&& 0xFFu)) signs (first + j)) * x.[e0 + j]
        s

    let sum8 (x: ArrayView<float32>) (e0: int) =
        let mutable s = 0.0f
        for j in 0 .. 7 do s <- s + x.[e0 + j]
        s

    /// Q2_K piece p (device layout = host: scales 0..15, qs 16..79, d and dmin word 20).
    let pieceQ2_K (r: ArrayView<uint32>) (o: int) (p: int) (x: ArrayView<float32>) (e0: int) =
        let n = p >>> 4
        let j = (p >>> 2) &&& 3
        let part = (p >>> 1) &&& 1
        let qw = o + ((16 + 32 * n + 16 * part + 8 * (p &&& 1)) >>> 2)
        let sc = byteAt r o (8 * n + 2 * j + part)
        let dm = r.[o + 20]
        let mutable dot = 0.0f
        for i in 0 .. 7 do
            let b = (r.[qw + (i >>> 2)] >>> (8 * (i &&& 3))) &&& 0xFFu
            dot <- dot + float32 (int ((b >>> (2 * j)) &&& 3u)) * x.[e0 + i]
        DeviceMath.halfToFloat dm * float32 (sc &&& 15) * dot - DeviceMath.halfToFloat (dm >>> 16) * float32 (sc >>> 4) * sum8 x e0

    /// Q3_K piece p (hmask 0..31, qs 32..95, scales 96..107, d at 108; 112 bytes).
    let pieceQ3_K (r: ArrayView<uint32>) (o: int) (p: int) (x: ArrayView<float32>) (e0: int) =
        let n = p >>> 4
        let j = (p >>> 2) &&& 3
        let part = (p >>> 1) &&& 1
        let l0 = 8 * (p &&& 1)
        let qw = o + ((32 + 32 * n + 16 * part + l0) >>> 2)
        let hw = o + ((16 * part + l0) >>> 2)
        let g = 8 * n + 2 * j + part
        let b = g &&& 3
        let k = g >>> 2
        let low = (byteAt r o (96 + 4 * (k &&& 1) + b) >>> (4 * (k >>> 1))) &&& 15
        let sc = (low ||| (((byteAt r o (104 + b) >>> (2 * k)) &&& 3) <<< 4)) - 32
        let bit = 4 * n + j
        let mutable dot = 0.0f
        for i in 0 .. 7 do
            let q = int ((r.[qw + (i >>> 2)] >>> (8 * (i &&& 3) + 2 * j)) &&& 3u)
            let h = int ((r.[hw + (i >>> 2)] >>> (8 * (i &&& 3) + bit)) &&& 1u)
            dot <- dot + float32 (q - ((h - 1) &&& 4)) * x.[e0 + i]
        DeviceMath.halfToFloat r.[o + 27] * float32 sc * dot

    /// Q5_K piece p (device: d and dmin word 0, scales 4..11, mins 12..19, qh 20..51, qs 52..179).
    let pieceQ5_K (r: ArrayView<uint32>) (o: int) (p: int) (x: ArrayView<float32>) (e0: int) =
        let j = p >>> 3
        let half = (p >>> 2) &&& 1
        let k = 2 * j + half
        let l0 = 8 * (p &&& 3)
        let lw = o + ((52 + 32 * j + l0) >>> 2)
        let hw = o + ((20 + l0) >>> 2)
        let mutable dot = 0.0f
        for i in 0 .. 7 do
            let ql = (r.[lw + (i >>> 2)] >>> (8 * (i &&& 3) + 4 * half)) &&& 15u
            let qh = (r.[hw + (i >>> 2)] >>> (8 * (i &&& 3) + k)) &&& 1u
            dot <- dot + float32 (int (ql ||| (qh <<< 4))) * x.[e0 + i]
        let dm = r.[o]
        DeviceMath.halfToFloat dm * float32 (byteAt r o (4 + k)) * dot - DeviceMath.halfToFloat (dm >>> 16) * float32 (byteAt r o (12 + k)) * sum8 x e0

    /// IQ4_NL piece p of 4 (device: qs 0..15, d at 16; 20 bytes).
    let pieceIQ4_NL (r: ArrayView<uint32>) (o: int) (p: int) (grids: ArrayView<uint32>) (x: ArrayView<float32>) (e0: int) =
        let qw = o + 2 * (p &&& 1)
        let shift = 4 * (p >>> 1)
        let mutable dot = 0.0f
        for i in 0 .. 7 do
            dot <- dot + float32 (kvalue grids (int ((r.[qw + (i >>> 2)] >>> (8 * (i &&& 3) + shift)) &&& 15u))) * x.[e0 + i]
        DeviceMath.halfToFloat r.[o + 4] * dot

    /// IQ4_XS piece p (device = host: d and scales_h word 0, scales_l 4..7, qs 8..135).
    let pieceIQ4_XS (r: ArrayView<uint32>) (o: int) (p: int) (grids: ArrayView<uint32>) (x: ArrayView<float32>) (e0: int) =
        let ib = p >>> 2
        let part = p &&& 3
        let qw = o + ((8 + 16 * ib + 8 * (part &&& 1)) >>> 2)
        let shift = 4 * (part >>> 1)
        let head = r.[o]
        let ls = ((byteAt r o (4 + (ib >>> 1)) >>> (4 * (ib &&& 1))) &&& 15) ||| (int ((head >>> (16 + 2 * ib)) &&& 3u) <<< 4)
        let mutable dot = 0.0f
        for i in 0 .. 7 do
            dot <- dot + float32 (kvalue grids (int ((r.[qw + (i >>> 2)] >>> (8 * (i &&& 3) + shift)) &&& 15u))) * x.[e0 + i]
        DeviceMath.halfToFloat head * float32 (ls - 32) * dot

    /// IQ2_XXS piece p (device: per 32 elements four grid bytes and the aux word, 0..63; d at 64).
    let pieceIQ2_XXS (r: ArrayView<uint32>) (o: int) (p: int) (grids: ArrayView<uint32>) (x: ArrayView<float32>) (e0: int) =
        let ib = p >>> 2
        let l = p &&& 3
        let aux = r.[o + 2 * ib + 1]
        let db = DeviceMath.halfToFloat r.[o + 16] * (0.5f + float32 (int (aux >>> 28))) * 0.25f
        db * gridDot8 grids GridIq2xxs (byteAt r o (8 * ib + l)) (ksigns (int (aux >>> (7 * l)))) x e0

    /// IQ2_XS piece p (device: qs u16 0..63, scales 64..71, d at 72).
    let pieceIQ2_XS (r: ArrayView<uint32>) (o: int) (p: int) (grids: ArrayView<uint32>) (x: ArrayView<float32>) (e0: int) =
        let ib = p >>> 2
        let l = p &&& 3
        let v = u16At r o (2 * (4 * ib + l))
        let sc = (byteAt r o (64 + ib) >>> (4 * (l >>> 1))) &&& 15
        let db = DeviceMath.halfToFloat r.[o + 18] * (0.5f + float32 sc) * 0.25f
        db * gridDot8 grids GridIq2xs (v &&& 511) (ksigns (v >>> 9)) x e0

    /// IQ2_S piece p (device: qs 0..31, signs 32..63, qh 64..71, scales 72..79, d at 80).
    let pieceIQ2_S (r: ArrayView<uint32>) (o: int) (p: int) (grids: ArrayView<uint32>) (x: ArrayView<float32>) (e0: int) =
        let ib = p >>> 2
        let l = p &&& 3
        let index = byteAt r o (4 * ib + l) ||| ((byteAt r o (64 + ib) <<< (8 - 2 * l)) &&& 0x300)
        let sc = (byteAt r o (72 + ib) >>> (4 * (l >>> 1))) &&& 15
        let db = DeviceMath.halfToFloat r.[o + 20] * (0.5f + float32 sc) * 0.25f
        db * gridDot8 grids GridIq2s index (byteAt r o (32 + 4 * ib + l)) x e0

    /// IQ3_XXS piece p (device: grid bytes 0..63, scale and sign words 64..95, d at 96).
    let pieceIQ3_XXS (r: ArrayView<uint32>) (o: int) (p: int) (grids: ArrayView<uint32>) (x: ArrayView<float32>) (e0: int) =
        let ib = p >>> 2
        let l = p &&& 3
        let aux = r.[o + 16 + ib]
        let db = DeviceMath.halfToFloat r.[o + 24] * (0.5f + float32 (int (aux >>> 28))) * 0.5f
        let signs = ksigns (int (aux >>> (7 * l)))
        db * (gridDot4 grids GridIq3xxs (byteAt r o (8 * ib + 2 * l)) signs 0 x e0
              + gridDot4 grids GridIq3xxs (byteAt r o (8 * ib + 2 * l + 1)) signs 4 x (e0 + 4))

    /// IQ3_S piece p (device: qs 0..63, qh 64..71, signs 72..103, scales 104..107, d at 108).
    let pieceIQ3_S (r: ArrayView<uint32>) (o: int) (p: int) (grids: ArrayView<uint32>) (x: ArrayView<float32>) (e0: int) =
        let ib = p >>> 2
        let l = p &&& 3
        let qh = byteAt r o (64 + ib)
        let db = DeviceMath.halfToFloat r.[o + 27] * float32 (1 + 2 * ((byteAt r o (104 + (ib >>> 1)) >>> (4 * (ib &&& 1))) &&& 15))
        let signs = byteAt r o (72 + 4 * ib + l)
        let g1 = byteAt r o (8 * ib + 2 * l) ||| ((qh <<< (8 - 2 * l)) &&& 256)
        let g2 = byteAt r o (8 * ib + 2 * l + 1) ||| ((qh <<< (7 - 2 * l)) &&& 256)
        db * (gridDot4 grids GridIq3s g1 signs 0 x e0 + gridDot4 grids GridIq3s g2 signs 4 x (e0 + 4))

    /// sum over j of (signed IQ1 point j of entry e) * x[e0 + j].
    let iq1Dot (grids: ArrayView<uint32>) (e: int) (x: ArrayView<float32>) (e0: int) =
        let mutable s = 0.0f
        for j in 0 .. 7 do
            let w = grids.[GridIq1s + 2 * e + (j >>> 2)]
            s <- s + float32 ((int (w <<< (24 - 8 * (j &&& 3)))) >>> 24) * x.[e0 + j]
        s

    /// IQ1_S piece p (device: qs 0..31, qh u16 32..47, d at 48).
    let pieceIQ1_S (r: ArrayView<uint32>) (o: int) (p: int) (grids: ArrayView<uint32>) (x: ArrayView<float32>) (e0: int) =
        let ib = p >>> 2
        let l = p &&& 3
        let h = u16At r o (32 + 2 * ib)
        let dl = DeviceMath.halfToFloat r.[o + 12] * float32 (2 * ((h >>> 12) &&& 7) + 1)
        let delta = if h &&& 0x8000 <> 0 then -0.125f else 0.125f
        let index = byteAt r o (4 * ib + l) ||| (((h >>> (3 * l)) &&& 7) <<< 8)
        dl * (iq1Dot grids index x e0 + delta * sum8 x e0)

    /// IQ1_M piece p (device = host: qs 0..31, qh 32..47, scales 48..55 holding the f16 scale in
    /// their top nibbles).
    let pieceIQ1_M (r: ArrayView<uint32>) (o: int) (p: int) (grids: ArrayView<uint32>) (x: ArrayView<float32>) (e0: int) =
        let ib = p >>> 2
        let l = p &&& 3
        let w0 = r.[o + 12]
        let w1 = r.[o + 13]
        let d =
            DeviceMath.halfToFloat (
                ((w0 >>> 12) &&& 0xFu) ||| ((w0 >>> 24) &&& 0xF0u) ||| ((w1 >>> 4) &&& 0xF00u) ||| ((w1 >>> 16) &&& 0xF000u))
        let s = u16At r o (48 + 2 * (ib >>> 1))
        let dl = d * float32 (2 * ((s >>> (6 * (ib &&& 1) + 3 * (l >>> 1))) &&& 7) + 1)
        let qh = byteAt r o (32 + 2 * ib + (l >>> 1)) >>> (4 * (l &&& 1))
        let delta = if qh &&& 8 <> 0 then -0.125f else 0.125f
        let index = byteAt r o (4 * ib + l) ||| ((qh &&& 7) <<< 8)
        dl * (iq1Dot grids index x e0 + delta * sum8 x e0)

    /// Q4_1 piece p of 4 (device = host: d and m word 0, qs 4..19): q * d + m.
    let pieceQ4_1 (r: ArrayView<uint32>) (o: int) (p: int) (x: ArrayView<float32>) (e0: int) =
        let qw = o + 1 + 2 * (p &&& 1)
        let shift = 4 * (p >>> 1)
        let mutable dot = 0.0f
        for i in 0 .. 7 do
            dot <- dot + float32 (int ((r.[qw + (i >>> 2)] >>> (8 * (i &&& 3) + shift)) &&& 15u)) * x.[e0 + i]
        let dm = r.[o]
        DeviceMath.halfToFloat dm * dot + DeviceMath.halfToFloat (dm >>> 16) * sum8 x e0

    /// Q5_1 piece p of 4 (device = host: d and m word 0, qh word 1, qs 8..23): the fifth bit of
    /// element l of the low half is bit l of qh, of the high half bit 16 + l.
    let pieceQ5_1 (r: ArrayView<uint32>) (o: int) (p: int) (x: ArrayView<float32>) (e0: int) =
        let half = p >>> 1
        let l0 = 8 * (p &&& 1)
        let qw = o + 2 + 2 * (p &&& 1)
        let qh = r.[o + 1] >>> (16 * half + l0)
        let mutable dot = 0.0f
        for i in 0 .. 7 do
            let low = (r.[qw + (i >>> 2)] >>> (8 * (i &&& 3) + 4 * half)) &&& 15u
            dot <- dot + float32 (int (low ||| (((qh >>> i) &&& 1u) <<< 4))) * x.[e0 + i]
        let dm = r.[o]
        DeviceMath.halfToFloat dm * dot + DeviceMath.halfToFloat (dm >>> 16) * sum8 x e0

    /// Elements per unit as a power of two: 32 (IQ4_NL, Q4_1, Q5_1) or 256.
    let unitShift (format: int) = if format = 3 || format = 12 || format = 13 then 5 else 8

    /// Words of one unit in the device layout (GpuLayout).
    let unitWords (format: int) =
        match format with
        | 0 -> 21
        | 1 -> 28
        | 2 -> 45
        | 3 -> 5
        | 4 -> 34
        | 5 -> 17
        | 6 -> 19
        | 7 -> 21
        | 8 -> 25
        | 9 -> 28
        | 10 -> 13
        | 11 -> 14
        | 12 -> 5
        | _ -> 6

    /// Piece p of the unit at word o (format = int GroupFormat, launch-uniform).
    let piece (format: int) (r: ArrayView<uint32>) (o: int) (p: int) (grids: ArrayView<uint32>) (x: ArrayView<float32>) (e0: int) =
        match format with
        | 0 -> pieceQ2_K r o p x e0
        | 1 -> pieceQ3_K r o p x e0
        | 2 -> pieceQ5_K r o p x e0
        | 3 -> pieceIQ4_NL r o p grids x e0
        | 4 -> pieceIQ4_XS r o p grids x e0
        | 5 -> pieceIQ2_XXS r o p grids x e0
        | 6 -> pieceIQ2_XS r o p grids x e0
        | 7 -> pieceIQ2_S r o p grids x e0
        | 8 -> pieceIQ3_XXS r o p grids x e0
        | 9 -> pieceIQ3_S r o p grids x e0
        | 10 -> pieceIQ1_S r o p grids x e0
        | 11 -> pieceIQ1_M r o p grids x e0
        | 12 -> pieceQ4_1 r o p x e0
        | _ -> pieceQ5_1 r o p x e0

    /// One row's dot from a lane: pieces lane, lane + 32, ... (a unit holds 32 pieces; IQ4_NL,
    /// Q4_1 and Q5_1 units 4).
    let dot (format: int) (w: ArrayView<uint32>) (grids: ArrayView<uint32>) (x: ArrayView<float32>) (row: int) (cols: int) (lane: int) =
        let words = unitWords format
        let shift = unitShift format - 3
        let units = cols >>> (shift + 3)
        let r = w.SubView(int64 row * int64 (units * words), int64 (units * words))
        let pieces = cols >>> 3
        let mask = (1 <<< shift) - 1
        let mutable s = 0.0f
        let mutable p = lane
        while p < pieces do
            s <- s + piece format r ((p >>> shift) * words) (p &&& mask) grids x (8 * p)
            p <- p + 32
        s

    /// Group-format matvec with x staged in dynamic shared memory (MatVecKernels.matVecWordsShared).
    let matVecShared (output: ArrayView<float32>) (x: ArrayView<float32>) (w: ArrayView<uint32>) (grids: ArrayView<uint32>) (rows: int) (cols: int) (format: int) (xStride: int) (outStride: int) =
        let x = x.SubView(int64 Grid.IdxY * int64 xStride, int64 cols)
        let output = output.SubView(int64 Grid.IdxY * int64 outStride, int64 rows)
        let xs = SharedMemory.GetDynamic<float32>()
        let mutable i = Group.IdxX
        while i < cols do
            xs.[i] <- x.[i]
            i <- i + Group.DimX
        Group.Barrier()
        let warps = Group.DimX / 32
        let lane = Warp.LaneIdx
        let mutable row = Grid.IdxX * warps + Warp.WarpIdx
        let stride = Grid.DimX * warps
        while row < rows do
            let total = DeviceMath.warpAllSum (dot format w grids xs row cols lane)
            if lane = 0 then output.[row] <- total
            row <- row + stride

    /// Same reading x from global memory (rows longer than shared memory can stage).
    let matVecGlobal (output: ArrayView<float32>) (x: ArrayView<float32>) (w: ArrayView<uint32>) (grids: ArrayView<uint32>) (rows: int) (cols: int) (format: int) (xStride: int) (outStride: int) =
        let x = x.SubView(int64 Grid.IdxY * int64 xStride, int64 cols)
        let output = output.SubView(int64 Grid.IdxY * int64 outStride, int64 rows)
        let warps = Group.DimX / 32
        let lane = Warp.LaneIdx
        let mutable row = Grid.IdxX * warps + Warp.WarpIdx
        let stride = Grid.DimX * warps
        while row < rows do
            let total = DeviceMath.warpAllSum (dot format w grids x row cols lane)
            if lane = 0 then output.[row] <- total
            row <- row + stride
