namespace Llama3.Simd

open System
open System.Runtime.CompilerServices
open System.Runtime.InteropServices
open System.Runtime.Intrinsics
open System.Runtime.Intrinsics.X86

/// The Q8_0 dots of the AVX2 family (IWeightKernels.DotQ8_0 and DotQ8_0Panel): every value is the
/// chain over the blocks in order, acc = fma(float(exact block sum), d_w * d_x, acc). A panel packs
/// eight weight rows at a time (two passes for sixteen), a slice of blocks at a time, so that each
/// int32 lane is one weight row: per block, eight VPMADDUBSW + VPMADDWD with an activation dword
/// broadcast (|w| times x with w's sign, at most 2 x 128 x 127 per int16: never saturated) sum the
/// block of eight rows exactly, then one conversion and one FMA. Loads from the weight rows skip
/// bounds checks: the callers validated every length with KernelGuards.
module internal Avx2Q8 =

    /// Blocks packed at a time: 8 x 32 bytes of weights and their magnitudes each (8 KiB in all).
    [<Literal>]
    let ChunkBlocks = 16

    let ones16 = Vector256.Create(1s)

    /// Per-thread packing buffers: the transposed weights, their magnitudes, their scales.
    [<AbstractClass; Sealed>]
    type Scratch private () =
        [<ThreadStatic; DefaultValue>]
        static val mutable private signed: Vector256<sbyte>[]
        [<ThreadStatic; DefaultValue>]
        static val mutable private magnitudes: Vector256<byte>[]
        [<ThreadStatic; DefaultValue>]
        static val mutable private halves: uint32[]
        [<ThreadStatic; DefaultValue>]
        static val mutable private scales: float32[]

        static member Get() =
            if isNull Scratch.signed then
                Scratch.signed <- Array.zeroCreate (ChunkBlocks * 8)
                Scratch.magnitudes <- Array.zeroCreate (ChunkBlocks * 8)
                Scratch.halves <- Array.zeroCreate (ChunkBlocks * 8)
                Scratch.scales <- Array.zeroCreate (ChunkBlocks * 8)
            struct (Scratch.signed, Scratch.magnitudes, Scratch.halves, Scratch.scales)

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let private rowBlock (weights: ReadOnlySpan<byte>) (rows: int) (rowBytes: int) (j: int) (o: int) =
        if j < rows then Vector256.LoadUnsafe(&MemoryMarshal.GetReference weights, unativeint (j * rowBytes + o + 2)).AsInt32()
        else Vector256<int>.Zero

    /// Stores dword column v of a block and its magnitudes at index i.
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let private put (signed: Vector256<sbyte>[]) (magnitudes: Vector256<byte>[]) (i: int) (v: Vector256<int64>) =
        let w = v.AsSByte()
        signed.[i] <- w
        magnitudes.[i] <- Avx2.Abs(w)

    /// Packs blocks [c0, c0 + nb) of weight rows [r0, r0 + 8) (rows from wRows on are zero):
    /// signed[b * 8 + k] holds dword k of each row in its lane, magnitudes its absolute values.
    let pack (weights: ReadOnlySpan<byte>) (rowBytes: int) (wRows: int) (r0: int) (c0: int) (nb: int) (signed: Vector256<sbyte>[]) (magnitudes: Vector256<byte>[]) (halves: uint32[]) (scales: float32[]) =
        let rows = wRows - r0
        let view = weights.Slice(min (r0 * rowBytes) weights.Length)
        for b in 0 .. nb - 1 do
            let o = (c0 + b) * 34
            let t0 = Avx2.UnpackLow(rowBlock view rows rowBytes 0 o, rowBlock view rows rowBytes 1 o).AsInt64()
            let t1 = Avx2.UnpackHigh(rowBlock view rows rowBytes 0 o, rowBlock view rows rowBytes 1 o).AsInt64()
            let t2 = Avx2.UnpackLow(rowBlock view rows rowBytes 2 o, rowBlock view rows rowBytes 3 o).AsInt64()
            let t3 = Avx2.UnpackHigh(rowBlock view rows rowBytes 2 o, rowBlock view rows rowBytes 3 o).AsInt64()
            let t4 = Avx2.UnpackLow(rowBlock view rows rowBytes 4 o, rowBlock view rows rowBytes 5 o).AsInt64()
            let t5 = Avx2.UnpackHigh(rowBlock view rows rowBytes 4 o, rowBlock view rows rowBytes 5 o).AsInt64()
            let t6 = Avx2.UnpackLow(rowBlock view rows rowBytes 6 o, rowBlock view rows rowBytes 7 o).AsInt64()
            let t7 = Avx2.UnpackHigh(rowBlock view rows rowBytes 6 o, rowBlock view rows rowBytes 7 o).AsInt64()
            let s0 = Avx2.UnpackLow(t0, t2)
            let s1 = Avx2.UnpackHigh(t0, t2)
            let s2 = Avx2.UnpackLow(t1, t3)
            let s3 = Avx2.UnpackHigh(t1, t3)
            let s4 = Avx2.UnpackLow(t4, t6)
            let s5 = Avx2.UnpackHigh(t4, t6)
            let s6 = Avx2.UnpackLow(t5, t7)
            let s7 = Avx2.UnpackHigh(t5, t7)
            let at = b * 8
            put signed magnitudes at (Avx2.Permute2x128(s0, s4, 0x20uy))
            put signed magnitudes (at + 1) (Avx2.Permute2x128(s1, s5, 0x20uy))
            put signed magnitudes (at + 2) (Avx2.Permute2x128(s2, s6, 0x20uy))
            put signed magnitudes (at + 3) (Avx2.Permute2x128(s3, s7, 0x20uy))
            put signed magnitudes (at + 4) (Avx2.Permute2x128(s0, s4, 0x31uy))
            put signed magnitudes (at + 5) (Avx2.Permute2x128(s1, s5, 0x31uy))
            put signed magnitudes (at + 6) (Avx2.Permute2x128(s2, s6, 0x31uy))
            put signed magnitudes (at + 7) (Avx2.Permute2x128(s3, s7, 0x31uy))
            for j in 0 .. 7 do
                halves.[b * 8 + j] <-
                    if j < rows then uint32 view.[j * rowBytes + o] ||| (uint32 view.[j * rowBytes + o + 1] <<< 8) else 0u
        for g in 0 .. nb - 1 do
            (HalfLanes.v256 (Vector256.LoadUnsafe(&halves.[g * 8]))).StoreUnsafe(&scales.[g * 8])

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let dword (q: sbyte[]) (i: int) =
        Vector256.Create(Unsafe.ReadUnaligned<int>(&Unsafe.As<sbyte, byte>(&q.[i]))).AsSByte()

    /// acc + the 4-byte dots of each lane's weights with the broadcast activations.
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let step (acc: Vector256<int>) (w: Vector256<sbyte>) (m: Vector256<byte>) (x: Vector256<sbyte>) =
        acc + Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(m, Avx2.Sign(x, w)), ones16)

    /// The block's eight exact integer sums for one activation row (two independent chains).
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let blockSums (signed: Vector256<sbyte>[]) (magnitudes: Vector256<byte>[]) (at: int) (q: sbyte[]) (o: int) =
        let even = step (step (step (step Vector256<int>.Zero signed.[at] magnitudes.[at] (dword q o)) signed.[at + 2] magnitudes.[at + 2] (dword q (o + 8))) signed.[at + 4] magnitudes.[at + 4] (dword q (o + 16))) signed.[at + 6] magnitudes.[at + 6] (dword q (o + 24))
        let odd = step (step (step (step Vector256<int>.Zero signed.[at + 1] magnitudes.[at + 1] (dword q (o + 4))) signed.[at + 3] magnitudes.[at + 3] (dword q (o + 12))) signed.[at + 5] magnitudes.[at + 5] (dword q (o + 20))) signed.[at + 7] magnitudes.[at + 7] (dword q (o + 28))
        even + odd

    /// Blocks [c0, c0 + nb) for up to four activation rows, continuing their accumulators.
    let inline run (signed: Vector256<sbyte>[]) (magnitudes: Vector256<byte>[]) (scales: float32[]) (c0: int) (nb: int) (x0: QuantizedActivations) (x1: QuantizedActivations) (x2: QuantizedActivations) (x3: QuantizedActivations) (count: int) (a0: Vector256<float32>) (a1: Vector256<float32>) (a2: Vector256<float32>) (a3: Vector256<float32>) =
        let mutable a0 = a0
        let mutable a1 = a1
        let mutable a2 = a2
        let mutable a3 = a3
        for b in 0 .. nb - 1 do
            let blk = c0 + b
            let at = b * 8
            let o = blk * 32
            let ws = Vector256.LoadUnsafe(&scales.[b * 8])
            a0 <- Fma.MultiplyAdd(Avx.ConvertToVector256Single(blockSums signed magnitudes at x0.Quants o), ws * Vector256.Create(x0.Scales.[blk]), a0)
            if count > 1 then
                a1 <- Fma.MultiplyAdd(Avx.ConvertToVector256Single(blockSums signed magnitudes at x1.Quants o), ws * Vector256.Create(x1.Scales.[blk]), a1)
            if count > 2 then
                a2 <- Fma.MultiplyAdd(Avx.ConvertToVector256Single(blockSums signed magnitudes at x2.Quants o), ws * Vector256.Create(x2.Scales.[blk]), a2)
            if count > 3 then
                a3 <- Fma.MultiplyAdd(Avx.ConvertToVector256Single(blockSums signed magnitudes at x3.Quants o), ws * Vector256.Create(x3.Scales.[blk]), a3)
        struct (a0, a1, a2, a3)

    let run4 signed magnitudes scales c0 nb x0 x1 x2 x3 a0 a1 a2 a3 = run signed magnitudes scales c0 nb x0 x1 x2 x3 4 a0 a1 a2 a3
    let run3 signed magnitudes scales c0 nb x0 x1 x2 x3 a0 a1 a2 a3 = run signed magnitudes scales c0 nb x0 x1 x2 x3 3 a0 a1 a2 a3
    let run2 signed magnitudes scales c0 nb x0 x1 x2 x3 a0 a1 a2 a3 = run signed magnitudes scales c0 nb x0 x1 x2 x3 2 a0 a1 a2 a3
    let run1 signed magnitudes scales c0 nb x0 x1 x2 x3 a0 a1 a2 a3 = run signed magnitudes scales c0 nb x0 x1 x2 x3 1 a0 a1 a2 a3

    /// The panel (validated by the caller): rows 0..7, then 8..15 when there are more than eight.
    let panel (weights: ReadOnlySpan<byte>) (rowBytes: int) (wRows: int) (blocks: int) (xq: QuantizedActivations[]) (first: int) (count: int) (results: Span<float32>) =
        let struct (signed, magnitudes, halves, scales) = Scratch.Get()
        let out = &MemoryMarshal.GetReference results
        let mutable r0 = 0
        while r0 < wRows do
            let mutable c0 = 0
            while c0 < blocks || (c0 = 0 && blocks = 0) do
                let nb = min ChunkBlocks (blocks - c0)
                if nb > 0 then pack weights rowBytes wRows r0 c0 nb signed magnitudes halves scales
                let mutable i = 0
                while i < count do
                    let n = min 4 (count - i)
                    let x0 = xq.[first + i]
                    let x1 = if n > 1 then xq.[first + i + 1] else x0
                    let x2 = if n > 2 then xq.[first + i + 2] else x0
                    let x3 = if n > 3 then xq.[first + i + 3] else x0
                    let fresh = c0 = 0
                    let s0 = if fresh then Vector256<float32>.Zero else Vector256.LoadUnsafe(&out, unativeint (i * 16 + r0))
                    let s1 = if fresh || n < 2 then Vector256<float32>.Zero else Vector256.LoadUnsafe(&out, unativeint ((i + 1) * 16 + r0))
                    let s2 = if fresh || n < 3 then Vector256<float32>.Zero else Vector256.LoadUnsafe(&out, unativeint ((i + 2) * 16 + r0))
                    let s3 = if fresh || n < 4 then Vector256<float32>.Zero else Vector256.LoadUnsafe(&out, unativeint ((i + 3) * 16 + r0))
                    let struct (v0, v1, v2, v3) =
                        match n with
                        | 4 -> run4 signed magnitudes scales c0 nb x0 x1 x2 x3 s0 s1 s2 s3
                        | 3 -> run3 signed magnitudes scales c0 nb x0 x1 x2 x3 s0 s1 s2 s3
                        | 2 -> run2 signed magnitudes scales c0 nb x0 x1 x2 x3 s0 s1 s2 s3
                        | _ -> run1 signed magnitudes scales c0 nb x0 x1 x2 x3 s0 s1 s2 s3
                    v0.StoreUnsafe(&out, unativeint (i * 16 + r0))
                    if n > 1 then v1.StoreUnsafe(&out, unativeint ((i + 1) * 16 + r0))
                    if n > 2 then v2.StoreUnsafe(&out, unativeint ((i + 2) * 16 + r0))
                    if n > 3 then v3.StoreUnsafe(&out, unativeint ((i + 3) * 16 + r0))
                    i <- i + n
                c0 <- c0 + max 1 nb
            r0 <- r0 + 8

    /// Block b of the row at byte o0 of r against x: the exact sum of its 32 products (|w| times
    /// x with w's sign: at most 2 x 128 x 127 per int16, never saturated) as a float, and
    /// d_w * d_x. The block term of every x86 chain.
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let blockTerm (r: byref<byte>) (o0: int) (x: QuantizedActivations) (b: int) =
        let o = o0 + b * 34
        let w = Vector256.LoadUnsafe(&r, unativeint (o + 2)).AsSByte()
        let s = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Abs w, Avx2.Sign(Vector256.LoadUnsafe(&x.Quants.[b * 32]), w)), ones16)
        struct (float32 (Vector256.Sum s), HalfLanes.scalar (Unsafe.ReadUnaligned<uint16>(&Unsafe.Add(&r, o))) * x.Scales.[b])

    /// One weight row against one activation row: each block's 32 products summed exactly, then
    /// the chain.
    let chain (row: ReadOnlySpan<byte>) (blocks: int) (x: QuantizedActivations) =
        let r = &MemoryMarshal.GetReference row
        let mutable acc = 0.0f
        for b in 0 .. blocks - 1 do
            let struct (f, s) = blockTerm &r 0 x b
            acc <- MathF.FusedMultiplyAdd(f, s, acc)
        acc

/// The group sums of the AVX2 family (IWeightKernels.SumGroups16): VPSIGNB moves the signs of q
/// onto x, VPMADDUBSW multiplies |q| by them in pairs (at most 2 * 127 * 127, never saturated),
/// VPMADDWD adds the pairs into four partial sums per group, and two VPHADDD reduce four groups
/// at a time (two for a tail of 32 bytes).
module internal Avx2Groups =
    /// Lanes 0, 4, 1, 5 of the second VPHADDD hold groups g, g + 1, g + 2, g + 3.
    let private order = Vector256.Create(0, 4, 1, 5, 2, 6, 3, 7)

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let private partials (q: ReadOnlySpan<sbyte>) (x: ReadOnlySpan<sbyte>) (at: int) =
        let a = Vector256.LoadUnsafe(&MemoryMarshal.GetReference q, unativeint at)
        let b = Vector256.LoadUnsafe(&MemoryMarshal.GetReference x, unativeint at)
        Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Abs a, Avx2.Sign(b, a)), Avx2Q8.ones16)

    /// sums[g] for every group from <paramref name="first"/> on (the spans already validated).
    let sumFrom (q: ReadOnlySpan<sbyte>) (x: ReadOnlySpan<sbyte>) (sums: Span<int>) (groups: int) (first: int) =
        let mutable g = first
        while g + 4 <= groups do
            let h = Avx2.HorizontalAdd(partials q x (16 * g), partials q x (16 * g + 32))
            Avx2.PermuteVar8x32(Avx2.HorizontalAdd(h, h), order).GetLower().StoreUnsafe(&MemoryMarshal.GetReference sums, unativeint g)
            g <- g + 4
        if g + 2 <= groups then
            let h = Avx2.HorizontalAdd(partials q x (16 * g), Vector256<int>.Zero)
            let h2 = Avx2.HorizontalAdd(h, h)
            sums.[g] <- h2.GetElement 0
            sums.[g + 1] <- h2.GetElement 4
            g <- g + 2
        if g < groups then
            let mutable sum = 0
            for l in 16 * g .. 16 * g + 15 do
                sum <- sum + int q.[l] * int x.[l]
            sums.[g] <- sum

    let sum (q: ReadOnlySpan<sbyte>) (x: ReadOnlySpan<sbyte>) (sums: Span<int>) =
        sumFrom q x sums (KernelGuards.groups q x sums) 0

[<Sealed>]
type Avx2WeightKernels(vector: VectorKernels) =
    static let ones16 = Avx2Q8.ones16
    static let mask0F = Vector256.Create(0x0Fuy)
    static let mask30 = Vector256.Create(0x30uy)

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    static let load (data: ReadOnlySpan<byte>) (offset: int) = Vector256.LoadUnsafe(&MemoryMarshal.GetReference data, unativeint offset)

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    static let loadS (data: sbyte[]) (offset: int) = Vector256.LoadUnsafe(&data.[offset])

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    static let loadF (data: float32[]) (offset: int) = Vector256.LoadUnsafe(&data.[offset])

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    static let half (row: ReadOnlySpan<byte>) (o: int) = HalfLanes.scalar (uint16 row.[o] ||| (uint16 row.[o + 1] <<< 8))

    /// 32 six-bit values * 32 activation quants, weighted by two int8 scales (one per 16 lanes).
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    static let q6Accumulate (acc: Vector256<float32>) (q: Vector256<byte>) (sa: int16) (sb: int16) (xv: Vector256<sbyte>) (factor: float32) =
        let scaleVec = Vector256.Create(Vector128.Create sa, Vector128.Create sb)
        let p32 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(q, xv), scaleVec)
        Fma.MultiplyAdd(Avx.ConvertToVector256Single p32, Vector256.Create factor, acc)

    /// Q4_K against up to four rows. Per 32-element sub-block j:
    /// d*sc_j*dx_j*sum(q4*qx) - dmin*m_j*(dx_j*sum(qx)); scales, mins and nibbles are unpacked once.
    static member inline private Q4Core
        (row: ReadOnlySpan<byte>, superBlocks: int, x0: QuantizedActivations, x1: QuantizedActivations,
         x2: QuantizedActivations, x3: QuantizedActivations, count: int) =
        let xq0 = x0.Quants
        let xq1 = x1.Quants
        let xq2 = x2.Quants
        let xq3 = x3.Quants
        let xd0 = x0.Scales
        let xd1 = x1.Scales
        let xd2 = x2.Scales
        let xd3 = x3.Scales
        let ss32x0 = x0.ScaledSums32
        let ss32x1 = x1.ScaledSums32
        let ss32x2 = x2.ScaledSums32
        let ss32x3 = x3.ScaledSums32
        let mutable a0 = Vector256<float32>.Zero
        let mutable a1 = Vector256<float32>.Zero
        let mutable a2 = Vector256<float32>.Zero
        let mutable a3 = Vector256<float32>.Zero
        let mutable m0 = Vector256<float32>.Zero
        let mutable m1 = Vector256<float32>.Zero
        let mutable m2 = Vector256<float32>.Zero
        let mutable m3 = Vector256<float32>.Zero
        for sb in 0 .. superBlocks - 1 do
            let o = sb * 144
            let d = half row o
            let dmin = half row (o + 2)
            let struct (scales, minBytes) = Q4KScales.unpack (row.Slice(o + 4, 12))
            let blk0 = sb * 8
            // Eight mins (zero-extended) * eight pre-scaled activation sums, one FMA per row.
            let md = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(Vector128.CreateScalar(minBytes).AsByte())) * Vector256.Create dmin
            m0 <- Fma.MultiplyAdd(md, loadF ss32x0 blk0, m0)
            if count > 1 then m1 <- Fma.MultiplyAdd(md, loadF ss32x1 blk0, m1)
            if count > 2 then m2 <- Fma.MultiplyAdd(md, loadF ss32x2 blk0, m2)
            if count > 3 then m3 <- Fma.MultiplyAdd(md, loadF ss32x3 blk0, m3)
            for p in 0 .. 3 do
                let v = load row (o + 16 + p * 32)
                let lo = Avx2.And(v, mask0F)
                let hi = Avx2.And(Avx2.ShiftRightLogical(v.AsUInt16(), 4uy).AsByte(), mask0F)
                let e = sb * 256 + p * 64
                let dLo = d * float32 (Q4KScales.byteAt scales (2 * p))
                let dHi = d * float32 (Q4KScales.byteAt scales (2 * p + 1))
                let j = blk0 + 2 * p
                a0 <- Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(lo, loadS xq0 e), ones16)), Vector256.Create(dLo * xd0.[j]), a0)
                a0 <- Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(hi, loadS xq0 (e + 32)), ones16)), Vector256.Create(dHi * xd0.[j + 1]), a0)
                if count > 1 then
                    a1 <- Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(lo, loadS xq1 e), ones16)), Vector256.Create(dLo * xd1.[j]), a1)
                    a1 <- Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(hi, loadS xq1 (e + 32)), ones16)), Vector256.Create(dHi * xd1.[j + 1]), a1)
                if count > 2 then
                    a2 <- Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(lo, loadS xq2 e), ones16)), Vector256.Create(dLo * xd2.[j]), a2)
                    a2 <- Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(hi, loadS xq2 (e + 32)), ones16)), Vector256.Create(dHi * xd2.[j + 1]), a2)
                if count > 3 then
                    a3 <- Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(lo, loadS xq3 e), ones16)), Vector256.Create(dLo * xd3.[j]), a3)
                    a3 <- Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(hi, loadS xq3 (e + 32)), ones16)), Vector256.Create(dHi * xd3.[j + 1]), a3)
        struct (Vector256.Sum a0 - Vector256.Sum m0, Vector256.Sum a1 - Vector256.Sum m1,
                Vector256.Sum a2 - Vector256.Sum m2, Vector256.Sum a3 - Vector256.Sum m3)

    /// Q6_K against up to four rows. q6 in [0,63] used unsigned; the -32 bias becomes
    /// sum_g 32*d*sc_g*(dx*sum(x))_g, two 8-lane FMAs per super-block and row. Byte shifts do not
    /// exist in AVX2: 16-bit shifts + masks extract the 2-bit high planes, once for all rows.
    static member inline private Q6Core
        (row: ReadOnlySpan<byte>, superBlocks: int, x0: QuantizedActivations, x1: QuantizedActivations,
         x2: QuantizedActivations, x3: QuantizedActivations, count: int) =
        let xq0 = x0.Quants
        let xq1 = x1.Quants
        let xq2 = x2.Quants
        let xq3 = x3.Quants
        let xd0 = x0.Scales
        let xd1 = x1.Scales
        let xd2 = x2.Scales
        let xd3 = x3.Scales
        let ss16x0 = x0.ScaledSums16
        let ss16x1 = x1.ScaledSums16
        let ss16x2 = x2.ScaledSums16
        let ss16x3 = x3.ScaledSums16
        let mutable a0 = Vector256<float32>.Zero
        let mutable a1 = Vector256<float32>.Zero
        let mutable a2 = Vector256<float32>.Zero
        let mutable a3 = Vector256<float32>.Zero
        let mutable c0 = Vector256<float32>.Zero
        let mutable c1 = Vector256<float32>.Zero
        let mutable c2 = Vector256<float32>.Zero
        let mutable c3 = Vector256<float32>.Zero
        for sb in 0 .. superBlocks - 1 do
            let o = sb * 210
            let d = half row (o + 208)
            let scales = Vector128.LoadUnsafe(&MemoryMarshal.GetReference row, unativeint (o + 192)).AsSByte()
            let factor = Vector256.Create(32.0f * d)
            let g0 = sb * 16
            let sLo = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32 scales) * factor
            let sHi = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(Sse2.ShiftRightLogical128BitLane(scales, 8uy))) * factor
            c0 <- Fma.MultiplyAdd(sHi, loadF ss16x0 (g0 + 8), Fma.MultiplyAdd(sLo, loadF ss16x0 g0, c0))
            if count > 1 then c1 <- Fma.MultiplyAdd(sHi, loadF ss16x1 (g0 + 8), Fma.MultiplyAdd(sLo, loadF ss16x1 g0, c1))
            if count > 2 then c2 <- Fma.MultiplyAdd(sHi, loadF ss16x2 (g0 + 8), Fma.MultiplyAdd(sLo, loadF ss16x2 g0, c2))
            if count > 3 then c3 <- Fma.MultiplyAdd(sHi, loadF ss16x3 (g0 + 8), Fma.MultiplyAdd(sLo, loadF ss16x3 g0, c3))
            for n in 0 .. 1 do
                let qlOff = o + n * 64
                let scOff = o + 192 + n * 8
                let eBase = sb * 256 + n * 128
                let ql0 = load row qlOff
                let ql1 = load row (qlOff + 32)
                let qh = load row (o + 128 + n * 32)
                let q0 = Avx2.Or(Avx2.And(ql0, mask0F), Avx2.And(Avx2.ShiftLeftLogical(qh.AsUInt16(), 4uy).AsByte(), mask30))
                let q1 = Avx2.Or(Avx2.And(ql1, mask0F), Avx2.And(Avx2.ShiftLeftLogical(qh.AsUInt16(), 2uy).AsByte(), mask30))
                let q2 = Avx2.Or(Avx2.And(Avx2.ShiftRightLogical(ql0.AsUInt16(), 4uy).AsByte(), mask0F), Avx2.And(qh, mask30))
                let q3 = Avx2.Or(Avx2.And(Avx2.ShiftRightLogical(ql1.AsUInt16(), 4uy).AsByte(), mask0F), Avx2.And(Avx2.ShiftRightLogical(qh.AsUInt16(), 2uy).AsByte(), mask30))
                let s0 = int16 (sbyte row.[scOff])
                let s1 = int16 (sbyte row.[scOff + 1])
                let s2 = int16 (sbyte row.[scOff + 2])
                let s3 = int16 (sbyte row.[scOff + 3])
                let s4 = int16 (sbyte row.[scOff + 4])
                let s5 = int16 (sbyte row.[scOff + 5])
                let s6 = int16 (sbyte row.[scOff + 6])
                let s7 = int16 (sbyte row.[scOff + 7])
                let blk = eBase / 32
                a0 <- q6Accumulate a0 q0 s0 s1 (loadS xq0 eBase) (d * xd0.[blk])
                a0 <- q6Accumulate a0 q1 s2 s3 (loadS xq0 (eBase + 32)) (d * xd0.[blk + 1])
                a0 <- q6Accumulate a0 q2 s4 s5 (loadS xq0 (eBase + 64)) (d * xd0.[blk + 2])
                a0 <- q6Accumulate a0 q3 s6 s7 (loadS xq0 (eBase + 96)) (d * xd0.[blk + 3])
                if count > 1 then
                    a1 <- q6Accumulate a1 q0 s0 s1 (loadS xq1 eBase) (d * xd1.[blk])
                    a1 <- q6Accumulate a1 q1 s2 s3 (loadS xq1 (eBase + 32)) (d * xd1.[blk + 1])
                    a1 <- q6Accumulate a1 q2 s4 s5 (loadS xq1 (eBase + 64)) (d * xd1.[blk + 2])
                    a1 <- q6Accumulate a1 q3 s6 s7 (loadS xq1 (eBase + 96)) (d * xd1.[blk + 3])
                if count > 2 then
                    a2 <- q6Accumulate a2 q0 s0 s1 (loadS xq2 eBase) (d * xd2.[blk])
                    a2 <- q6Accumulate a2 q1 s2 s3 (loadS xq2 (eBase + 32)) (d * xd2.[blk + 1])
                    a2 <- q6Accumulate a2 q2 s4 s5 (loadS xq2 (eBase + 64)) (d * xd2.[blk + 2])
                    a2 <- q6Accumulate a2 q3 s6 s7 (loadS xq2 (eBase + 96)) (d * xd2.[blk + 3])
                if count > 3 then
                    a3 <- q6Accumulate a3 q0 s0 s1 (loadS xq3 eBase) (d * xd3.[blk])
                    a3 <- q6Accumulate a3 q1 s2 s3 (loadS xq3 (eBase + 32)) (d * xd3.[blk + 1])
                    a3 <- q6Accumulate a3 q2 s4 s5 (loadS xq3 (eBase + 64)) (d * xd3.[blk + 2])
                    a3 <- q6Accumulate a3 q3 s6 s7 (loadS xq3 (eBase + 96)) (d * xd3.[blk + 3])
        struct (Vector256.Sum a0 - Vector256.Sum c0, Vector256.Sum a1 - Vector256.Sum c1,
                Vector256.Sum a2 - Vector256.Sum c2, Vector256.Sum a3 - Vector256.Sum c3)

    static member Q8_0(row: ReadOnlySpan<byte>, blocks: int, xq: QuantizedActivations) =
        KernelGuards.check row blocks 34 32 xq
        Avx2Q8.chain row blocks xq

    static member Q4_K(row: ReadOnlySpan<byte>, superBlocks: int, xq: QuantizedActivations) =
        KernelGuards.check row superBlocks 144 256 xq
        let struct (r, _, _, _) = Avx2WeightKernels.Q4Core(row, superBlocks, xq, xq, xq, xq, 1)
        r

    static member Q6_K(row: ReadOnlySpan<byte>, superBlocks: int, xq: QuantizedActivations) =
        KernelGuards.check row superBlocks 210 256 xq
        let struct (r, _, _, _) = Avx2WeightKernels.Q6Core(row, superBlocks, xq, xq, xq, xq, 1)
        r

    static member Q8_0Panel(weights: ReadOnlySpan<byte>, rowBytes: int, wRows: int, blocks: int, xq: QuantizedActivations[], first: int, count: int, results: Span<float32>) =
        KernelGuards.panel weights rowBytes wRows blocks xq first count results
        if count = 1 then
            // One activation row (decoding, bound by memory): one weight row at a time, one
            // sequential stream per thread.
            for j in 0 .. wRows - 1 do results.[j] <- Avx2Q8.chain (weights.Slice(j * rowBytes)) blocks xq.[first]
        else Avx2Q8.panel weights rowBytes wRows blocks xq first count results

    static member Q4_KRows(row: ReadOnlySpan<byte>, superBlocks: int, xq: QuantizedActivations[], first: int, count: int, results: Span<float32>) =
        let struct (x0, x1, x2, x3) = KernelGuards.rows row superBlocks 144 256 xq first count results
        // One instance per row count: each is the shared body with a constant count, so no
        // per-row branch remains in the hot loop.
        let struct (r0, r1, r2, r3) =
            match count with
            | 4 -> Avx2WeightKernels.Q4Core(row, superBlocks, x0, x1, x2, x3, 4)
            | 3 -> Avx2WeightKernels.Q4Core(row, superBlocks, x0, x1, x2, x3, 3)
            | 2 -> Avx2WeightKernels.Q4Core(row, superBlocks, x0, x1, x2, x3, 2)
            | _ -> Avx2WeightKernels.Q4Core(row, superBlocks, x0, x1, x2, x3, 1)
        KernelGuards.store results count r0 r1 r2 r3

    static member Q6_KRows(row: ReadOnlySpan<byte>, superBlocks: int, xq: QuantizedActivations[], first: int, count: int, results: Span<float32>) =
        let struct (x0, x1, x2, x3) = KernelGuards.rows row superBlocks 210 256 xq first count results
        // One instance per row count: each is the shared body with a constant count, so no
        // per-row branch remains in the hot loop.
        let struct (r0, r1, r2, r3) =
            match count with
            | 4 -> Avx2WeightKernels.Q6Core(row, superBlocks, x0, x1, x2, x3, 4)
            | 3 -> Avx2WeightKernels.Q6Core(row, superBlocks, x0, x1, x2, x3, 3)
            | 2 -> Avx2WeightKernels.Q6Core(row, superBlocks, x0, x1, x2, x3, 2)
            | _ -> Avx2WeightKernels.Q6Core(row, superBlocks, x0, x1, x2, x3, 1)
        KernelGuards.store results count r0 r1 r2 r3

    interface IWeightKernels with
        member _.Isa = X86Avx2
        member _.Description = $"x86-64 %s{CpuFeatures.describe ()}"
        member _.Vector = vector
        member _.DotQ8_0(row, blocks, xq) = Avx2WeightKernels.Q8_0(row, blocks, xq)
        member _.DotQ4_K(row, superBlocks, xq) = Avx2WeightKernels.Q4_K(row, superBlocks, xq)
        member _.DotQ6_K(row, superBlocks, xq) = Avx2WeightKernels.Q6_K(row, superBlocks, xq)
        member _.DotQ4_KRows(row, superBlocks, xq, first, count, results) = Avx2WeightKernels.Q4_KRows(row, superBlocks, xq, first, count, results)
        member _.DotQ6_KRows(row, superBlocks, xq, first, count, results) = Avx2WeightKernels.Q6_KRows(row, superBlocks, xq, first, count, results)
        member _.SumGroups16(q, x, sums) = Avx2Groups.sum q x sums
        member _.DotQ8_0Panel(weights, rowBytes, wRows, blocks, xq, first, count, results) =
            Avx2WeightKernels.Q8_0Panel(weights, rowBytes, wRows, blocks, xq, first, count, results)
