namespace Llama3.Simd

open System
open System.Buffers.Binary
open System.Runtime.CompilerServices
open System.Runtime.InteropServices
open System.Runtime.Intrinsics
open System.Runtime.Intrinsics.X86

/// The Q8_0 core of the AVX2 kernels: a row's block scales are decoded eight at a time and
/// multiplied by the activation rows' scales as vectors, and each block's product is spread over
/// the lanes by one VPERMPS, instead of a scalar half conversion, multiply and broadcast per block
/// and row. Each block term is the same float product as one block at a time, added in the same
/// order, so the result is the same bits. Its loads skip bounds checks: the entry points validated
/// every length first (KernelGuards).
module internal Avx2Q8Groups =

    /// VPERMPS indices broadcasting lane p.
    let lanes = Array.init 8 (fun p -> Vector256.Create p)

    /// Sixteen int16 ones (VPMADDWD to int32 sums).
    let ones16 = Vector256.Create(1s)

    /// Per-thread scratch of a row's block scales: the raw halves and the singles.
    [<AbstractClass; Sealed>]
    type Scratch private () =
        [<ThreadStatic; DefaultValue>]
        static val mutable private raw: uint32[]
        [<ThreadStatic; DefaultValue>]
        static val mutable private scales: float32[]

        /// The scales of the first <paramref name="full"/> blocks (a multiple of 8) of a Q8_0 row.
        static member Decode(row: ReadOnlySpan<byte>, full: int) : float32[] =
            if isNull Scratch.raw || Scratch.raw.Length < full then
                Scratch.raw <- Array.zeroCreate (max full 128)
                Scratch.scales <- Array.zeroCreate (max full 128)
            let raw = Scratch.raw
            let scales = Scratch.scales
            for b in 0 .. full - 1 do raw.[b] <- uint32 row.[b * 34] ||| (uint32 row.[b * 34 + 1] <<< 8)
            let mutable g = 0
            while g < full do
                (HalfLanes.v256 (Vector256.LoadUnsafe(&MemoryMarshal.GetArrayDataReference raw, unativeint g)))
                    .StoreUnsafe(&MemoryMarshal.GetArrayDataReference scales, unativeint g)
                g <- g + 8
            scales

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let private quants (q: sbyte[]) (offset: int) = Vector256.LoadUnsafe(&MemoryMarshal.GetArrayDataReference q, unativeint offset)

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let private floats (a: float32[]) (offset: int) = Vector256.LoadUnsafe(&MemoryMarshal.GetArrayDataReference a, unativeint offset)

    /// sum(|w| * (x * sign(w))) of one block, as eight int32 sums converted to singles.
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let private block (aw: Vector256<byte>) (wq: Vector256<sbyte>) (x: Vector256<sbyte>) =
        Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(aw, Avx2.Sign(x, wq)), ones16))

    /// Rows x0..x(count-1) against the <paramref name="blocks"/> blocks of a Q8_0 row: with two
    /// rows or more, groups of eight blocks with vector scales, then the remaining blocks one at a
    /// time, into the same accumulator; one row takes every block one at a time.
    let inline private run (row: ReadOnlySpan<byte>) (blocks: int) (x0: QuantizedActivations) (x1: QuantizedActivations) (x2: QuantizedActivations) (x3: QuantizedActivations) (count: int) =
        // One row does not repay decoding the scales first: it takes every block one at a time.
        let full = if count = 1 then 0 else blocks &&& ~~~7
        let scales = if full = 0 then Array.Empty<float32>() else Scratch.Decode(row, full)
        let mutable a0 = Vector256<float32>.Zero
        let mutable a1 = Vector256<float32>.Zero
        let mutable a2 = Vector256<float32>.Zero
        let mutable a3 = Vector256<float32>.Zero
        let q0 = x0.Quants
        let q1 = x1.Quants
        let q2 = x2.Quants
        let q3 = x3.Quants
        let s0 = x0.Scales
        let s1 = x1.Scales
        let s2 = x2.Scales
        let s3 = x3.Scales
        let spreads = lanes
        let mutable g = 0
        while g < full do
            let ws = floats scales g
            let p0 = ws * floats s0 g
            let p1 = if count > 1 then ws * floats s1 g else Vector256<float32>.Zero
            let p2 = if count > 2 then ws * floats s2 g else Vector256<float32>.Zero
            let p3 = if count > 3 then ws * floats s3 g else Vector256<float32>.Zero
            for p in 0 .. 7 do
                let b = g + p
                let wq = (Vector256.LoadUnsafe(&MemoryMarshal.GetReference row, unativeint (b * 34 + 2))).AsSByte()
                let aw = Avx2.Abs wq
                let spread = Unsafe.Add(&MemoryMarshal.GetArrayDataReference spreads, p)
                a0 <- Fma.MultiplyAdd(block aw wq (quants q0 (b * 32)), Avx2.PermuteVar8x32(p0, spread), a0)
                if count > 1 then a1 <- Fma.MultiplyAdd(block aw wq (quants q1 (b * 32)), Avx2.PermuteVar8x32(p1, spread), a1)
                if count > 2 then a2 <- Fma.MultiplyAdd(block aw wq (quants q2 (b * 32)), Avx2.PermuteVar8x32(p2, spread), a2)
                if count > 3 then a3 <- Fma.MultiplyAdd(block aw wq (quants q3 (b * 32)), Avx2.PermuteVar8x32(p3, spread), a3)
            g <- g + 8
        for b in full .. blocks - 1 do
            let o = b * 34
            let wq = (Vector256.LoadUnsafe(&MemoryMarshal.GetReference row, unativeint (o + 2))).AsSByte()
            let aw = Avx2.Abs wq
            let dw = HalfLanes.scalar (uint16 row.[o] ||| (uint16 row.[o + 1] <<< 8))
            a0 <- Fma.MultiplyAdd(block aw wq (quants q0 (b * 32)), Vector256.Create(dw * s0.[b]), a0)
            if count > 1 then a1 <- Fma.MultiplyAdd(block aw wq (quants q1 (b * 32)), Vector256.Create(dw * s1.[b]), a1)
            if count > 2 then a2 <- Fma.MultiplyAdd(block aw wq (quants q2 (b * 32)), Vector256.Create(dw * s2.[b]), a2)
            if count > 3 then a3 <- Fma.MultiplyAdd(block aw wq (quants q3 (b * 32)), Vector256.Create(dw * s3.[b]), a3)
        struct (Vector256.Sum a0, Vector256.Sum a1, Vector256.Sum a2, Vector256.Sum a3)

    // One method per row count, each small, with a constant count.
    let groups1 (row: ReadOnlySpan<byte>) blocks x0 = run row blocks x0 x0 x0 x0 1
    let groups2 (row: ReadOnlySpan<byte>) blocks x0 x1 = run row blocks x0 x1 x1 x1 2
    let groups3 (row: ReadOnlySpan<byte>) blocks x0 x1 x2 = run row blocks x0 x1 x2 x2 3
    let groups4 (row: ReadOnlySpan<byte>) blocks x0 x1 x2 x3 = run row blocks x0 x1 x2 x3 4

/// x86-64 AVX2 + FMA kernels. Integer dot products follow llama.cpp's scheme:
///   VPMADDUBSW (u8 x s8 -> s16 pairs) -> VPMADDWD (* 1 or * scale -> s32) -> CVTDQ2PS -> VFMADD.
/// Per-block corrections (Q4_K mins, Q6_K -32 offset) are vector dot products of unpacked scales
/// with the pre-scaled activation sums of <see cref="QuantizedActivations"/>.
/// Only instantiate when <c>CpuFeatures.isSupported X86Avx2</c>.
[<Sealed>]
type Avx2WeightKernels(vector: VectorKernels) =
    static let ones16 = Avx2Q8Groups.ones16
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
        let struct (r, _, _, _) = Avx2Q8Groups.groups1 row blocks xq
        r

    static member Q4_K(row: ReadOnlySpan<byte>, superBlocks: int, xq: QuantizedActivations) =
        KernelGuards.check row superBlocks 144 256 xq
        let struct (r, _, _, _) = Avx2WeightKernels.Q4Core(row, superBlocks, xq, xq, xq, xq, 1)
        r

    static member Q6_K(row: ReadOnlySpan<byte>, superBlocks: int, xq: QuantizedActivations) =
        KernelGuards.check row superBlocks 210 256 xq
        let struct (r, _, _, _) = Avx2WeightKernels.Q6Core(row, superBlocks, xq, xq, xq, xq, 1)
        r

    static member Q8_0Rows(row: ReadOnlySpan<byte>, blocks: int, xq: QuantizedActivations[], first: int, count: int, results: Span<float32>) =
        let struct (x0, x1, x2, x3) = KernelGuards.rows row blocks 34 32 xq first count results
        // One instance per row count: each is the shared body with a constant count, so no
        // per-row branch remains in the hot loop.
        let struct (r0, r1, r2, r3) =
            match count with
            | 4 -> Avx2Q8Groups.groups4 row blocks x0 x1 x2 x3
            | 3 -> Avx2Q8Groups.groups3 row blocks x0 x1 x2
            | 2 -> Avx2Q8Groups.groups2 row blocks x0 x1
            | _ -> Avx2Q8Groups.groups1 row blocks x0
        KernelGuards.store results count r0 r1 r2 r3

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
        member _.DotQ8_0Rows(row, blocks, xq, first, count, results) = Avx2WeightKernels.Q8_0Rows(row, blocks, xq, first, count, results)
        member _.DotQ4_KRows(row, superBlocks, xq, first, count, results) = Avx2WeightKernels.Q4_KRows(row, superBlocks, xq, first, count, results)
        member _.DotQ6_KRows(row, superBlocks, xq, first, count, results) = Avx2WeightKernels.Q6_KRows(row, superBlocks, xq, first, count, results)
