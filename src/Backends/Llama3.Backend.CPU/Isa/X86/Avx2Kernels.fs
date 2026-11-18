namespace Llama3.Backend.Cpu

open System
open System.Buffers.Binary
open System.Runtime.CompilerServices
open System.Runtime.InteropServices
open System.Runtime.Intrinsics
open System.Runtime.Intrinsics.X86
open Llama3.Core

/// x86-64 AVX2 + FMA kernels. Integer dot products follow llama.cpp's scheme:
///   VPMADDUBSW (u8 x s8 -> s16 pairs) -> VPMADDWD (* 1 or * scale -> s32) -> CVTDQ2PS -> VFMADD.
/// Per-block corrections (Q4_K mins, Q6_K -32 offset) are vector dot products of unpacked scales
/// with the pre-scaled activation sums of <see cref="QuantizedActivations"/>.
/// Only instantiate when <c>CpuFeatures.isSupported X86Avx2</c>.
[<Sealed>]
type Avx2Kernels() =
    static let ones16 = Vector256.Create(1s)
    static let mask0F = Vector256.Create(0x0Fuy)
    static let mask30 = Vector256.Create(0x30uy)

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    static let load (data: ReadOnlySpan<byte>) (offset: int) = Vector256.LoadUnsafe(&MemoryMarshal.GetReference data, unativeint offset)

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    static let loadS (data: sbyte[]) (offset: int) = Vector256.LoadUnsafe(&data.[offset])

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    static let loadF (data: float32[]) (offset: int) = Vector256.LoadUnsafe(&data.[offset])

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    static let half (row: ReadOnlySpan<byte>) (o: int) = Numerics.halfToSingle (uint16 row.[o] ||| (uint16 row.[o + 1] <<< 8))

    /// 32 six-bit values * 32 activation quants, weighted by two int8 scales (one per 16 lanes).
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    static let q6Accumulate (acc: Vector256<float32>) (q: Vector256<byte>) (sa: int16) (sb: int16) (xv: Vector256<sbyte>) (factor: float32) =
        let scaleVec = Vector256.Create(Vector128.Create sa, Vector128.Create sb)
        let p32 = Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(q, xv), scaleVec)
        Fma.MultiplyAdd(Avx.ConvertToVector256Single p32, Vector256.Create factor, acc)

    static member Dot(a: ReadOnlySpan<float32>, b: ReadOnlySpan<float32>) : float32 =
        let n = a.Length
        let mutable i = 0
        let mutable result = 0.0f
        if Avx512F.IsSupported && n >= 64 then
            let mutable acc0 = Vector512<float32>.Zero
            let mutable acc1 = Vector512<float32>.Zero
            let mutable acc2 = Vector512<float32>.Zero
            let mutable acc3 = Vector512<float32>.Zero
            while i + 64 <= n do
                acc0 <- Avx512F.FusedMultiplyAdd(Vector512.Create<float32>(a.Slice(i, 16)), Vector512.Create<float32>(b.Slice(i, 16)), acc0)
                acc1 <- Avx512F.FusedMultiplyAdd(Vector512.Create<float32>(a.Slice(i + 16, 16)), Vector512.Create<float32>(b.Slice(i + 16, 16)), acc1)
                acc2 <- Avx512F.FusedMultiplyAdd(Vector512.Create<float32>(a.Slice(i + 32, 16)), Vector512.Create<float32>(b.Slice(i + 32, 16)), acc2)
                acc3 <- Avx512F.FusedMultiplyAdd(Vector512.Create<float32>(a.Slice(i + 48, 16)), Vector512.Create<float32>(b.Slice(i + 48, 16)), acc3)
                i <- i + 64
            result <- Vector512.Sum((acc0 + acc1) + (acc2 + acc3))
        else if n >= 32 then
            let mutable acc0 = Vector256<float32>.Zero
            let mutable acc1 = Vector256<float32>.Zero
            let mutable acc2 = Vector256<float32>.Zero
            let mutable acc3 = Vector256<float32>.Zero
            while i + 32 <= n do
                acc0 <- Fma.MultiplyAdd(Vector256.Create<float32>(a.Slice(i, 8)), Vector256.Create<float32>(b.Slice(i, 8)), acc0)
                acc1 <- Fma.MultiplyAdd(Vector256.Create<float32>(a.Slice(i + 8, 8)), Vector256.Create<float32>(b.Slice(i + 8, 8)), acc1)
                acc2 <- Fma.MultiplyAdd(Vector256.Create<float32>(a.Slice(i + 16, 8)), Vector256.Create<float32>(b.Slice(i + 16, 8)), acc2)
                acc3 <- Fma.MultiplyAdd(Vector256.Create<float32>(a.Slice(i + 24, 8)), Vector256.Create<float32>(b.Slice(i + 24, 8)), acc3)
                i <- i + 32
            result <- Vector256.Sum((acc0 + acc1) + (acc2 + acc3))
        let mutable acc = Vector256<float32>.Zero
        while i + 8 <= n do
            acc <- Fma.MultiplyAdd(Vector256.Create<float32>(a.Slice(i, 8)), Vector256.Create<float32>(b.Slice(i, 8)), acc)
            i <- i + 8
        result <- result + Vector256.Sum acc
        while i < n do
            result <- result + a.[i] * b.[i]
            i <- i + 1
        result

    /// Q8_0 against up to four activation rows: each block's weights are loaded (and |w| taken)
    /// once, then every row runs exactly the operations a single row runs.
    static member inline private Q8Core
        (row: ReadOnlySpan<byte>, blocks: int, x0: QuantizedActivations, x1: QuantizedActivations,
         x2: QuantizedActivations, x3: QuantizedActivations, count: int) =
        let xq0 = x0.Quants
        let xq1 = x1.Quants
        let xq2 = x2.Quants
        let xq3 = x3.Quants
        let xd0 = x0.Scales
        let xd1 = x1.Scales
        let xd2 = x2.Scales
        let xd3 = x3.Scales
        let mutable a0 = Vector256<float32>.Zero
        let mutable a1 = Vector256<float32>.Zero
        let mutable a2 = Vector256<float32>.Zero
        let mutable a3 = Vector256<float32>.Zero
        for b in 0 .. blocks - 1 do
            let o = b * 34
            let wq = (load row (o + 2)).AsSByte()
            let aw = Avx2.Abs wq
            let dw = half row o
            // Signed * signed via |w| (unsigned) * (x * sign(w)).
            a0 <- Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(aw, Avx2.Sign(loadS xq0 (b * 32), wq)), ones16)), Vector256.Create(dw * xd0.[b]), a0)
            if count > 1 then
                a1 <- Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(aw, Avx2.Sign(loadS xq1 (b * 32), wq)), ones16)), Vector256.Create(dw * xd1.[b]), a1)
            if count > 2 then
                a2 <- Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(aw, Avx2.Sign(loadS xq2 (b * 32), wq)), ones16)), Vector256.Create(dw * xd2.[b]), a2)
            if count > 3 then
                a3 <- Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(aw, Avx2.Sign(loadS xq3 (b * 32), wq)), ones16)), Vector256.Create(dw * xd3.[b]), a3)
        struct (Vector256.Sum a0, Vector256.Sum a1, Vector256.Sum a2, Vector256.Sum a3)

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
        let struct (r, _, _, _) = Avx2Kernels.Q8Core(row, blocks, xq, xq, xq, xq, 1)
        r

    static member Q4_K(row: ReadOnlySpan<byte>, superBlocks: int, xq: QuantizedActivations) =
        KernelGuards.check row superBlocks 144 256 xq
        let struct (r, _, _, _) = Avx2Kernels.Q4Core(row, superBlocks, xq, xq, xq, xq, 1)
        r

    static member Q6_K(row: ReadOnlySpan<byte>, superBlocks: int, xq: QuantizedActivations) =
        KernelGuards.check row superBlocks 210 256 xq
        let struct (r, _, _, _) = Avx2Kernels.Q6Core(row, superBlocks, xq, xq, xq, xq, 1)
        r

    static member Q8_0Rows(row: ReadOnlySpan<byte>, blocks: int, xq: QuantizedActivations[], first: int, count: int, results: Span<float32>) =
        let struct (x0, x1, x2, x3) = KernelGuards.rows row blocks 34 32 xq first count results
        // One instance per row count: each is the shared body with a constant count, so no
        // per-row branch remains in the hot loop.
        let struct (r0, r1, r2, r3) =
            match count with
            | 4 -> Avx2Kernels.Q8Core(row, blocks, x0, x1, x2, x3, 4)
            | 3 -> Avx2Kernels.Q8Core(row, blocks, x0, x1, x2, x3, 3)
            | 2 -> Avx2Kernels.Q8Core(row, blocks, x0, x1, x2, x3, 2)
            | _ -> Avx2Kernels.Q8Core(row, blocks, x0, x1, x2, x3, 1)
        KernelGuards.store results count r0 r1 r2 r3

    static member Q4_KRows(row: ReadOnlySpan<byte>, superBlocks: int, xq: QuantizedActivations[], first: int, count: int, results: Span<float32>) =
        let struct (x0, x1, x2, x3) = KernelGuards.rows row superBlocks 144 256 xq first count results
        // One instance per row count: each is the shared body with a constant count, so no
        // per-row branch remains in the hot loop.
        let struct (r0, r1, r2, r3) =
            match count with
            | 4 -> Avx2Kernels.Q4Core(row, superBlocks, x0, x1, x2, x3, 4)
            | 3 -> Avx2Kernels.Q4Core(row, superBlocks, x0, x1, x2, x3, 3)
            | 2 -> Avx2Kernels.Q4Core(row, superBlocks, x0, x1, x2, x3, 2)
            | _ -> Avx2Kernels.Q4Core(row, superBlocks, x0, x1, x2, x3, 1)
        KernelGuards.store results count r0 r1 r2 r3

    static member Q6_KRows(row: ReadOnlySpan<byte>, superBlocks: int, xq: QuantizedActivations[], first: int, count: int, results: Span<float32>) =
        let struct (x0, x1, x2, x3) = KernelGuards.rows row superBlocks 210 256 xq first count results
        // One instance per row count: each is the shared body with a constant count, so no
        // per-row branch remains in the hot loop.
        let struct (r0, r1, r2, r3) =
            match count with
            | 4 -> Avx2Kernels.Q6Core(row, superBlocks, x0, x1, x2, x3, 4)
            | 3 -> Avx2Kernels.Q6Core(row, superBlocks, x0, x1, x2, x3, 3)
            | 2 -> Avx2Kernels.Q6Core(row, superBlocks, x0, x1, x2, x3, 2)
            | _ -> Avx2Kernels.Q6Core(row, superBlocks, x0, x1, x2, x3, 1)
        KernelGuards.store results count r0 r1 r2 r3

    interface ICpuKernels with
        member _.Isa = X86Avx2
        member _.Description = $"x86-64 %s{CpuFeatures.describe ()}"
        member _.DotF32(a, b) = Avx2Kernels.Dot(a, b)
        member _.Axpy(alpha, x, y) = PortableKernels.AxpyImpl(alpha, x, y)
        member _.DotQ8_0(row, blocks, xq) = Avx2Kernels.Q8_0(row, blocks, xq)
        member _.DotQ4_K(row, superBlocks, xq) = Avx2Kernels.Q4_K(row, superBlocks, xq)
        member _.DotQ6_K(row, superBlocks, xq) = Avx2Kernels.Q6_K(row, superBlocks, xq)
        member _.DotQ8_0Rows(row, blocks, xq, first, count, results) = Avx2Kernels.Q8_0Rows(row, blocks, xq, first, count, results)
        member _.DotQ4_KRows(row, superBlocks, xq, first, count, results) = Avx2Kernels.Q4_KRows(row, superBlocks, xq, first, count, results)
        member _.DotQ6_KRows(row, superBlocks, xq, first, count, results) = Avx2Kernels.Q6_KRows(row, superBlocks, xq, first, count, results)
