namespace Llama3.Simd

open System
open System.Buffers.Binary
open System.Runtime.CompilerServices
open System.Runtime.InteropServices
open System.Runtime.Intrinsics
open System.Runtime.Intrinsics.X86

/// The Q8_0 groups of 16 blocks with vector scales, kept in a small module of their own: the JIT
/// keeps its accumulators in registers, its constants are plain static fields (no class
/// initialization check in the loop), and its loads skip bounds checks (the callers validated
/// every length with KernelGuards).
module internal Avx512Q8Groups =

    /// vpermps indices spreading the scale products of a 16-block group over the 16 int32 lanes
    /// of block pair p (2p, 2p + 1): lanes 0-7 take product 2p, lanes 8-15 product 2p + 1.
    let pairLanes = Array.init 8 (fun p -> Vector512.Create<int>(Array.init 16 (fun i -> if i < 8 then 2 * p else 2 * p + 1)))

    /// Q8_0's signed weights become unsigned for vpdpbusd by this XOR (w + 128).
    let bias = Vector512.Create(0x80uy)

    /// Per-thread scratch of a row's block scales: the raw halves and the singles.
    [<AbstractClass; Sealed>]
    type Scratch private () =
        [<ThreadStatic; DefaultValue>]
        static val mutable private raw: uint16[]
        [<ThreadStatic; DefaultValue>]
        static val mutable private scales: float32[]

        /// The scales of the first <paramref name="full"/> blocks of a Q8_0 row (32 halves per
        /// two conversions; the buffers are padded to a multiple of 32).
        static member Decode(row: ReadOnlySpan<byte>, full: int) : float32[] =
            let padded = (full + 31) &&& ~~~31
            if isNull Scratch.raw || Scratch.raw.Length < padded then
                Scratch.raw <- Array.zeroCreate (max padded 128)
                Scratch.scales <- Array.zeroCreate (max padded 128)
            let raw = Scratch.raw
            let scales = Scratch.scales
            for b in 0 .. full - 1 do raw.[b] <- uint16 row.[b * 34] ||| (uint16 row.[b * 34 + 1] <<< 8)
            let mutable g = 0
            while g < full do
                let struct (lo, hi) = Vector512.Widen(Vector512.LoadUnsafe(&raw.[g]))
                (HalfLanes.v512 lo).StoreUnsafe(&scales.[g])
                (HalfLanes.v512 hi).StoreUnsafe(&scales.[g + 16])
                g <- g + 32
            scales

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let private quants (q: sbyte[]) (offset: int) = Vector512.LoadUnsafe(&MemoryMarshal.GetArrayDataReference q, unativeint offset)

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let private floats (a: float32[]) (offset: int) = Vector512.LoadUnsafe(&MemoryMarshal.GetArrayDataReference a, unativeint offset)

    /// Rows x0..x(count-1) against the first <paramref name="full"/> blocks (a multiple of 16) of
    /// a Q8_0 row: per row, sum(int dot x weight scale x row scale) - 128 x sum(weight scale x
    /// row sum), in the order the scalar tail of the caller continues.
    let inline private run (row: ReadOnlySpan<byte>) (full: int) (x0: QuantizedActivations) (x1: QuantizedActivations) (x2: QuantizedActivations) (x3: QuantizedActivations) (count: int) =
        let scales = Scratch.Decode(row, full)
        let mutable a0 = Vector512<float32>.Zero
        let mutable a1 = Vector512<float32>.Zero
        let mutable a2 = Vector512<float32>.Zero
        let mutable a3 = Vector512<float32>.Zero
        let mutable v0 = Vector512<float32>.Zero
        let mutable v1 = Vector512<float32>.Zero
        let mutable v2 = Vector512<float32>.Zero
        let mutable v3 = Vector512<float32>.Zero
        let lanes = pairLanes
        let q0 = x0.Quants
        let q1 = x1.Quants
        let q2 = x2.Quants
        let q3 = x3.Quants
        let mutable g = 0
        while g < full do
            let ws = floats scales g
            let p0 = ws * floats x0.Scales g
            v0 <- Avx512F.FusedMultiplyAdd(ws, floats x0.ScaledSums32 g, v0)
            let p1 = if count > 1 then ws * floats x1.Scales g else Vector512<float32>.Zero
            if count > 1 then v1 <- Avx512F.FusedMultiplyAdd(ws, floats x1.ScaledSums32 g, v1)
            let p2 = if count > 2 then ws * floats x2.Scales g else Vector512<float32>.Zero
            if count > 2 then v2 <- Avx512F.FusedMultiplyAdd(ws, floats x2.ScaledSums32 g, v2)
            let p3 = if count > 3 then ws * floats x3.Scales g else Vector512<float32>.Zero
            if count > 3 then v3 <- Avx512F.FusedMultiplyAdd(ws, floats x3.ScaledSums32 g, v3)
            for p in 0 .. 7 do
                let b = g + 2 * p
                let o = b * 34
                let spread = lanes.[p]
                let low = Vector256.LoadUnsafe(&MemoryMarshal.GetReference row, unativeint (o + 2))
                let high = Vector256.LoadUnsafe(&MemoryMarshal.GetReference row, unativeint (o + 36))
                let weights = Avx512F.InsertVector256(low.ToVector512Unsafe(), high, 1uy) ^^^ bias
                a0 <- Avx512F.FusedMultiplyAdd(Avx512F.ConvertToVector512Single(AvxVnni.V512.MultiplyWideningAndAdd(Vector512<int>.Zero, weights, quants q0 (b * 32))), Avx512F.PermuteVar16x32(p0, spread), a0)
                if count > 1 then
                    a1 <- Avx512F.FusedMultiplyAdd(Avx512F.ConvertToVector512Single(AvxVnni.V512.MultiplyWideningAndAdd(Vector512<int>.Zero, weights, quants q1 (b * 32))), Avx512F.PermuteVar16x32(p1, spread), a1)
                if count > 2 then
                    a2 <- Avx512F.FusedMultiplyAdd(Avx512F.ConvertToVector512Single(AvxVnni.V512.MultiplyWideningAndAdd(Vector512<int>.Zero, weights, quants q2 (b * 32))), Avx512F.PermuteVar16x32(p2, spread), a2)
                if count > 3 then
                    a3 <- Avx512F.FusedMultiplyAdd(Avx512F.ConvertToVector512Single(AvxVnni.V512.MultiplyWideningAndAdd(Vector512<int>.Zero, weights, quants q3 (b * 32))), Avx512F.PermuteVar16x32(p3, spread), a3)
            g <- g + 16
        struct (Vector512.Sum a0 - 128.0f * Vector512.Sum v0,
                Vector512.Sum a1 - 128.0f * Vector512.Sum v1,
                Vector512.Sum a2 - 128.0f * Vector512.Sum v2,
                Vector512.Sum a3 - 128.0f * Vector512.Sum v3)

    // One method per row count, each small, with a constant count.
    let groups1 (row: ReadOnlySpan<byte>) full x0 = run row full x0 x0 x0 x0 1
    let groups2 (row: ReadOnlySpan<byte>) full x0 x1 = run row full x0 x1 x1 x1 2
    let groups3 (row: ReadOnlySpan<byte>) full x0 x1 x2 = run row full x0 x1 x2 x2 3
    let groups4 (row: ReadOnlySpan<byte>) full x0 x1 x2 x3 = run row full x0 x1 x2 x3 4

/// x86-64 AVX-512 (F + BW) with VNNI kernels: VPDPBUSD multiplies 64 unsigned x signed byte pairs
/// and accumulates groups of four into 16 int32 lanes in one instruction (replacing the
/// VPMADDUBSW + VPMADDWD pair of the AVX2 path, at twice the width).
///
///   Q4_K / Q6_K: quant values are unsigned (0..15, 0..63) -> first operand as-is.
///   Q8_0:        signed weights are biased by XOR 0x80 (w + 128 as u8); the extra 128*sum(x) is
///                removed with the per-block activation sums computed at quantization time.
///
/// Available on Ice Lake / Rocket Lake / Sapphire Rapids and newer Intel, and AMD Zen 4 / Zen 5.
/// Only instantiate when <c>CpuFeatures.isSupported X86Avx512Vnni</c>.
[<Sealed>]
type Avx512VnniWeightKernels(vector: VectorKernels) =
    static let mask0F = Vector512.Create(0x0Fuy)
    static let mask30 = Vector512.Create(0x30uy)
    static let bias = Vector512.Create(0x80uy)
    /// pshufb masks replicating scale bytes 0..3 (resp. 4..7) four times each.
    static let replicateLow = Vector128.Create(0uy, 0uy, 0uy, 0uy, 1uy, 1uy, 1uy, 1uy, 2uy, 2uy, 2uy, 2uy, 3uy, 3uy, 3uy, 3uy)
    static let replicateHigh = Vector128.Create(4uy, 4uy, 4uy, 4uy, 5uy, 5uy, 5uy, 5uy, 6uy, 6uy, 6uy, 6uy, 7uy, 7uy, 7uy, 7uy)

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    static let load512 (data: ReadOnlySpan<byte>) (offset: int) = Vector512.LoadUnsafe(&MemoryMarshal.GetReference data, unativeint offset)

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    static let load256 (data: ReadOnlySpan<byte>) (offset: int) = Vector256.LoadUnsafe(&MemoryMarshal.GetReference data, unativeint offset)

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    static let load512s (data: sbyte[]) (offset: int) = Vector512.LoadUnsafe(&data.[offset])

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    static let load256s (data: sbyte[]) (offset: int) = Vector256.LoadUnsafe(&data.[offset])

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    static let half (row: ReadOnlySpan<byte>) (o: int) = HalfLanes.scalar (uint16 row.[o] ||| (uint16 row.[o + 1] <<< 8))

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    static let dpbusd (u: Vector512<byte>) (s: Vector512<sbyte>) =
        AvxVnni.V512.MultiplyWideningAndAdd(Vector512<int>.Zero, u, s)

    /// Two scalars, each broadcast to one 256-bit half.
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    static let halves (a: float32) (b: float32) = Vector512.Create(Vector256.Create a, Vector256.Create b)

    /// Q8_0 against up to four activation rows: one 64-byte load and the XOR bias of two blocks'
    /// weights are shared, then every row runs exactly the operations a single row runs. Whole
    /// groups of 16 blocks run with vector scales: the weight scales decoded 32 at a time, the
    /// products with an activation row's scales one multiply per group, spread over each block
    /// pair's lanes by one vpermps, and the 128 x sum(x) correction of the bias as one FMA per
    /// group; the blocks after the last whole group take their scales one pair at a time.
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
        let ss32x0 = x0.ScaledSums32
        let ss32x1 = x1.ScaledSums32
        let ss32x2 = x2.ScaledSums32
        let ss32x3 = x3.ScaledSums32
        let mutable a0 = Vector512<float32>.Zero
        let mutable a1 = Vector512<float32>.Zero
        let mutable a2 = Vector512<float32>.Zero
        let mutable a3 = Vector512<float32>.Zero
        let mutable c0 = 0.0f
        let mutable c1 = 0.0f
        let mutable c2 = 0.0f
        let mutable c3 = 0.0f
        let mutable t0 = 0.0f
        let mutable t1 = 0.0f
        let mutable t2 = 0.0f
        let mutable t3 = 0.0f
        let full = blocks &&& ~~~15
        let struct (g0, g1, g2, g3) =
            if full = 0 then struct (0.0f, 0.0f, 0.0f, 0.0f)
            else
                match count with
                | 1 -> Avx512Q8Groups.groups1 row full x0
                | 2 -> Avx512Q8Groups.groups2 row full x0 x1
                | 3 -> Avx512Q8Groups.groups3 row full x0 x1 x2
                | _ -> Avx512Q8Groups.groups4 row full x0 x1 x2 x3
        let mutable b = full
        while b + 1 < blocks do
            let o0 = b * 34
            let o1 = o0 + 34
            let biased = Vector512.Create(load256 row (o0 + 2), load256 row (o1 + 2)) ^^^ bias
            let d0 = half row o0
            let d1 = half row o1
            a0 <- Avx512F.FusedMultiplyAdd(Avx512F.ConvertToVector512Single(dpbusd biased (Vector512.Create(load256s xq0 (b * 32), load256s xq0 (b * 32 + 32)))), halves (d0 * xd0.[b]) (d1 * xd0.[b + 1]), a0)
            c0 <- c0 + 128.0f * (d0 * ss32x0.[b] + d1 * ss32x0.[b + 1])
            if count > 1 then
                a1 <- Avx512F.FusedMultiplyAdd(Avx512F.ConvertToVector512Single(dpbusd biased (Vector512.Create(load256s xq1 (b * 32), load256s xq1 (b * 32 + 32)))), halves (d0 * xd1.[b]) (d1 * xd1.[b + 1]), a1)
                c1 <- c1 + 128.0f * (d0 * ss32x1.[b] + d1 * ss32x1.[b + 1])
            if count > 2 then
                a2 <- Avx512F.FusedMultiplyAdd(Avx512F.ConvertToVector512Single(dpbusd biased (Vector512.Create(load256s xq2 (b * 32), load256s xq2 (b * 32 + 32)))), halves (d0 * xd2.[b]) (d1 * xd2.[b + 1]), a2)
                c2 <- c2 + 128.0f * (d0 * ss32x2.[b] + d1 * ss32x2.[b + 1])
            if count > 3 then
                a3 <- Avx512F.FusedMultiplyAdd(Avx512F.ConvertToVector512Single(dpbusd biased (Vector512.Create(load256s xq3 (b * 32), load256s xq3 (b * 32 + 32)))), halves (d0 * xd3.[b]) (d1 * xd3.[b + 1]), a3)
                c3 <- c3 + 128.0f * (d0 * ss32x3.[b] + d1 * ss32x3.[b + 1])
            b <- b + 2
        if b < blocks then
            let o = b * 34
            let dw = half row o
            let mutable isum = 0
            for i in 0 .. 31 do
                isum <- isum + int (sbyte row.[o + 2 + i]) * int xq0.[b * 32 + i]
            t0 <- float32 isum * dw * xd0.[b]
            if count > 1 then
                let mutable isum = 0
                for i in 0 .. 31 do
                    isum <- isum + int (sbyte row.[o + 2 + i]) * int xq1.[b * 32 + i]
                t1 <- float32 isum * dw * xd1.[b]
            if count > 2 then
                let mutable isum = 0
                for i in 0 .. 31 do
                    isum <- isum + int (sbyte row.[o + 2 + i]) * int xq2.[b * 32 + i]
                t2 <- float32 isum * dw * xd2.[b]
            if count > 3 then
                let mutable isum = 0
                for i in 0 .. 31 do
                    isum <- isum + int (sbyte row.[o + 2 + i]) * int xq3.[b * 32 + i]
                t3 <- float32 isum * dw * xd3.[b]
        struct (g0 + (Vector512.Sum a0 - c0 + t0),
                g1 + (Vector512.Sum a1 - c1 + t1),
                g2 + (Vector512.Sum a2 - c2 + t2),
                g3 + (Vector512.Sum a3 - c3 + t3))

    /// Q4_K against up to four rows. One 64-byte load covers the quants of sub-block pairs p and
    /// p+1; low nibbles feed sub-blocks 2p / 2p+2, high nibbles 2p+1 / 2p+3 (activation halves
    /// gathered to match). Scales, mins and nibbles are unpacked once for all rows.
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
        let mutable a0 = Vector512<float32>.Zero
        let mutable a1 = Vector512<float32>.Zero
        let mutable a2 = Vector512<float32>.Zero
        let mutable a3 = Vector512<float32>.Zero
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
            let md = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(Vector128.CreateScalar(minBytes).AsByte())) * Vector256.Create dmin
            m0 <- Fma.MultiplyAdd(md, Vector256.LoadUnsafe(&ss32x0.[blk0]), m0)
            if count > 1 then
                m1 <- Fma.MultiplyAdd(md, Vector256.LoadUnsafe(&ss32x1.[blk0]), m1)
            if count > 2 then
                m2 <- Fma.MultiplyAdd(md, Vector256.LoadUnsafe(&ss32x2.[blk0]), m2)
            if count > 3 then
                m3 <- Fma.MultiplyAdd(md, Vector256.LoadUnsafe(&ss32x3.[blk0]), m3)
            for pp in 0 .. 1 do
                let v = load512 row (o + 16 + pp * 64)
                let lo = v &&& mask0F
                let hi = Avx512BW.ShiftRightLogical(v.AsUInt16(), 4uy).AsByte() &&& mask0F
                let e0 = sb * 256 + 128 * pp
                let j = 4 * pp
                let bb = blk0 + j
                let d0 = d * float32 (Q4KScales.byteAt scales j)
                let d1 = d * float32 (Q4KScales.byteAt scales (j + 1))
                let d2 = d * float32 (Q4KScales.byteAt scales (j + 2))
                let d3 = d * float32 (Q4KScales.byteAt scales (j + 3))
                a0 <- Avx512F.FusedMultiplyAdd(Avx512F.ConvertToVector512Single(dpbusd lo (Vector512.Create(load256s xq0 e0, load256s xq0 (e0 + 64)))), halves (d0 * xd0.[bb]) (d2 * xd0.[bb + 2]), a0)
                a0 <- Avx512F.FusedMultiplyAdd(Avx512F.ConvertToVector512Single(dpbusd hi (Vector512.Create(load256s xq0 (e0 + 32), load256s xq0 (e0 + 96)))), halves (d1 * xd0.[bb + 1]) (d3 * xd0.[bb + 3]), a0)
                if count > 1 then
                    a1 <- Avx512F.FusedMultiplyAdd(Avx512F.ConvertToVector512Single(dpbusd lo (Vector512.Create(load256s xq1 e0, load256s xq1 (e0 + 64)))), halves (d0 * xd1.[bb]) (d2 * xd1.[bb + 2]), a1)
                    a1 <- Avx512F.FusedMultiplyAdd(Avx512F.ConvertToVector512Single(dpbusd hi (Vector512.Create(load256s xq1 (e0 + 32), load256s xq1 (e0 + 96)))), halves (d1 * xd1.[bb + 1]) (d3 * xd1.[bb + 3]), a1)
                if count > 2 then
                    a2 <- Avx512F.FusedMultiplyAdd(Avx512F.ConvertToVector512Single(dpbusd lo (Vector512.Create(load256s xq2 e0, load256s xq2 (e0 + 64)))), halves (d0 * xd2.[bb]) (d2 * xd2.[bb + 2]), a2)
                    a2 <- Avx512F.FusedMultiplyAdd(Avx512F.ConvertToVector512Single(dpbusd hi (Vector512.Create(load256s xq2 (e0 + 32), load256s xq2 (e0 + 96)))), halves (d1 * xd2.[bb + 1]) (d3 * xd2.[bb + 3]), a2)
                if count > 3 then
                    a3 <- Avx512F.FusedMultiplyAdd(Avx512F.ConvertToVector512Single(dpbusd lo (Vector512.Create(load256s xq3 e0, load256s xq3 (e0 + 64)))), halves (d0 * xd3.[bb]) (d2 * xd3.[bb + 2]), a3)
                    a3 <- Avx512F.FusedMultiplyAdd(Avx512F.ConvertToVector512Single(dpbusd hi (Vector512.Create(load256s xq3 (e0 + 32), load256s xq3 (e0 + 96)))), halves (d1 * xd3.[bb + 1]) (d3 * xd3.[bb + 3]), a3)
        struct (Vector512.Sum a0 - Vector256.Sum m0, Vector512.Sum a1 - Vector256.Sum m1,
                Vector512.Sum a2 - Vector256.Sum m2, Vector512.Sum a3 - Vector256.Sum m3)

    /// Q6_K against up to four rows. Per half super-block: ql0||ql1 is one 64-byte load; the 2-bit
    /// planes of qh are merged per 256-bit half so that q01 covers elements [0, 64) and q23
    /// [64, 128) of the half, both contiguous in the activations. Each group of 4 int32 lanes is one
    /// 16-element scale group. Planes and scales are built once for all rows.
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
        let mutable a0 = Vector512<float32>.Zero
        let mutable a1 = Vector512<float32>.Zero
        let mutable a2 = Vector512<float32>.Zero
        let mutable a3 = Vector512<float32>.Zero
        let mutable c0 = Vector512<float32>.Zero
        let mutable c1 = Vector512<float32>.Zero
        let mutable c2 = Vector512<float32>.Zero
        let mutable c3 = Vector512<float32>.Zero
        for sb in 0 .. superBlocks - 1 do
            let o = sb * 210
            let d = half row (o + 208)
            // sum((q - 32)*x) = sum(q*x) - 32*sum(x): all 16 scale groups of the super-block in one FMA.
            let scaled =
                Avx512F.ConvertToVector512Single(Avx512F.ConvertToVector512Int32(Vector128.LoadUnsafe(&MemoryMarshal.GetReference row, unativeint (o + 192)).AsSByte()))
                * Vector512.Create(32.0f * d)
            c0 <- Avx512F.FusedMultiplyAdd(scaled, Vector512.LoadUnsafe(&ss16x0.[sb * 16]), c0)
            if count > 1 then
                c1 <- Avx512F.FusedMultiplyAdd(scaled, Vector512.LoadUnsafe(&ss16x1.[sb * 16]), c1)
            if count > 2 then
                c2 <- Avx512F.FusedMultiplyAdd(scaled, Vector512.LoadUnsafe(&ss16x2.[sb * 16]), c2)
            if count > 3 then
                c3 <- Avx512F.FusedMultiplyAdd(scaled, Vector512.LoadUnsafe(&ss16x3.[sb * 16]), c3)
            for n in 0 .. 1 do
                let scOff = o + 192 + n * 8
                let e0 = sb * 256 + n * 128
                let l = load512 row (o + n * 64)
                let qh = load256 row (o + 128 + n * 32)
                let h = Vector512.Create(qh, qh)
                let pa = Avx512BW.ShiftLeftLogical(h.AsUInt16(), 4uy).AsByte() &&& mask30
                let pb = Avx512BW.ShiftLeftLogical(h.AsUInt16(), 2uy).AsByte() &&& mask30
                let pc = h &&& mask30
                let pd = Avx512BW.ShiftRightLogical(h.AsUInt16(), 2uy).AsByte() &&& mask30
                let q01 = (l &&& mask0F) ||| Vector512.Create(pa.GetLower(), pb.GetUpper())
                let q23 = (Avx512BW.ShiftRightLogical(l.AsUInt16(), 4uy).AsByte() &&& mask0F) ||| Vector512.Create(pc.GetLower(), pd.GetUpper())
                // Eight int8 scales -> two vectors of 16 int32 (each scale replicated over 4 lanes).
                let scales = Vector128.CreateScalar(BinaryPrimitives.ReadInt64LittleEndian(row.Slice(scOff, 8))).AsByte()
                let s01 = Avx512F.ConvertToVector512Int32(Ssse3.Shuffle(scales, replicateLow).AsSByte())
                let s23 = Avx512F.ConvertToVector512Int32(Ssse3.Shuffle(scales, replicateHigh).AsSByte())
                let blk = e0 / 32
                a0 <- Avx512F.FusedMultiplyAdd(Avx512F.ConvertToVector512Single(Avx512F.MultiplyLow(dpbusd q01 (load512s xq0 e0), s01)), halves (d * xd0.[blk]) (d * xd0.[blk + 1]), a0)
                a0 <- Avx512F.FusedMultiplyAdd(Avx512F.ConvertToVector512Single(Avx512F.MultiplyLow(dpbusd q23 (load512s xq0 (e0 + 64)), s23)), halves (d * xd0.[blk + 2]) (d * xd0.[blk + 3]), a0)
                if count > 1 then
                    a1 <- Avx512F.FusedMultiplyAdd(Avx512F.ConvertToVector512Single(Avx512F.MultiplyLow(dpbusd q01 (load512s xq1 e0), s01)), halves (d * xd1.[blk]) (d * xd1.[blk + 1]), a1)
                    a1 <- Avx512F.FusedMultiplyAdd(Avx512F.ConvertToVector512Single(Avx512F.MultiplyLow(dpbusd q23 (load512s xq1 (e0 + 64)), s23)), halves (d * xd1.[blk + 2]) (d * xd1.[blk + 3]), a1)
                if count > 2 then
                    a2 <- Avx512F.FusedMultiplyAdd(Avx512F.ConvertToVector512Single(Avx512F.MultiplyLow(dpbusd q01 (load512s xq2 e0), s01)), halves (d * xd2.[blk]) (d * xd2.[blk + 1]), a2)
                    a2 <- Avx512F.FusedMultiplyAdd(Avx512F.ConvertToVector512Single(Avx512F.MultiplyLow(dpbusd q23 (load512s xq2 (e0 + 64)), s23)), halves (d * xd2.[blk + 2]) (d * xd2.[blk + 3]), a2)
                if count > 3 then
                    a3 <- Avx512F.FusedMultiplyAdd(Avx512F.ConvertToVector512Single(Avx512F.MultiplyLow(dpbusd q01 (load512s xq3 e0), s01)), halves (d * xd3.[blk]) (d * xd3.[blk + 1]), a3)
                    a3 <- Avx512F.FusedMultiplyAdd(Avx512F.ConvertToVector512Single(Avx512F.MultiplyLow(dpbusd q23 (load512s xq3 (e0 + 64)), s23)), halves (d * xd3.[blk + 2]) (d * xd3.[blk + 3]), a3)
        struct (Vector512.Sum a0 - Vector512.Sum c0, Vector512.Sum a1 - Vector512.Sum c1,
                Vector512.Sum a2 - Vector512.Sum c2, Vector512.Sum a3 - Vector512.Sum c3)

    static member Q8_0(row: ReadOnlySpan<byte>, blocks: int, xq: QuantizedActivations) =
        KernelGuards.check row blocks 34 32 xq
        let struct (r, _, _, _) = Avx512VnniWeightKernels.Q8Core(row, blocks, xq, xq, xq, xq, 1)
        r

    static member Q4_K(row: ReadOnlySpan<byte>, superBlocks: int, xq: QuantizedActivations) =
        KernelGuards.check row superBlocks 144 256 xq
        let struct (r, _, _, _) = Avx512VnniWeightKernels.Q4Core(row, superBlocks, xq, xq, xq, xq, 1)
        r

    static member Q6_K(row: ReadOnlySpan<byte>, superBlocks: int, xq: QuantizedActivations) =
        KernelGuards.check row superBlocks 210 256 xq
        let struct (r, _, _, _) = Avx512VnniWeightKernels.Q6Core(row, superBlocks, xq, xq, xq, xq, 1)
        r

    // One method per row count: each is the shared body with a constant count, so no per-row
    // branch remains in its hot loop, and each stays small enough for the JIT to optimize fully.
    static member private Q8x4(row: ReadOnlySpan<byte>, blocks, x0, x1, x2, x3) = Avx512VnniWeightKernels.Q8Core(row, blocks, x0, x1, x2, x3, 4)
    static member private Q8x3(row: ReadOnlySpan<byte>, blocks, x0, x1, x2, x3) = Avx512VnniWeightKernels.Q8Core(row, blocks, x0, x1, x2, x3, 3)
    static member private Q8x2(row: ReadOnlySpan<byte>, blocks, x0, x1, x2, x3) = Avx512VnniWeightKernels.Q8Core(row, blocks, x0, x1, x2, x3, 2)

    static member Q8_0Rows(row: ReadOnlySpan<byte>, blocks: int, xq: QuantizedActivations[], first: int, count: int, results: Span<float32>) =
        let struct (x0, x1, x2, x3) = KernelGuards.rows row blocks 34 32 xq first count results
        let struct (r0, r1, r2, r3) =
            match count with
            | 4 -> Avx512VnniWeightKernels.Q8x4(row, blocks, x0, x1, x2, x3)
            | 3 -> Avx512VnniWeightKernels.Q8x3(row, blocks, x0, x1, x2, x3)
            | 2 -> Avx512VnniWeightKernels.Q8x2(row, blocks, x0, x1, x2, x3)
            | _ ->
                let struct (r, _, _, _) = Avx512VnniWeightKernels.Q8Core(row, blocks, x0, x1, x2, x3, 1)
                struct (r, 0.0f, 0.0f, 0.0f)
        KernelGuards.store results count r0 r1 r2 r3

    static member Q4_KRows(row: ReadOnlySpan<byte>, superBlocks: int, xq: QuantizedActivations[], first: int, count: int, results: Span<float32>) =
        let struct (x0, x1, x2, x3) = KernelGuards.rows row superBlocks 144 256 xq first count results
        // One instance per row count: each is the shared body with a constant count, so no
        // per-row branch remains in the hot loop.
        let struct (r0, r1, r2, r3) =
            match count with
            | 4 -> Avx512VnniWeightKernels.Q4Core(row, superBlocks, x0, x1, x2, x3, 4)
            | 3 -> Avx512VnniWeightKernels.Q4Core(row, superBlocks, x0, x1, x2, x3, 3)
            | 2 -> Avx512VnniWeightKernels.Q4Core(row, superBlocks, x0, x1, x2, x3, 2)
            | _ -> Avx512VnniWeightKernels.Q4Core(row, superBlocks, x0, x1, x2, x3, 1)
        KernelGuards.store results count r0 r1 r2 r3

    static member Q6_KRows(row: ReadOnlySpan<byte>, superBlocks: int, xq: QuantizedActivations[], first: int, count: int, results: Span<float32>) =
        let struct (x0, x1, x2, x3) = KernelGuards.rows row superBlocks 210 256 xq first count results
        // One instance per row count: each is the shared body with a constant count, so no
        // per-row branch remains in the hot loop.
        let struct (r0, r1, r2, r3) =
            match count with
            | 4 -> Avx512VnniWeightKernels.Q6Core(row, superBlocks, x0, x1, x2, x3, 4)
            | 3 -> Avx512VnniWeightKernels.Q6Core(row, superBlocks, x0, x1, x2, x3, 3)
            | 2 -> Avx512VnniWeightKernels.Q6Core(row, superBlocks, x0, x1, x2, x3, 2)
            | _ -> Avx512VnniWeightKernels.Q6Core(row, superBlocks, x0, x1, x2, x3, 1)
        KernelGuards.store results count r0 r1 r2 r3

    interface IWeightKernels with
        member _.Isa = X86Avx512Vnni
        member _.Description = $"x86-64 %s{CpuFeatures.describe ()}"
        member _.Vector = vector
        member _.DotQ8_0(row, blocks, xq) = Avx512VnniWeightKernels.Q8_0(row, blocks, xq)
        member _.DotQ4_K(row, superBlocks, xq) = Avx512VnniWeightKernels.Q4_K(row, superBlocks, xq)
        member _.DotQ6_K(row, superBlocks, xq) = Avx512VnniWeightKernels.Q6_K(row, superBlocks, xq)
        member _.DotQ8_0Rows(row, blocks, xq, first, count, results) = Avx512VnniWeightKernels.Q8_0Rows(row, blocks, xq, first, count, results)
        member _.DotQ4_KRows(row, superBlocks, xq, first, count, results) = Avx512VnniWeightKernels.Q4_KRows(row, superBlocks, xq, first, count, results)
        member _.DotQ6_KRows(row, superBlocks, xq, first, count, results) = Avx512VnniWeightKernels.Q6_KRows(row, superBlocks, xq, first, count, results)
