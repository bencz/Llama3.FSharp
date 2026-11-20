namespace Llama3.Simd

open System
open System.Buffers.Binary
open System.Runtime.CompilerServices
open System.Runtime.InteropServices
open System.Runtime.Intrinsics
open System.Runtime.Intrinsics.Arm

/// The Q8_0 core of the NEON kernels: a row's block scales are decoded four at a time and
/// multiplied by the activation rows' scales as vectors, and each block's product is spread over
/// the lanes by one TBL, instead of a scalar half conversion, multiply and duplicate per block and
/// row. Each block term is the same float product as one block at a time, added in the same order,
/// so the result is the same bits. Its loads skip bounds checks: the entry points validated every
/// length first (KernelGuards).
module internal NeonQ8Groups =

    /// TBL indices broadcasting float lane p (bytes 4p .. 4p + 3, four times).
    let lanes = Array.init 4 (fun p -> Vector128.Create<byte>(ReadOnlySpan<byte>(Array.init 16 (fun i -> byte (4 * p + (i &&& 3))))))

    /// Per-thread scratch of a row's block scales: the raw halves and the singles.
    [<AbstractClass; Sealed>]
    type Scratch private () =
        [<ThreadStatic; DefaultValue>]
        static val mutable private raw: uint32[]
        [<ThreadStatic; DefaultValue>]
        static val mutable private scales: float32[]

        /// The scales of the first <paramref name="full"/> blocks (a multiple of 4) of a Q8_0 row.
        static member Decode(row: ReadOnlySpan<byte>, full: int) : float32[] =
            if isNull Scratch.raw || Scratch.raw.Length < full then
                Scratch.raw <- Array.zeroCreate (max full 128)
                Scratch.scales <- Array.zeroCreate (max full 128)
            let raw = Scratch.raw
            let scales = Scratch.scales
            for b in 0 .. full - 1 do raw.[b] <- uint32 row.[b * 34] ||| (uint32 row.[b * 34 + 1] <<< 8)
            let mutable g = 0
            while g < full do
                (HalfLanes.v128 (Vector128.LoadUnsafe(&MemoryMarshal.GetArrayDataReference raw, unativeint g)))
                    .StoreUnsafe(&MemoryMarshal.GetArrayDataReference scales, unativeint g)
                g <- g + 4
            scales

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let private quants (q: sbyte[]) (offset: int) = Vector128.LoadUnsafe(&MemoryMarshal.GetArrayDataReference q, unativeint offset)

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let private floats (a: float32[]) (offset: int) = Vector128.LoadUnsafe(&MemoryMarshal.GetArrayDataReference a, unativeint offset)

    /// acc[i] += sum_{k<4} a[4i+k]*b[4i+k] (SDOT, or SMULL/SMULL2 + SADALP without DotProd).
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let dot16 (acc: Vector128<int>) (a: Vector128<sbyte>) (b: Vector128<sbyte>) : Vector128<int> =
        if Dp.IsSupported then Dp.DotProduct(acc, a, b)
        else
            let lo = AdvSimd.MultiplyWideningLower(a.GetLower(), b.GetLower())
            let hi = AdvSimd.MultiplyWideningUpper(a, b)
            AdvSimd.AddPairwiseWideningAndAdd(AdvSimd.AddPairwiseWideningAndAdd(acc, lo), hi)

    /// One block's 32 products as four int32 sums converted to singles.
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let private block (w0: Vector128<sbyte>) (w1: Vector128<sbyte>) (q: sbyte[]) (e: int) =
        AdvSimd.ConvertToSingle(dot16 (dot16 Vector128<int>.Zero w0 (quants q e)) w1 (quants q (e + 16)))

    /// Rows x0..x(count-1) against the <paramref name="blocks"/> blocks of a Q8_0 row: with two
    /// rows or more, groups of four blocks with vector scales, then the remaining blocks one at a
    /// time, into the same accumulator; one row takes every block one at a time.
    let inline private run (row: ReadOnlySpan<byte>) (blocks: int) (x0: QuantizedActivations) (x1: QuantizedActivations) (x2: QuantizedActivations) (x3: QuantizedActivations) (count: int) =
        // One row does not repay decoding the scales first: it takes every block one at a time.
        let full = if count = 1 then 0 else blocks &&& ~~~3
        let scales = if full = 0 then Array.Empty<float32>() else Scratch.Decode(row, full)
        let mutable a0 = Vector128<float32>.Zero
        let mutable a1 = Vector128<float32>.Zero
        let mutable a2 = Vector128<float32>.Zero
        let mutable a3 = Vector128<float32>.Zero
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
            let p0 = (ws * floats s0 g).AsByte()
            let p1 = if count > 1 then (ws * floats s1 g).AsByte() else Vector128<byte>.Zero
            let p2 = if count > 2 then (ws * floats s2 g).AsByte() else Vector128<byte>.Zero
            let p3 = if count > 3 then (ws * floats s3 g).AsByte() else Vector128<byte>.Zero
            for p in 0 .. 3 do
                let b = g + p
                let w0 = (Vector128.LoadUnsafe(&MemoryMarshal.GetReference row, unativeint (b * 34 + 2))).AsSByte()
                let w1 = (Vector128.LoadUnsafe(&MemoryMarshal.GetReference row, unativeint (b * 34 + 18))).AsSByte()
                let spread = Unsafe.Add(&MemoryMarshal.GetArrayDataReference spreads, p)
                a0 <- AdvSimd.FusedMultiplyAdd(a0, block w0 w1 q0 (b * 32), AdvSimd.Arm64.VectorTableLookup(p0, spread).AsSingle())
                if count > 1 then a1 <- AdvSimd.FusedMultiplyAdd(a1, block w0 w1 q1 (b * 32), AdvSimd.Arm64.VectorTableLookup(p1, spread).AsSingle())
                if count > 2 then a2 <- AdvSimd.FusedMultiplyAdd(a2, block w0 w1 q2 (b * 32), AdvSimd.Arm64.VectorTableLookup(p2, spread).AsSingle())
                if count > 3 then a3 <- AdvSimd.FusedMultiplyAdd(a3, block w0 w1 q3 (b * 32), AdvSimd.Arm64.VectorTableLookup(p3, spread).AsSingle())
            g <- g + 4
        for b in full .. blocks - 1 do
            let o = b * 34
            let w0 = (Vector128.LoadUnsafe(&MemoryMarshal.GetReference row, unativeint (o + 2))).AsSByte()
            let w1 = (Vector128.LoadUnsafe(&MemoryMarshal.GetReference row, unativeint (o + 18))).AsSByte()
            let dw = HalfLanes.scalar (uint16 row.[o] ||| (uint16 row.[o + 1] <<< 8))
            a0 <- AdvSimd.FusedMultiplyAdd(a0, block w0 w1 q0 (b * 32), Vector128.Create(dw * s0.[b]))
            if count > 1 then a1 <- AdvSimd.FusedMultiplyAdd(a1, block w0 w1 q1 (b * 32), Vector128.Create(dw * s1.[b]))
            if count > 2 then a2 <- AdvSimd.FusedMultiplyAdd(a2, block w0 w1 q2 (b * 32), Vector128.Create(dw * s2.[b]))
            if count > 3 then a3 <- AdvSimd.FusedMultiplyAdd(a3, block w0 w1 q3 (b * 32), Vector128.Create(dw * s3.[b]))
        struct (Vector128.Sum a0, Vector128.Sum a1, Vector128.Sum a2, Vector128.Sum a3)

    // One method per row count, each small, with a constant count.
    let groups1 (row: ReadOnlySpan<byte>) blocks x0 = run row blocks x0 x0 x0 x0 1
    let groups2 (row: ReadOnlySpan<byte>) blocks x0 x1 = run row blocks x0 x1 x1 x1 2
    let groups3 (row: ReadOnlySpan<byte>) blocks x0 x1 x2 = run row blocks x0 x1 x2 x2 3
    let groups4 (row: ReadOnlySpan<byte>) blocks x0 x1 x2 x3 = run row blocks x0 x1 x2 x3 4

/// ARM64 AdvSimd (NEON) kernels. Every quantized value fits in a signed byte (Q8_0 in [-127,127],
/// Q4_K nibbles in [0,15], Q6_K in [0,63]), so all formats use one signed int8 dot primitive:
///   - SDOT (Dp.DotProduct, ARMv8.2 DotProd: Apple M*, Graviton2+, Cortex-A76+) when available,
///   - otherwise SMULL/SMULL2 + SADALP (widening multiply, pairwise accumulate).
/// Only instantiate when <c>CpuFeatures.isSupported ArmNeon</c>.
[<Sealed>]
type NeonWeightKernels(vector: VectorKernels) =
    static let mask0F = Vector128.Create(0x0Fuy)
    static let mask30 = Vector128.Create(0x30uy)

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    static let load (data: ReadOnlySpan<byte>) (offset: int) = Vector128.LoadUnsafe(&MemoryMarshal.GetReference data, unativeint offset)

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    static let loadS (data: sbyte[]) (offset: int) = Vector128.LoadUnsafe(&data.[offset])

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    static let half (row: ReadOnlySpan<byte>) (o: int) = HalfLanes.scalar (uint16 row.[o] ||| (uint16 row.[o + 1] <<< 8))

    /// One 16-value Q6_K group (unsigned 6-bit quants) * activations, scaled into the accumulator.
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    static let q6Step (acc: Vector128<float32>) (q: Vector128<byte>) (x: Vector128<sbyte>) (factor: float32) =
        AdvSimd.FusedMultiplyAdd(acc, AdvSimd.ConvertToSingle(NeonQ8Groups.dot16 Vector128<int>.Zero (q.AsSByte()) x), Vector128.Create factor)

    /// Q4_K against up to four rows: scales, mins and nibble planes are unpacked once.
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
        let sm16x0 = x0.Sums16
        let sm16x1 = x1.Sums16
        let sm16x2 = x2.Sums16
        let sm16x3 = x3.Sums16
        let mutable a0 = Vector128<float32>.Zero
        let mutable a1 = Vector128<float32>.Zero
        let mutable a2 = Vector128<float32>.Zero
        let mutable a3 = Vector128<float32>.Zero
        let mutable c0 = 0.0f
        let mutable c1 = 0.0f
        let mutable c2 = 0.0f
        let mutable c3 = 0.0f
        for sb in 0 .. superBlocks - 1 do
            let o = sb * 144
            let d = half row o
            let dmin = half row (o + 2)
            let scaleBytes = row.Slice(o + 4, 12)
            for p in 0 .. 3 do
                let struct (sc0, m0) = Q4KScales.scaleMin (2 * p) scaleBytes
                let struct (sc1, m1) = Q4KScales.scaleMin (2 * p + 1) scaleBytes
                let e = sb * 256 + p * 64
                let blk = e / 32
                let v0 = load row (o + 16 + p * 32)
                let v1 = load row (o + 32 + p * 32)
                let l0 = AdvSimd.And(v0, mask0F).AsSByte()
                let l1 = AdvSimd.And(v1, mask0F).AsSByte()
                let h0 = AdvSimd.ShiftRightLogical(v0, 4uy).AsSByte()
                let h1 = AdvSimd.ShiftRightLogical(v1, 4uy).AsSByte()
                c0 <-
                    c0
                    + dmin * (float32 m0 * xd0.[blk] * float32 (sm16x0.[2 * blk] + sm16x0.[2 * blk + 1])
                              + float32 m1 * xd0.[blk + 1] * float32 (sm16x0.[2 * blk + 2] + sm16x0.[2 * blk + 3]))
                a0 <- AdvSimd.FusedMultiplyAdd(a0, AdvSimd.ConvertToSingle(NeonQ8Groups.dot16 (NeonQ8Groups.dot16 Vector128<int>.Zero l0 (loadS xq0 e)) l1 (loadS xq0 (e + 16))), Vector128.Create(d * float32 sc0 * xd0.[blk]))
                a0 <- AdvSimd.FusedMultiplyAdd(a0, AdvSimd.ConvertToSingle(NeonQ8Groups.dot16 (NeonQ8Groups.dot16 Vector128<int>.Zero h0 (loadS xq0 (e + 32))) h1 (loadS xq0 (e + 48))), Vector128.Create(d * float32 sc1 * xd0.[blk + 1]))
                if count > 1 then
                    c1 <-
                        c1
                        + dmin * (float32 m0 * xd1.[blk] * float32 (sm16x1.[2 * blk] + sm16x1.[2 * blk + 1])
                                  + float32 m1 * xd1.[blk + 1] * float32 (sm16x1.[2 * blk + 2] + sm16x1.[2 * blk + 3]))
                    a1 <- AdvSimd.FusedMultiplyAdd(a1, AdvSimd.ConvertToSingle(NeonQ8Groups.dot16 (NeonQ8Groups.dot16 Vector128<int>.Zero l0 (loadS xq1 e)) l1 (loadS xq1 (e + 16))), Vector128.Create(d * float32 sc0 * xd1.[blk]))
                    a1 <- AdvSimd.FusedMultiplyAdd(a1, AdvSimd.ConvertToSingle(NeonQ8Groups.dot16 (NeonQ8Groups.dot16 Vector128<int>.Zero h0 (loadS xq1 (e + 32))) h1 (loadS xq1 (e + 48))), Vector128.Create(d * float32 sc1 * xd1.[blk + 1]))
                if count > 2 then
                    c2 <-
                        c2
                        + dmin * (float32 m0 * xd2.[blk] * float32 (sm16x2.[2 * blk] + sm16x2.[2 * blk + 1])
                                  + float32 m1 * xd2.[blk + 1] * float32 (sm16x2.[2 * blk + 2] + sm16x2.[2 * blk + 3]))
                    a2 <- AdvSimd.FusedMultiplyAdd(a2, AdvSimd.ConvertToSingle(NeonQ8Groups.dot16 (NeonQ8Groups.dot16 Vector128<int>.Zero l0 (loadS xq2 e)) l1 (loadS xq2 (e + 16))), Vector128.Create(d * float32 sc0 * xd2.[blk]))
                    a2 <- AdvSimd.FusedMultiplyAdd(a2, AdvSimd.ConvertToSingle(NeonQ8Groups.dot16 (NeonQ8Groups.dot16 Vector128<int>.Zero h0 (loadS xq2 (e + 32))) h1 (loadS xq2 (e + 48))), Vector128.Create(d * float32 sc1 * xd2.[blk + 1]))
                if count > 3 then
                    c3 <-
                        c3
                        + dmin * (float32 m0 * xd3.[blk] * float32 (sm16x3.[2 * blk] + sm16x3.[2 * blk + 1])
                                  + float32 m1 * xd3.[blk + 1] * float32 (sm16x3.[2 * blk + 2] + sm16x3.[2 * blk + 3]))
                    a3 <- AdvSimd.FusedMultiplyAdd(a3, AdvSimd.ConvertToSingle(NeonQ8Groups.dot16 (NeonQ8Groups.dot16 Vector128<int>.Zero l0 (loadS xq3 e)) l1 (loadS xq3 (e + 16))), Vector128.Create(d * float32 sc0 * xd3.[blk]))
                    a3 <- AdvSimd.FusedMultiplyAdd(a3, AdvSimd.ConvertToSingle(NeonQ8Groups.dot16 (NeonQ8Groups.dot16 Vector128<int>.Zero h0 (loadS xq3 (e + 32))) h1 (loadS xq3 (e + 48))), Vector128.Create(d * float32 sc1 * xd3.[blk + 1]))
        struct (Vector128.Sum a0 - c0, Vector128.Sum a1 - c1, Vector128.Sum a2 - c2, Vector128.Sum a3 - c3)

    /// Q6_K against up to four rows. Each 16-byte vector is exactly one Q6_K scale group, so scales
    /// apply as an int multiply-add; planes are built once for all rows.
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
        let sm16x0 = x0.Sums16
        let sm16x1 = x1.Sums16
        let sm16x2 = x2.Sums16
        let sm16x3 = x3.Sums16
        let mutable a0 = Vector128<float32>.Zero
        let mutable a1 = Vector128<float32>.Zero
        let mutable a2 = Vector128<float32>.Zero
        let mutable a3 = Vector128<float32>.Zero
        let mutable c0 = 0.0f
        let mutable c1 = 0.0f
        let mutable c2 = 0.0f
        let mutable c3 = 0.0f
        for sb in 0 .. superBlocks - 1 do
            let o = sb * 210
            let d = half row (o + 208)
            for n in 0 .. 1 do
                let qlOff = o + n * 64
                let qhOff = o + 128 + n * 32
                let scOff = o + 192 + n * 8
                let eBase = sb * 256 + n * 128
                for half16 in 0 .. 1 do
                    let h = 16 * half16
                    let ql0 = load row (qlOff + h)
                    let ql1 = load row (qlOff + 32 + h)
                    let qh = load row (qhOff + h)
                    let q0 = AdvSimd.Or(AdvSimd.And(ql0, mask0F), AdvSimd.And(AdvSimd.ShiftLeftLogical(qh, 4uy), mask30))
                    let q1 = AdvSimd.Or(AdvSimd.And(ql1, mask0F), AdvSimd.And(AdvSimd.ShiftLeftLogical(qh, 2uy), mask30))
                    let q2 = AdvSimd.Or(AdvSimd.ShiftRightLogical(ql0, 4uy), AdvSimd.And(qh, mask30))
                    let q3 = AdvSimd.Or(AdvSimd.ShiftRightLogical(ql1, 4uy), AdvSimd.And(AdvSimd.ShiftRightLogical(qh, 2uy), mask30))
                    let e0 = eBase + h
                    let s0 = float32 (int (sbyte row.[scOff + half16]))
                    let s1 = float32 (int (sbyte row.[scOff + 2 + half16]))
                    let s2 = float32 (int (sbyte row.[scOff + 4 + half16]))
                    let s3 = float32 (int (sbyte row.[scOff + 6 + half16]))
                    let f0 = d * xd0.[e0 / 32] * s0
                    let f1 = d * xd0.[(e0 + 32) / 32] * s1
                    let f2 = d * xd0.[(e0 + 64) / 32] * s2
                    let f3 = d * xd0.[(e0 + 96) / 32] * s3
                    a0 <- q6Step a0 q0 (loadS xq0 e0) f0
                    a0 <- q6Step a0 q1 (loadS xq0 (e0 + 32)) f1
                    a0 <- q6Step a0 q2 (loadS xq0 (e0 + 64)) f2
                    a0 <- q6Step a0 q3 (loadS xq0 (e0 + 96)) f3
                    c0 <-
                        c0
                        + 32.0f * (f0 * float32 sm16x0.[e0 / 16] + f1 * float32 sm16x0.[(e0 + 32) / 16]
                                   + f2 * float32 sm16x0.[(e0 + 64) / 16] + f3 * float32 sm16x0.[(e0 + 96) / 16])
                    if count > 1 then
                        let f0 = d * xd1.[e0 / 32] * s0
                        let f1 = d * xd1.[(e0 + 32) / 32] * s1
                        let f2 = d * xd1.[(e0 + 64) / 32] * s2
                        let f3 = d * xd1.[(e0 + 96) / 32] * s3
                        a1 <- q6Step a1 q0 (loadS xq1 e0) f0
                        a1 <- q6Step a1 q1 (loadS xq1 (e0 + 32)) f1
                        a1 <- q6Step a1 q2 (loadS xq1 (e0 + 64)) f2
                        a1 <- q6Step a1 q3 (loadS xq1 (e0 + 96)) f3
                        c1 <-
                            c1
                            + 32.0f * (f0 * float32 sm16x1.[e0 / 16] + f1 * float32 sm16x1.[(e0 + 32) / 16]
                                       + f2 * float32 sm16x1.[(e0 + 64) / 16] + f3 * float32 sm16x1.[(e0 + 96) / 16])
                    if count > 2 then
                        let f0 = d * xd2.[e0 / 32] * s0
                        let f1 = d * xd2.[(e0 + 32) / 32] * s1
                        let f2 = d * xd2.[(e0 + 64) / 32] * s2
                        let f3 = d * xd2.[(e0 + 96) / 32] * s3
                        a2 <- q6Step a2 q0 (loadS xq2 e0) f0
                        a2 <- q6Step a2 q1 (loadS xq2 (e0 + 32)) f1
                        a2 <- q6Step a2 q2 (loadS xq2 (e0 + 64)) f2
                        a2 <- q6Step a2 q3 (loadS xq2 (e0 + 96)) f3
                        c2 <-
                            c2
                            + 32.0f * (f0 * float32 sm16x2.[e0 / 16] + f1 * float32 sm16x2.[(e0 + 32) / 16]
                                       + f2 * float32 sm16x2.[(e0 + 64) / 16] + f3 * float32 sm16x2.[(e0 + 96) / 16])
                    if count > 3 then
                        let f0 = d * xd3.[e0 / 32] * s0
                        let f1 = d * xd3.[(e0 + 32) / 32] * s1
                        let f2 = d * xd3.[(e0 + 64) / 32] * s2
                        let f3 = d * xd3.[(e0 + 96) / 32] * s3
                        a3 <- q6Step a3 q0 (loadS xq3 e0) f0
                        a3 <- q6Step a3 q1 (loadS xq3 (e0 + 32)) f1
                        a3 <- q6Step a3 q2 (loadS xq3 (e0 + 64)) f2
                        a3 <- q6Step a3 q3 (loadS xq3 (e0 + 96)) f3
                        c3 <-
                            c3
                            + 32.0f * (f0 * float32 sm16x3.[e0 / 16] + f1 * float32 sm16x3.[(e0 + 32) / 16]
                                       + f2 * float32 sm16x3.[(e0 + 64) / 16] + f3 * float32 sm16x3.[(e0 + 96) / 16])
        struct (Vector128.Sum a0 - c0, Vector128.Sum a1 - c1, Vector128.Sum a2 - c2, Vector128.Sum a3 - c3)

    static member Q8_0(row: ReadOnlySpan<byte>, blocks: int, xq: QuantizedActivations) =
        KernelGuards.check row blocks 34 32 xq
        let struct (r, _, _, _) = NeonQ8Groups.groups1 row blocks xq
        r

    static member Q4_K(row: ReadOnlySpan<byte>, superBlocks: int, xq: QuantizedActivations) =
        KernelGuards.check row superBlocks 144 256 xq
        let struct (r, _, _, _) = NeonWeightKernels.Q4Core(row, superBlocks, xq, xq, xq, xq, 1)
        r

    static member Q6_K(row: ReadOnlySpan<byte>, superBlocks: int, xq: QuantizedActivations) =
        KernelGuards.check row superBlocks 210 256 xq
        let struct (r, _, _, _) = NeonWeightKernels.Q6Core(row, superBlocks, xq, xq, xq, xq, 1)
        r

    static member Q8_0Rows(row: ReadOnlySpan<byte>, blocks: int, xq: QuantizedActivations[], first: int, count: int, results: Span<float32>) =
        let struct (x0, x1, x2, x3) = KernelGuards.rows row blocks 34 32 xq first count results
        // One instance per row count: each is the shared body with a constant count, so no
        // per-row branch remains in the hot loop.
        let struct (r0, r1, r2, r3) =
            match count with
            | 4 -> NeonQ8Groups.groups4 row blocks x0 x1 x2 x3
            | 3 -> NeonQ8Groups.groups3 row blocks x0 x1 x2
            | 2 -> NeonQ8Groups.groups2 row blocks x0 x1
            | _ -> NeonQ8Groups.groups1 row blocks x0
        KernelGuards.store results count r0 r1 r2 r3

    static member Q4_KRows(row: ReadOnlySpan<byte>, superBlocks: int, xq: QuantizedActivations[], first: int, count: int, results: Span<float32>) =
        let struct (x0, x1, x2, x3) = KernelGuards.rows row superBlocks 144 256 xq first count results
        // One instance per row count: each is the shared body with a constant count, so no
        // per-row branch remains in the hot loop.
        let struct (r0, r1, r2, r3) =
            match count with
            | 4 -> NeonWeightKernels.Q4Core(row, superBlocks, x0, x1, x2, x3, 4)
            | 3 -> NeonWeightKernels.Q4Core(row, superBlocks, x0, x1, x2, x3, 3)
            | 2 -> NeonWeightKernels.Q4Core(row, superBlocks, x0, x1, x2, x3, 2)
            | _ -> NeonWeightKernels.Q4Core(row, superBlocks, x0, x1, x2, x3, 1)
        KernelGuards.store results count r0 r1 r2 r3

    static member Q6_KRows(row: ReadOnlySpan<byte>, superBlocks: int, xq: QuantizedActivations[], first: int, count: int, results: Span<float32>) =
        let struct (x0, x1, x2, x3) = KernelGuards.rows row superBlocks 210 256 xq first count results
        // One instance per row count: each is the shared body with a constant count, so no
        // per-row branch remains in the hot loop.
        let struct (r0, r1, r2, r3) =
            match count with
            | 4 -> NeonWeightKernels.Q6Core(row, superBlocks, x0, x1, x2, x3, 4)
            | 3 -> NeonWeightKernels.Q6Core(row, superBlocks, x0, x1, x2, x3, 3)
            | 2 -> NeonWeightKernels.Q6Core(row, superBlocks, x0, x1, x2, x3, 2)
            | _ -> NeonWeightKernels.Q6Core(row, superBlocks, x0, x1, x2, x3, 1)
        KernelGuards.store results count r0 r1 r2 r3

    interface IWeightKernels with
        member _.Isa = ArmNeon
        member _.Description = $"ARM64 %s{CpuFeatures.describe ()}"
        member _.Vector = vector
        member _.DotQ8_0(row, blocks, xq) = NeonWeightKernels.Q8_0(row, blocks, xq)
        member _.DotQ4_K(row, superBlocks, xq) = NeonWeightKernels.Q4_K(row, superBlocks, xq)
        member _.DotQ6_K(row, superBlocks, xq) = NeonWeightKernels.Q6_K(row, superBlocks, xq)
        member _.DotQ8_0Rows(row, blocks, xq, first, count, results) = NeonWeightKernels.Q8_0Rows(row, blocks, xq, first, count, results)
        member _.DotQ4_KRows(row, superBlocks, xq, first, count, results) = NeonWeightKernels.Q4_KRows(row, superBlocks, xq, first, count, results)
        member _.DotQ6_KRows(row, superBlocks, xq, first, count, results) = NeonWeightKernels.Q6_KRows(row, superBlocks, xq, first, count, results)
