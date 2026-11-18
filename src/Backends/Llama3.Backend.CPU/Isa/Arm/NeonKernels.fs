namespace Llama3.Backend.Cpu

open System
open System.Buffers.Binary
open System.Runtime.CompilerServices
open System.Runtime.InteropServices
open System.Runtime.Intrinsics
open System.Runtime.Intrinsics.Arm
open Llama3.Core

/// ARM64 AdvSimd (NEON) kernels. Every quantized value fits in a signed byte (Q8_0 in [-127,127],
/// Q4_K nibbles in [0,15], Q6_K in [0,63]), so all formats use one signed int8 dot primitive:
///   - SDOT (Dp.DotProduct, ARMv8.2 DotProd: Apple M*, Graviton2+, Cortex-A76+) when available,
///   - otherwise SMULL/SMULL2 + SADALP (widening multiply, pairwise accumulate).
/// Only instantiate when <c>CpuFeatures.isSupported ArmNeon</c>.
[<Sealed>]
type NeonKernels() =
    static let mask0F = Vector128.Create(0x0Fuy)
    static let mask30 = Vector128.Create(0x30uy)

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    static let load (data: ReadOnlySpan<byte>) (offset: int) = Vector128.LoadUnsafe(&MemoryMarshal.GetReference data, unativeint offset)

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    static let loadS (data: sbyte[]) (offset: int) = Vector128.LoadUnsafe(&data.[offset])

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    static let half (row: ReadOnlySpan<byte>) (o: int) = Numerics.halfToSingle (uint16 row.[o] ||| (uint16 row.[o + 1] <<< 8))

    /// acc[i] += sum_{k<4} a[4i+k]*b[4i+k]  (16 signed bytes -> 4 int32 lanes).
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    static let dot16 (acc: Vector128<int>) (a: Vector128<sbyte>) (b: Vector128<sbyte>) : Vector128<int> =
        if Dp.IsSupported then Dp.DotProduct(acc, a, b)
        else
            let lo = AdvSimd.MultiplyWideningLower(a.GetLower(), b.GetLower())
            let hi = AdvSimd.MultiplyWideningUpper(a, b)
            AdvSimd.AddPairwiseWideningAndAdd(AdvSimd.AddPairwiseWideningAndAdd(acc, lo), hi)

    /// One 16-value Q6_K group (unsigned 6-bit quants) * activations, scaled into the accumulator.
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    static let q6Step (acc: Vector128<float32>) (q: Vector128<byte>) (x: Vector128<sbyte>) (factor: float32) =
        AdvSimd.FusedMultiplyAdd(acc, AdvSimd.ConvertToSingle(dot16 Vector128<int>.Zero (q.AsSByte()) x), Vector128.Create factor)

    static member Dot(a: ReadOnlySpan<float32>, b: ReadOnlySpan<float32>) : float32 =
        let n = a.Length
        let mutable i = 0
        let mutable acc0 = Vector128<float32>.Zero
        let mutable acc1 = Vector128<float32>.Zero
        let mutable acc2 = Vector128<float32>.Zero
        let mutable acc3 = Vector128<float32>.Zero
        while i + 16 <= n do
            acc0 <- AdvSimd.FusedMultiplyAdd(acc0, Vector128.Create<float32>(a.Slice(i, 4)), Vector128.Create<float32>(b.Slice(i, 4)))
            acc1 <- AdvSimd.FusedMultiplyAdd(acc1, Vector128.Create<float32>(a.Slice(i + 4, 4)), Vector128.Create<float32>(b.Slice(i + 4, 4)))
            acc2 <- AdvSimd.FusedMultiplyAdd(acc2, Vector128.Create<float32>(a.Slice(i + 8, 4)), Vector128.Create<float32>(b.Slice(i + 8, 4)))
            acc3 <- AdvSimd.FusedMultiplyAdd(acc3, Vector128.Create<float32>(a.Slice(i + 12, 4)), Vector128.Create<float32>(b.Slice(i + 12, 4)))
            i <- i + 16
        while i + 4 <= n do
            acc0 <- AdvSimd.FusedMultiplyAdd(acc0, Vector128.Create<float32>(a.Slice(i, 4)), Vector128.Create<float32>(b.Slice(i, 4)))
            i <- i + 4
        let mutable result = Vector128.Sum((acc0 + acc1) + (acc2 + acc3))
        while i < n do
            result <- result + a.[i] * b.[i]
            i <- i + 1
        result

    /// Q8_0 against up to four activation rows: the block's weight vectors are loaded once, then
    /// every row runs exactly the operations a single row runs.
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
        let mutable a0 = Vector128<float32>.Zero
        let mutable a1 = Vector128<float32>.Zero
        let mutable a2 = Vector128<float32>.Zero
        let mutable a3 = Vector128<float32>.Zero
        for b in 0 .. blocks - 1 do
            let o = b * 34
            let w0 = (load row (o + 2)).AsSByte()
            let w1 = (load row (o + 18)).AsSByte()
            let dw = half row o
            a0 <- AdvSimd.FusedMultiplyAdd(a0, AdvSimd.ConvertToSingle(dot16 (dot16 Vector128<int>.Zero w0 (loadS xq0 (b * 32))) w1 (loadS xq0 (b * 32 + 16))), Vector128.Create(dw * xd0.[b]))
            if count > 1 then
                a1 <- AdvSimd.FusedMultiplyAdd(a1, AdvSimd.ConvertToSingle(dot16 (dot16 Vector128<int>.Zero w0 (loadS xq1 (b * 32))) w1 (loadS xq1 (b * 32 + 16))), Vector128.Create(dw * xd1.[b]))
            if count > 2 then
                a2 <- AdvSimd.FusedMultiplyAdd(a2, AdvSimd.ConvertToSingle(dot16 (dot16 Vector128<int>.Zero w0 (loadS xq2 (b * 32))) w1 (loadS xq2 (b * 32 + 16))), Vector128.Create(dw * xd2.[b]))
            if count > 3 then
                a3 <- AdvSimd.FusedMultiplyAdd(a3, AdvSimd.ConvertToSingle(dot16 (dot16 Vector128<int>.Zero w0 (loadS xq3 (b * 32))) w1 (loadS xq3 (b * 32 + 16))), Vector128.Create(dw * xd3.[b]))
        struct (Vector128.Sum a0, Vector128.Sum a1, Vector128.Sum a2, Vector128.Sum a3)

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
                let struct (sc0, m0) = Dequantize.scaleMinK4 (2 * p) scaleBytes
                let struct (sc1, m1) = Dequantize.scaleMinK4 (2 * p + 1) scaleBytes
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
                a0 <- AdvSimd.FusedMultiplyAdd(a0, AdvSimd.ConvertToSingle(dot16 (dot16 Vector128<int>.Zero l0 (loadS xq0 e)) l1 (loadS xq0 (e + 16))), Vector128.Create(d * float32 sc0 * xd0.[blk]))
                a0 <- AdvSimd.FusedMultiplyAdd(a0, AdvSimd.ConvertToSingle(dot16 (dot16 Vector128<int>.Zero h0 (loadS xq0 (e + 32))) h1 (loadS xq0 (e + 48))), Vector128.Create(d * float32 sc1 * xd0.[blk + 1]))
                if count > 1 then
                    c1 <-
                        c1
                        + dmin * (float32 m0 * xd1.[blk] * float32 (sm16x1.[2 * blk] + sm16x1.[2 * blk + 1])
                                  + float32 m1 * xd1.[blk + 1] * float32 (sm16x1.[2 * blk + 2] + sm16x1.[2 * blk + 3]))
                    a1 <- AdvSimd.FusedMultiplyAdd(a1, AdvSimd.ConvertToSingle(dot16 (dot16 Vector128<int>.Zero l0 (loadS xq1 e)) l1 (loadS xq1 (e + 16))), Vector128.Create(d * float32 sc0 * xd1.[blk]))
                    a1 <- AdvSimd.FusedMultiplyAdd(a1, AdvSimd.ConvertToSingle(dot16 (dot16 Vector128<int>.Zero h0 (loadS xq1 (e + 32))) h1 (loadS xq1 (e + 48))), Vector128.Create(d * float32 sc1 * xd1.[blk + 1]))
                if count > 2 then
                    c2 <-
                        c2
                        + dmin * (float32 m0 * xd2.[blk] * float32 (sm16x2.[2 * blk] + sm16x2.[2 * blk + 1])
                                  + float32 m1 * xd2.[blk + 1] * float32 (sm16x2.[2 * blk + 2] + sm16x2.[2 * blk + 3]))
                    a2 <- AdvSimd.FusedMultiplyAdd(a2, AdvSimd.ConvertToSingle(dot16 (dot16 Vector128<int>.Zero l0 (loadS xq2 e)) l1 (loadS xq2 (e + 16))), Vector128.Create(d * float32 sc0 * xd2.[blk]))
                    a2 <- AdvSimd.FusedMultiplyAdd(a2, AdvSimd.ConvertToSingle(dot16 (dot16 Vector128<int>.Zero h0 (loadS xq2 (e + 32))) h1 (loadS xq2 (e + 48))), Vector128.Create(d * float32 sc1 * xd2.[blk + 1]))
                if count > 3 then
                    c3 <-
                        c3
                        + dmin * (float32 m0 * xd3.[blk] * float32 (sm16x3.[2 * blk] + sm16x3.[2 * blk + 1])
                                  + float32 m1 * xd3.[blk + 1] * float32 (sm16x3.[2 * blk + 2] + sm16x3.[2 * blk + 3]))
                    a3 <- AdvSimd.FusedMultiplyAdd(a3, AdvSimd.ConvertToSingle(dot16 (dot16 Vector128<int>.Zero l0 (loadS xq3 e)) l1 (loadS xq3 (e + 16))), Vector128.Create(d * float32 sc0 * xd3.[blk]))
                    a3 <- AdvSimd.FusedMultiplyAdd(a3, AdvSimd.ConvertToSingle(dot16 (dot16 Vector128<int>.Zero h0 (loadS xq3 (e + 32))) h1 (loadS xq3 (e + 48))), Vector128.Create(d * float32 sc1 * xd3.[blk + 1]))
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
        let struct (r, _, _, _) = NeonKernels.Q8Core(row, blocks, xq, xq, xq, xq, 1)
        r

    static member Q4_K(row: ReadOnlySpan<byte>, superBlocks: int, xq: QuantizedActivations) =
        KernelGuards.check row superBlocks 144 256 xq
        let struct (r, _, _, _) = NeonKernels.Q4Core(row, superBlocks, xq, xq, xq, xq, 1)
        r

    static member Q6_K(row: ReadOnlySpan<byte>, superBlocks: int, xq: QuantizedActivations) =
        KernelGuards.check row superBlocks 210 256 xq
        let struct (r, _, _, _) = NeonKernels.Q6Core(row, superBlocks, xq, xq, xq, xq, 1)
        r

    static member Q8_0Rows(row: ReadOnlySpan<byte>, blocks: int, xq: QuantizedActivations[], first: int, count: int, results: Span<float32>) =
        let struct (x0, x1, x2, x3) = KernelGuards.rows row blocks 34 32 xq first count results
        // One instance per row count: each is the shared body with a constant count, so no
        // per-row branch remains in the hot loop.
        let struct (r0, r1, r2, r3) =
            match count with
            | 4 -> NeonKernels.Q8Core(row, blocks, x0, x1, x2, x3, 4)
            | 3 -> NeonKernels.Q8Core(row, blocks, x0, x1, x2, x3, 3)
            | 2 -> NeonKernels.Q8Core(row, blocks, x0, x1, x2, x3, 2)
            | _ -> NeonKernels.Q8Core(row, blocks, x0, x1, x2, x3, 1)
        KernelGuards.store results count r0 r1 r2 r3

    static member Q4_KRows(row: ReadOnlySpan<byte>, superBlocks: int, xq: QuantizedActivations[], first: int, count: int, results: Span<float32>) =
        let struct (x0, x1, x2, x3) = KernelGuards.rows row superBlocks 144 256 xq first count results
        // One instance per row count: each is the shared body with a constant count, so no
        // per-row branch remains in the hot loop.
        let struct (r0, r1, r2, r3) =
            match count with
            | 4 -> NeonKernels.Q4Core(row, superBlocks, x0, x1, x2, x3, 4)
            | 3 -> NeonKernels.Q4Core(row, superBlocks, x0, x1, x2, x3, 3)
            | 2 -> NeonKernels.Q4Core(row, superBlocks, x0, x1, x2, x3, 2)
            | _ -> NeonKernels.Q4Core(row, superBlocks, x0, x1, x2, x3, 1)
        KernelGuards.store results count r0 r1 r2 r3

    static member Q6_KRows(row: ReadOnlySpan<byte>, superBlocks: int, xq: QuantizedActivations[], first: int, count: int, results: Span<float32>) =
        let struct (x0, x1, x2, x3) = KernelGuards.rows row superBlocks 210 256 xq first count results
        // One instance per row count: each is the shared body with a constant count, so no
        // per-row branch remains in the hot loop.
        let struct (r0, r1, r2, r3) =
            match count with
            | 4 -> NeonKernels.Q6Core(row, superBlocks, x0, x1, x2, x3, 4)
            | 3 -> NeonKernels.Q6Core(row, superBlocks, x0, x1, x2, x3, 3)
            | 2 -> NeonKernels.Q6Core(row, superBlocks, x0, x1, x2, x3, 2)
            | _ -> NeonKernels.Q6Core(row, superBlocks, x0, x1, x2, x3, 1)
        KernelGuards.store results count r0 r1 r2 r3

    interface ICpuKernels with
        member _.Isa = ArmNeon
        member _.Description = $"ARM64 %s{CpuFeatures.describe ()}"
        member _.DotF32(a, b) = NeonKernels.Dot(a, b)
        member _.Axpy(alpha, x, y) = PortableKernels.AxpyImpl(alpha, x, y)
        member _.DotQ8_0(row, blocks, xq) = NeonKernels.Q8_0(row, blocks, xq)
        member _.DotQ4_K(row, superBlocks, xq) = NeonKernels.Q4_K(row, superBlocks, xq)
        member _.DotQ6_K(row, superBlocks, xq) = NeonKernels.Q6_K(row, superBlocks, xq)
        member _.DotQ8_0Rows(row, blocks, xq, first, count, results) = NeonKernels.Q8_0Rows(row, blocks, xq, first, count, results)
        member _.DotQ4_KRows(row, superBlocks, xq, first, count, results) = NeonKernels.Q4_KRows(row, superBlocks, xq, first, count, results)
        member _.DotQ6_KRows(row, superBlocks, xq, first, count, results) = NeonKernels.Q6_KRows(row, superBlocks, xq, first, count, results)
