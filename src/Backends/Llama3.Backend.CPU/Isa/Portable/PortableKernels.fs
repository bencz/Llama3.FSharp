namespace Llama3.Backend.Cpu

open System
open System.Buffers.Binary
open System.Numerics
open System.Runtime.CompilerServices
open System.Runtime.InteropServices
open Llama3.Core

/// Architecture-neutral kernels: Vector&lt;T&gt; (sized by the JIT to the machine: 128-bit on
/// NEON/SSE, 256-bit on AVX2, 512-bit with AVX-512) for float math and exact scalar integer math
/// for quantized rows. Also serves as the oracle the ISA-specific kernels are tested against.
[<Sealed>]
type PortableKernels() =

    static member Dot(a: ReadOnlySpan<float32>, b: ReadOnlySpan<float32>) : float32 =
        let n = a.Length
        let w = Vector<float32>.Count
        let mutable i = 0
        let mutable result = 0.0f
        if Vector.IsHardwareAccelerated && n >= 4 * w then
            let mutable acc0 = Vector<float32>.Zero
            let mutable acc1 = Vector<float32>.Zero
            let mutable acc2 = Vector<float32>.Zero
            let mutable acc3 = Vector<float32>.Zero
            while i + 4 * w <= n do
                acc0 <- Vector.FusedMultiplyAdd(Vector<float32>(a.Slice(i, w)), Vector<float32>(b.Slice(i, w)), acc0)
                acc1 <- Vector.FusedMultiplyAdd(Vector<float32>(a.Slice(i + w, w)), Vector<float32>(b.Slice(i + w, w)), acc1)
                acc2 <- Vector.FusedMultiplyAdd(Vector<float32>(a.Slice(i + 2 * w, w)), Vector<float32>(b.Slice(i + 2 * w, w)), acc2)
                acc3 <- Vector.FusedMultiplyAdd(Vector<float32>(a.Slice(i + 3 * w, w)), Vector<float32>(b.Slice(i + 3 * w, w)), acc3)
                i <- i + 4 * w
            result <- Vector.Sum((acc0 + acc1) + (acc2 + acc3))
        if Vector.IsHardwareAccelerated then
            let mutable acc = Vector<float32>.Zero
            while i + w <= n do
                acc <- Vector.FusedMultiplyAdd(Vector<float32>(a.Slice(i, w)), Vector<float32>(b.Slice(i, w)), acc)
                i <- i + w
            result <- result + Vector.Sum acc
        while i < n do
            result <- result + a.[i] * b.[i]
            i <- i + 1
        result

    static member AxpyImpl(alpha: float32, x: ReadOnlySpan<float32>, y: Span<float32>) =
        let n = x.Length
        let w = Vector<float32>.Count
        let mutable i = 0
        if Vector.IsHardwareAccelerated then
            let va = Vector<float32>(alpha)
            while i + w <= n do
                let target = y.Slice(i, w)
                Vector.FusedMultiplyAdd(va, Vector<float32>(x.Slice(i, w)), Vector<float32>(Span<float32>.op_Implicit target)).CopyTo(target)
                i <- i + w
        while i < n do
            y.[i] <- y.[i] + alpha * x.[i]
            i <- i + 1

    static member Half(row: ReadOnlySpan<byte>, o: int) = Numerics.halfToSingle (uint16 row.[o] ||| (uint16 row.[o + 1] <<< 8))

    /// Q8_0 against up to four activation rows (exact integer sums; each weight byte is read once).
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
        let mutable a0 = 0.0f
        let mutable a1 = 0.0f
        let mutable a2 = 0.0f
        let mutable a3 = 0.0f
        for b in 0 .. blocks - 1 do
            let o = b * 34
            let mutable i0 = 0
            let mutable i1 = 0
            let mutable i2 = 0
            let mutable i3 = 0
            for i in 0 .. 31 do
                let w = int (sbyte row.[o + 2 + i])
                i0 <- i0 + w * int xq0.[b * 32 + i]
                if count > 1 then
                    i1 <- i1 + w * int xq1.[b * 32 + i]
                if count > 2 then
                    i2 <- i2 + w * int xq2.[b * 32 + i]
                if count > 3 then
                    i3 <- i3 + w * int xq3.[b * 32 + i]
            let dw = PortableKernels.Half(row, o)
            a0 <- a0 + float32 i0 * dw * xd0.[b]
            if count > 1 then
                a1 <- a1 + float32 i1 * dw * xd1.[b]
            if count > 2 then
                a2 <- a2 + float32 i2 * dw * xd2.[b]
            if count > 3 then
                a3 <- a3 + float32 i3 * dw * xd3.[b]
        struct (a0, a1, a2, a3)

    /// Q4_K against up to four rows; nibbles, scales and mins are decoded once.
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
        let mutable a0 = 0.0f
        let mutable a1 = 0.0f
        let mutable a2 = 0.0f
        let mutable a3 = 0.0f
        for sb in 0 .. superBlocks - 1 do
            let o = sb * 144
            let d = PortableKernels.Half(row, o)
            let dmin = PortableKernels.Half(row, o + 2)
            let scales = row.Slice(o + 4, 12)
            for p in 0 .. 3 do
                let struct (sc0, m0) = Dequantize.scaleMinK4 (2 * p) scales
                let struct (sc1, m1) = Dequantize.scaleMinK4 (2 * p + 1) scales
                let e = sb * 256 + p * 64
                let blk = e / 32
                let mutable l0 = 0
                let mutable l1 = 0
                let mutable l2 = 0
                let mutable l3 = 0
                let mutable h0 = 0
                let mutable h1 = 0
                let mutable h2 = 0
                let mutable h3 = 0
                for l in 0 .. 31 do
                    let q = row.[o + 16 + p * 32 + l]
                    let ql = int (q &&& 0xFuy)
                    let qh = int (q >>> 4)
                    l0 <- l0 + ql * int xq0.[e + l]
                    h0 <- h0 + qh * int xq0.[e + 32 + l]
                    if count > 1 then
                        l1 <- l1 + ql * int xq1.[e + l]
                        h1 <- h1 + qh * int xq1.[e + 32 + l]
                    if count > 2 then
                        l2 <- l2 + ql * int xq2.[e + l]
                        h2 <- h2 + qh * int xq2.[e + 32 + l]
                    if count > 3 then
                        l3 <- l3 + ql * int xq3.[e + l]
                        h3 <- h3 + qh * int xq3.[e + 32 + l]
                a0 <-
                    a0
                    + d * (float32 sc0 * xd0.[blk] * float32 l0 + float32 sc1 * xd0.[blk + 1] * float32 h0)
                    - dmin * (float32 m0 * xd0.[blk] * float32 (sm16x0.[2 * blk] + sm16x0.[2 * blk + 1])
                              + float32 m1 * xd0.[blk + 1] * float32 (sm16x0.[2 * blk + 2] + sm16x0.[2 * blk + 3]))
                if count > 1 then
                    a1 <-
                        a1
                        + d * (float32 sc0 * xd1.[blk] * float32 l1 + float32 sc1 * xd1.[blk + 1] * float32 h1)
                        - dmin * (float32 m0 * xd1.[blk] * float32 (sm16x1.[2 * blk] + sm16x1.[2 * blk + 1])
                                  + float32 m1 * xd1.[blk + 1] * float32 (sm16x1.[2 * blk + 2] + sm16x1.[2 * blk + 3]))
                if count > 2 then
                    a2 <-
                        a2
                        + d * (float32 sc0 * xd2.[blk] * float32 l2 + float32 sc1 * xd2.[blk + 1] * float32 h2)
                        - dmin * (float32 m0 * xd2.[blk] * float32 (sm16x2.[2 * blk] + sm16x2.[2 * blk + 1])
                                  + float32 m1 * xd2.[blk + 1] * float32 (sm16x2.[2 * blk + 2] + sm16x2.[2 * blk + 3]))
                if count > 3 then
                    a3 <-
                        a3
                        + d * (float32 sc0 * xd3.[blk] * float32 l3 + float32 sc1 * xd3.[blk + 1] * float32 h3)
                        - dmin * (float32 m0 * xd3.[blk] * float32 (sm16x3.[2 * blk] + sm16x3.[2 * blk + 1])
                                  + float32 m1 * xd3.[blk + 1] * float32 (sm16x3.[2 * blk + 2] + sm16x3.[2 * blk + 3]))
        struct (a0, a1, a2, a3)

    /// Q6_K against up to four rows; each 6-bit quant is decoded once.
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
        let mutable a0 = 0.0f
        let mutable a1 = 0.0f
        let mutable a2 = 0.0f
        let mutable a3 = 0.0f
        for sb in 0 .. superBlocks - 1 do
            let o = sb * 210
            let d = PortableKernels.Half(row, o + 208)
            for n in 0 .. 1 do
                let qlOff = o + n * 64
                let qhOff = o + 128 + n * 32
                let scOff = o + 192 + n * 8
                for k in 0 .. 3 do
                    let e = sb * 256 + n * 128 + 32 * k
                    let mutable sa0 = 0
                    let mutable sa1 = 0
                    let mutable sa2 = 0
                    let mutable sa3 = 0
                    let mutable sb0 = 0
                    let mutable sb1 = 0
                    let mutable sb2 = 0
                    let mutable sb3 = 0
                    for l in 0 .. 31 do
                        let h = int row.[qhOff + l]
                        let q =
                            match k with
                            | 0 -> int (row.[qlOff + l] &&& 0xFuy) ||| ((h &&& 3) <<< 4)
                            | 1 -> int (row.[qlOff + 32 + l] &&& 0xFuy) ||| (((h >>> 2) &&& 3) <<< 4)
                            | 2 -> int (row.[qlOff + l] >>> 4) ||| (((h >>> 4) &&& 3) <<< 4)
                            | _ -> int (row.[qlOff + 32 + l] >>> 4) ||| (((h >>> 6) &&& 3) <<< 4)
                        let p0 = (q - 32) * int xq0.[e + l]
                        if l < 16 then sa0 <- sa0 + p0 else sb0 <- sb0 + p0
                        if count > 1 then
                            let p1 = (q - 32) * int xq1.[e + l]
                            if l < 16 then sa1 <- sa1 + p1 else sb1 <- sb1 + p1
                        if count > 2 then
                            let p2 = (q - 32) * int xq2.[e + l]
                            if l < 16 then sa2 <- sa2 + p2 else sb2 <- sb2 + p2
                        if count > 3 then
                            let p3 = (q - 32) * int xq3.[e + l]
                            if l < 16 then sa3 <- sa3 + p3 else sb3 <- sb3 + p3
                    let sa = int (sbyte row.[scOff + 2 * k])
                    let sbv = int (sbyte row.[scOff + 2 * k + 1])
                    a0 <- a0 + d * xd0.[e / 32] * float32 (sa * sa0 + sbv * sb0)
                    if count > 1 then
                        a1 <- a1 + d * xd1.[e / 32] * float32 (sa * sa1 + sbv * sb1)
                    if count > 2 then
                        a2 <- a2 + d * xd2.[e / 32] * float32 (sa * sa2 + sbv * sb2)
                    if count > 3 then
                        a3 <- a3 + d * xd3.[e / 32] * float32 (sa * sa3 + sbv * sb3)
        struct (a0, a1, a2, a3)

    static member Q8_0(row: ReadOnlySpan<byte>, blocks: int, xq: QuantizedActivations) =
        KernelGuards.check row blocks 34 32 xq
        let struct (r, _, _, _) = PortableKernels.Q8Core(row, blocks, xq, xq, xq, xq, 1)
        r

    static member Q4_K(row: ReadOnlySpan<byte>, superBlocks: int, xq: QuantizedActivations) =
        KernelGuards.check row superBlocks 144 256 xq
        let struct (r, _, _, _) = PortableKernels.Q4Core(row, superBlocks, xq, xq, xq, xq, 1)
        r

    static member Q6_K(row: ReadOnlySpan<byte>, superBlocks: int, xq: QuantizedActivations) =
        KernelGuards.check row superBlocks 210 256 xq
        let struct (r, _, _, _) = PortableKernels.Q6Core(row, superBlocks, xq, xq, xq, xq, 1)
        r

    static member Q8_0Rows(row: ReadOnlySpan<byte>, blocks: int, xq: QuantizedActivations[], first: int, count: int, results: Span<float32>) =
        let struct (x0, x1, x2, x3) = KernelGuards.rows row blocks 34 32 xq first count results
        // One instance per row count: each is the shared body with a constant count, so no
        // per-row branch remains in the hot loop.
        let struct (r0, r1, r2, r3) =
            match count with
            | 4 -> PortableKernels.Q8Core(row, blocks, x0, x1, x2, x3, 4)
            | 3 -> PortableKernels.Q8Core(row, blocks, x0, x1, x2, x3, 3)
            | 2 -> PortableKernels.Q8Core(row, blocks, x0, x1, x2, x3, 2)
            | _ -> PortableKernels.Q8Core(row, blocks, x0, x1, x2, x3, 1)
        KernelGuards.store results count r0 r1 r2 r3

    static member Q4_KRows(row: ReadOnlySpan<byte>, superBlocks: int, xq: QuantizedActivations[], first: int, count: int, results: Span<float32>) =
        let struct (x0, x1, x2, x3) = KernelGuards.rows row superBlocks 144 256 xq first count results
        // One instance per row count: each is the shared body with a constant count, so no
        // per-row branch remains in the hot loop.
        let struct (r0, r1, r2, r3) =
            match count with
            | 4 -> PortableKernels.Q4Core(row, superBlocks, x0, x1, x2, x3, 4)
            | 3 -> PortableKernels.Q4Core(row, superBlocks, x0, x1, x2, x3, 3)
            | 2 -> PortableKernels.Q4Core(row, superBlocks, x0, x1, x2, x3, 2)
            | _ -> PortableKernels.Q4Core(row, superBlocks, x0, x1, x2, x3, 1)
        KernelGuards.store results count r0 r1 r2 r3

    static member Q6_KRows(row: ReadOnlySpan<byte>, superBlocks: int, xq: QuantizedActivations[], first: int, count: int, results: Span<float32>) =
        let struct (x0, x1, x2, x3) = KernelGuards.rows row superBlocks 210 256 xq first count results
        // One instance per row count: each is the shared body with a constant count, so no
        // per-row branch remains in the hot loop.
        let struct (r0, r1, r2, r3) =
            match count with
            | 4 -> PortableKernels.Q6Core(row, superBlocks, x0, x1, x2, x3, 4)
            | 3 -> PortableKernels.Q6Core(row, superBlocks, x0, x1, x2, x3, 3)
            | 2 -> PortableKernels.Q6Core(row, superBlocks, x0, x1, x2, x3, 2)
            | _ -> PortableKernels.Q6Core(row, superBlocks, x0, x1, x2, x3, 1)
        KernelGuards.store results count r0 r1 r2 r3

    interface ICpuKernels with
        member _.Isa = Portable
        member _.Description = $"portable (Vector<T> %d{Vector<byte>.Count * 8}-bit + scalar int8)"
        member _.DotF32(a, b) = PortableKernels.Dot(a, b)
        member _.Axpy(alpha, x, y) = PortableKernels.AxpyImpl(alpha, x, y)
        member _.DotQ8_0(row, blocks, xq) = PortableKernels.Q8_0(row, blocks, xq)
        member _.DotQ4_K(row, superBlocks, xq) = PortableKernels.Q4_K(row, superBlocks, xq)
        member _.DotQ6_K(row, superBlocks, xq) = PortableKernels.Q6_K(row, superBlocks, xq)
        member _.DotQ8_0Rows(row, blocks, xq, first, count, results) = PortableKernels.Q8_0Rows(row, blocks, xq, first, count, results)
        member _.DotQ4_KRows(row, superBlocks, xq, first, count, results) = PortableKernels.Q4_KRows(row, superBlocks, xq, first, count, results)
        member _.DotQ6_KRows(row, superBlocks, xq, first, count, results) = PortableKernels.Q6_KRows(row, superBlocks, xq, first, count, results)
