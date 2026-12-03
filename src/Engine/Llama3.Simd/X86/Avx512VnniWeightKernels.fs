namespace Llama3.Simd

open System
open System.Buffers.Binary
open System.Runtime.CompilerServices
open System.Runtime.InteropServices
open System.Runtime.Intrinsics
open System.Runtime.Intrinsics.X86

/// The Q8_0 dots of the AVX-512 VNNI family (IWeightKernels.DotQ8_0 and DotQ8_0Panel): every
/// value is the chain over the blocks in order, acc = fma(float(exact block sum), d_w * d_x, acc).
/// A panel packs 16 weight rows a slice of blocks at a time so that each int32 lane is one weight
/// row: per block, 8 VPDPBUSD with an activation dword broadcast sum the block of 16 rows in
/// integers, then one correction of the weight bias, one conversion and one FMA. Loads from the
/// weight rows skip bounds checks: the callers validated every length with KernelGuards.
module internal Avx512Q8Panel =

    /// Blocks packed at a time: 16 x 32 bytes of weights each (8 KiB in all), in L1.
    [<Literal>]
    let ChunkBlocks = 16

    /// Q8_0's signed weights become unsigned for vpdpbusd by this XOR (w + 128).
    let bias = Vector512.Create(0x80uy)
    /// vpermt2q indices gathering the 128-bit lanes 0 and 2 (resp. 1 and 3) of two vectors.
    let lanesLow = Vector512.Create(0L, 1L, 8L, 9L, 4L, 5L, 12L, 13L)
    let lanesHigh = Vector512.Create(2L, 3L, 10L, 11L, 6L, 7L, 14L, 15L)

    /// Per-thread packing buffers: the transposed weights, their scales as halves and singles.
    [<AbstractClass; Sealed>]
    type Scratch private () =
        [<ThreadStatic; DefaultValue>]
        static val mutable private packed: Vector512<byte>[]
        [<ThreadStatic; DefaultValue>]
        static val mutable private halves: uint16[]
        [<ThreadStatic; DefaultValue>]
        static val mutable private scales: float32[]

        static member Get() =
            if isNull Scratch.packed then
                Scratch.packed <- Array.zeroCreate (ChunkBlocks * 8)
                Scratch.halves <- Array.zeroCreate (ChunkBlocks * 16)
                Scratch.scales <- Array.zeroCreate (ChunkBlocks * 16)
            struct (Scratch.packed, Scratch.halves, Scratch.scales)

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let private rowBlock (weights: ReadOnlySpan<byte>) (wRows: int) (rowBytes: int) (j: int) (o: int) =
        if j < wRows then Vector256.LoadUnsafe(&MemoryMarshal.GetReference weights, unativeint (j * rowBytes + o + 2))
        else Vector256<byte>.Zero

    /// Rows m and m + 8 of block offset o, as one vector of 16 dwords.
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let private rowPair (weights: ReadOnlySpan<byte>) (wRows: int) (rowBytes: int) (m: int) (o: int) =
        Vector512.Create(rowBlock weights wRows rowBytes m o, rowBlock weights wRows rowBytes (m + 8) o).AsInt32()

    /// Packs blocks [c0, c0 + nb) of the panel's rows: packed[b * 8 + k] holds, in lane j, the
    /// biased dword k of weight row j's block b (rows past wRows are zero), and scales[b * 16 + j]
    /// its scale.
    let pack (weights: ReadOnlySpan<byte>) (rowBytes: int) (wRows: int) (c0: int) (nb: int) (packed: Vector512<byte>[]) (halves: uint16[]) (scales: float32[]) =
        for b in 0 .. nb - 1 do
            let o = (c0 + b) * 34
            // z_m holds rows m and m + 8; three rounds of unpacks and lane permutes transpose the
            // 16 x 8 dwords so that lane j of output k is dword k of row j.
            let z0 = rowPair weights wRows rowBytes 0 o
            let z1 = rowPair weights wRows rowBytes 1 o
            let z2 = rowPair weights wRows rowBytes 2 o
            let z3 = rowPair weights wRows rowBytes 3 o
            let z4 = rowPair weights wRows rowBytes 4 o
            let z5 = rowPair weights wRows rowBytes 5 o
            let z6 = rowPair weights wRows rowBytes 6 o
            let z7 = rowPair weights wRows rowBytes 7 o
            let u0 = Avx512F.UnpackLow(z0, z1).AsInt64()
            let u1 = Avx512F.UnpackHigh(z0, z1).AsInt64()
            let u2 = Avx512F.UnpackLow(z2, z3).AsInt64()
            let u3 = Avx512F.UnpackHigh(z2, z3).AsInt64()
            let u4 = Avx512F.UnpackLow(z4, z5).AsInt64()
            let u5 = Avx512F.UnpackHigh(z4, z5).AsInt64()
            let u6 = Avx512F.UnpackLow(z6, z7).AsInt64()
            let u7 = Avx512F.UnpackHigh(z6, z7).AsInt64()
            let v0 = Avx512F.UnpackLow(u0, u2)
            let v1 = Avx512F.UnpackHigh(u0, u2)
            let v2 = Avx512F.UnpackLow(u1, u3)
            let v3 = Avx512F.UnpackHigh(u1, u3)
            let v4 = Avx512F.UnpackLow(u4, u6)
            let v5 = Avx512F.UnpackHigh(u4, u6)
            let v6 = Avx512F.UnpackLow(u5, u7)
            let v7 = Avx512F.UnpackHigh(u5, u7)
            let at = b * 8
            packed.[at] <- Avx512F.PermuteVar8x64x2(v0, lanesLow, v4).AsByte() ^^^ bias
            packed.[at + 1] <- Avx512F.PermuteVar8x64x2(v1, lanesLow, v5).AsByte() ^^^ bias
            packed.[at + 2] <- Avx512F.PermuteVar8x64x2(v2, lanesLow, v6).AsByte() ^^^ bias
            packed.[at + 3] <- Avx512F.PermuteVar8x64x2(v3, lanesLow, v7).AsByte() ^^^ bias
            packed.[at + 4] <- Avx512F.PermuteVar8x64x2(v0, lanesHigh, v4).AsByte() ^^^ bias
            packed.[at + 5] <- Avx512F.PermuteVar8x64x2(v1, lanesHigh, v5).AsByte() ^^^ bias
            packed.[at + 6] <- Avx512F.PermuteVar8x64x2(v2, lanesHigh, v6).AsByte() ^^^ bias
            packed.[at + 7] <- Avx512F.PermuteVar8x64x2(v3, lanesHigh, v7).AsByte() ^^^ bias
            for j in 0 .. 15 do
                halves.[b * 16 + j] <-
                    if j < wRows then uint16 weights.[j * rowBytes + o] ||| (uint16 weights.[j * rowBytes + o + 1] <<< 8) else 0us
        // Two blocks' 32 scales per conversion (the buffers hold whole pairs).
        let mutable g = 0
        while g < nb * 16 do
            let struct (lo, hi) = Vector512.Widen(Vector512.LoadUnsafe(&halves.[g]))
            (HalfLanes.v512 lo).StoreUnsafe(&scales.[g])
            (HalfLanes.v512 hi).StoreUnsafe(&scales.[g + 16])
            g <- g + 32

    /// Activation dword i (4 quants) broadcast to every lane.
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let dword (q: sbyte[]) (i: int) =
        Vector512.Create(Unsafe.ReadUnaligned<int>(&Unsafe.As<sbyte, byte>(&q.[i]))).AsSByte()

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let dp (acc: Vector512<int>) (w: Vector512<byte>) (x: Vector512<sbyte>) = AvxVnni.V512.MultiplyWideningAndAdd(acc, w, x)

    /// The block's 16 exact integer sums for one activation row (two independent chains).
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let blockSums (packed: Vector512<byte>[]) (at: int) (q: sbyte[]) (o: int) (sums32: int[]) (blk: int) =
        let even = dp (dp (dp (dp Vector512<int>.Zero packed.[at] (dword q o)) packed.[at + 2] (dword q (o + 8))) packed.[at + 4] (dword q (o + 16))) packed.[at + 6] (dword q (o + 24))
        let odd = dp (dp (dp (dp Vector512<int>.Zero packed.[at + 1] (dword q (o + 4))) packed.[at + 3] (dword q (o + 12))) packed.[at + 5] (dword q (o + 20))) packed.[at + 7] (dword q (o + 28))
        // The bias added 128 x sum(x) to every lane.
        even + odd - Vector512.Create(sums32.[blk] <<< 7)

    /// Blocks [c0, c0 + nb) for up to four activation rows, continuing their accumulators.
    let inline run (packed: Vector512<byte>[]) (scales: float32[]) (c0: int) (nb: int) (x0: QuantizedActivations) (x1: QuantizedActivations) (x2: QuantizedActivations) (x3: QuantizedActivations) (count: int) (a0: Vector512<float32>) (a1: Vector512<float32>) (a2: Vector512<float32>) (a3: Vector512<float32>) =
        let mutable a0 = a0
        let mutable a1 = a1
        let mutable a2 = a2
        let mutable a3 = a3
        for b in 0 .. nb - 1 do
            let blk = c0 + b
            let at = b * 8
            let o = blk * 32
            let ws = Vector512.LoadUnsafe(&scales.[b * 16])
            a0 <- Avx512F.FusedMultiplyAdd(Avx512F.ConvertToVector512Single(blockSums packed at x0.Quants o x0.Sums32 blk), ws * Vector512.Create(x0.Scales.[blk]), a0)
            if count > 1 then
                a1 <- Avx512F.FusedMultiplyAdd(Avx512F.ConvertToVector512Single(blockSums packed at x1.Quants o x1.Sums32 blk), ws * Vector512.Create(x1.Scales.[blk]), a1)
            if count > 2 then
                a2 <- Avx512F.FusedMultiplyAdd(Avx512F.ConvertToVector512Single(blockSums packed at x2.Quants o x2.Sums32 blk), ws * Vector512.Create(x2.Scales.[blk]), a2)
            if count > 3 then
                a3 <- Avx512F.FusedMultiplyAdd(Avx512F.ConvertToVector512Single(blockSums packed at x3.Quants o x3.Sums32 blk), ws * Vector512.Create(x3.Scales.[blk]), a3)
        struct (a0, a1, a2, a3)

    // One method per row count: the shared body with a constant count.
    let run4 packed scales c0 nb x0 x1 x2 x3 a0 a1 a2 a3 = run packed scales c0 nb x0 x1 x2 x3 4 a0 a1 a2 a3
    let run3 packed scales c0 nb x0 x1 x2 x3 a0 a1 a2 a3 = run packed scales c0 nb x0 x1 x2 x3 3 a0 a1 a2 a3
    let run2 packed scales c0 nb x0 x1 x2 x3 a0 a1 a2 a3 = run packed scales c0 nb x0 x1 x2 x3 2 a0 a1 a2 a3
    let run1 packed scales c0 nb x0 x1 x2 x3 a0 a1 a2 a3 = run packed scales c0 nb x0 x1 x2 x3 1 a0 a1 a2 a3

    /// The panel (validated by the caller).
    let panel (weights: ReadOnlySpan<byte>) (rowBytes: int) (wRows: int) (blocks: int) (xq: QuantizedActivations[]) (first: int) (count: int) (results: Span<float32>) =
        let struct (packed, halves, scales) = Scratch.Get()
        let out = &MemoryMarshal.GetReference results
        let mutable c0 = 0
        while c0 < blocks || (c0 = 0 && blocks = 0) do
            let nb = min ChunkBlocks (blocks - c0)
            if nb > 0 then pack weights rowBytes wRows c0 nb packed halves scales
            let mutable i = 0
            while i < count do
                let n = min 4 (count - i)
                let x0 = xq.[first + i]
                let x1 = if n > 1 then xq.[first + i + 1] else x0
                let x2 = if n > 2 then xq.[first + i + 2] else x0
                let x3 = if n > 3 then xq.[first + i + 3] else x0
                // The chains continue from the previous slice's values.
                let fresh = c0 = 0
                let s0 = if fresh then Vector512<float32>.Zero else Vector512.LoadUnsafe(&out, unativeint (i * 16))
                let s1 = if fresh || n < 2 then Vector512<float32>.Zero else Vector512.LoadUnsafe(&out, unativeint ((i + 1) * 16))
                let s2 = if fresh || n < 3 then Vector512<float32>.Zero else Vector512.LoadUnsafe(&out, unativeint ((i + 2) * 16))
                let s3 = if fresh || n < 4 then Vector512<float32>.Zero else Vector512.LoadUnsafe(&out, unativeint ((i + 3) * 16))
                let struct (r0, r1, r2, r3) =
                    match n with
                    | 4 -> run4 packed scales c0 nb x0 x1 x2 x3 s0 s1 s2 s3
                    | 3 -> run3 packed scales c0 nb x0 x1 x2 x3 s0 s1 s2 s3
                    | 2 -> run2 packed scales c0 nb x0 x1 x2 x3 s0 s1 s2 s3
                    | _ -> run1 packed scales c0 nb x0 x1 x2 x3 s0 s1 s2 s3
                r0.StoreUnsafe(&out, unativeint (i * 16))
                if n > 1 then r1.StoreUnsafe(&out, unativeint ((i + 1) * 16))
                if n > 2 then r2.StoreUnsafe(&out, unativeint ((i + 2) * 16))
                if n > 3 then r3.StoreUnsafe(&out, unativeint ((i + 3) * 16))
                i <- i + n
            c0 <- c0 + max 1 nb

    /// vpermd indices putting the sums of blocks (0, 2, 4, 6 | 1, 3, 5, 7 | 8, ... | 9, ...) in
    /// block order.
    let blockOrder = Vector512.Create(0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15)

    /// Per-thread buffers of the chains: per row, 16 block scales as halves and the block terms.
    [<AbstractClass; Sealed>]
    type ChainScratch private () =
        [<ThreadStatic; DefaultValue>]
        static val mutable private halves: uint16[]
        [<ThreadStatic; DefaultValue>]
        static val mutable private terms: float32[]

        static member Get() =
            if isNull ChainScratch.halves then
                ChainScratch.halves <- Array.zeroCreate 64
                ChainScratch.terms <- Array.zeroCreate 128
            struct (ChainScratch.halves, ChainScratch.terms)

    /// The 16 block sums of eight vectors of two blocks each (lanes 0-7 block 2p, 8-15 block
    /// 2p + 1 of vector p), in block order: three rounds of unpack-and-add (every sum of dwords),
    /// then the 128-bit halves of each block added and the dwords ordered.
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let private reduce16 (z0: Vector512<int>) (z1: Vector512<int>) (z2: Vector512<int>) (z3: Vector512<int>) (z4: Vector512<int>) (z5: Vector512<int>) (z6: Vector512<int>) (z7: Vector512<int>) =
        let pair (a: Vector512<int>) (b: Vector512<int>) = Avx512F.UnpackLow(a, b) + Avx512F.UnpackHigh(a, b)
        // The qword unpacks move pairs of dwords; the sum is of dwords (a qword sum would carry).
        let quad (a: Vector512<int>) (b: Vector512<int>) =
            Avx512F.UnpackLow(a.AsInt64(), b.AsInt64()).AsInt32() + Avx512F.UnpackHigh(a.AsInt64(), b.AsInt64()).AsInt32()
        let c0 = quad (pair z0 z1) (pair z2 z3)
        let c1 = quad (pair z4 z5) (pair z6 z7)
        Avx512F.PermuteVar16x32(Avx512F.Shuffle4x128(c0, c1, 0x88uy) + Avx512F.Shuffle4x128(c0, c1, 0xDDuy), blockOrder)

    /// Blocks b + 2p and b + 2p + 1 of the row at byte o0 against the activations: their 16 lanes.
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let private pairSums (r: byref<byte>) (o0: int) (q: sbyte[]) (b: int) (p: int) =
        let o = o0 + (b + 2 * p) * 34
        let w = Vector512.Create(Vector256.LoadUnsafe(&r, unativeint (o + 2)), Vector256.LoadUnsafe(&r, unativeint (o + 36))) ^^^ bias
        AvxVnni.V512.MultiplyWideningAndAdd(Vector512<int>.Zero, w, Vector512.LoadUnsafe(&q.[(b + 2 * p) * 32]))

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let private halfAt (r: byref<byte>) (o: int) = Unsafe.ReadUnaligned<uint16>(&Unsafe.Add(&r, o))

    /// The 16 terms of blocks [b, b + 16) of the row at byte o0: the exact block sums as singles
    /// into terms[t .. t + 15], d_w * d_x into terms[t + 16 .. t + 31].
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let private terms16 (r: byref<byte>) (o0: int) (x: QuantizedActivations) (b: int) (halves: uint16[]) (h: int) (terms: float32[]) (t: int) =
        let q = x.Quants
        let s =
            reduce16 (pairSums &r o0 q b 0) (pairSums &r o0 q b 1) (pairSums &r o0 q b 2) (pairSums &r o0 q b 3)
                     (pairSums &r o0 q b 4) (pairSums &r o0 q b 5) (pairSums &r o0 q b 6) (pairSums &r o0 q b 7)
            - (Vector512.LoadUnsafe(&x.Sums32.[b]) <<< 7)
        let o = o0 + b * 34
        for i in 0 .. 15 do halves.[h + i] <- halfAt &r (o + 34 * i)
        let ws = HalfLanes.v512 (Vector512.WidenLower(Vector512.Create(Vector256.LoadUnsafe(&halves.[h]), Vector256<uint16>.Zero)))
        (Avx512F.ConvertToVector512Single s).StoreUnsafe(&terms.[t])
        (ws * Vector512.LoadUnsafe(&x.Scales.[b])).StoreUnsafe(&terms.[t + 16])

    /// One weight row against one activation row: per 16 blocks, eight VPDPBUSD, the sums of the
    /// blocks and their bias correction as one vector, the 16 scales converted at once, then the
    /// chain over the 16 terms in block order; the blocks after the last 16 one at a time.
    let chain (row: ReadOnlySpan<byte>) (blocks: int) (x: QuantizedActivations) =
        let r = &MemoryMarshal.GetReference row
        let struct (halves, terms) = ChainScratch.Get()
        let mutable acc = 0.0f
        let mutable b = 0
        while b + 16 <= blocks do
            terms16 &r 0 x b halves 0 terms 0
            for i in 0 .. 15 do acc <- MathF.FusedMultiplyAdd(terms.[i], terms.[16 + i], acc)
            b <- b + 16
        while b < blocks do
            let struct (f, s) = Avx2Q8.blockTerm &r 0 x b
            acc <- MathF.FusedMultiplyAdd(f, s, acc)
            b <- b + 1
        acc

    /// Four weight rows (rowBytes apart) against one activation row: the chain of each, the four
    /// interleaved so that their fused multiply-adds overlap (each chain's order is unchanged).
    let chain4 (weights: ReadOnlySpan<byte>) (rowBytes: int) (blocks: int) (x: QuantizedActivations) (results: Span<float32>) =
        let r = &MemoryMarshal.GetReference weights
        let struct (halves, terms) = ChainScratch.Get()
        let mutable a0 = 0.0f
        let mutable a1 = 0.0f
        let mutable a2 = 0.0f
        let mutable a3 = 0.0f
        let mutable b = 0
        while b + 16 <= blocks do
            terms16 &r 0 x b halves 0 terms 0
            terms16 &r rowBytes x b halves 16 terms 32
            terms16 &r (2 * rowBytes) x b halves 32 terms 64
            terms16 &r (3 * rowBytes) x b halves 48 terms 96
            for i in 0 .. 15 do
                a0 <- MathF.FusedMultiplyAdd(terms.[i], terms.[16 + i], a0)
                a1 <- MathF.FusedMultiplyAdd(terms.[32 + i], terms.[48 + i], a1)
                a2 <- MathF.FusedMultiplyAdd(terms.[64 + i], terms.[80 + i], a2)
                a3 <- MathF.FusedMultiplyAdd(terms.[96 + i], terms.[112 + i], a3)
            b <- b + 16
        while b < blocks do
            let struct (f0, s0) = Avx2Q8.blockTerm &r 0 x b
            let struct (f1, s1) = Avx2Q8.blockTerm &r rowBytes x b
            let struct (f2, s2) = Avx2Q8.blockTerm &r (2 * rowBytes) x b
            let struct (f3, s3) = Avx2Q8.blockTerm &r (3 * rowBytes) x b
            a0 <- MathF.FusedMultiplyAdd(f0, s0, a0)
            a1 <- MathF.FusedMultiplyAdd(f1, s1, a1)
            a2 <- MathF.FusedMultiplyAdd(f2, s2, a2)
            a3 <- MathF.FusedMultiplyAdd(f3, s3, a3)
            b <- b + 1
        results.[0] <- a0
        results.[1] <- a1
        results.[2] <- a2
        results.[3] <- a3

/// The group sums of the AVX-512 VNNI family (IWeightKernels.SumGroups16): per 64 bytes (four
/// groups), |q| and x with the signs of q make one VPDPBUSD of four partial sums per group; four
/// such vectors (a unit of 256) are reduced by a 4 x 4 transpose within each 128-bit lane (two
/// rounds of unpacks and adds) and put in group order by one VPERMD. Fewer than 16 groups left go
/// through the AVX2 sums.
module internal Avx512Groups =
    /// The reduced vector holds group 4c + k at lane 4k + c: lane i of the result reads lane
    /// 4 * (i % 4) + i / 4.
    let private order = Vector512.Create(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15)

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let private partials (q: ReadOnlySpan<sbyte>) (x: ReadOnlySpan<sbyte>) (at: int) =
        let a = Vector512.LoadUnsafe(&MemoryMarshal.GetReference q, unativeint at)
        let b = Vector512.LoadUnsafe(&MemoryMarshal.GetReference x, unativeint at)
        let signed = Vector512.ConditionalSelect(Vector512.LessThan(a, Vector512<sbyte>.Zero), -b, b)
        AvxVnni.V512.MultiplyWideningAndAdd(Vector512<int>.Zero, Vector512.Abs(a).AsByte(), signed)

    let sum (q: ReadOnlySpan<sbyte>) (x: ReadOnlySpan<sbyte>) (sums: Span<int>) =
        let groups = KernelGuards.groups q x sums
        let mutable g = 0
        while g + 16 <= groups do
            let at = 16 * g
            let a = partials q x at
            let b = partials q x (at + 64)
            let c = partials q x (at + 128)
            let d = partials q x (at + 192)
            let u0 = Avx512F.UnpackLow(a, b) + Avx512F.UnpackHigh(a, b)
            let u1 = Avx512F.UnpackLow(c, d) + Avx512F.UnpackHigh(c, d)
            // The 64-bit unpacks only move pairs of sums; the addition is in 32 bits (a 64-bit one
            // would carry from one sum into the next).
            let r = Avx512F.UnpackLow(u0.AsInt64(), u1.AsInt64()).AsInt32() + Avx512F.UnpackHigh(u0.AsInt64(), u1.AsInt64()).AsInt32()
            Avx512F.PermuteVar16x32(r, order).StoreUnsafe(&MemoryMarshal.GetReference sums, unativeint g)
            g <- g + 16
        Avx2Groups.sumFrom q x sums groups g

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
        Avx512Q8Panel.chain row blocks xq

    static member Q4_K(row: ReadOnlySpan<byte>, superBlocks: int, xq: QuantizedActivations) =
        KernelGuards.check row superBlocks 144 256 xq
        let struct (r, _, _, _) = Avx512VnniWeightKernels.Q4Core(row, superBlocks, xq, xq, xq, xq, 1)
        r

    static member Q6_K(row: ReadOnlySpan<byte>, superBlocks: int, xq: QuantizedActivations) =
        KernelGuards.check row superBlocks 210 256 xq
        let struct (r, _, _, _) = Avx512VnniWeightKernels.Q6Core(row, superBlocks, xq, xq, xq, xq, 1)
        r

    static member Q8_0Panel(weights: ReadOnlySpan<byte>, rowBytes: int, wRows: int, blocks: int, xq: QuantizedActivations[], first: int, count: int, results: Span<float32>) =
        KernelGuards.panel weights rowBytes wRows blocks xq first count results
        if count = 1 then
            // One activation row (decoding, bound by memory): the chains of four weight rows at a
            // time, interleaved; four sequential streams per thread instead of sixteen.
            let x = xq.[first]
            let mutable j = 0
            while j + 4 <= wRows do
                Avx512Q8Panel.chain4 (weights.Slice(j * rowBytes)) rowBytes blocks x (results.Slice j)
                j <- j + 4
            while j < wRows do
                results.[j] <- Avx512Q8Panel.chain (weights.Slice(j * rowBytes)) blocks x
                j <- j + 1
        else Avx512Q8Panel.panel weights rowBytes wRows blocks xq first count results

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
        member _.DotQ4_KRows(row, superBlocks, xq, first, count, results) = Avx512VnniWeightKernels.Q4_KRows(row, superBlocks, xq, first, count, results)
        member _.DotQ6_KRows(row, superBlocks, xq, first, count, results) = Avx512VnniWeightKernels.Q6_KRows(row, superBlocks, xq, first, count, results)
        member _.SumGroups16(q, x, sums) = Avx512Groups.sum q x sums
        member _.DotQ8_0Panel(weights, rowBytes, wRows, blocks, xq, first, count, results) =
            Avx512VnniWeightKernels.Q8_0Panel(weights, rowBytes, wRows, blocks, xq, first, count, results)
