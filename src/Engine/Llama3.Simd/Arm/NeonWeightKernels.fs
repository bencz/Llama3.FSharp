namespace Llama3.Simd

open System
open System.Runtime.CompilerServices
open System.Runtime.InteropServices
open System.Runtime.Intrinsics
open System.Runtime.Intrinsics.Arm

/// The Q8_0 dots of the NEON family (IWeightKernels.DotQ8_0 and DotQ8_0Panel): every value is the
/// chain over the blocks in order, acc = fma(float(exact block sum), d_w * d_x, acc). A panel packs
/// four weight rows at a time (four passes for sixteen), a slice of blocks at a time, so that each
/// int32 lane is one weight row: per block, eight SDOT by element (without DotProd, the dword
/// broadcast and dot16's SMULL, SADDLP and ADDP) sum the block of four rows exactly, then one
/// conversion and one FMA. Also the 16-byte dot (four 4-byte sums) the K-quant kernels use. Loads from the weight rows skip bounds checks: the callers
/// validated every length with KernelGuards.
module internal NeonQ8 =

    /// Blocks packed at a time: 4 x 32 bytes of weights each.
    [<Literal>]
    let ChunkBlocks = 16

    /// Per-thread packing buffers: the transposed weights and their scales.
    [<AbstractClass; Sealed>]
    type Scratch private () =
        [<ThreadStatic; DefaultValue>]
        static val mutable private packed: Vector128<sbyte>[]
        [<ThreadStatic; DefaultValue>]
        static val mutable private halves: uint32[]
        [<ThreadStatic; DefaultValue>]
        static val mutable private scales: float32[]

        static member Get() =
            if isNull Scratch.packed then
                Scratch.packed <- Array.zeroCreate (ChunkBlocks * 8)
                Scratch.halves <- Array.zeroCreate (ChunkBlocks * 4)
                Scratch.scales <- Array.zeroCreate (ChunkBlocks * 4)
            struct (Scratch.packed, Scratch.halves, Scratch.scales)

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let private quants (q: sbyte[]) (offset: int) = Vector128.LoadUnsafe(&MemoryMarshal.GetArrayDataReference q, unativeint offset)

    /// acc[i] += sum_{k<4} a[4i+k]*b[4i+k]: SDOT, or without DotProd the int16 products
    /// (SMULL/SMULL2, at most 128 x 128) summed in pairs into int32 (SADDLP) and the pairs of
    /// pairs (ADDP), so each lane holds its own four products as SDOT's does.
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let dot16 (acc: Vector128<int>) (a: Vector128<sbyte>) (b: Vector128<sbyte>) : Vector128<int> =
        if Dp.IsSupported then Dp.DotProduct(acc, a, b)
        else
            let lo = AdvSimd.MultiplyWideningLower(a.GetLower(), b.GetLower())
            let hi = AdvSimd.MultiplyWideningUpper(a, b)
            acc + AdvSimd.Arm64.AddPairwise(AdvSimd.AddPairwiseWidening lo, AdvSimd.AddPairwiseWidening hi)

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let private rowHalf (weights: ReadOnlySpan<byte>) (rows: int) (rowBytes: int) (j: int) (o: int) =
        if j < rows then Vector128.LoadUnsafe(&MemoryMarshal.GetReference weights, unativeint (j * rowBytes + o)).AsInt32()
        else Vector128<int>.Zero

    /// The 4 x 4 dword transpose of rows a, b, c, d into packed[at .. at + 3].
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let private transpose (packed: Vector128<sbyte>[]) (at: int) (a: Vector128<int>) (b: Vector128<int>) (c: Vector128<int>) (d: Vector128<int>) =
        let t0 = AdvSimd.Arm64.ZipLow(a, b).AsInt64()
        let t1 = AdvSimd.Arm64.ZipHigh(a, b).AsInt64()
        let t2 = AdvSimd.Arm64.ZipLow(c, d).AsInt64()
        let t3 = AdvSimd.Arm64.ZipHigh(c, d).AsInt64()
        packed.[at] <- AdvSimd.Arm64.ZipLow(t0, t2).AsSByte()
        packed.[at + 1] <- AdvSimd.Arm64.ZipHigh(t0, t2).AsSByte()
        packed.[at + 2] <- AdvSimd.Arm64.ZipLow(t1, t3).AsSByte()
        packed.[at + 3] <- AdvSimd.Arm64.ZipHigh(t1, t3).AsSByte()

    /// Packs blocks [c0, c0 + nb) of weight rows [r0, r0 + 4) (rows from wRows on are zero):
    /// packed[b * 8 + k] holds dword k of each row in its lane.
    let pack (weights: ReadOnlySpan<byte>) (rowBytes: int) (wRows: int) (r0: int) (c0: int) (nb: int) (packed: Vector128<sbyte>[]) (halves: uint32[]) (scales: float32[]) =
        let rows = wRows - r0
        let view = weights.Slice(min (r0 * rowBytes) weights.Length)
        for b in 0 .. nb - 1 do
            let o = (c0 + b) * 34
            transpose packed (b * 8) (rowHalf view rows rowBytes 0 (o + 2)) (rowHalf view rows rowBytes 1 (o + 2)) (rowHalf view rows rowBytes 2 (o + 2)) (rowHalf view rows rowBytes 3 (o + 2))
            transpose packed (b * 8 + 4) (rowHalf view rows rowBytes 0 (o + 18)) (rowHalf view rows rowBytes 1 (o + 18)) (rowHalf view rows rowBytes 2 (o + 18)) (rowHalf view rows rowBytes 3 (o + 18))
            for j in 0 .. 3 do
                halves.[b * 4 + j] <-
                    if j < rows then uint32 view.[j * rowBytes + o] ||| (uint32 view.[j * rowBytes + o + 1] <<< 8) else 0u
        for g in 0 .. nb - 1 do
            (HalfLanes.v128 (Vector128.LoadUnsafe(&halves.[g * 4]))).StoreUnsafe(&scales.[g * 4])

    /// acc + the 4-byte dots of each lane's weights with dword <paramref name="lane"/> of x (a
    /// constant after inlining).
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let inline byLane (acc: Vector128<int>) (w: Vector128<sbyte>) (x: Vector128<sbyte>) (lane: byte) =
        if Dp.IsSupported then Dp.DotProductBySelectedQuadruplet(acc, w, x, lane)
        else dot16 acc w (AdvSimd.DuplicateSelectedScalarToVector128(x.AsInt32(), lane).AsSByte())

    /// The block's four exact integer sums for one activation row (two independent chains).
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let blockSums (packed: Vector128<sbyte>[]) (at: int) (q: sbyte[]) (o: int) =
        let lo = quants q o
        let hi = quants q (o + 16)
        let even = byLane (byLane (byLane (byLane Vector128<int>.Zero packed.[at] lo 0uy) packed.[at + 2] lo 2uy) packed.[at + 4] hi 0uy) packed.[at + 6] hi 2uy
        let odd = byLane (byLane (byLane (byLane Vector128<int>.Zero packed.[at + 1] lo 1uy) packed.[at + 3] lo 3uy) packed.[at + 5] hi 1uy) packed.[at + 7] hi 3uy
        even + odd

    /// Blocks [c0, c0 + nb) for up to four activation rows, continuing their accumulators.
    let inline run (packed: Vector128<sbyte>[]) (scales: float32[]) (c0: int) (nb: int) (x0: QuantizedActivations) (x1: QuantizedActivations) (x2: QuantizedActivations) (x3: QuantizedActivations) (count: int) (a0: Vector128<float32>) (a1: Vector128<float32>) (a2: Vector128<float32>) (a3: Vector128<float32>) =
        let mutable a0 = a0
        let mutable a1 = a1
        let mutable a2 = a2
        let mutable a3 = a3
        for b in 0 .. nb - 1 do
            let blk = c0 + b
            let at = b * 8
            let o = blk * 32
            let ws = Vector128.LoadUnsafe(&scales.[b * 4])
            a0 <- AdvSimd.FusedMultiplyAdd(a0, AdvSimd.ConvertToSingle(blockSums packed at x0.Quants o), ws * Vector128.Create(x0.Scales.[blk]))
            if count > 1 then
                a1 <- AdvSimd.FusedMultiplyAdd(a1, AdvSimd.ConvertToSingle(blockSums packed at x1.Quants o), ws * Vector128.Create(x1.Scales.[blk]))
            if count > 2 then
                a2 <- AdvSimd.FusedMultiplyAdd(a2, AdvSimd.ConvertToSingle(blockSums packed at x2.Quants o), ws * Vector128.Create(x2.Scales.[blk]))
            if count > 3 then
                a3 <- AdvSimd.FusedMultiplyAdd(a3, AdvSimd.ConvertToSingle(blockSums packed at x3.Quants o), ws * Vector128.Create(x3.Scales.[blk]))
        struct (a0, a1, a2, a3)

    let run4 packed scales c0 nb x0 x1 x2 x3 a0 a1 a2 a3 = run packed scales c0 nb x0 x1 x2 x3 4 a0 a1 a2 a3
    let run3 packed scales c0 nb x0 x1 x2 x3 a0 a1 a2 a3 = run packed scales c0 nb x0 x1 x2 x3 3 a0 a1 a2 a3
    let run2 packed scales c0 nb x0 x1 x2 x3 a0 a1 a2 a3 = run packed scales c0 nb x0 x1 x2 x3 2 a0 a1 a2 a3
    let run1 packed scales c0 nb x0 x1 x2 x3 a0 a1 a2 a3 = run packed scales c0 nb x0 x1 x2 x3 1 a0 a1 a2 a3

    /// The panel (validated by the caller): four weight rows per pass.
    let panel (weights: ReadOnlySpan<byte>) (rowBytes: int) (wRows: int) (blocks: int) (xq: QuantizedActivations[]) (first: int) (count: int) (results: Span<float32>) =
        let struct (packed, halves, scales) = Scratch.Get()
        let out = &MemoryMarshal.GetReference results
        let mutable r0 = 0
        while r0 < wRows do
            let mutable c0 = 0
            while c0 < blocks || (c0 = 0 && blocks = 0) do
                let nb = min ChunkBlocks (blocks - c0)
                if nb > 0 then pack weights rowBytes wRows r0 c0 nb packed halves scales
                let mutable i = 0
                while i < count do
                    let n = min 4 (count - i)
                    let x0 = xq.[first + i]
                    let x1 = if n > 1 then xq.[first + i + 1] else x0
                    let x2 = if n > 2 then xq.[first + i + 2] else x0
                    let x3 = if n > 3 then xq.[first + i + 3] else x0
                    let fresh = c0 = 0
                    let s0 = if fresh then Vector128<float32>.Zero else Vector128.LoadUnsafe(&out, unativeint (i * 16 + r0))
                    let s1 = if fresh || n < 2 then Vector128<float32>.Zero else Vector128.LoadUnsafe(&out, unativeint ((i + 1) * 16 + r0))
                    let s2 = if fresh || n < 3 then Vector128<float32>.Zero else Vector128.LoadUnsafe(&out, unativeint ((i + 2) * 16 + r0))
                    let s3 = if fresh || n < 4 then Vector128<float32>.Zero else Vector128.LoadUnsafe(&out, unativeint ((i + 3) * 16 + r0))
                    let struct (v0, v1, v2, v3) =
                        match n with
                        | 4 -> run4 packed scales c0 nb x0 x1 x2 x3 s0 s1 s2 s3
                        | 3 -> run3 packed scales c0 nb x0 x1 x2 x3 s0 s1 s2 s3
                        | 2 -> run2 packed scales c0 nb x0 x1 x2 x3 s0 s1 s2 s3
                        | _ -> run1 packed scales c0 nb x0 x1 x2 x3 s0 s1 s2 s3
                    v0.StoreUnsafe(&out, unativeint (i * 16 + r0))
                    if n > 1 then v1.StoreUnsafe(&out, unativeint ((i + 1) * 16 + r0))
                    if n > 2 then v2.StoreUnsafe(&out, unativeint ((i + 2) * 16 + r0))
                    if n > 3 then v3.StoreUnsafe(&out, unativeint ((i + 3) * 16 + r0))
                    i <- i + n
                c0 <- c0 + max 1 nb
            r0 <- r0 + 4

    /// One weight row against one activation row: each block's 32 products summed exactly, then
    /// the chain.
    let chain (row: ReadOnlySpan<byte>) (blocks: int) (x: QuantizedActivations) =
        let q = x.Quants
        let d = x.Scales
        let r = &MemoryMarshal.GetReference row
        let mutable acc = 0.0f
        for b in 0 .. blocks - 1 do
            let o = b * 34
            let w0 = Vector128.LoadUnsafe(&r, unativeint (o + 2)).AsSByte()
            let w1 = Vector128.LoadUnsafe(&r, unativeint (o + 18)).AsSByte()
            let s = dot16 (dot16 Vector128<int>.Zero w0 (quants q (b * 32))) w1 (quants q (b * 32 + 16))
            acc <- MathF.FusedMultiplyAdd(float32 (Vector128.Sum s), HalfLanes.scalar (uint16 row.[o] ||| (uint16 row.[o + 1] <<< 8)) * d.[b], acc)
        acc

/// The group sums of the NEON family (IWeightKernels.SumGroups16): one SDOT per group (dot16;
/// without DotProd its widening products) leaves four partial sums, and two rounds of ADDP put
/// four groups' sums in one vector.
module internal NeonGroups =
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let private group (q: ReadOnlySpan<sbyte>) (x: ReadOnlySpan<sbyte>) (g: int) =
        NeonQ8.dot16 Vector128<int>.Zero
            (Vector128.LoadUnsafe(&MemoryMarshal.GetReference q, unativeint (16 * g)))
            (Vector128.LoadUnsafe(&MemoryMarshal.GetReference x, unativeint (16 * g)))

    let sum (q: ReadOnlySpan<sbyte>) (x: ReadOnlySpan<sbyte>) (sums: Span<int>) =
        let groups = KernelGuards.groups q x sums
        let mutable g = 0
        while g + 4 <= groups do
            let p01 = AdvSimd.Arm64.AddPairwise(group q x g, group q x (g + 1))
            let p23 = AdvSimd.Arm64.AddPairwise(group q x (g + 2), group q x (g + 3))
            AdvSimd.Arm64.AddPairwise(p01, p23).StoreUnsafe(&MemoryMarshal.GetReference sums, unativeint g)
            g <- g + 4
        while g < groups do
            sums.[g] <- Vector128.Sum(group q x g)
            g <- g + 1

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
        AdvSimd.FusedMultiplyAdd(acc, AdvSimd.ConvertToSingle(NeonQ8.dot16 Vector128<int>.Zero (q.AsSByte()) x), Vector128.Create factor)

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
                a0 <- AdvSimd.FusedMultiplyAdd(a0, AdvSimd.ConvertToSingle(NeonQ8.dot16 (NeonQ8.dot16 Vector128<int>.Zero l0 (loadS xq0 e)) l1 (loadS xq0 (e + 16))), Vector128.Create(d * float32 sc0 * xd0.[blk]))
                a0 <- AdvSimd.FusedMultiplyAdd(a0, AdvSimd.ConvertToSingle(NeonQ8.dot16 (NeonQ8.dot16 Vector128<int>.Zero h0 (loadS xq0 (e + 32))) h1 (loadS xq0 (e + 48))), Vector128.Create(d * float32 sc1 * xd0.[blk + 1]))
                if count > 1 then
                    c1 <-
                        c1
                        + dmin * (float32 m0 * xd1.[blk] * float32 (sm16x1.[2 * blk] + sm16x1.[2 * blk + 1])
                                  + float32 m1 * xd1.[blk + 1] * float32 (sm16x1.[2 * blk + 2] + sm16x1.[2 * blk + 3]))
                    a1 <- AdvSimd.FusedMultiplyAdd(a1, AdvSimd.ConvertToSingle(NeonQ8.dot16 (NeonQ8.dot16 Vector128<int>.Zero l0 (loadS xq1 e)) l1 (loadS xq1 (e + 16))), Vector128.Create(d * float32 sc0 * xd1.[blk]))
                    a1 <- AdvSimd.FusedMultiplyAdd(a1, AdvSimd.ConvertToSingle(NeonQ8.dot16 (NeonQ8.dot16 Vector128<int>.Zero h0 (loadS xq1 (e + 32))) h1 (loadS xq1 (e + 48))), Vector128.Create(d * float32 sc1 * xd1.[blk + 1]))
                if count > 2 then
                    c2 <-
                        c2
                        + dmin * (float32 m0 * xd2.[blk] * float32 (sm16x2.[2 * blk] + sm16x2.[2 * blk + 1])
                                  + float32 m1 * xd2.[blk + 1] * float32 (sm16x2.[2 * blk + 2] + sm16x2.[2 * blk + 3]))
                    a2 <- AdvSimd.FusedMultiplyAdd(a2, AdvSimd.ConvertToSingle(NeonQ8.dot16 (NeonQ8.dot16 Vector128<int>.Zero l0 (loadS xq2 e)) l1 (loadS xq2 (e + 16))), Vector128.Create(d * float32 sc0 * xd2.[blk]))
                    a2 <- AdvSimd.FusedMultiplyAdd(a2, AdvSimd.ConvertToSingle(NeonQ8.dot16 (NeonQ8.dot16 Vector128<int>.Zero h0 (loadS xq2 (e + 32))) h1 (loadS xq2 (e + 48))), Vector128.Create(d * float32 sc1 * xd2.[blk + 1]))
                if count > 3 then
                    c3 <-
                        c3
                        + dmin * (float32 m0 * xd3.[blk] * float32 (sm16x3.[2 * blk] + sm16x3.[2 * blk + 1])
                                  + float32 m1 * xd3.[blk + 1] * float32 (sm16x3.[2 * blk + 2] + sm16x3.[2 * blk + 3]))
                    a3 <- AdvSimd.FusedMultiplyAdd(a3, AdvSimd.ConvertToSingle(NeonQ8.dot16 (NeonQ8.dot16 Vector128<int>.Zero l0 (loadS xq3 e)) l1 (loadS xq3 (e + 16))), Vector128.Create(d * float32 sc0 * xd3.[blk]))
                    a3 <- AdvSimd.FusedMultiplyAdd(a3, AdvSimd.ConvertToSingle(NeonQ8.dot16 (NeonQ8.dot16 Vector128<int>.Zero h0 (loadS xq3 (e + 32))) h1 (loadS xq3 (e + 48))), Vector128.Create(d * float32 sc1 * xd3.[blk + 1]))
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
        NeonQ8.chain row blocks xq

    static member Q4_K(row: ReadOnlySpan<byte>, superBlocks: int, xq: QuantizedActivations) =
        KernelGuards.check row superBlocks 144 256 xq
        let struct (r, _, _, _) = NeonWeightKernels.Q4Core(row, superBlocks, xq, xq, xq, xq, 1)
        r

    static member Q6_K(row: ReadOnlySpan<byte>, superBlocks: int, xq: QuantizedActivations) =
        KernelGuards.check row superBlocks 210 256 xq
        let struct (r, _, _, _) = NeonWeightKernels.Q6Core(row, superBlocks, xq, xq, xq, xq, 1)
        r

    static member Q8_0Panel(weights: ReadOnlySpan<byte>, rowBytes: int, wRows: int, blocks: int, xq: QuantizedActivations[], first: int, count: int, results: Span<float32>) =
        KernelGuards.panel weights rowBytes wRows blocks xq first count results
        if count = 1 then
            // One activation row (decoding, bound by memory): one weight row at a time, one
            // sequential stream per thread.
            for j in 0 .. wRows - 1 do results.[j] <- NeonQ8.chain (weights.Slice(j * rowBytes)) blocks xq.[first]
        else NeonQ8.panel weights rowBytes wRows blocks xq first count results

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
        member _.DotQ4_KRows(row, superBlocks, xq, first, count, results) = NeonWeightKernels.Q4_KRows(row, superBlocks, xq, first, count, results)
        member _.DotQ6_KRows(row, superBlocks, xq, first, count, results) = NeonWeightKernels.Q6_KRows(row, superBlocks, xq, first, count, results)
        member _.SumGroups16(q, x, sums) = NeonGroups.sum q x sums
        member _.DotQ8_0Panel(weights, rowBytes, wRows, blocks, xq, first, count, results) =
            NeonWeightKernels.Q8_0Panel(weights, rowBytes, wRows, blocks, xq, first, count, results)
