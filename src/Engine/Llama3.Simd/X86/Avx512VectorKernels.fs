namespace Llama3.Simd

open System
open System.Buffers.Binary
open System.Runtime.InteropServices
open System.Runtime.Intrinsics
open System.Runtime.Intrinsics.X86

/// x86-64 AVX-512 (F, BW): the .NET default keeps Vector&lt;T&gt; at 256 bits, so this writes the
/// kernels whose work grows with the lane count at 512 bits: GELU on eight doubles per operation,
/// LayerNorm's double sums, halves (sixteen per conversion) and int8 components (sixty-four per
/// load) decoded and dotted, sign bits sixteen per mask. The float dot is AVX2's (it already
/// widens to AVX-512F). Only instantiate when <c>CpuFeatures.isSupported X86Avx512Vnni</c>.
type Avx512VectorKernels() =
    inherit Avx2VectorKernels()

    static let widen (v: Vector512<float32>) = Vector512.Widen v

    static let widenInt8 (v: Vector512<sbyte>) =
        let struct (lo, hi) = Vector512.Widen v
        let struct (a, b) = Vector512.Widen lo
        let struct (c, d) = Vector512.Widen hi
        struct (a, b, c, d)

    static let geluLanes (input: Vector512<float>) =
        let floor = Vector512.Create Erfc.GeluFloor
        let v = Vector512.ConditionalSelect(Vector512.LessThan(input, floor), floor, input)
        let two = Vector512.Create 2.0
        let u = -v * Vector512.Create(1.0 / sqrt 2.0)
        let z = Vector512.Abs u
        let t = two / (two + z)
        let a = t * Vector512.Exp(-z * z + Erfc.polynomial t (fun c -> Vector512.Create c))
        Vector512.Create 0.5 * v * Vector512.ConditionalSelect(Vector512.GreaterThanOrEqual(u, Vector512<float>.Zero), a, two - a)

    static member private Accumulate(acc0: byref<Vector512<float>>, acc1: byref<Vector512<float>>, q: Vector512<float32>, c: Vector512<float32>) =
        let struct (ql, qh) = widen q
        let struct (cl, ch) = widen c
        acc0 <- acc0 + ql * cl
        acc1 <- acc1 + qh * ch

    override _.Isa = X86Avx512Vnni

    override _.Gelu x =
        let n = x.Length
        let mutable i = 0
        while i + 16 <= n do
            let slot = x.Slice(i, 16)
            let struct (lo, hi) = widen (Vector512.Create<float32>(Span<float32>.op_Implicit slot))
            Vector512.Narrow(geluLanes lo, geluLanes hi).CopyTo slot
            i <- i + 16
        while i < n do
            x.[i] <- float32 (Erfc.gelu (float x.[i]))
            i <- i + 1

    override _.LayerNorm(o, x, w, b, eps) =
        let n = x.Length
        Guards.atLeast "o" o.Length n
        Guards.atLeast "w" w.Length n
        Guards.atLeast "b" b.Length n
        let vectors = n - (n &&& 15)
        let mutable acc = Vector512<float>.Zero
        let mutable i = 0
        while i < vectors do
            let struct (lo, hi) = widen (Vector512.Create<float32>(x.Slice(i, 16)))
            acc <- acc + lo + hi
            i <- i + 16
        let mutable sum = Vector512.Sum acc
        while i < n do
            sum <- sum + float x.[i]
            i <- i + 1
        let mean = sum / float n
        let vmean = Vector512.Create mean
        acc <- Vector512<float>.Zero
        i <- 0
        while i < vectors do
            let struct (lo, hi) = widen (Vector512.Create<float32>(x.Slice(i, 16)))
            let dl = lo - vmean
            let dh = hi - vmean
            acc <- acc + dl * dl + dh * dh
            i <- i + 16
        let mutable squares = Vector512.Sum acc
        while i < n do
            let c = float x.[i] - mean
            squares <- squares + c * c
            i <- i + 1
        let inv = 1.0 / sqrt (squares / float n + float eps)
        let vinv = Vector512.Create inv
        i <- 0
        while i < vectors do
            let struct (lo, hi) = widen (Vector512.Create<float32>(x.Slice(i, 16)))
            let normalized = Vector512.Narrow((lo - vmean) * vinv, (hi - vmean) * vinv)
            (normalized * Vector512.Create<float32>(w.Slice(i, 16)) + Vector512.Create<float32>(b.Slice(i, 16))).CopyTo(o.Slice(i, 16))
            i <- i + 16
        while i < n do
            o.[i] <- float32 ((float x.[i] - mean) * inv) * w.[i] + b.[i]
            i <- i + 1

    override _.DecodeHalves(halves, destination) =
        let n = destination.Length
        Guards.halves halves n
        let mutable i = 0
        if BitConverter.IsLittleEndian then
            let bits = MemoryMarshal.Cast<byte, uint16>(halves.Slice(0, 2 * n))
            while i + 32 <= n do
                let struct (lo, hi) = Vector512.Widen(Vector512.Create<uint16>(bits.Slice(i, 32)))
                (HalfLanes.v512 lo).CopyTo(destination.Slice(i, 16))
                (HalfLanes.v512 hi).CopyTo(destination.Slice(i + 16, 16))
                i <- i + 32
        while i < n do
            destination.[i] <- HalfLanes.scalar (BinaryPrimitives.ReadUInt16LittleEndian(halves.Slice(2 * i)))
            i <- i + 1

    override _.DecodeInt8(values, scale, destination) =
        let n = destination.Length
        Guards.values values.Length n
        let s = Vector512.Create scale
        let mutable i = 0
        while i + 64 <= n do
            let struct (a, b, c, d) = widenInt8 (Vector512.Create<sbyte>(values.Slice(i, 64)))
            (Vector512.ConvertToSingle a * s).CopyTo(destination.Slice(i, 16))
            (Vector512.ConvertToSingle b * s).CopyTo(destination.Slice(i + 16, 16))
            (Vector512.ConvertToSingle c * s).CopyTo(destination.Slice(i + 32, 16))
            (Vector512.ConvertToSingle d * s).CopyTo(destination.Slice(i + 48, 16))
            i <- i + 64
        while i < n do
            destination.[i] <- float32 values.[i] * scale
            i <- i + 1

    override _.DotHalves(query, halves) =
        let n = query.Length
        Guards.halves halves n
        let mutable a0 = Vector512<float>.Zero
        let mutable a1 = Vector512<float>.Zero
        let mutable a2 = Vector512<float>.Zero
        let mutable a3 = Vector512<float>.Zero
        let mutable i = 0
        if BitConverter.IsLittleEndian then
            let bits = MemoryMarshal.Cast<byte, uint16>(halves.Slice(0, 2 * n))
            while i + 32 <= n do
                let struct (lo, hi) = Vector512.Widen(Vector512.Create<uint16>(bits.Slice(i, 32)))
                Avx512VectorKernels.Accumulate(&a0, &a1, Vector512.Create<float32>(query.Slice(i, 16)), HalfLanes.v512 lo)
                Avx512VectorKernels.Accumulate(&a2, &a3, Vector512.Create<float32>(query.Slice(i + 16, 16)), HalfLanes.v512 hi)
                i <- i + 32
        let mutable sum = Vector512.Sum((a0 + a1) + (a2 + a3))
        while i < n do
            sum <- sum + float query.[i] * float (HalfLanes.scalar (BinaryPrimitives.ReadUInt16LittleEndian(halves.Slice(2 * i))))
            i <- i + 1
        sum

    override _.DotInt8(query, values, scale) =
        let n = query.Length
        Guards.values values.Length n
        let s = Vector512.Create scale
        let mutable a0 = Vector512<float>.Zero
        let mutable a1 = Vector512<float>.Zero
        let mutable a2 = Vector512<float>.Zero
        let mutable a3 = Vector512<float>.Zero
        let mutable i = 0
        while i + 64 <= n do
            let struct (a, b, c, d) = widenInt8 (Vector512.Create<sbyte>(values.Slice(i, 64)))
            Avx512VectorKernels.Accumulate(&a0, &a1, Vector512.Create<float32>(query.Slice(i, 16)), Vector512.ConvertToSingle a * s)
            Avx512VectorKernels.Accumulate(&a2, &a3, Vector512.Create<float32>(query.Slice(i + 16, 16)), Vector512.ConvertToSingle b * s)
            Avx512VectorKernels.Accumulate(&a0, &a1, Vector512.Create<float32>(query.Slice(i + 32, 16)), Vector512.ConvertToSingle c * s)
            Avx512VectorKernels.Accumulate(&a2, &a3, Vector512.Create<float32>(query.Slice(i + 48, 16)), Vector512.ConvertToSingle d * s)
            i <- i + 64
        let mutable sum = Vector512.Sum((a0 + a1) + (a2 + a3))
        while i < n do
            sum <- sum + float query.[i] * float (float32 values.[i] * scale)
            i <- i + 1
        sum

    override _.Gemm(a, aStride, b, bStride, c, cStride, rows, cols, depth) =
        Guards.gemm a.Length aStride b.Length bStride c.Length cStride rows cols depth
        if rows > 0 && cols > 0 then
            // Blocks of four rows by sixteen columns; the rest of the columns one by one with the
            // same fused chain, so every output has the portable bits.
            let vectorCols = cols - (cols &&& 15)
            let mutable r = 0
            while r < rows do
                let n = min 4 (rows - r)
                let mutable j = 0
                while j < vectorCols do
                    let mutable c0 = Vector512<float32>.Zero
                    let mutable c1 = Vector512<float32>.Zero
                    let mutable c2 = Vector512<float32>.Zero
                    let mutable c3 = Vector512<float32>.Zero
                    for e in 0 .. depth - 1 do
                        let bv = Vector512.Create<float32>(b.Slice(e * bStride + j, 16))
                        c0 <- Avx512F.FusedMultiplyAdd(Vector512.Create(a.[r * aStride + e]), bv, c0)
                        if n > 1 then c1 <- Avx512F.FusedMultiplyAdd(Vector512.Create(a.[(r + 1) * aStride + e]), bv, c1)
                        if n > 2 then c2 <- Avx512F.FusedMultiplyAdd(Vector512.Create(a.[(r + 2) * aStride + e]), bv, c2)
                        if n > 3 then c3 <- Avx512F.FusedMultiplyAdd(Vector512.Create(a.[(r + 3) * aStride + e]), bv, c3)
                    c0.CopyTo(c.Slice(r * cStride + j, 16))
                    if n > 1 then c1.CopyTo(c.Slice((r + 1) * cStride + j, 16))
                    if n > 2 then c2.CopyTo(c.Slice((r + 2) * cStride + j, 16))
                    if n > 3 then c3.CopyTo(c.Slice((r + 3) * cStride + j, 16))
                    j <- j + 16
                for row in r .. r + n - 1 do
                    for col in vectorCols .. cols - 1 do
                        let mutable s = 0.0f
                        for e in 0 .. depth - 1 do s <- MathF.FusedMultiplyAdd(a.[row * aStride + e], b.[e * bStride + col], s)
                        c.[row * cStride + col] <- s
                r <- r + n

    /// Per word, the eight rows of a block as one vector: XOR with the query word, byte counts by
    /// nibble tables, summed per byte for up to 31 words, then per row by VPSADBW.
    override _.HammingBlocks(query, blocks, distances) =
        let words = query.Length
        let count = Guards.hamming words blocks.Length distances.Length
        let source = &MemoryMarshal.GetReference blocks
        let half = Vector256.Create(0uy, 1uy, 1uy, 2uy, 1uy, 2uy, 2uy, 3uy, 1uy, 2uy, 2uy, 3uy, 2uy, 3uy, 3uy, 4uy,
                                    0uy, 1uy, 1uy, 2uy, 1uy, 2uy, 2uy, 3uy, 1uy, 2uy, 2uy, 3uy, 2uy, 3uy, 3uy, 4uy)
        let table = Vector512.Create(half, half)
        let low = Vector512.Create(0x0Fuy)
        for b in 0 .. count - 1 do
            let mutable total = Vector512<uint64>.Zero
            let mutable w = 0
            while w < words do
                let stop = min words (w + 31)
                let mutable bytes = Vector512<byte>.Zero
                while w < stop do
                    let v = (Vector512.LoadUnsafe(&source, unativeint ((b * words + w) * 8)) ^^^ Vector512.Create query.[w]).AsByte()
                    bytes <- bytes + Avx512BW.Shuffle(table, v &&& low) + Avx512BW.Shuffle(table, Vector512.ShiftRightLogical(v.AsUInt16(), 4).AsByte() &&& low)
                    w <- w + 1
                total <- total + Avx512BW.SumAbsoluteDifferences(bytes, Vector512<byte>.Zero).AsUInt64()
            let out = distances.Slice(8 * b, 8)
            for j in 0 .. 7 do out.[j] <- int (total.GetElement j)

    override _.PositiveBits(values, into) =
        let n = values.Length
        Guards.words into n
        into.Slice(0, (n + 63) >>> 6).Clear()
        let mutable i = 0
        // Groups of sixteen never cross a 64-bit word.
        while i + 16 <= n do
            let m = Vector512.GreaterThan(Vector512.Create<float32>(values.Slice(i, 16)), Vector512<float32>.Zero).ExtractMostSignificantBits()
            into.[i >>> 6] <- into.[i >>> 6] ||| (m <<< (i &&& 63))
            i <- i + 16
        while i < n do
            if values.[i] > 0.0f then into.[i >>> 6] <- into.[i >>> 6] ||| (1UL <<< (i &&& 63))
            i <- i + 1
