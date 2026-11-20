namespace Llama3.Simd

open System
open System.Buffers.Binary
open System.Numerics
open System.Runtime.InteropServices
open System.Runtime.Intrinsics

/// Every kernel on Vector&lt;T&gt; (whose width the JIT picks: 128-bit on NEON and SSE, 256-bit on
/// AVX2 and, by default, on AVX-512 machines) with a scalar tail that computes the same
/// expression. Runs on any .NET platform and is the reference the ISA implementations are tested
/// against.
type PortableVectorKernels() =
    inherit VectorKernels()

    static let widen (v: Vector<float32>) =
        let mutable lo = Vector<float>.Zero
        let mutable hi = Vector<float>.Zero
        Vector.Widen(v, &lo, &hi)
        struct (lo, hi)

    /// The four int32 lane groups of an sbyte vector, lowest first.
    static let widenInt8 (v: Vector<sbyte>) =
        let mutable lo = Vector<int16>.Zero
        let mutable hi = Vector<int16>.Zero
        Vector.Widen(v, &lo, &hi)
        let mutable a = Vector<int32>.Zero
        let mutable b = Vector<int32>.Zero
        let mutable c = Vector<int32>.Zero
        let mutable d = Vector<int32>.Zero
        Vector.Widen(lo, &a, &b)
        Vector.Widen(hi, &c, &d)
        struct (a, b, c, d)

    static let geluLanes (input: Vector<float>) =
        let floor = Vector<float>(Erfc.GeluFloor)
        let v = Vector.ConditionalSelect(Vector.AsVectorDouble(Vector.LessThan(input, floor)), floor, input)
        let two = Vector<float>(2.0)
        let u = -v * Vector<float>(1.0 / sqrt 2.0)
        let z = Vector.Abs u
        let t = two / (two + z)
        let a = t * Vector.Exp(-z * z + Erfc.polynomial t (fun c -> Vector<float>(c)))
        Vector<float>(0.5) * v * Vector.ConditionalSelect(Vector.AsVectorDouble(Vector.GreaterThanOrEqual(u, Vector<float>.Zero)), a, two - a)

    /// acc0 += low halves of q * c, acc1 += high halves, in double (exact products).
    static member private Accumulate(acc0: byref<Vector<float>>, acc1: byref<Vector<float>>, q: Vector<float32>, c: Vector<float32>) =
        let struct (ql, qh) = widen q
        let struct (cl, ch) = widen c
        acc0 <- acc0 + ql * cl
        acc1 <- acc1 + qh * ch

    static member internal ScalarHalf(halves: ReadOnlySpan<byte>, i: int) =
        HalfLanes.scalar (BinaryPrimitives.ReadUInt16LittleEndian(halves.Slice(2 * i)))

    override _.Isa = Portable
    override _.Description = $"portable (Vector<T> %d{Vector<byte>.Count * 8}-bit)"

    override _.DotF32(a, b) =
        Guards.atLeast "b" b.Length a.Length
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

    override _.Axpy(alpha, x, y) =
        Guards.atLeast "y" y.Length x.Length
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

    override _.Add(target, other) =
        Guards.atLeast "other" other.Length target.Length
        let width = Vector<float32>.Count
        let mutable i = 0
        if Vector.IsHardwareAccelerated then
            while i + width <= target.Length do
                let t = target.Slice(i, width)
                (Vector<float32>(Span<float32>.op_Implicit t) + Vector<float32>(other.Slice(i, width))).CopyTo t
                i <- i + width
        while i < target.Length do
            target.[i] <- target.[i] + other.[i]
            i <- i + 1

    override _.Softmax x =
        if x.Length > 0 then
            let mutable maxVal = x.[0]
            for i in 1 .. x.Length - 1 do
                if x.[i] > maxVal then maxVal <- x.[i]
            let mutable sum = 0.0f
            for i in 0 .. x.Length - 1 do
                let e = MathF.Exp(x.[i] - maxVal)
                x.[i] <- e
                sum <- sum + e
            for i in 0 .. x.Length - 1 do
                x.[i] <- x.[i] / sum

    override _.SwiGlu(gate, up) =
        Guards.atLeast "up" up.Length gate.Length
        for i in 0 .. gate.Length - 1 do
            let v = gate.[i]
            gate.[i] <- v * (1.0f / (1.0f + MathF.Exp(-v))) * up.[i]

    override this.RmsNorm(o, x, w, eps) =
        let n = x.Length
        Guards.atLeast "o" o.Length n
        Guards.atLeast "w" w.Length n
        let ss = this.DotF32(x, x) / float32 n + eps
        let inv = 1.0f / MathF.Sqrt ss
        let width = Vector<float32>.Count
        let mutable i = 0
        if Vector.IsHardwareAccelerated then
            let vinv = Vector<float32>(inv)
            while i + width <= n do
                (Vector<float32>(w.Slice(i, width)) * (vinv * Vector<float32>(x.Slice(i, width)))).CopyTo(o.Slice(i, width))
                i <- i + width
        while i < n do
            o.[i] <- w.[i] * (inv * x.[i])
            i <- i + 1

    override _.Rope(v, heads, headDim, neox, cos, sin) =
        let half = headDim / 2
        if heads < 0 || headDim < 0 || headDim &&& 1 <> 0 then invalidArg "headDim" "Heads of an even, non-negative size"
        Guards.atLeast "v" v.Length (heads * headDim)
        Guards.atLeast "cos" cos.Length half
        Guards.atLeast "sin" sin.Length half
        for h in 0 .. heads - 1 do
            let hv = v.Slice(h * headDim, headDim)
            for j in 0 .. half - 1 do
                let i0 = if neox then j else 2 * j
                let i1 = if neox then j + half else 2 * j + 1
                let a = hv.[i0]
                let b = hv.[i1]
                hv.[i0] <- a * cos.[j] - b * sin.[j]
                hv.[i1] <- a * sin.[j] + b * cos.[j]

    override _.DotBF16(row, x) =
        let n = x.Length
        Guards.atLeast "row" (row.Length / 2) n
        let values = MemoryMarshal.Cast<byte, uint16>(row.Slice(0, 2 * n))
        let width = Vector<uint32>.Count
        let mutable acc = Vector<float32>.Zero
        let mutable i = 0
        if Vector.IsHardwareAccelerated && BitConverter.IsLittleEndian then
            while i + 2 * width <= n do
                let mutable lo = Vector<uint32>.Zero
                let mutable hi = Vector<uint32>.Zero
                Vector.Widen(Vector<uint16>(values.Slice(i, 2 * width)), &lo, &hi)
                acc <- Vector.FusedMultiplyAdd(Vector.AsVectorSingle(Vector.ShiftLeft(lo, 16)), Vector<float32>(x.Slice(i, width)), acc)
                acc <- Vector.FusedMultiplyAdd(Vector.AsVectorSingle(Vector.ShiftLeft(hi, 16)), Vector<float32>(x.Slice(i + width, width)), acc)
                i <- i + 2 * width
        let mutable result = Vector.Sum acc
        while i < n do
            result <- result + BitConverter.UInt32BitsToSingle(uint32 (BinaryPrimitives.ReadUInt16LittleEndian(row.Slice(2 * i))) <<< 16) * x.[i]
            i <- i + 1
        result

    override _.Gelu x =
        let n = x.Length
        let width = Vector<float32>.Count
        let mutable i = 0
        if Vector.IsHardwareAccelerated then
            while i + width <= n do
                let slot = x.Slice(i, width)
                let struct (lo, hi) = widen (Vector<float32>(Span<float32>.op_Implicit slot))
                Vector.Narrow(geluLanes lo, geluLanes hi).CopyTo slot
                i <- i + width
        while i < n do
            x.[i] <- float32 (Erfc.gelu (float x.[i]))
            i <- i + 1

    override _.LayerNorm(o, x, w, b, eps) =
        let n = x.Length
        Guards.atLeast "o" o.Length n
        Guards.atLeast "w" w.Length n
        Guards.atLeast "b" b.Length n
        let width = Vector<float32>.Count
        let vectors = if Vector.IsHardwareAccelerated then n - n % width else 0
        let mutable acc = Vector<float>.Zero
        let mutable i = 0
        while i < vectors do
            let struct (lo, hi) = widen (Vector<float32>(x.Slice(i, width)))
            acc <- acc + lo + hi
            i <- i + width
        let mutable sum = Vector.Sum acc
        while i < n do
            sum <- sum + float x.[i]
            i <- i + 1
        let mean = sum / float n
        let vmean = Vector<float>(mean)
        acc <- Vector<float>.Zero
        i <- 0
        while i < vectors do
            let struct (lo, hi) = widen (Vector<float32>(x.Slice(i, width)))
            let dl = lo - vmean
            let dh = hi - vmean
            acc <- acc + dl * dl + dh * dh
            i <- i + width
        let mutable squares = Vector.Sum acc
        while i < n do
            let c = float x.[i] - mean
            squares <- squares + c * c
            i <- i + 1
        let inv = 1.0 / sqrt (squares / float n + float eps)
        let vinv = Vector<float>(inv)
        i <- 0
        while i < vectors do
            let struct (lo, hi) = widen (Vector<float32>(x.Slice(i, width)))
            let normalized = Vector.Narrow((lo - vmean) * vinv, (hi - vmean) * vinv)
            (normalized * Vector<float32>(w.Slice(i, width)) + Vector<float32>(b.Slice(i, width))).CopyTo(o.Slice(i, width))
            i <- i + width
        while i < n do
            o.[i] <- float32 ((float x.[i] - mean) * inv) * w.[i] + b.[i]
            i <- i + 1

    override _.DecodeHalves(halves, destination) =
        let n = destination.Length
        Guards.halves halves n
        let mutable i = 0
        if Vector.IsHardwareAccelerated && BitConverter.IsLittleEndian then
            let bits = MemoryMarshal.Cast<byte, uint16>(halves.Slice(0, 2 * n))
            let lanes = Vector<uint16>.Count
            let width = Vector<float32>.Count
            while i + lanes <= n do
                let mutable lo = Vector<uint32>.Zero
                let mutable hi = Vector<uint32>.Zero
                Vector.Widen(Vector<uint16>(bits.Slice(i, lanes)), &lo, &hi)
                (HalfLanes.vector lo).CopyTo(destination.Slice(i, width))
                (HalfLanes.vector hi).CopyTo(destination.Slice(i + width, width))
                i <- i + lanes
        while i < n do
            destination.[i] <- PortableVectorKernels.ScalarHalf(halves, i)
            i <- i + 1

    override _.DecodeInt8(values, scale, destination) =
        let n = destination.Length
        Guards.values values.Length n
        let mutable i = 0
        if Vector.IsHardwareAccelerated then
            let lanes = Vector<sbyte>.Count
            let width = Vector<float32>.Count
            let s = Vector<float32>(scale)
            while i + lanes <= n do
                let struct (a, b, c, d) = widenInt8 (Vector<sbyte>(values.Slice(i, lanes)))
                (Vector.ConvertToSingle a * s).CopyTo(destination.Slice(i, width))
                (Vector.ConvertToSingle b * s).CopyTo(destination.Slice(i + width, width))
                (Vector.ConvertToSingle c * s).CopyTo(destination.Slice(i + 2 * width, width))
                (Vector.ConvertToSingle d * s).CopyTo(destination.Slice(i + 3 * width, width))
                i <- i + lanes
        while i < n do
            destination.[i] <- float32 values.[i] * scale
            i <- i + 1

    override _.DotHalves(query, halves) =
        let n = query.Length
        Guards.halves halves n
        let mutable a0 = Vector<float>.Zero
        let mutable a1 = Vector<float>.Zero
        let mutable a2 = Vector<float>.Zero
        let mutable a3 = Vector<float>.Zero
        let mutable i = 0
        if Vector.IsHardwareAccelerated && BitConverter.IsLittleEndian then
            let bits = MemoryMarshal.Cast<byte, uint16>(halves.Slice(0, 2 * n))
            let lanes = Vector<uint16>.Count
            let width = Vector<float32>.Count
            while i + lanes <= n do
                let mutable lo = Vector<uint32>.Zero
                let mutable hi = Vector<uint32>.Zero
                Vector.Widen(Vector<uint16>(bits.Slice(i, lanes)), &lo, &hi)
                let struct (q0, q1) = widen (Vector<float32>(query.Slice(i, width)))
                let struct (c0, c1) = widen (HalfLanes.vector lo)
                let struct (q2, q3) = widen (Vector<float32>(query.Slice(i + width, width)))
                let struct (c2, c3) = widen (HalfLanes.vector hi)
                a0 <- a0 + q0 * c0
                a1 <- a1 + q1 * c1
                a2 <- a2 + q2 * c2
                a3 <- a3 + q3 * c3
                i <- i + lanes
        let mutable sum = Vector.Sum((a0 + a1) + (a2 + a3))
        while i < n do
            sum <- sum + float query.[i] * float (PortableVectorKernels.ScalarHalf(halves, i))
            i <- i + 1
        sum

    override _.DotInt8(query, values, scale) =
        let n = query.Length
        Guards.values values.Length n
        let mutable a0 = Vector<float>.Zero
        let mutable a1 = Vector<float>.Zero
        let mutable i = 0
        if Vector.IsHardwareAccelerated then
            let lanes = Vector<sbyte>.Count
            let width = Vector<float32>.Count
            let s = Vector<float32>(scale)
            while i + lanes <= n do
                let struct (a, b, c, d) = widenInt8 (Vector<sbyte>(values.Slice(i, lanes)))
                PortableVectorKernels.Accumulate(&a0, &a1, Vector<float32>(query.Slice(i, width)), Vector.ConvertToSingle a * s)
                PortableVectorKernels.Accumulate(&a0, &a1, Vector<float32>(query.Slice(i + width, width)), Vector.ConvertToSingle b * s)
                PortableVectorKernels.Accumulate(&a0, &a1, Vector<float32>(query.Slice(i + 2 * width, width)), Vector.ConvertToSingle c * s)
                PortableVectorKernels.Accumulate(&a0, &a1, Vector<float32>(query.Slice(i + 3 * width, width)), Vector.ConvertToSingle d * s)
                i <- i + lanes
        let mutable sum = Vector.Sum(a0 + a1)
        while i < n do
            sum <- sum + float query.[i] * float (float32 values.[i] * scale)
            i <- i + 1
        sum

    override _.Gemm(a, aStride, b, bStride, c, cStride, rows, cols, depth) =
        Guards.gemm a.Length aStride b.Length bStride c.Length cStride rows cols depth
        if rows > 0 && cols > 0 then
            let width = Vector<float32>.Count
            // Blocks of four rows by one vector of columns: each B vector is loaded once for the
            // four rows; an A value is broadcast. Columns past the last whole vector go one by one.
            let vectorCols = if Vector.IsHardwareAccelerated then cols - cols % width else 0
            let mutable r = 0
            while r < rows do
                let n = min 4 (rows - r)
                let mutable j = 0
                while j < vectorCols do
                    let mutable c0 = Vector<float32>.Zero
                    let mutable c1 = Vector<float32>.Zero
                    let mutable c2 = Vector<float32>.Zero
                    let mutable c3 = Vector<float32>.Zero
                    for e in 0 .. depth - 1 do
                        let bv = Vector<float32>(b.Slice(e * bStride + j, width))
                        c0 <- Vector.FusedMultiplyAdd(Vector<float32>(a.[r * aStride + e]), bv, c0)
                        if n > 1 then c1 <- Vector.FusedMultiplyAdd(Vector<float32>(a.[(r + 1) * aStride + e]), bv, c1)
                        if n > 2 then c2 <- Vector.FusedMultiplyAdd(Vector<float32>(a.[(r + 2) * aStride + e]), bv, c2)
                        if n > 3 then c3 <- Vector.FusedMultiplyAdd(Vector<float32>(a.[(r + 3) * aStride + e]), bv, c3)
                    c0.CopyTo(c.Slice(r * cStride + j, width))
                    if n > 1 then c1.CopyTo(c.Slice((r + 1) * cStride + j, width))
                    if n > 2 then c2.CopyTo(c.Slice((r + 2) * cStride + j, width))
                    if n > 3 then c3.CopyTo(c.Slice((r + 3) * cStride + j, width))
                    j <- j + width
                for row in r .. r + n - 1 do
                    for col in vectorCols .. cols - 1 do
                        let mutable s = 0.0f
                        for e in 0 .. depth - 1 do s <- MathF.FusedMultiplyAdd(a.[row * aStride + e], b.[e * bStride + col], s)
                        c.[row * cStride + col] <- s
                r <- r + n

    override _.SoftmaxVector x =
        let n = x.Length
        if n > 0 then
            let width = Vector<float32>.Count
            let vectors = if Vector.IsHardwareAccelerated then n - n % width else 0
            let mutable top = Single.NegativeInfinity
            for i in 0 .. n - 1 do
                if x.[i] > top then top <- x.[i]
            let vtop = Vector<float32>(top)
            let mutable acc = Vector<float32>.Zero
            let mutable i = 0
            while i < vectors do
                let slot = x.Slice(i, width)
                let e = Vector.Exp(Vector<float32>(Span<float32>.op_Implicit slot) - vtop)
                e.CopyTo slot
                acc <- acc + e
                i <- i + width
            let mutable sum = Vector.Sum acc
            while i < n do
                let e = MathF.Exp(x.[i] - top)
                x.[i] <- e
                sum <- sum + e
                i <- i + 1
            let inv = 1.0f / sum
            let vinv = Vector<float32>(inv)
            i <- 0
            while i < vectors do
                let slot = x.Slice(i, width)
                (Vector<float32>(Span<float32>.op_Implicit slot) * vinv).CopyTo slot
                i <- i + width
            while i < n do
                x.[i] <- x.[i] * inv
                i <- i + 1

    override _.HammingBlocks(query, blocks, distances) =
        let words = query.Length
        let count = Guards.hamming words blocks.Length distances.Length
        for b in 0 .. count - 1 do
            let block = blocks.Slice(b * words * 8, words * 8)
            let mutable d0, d1, d2, d3, d4, d5, d6, d7 = 0, 0, 0, 0, 0, 0, 0, 0
            for w in 0 .. words - 1 do
                let q = query.[w]
                let lanes = block.Slice(w * 8, 8)
                d0 <- d0 + BitOperations.PopCount(lanes.[0] ^^^ q)
                d1 <- d1 + BitOperations.PopCount(lanes.[1] ^^^ q)
                d2 <- d2 + BitOperations.PopCount(lanes.[2] ^^^ q)
                d3 <- d3 + BitOperations.PopCount(lanes.[3] ^^^ q)
                d4 <- d4 + BitOperations.PopCount(lanes.[4] ^^^ q)
                d5 <- d5 + BitOperations.PopCount(lanes.[5] ^^^ q)
                d6 <- d6 + BitOperations.PopCount(lanes.[6] ^^^ q)
                d7 <- d7 + BitOperations.PopCount(lanes.[7] ^^^ q)
            let out = distances.Slice(8 * b, 8)
            out.[0] <- d0
            out.[1] <- d1
            out.[2] <- d2
            out.[3] <- d3
            out.[4] <- d4
            out.[5] <- d5
            out.[6] <- d6
            out.[7] <- d7

    override _.PositiveBits(values, into) =
        let n = values.Length
        Guards.words into n
        into.Slice(0, (n + 63) >>> 6).Clear()
        let mutable i = 0
        if Vector128.IsHardwareAccelerated then
            while i + 4 <= n do
                let m = Vector128.GreaterThan(Vector128.Create<float32>(values.Slice(i, 4)), Vector128<float32>.Zero).ExtractMostSignificantBits()
                into.[i >>> 6] <- into.[i >>> 6] ||| (uint64 m <<< (i &&& 63))
                i <- i + 4
        while i < n do
            if values.[i] > 0.0f then into.[i >>> 6] <- into.[i >>> 6] ||| (1UL <<< (i &&& 63))
            i <- i + 1
