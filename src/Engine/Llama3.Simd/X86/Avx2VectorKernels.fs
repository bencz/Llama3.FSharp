namespace Llama3.Simd

open System
open System.Runtime.Intrinsics
open System.Runtime.Intrinsics.X86

/// x86-64 AVX2 + FMA. Vector&lt;T&gt; is already 256-bit here, so the portable body serves most
/// kernels; this overrides the float dot (four FMA chains, widened to AVX-512F when present) and
/// the sign bits (eight lanes per MOVMSKPS). Only instantiate when
/// <c>CpuFeatures.isSupported X86Avx2</c>.
type Avx2VectorKernels() =
    inherit PortableVectorKernels()

    override _.Isa = X86Avx2
    override _.Description = $"x86-64 %s{CpuFeatures.describe ()}"

    override _.DotF32(a, b) =
        Guards.atLeast "b" b.Length a.Length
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

    override _.PositiveBits(values, into) =
        let n = values.Length
        Guards.words into n
        into.Slice(0, (n + 63) >>> 6).Clear()
        let mutable i = 0
        // Groups of eight never cross a 64-bit word.
        while i + 8 <= n do
            let m = Avx.MoveMask(Avx.Compare(Vector256.Create<float32>(values.Slice(i, 8)), Vector256<float32>.Zero, FloatComparisonMode.OrderedGreaterThanNonSignaling))
            into.[i >>> 6] <- into.[i >>> 6] ||| (uint64 (uint32 m) <<< (i &&& 63))
            i <- i + 8
        while i < n do
            if values.[i] > 0.0f then into.[i >>> 6] <- into.[i >>> 6] ||| (1UL <<< (i &&& 63))
            i <- i + 1
