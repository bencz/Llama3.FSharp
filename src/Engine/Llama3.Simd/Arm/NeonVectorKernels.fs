namespace Llama3.Simd

open System
open System.Runtime.Intrinsics
open System.Runtime.Intrinsics.Arm

/// ARM64 AdvSimd (NEON). Vector&lt;T&gt; is 128-bit here, as NEON is, so the portable body serves
/// most kernels; this overrides the float dot (four FMLA chains) and the sign bits, which the
/// generic ExtractMostSignificantBits emulates on ARM: four comparison masks are ANDed with the
/// weights 1..8 shifted by 0, 4, 8 and 12 bits, summed and reduced by one ADDV into sixteen bits.
/// Only instantiate when <c>CpuFeatures.isSupported ArmNeon</c>.
type NeonVectorKernels() =
    inherit PortableVectorKernels()

    static let weights0 = Vector128.Create(1u, 2u, 4u, 8u)

    /// The positive lanes of <paramref name="v"/> as the bits 1, 2, 4, 8 shifted by
    /// <paramref name="shift"/>, one per lane.
    static member private Masked(v: Vector128<float32>, shift: int) =
        Vector128.AsUInt32(AdvSimd.CompareGreaterThan(v, Vector128<float32>.Zero)) &&& Vector128.ShiftLeft(weights0, shift)

    override _.Isa = ArmNeon
    override _.Description = $"ARM64 %s{CpuFeatures.describe ()}"

    override _.DotF32(a, b) =
        Guards.atLeast "b" b.Length a.Length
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

    override _.PositiveBits(values, into) =
        let n = values.Length
        Guards.words into n
        into.Slice(0, (n + 63) >>> 6).Clear()
        let mutable i = 0
        // Groups of sixteen never cross a 64-bit word.
        while i + 16 <= n do
            let sum =
                NeonVectorKernels.Masked(Vector128.Create<float32>(values.Slice(i, 4)), 0)
                + NeonVectorKernels.Masked(Vector128.Create<float32>(values.Slice(i + 4, 4)), 4)
                + NeonVectorKernels.Masked(Vector128.Create<float32>(values.Slice(i + 8, 4)), 8)
                + NeonVectorKernels.Masked(Vector128.Create<float32>(values.Slice(i + 12, 4)), 12)
            let m = AdvSimd.Arm64.AddAcross(sum).ToScalar()
            into.[i >>> 6] <- into.[i >>> 6] ||| (uint64 m <<< (i &&& 63))
            i <- i + 16
        while i < n do
            if values.[i] > 0.0f then into.[i >>> 6] <- into.[i >>> 6] ||| (1UL <<< (i &&& 63))
            i <- i + 1
