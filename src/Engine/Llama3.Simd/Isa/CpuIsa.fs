namespace Llama3.Simd

open System
open System.Numerics
open System.Runtime.Intrinsics.Arm
open System.Runtime.Intrinsics.X86

/// Instruction-set families, each with its VectorKernels and IWeightKernels in this library.
type CpuIsa =
    /// Vector&lt;T&gt; float path + scalar integer path. Runs on any .NET platform.
    | Portable
    /// x86-64 with AVX2 + FMA (AVX-512F widens the float dot when present).
    | X86Avx2
    /// x86-64 with AVX-512 F/BW and VNNI (VPDPBUSD): Ice Lake+, Sapphire Rapids+, AMD Zen 4/5.
    | X86Avx512Vnni
    /// ARM64 AdvSimd (NEON); int8 dot products use SDOT when the CPU has the DotProd extension.
    | ArmNeon

/// What the running CPU can execute.
[<RequireQualifiedAccess>]
module CpuFeatures =

    let isSupported (isa: CpuIsa) =
        match isa with
        | Portable -> true
        | X86Avx2 -> Avx2.IsSupported && Fma.IsSupported
        | X86Avx512Vnni -> Avx512F.IsSupported && Avx512BW.IsSupported && AvxVnni.V512.IsSupported && Fma.IsSupported
        | ArmNeon -> AdvSimd.Arm64.IsSupported

    /// Every family, widest preferred first.
    let all = [ X86Avx512Vnni; X86Avx2; ArmNeon; Portable ]

    /// The widest family the running CPU executes.
    let detect () = all |> List.find isSupported

    /// The detected features, joined by '+' (for logs and plans).
    let describe () =
        let flags =
            [ if Avx2.IsSupported then "AVX2"
              if Fma.IsSupported then "FMA"
              if Avx512F.IsSupported then "AVX-512F"
              if Avx512BW.IsSupported then "AVX-512BW"
              if AvxVnni.V512.IsSupported then "AVX-512-VNNI"
              elif AvxVnni.IsSupported then "AVX-VNNI"
              if AvxVnniInt8.IsSupported then "AVX-VNNI-INT8"
              if Avx10v1.IsSupported then "AVX10.1"
              if Avx10v2.IsSupported then "AVX10.2"
              if AdvSimd.Arm64.IsSupported then "NEON"
              if Dp.IsSupported then "DotProd" ]
        if flags.IsEmpty then $"%d{Vector<byte>.Count * 8}-bit Vector<T>" else String.Join("+", flags)
