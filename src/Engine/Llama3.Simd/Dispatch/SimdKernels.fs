namespace Llama3.Simd

open System

/// The kernels of each instruction-set family: VectorKernels (spans) and IWeightKernels (the ggml
/// weight formats, whose Vector is the family's VectorKernels). One instance of each per family is
/// built on first use and shared (the implementations hold no state).
[<RequireQualifiedAccess>]
module SimdKernels =

    let private create (isa: CpuIsa) : VectorKernels =
        match isa with
        | X86Avx512Vnni -> Avx512VectorKernels()
        | X86Avx2 -> Avx2VectorKernels()
        | ArmNeon -> NeonVectorKernels()
        | Portable -> PortableVectorKernels()

    let private instances = CpuFeatures.all |> List.map (fun isa -> isa, lazy (create isa)) |> dict

    /// The kernels of <paramref name="isa"/> (PlatformNotSupportedException when the CPU cannot
    /// run them).
    let forIsa (isa: CpuIsa) : VectorKernels =
        if not (CpuFeatures.isSupported isa) then
            raise (PlatformNotSupportedException $"%A{isa} kernels are not supported on this CPU (%s{CpuFeatures.describe ()})")
        instances.[isa].Value

    /// Every family this CPU runs, widest first (the tests compare each with Portable).
    let available () = CpuFeatures.all |> List.filter CpuFeatures.isSupported |> List.map forIsa

    let private best = lazy (forIsa (CpuFeatures.detect ()))

    /// The kernels of the widest family this CPU runs.
    let Best () : VectorKernels = best.Value

    let private createWeights (isa: CpuIsa) : IWeightKernels =
        match isa with
        | X86Avx512Vnni -> Avx512VnniWeightKernels(forIsa isa)
        | X86Avx2 -> Avx2WeightKernels(forIsa isa)
        | ArmNeon -> NeonWeightKernels(forIsa isa)
        | Portable -> PortableWeightKernels(forIsa isa)

    let private weights = CpuFeatures.all |> List.map (fun isa -> isa, lazy (createWeights isa)) |> dict

    /// The weight kernels of <paramref name="isa"/> (PlatformNotSupportedException when the CPU
    /// cannot run them).
    let weightsForIsa (isa: CpuIsa) : IWeightKernels =
        if not (CpuFeatures.isSupported isa) then
            raise (PlatformNotSupportedException $"%A{isa} kernels are not supported on this CPU (%s{CpuFeatures.describe ()})")
        weights.[isa].Value

    /// The weight kernels of every family this CPU runs, widest first.
    let availableWeights () = CpuFeatures.all |> List.filter CpuFeatures.isSupported |> List.map weightsForIsa
