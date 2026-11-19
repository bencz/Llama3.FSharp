namespace Llama3.Simd

open System

/// The hot loops of the model's weight formats for one instruction-set family (CpuIsa): integer dots of ggml Q8_0, Q4_K and Q6_K rows against quantized activations.
/// Row arguments are the raw ggml blocks of one weight row (array- or file-mapped memory);
/// implementations validate the row and activation lengths before reading. Everything generic
/// (float dots, activations, normalizations) is <c>Vector</c>, the Llama3.Simd kernels of the
/// same family.
type IWeightKernels =
    abstract Isa: CpuIsa
    abstract Description: string
    /// The span kernels of the same family.
    abstract Vector: VectorKernels
    abstract DotQ8_0: row: ReadOnlySpan<byte> * blocks: int * xq: QuantizedActivations -> float32
    abstract DotQ4_K: row: ReadOnlySpan<byte> * superBlocks: int * xq: QuantizedActivations -> float32
    abstract DotQ6_K: row: ReadOnlySpan<byte> * superBlocks: int * xq: QuantizedActivations -> float32
    /// The dots of one weight row with up to <c>KernelGuards.RowsPerDot</c> activation rows
    /// xq[first .. first + count - 1], into results[0 .. count - 1]: the weights are loaded and
    /// unpacked once, and each result equals the single-row dot bit for bit (both are the same
    /// code).
    abstract DotQ8_0Rows: row: ReadOnlySpan<byte> * blocks: int * xq: QuantizedActivations[] * first: int * count: int * results: Span<float32> -> unit
    abstract DotQ4_KRows: row: ReadOnlySpan<byte> * superBlocks: int * xq: QuantizedActivations[] * first: int * count: int * results: Span<float32> -> unit
    abstract DotQ6_KRows: row: ReadOnlySpan<byte> * superBlocks: int * xq: QuantizedActivations[] * first: int * count: int * results: Span<float32> -> unit
