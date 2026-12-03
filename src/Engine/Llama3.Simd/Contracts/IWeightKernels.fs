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
    /// The Q8_0 dot of one weight row with one activation row, with the value of the panel
    /// (DotQ8_0Panel) for that pair.
    abstract DotQ8_0: row: ReadOnlySpan<byte> * blocks: int * xq: QuantizedActivations -> float32
    abstract DotQ4_K: row: ReadOnlySpan<byte> * superBlocks: int * xq: QuantizedActivations -> float32
    abstract DotQ6_K: row: ReadOnlySpan<byte> * superBlocks: int * xq: QuantizedActivations -> float32
    /// The Q8_0 dots of up to KernelGuards.PanelRows weight rows (row j at byte j * rowBytes of
    /// <paramref name="weights"/>, <paramref name="blocks"/> blocks each) with the activation rows
    /// xq[first .. first + count - 1]: results[i * PanelRows + j] for activation row i and weight
    /// row j (lanes j >= wRows hold no value). Each value is, from 0, for every block b in order,
    /// acc = fma(float(the exact integer sum of the block's 32 products), d_w(b) * d_x(b), acc):
    /// the same bits on every family, whatever the panel and the row count.
    abstract DotQ8_0Panel: weights: ReadOnlySpan<byte> * rowBytes: int * wRows: int * blocks: int * xq: QuantizedActivations[] * first: int * count: int * results: Span<float32> -> unit
    /// The Q4_K dots of one weight row with up to <c>KernelGuards.RowsPerDot</c> activation rows
    /// xq[first .. first + count - 1], into results[0 .. count - 1]: the weights are loaded and
    /// unpacked once, and each result equals the single-row dot bit for bit (both are the same
    /// code). DotQ6_KRows is the same for Q6_K.
    abstract DotQ4_KRows: row: ReadOnlySpan<byte> * superBlocks: int * xq: QuantizedActivations[] * first: int * count: int * results: Span<float32> -> unit
    abstract DotQ6_KRows: row: ReadOnlySpan<byte> * superBlocks: int * xq: QuantizedActivations[] * first: int * count: int * results: Span<float32> -> unit
    /// The exact integer dot of every group of 16: sums[g] = sum over l of q[16g + l] * x[16g + l]
    /// for g below q.Length / 16 (q.Length a multiple of 16, x at least as long, room for the
    /// sums). The int8 core of the group formats (GroupDots); q and x are never -128.
    abstract SumGroups16: q: ReadOnlySpan<sbyte> * x: ReadOnlySpan<sbyte> * sums: Span<int> -> unit
