namespace Llama3.Simd

open System

/// The span kernels every project uses, one implementation per instruction-set family
/// (SimdKernels.forIsa). The portable implementation computes every member; an ISA implementation
/// inherits it and overrides what its instructions do better, so what each ISA specializes is the
/// list of its overrides. Contracts across implementations:
/// <list type="bullet">
/// <item>DecodeHalves, DecodeInt8, PositiveBits and HammingBlocks give the same bits on every
/// ISA;</item>
/// <item>DotHalves and DotInt8 sum exact double terms, so ISAs differ only in the order of the
/// additions; DotF32, Axpy and LayerNorm differ by rounding order;</item>
/// <item>Gelu is within 2e-7 relative of the exact GELU on every ISA (the erfc fit, 1.2e-7, plus
/// the rounding to single precision and the vector exponential);</item>
/// <item>Gemm gives the same bits on every ISA (each output is the same chain of FMAs);
/// SoftmaxVector differs by the vector exponential's ulps;</item>
/// <item>Add, Softmax, SwiGlu, RmsNorm's scaling, Rope and DotBF16 are the portable code on every
/// ISA (the decoder's golden output depends on their exact evaluation order; RmsNorm's sum of
/// squares is the family's DotF32).</item>
/// </list>
/// Every member checks its lengths before it reads or writes anything (ArgumentException), so a
/// refused call leaves its destination as it was; spans are not retained.
[<AbstractClass>]
type VectorKernels() =
    abstract Isa: CpuIsa
    abstract Description: string
    /// sum(a[i] * b[i]) in single precision.
    abstract DotF32: a: ReadOnlySpan<float32> * b: ReadOnlySpan<float32> -> float32
    /// y += alpha * x.
    abstract Axpy: alpha: float32 * x: ReadOnlySpan<float32> * y: Span<float32> -> unit
    /// target += other.
    abstract Add: target: Span<float32> * other: ReadOnlySpan<float32> -> unit
    /// In-place softmax, normalized by division (llama3.cu's order).
    abstract Softmax: x: Span<float32> -> unit
    /// gate = silu(gate) * up.
    abstract SwiGlu: gate: Span<float32> * up: ReadOnlySpan<float32> -> unit
    /// o = w * (x / sqrt(mean(x^2) + eps)), the sum of squares by DotF32 (llama3.cu's order).
    abstract RmsNorm: o: Span<float32> * x: ReadOnlySpan<float32> * w: ReadOnlySpan<float32> * eps: float32 -> unit
    /// Rotates each of <paramref name="heads"/> heads of <paramref name="v"/> by (cos, sin) pairs:
    /// pairs (j, j + headDim / 2) when <paramref name="neox"/>, else (2j, 2j + 1).
    abstract Rope: v: Span<float32> * heads: int * headDim: int * neox: bool * cos: ReadOnlySpan<float32> * sin: ReadOnlySpan<float32> -> unit
    /// sum(bf16[i] * x[i]) over little-endian bfloat16 values (the upper half of a float32).
    abstract DotBF16: row: ReadOnlySpan<byte> * x: ReadOnlySpan<float32> -> float32
    /// GELU in place: x * erfc(-x / sqrt 2) / 2 in double (Erfc), -0 below -60, NaN kept.
    abstract Gelu: x: Span<float32> -> unit
    /// o = (x - mean) / sqrt(variance + eps) * w + b, mean and variance accumulated in double.
    abstract LayerNorm: o: Span<float32> * x: ReadOnlySpan<float32> * w: ReadOnlySpan<float32> * b: ReadOnlySpan<float32> * eps: float32 -> unit
    /// Little-endian IEEE halves to singles, exactly (HalfLanes).
    abstract DecodeHalves: halves: ReadOnlySpan<byte> * destination: Span<float32> -> unit
    /// float32 values[i] * scale (rounded to single precision).
    abstract DecodeInt8: values: ReadOnlySpan<sbyte> * scale: float32 * destination: Span<float32> -> unit
    /// sum(query[i] * half[i]) over exact double terms.
    abstract DotHalves: query: ReadOnlySpan<float32> * halves: ReadOnlySpan<byte> -> float
    /// sum(query[i] * (float32 values[i] * scale)) over exact double terms.
    abstract DotInt8: query: ReadOnlySpan<float32> * values: ReadOnlySpan<sbyte> * scale: float32 -> float
    /// Bit i of the little-endian words set when values[i] &gt; 0 (zeros and NaN clear); the
    /// words covering the values are cleared first, later words are not touched.
    abstract PositiveBits: values: ReadOnlySpan<float32> * into: Span<uint64> -> unit
    /// C = A B over float32: rows x depth A (row r at a[r * aStride]), depth x cols B (row e at
    /// b[e * bStride]), rows x cols C (row r at c[r * cStride], overwritten). Each output sums its
    /// depth terms in order, one FMA each, so a value does not depend on rows, cols or the ISA's
    /// width beyond FMA rounding (every ISA fuses).
    abstract Gemm: a: ReadOnlySpan<float32> * aStride: int * b: ReadOnlySpan<float32> * bStride: int * c: Span<float32> * cStride: int * rows: int * cols: int * depth: int -> unit
    /// In-place softmax with a vector exponential (each value within a few ulp of the exact one),
    /// normalized by multiplying by the reciprocal of the sum; for attention over many positions
    /// (the decoder keeps Softmax).
    abstract SoftmaxVector: x: Span<float32> -> unit
    /// Hamming distances from <paramref name="query"/> (W = query.Length words) to the rows of
    /// signature blocks laid out transposed, eight rows per block: word w of row 8b + j at
    /// blocks[(b * W + w) * 8 + j]. Writes distances[8b + j] for every block (blocks.Length must be
    /// a multiple of 8 W; distances at least 8 per block). Exact integers on every ISA.
    abstract HammingBlocks: query: ReadOnlySpan<uint64> * blocks: ReadOnlySpan<uint64> * distances: Span<int> -> unit

/// Argument checks shared by the implementations, made before anything is read or written.
module internal Guards =

    let inline atLeast (name: string) (length: int) (count: int) =
        if length < count then invalidArg name $"%d{length} values where %d{count} are needed"

    let inline halves (halves: ReadOnlySpan<byte>) (count: int) =
        if halves.Length < 2 * count then invalidArg "halves" "Fewer halves than values"

    let inline values (length: int) (count: int) =
        if length < count then invalidArg "values" "Fewer values than the destination or query holds"

    /// A Gemm's shapes: non-negative dimensions, strides no shorter than the rows they step over
    /// (rows of C never overlap), every span long enough (computed in 64 bits).
    let gemm (aLength: int) (aStride: int) (bLength: int) (bStride: int) (cLength: int) (cStride: int) (rows: int) (cols: int) (depth: int) =
        if rows < 0 || cols < 0 || depth < 0 then invalidArg "rows" "Negative dimensions"
        if rows > 0 && cols > 0 then
            if (rows > 1 && aStride < depth) || aStride < 0 then invalidArg "aStride" "A's stride is shorter than its rows"
            if (depth > 1 && bStride < cols) || bStride < 0 then invalidArg "bStride" "B's stride is shorter than its rows"
            if (rows > 1 && cStride < cols) || cStride < 0 then invalidArg "cStride" "C's stride is shorter than its rows"
            if int64 aLength < int64 (rows - 1) * int64 aStride + int64 depth then invalidArg "a" "A is shorter than its rows"
            if depth > 0 && int64 bLength < int64 (depth - 1) * int64 bStride + int64 cols then invalidArg "b" "B is shorter than its rows"
            if int64 cLength < int64 (rows - 1) * int64 cStride + int64 cols then invalidArg "c" "C is shorter than its rows"

    /// A HammingBlocks call: whole blocks, room for every distance; returns the block count.
    let hamming (words: int) (blocks: int) (distances: int) =
        if words < 1 then invalidArg "query" "An empty query"
        if blocks % (8 * words) <> 0 then invalidArg "blocks" "Not a whole number of eight-row blocks of the query's words"
        let count = blocks / (8 * words)
        if distances < 8 * count then invalidArg "distances" "Fewer distances than rows"
        count

    let inline words (into: Span<uint64>) (count: int) =
        if into.Length < ((count + 63) >>> 6) then invalidArg "into" "Too few words for the values"
