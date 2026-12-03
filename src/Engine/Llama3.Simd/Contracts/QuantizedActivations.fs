namespace Llama3.Simd

open System
open System.Numerics
open System.Runtime.Intrinsics
open System.Runtime.CompilerServices

/// Which activations stay out of the int8 blocks (see <see cref="QuantizedActivations"/>): an
/// element leaves its block when its magnitude exceeds <c>Ratio</c> times the row's root mean
/// square and is at least <c>Dominance</c> times the largest element of its block that does not
/// exceed that threshold (only then does it coarsen the scale of the rest). Every such element of
/// a block leaves, however many there are. Ratio 0 turns it off. The CPU computes the threshold
/// with the same bits on every machine; the GPU applies the same rule to a threshold summed in its
/// own order (an element at the threshold itself may fall on the other side). A row holding NaN or
/// infinity gets no outlier handling.
[<Struct>]
type OutlierPolicy =
    { Ratio: float32
      Dominance: float32 }

    static member Off = { Ratio = 0.0f; Dominance = 0.0f }
    /// Chosen by measurement against the exact path (Qwen3 0.6B and 4B, Llama 3.2 1B and 3B,
    /// Qwen2.5 3B: lower logit error on every one).
    static member Default = { Ratio = 4.0f; Dominance = 4.0f }

/// Activation vector quantized to symmetric int8 blocks of 32 (scale = max|x| / 127), plus the
/// sums of quants of every 16-element group and of every block, plain and scaled. The sums let
/// the kernels apply their per-group offsets (Q4_K mins, Q6_K's -32 bias, the AVX-512 Q8_0 dots'
/// XOR bias) with one FMA or subtraction instead of touching the data again.
///
/// Outliers: a few huge activations (an attention sink) would set a scale that rounds the rest of
/// their block to zero. Under an <see cref="OutlierPolicy"/> they are taken out of their block
/// before it is quantized: they count as zero in the integer dot, the rest of the block keeps its
/// own scale, and the caller adds each outlier times its single weight in float (see
/// <c>CpuKernels.outlierCorrection</c>).
[<Sealed>]
type QuantizedActivations(capacity: int) =
    let quants = Array.zeroCreate<sbyte> capacity
    let scales = Array.zeroCreate<float32> (capacity / 32)
    let sums16 = Array.zeroCreate<int> (capacity / 16)
    let scaledSums32 = Array.zeroCreate<float32> (capacity / 32)
    let sums32 = Array.zeroCreate<int> (capacity / 32)
    let scaledSums16 = Array.zeroCreate<float32> (capacity / 16)
    // Outliers are rare: these grow on the rare path only (steady state allocates nothing).
    let mutable outlierIndices = Array.zeroCreate<int> 16
    let mutable outlierValues = Array.zeroCreate<float32> 16
    let rest = Array.zeroCreate<float32> 32
    let mutable outliers = 0
    let mutable length = 0

    member _.Quants = quants
    member _.Scales = scales
    member _.Sums16 = sums16
    /// sum(q) over each 32-element block (Q8_0 bias removal in integers).
    member _.Sums32 = sums32
    /// dx_b * sum(q) over each 32-element block (Q4_K min correction).
    member _.ScaledSums32 = scaledSums32
    /// dx * sum(q) over each 16-element group (Q6_K -32 offset correction).
    member _.ScaledSums16 = scaledSums16
    member _.Length = length
    /// Elements kept in float (see the type's summary), in element order.
    member _.OutlierCount = outliers
    member _.OutlierIndices = outlierIndices
    member _.OutlierValues = outlierValues

    member this.Quantize(x: ReadOnlySpan<float32>) = this.Quantize(x, OutlierPolicy.Off)

    /// Quantizes <paramref name="x"/>, keeping the outliers <paramref name="policy"/> selects in float.
    member _.Quantize(x: ReadOnlySpan<float32>, policy: OutlierPolicy) =
        if x.Length % 32 <> 0 || x.Length > capacity then
            invalidArg (nameof x) $"Cannot quantize %d{x.Length} activations (capacity %d{capacity}, block 32)"
        length <- x.Length
        outliers <- 0
        let threshold =
            if policy.Ratio > 0.0f && x.Length > 0 then
                // Sixteen fused multiply-add lanes (element i goes to lane i % 16; the length is a
                // multiple of 32), four independent chains of Vector128, combined lane-wise as
                // (a0 + a1) + (a2 + a3) and then (l0 + l1) + (l2 + l3): the same bits on every
                // machine, whether Vector128 is accelerated or not.
                let sum =
                    if Vector128.IsHardwareAccelerated then
                        let mutable a0 = Vector128<float32>.Zero
                        let mutable a1 = Vector128<float32>.Zero
                        let mutable a2 = Vector128<float32>.Zero
                        let mutable a3 = Vector128<float32>.Zero
                        let mutable i = 0
                        while i < x.Length do
                            let v0 = Vector128.Create<float32>(x.Slice(i, 4))
                            let v1 = Vector128.Create<float32>(x.Slice(i + 4, 4))
                            let v2 = Vector128.Create<float32>(x.Slice(i + 8, 4))
                            let v3 = Vector128.Create<float32>(x.Slice(i + 12, 4))
                            a0 <- Vector128.FusedMultiplyAdd(v0, v0, a0)
                            a1 <- Vector128.FusedMultiplyAdd(v1, v1, a1)
                            a2 <- Vector128.FusedMultiplyAdd(v2, v2, a2)
                            a3 <- Vector128.FusedMultiplyAdd(v3, v3, a3)
                            i <- i + 16
                        let l = (a0 + a1) + (a2 + a3)
                        (l.GetElement 0 + l.GetElement 1) + (l.GetElement 2 + l.GetElement 3)
                    else
                        let lanes = rest
                        Array.Clear(lanes, 0, 16)
                        let mutable i = 0
                        while i < x.Length do
                            for j in 0 .. 15 do
                                lanes.[j] <- MathF.FusedMultiplyAdd(x.[i + j], x.[i + j], lanes.[j])
                            i <- i + 16
                        let lane k = (lanes.[k] + lanes.[4 + k]) + (lanes.[8 + k] + lanes.[12 + k])
                        (lane 0 + lane 1) + (lane 2 + lane 3)
                policy.Ratio * MathF.Sqrt(sum / float32 x.Length)
            else Single.PositiveInfinity
        for b in 0 .. x.Length / 32 - 1 do
            let mutable block = x.Slice(b * 32, 32)
            // Magnitudes compare as their bit patterns with the sign cleared (an exact integer
            // maximum, NaN above infinity).
            let mutable bits = 0
            if Vector128.IsHardwareAccelerated then
                let magnitude = Vector128.Create 0x7FFFFFFF
                let mutable m = Vector128<int>.Zero
                for i in 0 .. 4 .. 31 do
                    m <- Vector128.Max(m, Vector128.Create<float32>(block.Slice(i, 4)).AsInt32() &&& magnitude)
                bits <- max (max (m.GetElement 0) (m.GetElement 1)) (max (m.GetElement 2) (m.GetElement 3))
            else
                for v in block do bits <- max bits (BitConverter.SingleToInt32Bits v &&& 0x7FFFFFFF)
            let mutable amax = BitConverter.Int32BitsToSingle bits
            if amax > threshold then
                // Rare path: the elements above the threshold that dominate the rest of the block
                // (its largest element at or below the threshold) leave it; the block is rescaled
                // on what remains.
                block.CopyTo(Span<float32>(rest))
                let mutable restMax = 0.0f
                for i in 0 .. 31 do
                    let v = MathF.Abs rest.[i]
                    if v <= threshold then restMax <- MathF.Max(restMax, v)
                let limit = policy.Dominance * restMax
                amax <- 0.0f
                for i in 0 .. 31 do
                    let v = rest.[i]
                    let magnitude = MathF.Abs v
                    if magnitude > threshold && magnitude >= limit then
                        if outliers = outlierIndices.Length then
                            Array.Resize(&outlierIndices, 2 * outliers)
                            Array.Resize(&outlierValues, 2 * outliers)
                        outlierIndices.[outliers] <- b * 32 + i
                        outlierValues.[outliers] <- v
                        outliers <- outliers + 1
                        rest.[i] <- 0.0f
                    else amax <- MathF.Max(amax, magnitude)
                block <- ReadOnlySpan<float32>(rest)
            let d = amax / 127.0f
            // A block too small for a finite inverse scale (max below about 127 * 2^-128)
            // quantizes to zero.
            let inv = 1.0f / d
            let id = if d > 0.0f && Single.IsFinite inv then inv else 0.0f
            scales.[b] <- d
            let struct (s0, s1) = QuantizedActivations.Round(block, id, Span<sbyte>(quants, b * 32, 32))
            sums16.[2 * b] <- s0
            sums16.[2 * b + 1] <- s1
            scaledSums16.[2 * b] <- d * float32 s0
            scaledSums16.[2 * b + 1] <- d * float32 s1
            scaledSums32.[b] <- d * float32 (s0 + s1)
            sums32.[b] <- s0 + s1

    /// Elements [i, i + 4) of block times scale, rounded half away from zero: the fraction left by
    /// truncation is exact, so a magnitude of at least 0.5 steps one away from zero, as
    /// MathF.Round(v, MidpointRounding.AwayFromZero) does (NaN gives 0, as the scalar conversion).
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    static member private Round4(block: ReadOnlySpan<float32>, i: int, scale: Vector128<float32>) =
        let v = Vector128.Create<float32>(block.Slice(i, 4)) * scale
        let t = Vector128.Truncate v
        let f = v - t
        let away = Vector128.GreaterThanOrEqual(Vector128.Abs f, Vector128.Create 0.5f)
        Vector128.ConvertToInt32(t + Vector128.ConditionalSelect(away, Vector128.CopySign(Vector128<float32>.One, f), Vector128<float32>.Zero))

    /// Elements [o, o + 16) of block rounded (Round4) into dest[o .. o + 15]; returns their sum.
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    static member private Round16(block: ReadOnlySpan<float32>, o: int, scale: Vector128<float32>, dest: Span<sbyte>) =
        let q0 = QuantizedActivations.Round4(block, o, scale)
        let q1 = QuantizedActivations.Round4(block, o + 4, scale)
        let q2 = QuantizedActivations.Round4(block, o + 8, scale)
        let q3 = QuantizedActivations.Round4(block, o + 12, scale)
        // Truncating narrows: every value is within [-127, 127].
        Vector128.Narrow(Vector128.Narrow(q0, q1), Vector128.Narrow(q2, q3)).CopyTo(dest.Slice(o, 16))
        Vector128.Sum((q0 + q1) + (q2 + q3))

    /// The 32 elements of block times inv rounded half away from zero into dest (within
    /// [-127, 127] when inv is 127 / max|block|), and the sums of the first and the second 16: the
    /// same integers with or without vector hardware.
    static member private Round(block: ReadOnlySpan<float32>, inv: float32, dest: Span<sbyte>) : struct (int * int) =
        if Vector128.IsHardwareAccelerated then
            let scale = Vector128.Create inv
            let s0 = QuantizedActivations.Round16(block, 0, scale, dest)
            struct (s0, QuantizedActivations.Round16(block, 16, scale, dest))
        else
            let mutable s0 = 0
            let mutable s1 = 0
            for i in 0 .. 31 do
                let q = int (MathF.Round(block.[i] * inv, MidpointRounding.AwayFromZero))
                dest.[i] <- sbyte q
                if i < 16 then s0 <- s0 + q else s1 <- s1 + q
            struct (s0, s1)

/// Argument validation shared by every integer kernel: the vector loads are unchecked, so the row
/// and the activations must be proven long enough once per call.
module KernelGuards =
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let check (row: ReadOnlySpan<byte>) (blocks: int) (blockBytes: int) (blockElements: int) (xq: QuantizedActivations) =
        // In 64 bits: a block count whose byte or element count wraps in 32 bits is refused too.
        if blocks < 0 || int64 row.Length < int64 blocks * int64 blockBytes || int64 xq.Length < int64 blocks * int64 blockElements then
            raise (ArgumentException $"Kernel arguments too short: %d{blocks} blocks need %d{int64 blocks * int64 blockBytes} weight bytes (got %d{row.Length}) and %d{int64 blocks * int64 blockElements} activations (got %d{xq.Length})")

    /// Activation rows per multi-row dot (the kernels keep one accumulator set per row).
    [<Literal>]
    let RowsPerDot = 4

    /// Validates a multi-row dot over rows xq[first .. first + count - 1] (count in 1 .. RowsPerDot)
    /// and returns them; unused slots repeat the first row and are never read by the kernels.
    let rows (row: ReadOnlySpan<byte>) (blocks: int) (blockBytes: int) (blockElements: int) (xq: QuantizedActivations[]) (first: int) (count: int) (results: Span<float32>) =
        if count < 1 || count > RowsPerDot then raise (ArgumentOutOfRangeException(nameof count, count, $"A multi-row dot takes 1 to %d{RowsPerDot} rows"))
        if first < 0 || first > xq.Length - count then raise (ArgumentOutOfRangeException(nameof first, first, "Rows outside the activation array"))
        if results.Length < count then raise (ArgumentException "Fewer result slots than rows")
        for k in 0 .. count - 1 do
            check row blocks blockBytes blockElements xq.[first + k]
        let x0 = xq.[first]
        struct (x0,
                (if count > 1 then xq.[first + 1] else x0),
                (if count > 2 then xq.[first + 2] else x0),
                (if count > 3 then xq.[first + 3] else x0))

    /// Validates the spans of IWeightKernels.SumGroups16 and returns the group count.
    let groups (q: ReadOnlySpan<sbyte>) (x: ReadOnlySpan<sbyte>) (sums: Span<int>) =
        if q.Length % 16 <> 0 || x.Length < q.Length || sums.Length < q.Length / 16 then
            raise (ArgumentException $"Group sums need whole groups of 16 (got %d{q.Length} values), as many activations (got %d{x.Length}) and %d{q.Length / 16} sums (got %d{sums.Length})")
        q.Length / 16

    /// Weight rows of a Q8_0 panel (the lanes of the widest family's accumulators).
    [<Literal>]
    let PanelRows = 16

    /// Validates a Q8_0 panel (IWeightKernels.DotQ8_0Panel): 1 to PanelRows weight rows of
    /// <paramref name="blocks"/> blocks <paramref name="rowBytes"/> apart, activation rows
    /// xq[first .. first + count - 1] long enough, and room for count * PanelRows results.
    let panel (weights: ReadOnlySpan<byte>) (rowBytes: int) (wRows: int) (blocks: int) (xq: QuantizedActivations[]) (first: int) (count: int) (results: Span<float32>) =
        if wRows < 1 || wRows > PanelRows then raise (ArgumentOutOfRangeException(nameof wRows, wRows, $"A panel takes 1 to %d{PanelRows} weight rows"))
        if blocks < 0 || int64 rowBytes < int64 blocks * 34L then raise (ArgumentException $"Rows of %d{rowBytes} bytes cannot hold %d{blocks} Q8_0 blocks")
        if int64 weights.Length < int64 (wRows - 1) * int64 rowBytes + int64 blocks * 34L then
            raise (ArgumentException $"Weights of %d{weights.Length} bytes are shorter than %d{wRows} rows of %d{blocks} blocks")
        if count < 0 || first < 0 || first > xq.Length - count then raise (ArgumentOutOfRangeException(nameof first, first, "Rows outside the activation array"))
        if int64 results.Length < int64 count * int64 PanelRows then raise (ArgumentException "Fewer result slots than the panel's outputs")
        for k in 0 .. count - 1 do
            if int64 xq.[first + k].Length < int64 blocks * 32L then
                raise (ArgumentException $"Activation row %d{first + k} holds %d{xq.[first + k].Length} values, %d{int64 blocks * 32L} needed")

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let store (results: Span<float32>) (count: int) (r0: float32) (r1: float32) (r2: float32) (r3: float32) =
        results.[0] <- r0
        if count > 1 then results.[1] <- r1
        if count > 2 then results.[2] <- r2
        if count > 3 then results.[3] <- r3
