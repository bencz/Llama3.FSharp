namespace Llama3.Backend.Cpu

open System
open System.Numerics
open System.Runtime.Intrinsics
open System.Runtime.CompilerServices

/// Which activations stay out of the int8 blocks (see <see cref="QuantizedActivations"/>): an
/// element leaves its block when its magnitude exceeds <c>Ratio</c> times the row's root mean
/// square and is at least <c>Dominance</c> times the largest element of its block that does not
/// exceed that threshold (only then does it coarsen the scale of the rest). Every such element of
/// a block leaves, however many there are. Ratio 0 turns it off. The threshold is computed with
/// the same bits on every machine; a row holding NaN or infinity gets no outlier handling.
[<Struct>]
type OutlierPolicy =
    { Ratio: float32
      Dominance: float32 }

    static member Off = { Ratio = 0.0f; Dominance = 0.0f }
    /// Chosen by measurement against the exact path (Qwen3 0.6B and 4B, Llama 3.2 1B and 3B,
    /// Qwen2.5 3B: lower logit error on every one).
    static member Default = { Ratio = 4.0f; Dominance = 4.0f }

/// Activation vector quantized to symmetric int8 blocks of 32 (scale = max|x| / 127), plus the
/// sum of quants of every 16-element group. The sums let K-quant kernels apply their per-group
/// offsets (Q4_K mins, Q6_K's -32 bias) with one scalar FMA instead of touching the data again.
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
    /// dx_b * sum(q) over each 32-element block (Q4_K min correction, Q8_0 bias removal).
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
        let width = Vector<float32>.Count
        let threshold =
            if policy.Ratio > 0.0f && x.Length > 0 then
                // Four fused multiply-add lanes (element i goes to lane i % 4; the length is a
                // multiple of 32) combined as (l0 + l1) + (l2 + l3): the same bits on every machine,
                // whether Vector128 is accelerated or not.
                let mutable l0 = 0.0f
                let mutable l1 = 0.0f
                let mutable l2 = 0.0f
                let mutable l3 = 0.0f
                if Vector128.IsHardwareAccelerated then
                    let mutable acc = Vector128<float32>.Zero
                    let mutable i = 0
                    while i < x.Length do
                        let v = Vector128.Create<float32>(x.Slice(i, 4))
                        acc <- Vector128.FusedMultiplyAdd(v, v, acc)
                        i <- i + 4
                    l0 <- acc.GetElement 0
                    l1 <- acc.GetElement 1
                    l2 <- acc.GetElement 2
                    l3 <- acc.GetElement 3
                else
                    let mutable i = 0
                    while i < x.Length do
                        l0 <- MathF.FusedMultiplyAdd(x.[i], x.[i], l0)
                        l1 <- MathF.FusedMultiplyAdd(x.[i + 1], x.[i + 1], l1)
                        l2 <- MathF.FusedMultiplyAdd(x.[i + 2], x.[i + 2], l2)
                        l3 <- MathF.FusedMultiplyAdd(x.[i + 3], x.[i + 3], l3)
                        i <- i + 4
                policy.Ratio * MathF.Sqrt(((l0 + l1) + (l2 + l3)) / float32 x.Length)
            else Single.PositiveInfinity
        for b in 0 .. x.Length / 32 - 1 do
            let mutable block = x.Slice(b * 32, 32)
            let mutable amax = 0.0f
            if Vector.IsHardwareAccelerated && 32 % width = 0 then
                let mutable m = Vector<float32>.Zero
                for i in 0 .. width .. 31 do
                    m <- Vector.Max(m, Vector.Abs(Vector<float32>(block.Slice(i, width))))
                for k in 0 .. width - 1 do amax <- MathF.Max(amax, m.[k])
            else
                for v in block do amax <- MathF.Max(amax, MathF.Abs v)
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
            let id = if d > 0.0f then 1.0f / d else 0.0f
            scales.[b] <- d
            let mutable s0 = 0
            let mutable s1 = 0
            for i in 0 .. 31 do
                let q = int (MathF.Round(block.[i] * id, MidpointRounding.AwayFromZero))
                quants.[b * 32 + i] <- sbyte q
                if i < 16 then s0 <- s0 + q else s1 <- s1 + q
            sums16.[2 * b] <- s0
            sums16.[2 * b + 1] <- s1
            scaledSums16.[2 * b] <- d * float32 s0
            scaledSums16.[2 * b + 1] <- d * float32 s1
            scaledSums32.[b] <- d * float32 (s0 + s1)

/// Argument validation shared by every integer kernel: the vector loads are unchecked, so the row
/// and the activations must be proven long enough once per call.
module KernelGuards =
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let check (row: ReadOnlySpan<byte>) (blocks: int) (blockBytes: int) (blockElements: int) (xq: QuantizedActivations) =
        if blocks < 0 || row.Length < blocks * blockBytes || xq.Length < blocks * blockElements then
            raise (ArgumentException $"Kernel arguments too short: %d{blocks} blocks need %d{blocks * blockBytes} weight bytes (got %d{row.Length}) and %d{blocks * blockElements} activations (got %d{xq.Length})")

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

    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let store (results: Span<float32>) (count: int) (r0: float32) (r1: float32) (r2: float32) (r3: float32) =
        results.[0] <- r0
        if count > 1 then results.[1] <- r1
        if count > 2 then results.[2] <- r2
        if count > 3 then results.[3] <- r3
