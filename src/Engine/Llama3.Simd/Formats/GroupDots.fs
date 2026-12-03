namespace Llama3.Simd

open System
open System.Runtime.CompilerServices

/// The dots of the group formats (<see cref="GroupFormat"/>) with quantized activations, on any
/// family. The weights are unpacked by GroupFormats.unpack, 256 elements at a time (eight blocks
/// of the 32-element formats), the family sums each group's int8 products exactly (IWeightKernels.SumGroups16), and
/// the terms are added in one order every family shares: for each group G of the row in order,
/// acc = fma(scale_G * dx_b, float(sum_G), acc), then, for the formats with offsets,
/// acc = fma(offset_G, ScaledSums16_G, acc), b = G / 2 being G's activation block. So every
/// family gives the same bits, and a multi-row dot gives each row the bits of its single-row dot.
/// Outliers count as zero, in the sums and the offsets alike (CpuKernels adds them in float).
module GroupDots =

    /// Per-thread unpacking buffers: the values, scales and offsets of 256 elements and their sums.
    [<AbstractClass; Sealed>]
    type private Scratch private () =
        [<ThreadStatic; DefaultValue>]
        static val mutable private values: sbyte[]
        [<ThreadStatic; DefaultValue>]
        static val mutable private scales: float32[]
        [<ThreadStatic; DefaultValue>]
        static val mutable private offsets: float32[]
        [<ThreadStatic; DefaultValue>]
        static val mutable private sums: int[]

        static member Get() =
            if isNull Scratch.values then
                Scratch.values <- Array.zeroCreate 256
                Scratch.scales <- Array.zeroCreate GroupFormats.MaxGroups
                Scratch.offsets <- Array.zeroCreate GroupFormats.MaxGroups
                Scratch.sums <- Array.zeroCreate GroupFormats.MaxGroups
            struct (Scratch.values, Scratch.scales, Scratch.offsets, Scratch.sums)

    /// Unpacks units [u, u + n) of the row (n * unitElements <= 256) into the buffers.
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let private unpackUnits (f: GroupFormat) (row: ReadOnlySpan<byte>) (u: int) (n: int) (values: sbyte[]) (scales: float32[]) (offsets: float32[]) =
        let bytes = GroupFormats.unitBytes f
        let elements = GroupFormats.unitElements f
        let groups = elements / GroupFormats.GroupSize
        for k in 0 .. n - 1 do
            GroupFormats.unpack f (row.Slice((u + k) * bytes, bytes)) (Span(values, k * elements, elements)) (Span(scales, k * groups, groups)) (Span(offsets, k * groups, groups))

    /// The terms of <paramref name="groups"/> groups from the row's group <paramref name="first"/>,
    /// added to <paramref name="acc"/> in order.
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let private addTerms (withOffsets: bool) (x: QuantizedActivations) (scales: float32[]) (offsets: float32[]) (sums: int[]) (first: int) (groups: int) (acc: float32) =
        let dx = x.Scales
        let scaled = x.ScaledSums16
        let mutable a = acc
        for g in 0 .. groups - 1 do
            a <- MathF.FusedMultiplyAdd(scales.[g] * dx.[(first + g) >>> 1], float32 sums.[g], a)
            if withOffsets then a <- MathF.FusedMultiplyAdd(offsets.[g], scaled.[first + g], a)
        a

    /// The dot of one weight row of <paramref name="units"/> units of <paramref name="f"/> with one
    /// activation row.
    let dot (k: IWeightKernels) (f: GroupFormat) (row: ReadOnlySpan<byte>) (units: int) (xq: QuantizedActivations) : float32 =
        let elements = GroupFormats.unitElements f
        KernelGuards.check row units (GroupFormats.unitBytes f) elements xq
        let struct (values, scales, offsets, sums) = Scratch.Get()
        let withOffsets = GroupFormats.hasOffsets f
        let chunk = 256 / elements
        let mutable acc = 0.0f
        let mutable u = 0
        while u < units do
            let n = min chunk (units - u)
            unpackUnits f row u n values scales offsets
            let e0 = u * elements
            let length = n * elements
            k.SumGroups16(ReadOnlySpan(values, 0, length), ReadOnlySpan(xq.Quants, e0, length), Span sums)
            acc <- addTerms withOffsets xq scales offsets sums (e0 / GroupFormats.GroupSize) (length / GroupFormats.GroupSize) acc
            u <- u + n
        acc

    /// The dots of one weight row with activation rows xq[first .. first + count - 1] (count in
    /// 1 .. RowsPerDot), into results[0 .. count - 1]: the weights are unpacked once, and each
    /// result is its row's single-row dot, bit for bit.
    let dotRows (k: IWeightKernels) (f: GroupFormat) (row: ReadOnlySpan<byte>) (units: int) (xq: QuantizedActivations[]) (first: int) (count: int) (results: Span<float32>) =
        let elements = GroupFormats.unitElements f
        KernelGuards.rows row units (GroupFormats.unitBytes f) elements xq first count results |> ignore
        let struct (values, scales, offsets, sums) = Scratch.Get()
        let withOffsets = GroupFormats.hasOffsets f
        let chunk = 256 / elements
        results.Slice(0, count).Clear()
        let mutable u = 0
        while u < units do
            let n = min chunk (units - u)
            unpackUnits f row u n values scales offsets
            let e0 = u * elements
            let length = n * elements
            for i in 0 .. count - 1 do
                let x = xq.[first + i]
                k.SumGroups16(ReadOnlySpan(values, 0, length), ReadOnlySpan(x.Quants, e0, length), Span sums)
                results.[i] <- addTerms withOffsets x scales offsets sums (e0 / GroupFormats.GroupSize) (length / GroupFormats.GroupSize) results.[i]
            u <- u + n
