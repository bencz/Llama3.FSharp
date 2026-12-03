namespace Llama3.Backend.Cuda

open System
open Llama3.Core
open Llama3.Simd

/// Device storage formats. Q8_0, Q4_K and Q6_K rows keep their quants in 16-byte units
/// (QuantLayouts: the quants load as 16-byte vectors; Q4_K's super-blocks keep their bytes, the
/// quants moved first); F32, F16 and BF16 are stored as-is. The group formats (GroupFormat) keep
/// their bytes in a unit padded to whole words, so every u32 field is aligned: those that open with
/// their f16 scale (IQ4_NL, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S) move it after the rest;
/// Q5_K unpacks its 6-bit scales and mins to bytes
/// ([d][dmin][scales:8][mins:8][qh:32][qs:128], 180 B); Q2_K, Q3_K, IQ4_XS, IQ1_M, Q4_1 and
/// Q5_1 stay as they are (Q3_K padded to 112 B; Q4_1's d and m are word 0, Q5_1's qh word 1).
/// GroupKernels reads these layouts.
module GpuLayout =

    /// Bytes of a group format's unit on the device.
    let groupUnitBytes (f: GroupFormat) =
        match f with
        | GroupFormat.Q5_K -> 180
        | _ -> (GroupFormats.unitBytes f + 3) &&& ~~~3

    /// Whether a group format's leading f16 scale moves after the rest of the unit.
    let private rotated (f: GroupFormat) =
        match f with
        | GroupFormat.IQ4_NL | GroupFormat.IQ2_XXS | GroupFormat.IQ2_XS | GroupFormat.IQ2_S
        | GroupFormat.IQ3_XXS | GroupFormat.IQ3_S | GroupFormat.IQ1_S -> true
        | _ -> false

    /// Bytes of one row of <paramref name="cols"/> values of <paramref name="dtype"/> on the device.
    let rowBytesOf (dtype: GgmlType) (cols: int) (hostRowBytes: int64) : int64 =
        match dtype with
        | GgmlType.Q8_0 -> 4L * int64 (QuantLayouts.q8RowWords (cols / 32))
        | GgmlType.Q4_K -> 4L * int64 (QuantLayouts.q4RowWords (cols / 256))
        | GgmlType.Q6_K -> 4L * int64 (QuantLayouts.q6RowWords (cols / 256))
        | _ ->
            match GgmlTypes.groupFormat dtype with
            | ValueSome f -> int64 cols / int64 (GgmlTypes.blockSize dtype) * int64 (groupUnitBytes f)
            | ValueNone -> hostRowBytes

    /// Bytes of one row on the device (rows are whole blocks, so padding is per row too).
    let deviceRowBytes (t: HostTensor) : int64 = rowBytesOf t.Type t.Columns (int64 t.RowBytes)

    /// Bytes a tensor occupies on the device.
    let deviceBytes (t: HostTensor) : int64 = deviceRowBytes t * int64 t.Rows

    /// Converts one host row of a Q8_0, Q4_K or Q6_K tensor (cols values) into its device row
    /// (QuantLayouts), padding included.
    let private convertRow (dtype: GgmlType) (cols: int) (src: ReadOnlySpan<byte>) (d: Span<byte>) =
        d.Clear()
        match dtype with
        | GgmlType.Q8_0 ->
            let blocks = cols / 32
            let quants = 4 * QuantLayouts.q8ScaleWords blocks
            for b in 0 .. blocks - 1 do
                let s = src.Slice(b * 34, 34)
                s.Slice(0, 2).CopyTo(d.Slice(2 * b))
                s.Slice(2, 32).CopyTo(d.Slice(quants + 32 * b))
        | GgmlType.Q4_K ->
            // [d|dmin][12 packed scale bytes][128 quants] -> [128 quants][d|dmin][12 bytes].
            for b in 0 .. cols / 256 - 1 do
                let s = src.Slice(b * 144, 144)
                s.Slice(16, 128).CopyTo(d.Slice(144 * b))
                s.Slice(0, 16).CopyTo(d.Slice(144 * b + 128))
        | GgmlType.Q6_K ->
            let superBlocks = cols / 256
            for b in 0 .. superBlocks - 1 do
                let s = src.Slice(b * 210, 210)
                s.Slice(0, 128).CopyTo(d.Slice(128 * b))
                s.Slice(128, 64).CopyTo(d.Slice(128 * superBlocks + 64 * b))
                s.Slice(192, 16).CopyTo(d.Slice(192 * superBlocks + 16 * b))
                s.Slice(208, 2).CopyTo(d.Slice(208 * superBlocks + 2 * b))
        | other -> invalidArg (nameof dtype) $"%A{other} has no row layout of its own"

    /// Converts host rows (a whole number of them, cols values each) into the device layout.
    let private convert (dtype: GgmlType) (cols: int) (src: ReadOnlySpan<byte>) (destination: Span<byte>) =
        match dtype with
        | GgmlType.Q8_0 | GgmlType.Q4_K | GgmlType.Q6_K ->
            let hostRow = int (GgmlTypes.rowBytes dtype (int64 cols))
            let deviceRow = int (rowBytesOf dtype cols (int64 hostRow))
            for r in 0 .. src.Length / hostRow - 1 do
                convertRow dtype cols (src.Slice(r * hostRow, hostRow)) (destination.Slice(r * deviceRow, deviceRow))
        | _ ->
            match GgmlTypes.groupFormat dtype with
            | ValueSome f ->
                let bytes = GroupFormats.unitBytes f
                let device = groupUnitBytes f
                for u in 0 .. src.Length / bytes - 1 do
                    let s = src.Slice(u * bytes, bytes)
                    let d = destination.Slice(u * device, device)
                    d.Clear()
                    if f = GroupFormat.Q5_K then
                        s.Slice(0, 4).CopyTo d
                        let packed = s.Slice(4, 12)
                        for j in 0 .. 7 do
                            let struct (sc, m) = Dequantize.scaleMinK4 j packed
                            d.[4 + j] <- byte sc
                            d.[12 + j] <- byte m
                        s.Slice(16, 160).CopyTo(d.Slice 20)
                    elif rotated f then
                        s.Slice(2).CopyTo d
                        s.Slice(0, 2).CopyTo(d.Slice(bytes - 2))
                    else s.CopyTo d
            | ValueNone -> src.CopyTo destination

    /// The tables of the IQ formats as GroupKernels reads them: the 16 IQ4 values (4 words), then
    /// the IQ2_XXS, IQ2_XS and IQ2_S points (two words each), the IQ3_XXS and IQ3_S points (one
    /// word) and the IQ1 points (two words), at the GroupKernels.Grid* offsets.
    let gridWords () : uint32[] =
        let words = Array.zeroCreate<uint32> GroupKernels.GridWords
        for i in 0 .. 15 do
            words.[GroupKernels.GridKValues + i / 4] <- words.[GroupKernels.GridKValues + i / 4] ||| (uint32 (byte IqGridData.Iq4nl.[i]) <<< (8 * (i % 4)))
        let wide (at: int) (entries: uint64[]) =
            for e in 0 .. entries.Length - 1 do
                words.[at + 2 * e] <- uint32 entries.[e]
                words.[at + 2 * e + 1] <- uint32 (entries.[e] >>> 32)
        let narrow (at: int) (entries: uint32[]) = Array.blit entries 0 words at entries.Length
        wide GroupKernels.GridIq2xxs IqGridData.Iq2xxs
        wide GroupKernels.GridIq2xs IqGridData.Iq2xs
        wide GroupKernels.GridIq2s IqGridData.Iq2s
        narrow GroupKernels.GridIq3xxs IqGridData.Iq3xxs
        narrow GroupKernels.GridIq3s IqGridData.Iq3s
        wide GroupKernels.GridIq1s IqGridData.Iq1s
        words

    /// Bytes of the tables a backend uploads for <paramref name="model"/>'s formats: the IQ grids
    /// (gridWords) when any of its tensors is in a group format, else none.
    let tableBytes (model: HostModel) : int64 =
        let tensors =
            seq {
                yield model.Output
                for l in model.Layers do
                    yield! l.Attention.Tensors
                    yield! l.Ffn.Tensors
                // Inkling 2 keeps its layers apart (Layers is then empty).
                match model.Inkling with
                | Some inkling ->
                    yield inkling.TokenNorm
                    yield inkling.OutputQuery
                    for l in inkling.Layers do yield! l.Tensors
                | None -> () }
        if tensors |> Seq.exists (fun t -> (GgmlTypes.groupFormat t.Type).IsSome) then 4L * int64 GroupKernels.GridWords else 0L

    /// Writes rows [firstRow, firstRow + rowCount) of <paramref name="t"/> in device layout. The
    /// source may be a memory-mapped file: pages are faulted in as the rows are read.
    let writeRows (t: HostTensor) (firstRow: int) (rowCount: int) (destination: Span<byte>) =
        let needed = deviceRowBytes t * int64 rowCount
        if int64 destination.Length < needed then
            invalidArg (nameof destination) $"Destination of %d{destination.Length} bytes cannot hold %d{needed}"
        convert t.Type t.Columns (t.RowsSpan(firstRow, rowCount)) destination

    /// Whole tensor in device layout (the destination must be below 2 GiB, e.g. a packed layer).
    let write (t: HostTensor) (destination: Span<byte>) = writeRows t 0 t.Rows destination
