/// The group formats (Llama3.Simd.GroupFormat): their tables, the engine's unpacking against the
/// reference decoders, both against llama.cpp's gguf-py, the group sums of every family and the
/// dots' definition.
module Llama3.Tests.GroupFormatTests

open System
open System.IO
open System.Security.Cryptography
open System.Text.Json
open System.Text.RegularExpressions
open Xunit
open Llama3.Core
open Llama3.Simd
open Llama3.Backend.Cpu
open Llama3.Tests.TestSupport

let private formats = Enum.GetValues<GroupFormat>() |> List.ofArray

/// The ggml type of each group format.
let private ggmlType (f: GroupFormat) =
    Enum.GetValues<GgmlType>() |> Array.find (fun t -> GgmlTypes.groupFormat t = ValueSome f)

/// Random units of <paramref name="f"/>, sane scales, rest random.
let private randomUnits (rng: Random) (f: GroupFormat) (count: int) =
    let unit = GroupFormats.unitBytes f
    let bytes = Array.zeroCreate<byte> (count * unit)
    rng.NextBytes bytes
    for u in 0 .. count - 1 do saneGroupUnit rng f bytes (u * unit)
    bytes

/// Each unit's values as the engine unpacks them: s * q, plus o for the formats with offsets.
let private unpacked (f: GroupFormat) (bytes: byte[]) =
    let elements = GroupFormats.unitElements f
    let unit = GroupFormats.unitBytes f
    let units = bytes.Length / unit
    let values = Array.zeroCreate<float32> (units * elements)
    let q = Array.zeroCreate<sbyte> elements
    let scale = Array.zeroCreate<float32> (elements / 16)
    let offset = Array.zeroCreate<float32> (elements / 16)
    for u in 0 .. units - 1 do
        GroupFormats.unpack f (ReadOnlySpan(bytes, u * unit, unit)) (Span q) (Span scale) (Span offset)
        for e in 0 .. elements - 1 do
            let s = scale.[e / 16] * float32 q.[e]
            values.[u * elements + e] <- if GroupFormats.hasOffsets f then s + offset.[e / 16] else s
    values

[<Fact>]
let ``every group format is one ggml type of the same geometry`` () =
    for f in formats do
        let t = ggmlType f
        Assert.Equal(GroupFormats.unitElements f, GgmlTypes.blockSize t)
        Assert.Equal(GroupFormats.unitBytes f, GgmlTypes.typeSize t)
        Assert.True(GgmlTypes.isDecodable t && GgmlTypes.isNativeComputeType t && CpuKernels.usesQuantizedActivations t, $"%A{t}")

/// The llama.cpp checkout beside the repository: $LLAMA3_LLAMACPP_DIR, else a sibling directory
/// named llama.cpp-v* (an official release).
let private llamaCpp () =
    match Environment.GetEnvironmentVariable "LLAMA3_LLAMACPP_DIR" with
    | null | "" ->
        let parent = Path.GetDirectoryName repoRoot
        Directory.GetDirectories(parent, "llama.cpp-v*") |> Array.sort |> Array.tryLast
    | dir -> Some dir

[<Fact>]
let ``the IQ tables are ggml-common.h's`` () =
    match llamaCpp () |> Option.map (fun d -> Path.Combine(d, "ggml", "src", "ggml-common.h")) |> Option.filter File.Exists with
    | None -> skipUnavailable "No llama.cpp checkout beside the repository (set LLAMA3_LLAMACPP_DIR)"
    | Some header ->
        let text = File.ReadAllText header
        let table (name: string) =
            let m = Regex.Match(text, @"GGML_TABLE_BEGIN\(\s*\w+\s*,\s*" + name + @"\s*,\s*\w+\s*\)(.*?)GGML_TABLE_END\(\)", RegexOptions.Singleline)
            Assert.True(m.Success, name)
            [| for v in Regex.Matches(m.Groups.[1].Value, @"-?0x[0-9a-fA-F]+|-?\d+") ->
                 if v.Value.Contains "0x" then Convert.ToUInt64(v.Value.Replace("0x", ""), 16) |> int64 else int64 v.Value |]
        let check (name: string) (ours: int64[]) = Assert.Equal<int64[]>(table name, ours)
        check "iq2xxs_grid" (IqGridData.Iq2xxs |> Array.map int64)
        check "iq2xs_grid" (IqGridData.Iq2xs |> Array.map int64)
        check "iq2s_grid" (IqGridData.Iq2s |> Array.map int64)
        check "iq3xxs_grid" (IqGridData.Iq3xxs |> Array.map int64)
        check "iq3s_grid" (IqGridData.Iq3s |> Array.map int64)
        check "iq1s_grid" (IqGridData.Iq1s |> Array.map int64)
        check "kvalues_iq4nl" (IqGridData.Iq4nl |> Array.map int64)
        check "ksigns_iq2xs" (Array.init 128 (GroupFormats.signsOf >> int64))
        check "kmask_iq2xs" (Array.init 8 (fun j -> 1L <<< j))

/// The engine's unpacking gives the reference decoders' bits for random units and for units of
/// all zero and all one bits, and every element decodes alone to its value in the row. All one
/// bits make the f16 scales NaN: a NaN must stay NaN, its sign and payload are the machine's (ARM
/// and x86 propagate NaN operands differently), so NaNs compare as one value.
[<Fact>]
let ``unpacking equals the reference decoders bit for bit, unit and element`` () =
    let rng = Random 41
    for f in formats do
        let t = ggmlType f
        let unit = GroupFormats.unitBytes f
        let elements = GroupFormats.unitElements f
        let units = 64
        let bytes = Array.concat [ randomUnits rng f units; Array.zeroCreate unit; Array.create unit 0xFFuy ]
        let all = units + 2
        let reference = Array.zeroCreate<float32> (all * elements)
        Dequantize.decode t (ReadOnlySpan bytes) (Span reference)
        let canonical = Array.map (fun v -> if Single.IsNaN v then Single.NaN else v)
        let expected = canonical reference
        assertSameBits $"%A{f} unpacked" expected (canonical (unpacked f bytes))
        let decoded = Array.init (all * elements) (fun i -> Dequantize.element t (ReadOnlySpan bytes) i)
        assertSameBits $"%A{f} element by element" expected (canonical decoded)
        Assert.True(Array.exists Single.IsNaN expected, $"%A{f}: the all-ones unit gives no NaN")

/// Our decoders against llama.cpp's gguf-py (tools/reference/group_formats_reference.py): the first
/// and last rows of one real tensor per format, by SHA-256 of their float32 values.
[<Fact>]
let ``real tensors decode to gguf-py's values`` () =
    let data = JsonDocument.Parse(File.ReadAllText(Path.Combine(repoRoot, "tests", "CpuTests", "data", "group_formats.json")))
    let entries = data.RootElement.GetProperty("entries").EnumerateArray() |> List.ofSeq
    // Every group format, and Q5_0 (converted to Q8_0 at load).
    Assert.Equal<string list>(
        (formats |> List.map string) @ [ "Q5_0" ] |> List.sort,
        entries |> List.map (fun e -> e.GetProperty("format").GetString()) |> List.sort)
    for e in entries do
        let file = e.GetProperty("file").GetString()
        match tryModel [ file ] with
        | None -> skipUnavailable $"%s{file} not found (set LLAMA3_MODELS_DIR)"
        | Some path ->
            let gguf = GgufFile.Open path
            let name = e.GetProperty("tensor").GetString()
            let info = (gguf.TryFindTensor name).Value
            use handle = File.OpenHandle path
            let t = gguf.ReadTensor(handle, info)
            Assert.Equal(e.GetProperty("format").GetString(), string t.Type)
            let rows = e.GetProperty("rows").EnumerateArray() |> Seq.map (fun r -> r.GetInt32()) |> Array.ofSeq
            let values = rows |> Array.collect (fun r -> let v = Array.zeroCreate<float32> t.Columns in Dequantize.row t r (Span v); v)
            let bytes = Runtime.InteropServices.MemoryMarshal.AsBytes(ReadOnlySpan values).ToArray()
            let sum = values |> Array.sumBy float
            let theirs = e.GetProperty("sum").GetDouble()
            Assert.True(
                (Convert.ToHexStringLower(SHA256.HashData bytes) = e.GetProperty("sha256").GetString()),
                $"%s{name} (%A{t.Type}): our rows sum to %.9g{sum}, gguf-py's to %.9g{theirs}")

/// Q5_0 becomes Q8_0 at load without changing a value: every block of a real tensor and random
/// blocks (every fifth-bit pattern) decode to the same floats as their Q5_0 decoding.
[<Fact>]
let ``Q5_0 converts to Q8_0 exactly`` () =
    let rng = Random 41
    let blocks = 64
    let bytes = Array.zeroCreate<byte> (blocks * 22)
    rng.NextBytes bytes
    for b in 0 .. blocks - 1 do writeHalf bytes (b * 22) (float32 (0.001 + 0.01 * rng.NextDouble()))
    // The first block with every fifth bit set, the second with none.
    for i in 2 .. 5 do
        bytes.[i] <- 0xFFuy
        bytes.[22 + i] <- 0uy
    let random = HostTensor("q5_0", GgmlType.Q5_0, [| 32L * int64 blocks; 1L |], bytes)
    let tensors =
        [ yield random
          match tryModel [ "matrix2/Qwen3-0.6B-Q5_0.gguf" ] with
          | Some path ->
              let gguf = GgufFile.Open path
              let info = gguf.Tensors |> Array.find (fun t -> t.Type = GgmlType.Q5_0)
              use handle = File.OpenHandle path
              yield gguf.ReadTensor(handle, info)
          | None -> () ]
    for t in tensors do
        let converted = TensorConversion.toComputeFormat t
        Assert.Equal(GgmlType.Q8_0, converted.Type)
        Assert.True((Dequantize.toSingles t = Dequantize.toSingles converted), t.Name)

let private quantized (rng: Random) (n: int) =
    let q = QuantizedActivations(n)
    q.Quantize(ReadOnlySpan(randomVector rng n), OutlierPolicy.Default)
    q

/// Every family's group sums equal the scalar sums, extremes and tails included, and the spans are
/// validated.
[<Fact>]
let ``group sums are exact on every ISA`` () =
    let rng = Random 5
    for k in SimdKernels.availableWeights () do
        // Tails of one to three groups below and past the AVX2 step (4 groups) and the AVX-512
        // step (16 groups).
        for n in [ 16; 32; 48; 64; 80; 96; 112; 256; 272; 288; 304; 512; 528 ] do
            for pattern in 0 .. 3 do
                let pick () =
                    match pattern with
                    | 0 -> sbyte (rng.Next(-127, 128))
                    | 1 -> 127y
                    | 2 -> if rng.Next 2 = 0 then 127y else -127y
                    | _ -> 0y
                let q = Array.init n (fun _ -> pick ())
                let x = Array.init (n + 16) (fun _ -> pick ())
                let sums = Array.create (n / 16 + 1) Int32.MinValue
                k.SumGroups16(ReadOnlySpan q, ReadOnlySpan x, Span sums)
                for g in 0 .. n / 16 - 1 do
                    let expected = Seq.sum (seq { for l in 16 * g .. 16 * g + 15 -> int q.[l] * int x.[l] })
                    Assert.True((expected = sums.[g]), $"%A{k.Isa} n=%d{n} pattern %d{pattern} group %d{g}: %d{sums.[g]}, expected %d{expected}")
                Assert.Equal(Int32.MinValue, sums.[n / 16])
        let refused (what: string) (q: int) (x: int) (s: int) =
            let ex = Record.Exception(fun () -> k.SumGroups16(ReadOnlySpan(Array.zeroCreate<sbyte> q), ReadOnlySpan(Array.zeroCreate<sbyte> x), Span(Array.zeroCreate<int> s)))
            Assert.True((ex :? ArgumentException), $"%A{k.Isa} %s{what}: %A{ex}")
        refused "a partial group" 17 32 2
        refused "short activations" 32 31 2
        refused "too few sums" 48 48 2

/// The documented chain of a group dot, computed here from the unpacked units: for each group G in
/// order, fma(scale * dx, float(exact sum), acc), then fma(offset, ScaledSums16, acc).
let private definition (f: GroupFormat) (row: byte[]) (x: QuantizedActivations) =
    let elements = GroupFormats.unitElements f
    let unit = GroupFormats.unitBytes f
    let q = Array.zeroCreate<sbyte> elements
    let scale = Array.zeroCreate<float32> (elements / 16)
    let offset = Array.zeroCreate<float32> (elements / 16)
    let mutable acc = 0.0f
    for u in 0 .. row.Length / unit - 1 do
        GroupFormats.unpack f (ReadOnlySpan(row, u * unit, unit)) (Span q) (Span scale) (Span offset)
        for g in 0 .. elements / 16 - 1 do
            let group = u * elements / 16 + g
            let mutable sum = 0
            for l in 0 .. 15 do sum <- sum + int q.[16 * g + l] * int x.Quants.[16 * group + l]
            acc <- MathF.FusedMultiplyAdd(scale.[g] * x.Scales.[group / 2], float32 sum, acc)
            if GroupFormats.hasOffsets f then acc <- MathF.FusedMultiplyAdd(offset.[g], x.ScaledSums16.[group], acc)
    acc

/// Rows long enough for whole chunks and a partial one (IQ4_NL: 7 blocks of 32, under one chunk).
let private rowUnits (f: GroupFormat) = if f = GroupFormat.IQ4_NL then 15 else 3

[<Fact>]
let ``group dots follow their definition on every ISA and approach the float dot`` () =
    let rng = Random 8
    for f in formats do
        let units = rowUnits f
        let cols = units * GroupFormats.unitElements f
        let row = randomUnits rng f units
        for trial in 0 .. 7 do
            let x = quantized rng cols
            let expected = definition f row x
            for k in SimdKernels.availableWeights () do
                let actual = GroupDots.dot k f (ReadOnlySpan row) units x
                assertSameBits $"%A{f} %A{k.Isa} trial %d{trial}" [| expected |] [| actual |]
            // Against float64 over the decoded weights and the quantized activations.
            let w = Array.zeroCreate<float32> cols
            Dequantize.decode (ggmlType f) (ReadOnlySpan row) (Span w)
            let mutable exact = 0.0
            let mutable magnitude = 0.0
            for e in 0 .. cols - 1 do
                let term = float w.[e] * float x.Scales.[e / 32] * float x.Quants.[e]
                exact <- exact + term
                magnitude <- magnitude + abs term
            Assert.True(abs (float expected - exact) <= 1e-5 * magnitude + 1e-30, $"%A{f}: %g{expected} against %g{exact} (sum of magnitudes %g{magnitude})")

[<Fact>]
let ``multi-row group dots equal the single-row dots on every ISA`` () =
    let rng = Random 13
    for f in formats do
        let units = rowUnits f
        let cols = units * GroupFormats.unitElements f
        let row = randomUnits rng f units
        let xs = Array.init KernelGuards.RowsPerDot (fun _ -> quantized rng cols)
        for k in SimdKernels.availableWeights () do
            let single = xs |> Array.map (fun x -> GroupDots.dot k f (ReadOnlySpan row) units x)
            for count in 1 .. KernelGuards.RowsPerDot do
                for first in 0 .. KernelGuards.RowsPerDot - count do
                    let results = Array.create (count + 1) Single.NaN
                    GroupDots.dotRows k f (ReadOnlySpan row) units xs first count (Span results)
                    assertSameBits $"%A{f} %A{k.Isa} %d{count} rows from %d{first}" single.[first .. first + count - 1] results.[0 .. count - 1]
                    Assert.True(Single.IsNaN results.[count], "a slot past the rows was written")

/// The backend's integer path (dot plus the outliers' correction) stays close to the exact path
/// (decoded weights, float activations) on rows with outliers, for every format.
[<Fact>]
let ``the integer path of a group format matches the exact path with outliers`` () =
    let rng = Random 21
    let k = SimdKernels.weightsForIsa (CpuFeatures.detect ())
    let scratch = Array.zeroCreate<float32> 4096
    for f in formats do
        let w = randomTensor rng (ggmlType f) 6 (rowUnits f * GroupFormats.unitElements f)
        let x = randomVector rng w.Columns
        // Two outliers, far beyond the row's RMS.
        x.[3] <- 40.0f
        x.[w.Columns - 5] <- -55.0f
        let xq = QuantizedActivations(w.Columns)
        xq.Quantize(ReadOnlySpan x, OutlierPolicy.Default)
        Assert.Equal(2, xq.OutlierCount)
        for r in 0 .. w.Rows - 1 do
            let integer = CpuKernels.dotRow k w r (ReadOnlySpan x) (ValueSome xq) (Span scratch)
            let exact = CpuKernels.dotRow k w r (ReadOnlySpan x) ValueNone (Span scratch)
            Assert.True(abs (integer - exact) <= 0.02f * (abs exact + 1.0f), $"%A{f} row %d{r}: integer %g{integer}, exact %g{exact}")

[<Fact>]
let ``group dots refuse rows and activations too short`` () =
    let k = SimdKernels.weightsForIsa (CpuFeatures.detect ())
    for f in formats do
        let units = 2
        let row = Array.zeroCreate<byte> (units * GroupFormats.unitBytes f)
        let x = QuantizedActivations(units * GroupFormats.unitElements f)
        x.Quantize(ReadOnlySpan(Array.zeroCreate<float32> (units * GroupFormats.unitElements f)))
        let refused (what: string) (action: unit -> unit) =
            let ex = Record.Exception action
            Assert.True((ex :? ArgumentException), $"%A{f} %s{what}: %A{ex}")
        refused "a short row" (fun () -> GroupDots.dot k f (ReadOnlySpan(row, 0, row.Length - 1)) units x |> ignore)
        refused "short activations" (fun () -> GroupDots.dot k f (ReadOnlySpan row) (units + 1) x |> ignore)
        refused "a wrapping unit count" (fun () -> GroupDots.dot k f (ReadOnlySpan row) (Int32.MaxValue / 16) x |> ignore)
        refused "too many rows" (fun () -> GroupDots.dotRows k f (ReadOnlySpan row) units [| x |] 0 2 (Span(Array.zeroCreate<float32> 2)))
        let ex = Record.Exception(fun () -> GroupFormats.unpack f (ReadOnlySpan(row, 0, GroupFormats.unitBytes f - 1)) (Span(Array.zeroCreate<sbyte> 256)) (Span(Array.zeroCreate<float32> 16)) (Span(Array.zeroCreate<float32> 16)))
        Assert.True((ex :? ArgumentException), $"%A{f} unpack of a short unit: %A{ex}")
