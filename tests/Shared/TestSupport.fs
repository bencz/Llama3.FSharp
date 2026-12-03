/// Helpers shared by every test project (linked, not referenced).
module Llama3.Tests.TestSupport

open System
open System.IO
open Llama3.Core
open Xunit

/// Repository root (directory containing Llama3.FSharp.slnx).
let repoRoot =
    let rec up (dir: DirectoryInfo) =
        if isNull dir then None
        elif File.Exists(Path.Combine(dir.FullName, "Llama3.FSharp.slnx")) then Some dir.FullName
        else up dir.Parent
    [ AppContext.BaseDirectory; Environment.CurrentDirectory ]
    |> List.tryPick (DirectoryInfo >> up)
    |> Option.defaultWith (fun () -> failwith "Repository root (Llama3.FSharp.slnx) not found")

/// Skips a test whose prerequisite (GPU, model file) is missing. With LLAMA3_REQUIRE_ALL=1 (CI on
/// a fully equipped machine) a missing prerequisite fails the test instead of hiding it.
let skipUnavailable (reason: string) : unit =
    if Environment.GetEnvironmentVariable "LLAMA3_REQUIRE_ALL" = "1" then
        Xunit.Assert.Fail $"%s{reason} (LLAMA3_REQUIRE_ALL=1 forbids skipping)"
    else Xunit.Assert.Skip reason

let storiesModel = Path.Combine(repoRoot, "models", "stories15M.bin")
let storiesTokenizer = Path.Combine(repoRoot, "models", "tokenizer.bin")

/// Output of the original llama3.cu for "I have a dream" (README of likejazz/llama3.cuda).
let storiesGolden =
    "I have a dream. He dreams of a big, beautiful garden full of flowers and trees. He dreams of playing with his friends and eating yummy snacks.\nOne day, he was walking in the garden when he saw"

/// Directory with GGUF models: $LLAMA3_MODELS_DIR or ~/models.
let modelsDir =
    match Environment.GetEnvironmentVariable "LLAMA3_MODELS_DIR" with
    | null | "" -> Path.Combine(Environment.GetFolderPath Environment.SpecialFolder.UserProfile, "models")
    | d -> d

/// First existing file among candidate names (relative to modelsDir).
let tryModel (candidates: string list) =
    candidates |> List.map (fun c -> Path.Combine(modelsDir, c)) |> List.tryFind File.Exists

let qwen3F32 () = tryModel [ "matrix/Qwen3-0.6B-F32.gguf"; "Qwen3-0.6B-F32.gguf" ]
let qwen3Q8 () = tryModel [ "Qwen3-0.6B-Q8_0.gguf"; "matrix/Qwen3-0.6B-Q8_0.gguf" ]
let qwen3Embedding () = tryModel [ "Qwen3-Embedding-0.6B-Q8_0.gguf"; "matrix/Qwen3-Embedding-0.6B-Q8_0.gguf" ]
let bgeM3 () = tryModel [ "bge-m3-Q8_0.gguf"; "matrix/bge-m3-Q8_0.gguf" ]
let inkling2Mini () = tryModel [ "Inkling-2-Mini-Q8_0.gguf"; "matrix/Inkling-2-Mini-Q8_0.gguf" ]

let private half (v: float32) = Numerics.singleToHalfBits v

/// Writes <paramref name="v"/> as an f16 at <paramref name="offset"/>.
let writeHalf (bytes: byte[]) (offset: int) (v: float32) =
    let h = half v
    bytes.[offset] <- byte h
    bytes.[offset + 1] <- byte (h >>> 8)

/// Gives the unit of a group format at bytes[o ..] (otherwise random) scale fields that keep its
/// values within about 1: d (and dmin) drawn below a bound that suits the format's range of q and
/// sub-scales. IQ1_M's f16 scale is spread over the top nibbles of its four scale words.
let saneGroupUnit (rng: Random) (f: Llama3.Simd.GroupFormat) (bytes: byte[]) (o: int) =
    let draw (bound: float) = float32 (bound * (0.1 + 0.9 * rng.NextDouble()))
    match f with
    | Llama3.Simd.GroupFormat.Q2_K ->
        writeHalf bytes (o + 80) (draw 0.02)
        writeHalf bytes (o + 82) (draw 0.02)
    | Llama3.Simd.GroupFormat.Q3_K -> writeHalf bytes (o + 108) (draw 0.008)
    | Llama3.Simd.GroupFormat.Q5_K ->
        writeHalf bytes o (draw 0.0005)
        writeHalf bytes (o + 2) (draw 0.0005)
    | Llama3.Simd.GroupFormat.IQ4_NL -> writeHalf bytes o (draw 0.008)
    | Llama3.Simd.GroupFormat.IQ4_XS -> writeHalf bytes o (draw 0.0002)
    | Llama3.Simd.GroupFormat.IQ2_XXS | Llama3.Simd.GroupFormat.IQ2_XS | Llama3.Simd.GroupFormat.IQ2_S -> writeHalf bytes o (draw 0.006)
    | Llama3.Simd.GroupFormat.IQ3_XXS -> writeHalf bytes o (draw 0.002)
    | Llama3.Simd.GroupFormat.IQ3_S -> writeHalf bytes o (draw 0.0005)
    | Llama3.Simd.GroupFormat.IQ1_S -> writeHalf bytes o (draw 0.05)
    | Llama3.Simd.GroupFormat.Q4_1 ->
        // q * d + m, q in 0 .. 15: a negative m centers the values.
        writeHalf bytes o (draw 0.01)
        writeHalf bytes (o + 2) (-(draw 0.08))
    | Llama3.Simd.GroupFormat.Q5_1 ->
        writeHalf bytes o (draw 0.005)
        writeHalf bytes (o + 2) (-(draw 0.08))
    | Llama3.Simd.GroupFormat.IQ1_M ->
        let h = int (half (draw 0.05))
        for i in 0 .. 3 do
            let at = o + 48 + 2 * i + 1
            bytes.[at] <- byte ((int bytes.[at] &&& 0x0F) ||| (((h >>> (4 * i)) &&& 0xF) <<< 4))
    | other -> failwith $"saneGroupUnit: %A{other} not covered"

/// Random tensor of the given format whose decoded values are well-scaled (|w| <= ~1).
let randomTensor (rng: Random) (dtype: GgmlType) (rows: int) (cols: int) : HostTensor =
    let bytes = Array.zeroCreate<byte> (int (GgmlTypes.rowBytes dtype (int64 rows * int64 cols)))
    let uniform (lo: float) (hi: float) = float32 (lo + (hi - lo) * rng.NextDouble())
    match dtype with
    | GgmlType.F32 ->
        let values = Array.init (rows * cols) (fun _ -> uniform -1.0 1.0)
        Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length)
    | GgmlType.F16 ->
        for i in 0 .. rows * cols - 1 do writeHalf bytes (2 * i) (uniform -1.0 1.0)
    | GgmlType.Q8_0 ->
        for b in 0 .. bytes.Length / 34 - 1 do
            let o = b * 34
            writeHalf bytes o (uniform 0.002 0.01)
            for i in 0 .. 31 do bytes.[o + 2 + i] <- byte (sbyte (rng.Next(-127, 128)))
    | GgmlType.Q4_K ->
        rng.NextBytes bytes
        for b in 0 .. bytes.Length / 144 - 1 do
            let o = b * 144
            writeHalf bytes o (uniform 0.0005 0.003)
            writeHalf bytes (o + 2) (uniform 0.0 0.003)
    | GgmlType.Q6_K ->
        rng.NextBytes bytes
        for b in 0 .. bytes.Length / 210 - 1 do
            writeHalf bytes (b * 210 + 208) (uniform 0.0002 0.001)
    | GgmlType.BF16 ->
        // Round-to-nearest-even of a uniform float32 (what converters do).
        for i in 0 .. rows * cols - 1 do
            let bits = BitConverter.SingleToUInt32Bits(uniform -1.0 1.0)
            let rounded = (bits + 0x7FFFu + ((bits >>> 16) &&& 1u)) >>> 16
            bytes.[2 * i] <- byte rounded
            bytes.[2 * i + 1] <- byte (rounded >>> 8)
    | other ->
        match GgmlTypes.groupFormat other with
        | ValueSome f ->
            rng.NextBytes bytes
            let unit = Llama3.Simd.GroupFormats.unitBytes f
            for u in 0 .. bytes.Length / unit - 1 do saneGroupUnit rng f bytes (u * unit)
        | ValueNone -> failwith $"randomTensor: %A{other} not supported"
    HostTensor($"random.%A{dtype}", dtype, [| int64 cols; int64 rows |], bytes)

let randomVector (rng: Random) (n: int) = Array.init n (fun _ -> float32 (rng.NextDouble() * 2.0 - 1.0))

/// W*x in float64 over exactly decoded weights.
let referenceMatVec (w: HostTensor) (x: float32[]) : float32[] =
    let decoded = Dequantize.toSingles w
    Array.init w.Rows (fun r ->
        let mutable acc = 0.0
        for c in 0 .. w.Columns - 1 do
            acc <- acc + float decoded.[r * w.Columns + c] * float x.[c]
        float32 acc)

/// max_i |a_i - b_i| / max(1, max_i |b_i|)
let relativeError (actual: float32[]) (expected: float32[]) =
    let scale = expected |> Array.fold (fun m v -> max m (abs v)) 1.0f
    Array.fold2 (fun m a e -> max m (abs (a - e))) 0.0f actual expected / scale

/// Index of the largest element.
let argmax (v: float32[]) = Sampler.Argmax(ReadOnlySpan v)

/// Whether <paramref name="a"/> and <paramref name="b"/> hold the same bits, value by value: -0
/// and +0 differ and NaNs match only with the same payload, where float equality (<c>=</c>,
/// SequenceEqual, Assert.Equal) treats -0 and +0 as equal and NaN by its own rule. For checks on
/// threads that cannot assert; tests assert with assertSameBits.
let sameBits (a: float32[]) (b: float32[]) =
    a.Length = b.Length
    && System.Runtime.InteropServices.MemoryMarshal.Cast<float32, uint32>(ReadOnlySpan a)
        .SequenceEqual(System.Runtime.InteropServices.MemoryMarshal.Cast<float32, uint32>(ReadOnlySpan b))

/// Asserts that <paramref name="actual"/> holds the bits of <paramref name="expected"/>, value by
/// value (see sameBits): exactness (batched equal to sequential, restored equal to computed, one
/// kernel equal to another) is bits, not float equality. The message names the first difference,
/// with both values' bits, and the largest difference (NaN when a NaN is among them).
let assertSameBits (what: string) (expected: float32[]) (actual: float32[]) =
    if expected.Length <> actual.Length then
        Assert.Fail $"%s{what}: %d{actual.Length} values, expected %d{expected.Length}"
    let mutable first = -1
    let mutable largest = 0.0f
    for i in 0 .. expected.Length - 1 do
        if BitConverter.SingleToUInt32Bits expected.[i] <> BitConverter.SingleToUInt32Bits actual.[i] then
            if first < 0 then first <- i
            let d = abs (expected.[i] - actual.[i])
            // A NaN difference, once met, stays the largest.
            if Single.IsNaN d || (not (Single.IsNaN largest) && d > largest) then largest <- d
    if first >= 0 then
        let bits (v: float32) = BitConverter.SingleToUInt32Bits v
        Assert.Fail(
            $"%s{what} [%d{first}]: %g{actual.[first]} (%08x{bits actual.[first]}), expected %g{expected.[first]} "
            + $"(%08x{bits expected.[first]}); largest difference %g{largest}")
