/// The span kernels of Llama3.Simd, every instruction-set family this machine runs: each against
/// scalar and float64 references, and against the portable implementation as the VectorKernels
/// contract says (the same bits for the decoders and sign bits, the portable code itself for Add,
/// Softmax and SwiGlu). Every half decodes exactly; int8 components are the scalar product; dots
/// are within the bound of any order of double additions of the exact terms; sign bits are the
/// scalar comparison (zeros, NaN, infinities included); GELU stays within its erfc fit of the
/// exact GELU over its whole range; LayerNorm, the float dot and Axpy match float64. Lengths cover
/// empty, a single value, every vector width and its neighbors and long rows, so the vector bodies
/// and the scalar tails are both exercised.
module Llama3.Tests.SimdTests

open System
open System.Buffers.Binary
open Xunit
open Llama3.Simd
open Llama3.Tests.SyntheticEncoder

/// Every family this machine runs.
let isas () =
    let data = TheoryData<string>()
    for k in SimdKernels.available () do data.Add(sprintf "%A" k.Isa)
    data

let private kernelsFor (name: string) = SimdKernels.available () |> List.find (fun k -> sprintf "%A" k.Isa = name)

let private portable = SimdKernels.forIsa Portable

/// Empty, one, every width (4, 8, 16, 32, 64 lanes) and its neighbors, long rows.
let private lengths = [ 0; 1; 3; 4; 5; 7; 8; 9; 15; 16; 17; 31; 32; 33; 63; 64; 65; 130; 1024; 1031 ]

/// The exactness check every test uses compares bits: -0 and +0 differ and NaNs match only with the
/// same payload (what float equality does not tell apart), as do values one unit in the last place
/// apart and lengths; its message names the first difference with its bits and the largest one.
[<Fact>]
let ``bit-for-bit comparison tells apart what float equality does not`` () =
    let bits (u: uint32) = BitConverter.UInt32BitsToSingle u
    TestSupport.assertSameBits "same" [| 1.0f; -0.0f; Single.NaN; bits 0x7fc00001u |] [| 1.0f; -0.0f; Single.NaN; bits 0x7fc00001u |]
    TestSupport.assertSameBits "empty" Array.empty Array.empty
    let fails (expected: float32[]) (actual: float32[]) =
        Assert.ThrowsAny<Exception>(fun () -> TestSupport.assertSameBits "x" expected actual) |> ignore
    fails [| 0.0f |] [| -0.0f |]
    fails [| bits 0x7fc00000u |] [| bits 0x7fc00001u |]
    fails [| 1.0f |] [| bits (BitConverter.SingleToUInt32Bits 1.0f + 1u) |]
    fails [| 1.0f |] [| 1.0f; 2.0f |]
    fails [| 1.0f; 2.0f |] [| 1.0f |]
    Assert.False(TestSupport.sameBits [| 0.0f |] [| -0.0f |])
    Assert.True(TestSupport.sameBits [| Single.NaN; -0.0f |] [| Single.NaN; -0.0f |])
    Assert.False(TestSupport.sameBits [| 1.0f |] [| 1.0f; 1.0f |])
    // The message: the first difference (index 1, past an equal value) with its bits, and the
    // largest difference, NaN when a NaN came before a finite one.
    let message (expected: float32[]) (actual: float32[]) =
        (Assert.ThrowsAny<Exception>(fun () -> TestSupport.assertSameBits "m" expected actual)).Message
    let m = message [| 5.0f; Single.NaN; 1.0f |] [| 5.0f; 1.0f; 1.5f |]
    Assert.Contains("m [1]", m)
    Assert.Contains(sprintf "%08x" (BitConverter.SingleToUInt32Bits Single.NaN), m)
    Assert.Contains("largest difference NaN", m)
    Assert.Contains("largest difference 2", message [| 0.0f; 0.0f |] [| 1.0f; 2.0f |])

[<Theory; MemberData(nameof isas)>]
let ``every half decodes exactly, in the vector body and in the tail`` (isa: string) =
    let k = kernelsFor isa
    let bytes = Array.zeroCreate<byte> (2 * 65536)
    for h in 0 .. 65535 do BinaryPrimitives.WriteUInt16LittleEndian(Span(bytes, 2 * h, 2), uint16 h)
    // An odd length leaves a tail for the scalar path.
    for count in [ 65536; 65535; 65517 ] do
        let decoded = Array.zeroCreate<float32> count
        k.DecodeHalves(ReadOnlySpan bytes, Span decoded)
        for h in 0 .. count - 1 do
            let expected = float32 (BitConverter.UInt16BitsToHalf(uint16 h))
            let bits = BitConverter.SingleToUInt32Bits decoded.[h]
            Assert.Equal(BitConverter.SingleToUInt32Bits(HalfLanes.scalar (uint16 h)), bits)
            if Single.IsNaN expected then
                Assert.True(Single.IsNaN decoded.[h], $"%04x{h}")
                // Sign and payload are kept.
                Assert.Equal(uint32 h &&& 0x8000u, (bits >>> 16) &&& 0x8000u)
                Assert.Equal(uint32 h &&& 0x3FFu, (bits >>> 13) &&& 0x3FFu)
            elif BitConverter.SingleToUInt32Bits expected <> bits then
                Assert.Fail($"%04x{h}: %g{decoded.[h]} vs %g{expected}")

/// Every lane width of the half decoder (Vector, 128, 256 and 512 bits) gives the scalar
/// decoder's bits for every half, zeros, subnormals, infinities and NaNs included; the widths the
/// hardware lacks run in software, with the same result.
[<Fact>]
let ``every lane width decodes every half as the scalar decoder`` () =
    let halves = Array.init 65536 uint32
    let expected = halves |> Array.map (fun h -> BitConverter.SingleToUInt32Bits(HalfLanes.scalar (uint16 h)))
    let check (width: int) (decode: int -> float32[]) =
        for start in 0 .. width .. 65535 do
            let got = decode start
            for i in 0 .. width - 1 do
                if BitConverter.SingleToUInt32Bits got.[i] <> expected.[start + i] then
                    Assert.Fail($"%d{width}-lane decoder at %04x{start + i}: %08x{BitConverter.SingleToUInt32Bits got.[i]}, expected %08x{expected.[start + i]}")
    let into (count: int) (store: float32[] -> unit) =
        let a = Array.zeroCreate<float32> count
        store a
        a
    check 4 (fun s -> into 4 (fun a -> Runtime.Intrinsics.Vector128.CopyTo(HalfLanes.v128 (Runtime.Intrinsics.Vector128.Create<uint32>(ReadOnlySpan(halves, s, 4))), Span a)))
    check 8 (fun s -> into 8 (fun a -> Runtime.Intrinsics.Vector256.CopyTo(HalfLanes.v256 (Runtime.Intrinsics.Vector256.Create<uint32>(ReadOnlySpan(halves, s, 8))), Span a)))
    check 16 (fun s -> into 16 (fun a -> Runtime.Intrinsics.Vector512.CopyTo(HalfLanes.v512 (Runtime.Intrinsics.Vector512.Create<uint32>(ReadOnlySpan(halves, s, 16))), Span a)))
    let w = Numerics.Vector<uint32>.Count
    check w (fun s -> into w (fun a -> (HalfLanes.vector (Numerics.Vector<uint32>(ReadOnlySpan(halves, s, w)))).CopyTo(Span a)))

[<Theory; MemberData(nameof isas)>]
let ``int8 components are the single-precision product with the scale`` (isa: string) =
    let k = kernelsFor isa
    let rng = Random 3
    for scale in [ 1.0f; 0.0037f; 0.0f; -2.5f; 1e-40f; 3e38f ] do
        for n in lengths @ [ 256 ] do
            let values = Array.init n (fun i -> if n = 256 then sbyte (i - 128) else sbyte (rng.Next(-128, 128)))
            let decoded = Array.create n nanf
            k.DecodeInt8(ReadOnlySpan values, scale, Span decoded)
            TestSupport.assertSameBits $"%A{isa} scale %g{scale} n %d{n}" (Array.map (fun (v: sbyte) -> float32 v * scale) values) decoded

[<Theory; MemberData(nameof isas)>]
let ``sources shorter than their destination are refused`` (isa: string) =
    let k = kernelsFor isa
    Assert.Throws<ArgumentException>(fun () -> k.DecodeHalves(ReadOnlySpan(Array.zeroCreate<byte> 5), Span(Array.zeroCreate<float32> 3))) |> ignore
    Assert.Throws<ArgumentException>(fun () -> k.DecodeInt8(ReadOnlySpan(Array.zeroCreate<sbyte> 2), 1.0f, Span(Array.zeroCreate<float32> 3))) |> ignore
    Assert.Throws<ArgumentException>(fun () -> k.DotHalves(ReadOnlySpan(Array.zeroCreate<float32> 3), ReadOnlySpan(Array.zeroCreate<byte> 4)) |> ignore) |> ignore
    Assert.Throws<ArgumentException>(fun () -> k.DotInt8(ReadOnlySpan(Array.zeroCreate<float32> 3), ReadOnlySpan(Array.zeroCreate<sbyte> 2), 1.0f) |> ignore) |> ignore
    Assert.Throws<ArgumentException>(fun () -> k.PositiveBits(ReadOnlySpan(Array.zeroCreate<float32> 65), Span(Array.zeroCreate<uint64> 1))) |> ignore

/// The double sum of exact terms; the bound covers any order of n double additions.
let private assertSum (terms: float[]) (actual: float) (what: string) =
    let exact = Array.sum terms
    let magnitude = terms |> Array.sumBy abs
    let bound = float (terms.Length + 1) * 2.3e-16 * magnitude + 1e-300
    Assert.True(abs (actual - exact) <= bound, $"%s{what}: %g{actual} vs %g{exact} (bound %g{bound})")

[<Theory; MemberData(nameof isas)>]
let ``dot products with halves and int8 equal the double sum of exact terms`` (isa: string) =
    let k = kernelsFor isa
    let rng = Random 11
    for n in lengths do
        for wide in [ false; true ] do
            // Wide: magnitudes from 1e-6 to 1e4 with cancelling signs.
            let value () = if wide then float32 ((rng.NextDouble() - 0.5) * Math.Pow(10.0, rng.NextDouble() * 10.0 - 6.0)) else float32 (rng.NextDouble() * 2.0 - 1.0)
            let query = Array.init n (fun _ -> value ())
            let halves = Array.init n (fun _ -> Half.op_Explicit(float32 (rng.NextDouble() * 4.0 - 2.0)))
            let bytes = Array.zeroCreate<byte> (2 * n)
            for i in 0 .. n - 1 do BinaryPrimitives.WriteHalfLittleEndian(Span(bytes, 2 * i, 2), halves.[i])
            assertSum (Array.init n (fun i -> float query.[i] * float (float32 halves.[i]))) (k.DotHalves(ReadOnlySpan query, ReadOnlySpan bytes)) $"halves n %d{n}"
            let values = Array.init n (fun _ -> sbyte (rng.Next(-128, 128)))
            let scale = float32 (rng.NextDouble() * 0.05)
            assertSum (Array.init n (fun i -> float query.[i] * float (float32 values.[i] * scale))) (k.DotInt8(ReadOnlySpan query, ReadOnlySpan values, scale)) $"int8 n %d{n}"

[<Theory; MemberData(nameof isas)>]
let ``sign bits are the scalar comparison and leave later words alone`` (isa: string) =
    let k = kernelsFor isa
    let rng = Random 5
    let specials = [| 0.0f; -0.0f; nanf; -nanf; infinityf; -infinityf; Single.Epsilon; -Single.Epsilon; 1e-30f; -1e-30f |]
    for n in lengths do
        for _ in 1 .. 3 do
            let values = Array.init n (fun _ -> if rng.Next 3 = 0 then specials.[rng.Next specials.Length] else float32 (rng.NextDouble() - 0.5))
            let used = (n + 63) >>> 6
            let into = Array.create (used + 2) UInt64.MaxValue
            k.PositiveBits(ReadOnlySpan values, Span into)
            for i in 0 .. n - 1 do
                Assert.Equal(values.[i] > 0.0f, (into.[i >>> 6] >>> (i &&& 63)) &&& 1UL = 1UL)
            // Bits past n in the last used word are clear; words past the used ones are untouched.
            if n &&& 63 <> 0 then Assert.Equal(0UL, into.[used - 1] >>> (n &&& 63))
            Assert.Equal(UInt64.MaxValue, into.[used])
            Assert.Equal(UInt64.MaxValue, into.[used + 1])

[<Theory; MemberData(nameof isas)>]
let ``GELU stays within the erfc fit of the exact GELU over its whole range`` (isa: string) =
    let k = kernelsFor isa
    let rng = Random 13
    let grid = [| for i in -8000 .. 8000 -> float32 i / 200.0f |]
    let random = Array.init 4099 (fun _ -> float32 ((rng.NextDouble() - 0.5) * 20.0))
    let tiny = [| 1e-30f; -1e-30f; Single.Epsilon; -Single.Epsilon; 1e-6f; -1e-6f; 0.0f |]
    let values = Array.concat [ grid; random; tiny ]
    let actual = Array.copy values
    k.Gelu(Span actual)
    for i in 0 .. values.Length - 1 do
        let expected = geluExact (float values.[i])
        // Relative error of the fit (1.2e-7) plus the rounding to single precision.
        let bound = 2.0e-7 * abs expected + 1.5e-45
        Assert.True(abs (float actual.[i] - expected) <= bound, $"%s{isa} gelu(%g{values.[i]}) = %g{actual.[i]}, exact %g{expected}")
    // The scalar tail is within the fit of the vector body.
    for v in Array.truncate 2000 random do
        let one = [| v |]
        k.Gelu(Span one)
        let body = Array.create 64 v
        k.Gelu(Span body)
        Assert.True(abs (one.[0] - body.[0]) <= abs body.[0] * 2.4e-7f + 1e-45f, $"%g{v}: %g{one.[0]} vs %g{body.[0]}")

[<Theory; MemberData(nameof isas)>]
let ``GELU of the extremes: infinities, NaN and the far tails`` (isa: string) =
    let k = kernelsFor isa
    let values = [| infinityf; -infinityf; nanf; -100.0f; -61.0f; -59.0f; 100.0f; Single.MaxValue; -Single.MaxValue |]
    // Through the vector body (padded to every width) and through the tail.
    for padded in [ false; true ] do
        let x = if padded then Array.append values (Array.zeroCreate 64) else Array.copy values
        if padded then k.Gelu(Span x)
        else
            for i in 0 .. x.Length - 1 do
                let one = [| x.[i] |]
                k.Gelu(Span one)
                x.[i] <- one.[0]
        let check () =
            Assert.Equal(infinityf, x.[0])
            Assert.True(x.[1] = 0.0f && Single.IsNegative x.[1], $"%g{x.[1]}")
            Assert.True(Single.IsNaN x.[2])
            Assert.Equal(0.0f, x.[3])
            Assert.Equal(0.0f, x.[4])
            Assert.True(abs (float x.[5] - geluExact -59.0) <= 1e-45)
            Assert.Equal(100.0f, x.[6])
            Assert.Equal(Single.MaxValue, x.[7])
        check ()
    // Every position of a full vector body, so no lane escapes the floor.
    for at in 0 .. 63 do
        let x = Array.zeroCreate<float32> 64
        x.[at] <- -infinityf
        k.Gelu(Span x)
        Assert.True(x.[at] = 0.0f && Single.IsNegative x.[at], $"%s{isa} lane %d{at}: %g{x.[at]}")

[<Theory; MemberData(nameof isas)>]
let ``LayerNorm matches the float64 formula, offsets and constant rows included`` (isa: string) =
    let k = kernelsFor isa
    let rng = Random 17
    for n in lengths |> List.filter (fun n -> n > 0) do
        for offset in [ 0.0; 1e4; -3e5 ] do
            let x = Array.init n (fun _ -> float32 (offset + rng.NextDouble() * 2.0 - 1.0))
            let w = Array.init n (fun _ -> float32 (rng.NextDouble() + 0.5))
            let b = Array.init n (fun _ -> float32 (rng.NextDouble() - 0.5))
            let o = Array.zeroCreate<float32> n
            k.LayerNorm(Span o, ReadOnlySpan x, ReadOnlySpan w, ReadOnlySpan b, 1e-5f)
            let mean = (x |> Array.sumBy float) / float n
            let variance = (x |> Array.sumBy (fun v -> (float v - mean) ** 2.0)) / float n
            for i in 0 .. n - 1 do
                let expected = (float x.[i] - mean) / sqrt (variance + float 1e-5f) * float w.[i] + float b.[i]
                Assert.True(abs (float o.[i] - expected) <= 4e-7 * (abs expected + 1.0), $"%s{isa} n %d{n} offset %g{offset} [%d{i}]: %g{o.[i]} vs %g{expected}")
    // A constant row normalizes to the bias; the output may be the input.
    for n in [ 37; 64 ] do
        let c = Array.create n 3.25f
        let bias = Array.init n float32
        k.LayerNorm(Span c, ReadOnlySpan(Array.copy c), ReadOnlySpan(Array.create n 2.0f), ReadOnlySpan bias, 1e-5f)
        TestSupport.assertSameBits $"%s{isa} constant row" bias c

[<Theory; MemberData(nameof isas)>]
let ``the float dot and Axpy match float64`` (isa: string) =
    let k = kernelsFor isa
    let rng = Random 19
    for n in lengths do
        let a = Array.init n (fun _ -> float32 (rng.NextDouble() * 2.0 - 1.0))
        let b = Array.init n (fun _ -> float32 (rng.NextDouble() * 2.0 - 1.0))
        let exact = Array.fold2 (fun acc (x: float32) (y: float32) -> acc + float x * float y) 0.0 a b
        let magnitude = Array.fold2 (fun acc (x: float32) (y: float32) -> acc + abs (float x * float y)) 0.0 a b
        let dot = float (k.DotF32(ReadOnlySpan a, ReadOnlySpan b))
        Assert.True(abs (dot - exact) <= float (n + 1) * 1.2e-7 * magnitude + 1e-30, $"%s{isa} dot n %d{n}: %g{dot} vs %g{exact}")
        let y = Array.init n (fun _ -> float32 (rng.NextDouble()))
        let expected = Array.init n (fun i -> float y.[i] + 0.37 * float a.[i])
        k.Axpy(0.37f, ReadOnlySpan a, Span y)
        for i in 0 .. n - 1 do Assert.True(abs (float y.[i] - expected.[i]) <= 2.4e-7 * (abs expected.[i] + 1.0))

[<Theory; MemberData(nameof isas)>]
let ``decoders and sign bits give the portable bits, and Add, Softmax and SwiGlu are the portable code`` (isa: string) =
    let k = kernelsFor isa
    let rng = Random 23
    for n in lengths do
        let halves = Array.init (2 * n) (fun _ -> byte (rng.Next 256))
        let mine, theirs = Array.zeroCreate<float32> n, Array.zeroCreate<float32> n
        k.DecodeHalves(ReadOnlySpan halves, Span mine)
        portable.DecodeHalves(ReadOnlySpan halves, Span theirs)
        TestSupport.assertSameBits "halves" theirs mine
        let values = Array.init n (fun _ -> sbyte (rng.Next(-128, 128)))
        k.DecodeInt8(ReadOnlySpan values, 0.013f, Span mine)
        portable.DecodeInt8(ReadOnlySpan values, 0.013f, Span theirs)
        TestSupport.assertSameBits "int8" theirs mine
        let floats = Array.init n (fun _ -> float32 (rng.NextDouble() - 0.5))
        let bitsMine, bitsTheirs = Array.zeroCreate<uint64> 17, Array.zeroCreate<uint64> 17
        k.PositiveBits(ReadOnlySpan floats, Span bitsMine)
        portable.PositiveBits(ReadOnlySpan floats, Span bitsTheirs)
        Assert.Equal<uint64[]>(bitsTheirs, bitsMine)
        if n > 0 then
            let run (kernels: VectorKernels) =
                let t = Array.copy floats
                kernels.Add(Span t, ReadOnlySpan floats)
                let s = Array.copy floats
                kernels.Softmax(Span s)
                let g = Array.copy floats
                kernels.SwiGlu(Span g, ReadOnlySpan floats)
                t, s, g
            let t1, s1, g1 = run k
            let t2, s2, g2 = run portable
            TestSupport.assertSameBits "add" t2 t1
            TestSupport.assertSameBits "softmax" s2 s1
            TestSupport.assertSameBits "swiglu" g2 g1

[<Fact>]
let ``the detected family is the widest this CPU runs, and others are refused`` () =
    let best = SimdKernels.Best()
    Assert.Equal(CpuFeatures.detect (), best.Isa)
    Assert.Same(best, SimdKernels.forIsa best.Isa)
    for isa in CpuFeatures.all do
        if not (CpuFeatures.isSupported isa) then
            Assert.Throws<PlatformNotSupportedException>(fun () -> SimdKernels.forIsa isa |> ignore) |> ignore

[<Theory; MemberData(nameof isas)>]
let ``the weight kernels of a family carry that family's vector kernels`` (isa: string) =
    let vector = kernelsFor isa
    let weights = SimdKernels.availableWeights () |> List.find (fun k -> sprintf "%A" k.Isa = isa)
    Assert.Equal(vector.Isa, weights.Isa)
    Assert.Same(vector, weights.Vector)
    Assert.Same(weights, SimdKernels.weightsForIsa weights.Isa)

[<Theory; MemberData(nameof isas)>]
let ``every member refuses short spans before it writes anything`` (isa: string) =
    let k = kernelsFor isa
    let refuses (write: float32[] -> unit) =
        let target = Array.init 40 (fun i -> float32 i)
        Assert.ThrowsAny<ArgumentException>(fun () -> write target) |> ignore
        Assert.True(target |> Array.mapi (fun i v -> v = float32 i) |> Array.forall id, $"%s{isa}: written before refusing")
    let short = Array.create 39 1.0f
    Assert.ThrowsAny<ArgumentException>(fun () -> k.DotF32(ReadOnlySpan(Array.zeroCreate<float32> 40), ReadOnlySpan short) |> ignore) |> ignore
    refuses (fun t -> k.Axpy(1.0f, ReadOnlySpan(Array.zeroCreate<float32> 41), Span t))
    refuses (fun t -> k.Add(Span t, ReadOnlySpan short))
    refuses (fun t -> k.SwiGlu(Span t, ReadOnlySpan short))
    refuses (fun t -> k.LayerNorm(Span t, ReadOnlySpan(Array.zeroCreate<float32> 40), ReadOnlySpan short, ReadOnlySpan(Array.zeroCreate<float32> 40), 1e-5f))
    refuses (fun t -> k.LayerNorm(Span(t, 0, 39), ReadOnlySpan(Array.zeroCreate<float32> 40), ReadOnlySpan(Array.zeroCreate<float32> 40), ReadOnlySpan(Array.zeroCreate<float32> 40), 1e-5f))
    refuses (fun t -> k.RmsNorm(Span t, ReadOnlySpan(Array.zeroCreate<float32> 40), ReadOnlySpan short, 1e-5f))
    refuses (fun t -> k.Rope(Span t, 3, 16, true, ReadOnlySpan(Array.zeroCreate<float32> 8), ReadOnlySpan(Array.zeroCreate<float32> 8)))
    refuses (fun t -> k.Rope(Span t, 2, 16, false, ReadOnlySpan(Array.zeroCreate<float32> 7), ReadOnlySpan(Array.zeroCreate<float32> 8)))
    refuses (fun t -> k.DecodeHalves(ReadOnlySpan(Array.zeroCreate<byte> 79), Span t))
    Assert.ThrowsAny<ArgumentException>(fun () -> k.DotBF16(ReadOnlySpan(Array.zeroCreate<byte> 79), ReadOnlySpan(Array.zeroCreate<float32> 40)) |> ignore) |> ignore
    // An empty softmax does nothing.
    k.Softmax(Span(Array.empty<float32>))

[<Theory; MemberData(nameof isas)>]
let ``RMSNorm matches float64, and RoPE and the bf16 dot are the portable code`` (isa: string) =
    let k = kernelsFor isa
    let rng = Random 29
    for n in lengths |> List.filter (fun n -> n > 0) do
        let x = Array.init n (fun _ -> float32 (rng.NextDouble() * 4.0 - 2.0))
        let w = Array.init n (fun _ -> float32 (rng.NextDouble() + 0.5))
        let o = Array.zeroCreate<float32> n
        k.RmsNorm(Span o, ReadOnlySpan x, ReadOnlySpan w, 1e-5f)
        let inv = 1.0 / sqrt ((x |> Array.sumBy (fun v -> float v * float v)) / float n + 1e-5)
        for i in 0 .. n - 1 do
            let e = float w.[i] * float x.[i] * inv
            Assert.True(abs (float o.[i] - e) <= 6e-7 * (abs e + 1e-3), $"%s{isa} rmsnorm n %d{n} [%d{i}]: %g{o.[i]} vs %g{e}")
        let bf16 = Array.init (2 * n) (fun _ -> byte (rng.Next 256))
        // Bit 6 of the high byte clear: exponents below 128, finite values of either sign.
        for i in 0 .. n - 1 do bf16.[2 * i + 1] <- bf16.[2 * i + 1] &&& 0xBFuy
        Assert.Equal(BitConverter.SingleToUInt32Bits(portable.DotBF16(ReadOnlySpan bf16, ReadOnlySpan x)), BitConverter.SingleToUInt32Bits(k.DotBF16(ReadOnlySpan bf16, ReadOnlySpan x)))
    for neox in [ false; true ] do
        let v = Array.init 96 (fun _ -> float32 (rng.NextDouble() - 0.5))
        let cos = Array.init 16 (fun _ -> float32 (rng.NextDouble()))
        let sin = Array.init 16 (fun _ -> float32 (rng.NextDouble()))
        let mine, theirs = Array.copy v, Array.copy v
        k.Rope(Span mine, 3, 32, neox, ReadOnlySpan cos, ReadOnlySpan sin)
        portable.Rope(Span theirs, 3, 32, neox, ReadOnlySpan cos, ReadOnlySpan sin)
        TestSupport.assertSameBits "rope" theirs mine

[<Theory; MemberData(nameof isas)>]
let ``Gemm is the float64 product to FMA rounding and gives the portable bits`` (isa: string) =
    let k = kernelsFor isa
    let rng = Random 31
    for rows in [ 1; 2; 3; 4; 5; 9 ] do
        for cols in [ 1; 7; 8; 15; 16; 17; 33; 64; 70 ] do
            for depth in [ 0; 1; 5; 64; 129 ] do
                // Strides wider than the rows, and a sentinel past every written value.
                let aStride, bStride, cStride = depth + 3, cols + 5, cols + 2
                let a = Array.init (rows * aStride) (fun _ -> float32 (rng.NextDouble() * 2.0 - 1.0))
                let b = Array.init (max 1 (depth * bStride)) (fun _ -> float32 (rng.NextDouble() * 2.0 - 1.0))
                let c = Array.create (rows * cStride) 9.0f
                k.Gemm(ReadOnlySpan a, aStride, ReadOnlySpan b, bStride, Span c, cStride, rows, cols, depth)
                let p = Array.create (rows * cStride) 9.0f
                portable.Gemm(ReadOnlySpan a, aStride, ReadOnlySpan b, bStride, Span p, cStride, rows, cols, depth)
                TestSupport.assertSameBits $"%s{isa} gemm %d{rows}x%d{cols}x%d{depth}" p c
                for r in 0 .. rows - 1 do
                    for j in 0 .. cStride - 1 do
                        if j >= cols then Assert.Equal(9.0f, c.[r * cStride + j])
                        else
                            let mutable exact = 0.0
                            let mutable magnitude = 0.0
                            for e in 0 .. depth - 1 do
                                exact <- exact + float a.[r * aStride + e] * float b.[e * bStride + j]
                                magnitude <- magnitude + abs (float a.[r * aStride + e] * float b.[e * bStride + j])
                            Assert.True(abs (float c.[r * cStride + j] - exact) <= float (depth + 1) * 6e-8 * magnitude + 1e-30)
    Assert.ThrowsAny<ArgumentException>(fun () -> k.Gemm(ReadOnlySpan(Array.zeroCreate<float32> 3), 2, ReadOnlySpan(Array.zeroCreate<float32> 4), 2, Span(Array.zeroCreate<float32> 4), 2, 2, 2, 2)) |> ignore
    // Strides shorter than the rows (overlapping outputs) and negative ones are refused before
    // anything is written.
    let target = Array.create 64 7.0f
    for aStride, bStride, cStride in [ 1, 8, 8; 8, 2, 8; 8, 8, 3; -8, 8, 8 ] do
        Assert.ThrowsAny<ArgumentException>(fun () -> k.Gemm(ReadOnlySpan(Array.zeroCreate<float32> 64), aStride, ReadOnlySpan(Array.zeroCreate<float32> 64), bStride, Span target, cStride, 5, 4, 4)) |> ignore
        Assert.True(target |> Array.forall ((=) 7.0f))

[<Theory; MemberData(nameof isas)>]
let ``the vector softmax matches float64 and sums to one`` (isa: string) =
    let k = kernelsFor isa
    let rng = Random 37
    for n in lengths |> List.filter (fun n -> n > 0) do
        for spread in [ 1.0; 30.0; 200.0 ] do
            let x = Array.init n (fun _ -> float32 ((rng.NextDouble() - 0.5) * spread))
            let top = x |> Array.map float |> Array.max
            let e = x |> Array.map (fun v -> exp (float v - top))
            let total = Array.sum e
            let y = Array.copy x
            k.SoftmaxVector(Span y)
            for i in 0 .. n - 1 do
                let expected = e.[i] / total
                // The exponent x - max is rounded to single precision: its error, |x - max| ulps of
                // one, becomes a relative error of the result.
                let bound = expected * (4e-7 + 1.2e-7 * abs (float x.[i] - top)) + 1e-38
                Assert.True(abs (float y.[i] - expected) <= bound, $"%s{isa} n %d{n} spread %g{spread} [%d{i}]: %g{y.[i]} vs %g{expected}")
            Assert.True(abs ((y |> Array.sumBy float) - 1.0) <= 1e-5)
    // Minus infinity gives 0, in the vector part and in the tail; an empty span does nothing.
    let x = Array.init 67 (fun i -> float32 (i % 5))
    x.[3] <- -infinityf
    x.[66] <- -infinityf
    k.SoftmaxVector(Span x)
    Assert.Equal(0.0f, x.[3])
    Assert.Equal(0.0f, x.[66])
    Assert.True(abs ((x |> Array.sumBy float) - 1.0) <= 1e-5)
    k.SoftmaxVector(Span(Array.empty<float32>))

/// Hamming distances over transposed eight-row blocks are the exact counts on every ISA: one word
/// to 40 (the byte sums flushed every 31 words), no block to several, signatures of all zeros, all
/// ones and random bits; lengths that are not whole blocks, a query of no word and too few
/// distances are refused before anything is written.
[<Theory; MemberData(nameof isas)>]
let ``Hamming distances over transposed blocks are exact`` (isa: string) =
    let k = kernelsFor isa
    let rng = Random 17
    let next () = (uint64 (rng.Next()) <<< 33) ^^^ (uint64 (rng.Next()) <<< 11) ^^^ uint64 (rng.Next())
    for words in [ 1; 2; 3; 16; 30; 31; 32; 33; 40 ] do
        for blocks in [ 0; 1; 3 ] do
            for fill in [ "random"; "zeros"; "ones" ] do
                let value () = match fill with "zeros" -> 0UL | "ones" -> UInt64.MaxValue | _ -> next ()
                let data = Array.init (blocks * words * 8) (fun _ -> value ())
                let query = Array.init words (fun _ -> if fill = "random" then next () else ~~~(value ()))
                let distances = Array.create (8 * blocks + 3) -1
                k.HammingBlocks(ReadOnlySpan query, ReadOnlySpan data, Span distances)
                for b in 0 .. blocks - 1 do
                    for j in 0 .. 7 do
                        let mutable expected = 0
                        for w in 0 .. words - 1 do expected <- expected + Numerics.BitOperations.PopCount(data.[(b * words + w) * 8 + j] ^^^ query.[w])
                        Assert.True((expected = distances.[8 * b + j]), $"%s{isa} words %d{words} block %d{b} row %d{j} (%s{fill}): %d{distances.[8 * b + j]} vs %d{expected}")
                // Past the rows: untouched.
                Assert.Equal<int[]>([| -1; -1; -1 |], distances.[8 * blocks ..])
    let distances = Array.create 16 -1
    Assert.Throws<ArgumentException>(fun () -> k.HammingBlocks(ReadOnlySpan(Array.zeroCreate 2), ReadOnlySpan(Array.zeroCreate 15), Span distances)) |> ignore
    Assert.Throws<ArgumentException>(fun () -> k.HammingBlocks(ReadOnlySpan(Array.empty), ReadOnlySpan(Array.zeroCreate 8), Span distances)) |> ignore
    Assert.Throws<ArgumentException>(fun () -> k.HammingBlocks(ReadOnlySpan(Array.zeroCreate 1), ReadOnlySpan(Array.zeroCreate 24), Span(distances, 0, 16))) |> ignore
    Assert.True(distances |> Array.forall ((=) -1))
