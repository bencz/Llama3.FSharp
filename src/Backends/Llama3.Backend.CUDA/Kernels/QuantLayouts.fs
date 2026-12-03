namespace Llama3.Backend.Cuda

/// Four 32-bit words loaded together: a 16-byte vector load (ld.global.v4) where the address is a
/// multiple of 16.
[<Struct>]
type Quad =
    { A: int
      B: int
      C: int
      D: int }

/// Where the parts of a Q8_0, Q4_K or Q6_K weight row sit on the device (GpuLayout writes them,
/// the products read them), in 32-bit words from the row's start. Each row keeps its quants in one
/// region and its scales in others, every row a whole number of 16-byte units, so a row starts
/// aligned and its quants load as Quads.
///   Q8_0 (n blocks of 32): the n f16 scales (two per word, block b in half b mod 2 of word b / 2),
///     zero-padded to 16 bytes (q8ScaleWords), then block b's 32 int8 at q8ScaleWords + 8b.
///   Q4_K (S super-blocks of 256, 36 words each): super-block s's 128 quant bytes at word 36s
///     (sub-blocks 2p and 2p + 1 in the low and high nibbles of bytes 32p .. 32p + 31), then
///     [d|dmin] and its 12 bytes of packed 6-bit scales and mins as in ggml (q4Scales).
///   Q6_K (S super-blocks of 256): super-block s's 128 ql bytes at word 32s, its 64 qh bytes at
///     32S + 16s, its 16 signed scales at 48S + 4s, its f16 d in half s mod 2 of word 52S + s / 2,
///     zero-padded to 16 bytes.
[<RequireQualifiedAccess>]
module QuantLayouts =

    /// Words of a Q8_0 row's scale region (n f16, padded to 16 bytes).
    let q8ScaleWords (blocks: int) = (2 * blocks + 15) / 16 * 4

    /// Words of a Q8_0 row of <paramref name="blocks"/> blocks.
    let q8RowWords (blocks: int) = q8ScaleWords blocks + 8 * blocks

    /// Words of a Q4_K super-block.
    [<Literal>]
    let Q4SuperBlockWords = 36

    /// Words of a Q4_K row of <paramref name="superBlocks"/> super-blocks.
    let q4RowWords (superBlocks: int) = Q4SuperBlockWords * superBlocks

    /// The [d|dmin] word of Q4_K super-block s (its packed scales follow it).
    let q4Header (s: int) = Q4SuperBlockWords * s + 32

    /// The 6-bit scales and mins of sub-blocks 2p and 2p + 1 of a Q4_K super-block, from its
    /// packed words (w0: bytes 0 .. 3, w1: 4 .. 7, w2: 8 .. 11), as ggml's get_scale_min_k4 reads
    /// them: sub-block j < 4 takes the low 6 bits of byte j (scale) and j + 4 (min); j >= 4 the low
    /// (scale) or high (min) nibble of byte j + 4 with the top two bits of byte j - 4 (scale) or j
    /// (min) above it. Both sub-blocks' scales in bytes 0 and 1 of the first result, their mins in
    /// those of the second; no branch on p beyond a select.
    let inline q4Scales (w0: uint32) (w1: uint32) (w2: uint32) (p: int) : struct (uint32 * uint32) =
        let shift = 16 * (p &&& 1)
        let a = w0 >>> shift
        let b = w1 >>> shift
        let c = w2 >>> shift
        let lowScales = a &&& 0x3F3Fu
        let lowMins = b &&& 0x3F3Fu
        let highScales = (c &&& 0x0F0Fu) ||| ((a >>> 2) &&& 0x3030u)
        let highMins = ((c >>> 4) &&& 0x0F0Fu) ||| ((b >>> 2) &&& 0x3030u)
        if p < 2 then struct (lowScales, lowMins) else struct (highScales, highMins)

    /// Words of a Q6_K row of <paramref name="superBlocks"/> super-blocks.
    let q6RowWords (superBlocks: int) = 52 * superBlocks + (2 * superBlocks + 15) / 16 * 4

    /// The f16 scale (in the low 16 bits) of Q8_0 block b, from word b / 2 of its row (word).
    let inline q8Scale (word: uint32) (b: int) = word >>> (16 * (b &&& 1))
