namespace Llama3.Backend.Cuda

open ILGPU
open ILGPU.Algorithms

/// Products of Q8_0, Q4_K and Q6_K weights on the device, by chunks of 64 weights (Chunk) shared by
/// two kinds of activations. Float rows (the exact path): floatProduct. Int8 rows, by the rule of
/// the CPU's QuantizedActivations (its threshold summed in the GPU's own order): each activation
/// row is quantized to symmetric int8
/// blocks of 32 (scale = max|x| / 127, rounded half away from zero) with the CPU's outlier rule
/// (OutlierPolicy: an element above Ratio times the row's root mean square that dominates the rest
/// of its block leaves it, counts as zero in the integer dot and is added back times its single
/// weight in float), then weight rows are dotted against the int8 rows with dp4a
/// (DeviceIntrinsics: four signed byte products and their sum, exact in int32). Outliers are kept
/// as a mask per block, their values read from the float row; the product corrects them after its
/// main loop from per-row lists of the blocks that hold any, lane li of a weight row's lane group
/// taking entries li, li + lanes, ... of every row and the elements of each entry lowest first: the
/// same additions for a row alone or in any batch.
/// Device layout of a quantized row of c activations (rowWords c words): c / 4 words of packed int8,
/// then c / 32 scales (float32 bits), c / 32 outlier masks and c / 32 block sums (the sum of the
/// block's int8 values). Rows are quantized once by quantizeRows and staged by every group of the
/// product (stagedWords: one pad word after every 16 of int8, so the lanes' runs of 16 words fall
/// in distinct banks).
[<RequireQualifiedAccess>]
module QuantizedKernels =

    /// Threads per group of the quantizer (one group per activation row).
    [<Literal>]
    let QuantizeGroupSize = 256

    /// Words of a quantized row of <paramref name="cols"/> activations (a multiple of 32).
    let rowWords (cols: int) = cols / 4 + 3 * (cols / 32)

    /// Where a staged row's scales start: its int8 words with one pad word after every 16.
    let stagedTail (cols: int) = cols / 4 + cols / 64 + 1

    /// Words of a quantized row staged in shared memory (stagedTail, then scales, masks and sums).
    let stagedWords (cols: int) = stagedTail cols + 3 * (cols / 32)

    /// One round of warpMaxInt.
    let inline private maxRound (s: int) (distance: int) =
        let other = Warp.ShuffleXor(s, distance)
        if other > s then other else s

    /// The largest value over the warp; every lane receives it (rounds written out: ILGPU keeps a
    /// loop over the distances as a loop).
    let warpMaxInt (value: int) : int =
        let mutable s = value
        s <- maxRound s 16
        s <- maxRound s 8
        s <- maxRound s 4
        s <- maxRound s 2
        s <- maxRound s 1
        s

    /// v rounded half away from zero (the CPU's Round4), NaN to 0, for |v| within int range (the
    /// quantizer's values are at most 127.5): the conversion to int truncates toward zero in one
    /// instruction (XMath.Truncate is emulated bit by bit).
    let roundAway (v: float32) : int =
        if v <> v then 0
        else
            let t = int v
            let f = v - float32 t
            let away = if XMath.Abs f >= 0.5f then (if f > 0.0f then 1 else -1) else 0
            t + away

    /// The outlier threshold of a row: ratio times its root mean square (infinite when ratio is 0;
    /// a row holding NaN or infinity compares false against it, so it gets no outlier handling).
    /// Every thread of the group calls it (a group sum over a strided loop).
    let inline private rowThreshold (row: ArrayView<float32>) (cols: int) (ratio: float32) (shared: ArrayView<float32>) : float32 =
        if ratio > 0.0f then
            let mutable s = 0.0f
            let mutable i = Group.IdxX
            while i < cols do
                s <- s + row.[i] * row.[i]
                i <- i + Group.DimX
            let total = DeviceMath.groupSum s shared
            ratio * XMath.Sqrt(total / float32 cols)
        else System.Single.PositiveInfinity

    /// Quantizes block b of a row into its packed row q8 (rowWords cols words), one warp, lane i
    /// element i: the elements above the threshold that dominate the rest of the block leave it
    /// (their bits in the block's mask), the rest is scaled by max / 127 and rounded half away
    /// from zero, four lanes' bytes per word, and the block's int8 values summed.
    let inline private quantizeBlock (row: ArrayView<float32>) (q8: ArrayView<int>) (b: int) (cols: int) (threshold: float32) (dominance: float32) =
        let lane = Warp.LaneIdx
        let blocks = cols / 32
        let v = row.[b * 32 + lane]
        let magnitude = XMath.Abs v
        // Magnitudes compare as their bit patterns (NaN above infinity), as on the CPU.
        let bits = int (Interop.FloatAsInt(v)) &&& 0x7FFFFFFF
        let amaxBits = warpMaxInt bits
        let mutable kept = v
        let mutable keptBits = bits
        let mutable mask = 0
        if Interop.IntAsFloat(uint32 amaxBits) > threshold then
            let restBits = warpMaxInt (if magnitude <= threshold then bits else 0)
            let limit = dominance * Interop.IntAsFloat(uint32 restBits)
            let isOutlier = magnitude > threshold && magnitude >= limit
            mask <- DeviceIntrinsics.ballot (if isOutlier then 1 else 0)
            if isOutlier then
                kept <- 0.0f
                keptBits <- 0
        let amax = Interop.IntAsFloat(uint32 (warpMaxInt keptBits))
        let d = amax / 127.0f
        let inv = 1.0f / d
        let id = if d > 0.0f && not (XMath.IsInfinity inv) && inv = inv then inv else 0.0f
        let q = roundAway (kept * id)
        // Four lanes' bytes per word: lane 4w gathers lanes 4w .. 4w + 3.
        let byte = q &&& 0xFF
        let b1 = Warp.Shuffle(byte, lane + 1)
        let b2 = Warp.Shuffle(byte, lane + 2)
        let b3 = Warp.Shuffle(byte, lane + 3)
        if lane &&& 3 = 0 then
            q8.[b * 8 + lane / 4] <- byte ||| (b1 <<< 8) ||| (b2 <<< 16) ||| (b3 <<< 24)
        let mutable sum = q
        sum <- sum + Warp.ShuffleXor(sum, 16)
        sum <- sum + Warp.ShuffleXor(sum, 8)
        sum <- sum + Warp.ShuffleXor(sum, 4)
        sum <- sum + Warp.ShuffleXor(sum, 2)
        sum <- sum + Warp.ShuffleXor(sum, 1)
        if lane = 0 then
            q8.[cols / 4 + b] <- int (Interop.FloatAsInt d)
            q8.[cols / 4 + blocks + b] <- mask
            q8.[cols / 4 + 2 * blocks + b] <- sum

    /// Quantizes rows Grid.IdxY of x (cols values, a multiple of 32, rows xStride apart) into packed
    /// rows (see the module). Groups of QuantizeGroupSize threads, Grid.DimX of them per row: each
    /// computes the row's threshold, then warp k of group g takes blocks (g * 8 + k), stepping by
    /// 8 * Grid.DimX.
    let quantizeRows (packed: ArrayView<int>) (x: ArrayView<float32>) (cols: int) (xStride: int) (ratio: float32) (dominance: float32) =
        let t = Grid.IdxY
        let row = x.SubView(int64 t * int64 xStride, int64 cols)
        let q8 = packed.SubView(int64 t * int64 (rowWords cols), int64 (rowWords cols))
        let shared = SharedMemory.Allocate<float32>(32)
        let threshold = rowThreshold row cols ratio shared
        let warps = Group.DimX / 32
        let mutable b = Grid.IdxX * warps + Warp.WarpIdx
        while b < cols / 32 do
            quantizeBlock row q8 b cols threshold dominance
            b <- b + Grid.DimX * warps

    /// Activation rows one pass of the product takes: each weight word loaded serves all of them.
    [<Literal>]
    let RowsPerPass = 4

    /// Weight formats of the products (the format argument of product, shared, fromGlobal,
    /// outlierEntry, loadChunk and chunkTerm).
    [<Literal>]
    let FormatQ8_0 = 0
    [<Literal>]
    let FormatQ4_K = 1
    [<Literal>]
    let FormatQ6_K = 2

    /// Quantized rows as a product reads them: row j at j * Stride words of X, its int8 word k at
    /// k + k / 16 when Staged (stagedWords) and k otherwise (then loaded through the read-only path
    /// from Address, X's device address), its scales from Tail, then its masks and its sums
    /// (Blocks words each).
    [<Struct>]
    type private Rows =
        { X: ArrayView<int>
          Address: int64
          Stride: int
          Tail: int
          Blocks: int
          Staged: bool }

    /// Where int8 word k of row j starts, for k a multiple of 16 (words k .. k + 15 follow it).
    let inline private int8Run (v: Rows) (j: int) (k: int) =
        j * v.Stride + (if v.Staged then k + (k >>> 4) else k)

    /// Word i of the run at index at (int8Run).
    let inline private runWord (v: Rows) (at: int) (i: int) =
        if v.Staged then v.X.[at + i] else DeviceIntrinsics.loadReadOnly (v.Address + 4L * int64 (at + i))

    let inline private scaleOf (v: Rows) (j: int) (b: int) =
        Interop.IntAsFloat(uint32 v.X.[j * v.Stride + v.Tail + b])

    let inline private maskOf (v: Rows) (j: int) (b: int) =
        uint32 v.X.[j * v.Stride + v.Tail + v.Blocks + b]

    let inline private sumOf (v: Rows) (j: int) (b: int) =
        v.X.[j * v.Stride + v.Tail + 2 * v.Blocks + b]

    /// Words of a pass's outlier lists: per row, the count then the indices of the blocks holding
    /// outliers, in block order.
    let listWords (cols: int) = RowsPerPass * (cols / 32 + 1)

    /// Builds the outlier lists of rows [0, n) of a pass into lists (listWords cols): warp k takes
    /// rows k, k + warps, ..., 32 blocks at a time, compacting the blocks whose mask is not zero by
    /// a ballot and a population count (block order kept). The group synchronizes before the lists
    /// are read.
    let inline private buildOutlierLists (v: Rows) (lists: ArrayView<int>) (n: int) =
        let blocks = v.Blocks
        let lane = Warp.LaneIdx
        let mutable j = Warp.WarpIdx
        while j < n do
            let list = j * (blocks + 1)
            let below = (1 <<< lane) - 1
            let mutable count = 0
            let mutable first = 0
            while first < blocks do
                let b = first + lane
                let has = if b < blocks && maskOf v j b <> 0u then 1 else 0
                let bits = DeviceIntrinsics.ballot has
                if has <> 0 then lists.[list + 1 + count + IntrinsicMath.PopCount(bits &&& below)] <- b
                count <- count + IntrinsicMath.PopCount bits
                first <- first + 32
            if lane = 0 then lists.[list] <- count
            j <- j + Group.DimX / 32
        Group.Barrier()

    /// The value of element e (0 to 31) of activation block b in a Q4_K weight row (wr: its words,
    /// QuantLayouts), given the block's d * scale and dmin * min: block b is sub-block s = b mod 8
    /// of super-block b / 8, its elements the low (s even) or high nibbles of quant bytes
    /// 32 (s / 2) .. + 31: d * scale * q - dmin * min.
    let inline private elementQ4_K (wr: ArrayView<int>) (b: int) (e: int) (scale: float32) (offset: float32) : float32 =
        let s = b &&& 7
        let qs = QuantLayouts.Q4SuperBlockWords * (b >>> 3) + 8 * (s >>> 1)
        let q = (uint32 wr.[qs + (e >>> 2)] >>> (8 * (e &&& 3) + 4 * (s &&& 1))) &&& 0xFu
        scale * float32 (int q) - offset

    /// d * scale and dmin * min of activation block b (sub-block s = b mod 8 of super-block b / 8)
    /// in a Q4_K weight row (wr: its words).
    let inline private scalesQ4_K (wr: ArrayView<int>) (b: int) : struct (float32 * float32) =
        let header = QuantLayouts.q4Header (b >>> 3)
        let s = b &&& 7
        let dm = uint32 wr.[header]
        let struct (scales, mins) = QuantLayouts.q4Scales (uint32 wr.[header + 1]) (uint32 wr.[header + 2]) (uint32 wr.[header + 3]) (s >>> 1)
        let shift = 8 * (s &&& 1)
        let sc = (scales >>> shift) &&& 0xFFu
        let mn = (mins >>> shift) &&& 0xFFu
        struct (DeviceMath.halfToFloat dm * float32 (int sc), DeviceMath.halfToFloat (dm >>> 16) * float32 (int mn))

    /// The value of element e (0 to 31) of activation block b in a Q6_K weight row of superBlocks
    /// (wr: its words, QuantLayouts): block b is quarter k mod 4 of half k / 4 of super-block b / 8
    /// (k = b mod 8), its element e element i = 32 (k mod 4) + e of the half: the low (i < 64) or
    /// high nibble of ql byte 64h + (i mod 64) with bits 2 (i / 32) .. + 1 of qh byte 32h + e above
    /// them, d * scale_(8h + i / 16) * (q - 32).
    let inline private elementQ6_K (wr: ArrayView<int>) (superBlocks: int) (b: int) (e: int) : float32 =
        let sb = b >>> 3
        let k = b &&& 7
        let h = k >>> 2
        let quarter = k &&& 3
        let i = 32 * quarter + e
        let qlByte = 64 * h + (i &&& 63)
        let qhByte = 32 * h + e
        let low = (uint32 wr.[32 * sb + (qlByte >>> 2)] >>> (8 * (qlByte &&& 3) + 4 * (quarter >>> 1))) &&& 0xFu
        let high = (uint32 wr.[32 * superBlocks + 16 * sb + (qhByte >>> 2)] >>> (8 * (qhByte &&& 3) + 2 * quarter)) &&& 3u
        let scale = 8 * h + 2 * quarter + (e >>> 4)
        let sc = int (uint32 wr.[48 * superBlocks + 4 * sb + (scale >>> 2)] <<< (24 - 8 * (scale &&& 3))) >>> 24
        let d = DeviceMath.halfToFloat (uint32 wr.[52 * superBlocks + (sb >>> 1)] >>> (16 * (sb &&& 1)))
        d * float32 (sc * (int (low ||| (high <<< 4)) - 32))

    /// The value of element e of activation block b in a Q8_0 weight row of blocks (wr: its words,
    /// QuantLayouts): d * q.
    let inline private elementQ8_0 (wr: ArrayView<int>) (blocks: int) (b: int) (e: int) : float32 =
        let q = wr.[QuantLayouts.q8ScaleWords blocks + 8 * b + (e >>> 2)]
        DeviceMath.halfToFloat (QuantLayouts.q8Scale (uint32 wr.[b >>> 1]) b) * float32 ((q <<< (24 - 8 * (e &&& 3))) >>> 24)

    /// Entry i of activation row j's outlier list (count entries) for this lane, against weight
    /// row wr of the format (its words): adds to the row's accumulator a each element of the
    /// entry's block in the mask, lowest first, times its float activation (ox at o: the row's
    /// floats). The first element's loads are unconditional (an entry past the count reads block 0
    /// and element 0 and its term is not added), so the rows of a pass issue theirs side by side;
    /// any further elements follow in rounds uniform over the warp. Which terms a row adds, and in
    /// which order, follows from its own list and masks alone.
    let inline private outlierEntry (format: int) (wr: ArrayView<int>) (v: Rows) (lists: ArrayView<int>) (ox: ArrayView<float32>)
                                    (o: int64) (j: int) (i: uint32) (count: uint32) (a: float32) : float32 =
        // Entry indices, counts and masks are unsigned: the F# compiler reuses an int local slot
        // across disjoint scopes, and dp4a's inline assembly takes the address of one (PTX local).
        let has = i < count
        let b = if has then lists.[j * (v.Blocks + 1) + 1 + int i] else 0
        let mask = maskOf v j b
        let mutable m = if has then mask else 0u
        let at = o + int64 (b * 32)
        // TrailingZeroCount of an empty mask is 32: element 0 stands in.
        let e = IntrinsicMath.TrailingZeroCount m &&& 31
        let value = ox.[at + int64 e]
        let mutable ra = a
        let superBlocks = v.Blocks / 8
        if format = FormatQ4_K then
            let struct (scale, offset) = scalesQ4_K wr b
            let t = elementQ4_K wr b e scale offset * value
            ra <- if m <> 0u then ra + t else ra
            m <- m &&& (m - 1u)
            while DeviceIntrinsics.ballot (if m <> 0u then 1 else 0) <> 0 do
                if m <> 0u then
                    let f = IntrinsicMath.TrailingZeroCount m
                    ra <- ra + elementQ4_K wr b f scale offset * ox.[at + int64 f]
                    m <- m &&& (m - 1u)
        else
            let t = (if format = FormatQ6_K then elementQ6_K wr superBlocks b e else elementQ8_0 wr v.Blocks b e) * value
            ra <- if m <> 0u then ra + t else ra
            m <- m &&& (m - 1u)
            while DeviceIntrinsics.ballot (if m <> 0u then 1 else 0) <> 0 do
                if m <> 0u then
                    let f = IntrinsicMath.TrailingZeroCount m
                    let weight = if format = FormatQ6_K then elementQ6_K wr superBlocks b f else elementQ8_0 wr v.Blocks b f
                    ra <- ra + weight * ox.[at + int64 f]
                    m <- m &&& (m - 1u)
        ra

    /// Lanes that share one weight row in the products, for rows of cols columns: of 32, 16 and 8,
    /// the one whose turns over the row's chunks of 64 weights leave the fewest lanes idle (the
    /// larger on a tie). The warp's 32 lanes take 32 / lanesPerRow weight rows side by side; a row's
    /// sum is the tree over its lanes, so a row gives the same bits in every product of that width.
    let lanesPerRow (cols: int) =
        let chunks = (cols / 32 + 1) / 2
        let idle (lanes: int) = (chunks + lanes - 1) / lanes * lanes - chunks
        let mutable best = 32
        if idle 16 < idle best then best <- 16
        if idle 8 < idle best then best <- 8
        best

    /// The sum of value over the lanes of this lane's group of <paramref name="lanes"/> (a power of
    /// two up to 32, groups aligned), every lane of the group receiving it: pairs at distance
    /// lanes / 2, ..., 2, 1 (rounds written out, the larger skipped for a smaller group).
    let inline private groupSum (lanes: int) (value: float32) : float32 =
        let mutable v = value
        if lanes > 16 then v <- v + Warp.ShuffleXor(v, 16)
        if lanes > 8 then v <- v + Warp.ShuffleXor(v, 8)
        v <- v + Warp.ShuffleXor(v, 4)
        v <- v + Warp.ShuffleXor(v, 2)
        v <- v + Warp.ShuffleXor(v, 1)
        v

    /// The outlier count of activation row j of a pass (0 for rows past n).
    let inline private outlierCount (lists: ArrayView<int>) (j: int) (n: int) (blocks: int) : uint32 =
        if j < n then uint32 lists.[j * (blocks + 1)] else 0u

    /// One chunk of one weight row for this lane: the 64 weights against activation blocks 2c and
    /// 2c + 1 (low and high), as sixteen words of int8 lanes (W0 .. W7 the low block's, W8 .. W15
    /// the high block's) and the factors of their terms. Q8_0: the int8 quants, A and B the
    /// blocks' scales (B 0 when the row's block count is odd and the chunk is its last). Q4_K: the
    /// nibbles of sub-blocks 2p and 2p + 1, A and B d * scale of each, C and D dmin * min. Q6_K: the
    /// quants less 32 as signed bytes, A the super-block's d, S the four 16-element scales (signed
    /// bytes 0 to 3: the low block's two, then the high block's).
    [<Struct>]
    type private Chunk =
        { W0: int
          W1: int
          W2: int
          W3: int
          W4: int
          W5: int
          W6: int
          W7: int
          W8: int
          W9: int
          W10: int
          W11: int
          W12: int
          W13: int
          W14: int
          W15: int
          A: float32
          B: float32
          C: float32
          D: float32
          S: int
          High: bool }

    /// Q6_K quants q in 0 .. 63, four per word, as the signed bytes q - 32: flipping bit 5 gives
    /// q - 32 for q >= 32, and for q < 32 the bits 6 and 7 that make it negative are added from it
    /// (0x20 * 6 = 0xC0: no carry crosses a byte).
    let inline private centered (q: uint32) : int =
        let t = q ^^^ 0x20202020u
        int (t ||| ((t &&& 0x20202020u) * 6u))

    /// Loads chunk c of a weight row of the format (wr: its words; its quants as Quads of w4 from
    /// rowQuad, QuantLayouts) for a row of blocks activation blocks: the quants as 16-byte loads,
    /// the scales as words.
    let inline private loadChunk (format: int) (wr: ArrayView<int>) (w4: ArrayView<Quad>) (rowQuad: int64) (c: int) (blocks: int) : Chunk =
        if format = FormatQ4_K then
            let sb = c >>> 2
            let p = c &&& 3
            let header = QuantLayouts.q4Header sb
            let dm = uint32 wr.[header]
            let d = DeviceMath.halfToFloat dm
            let dmin = DeviceMath.halfToFloat (dm >>> 16)
            let struct (scales, mins) = QuantLayouts.q4Scales (uint32 wr.[header + 1]) (uint32 wr.[header + 2]) (uint32 wr.[header + 3]) p
            let first = rowQuad + int64 (QuantLayouts.Q4SuperBlockWords / 4 * sb + 2 * p)
            let u = w4.[first]
            let v = w4.[first + 1L]
            let m = 0x0F0F0F0F
            { W0 = u.A &&& m; W1 = u.B &&& m; W2 = u.C &&& m; W3 = u.D &&& m
              W4 = v.A &&& m; W5 = v.B &&& m; W6 = v.C &&& m; W7 = v.D &&& m
              W8 = (u.A >>> 4) &&& m; W9 = (u.B >>> 4) &&& m; W10 = (u.C >>> 4) &&& m; W11 = (u.D >>> 4) &&& m
              W12 = (v.A >>> 4) &&& m; W13 = (v.B >>> 4) &&& m; W14 = (v.C >>> 4) &&& m; W15 = (v.D >>> 4) &&& m
              A = d * float32 (int (scales &&& 0xFFu))
              B = d * float32 (int ((scales >>> 8) &&& 0xFFu))
              C = dmin * float32 (int (mins &&& 0xFFu))
              D = dmin * float32 (int ((mins >>> 8) &&& 0xFFu))
              S = 0
              High = true }
        elif format = FormatQ6_K then
            // Chunk k = c mod 4 of super-block sb: half h = k / 2, quarters 2 (k mod 2) and
            // 2 (k mod 2) + 1 of it, from the low (k even) or high nibbles of ql bytes 64h .. + 63,
            // the bits 4 (k mod 2) .. + 1 (low quarter) and + 2 .. + 3 (high) of qh bytes
            // 32h .. + 31 above them, and the scale bytes 8h + 4 (k mod 2) .. + 3 (one word).
            let superBlocks = blocks / 8
            let sb = c >>> 2
            let k = c &&& 3
            let h = k >>> 1
            let nibble = 4 * (k &&& 1)
            let shift = 4 * (k &&& 1)
            let ql = rowQuad + int64 (8 * sb + 4 * h)
            let qh = rowQuad + int64 (8 * superBlocks + 4 * sb + 2 * h)
            let l0 = w4.[ql]
            let l1 = w4.[ql + 1L]
            let l2 = w4.[ql + 2L]
            let l3 = w4.[ql + 3L]
            let g0 = w4.[qh]
            let g1 = w4.[qh + 1L]
            let inline quant (low: int) (high: int) (bits: int) =
                centered ((((uint32 low) >>> nibble) &&& 0x0F0F0F0Fu) ||| ((((uint32 high) >>> bits) &&& 0x03030303u) <<< 4))
            { W0 = quant l0.A g0.A shift; W1 = quant l0.B g0.B shift
              W2 = quant l0.C g0.C shift; W3 = quant l0.D g0.D shift
              W4 = quant l1.A g1.A shift; W5 = quant l1.B g1.B shift
              W6 = quant l1.C g1.C shift; W7 = quant l1.D g1.D shift
              W8 = quant l2.A g0.A (shift + 2); W9 = quant l2.B g0.B (shift + 2)
              W10 = quant l2.C g0.C (shift + 2); W11 = quant l2.D g0.D (shift + 2)
              W12 = quant l3.A g1.A (shift + 2); W13 = quant l3.B g1.B (shift + 2)
              W14 = quant l3.C g1.C (shift + 2); W15 = quant l3.D g1.D (shift + 2)
              A = DeviceMath.halfToFloat (uint32 wr.[52 * superBlocks + (sb >>> 1)] >>> (16 * (sb &&& 1)))
              B = 0.0f
              C = 0.0f
              D = 0.0f
              S = wr.[48 * superBlocks + 4 * sb + 2 * h + (k &&& 1)]
              High = true }
        else
            // Blocks 2c and 2c + 1: their scales in word c, their int8 in quads 4c .. 4c + 3 of
            // the quant region (the high block's are not read when it is missing).
            let high = 2 * c + 1 < blocks
            let quants = rowQuad + int64 (QuantLayouts.q8ScaleWords blocks / 4 + 4 * c)
            let u0 = w4.[quants]
            let u1 = w4.[quants + 1L]
            let h0 = if high then w4.[quants + 2L] else u0
            let h1 = if high then w4.[quants + 3L] else u1
            let scales = uint32 wr.[c]
            { W0 = u0.A; W1 = u0.B; W2 = u0.C; W3 = u0.D
              W4 = u1.A; W5 = u1.B; W6 = u1.C; W7 = u1.D
              W8 = h0.A; W9 = h0.B; W10 = h0.C; W11 = h0.D
              W12 = h1.A; W13 = h1.B; W14 = h1.C; W15 = h1.D
              A = DeviceMath.halfToFloat scales
              B = DeviceMath.halfToFloat (scales >>> 16)
              C = 0.0f
              D = 0.0f
              S = 0
              High = high }

    /// The signed byte i (0 to 3) of word s.
    let inline private signedByte (s: int) (i: int) = (s <<< (24 - 8 * i)) >>> 24

    /// acc plus chunk c's term for activation row j (v): the integer dots of its blocks over 32
    /// elements each (dp4a, exact), then the float update. Q8_0: d_x * (d * dot) per block. Q4_K:
    /// d_x * (d * scale * dot - dmin * min * sum(x)) per block (the sums written by the quantizer).
    /// Q6_K: d * (d_x,low * float(low) + d_x,high * float(high)) per chunk, each block's integer the
    /// scale_a * dot_a + scale_b * dot_b of its two 16-element halves (below 2^24: exact). A Q8_0
    /// chunk without its high block adds the low one's term alone.
    let inline private chunkTerm (format: int) (w: Chunk) (v: Rows) (j: int) (c: int) (acc: float32) : float32 =
        let lo = 2 * c
        let at = int8Run v j (16 * c)
        let dp a b c = DeviceIntrinsics.dp4a a b c
        let x0, x1, x2, x3 = runWord v at 0, runWord v at 1, runWord v at 2, runWord v at 3
        let x4, x5, x6, x7 = runWord v at 4, runWord v at 5, runWord v at 6, runWord v at 7
        let dxl = scaleOf v j lo
        // The high block's dot, its eight words loaded here (a Q8_0 chunk without its high block
        // loads none).
        let inline highDot () =
            let y0, y1, y2, y3 = runWord v at 8, runWord v at 9, runWord v at 10, runWord v at 11
            let y4, y5, y6, y7 = runWord v at 12, runWord v at 13, runWord v at 14, runWord v at 15
            dp w.W15 y7 (dp w.W14 y6 (dp w.W13 y5 (dp w.W12 y4 (dp w.W11 y3 (dp w.W10 y2 (dp w.W9 y1 (dp w.W8 y0 0)))))))
        if format = FormatQ6_K then
            let dxh = scaleOf v j (lo + 1)
            let y0, y1, y2, y3 = runWord v at 8, runWord v at 9, runWord v at 10, runWord v at 11
            let y4, y5, y6, y7 = runWord v at 12, runWord v at 13, runWord v at 14, runWord v at 15
            let la = dp w.W3 x3 (dp w.W2 x2 (dp w.W1 x1 (dp w.W0 x0 0)))
            let lb = dp w.W7 x7 (dp w.W6 x6 (dp w.W5 x5 (dp w.W4 x4 0)))
            let ha = dp w.W11 y3 (dp w.W10 y2 (dp w.W9 y1 (dp w.W8 y0 0)))
            let hb = dp w.W15 y7 (dp w.W14 y6 (dp w.W13 y5 (dp w.W12 y4 0)))
            let low = signedByte w.S 0 * la + signedByte w.S 1 * lb
            let high = signedByte w.S 2 * ha + signedByte w.S 3 * hb
            acc + w.A * (dxl * float32 low + dxh * float32 high)
        else
            let dl = dp w.W7 x7 (dp w.W6 x6 (dp w.W5 x5 (dp w.W4 x4 (dp w.W3 x3 (dp w.W2 x2 (dp w.W1 x1 (dp w.W0 x0 0)))))))
            if format = FormatQ4_K then
                let dxh = scaleOf v j (lo + 1)
                let dh = highDot ()
                acc + dxl * (w.A * float32 dl - w.C * float32 (sumOf v j lo))
                + dxh * (w.B * float32 dh - w.D * float32 (sumOf v j (lo + 1)))
            else
                let low = acc + dxl * (w.A * float32 dl)
                // The high block of a row's last chunk may be missing: neither its weights nor its
                // activations are read.
                if w.High then low + scaleOf v j (lo + 1) * (w.B * float32 (highDot ())) else low

    /// Weight rows of the format dotted with n (1 to RowsPerPass) quantized activation rows from row
    /// t0 (v: their rows; lists: their outlier lists; ox: the float rows where outliers are read,
    /// row 0 of the pass at oBase and oStride apart). A group of lanesPerRow lanes per weight row,
    /// the warps over the rows in a grid-stride loop (w: the weights' words, w4 the same as Quads);
    /// lane li of a group takes chunks li, li + lanes, ... of 64 weights (two activation blocks:
    /// Chunk), its quants loaded once as 16-byte vectors and used by every row of the pass,
    /// each block's integer dot exact and one float update per block (chunkTerm); then the rows'
    /// outlier lists (outlierEntry) and each row's sum over the group (groupSum). Each row has an
    /// accumulator of its own that goes through the same operations in the same order whatever the
    /// other rows are (the branches on n are uniform over the group), so a row gives the same bits
    /// alone or in any batch.
    let inline private product (format: int) (output: ArrayView<float32>) (w: ArrayView<int>) (w4: ArrayView<Quad>) (v: Rows) (lists: ArrayView<int>)
                               (ox: ArrayView<float32>) (oBase: int64) (oStride: int) (rows: int) (cols: int) (n: int) (t0: int) (outStride: int) =
        let blocks = cols / 32
        let rowWeights =
            if format = FormatQ8_0 then QuantLayouts.q8RowWords blocks
            elif format = FormatQ4_K then QuantLayouts.q4RowWords (cols / 256)
            else QuantLayouts.q6RowWords (cols / 256)
        let chunks = (blocks + 1) / 2
        // The warp's lanes in groups of `lanes`, one weight row each (lanesPerRow); lane li of its
        // group. A group past the last row repeats it and writes nothing.
        let lanes = lanesPerRow cols
        let perWarp = 32 / lanes
        let lane = Warp.LaneIdx
        let li = lane &&& (lanes - 1)
        let slot = lane / lanes
        let warps = Group.DimX / 32
        let mutable first = (Grid.IdxX * warps + Warp.WarpIdx) * perWarp
        let stride = Grid.DimX * warps * perWarp
        while first < rows do
            let r = min (first + slot) (rows - 1)
            let wr = w.SubView(int64 r * int64 rowWeights, int64 rowWeights)
            let rowQuad = int64 r * int64 (rowWeights / 4)
            let mutable a0 = 0.0f
            let mutable a1 = 0.0f
            let mutable a2 = 0.0f
            let mutable a3 = 0.0f
            let mutable c = li
            while c < chunks do
                let chunk = loadChunk format wr w4 rowQuad c blocks
                a0 <- chunkTerm format chunk v 0 c a0
                if n > 1 then a1 <- chunkTerm format chunk v 1 c a1
                if n > 2 then a2 <- chunkTerm format chunk v 2 c a2
                if n > 3 then a3 <- chunkTerm format chunk v 3 c a3
                c <- c + lanes
            // The outlier lists, lane li of a row's group taking entries li, li + lanes, ... of every
            // activation row (outlierEntry).
            let c0 = outlierCount lists 0 n blocks
            let c1 = outlierCount lists 1 n blocks
            let c2 = outlierCount lists 2 n blocks
            let c3 = outlierCount lists 3 n blocks
            let most = max (max c0 c1) (max c2 c3)
            // Rounds of `lanes` entries, uniform over the warp (the reductions after them need every
            // lane).
            let mutable i0 = 0u
            while i0 < most do
                let i = i0 + uint32 li
                a0 <- outlierEntry format wr v lists ox oBase 0 i c0 a0
                if n > 1 then a1 <- outlierEntry format wr v lists ox (oBase + int64 oStride) 1 i c1 a1
                if n > 2 then a2 <- outlierEntry format wr v lists ox (oBase + 2L * int64 oStride) 2 i c2 a2
                if n > 3 then a3 <- outlierEntry format wr v lists ox (oBase + 3L * int64 oStride) 3 i c3 a3
                i0 <- i0 + uint32 lanes
            // Each activation row's sum over the group, written by the group's first lane.
            let writes = li = 0 && first + slot < rows
            let at = int64 t0 * int64 outStride + int64 r
            let s0 = groupSum lanes a0
            if writes then output.[at] <- s0
            if n > 1 then
                let s1 = groupSum lanes a1
                if writes then output.[at + int64 outStride] <- s1
            if n > 2 then
                let s2 = groupSum lanes a2
                if writes then output.[at + 2L * int64 outStride] <- s2
            if n > 3 then
                let s3 = groupSum lanes a3
                if writes then output.[at + 3L * int64 outStride] <- s3
            first <- first + stride

    /// Products of activation rows [passRows * Grid.IdxY, + passRows) of activationRows (passRows
    /// at most RowsPerPass: as many as the device's shared memory per group stages; the packed
    /// rows' device address is unused), the group first staging their quantized rows
    /// (quantizeRows) in dynamic shared memory (n = min(activationRows - first, passRows) rows of
    /// stagedWords cols words, then the outlier lists, listWords cols). Which rows share a pass
    /// changes no row's bits.
    let inline private shared (format: int) (single: bool) (output: ArrayView<float32>) (packed: ArrayView<int>) (_packedAddress: int64) (x: ArrayView<float32>) (xStride: int) (w: ArrayView<int>)
                              (w4: ArrayView<Quad>) (rows: int) (cols: int) (activationRows: int) (passRows: int) (outStride: int) =
        let t0 = Grid.IdxY * passRows
        let n = if single then 1 else min passRows (activationRows - t0)
        let words = rowWords cols
        let quarter = cols / 4
        let staged = stagedWords cols
        let tail = stagedTail cols
        let source = packed.SubView(int64 t0 * int64 words, int64 n * int64 words)
        let xs = SharedMemory.GetDynamic<int>()
        let mutable i = Group.IdxX
        while i < n * words do
            let j = i / words
            let k = i - j * words
            xs.[j * staged + (if k < quarter then k + (k >>> 4) else tail + k - quarter)] <- source.[i]
            i <- i + Group.DimX
        Group.Barrier()
        let v = { X = xs; Address = 0L; Stride = staged; Tail = tail; Blocks = cols / 32; Staged = true }
        let lists = xs.SubView(int64 (n * staged), int64 (listWords cols))
        buildOutlierLists v lists n
        product format output w w4 v lists x (int64 t0 * int64 xStride) xStride rows cols n t0 outStride

    /// Same as shared reading the quantized rows from global memory (rows longer than the device's
    /// shared memory per group can stage), their int8 words through the read-only path from
    /// packedAddress (the device address of packed); only the outlier lists are in dynamic shared
    /// memory (listWords cols words).
    let inline private fromGlobal (format: int) (single: bool) (output: ArrayView<float32>) (packed: ArrayView<int>) (packedAddress: int64) (x: ArrayView<float32>) (xStride: int) (w: ArrayView<int>)
                                  (w4: ArrayView<Quad>) (rows: int) (cols: int) (activationRows: int) (passRows: int) (outStride: int) =
        let t0 = Grid.IdxY * passRows
        let n = if single then 1 else min passRows (activationRows - t0)
        let words = rowWords cols
        let v =
            { X = packed.SubView(int64 t0 * int64 words, int64 n * int64 words)
              Address = packedAddress + 4L * int64 t0 * int64 words
              Stride = words
              Tail = cols / 4
              Blocks = cols / 32
              Staged = false }
        let lists = SharedMemory.GetDynamic<int>()
        buildOutlierLists v lists n
        product format output w w4 v lists x (int64 t0 * int64 xStride) xStride rows cols n t0 outStride

    // One kernel per format, staging and pass width: each compiles only its own product (its
    // registers alone); the single-row kernels are the same code with n = 1 constant.

    /// Q8_0 products, rows staged in shared memory (shared).
    let matVecQ8_0Shared output packed packedAddress x xStride w w4 rows cols activationRows passRows outStride =
        shared FormatQ8_0 false output packed packedAddress x xStride w w4 rows cols activationRows passRows outStride

    /// Q8_0 products, rows read from global memory (fromGlobal).
    let matVecQ8_0Global output packed packedAddress x xStride w w4 rows cols activationRows passRows outStride =
        fromGlobal FormatQ8_0 false output packed packedAddress x xStride w w4 rows cols activationRows passRows outStride

    /// Q4_K products, rows staged in shared memory (shared).
    let matVecQ4_KShared output packed packedAddress x xStride w w4 rows cols activationRows passRows outStride =
        shared FormatQ4_K false output packed packedAddress x xStride w w4 rows cols activationRows passRows outStride

    /// Q4_K products, rows read from global memory (fromGlobal).
    let matVecQ4_KGlobal output packed packedAddress x xStride w w4 rows cols activationRows passRows outStride =
        fromGlobal FormatQ4_K false output packed packedAddress x xStride w w4 rows cols activationRows passRows outStride

    /// Q6_K products, rows staged in shared memory (shared).
    let matVecQ6_KShared output packed packedAddress x xStride w w4 rows cols activationRows passRows outStride =
        shared FormatQ6_K false output packed packedAddress x xStride w w4 rows cols activationRows passRows outStride

    /// Q6_K products, rows read from global memory (fromGlobal).
    let matVecQ6_KGlobal output packed packedAddress x xStride w w4 rows cols activationRows passRows outStride =
        fromGlobal FormatQ6_K false output packed packedAddress x xStride w w4 rows cols activationRows passRows outStride

    /// matVecQ8_0Shared for one activation row.
    let matVecQ8_0Shared1 output packed packedAddress x xStride w w4 rows cols activationRows passRows outStride =
        shared FormatQ8_0 true output packed packedAddress x xStride w w4 rows cols activationRows passRows outStride

    /// matVecQ8_0Global for one activation row.
    let matVecQ8_0Global1 output packed packedAddress x xStride w w4 rows cols activationRows passRows outStride =
        fromGlobal FormatQ8_0 true output packed packedAddress x xStride w w4 rows cols activationRows passRows outStride

    /// matVecQ4_KShared for one activation row.
    let matVecQ4_KShared1 output packed packedAddress x xStride w w4 rows cols activationRows passRows outStride =
        shared FormatQ4_K true output packed packedAddress x xStride w w4 rows cols activationRows passRows outStride

    /// matVecQ4_KGlobal for one activation row.
    let matVecQ4_KGlobal1 output packed packedAddress x xStride w w4 rows cols activationRows passRows outStride =
        fromGlobal FormatQ4_K true output packed packedAddress x xStride w w4 rows cols activationRows passRows outStride

    /// matVecQ6_KShared for one activation row.
    let matVecQ6_KShared1 output packed packedAddress x xStride w w4 rows cols activationRows passRows outStride =
        shared FormatQ6_K true output packed packedAddress x xStride w w4 rows cols activationRows passRows outStride

    /// matVecQ6_KGlobal for one activation row.
    let matVecQ6_KGlobal1 output packed packedAddress x xStride w w4 rows cols activationRows passRows outStride =
        fromGlobal FormatQ6_K true output packed packedAddress x xStride w w4 rows cols activationRows passRows outStride

    // Float activations against the same chunks: the exact path of Q8_0, Q4_K and Q6_K weights.

    /// Float activation rows as a float product reads them: row j at j * Stride floats of X, its
    /// value k at k + k / 64 when Staged (floatStagedWords: one pad word after every 64, so the
    /// lanes' runs of 64 values fall in distinct banks) and k otherwise (then loaded through the
    /// read-only path from Address, X's device address).
    [<Struct>]
    type private FloatRows =
        { X: ArrayView<float32>
          Address: int64
          Stride: int
          Staged: bool }

    /// Words of a float row of <paramref name="cols"/> values staged in shared memory.
    let floatStagedWords (cols: int) = cols + cols / 64 + 1

    /// Value i (0 to 63) of chunk c of row j: index at is where the chunk's run starts.
    let inline private floatAt (v: FloatRows) (at: int) (i: int) : float32 =
        if v.Staged then v.X.[at + i]
        else Interop.IntAsFloat(uint32 (DeviceIntrinsics.loadReadOnly (v.Address + 4L * int64 (at + i))))

    /// Byte i (0 to 3) of word w as a float (signed: Q8_0's and centered Q6_K's quants; Q4_K's
    /// nibbles are below 16).
    let inline private byteFloat (w: int) (i: int) : float32 = float32 ((w <<< (24 - 8 * i)) >>> 24)

    /// acc plus the products of word w's four bytes with values i0 .. i0 + 3 of the run at at, in
    /// that order.
    let inline private wordDot (v: FloatRows) (at: int) (i0: int) (w: int) (acc: float32) : float32 =
        let mutable s = acc
        s <- s + byteFloat w 0 * floatAt v at i0
        s <- s + byteFloat w 1 * floatAt v at (i0 + 1)
        s <- s + byteFloat w 2 * floatAt v at (i0 + 2)
        s <- s + byteFloat w 3 * floatAt v at (i0 + 3)
        s

    /// (dot, sum) plus the products of word w's four bytes with values i0 .. i0 + 3 of the run at
    /// at and plus those values, each loaded once, in that order.
    let inline private wordDotSum (v: FloatRows) (at: int) (i0: int) (w: int) (struct (dot: float32, sum: float32)) : struct (float32 * float32) =
        let x0 = floatAt v at i0
        let x1 = floatAt v at (i0 + 1)
        let x2 = floatAt v at (i0 + 2)
        let x3 = floatAt v at (i0 + 3)
        let mutable d = dot
        let mutable s = sum
        d <- d + byteFloat w 0 * x0
        d <- d + byteFloat w 1 * x1
        d <- d + byteFloat w 2 * x2
        d <- d + byteFloat w 3 * x3
        s <- s + x0
        s <- s + x1
        s <- s + x2
        s <- s + x3
        struct (d, s)

    /// acc plus chunk c's term for float row j: the float dot of each block (its bytes times the
    /// values in element order), then Q8_0: d * dot per block; Q4_K: d * scale * dot - dmin * min
    /// * sum(x) per block; Q6_K: d * (the four 16-element halves' scale * dot, summed in order) per
    /// chunk. A Q8_0 chunk without its high block adds the low one's term alone.
    let inline private floatChunkTerm (format: int) (w: Chunk) (v: FloatRows) (j: int) (c: int) (acc: float32) : float32 =
        let at = j * v.Stride + (if v.Staged then 65 * c else 64 * c)
        if format = FormatQ6_K then
            let a = wordDot v at 12 w.W3 (wordDot v at 8 w.W2 (wordDot v at 4 w.W1 (wordDot v at 0 w.W0 0.0f)))
            let b = wordDot v at 28 w.W7 (wordDot v at 24 w.W6 (wordDot v at 20 w.W5 (wordDot v at 16 w.W4 0.0f)))
            let e = wordDot v at 44 w.W11 (wordDot v at 40 w.W10 (wordDot v at 36 w.W9 (wordDot v at 32 w.W8 0.0f)))
            let f = wordDot v at 60 w.W15 (wordDot v at 56 w.W14 (wordDot v at 52 w.W13 (wordDot v at 48 w.W12 0.0f)))
            let s0 = float32 (signedByte w.S 0)
            let s1 = float32 (signedByte w.S 1)
            let s2 = float32 (signedByte w.S 2)
            let s3 = float32 (signedByte w.S 3)
            acc + w.A * (((s0 * a + s1 * b) + s2 * e) + s3 * f)
        else
            if format = FormatQ4_K then
                let zero = struct (0.0f, 0.0f)
                let struct (dl, sl) =
                    wordDotSum v at 28 w.W7 (wordDotSum v at 24 w.W6 (wordDotSum v at 20 w.W5 (wordDotSum v at 16 w.W4
                        (wordDotSum v at 12 w.W3 (wordDotSum v at 8 w.W2 (wordDotSum v at 4 w.W1 (wordDotSum v at 0 w.W0 zero)))))))
                let struct (dh, sh) =
                    wordDotSum v at 60 w.W15 (wordDotSum v at 56 w.W14 (wordDotSum v at 52 w.W13 (wordDotSum v at 48 w.W12
                        (wordDotSum v at 44 w.W11 (wordDotSum v at 40 w.W10 (wordDotSum v at 36 w.W9 (wordDotSum v at 32 w.W8 zero)))))))
                acc + (w.A * dl - w.C * sl) + (w.B * dh - w.D * sh)
            else
                let lo =
                    wordDot v at 28 w.W7 (wordDot v at 24 w.W6 (wordDot v at 20 w.W5 (wordDot v at 16 w.W4
                        (wordDot v at 12 w.W3 (wordDot v at 8 w.W2 (wordDot v at 4 w.W1 (wordDot v at 0 w.W0 0.0f)))))))
                let low = acc + w.A * lo
                // The high block of a row's last chunk may be missing: its values are not read.
                if w.High then
                    let hi =
                        wordDot v at 60 w.W15 (wordDot v at 56 w.W14 (wordDot v at 52 w.W13 (wordDot v at 48 w.W12
                            (wordDot v at 44 w.W11 (wordDot v at 40 w.W10 (wordDot v at 36 w.W9 (wordDot v at 32 w.W8 0.0f)))))))
                    low + w.B * hi
                else low

    /// Weight rows of the format dotted with n (1 to RowsPerPass) float activation rows from row t0
    /// (v: their rows), as product does with int8 rows: groups of lanesPerRow lanes per weight row,
    /// lane li taking chunks li, li + lanes, ... (loadChunk, used by every row of the pass), then
    /// each row's sum over the group. Each row's accumulator goes through the same operations
    /// whatever the other rows are, so a row gives the same bits alone or in any batch.
    let inline private floatProduct (format: int) (output: ArrayView<float32>) (w: ArrayView<int>) (w4: ArrayView<Quad>) (v: FloatRows)
                                    (rows: int) (cols: int) (n: int) (t0: int) (outStride: int) =
        let blocks = cols / 32
        let rowWeights =
            if format = FormatQ8_0 then QuantLayouts.q8RowWords blocks
            elif format = FormatQ4_K then QuantLayouts.q4RowWords (cols / 256)
            else QuantLayouts.q6RowWords (cols / 256)
        let chunks = (blocks + 1) / 2
        let lanes = lanesPerRow cols
        let perWarp = 32 / lanes
        let lane = Warp.LaneIdx
        let li = lane &&& (lanes - 1)
        let slot = lane / lanes
        let warps = Group.DimX / 32
        let mutable first = (Grid.IdxX * warps + Warp.WarpIdx) * perWarp
        let stride = Grid.DimX * warps * perWarp
        while first < rows do
            let r = min (first + slot) (rows - 1)
            let wr = w.SubView(int64 r * int64 rowWeights, int64 rowWeights)
            let rowQuad = int64 r * int64 (rowWeights / 4)
            let mutable a0 = 0.0f
            let mutable a1 = 0.0f
            let mutable a2 = 0.0f
            let mutable a3 = 0.0f
            let mutable c = li
            while c < chunks do
                let chunk = loadChunk format wr w4 rowQuad c blocks
                a0 <- floatChunkTerm format chunk v 0 c a0
                if n > 1 then a1 <- floatChunkTerm format chunk v 1 c a1
                if n > 2 then a2 <- floatChunkTerm format chunk v 2 c a2
                if n > 3 then a3 <- floatChunkTerm format chunk v 3 c a3
                c <- c + lanes
            let writes = li = 0 && first + slot < rows
            let at = int64 t0 * int64 outStride + int64 r
            let s0 = groupSum lanes a0
            if writes then output.[at] <- s0
            if n > 1 then
                let s1 = groupSum lanes a1
                if writes then output.[at + int64 outStride] <- s1
            if n > 2 then
                let s2 = groupSum lanes a2
                if writes then output.[at + 2L * int64 outStride] <- s2
            if n > 3 then
                let s3 = groupSum lanes a3
                if writes then output.[at + 3L * int64 outStride] <- s3
            first <- first + stride

    /// Float products of activation rows [passRows * Grid.IdxY, + passRows) of activationRows (x
    /// rows xStride apart), the group first staging them in dynamic shared memory (passRows of
    /// floatStagedWords cols floats: as many as the device's shared memory per group holds, up to
    /// RowsPerPass; x's device address is unused).
    let inline private floatShared (format: int) (single: bool) (output: ArrayView<float32>) (x: ArrayView<float32>) (_xAddress: int64) (xStride: int)
                                   (w: ArrayView<int>) (w4: ArrayView<Quad>) (rows: int) (cols: int) (activationRows: int) (passRows: int) (outStride: int) =
        let t0 = Grid.IdxY * passRows
        let n = if single then 1 else min passRows (activationRows - t0)
        let staged = floatStagedWords cols
        let xs = SharedMemory.GetDynamic<float32>()
        let mutable i = Group.IdxX
        while i < n * cols do
            let j = i / cols
            let k = i - j * cols
            xs.[j * staged + k + (k >>> 6)] <- x.[int64 (t0 + j) * int64 xStride + int64 k]
            i <- i + Group.DimX
        Group.Barrier()
        let v = { X = xs; Address = 0L; Stride = staged; Staged = true }
        floatProduct format output w w4 v rows cols n t0 outStride

    /// Same as floatShared reading the rows from global memory through the read-only path from
    /// xAddress (rows longer than the device's shared memory per group can stage), RowsPerPass at a
    /// time.
    let inline private floatGlobal (format: int) (single: bool) (output: ArrayView<float32>) (x: ArrayView<float32>) (xAddress: int64) (xStride: int)
                                   (w: ArrayView<int>) (w4: ArrayView<Quad>) (rows: int) (cols: int) (activationRows: int) (passRows: int) (outStride: int) =
        let t0 = Grid.IdxY * passRows
        let n = if single then 1 else min passRows (activationRows - t0)
        let v = { X = x; Address = xAddress + 4L * int64 t0 * int64 xStride; Stride = xStride; Staged = false }
        floatProduct format output w w4 v rows cols n t0 outStride

    /// Q8_0 float products, rows staged in shared memory (floatShared).
    let matVecQ8_0FloatShared output x xAddress xStride w w4 rows cols activationRows passRows outStride =
        floatShared FormatQ8_0 false output x xAddress xStride w w4 rows cols activationRows passRows outStride

    /// Q8_0 float products, rows read from global memory (floatGlobal).
    let matVecQ8_0FloatGlobal output x xAddress xStride w w4 rows cols activationRows passRows outStride =
        floatGlobal FormatQ8_0 false output x xAddress xStride w w4 rows cols activationRows passRows outStride

    /// Q4_K float products, rows staged in shared memory (floatShared).
    let matVecQ4_KFloatShared output x xAddress xStride w w4 rows cols activationRows passRows outStride =
        floatShared FormatQ4_K false output x xAddress xStride w w4 rows cols activationRows passRows outStride

    /// Q4_K float products, rows read from global memory (floatGlobal).
    let matVecQ4_KFloatGlobal output x xAddress xStride w w4 rows cols activationRows passRows outStride =
        floatGlobal FormatQ4_K false output x xAddress xStride w w4 rows cols activationRows passRows outStride

    /// Q6_K float products, rows staged in shared memory (floatShared).
    let matVecQ6_KFloatShared output x xAddress xStride w w4 rows cols activationRows passRows outStride =
        floatShared FormatQ6_K false output x xAddress xStride w w4 rows cols activationRows passRows outStride

    /// Q6_K float products, rows read from global memory (floatGlobal).
    let matVecQ6_KFloatGlobal output x xAddress xStride w w4 rows cols activationRows passRows outStride =
        floatGlobal FormatQ6_K false output x xAddress xStride w w4 rows cols activationRows passRows outStride

    /// matVecQ8_0FloatShared for one activation row.
    let matVecQ8_0FloatShared1 output x xAddress xStride w w4 rows cols activationRows passRows outStride =
        floatShared FormatQ8_0 true output x xAddress xStride w w4 rows cols activationRows passRows outStride

    /// matVecQ8_0FloatGlobal for one activation row.
    let matVecQ8_0FloatGlobal1 output x xAddress xStride w w4 rows cols activationRows passRows outStride =
        floatGlobal FormatQ8_0 true output x xAddress xStride w w4 rows cols activationRows passRows outStride

    /// matVecQ4_KFloatShared for one activation row.
    let matVecQ4_KFloatShared1 output x xAddress xStride w w4 rows cols activationRows passRows outStride =
        floatShared FormatQ4_K true output x xAddress xStride w w4 rows cols activationRows passRows outStride

    /// matVecQ4_KFloatGlobal for one activation row.
    let matVecQ4_KFloatGlobal1 output x xAddress xStride w w4 rows cols activationRows passRows outStride =
        floatGlobal FormatQ4_K true output x xAddress xStride w w4 rows cols activationRows passRows outStride

    /// matVecQ6_KFloatShared for one activation row.
    let matVecQ6_KFloatShared1 output x xAddress xStride w w4 rows cols activationRows passRows outStride =
        floatShared FormatQ6_K true output x xAddress xStride w w4 rows cols activationRows passRows outStride

    /// matVecQ6_KFloatGlobal for one activation row.
    let matVecQ6_KFloatGlobal1 output x xAddress xStride w w4 rows cols activationRows passRows outStride =
        floatGlobal FormatQ6_K true output x xAddress xStride w w4 rows cols activationRows passRows outStride
