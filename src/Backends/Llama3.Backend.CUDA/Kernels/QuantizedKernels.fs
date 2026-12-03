namespace Llama3.Backend.Cuda

open ILGPU
open ILGPU.Algorithms

/// Products with int8 activations on the device, by the rule of the CPU's QuantizedActivations (its
/// threshold summed in the GPU's own order): each activation row is quantized to symmetric int8
/// blocks of 32 (scale = max|x| / 127, rounded half away from zero) with the CPU's outlier rule
/// (OutlierPolicy: an element above Ratio times the row's root mean square that dominates the rest
/// of its block leaves it, counts as zero in the integer dot and is added back times its single
/// weight in float), then weight rows are dotted against the int8 rows with dp4a
/// (DeviceIntrinsics: four signed byte products and their sum, exact in int32). Outliers are kept
/// as a mask per block, their values read from the float row; the product corrects them after its
/// main loop from per-row lists of the blocks that hold any, lane l taking entries l, l + 32, ...
/// of every row and the elements of each entry lowest first: the same additions for a row alone or
/// in any batch.
/// Device layout of a quantized row of c activations (rowWords c words): c / 4 words of packed int8,
/// then c / 32 scales (float32 bits), then c / 32 outlier masks. Rows are quantized once by
/// quantizeRows and staged by every group of the product.
[<RequireQualifiedAccess>]
module QuantizedKernels =

    /// Threads per group of the quantizer (one group per activation row).
    [<Literal>]
    let QuantizeGroupSize = 256

    /// Words of a quantized row of <paramref name="cols"/> activations (a multiple of 32).
    let rowWords (cols: int) = cols / 4 + cols / 16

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
    /// from zero, four lanes' bytes per word.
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
        if lane = 0 then
            q8.[cols / 4 + b] <- int (Interop.FloatAsInt d)
            q8.[cols / 4 + blocks + b] <- mask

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
    /// outlierEntry and the K-quant helpers productK, laneK, loadK and termK).
    [<Literal>]
    let FormatQ8_0 = 0
    [<Literal>]
    let FormatQ4_K = 1
    [<Literal>]
    let FormatQ6_K = 2

    /// Words of a Q4_K weight row's super-block of 256 (GpuLayout): [d|dmin][scales: 2 words]
    /// [mins: 2 words][qs: 32 words]. Activation block b (32 elements) is sub-block s = b mod 8 of
    /// super-block b / 8, its elements the low (s even) or high nibbles of qs bytes 32 (s / 2) ..
    /// + 31: d * scale_s * q - dmin * min_s.
    [<Literal>]
    let SuperBlockWordsQ4_K = 37

    /// Words of a Q6_K weight row's super-block of 256 (GpuLayout): [ql: 32 words][qh: 16 words]
    /// [scales: 4 words, 16 signed bytes][d (low half)]. Half h (elements 128h ..) holds ql bytes
    /// 64h .. + 63 and qh bytes 32h .. + 31; its element i (0 to 127) is the low (i < 64) or high
    /// nibble of ql byte 64h + (i mod 64) with bits 2 (i / 32) .. + 1 of qh byte 32h + (i mod 32)
    /// above them: q in 0 .. 63, the value d * scale_(8h + i / 16) * (q - 32).
    [<Literal>]
    let SuperBlockWordsQ6_K = 53

    /// Words of a super-block of the K-quant format (FormatQ4_K, FormatQ6_K).
    let inline private superBlockWords (format: int) =
        if format = FormatQ6_K then SuperBlockWordsQ6_K else SuperBlockWordsQ4_K

    /// One block of one activation row for this lane (see productQ8_0): acc + float(dp4a(q, x word))
    /// * d_w * d_x. xi: the activation word, si: the block's scale word.
    let inline private term (q: int) (dw: float32) (x: ArrayView<int>) (xi: int) (si: int) (acc: float32) : float32 =
        let p = DeviceIntrinsics.dp4a q x.[xi] 0
        acc + float32 p * (dw * Interop.IntAsFloat(uint32 x.[si]))

    /// Words of a pass's outlier lists: per row, the count then the indices of the blocks holding
    /// outliers, in block order.
    let listWords (cols: int) = RowsPerPass * (cols / 32 + 1)

    /// Builds the outlier lists of rows [0, n) of a pass (x: their packed rows, words apart) into
    /// lists (listWords cols): warp k takes rows k, k + warps, ..., 32 blocks at a time, compacting
    /// the blocks whose mask is not zero by a ballot and a population count (block order kept).
    /// The group synchronizes before the lists are read.
    let inline private buildOutlierLists (x: ArrayView<int>) (lists: ArrayView<int>) (n: int) (cols: int) =
        let blocks = cols / 32
        let words = rowWords cols
        let lane = Warp.LaneIdx
        let mutable j = Warp.WarpIdx
        while j < n do
            let list = j * (blocks + 1)
            let masks = j * words + cols / 4 + blocks
            let below = (1 <<< lane) - 1
            let mutable count = 0
            let mutable first = 0
            while first < blocks do
                let b = first + lane
                let has = if b < blocks && x.[masks + b] <> 0 then 1 else 0
                let bits = DeviceIntrinsics.ballot has
                if has <> 0 then lists.[list + 1 + count + IntrinsicMath.PopCount(bits &&& below)] <- b
                count <- count + IntrinsicMath.PopCount bits
                first <- first + 32
            if lane = 0 then lists.[list] <- count
            j <- j + Group.DimX / 32
        Group.Barrier()

    /// The value of element e (0 to 31) of activation block b in a Q4_K weight row (wr: its
    /// words), given the block's d * scale and dmin * min: d * scale * q - dmin * min.
    let inline private elementQ4_K (wr: ArrayView<int>) (b: int) (e: int) (scale: float32) (offset: float32) : float32 =
        let s = b &&& 7
        let qs = (b >>> 3) * SuperBlockWordsQ4_K + 5 + 8 * (s >>> 1)
        let q = (uint32 wr.[qs + (e >>> 2)] >>> (8 * (e &&& 3) + 4 * (s &&& 1))) &&& 0xFu
        scale * float32 (int q) - offset

    /// d * scale and dmin * min of activation block b (sub-block s = b mod 8 of super-block b / 8)
    /// in a Q4_K weight row (wr: its words).
    let inline private scalesQ4_K (wr: ArrayView<int>) (b: int) : struct (float32 * float32) =
        let sb = (b >>> 3) * SuperBlockWordsQ4_K
        let s = b &&& 7
        let dm = uint32 wr.[sb]
        let shift = 8 * (s &&& 3)
        let sc = (uint32 wr.[sb + 1 + (s >>> 2)] >>> shift) &&& 0xFFu
        let mn = (uint32 wr.[sb + 3 + (s >>> 2)] >>> shift) &&& 0xFFu
        struct (DeviceMath.halfToFloat dm * float32 (int sc), DeviceMath.halfToFloat (dm >>> 16) * float32 (int mn))

    /// The value of element e (0 to 31) of activation block b in a Q6_K weight row (wr: its words):
    /// block b is quarter k mod 4 of half k / 4 of super-block b / 8 (k = b mod 8), so its element e
    /// is element i = 32 (k mod 4) + e of the half (SuperBlockWordsQ6_K).
    let inline private elementQ6_K (wr: ArrayView<int>) (b: int) (e: int) : float32 =
        let sb = (b >>> 3) * SuperBlockWordsQ6_K
        let k = b &&& 7
        let h = k >>> 2
        let quarter = k &&& 3
        let i = 32 * quarter + e
        let qlByte = 64 * h + (i &&& 63)
        let qhByte = 32 * h + e
        let low = (uint32 wr.[sb + (qlByte >>> 2)] >>> (8 * (qlByte &&& 3) + 4 * (quarter >>> 1))) &&& 0xFu
        let high = (uint32 wr.[sb + 32 + (qhByte >>> 2)] >>> (8 * (qhByte &&& 3) + 2 * quarter)) &&& 3u
        let scale = 8 * h + 2 * quarter + (e >>> 4)
        let sc = int (uint32 wr.[sb + 48 + (scale >>> 2)] <<< (24 - 8 * (scale &&& 3))) >>> 24
        DeviceMath.halfToFloat (uint32 wr.[sb + 52]) * float32 (sc * (int (low ||| (high <<< 4)) - 32))

    /// The value of element e of activation block b in a Q8_0 weight row (wr: its words; 9 words per
    /// block of 32, the f16 scale d in word 0, then 32 int8 q): d * q.
    let inline private elementQ8_0 (wr: ArrayView<int>) (b: int) (e: int) : float32 =
        let q = wr.[b * 9 + 1 + (e >>> 2)]
        DeviceMath.halfToFloat (uint32 wr.[b * 9]) * float32 ((q <<< (24 - 8 * (e &&& 3))) >>> 24)

    /// Entry i of activation row j's outlier list (count entries) for this lane, against weight
    /// rows w0 and w1 of the format (their words; the same row twice when the product takes one per
    /// warp): adds
    /// to the row's accumulators a (w0) and c (w1) each element of the entry's block in the mask,
    /// lowest first, times its float activation (ox at o: the row's floats). The first element's
    /// loads are unconditional (an entry past the count reads block 0 and element 0 and its terms
    /// are not added), so the rows of a pass issue theirs side by side; any further elements
    /// follow in a loop. Which terms a row adds, and in which order, follows from its own list and
    /// masks alone.
    let inline private outlierEntry (format: int) (w0: ArrayView<int>) (w1: ArrayView<int>) (x: ArrayView<int>) (lists: ArrayView<int>) (ox: ArrayView<float32>)
                                    (o: int64) (j: int) (cols: int) (i: uint32) (count: uint32) (a: float32) (c: float32) : struct (float32 * float32) =
        let blocks = cols / 32
        // Entry indices, counts and masks are unsigned: the F# compiler reuses an int local slot
        // across disjoint scopes, and dp4a's inline assembly takes the address of one (PTX local).
        let has = i < count
        let b = if has then lists.[j * (blocks + 1) + 1 + int i] else 0
        let mask = uint32 x.[j * rowWords cols + cols / 4 + blocks + b]
        let mutable m = if has then mask else 0u
        let at = o + int64 (b * 32)
        // TrailingZeroCount of an empty mask is 32: element 0 stands in.
        let e = IntrinsicMath.TrailingZeroCount m &&& 31
        let v = ox.[at + int64 e]
        // Q8_0 takes one weight row per warp: c stays as it is.
        let pair = format <> FormatQ8_0
        let mutable ra = a
        let mutable rc = c
        if format = FormatQ6_K then
            let t0 = elementQ6_K w0 b e * v
            let t1 = elementQ6_K w1 b e * v
            ra <- if m <> 0u then ra + t0 else ra
            rc <- if m <> 0u then rc + t1 else rc
            m <- m &&& (m - 1u)
            while DeviceIntrinsics.ballot (if m <> 0u then 1 else 0) <> 0 do
                if m <> 0u then
                    let f = IntrinsicMath.TrailingZeroCount m
                    let y = ox.[at + int64 f]
                    ra <- ra + elementQ6_K w0 b f * y
                    rc <- rc + elementQ6_K w1 b f * y
                    m <- m &&& (m - 1u)
        elif format = FormatQ4_K then
            let struct (scale0, offset0) = scalesQ4_K w0 b
            let struct (scale1, offset1) = scalesQ4_K w1 b
            let t0 = elementQ4_K w0 b e scale0 offset0 * v
            let t1 = elementQ4_K w1 b e scale1 offset1 * v
            ra <- if m <> 0u then ra + t0 else ra
            rc <- if m <> 0u then rc + t1 else rc
            m <- m &&& (m - 1u)
            while DeviceIntrinsics.ballot (if m <> 0u then 1 else 0) <> 0 do
                if m <> 0u then
                    let f = IntrinsicMath.TrailingZeroCount m
                    let y = ox.[at + int64 f]
                    ra <- ra + elementQ4_K w0 b f scale0 offset0 * y
                    rc <- rc + elementQ4_K w1 b f scale1 offset1 * y
                    m <- m &&& (m - 1u)
        else
            let t0 = elementQ8_0 w0 b e * v
            ra <- if m <> 0u then ra + t0 else ra
            if pair then
                let t1 = elementQ8_0 w1 b e * v
                rc <- if m <> 0u then rc + t1 else rc
            m <- m &&& (m - 1u)
            while DeviceIntrinsics.ballot (if m <> 0u then 1 else 0) <> 0 do
                if m <> 0u then
                    let f = IntrinsicMath.TrailingZeroCount m
                    let y = ox.[at + int64 f]
                    ra <- ra + elementQ8_0 w0 b f * y
                    if pair then rc <- rc + elementQ8_0 w1 b f * y
                    m <- m &&& (m - 1u)
        struct (ra, rc)

    /// The outlier count of activation row j of a pass (0 for rows past n).
    let inline private outlierCount (lists: ArrayView<int>) (j: int) (n: int) (cols: int) : uint32 =
        if j < n then uint32 lists.[j * (cols / 32 + 1)] else 0u

    /// The warp sums of four accumulators in six shuffles: the first round (lanes l and l ^ 16)
    /// leaves rows 0 and 1 to the low half and rows 2 and 3 to the high half, the second (l ^ 8)
    /// one row to each quarter, and three more rounds finish it; row j ends in lane 8j. Each row's
    /// sum is the tree of DeviceMath.warpAllSum (pairs at distance 16, 8, 4, 2, 1; addition
    /// commutes), so its bits do not depend on the other accumulators.
    let inline private sum4 (a0: float32) (a1: float32) (a2: float32) (a3: float32) : float32 =
        let lane = Warp.LaneIdx
        let high = lane &&& 16 <> 0
        // Round 1: send the pair the other half keeps, keep the own pair.
        let s0 = if high then a0 else a2
        let s1 = if high then a1 else a3
        let k0 = (if high then a2 else a0) + Warp.ShuffleXor(s0, 16)
        let k1 = (if high then a3 else a1) + Warp.ShuffleXor(s1, 16)
        // Round 2: within each half, the low quarter keeps the first row of the pair.
        let upper = lane &&& 8 <> 0
        let send = if upper then k0 else k1
        let mutable v = (if upper then k1 else k0) + Warp.ShuffleXor(send, 8)
        v <- v + Warp.ShuffleXor(v, 4)
        v <- v + Warp.ShuffleXor(v, 2)
        v <- v + Warp.ShuffleXor(v, 1)
        v

    /// Q8_0 weight rows (device layout: 9 words per block, the f16 scale in word 0, then 32 int8)
    /// dotted with n (1 to RowsPerPass) consecutive quantized activation rows from row t0 (x: their
    /// packed rows, words apart; lists: their outlier lists; ox: the float rows where outliers are
    /// read, row 0 of the pass at oBase and oStride apart). One warp per weight row over a
    /// grid-stride loop; lanes 8i .. 8i + 7 take one block, four blocks per warp step, lane 8i + j
    /// weight word j (loads coalesced, the scale word broadcast), used by every row of the pass;
    /// then the rows' outlier lists (outlierEntry), off the hot loop. Each row has an accumulator
    /// of its own that goes through the same operations in the same order whatever the other rows
    /// are (the branches on n are uniform over the group), so a row gives the same bits alone or in
    /// any batch.
    let inline private productQ8_0 (output: ArrayView<float32>) (w: ArrayView<int>) (x: ArrayView<int>) (lists: ArrayView<int>) (ox: ArrayView<float32>)
                            (oBase: int64) (oStride: int) (rows: int) (cols: int) (n: int) (t0: int) (outStride: int) =
        let blocks = cols / 32
        let rowWeights = blocks * 9
        let words = rowWords cols
        let quarter = cols / 4
        let lane = Warp.LaneIdx
        let word = lane &&& 7
        let warps = Group.DimX / 32
        let mutable r = Grid.IdxX * warps + Warp.WarpIdx
        let stride = Grid.DimX * warps
        while r < rows do
            let wBase = int64 r * int64 rowWeights
            let wr = w.SubView(wBase, int64 rowWeights)
            let mutable a0 = 0.0f
            let mutable a1 = 0.0f
            let mutable a2 = 0.0f
            let mutable a3 = 0.0f
            // Running indices: block b = lane / 8 + 4i, this lane's weight word wq (the block's
            // scale word is word + 1 before it), activation word xi and scale si (row 0's; row j
            // adds j * words).
            let mutable b = lane >>> 3
            let mutable xi = b * 8 + word
            let mutable si = quarter + b
            let mutable wq = b * 9 + 1 + word
            while b < blocks do
                let dw = DeviceMath.halfToFloat (uint32 wr.[wq - (1 + word)])
                let q = wr.[wq]
                a0 <- term q dw x xi si a0
                if n > 1 then a1 <- term q dw x (xi + words) (si + words) a1
                if n > 2 then a2 <- term q dw x (xi + 2 * words) (si + 2 * words) a2
                if n > 3 then a3 <- term q dw x (xi + 3 * words) (si + 3 * words) a3
                b <- b + 4
                wq <- wq + 36
                xi <- xi + 32
                si <- si + 4
            // The outlier lists, lane l taking entries l, l + 32, ... of every row (outlierEntry).
            let c0 = outlierCount lists 0 n cols
            let c1 = outlierCount lists 1 n cols
            let c2 = outlierCount lists 2 n cols
            let c3 = outlierCount lists 3 n cols
            let most = max (max c0 c1) (max c2 c3)
            // Rounds of 32 entries, uniform over the warp (the reductions after them need every lane).
            let mutable i0 = 0u
            while i0 < most do
                let i = i0 + uint32 lane
                let struct (r0, _) = outlierEntry FormatQ8_0 wr wr x lists ox oBase 0 cols i c0 a0 0.0f
                a0 <- r0
                if n > 1 then
                    let struct (r1, _) = outlierEntry FormatQ8_0 wr wr x lists ox (oBase + int64 oStride) 1 cols i c1 a1 0.0f
                    a1 <- r1
                if n > 2 then
                    let struct (r2, _) = outlierEntry FormatQ8_0 wr wr x lists ox (oBase + 2L * int64 oStride) 2 cols i c2 a2 0.0f
                    a2 <- r2
                if n > 3 then
                    let struct (r3, _) = outlierEntry FormatQ8_0 wr wr x lists ox (oBase + 3L * int64 oStride) 3 cols i c3 a3 0.0f
                    a3 <- r3
                i0 <- i0 + 32u
            let total = sum4 a0 a1 a2 a3
            // Lane 8j holds row j's sum.
            let j = lane >>> 3
            if word = 0 && j < n then output.[int64 (t0 + j) * int64 outStride + int64 r] <- total
            r <- r + stride

    /// Where a lane works in each super-block step of a K-quant product (FormatQ4_K, FormatQ6_K):
    /// its activation word of the low block (XWord; the high block's is HighWords later) and the
    /// low block's scale word (XScale; the high block's HighScales later), and where its weight
    /// data sits in a super-block (Q4_K: Word0 the scale word, the min word 2 later, Shift0 the
    /// shift of both, qs word 5 + lane; Q6_K: ql word lane, Word0 the qh word and Shift0 its shift,
    /// Word1 the low block's scale word, the high block's 1 later, at byte Byte1 of both).
    [<Struct>]
    type private LaneK =
        { XWord: int
          HighWords: int
          XScale: int
          HighScales: int
          Word0: int
          Shift0: int
          Word1: int
          Byte1: int }

    /// The lane geometry of the format for lane l of rows of cols columns (quarter = cols / 4, the
    /// first scale word of a quantized row). Q4_K: p = l / 8 takes sub-blocks 2p (low nibbles of qs
    /// word l) and 2p + 1 (high nibbles), activation blocks 2p and 2p + 1, word l mod 8. Q6_K:
    /// l = 16h + 8g + j takes ql word l (bytes 64h + 32g + 4j ..: elements 32g + 4j .. + 3 of half
    /// h from the low nibbles, 64 more from the high ones) and qh word 32 + 8h + j (bits 2g and
    /// 4 + 2g of each byte), activation blocks 4h + g and 4h + g + 2, word j.
    let inline private laneK (format: int) (lane: int) (quarter: int) : LaneK =
        if format = FormatQ6_K then
            let h = lane >>> 4
            let g = (lane >>> 3) &&& 1
            let j = lane &&& 7
            { XWord = 32 * h + 8 * g + j
              HighWords = 16
              XScale = quarter + 4 * h + g
              HighScales = 2
              Word0 = 32 + 8 * h + j
              Shift0 = 2 * g
              Word1 = 48 + 2 * h
              Byte1 = 2 * g + (j >>> 2) }
        else
            let p = lane >>> 3
            // Bytes 2p and 2p + 1 of the scale (and min) bytes: word 1 + p / 2, shift 16 (p mod 2).
            { XWord = 16 * p + (lane &&& 7)
              HighWords = 8
              XScale = quarter + 2 * p
              HighScales = 1
              Word0 = 1 + (p >>> 1)
              Shift0 = 16 * (p &&& 1)
              Word1 = 0
              Byte1 = 0 }

    /// One K-quant super-block of one weight row for this lane, unpacked for its low and high
    /// activation blocks: their quants as int8 lanes (Q4_K: nibbles, 0 to 15; Q6_K: 6-bit quants,
    /// 0 to 63) and the factors of their terms (Q4_K: d * scale and dmin * min of each; Q6_K: d and
    /// each one's signed scale).
    [<Struct>]
    type private SuperBlockK =
        { Lo: int
          Hi: int
          ScaleLo: float32
          ScaleHi: float32
          MinLo: float32
          MinHi: float32
          D: float32
          SubLo: int
          SubHi: int }

    /// Loads the super-block at word wb of a weight row (w: its words) for this lane (LaneK).
    let inline private loadK (format: int) (w: ArrayView<int>) (wb: int) (g: LaneK) (lane: int) : SuperBlockK =
        if format = FormatQ6_K then
            let ql = uint32 w.[wb + lane]
            let qh = uint32 w.[wb + g.Word0] >>> g.Shift0
            let shift = 24 - 8 * g.Byte1
            { Lo = int ((ql &&& 0x0F0F0F0Fu) ||| ((qh &&& 0x03030303u) <<< 4))
              Hi = int (((ql >>> 4) &&& 0x0F0F0F0Fu) ||| (((qh >>> 4) &&& 0x03030303u) <<< 4))
              ScaleLo = 0.0f
              ScaleHi = 0.0f
              MinLo = 0.0f
              MinHi = 0.0f
              D = DeviceMath.halfToFloat (uint32 w.[wb + 52])
              SubLo = int (uint32 w.[wb + g.Word1] <<< shift) >>> 24
              SubHi = int (uint32 w.[wb + g.Word1 + 1] <<< shift) >>> 24 }
        else
            let dm = uint32 w.[wb]
            let d = DeviceMath.halfToFloat dm
            let dmin = DeviceMath.halfToFloat (dm >>> 16)
            let scales = uint32 w.[wb + g.Word0] >>> g.Shift0
            let mins = uint32 w.[wb + 2 + g.Word0] >>> g.Shift0
            let q = uint32 w.[wb + 5 + lane]
            { Lo = int (q &&& 0x0F0F0F0Fu)
              Hi = int ((q >>> 4) &&& 0x0F0F0F0Fu)
              ScaleLo = d * float32 (int (scales &&& 0xFFu))
              ScaleHi = d * float32 (int ((scales >>> 8) &&& 0xFFu))
              MinLo = dmin * float32 (int (mins &&& 0xFFu))
              MinHi = dmin * float32 (int ((mins >>> 8) &&& 0xFFu))
              D = 0.0f
              SubLo = 0
              SubHi = 0 }

    /// One activation row's part of a super-block step for this lane: its words of the low and high
    /// blocks, their byte sums (dp4a against ones; as float for Q4_K's mins, times -32 for Q6_K's
    /// offset) and their scales.
    [<Struct>]
    type private ActivationK =
        { Xl: int
          Xh: int
          Sl: float32
          Sh: float32
          Ol: int
          Oh: int
          Dl: float32
          Dh: float32 }

    let inline private loadActivation (x: ArrayView<int>) (xi: int) (si: int) (g: LaneK) : ActivationK =
        let xl = x.[xi]
        let xh = x.[xi + g.HighWords]
        let sl = DeviceIntrinsics.dp4a 0x01010101 xl 0
        let sh = DeviceIntrinsics.dp4a 0x01010101 xh 0
        { Xl = xl
          Xh = xh
          Sl = float32 sl
          Sh = float32 sh
          Ol = -32 * sl
          Oh = -32 * sh
          Dl = Interop.IntAsFloat(uint32 x.[si])
          Dh = Interop.IntAsFloat(uint32 x.[si + g.HighScales]) }

    /// acc plus the lane's terms of both blocks. Q4_K: d_x * (d * scale * dot - dmin * min * sum(x))
    /// each. Q6_K: d * (d_x * float(scale * (dot - 32 sum(x)))) over both, the integer part exact
    /// (dp4a adds the offset; |scale * (dot - 32 sum)| < 2^24).
    let inline private termK (format: int) (w: SuperBlockK) (x: ActivationK) (acc: float32) : float32 =
        if format = FormatQ6_K then
            let pl = DeviceIntrinsics.dp4a w.Lo x.Xl x.Ol
            let ph = DeviceIntrinsics.dp4a w.Hi x.Xh x.Oh
            acc + w.D * (x.Dl * float32 (w.SubLo * pl) + x.Dh * float32 (w.SubHi * ph))
        else
            let pl = DeviceIntrinsics.dp4a w.Lo x.Xl 0
            let ph = DeviceIntrinsics.dp4a w.Hi x.Xh 0
            acc + x.Dl * (w.ScaleLo * float32 pl - w.MinLo * x.Sl) + x.Dh * (w.ScaleHi * float32 ph - w.MinHi * x.Sh)

    /// K-quant weight rows (FormatQ4_K, FormatQ6_K: SuperBlockWordsQ4_K, SuperBlockWordsQ6_K)
    /// dotted with n (1 to RowsPerPass) quantized activation rows, as productQ8_0 but over pairs of
    /// weight rows: each warp takes rows 2k and 2k + 1, a super-block per step, lane l reading its
    /// words of both (LaneK: two activation blocks per lane), each activation word and its byte
    /// sums loaded once for both; the last row of an odd count pairs with itself. Then the outlier
    /// lists (outlierEntry, both weight rows at once) and the transposed sums. Every (weight row,
    /// activation row) accumulator goes through the same operations whatever the other rows are.
    let inline private productK (format: int) (output: ArrayView<float32>) (w: ArrayView<int>) (x: ArrayView<int>) (lists: ArrayView<int>) (ox: ArrayView<float32>)
                            (oBase: int64) (oStride: int) (rows: int) (cols: int) (n: int) (t0: int) (outStride: int) =
        let superBlocks = cols / 256
        let rowWeights = superBlocks * superBlockWords format
        let words = rowWords cols
        let lane = Warp.LaneIdx
        let g = laneK format lane (cols / 4)
        let warps = Group.DimX / 32
        let mutable r = 2 * (Grid.IdxX * warps + Warp.WarpIdx)
        let stride = 2 * Grid.DimX * warps
        while r < rows do
            // The last row of an odd count pairs with itself (computed twice, written once): the
            // loop has no branch on it.
            let next = if r + 1 < rows then r + 1 else r
            let wBase = int64 r * int64 rowWeights
            let wNext = int64 next * int64 rowWeights
            let w0 = w.SubView(wBase, int64 rowWeights)
            let w1 = w.SubView(wNext, int64 rowWeights)
            let mutable a0 = 0.0f
            let mutable a1 = 0.0f
            let mutable a2 = 0.0f
            let mutable a3 = 0.0f
            let mutable b0 = 0.0f
            let mutable b1 = 0.0f
            let mutable b2 = 0.0f
            let mutable b3 = 0.0f
            // Running indices: super-block sb, its first word wb in each row, this lane's low
            // activation word xi and the low block's scale si (row 0's; row j adds j * words).
            let mutable sb = 0
            let mutable wb = 0
            let mutable xi = g.XWord
            let mutable si = g.XScale
            while sb < superBlocks do
                let u = loadK format w0 wb g lane
                let v = loadK format w1 wb g lane
                let x0 = loadActivation x xi si g
                a0 <- termK format u x0 a0
                b0 <- termK format v x0 b0
                if n > 1 then
                    let x1 = loadActivation x (xi + words) (si + words) g
                    a1 <- termK format u x1 a1
                    b1 <- termK format v x1 b1
                if n > 2 then
                    let x2 = loadActivation x (xi + 2 * words) (si + 2 * words) g
                    a2 <- termK format u x2 a2
                    b2 <- termK format v x2 b2
                if n > 3 then
                    let x3 = loadActivation x (xi + 3 * words) (si + 3 * words) g
                    a3 <- termK format u x3 a3
                    b3 <- termK format v x3 b3
                sb <- sb + 1
                wb <- wb + superBlockWords format
                xi <- xi + 64
                si <- si + 8
            // The outlier lists of both weight rows, lane l taking entries l, l + 32, ... of every
            // activation row (outlierEntry).
            let c0 = outlierCount lists 0 n cols
            let c1 = outlierCount lists 1 n cols
            let c2 = outlierCount lists 2 n cols
            let c3 = outlierCount lists 3 n cols
            let most = max (max c0 c1) (max c2 c3)
            // Rounds of 32 entries, uniform over the warp (the reductions after them need every lane).
            let mutable i0 = 0u
            while i0 < most do
                let i = i0 + uint32 lane
                let struct (r0, s0) = outlierEntry format w0 w1 x lists ox oBase 0 cols i c0 a0 b0
                a0 <- r0
                b0 <- s0
                if n > 1 then
                    let struct (r1, s1) = outlierEntry format w0 w1 x lists ox (oBase + int64 oStride) 1 cols i c1 a1 b1
                    a1 <- r1
                    b1 <- s1
                if n > 2 then
                    let struct (r2, s2) = outlierEntry format w0 w1 x lists ox (oBase + 2L * int64 oStride) 2 cols i c2 a2 b2
                    a2 <- r2
                    b2 <- s2
                if n > 3 then
                    let struct (r3, s3) = outlierEntry format w0 w1 x lists ox (oBase + 3L * int64 oStride) 3 cols i c3 a3 b3
                    a3 <- r3
                    b3 <- s3
                i0 <- i0 + 32u
            let j = lane >>> 3
            let total = sum4 a0 a1 a2 a3
            if lane &&& 7 = 0 && j < n then output.[int64 (t0 + j) * int64 outStride + int64 r] <- total
            if next <> r then
                let totalNext = sum4 b0 b1 b2 b3
                if lane &&& 7 = 0 && j < n then output.[int64 (t0 + j) * int64 outStride + int64 next] <- totalNext
            r <- r + stride

    /// The product of the format's weight rows (FormatQ8_0, FormatQ4_K, FormatQ6_K) with a pass.
    let inline private product (format: int) (output: ArrayView<float32>) (w: ArrayView<int>) (x: ArrayView<int>) (lists: ArrayView<int>) (ox: ArrayView<float32>)
                               (oBase: int64) (oStride: int) (rows: int) (cols: int) (n: int) (t0: int) (outStride: int) =
        if format = FormatQ8_0 then productQ8_0 output w x lists ox oBase oStride rows cols n t0 outStride
        else productK format output w x lists ox oBase oStride rows cols n t0 outStride

    /// Products of activation rows [RowsPerPass * Grid.IdxY, + RowsPerPass) of activationRows, the
    /// group first staging their quantized rows (quantizeRows) in dynamic shared memory
    /// (n = min(activationRows, RowsPerPass) rows of rowWords cols words, then the outlier lists,
    /// listWords cols).
    let inline private shared (format: int) (single: bool) (output: ArrayView<float32>) (packed: ArrayView<int>) (x: ArrayView<float32>) (xStride: int) (w: ArrayView<int>)
                              (rows: int) (cols: int) (activationRows: int) (outStride: int) =
        let t0 = Grid.IdxY * RowsPerPass
        let n = if single then 1 else min RowsPerPass (activationRows - t0)
        let words = rowWords cols
        let source = packed.SubView(int64 t0 * int64 words, int64 n * int64 words)
        let xs = SharedMemory.GetDynamic<int>()
        let mutable i = Group.IdxX
        while i < n * words do
            xs.[i] <- source.[i]
            i <- i + Group.DimX
        Group.Barrier()
        let lists = xs.SubView(int64 (n * words), int64 (listWords cols))
        buildOutlierLists xs lists n cols
        product format output w xs lists x (int64 t0 * int64 xStride) xStride rows cols n t0 outStride

    /// Same as shared reading the quantized rows from global memory (rows longer than the device's
    /// shared memory per group can stage); only the outlier lists are in dynamic shared memory
    /// (listWords cols words).
    let inline private fromGlobal (format: int) (single: bool) (output: ArrayView<float32>) (packed: ArrayView<int>) (x: ArrayView<float32>) (xStride: int) (w: ArrayView<int>)
                                  (rows: int) (cols: int) (activationRows: int) (outStride: int) =
        let t0 = Grid.IdxY * RowsPerPass
        let n = if single then 1 else min RowsPerPass (activationRows - t0)
        let words = rowWords cols
        let rowsView = packed.SubView(int64 t0 * int64 words, int64 n * int64 words)
        let lists = SharedMemory.GetDynamic<int>()
        buildOutlierLists rowsView lists n cols
        product format output w rowsView lists x (int64 t0 * int64 xStride) xStride rows cols n t0 outStride

    // One kernel per format, staging and pass width: each compiles only its own product (its
    // registers alone); the single-row kernels are the same code with n = 1 constant.

    /// Q8_0 products, rows staged in shared memory (shared).
    let matVecQ8_0Shared output packed x xStride w rows cols activationRows outStride =
        shared FormatQ8_0 false output packed x xStride w rows cols activationRows outStride

    /// Q8_0 products, rows read from global memory (fromGlobal).
    let matVecQ8_0Global output packed x xStride w rows cols activationRows outStride =
        fromGlobal FormatQ8_0 false output packed x xStride w rows cols activationRows outStride

    /// Q4_K products, rows staged in shared memory (shared).
    let matVecQ4_KShared output packed x xStride w rows cols activationRows outStride =
        shared FormatQ4_K false output packed x xStride w rows cols activationRows outStride

    /// Q4_K products, rows read from global memory (fromGlobal).
    let matVecQ4_KGlobal output packed x xStride w rows cols activationRows outStride =
        fromGlobal FormatQ4_K false output packed x xStride w rows cols activationRows outStride

    /// Q6_K products, rows staged in shared memory (shared).
    let matVecQ6_KShared output packed x xStride w rows cols activationRows outStride =
        shared FormatQ6_K false output packed x xStride w rows cols activationRows outStride

    /// Q6_K products, rows read from global memory (fromGlobal).
    let matVecQ6_KGlobal output packed x xStride w rows cols activationRows outStride =
        fromGlobal FormatQ6_K false output packed x xStride w rows cols activationRows outStride

    /// matVecQ8_0Shared for one activation row.
    let matVecQ8_0Shared1 output packed x xStride w rows cols activationRows outStride =
        shared FormatQ8_0 true output packed x xStride w rows cols activationRows outStride

    /// matVecQ8_0Global for one activation row.
    let matVecQ8_0Global1 output packed x xStride w rows cols activationRows outStride =
        fromGlobal FormatQ8_0 true output packed x xStride w rows cols activationRows outStride

    /// matVecQ4_KShared for one activation row.
    let matVecQ4_KShared1 output packed x xStride w rows cols activationRows outStride =
        shared FormatQ4_K true output packed x xStride w rows cols activationRows outStride

    /// matVecQ4_KGlobal for one activation row.
    let matVecQ4_KGlobal1 output packed x xStride w rows cols activationRows outStride =
        fromGlobal FormatQ4_K true output packed x xStride w rows cols activationRows outStride

    /// matVecQ6_KShared for one activation row.
    let matVecQ6_KShared1 output packed x xStride w rows cols activationRows outStride =
        shared FormatQ6_K true output packed x xStride w rows cols activationRows outStride

    /// matVecQ6_KGlobal for one activation row.
    let matVecQ6_KGlobal1 output packed x xStride w rows cols activationRows outStride =
        fromGlobal FormatQ6_K true output packed x xStride w rows cols activationRows outStride
