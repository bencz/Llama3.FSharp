namespace Llama3.Backend.Cuda

open ILGPU
open ILGPU.Algorithms

/// Products with int8 activations on the device, by the rule of the CPU's QuantizedActivations (its
/// threshold summed in the GPU's own order): each activation row is quantized to symmetric int8 blocks of 32 (scale = max|x| / 127,
/// rounded half away from zero) with the CPU's outlier rule (OutlierPolicy: an element above Ratio
/// times the row's root mean square that dominates the rest of its block leaves it, counts as zero
/// in the integer dot and is added back times its single weight in float), then weight rows are
/// dotted against the int8 rows with dp4a (four signed byte products and their sum, exact in
/// int32). Outliers are kept as a mask per block and a dense row of their values, so the correction
/// walks them in block and element order: the same additions for a row alone or in any batch.
/// Device layout of a quantized row of c activations (rowWords c words): c / 4 words of packed int8,
/// then c / 32 scales (float32 bits), then c / 32 outlier masks; the outlier values are a separate
/// row of c floats (zero where the mask bit is clear or unwritten: only masked elements are read).
[<RequireQualifiedAccess>]
module QuantizedKernels =

    /// Threads per group of the quantizer (one group per activation row).
    [<Literal>]
    let QuantizeGroupSize = 256

    /// Words of a quantized row of <paramref name="cols"/> activations (a multiple of 32).
    let rowWords (cols: int) = cols / 4 + cols / 16

    /// The largest value over the warp; every lane receives it.
    let warpMaxInt (value: int) : int =
        let mutable s = value
        let mutable mask = 16
        while mask > 0 do
            let other = Warp.ShuffleXor(s, mask)
            if other > s then s <- other
            mask <- mask >>> 1
        s

    /// v rounded half away from zero (the CPU's Round4), NaN to 0.
    let roundAway (v: float32) : int =
        if v <> v then 0
        else
            let t = XMath.Truncate v
            let f = v - t
            let away = if XMath.Abs f >= 0.5f then (if f > 0.0f then 1 else -1) else 0
            int t + away

    /// Quantizes rows Grid.IdxY of x (cols values, a multiple of 32, rows xStride apart) into the
    /// quantized row layout (see the module). Groups of QuantizeGroupSize threads, Grid.DimX of them
    /// per row: each computes the row's threshold (the same sum in the same order, so the same bits
    /// in every group), then warp k of group g takes blocks (g * 8 + k), stepping by 8 * Grid.DimX,
    /// lane i element i of a block.
    let quantizeRows
        (packed: ArrayView<int>) (outliers: ArrayView<float32>)
        (x: ArrayView<float32>) (cols: int) (xStride: int) (ratio: float32) (dominance: float32) =
        let t = Grid.IdxY
        let row = x.SubView(int64 t * int64 xStride, int64 cols)
        let blocks = cols / 32
        let q8 = packed.SubView(int64 t * int64 (rowWords cols), int64 (rowWords cols))
        let shared = SharedMemory.Allocate<float32>(32)
        // The outlier threshold: ratio times the row's root mean square (infinite when off; a row
        // holding NaN or infinity compares false against it, so it gets no outlier handling).
        let threshold =
            if ratio > 0.0f then
                let mutable s = 0.0f
                let mutable i = Group.IdxX
                while i < cols do
                    s <- s + row.[i] * row.[i]
                    i <- i + Group.DimX
                let total = DeviceMath.groupSum s shared
                ratio * XMath.Sqrt(total / float32 cols)
            else System.Single.PositiveInfinity
        let lane = Warp.LaneIdx
        let warps = Group.DimX / 32
        let mutable b = Grid.IdxX * warps + Warp.WarpIdx
        while b < blocks do
            let v = row.[b * 32 + lane]
            let magnitude = XMath.Abs v
            // Magnitudes compare as their bit patterns (NaN above infinity), as on the CPU.
            let bits = int (Interop.FloatAsInt(v)) &&& 0x7FFFFFFF
            let amaxBits = warpMaxInt bits
            let mutable kept = v
            let mutable keptBits = bits
            let mutable mask = 0
            if Interop.IntAsFloat(uint32 amaxBits) > threshold then
                // The elements above the threshold that dominate the rest of the block leave it.
                let restBits = warpMaxInt (if magnitude <= threshold then bits else 0)
                let limit = dominance * Interop.IntAsFloat(uint32 restBits)
                let isOutlier = magnitude > threshold && magnitude >= limit
                mask <- DeviceIntrinsics.ballot (if isOutlier then 1 else 0)
                if isOutlier then
                    outliers.[int64 t * int64 cols + int64 (b * 32 + lane)] <- v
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
            b <- b + Grid.DimX * warps

    /// Activation rows one pass of the product takes: each weight word loaded serves all of them.
    [<Literal>]
    let RowsPerPass = 4

    /// One block of one activation row for this lane (see productQ8_0): acc + float(dp4a(q, x word))
    /// * d_w * d_x, then the outliers among the lane's four elements in element order times their
    /// single weight. xi: the activation word, si: the block's scale word (its mask follows
    /// blocks words later), oi: the lane's first outlier value (an index into outliers).
    /// The mask and its bit index are unsigned: the F# compiler reuses a local slot of one type for
    /// variables of disjoint scopes, and an int one would share the slot whose address dp4a's
    /// inline assembly takes, which keeps it in local memory.
    let inline private term (q: int) (dw: float32) (x: ArrayView<int>) (ox: ArrayView<float32>) (xi: int) (si: int) (blocks: int) (oi: int64) (word: int) (acc: float32) : float32 =
        let m = (uint32 x.[si + blocks] >>> (4 * word)) &&& 0xFu
        let p = DeviceIntrinsics.dp4a q x.[xi] 0
        let mutable a = acc + float32 p * (dw * Interop.IntAsFloat(uint32 x.[si]))
        if m <> 0u then
            for k in 0u .. 3u do
                if (m >>> int k) &&& 1u <> 0u then
                    a <- a + dw * float32 ((q <<< (24 - 8 * int k)) >>> 24) * ox.[oi + int64 k]
        a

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
    /// packed rows, words apart; ox: their outlier values, cols apart). One warp per weight row over a
    /// grid-stride loop; lanes 8i .. 8i + 7 take one block, four blocks per warp step, lane 8i + j
    /// weight word j (loads coalesced, the scale word broadcast), used by every row of the pass. Each
    /// row has an accumulator of its own that goes through the same operations in the same order
    /// whatever the other rows are (the branches on n are uniform over the group), so a row gives
    /// the same bits alone or in any batch.
    let private productQ8_0 (output: ArrayView<float32>) (w: ArrayView<int>) (x: ArrayView<int>) (ox: ArrayView<float32>)
                            (rows: int) (cols: int) (n: int) (t0: int) (outStride: int) =
        // ox holds every activation row's outliers; this pass's start at t0 * cols, row j's j * cols
        // later.
        let oBase = int64 t0 * int64 cols
        let o1 = int64 cols
        let o2 = 2L * int64 cols
        let o3 = 3L * int64 cols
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
            let mutable a0 = 0.0f
            let mutable a1 = 0.0f
            let mutable a2 = 0.0f
            let mutable a3 = 0.0f
            // Running indices: block b = lane / 8 + 4i, this lane's weight word wq (the block's
            // scale word is word + 1 before it), activation word xi, scale si and first outlier oi
            // (row 0's; row j adds j * words, or j * cols for outliers).
            let mutable b = lane >>> 3
            let mutable xi = b * 8 + word
            let mutable si = quarter + b
            let mutable oi = oBase + int64 (b * 32 + 4 * word)
            let mutable wq = wBase + int64 (b * 9 + 1 + word)
            while b < blocks do
                let dw = DeviceMath.halfToFloat (uint32 w.[wq - int64 (1 + word)])
                let q = w.[wq]
                a0 <- term q dw x ox xi si blocks oi word a0
                if n > 1 then a1 <- term q dw x ox (xi + words) (si + words) blocks (oi + o1) word a1
                if n > 2 then a2 <- term q dw x ox (xi + 2 * words) (si + 2 * words) blocks (oi + o2) word a2
                if n > 3 then a3 <- term q dw x ox (xi + 3 * words) (si + 3 * words) blocks (oi + o3) word a3
                b <- b + 4
                wq <- wq + 36L
                xi <- xi + 32
                si <- si + 4
                oi <- oi + 128L
            let total = sum4 a0 a1 a2 a3
            // Lane 8j holds row j's sum.
            let j = lane >>> 3
            if word = 0 && j < n then output.[int64 (t0 + j) * int64 outStride + int64 r] <- total
            r <- r + stride

    /// Q8_0 products (productQ8_0) of activation rows [RowsPerPass * Grid.IdxY, + RowsPerPass) of
    /// activationRows, the group first staging their quantized rows in dynamic shared memory
    /// (min(activationRows, RowsPerPass) * rowWords cols words).
    let matVecQ8_0Shared (output: ArrayView<float32>) (packed: ArrayView<int>) (outliers: ArrayView<float32>) (w: ArrayView<int>)
                         (rows: int) (cols: int) (activationRows: int) (outStride: int) =
        let t0 = Grid.IdxY * RowsPerPass
        let n = min RowsPerPass (activationRows - t0)
        let words = rowWords cols
        let x = packed.SubView(int64 t0 * int64 words, int64 n * int64 words)
        let xs = SharedMemory.GetDynamic<int>()
        let mutable i = Group.IdxX
        while i < n * words do
            xs.[i] <- x.[i]
            i <- i + Group.DimX
        Group.Barrier()
        productQ8_0 output w xs outliers rows cols n t0 outStride

    /// Same as matVecQ8_0Shared reading the quantized rows from global memory: rows longer than the
    /// device's shared memory per group can stage.
    let matVecQ8_0Global (output: ArrayView<float32>) (packed: ArrayView<int>) (outliers: ArrayView<float32>) (w: ArrayView<int>)
                         (rows: int) (cols: int) (activationRows: int) (outStride: int) =
        let t0 = Grid.IdxY * RowsPerPass
        let n = min RowsPerPass (activationRows - t0)
        let words = rowWords cols
        productQ8_0 output w (packed.SubView(int64 t0 * int64 words, int64 n * int64 words)) outliers rows cols n t0 outStride
