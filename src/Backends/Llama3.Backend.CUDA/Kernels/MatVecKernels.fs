namespace Llama3.Backend.Cuda

open ILGPU

/// Matrix-vector products over the rows of a step: Grid.IdxY selects the activation row (x and
/// output rows are <c>xStride</c> and <c>outStride</c> floats apart), and within it one warp per
/// output row; lanes walk the row with a 32-element stride
/// so every load instruction of a warp touches a contiguous range (coalesced). The half formats
/// read whole 32-bit words and stage x in shared memory when the row fits (the limit comes from the
/// device, see CudaBackend). Q8_0, Q4_K and Q6_K have chunk products of their own
/// (QuantizedKernels).
/// Every kernel is a curried module function: it compiles to a plain static method, which F# 11
/// binds directly to a delegate (no closure): the form ILGPU compiles to PTX. The project disables
/// F# tail calls, whose IL prefix ILGPU rejects.
[<RequireQualifiedAccess>]
module MatVecKernels =

    /// Storage format codes passed to the word kernels (launch-uniform: no divergence).
    [<Literal>]
    let FormatF16 = 0
    [<Literal>]
    let FormatBF16 = 1

    /// Group size of the matvec kernels (8 warps).
    [<Literal>]
    let MatVecGroupSize = 256
    /// One row per warp.
    [<Literal>]
    let MatVecRowsPerGroup = MatVecGroupSize / 32

    let matVecF32 (output: ArrayView<float32>) (x: ArrayView<float32>) (w: ArrayView<float32>) (rows: int) (cols: int) (xStride: int) (outStride: int) =
        let x = x.SubView(int64 Grid.IdxY * int64 xStride, int64 cols)
        let output = output.SubView(int64 Grid.IdxY * int64 outStride, int64 rows)
        let row = Grid.IdxX * (Group.DimX / 32) + Warp.WarpIdx
        if row < rows then
            let lane = Warp.LaneIdx
            let rowBase = int64 row * int64 cols
            let mutable s0 = 0.0f
            let mutable s1 = 0.0f
            let mutable j = lane
            while j + 32 < cols do
                s0 <- s0 + w.[rowBase + int64 j] * x.[j]
                s1 <- s1 + w.[rowBase + int64 (j + 32)] * x.[j + 32]
                j <- j + 64
            if j < cols then s0 <- s0 + w.[rowBase + int64 j] * x.[j]
            let total = DeviceMath.warpAllSum (s0 + s1)
            if lane = 0 then output.[row] <- total

    /// F16: one word (two halves) per lane step.
    let dotF16 (w: ArrayView<uint32>) (x: ArrayView<float32>) (row: int) (cols: int) (lane: int) : float32 =
        let words = cols / 2
        // 64-bit offset math once per row; the inner loop indexes with 32-bit integers.
        let r = w.SubView(int64 row * int64 words, int64 words)
        let mutable s = 0.0f
        let mutable j = lane
        while j < words do
            let v = r.[j]
            s <- s + DeviceMath.halfToFloat (v &&& 0xFFFFu) * x.[2 * j] + DeviceMath.halfToFloat (v >>> 16) * x.[2 * j + 1]
            j <- j + 32
        s

    /// BF16: a bfloat16 is the upper half of a float32, so widening is a shift or a mask.
    let dotBF16 (w: ArrayView<uint32>) (x: ArrayView<float32>) (row: int) (cols: int) (lane: int) : float32 =
        let words = cols / 2
        let r = w.SubView(int64 row * int64 words, int64 words)
        let mutable s = 0.0f
        let mutable j = lane
        while j < words do
            let v = r.[j]
            s <- s + Interop.IntAsFloat(v <<< 16) * x.[2 * j] + Interop.IntAsFloat(v &&& 0xFFFF0000u) * x.[2 * j + 1]
            j <- j + 32
        s

    /// Dispatch on a launch-uniform format code (no divergence).
    let dotWords (format: int) (w: ArrayView<uint32>) (x: ArrayView<float32>) (row: int) (cols: int) (lane: int) : float32 =
        if format = FormatBF16 then dotBF16 w x row cols lane
        else dotF16 w x row cols lane

    /// Word-format matvec with x staged in dynamic shared memory once per group; warps then walk
    /// rows with a grid-stride loop, so global traffic is essentially the weights alone.
    let matVecWordsShared (output: ArrayView<float32>) (x: ArrayView<float32>) (w: ArrayView<uint32>) (rows: int) (cols: int) (format: int) (xStride: int) (outStride: int) =
        let x = x.SubView(int64 Grid.IdxY * int64 xStride, int64 cols)
        let output = output.SubView(int64 Grid.IdxY * int64 outStride, int64 rows)
        let xs = SharedMemory.GetDynamic<float32>()
        let mutable i = Group.IdxX
        while i < cols do
            xs.[i] <- x.[i]
            i <- i + Group.DimX
        Group.Barrier()
        let warps = Group.DimX / 32
        let lane = Warp.LaneIdx
        let mutable row = Grid.IdxX * warps + Warp.WarpIdx
        let stride = Grid.DimX * warps
        while row < rows do
            let total = DeviceMath.warpAllSum (dotWords format w xs row cols lane)
            if lane = 0 then output.[row] <- total
            row <- row + stride

    /// Same as <c>matVecWordsShared</c> reading x from global memory: rows longer than the
    /// device's shared memory per group can stage.
    let matVecWordsGlobal (output: ArrayView<float32>) (x: ArrayView<float32>) (w: ArrayView<uint32>) (rows: int) (cols: int) (format: int) (xStride: int) (outStride: int) =
        let x = x.SubView(int64 Grid.IdxY * int64 xStride, int64 cols)
        let output = output.SubView(int64 Grid.IdxY * int64 outStride, int64 rows)
        let warps = Group.DimX / 32
        let lane = Warp.LaneIdx
        let mutable row = Grid.IdxX * warps + Warp.WarpIdx
        let stride = Grid.DimX * warps
        while row < rows do
            let total = DeviceMath.warpAllSum (dotWords format w x row cols lane)
            if lane = 0 then output.[row] <- total
            row <- row + stride
