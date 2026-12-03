namespace Llama3.Backend.Cuda

open ILGPU
open ILGPU.Algorithms

/// Element-wise and row-movement kernels (auto-grouped, one thread per element or rotation
/// pair; Index2D kernels put the row of the step in Y).
/// Every kernel is a curried module function: it compiles to a plain static method, which F# 11
/// binds directly to a delegate (no closure): the form ILGPU compiles to PTX. The project disables
/// F# tail calls, whose IL prefix ILGPU rejects.
[<RequireQualifiedAccess>]
module ElementwiseKernels =

    /// X: rotation pair of a head (q heads first, then k heads); Y: row of the step. The angle is
    /// position * frequencies[pair] in float64, reduced to [-pi, pi) in float64 before the float32
    /// cos and sin: a position past 10^5 keeps its fractional turns, which a float32 angle loses.
    let rope (index: Index2D) (q: ArrayView<float32>) (k: ArrayView<float32>) (positions: ArrayView<int>) (frequencies: ArrayView<float>) (args: RopeArgs) =
        let half = args.HeadDim / 2
        let idx = index.X
        let t = index.Y
        let pair = idx % half
        let head = idx / half
        let angle = float positions.[t] * frequencies.[pair]
        let twoPi = 2.0 * System.Math.PI
        let turns = XMath.Floor(angle * (1.0 / twoPi) + 0.5)
        let reduced = float32 (angle - turns * twoPi)
        let c = XMath.Cos reduced * args.Magnitude
        let s = XMath.Sin reduced * args.Magnitude
        let i0 = if args.NeoX <> 0 then pair else 2 * pair
        let i1 = if args.NeoX <> 0 then pair + half else 2 * pair + 1
        if head < args.NumHeads then
            let o = int64 t * int64 args.QStride + int64 (head * args.HeadDim)
            let a = q.[o + int64 i0]
            let b = q.[o + int64 i1]
            q.[o + int64 i0] <- a * c - b * s
            q.[o + int64 i1] <- a * s + b * c
        elif head < args.NumHeads + args.NumKvHeads then
            let o = int64 t * int64 args.KStride + int64 ((head - args.NumHeads) * args.HeadDim)
            let a = k.[o + int64 i0]
            let b = k.[o + int64 i1]
            k.[o + int64 i0] <- a * c - b * s
            k.[o + int64 i1] <- a * s + b * c

    let swiGlu (index: Index1D) (gate: ArrayView<float32>) (up: ArrayView<float32>) =
        let i = index.X
        let v = gate.[i]
        gate.[i] <- v * (1.0f / (1.0f + XMath.Exp(-v))) * up.[i]

    let add (index: Index1D) (target: ArrayView<float32>) (other: ArrayView<float32>) =
        let i = index.X
        target.[i] <- target.[i] + other.[i]

    /// target[t][c] += bias[c] over rows of <paramref name="columns"/> floats.
    let addBias (index: Index1D) (target: ArrayView<float32>) (bias: ArrayView<float32>) (columns: int) =
        let i = index.X
        target.[i] <- target.[i] + bias.[i % columns]

    /// X: column; Y: listed row. output[i] = x[indices[i]].
    let gatherRows (index: Index2D) (output: ArrayView<float32>) (x: ArrayView<float32>) (indices: ArrayView<int>) (outStride: int) (xStride: int) =
        let c = index.X
        let i = index.Y
        output.[int64 i * int64 outStride + int64 c] <- x.[int64 indices.[i] * int64 xStride + int64 c]

    /// X: column; Y: listed row. output[indices[i]] = x[i].
    let scatterRows (index: Index2D) (output: ArrayView<float32>) (x: ArrayView<float32>) (indices: ArrayView<int>) (outStride: int) (xStride: int) =
        let c = index.X
        let i = index.Y
        output.[int64 indices.[i] * int64 outStride + int64 c] <- x.[int64 i * int64 xStride + int64 c]

    /// X: column; Y: row. target[t] += weights[t][r] * x[t * ranks + r] for r in rank order.
    let addWeightedRows
        (index: Index2D) (target: ArrayView<float32>) (x: ArrayView<float32>) (weights: ArrayView<float32>)
        (ranks: int) (targetStride: int) (xStride: int) (weightStride: int) =
        let c = index.X
        let t = index.Y
        let at = int64 t * int64 targetStride + int64 c
        let mutable acc = target.[at]
        for r in 0 .. ranks - 1 do
            acc <- acc + weights.[int64 t * int64 weightStride + int64 r] * x.[(int64 t * int64 ranks + int64 r) * int64 xStride + int64 c]
        target.[at] <- acc

    /// X: element of the KV row (head * HeadDim + dim); Y: row. Writes k and v at the row's slot.
    let writeKv
        (index: Index2D) (pool: ArrayView<float32>) (k: ArrayView<float32>) (v: ArrayView<float32>)
        (slots: ArrayView<int>) (kStride: int) (vStride: int) (args: PoolArgs) =
        let j = index.X
        let t = index.Y
        let head = j / args.HeadDim
        let d = j - head * args.HeadDim
        let slot = slots.[t]
        let tile = args.Tile
        let keyAt =
            int64 (slot >>> args.BlockShift) * args.BlockFloats
            + int64 (args.LayerOffset + head * tile + (slot &&& args.BlockMask) * args.HeadDim + d)
        pool.[keyAt] <- k.[int64 t * int64 kStride + int64 j]
        pool.[keyAt + int64 args.KvHeads * int64 tile] <- v.[int64 t * int64 vStride + int64 j]

    /// X: element (head * HeadDim + dim); Y: listed row. Min and max of the keys of the block of
    /// the row's slot over offsets 0 .. the row's offset.
    let summarizeKeys
        (index: Index2D) (pool: ArrayView<float32>) (summaries: ArrayView<float32>) (slots: ArrayView<int>)
        (rows: ArrayView<int>) (args: PoolArgs) =
        let j = index.X
        let i = index.Y
        let head = j / args.HeadDim
        let d = j - head * args.HeadDim
        let slot = slots.[rows.[i]]
        let block = slot >>> args.BlockShift
        let last = slot &&& args.BlockMask
        let tile = args.Tile
        let first = int64 block * args.BlockFloats + int64 (args.LayerOffset + head * tile + d)
        let mutable lo = pool.[first]
        let mutable hi = lo
        for o in 1 .. last do
            let v = pool.[first + int64 (o * args.HeadDim)]
            if v < lo then lo <- v
            if v > hi then hi <- v
        let at = int64 block * int64 args.SummaryFloats + int64 (args.SummaryOffset + head * 2 * args.HeadDim + d)
        summaries.[at] <- lo
        summaries.[at + int64 args.HeadDim] <- hi
