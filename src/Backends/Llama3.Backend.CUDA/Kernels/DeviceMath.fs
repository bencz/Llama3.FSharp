namespace Llama3.Backend.Cuda

open ILGPU

/// Device-side helpers shared by every kernel: binary16 decoding and warp/group reductions.
///
/// Never convert an unsigned integer straight to float in device code: F# emits <c>conv.r.un</c>,
/// which goes through float64, at 1/32 throughput on consumer GPUs. Convert via <c>int</c> first.
/// Helpers are curried module functions (plain static methods) that ILGPU inlines into kernels.
[<RequireQualifiedAccess>]
module DeviceMath =

    /// IEEE binary16 bits (low 16 bits of <paramref name="h"/>) -> float32 through the hardware
    /// converter (cvt.f32.f16: one instruction, exact for every encoding incl. subnormals/inf/NaN).
    let halfToFloat (h: uint32) : float32 =
        let half = Interop.IntAsFloat(uint16 h)
        let value: float32 = Half.op_Implicit half
        value

    /// Butterfly reduction: every lane ends with the warp-wide sum, pairs at distance 16, 8, 4, 2
    /// and 1. Written out: ILGPU keeps a loop over the distances as a loop, a branch per round.
    let warpAllSum (value: float32) : float32 =
        let mutable s = value
        s <- s + Warp.ShuffleXor(s, 16)
        s <- s + Warp.ShuffleXor(s, 8)
        s <- s + Warp.ShuffleXor(s, 4)
        s <- s + Warp.ShuffleXor(s, 2)
        s <- s + Warp.ShuffleXor(s, 1)
        s

    /// One round of warpAllMax: the partner's value replaces this lane's when greater (a NaN never
    /// replaces nor is replaced).
    let inline private maxRound (s: float32) (distance: int) =
        let other = Warp.ShuffleXor(s, distance)
        if other > s then other else s

    /// The largest value over the warp (written out as warpAllSum); every lane receives it when no
    /// lane holds NaN (a NaN is never replaced nor replaces, so lanes may then disagree).
    let warpAllMax (value: float32) : float32 =
        let mutable s = value
        s <- maxRound s 16
        s <- maxRound s 8
        s <- maxRound s 4
        s <- maxRound s 2
        s <- maxRound s 1
        s

    /// Group-wide sum; every thread receives the result. <paramref name="shared"/> needs 32 slots.
    let groupSum (value: float32) (shared: ArrayView<float32>) : float32 =
        let partial = warpAllSum value
        if Warp.LaneIdx = 0 then shared.[Warp.WarpIdx] <- partial
        Group.Barrier()
        let warps = (Group.DimX + 31) / 32
        let v = if Warp.LaneIdx < warps then shared.[Warp.LaneIdx] else 0.0f
        let total = warpAllSum v
        Group.Barrier()
        total

    let groupMax (value: float32) (shared: ArrayView<float32>) : float32 =
        let partial = warpAllMax value
        if Warp.LaneIdx = 0 then shared.[Warp.WarpIdx] <- partial
        Group.Barrier()
        let warps = (Group.DimX + 31) / 32
        let v = if Warp.LaneIdx < warps then shared.[Warp.LaneIdx] else -3.402823466e38f
        let total = warpAllMax v
        Group.Barrier()
        total

    /// Sign-extends byte <paramref name="k"/> of a packed word.
    let sByteOf (v: uint32) (k: int) : float32 = float32 ((int (v <<< (24 - 8 * k))) >>> 24)
