namespace Llama3.Backend.Cuda

open ILGPU.Runtime.Cuda

/// PTX instructions ILGPU does not expose, as inline assembly (CudaAsm) wrapped in plain functions
/// that kernels call (ILGPU inlines them). Every wrapper states the instruction it emits and the
/// architecture it needs; CudaBackend launches the kernels that use one only on devices that have
/// it (CudaBackend.HasDp4a). A wrapper's output goes through a local whose address the assembly
/// takes: a caller keeps its own int locals of disjoint scopes from sharing that slot (the F#
/// compiler reuses slots of one type), or they land in local memory too.
[<RequireQualifiedAccess>]
module DeviceIntrinsics =

    /// sum over the four byte lanes of a * b (signed bytes), plus c: dp4a.s32.s32 (sm_61+).
    let dp4a (a: int) (b: int) (c: int) : int =
        let mutable r = 0
        CudaAsm.Emit("dp4a.s32.s32 %0, %1, %2, %3;", &r, a, b, c)
        r

    /// Bit i set when lane i of the warp passes a non-zero <paramref name="predicate"/>, every lane
    /// receiving the mask: vote.sync.ballot.b32 over the full warp (sm_30+, sync form sm_70 PTX
    /// ISA 6.0, which the driver compiles for every supported device). Every lane must call it.
    let ballot (predicate: int) : int =
        let mutable r = 0
        CudaAsm.Emit("{ .reg .pred p; setp.ne.s32 p, %1, 0; vote.sync.ballot.b32 %0, p, 0xffffffff; }", &r, predicate)
        r

    /// The 32-bit word at device address <paramref name="address"/>, loaded through the read-only
    /// data path (cached in L1 with the texture cache): ld.global.nc.b32 (sm_35+). Only for memory
    /// no thread writes while the kernel runs. A lane's consecutive words then come from one cached
    /// line instead of a trip to L2 each.
    let loadReadOnly (address: int64) : int =
        let mutable r = 0
        CudaAsm.Emit("ld.global.nc.b32 %0, [%1];", &r, address)
        r
