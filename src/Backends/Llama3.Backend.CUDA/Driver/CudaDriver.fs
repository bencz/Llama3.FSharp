namespace Llama3.Backend.Cuda

open System
open System.Runtime.InteropServices

/// CUmemLocation: where an allocation lives (type 1: a device, id: its ordinal).
[<Struct; StructLayout(LayoutKind.Sequential)>]
type internal CuMemLocation =
    val mutable Type: int
    val mutable Id: int

/// The allocFlags of CUmemAllocationProp (compression, RDMA, usage, four reserved bytes).
[<Struct; StructLayout(LayoutKind.Sequential)>]
type internal CuMemAllocationFlags =
    val mutable CompressionType: byte
    val mutable GpuDirectRdmaCapable: byte
    val mutable Usage: uint16
    val mutable Reserved: uint32

/// CUmemAllocationProp (32 bytes on 64-bit hosts: type, requested handle types, location, the
/// Windows handle metadata pointer, flags), passed by reference to the driver.
[<Struct; StructLayout(LayoutKind.Sequential)>]
type internal CuMemAllocationProp =
    val mutable Type: int
    val mutable RequestedHandleTypes: int
    val mutable Location: CuMemLocation
    val mutable Win32HandleMetaData: nativeint
    val mutable AllocFlags: CuMemAllocationFlags

/// cuMemGetAllocationGranularity(size_t* granularity, const CUmemAllocationProp* prop, option).
[<UnmanagedFunctionPointer(CallingConvention.Cdecl)>]
type internal CuMemGetAllocationGranularity = delegate of byref<unativeint> * byref<CuMemAllocationProp> * int -> int

/// The engine's own layer over the CUDA driver API, for what ILGPU does not wrap. The driver
/// library (libcuda.so.1 or libcuda.so on Linux, nvcuda.dll on Windows) is loaded once and each
/// entry point is bound from it as a delegate: no process-wide import resolver, nothing another
/// component can have claimed first. Thread-safe: the library and the bound entry points are lazy
/// values (one publication), and the driver functions take no shared state of this layer. Calls
/// return Result with the reason instead of throwing.
[<RequireQualifiedAccess>]
module CudaDriver =

    /// CU_MEM_ALLOCATION_TYPE_PINNED, CU_MEM_LOCATION_TYPE_DEVICE, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED.
    [<Literal>]
    let private AllocationTypePinned = 1
    [<Literal>]
    let private LocationTypeDevice = 1
    [<Literal>]
    let private GranularityRecommended = 1

    /// The driver library's file names on this platform, most specific first.
    let private candidates () =
        if OperatingSystem.IsWindows() then [ "nvcuda.dll" ]
        elif OperatingSystem.IsLinux() then [ "libcuda.so.1"; "libcuda.so" ]
        else []

    /// The loaded driver library.
    let private library : Lazy<Result<nativeint, string>> =
        lazy
            (candidates ()
             |> List.tryPick (fun file ->
                 match NativeLibrary.TryLoad file with
                 | true, handle -> Some handle
                 | _ -> None)
             |> function
                 | Some handle -> Ok handle
                 | None -> Error "the CUDA driver library was not found")

    /// Binds entry point <paramref name="name"/> of the driver as a delegate.
    let private bind<'Delegate when 'Delegate :> Delegate> (name: string) : Lazy<Result<'Delegate, string>> =
        lazy
            (library.Value
             |> Result.bind (fun handle ->
                 match NativeLibrary.TryGetExport(handle, name) with
                 | true, address -> Ok(Marshal.GetDelegateForFunctionPointer<'Delegate> address)
                 | _ -> Error $"the CUDA driver lacks %s{name}"))

    let private memGetAllocationGranularity = bind<CuMemGetAllocationGranularity> "cuMemGetAllocationGranularity"

    /// The granularity the driver rounds device allocations of the device of ordinal
    /// <paramref name="device"/> up to: its recommended granularity for pinned device memory (the
    /// large page an allocation of a megabyte or more takes whole), a power of two. Error when the
    /// driver lacks the query or the device does not support it (no virtual memory management).
    let allocationGranularity (device: int) : Result<int64, string> =
        memGetAllocationGranularity.Value
        |> Result.bind (fun query ->
            let mutable prop = CuMemAllocationProp()
            prop.Type <- AllocationTypePinned
            prop.Location.Type <- LocationTypeDevice
            prop.Location.Id <- device
            let mutable granularity = 0un
            match query.Invoke(&granularity, &prop, GranularityRecommended) with
            | 0 ->
                let g = int64 granularity
                if g <= 0L || g &&& (g - 1L) <> 0L then Error $"cuMemGetAllocationGranularity returned %d{g}, not a power of two"
                else Ok g
            | code -> Error $"cuMemGetAllocationGranularity failed with CUDA error %d{code}")
