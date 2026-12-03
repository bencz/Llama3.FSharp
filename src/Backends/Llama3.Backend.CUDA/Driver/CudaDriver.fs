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

/// cuStreamBeginCapture_v2(CUstream stream, CUstreamCaptureMode mode).
[<UnmanagedFunctionPointer(CallingConvention.Cdecl)>]
type internal CuStreamBeginCapture = delegate of nativeint * int -> int

/// cuStreamEndCapture(CUstream stream, CUgraph* graph).
[<UnmanagedFunctionPointer(CallingConvention.Cdecl)>]
type internal CuStreamEndCapture = delegate of nativeint * byref<nativeint> -> int

/// cuGraphInstantiateWithFlags(CUgraphExec* exec, CUgraph graph, unsigned long long flags).
[<UnmanagedFunctionPointer(CallingConvention.Cdecl)>]
type internal CuGraphInstantiateWithFlags = delegate of byref<nativeint> * nativeint * uint64 -> int

/// cuMemcpyDtoHAsync_v2(void* destination, CUdeviceptr source, size_t bytes, CUstream stream).
[<UnmanagedFunctionPointer(CallingConvention.Cdecl)>]
type internal CuMemcpyDtoHAsync = delegate of nativeint * nativeint * unativeint * nativeint -> int

/// cuGraphLaunch(CUgraphExec exec, CUstream stream).
[<UnmanagedFunctionPointer(CallingConvention.Cdecl)>]
type internal CuGraphLaunch = delegate of nativeint * nativeint -> int

/// cuGraphDestroy(CUgraph) and cuGraphExecDestroy(CUgraphExec): one handle in.
[<UnmanagedFunctionPointer(CallingConvention.Cdecl)>]
type internal CuHandleCall = delegate of nativeint -> int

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

    /// CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: only the capturing thread is kept from calls a capture
    /// cannot hold, so other threads (another engine, a finalizer releasing memory) are never
    /// blocked by a capture; a recorded span touches one backend's stream alone.
    [<Literal>]
    let private CaptureThreadLocal = 1

    let private streamBeginCapture = bind<CuStreamBeginCapture> "cuStreamBeginCapture_v2"
    let private streamEndCapture = bind<CuStreamEndCapture> "cuStreamEndCapture"
    let private graphInstantiate = bind<CuGraphInstantiateWithFlags> "cuGraphInstantiateWithFlags"
    let private graphLaunch = bind<CuGraphLaunch> "cuGraphLaunch"
    let private graphDestroy = bind<CuHandleCall> "cuGraphDestroy"
    let private graphExecDestroy = bind<CuHandleCall> "cuGraphExecDestroy"

    /// The result of a driver call: Ok, or the call's name and CUDA error code.
    let inline private check (name: string) (code: int) =
        if code = 0 then Ok() else Error $"%s{name} failed with CUDA error %d{code}"

    /// Starts capturing the work queued on <paramref name="stream"/> (the context of its device
    /// current on this thread): queued work is recorded into a graph, not executed.
    let beginCapture (stream: nativeint) : Result<unit, string> =
        streamBeginCapture.Value |> Result.bind (fun f -> check "cuStreamBeginCapture" (f.Invoke(stream, CaptureThreadLocal)))

    /// Ends the capture on <paramref name="stream"/>: the graph it recorded (destroy it with
    /// destroyGraph), or the reason it holds none (a capture invalidated by a call it could not
    /// record ends the same way, without a graph).
    let endCapture (stream: nativeint) : Result<nativeint, string> =
        streamEndCapture.Value
        |> Result.bind (fun f ->
            let mutable graph = 0n
            let code = f.Invoke(stream, &graph)
            if code = 0 && graph <> 0n then Ok graph
            else
                if graph <> 0n then graphDestroy.Value |> Result.iter (fun d -> d.Invoke graph |> ignore)
                Error $"cuStreamEndCapture failed with CUDA error %d{code}")

    /// An executable instance of <paramref name="graph"/> (destroy it with destroyExec).
    let instantiate (graph: nativeint) : Result<nativeint, string> =
        graphInstantiate.Value
        |> Result.bind (fun f ->
            let mutable exec = 0n
            check "cuGraphInstantiateWithFlags" (f.Invoke(&exec, graph, 0UL)) |> Result.map (fun () -> exec))

    /// Queues one execution of <paramref name="exec"/> on <paramref name="stream"/>. Called at every
    /// replay: no closure, nothing allocated unless it fails.
    let launch (exec: nativeint) (stream: nativeint) : Result<unit, string> =
        match graphLaunch.Value with
        | Ok f ->
            let code = f.Invoke(exec, stream)
            if code = 0 then Ok() else Error $"cuGraphLaunch failed with CUDA error %d{code}"
        | Error e -> Error e

    let destroyGraph (graph: nativeint) : Result<unit, string> =
        graphDestroy.Value |> Result.bind (fun f -> check "cuGraphDestroy" (f.Invoke graph))

    let destroyExec (exec: nativeint) : Result<unit, string> =
        graphExecDestroy.Value |> Result.bind (fun f -> check "cuGraphExecDestroy" (f.Invoke exec))

    let private memcpyDtoHAsync = bind<CuMemcpyDtoHAsync> "cuMemcpyDtoHAsync_v2"

    /// Queues a copy of <paramref name="bytes"/> bytes from device address
    /// <paramref name="source"/> to host address <paramref name="destination"/> on
    /// <paramref name="stream"/> (the host memory stays fixed until the stream is synchronized).
    /// Called by every download: nothing allocated unless it fails.
    let copyToHost (destination: nativeint) (source: nativeint) (bytes: int64) (stream: nativeint) : Result<unit, string> =
        match memcpyDtoHAsync.Value with
        | Ok f ->
            let code = f.Invoke(destination, source, unativeint bytes, stream)
            if code = 0 then Ok() else Error $"cuMemcpyDtoHAsync failed with CUDA error %d{code}"
        | Error e -> Error e
