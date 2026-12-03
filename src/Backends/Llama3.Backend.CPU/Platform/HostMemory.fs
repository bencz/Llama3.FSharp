namespace Llama3.Backend.Cpu

open System
open System.IO
open Llama3.Core

/// Host memory as seen by the kernel (MemAvailable accounts for reclaimable page cache).
module internal HostMemory =
    let read () : MemoryInfo option =
        if not (OperatingSystem.IsLinux()) then None
        else
            try
                let values =
                    File.ReadLines "/proc/meminfo"
                    |> Seq.choose (fun line ->
                        let parts = line.Split([| ':'; ' ' |], StringSplitOptions.RemoveEmptyEntries)
                        if parts.Length >= 2 then Some(parts.[0], int64 parts.[1] * 1024L) else None)
                    |> Map.ofSeq
                match values.TryFind "MemAvailable", values.TryFind "MemTotal" with
                | Some free, Some total -> Some { Free = free; Total = total; AllocationGranularity = int64 Environment.SystemPageSize }
                | _ -> None
            with :? IOException | :? FormatException -> None
