namespace Llama3.Backend.Cpu

open System
open System.IO
open System.Runtime.InteropServices
open System.Text.RegularExpressions

/// Physical CPU topology. SIMD-bound kernels gain nothing from SMT siblings (two hyper-threads of a
/// core share its vector units) and suffer when a sibling is preempted mid-job, so the default
/// worker count is the number of physical cores the process may actually use.
module CpuTopology =

    module private Native =
        [<DllImport("kernel32.dll", SetLastError = true)>]
        extern bool GetLogicalProcessorInformationEx(int relationship, byte[] buffer, uint32& returnedLength)

        [<DllImport("libc", EntryPoint = "sysctlbyname", SetLastError = true)>]
        extern int sysctlbyname(string name, int& value, unativeint& size, nativeint newValue, unativeint newSize)

        [<DllImport("libc", EntryPoint = "sysctlbyname", SetLastError = true)>]
        extern int sysctlbyname64(string name, int64& value, unativeint& size, nativeint newValue, unativeint newSize)

    /// Parses a Linux CPU list such as "0-7,16-23".
    let parseCpuList (text: string) : Set<int> =
        text.Trim().Split(',', StringSplitOptions.RemoveEmptyEntries)
        |> Array.collect (fun part ->
            match part.Split('-') with
            | [| single |] -> [| int single |]
            | [| first; last |] -> [| int first .. int last |]
            | _ -> raise (FormatException $"Invalid CPU list '%s{text}'"))
        |> Set.ofArray

    /// Linux: distinct cores (core_cpus_list) among the CPUs allowed to this process (affinity,
    /// cpusets of containers), so SMT siblings inside the allowed set are not double counted.
    let private linuxPhysicalCores () =
        let root = "/sys/devices/system/cpu"
        if not (Directory.Exists root) then None
        else
            let allowed =
                File.ReadLines "/proc/self/status"
                |> Seq.tryFind (fun l -> l.StartsWith("Cpus_allowed_list:", StringComparison.Ordinal))
                |> Option.map (fun l -> parseCpuList (l.Substring(l.IndexOf ':' + 1)))
            let cores =
                Directory.EnumerateDirectories(root, "cpu*")
                |> Seq.choose (fun d ->
                    let m = Regex.Match(Path.GetFileName d, "^cpu([0-9]+)$")
                    if not m.Success then None
                    else
                        let cpu = int m.Groups.[1].Value
                        let isAllowed = allowed |> Option.forall (Set.contains cpu)
                        let topology = Path.Combine(d, "topology")
                        let file =
                            [ "core_cpus_list"; "thread_siblings_list" ]
                            |> List.map (fun f -> Path.Combine(topology, f))
                            |> List.tryFind File.Exists
                        match isAllowed, file with
                        | true, Some f -> Some((File.ReadAllText f).Trim())
                        | _ -> None)
                |> Set.ofSeq
            if cores.IsEmpty then None else Some cores.Count

    /// Windows: one RelationProcessorCore record per physical core.
    let private windowsPhysicalCores () =
        let mutable length = 0u
        Native.GetLogicalProcessorInformationEx(0, null, &length) |> ignore
        if length = 0u then None
        else
            let buffer = Array.zeroCreate<byte> (int length)
            if not (Native.GetLogicalProcessorInformationEx(0, buffer, &length)) then None
            else
                let mutable offset = 0
                let mutable cores = 0
                while offset + 8 <= int length do
                    let relationship = BitConverter.ToInt32(buffer, offset)
                    let size = BitConverter.ToInt32(buffer, offset + 4)
                    if relationship = 0 then cores <- cores + 1
                    offset <- offset + max size 8
                if cores > 0 then Some cores else None

    /// macOS: hw.physicalcpu.
    let private macPhysicalCores () =
        let mutable value = 0
        let mutable size = unativeint sizeof<int>
        if Native.sysctlbyname ("hw.physicalcpu", &value, &size, 0n, 0un) = 0 && value > 0 then Some value else None

    /// Physical cores usable by this process (never more than the logical processors it may use,
    /// which already reflects affinity and container CPU quotas).
    let physicalCores =
        lazy
            (let logical = Environment.ProcessorCount
             let physical =
                 try
                     if OperatingSystem.IsLinux() then linuxPhysicalCores ()
                     elif OperatingSystem.IsWindows() then windowsPhysicalCores ()
                     elif OperatingSystem.IsMacOS() then macPhysicalCores ()
                     else None
                 with
                 | :? IOException | :? UnauthorizedAccessException | :? FormatException
                 | :? DllNotFoundException | :? EntryPointNotFoundException -> None
             max 1 (min logical (defaultArg physical logical)))

    /// Per-core data cache sizes in bytes.
    [<Struct>]
    type DataCaches = { L1: int64; L2: int64 }

    /// Sizes assumed when the OS does not report its caches (no larger than the caches of typical
    /// current cores, so tiles built from them usually still fit).
    let private fallbackCaches = { L1 = 32L * 1024L; L2 = 256L * 1024L }

    /// Linux sysfs size strings: "48K", "1280K", "2M".
    let parseCacheSize (text: string) =
        let t = text.Trim()
        if t.EndsWith 'K' then int64 (t.TrimEnd 'K') * 1024L
        elif t.EndsWith 'M' then int64 (t.TrimEnd 'M') * 1024L * 1024L
        else int64 t

    /// Linux: the level 1 data and level 2 caches of CPU 0 (data or unified).
    let private linuxCaches () =
        let root = "/sys/devices/system/cpu/cpu0/cache"
        if not (Directory.Exists root) then None
        else
            let caches =
                Directory.EnumerateDirectories(root, "index*")
                |> Seq.choose (fun d ->
                    let read (f: string) =
                        let path = Path.Combine(d, f)
                        if File.Exists path then Some((File.ReadAllText path).Trim()) else None
                    match read "level", read "type", read "size" with
                    | Some level, Some kind, Some size when kind <> "Instruction" ->
                        let bytes = parseCacheSize size
                        if bytes > 0L then Some(int level, bytes) else None
                    | _ -> None)
                |> List.ofSeq
            let level n = caches |> List.tryPick (fun (l, size) -> if l = n then Some size else None)
            match level 1, level 2 with
            | Some l1, Some l2 -> Some { L1 = l1; L2 = l2 }
            | _ -> None

    /// Windows: RelationCache records (level at offset 8, size at 12, type at 16: 1 = instruction).
    let private windowsCaches () =
        let mutable length = 0u
        Native.GetLogicalProcessorInformationEx(2, null, &length) |> ignore
        if length = 0u then None
        else
            let buffer = Array.zeroCreate<byte> (int length)
            if not (Native.GetLogicalProcessorInformationEx(2, buffer, &length)) then None
            else
                let mutable offset = 0
                let mutable l1 = 0L
                let mutable l2 = 0L
                while offset + 20 <= int length do
                    let relationship = BitConverter.ToInt32(buffer, offset)
                    let size = BitConverter.ToInt32(buffer, offset + 4)
                    if relationship = 2 then
                        let level = int buffer.[offset + 8]
                        let bytes = int64 (BitConverter.ToUInt32(buffer, offset + 12))
                        let kind = BitConverter.ToInt32(buffer, offset + 16)
                        if kind <> 1 then
                            if level = 1 && l1 = 0L then l1 <- bytes
                            elif level = 2 && l2 = 0L then l2 <- bytes
                    offset <- offset + max size 8
                if l1 > 0L && l2 > 0L then Some { L1 = l1; L2 = l2 } else None

    /// macOS: hw.l1dcachesize and hw.l2cachesize.
    let private macCaches () =
        let read (name: string) =
            let mutable value = 0L
            let mutable size = unativeint sizeof<int64>
            if Native.sysctlbyname64 (name, &value, &size, 0n, 0un) = 0 && value > 0L then Some value else None
        match read "hw.l1dcachesize", read "hw.l2cachesize" with
        | Some l1, Some l2 -> Some { L1 = l1; L2 = l2 }
        | _ -> None

    /// The data caches of one core, as the OS reports them (conservative sizes otherwise).
    let dataCaches =
        lazy
            (let reported =
                try
                    if OperatingSystem.IsLinux() then linuxCaches ()
                    elif OperatingSystem.IsWindows() then windowsCaches ()
                    elif OperatingSystem.IsMacOS() then macCaches ()
                    else None
                with
                | :? IOException | :? UnauthorizedAccessException | :? FormatException | :? OverflowException
                | :? DllNotFoundException | :? EntryPointNotFoundException -> None
             defaultArg reported fallbackCaches)
