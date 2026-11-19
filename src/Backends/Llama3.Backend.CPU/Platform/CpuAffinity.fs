namespace Llama3.Backend.Cpu

open System
open System.Runtime.InteropServices

/// Restricts the calling thread to a set of CPUs (Linux sched_setaffinity, the mask passed as
/// bytes).
module CpuAffinity =

    module private Native =
        [<DllImport("libc", EntryPoint = "sched_setaffinity", SetLastError = true)>]
        extern int sched_setaffinity(int pid, unativeint size, byte[] mask)

    /// The cpu_set_t bytes selecting <paramref name="cpus"/>: bit cpu &amp;&amp;&amp; 7 of byte
    /// cpu &gt;&gt;&gt; 3, the length rounded up to whole 64-bit words.
    let mask (cpus: int[]) : byte[] =
        if cpus.Length = 0 then invalidArg (nameof cpus) "At least one CPU"
        for cpu in cpus do
            if cpu < 0 then invalidArg (nameof cpus) "A CPU number is not negative"
        let bytes = Array.zeroCreate<byte> (((Array.max cpus >>> 6) + 1) * 8)
        for cpu in cpus do bytes.[cpu >>> 3] <- bytes.[cpu >>> 3] ||| (1uy <<< (cpu &&& 7))
        bytes

    /// Restricts the calling thread to <paramref name="cpus"/>; false where that is not available
    /// (another OS, a container that refuses it).
    let pin (cpus: int[]) : bool =
        if not (OperatingSystem.IsLinux()) then false
        else
            let m = mask cpus
            try Native.sched_setaffinity (0, unativeint m.Length, m) = 0
            with
            | :? DllNotFoundException
            | :? EntryPointNotFoundException -> false
