namespace Llama3.Storage

open System
open System.IO
open System.Runtime.InteropServices

module internal NativeFs =

    [<DllImport("libc", EntryPoint = "open", SetLastError = true)>]
    extern int sysOpen(string path, int flags)

    [<DllImport("libc", EntryPoint = "fsync", SetLastError = true)>]
    extern int sysFsync(int fd)

    [<DllImport("libc", EntryPoint = "close", SetLastError = true)>]
    extern int sysClose(int fd)

/// What makes a file change survive a power cut: data flushed to the device, and the directory
/// entry that names the file flushed too (a rename or a new file is only durable once its directory
/// is).
module Durable =

    /// Flushes the directory <paramref name="path"/> to the device, so entries created, renamed or
    /// removed in it survive a power cut. On Windows, NTFS journals directory metadata itself.
    let syncDirectory (path: string) =
        if not (OperatingSystem.IsWindows()) then
            // EINTR (4): a signal interrupted the call before it did anything; call it again.
            let rec retry (call: unit -> int) =
                let result = call ()
                if result < 0 && Marshal.GetLastPInvokeError() = 4 then retry call else result
            // O_RDONLY (0): a directory opens read-only on Linux and macOS without O_DIRECTORY,
            // whose value differs between architectures.
            let fd = retry (fun () -> NativeFs.sysOpen(path, 0))
            if fd < 0 then
                raise (IOException($"Cannot open directory '%s{path}' to flush it (errno %d{Marshal.GetLastPInvokeError()})"))
            try
                if retry (fun () -> NativeFs.sysFsync fd) <> 0 then
                    raise (IOException($"Cannot flush directory '%s{path}' (errno %d{Marshal.GetLastPInvokeError()})"))
            finally
                NativeFs.sysClose fd |> ignore

    /// Replaces <paramref name="path"/> with <paramref name="contents"/> so that after a crash the
    /// file holds either its old contents or the new ones, never a mix: the bytes go to a temporary
    /// file in the same directory, are flushed, renamed over the target, and the directory is
    /// flushed.
    let replaceFile (path: string) (contents: ReadOnlySpan<byte>) =
        let full = Path.GetFullPath path
        let directory = Path.GetDirectoryName full
        let temporary = full + ".tmp"
        do
            use stream = new FileStream(temporary, FileMode.Create, FileAccess.Write, FileShare.None, 1, FileOptions.None)
            stream.Write contents
            stream.Flush true
        File.Move(temporary, full, true)
        syncDirectory directory

    /// Creates <paramref name="path"/> and every missing parent, flushing each directory whose
    /// entries changed, so a directory that was created stays created after a crash.
    let createDirectory (path: string) =
        let full = Path.GetFullPath path
        let missing = Collections.Generic.Stack<string>()
        let mutable current = full
        while not (String.IsNullOrEmpty current) && not (Directory.Exists current) do
            missing.Push current
            current <- Path.GetDirectoryName current
        while missing.Count > 0 do
            let directory = missing.Pop()
            Directory.CreateDirectory directory |> ignore
            syncDirectory (Path.GetDirectoryName directory)
        full
