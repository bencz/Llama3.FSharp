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

    /// Writes <paramref name="path"/> through a temporary file next to it (its name, a unique part
    /// and .tmp, which removeTemporaries sweeps after a crash): <paramref name="write"/> fills it,
    /// it is flushed to the device when <paramref name="flush"/> (then a power cut leaves the old
    /// file, the new one or none, never a name on bytes that never arrived), and renamed over the
    /// target. A failure (cancellation included) deletes the temporary file and propagates. The
    /// directory is not flushed (replaceFile does).
    let writeThrough (path: string) (bufferSize: int) (flush: bool) (write: FileStream -> unit) =
        let temporary = path + "." + Guid.NewGuid().ToString "N" + ".tmp"
        try
            do
                use stream = new FileStream(temporary, FileMode.CreateNew, FileAccess.ReadWrite, FileShare.None, bufferSize)
                write stream
                if flush then stream.Flush true
            File.Move(temporary, path, true)
        with _ ->
            (try File.Delete temporary with _ -> ())
            reraise ()

    /// Deletes the temporary files (*.tmp) a crash inside writeThrough left in
    /// <paramref name="directory"/>, when it exists. For a directory no other writer uses at the
    /// time (the caller holds its claim).
    let removeTemporaries (directory: string) =
        if Directory.Exists directory then
            for t in Directory.GetFiles(directory, "*.tmp") do File.Delete t

    /// Deletes the temporary files of <paramref name="path"/> alone (its name, a part, .tmp): in a
    /// directory others write to, a leftover of this file is swept and another file's live
    /// temporary is left alone (a temporary of this file another writer holds open is skipped).
    let removeTemporariesOf (path: string) =
        let directory = Path.GetDirectoryName(Path.GetFullPath path)
        if Directory.Exists directory then
            for t in Directory.GetFiles(directory, Path.GetFileName path + ".*.tmp") do
                try File.Delete t with :? IOException | :? UnauthorizedAccessException -> ()

    /// Replaces <paramref name="path"/> with <paramref name="contents"/> so that after a crash the
    /// file holds either its old contents or the new ones, never a mix: writeThrough, then the
    /// directory flushed.
    let replaceFile (path: string) (contents: ReadOnlySpan<byte>) =
        let full = Path.GetFullPath path
        let bytes = contents.ToArray()
        writeThrough full 1 true (fun stream -> stream.Write(bytes, 0, bytes.Length))
        syncDirectory (Path.GetDirectoryName full)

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
