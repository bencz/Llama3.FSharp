namespace Llama3.Storage

open System
open System.IO
open System.Text

/// Why a directory could not be claimed.
type ClaimError =
    /// Another holder (this process or another one) has it.
    | Held of path: string
    | Unavailable of path: string * reason: string

/// Exclusive ownership of a directory for as long as the claim lives: an operating-system lock on
/// a lock file inside it (flock on Unix, a share-none handle on Windows). Two processes, or two
/// owners in one process, can never write the same directory at once; the lock vanishes with the
/// process, so a crash never leaves a directory claimed.
[<Sealed>]
type DirectoryClaim private (path: string, handle: FileStream) =

    /// Name of the lock file inside a claimed directory.
    static member LockFileName = ".lock"

    /// Whether opening the lock file failed because another holder has the lock: the runtime
    /// reports ERROR_SHARING_VIOLATION (32) or ERROR_LOCK_VIOLATION (33) on Windows, and flock's
    /// EWOULDBLOCK errno on Unix (11 on Linux, 35 on macOS and the BSDs).
    static member internal IsHeldByOther(ex: IOException) =
        let code = ex.HResult &&& 0xFFFF
        if OperatingSystem.IsWindows() then code = 32 || code = 33
        elif OperatingSystem.IsLinux() || OperatingSystem.IsAndroid() then code = 11
        else code = 35

    /// The runtime stops taking file locks when this variable is set; claims would not exclude.
    static member internal LockingDisabled =
        match Environment.GetEnvironmentVariable "DOTNET_SYSTEM_IO_DISABLEFILELOCKING" with
        | null -> false
        | v -> v = "1" || v.Equals("true", StringComparison.OrdinalIgnoreCase)

    /// Claims <paramref name="directory"/>, creating it when missing.
    static member Acquire(directory: string) : Result<DirectoryClaim, ClaimError> =
        let full =
            try Ok(Durable.createDirectory directory)
            with ex -> Error(Unavailable(directory, ex.Message))
        match full with
        | Error e -> Error e
        | Ok full when DirectoryClaim.LockingDisabled ->
            Error(Unavailable(full, "DOTNET_SYSTEM_IO_DISABLEFILELOCKING is set: the runtime takes no file locks, so the claim would not be exclusive"))
        | Ok full ->
            let lockPath = Path.Combine(full, DirectoryClaim.LockFileName)
            try
                let stream = new FileStream(lockPath, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None, 1, FileOptions.None)
                // The holder's identity, for people inspecting a directory; never read back.
                let owner = Encoding.ASCII.GetBytes($"pid %d{Environment.ProcessId} since %d{DateTimeOffset.UtcNow.ToUnixTimeMilliseconds()}\n")
                stream.SetLength 0L
                stream.Write(owner, 0, owner.Length)
                stream.Flush false
                Ok(new DirectoryClaim(full, stream))
            with
            | :? IOException as ex when DirectoryClaim.IsHeldByOther ex -> Error(Held full)
            | :? IOException as ex -> Error(Unavailable(full, ex.Message))
            | :? UnauthorizedAccessException as ex -> Error(Unavailable(full, ex.Message))

    /// The claimed directory (absolute).
    member _.Path = path

    interface IDisposable with
        member _.Dispose() = handle.Dispose()
