namespace Llama3.Mind

open System
open System.Buffers
open System.Security.Cryptography
open System.Text

/// Turns a user or chat name into one directory segment that can never leave the directory it is
/// placed in, never collides with the segment of another name, and means the same on every file
/// system.
///
/// Names are identifiers given by the host and compared exactly (ordinally, code unit by code unit):
/// two names that differ in any way, case or Unicode form included, are two names.
///
/// A name made only of lowercase ASCII letters, digits, '_' and '-', at most 64 characters long and
/// not a Windows device name, is kept as it is. Any other name becomes '%' followed by the whole
/// SHA-256 of its UTF-8 bytes, in lowercase hex: distinct names map to distinct segments (a
/// collision would need a SHA-256 collision, even for names an attacker chooses), and '%' never
/// appears in a kept name.
/// Uppercase is hashed, not kept, because macOS and Windows fold case in file names: "Alice" and
/// "alice" must not meet in one directory there.
module MindNames =

    /// Longest name kept as it is.
    [<Literal>]
    let MaxPlainLength = 64

    /// Characters of a hashed segment: '%' and 64 hex digits.
    [<Literal>]
    let HashedLength = 65

    let private strictUtf8 = UTF8Encoding(false, true)

    let private plainChars = SearchValues.Create "abcdefghijklmnopqrstuvwxyz0123456789_-"

    /// Windows device names (con, prn, aux, nul, com0-9, lpt0-9) open the device, not a directory.
    let private isDeviceName (name: string) =
        match name with
        | "con" | "prn" | "aux" | "nul" -> true
        | _ -> name.Length = 4 && (name.StartsWith("com", StringComparison.Ordinal) || name.StartsWith("lpt", StringComparison.Ordinal)) && Char.IsAsciiDigit name.[3]

    /// Whether a name is kept as its own segment.
    let isPlain (name: string) =
        name.Length >= 1 && name.Length <= MaxPlainLength && not (isDeviceName name)
        && name.AsSpan().IndexOfAnyExcept plainChars < 0

    /// Whether every UTF-16 code unit belongs to a well-formed scalar value (no lone surrogate).
    let private isWellFormed (name: string) =
        let mutable i = 0
        let mutable ok = true
        while ok && i < name.Length do
            let c = name.[i]
            if Char.IsHighSurrogate c then
                if i + 1 < name.Length && Char.IsLowSurrogate name.[i + 1] then i <- i + 2 else ok <- false
            elif Char.IsLowSurrogate c then ok <- false
            else i <- i + 1
        ok

    /// The directory segment for <paramref name="name"/>, or why the name is not acceptable (empty,
    /// or not well-formed Unicode: a lone surrogate would make two names encode alike).
    let segment (name: string) : Result<string, string> =
        if String.IsNullOrEmpty name then Error "a name is not empty"
        elif isPlain name then Ok name
        elif not (isWellFormed name) then Error "a name is well-formed Unicode (it holds a lone surrogate)"
        else
            let digest = SHA256.HashData(strictUtf8.GetBytes name)
            Ok("%" + Convert.ToHexStringLower digest)
