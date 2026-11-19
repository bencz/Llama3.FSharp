/// Names of users and chats as directory segments: kept, hashed, exact, collision-free and unable
/// to leave the root, for names of every script and for hostile ones.
module Llama3.Tests.NameTests

open System
open System.Collections.Generic
open System.IO
open System.Text
open System.Text.RegularExpressions
open Xunit
open Llama3.Mind

let private segmentOk (name: string) =
    match MindNames.segment name with
    | Ok s -> s
    | Error e -> failwith $"%s{name}: %s{e}"

let private shape = Regex(@"^([a-z0-9_-]{1,64}|%[0-9a-f]{64})$", RegexOptions.CultureInvariant)

[<Fact>]
let ``plain names are kept and every other name is hashed`` () =
    for name in [ "alice"; "a"; "chat-2026_11"; "0"; "-"; "_"; String('x', 64) ] do
        Assert.Equal(name, segmentOk name)
    for name in [ "Alice"; "ALICE"; String('x', 65); "a b"; "a.b"; "."; ".."; "a/b"; "a\\b"; "%"; "%abc"; "con"; "nul"; "com1"; "lpt9"; "com0"; "a\u0000b"; "caf\u00e9"; "\u4f60\u597d"; " "; "\t" ] do
        let s = segmentOk name
        Assert.StartsWith("%", s)
        Assert.Equal(MindNames.HashedLength, s.Length)
        Assert.Matches(shape, s)
    // Device names only when exact: longer or shorter names that merely start like them are plain.
    for name in [ "com"; "com10"; "console"; "nulls"; "lpt" ] do
        Assert.Equal(name, segmentOk name)

[<Fact>]
let ``empty names and lone surrogates are refused`` () =
    // Built at run time: the compiler turns a lone surrogate in a literal into U+FFFD.
    let lone (code: int) = string (char code)
    for name in [ ""; lone 0xD800; "a" + lone 0xDC00; lone 0xDC00 + lone 0xD800; "x" + lone 0xD83D; lone 0xDBFF + "y" ] do
        match MindNames.segment name with
        | Error _ -> ()
        | Ok s -> failwith $"accepted %A{name} as %s{s}"
    Assert.True(MindNames.segment null |> Result.isError)

[<Fact>]
let ``names are exact: case and Unicode form make different names`` () =
    // Precomposed and decomposed forms of the same text, in several scripts.
    for composed, decomposed in [ "Jos\u00e9", "Jose\u0301"; "\u00c5ngstr\u00f6m", "A\u030angstro\u0308m"; "\uac00", "\u1100\u1161"; "\u1e9b\u0323", "\u017f\u0323\u0307" ] do
        Assert.NotEqual<string>(segmentOk composed, segmentOk decomposed)
        Assert.Equal(segmentOk composed, segmentOk (String(composed.ToCharArray())))
    Assert.NotEqual<string>(segmentOk "Alice", segmentOk "alice")
    Assert.NotEqual<string>(segmentOk "Alice", segmentOk "ALICE")
    // A segment that looks like a hash is itself hashed: no name can claim another's directory.
    let hashed = segmentOk "Bob"
    Assert.NotEqual<string>(hashed, segmentOk hashed)

[<Fact>]
let ``random names of every script map to distinct segments that stay inside the root`` () =
    let root = Path.GetFullPath(Path.Combine(Path.GetTempPath(), "root"))
    let rng = Random 17
    let ranges = [| 0x20, 0x7E; 0xA0, 0x24F; 0x370, 0x3FF; 0x400, 0x4FF; 0x590, 0x6FF; 0x900, 0x97F; 0xE00, 0xE7F; 0x3040, 0x30FF; 0x4E00, 0x9FFF; 0xAC00, 0xD7A3; 0x1F300, 0x1FAFF; 0x10000, 0x1007F; 0x300, 0x36F |]
    let seen = Dictionary<string, string>()
    for _ in 1 .. 50000 do
        let sb = StringBuilder()
        for _ in 1 .. rng.Next(1, 80) do
            let lo, hi = ranges.[rng.Next ranges.Length]
            sb.Append(Char.ConvertFromUtf32(rng.Next(lo, hi + 1))) |> ignore
        let name = sb.ToString()
        let s = segmentOk name
        Assert.Matches(shape, s)
        let full = Path.GetFullPath(Path.Combine(root, s))
        Assert.Equal(root, Path.GetDirectoryName full)
        match seen.TryGetValue s with
        | true, other -> Assert.Equal(other, name)
        | _ -> seen.[s] <- name
    Assert.True(seen.Count > 49000)
