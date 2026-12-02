/// File helpers shared by every test project (linked, not referenced; they depend on nothing of
/// the engine, so the storage tests link them too).
module Llama3.Tests.TestFiles

open System.IO

/// Runs <paramref name="f"/> in a fresh directory under the system's temporary folder (named
/// with <paramref name="prefix"/>), removed with everything in it afterwards, also when f fails.
let inTempDirectory (prefix: string) (f: string -> 'T) : 'T =
    let dir = Directory.CreateTempSubdirectory(prefix).FullName
    try f dir
    finally Directory.Delete(dir, true)
