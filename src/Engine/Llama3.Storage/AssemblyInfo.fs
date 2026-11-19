namespace Llama3.Storage

open System.Runtime.CompilerServices

// The record and index formats and the segment offset tables are internal; the tests check them
// directly.
[<assembly: InternalsVisibleTo("Llama3.StorageTests")>]
do ()
