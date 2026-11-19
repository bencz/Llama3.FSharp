namespace Llama3.Storage

open System.Runtime.CompilerServices

// The record format and the location index are internal; the tests check them directly.
[<assembly: InternalsVisibleTo("Llama3.StorageTests")>]
do ()
