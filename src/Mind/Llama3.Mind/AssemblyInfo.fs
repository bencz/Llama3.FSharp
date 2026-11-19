namespace Llama3.Mind

open System.Runtime.CompilerServices

// The episode codec is internal; the tests check it directly.
[<assembly: InternalsVisibleTo("Llama3.MindTests")>]
do ()
