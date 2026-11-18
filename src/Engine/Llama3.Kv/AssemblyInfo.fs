namespace Llama3.Kv

open System.Runtime.CompilerServices

// The pool mutators are internal to the manager; the tests drive them directly.
[<assembly: InternalsVisibleTo("Llama3.KvTests")>]
do ()
