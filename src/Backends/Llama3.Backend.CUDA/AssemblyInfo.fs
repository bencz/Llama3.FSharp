namespace Llama3.Backend.Cuda

open System.Runtime.CompilerServices

// The upload ring's size is internal to the backend; the tests make it small to watch it wrap.
[<assembly: InternalsVisibleTo("Llama3.CudaTests")>]
do ()
