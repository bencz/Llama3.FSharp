namespace Llama3.Runtime

open System.Runtime.CompilerServices

// The tests read a session's blocks and pause the engine through its thread (SequenceEngine.Invoke).
[<assembly: InternalsVisibleTo("Llama3.CpuTests")>]
[<assembly: InternalsVisibleTo("Llama3.CudaTests")>]
do ()
