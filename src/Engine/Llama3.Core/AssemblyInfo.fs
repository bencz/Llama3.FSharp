namespace Llama3.Core

open System.Runtime.CompilerServices

// The tests compare the pre-tokenizer's pieces (CascadeSplitter) with the models' own tokenizers.
[<assembly: InternalsVisibleTo("Llama3.CpuTests")>]
do ()
