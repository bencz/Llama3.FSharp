/// Arguments every backend refuses the same way (Llama3.Core.OperationChecks), and calls at the
/// limits every backend accepts: one list of each, run on every backend.
module Llama3.Tests.BackendContracts

open System
open Llama3.Core

/// The pools, buffers and indices a contract made on a backend, and its calls: the invalid ones
/// (a name, the call, the exact exception type) and those at the limits that must pass.
type Contract =
    { Invalid: (string * (unit -> unit) * Type)[]
      Valid: (string * (unit -> unit))[]
      Resources: IDisposable list }

    interface IDisposable with
        member c.Dispose() = for r in c.Resources do r.Dispose()

/// The contract on <paramref name="b"/>. Every invalid call fails in the contract's checks before
/// touching data (see refusedByContract); every valid call sits at a limit (the last layer, block
/// or index, a count equal to what is listed, a host array of exactly the size needed).
let rec contractOn (b: IComputeBackend) : Contract =
    let resources = ResizeArray<IDisposable>()
    try build b resources
    with _ ->
        // What was made before a failure is released.
        for r in resources do r.Dispose()
        reraise ()

and private build (b: IComputeBackend) (resources: ResizeArray<IDisposable>) : Contract =
    let kvHeads, headDim, heads, blocks, blockSize, layers = 2, 8, 4, 4, 4, 2
    let keep (r: 'T when 'T :> IDisposable) =
        resources.Add r
        r
    let pool = keep (b.CreateKvPool(blocks, blockSize, layers, kvHeads, headDim, true))
    let bare = keep (b.CreateKvPool(blocks, blockSize, layers, kvHeads, headDim, false))
    let buffer (rows: int) (columns: int) = keep (b.Allocate(rows, columns))
    let indices (values: int[]) =
        let i = keep (b.AllocateIndices values.Length)
        b.UploadIndices(values, i, values.Length)
        i
    let width = heads * headDim
    let kvWidth = kvHeads * headDim
    let q, output, narrow = buffer 2 width, buffer 2 width, buffer 2 (width - 1)
    let k, v, narrowKv = buffer 2 kvWidth, buffer 2 kvWidth, buffer 2 (kvWidth - 1)
    let two, one = indices [| 0; 1 |], indices [| 0 |]
    // A slot per block, at the ends of the pool: the last of the first block and of the last one.
    let edges = indices [| blockSize - 1; blocks * blockSize - 1 |]
    let rows = { TableOffsets = indices [| 0; 0 |]; Lengths = indices [| 1; 2 |]; Tables = indices [| blocks - 1 |] }
    let spec = { NumHeads = heads; NumKvHeads = kvHeads; HeadDim = headDim }
    let rope =
        { Mode = Interleaved
          HeadDim = headDim
          NumHeads = heads
          NumKvHeads = kvHeads
          Frequencies = RopeFrequencies.compute headDim 10000.0f 4096 RopeScaling.None ReadOnlySpan.Empty
          Magnitude = 1.0f }
    // Written out (not KvBlockLayout's), so the contract checks the layout: the block, then its summaries.
    let floats = layers * 2 * kvHeads * blockSize * headDim + layers * kvHeads * 2 * headDim
    let ranked, weights = buffer 4 width, buffer 2 2
    let outOfRange = typeof<ArgumentOutOfRangeException>
    let invalid = typeof<ArgumentException>
    { Invalid =
        [| "summaries of a pool without them", (fun () -> b.SummarizeKeys(bare, 0, two, two, 1)), invalid
           "summaries of a layer outside the pool", (fun () -> b.SummarizeKeys(pool, layers, two, two, 1)), outOfRange
           "more summaries than rows listed", (fun () -> b.SummarizeKeys(pool, 0, two, two, 3)), outOfRange
           "a negative summary count", (fun () -> b.SummarizeKeys(pool, 0, two, two, -1)), outOfRange
           "attention over rows past the buffer", (fun () -> b.Attention(output, q, 3, pool, 0, rows, spec)), outOfRange
           "attention over negative rows", (fun () -> b.Attention(output, q, -1, pool, 0, rows, spec)), outOfRange
           "attention into output rows too short", (fun () -> b.Attention(narrow, q, 2, pool, 0, rows, spec)), invalid
           "attention from query rows too short", (fun () -> b.Attention(output, narrow, 2, pool, 0, rows, spec)), invalid
           "attention with another pool's heads", (fun () -> b.Attention(output, q, 2, pool, 0, rows, { spec with NumKvHeads = 1 })), invalid
           "attention with heads not a multiple", (fun () -> b.Attention(output, q, 2, pool, 0, rows, { spec with NumHeads = 3 })), invalid
           "attention in a layer outside the pool", (fun () -> b.Attention(output, q, 2, pool, layers, rows, spec)), outOfRange
           "attention with fewer table offsets than rows", (fun () -> b.Attention(output, q, 2, pool, 0, { rows with TableOffsets = one }, spec)), invalid
           "attention with fewer lengths than rows", (fun () -> b.Attention(output, q, 2, pool, 0, { rows with Lengths = one }, spec)), invalid
           "rope over rows past the buffer", (fun () -> b.Rope(q, k, 3, two, rope)), outOfRange
           "rope with fewer positions than rows", (fun () -> b.Rope(q, k, 2, one, rope)), invalid
           "rope with fewer frequencies than pairs", (fun () -> b.Rope(q, k, 2, two, { rope with Frequencies = rope.Frequencies.[1..] })), invalid
           "rope with a magnitude that is not finite", (fun () -> b.Rope(q, k, 2, two, { rope with Magnitude = Single.NaN })), invalid
           "rope on query rows too short", (fun () -> b.Rope(narrow, k, 2, two, rope)), invalid
           "rope on key rows too short", (fun () -> b.Rope(q, narrowKv, 2, two, rope)), invalid
           "KV writes in a layer outside the pool", (fun () -> b.WriteKv(pool, layers, k, v, 2, two)), outOfRange
           "KV writes with fewer slots than rows", (fun () -> b.WriteKv(pool, 0, k, v, 2, one)), invalid
           "KV writes from key rows too short", (fun () -> b.WriteKv(pool, 0, narrowKv, v, 2, two)), invalid
           "KV writes from value rows too short", (fun () -> b.WriteKv(pool, 0, k, narrowKv, 2, two)), invalid
           "gathering more rows than indices", (fun () -> b.GatherRows(output, q, one, 2)), outOfRange
           "gathering into rows too short", (fun () -> b.GatherRows(narrow, q, two, 2)), invalid
           "scattering more rows than indices", (fun () -> b.ScatterRows(output, q, one, 2)), outOfRange
           "scattering rows past the input", (fun () -> b.ScatterRows(output, q, two, 3)), outOfRange
           "weighted rows of mismatched shapes", (fun () -> b.AddWeightedRows(output, ranked, weights, 3, 2)), invalid
           "more copies than sources", (fun () -> b.CopyBlocks(pool, [| 0 |], [| 1; 2 |], 2)), outOfRange
           "a copy from outside the pool", (fun () -> b.CopyBlocks(pool, [| blocks |], [| 1 |], 1)), outOfRange
           "a copy to outside the pool", (fun () -> b.CopyBlocks(pool, [| 1 |], [| -1 |], 1)), outOfRange
           "a negative copy count", (fun () -> b.CopyBlocks(pool, [| 0 |], [| 1 |], -1)), outOfRange
           "reading more blocks than listed", (fun () -> b.ReadBlocks(pool, [| 0 |], 2, Array.zeroCreate (2 * floats))), outOfRange
           "reading a negative count", (fun () -> b.ReadBlocks(pool, [| 0 |], -1, Array.zeroCreate floats)), outOfRange
           "reading into a short array", (fun () -> b.ReadBlocks(pool, [| 0; 1 |], 2, Array.zeroCreate (2 * floats - 1))), invalid
           "reading a block outside the pool", (fun () -> b.ReadBlocks(pool, [| blocks |], 1, Array.zeroCreate floats)), outOfRange
           "writing more blocks than listed", (fun () -> b.WriteBlocks(pool, [| 0 |], 2, Array.zeroCreate (2 * floats))), outOfRange
           "writing a negative count", (fun () -> b.WriteBlocks(pool, [| 0 |], -1, Array.zeroCreate floats)), outOfRange
           "writing from a short array", (fun () -> b.WriteBlocks(pool, [| 0; 1 |], 2, Array.zeroCreate (2 * floats - 1))), invalid
           "writing a block outside the pool", (fun () -> b.WriteBlocks(pool, [| -1 |], 1, Array.zeroCreate floats)), outOfRange
           "a group with an empty buffer", (fun () -> b.AllocateMany([| struct (2, 3); struct (0, 4) |], [| 2 |]) |> ignore), invalid
           "a group with a negative index length", (fun () -> b.AllocateMany([| struct (2, 3) |], [| 2; -1 |]) |> ignore), invalid |]
      Valid =
        [| "a group of buffers and indices of odd sizes",
           (fun () ->
               let struct (buffers, indexBuffers, owner) = b.AllocateMany([| struct (3, 5); struct (1, 1); struct (7, 33) |], [| 1; 9 |])
               for x in buffers do x.Dispose()
               for i in indexBuffers do i.Dispose()
               owner.Dispose())
           "summaries of every row listed, in the last layer", (fun () -> b.SummarizeKeys(pool, layers - 1, edges, two, 2))
           "no summary at all", (fun () -> b.SummarizeKeys(pool, 0, two, two, 0))
           "KV writes in the last layer, at the ends of the pool", (fun () -> b.WriteKv(pool, layers - 1, k, v, 2, edges))
           "attention of every row, in the last layer", (fun () -> b.Attention(output, q, 2, pool, layers - 1, rows, spec))
           "rope with a position per row", (fun () -> b.Rope(q, k, 2, two, rope))
           "gathering as many rows as indices", (fun () -> b.GatherRows(output, q, two, 2))
           "scattering every input row", (fun () -> b.ScatterRows(output, q, two, 2))
           "weighted rows of matching shapes", (fun () -> b.AddWeightedRows(output, ranked, weights, 2, 2))
           "a copy into the last block", (fun () -> b.CopyBlocks(pool, [| 0 |], [| blocks - 1 |], 1))
           "reading the last block into an exact array", (fun () -> b.ReadBlocks(pool, [| blocks - 1 |], 1, Array.zeroCreate floats))
           "writing the last block from an exact array", (fun () -> b.WriteBlocks(pool, [| blocks - 1 |], 1, Array.zeroCreate floats)) |]
      Resources = List.ofSeq resources }

/// Whether <paramref name="call"/> raised exactly <paramref name="expected"/> from the contract's
/// checks (their messages name the operation), not from what an unchecked call would hit later.
let refusedByContract (call: unit -> unit) (expected: Type) =
    let e = Xunit.Record.Exception(fun () -> call ())
    let operations =
        [ "SummarizeKeys:"; "Attention:"; "Rope:"; "WriteKv:"; "GatherRows:"; "ScatterRows:"; "AddWeightedRows:"; "CopyBlocks:"
          "ReadBlocks:"; "WriteBlocks:"; "AllocateMany:" ]
    let ok = not (isNull e) && e.GetType() = expected && operations |> List.exists e.Message.Contains
    struct (ok, e)
