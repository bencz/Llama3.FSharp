namespace Llama3.Core

open System

/// The argument checks of the backend operations (IComputeBackend) whose contract does not depend
/// on the backend, so that every backend refuses the same arguments with the same exception: an
/// index, a count or a layer out of range, or a row or column count beyond a buffer's, raises
/// ArgumentOutOfRangeException; a shape that does not fit the operation (rows too short for its
/// heads, fewer positions, slots or table entries than rows), a host array too short, or a pool
/// that lacks what the operation needs raises ArgumentException. A passing check allocates nothing
/// (a message is built only on failure). What only the host can check (the values of indices a
/// device holds) stays with the backend that can.
module OperationChecks =

    let private outOfRange (name: string) (value: obj) (message: string) : unit =
        raise (ArgumentOutOfRangeException(name, value, message))

    let private invalid (name: string) (message: string) : unit = raise (ArgumentException(message, name))

    /// A group of buffers (IComputeBackend.AllocateMany): every buffer of positive rows and columns
    /// whose values fit one int32-indexed buffer, every index buffer of positive length.
    let group (shapes: struct (int * int)[]) (indexLengths: int[]) =
        for struct (rows, columns) in shapes do
            if rows <= 0 || columns <= 0 then invalidArg (nameof shapes) $"AllocateMany: a buffer needs positive sizes, got %d{rows} x %d{columns}"
            if int64 rows * int64 columns > int64 Int32.MaxValue then invalidArg (nameof shapes) $"AllocateMany: %d{rows} x %d{columns} values exceed one buffer"
        for n in indexLengths do
            if n <= 0 then invalidArg (nameof indexLengths) $"AllocateMany: an index buffer needs a positive length, got %d{n}"

    /// The first <paramref name="rows"/> rows of <paramref name="b"/> exist.
    let bufferRows (b: IBuffer) (rows: int) (what: string) =
        if rows < 0 || rows > b.Rows then outOfRange what rows $"%s{what}: %d{rows} rows of a buffer of %d{b.Rows}"

    /// The first <paramref name="rows"/> rows of <paramref name="b"/> exist and hold
    /// <paramref name="columns"/> columns.
    let bufferRowsColumns (b: IBuffer) (rows: int) (columns: int) (what: string) =
        bufferRows b rows what
        if columns > b.Columns then outOfRange what columns $"%s{what}: %d{columns} columns of rows of %d{b.Columns}"

    /// <paramref name="layer"/> is a layer of <paramref name="pool"/>.
    let kvLayer (pool: IKvPool) (layer: int) (what: string) =
        if uint layer >= uint pool.Layers then outOfRange "layer" layer $"%s{what}: layer %d{layer} outside the pool's %d{pool.Layers}"

    /// SummarizeKeys: the pool keeps summaries, the layer is the pool's, and the count is within
    /// the summary rows listed.
    let summarizeKeys (pool: IKvPool) (layer: int) (summaryRows: IIndexBuffer) (count: int) =
        if not pool.HasKeySummaries then invalid "pool" "SummarizeKeys: this KV pool keeps no key summaries"
        kvLayer pool layer "SummarizeKeys"
        if count < 0 || count > summaryRows.Length then
            outOfRange "count" count $"SummarizeKeys: %d{count} rows of %d{summaryRows.Length} listed"

    /// Attention: the rows exist in the query and the output, which hold every head, the
    /// specification matches the pool (query heads a multiple of its KV heads), the layer is the
    /// pool's, and every row has a table offset and a length.
    let attention (output: IBuffer) (q: IBuffer) (rows: int) (pool: IKvPool) (layer: int) (attention: AttentionRows) (spec: AttentionSpec) =
        bufferRows q rows "Attention"
        bufferRows output rows "Attention"
        if q.Columns < spec.NumHeads * spec.HeadDim then invalid "q" "Attention: q rows too short for the heads"
        if output.Columns < spec.NumHeads * spec.HeadDim then invalid "output" "Attention: output rows too short for the heads"
        if spec.NumKvHeads <> pool.KvHeads || spec.HeadDim <> pool.HeadDim then invalid "spec" "Attention: spec does not match the pool"
        if spec.NumKvHeads <= 0 || spec.NumHeads % spec.NumKvHeads <> 0 then
            invalid "spec" "Attention: query heads must be a multiple of KV heads"
        kvLayer pool layer "Attention"
        if attention.TableOffsets.Length < rows || attention.Lengths.Length < rows then
            invalid "attention" "Attention: fewer table offsets or lengths than rows"

    /// CopyBlocks: the count is within the sources and destinations listed, and each is a block of
    /// the pool.
    let blockCopies (pool: IKvPool) (sources: int[]) (destinations: int[]) (count: int) =
        if count < 0 || count > sources.Length || count > destinations.Length then
            outOfRange "count" count "CopyBlocks: fewer sources or destinations than copies"
        for i in 0 .. count - 1 do
            if uint sources.[i] >= uint pool.Blocks then outOfRange "sources" sources.[i] $"CopyBlocks: source block %d{sources.[i]} outside the pool"
            if uint destinations.[i] >= uint pool.Blocks then
                outOfRange "destinations" destinations.[i] $"CopyBlocks: destination block %d{destinations.[i]} outside the pool"

    /// ReadBlocks and WriteBlocks (<paramref name="what"/>): the count is within the blocks listed,
    /// each a block of the pool, and the host array (<paramref name="side"/>, of
    /// <paramref name="length"/> floats) holds the blocks in the host layout (KvBlockLayout).
    let blockTransfer (what: string) (pool: IKvPool) (blocks: int[]) (count: int) (side: string) (length: int) =
        let floatsPerBlock = (KvBlockLayout.Of pool).HostFloats pool.HasKeySummaries
        if count < 0 || count > blocks.Length then outOfRange "count" count $"%s{what}: more blocks than listed"
        if int64 length < int64 count * floatsPerBlock then invalid side $"%s{what}: the %s{side} is shorter than the blocks"
        for i in 0 .. count - 1 do
            if uint blocks.[i] >= uint pool.Blocks then outOfRange "blocks" blocks.[i] $"%s{what}: block %d{blocks.[i]} outside the pool"

    /// Rope: the rows exist in q and k, which hold their heads, and every row has a position.
    let rope (q: IBuffer) (k: IBuffer) (rows: int) (positions: IIndexBuffer) (spec: RopeSpec) =
        bufferRows q rows "Rope"
        bufferRows k rows "Rope"
        if q.Columns < spec.NumHeads * spec.HeadDim then invalid "q" "Rope: q rows too short for the heads"
        if k.Columns < spec.NumKvHeads * spec.HeadDim then invalid "k" "Rope: k rows too short for the KV heads"
        if positions.Length < rows then invalid "positions" "Rope: fewer positions than rows"
        if isNull spec.Frequencies || spec.Frequencies.Length < spec.HeadDim / 2 then
            invalid "spec" "Rope: fewer frequencies than pairs"
        if not (Single.IsFinite spec.Magnitude) then invalid "spec" "Rope: magnitude not finite"

    /// WriteKv: the rows exist in k and v, which hold the pool's KV width, the layer is the pool's,
    /// and every row has a slot.
    let writeKv (pool: IKvPool) (layer: int) (k: IBuffer) (v: IBuffer) (rows: int) (slots: IIndexBuffer) =
        bufferRows k rows "WriteKv"
        bufferRows v rows "WriteKv"
        let kvDim = pool.KvHeads * pool.HeadDim
        if k.Columns < kvDim then invalid "k" "WriteKv: k rows shorter than the pool's KV width"
        if v.Columns < kvDim then invalid "v" "WriteKv: v rows shorter than the pool's KV width"
        kvLayer pool layer "WriteKv"
        if slots.Length < rows then invalid "slots" "WriteKv: fewer slots than rows"

    /// GatherRows: <paramref name="count"/> rows of the output exist and hold an input row, and
    /// every row has an index.
    let gatherRows (output: IBuffer) (x: IBuffer) (rowIndices: IIndexBuffer) (count: int) =
        bufferRows output count "GatherRows"
        if output.Columns < x.Columns then invalid "output" "GatherRows: output rows shorter than input rows"
        if count > rowIndices.Length then outOfRange "count" count $"GatherRows: %d{count} rows of %d{rowIndices.Length} indices"

    /// ScatterRows: <paramref name="count"/> rows of the input exist and fit an output row, and
    /// every row has an index.
    let scatterRows (output: IBuffer) (x: IBuffer) (rowIndices: IIndexBuffer) (count: int) =
        bufferRows x count "ScatterRows"
        if output.Columns < x.Columns then invalid "output" "ScatterRows: output rows shorter than input rows"
        if count > rowIndices.Length then outOfRange "count" count $"ScatterRows: %d{count} rows of %d{rowIndices.Length} indices"

    /// AddWeightedRows: the rows exist in the target and the weights, each row has
    /// <paramref name="ranks"/> weights and inputs, and the inputs cover a target row.
    let addWeightedRows (target: IBuffer) (x: IBuffer) (weights: IBuffer) (ranks: int) (rows: int) =
        bufferRows target rows "AddWeightedRows"
        bufferRows weights rows "AddWeightedRows"
        if ranks <= 0 || weights.Columns < ranks || x.Rows < rows * ranks || x.Columns < target.Columns then
            invalid "ranks" "AddWeightedRows: shapes do not match"

    /// ShortConvolution's histories: at float <paramref name="history"/> of a slot of
    /// <paramref name="floats"/>, <paramref name="lags"/> rows of <paramref name="channels"/>
    /// values <paramref name="stride"/> apart fit the slot.
    let convolutionHistory (floats: int) (history: int) (stride: int) (channels: int) (lags: int) =
        if history < 0 || stride < channels || lags < 1
           || int64 history + int64 (lags - 1) * int64 stride + int64 channels > int64 floats then
            invalid "history" $"ShortConvolution: %d{lags} histories of %d{channels} at %d{history}, stride %d{stride}, pass a slot of %d{floats} floats"

    /// CopyRows: both row ranges exist and the buffers are equally wide.
    let copyRows (source: IBuffer) (sourceRow: int) (destination: IBuffer) (destinationRow: int) (rows: int) =
        if source.Columns <> destination.Columns then invalid "destination" "CopyRows: buffers of different widths"
        if rows < 0 || sourceRow < 0 || destinationRow < 0 || int64 sourceRow + int64 rows > int64 source.Rows
           || int64 destinationRow + int64 rows > int64 destination.Rows then
            outOfRange "rows" rows $"CopyRows: rows [%d{sourceRow}, +%d{rows}) to [%d{destinationRow}, +%d{rows}) of %d{source.Rows} and %d{destination.Rows}"

    /// MixDepth's stacked states: <paramref name="count"/> states of <paramref name="rows"/> rows,
    /// <paramref name="stride"/> rows apart, as wide as the stream.
    let depthStates (states: IBuffer) (stride: int) (count: int) (rows: int) (dim: int) =
        if states.Columns <> dim then invalid "states" $"MixDepth: states of %d{states.Columns} columns for a stream of %d{dim}"
        if count < 0 || (count > 0 && (stride < rows || int64 (count - 1) * int64 stride + int64 rows > int64 states.Rows)) then
            outOfRange "count" count $"MixDepth: %d{count} states of %d{rows} rows, %d{stride} apart, in %d{states.Rows} rows"
