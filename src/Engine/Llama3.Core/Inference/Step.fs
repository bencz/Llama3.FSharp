namespace Llama3.Core

open System
open System.Collections.Generic

/// Shape of a model's paged KV pools (the same on every device that hosts some of its layers).
type KvLayout =
    { Blocks: int
      /// Tokens per block (a power of two).
      BlockSize: int
      /// Keep per-block key minimum and maximum (see <see cref="IKvPool"/>).
      KeySummaries: bool }

/// Sizes that bound one step on every device.
type StepLimits =
    { /// Tokens (rows) a step may carry.
      MaxRows: int
      /// Block-table entries a step may reference (the sum over its sequences).
      MaxTableEntries: int
      /// Rows whose logits a step may return.
      MaxSamples: int }

    member l.Validate() =
        if l.MaxRows <= 0 then invalidArg "MaxRows" "A step needs at least one row"
        if l.MaxTableEntries <= 0 then invalidArg "MaxTableEntries" "A step needs at least one block-table entry"
        if l.MaxSamples <= 0 || l.MaxSamples > l.MaxRows then
            invalidArg "MaxSamples" $"Sampled rows must be within [1, %d{l.MaxRows}]"
        l

/// The host description of one step, filled by the caller and reused across steps (nothing is
/// allocated per step). Row t computes token <c>Tokens[t]</c> at <c>Positions[t]</c>, writes its K
/// and V into slot <c>Slots[t]</c> and attends over the first <c>Lengths[t]</c> positions of the
/// block table starting at <c>TableOffsets[t]</c> in <c>Tables</c>. The logits of the rows listed
/// in <c>SampleRows</c> are returned in that order, or, with <c>Hidden</c>, every row's final
/// normalized hidden state. A decoder with recurrent state reads and updates the state slot of each
/// row's sequence (<c>States</c>).
[<Sealed>]
type StepBatch(limits: StepLimits) =
    let limits = limits.Validate()
    member _.Limits = limits
    member val Tokens = Array.zeroCreate<int> limits.MaxRows
    member val Positions = Array.zeroCreate<int> limits.MaxRows
    member val Slots = Array.zeroCreate<int> limits.MaxRows
    member val TableOffsets = Array.zeroCreate<int> limits.MaxRows
    member val Lengths = Array.zeroCreate<int> limits.MaxRows
    member val Tables = Array.zeroCreate<int> limits.MaxTableEntries
    member val SampleRows = Array.zeroCreate<int> limits.MaxSamples
    /// The recurrent state slot of each row's sequence (-1: none; decoders without recurrent state
    /// ignore it). The rows of one sequence are consecutive, at consecutive positions.
    member val States = Array.create<int> limits.MaxRows -1
    /// Recurrent checkpoints written during the step: after row CheckpointRows[i] (in increasing
    /// order) the state of its sequence is copied into slot CheckpointSlots[i]. Decoders without
    /// recurrent state refuse any.
    member val CheckpointRows = Array.zeroCreate<int> limits.MaxRows
    member val CheckpointSlots = Array.zeroCreate<int> limits.MaxRows
    member val CheckpointCount = 0 with get, set
    member val Rows = 0 with get, set
    member val TableLength = 0 with get, set
    member val SampleCount = 0 with get, set
    /// When set, the step gives the final normalized hidden state of every row
    /// (<c>Transformer.Hidden</c>) instead of logits: the classifier is not run and nothing is
    /// sampled.
    member val Hidden = false with get, set

/// The checks every decoder makes of a step before it runs it (a step is the caller's input: a
/// wrong one is refused before anything is computed, never a silent out-of-bounds read).
module StepValidation =

    /// Rows within both the decoder's and the batch's limits; the block table within them, every
    /// block id in a pool of <paramref name="blocks"/>; each row's token in the vocabulary, its
    /// length its position + 1 and covered by its table, its slot the one its table gives for its
    /// position, no slot written twice (<paramref name="written"/> is the caller's scratch); the
    /// sampled rows within the limits and the step, none when the step gives hidden states.
    /// <paramref name="blockSize"/> is a power of two (as every KV layout's).
    let common (limits: StepLimits) (blocks: int) (blockSize: int) (vocabulary: int) (written: HashSet<int>) (batch: StepBatch) =
        let own = batch.Limits
        let rows = batch.Rows
        if rows <= 0 || rows > limits.MaxRows || rows > own.MaxRows then
            raise (ArgumentOutOfRangeException("Rows", rows, $"A step carries 1 to %d{min limits.MaxRows own.MaxRows} rows"))
        let tableLength = batch.TableLength
        if tableLength < 0 || tableLength > limits.MaxTableEntries || tableLength > own.MaxTableEntries then
            raise (ArgumentOutOfRangeException("TableLength", tableLength, $"A step references 0 to %d{min limits.MaxTableEntries own.MaxTableEntries} table entries"))
        for i in 0 .. tableLength - 1 do
            if uint batch.Tables.[i] >= uint blocks then
                raise (ArgumentOutOfRangeException("Tables", batch.Tables.[i], $"Block id outside the pool of %d{blocks}"))
        let blockShift = System.Numerics.BitOperations.Log2(uint blockSize)
        written.Clear()
        for t in 0 .. rows - 1 do
            let token = batch.Tokens.[t]
            if uint token >= uint vocabulary then
                raise (ArgumentOutOfRangeException("Tokens", token, $"Token outside vocabulary (%d{vocabulary})"))
            let position = batch.Positions.[t]
            let offset = batch.TableOffsets.[t]
            if position < 0 || batch.Lengths.[t] <> position + 1 then
                raise (ArgumentOutOfRangeException("Lengths", batch.Lengths.[t], $"Row %d{t}: the length must be the position + 1"))
            if offset < 0 || int64 offset + int64 (position >>> blockShift) >= int64 tableLength then
                raise (ArgumentOutOfRangeException("TableOffsets", offset, $"Row %d{t} attends beyond its block table"))
            let slot = batch.Tables.[offset + (position >>> blockShift)] * blockSize + (position &&& (blockSize - 1))
            if batch.Slots.[t] <> slot then
                raise (ArgumentOutOfRangeException("Slots", batch.Slots.[t], $"Row %d{t}: its table puts position %d{position} in slot %d{slot}"))
            if not (written.Add slot) then
                raise (ArgumentOutOfRangeException("Slots", slot, $"Row %d{t} writes a slot another row of the step writes"))
        let samples = batch.SampleCount
        if batch.Hidden && samples <> 0 then
            raise (ArgumentOutOfRangeException("SampleCount", samples, "A step that gives hidden states samples nothing"))
        if samples < 0 || samples > limits.MaxSamples || samples > own.MaxSamples then
            raise (ArgumentOutOfRangeException("SampleCount", samples, $"A step samples 0 to %d{min limits.MaxSamples own.MaxSamples} rows"))
        for i in 0 .. samples - 1 do
            if uint batch.SampleRows.[i] >= uint rows then
                raise (ArgumentOutOfRangeException("SampleRows", batch.SampleRows.[i], "Sampled row outside the step"))
