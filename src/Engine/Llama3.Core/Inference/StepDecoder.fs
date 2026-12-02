namespace Llama3.Core

open System

/// What runs a model's steps for the sequences of an engine: the rows of a step (tokens of any
/// number of sequences, decode and prefill mixed) through the whole model, their keys and values
/// into paged pools, and the logits of the sampled rows (or every row's final normalized hidden
/// state). A decoder with recurrent state keeps <c>StateSlots</c> slots of it on its devices; each
/// row reads and updates the slot of its sequence (<c>StepBatch.States</c>), and the caller copies
/// slots between steps (checkpoints, restored prefixes, new sequences). Not thread-safe: one caller
/// drives it.
type IStepDecoder =
    inherit IDisposable
    abstract Config: ModelConfig
    abstract Limits: StepLimits
    /// Positions per KV block.
    abstract BlockSize: int
    /// Blocks of every KV pool.
    abstract Blocks: int
    /// Recurrent state slots (0: the decoder has no recurrent state).
    abstract StateSlots: int
    /// For i below count, in order: slot destinations[i] gets slot sources[i]'s state, or the
    /// initial state when sources[i] is -1.
    abstract CopyStates: sources: int[] * destinations: int[] * count: int -> unit
    /// Runs one step. Returns how many rows were sampled; their logits are Logits 0 .. n - 1.
    abstract Step: batch: StepBatch -> int
    /// Logits of the sample-th sampled row of the last step (a buffer reused by the next step).
    abstract Logits: sample: int -> float32[]
    /// The final normalized hidden state of a row of the last step run with StepBatch.Hidden.
    abstract Hidden: row: int -> ReadOnlySpan<float32>
