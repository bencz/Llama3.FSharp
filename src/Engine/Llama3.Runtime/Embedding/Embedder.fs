namespace Llama3

open Llama3.Core

/// A model that turns a text into a unit-length vector: an embedding decoder (Llama3Model with a
/// pooling) or an encoder (EncoderEmbedder).
type IEmbedder =
    abstract Name: string
    /// How the model pools its hidden states (NoPooling: it does not embed).
    abstract Pooling: Pooling
    /// Components of an embedding.
    abstract Dimensions: int
    /// The identity of the values it computes beyond the model's content (EngineNumerics.key):
    /// stored embeddings are keyed by it with the model's fingerprint.
    abstract Numerics: uint64
    /// Tokens an embedding can take.
    abstract EmbeddingCapacity: int
    /// The tokens a text is embedded from (with the BOS and EOS the model adds).
    abstract EmbeddingTokens: text: string -> int[]
    /// The embedding of a text; with <paramref name="truncate"/>, a text longer than the capacity
    /// keeps its first EmbeddingCapacity - 1 tokens and then its last one. Any thread may call it:
    /// an EncoderEmbedder serializes the calls, a Llama3Model batches them.
    abstract Embed: text: string * truncate: bool -> float32[]
