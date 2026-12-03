namespace Llama3.Core

open System

/// Everything needed to run a model: weights, tokenizer and conversation conventions.
type LoadedModel =
    { Name: string
      SourcePath: string
      /// Every file the weights and the tokenizer come from, in order (the GGUF splits, or the
      /// llama2.c checkpoint and its tokenizer): what the model's content fingerprint covers.
      SourceFiles: string[]
      /// Size and modification time of each source file when the model was loaded: a fingerprint
      /// is taken of the files only while they still match (the loaded content is what it names).
      SourceStamps: FileStamp[]
      Model: HostModel
      Tokenizer: ITokenizer
      /// Names what is derived from how this model turns text into tokens (Fingerprint).
      TokenizerFingerprint: Fingerprint
      /// The conversation protocol from the model's chat template (None: no template).
      Protocol: ModelProtocol option
      /// Why the chat template could not be used, when it is present but unusable.
      ProtocolError: string option
      /// Prepend BOS when encoding a raw (non-chat) prompt.
      AddBos: bool
      /// Append EOS when encoding a text to embed (tokenizer.ggml.add_eos_token).
      AddEos: bool
      /// How an embedding model pools its hidden states (NoPooling for generative models).
      Pooling: Pooling
      /// Sampling any of these ends generation.
      StopTokens: Set<int>
      /// The model's recommended sampling (general.sampling.*), or the generic default.
      Sampling: SamplingSettings
      /// general.sampling.* values that were invalid (each field kept its generic default), with
      /// the reason.
      SamplingIgnored: string list
      /// Memory mappings backing the tensors; dispose after every consumer of the weights.
      Resources: IDisposable list }

/// The token ids a GGUF file declares about the end of generation.
type StopMetadata =
    { EndOfTurn: int option
      EndOfMessage: int option
      Padding: int option }

    static member None = { EndOfTurn = None; EndOfMessage = None; Padding = None }

    static member Of(gguf: GgufFile) =
        let id key = gguf.TryGetTokenId key
        { EndOfTurn = id "tokenizer.ggml.eot_token_id"
          EndOfMessage = id "tokenizer.ggml.eom_token_id"
          Padding = id "tokenizer.ggml.padding_token_id" }

/// How tensor payloads are brought into memory.
type LoadOptions =
    { /// Map the files (llama.cpp default): zero-copy views, no 2 GiB tensor limit.
      UseMmap: bool
      /// With mmap: fault every page in at load time (llama.cpp MAP_POPULATE) instead of on first
      /// use. Disabled (asynchronous readahead instead) for planning-only loads, whose weights are
      /// not used, and for encoders, which read their weights as they embed.
      Populate: bool
      /// Reads in flight (buffered loading, or populating a mapping).
      Concurrency: int }

    static member Default = { UseMmap = true; Populate = true; Concurrency = Environment.ProcessorCount }
