namespace Llama3

open System
open System.Collections.Generic
open Llama3.Core
open Llama3.Runtime

/// Output stream a token belongs to. Tokens between the reasoning delimiters the model's
/// protocol discovered are routed to <c>Thinking</c>.
type TokenChannel =
    | Answer
    | Thinking

/// One streamed token.
type GeneratedToken =
    { Token: int
      /// Decoded text (complete UTF-8 characters only; may be empty while a sequence is pending).
      Text: string
      Channel: TokenChannel
      /// Position the token will occupy in the sequence.
      Position: int
      /// True for echoed prompt tokens (EchoPrompt).
      IsPrompt: bool }

type StopReason =
    /// The model emitted an end-of-turn / end-of-sequence token.
    | EndOfTurn
    | TokenLimit
    | ContextFull
    | Cancelled
    /// The hook between two tokens stopped the sequence (TokenAction.Halt).
    | Halted

type GenerationSettings =
    { MaxNewTokens: int
      /// Cap on the total sequence length including the prompt (llama3.cu "steps").
      MaxTotalTokens: int option
      Sampling: SamplingSettings
      SystemPrompt: string option
      /// Passed to the chat template as enable_thinking (hybrid reasoning models).
      EnableThinking: bool
      /// None = use the model's chat template when it has one.
      UseChatTemplate: bool option
      /// Stream the prompt tokens too (llama3.cu prints the prompt before the continuation).
      EchoPrompt: bool
      /// llama3.cu's "I have a dream" monkey patch (prompt token 306 -> 76). Only meaningful for
      /// the llama2.c tokenizer; kept to reproduce the reference output bit for bit.
      LegacyPromptPatch: bool }

    static member Default =
        { MaxNewTokens = 512
          MaxTotalTokens = None
          Sampling = SamplingSettings.Default
          SystemPrompt = None
          EnableThinking = false
          UseChatTemplate = None
          EchoPrompt = false
          LegacyPromptPatch = false }

    /// Settings that reproduce llama3.cu: greedy, 50 total steps, prompt echoed.
    static member Legacy =
        { GenerationSettings.Default with
            MaxNewTokens = Int32.MaxValue
            MaxTotalTokens = Some 50
            Sampling = SamplingSettings.Greedy
            UseChatTemplate = Some false
            EchoPrompt = true
            LegacyPromptPatch = true }

type GenerationResult =
    { Text: string
      Thinking: string
      /// Character ranges [start, end) of Text the model wrote as control or user-defined tokens.
      TextMarkup: (int * int) list
      /// The same for Thinking.
      ThinkingMarkup: (int * int) list
      /// Tokens of the prompt; for a chat turn, of the whole rendered conversation, cached part
      /// included.
      PromptTokens: int
      /// Rows of prompt tokens the run fed (the uncached ones unless it stopped while feeding;
      /// rows fed again after a preemption count again).
      PromptTokensFed: int
      GeneratedTokens: int
      /// From admission to the first logits (waiting for the other sequences of each step
      /// included).
      PromptTime: TimeSpan
      /// From the first sampled token to the end of the run.
      GenerationTime: TimeSpan
      StopReason: StopReason
      /// Tokens whose keys and values the sequence holds at the end.
      FinalPosition: int }

    /// Decode rate: the first sampled token comes from the prompt's last step, so the generation
    /// time covers the forward passes of the tokens after it.
    member r.TokensPerSecond =
        if r.GenerationTime.TotalSeconds > 0.0 && r.GeneratedTokens > 1 then
            float (r.GeneratedTokens - 1) / r.GenerationTime.TotalSeconds
        else 0.0

    member r.PromptTokensPerSecond =
        if r.PromptTime.TotalSeconds > 0.0 then float r.PromptTokensFed / r.PromptTime.TotalSeconds else 0.0

/// The tokens to feed do not fit in the KV cache (prompt longer than the context).
type ContextOverflowException(message: string) =
    inherit InvalidOperationException(message)

/// What the runtime keeps about a model after its weights have been placed on devices.
type ModelInfo =
    { Name: string
      SourcePath: string
      /// Every file the weights and the tokenizer come from, in order.
      SourceFiles: string[]
      /// Size and modification time of each source file when the model was loaded.
      SourceStamps: FileStamp[]
      Config: ModelConfig
      Tokenizer: ITokenizer
      /// Names what is derived from how this model turns text into tokens.
      TokenizerFingerprint: Fingerprint
      /// The conversation protocol from the chat template (None: raw completion only).
      Protocol: ModelProtocol option
      /// Why a chat template present in the model could not be used.
      ProtocolError: string option
      AddBos: bool
      /// Append EOS to a text to embed.
      AddEos: bool
      /// How the model pools hidden states into an embedding (NoPooling: not an embedding model).
      Pooling: Pooling
      StopTokens: Set<int>
      /// StopTokens as one bit per token id (built from StopTokens at load): the per-token check
      /// is a shift and a mask.
      StopMask: uint64[]
      /// The model's recommended sampling.
      Sampling: SamplingSettings
      /// Invalid general.sampling.* values the model's sampling ignored (each field kept the
      /// generic default), with the reason.
      SamplingIgnored: string list
      /// The frame the model writes around its reasoning (from the chat template), if any.
      Reasoning: Frame option
      /// The frame the model writes around its answer (empty for most templates).
      Answer: Frame }
