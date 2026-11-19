namespace Llama3

open System
open System.Collections.Generic
open System.Diagnostics
open System.Text
open System.Threading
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
      /// Prompt tokens fed to the model by this run (all the uncached ones unless it stopped while
      /// feeding).
      PromptTokensFed: int
      GeneratedTokens: int
      /// Feeding the prompt, the step holding its last token (which yields the first logits)
      /// included.
      PromptTime: TimeSpan
      /// From the first sampled token to the end of the run.
      GenerationTime: TimeSpan
      StopReason: StopReason
      /// Sequence length after generation (KV cache fill).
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
      ThinkOpen: int option
      ThinkClose: int option }

/// Decode loop shared by single-shot generation and chat sessions.
module internal Decoding =

    type Outcome =
        { Result: GenerationResult
          /// How many of the input tokens reached the model (all of them unless the run stopped
          /// while still feeding the prompt: cancellation or a full context).
          Fed: int }

        member o.PromptComplete(input: int[]) = o.Fed = input.Length

    /// The checks <c>run</c> makes before feeding anything (callers that must not change state
    /// on a rejected call run them first).
    let validate (engine: ExecutionEngine) (startPosition: int) (count: int) (settings: GenerationSettings) =
        if count = 0 then invalidArg "tokens" "At least one token must be fed"
        if settings.MaxNewTokens <= 0 then
            raise (ArgumentOutOfRangeException("MaxNewTokens", settings.MaxNewTokens, "must be positive"))
        match settings.MaxTotalTokens with
        | Some m when m <= 0 -> raise (ArgumentOutOfRangeException("MaxTotalTokens", m, "must be positive"))
        | _ -> ()
        let capacity = engine.Plan.Capacity
        // One slot stays free for the first sampled token.
        if startPosition + count >= capacity then
            raise (
                ContextOverflowException
                    $"%d{count} tokens starting at position %d{startPosition} do not fit in a context of %d{capacity} tokens"
            )

    /// Feeds <paramref name="tokens"/> starting at <paramref name="startPosition"/> and then samples
    /// until a stop condition. <paramref name="history"/> receives every token fed to the model.
    let run
        (engine: ExecutionEngine)
        (info: ModelInfo)
        (startPosition: int)
        (tokens: int[])
        (settings: GenerationSettings)
        (onToken: GeneratedToken -> unit)
        (cancellation: CancellationToken)
        (history: List<int>)
        : Outcome =
        validate engine startPosition tokens.Length settings
        let capacity = engine.Plan.Capacity
        let limit =
            match settings.MaxTotalTokens with
            | Some m -> min m capacity
            | None -> capacity
        let sampler = Sampler(settings.Sampling)
        let utf8 = Utf8StreamDecoder()
        let answer = StringBuilder()
        let thinking = StringBuilder()
        let answerMarkup = ResizeArray<int * int>()
        let thinkingMarkup = ResizeArray<int * int>()
        // A prompt that leaves reasoning open (a generation prompt ending with the reasoning
        // opener) starts the output on the thinking channel. The cached prefix counts too; when
        // the prompt is echoed, the echoed delimiters switch the channel themselves, so the
        // channel starts from the state before the echoed tokens.
        let channelAfter (prefix: int seq) (fed: int[]) =
            match info.ThinkOpen, info.ThinkClose with
            | Some o, Some c ->
                let isDelimiter t = t = o || t = c
                match Array.tryFindBack isDelimiter fed with
                | Some t -> if t = o then Thinking else Answer
                | None ->
                    match Seq.tryFindBack isDelimiter prefix with
                    | Some t when t = o -> Thinking
                    | _ -> Answer
            | _ -> Answer
        let mutable channel =
            if settings.EchoPrompt then channelAfter history (Array.truncate 1 tokens)
            else channelAfter history tokens
        let emit (previous: int) (next: int) (position: int) (isPrompt: bool) =
            if Some next = info.ThinkOpen then channel <- Thinking
            elif Some next = info.ThinkClose then channel <- Answer
            else
                let kind = info.Tokenizer.Kind next
                // Control tokens decode to nothing; one the model writes as output (it is not a
                // stop token) keeps its text, so it can render as the same token again.
                let bytes =
                    if kind = TokenKind.Control && not isPrompt then Text.Encoding.UTF8.GetBytes(info.Tokenizer.TokenText next)
                    else info.Tokenizer.Decode(previous, next)
                let text = utf8.Push bytes
                // Echoed prompt tokens reach the stream only; the result holds the generated text.
                if not isPrompt then
                    let target, markup = if channel = Thinking then thinking, thinkingMarkup else answer, answerMarkup
                    match kind with
                    | TokenKind.Control | TokenKind.UserDefined when text.Length > 0 -> markup.Add((target.Length, target.Length + text.Length))
                    | _ -> ()
                    target.Append(text) |> ignore
                onToken { Token = next; Text = text; Channel = channel; Position = position; IsPrompt = isPrompt }

        let stopwatch = Stopwatch.StartNew()
        let mutable promptTime = TimeSpan.Zero
        let mutable position = startPosition
        let mutable index = 0
        let mutable generated = 0
        let mutable stop = None
        let mutable lastToken = tokens.[0]
        let mutable logits = ValueNone
        let stopReason () = if limit < capacity then TokenLimit else ContextFull
        // The prompt goes in steps of up to StepTokens tokens; only the step holding the last
        // prompt token computes logits. Cancellation and the limit are checked between steps.
        let stepTokens = engine.Transformer.Limits.MaxRows
        while stop.IsNone && index < tokens.Length do
            if cancellation.IsCancellationRequested then
                stop <- Some Cancelled
            elif position >= limit - 1 then
                stop <- Some(stopReason ())
            else
                let count = min stepTokens (min (tokens.Length - index) (limit - 1 - position))
                let last = index + count = tokens.Length
                logits <- engine.Prefill(tokens, index, count, position, last)
                for i in index .. index + count - 1 do
                    history.Add tokens.[i]
                    position <- position + 1
                    if settings.EchoPrompt && i + 1 < tokens.Length then emit tokens.[i] tokens.[i + 1] position true
                index <- index + count
        let fed = index
        promptTime <- stopwatch.Elapsed
        stopwatch.Restart()
        let mutable token = tokens.[tokens.Length - 1]
        if stop.IsNone then
            // The last prompt token was fed with logits: sample, then feed each sampled token.
            let mutable available = logits
            while stop.IsNone do
                match available with
                | ValueSome l ->
                    available <- ValueNone
                    let next = sampler.Sample(l, history)
                    generated <- generated + 1
                    if uint32 next < uint32 (info.StopMask.Length <<< 6) && ((info.StopMask.[next >>> 6] >>> (next &&& 63)) &&& 1UL) <> 0UL then
                        stop <- Some EndOfTurn
                    else
                        emit token next position false
                        lastToken <- next
                        token <- next
                        if generated >= settings.MaxNewTokens then
                            stop <- Some TokenLimit
                | ValueNone ->
                    if cancellation.IsCancellationRequested then
                        stop <- Some Cancelled
                    elif position >= limit - 1 then
                        stop <- Some(stopReason ())
                    else
                        available <- engine.Forward(token, position, true)
                        history.Add token
                        position <- position + 1
                        if available.IsNone then invalidOp "The forward pass returned no logits"
        // Bytes of an incomplete UTF-8 sequence left at the end reach the stream as well.
        let tail = utf8.Flush()
        if tail.Length > 0 then
            (if channel = Thinking then thinking else answer).Append(tail) |> ignore
            onToken { Token = lastToken; Text = tail; Channel = channel; Position = position; IsPrompt = false }
        { Result =
            { Text = answer.ToString()
              Thinking = thinking.ToString()
              TextMarkup = List.ofSeq answerMarkup
              ThinkingMarkup = List.ofSeq thinkingMarkup
              PromptTokens = tokens.Length
              PromptTokensFed = fed
              GeneratedTokens = generated
              PromptTime = promptTime
              GenerationTime = stopwatch.Elapsed
              StopReason = stop.Value
              FinalPosition = position }
          Fed = fed }
