namespace Llama3

open System
open System.Text
open Llama3.Core
open Llama3.Runtime

/// The client side of a generation: submits a sequence to the engine and turns the tokens it
/// publishes into text, channels and the result (shared by single prompts and chat sessions).
module internal Decoding =

    type Outcome =
        { Result: GenerationResult
          /// Whether every request token reached the model (sampling started).
          PromptComplete: bool
          /// Whether the run opened its sequence (else its session is as it was).
          Opened: bool
          /// Tokens whose keys and values the sequence held at the end.
          Computed: int
          /// The tokens the run published (sampled and injected, in order).
          Published: int[] }

    /// The checks a request passes before it is submitted (callers that must not change state on
    /// a rejected call run them first): one position stays free for the first sampled token.
    let validate (capacity: int) (count: int) (settings: GenerationSettings) =
        if count = 0 then invalidArg "tokens" "At least one token must be fed"
        if settings.MaxNewTokens <= 0 then
            raise (ArgumentOutOfRangeException("MaxNewTokens", settings.MaxNewTokens, "must be positive"))
        match settings.MaxTotalTokens with
        | Some m when m <= 0 -> raise (ArgumentOutOfRangeException("MaxTotalTokens", m, "must be positive"))
        | _ -> ()
        if count >= capacity then
            raise (ContextOverflowException $"%d{count} tokens do not fit in a context of %d{capacity} tokens")

    /// Submits <paramref name="job"/> and delivers what it generates to <paramref name="onToken"/>
    /// on the calling thread, until the run completes. A callback that raises abandons the run
    /// (the engine stops it before its next step) and the exception propagates.
    let run (engine: SequenceEngine) (info: ModelInfo) (job: GenerationJob) (onToken: GeneratedToken -> unit) : Outcome =
        let tokens = job.Tokens
        let settings = job.Settings
        validate engine.Capacity tokens.Length settings
        let utf8 = Utf8StreamDecoder()
        let answer = StringBuilder()
        let thinking = StringBuilder()
        let answerMarkup = ResizeArray<int * int>()
        let thinkingMarkup = ResizeArray<int * int>()
        // A prompt that leaves reasoning open (a generation prompt ending with the reasoning
        // opener) starts the output on the thinking channel; when the prompt is echoed, the echoed
        // delimiters switch the channel themselves, so the channel starts from the state before
        // the echoed tokens.
        let channelAfter (prompt: int[]) (count: int) =
            match info.ThinkOpen, info.ThinkClose with
            | Some o, Some c ->
                let mutable i = count - 1
                while i >= 0 && tokens.[i] <> o && tokens.[i] <> c do i <- i - 1
                if i >= 0 && prompt.[i] = o then Thinking else Answer
            | _ -> Answer
        let mutable channel = channelAfter tokens (if settings.EchoPrompt then min 1 tokens.Length else tokens.Length)
        let emit (previous: int) (next: int) (position: int) (isPrompt: bool) =
            if Some next = info.ThinkOpen then channel <- Thinking
            elif Some next = info.ThinkClose then channel <- Answer
            else
                let kind = info.Tokenizer.Kind next
                // Control tokens decode to nothing; one the model writes as output (it is not a
                // stop token) keeps its text, so it can render as the same token again.
                let bytes =
                    if kind = TokenKind.Control && not isPrompt then Encoding.UTF8.GetBytes(info.Tokenizer.TokenText next)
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
        let run = engine.Submit job
        let mutable seen = 0
        let mutable echoed = 0
        let mutable last = tokens.[tokens.Length - 1]
        try
            while not run.IsCompleted || seen < run.Published || (settings.EchoPrompt && echoed < run.Reached) do
                run.WaitBeyond(seen, (if settings.EchoPrompt then echoed else Int32.MaxValue))
                if settings.EchoPrompt then
                    let reached = run.Reached
                    while echoed < reached do
                        if echoed + 1 < tokens.Length then emit tokens.[echoed] tokens.[echoed + 1] (echoed + 1) true
                        echoed <- echoed + 1
                let published = run.Published
                while seen < published do
                    let token = run.Token seen
                    emit last token (tokens.Length + seen) false
                    last <- token
                    seen <- seen + 1
        with _ ->
            run.Abandon()
            run.WaitBeyond(Int32.MaxValue, Int32.MaxValue)
            reraise ()
        let outcome = run.Outcome
        // Bytes of an incomplete UTF-8 sequence left at the end reach the stream as well.
        let tail = utf8.Flush()
        if tail.Length > 0 then
            (if channel = Thinking then thinking else answer).Append(tail) |> ignore
            onToken { Token = last; Text = tail; Channel = channel; Position = outcome.Computed; IsPrompt = false }
        { Result =
            { Text = answer.ToString()
              Thinking = thinking.ToString()
              TextMarkup = List.ofSeq answerMarkup
              ThinkingMarkup = List.ofSeq thinkingMarkup
              PromptTokens = tokens.Length
              PromptTokensFed = outcome.Fed
              GeneratedTokens = outcome.Sampled
              PromptTime = outcome.PromptTime
              GenerationTime = outcome.GenerationTime
              StopReason = outcome.StopReason
              FinalPosition = outcome.Computed }
          PromptComplete = outcome.PromptComplete
          Opened = outcome.Opened
          Computed = outcome.Computed
          Published = Array.init seen run.Token }
