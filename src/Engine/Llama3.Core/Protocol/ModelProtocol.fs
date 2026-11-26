namespace Llama3.Core

open System
open System.Collections.Generic
open System.Text
open System.Text.Json
open Llama3.Core.Jinja

type ChatRole =
    | System
    | User
    | Assistant
    | Tool

    /// The role name chat templates expect.
    member r.Name =
        match r with
        | System -> "system"
        | User -> "user"
        | Assistant -> "assistant"
        | Tool -> "tool"

/// A tool call written by the assistant: the tool's name and its arguments as a JSON object.
type ToolCall = { Name: string; Arguments: string }

type ChatMessage =
    { Role: ChatRole
      Content: string
      /// Reasoning that preceded the answer (assistant turns of reasoning models).
      Reasoning: string option
      ToolCalls: ToolCall list
      /// Character ranges [start, end) of Content that the model itself wrote as control or
      /// user-defined tokens: they render as those tokens again. Everything else is data.
      ContentMarkup: (int * int) list
      /// The same for Reasoning.
      ReasoningMarkup: (int * int) list }

    static member Create(role: ChatRole, content: string) =
        { Role = role; Content = content; Reasoning = None; ToolCalls = []; ContentMarkup = []; ReasoningMarkup = [] }

/// What a conversation is rendered with, beyond its messages.
type RenderOptions =
    { /// End with the prompt that opens the assistant's turn.
      AddGenerationPrompt: bool
      /// Passed to the template as <c>enable_thinking</c> (None: not passed).
      EnableThinking: bool option
      /// JSON schemas of the offered tools (empty: no tools).
      Tools: string list
      /// The local time the template's strftime_now reports: the time of the turn.
      Now: DateTime }

    static member Default = { AddGenerationPrompt = true; EnableThinking = None; Tools = []; Now = DateTime.Now }

/// The two tokens around a span the model writes (a tool call).
[<Struct>]
type Delimiters = { Open: int; Close: int }

/// The control and user-defined tokens the model writes around one kind of span of its turn (its
/// reasoning, its answer): Open before the span, Close after it, each a sequence of tokens. An
/// answer frame may be empty (most templates write the answer bare); a reasoning frame has both.
type Frame =
    { Open: int[]
      Close: int[] }

    static member Empty = { Open = Array.empty; Close = Array.empty }

    /// Every token of the frame.
    member f.Tokens = Seq.append f.Open f.Close

/// A rendered prompt fragment: a control token, or text that goes through the tokenizer.
type PromptPart =
    | Control of int
    | Text of string

/// Finds control and user-defined token texts in template output (longest match first).
[<Sealed>]
type private SpecialMatcher(tokenizer: ITokenizer) =
    let byFirst =
        let d = Dictionary<char, ResizeArray<struct (string * int)>>()
        let seen = HashSet<string>(StringComparer.Ordinal)
        for id in 0 .. tokenizer.VocabSize - 1 do
            match tokenizer.Kind id with
            | TokenKind.Control | TokenKind.UserDefined ->
                let text = tokenizer.TokenText id
                if text.Length > 0 && seen.Add text then
                    match d.TryGetValue text.[0] with
                    | true, l -> l.Add(struct (text, id))
                    | _ -> d.[text.[0]] <- ResizeArray [ struct (text, id) ]
            | _ -> ()
        let result = Dictionary<char, struct (string * int)[]>()
        for kv in d do
            result.[kv.Key] <- kv.Value.ToArray() |> Array.sortByDescending (fun struct (t, _) -> t.Length)
        result

    /// The next special token at or after <paramref name="start"/>: (position, id, length), or
    /// position -1.
    member _.Next(text: string, start: int) : struct (int * int * int) =
        let mutable result = struct (-1, -1, 0)
        let mutable i = start
        while i < text.Length do
            match byFirst.TryGetValue text.[i] with
            | true, candidates ->
                let mutable k = 0
                while k < candidates.Length do
                    let struct (t, id) = candidates.[k]
                    if String.CompareOrdinal(text, i, t, 0, t.Length) = 0 then
                        result <- struct (i, id, t.Length)
                        k <- candidates.Length
                        i <- text.Length
                    else k <- k + 1
                i <- i + 1
            | _ -> i <- i + 1
        result

    /// Every special token in <paramref name="text"/>, with its position.
    member this.All(text: string) =
        let found = ResizeArray<struct (int * int)>()
        let mutable at = 0
        let mutable go = true
        while go do
            let struct (p, id, n) = this.Next(text, at)
            if p < 0 then go <- false
            else
                found.Add(struct (p, id))
                at <- p + n
        found

/// The model's conversation protocol, taken from its own chat template: the template is rendered
/// exactly (a Jinja interpreter with Hugging Face's settings), and probing it with sentinel
/// messages finds the tokens that end a turn, frame the reasoning and the answer, and wrap tool
/// calls. Message content reaches the model only as text: only template text can produce control
/// tokens.
[<Sealed>]
type ModelProtocol private (source: string, template: Template, tokenizer: ITokenizer, matcher: SpecialMatcher, constants: (string * Value) list) =
    let mentioned = matcher.All source |> Seq.map (fun (struct (_, id)) -> id) |> Set.ofSeq
    let mutable structural: Set<int> = Set.empty
    let mutable endOfTurn: int option = None
    let mutable reasoning: Frame option = None
    let mutable answer = Frame.Empty
    let mutable generationBound = 0
    let mutable thinkingToggle = false
    let mutable toolCall: Delimiters option = None

    static let json (text: string) =
        try
            use doc = JsonDocument.Parse(if String.IsNullOrWhiteSpace text then "{}" else text)
            Value.ofJson doc.RootElement
        with :? JsonException as ex -> raise (TemplateException $"invalid JSON: %s{ex.Message}")

    static let messageValue (m: ChatMessage) =
        Dict(
            JDict.OfNames(
                [ yield "role", Value.str m.Role.Name
                  yield "content", Str(JString.DataExcept(m.Content, m.ContentMarkup))
                  match m.Reasoning with
                  | Some r -> yield "reasoning_content", Str(JString.DataExcept(r, m.ReasoningMarkup))
                  | None -> ()
                  if not m.ToolCalls.IsEmpty then
                      yield
                          "tool_calls",
                          PyList(
                              m.ToolCalls
                              |> List.map (fun c ->
                                  Dict(JDict.OfNames([ "type", Value.str "function"; "function", Dict(JDict.OfNames([ "name", Value.data c.Name; "arguments", json c.Arguments ])) ])))
                              |> Array.ofList
                          ) ]
            )
        )

    /// Renders the conversation; the result remembers which characters came from the messages.
    member _.Render(messages: ChatMessage seq, options: RenderOptions) : JString =
        let variables =
            [ yield "messages", PyList(messages |> Seq.map messageValue |> Seq.toArray)
              yield "add_generation_prompt", Bool options.AddGenerationPrompt
              yield "tools", (if options.Tools.IsEmpty then Null else PyList(options.Tools |> List.map json |> Array.ofList))
              yield "documents", Null
              match options.EnableThinking with
              | Some b -> yield "enable_thinking", Bool b
              | None -> ()
              yield! constants ]
        template.Render(variables, options.Now)

    /// The rendered conversation as control tokens and text: template text is scanned for control
    /// and user-defined tokens, message content never is. Adjacent text is kept together so the
    /// tokenizer sees it as one string.
    member this.Parts(messages: ChatMessage seq, options: RenderOptions) : PromptPart list =
        let rendered = this.Render(messages, options)
        let parts = ResizeArray<PromptPart>()
        let pending = StringBuilder()
        let flush () =
            if pending.Length > 0 then
                parts.Add(Text(pending.ToString()))
                pending.Clear() |> ignore
        rendered.Segments(fun text isData ->
            if isData then pending.Append text |> ignore
            else
                let mutable at = 0
                let mutable go = true
                while go do
                    let struct (p, id, n) = matcher.Next(text, at)
                    if p < 0 then
                        pending.Append(text, at, text.Length - at) |> ignore
                        go <- false
                    else
                        pending.Append(text, at, p - at) |> ignore
                        flush ()
                        parts.Add(Control id)
                        at <- p + n)
        flush ()
        List.ofSeq parts

    /// Token ids of the rendered conversation.
    member this.Encode(messages: ChatMessage seq, options: RenderOptions) : int[] =
        let ids = ResizeArray<int>()
        for part in this.Parts(messages, options) do
            match part with
            | Control id -> ids.Add id
            | Text t -> ids.AddRange(tokenizer.Encode t)
        ids.ToArray()

    /// The token that ends an assistant turn: of the special tokens after the last assistant
    /// message, the first one after those it shares with the end of a user message (those close a
    /// message); the first one when all are shared.
    member _.EndOfTurn = endOfTurn
    /// The tokens the model writes around its reasoning, when the template renders reasoning.
    member _.Reasoning = reasoning
    /// The tokens the model writes around its answer beyond the turn's header; empty for templates
    /// that write the answer bare.
    member _.Answer = answer
    /// At most this many tokens make up the generation prompt, whatever enable_thinking says (its
    /// UTF-8 length: every token of a byte-level BPE vocabulary, the kind chat models load, holds
    /// at least one byte). The reading state of the end of a
    /// rendered prompt depends only on its last GenerationPromptBound tokens and the longest frame,
    /// since the history renders whole turns.
    member _.GenerationPromptBound = generationBound
    /// The template reacts to <c>enable_thinking</c>.
    member _.ThinkingToggle = thinkingToggle
    /// The tokens around a tool call, when the template wraps calls in their own tokens.
    member _.ToolCall = toolCall
    /// Tokens that structure turns: those of a user turn and the assistant's header, except every
    /// token the model writes inside its own turn (its frames among them), plus the end of turn.
    member _.Structural = structural
    /// Control and user-defined tokens the template source writes literally.
    member _.Mentioned = mentioned

    member private this.Discover() =
        // Private-use characters: no template trims or splits them, no tokenizer merges them with
        // template text in a way that hides them.
        let sentinel (k: int) = String([| '\uE000'; char (0xE010 + k); '\uE000' |])
        let s1, s2, s3, s4, s5 = sentinel 1, sentinel 2, sentinel 3, sentinel 4, sentinel 5
        let render messages generation enable =
            try
                Some(this.Render(messages, { AddGenerationPrompt = generation; EnableThinking = enable; Tools = []; Now = DateTime(2000, 1, 1) }).Text)
            with :? TemplateException -> None
        let ids (text: string option) =
            match text with
            | Some t -> matcher.All t |> Seq.map (fun (struct (_, id)) -> id) |> Set.ofSeq
            | None -> Set.empty
        /// The special tokens of <paramref name="t"/> in [from, until), with their positions.
        let between (t: string) (from: int) (until: int) =
            matcher.All t |> Seq.filter (fun (struct (p, _)) -> p >= from && p < until) |> Array.ofSeq
        let idsOf (tokens: struct (int * int)[]) = tokens |> Array.map (fun (struct (_, id)) -> id)
        let blank (t: string) (a: int) (b: int) = a <= b && Seq.forall Value.isSpace (t.Substring(a, b - a))
        let user = ChatMessage.Create(User, s1)
        let assistant = ChatMessage.Create(Assistant, s2)
        let plainUser = render [ user ] false None
        let userTurn = ids plainUser
        /// How a user turn ends when it is the last message: what follows its content.
        let tailOf (plain: string option) =
            match plain with
            | Some p ->
                let i = p.IndexOf(s1, StringComparison.Ordinal)
                if i >= 0 then p.Substring(i + s1.Length) else ""
            | None -> ""
        let userTail = tailOf plainUser
        /// Where the user turn of a rendering that goes on after it ends: after its content, as far
        /// as the rendering agrees with how a last user turn ends (<paramref name="tail"/>), never
        /// inside a special token (a template may close the conversation differently when nothing
        /// follows). -1 without the user's content.
        let userEndWith (tail: string) (t: string) =
            let i = t.IndexOf(s1, StringComparison.Ordinal)
            if i < 0 then -1
            else
                let start = i + s1.Length
                let mutable n = 0
                while n < tail.Length && start + n < t.Length && t.[start + n] = tail.[n] do
                    n <- n + 1
                let cut = start + n
                // Back off to the start of a special token the agreement ends inside of.
                match matcher.All t |> Seq.tryFind (fun (struct (p, id)) -> p < cut && p + tokenizer.TokenText(id).Length > cut) with
                | Some(struct (p, _)) -> p
                | None -> cut
        let userEnd = userEndWith userTail
        /// The generation prompt's text: what follows the user turn when the prompt is asked for.
        let generationText (enable: bool option) =
            match render [ user ] true enable with
            | Some prompt ->
                let from = userEndWith (tailOf (render [ user ] false enable)) prompt
                if from >= 0 then prompt.Substring from else prompt
            | None -> ""
        let generationPrompt = ids (Some(generationText None))
        generationBound <- [ None; Some true; Some false ] |> List.map (generationText >> Encoding.UTF8.GetByteCount) |> List.max
        // The assistant turn's header: the generation prompt's tokens that also open an assistant
        // turn in the history (read from an assistant turn that is not the last one, as templates
        // render the last turn differently). A token only the generation prompt writes, such as a
        // reasoning opener, is not the header.
        let history = render [ user; assistant; ChatMessage.Create(User, s5) ] false None
        let turnHeader =
            match history with
            | Some t ->
                let u = t.IndexOf(s1, StringComparison.Ordinal)
                let i = t.IndexOf(s2, StringComparison.Ordinal)
                if u >= 0 && i > u then between t (u + s1.Length) i |> idsOf |> Set.ofArray else Set.empty
            | None -> Set.empty
            |> Set.intersect generationPrompt
        /// The special tokens the model itself writes in a rendering of [user; assistant ...]
        /// before the sentinel <paramref name="marker"/> (after the user turn, the header excepted),
        /// with their positions. None when the rendering has no such user turn or marker.
        let written (text: string option) (marker: string) =
            match text with
            | Some t ->
                let from = userEnd t
                let i = t.IndexOf(marker, StringComparison.Ordinal)
                if from < 0 || i < from then None
                else Some(between t from i |> Array.filter (fun (struct (_, id)) -> not (turnHeader.Contains id)))
            | None -> None
        /// Whether only whitespace separates consecutive tokens of a frame (a frame with text inside
        /// can never be read as one).
        let contiguous (t: string) (tokens: struct (int * int)[]) =
            let mutable ok = true
            for k in 1 .. tokens.Length - 1 do
                let struct (p, id) = tokens.[k - 1]
                let struct (q, _) = tokens.[k]
                if not (blank t (p + tokenizer.TokenText(id).Length) q) then ok <- false
            ok
        // The answer's opening frame, from an assistant turn of the history.
        let historyOpen = written history s2 |> Option.defaultValue Array.empty
        let answerOpen = idsOf historyOpen
        // The end of turn and the answer's closing frame, from the special tokens after the last
        // assistant message: those it shares with the end of a user message close a message (the
        // answer's frame), and the first one after them ends the turn. When the turn ends as a
        // message does, the first one ends it.
        let last = render [ user; assistant ] false None
        let afterAnswer =
            match last with
            | Some t ->
                let i = t.IndexOf(s2, StringComparison.Ordinal)
                if i >= 0 then between t (i + s2.Length) t.Length else Array.empty
            | None -> Array.empty
        let afterUser = matcher.All userTail |> Seq.map (fun (struct (_, id)) -> id) |> Array.ofSeq
        let mutable shared = 0
        while shared < afterAnswer.Length && shared < afterUser.Length && (let struct (_, id) = afterAnswer.[shared] in id = afterUser.[shared]) do
            shared <- shared + 1
        let closeTokens =
            if afterAnswer.Length = 0 then Array.empty
            elif shared < afterAnswer.Length then
                let struct (_, e) = afterAnswer.[shared]
                endOfTurn <- Some e
                afterAnswer.[.. shared - 1]
            else
                let struct (_, e) = afterAnswer.[0]
                endOfTurn <- Some e
                Array.empty
        let answerClose = idsOf closeTokens
        // Every special token the model writes inside its own turn, whether or not it forms a frame.
        let mutable inTurn = Set.ofArray answerOpen + Set.ofArray answerClose
        // A frame holds no end of turn and no text between its tokens; otherwise the answer is bare.
        answer <-
            match history, last with
            | Some h, Some l when not (Array.exists (fun id -> endOfTurn = Some id) answerClose) && contiguous h historyOpen && contiguous l closeTokens ->
                { Open = answerOpen; Close = answerClose }
            | _ -> Frame.Empty
        let answerTokens = Set.ofSeq answer.Tokens
        // Tokens of the user turn the model never writes in its own (the header aside, which a
        // model may write again between the messages of its turn).
        let userOnly = userTurn - Set.ofArray answerOpen - Set.ofArray answerClose - turnHeader
        // Reasoning: the frame right around the sentinel reasoning (only whitespace on both sides of
        // the sentinel and between the frame's tokens): the tokens before it, and those between it
        // and the answer, without the answer's opening frame.
        let withReasoning = render [ user; { assistant with Reasoning = Some s3 } ] false None
        match withReasoning, written withReasoning s3 with
        | Some t, Some openTokens when openTokens.Length > 0 ->
            let i = t.IndexOf(s3, StringComparison.Ordinal)
            let j = t.IndexOf(s2, StringComparison.Ordinal)
            if i >= 0 && j > i then
                let all = between t (i + s3.Length) j
                let keep =
                    let ids = idsOf all
                    if answerOpen.Length > 0 && ids.Length >= answerOpen.Length && ids.[ids.Length - answerOpen.Length ..] = answerOpen then
                        all.Length - answerOpen.Length
                    else all.Length
                let closeTokens = all.[.. keep - 1]
                let opening, closing = idsOf openTokens, idsOf closeTokens
                inTurn <- inTurn + Set.ofArray opening + Set.ofArray closing
                let struct (openAt, openId) = openTokens.[openTokens.Length - 1]
                let outsideTurn id = userOnly.Contains id || endOfTurn = Some id
                if closing.Length > 0 && closing <> opening && opening <> answer.Open
                   && not (Array.exists outsideTurn opening) && not (Array.exists outsideTurn closing)
                   && contiguous t openTokens && contiguous t closeTokens
                   && blank t (openAt + tokenizer.TokenText(openId).Length) i
                   && (let struct (closeAt, _) = closeTokens.[0] in blank t (i + s3.Length) closeAt) then
                    reasoning <- Some { Open = opening; Close = closing }
        | _ -> ()
        // Turn structure never delimits a span of the model's output: the tokens of a user turn and
        // the header, but none the model writes inside its own turn, and the end of turn.
        structural <- Set.union userTurn turnHeader - inTurn
        match endOfTurn with
        | Some e -> structural <- structural.Add e
        | None -> ()
        thinkingToggle <- render [ user ] true (Some true) <> render [ user ] true (Some false)
        // Tool calls: the outermost pair, around the sentinel name, of tokens that appear only
        // when the assistant turn holds a call.
        let plain = ids (render [ user; ChatMessage.Create(Assistant, "") ] false None)
        let framed =
            match reasoning with
            | Some r -> Set.union answerTokens (Set.ofSeq r.Tokens)
            | None -> answerTokens
        match render [ user; { ChatMessage.Create(Assistant, "") with ToolCalls = [ { Name = s4; Arguments = "{}" } ] } ] false None with
        | Some t ->
            let i = t.IndexOf(s4, StringComparison.Ordinal)
            if i >= 0 then
                let isDelimiter id = not (plain.Contains id) && not (structural.Contains id) && not (framed.Contains id)
                let tokens = matcher.All t |> Seq.filter (fun (struct (_, id)) -> isDelimiter id) |> Seq.toArray
                let first = tokens |> Array.tryFind (fun (struct (p, _)) -> p < i)
                let last = tokens |> Array.tryFindBack (fun (struct (p, _)) -> p > i)
                match first, last with
                | Some(struct (_, o)), Some(struct (_, c)) when o <> c -> toolCall <- Some { Open = o; Close = c }
                | _ -> ()
        | None -> ()

    /// Parses <paramref name="source"/> (the model's chat template) and probes it.
    /// <paramref name="constants"/> are the special-token texts templates read (bos_token, ...).
    static member Create(source: string, tokenizer: ITokenizer, constants: (string * string) list) =
        let protocol =
            ModelProtocol(source, Template.Parse source, tokenizer, SpecialMatcher tokenizer, constants |> List.map (fun (k, v) -> k, Value.str v))
        protocol.Discover()
        protocol

/// What a completed frame does to the channel of the model's output.
type FrameEvent =
    | OpensReasoning
    | ClosesReasoning
    | OpensAnswer
    | ClosesAnswer

/// Receives what a <see cref="FrameReader{T}"/> decides: tokens that are output (in order) and
/// completed frames.
type IFrameSink<'T> =
    abstract Output: payload: 'T -> unit
    abstract Frame: FrameEvent -> unit

/// Reads the model's output (or a prompt) token by token against the protocol's frames. A
/// special token that could begin or continue a frame is held; when the held tokens complete a
/// frame the frame is reported and they are dropped (the template writes them again when the turn
/// is rendered), and when they cannot be part of one they are output in order. A frame that a
/// longer one extends waits for the next token. Reading starts in the answer channel; a sequence
/// that closes both reasoning and answer closes the one the channel is in. Nothing is allocated
/// per token.
[<Sealed>]
type FrameReader<'T>(reasoning: Frame option, answer: Frame) =
    let frames =
        [| match reasoning with
           | Some r ->
               yield r.Open, OpensReasoning
               yield r.Close, ClosesReasoning
           | None -> ()
           yield answer.Open, OpensAnswer
           yield answer.Close, ClosesAnswer |]
        |> Array.filter (fun (tokens, _) -> tokens.Length > 0)
    let capacity = frames |> Array.fold (fun m (tokens, _) -> max m tokens.Length) 0
    let held = Array.zeroCreate<int> (max 1 capacity)
    let payloads = Array.zeroCreate<'T> (max 1 capacity)
    let mutable count = 0
    let mutable thinking = false

    /// Whether held[0 .. n) equals frame f (exact) or is a proper prefix of it (longer).
    let matches (f: int[]) (n: int) (exact: bool) =
        if (if exact then f.Length <> n else f.Length <= n) then false
        else
            let mutable ok = true
            let mutable i = 0
            while ok && i < n do
                if f.[i] <> held.[i] then ok <- false
                i <- i + 1
            ok

    /// The frame held[0 .. n) completes (the one the channel closes, when one sequence closes
    /// both), or -1.
    let complete (n: int) =
        let mutable exact = -1
        for k in 0 .. frames.Length - 1 do
            let (tokens, e) = frames.[k]
            if matches tokens n true then
                if exact < 0 || (thinking && e = ClosesReasoning) || (not thinking && e = ClosesAnswer) then exact <- k
        exact

    /// Drops the first n held tokens.
    let shift (n: int) =
        for i in n .. count - 1 do
            held.[i - n] <- held.[i]
            payloads.[i - n] <- payloads.[i]
        for i in count - n .. count - 1 do payloads.[i] <- Unchecked.defaultof<'T>
        count <- count - n

    let apply (e: FrameEvent) (sink: IFrameSink<'T>) =
        match e with
        | OpensReasoning -> thinking <- true
        | ClosesReasoning | OpensAnswer | ClosesAnswer -> thinking <- false
        sink.Frame e

    /// Settles the held tokens: while a longer frame may still complete them they wait (unless
    /// <paramref name="final"/>); otherwise the longest frame they begin with is applied, or, when
    /// they begin with none, the first is output, and the rest is settled again.
    let rec settle (final: bool) (sink: IFrameSink<'T>) =
        if count > 0 then
            let mutable longer = false
            for k in 0 .. frames.Length - 1 do
                if matches (fst frames.[k]) count false then longer <- true
            if not longer || final then
                let mutable n = count
                let mutable found = -1
                while found < 0 && n > 0 do
                    found <- complete n
                    if found < 0 then n <- n - 1
                if found >= 0 then
                    shift n
                    apply (snd frames.[found]) sink
                else
                    sink.Output payloads.[0]
                    shift 1
                settle final sink

    /// Whether the output is in the reasoning channel (after the reasoning frame opened and before
    /// it closed).
    member _.Thinking = thinking

    /// Tokens of the longest frame (0: no frames, every token passes as it comes).
    member _.Longest = capacity

    /// Reads one token. <paramref name="special"/>: a control or user-defined token (only those
    /// can be part of a frame).
    member _.Read(token: int, special: bool, payload: 'T, sink: IFrameSink<'T>) =
        if not special || capacity = 0 then
            settle true sink
            sink.Output payload
        else
            // After every read the held tokens are a proper prefix of a frame: there is room.
            held.[count] <- token
            payloads.[count] <- payload
            count <- count + 1
            settle false sink

    /// Settles every held token (at the end of the output).
    member _.Flush(sink: IFrameSink<'T>) = settle true sink
