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

/// The two tokens around a span the model writes (its reasoning, a tool call).
[<Struct>]
type Delimiters = { Open: int; Close: int }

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
/// messages finds the tokens that end a turn, delimit reasoning and wrap tool calls. Message
/// content reaches the model only as text: only template text can produce control tokens.
[<Sealed>]
type ModelProtocol private (source: string, template: Template, tokenizer: ITokenizer, matcher: SpecialMatcher, constants: (string * Value) list) =
    let mentioned = matcher.All source |> Seq.map (fun (struct (_, id)) -> id) |> Set.ofSeq
    let mutable structural: Set<int> = Set.empty
    let mutable endOfTurn: int option = None
    let mutable thinking: Delimiters option = None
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

    /// The token that closes an assistant turn (the first control token after its content).
    member _.EndOfTurn = endOfTurn
    /// The tokens around the reasoning of an assistant turn, when the template renders reasoning.
    member _.Thinking = thinking
    /// The template reacts to <c>enable_thinking</c>.
    member _.ThinkingToggle = thinkingToggle
    /// The tokens around a tool call, when the template wraps calls in their own tokens.
    member _.ToolCall = toolCall
    /// Tokens that structure turns: those of a user turn, the end of turn, and the generation
    /// prompt's tokens that also open an assistant turn in the history.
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
        let user = ChatMessage.Create(User, s1)
        let assistant = ChatMessage.Create(Assistant, s2)
        // Turn structure never delimits a span of the model's output: the tokens of a user turn,
        // the end of turn, and the generation prompt's tokens that also open an assistant turn in
        // the history (its role header, read from an assistant turn that is not the last one, as
        // templates render the last turn differently). A token only the generation prompt
        // writes, such as a reasoning opener, is not structure.
        let userTurn = ids (render [ user ] false None)
        let generationPrompt =
            match render [ user ] false None, render [ user ] true None with
            | Some plain, Some prompt when prompt.StartsWith(plain, StringComparison.Ordinal) -> ids (Some(prompt.Substring plain.Length))
            | _, prompt -> ids prompt
        let header =
            match render [ user; assistant; ChatMessage.Create(User, s5) ] false None with
            | Some t ->
                let u = t.IndexOf(s1, StringComparison.Ordinal)
                let i = t.IndexOf(s2, StringComparison.Ordinal)
                matcher.All t
                |> Seq.filter (fun (struct (p, _)) -> u >= 0 && p > u && p < i)
                |> Seq.map (fun (struct (_, id)) -> id)
                |> Set.ofSeq
            | None -> Set.empty
        match render [ user; assistant ] false None with
        | Some t ->
            let i = t.IndexOf(s2, StringComparison.Ordinal)
            if i >= 0 then
                structural <- Set.union userTurn (Set.intersect generationPrompt header)
                let struct (p, id, _) = matcher.Next(t, i + s2.Length)
                if p >= 0 then
                    endOfTurn <- Some id
                    structural <- structural.Add id
            else structural <- userTurn
        | None -> structural <- userTurn
        // Reasoning: the tokens right around the sentinel reasoning (only whitespace between).
        match render [ user; { assistant with Reasoning = Some s3 } ] false None with
        | Some t ->
            let i = t.IndexOf(s3, StringComparison.Ordinal)
            if i >= 0 then
                let tokens = matcher.All t
                let blank (a: int) (b: int) = a <= b && Seq.forall Value.isSpace (t.Substring(a, b - a))
                let before = tokens |> Seq.filter (fun (struct (p, _)) -> p < i) |> Seq.tryLast
                let after = tokens |> Seq.filter (fun (struct (p, _)) -> p > i) |> Seq.tryHead
                match before, after with
                | Some(struct (p, o)), Some(struct (q, c)) when
                    o <> c && not (structural.Contains o) && not (structural.Contains c)
                    && blank (p + tokenizer.TokenText(o).Length) i && blank (i + s3.Length) q ->
                    thinking <- Some { Open = o; Close = c }
                | _ -> ()
        | None -> ()
        thinkingToggle <- render [ user ] true (Some true) <> render [ user ] true (Some false)
        // Tool calls: the outermost pair, around the sentinel name, of tokens that appear only
        // when the assistant turn holds a call.
        let plain = ids (render [ user; ChatMessage.Create(Assistant, "") ] false None)
        match render [ user; { ChatMessage.Create(Assistant, "") with ToolCalls = [ { Name = s4; Arguments = "{}" } ] } ] false None with
        | Some t ->
            let i = t.IndexOf(s4, StringComparison.Ordinal)
            if i >= 0 then
                let isDelimiter id =
                    not (plain.Contains id) && not (structural.Contains id)
                    && (match thinking with Some d -> id <> d.Open && id <> d.Close | None -> true)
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
