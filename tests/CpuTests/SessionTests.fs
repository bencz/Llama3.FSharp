/// End-to-end decode loop and chat semantics on a synthetic GGUF model (CPU, exact float path,
/// greedy sampling: every run is deterministic, so sessions can be compared token for token).
module Llama3.Tests.SessionTests

open System
open System.IO
open System.Threading
open Xunit
open Llama3
open Llama3.Core
open Llama3.Tests.GgufWriter

let private options =
    { ModelOptions.Default with
        ExecutionMode = CpuOnly
        ContextLength = Some 256
        QuantizedCpuActivations = false
        CpuThreads = 2
        // Prompts span several steps, so a turn can be cancelled while its prompt is being fed.
        StepTokens = 2 }

let private greedy n =
    { GenerationSettings.Default with MaxNewTokens = n; Sampling = SamplingSettings.Greedy }

/// Loads the synthetic model through the real GGUF path; <paramref name="adjust"/> may change the
/// loaded description (e.g. stop tokens) before the runtime takes it over.
let private withModel (adjust: LoadedModel -> LoadedModel) (test: Llama3Model -> unit) =
    let dir = Directory.CreateTempSubdirectory("llama3-session-").FullName
    try
        let path = writeModel dir "chat" (ReferenceModel.synthetic 41 GgmlType.Q8_0 false) 1
        use model = Llama3.fromLoaded options (adjust (ModelLoader.load path None LoadOptions.Default))
        test model
    finally
        Directory.Delete(dir, true)

let private history (chat: ChatSession) = chat.History |> Seq.toArray

/// The uninterrupted two-turn conversation every scenario must reproduce.
let private reference (model: Llama3Model) =
    use chat = model.CreateChat()
    let first = chat.Send("hello there", greedy 4)
    let second = chat.Send("and again", greedy 4)
    first.Text, second.Text, history chat

[<Fact>]
let ``a turn cancelled before it starts leaves the session unchanged`` () =
    withModel id (fun model ->
        let refFirst, refSecond, refHistory = reference model
        use chat = model.CreateChat()
        Assert.Equal(refFirst, (chat.Send("hello there", greedy 4)).Text)
        let before = history chat
        use cts = new CancellationTokenSource()
        cts.Cancel()
        let cancelled = chat.Send("interrupted", greedy 4, ignore, cts.Token)
        Assert.Equal(Cancelled, cancelled.StopReason)
        Assert.Equal<int[]>(before, history chat)
        Assert.Equal(refSecond, (chat.Send("and again", greedy 4)).Text)
        Assert.Equal<int[]>(refHistory, history chat))

[<Fact>]
let ``a turn cancelled while its prompt is being fed leaves the conversation unchanged`` () =
    withModel id (fun model ->
        let refFirst, refSecond, refHistory = reference model
        use chat = model.CreateChat()
        Assert.Equal(refFirst, (chat.Send("hello there", greedy 4)).Text)
        use cts = new CancellationTokenSource()
        // Echoed prompt tokens arrive while feeding: cancel after the third one.
        let mutable seen = 0
        let onToken (t: GeneratedToken) =
            if t.IsPrompt then
                seen <- seen + 1
                if seen = 3 then cts.Cancel()
        let messages = chat.Messages.Count
        let cancelled = chat.Send("a long interrupted message", { greedy 4 with EchoPrompt = true }, onToken, cts.Token)
        Assert.Equal(Cancelled, cancelled.StopReason)
        Assert.True(seen >= 3, "the prompt was not being fed")
        // The conversation is unchanged (the cache keeps what was fed; the next turn reuses it).
        Assert.Equal(messages, chat.Messages.Count)
        Assert.Equal(refSecond, (chat.Send("and again", greedy 4)).Text)
        Assert.Equal<int[]>(refHistory, history chat))

[<Fact>]
let ``interleaved sessions keep their own keys and values and stay exact`` () =
    withModel id (fun model ->
        let refFirst, refSecond, refHistory = reference model
        let refFed =
            use chat = model.CreateChat()
            chat.Send("hello there", greedy 4) |> ignore
            (chat.Send("and again", greedy 4)).PromptTokensFed
        use a = model.CreateChat()
        use b = model.CreateChat()
        Assert.Equal(refFirst, (a.Send("hello there", greedy 4)).Text)
        b.Send("something unrelated", greedy 6) |> ignore
        model.Generate("raw text", { greedy 3 with UseChatTemplate = Some false }) |> ignore
        let second = a.Send("and again", greedy 4)
        Assert.Equal(refSecond, second.Text)
        // The other sequences left a's session in place: only the new turn is fed.
        Assert.Equal(refFed, second.PromptTokensFed)
        Assert.Equal<int[]>(refHistory, history a))

[<Fact>]
let ``a sampled stop token is replaced by the template's end of turn`` () =
    // Find the first token the model answers with, then declare it a stop token.
    let mutable firstAnswer = -1
    withModel id (fun model ->
        use chat = model.CreateChat(enableThinking = true)
        chat.Send("hello there", greedy 1, (fun t -> if not t.IsPrompt && firstAnswer < 0 then firstAnswer <- t.Token)) |> ignore)
    Assert.True(firstAnswer >= 0)
    withModel (fun l -> { l with StopTokens = l.StopTokens.Add firstAnswer }) (fun model ->
        // With thinking on, the template renders the finished turn as it was prompted, so the
        // cache is kept and the turn is closed right where generation stopped.
        use chat = model.CreateChat(enableThinking = true)
        let first = chat.Send("hello there", greedy 4)
        Assert.Equal(EndOfTurn, first.StopReason)
        let turnLength = chat.Position
        chat.Send("and again", greedy 2) |> ignore
        Assert.Equal(model.Info.Protocol.Value.EndOfTurn, Some (history chat).[turnLength]))

[<Fact>]
let ``the cache always holds the tokens the template renders for the conversation`` () =
    withModel id (fun model ->
        let protocol = model.Info.Protocol.Value
        for thinking in [ false; true ] do
            use chat = model.CreateChat("be brief", thinking)
            for message in [ "hello there"; "and again"; "one more" ] do
                let prompt =
                    protocol.Encode(
                        Seq.append chat.Messages [ ChatMessage.Create(User, message) ],
                        { RenderOptions.Default with EnableThinking = Some thinking }
                    )
                chat.Send(message, greedy 3) |> ignore
                // The prompt of the turn is in the cache verbatim, then the reply.
                Assert.Equal<int[]>(prompt, (history chat).[.. prompt.Length - 1]))

[<Fact>]
let ``a prompt longer than the context raises ContextOverflowException without side effects`` () =
    withModel id (fun model ->
        use chat = model.CreateChat()
        let long = String.replicate 200 "word "
        Assert.Throws<ContextOverflowException>(fun () -> chat.Send(long, greedy 4) |> ignore) |> ignore
        Assert.Equal(0, chat.Position)
        Assert.NotEqual(Cancelled, (chat.Send("short", greedy 2)).StopReason))

/// Check raises what Send would (a rendering past the context, settings out of range) and changes
/// nothing; a Send after it reuses its rendering only when the messages, the message and the clock
/// are the ones it checked: another loaded conversation, message or clock is rendered again, so
/// each Send gives what a session that never checked gives.
[<Fact>]
let ``a check changes nothing and its rendering is reused only when nothing changed`` () =
    withModel id (fun model ->
        let clock = DateTime(2026, 3, 4, 5, 6, 7)
        let a = [ ChatMessage.Create(User, "primeira"); ChatMessage.Create(Assistant, "resposta") ]
        // As many messages as a: only their contents tell them apart.
        let b = [ ChatMessage.Create(User, "outra conversa"); ChatMessage.Create(Assistant, "outra resposta") ]
        use chat = model.CreateChat()
        Assert.Throws<ContextOverflowException>(fun () -> chat.Check(String.replicate 200 "word ", greedy 4)) |> ignore
        Assert.Throws<ArgumentOutOfRangeException>(fun () -> chat.Check("x", greedy 0)) |> ignore
        Assert.Equal(0, chat.Position)
        let unchecked (messages: ChatMessage list) (text: string) =
            use fresh = model.CreateChat()
            fresh.Load(messages, clock)
            let r = fresh.Send(text, greedy 4)
            r.Text, r.PromptTokens
        let send (messages: ChatMessage list) (text: string) =
            let r = chat.Send(text, greedy 4)
            Assert.Equal(unchecked messages text, (r.Text, r.PromptTokens))
        // Checked, then sent over the same conversation.
        chat.Load(a, clock)
        chat.Check("ola", greedy 4)
        send a "ola"
        // Checked over one conversation, sent over another loaded since.
        chat.Load(a, clock)
        chat.Check("ola", greedy 4)
        chat.Load(b, clock)
        send b "ola"
        // Checked with one message, sent with another.
        chat.Load(a, clock)
        chat.Check("ola", greedy 4)
        send a "tchau")

[<Fact>]
let ``streamed pieces reassemble the result and limits are validated`` () =
    withModel id (fun model ->
        let settings = { greedy 6 with UseChatTemplate = Some false }
        let answer = Text.StringBuilder()
        let thinking = Text.StringBuilder()
        let r =
            model.GenerateStream("the cat", settings, fun t ->
                (if t.Channel = Thinking then thinking else answer).Append(t.Text) |> ignore)
        Assert.Equal(r.Text, answer.ToString())
        Assert.Equal(r.Thinking, thinking.ToString())
        Assert.True(r.GeneratedTokens >= 1 && r.GeneratedTokens <= 6)
        Assert.Contains(r.StopReason, [ TokenLimit; EndOfTurn ])
        Assert.Throws<ArgumentOutOfRangeException>(fun () -> model.Generate("x", { settings with MaxNewTokens = 0 }) |> ignore) |> ignore)

/// An empty raw prompt starts from BOS; a model without one has nothing to start from and refuses
/// it instead of feeding an arbitrary token.
[<Fact>]
let ``an empty raw prompt starts from BOS, and a model without one refuses it`` () =
    let settings = { greedy 2 with UseChatTemplate = Some false }
    let withBos (bos: int option) (loaded: LoadedModel) =
        let t = loaded.Tokenizer
        { loaded with
            Tokenizer =
                { new ITokenizer with
                    member _.VocabSize = t.VocabSize
                    member _.BosId = bos
                    member _.EosId = t.EosId
                    member _.Encode text = t.Encode text
                    member _.Decode(previous, token) = t.Decode(previous, token)
                    member _.TryGetSpecial text = t.TryGetSpecial text
                    member _.Kind token = t.Kind token
                    member _.TokenText token = t.TokenText token } }
    withModel (withBos (Some 1)) (fun model -> Assert.Equal<int[]>([| 1 |], model.BuildPrompt("", settings)))
    withModel (withBos None) (fun model ->
        Assert.Throws<ArgumentException>(fun () -> model.BuildPrompt("", settings) |> ignore) |> ignore
        Assert.NotEmpty(model.BuildPrompt("the cat", settings)))

[<Fact>]
let ``echoed prompt tokens are streamed but are not part of the result`` () =
    withModel id (fun model ->
        let answer = Text.StringBuilder()
        let thinking = Text.StringBuilder()
        let mutable echoed = 0
        let r =
            model.GenerateStream("the cat sat", { greedy 4 with UseChatTemplate = Some false; EchoPrompt = true }, fun t ->
                if t.IsPrompt then echoed <- echoed + 1
                else (if t.Channel = Thinking then thinking else answer).Append(t.Text) |> ignore)
        Assert.True(echoed > 0, "the prompt was not echoed")
        Assert.Equal(answer.ToString(), r.Text)
        Assert.Equal(thinking.ToString(), r.Thinking))

[<Fact>]
let ``a generation prompt that opens reasoning starts the output on the thinking channel`` () =
    // The model's template replaced by one whose generation prompt ends with the reasoning opener.
    let source =
        "{%- for m in messages %}<|im_start|>{{ m.role }}\n{% if m.reasoning_content %}<think>{{ m.reasoning_content }}</think>{% endif %}"
        + "{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n<think>\n\n{% endif %}"
    withModel (fun l -> { l with Protocol = Some(ModelProtocol.Create(source, l.Tokenizer, [])) }) (fun model ->
        Assert.True(model.Info.Reasoning.IsSome, "reasoning frame not discovered")
        // The opener is followed by text: the prompt's end is read as far as its generation prompt.
        Assert.True(model.Info.Protocol.Value.GenerationPromptBound >= 2)
        use chat = model.CreateChat()
        let channels = ResizeArray<TokenChannel>()
        let r = chat.Send("hello there", greedy 4, (fun t -> if not t.IsPrompt then channels.Add t.Channel))
        Assert.NotEmpty(channels)
        Assert.Equal(Thinking, channels.[0])
        Assert.Equal(r.Thinking.Length > 0, true)
        // Turn after turn, with the history past what the prompt's end is read over, every reply
        // starts on the thinking channel again.
        let window = model.Info.Protocol.Value.GenerationPromptBound + 1
        for message in [ "and again"; "one more"; "and the last" ] do
            let channels = ResizeArray<TokenChannel>()
            chat.Send(message, greedy 4, (fun t -> if not t.IsPrompt then channels.Add t.Channel)) |> ignore
            Assert.Equal(Thinking, channels.[0])
        Assert.True(chat.Position > 2 * window, $"%d{chat.Position} tokens")
        // Echoed, the prompt's own opener switches the channel and is not shown.
        let opener = (model.Info.Tokenizer.TryGetSpecial "<think>").Value
        let echoed = ResizeArray<GeneratedToken>()
        let r = model.GenerateStream("hello there", { greedy 4 with UseChatTemplate = Some true; EchoPrompt = true }, echoed.Add)
        Assert.Contains(echoed, fun t -> t.IsPrompt)
        Assert.DoesNotContain(echoed, fun t -> t.Token = opener)
        Assert.Equal(Thinking, (echoed |> Seq.find (fun t -> not t.IsPrompt)).Channel)
        Assert.True(r.Thinking.Length > 0))

/// Injects a framed reasoning message and a framed answer after the first sampled token, then
/// halts at the next one.
type private FramedReply(reply: int[]) =
    let mutable calls = 0
    member _.Calls = calls
    interface Llama3.Runtime.ITokenHook with
        member _.After(_, _) =
            calls <- calls + 1
            if calls = 1 then Llama3.Runtime.Inject reply else Llama3.Runtime.Halt

[<Fact>]
let ``framed messages split reasoning from the answer and leave no frame in the text`` () =
    // A protocol of framed messages with no generation prompt (the model writes its headers):
    // user-defined tokens stand for the headers, content kinds and end of a message.
    let source =
        "{% for m in messages %}{% if m.role == 'user' %}<filler_0><filler_2>{{ m.content }}<filler_4>"
        + "{% else %}{% if m.reasoning_content %}<filler_1><filler_3>{{ m.reasoning_content }}<filler_4>{% endif %}"
        + "<filler_1><filler_2>{{ m.content }}<filler_4><|im_end|>{% endif %}{% endfor %}"
    withModel (fun l -> { l with Protocol = Some(ModelProtocol.Create(source, l.Tokenizer, [])) }) (fun model ->
        let t = model.Info.Tokenizer
        let id s = (t.TryGetSpecial s).Value
        let header, text, thinking, close = id "<filler_1>", id "<filler_2>", id "<filler_3>", id "<filler_4>"
        Assert.Equal(Some { Open = [| header; thinking |]; Close = [| close |] }, model.Info.Reasoning)
        Assert.Equal({ Open = [| header; text |]; Close = [| close |] }, model.Info.Answer)
        let reasoning, answer = t.Encode "the", t.Encode "in"
        let hook = FramedReply(Array.concat [ [| header; thinking |]; reasoning; [| close; header; text |]; answer; [| close |] ])
        let prompt = model.Info.Protocol.Value.Encode([ ChatMessage.Create(User, "hello") ], { RenderOptions.Default with AddGenerationPrompt = true })
        let job: Llama3.Runtime.GenerationJob =
            { Tokens = prompt
              SharedTokens = 0
              Salt = Llama3.Runtime.SequenceEngine.NewSalt()
              Session = ValueNone
              Settings = greedy 64
              Priority = Llama3.Backend.Cpu.CpuPriority.Normal
              Hook = ValueSome(hook :> Llama3.Runtime.ITokenHook)
              Cancellation = CancellationToken.None }
        let streamed = ResizeArray<GeneratedToken>()
        let outcome = Decoding.run model.Engine model.Info job streamed.Add
        Assert.Equal(2, hook.Calls)
        let r = outcome.Result
        // The first sampled token and the one the hook halted at are the model's own answer text
        // (a special token among them stays as its own text, marked as markup); the injected
        // frames are dropped and their contents land on their channels.
        let first, last = outcome.Published.[0], outcome.Published.[outcome.Published.Length - 1]
        let textOf (previous: int) (token: int) =
            if t.Kind token = TokenKind.Control then t.TokenText token else Text.Encoding.UTF8.GetString(t.Decode(previous, token))
        Assert.False(Array.contains first [| header; text; thinking; close |] || Array.contains last [| header; text; thinking; close |])
        Assert.Equal("the", r.Thinking)
        Assert.Equal(textOf prompt.[prompt.Length - 1] first + "in" + textOf close last, r.Text)
        Assert.Empty(r.ThinkingMarkup)
        let special token = t.Kind token <> TokenKind.Normal
        Assert.Equal((if special first then 1 else 0) + (if special last then 1 else 0), r.TextMarkup.Length)
        Assert.DoesNotContain(streamed, fun s -> s.Token = header || s.Token = text || s.Token = thinking || s.Token = close)
        let onChannel channel = streamed |> Seq.filter (fun s -> s.Channel = channel) |> Seq.map (fun s -> s.Text) |> String.concat ""
        Assert.Equal("the", onChannel Thinking)
        Assert.Equal(r.Text, onChannel Answer)
        // A character left incomplete when a frame closes its channel stays on that channel (as a
        // replacement character), not on the next one.
        let broken = FramedReply(Array.concat [ [| header; thinking |]; reasoning; [| 0xC3; close; header; text |]; answer; [| close |] ])
        let streamed = ResizeArray<GeneratedToken>()
        let split = Decoding.run model.Engine model.Info { job with Hook = ValueSome(broken :> Llama3.Runtime.ITokenHook) } streamed.Add
        Assert.Equal("the\uFFFD", split.Result.Thinking)
        Assert.Equal("the\uFFFD", streamed |> Seq.filter (fun s -> s.Channel = Thinking) |> Seq.map (fun s -> s.Text) |> String.concat "")
        Assert.Contains("in", split.Result.Text)
        // Output that ends in the middle of a frame (the token limit right after a header) keeps
        // the held header as its own text.
        let cut = FramedReply([| header |])
        let streamed = ResizeArray<GeneratedToken>()
        let outcome = Decoding.run model.Engine model.Info { job with Settings = greedy 1; Hook = ValueSome(cut :> Llama3.Runtime.ITokenHook) } streamed.Add
        Assert.Equal(TokenLimit, outcome.Result.StopReason)
        Assert.Equal(header, outcome.Published.[outcome.Published.Length - 1])
        Assert.Equal(textOf prompt.[prompt.Length - 1] outcome.Published.[0] + "<filler_1>", outcome.Result.Text)
        Assert.Contains(streamed, fun s -> s.Token = header && s.Text = "<filler_1>"))

[<Fact>]
let ``with framed messages the cache holds what the template renders turn after turn`` () =
    let source =
        "{% for m in messages %}{% if m.role == 'user' %}<filler_0><filler_2>{{ m.content }}<filler_4>"
        + "{% else %}{% if m.reasoning_content %}<filler_1><filler_3>{{ m.reasoning_content }}<filler_4>{% endif %}"
        + "<filler_1><filler_2>{{ m.content }}<filler_4><|im_end|>{% endif %}{% endfor %}"
    withModel (fun l -> { l with Protocol = Some(ModelProtocol.Create(source, l.Tokenizer, [])) }) (fun model ->
        let protocol = model.Info.Protocol.Value
        use chat = model.CreateChat()
        for message in [ "hello there"; "and again"; "one more" ] do
            let prompt = protocol.Encode(Seq.append chat.Messages [ ChatMessage.Create(User, message) ], RenderOptions.Default)
            chat.Send(message, greedy 3) |> ignore
            Assert.Equal<int[]>(prompt, (history chat).[.. prompt.Length - 1])
        // No frame token reached the text of a reply.
        for m in chat.Messages do
            Assert.DoesNotContain("<filler_1>", m.Content)
            Assert.DoesNotContain("<filler_4>", m.Content))

[<Fact>]
let ``a framed turn read back gives the reasoning and answer that render to its own tokens`` () =
    let source =
        "{% for m in messages %}{% if m.role == 'user' %}<filler_0><filler_2>{{ m.content }}<filler_4>"
        + "{% else %}{% if m.reasoning_content %}<filler_1><filler_3>{{ m.reasoning_content }}<filler_4>{% endif %}"
        + "<filler_1><filler_2>{{ m.content }}<filler_4><|im_end|>{% endif %}{% endfor %}"
    withModel (fun l -> { l with Protocol = Some(ModelProtocol.Create(source, l.Tokenizer, [])) }) (fun model ->
        let protocol = model.Info.Protocol.Value
        let t = model.Info.Tokenizer
        let user = [ ChatMessage.Create(User, "hello there") ]
        let prompt = protocol.Encode(user, { RenderOptions.Default with AddGenerationPrompt = true })
        let turn = { ChatMessage.Create(Assistant, "the answer, in the end") with Reasoning = Some "then the thinking" }
        let full = protocol.Encode(user @ [ turn ], { RenderOptions.Default with AddGenerationPrompt = false })
        Assert.Equal<int[]>(prompt, full.[.. prompt.Length - 1])
        // What the model writes for that turn, up to its end of turn (a stop, never published).
        let written = full.[prompt.Length .. full.Length - 2]
        Assert.Equal(protocol.EndOfTurn, Some full.[full.Length - 1])
        let reader = FrameReader<int>(model.Info.Reasoning, model.Info.Answer)
        let thinking, answer = Text.StringBuilder(), Text.StringBuilder()
        let mutable previous = prompt.[prompt.Length - 1]
        let sink =
            { new IFrameSink<int> with
                member _.Frame _ = ()
                member _.Output token =
                    (if reader.Thinking then thinking else answer).Append(Text.Encoding.UTF8.GetString(t.Decode(previous, token))) |> ignore
                    previous <- token }
        for token in written do
            match t.Kind token with
            | TokenKind.Control | TokenKind.UserDefined -> reader.Read(token, true, token, sink)
            | _ -> reader.Read(token, false, token, sink)
        reader.Flush sink
        Assert.Equal("then the thinking", thinking.ToString())
        Assert.Equal("the answer, in the end", answer.ToString())
        let again = { ChatMessage.Create(Assistant, answer.ToString()) with Reasoning = Some(thinking.ToString()) }
        Assert.Equal<int[]>(full, protocol.Encode(user @ [ again ], { RenderOptions.Default with AddGenerationPrompt = false })))
