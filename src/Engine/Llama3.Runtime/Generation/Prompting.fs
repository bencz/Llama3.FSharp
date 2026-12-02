namespace Llama3

open System
open System.Collections.Generic
open Llama3.Core

/// The part of a chat prompt every conversation with the same system messages shares.
module internal Prompting =

    /// The tokens of the leading system messages of <paramref name="messages"/> followed by an
    /// empty user message, as the protocol renders them: the part of a rendering every
    /// conversation with these system messages shares (the prefix-cache blocks within it are
    /// shared by all of them). None without system messages, or when the template cannot render
    /// them alone.
    let sharedPart (protocol: ModelProtocol) (messages: IReadOnlyList<ChatMessage>) (enableThinking: bool) (now: DateTime) =
        let mutable count = 0
        while count < messages.Count && messages.[count].Role = System do count <- count + 1
        if count = 0 then ValueNone
        else
            let part = Seq.append (Seq.take count messages) [ ChatMessage.Create(User, "") ]
            try ValueSome(protocol.Encode(part, { RenderOptions.Default with AddGenerationPrompt = false; EnableThinking = Some enableThinking; Now = now }))
            with :? Jinja.TemplateException -> ValueNone

    /// The length of the common prefix of <paramref name="part"/> and <paramref name="tokens"/>.
    let shared (part: int[] voption) (tokens: int[]) =
        match part with
        | ValueSome p ->
            let n = min p.Length tokens.Length
            let mutable i = 0
            while i < n && p.[i] = tokens.[i] do i <- i + 1
            i
        | ValueNone -> 0
