/// The episode codec: exact round trips of text and reasoning in every script, with markup, of
/// instants to the nanosecond across the whole range, of zones with odd offsets, of every origin (a
/// person through clients of every storable name, the cortex of any model); refusal of every
/// malformed payload and of origins that cannot be stored.
module Llama3.Tests.EpisodeTests

open System
open System.Buffers.Binary
open NodaTime
open Xunit
open Llama3.Core
open Llama3.Mind

/// The person of the tests, through the tests' client.
let person = EpisodeOrigin.Person "test"

/// The cortex of the tests: a model of its own fingerprint.
let cortex = EpisodeOrigin.Cortex(Fingerprint.ofBytes "episode-tests" (ReadOnlySpan "cortex"B))

/// The tests' origin of a speaker: the person for the user, the cortex for the assistant.
let originOf (speaker: Speaker) = if speaker = Speaker.User then person else cortex

let internal encodeFull (origin: EpisodeOrigin) (said: Instant) (zoneId: string) (offset: Offset) (text: string) (reasoning: string voption) (textMarkup: struct (int * int)[]) (reasoningMarkup: struct (int * int)[]) =
    let bytes = Array.zeroCreate<byte> (EpisodeCodec.encodedSize origin zoneId text reasoning textMarkup reasoningMarkup)
    EpisodeCodec.encode (Span bytes) origin said zoneId offset text reasoning textMarkup reasoningMarkup
    bytes

let internal encodeOf (origin: EpisodeOrigin) (said: Instant) (zoneId: string) (offset: Offset) (text: string) =
    encodeFull origin said zoneId offset text ValueNone [||] [||]

/// Texts of every script, with combining marks, surrogate pairs, controls, NUL and right-to-left runs.
let texts =
    [ ""
      "eu moro em Curitiba"
      "agora estou morando em S\u00e3o Paulo"
      "\u4f60\u597d\uff0c\u4e16\u754c"
      "\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644\u0645 123"
      "\u05e9\u05dc\u05d5\u05dd \u05e2\u05d5\u05dc\u05dd"
      "\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u0941\u0928\u093f\u092f\u093e"
      "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35"
      "\ud83d\udc4b\ud83c\udffd \ud83d\udc68\u200d\ud83d\udc69\u200d\ud83d\udc67 \ud83c\uddf7\ud83c\uddf8"
      "e\u0301\u0302\u0303 \u1100\u1161\u11a8"
      "nul\u0000inside\r\n\ttabs\u001b[0m"
      "\ud800\udc00\udbff\udfff"
      "\U0010FFFF\U00010000"
      String('\uffff', 3) + "\ufeff\ufffd" ]

let instants =
    [ Instant.FromUtc(2026, 11, 19, 14, 30, 5)
      Instant.FromUtc(2026, 11, 19, 14, 30, 5).PlusNanoseconds 123456789L
      Instant.FromUnixTimeTicks(-1L).PlusNanoseconds -37L
      Instant.FromUnixTimeSeconds 0L
      Instant.MinValue
      Instant.MaxValue
      Instant.MinValue.PlusNanoseconds 1L
      Instant.MaxValue.PlusNanoseconds -1L ]

let zones =
    [ DateTimeZoneProviders.Tzdb.["America/Sao_Paulo"]
      DateTimeZoneProviders.Tzdb.["Asia/Kathmandu"]
      DateTimeZoneProviders.Tzdb.["Pacific/Chatham"]
      DateTimeZoneProviders.Tzdb.["America/St_Johns"]
      DateTimeZone.Utc
      DateTimeZone.ForOffset(Offset.FromHoursAndMinutes(-9, -30))
      DateTimeZone.ForOffset Offset.MaxValue
      DateTimeZone.ForOffset Offset.MinValue ]

[<Fact>]
let ``episodes round-trip exactly`` () =
    for text in texts do
        for said in instants do
            for zone in zones do
                for origin in [ person; cortex; EpisodeOrigin.Person "c"; EpisodeOrigin.Person(String('~', 255)) ] do
                    let offset = zone.GetUtcOffset said
                    let bytes = encodeOf origin said zone.Id offset text
                    // At the ends of the range a large offset shows a local time no clock can: such
                    // a reading cannot come from a ZonedDateTime and is refused when decoding.
                    let local = try ValueSome(said.WithOffset offset) with :? ArgumentOutOfRangeException | :? OverflowException -> ValueNone
                    Assert.Equal(local.IsNone, (EpisodeCodec.problem (ReadOnlySpan bytes)).IsSome)
                    if (EpisodeCodec.problem (ReadOnlySpan bytes)).IsNone then
                        let e = EpisodeCodec.decode 7UL (ReadOnlySpan bytes)
                        Assert.Equal(7UL, e.Lsn)
                        Assert.Equal(origin, e.Origin)
                        Assert.Equal(origin.Speaker, e.Speaker)
                        Assert.Equal(said, e.Said)
                        Assert.Equal(zone.Id, e.ZoneId)
                        Assert.Equal(offset, e.Offset)
                        Assert.Equal(text, e.Text)
                        Assert.Equal(said.WithOffset offset, e.Local)
                        Assert.Equal(ValueNone, e.Reasoning)

/// Markup ranges over a text: every other character run of up to 3 characters, never splitting a
/// surrogate pair.
let private markupOver (text: string) =
    [| let mutable i = 0
       let mutable on = false
       while i < text.Length do
           let mutable j = min text.Length (i + 1 + i % 3)
           if j < text.Length && Char.IsLowSurrogate text.[j] then j <- j + 1
           if on then yield struct (i, j)
           on <- not on
           i <- j |]

[<Fact>]
let ``reasoning and markup round-trip exactly`` () =
    let said = Instant.FromUtc(2026, 11, 19, 14, 30, 5).PlusNanoseconds 9L
    for text in texts do
        for reasoning in [ ValueNone; ValueSome ""; ValueSome "pensando \u4f60\u597d"; ValueSome(List.last texts) ] do
            let textMarkup = markupOver text
            let reasoningMarkup = match reasoning with ValueSome r -> markupOver r | ValueNone -> [||]
            let bytes = encodeFull cortex said "Asia/Kathmandu" (Offset.FromHoursAndMinutes(5, 45)) text reasoning textMarkup reasoningMarkup
            Assert.True((EpisodeCodec.problem (ReadOnlySpan bytes)).IsNone)
            let e = EpisodeCodec.decode 3UL (ReadOnlySpan bytes)
            Assert.Equal(text, e.Text)
            Assert.Equal(reasoning, e.Reasoning)
            Assert.Equal<struct (int * int)[]>(textMarkup, e.TextMarkup)
            Assert.Equal<struct (int * int)[]>(reasoningMarkup, e.ReasoningMarkup)

[<Fact>]
let ``markup that does not fit its text is refused before encoding`` () =
    let encode text reasoning tm rm = encodeFull cortex (Instant.FromUnixTimeSeconds 0L) "UTC" Offset.Zero text reasoning tm rm |> ignore
    let refuses tm rm reasoning =
        Assert.Throws<ArgumentException>(fun () -> encode "abcdef" reasoning tm rm) |> ignore
    refuses [| struct (2, 2) |] [||] ValueNone
    refuses [| struct (3, 2) |] [||] ValueNone
    refuses [| struct (-1, 2) |] [||] ValueNone
    refuses [| struct (0, 7) |] [||] ValueNone
    refuses [| struct (0, 3); struct (2, 4) |] [||] ValueNone
    refuses [| struct (3, 4); struct (0, 2) |] [||] ValueNone
    refuses [||] [| struct (0, 1) |] ValueNone
    refuses [||] [| struct (0, 3) |] (ValueSome "ab")
    Assert.Throws<ArgumentException>(fun () -> encode "a" (ValueSome(string (char 0xD800))) [||] [||]) |> ignore
    // Adjacent ranges and the whole text are fine.
    encode "abcdef" (ValueSome "xy") [| struct (0, 3); struct (3, 6) |] [| struct (0, 2) |]

[<Fact>]
let ``text that is not well-formed Unicode is refused before encoding`` () =
    // Built at run time: the compiler turns a lone surrogate in a literal into U+FFFD.
    let lone (code: int) = string (char code)
    for text in [ lone 0xD800; "a" + lone 0xDC00 + "b"; lone 0xDFFF + lone 0xD800; "ok" + lone 0xDBFF ] do
        Assert.Throws<ArgumentException>(fun () -> EpisodeCodec.encodedSize person "UTC" text ValueNone [||] [||] |> ignore) |> ignore
        Assert.Throws<ArgumentException>(fun () -> EpisodeCodec.encodedSize person "UTC" "ok" (ValueSome text) [||] [||] |> ignore) |> ignore
    for zone in [ ""; "Am\u00e9rica/X"; "a\tb"; "a\u007fb"; "a\nb"; String('Z', 70000) ] do
        Assert.True((EpisodeCodec.zoneIdProblem zone).IsSome, zone)
    // tzdb ids, fixed-offset ids and Windows ids (which hold spaces) are all storable.
    for zone in [ "Etc/GMT+12"; "UTC+05:45"; "E. South America Standard Time"; String('Z', 65535) ] do
        Assert.True((EpisodeCodec.zoneIdProblem zone).IsNone, zone)

[<Fact>]
let ``every malformed payload is refused`` () =
    let good = encodeOf person (Instant.FromUtc(2026, 1, 2, 3, 4, 5)) "America/Sao_Paulo" (Offset.FromHours -3) "ol\u00e1 mundo \u00e9"
    Assert.True((EpisodeCodec.problem (ReadOnlySpan good)).IsNone)
    let refused (name: string) (mutate: byte[] -> byte[]) =
        let bytes = mutate (Array.copy good)
        match EpisodeCodec.problem (ReadOnlySpan bytes) with
        | ValueSome _ -> ()
        | ValueNone -> failwith $"%s{name}: accepted"
    refused "short" (fun b -> b.[.. 34])
    refused "empty" (fun _ -> [||])
    refused "version 0" (fun b -> b.[0] <- 0uy; b)
    refused "version 2" (fun b -> b.[0] <- 2uy; b)
    refused "version 4" (fun b -> b.[0] <- 4uy; b)
    refused "origin 0" (fun b -> b.[1] <- 0uy; b)
    refused "origin 3" (fun b -> b.[1] <- 3uy; b)
    refused "the cortex with a client's name" (fun b -> b.[1] <- 2uy; b)
    refused "reserved field set" (fun b -> b.[35] <- 1uy; b)
    refused "empty client" (fun b -> BinaryPrimitives.WriteUInt16LittleEndian(Span(b, 32, 2), 0us); b)
    refused "client past the payload" (fun b -> BinaryPrimitives.WriteUInt16LittleEndian(Span(b, 32, 2), uint16 b.Length); b)
    refused "client with a control character" (fun b -> b.[36 + 17] <- 0x1Fuy; b)
    refused "client with a high byte" (fun b -> b.[36 + 17] <- 0xC3uy; b)
    refused "zone past end" (fun b -> BinaryPrimitives.WriteUInt16LittleEndian(Span(b, 2, 2), uint16 b.Length); b)
    refused "empty zone" (fun b -> BinaryPrimitives.WriteUInt16LittleEndian(Span(b, 2, 2), 0us); b)
    refused "zone with a control character" (fun b -> b.[38] <- 0x1Fuy; b)
    refused "zone with DEL" (fun b -> b.[38] <- 0x7Fuy; b)
    refused "zone with a high byte" (fun b -> b.[38] <- 0xC3uy; b)
    refused "offset past 18 h" (fun b -> BinaryPrimitives.WriteInt32LittleEndian(Span(b, 4, 4), 18 * 3600 + 1); b)
    refused "offset before -18 h" (fun b -> BinaryPrimitives.WriteInt32LittleEndian(Span(b, 4, 4), -18 * 3600 - 1); b)
    refused "seconds past the range" (fun b -> BinaryPrimitives.WriteInt64LittleEndian(Span(b, 8, 8), Instant.MaxValue.ToUnixTimeSeconds() + 1L); b)
    refused "seconds before the range" (fun b -> BinaryPrimitives.WriteInt64LittleEndian(Span(b, 8, 8), Instant.MinValue.ToUnixTimeSeconds() - 1L); b)
    refused "local time past the range" (fun b -> BinaryPrimitives.WriteInt64LittleEndian(Span(b, 8, 8), Instant.MaxValue.ToUnixTimeSeconds() - 3600L); BinaryPrimitives.WriteInt32LittleEndian(Span(b, 4, 4), 3601); b)
    refused "local time before the range" (fun b -> BinaryPrimitives.WriteInt64LittleEndian(Span(b, 8, 8), Instant.MinValue.ToUnixTimeSeconds() + 60L); BinaryPrimitives.WriteInt32LittleEndian(Span(b, 4, 4), -61); b)
    refused "negative nanoseconds" (fun b -> BinaryPrimitives.WriteInt32LittleEndian(Span(b, 16, 4), -1); b)
    refused "a whole second of nanoseconds" (fun b -> BinaryPrimitives.WriteInt32LittleEndian(Span(b, 16, 4), 1_000_000_000); b)
    refused "cut" (fun b -> b.[.. b.Length - 2])
    refused "grown" (fun b -> Array.append b [| 0x41uy |])
    refused "invalid UTF-8" (fun b -> b.[b.Length - 1] <- 0xFFuy; b)
    refused "text length past the payload" (fun b -> BinaryPrimitives.WriteInt32LittleEndian(Span(b, 20, 4), 1000); b)
    refused "reasoning claimed but absent" (fun b -> BinaryPrimitives.WriteInt32LittleEndian(Span(b, 24, 4), 2); b)
    refused "markup claimed but absent" (fun b -> BinaryPrimitives.WriteUInt16LittleEndian(Span(b, 28, 2), 1us); b)
    // A client's name of another length, the payload's sizes kept consistent: empty and 256 bytes
    // are refused by the origin's own rule, 1 and 255 accepted.
    let withClient (name: byte[]) =
        let zone = int (BinaryPrimitives.ReadUInt16LittleEndian(ReadOnlySpan(good, 2, 2)))
        let at = 36 + zone
        let old = int (BinaryPrimitives.ReadUInt16LittleEndian(ReadOnlySpan(good, 32, 2)))
        let b = Array.concat [ good.[.. at - 1]; name; good.[at + old ..] ]
        BinaryPrimitives.WriteUInt16LittleEndian(Span(b, 32, 2), uint16 name.Length)
        b
    for length, accepted in [ 0, false; 1, true; 255, true; 256, false ] do
        let b = withClient (Array.create length (byte 'a'))
        Assert.Equal(accepted, (EpisodeCodec.problem (ReadOnlySpan b)).IsNone)
    // The cortex's fingerprint: 16 bytes, no other length.
    let fromCortex = encodeOf cortex (Instant.FromUtc(2026, 1, 2, 3, 4, 5)) "UTC" Offset.Zero "ok"
    Assert.True((EpisodeCodec.problem (ReadOnlySpan fromCortex)).IsNone)
    for length in [ 0; 15; 17; 255 ] do
        let b = Array.copy fromCortex
        BinaryPrimitives.WriteUInt16LittleEndian(Span(b, 32, 2), uint16 length)
        Assert.True((EpisodeCodec.problem (ReadOnlySpan b)).IsSome, $"cortex origin of %d{length} bytes")

/// Origins that cannot be stored are refused before encoding: an empty client, a name longer than
/// 255 characters, one with a character outside printable ASCII; any fingerprint is a model.
[<Fact>]
let ``origins that cannot be stored are refused before encoding`` () =
    for client in [ ""; String('a', 256); "caf\u00e9"; "a\tb"; "a\u007fb"; "\ud83d\ude00" ] do
        Assert.True((EpisodeCodec.originProblem (EpisodeOrigin.Person client)).IsSome, client)
        Assert.Throws<ArgumentException>(fun () -> EpisodeCodec.encodedSize (EpisodeOrigin.Person client) "UTC" "x" ValueNone [||] [||] |> ignore) |> ignore
    for client in [ "a"; "cli"; "web app 2"; String('~', 255) ] do
        Assert.True((EpisodeCodec.originProblem (EpisodeOrigin.Person client)).IsNone, client)
    Assert.True((EpisodeCodec.originProblem (EpisodeOrigin.Cortex Unchecked.defaultof<Fingerprint>)).IsNone)
    Assert.Equal(Speaker.User, (EpisodeOrigin.Person "x").Speaker)
    Assert.Equal(Speaker.Assistant, cortex.Speaker)

[<Fact>]
let ``malformed reasoning and markup are refused`` () =
    let good = encodeFull cortex (Instant.FromUtc(2026, 1, 2, 3, 4, 5)) "UTC" Offset.Zero "abcdef" (ValueSome "xyz") [| struct (1, 3); struct (4, 6) |] [| struct (0, 2) |]
    Assert.True((EpisodeCodec.problem (ReadOnlySpan good)).IsNone)
    let rangesAt = good.Length - 24
    let refused (name: string) (mutate: byte[] -> unit) =
        let b = Array.copy good
        mutate b
        match EpisodeCodec.problem (ReadOnlySpan b) with
        | ValueSome _ -> ()
        | ValueNone -> failwith $"%s{name}: accepted"
    let range (i: int) (start: int) (finish: int) (b: byte[]) =
        BinaryPrimitives.WriteUInt32LittleEndian(Span(b, rangesAt + 8 * i, 4), uint32 start)
        BinaryPrimitives.WriteUInt32LittleEndian(Span(b, rangesAt + 8 * i + 4, 4), uint32 finish)
    refused "empty range" (range 0 2 2)
    refused "reversed range" (range 0 3 1)
    refused "overlapping ranges" (range 1 2 5)
    refused "range past the text" (range 1 4 7)
    refused "reasoning range past the reasoning" (range 2 0 4)
    refused "huge range" (range 0 0 0xFFFFFFFF)
    refused "reasoning markup without reasoning" (fun b -> BinaryPrimitives.WriteInt32LittleEndian(Span(b, 24, 4), 0); BinaryPrimitives.WriteInt32LittleEndian(Span(b, 20, 4), 9))
    refused "invalid UTF-8 in the reasoning" (fun b -> b.[rangesAt - 1] <- 0xFFuy)
    // The boundary between text and reasoning moved: the text's last range now ends past it.
    refused "text and reasoning lengths moved" (fun b -> BinaryPrimitives.WriteInt32LittleEndian(Span(b, 20, 4), 5); BinaryPrimitives.WriteInt32LittleEndian(Span(b, 24, 4), 5))

let private shownBytes (shown: Shown) =
    let b = Array.zeroCreate<byte> (ShownCodec.encodedSize shown)
    ShownCodec.encode (Span b) shown
    b

[<Fact>]
let ``Shown records round-trip exactly`` () =
    let cases =
        [ { Turn = 1UL; Reply = 2UL; Clock = DateTime.MinValue; Rebase = false; Added = [||]; Removed = [||] }
          { Turn = 9UL; Reply = 10UL; Clock = DateTime(2026, 11, 19, 9, 30, 15).AddTicks 7L; Rebase = false; Added = [| 1UL; 2UL; 5UL |]; Removed = [| 3UL |] }
          { Turn = UInt64.MaxValue - 1UL; Reply = UInt64.MaxValue; Clock = DateTime.MaxValue; Rebase = false; Added = [| 1UL .. 2UL .. 4001UL |]; Removed = [| 2UL .. 2UL .. 4000UL |] }
          { Turn = 50UL; Reply = 51UL; Clock = DateTime(2030, 5, 5); Rebase = true; Added = [| 1UL .. 49UL |]; Removed = [||] } ]
    for shown in cases do
        Assert.True((ShownCodec.problem shown).IsNone)
        match ShownCodec.decode (ReadOnlySpan(shownBytes shown)) with
        | Ok back -> Assert.Equal(shown, back)
        | Error e -> failwith e

[<Fact>]
let ``malformed Shown records are refused, before encoding and when decoding`` () =
    let good = { Turn = 9UL; Reply = 10UL; Clock = DateTime(2026, 1, 1); Rebase = false; Added = [| 1UL; 4UL |]; Removed = [| 2UL; 3UL |] }
    for name, bad in
        [ "turn 0", { good with Turn = 0UL }
          "reply before the turn", { good with Reply = 8UL }
          "reply equal to the turn", { good with Reply = 9UL }
          "added not increasing", { good with Added = [| 4UL; 1UL |] }
          "added repeated", { good with Added = [| 1UL; 1UL |] }
          "added LSN 0", { good with Added = [| 0UL; 1UL |] }
          "added at the turn", { good with Added = [| 1UL; 9UL |] }
          "removed after the turn", { good with Removed = [| 2UL; 12UL |] }
          "added and removed", { good with Removed = [| 2UL; 4UL |] }
          "a rebase that removes", { good with Rebase = true } ] do
        Assert.True((ShownCodec.problem bad).IsSome, name)
        // The same fields written past the check are refused when read.
        let bytes = Array.zeroCreate<byte> (ShownCodec.encodedSize bad)
        ShownCodec.encode (Span bytes) bad
        match ShownCodec.decode (ReadOnlySpan bytes) with
        | Error _ -> ()
        | Ok _ -> failwith $"%s{name}: accepted"
    let bytes = shownBytes good
    let refused (name: string) (mutate: byte[] -> byte[]) =
        match ShownCodec.decode (ReadOnlySpan(mutate (Array.copy bytes))) with
        | Error _ -> ()
        | Ok _ -> failwith $"%s{name}: accepted"
    refused "version 2" (fun b -> b.[0] <- 2uy; b)
    refused "reserved byte" (fun b -> b.[3] <- 1uy; b)
    refused "unknown flag" (fun b -> b.[1] <- 2uy; b)
    refused "reserved tail" (fun b -> b.[44] <- 1uy; b)
    refused "cut" (fun b -> b.[.. b.Length - 2])
    refused "grown" (fun b -> Array.append b (Array.zeroCreate 8))
    refused "short" (fun b -> b.[.. 40])
    refused "negative count" (fun b -> BinaryPrimitives.WriteInt32LittleEndian(Span(b, 32, 4), -1); b)
    refused "counts moved" (fun b -> BinaryPrimitives.WriteInt32LittleEndian(Span(b, 32, 4), 3); BinaryPrimitives.WriteInt32LittleEndian(Span(b, 36, 4), 1); b)
    refused "clock past its range" (fun b -> BinaryPrimitives.WriteInt64LittleEndian(Span(b, 24, 8), DateTime.MaxValue.Ticks + 1L); b)
    refused "negative clock" (fun b -> BinaryPrimitives.WriteInt64LittleEndian(Span(b, 24, 8), -1L); b)
