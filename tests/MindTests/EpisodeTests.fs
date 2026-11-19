/// The episode codec: exact round trips of text in every script, of instants to the nanosecond
/// across the whole range, of zones with odd offsets; refusal of every malformed payload.
module Llama3.Tests.EpisodeTests

open System
open System.Buffers.Binary
open NodaTime
open Xunit
open Llama3.Mind

let internal encodeOf (speaker: Speaker) (said: Instant) (zoneId: string) (offset: Offset) (text: string) =
    let bytes = Array.zeroCreate<byte> (EpisodeCodec.encodedSize zoneId text)
    EpisodeCodec.encode (Span bytes) speaker said zoneId offset text
    bytes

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
                for speaker in [ Speaker.User; Speaker.Assistant ] do
                    let offset = zone.GetUtcOffset said
                    let bytes = encodeOf speaker said zone.Id offset text
                    // At the ends of the range a large offset shows a local time no clock can: such
                    // a reading cannot come from a ZonedDateTime and is refused when decoding.
                    let local = try ValueSome(said.WithOffset offset) with :? ArgumentOutOfRangeException | :? OverflowException -> ValueNone
                    Assert.Equal(local.IsNone, (EpisodeCodec.problem (ReadOnlySpan bytes)).IsSome)
                    if (EpisodeCodec.problem (ReadOnlySpan bytes)).IsNone then
                        let e = EpisodeCodec.decode 7UL (ReadOnlySpan bytes)
                        Assert.Equal(7UL, e.Lsn)
                        Assert.Equal(speaker, e.Speaker)
                        Assert.Equal(said, e.Said)
                        Assert.Equal(zone.Id, e.ZoneId)
                        Assert.Equal(offset, e.Offset)
                        Assert.Equal(text, e.Text)
                        Assert.Equal(said.WithOffset offset, e.Local)

[<Fact>]
let ``text that is not well-formed Unicode is refused before encoding`` () =
    // Built at run time: the compiler turns a lone surrogate in a literal into U+FFFD.
    let lone (code: int) = string (char code)
    for text in [ lone 0xD800; "a" + lone 0xDC00 + "b"; lone 0xDFFF + lone 0xD800; "ok" + lone 0xDBFF ] do
        Assert.Throws<ArgumentException>(fun () -> EpisodeCodec.encodedSize "UTC" text |> ignore) |> ignore
    for zone in [ ""; "Am\u00e9rica/X"; "a\tb"; "a\u007fb"; "a\nb"; String('Z', 70000) ] do
        Assert.True((EpisodeCodec.zoneIdProblem zone).IsSome, zone)
    // tzdb ids, fixed-offset ids and Windows ids (which hold spaces) are all storable.
    for zone in [ "Etc/GMT+12"; "UTC+05:45"; "E. South America Standard Time"; String('Z', 65535) ] do
        Assert.True((EpisodeCodec.zoneIdProblem zone).IsNone, zone)

[<Fact>]
let ``every malformed payload is refused`` () =
    let good = encodeOf Speaker.User (Instant.FromUtc(2026, 1, 2, 3, 4, 5)) "America/Sao_Paulo" (Offset.FromHours -3) "ol\u00e1 mundo \u00e9"
    Assert.True((EpisodeCodec.problem (ReadOnlySpan good)).IsNone)
    let refused (name: string) (mutate: byte[] -> byte[]) =
        let bytes = mutate (Array.copy good)
        match EpisodeCodec.problem (ReadOnlySpan bytes) with
        | ValueSome _ -> ()
        | ValueNone -> failwith $"%s{name}: accepted"
    refused "short" (fun b -> b.[.. 18])
    refused "empty" (fun _ -> [||])
    refused "version 0" (fun b -> b.[0] <- 0uy; b)
    refused "version 2" (fun b -> b.[0] <- 2uy; b)
    refused "speaker 0" (fun b -> b.[1] <- 0uy; b)
    refused "speaker 3" (fun b -> b.[1] <- 3uy; b)
    refused "zone past end" (fun b -> BinaryPrimitives.WriteUInt16LittleEndian(Span(b, 2, 2), uint16 b.Length); b)
    refused "empty zone" (fun b -> BinaryPrimitives.WriteUInt16LittleEndian(Span(b, 2, 2), 0us); b)
    refused "zone with a control character" (fun b -> b.[22] <- 0x1Fuy; b)
    refused "zone with DEL" (fun b -> b.[22] <- 0x7Fuy; b)
    refused "zone with a high byte" (fun b -> b.[22] <- 0xC3uy; b)
    refused "offset past 18 h" (fun b -> BinaryPrimitives.WriteInt32LittleEndian(Span(b, 4, 4), 18 * 3600 + 1); b)
    refused "offset before -18 h" (fun b -> BinaryPrimitives.WriteInt32LittleEndian(Span(b, 4, 4), -18 * 3600 - 1); b)
    refused "seconds past the range" (fun b -> BinaryPrimitives.WriteInt64LittleEndian(Span(b, 8, 8), Instant.MaxValue.ToUnixTimeSeconds() + 1L); b)
    refused "seconds before the range" (fun b -> BinaryPrimitives.WriteInt64LittleEndian(Span(b, 8, 8), Instant.MinValue.ToUnixTimeSeconds() - 1L); b)
    refused "local time past the range" (fun b -> BinaryPrimitives.WriteInt64LittleEndian(Span(b, 8, 8), Instant.MaxValue.ToUnixTimeSeconds() - 3600L); BinaryPrimitives.WriteInt32LittleEndian(Span(b, 4, 4), 3601); b)
    refused "local time before the range" (fun b -> BinaryPrimitives.WriteInt64LittleEndian(Span(b, 8, 8), Instant.MinValue.ToUnixTimeSeconds() + 60L); BinaryPrimitives.WriteInt32LittleEndian(Span(b, 4, 4), -61); b)
    refused "negative nanoseconds" (fun b -> BinaryPrimitives.WriteInt32LittleEndian(Span(b, 16, 4), -1); b)
    refused "a whole second of nanoseconds" (fun b -> BinaryPrimitives.WriteInt32LittleEndian(Span(b, 16, 4), 1_000_000_000); b)
    refused "cut inside a character" (fun b -> b.[.. b.Length - 2])
    refused "invalid UTF-8" (fun b -> b.[b.Length - 1] <- 0xFFuy; b)
    refused "overlong UTF-8" (fun b -> Array.append b [| 0xC0uy; 0xAFuy |])
    refused "encoded surrogate" (fun b -> Array.append b [| 0xEDuy; 0xA0uy; 0x80uy |])
