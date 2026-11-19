namespace Llama3.Mind

open System
open System.Buffers.Binary
open System.Text
open System.Text.Unicode
open NodaTime

/// Who said an episode.
[<RequireQualifiedAccess; Struct>]
type Speaker =
    | User
    | Assistant

/// Something said in a conversation, as it was said: the truth everything else in a mind is
/// derived from. It is dated when it was said (not when it was processed), on the speaker's clock.
type Episode =
    { /// Its place in the mind's journal: unique, and the order in which the mind received it.
      Lsn: uint64
      Speaker: Speaker
      /// The instant it was said, to the nanosecond.
      Said: Instant
      /// The speaker's time zone: a tzdb id such as "America/Sao_Paulo", or a fixed-offset id.
      ZoneId: string
      /// The UTC offset the speaker's clock showed at that instant. Kept as it was: a later tzdb
      /// that redraws the zone's history does not move what the speaker saw.
      Offset: Offset
      Text: string
      /// The reasoning that preceded a reply (models that reason), when there was one.
      Reasoning: string voption
      /// Character ranges [start, end) of Text that the model wrote as control or user-defined
      /// tokens: they render as those tokens again. Everything else is data.
      TextMarkup: struct (int * int)[]
      /// The same for Reasoning.
      ReasoningMarkup: struct (int * int)[] }

    /// The local date and time the speaker saw.
    member e.Local = e.Said.WithOffset e.Offset

/// The binary form of an episode in a journal record. Version 2 (written):
///
/// | offset | size | field |
/// |---|---|---|
/// | 0 | 1 | version (2) |
/// | 1 | 1 | speaker (1 user, 2 assistant) |
/// | 2 | 2 | zone id length in bytes |
/// | 4 | 4 | UTC offset in seconds (within +-18 h) |
/// | 8 | 8 | Unix seconds of the instant (floored) |
/// | 16 | 4 | nanoseconds within that second (0 to 999999999) |
/// | 20 | 4 | text length in bytes |
/// | 24 | 4 | reasoning length in bytes + 1 (0: no reasoning) |
/// | 28 | 2 | text markup ranges |
/// | 30 | 2 | reasoning markup ranges |
/// | 32 | n | zone id (printable ASCII) |
/// | 32+n | | text (UTF-8), reasoning (UTF-8), then each range as two u32 (start, end), text's first |
///
/// Version 1 (read): bytes 0 to 19 as above with version 1, then the zone id and the text (UTF-8) to
/// the end; no reasoning, no markup.
///
/// Decoding accepts exactly what encoding produces from a valid clock reading: every field is
/// range-checked (the instant, and the local time it shows at the offset, within NodaTime's range),
/// texts must be well-formed UTF-8 and the sizes must add up to the payload, and markup ranges must be
/// increasing, disjoint and inside their text (in UTF-16 characters), so a damaged payload is refused,
/// never misread.
module internal EpisodeCodec =

    [<Literal>]
    let Version = 2uy

    [<Literal>]
    let HeaderSize = 32

    [<Literal>]
    let private HeaderSize1 = 20

    let private strictUtf8 = UTF8Encoding(false, true)

    let private speakerCode (speaker: Speaker) =
        match speaker with
        | Speaker.User -> 1uy
        | Speaker.Assistant -> 2uy

    let private isZoneIdText (id: ReadOnlySpan<byte>) =
        id.Length > 0 && id.IndexOfAnyExceptInRange(0x20uy, 0x7Euy) < 0

    /// Why <paramref name="zoneId"/> cannot be stored, if it cannot.
    let zoneIdProblem (zoneId: string) =
        if String.IsNullOrEmpty zoneId then ValueSome "the zone id is empty"
        elif zoneId.Length > int UInt16.MaxValue then ValueSome "the zone id is too long"
        elif zoneId.AsSpan().IndexOfAnyExceptInRange(' ', '~') >= 0 then ValueSome "the zone id is not printable ASCII"
        else ValueNone

    let private bytesOf (name: string) (text: string) =
        try strictUtf8.GetByteCount text
        with :? EncoderFallbackException as ex -> raise (ArgumentException($"The %s{name} is not well-formed Unicode", name, ex))

    /// Why markup ranges cannot be stored over a text of <paramref name="length"/> characters, if
    /// they cannot.
    let markupProblem (ranges: struct (int * int)[]) (length: int) =
        if ranges.Length > int UInt16.MaxValue then ValueSome "too many markup ranges"
        else
            let mutable previous = 0
            let mutable problem = ValueNone
            for struct (start, finish) in ranges do
                if problem.IsNone && (start < previous || finish <= start || finish > length) then
                    problem <- ValueSome "markup ranges must be increasing, disjoint, non-empty and inside their text"
                previous <- finish
            problem

    /// Bytes the encoded episode takes. Raises ArgumentException when a text is not well-formed
    /// Unicode (a lone surrogate cannot be stored exactly) or markup does not fit its text.
    let encodedSize (zoneId: string) (text: string) (reasoning: string voption) (textMarkup: struct (int * int)[]) (reasoningMarkup: struct (int * int)[]) =
        match markupProblem textMarkup text.Length with
        | ValueSome reason -> raise (ArgumentException(reason, "textMarkup"))
        | ValueNone -> ()
        let reasoningBytes =
            match reasoning with
            | ValueSome r ->
                match markupProblem reasoningMarkup r.Length with
                | ValueSome reason -> raise (ArgumentException(reason, "reasoningMarkup"))
                | ValueNone -> bytesOf "reasoning" r
            | ValueNone ->
                if reasoningMarkup.Length > 0 then raise (ArgumentException("Reasoning markup without reasoning", "reasoningMarkup"))
                0
        HeaderSize + zoneId.Length + bytesOf "text" text + reasoningBytes + 8 * (textMarkup.Length + reasoningMarkup.Length)

    /// Writes the episode into <paramref name="dest"/>, which is exactly encodedSize bytes long.
    let encode (dest: Span<byte>) (speaker: Speaker) (said: Instant) (zoneId: string) (offset: Offset) (text: string) (reasoning: string voption) (textMarkup: struct (int * int)[]) (reasoningMarkup: struct (int * int)[]) =
        let seconds = said.ToUnixTimeSeconds()
        let nanos = (said - Instant.FromUnixTimeSeconds seconds).ToInt64Nanoseconds()
        let textBytes = strictUtf8.GetByteCount text
        dest.[0] <- Version
        dest.[1] <- speakerCode speaker
        BinaryPrimitives.WriteUInt16LittleEndian(dest.Slice 2, uint16 zoneId.Length)
        BinaryPrimitives.WriteInt32LittleEndian(dest.Slice 4, offset.Seconds)
        BinaryPrimitives.WriteInt64LittleEndian(dest.Slice 8, seconds)
        BinaryPrimitives.WriteInt32LittleEndian(dest.Slice 16, int nanos)
        BinaryPrimitives.WriteInt32LittleEndian(dest.Slice 20, textBytes)
        let reasoningBytes = match reasoning with ValueSome r -> strictUtf8.GetByteCount r | ValueNone -> 0
        BinaryPrimitives.WriteInt32LittleEndian(dest.Slice 24, (if reasoning.IsSome then reasoningBytes + 1 else 0))
        BinaryPrimitives.WriteUInt16LittleEndian(dest.Slice 28, uint16 textMarkup.Length)
        BinaryPrimitives.WriteUInt16LittleEndian(dest.Slice 30, uint16 reasoningMarkup.Length)
        Encoding.ASCII.GetBytes(zoneId.AsSpan(), dest.Slice(HeaderSize, zoneId.Length)) |> ignore
        let mutable at = HeaderSize + zoneId.Length
        at <- at + strictUtf8.GetBytes(text.AsSpan(), dest.Slice(at, textBytes))
        match reasoning with
        | ValueSome r -> at <- at + strictUtf8.GetBytes(r.AsSpan(), dest.Slice(at, reasoningBytes))
        | ValueNone -> ()
        for ranges in [| textMarkup; reasoningMarkup |] do
            for struct (start, finish) in ranges do
                BinaryPrimitives.WriteUInt32LittleEndian(dest.Slice at, uint32 start)
                BinaryPrimitives.WriteUInt32LittleEndian(dest.Slice(at + 4), uint32 finish)
                at <- at + 8

    let private maxOffsetSeconds = Offset.MaxValue.Seconds
    let private minSeconds = Instant.MinValue.ToUnixTimeSeconds()
    let private maxSeconds = Instant.MaxValue.ToUnixTimeSeconds()

    /// Whether <paramref name="count"/> ranges in <paramref name="src"/> are not valid over
    /// <paramref name="text"/> (increasing, disjoint, non-empty, inside it in UTF-16 characters).
    let private rangesInvalid (src: ReadOnlySpan<byte>) (count: int) (text: ReadOnlySpan<byte>) =
        let length = int64 (strictUtf8.GetCharCount text)
        let mutable previous = 0L
        let mutable ok = true
        for i in 0 .. count - 1 do
            let start = int64 (BinaryPrimitives.ReadUInt32LittleEndian(src.Slice(8 * i)))
            let finish = int64 (BinaryPrimitives.ReadUInt32LittleEndian(src.Slice(8 * i + 4)))
            ok <- ok && start >= previous && finish > start && finish <= length
            previous <- finish
        not ok

    /// Why <paramref name="src"/> is not an encoded episode (version 1 or 2), if it is not.
    /// Allocates nothing when the payload is valid.
    let problem (src: ReadOnlySpan<byte>) =
        if src.Length < HeaderSize1 then ValueSome "the payload is shorter than an episode header"
        elif src.[0] <> 1uy && src.[0] <> 2uy then ValueSome $"unknown episode version %d{src.[0]}"
        elif src.[1] <> 1uy && src.[1] <> 2uy then ValueSome $"unknown speaker %d{src.[1]}"
        else
            let header = if src.[0] = 1uy then HeaderSize1 else HeaderSize
            let zoneLength = int (BinaryPrimitives.ReadUInt16LittleEndian(src.Slice 2))
            let offset = BinaryPrimitives.ReadInt32LittleEndian(src.Slice 4)
            let seconds = BinaryPrimitives.ReadInt64LittleEndian(src.Slice 8)
            let nanos = BinaryPrimitives.ReadInt32LittleEndian(src.Slice 16)
            if src.Length < header then ValueSome "the payload is shorter than an episode header"
            elif int64 header + int64 zoneLength > int64 src.Length then ValueSome "the zone id runs past the payload"
            elif not (isZoneIdText (src.Slice(header, zoneLength))) then ValueSome "the zone id is not printable ASCII"
            elif offset < -maxOffsetSeconds || offset > maxOffsetSeconds then ValueSome "the UTC offset is out of range"
            elif seconds < minSeconds || seconds > maxSeconds then ValueSome "the instant is out of range"
            elif nanos < 0 || nanos > 999_999_999 then ValueSome "the nanoseconds are out of range"
            // The speaker's local time must exist too (an episode always comes from a valid clock).
            elif seconds + int64 offset < minSeconds || seconds + int64 offset > maxSeconds then ValueSome "the local time is out of range"
            elif src.[0] = 1uy then
                if not (Utf8.IsValid(src.Slice(header + zoneLength))) then ValueSome "the text is not well-formed UTF-8" else ValueNone
            else
                let textBytes = int64 (BinaryPrimitives.ReadUInt32LittleEndian(src.Slice 20))
                let reasoningField = int64 (BinaryPrimitives.ReadUInt32LittleEndian(src.Slice 24))
                let reasoningBytes = max 0L (reasoningField - 1L)
                let textRanges = int (BinaryPrimitives.ReadUInt16LittleEndian(src.Slice 28))
                let reasoningRanges = int (BinaryPrimitives.ReadUInt16LittleEndian(src.Slice 30))
                let total = int64 header + int64 zoneLength + textBytes + reasoningBytes + 8L * int64 (textRanges + reasoningRanges)
                if total <> int64 src.Length then ValueSome "the sizes do not add up to the payload"
                elif reasoningField = 0L && reasoningRanges > 0 then ValueSome "reasoning markup without reasoning"
                else
                    let textAt = header + zoneLength
                    let text = src.Slice(textAt, int textBytes)
                    let reasoning = src.Slice(textAt + int textBytes, int reasoningBytes)
                    let ranges = src.Slice(textAt + int textBytes + int reasoningBytes)
                    if not (Utf8.IsValid text) then ValueSome "the text is not well-formed UTF-8"
                    elif not (Utf8.IsValid reasoning) then ValueSome "the reasoning is not well-formed UTF-8"
                    elif rangesInvalid ranges textRanges text then ValueSome "the text markup is not valid"
                    elif rangesInvalid (ranges.Slice(8 * textRanges)) reasoningRanges reasoning then ValueSome "the reasoning markup is not valid"
                    else ValueNone

    /// The instant and speaker of the episode in <paramref name="src"/>, which problem accepted,
    /// without decoding its text.
    let decodeHeader (src: ReadOnlySpan<byte>) =
        struct (Instant.FromUnixTimeSeconds(BinaryPrimitives.ReadInt64LittleEndian(src.Slice 8))
                    .PlusNanoseconds(int64 (BinaryPrimitives.ReadInt32LittleEndian(src.Slice 16))),
                (if src.[1] = 1uy then Speaker.User else Speaker.Assistant))

    let private readRanges (src: ReadOnlySpan<byte>) (count: int) =
        let ranges = Array.zeroCreate<struct (int * int)> count
        for i in 0 .. count - 1 do
            ranges.[i] <- struct (int (BinaryPrimitives.ReadUInt32LittleEndian(src.Slice(8 * i))), int (BinaryPrimitives.ReadUInt32LittleEndian(src.Slice(8 * i + 4))))
        ranges

    /// The episode in <paramref name="src"/>, which problem accepted.
    let decode (lsn: uint64) (src: ReadOnlySpan<byte>) =
        let struct (said, speaker) = decodeHeader src
        let zoneLength = int (BinaryPrimitives.ReadUInt16LittleEndian(src.Slice 2))
        let offset = Offset.FromSeconds(BinaryPrimitives.ReadInt32LittleEndian(src.Slice 4))
        if src.[0] = 1uy then
            { Lsn = lsn
              Speaker = speaker
              Said = said
              ZoneId = Encoding.ASCII.GetString(src.Slice(HeaderSize1, zoneLength))
              Offset = offset
              Text = strictUtf8.GetString(src.Slice(HeaderSize1 + zoneLength))
              Reasoning = ValueNone
              TextMarkup = Array.Empty()
              ReasoningMarkup = Array.Empty() }
        else
            let textBytes = int (BinaryPrimitives.ReadUInt32LittleEndian(src.Slice 20))
            let reasoningField = int (BinaryPrimitives.ReadUInt32LittleEndian(src.Slice 24))
            let reasoningBytes = max 0 (reasoningField - 1)
            let textRanges = int (BinaryPrimitives.ReadUInt16LittleEndian(src.Slice 28))
            let reasoningRanges = int (BinaryPrimitives.ReadUInt16LittleEndian(src.Slice 30))
            let textAt = HeaderSize + zoneLength
            let rangesAt = textAt + textBytes + reasoningBytes
            { Lsn = lsn
              Speaker = speaker
              Said = said
              ZoneId = Encoding.ASCII.GetString(src.Slice(HeaderSize, zoneLength))
              Offset = offset
              Text = strictUtf8.GetString(src.Slice(textAt, textBytes))
              Reasoning = (if reasoningField = 0 then ValueNone else ValueSome(strictUtf8.GetString(src.Slice(textAt + textBytes, reasoningBytes))))
              TextMarkup = readRanges (src.Slice rangesAt) textRanges
              ReasoningMarkup = readRanges (src.Slice(rangesAt + 8 * textRanges)) reasoningRanges }
