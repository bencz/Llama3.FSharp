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
      Text: string }

    /// The local date and time the speaker saw.
    member e.Local = e.Said.WithOffset e.Offset

/// The binary form of an episode in a journal record:
///
/// | offset | size | field |
/// |---|---|---|
/// | 0 | 1 | version (1) |
/// | 1 | 1 | speaker (1 user, 2 assistant) |
/// | 2 | 2 | zone id length in bytes |
/// | 4 | 4 | UTC offset in seconds (within +-18 h) |
/// | 8 | 8 | Unix seconds of the instant (floored) |
/// | 16 | 4 | nanoseconds within that second (0 to 999999999) |
/// | 20 | n | zone id (printable ASCII) |
/// | 20+n | rest | text (UTF-8) |
///
/// Decoding accepts exactly what encoding produces from a valid clock reading: every field is
/// range-checked (the instant, and the local time it shows at the offset, within NodaTime's range),
/// and the text must be well-formed UTF-8, so a damaged payload is refused, never misread.
module internal EpisodeCodec =

    [<Literal>]
    let Version = 1uy

    [<Literal>]
    let HeaderSize = 20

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

    /// Bytes the encoded episode takes. Raises ArgumentException when the text is not well-formed
    /// Unicode (a lone surrogate cannot be stored exactly).
    let encodedSize (zoneId: string) (text: string) =
        let textBytes =
            try strictUtf8.GetByteCount text
            with :? EncoderFallbackException as ex -> raise (ArgumentException("The text is not well-formed Unicode", "text", ex))
        HeaderSize + zoneId.Length + textBytes

    /// Writes the episode into <paramref name="dest"/>, which is exactly encodedSize bytes long.
    let encode (dest: Span<byte>) (speaker: Speaker) (said: Instant) (zoneId: string) (offset: Offset) (text: string) =
        let seconds = said.ToUnixTimeSeconds()
        let nanos = (said - Instant.FromUnixTimeSeconds seconds).ToInt64Nanoseconds()
        dest.[0] <- Version
        dest.[1] <- speakerCode speaker
        BinaryPrimitives.WriteUInt16LittleEndian(dest.Slice 2, uint16 zoneId.Length)
        BinaryPrimitives.WriteInt32LittleEndian(dest.Slice 4, offset.Seconds)
        BinaryPrimitives.WriteInt64LittleEndian(dest.Slice 8, seconds)
        BinaryPrimitives.WriteInt32LittleEndian(dest.Slice 16, int nanos)
        Encoding.ASCII.GetBytes(zoneId.AsSpan(), dest.Slice(HeaderSize, zoneId.Length)) |> ignore
        strictUtf8.GetBytes(text.AsSpan(), dest.Slice(HeaderSize + zoneId.Length)) |> ignore

    let private maxOffsetSeconds = Offset.MaxValue.Seconds
    let private minSeconds = Instant.MinValue.ToUnixTimeSeconds()
    let private maxSeconds = Instant.MaxValue.ToUnixTimeSeconds()

    /// Why <paramref name="src"/> is not an encoded episode of this version, if it is not.
    /// Allocates nothing when the payload is valid.
    let problem (src: ReadOnlySpan<byte>) =
        if src.Length < HeaderSize then ValueSome "the payload is shorter than an episode header"
        elif src.[0] <> Version then ValueSome $"unknown episode version %d{src.[0]}"
        elif src.[1] <> 1uy && src.[1] <> 2uy then ValueSome $"unknown speaker %d{src.[1]}"
        else
            let zoneLength = int (BinaryPrimitives.ReadUInt16LittleEndian(src.Slice 2))
            let offset = BinaryPrimitives.ReadInt32LittleEndian(src.Slice 4)
            let seconds = BinaryPrimitives.ReadInt64LittleEndian(src.Slice 8)
            let nanos = BinaryPrimitives.ReadInt32LittleEndian(src.Slice 16)
            if HeaderSize + zoneLength > src.Length then ValueSome "the zone id runs past the payload"
            elif not (isZoneIdText (src.Slice(HeaderSize, zoneLength))) then ValueSome "the zone id is not printable ASCII"
            elif offset < -maxOffsetSeconds || offset > maxOffsetSeconds then ValueSome "the UTC offset is out of range"
            elif seconds < minSeconds || seconds > maxSeconds then ValueSome "the instant is out of range"
            elif nanos < 0 || nanos > 999_999_999 then ValueSome "the nanoseconds are out of range"
            // The speaker's local time must exist too (an episode always comes from a valid clock).
            elif seconds + int64 offset < minSeconds || seconds + int64 offset > maxSeconds then ValueSome "the local time is out of range"
            elif not (Utf8.IsValid(src.Slice(HeaderSize + zoneLength))) then ValueSome "the text is not well-formed UTF-8"
            else ValueNone

    /// The instant and speaker of the episode in <paramref name="src"/>, which problem accepted,
    /// without decoding its text.
    let decodeHeader (src: ReadOnlySpan<byte>) =
        struct (Instant.FromUnixTimeSeconds(BinaryPrimitives.ReadInt64LittleEndian(src.Slice 8))
                    .PlusNanoseconds(int64 (BinaryPrimitives.ReadInt32LittleEndian(src.Slice 16))),
                (if src.[1] = 1uy then Speaker.User else Speaker.Assistant))

    /// The episode in <paramref name="src"/>, which problem accepted.
    let decode (lsn: uint64) (src: ReadOnlySpan<byte>) =
        let zoneLength = int (BinaryPrimitives.ReadUInt16LittleEndian(src.Slice 2))
        { Lsn = lsn
          Speaker = if src.[1] = 1uy then Speaker.User else Speaker.Assistant
          Said =
            Instant.FromUnixTimeSeconds(BinaryPrimitives.ReadInt64LittleEndian(src.Slice 8))
                .PlusNanoseconds(int64 (BinaryPrimitives.ReadInt32LittleEndian(src.Slice 16)))
          ZoneId = Encoding.ASCII.GetString(src.Slice(HeaderSize, zoneLength))
          Offset = Offset.FromSeconds(BinaryPrimitives.ReadInt32LittleEndian(src.Slice 4))
          Text = strictUtf8.GetString(src.Slice(HeaderSize + zoneLength)) }
